"""Launch a fresh two-arm scene and run the VLA policy check through ROS 2."""
import argparse
from contextlib import contextmanager
import os
import signal
from subprocess import Popen, TimeoutExpired
import sys
import time

from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory as Follow
import cv2
from geometry_msgs.msg import PointStamped
import mujoco
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from trajectory_msgs.msg import JointTrajectoryPoint

from kinematics.droid_actions import DT
from kinematics.forward import RobotKinematics
from kinematics.retargeting import MotionRetargeter
from youbot_sim.physics import Simulation
from youbot_sim.platform import Platform
from youbot_sim.scene import EDGE, ZONE_HALF

from .policy import EXTERIOR, GRIPPER, JOINTS, PROMPT, WRIST, ScriptedPolicy, decode_trajectory, panda_positions
from .workcell import ARMS, NAMESPACE, ROBOT, arm_kinematics, camera, controllers, fixture_positions, reference_phases


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def image_to_policy(message):
    if message.encoding != "rgb8" or len(message.data) != message.height * message.step:
        raise ValueError(f"Invalid frame from {message.header.frame_id}")
    rows = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
    rgb = rows[:, :message.width * 3].reshape(message.height, message.width, 3)
    scale = 224 / max(message.width, message.height)
    width, height = round(message.width * scale), round(message.height * scale)
    frame = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    output = np.zeros((224, 224, 3), dtype=np.uint8)
    x, y = (224 - width) // 2, (224 - height) // 2
    output[y:y + height, x:x + width] = frame
    return output


class Loop(Node):
    def __init__(self, process, arm, specs):
        super().__init__("vla_mock_loop", namespace=NAMESPACE)
        self.process = process
        self.specs = specs
        self.samples = {}
        self.cube = None
        self.highest_z = -np.inf
        self.action_clients = [ActionClient(self, Follow, spec.action) for spec in specs]
        self.create_subscription(JointState, "joint_states", self.on_joints, 100)
        self.create_subscription(PointStamped, "sim/cube", self.on_cube, qos_profile_sensor_data)
        for key, name in ((WRIST, camera(arm)), (EXTERIOR, "exterior")):
            self.create_subscription(Image, f"{name}/image_raw",
                                     lambda msg, key=key: self.store(msg, key, image_to_policy(msg)),
                                     qos_profile_sensor_data)

    def store(self, msg, key, value):
        self.samples.setdefault(stamp_ns(msg.header), {})[key] = value
        if len(self.samples) > 256:
            del self.samples[min(self.samples)]

    def on_joints(self, msg):
        self.store(msg, "joints", dict(zip(msg.name, msg.position)))

    def on_cube(self, msg):
        self.cube = np.array([msg.point.x, msg.point.y, msg.point.z])
        self.highest_z = max(self.highest_z, self.cube[2])

    def wait(self, ready, description, timeout=30):
        deadline = time.monotonic() + timeout
        while not ready():
            if self.process.poll() is not None:
                raise RuntimeError(f"Simulation exited with status {self.process.returncode}")
            if time.monotonic() >= deadline:
                raise TimeoutError(description)
            rclpy.spin_once(self, timeout_sec=.05)

    def observation(self, after):
        required = {WRIST, EXTERIOR, "joints"}

        def ready():
            return [stamp for stamp, sample in self.samples.items()
                    if stamp > after and required <= sample.keys()]

        self.wait(ready, "Synchronized wrist, exterior and joint states")
        stamp = max(ready())
        sample = self.samples[stamp]
        joints = [np.array([sample["joints"][name] for name in spec.joints]) for spec in self.specs]
        if not all(np.isfinite(q).all() for q in joints):
            raise ValueError("Non-finite joint observation")
        return stamp, joints, {WRIST: sample[WRIST], EXTERIOR: sample[EXTERIOR], "prompt": PROMPT}

    def execute(self, starts, targets):
        elapsed = 0.
        goals = [Follow.Goal(), Follow.Goal()]
        for goal, spec in zip(goals, self.specs):
            goal.trajectory.joint_names = list(spec.joints)

        previous = starts
        for positions in zip(*targets):
            # Leave margin for state drift between image capture and goal acceptance.
            dt = max(DT, *(1.25 * np.max(np.abs(q - prior) / spec.speed)
                           for q, prior, spec in zip(positions, previous, self.specs)))
            elapsed += dt
            for q, spec, goal in zip(positions, self.specs, goals):
                if not np.isfinite(q).all() or np.any(q < spec.lower) or np.any(q > spec.upper):
                    raise ValueError(f"Position outside limits on {spec.name}")
                goal.trajectory.points.append(JointTrajectoryPoint(
                    positions=q.tolist(), time_from_start=Duration(seconds=elapsed).to_msg()))
            previous = positions

        writes = [client.send_goal_async(goal) for client, goal in zip(self.action_clients, goals)]
        handles = []
        try:
            self.wait(lambda: all(f.done() for f in writes), "Action goal responses")
            handles = [future.result() for future in writes]
            if not all(handle.accepted for handle in handles):
                raise RuntimeError("The bridge rejected a trajectory goal")
            results = [handle.get_result_async() for handle in handles]
            self.wait(lambda: all(f.done() for f in results), "Trajectory results")
            for spec, future in zip(self.specs, results):
                response = future.result()
                if (response.status != GoalStatus.STATUS_SUCCEEDED
                        or response.result.error_code != Follow.Result.SUCCESSFUL):
                    raise RuntimeError(f"{spec.name}: {response.result.error_string} (status {response.status})")
        except Exception:
            for handle in handles:
                if handle.accepted:
                    handle.cancel_goal_async()
            raise


@contextmanager
def scene_process(arm):
    env = dict(os.environ, ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")
    with Popen([sys.executable, "-m", "vla_mock.scene", "--arm", arm], env=env) as process:
        try:
            yield process
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=5)
                except TimeoutExpired:
                    process.terminate()


def run(arm):
    platform = Platform(robot=ROBOT)
    sim = Simulation(platform, cameras={})
    specs = controllers(platform, arm)
    if any(sim.model.joint(name).type[0] != mujoco.mjtJoint.mjJNT_SLIDE for name in specs[1].joints):
        raise RuntimeError("The gripper requires linear finger joints. Build with the corrected ITMO_PR source.")
    pick, target, _ = fixture_positions(sim, platform, arm)
    kinematics = arm_kinematics(sim, platform, arm)
    panda = RobotKinematics("panda.yaml")
    retargeter = MotionRetargeter(panda, kinematics)
    phases = list(reference_phases(platform, arm))
    policy = ScriptedPolicy(retargeter, phases)

    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    with scene_process(arm) as process:
        rclpy.init()
        node = Loop(process, arm, specs)
        try:
            node.wait(lambda: all(c.server_is_ready() for c in node.action_clients), "ROS action servers")
            node.wait(lambda: node.cube is not None, "Initial cube state")
            np.testing.assert_allclose(node.cube, pick, atol=.001)
            stamp = -1
            q_panda = panda.q_home
            for i in range(len(phases)):
                stamp, joints, observation = node.observation(stamp)
                q_robot, fingers = joints
                q_panda = panda_positions(retargeter, q_robot, q_panda)
                observation[JOINTS] = q_panda
                observation[GRIPPER] = np.array([retargeter.tidybot_gripper_to_droid(np.mean(fingers))])
                reply = policy.infer(observation)
                trajectory = decode_trajectory(retargeter, reply["actions"], q_panda, q_robot)
                node.execute(joints, trajectory)
                stamp = max(node.samples)
                print(f"{arm} phase {i + 1}/{len(phases)}: actions succeeded, RGB pair synchronized", flush=True)

            def placed():
                error = np.abs(node.cube - target)
                return (error[2] <= .001
                        and np.max(error[:2]) + EDGE / np.sqrt(2) <= ZONE_HALF
                        and node.highest_z > pick[2] + .04)

            node.wait(placed, "Cube never lifted over 40 mm or did not reach the blue square")
            print(f"PASS {arm}: cube={node.cube.round(5).tolist()}, target={target.round(5).tolist()}, "
                  f"lift={(node.highest_z - pick[2]) * 1000:.1f} mm, cameras={camera(arm)}+exterior")
        finally:
            node.destroy_node()
            rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=(*ARMS, "both"), default="both")
    args = parser.parse_args()
    for arm in (ARMS if args.arm == "both" else (args.arm,)):
        run(arm)


if __name__ == "__main__":
    main()
