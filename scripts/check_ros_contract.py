"""Check the youBot observation topics and trajectory actions from the VLA side."""

import argparse
import math
import time

import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState


ARM_JOINTS = tuple(f"arm_joint_{index}" for index in range(1, 6))
FINGER_JOINTS = ("gripper_finger_joint_l", "gripper_finger_joint_r")


def check(node, args):
    topics = {args.joint_states: False}

    def on_joint_state(message):
        positions = dict(zip(message.name, message.position))
        topics[args.joint_states] = all(
            name in positions and math.isfinite(positions[name])
            for name in (*ARM_JOINTS, *FINGER_JOINTS)
        )

    node.create_subscription(JointState, args.joint_states, on_joint_state, qos_profile_sensor_data)

    def watch_image(topic):
        topics[topic] = False

        def on_image(message):
            topics[topic] = (
                message.encoding in ("rgb8", "bgr8", "rgba8", "bgra8")
                and message.width > 0
                and message.height > 0
                and bool(message.data)
            )

        node.create_subscription(Image, topic, on_image, qos_profile_sensor_data)

    for topic in (args.wrist_topic, args.exterior_topic):
        if topic:
            watch_image(topic)

    actions = {
        name: ActionClient(node, FollowJointTrajectory, name)
        for name in (args.arm_action, args.gripper_action)
    }
    deadline = time.monotonic() + args.timeout
    while rclpy.ok():
        ready = {**topics, **{name: client.server_is_ready() for name, client in actions.items()}}
        remaining = deadline - time.monotonic()
        if all(ready.values()) or remaining <= 0:
            for name, available in ready.items():
                print(f"{'OK' if available else 'UNAVAILABLE'} {name}")
            return 0 if all(ready.values()) else 1
        rclpy.spin_once(node, timeout_sec=min(remaining, 0.1))
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-states", default="/joint_states")
    parser.add_argument("--arm-action", default="/arm_controller/follow_joint_trajectory")
    parser.add_argument("--gripper-action", default="/gripper_controller/follow_joint_trajectory")
    parser.add_argument("--wrist-topic")
    parser.add_argument("--exterior-topic")
    parser.add_argument("--timeout", type=float, default=15.0, metavar="SECONDS")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive finite number")
    rclpy.init(args=[])
    node = Node("vla_contract_check")
    try:
        return check(node, args)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
