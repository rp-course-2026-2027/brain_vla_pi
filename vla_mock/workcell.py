"""Initial conditions and reference motions for the two-arm simulation check."""
import numpy as np

from kinematics.forward import RobotKinematics
from youbot_sim.reference import GRASP, OPEN, transfer
from youbot_sim.scene import TCP, WORKCELLS

ROBOT = "youbot_dual_arm"
ARMS = ("front", "rear")
NAMESPACE = "/vla_mock"
FRONT = WORKCELLS[ROBOT]


def controllers(platform, arm):
    start = 0 if arm == "front" else 2
    return platform.controllers[start:start + 2]


def camera(arm):
    return "wrist" if arm == "front" else "wrist_2"


def fixture_positions(sim, platform, arm):
    if arm == "front":
        return FRONT.pick, FRONT.target, FRONT.pick_turn
    mount = platform.joints["arm_2_joint_0"].find("origin")
    yaw = float(mount.get("rpy").split()[2])
    rotation = np.array([[np.cos(yaw), np.sin(yaw)], [np.sin(yaw), -np.cos(yaw)]])
    front = sim.data.body("arm_link_1").xpos[:2]
    rear = sim.data.body("arm_2_link_1").xpos[:2]

    def reflect(point):
        return np.r_[rear + rotation @ (point[:2] - front), point[2]]

    return reflect(FRONT.pick), reflect(FRONT.target), yaw - FRONT.pick_turn


def reference_phases(platform, arm):
    origin = platform.joints[platform.arm.joints[0]].find("origin")
    joint_zero = float(origin.get("rpy").split()[2])
    for spec, points in transfer(platform):
        hand_only = spec is platform.gripper
        if arm == "rear" and not hand_only:
            points = [(t, np.r_[2 * joint_zero - q[0], q[1:]]) for t, q in points]
        yield hand_only, points


def arm_kinematics(sim, platform, arm):
    arm_controller, _ = controllers(platform, arm)
    profile = {
        "base_body": "base_footprint",
        "arm_joints": arm_controller.joints,
        "tcp": {
            "type": "body_offset",
            "body": "gripper_palm_link" if arm == "front" else "gripper_2_palm_link",
            "offset": TCP,
        },
        "gripper": {"open_position": OPEN[0], "closed_position": GRASP[0]},
    }
    return RobotKinematics(profile, model=sim.model, home_qpos=sim.data.qpos)
