"""The week-one cube scene with the unprefixed Menagerie joints used by #5."""
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from execution.tidybot_controller import DEFAULT_MODEL_PATH, TidyBotController
from kinematics.forward import RobotKinematics
from kinematics.retargeting import MotionRetargeter
from vla.contracts import EXTERIOR, GRIPPER, JOINTS, WRIST, validate_observation
from vla.observations import resize_rgb
from vla_mock.policy import panda_positions

ROOT = Path(__file__).resolve().parents[1]

# Joint angles (rad) from TidyBot IK at (0.55, -0.085, 0.509) m with
# the inspection orientation. Fixed at reset, independent of live cube state.
PICK_READY = np.array([-.06908852, .75097543, 3.55886411, -1.30013935,
                       -.29367968, -1.17804351, .36623962])


class CubeRetargeter(MotionRetargeter):
    """Align the two physical grippers in the parallel base frames of one_cube."""

    # Both tools approach along local +Z. Right-to-left finger separation
    # follows Panda +Y and TidyBot +X. Home rotations do not align these axes.
    _PANDA_IN_TIDY = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])

    def __init__(self):
        super().__init__(RobotKinematics("panda.yaml"), RobotKinematics("tidybot.yaml"))
        self.offset = self.p_robot_home - self.p_panda_home

    def robot_pose_to_panda(self, position, rotation):
        return position - self.offset, rotation @ self._PANDA_IN_TIDY

    def panda_pose_to_robot(self, position, rotation):
        return position + self.offset, rotation @ self._PANDA_IN_TIDY.T


def cube_scene(*, baseline=False):
    # Keep the existing TidyBot controller's body, actuator and keyframe names.
    robot = ET.parse(DEFAULT_MODEL_PATH.with_name("tidybot.xml"))
    robot.find("compiler").set("meshdir", str(DEFAULT_MODEL_PATH.parent / "assets"))
    scene = ET.parse(ROOT / "scenes/one_cube.xml")
    world = robot.find("worldbody")
    for element in scene.find("worldbody"):
        if element.tag != "attach":
            world.append(element)
    # Menagerie defaults sites to hidden group 4. Only expose the task marker.
    world.find("site[@name='blue_target']").set("group", "0")
    if not baseline:
        world.find("body[@name='camera_target']").set("pos", "0.55 0 0.47")
        world.find("camera[@name='external_rgb']").attrib.update(
            pos="0.975 -0.19 0.73", fovy="38")
        wrist = world.find(".//camera[@name='wrist']")
        del wrist.attrib["quat"]
        wrist.set("xyaxes", "-1 0 0 0 -0.92 -0.4")
        wrist.attrib.update(pos="0 -0.067 -0.094", fovy="49")
    for joint in scene.find("equality"):
        joint.set("joint1", joint.get("joint1").removeprefix("robot/"))
        robot.find("equality").append(joint)
    robot.getroot().append(scene.find("visual"))
    robot.find("option").attrib.update(scene.find("option").attrib)
    # The cube adds one free joint after the robot's DOFs.
    cube = world.find("body[@name='cube_red_1']")
    for key in robot.findall("keyframe/key"):
        key.set("qpos", key.get("qpos") + " " + cube.get("pos") + " 1 0 0 0")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "scene.xml"
        robot.write(path, encoding="utf-8")
        controller = TidyBotController(path)

    if baseline:
        with np.load(ROOT / "data/one_cube.npz", allow_pickle=False) as recording:
            names = [n.split("/")[-1] for n in recording["joint_names"]]
            if names != controller.ARM_JOINT_NAMES:
                raise ValueError("Unexpected joint order in inspection pose")
            q = recording["joint_position_rad"][0]
            controller.set_targets(q, float(recording["gripper_closure"][0]))
    else:
        q = PICK_READY
        controller.set_targets(q, 0.)
    controller.data.qpos[controller.arm_qpos_indices] = q
    mujoco.mj_forward(controller.model, controller.data)
    controller.simulate(.5)
    return controller


def capture(controller, adapter, seed, wrist, exterior, prompt):
    """Capture synchronized RGB and measured joints without advancing the physics."""
    wrist.update_scene(controller.data, camera="wrist")
    exterior.update_scene(controller.data, camera="external_rgb")
    q = panda_positions(adapter, controller.get_arm_positions(), seed)
    grip = adapter.robot_gripper_to_droid(controller.get_gripper_position())
    observation = {
        WRIST: resize_rgb(wrist.render()),
        EXTERIOR: resize_rgb(exterior.render()),
        JOINTS: q.astype(np.float32),
        GRIPPER: np.array([grip], dtype=np.float32),
        "prompt": prompt,
    }
    validate_observation(observation)
    if np.any(q < adapter.panda.q_min) or np.any(q > adapter.panda.q_max):
        raise ValueError("Measured Panda state outside joint limits")
    for key in (WRIST, EXTERIOR):
        if not observation[key].any():
            raise ValueError(f"Black RGB frame: {key}")
    return observation
