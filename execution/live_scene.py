"""The week-one cube scene with the unprefixed Menagerie joints used by #5."""
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from execution.tidybot_controller import DEFAULT_MODEL_PATH, TidyBotController
from vla.contracts import EXTERIOR, GRIPPER, JOINTS, WRIST
from vla.observations import resize_rgb
from vla_mock.policy import panda_positions

ROOT = Path(__file__).resolve().parents[1]


def cube_scene():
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

    # Initialize once at the recorded inspection pose. Never replay recorded RGB.
    with np.load(ROOT / "data/one_cube.npz", allow_pickle=False) as recording:
        names = [n.split("/")[-1] for n in recording["joint_names"]]
        if names != controller.ARM_JOINT_NAMES:
            raise ValueError("Unexpected joint order in inspection pose")
        q = recording["joint_position_rad"][0]
        controller.set_targets(q, float(recording["gripper_closure"][0]))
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
    return {
        WRIST: resize_rgb(wrist.render()),
        EXTERIOR: resize_rgb(exterior.render()),
        JOINTS: q.astype(np.float32),
        GRIPPER: np.array([grip], dtype=np.float32),
        "prompt": prompt,
    }
