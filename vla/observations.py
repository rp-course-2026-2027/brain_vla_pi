"""Convert the week-one TidyBot recording to the same inputs as the ROS loop."""
import numpy as np

from .contracts import EXTERIOR, GRIPPER, IMAGE_SIZE, JOINTS, WRIST, validate_observation


def resize_rgb(rgb):
    import cv2

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError("Expected non-empty RGB8 image")
    h, w = rgb.shape[:2]
    scale = IMAGE_SIZE / max(w, h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    frame = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    output = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    x, y = (IMAGE_SIZE - width) // 2, (IMAGE_SIZE - height) // 2
    output[y:y + height, x:x + width] = frame
    return output


def load_observation(path, index=0):
    with np.load(path, allow_pickle=False) as data:
        if JOINTS in data:
            if index != 0:
                raise ValueError("Prepared observation contains one frame")
            obs = dict(data)
            obs["prompt"] = obs["prompt"].item()
        else:
            obs = _from_tidybot(data, index)
    validate_observation(obs)
    return obs


def _from_tidybot(data, index):
    from kinematics.forward import RobotKinematics
    from kinematics.retargeting import MotionRetargeter

    if "robot" in data and data["robot"].item() != "tidybot":
        raise ValueError("Use the matching robot adapter for non-TidyBot recordings")
    stamps = data["stamp_ns"]
    if stamps.ndim != 1 or not 0 <= index < len(stamps):
        raise ValueError("Frame index outside recording")
    positions = data["joint_position_rad"]
    closure = data["gripper_closure"]
    if positions.shape != (len(stamps), 7) or closure.shape != stamps.shape:
        raise ValueError("Invalid TidyBot state dimensions")
    robot = RobotKinematics("tidybot.yaml")
    if [name.split("/")[-1] for name in data["joint_names"]] != robot.profile["arm_joints"]:
        raise ValueError("Invalid TidyBot joint order")
    panda = RobotKinematics("panda.yaml")
    adapter = MotionRetargeter(panda, robot)
    # Follow the same IK branch even when a frame is selected out of order.
    q = panda.q_home
    for i, joints in enumerate(positions[:index + 1]):
        result = adapter.robot_to_panda(joints, q_initial=q)
        if not result.success:
            raise ValueError(f"Panda IK failed at frame {i}: {result.reason}")
        q = result.q
    obs = {JOINTS: q.astype(np.float32), GRIPPER: closure[index:index+1].astype(np.float32),
           "prompt": data["prompt"].item()}
    for key, field in ((WRIST, "rgb_wrist"), (EXTERIOR, "rgb_exterior")):
        images = data[field]
        if len(images) != len(stamps):
            raise ValueError(f"Unsynchronized {field}")
        obs[key] = resize_rgb(images[index])
    return obs
