"""Shared pi05_droid contract, independent of ROS, MuJoCo and network libraries."""
from typing import Protocol, TypedDict

import numpy as np

from kinematics.droid_actions import ACTION_HORIZON, decode_chunk

WRIST = "observation/wrist_image_left"
EXTERIOR = "observation/exterior_image_1_left"
JOINTS = "observation/joint_position"
GRIPPER = "observation/gripper_position"
IMAGE_SIZE = 224


class PolicyResponse(TypedDict):
    actions: np.ndarray


class Policy(Protocol):
    def infer(self, observation: dict) -> PolicyResponse: ...
    def close(self) -> None: ...


def validate_observation(obs):
    if not isinstance(obs, dict) or set(obs) != {WRIST, EXTERIOR, JOINTS, GRIPPER, "prompt"}:
        raise ValueError("Expected a dual-camera DROID observation")
    for key in (WRIST, EXTERIOR):
        frame = obs[key]
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.shape != (IMAGE_SIZE, IMAGE_SIZE, 3)):
            raise ValueError(f"Invalid RGB frame: {key}")
    for key, shape in ((JOINTS, (7,)), (GRIPPER, (1,))):
        state = obs[key]
        if (not isinstance(state, np.ndarray) or state.shape != shape
                or state.dtype.kind not in "fiu" or not np.isfinite(state).all()):
            raise ValueError(f"Invalid state: {key}")
    if not 0 <= obs[GRIPPER][0] <= 1:
        raise ValueError("Gripper must be in [0, 1]")
    if not isinstance(obs["prompt"], str) or not obs["prompt"].strip():
        raise ValueError("Missing prompt")


def validate_response(reply) -> PolicyResponse:
    if not isinstance(reply, dict) or "actions" not in reply:
        raise ValueError("Expected an actions packet")
    actions = np.asarray(reply["actions"])
    if actions.dtype.kind not in "fiu":
        raise ValueError("Non-numeric actions")
    decoded = decode_chunk(actions, expected_horizon=ACTION_HORIZON)
    if any(step.was_clipped for step in decoded):
        raise ValueError("Policy action outside the DROID range")
    return {"actions": actions.astype(np.float32, copy=False)}
