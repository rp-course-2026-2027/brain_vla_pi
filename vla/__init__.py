"""Inference only. No robot commands are sent by either policy."""
import numpy as np

from kinematics.droid_actions import ACTION_DIM, ACTION_HORIZON
from .contracts import GRIPPER, Policy, PolicyResponse, validate_observation, validate_response


class DeterministicPolicy:
    def infer(self, observation: dict) -> PolicyResponse:
        validate_observation(observation)
        actions = np.zeros((ACTION_HORIZON, ACTION_DIM), dtype=np.float32)
        actions[:, -1] = observation[GRIPPER][0]
        return validate_response({"actions": actions})

    def close(self):
        pass


def create_policy(backend="deterministic", **options) -> Policy:
    if backend == "deterministic":
        return DeterministicPolicy()
    if backend == "openpi":
        from .openpi_client import OpenPIPolicy
        return OpenPIPolicy(**options)
    raise ValueError(f"Unknown backend: {backend}")
