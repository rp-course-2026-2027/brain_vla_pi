from dataclasses import dataclass

import numpy as np


CONTROL_HZ = 15
DT = 1.0 / CONTROL_HZ

ACTION_DIM = 8
ACTION_HORIZON = 15

MAX_JOINT_DELTA = 0.2


@dataclass(frozen=True)
class DroidAction:

    delta_q: np.ndarray
    gripper: float
    was_clipped: bool


def decode_action(action, binary_gripper=True):

    action = np.asarray(action, dtype=float)

    if action.shape != (ACTION_DIM,):
        raise ValueError("Invalid DROID action shape")

    if not np.all(np.isfinite(action)):
        raise ValueError("Non-finite DROID action")

    # Первые семь элементов — команды суставов
    joint_commands = np.clip(
        action[:7], -1.0, 1.0
    )

    # Последний элемент — положение захвата
    gripper = float(
        np.clip(action[7], 0.0, 1.0)
    )

    was_clipped = bool(
        np.any(joint_commands != action[:7])
        or gripper != action[7]
    )

    if binary_gripper:
        gripper = float(gripper > 0.5)

    # Переводим команды в приращения углов
    delta_q = MAX_JOINT_DELTA * joint_commands

    return DroidAction(
        delta_q=delta_q,
        gripper=gripper,
        was_clipped=was_clipped
    )


def decode_chunk(
    actions,
    expected_horizon=None,
    binary_gripper=True
):

    actions = np.asarray(actions, dtype=float)

    if (
        actions.ndim != 2
        or actions.shape[1] != ACTION_DIM
        or actions.shape[0] == 0
    ):
        raise ValueError("Invalid action chunk shape")

    if (
        expected_horizon is not None
        and actions.shape[0] != expected_horizon
    ):
        raise ValueError("Unexpected action horizon")

    return [
        decode_action(action, binary_gripper)
        for action in actions
    ]


def integrate_action(q, action, q_min, q_max):

    q = np.asarray(q, dtype=float)
    q_min = np.asarray(q_min, dtype=float)
    q_max = np.asarray(q_max, dtype=float)

    if (
        q.shape != (7,)
        or q_min.shape != (7,)
        or q_max.shape != (7,)
    ):
        raise ValueError("Invalid joint vector shape")

    if not np.all(np.isfinite(q)):
        raise ValueError("Invalid joint positions")

    if np.any(q < q_min) or np.any(q > q_max):
        raise ValueError("Invalid initial joint positions")

    q_new = q + action.delta_q

    if np.any(q_new < q_min) or np.any(q_new > q_max):
        raise ValueError("Action exceeds joint limits")

    return q_new