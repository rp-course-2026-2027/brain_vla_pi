"""Stateful reference phases for the two-arm simulation."""
import numpy as np

from kinematics.droid_actions import ACTION_DIM, ACTION_HORIZON, MAX_JOINT_DELTA, decode_chunk
from vla.contracts import JOINTS, validate_observation

PROMPT = "Pick up the red cube and place it on the blue square."


def panda_positions(retargeter, q_robot, seed):
    result = retargeter.robot_to_panda(
        q_robot, q_initial=seed, damping=.002,
        position_tolerance=5e-6, rotation_tolerance=5e-5,
    )
    if not result.success:
        raise RuntimeError(f"Panda IK: {result.reason}, position error {result.position_error:.6f} m")
    return result.q


class ScriptedPolicy:
    def __init__(
        self,
        retargeter,
        phases,
        *,
        grasp_reference=None,
    ):
        self.retargeter = retargeter
        self.phases = iter(phases)
        self.closed = False

        self.previous_target = (
            retargeter.robot.q_home
        )

        self.grasp_reference = grasp_reference

    def infer(self, observation):
        validate_observation(observation)
        q = observation[JOINTS].copy()

        hand_only, points = next(self.phases)
        actions = np.zeros((ACTION_HORIZON, ACTION_DIM))
        if hand_only:

            grasp_reference = self.grasp_reference

            if grasp_reference is None:

                from youbot_sim.reference import GRASP

                grasp_reference = GRASP

            self.closed = bool(
                np.allclose(
                    points[-1][1],
                    grasp_reference,
                )
            )
        else:
            start = self.retargeter.panda_to_robot(q, q_initial=self.previous_target)
            if not start.success:
                raise RuntimeError(f"IK from measured state: {start.reason}")
            times, positions = zip((0., start.q), *points)
            for i, t in enumerate(np.linspace(0, times[-1], ACTION_HORIZON + 1)[1:]):
                target = np.array([np.interp(t, times, column) for column in np.array(positions).T])
                q_next = panda_positions(self.retargeter, target, q)
                actions[i, :7] = (q_next - q) / MAX_JOINT_DELTA
                q = q_next
            self.previous_target = points[-1][1]
        actions[:, -1] = self.closed
        if np.max(np.abs(actions[:, :7])) > 1:
            raise RuntimeError("Reference exceeds the DROID per-step displacement")
        return {"actions": actions}


def decode_trajectory(retargeter, action_chunk, q_panda, q_robot):
    positions, closure = [], []
    for action in decode_chunk(action_chunk, expected_horizon=ACTION_HORIZON):
        q_panda, result = retargeter.project_action(
            q_panda, q_robot, action, strict=True, hold=True
        )
        if result is not None:
            if not result.success:
                raise RuntimeError(f"youBot IK: {result.reason}, rotation error {result.rotation_error:.6f} rad")
            q_robot = result.q
        positions.append(q_robot)
        closure.append(retargeter.droid_gripper_to_robot(action.gripper))
    return np.array(positions), np.repeat(np.array(closure)[:, None], 2, axis=1)
