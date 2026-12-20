"""A deterministic in-process OpenPI substitute with the DROID wire payload."""
import numpy as np

from kinematics.droid_actions import ACTION_HORIZON, MAX_JOINT_DELTA, decode_chunk, integrate_action
from kinematics.inverse import solve_ik
from youbot_sim.reference import GRASP

WRIST = "observation/wrist_image_left"
EXTERIOR = "observation/exterior_image_1_left"
JOINTS = "observation/joint_position"
GRIPPER = "observation/gripper_position"
PROMPT = "Pick up the red cube and place it on the blue square."


def panda_positions(retargeter, q_robot, seed):
    target = retargeter.tidybot_pose_to_panda(*retargeter.tidybot.forward(q_robot))
    result = solve_ik(retargeter.panda, *target, q_initial=seed, damping=.002,
                      position_tolerance=5e-6, rotation_tolerance=5e-5)
    if not result.success:
        raise RuntimeError(f"Panda IK: {result.reason}, position error {result.position_error:.6f} m")
    return result.q


class ScriptedPolicy:
    def __init__(self, retargeter, phases):
        self.retargeter = retargeter
        self.phases = iter(phases)
        self.closed = False
        self.previous_target = retargeter.tidybot.q_home

    def infer(self, observation):
        for key in (WRIST, EXTERIOR):
            image = observation[key]
            if image.dtype != np.uint8 or image.shape != (224, 224, 3):
                raise ValueError(f"{key} must be 224x224 RGB8")
        q = observation[JOINTS].copy()
        if q.shape != (7,) or observation[GRIPPER].shape != (1,) or not observation["prompt"]:
            raise ValueError("Invalid DROID state or prompt")

        hand_only, points = next(self.phases)
        actions = np.zeros((ACTION_HORIZON, 8))
        if hand_only:
            self.closed = np.allclose(points[-1][1], GRASP)
        else:
            start = self.retargeter.panda_to_tidybot(q, q_initial=self.previous_target)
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
        if action.was_clipped:
            raise ValueError("Policy action outside the DROID range")
        q_panda = integrate_action(q_panda, action, retargeter.panda.q_min, retargeter.panda.q_max)
        if np.any(action.delta_q):
            result = retargeter.panda_to_tidybot(q_panda, q_initial=q_robot)
            if not result.success:
                raise RuntimeError(f"youBot IK: {result.reason}, rotation error {result.rotation_error:.6f} rad")
            q_robot = result.q
        positions.append(q_robot)
        closure.append(retargeter.droid_gripper_to_tidybot(action.gripper))
    return np.array(positions), np.repeat(np.array(closure)[:, None], 2, axis=1)
