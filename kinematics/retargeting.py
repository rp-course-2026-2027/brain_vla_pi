from dataclasses import dataclass

import numpy as np

from kinematics.inverse import solve_ik, IKResult
from kinematics.droid_actions import (
    decode_action,
    integrate_action
)


@dataclass
class RetargetStep:

    success: bool

    q_panda: np.ndarray | None
    q_tidybot: np.ndarray | None

    gripper_closedness: float | None
    gripper_joint_target: float | None

    ik: IKResult
    was_clipped: bool


class MotionRetargeter:

    def __init__(self, panda, robot=None, base_rotation=None, *, tidybot=None):
        if (robot is None) == (tidybot is None):
            raise TypeError("Specify exactly one target robot")

        self.panda = panda
        self.robot = robot if robot is not None else tidybot

        # Согласование осей оснований
        self.A = (
            np.eye(3)
            if base_rotation is None
            else np.array(base_rotation, dtype=float)
        )

        if (
            self.A.shape != (3, 3)
            or not np.allclose(
                self.A.T @ self.A, np.eye(3), atol=1e-6
            )
            or not np.isclose(np.linalg.det(self.A), 1.0)
        ):
            raise ValueError("Invalid base rotation")

        # Начальные позы захватов
        self.p_panda_home, self.R_panda_home = (
            panda.forward(panda.q_home)
        )

        self.p_robot_home, self.R_robot_home = (
            self.robot.forward(self.robot.q_home)
        )

    def panda_pose_to_robot(self, position, rotation):

        delta_position = (
            position - self.p_panda_home
        )

        delta_rotation = (
            rotation @ self.R_panda_home.T
        )

        target_position = (
            self.p_robot_home
            + self.A @ delta_position
        )

        target_rotation = (
            self.A
            @ delta_rotation
            @ self.A.T
            @ self.R_robot_home
        )

        return target_position, target_rotation

    def robot_pose_to_panda(self, position, rotation):

        delta_position = (
            position - self.p_robot_home
        )

        delta_rotation = (
            rotation @ self.R_robot_home.T
        )

        target_position = (
            self.p_panda_home
            + self.A.T @ delta_position
        )

        target_rotation = (
            self.A.T
            @ delta_rotation
            @ self.A
            @ self.R_panda_home
        )

        return target_position, target_rotation

    def panda_to_robot(self, q_panda, q_initial=None):

        position, rotation = self.panda.forward(q_panda)

        target_position, target_rotation = (
            self.panda_pose_to_robot(position, rotation)
        )

        result = solve_ik(
            self.robot,
            target_position,
            target_rotation,
            q_initial=q_initial
        )

        result.target_position = target_position.copy()
        result.target_rotation = target_rotation.copy()
        return result

    def robot_to_panda(self, q_robot, q_initial=None, **ik_options):

        position, rotation = self.robot.forward(q_robot)

        target_position, target_rotation = (
            self.robot_pose_to_panda(position, rotation)
        )

        return solve_ik(
            self.panda,
            target_position,
            target_rotation,
            q_initial=q_initial, **ik_options
        )

    def robot_gripper_to_droid(self, joint_position):

        gripper = self.robot.profile["gripper"]

        opened = gripper["open_position"]
        closed = gripper["closed_position"]

        return float(np.clip(
            (joint_position - opened) / (closed - opened),
            0.0, 1.0
        ))

    def droid_gripper_to_robot(self, closedness):

        gripper = self.robot.profile["gripper"]

        opened = gripper["open_position"]
        closed = gripper["closed_position"]

        return opened + closedness * (closed - opened)

    # Preserve the week-one API for existing scripts and notebooks.
    @property
    def tidybot(self):
        return self.robot

    panda_pose_to_tidybot = panda_pose_to_robot
    tidybot_pose_to_panda = robot_pose_to_panda
    panda_to_tidybot = panda_to_robot
    tidybot_gripper_to_droid = robot_gripper_to_droid
    droid_gripper_to_tidybot = droid_gripper_to_robot

    def tidybot_to_panda(self, q_tidybot, q_initial=None):
        return self.robot_to_panda(q_tidybot, q_initial)

    def project_action(self, q_panda, q_robot, action, *, strict=False, hold=False):
        """Integrate once. A gripper-only command can preserve measured arm joints."""
        if strict and action.was_clipped:
            raise ValueError("Policy action outside the DROID range")
        q_next = integrate_action(q_panda, action, self.panda.q_min, self.panda.q_max)
        ik = None if hold and not np.any(action.delta_q) else self.panda_to_robot(
            q_next, q_initial=q_robot
        )
        return q_next, ik

    def step(
        self,
        q_panda,
        q_tidybot,
        raw_action,
        binary_gripper=True
    ):

        # Декодирование выхода модели
        action = decode_action(
            raw_action,
            binary_gripper=binary_gripper
        )

        q_panda_new, result = self.project_action(q_panda, q_tidybot, action)

        if not result.success:

            return RetargetStep(
                False,
                None,
                None,
                None,
                None,
                result,
                action.was_clipped
            )

        # Преобразование положения захвата
        gripper_target = self.droid_gripper_to_robot(
            action.gripper
        )

        return RetargetStep(
            True,
            q_panda_new,
            result.q,
            action.gripper,
            gripper_target,
            result,
            action.was_clipped
        )
