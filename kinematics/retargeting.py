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

    def __init__(self, panda, tidybot, base_rotation=None):

        self.panda = panda
        self.tidybot = tidybot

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

        self.p_tidybot_home, self.R_tidybot_home = (
            tidybot.forward(tidybot.q_home)
        )

    def panda_pose_to_tidybot(self, position, rotation):

        delta_position = (
            position - self.p_panda_home
        )

        delta_rotation = (
            rotation @ self.R_panda_home.T
        )

        target_position = (
            self.p_tidybot_home
            + self.A @ delta_position
        )

        target_rotation = (
            self.A
            @ delta_rotation
            @ self.A.T
            @ self.R_tidybot_home
        )

        return target_position, target_rotation

    def tidybot_pose_to_panda(self, position, rotation):

        delta_position = (
            position - self.p_tidybot_home
        )

        delta_rotation = (
            rotation @ self.R_tidybot_home.T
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

    def panda_to_tidybot(self, q_panda, q_initial=None):

        position, rotation = self.panda.forward(q_panda)

        target_position, target_rotation = (
            self.panda_pose_to_tidybot(position, rotation)
        )

        return solve_ik(
            self.tidybot,
            target_position,
            target_rotation,
            q_initial=q_initial
        )

    def tidybot_to_panda(self, q_tidybot, q_initial=None):

        position, rotation = self.tidybot.forward(q_tidybot)

        target_position, target_rotation = (
            self.tidybot_pose_to_panda(position, rotation)
        )

        return solve_ik(
            self.panda,
            target_position,
            target_rotation,
            q_initial=q_initial
        )

    def tidybot_gripper_to_droid(self, joint_position):

        gripper = self.tidybot.profile["gripper"]

        opened = gripper["open_position"]
        closed = gripper["closed_position"]

        return float(np.clip(
            (joint_position - opened) / (closed - opened),
            0.0, 1.0
        ))

    def droid_gripper_to_tidybot(self, closedness):

        gripper = self.tidybot.profile["gripper"]

        opened = gripper["open_position"]
        closed = gripper["closed_position"]

        return opened + closedness * (closed - opened)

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

        # Получаем новое состояние виртуальной Panda
        q_panda_new = integrate_action(
            q_panda,
            action,
            self.panda.q_min,
            self.panda.q_max
        )

        # Перенос движения на TidyBot
        result = self.panda_to_tidybot(
            q_panda_new,
            q_initial=q_tidybot
        )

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
        gripper_target = self.droid_gripper_to_tidybot(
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