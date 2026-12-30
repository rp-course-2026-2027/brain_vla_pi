from pathlib import Path

import mujoco
import numpy as np

from execution.chunk_executor import RobotCommand


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_PATH = (
    ROOT
    / "external"
    / "mujoco_menagerie"
    / "stanford_tidybot"
    / "scene.xml"
)


class TidyBotController:
    """Физический контроллер TidyBot в MuJoCo."""

    ARM_JOINT_NAMES = [
        f"joint_{i}" for i in range(1, 8)
    ]

    BASE_JOINT_NAMES = [
        "joint_x",
        "joint_y",
        "joint_th",
    ]

    GRIPPER_ACTUATOR = "fingers_actuator"

    def __init__(self, model_path=DEFAULT_MODEL_PATH):

        self.model = mujoco.MjModel.from_xml_path(
            str(model_path)
        )

        self.data = mujoco.MjData(self.model)

        self.timestep = float(
            self.model.opt.timestep
        )

        # Определяем приводы по именам.
        self.arm_actuator_ids = np.array([
            self.model.actuator(name).id
            for name in self.ARM_JOINT_NAMES
        ])

        self.base_actuator_ids = np.array([
            self.model.actuator(name).id
            for name in self.BASE_JOINT_NAMES
        ])

        self.gripper_actuator_id = (
            self.model.actuator(
                self.GRIPPER_ACTUATOR
            ).id
        )

        # Определяем суставы руки.
        self.arm_joint_ids = np.array([
            self.model.joint(name).id
            for name in self.ARM_JOINT_NAMES
        ])

        self.arm_qpos_indices = (
            self.model.jnt_qposadr[
                self.arm_joint_ids
            ].copy()
        )

        # Получаем ограничения суставов.
        limited = self.model.jnt_limited[
            self.arm_joint_ids
        ].astype(bool)

        joint_ranges = self.model.jnt_range[
            self.arm_joint_ids
        ]

        self.q_min = np.where(
            limited,
            joint_ranges[:, 0],
            -np.inf,
        )

        self.q_max = np.where(
            limited,
            joint_ranges[:, 1],
            np.inf,
        )

        # Учитываем ограничения приводов.
        ctrl_limited = self.model.actuator_ctrllimited[
            self.arm_actuator_ids
        ].astype(bool)

        ctrl_ranges = self.model.actuator_ctrlrange[
            self.arm_actuator_ids
        ]

        self.q_min = np.maximum(
            self.q_min,
            np.where(
                ctrl_limited,
                ctrl_ranges[:, 0],
                -np.inf,
            ),
        )

        self.q_max = np.minimum(
            self.q_max,
            np.where(
                ctrl_limited,
                ctrl_ranges[:, 1],
                np.inf,
            ),
        )

        # Диапазон управляющего сигнала захвата.
        self.gripper_min, self.gripper_max = (
            self.model.actuator_ctrlrange[
                self.gripper_actuator_id
            ].copy()
        )

        self.home_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_KEY,
            "home",
        )

        if self.home_id < 0:
            raise RuntimeError(
                "Home keyframe not found"
            )

        self.reset()

    def reset(self):
        """Возврат робота в домашнюю конфигурацию."""

        mujoco.mj_resetDataKeyframe(
            self.model,
            self.data,
            self.home_id,
        )

        mujoco.mj_forward(
            self.model,
            self.data,
        )

        self.base_target = self.data.ctrl[
            self.base_actuator_ids
        ].copy()

    def get_arm_positions(self):
        """Фактические положения суставов руки."""

        return self.data.qpos[
            self.arm_qpos_indices
        ].copy()

    def get_arm_targets(self):
        """Последние целевые положения суставов руки."""

        return self.data.ctrl[
            self.arm_actuator_ids
        ].copy()

    def get_gripper_target(self):
        """Последняя нормализованная команда захвата."""

        control = float(
            self.data.ctrl[
                self.gripper_actuator_id
            ]
        )

        return (
            (control - self.gripper_min)
            / (self.gripper_max - self.gripper_min)
        )

    def get_tcp_position(self):
        """Фактическое положение TCP в мировых координатах."""

        return self.data.site(
            "pinch_site"
        ).xpos.copy()

    def get_gripper_position(self):
        """Фактическое положение ведущего сустава захвата."""

        return float(
            self.data.joint(
                "right_driver_joint"
            ).qpos[0]
        )

    def set_targets(
        self,
        q_robot,
        gripper_closedness,
    ):
        """Установка целей приводов."""

        q_robot = np.asarray(
            q_robot,
            dtype=float,
        )

        if q_robot.shape != (7,):
            raise ValueError(
                "Expected seven arm joints"
            )

        if not np.all(np.isfinite(q_robot)):
            raise ValueError(
                "Non-finite joint positions"
            )

        if (
            np.any(q_robot < self.q_min)
            or np.any(q_robot > self.q_max)
        ):
            raise ValueError(
                "Arm joint limit exceeded"
            )

        if not (
            0.0 <= gripper_closedness <= 1.0
        ):
            raise ValueError(
                "Invalid gripper closedness"
            )

        gripper_control = (
            self.gripper_min
            + gripper_closedness
            * (self.gripper_max - self.gripper_min)
        )

        # Удерживаем мобильную базу.
        self.data.ctrl[
            self.base_actuator_ids
        ] = self.base_target

        # Передаём целевые углы руки.
        self.data.ctrl[
            self.arm_actuator_ids
        ] = q_robot

        # Управляем захватом.
        self.data.ctrl[
            self.gripper_actuator_id
        ] = gripper_control

    def apply_command(
        self,
        command: RobotCommand,
    ):
        """Передача команды от ChunkExecutor."""

        self.set_targets(
            command.q_robot,
            command.gripper_closedness,
        )

    def step(self, steps=1):
        """Выполнение физических шагов MuJoCo."""

        if not isinstance(steps, int) or steps < 1:
            raise ValueError(
                "Expected positive number of steps"
            )

        mujoco.mj_step(
            self.model,
            self.data,
            nstep=steps,
        )

        mujoco.mj_forward(
            self.model,
            self.data,
        )

    def simulate(self, duration):
        """Симуляция заданного интервала времени."""

        if not np.isfinite(duration) or duration <= 0:
            raise ValueError(
                "Invalid simulation duration"
            )

        steps = max(
            1,
            round(duration / self.timestep),
        )

        self.step(steps)