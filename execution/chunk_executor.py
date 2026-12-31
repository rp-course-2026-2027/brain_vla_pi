from dataclasses import dataclass
from typing import Callable

import numpy as np

from kinematics.droid_actions import (
    ACTION_HORIZON,
    decode_chunk,
)
from kinematics.inverse import IKResult
from kinematics.retargeting import MotionRetargeter
from vla.contracts import validate_response


@dataclass
class RobotCommand:
    """Одна допустимая команда манипулятора."""

    index: int
    q_panda: np.ndarray
    q_robot: np.ndarray
    gripper_closedness: float
    gripper_target: float
    ik: IKResult | None = None


@dataclass
class ChunkResult:
    """Результат обработки пакета действий."""

    success: bool
    reason: str

    commands: list[RobotCommand]

    rejected_index: int | None
    dropped_count: int

    final_q_panda: np.ndarray
    final_q_robot: np.ndarray

    @property
    def accepted_count(self) -> int:
        return len(self.commands)


class ChunkExecutor:
    """Последовательная обработка пакета действий DROID."""

    def __init__(self, retargeter: MotionRetargeter):

        self.retargeter = retargeter

    def execute(
        self,
        action_chunk,
        q_panda,
        q_robot,
        on_command: Callable[[RobotCommand], None] | None = None,
        *,
        trace=None,
        max_steps: int = ACTION_HORIZON,
    ) -> ChunkResult:
        """Validate all 15 actions, then execute only the requested leading steps."""
        if type(max_steps) is not int or not 1 <= max_steps <= ACTION_HORIZON:
            raise ValueError("max_steps must be an integer within the action horizon")

        q_panda = np.asarray(q_panda, dtype=float).copy()
        q_robot = np.asarray(q_robot, dtype=float).copy()

        commands = []
        if trace is not None:
            trace.start(action_chunk)

        # Проверяем весь входной пакет до начала исполнения.
        try:
            response = validate_response({
                "actions": action_chunk
            })

            actions = decode_chunk(
                response["actions"],
                expected_horizon=ACTION_HORIZON,
            )

        except ValueError as error:
            if trace is not None:
                trace.invalid(str(error))
            return ChunkResult(
                success=False,
                reason=f"invalid_packet: {error}",
                commands=[],
                rejected_index=None,
                dropped_count=0,
                final_q_panda=q_panda,
                final_q_robot=q_robot,
            )

        # Последовательно обрабатываем действия.
        for index, action in enumerate(actions[:max_steps]):

            try:
                q_panda_next, ik_result = (
                    self.retargeter.project_action(
                        q_panda,
                        q_robot,
                        action,
                        strict=True,
                        hold=True,
                    )
                )

            except ValueError as error:
                if trace is not None:
                    trace.reject(index, f"invalid_action: {error}", None, None)
                return ChunkResult(
                    success=False,
                    reason=f"invalid_action: {error}",
                    commands=commands,
                    rejected_index=index,
                    dropped_count=ACTION_HORIZON - index - 1,
                    final_q_panda=q_panda,
                    final_q_robot=q_robot,
                )

            # Проверяем результат обратной кинематики.
            if ik_result is not None:

                if not ik_result.success:
                    if trace is not None:
                        trace.reject(index, f"ik_failed: {ik_result.reason}", q_panda_next, ik_result)
                    return ChunkResult(
                        success=False,
                        reason=f"ik_failed: {ik_result.reason}",
                        commands=commands,
                        rejected_index=index,
                        dropped_count=ACTION_HORIZON - index - 1,
                        final_q_panda=q_panda,
                        final_q_robot=q_robot,
                    )

                q_robot_next = np.asarray(
                    ik_result.q,
                    dtype=float,
                ).copy()

            else:
                # Команда изменяет только захват.
                q_robot_next = q_robot.copy()

            # Дополнительная проверка пределов TidyBot.
            robot = self.retargeter.robot

            if (
                not np.all(np.isfinite(q_robot_next))
                or np.any(q_robot_next < robot.q_min)
                or np.any(q_robot_next > robot.q_max)
            ):
                if trace is not None:
                    trace.reject(index, "robot_joint_limit", q_panda_next, ik_result)
                return ChunkResult(
                    success=False,
                    reason="robot_joint_limit",
                    commands=commands,
                    rejected_index=index,
                    dropped_count=ACTION_HORIZON - index - 1,
                    final_q_panda=q_panda,
                    final_q_robot=q_robot,
                )

            # Преобразуем команду захвата.
            gripper_target = (
                self.retargeter.droid_gripper_to_robot(
                    action.gripper
                )
            )

            command = RobotCommand(
                index=index,
                q_panda=q_panda_next.copy(),
                q_robot=q_robot_next.copy(),
                gripper_closedness=float(action.gripper),
                gripper_target=float(gripper_target),
                ik=ik_result,
            )

            if on_command is not None:
                on_command(command)

            if trace is not None:
                trace.accept(command, ik_result, on_command is not None)
            commands.append(command)

            # Обновляем расчётное состояние только после
            # успешной обработки текущего действия.
            q_panda = q_panda_next.copy()
            q_robot = q_robot_next.copy()

        if trace is not None:
            for index in range(max_steps, ACTION_HORIZON):
                trace.write(index, "dropped", "short_horizon")

        return ChunkResult(
            success=True,
            reason="completed" if max_steps == ACTION_HORIZON else "short_horizon",
            commands=commands,
            rejected_index=None,
            dropped_count=ACTION_HORIZON - max_steps,
            final_q_panda=q_panda,
            final_q_robot=q_robot,
        )
