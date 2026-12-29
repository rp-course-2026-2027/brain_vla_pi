from unittest.mock import patch

import numpy as np

from execution.chunk_executor import ChunkExecutor
from execution.tidybot_controller import TidyBotController

from kinematics.forward import RobotKinematics
from kinematics.retargeting import MotionRetargeter

from kinematics.droid_actions import (
    ACTION_HORIZON,
    ACTION_DIM,
)


np.set_printoptions(
    precision=6,
    suppress=True,
)


FAILURE_INDEX = 5

ACTION_DURATION = 0.2


def main():

    print("=" * 70)
    print("UNREACHABLE TARGET EXPERIMENT")
    print("=" * 70)

    panda = RobotKinematics("panda.yaml")

    tidybot = RobotKinematics("tidybot.yaml")

    retargeter = MotionRetargeter(
        panda,
        robot=tidybot,
    )

    executor = ChunkExecutor(retargeter)

    controller = TidyBotController()

    controller.simulate(2.0)

    initial_tcp = controller.get_tcp_position()

    print("\nInitial TCP:", initial_tcp)

    # Формируем корректный пакет действий.
    actions = np.zeros(
        (ACTION_HORIZON, ACTION_DIM),
        dtype=np.float32,
    )

    actions[:, 0] = 0.05

    # После пятого действия захват
    # должен был бы закрыться.
    actions[FAILURE_INDEX:, 7] = 1.0

    sent_commands = []

    attempted_targets = []

    original_transform = (
        retargeter.panda_pose_to_robot
    )

    def inject_unreachable_target(
        position,
        rotation,
    ):

        target_position, target_rotation = (
            original_transform(
                position,
                rotation,
            )
        )

        index = len(attempted_targets)

        if index == FAILURE_INDEX:

            target_position = (
                target_position.copy()
            )

            target_position[0] += 10.0

            print("\nInjecting unreachable target")

            print("Action index:", index)

            print(
                "Unreachable TCP:",
                target_position,
            )

        attempted_targets.append(
            target_position.copy()
        )

        return (
            target_position,
            target_rotation,
        )

    def on_command(command):

        controller.apply_command(
            command
        )

        controller.simulate(
            ACTION_DURATION
        )

        sent_commands.append(command)

        print(
            f"Executed action {command.index + 1}"
        )

    # Изменяем только формируемую целевую позу.
    # Настоящий алгоритм IK остаётся без изменений.
    with patch.object(
        retargeter,
        "panda_pose_to_robot",
        side_effect=inject_unreachable_target,
    ):

        result = executor.execute(
            action_chunk=actions,
            q_panda=panda.q_home,
            q_robot=controller.get_arm_targets(),
            on_command=on_command,
        )

    print("\n" + "=" * 70)
    print("REJECTION RESULTS")
    print("=" * 70)

    print("Success:", result.success)

    print("Reason:", result.reason)

    print(
        "Accepted:",
        result.accepted_count,
    )

    print(
        "Rejected index:",
        result.rejected_index,
    )

    print(
        "Dropped:",
        result.dropped_count,
    )

    print(
        "Attempted targets:",
        len(attempted_targets),
    )

    print(
        "Sent commands:",
        len(sent_commands),
    )

    print(
        "Gripper control:",
        controller.data.ctrl[
            controller.gripper_actuator_id
        ],
    )

    # Проверяем реакцию исполнителя.
    assert not result.success

    assert result.reason.startswith(
        "ik_failed:"
    )

    assert result.accepted_count == 5

    assert result.rejected_index == 5

    assert result.dropped_count == 9

    assert len(sent_commands) == 5

    assert len(attempted_targets) == 6

    assert [
        command.index
        for command in sent_commands
    ] == [0, 1, 2, 3, 4]

    # Проверяем сохранение последней
    # допустимой команды.
    last_command = sent_commands[-1]

    np.testing.assert_allclose(
        controller.get_arm_targets(),
        last_command.q_robot,
    )

    np.testing.assert_allclose(
        result.final_q_robot,
        last_command.q_robot,
    )

    np.testing.assert_allclose(
        result.final_q_panda,
        last_command.q_panda,
    )

    # Команда закрытия захвата не должна
    # попасть на приводы.
    assert np.isclose(
        controller.get_gripper_target(),
        0.0,
    )

    print("\nRejection checks: PASSED")

    # Даём роботу завершить последнее
    # допустимое движение.
    controller.simulate(1.0)

    tcp_before_hold = (
        controller.get_tcp_position()
    )

    targets_before_hold = (
        controller.get_arm_targets()
    )

    # Проверяем удержание после отказа.
    controller.simulate(3.0)

    tcp_after_hold = (
        controller.get_tcp_position()
    )

    hold_drift = np.linalg.norm(
        tcp_after_hold - tcp_before_hold
    ) * 1000

    print("\n" + "=" * 70)
    print("HOLD AFTER REJECTION")
    print("=" * 70)

    print(
        "TCP before hold:",
        tcp_before_hold,
    )

    print(
        "TCP after hold:",
        tcp_after_hold,
    )

    print(
        "Hold drift (mm):",
        hold_drift,
    )

    np.testing.assert_allclose(
        controller.get_arm_targets(),
        targets_before_hold,
    )

    assert hold_drift < 0.1

    print("Hold checks: PASSED")

    # Проверяем обработку нового пакета.
    print("\n" + "=" * 70)
    print("RECOVERY TEST")
    print("=" * 70)

    recovery_actions = np.zeros(
        (ACTION_HORIZON, ACTION_DIM),
        dtype=np.float32,
    )

    recovery_actions[:, 0] = -0.02

    recovery_commands = []

    def on_recovery_command(command):

        controller.apply_command(command)

        controller.simulate(
            ACTION_DURATION
        )

        recovery_commands.append(command)

    recovery = executor.execute(
        action_chunk=recovery_actions,
        q_panda=result.final_q_panda,
        q_robot=controller.get_arm_targets(),
        on_command=on_recovery_command,
    )

    controller.simulate(0.5)

    final_tcp = controller.get_tcp_position()

    recovery_motion = np.linalg.norm(
        final_tcp - tcp_after_hold
    ) * 1000

    print("Success:", recovery.success)

    print("Reason:", recovery.reason)

    print(
        "Accepted:",
        recovery.accepted_count,
    )

    print(
        "Dropped:",
        recovery.dropped_count,
    )

    print(
        "Recovery motion (mm):",
        recovery_motion,
    )

    assert recovery.success

    assert recovery.accepted_count == ACTION_HORIZON

    assert recovery.dropped_count == 0

    assert len(recovery_commands) == ACTION_HORIZON

    assert recovery_motion > 1.0

    print("\nRecovery checks: PASSED")

    print("\n" + "=" * 70)
    print("ALL EXPERIMENTS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()