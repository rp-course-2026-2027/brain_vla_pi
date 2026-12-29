from types import SimpleNamespace

import numpy as np
import pytest

from execution.chunk_executor import ChunkExecutor
from kinematics.forward import RobotKinematics
from kinematics.retargeting import MotionRetargeter
from kinematics.droid_actions import (
    ACTION_HORIZON,
    ACTION_DIM,
)


@pytest.fixture
def executor():

    panda = RobotKinematics("panda.yaml")
    tidybot = RobotKinematics("tidybot.yaml")

    retargeter = MotionRetargeter(
        panda,
        robot=tidybot,
    )

    return ChunkExecutor(retargeter)


@pytest.fixture
def actions():

    return np.zeros(
        (ACTION_HORIZON, ACTION_DIM),
        dtype=float,
    )


def execute(executor, actions, callback=None):

    return executor.execute(
        actions,
        executor.retargeter.panda.q_home,
        executor.retargeter.robot.q_home,
        on_command=callback,
    )


def test_hold_position(executor, actions):

    result = execute(executor, actions)

    assert result.success
    assert result.reason == "completed"
    assert result.accepted_count == ACTION_HORIZON
    assert result.rejected_index is None
    assert result.dropped_count == 0

    np.testing.assert_allclose(
        result.final_q_robot,
        executor.retargeter.robot.q_home,
    )


def test_arm_motion(executor, actions):

    actions[:, 0] = 0.1

    result = execute(executor, actions)

    assert result.success
    assert result.accepted_count == ACTION_HORIZON

    robot = executor.retargeter.robot

    initial_position, _ = robot.forward(
        robot.q_home
    )

    final_position, _ = robot.forward(
        result.final_q_robot
    )

    displacement = np.linalg.norm(
        final_position - initial_position
    )

    assert displacement > 0.001


def test_gripper_close(executor, actions):

    actions[:, 7] = 1.0

    result = execute(executor, actions)

    assert result.success
    assert result.accepted_count == ACTION_HORIZON

    np.testing.assert_allclose(
        result.final_q_robot,
        executor.retargeter.robot.q_home,
    )

    for command in result.commands:

        assert command.gripper_closedness == pytest.approx(1.0)

        assert command.gripper_target == pytest.approx(0.8)


def test_invalid_shape(executor):

    actions = np.zeros((10, 8))

    result = execute(executor, actions)

    assert not result.success
    assert result.reason.startswith("invalid_packet")
    assert result.accepted_count == 0
    assert result.rejected_index is None


def test_invalid_action_range(executor, actions):

    actions[5, 0] = 1.5

    result = execute(executor, actions)

    assert not result.success
    assert result.reason.startswith("invalid_packet")
    assert result.accepted_count == 0


def test_ik_failure_drops_remaining_chunk(
    executor,
    actions,
    monkeypatch,
):

    actions[:, 0] = 0.05

    retargeter = executor.retargeter

    original_project_action = retargeter.project_action

    calls = []

    def failing_project_action(
        q_panda,
        q_robot,
        action,
        **kwargs,
    ):

        index = len(calls)
        calls.append(index)

        # Искусственно моделируем отказ IK
        # на шестом действии.
        if index == 5:

            failed_ik = SimpleNamespace(
                success=False,
                reason="unreachable_target",
            )

            return q_panda.copy(), failed_ik

        return original_project_action(
            q_panda,
            q_robot,
            action,
            **kwargs,
        )

    monkeypatch.setattr(
        retargeter,
        "project_action",
        failing_project_action,
    )

    sent_commands = []

    result = execute(
        executor,
        actions,
        callback=sent_commands.append,
    )

    assert not result.success

    assert result.reason == (
        "ik_failed: unreachable_target"
    )

    assert result.accepted_count == 5
    assert result.rejected_index == 5
    assert result.dropped_count == 9

    # После отказа вычисления прекращаются.
    assert len(calls) == 6

    # Исполнителю передано ровно пять команд.
    assert len(sent_commands) == 5

    # Сохраняется последнее допустимое состояние.
    np.testing.assert_allclose(
        result.final_q_robot,
        sent_commands[-1].q_robot,
    )

    np.testing.assert_allclose(
        result.final_q_panda,
        sent_commands[-1].q_panda,
    )


def test_robot_joint_limit(
    executor,
    actions,
    monkeypatch,
):

    retargeter = executor.retargeter

    robot = retargeter.robot

    invalid_q = robot.q_home.copy()

    # Второй сустав TidyBot имеет
    # ограниченный диапазон.
    invalid_q[1] = robot.q_max[1] + 0.5

    def invalid_project_action(
        q_panda,
        q_robot,
        action,
        **kwargs,
    ):

        fake_result = SimpleNamespace(
            success=True,
            q=invalid_q,
        )

        return q_panda.copy(), fake_result

    monkeypatch.setattr(
        retargeter,
        "project_action",
        invalid_project_action,
    )

    sent_commands = []

    result = execute(
        executor,
        actions,
        callback=sent_commands.append,
    )

    assert not result.success
    assert result.reason == "robot_joint_limit"

    assert result.accepted_count == 0
    assert result.rejected_index == 0
    assert result.dropped_count == 14

    assert len(sent_commands) == 0


def test_callback_order(executor, actions):

    received_indices = []

    def callback(command):

        received_indices.append(command.index)

    result = execute(
        executor,
        actions,
        callback=callback,
    )

    assert result.success

    assert received_indices == list(
        range(ACTION_HORIZON)
    )


def test_input_immutability(executor, actions):

    actions[:, 0] = 0.05

    q_panda = executor.retargeter.panda.q_home.copy()

    q_robot = executor.retargeter.robot.q_home.copy()

    original_panda = q_panda.copy()
    original_robot = q_robot.copy()
    original_actions = actions.copy()

    result = executor.execute(
        actions,
        q_panda,
        q_robot,
    )

    assert result.success

    np.testing.assert_array_equal(
        q_panda,
        original_panda,
    )

    np.testing.assert_array_equal(
        q_robot,
        original_robot,
    )

    np.testing.assert_array_equal(
        actions,
        original_actions,
    )