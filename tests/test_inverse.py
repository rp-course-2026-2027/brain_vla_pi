import numpy as np
import pytest

from scipy.spatial.transform import Rotation
from kinematics.forward import RobotKinematics
from kinematics.inverse import solve_ik


@pytest.fixture(
    scope="module",
    params=["panda.yaml", "tidybot.yaml"]
)
def robot(request):
    return RobotKinematics(request.param)


def check_solution(robot, result, target_position, target_rotation):

    assert result.success, result.reason

    p_actual, R_actual = robot.forward(result.q)

    position_error = np.linalg.norm(
        target_position - p_actual
    )

    rotation_error = Rotation.from_matrix(
        target_rotation @ R_actual.T
    ).magnitude()

    assert position_error <= 1e-4
    assert rotation_error <= 1e-3

    assert np.all(result.q >= robot.q_min)
    assert np.all(result.q <= robot.q_max)


def test_home_pose(robot):

    p, R = robot.forward(robot.q_home)

    result = solve_ik(robot, p, R)

    check_solution(robot, result, p, R)

    assert result.iterations == 0


@pytest.mark.parametrize("displacement", [
    [0.03, 0.0, 0.0],
    [0.0, 0.02, 0.0],
    [0.0, 0.0, 0.02]
])
def test_translation(robot, displacement):

    p_initial, R_initial = robot.forward(robot.q_home)

    p_target = p_initial + np.array(displacement)

    result = solve_ik(
        robot,
        p_target,
        R_initial
    )

    check_solution(
        robot,
        result,
        p_target,
        R_initial
    )


def test_rotation(robot):

    p_initial, R_initial = robot.forward(robot.q_home)

    # Поворот захвата вокруг Z основания на 0.05 рад
    delta = Rotation.from_rotvec(
        [0.0, 0.0, 0.05]
    ).as_matrix()

    R_target = delta @ R_initial

    result = solve_ik(
        robot,
        p_initial,
        R_target
    )

    check_solution(
        robot,
        result,
        p_initial,
        R_target
    )


def test_known_pose(robot):

    # Создаём заведомо достижимую конфигурацию
    q_target = robot.q_home + np.array([
        0.08, -0.06, 0.04, 0.05,
        -0.03, 0.04, -0.05
    ])

    p_target, R_target = robot.forward(q_target)

    result = solve_ik(
        robot,
        p_target,
        R_target
    )

    check_solution(
        robot,
        result,
        p_target,
        R_target
    )


def test_unreachable_pose(robot):

    _, R_initial = robot.forward(robot.q_home)

    # Точка далеко за пределами рабочей области
    p_target = np.array([10.0, 10.0, 10.0])

    result = solve_ik(
        robot,
        p_target,
        R_initial,
        max_iterations=25
    )

    assert not result.success

    assert np.all(np.isfinite(result.q))
    assert np.all(result.q >= robot.q_min)
    assert np.all(result.q <= robot.q_max)