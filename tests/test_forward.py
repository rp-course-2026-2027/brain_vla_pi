import numpy as np
import pytest

from scipy.spatial.transform import Rotation
from kinematics.forward import RobotKinematics


@pytest.fixture(
    scope="module",
    params=["panda.yaml", "tidybot.yaml"]
)
def robot(request):
    return RobotKinematics(request.param)


def test_home_position(robot):

    expected = {
        "Panda": [0.554499478, 0.0, 0.521102429],
        "TidyBot": [0.57666519, 0.00135010, 0.76872431]
    }

    p, R = robot.forward(robot.q_home)

    np.testing.assert_allclose(
        p,
        expected[robot.profile["name"]],
        atol=1e-6,
        rtol=0
    )

    # Проверяем корректность матрицы вращения
    np.testing.assert_allclose(
        R.T @ R,
        np.eye(3),
        atol=1e-8
    )

    assert np.isclose(np.linalg.det(R), 1.0)


def test_first_joint_rotation(robot):

    q_initial = robot.q_home.copy()

    p_initial, R_initial = robot.forward(q_initial)

    joint_id = robot.joint_ids[0]

    # Ось и точка вращения первого сустава
    base_position = robot.data.xpos[robot.base_id].copy()

    base_rotation = robot.data.xmat[
        robot.base_id
    ].reshape(3, 3).copy()

    axis = base_rotation.T @ robot.data.xaxis[joint_id]

    anchor = base_rotation.T @ (
        robot.data.xanchor[joint_id] - base_position
    )

    angle = 0.1

    # Аналитическое вычисление поворота
    D = Rotation.from_rotvec(axis * angle).as_matrix()

    p_expected = anchor + D @ (p_initial - anchor)
    R_expected = D @ R_initial

    # Вычисление через наш модуль FK
    q_new = q_initial.copy()
    q_new[0] += angle

    p_actual, R_actual = robot.forward(q_new)

    np.testing.assert_allclose(
        p_actual, p_expected, atol=1e-8, rtol=0
    )

    np.testing.assert_allclose(
        R_actual, R_expected, atol=1e-8, rtol=0
    )


def test_reproducibility(robot):

    p_initial, R_initial = robot.forward(robot.q_home)

    q = robot.q_home.copy()
    q[0] += 0.1

    robot.forward(q)

    p_final, R_final = robot.forward(robot.q_home)

    np.testing.assert_allclose(
        p_initial, p_final, atol=1e-8
    )

    np.testing.assert_allclose(
        R_initial, R_final, atol=1e-8
    )


def test_joint_limits():

    robot = RobotKinematics("panda.yaml")

    q = robot.q_home.copy()
    q[3] = 0.0

    with pytest.raises(ValueError):
        robot.forward(q)


def test_invalid_input(robot):

    with pytest.raises(ValueError):
        robot.forward([0, 0, 0])

    q = robot.q_home.copy()
    q[0] = np.nan

    with pytest.raises(ValueError):
        robot.forward(q)