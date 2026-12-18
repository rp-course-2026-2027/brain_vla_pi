import numpy as np
import pytest

from scipy.spatial.transform import Rotation
from kinematics.forward import RobotKinematics


@pytest.mark.parametrize(
    "profile", ["panda.yaml", "tidybot.yaml"]
)
def test_jacobian(profile):

    robot = RobotKinematics(profile)

    q = robot.q_home.copy()

    # Аналитический якобиан MuJoCo
    J = robot.jacobian(q)

    assert J.shape == (6, 7)

    # Численный якобиан
    J_numeric = np.zeros((6, 7))

    h = 1e-6

    for i in range(7):

        q_plus = q.copy()
        q_minus = q.copy()

        q_plus[i] += h
        q_minus[i] -= h

        p_plus, R_plus = robot.forward(q_plus)
        p_minus, R_minus = robot.forward(q_minus)

        # Линейная часть
        J_numeric[:3, i] = (
            p_plus - p_minus
        ) / (2 * h)

        # Угловая часть в системе основания
        relative_rotation = R_plus @ R_minus.T

        J_numeric[3:, i] = Rotation.from_matrix(
            relative_rotation
        ).as_rotvec() / (2 * h)

    error = np.max(np.abs(J - J_numeric))

    print("\nRobot:", robot.profile["name"])
    print("Jacobian:\n", J)
    print("Maximum error:", error)
    print("Matrix rank:", np.linalg.matrix_rank(J))

    np.testing.assert_allclose(
        J,
        J_numeric,
        atol=1e-6,
        rtol=0
    )