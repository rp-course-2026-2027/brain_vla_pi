import numpy as np
import pytest

from scipy.spatial.transform import Rotation

from kinematics.forward import RobotKinematics
from kinematics.retargeting import MotionRetargeter

from kinematics.validation import CASES, run_case


@pytest.fixture(scope="module")
def retargeter():

    return MotionRetargeter(
        RobotKinematics("panda.yaml"),
        RobotKinematics("tidybot.yaml")
    )


@pytest.mark.parametrize(
    "name, action, binary, expected_gripper",
    CASES,
    ids=[case[0] for case in CASES]
)
def test_retargeting_cases(
    retargeter,
    name,
    action,
    binary,
    expected_gripper
):

    row = run_case(
        retargeter,
        name,
        action,
        binary,
        expected_gripper
    )

    assert row["success"], row["reason"]

    assert row["position_error_m"] <= 1e-4
    assert row["rotation_error_rad"] <= 1e-3

    assert row["actual_gripper"] == expected_gripper

    assert np.isclose(
        row["gripper_joint_target"],
        expected_gripper * 0.8
    )

    assert row["reverse_success"]

    assert row["reverse_position_error_m"] <= 1e-4
    assert row["reverse_rotation_error_rad"] <= 1e-3


def test_action_sequence(retargeter):

    panda = retargeter.panda
    tidybot = retargeter.tidybot

    q_panda = panda.q_home.copy()
    q_tidybot = tidybot.q_home.copy()

    p_p0, R_p0 = panda.forward(q_panda)
    p_t0, R_t0 = tidybot.forward(q_tidybot)

    # Три последовательных действия
    for _ in range(3):

        result = retargeter.step(
            q_panda,
            q_tidybot,
            [0.1, 0, 0, 0, 0, 0, 0, 0]
        )

        assert result.success

        q_panda = result.q_panda
        q_tidybot = result.q_tidybot

    p_p, R_p = panda.forward(q_panda)
    p_t, R_t = tidybot.forward(q_tidybot)

    np.testing.assert_allclose(
        p_p - p_p0,
        p_t - p_t0,
        atol=1e-4,
        rtol=0
    )

    orientation_error = Rotation.from_matrix(
        (R_p @ R_p0.T) @ (R_t @ R_t0.T).T
    ).magnitude()

    assert orientation_error <= 1e-3


def test_reject_joint_limit(retargeter):

    q_panda = retargeter.panda.q_home.copy()
    q_panda[0] = retargeter.panda.q_max[0] - 0.01

    with pytest.raises(ValueError):

        retargeter.step(
            q_panda,
            retargeter.tidybot.q_home,
            [1, 0, 0, 0, 0, 0, 0, 0]
        )


def test_frame_roundtrip(retargeter):

    A = Rotation.from_rotvec(
        [0, 0, 0.3]
    ).as_matrix()

    aligned = MotionRetargeter(
        retargeter.panda,
        retargeter.tidybot,
        base_rotation=A
    )

    q = aligned.panda.q_home.copy()
    q[0] += 0.1

    p_original, R_original = aligned.panda.forward(q)

    p_target, R_target = aligned.panda_pose_to_tidybot(
        p_original, R_original
    )

    p_restored, R_restored = aligned.tidybot_pose_to_panda(
        p_target, R_target
    )

    np.testing.assert_allclose(
        p_original, p_restored, atol=1e-8
    )

    np.testing.assert_allclose(
        R_original, R_restored, atol=1e-8
    )