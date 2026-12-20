import numpy as np
import pytest

from kinematics.droid_actions import (
    decode_action,
    decode_chunk,
    integrate_action
)


def test_decode_motion():

    action = decode_action([
        0.1, -0.5, 1.0, 0.0,
        0.2, 0.0, -0.1, 0.8
    ])

    np.testing.assert_allclose(
        action.delta_q,
        [0.02, -0.1, 0.2, 0, 0.04, 0, -0.02]
    )

    assert action.gripper == 1.0
    assert not action.was_clipped


def test_clipping():

    action = decode_action([
        1.5, -2.0, 0, 0, 0, 0, 0, 1.2
    ])

    np.testing.assert_allclose(
        action.delta_q,
        [0.2, -0.2, 0, 0, 0, 0, 0]
    )

    assert action.gripper == 1.0
    assert action.was_clipped


@pytest.mark.parametrize("value, expected", [
    (0.0, 0.0),
    (0.5, 0.0),
    (0.8, 1.0)
])
def test_binary_gripper(value, expected):

    action = decode_action(
        [0.0] * 7 + [value]
    )

    assert action.gripper == expected


def test_continuous_gripper():

    action = decode_action(
        [0.0] * 7 + [0.35],
        binary_gripper=False
    )

    assert action.gripper == 0.35


def test_invalid_action():

    with pytest.raises(ValueError):
        decode_action([0, 0, 0])

    with pytest.raises(ValueError):
        decode_action([np.nan] * 8)


def test_chunk_integration():

    actions = np.zeros((15, 8))
    actions[:, 0] = 0.1

    chunk = decode_chunk(
        actions,
        expected_horizon=15
    )

    q = np.zeros(7)

    q_min = np.full(7, -1.0)
    q_max = np.full(7, 1.0)

    for action in chunk:
        q = integrate_action(
            q, action, q_min, q_max
        )

    np.testing.assert_allclose(
        q,
        [0.3, 0, 0, 0, 0, 0, 0]
    )


def test_invalid_chunk():

    with pytest.raises(ValueError):
        decode_chunk(np.zeros((15, 7)))

    with pytest.raises(ValueError):
        decode_chunk(
            np.zeros((10, 8)),
            expected_horizon=15
        )


def test_joint_limit_rejection():

    q = np.array([0.95, 0, 0, 0, 0, 0, 0])

    q_min = np.full(7, -1.0)
    q_max = np.full(7, 1.0)

    action = decode_action([
        1.0, 0, 0, 0, 0, 0, 0, 0
    ])

    with pytest.raises(ValueError):
        integrate_action(
            q, action, q_min, q_max
        )