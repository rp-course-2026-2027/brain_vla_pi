"""CPU-only tests with real WebSocket frames over a connected socket pair."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import socket

import msgpack
import numpy as np
import pytest
from websockets.server import ServerProtocol
from websockets.sync.client import unix_connect
from websockets.sync.server import ServerConnection

from kinematics.droid_actions import decode_chunk
from vla import create_policy
from vla.contracts import EXTERIOR, GRIPPER, JOINTS, WRIST, validate_response
from vla.observations import load_observation
from vla import openpi_client


@pytest.fixture(scope="module")
def obs():
    return load_observation("data/one_cube.npz")


def test_saved_observation(obs, tmp_path):
    assert obs[WRIST].shape == obs[EXTERIOR].shape == (224, 224, 3)
    assert obs[WRIST][:49].max() == 0
    assert obs[JOINTS].shape == (7,)
    assert obs["prompt"].startswith("Pick up")
    np.savez(tmp_path / "obs.npz", **obs)
    fixture = load_observation("data/droid_frame0.npz")
    for key in (WRIST, EXTERIOR, GRIPPER, JOINTS):
        np.testing.assert_allclose(fixture[key], obs[key], atol=1 if key in (WRIST, EXTERIOR) else 1e-5)
    policy = create_policy()
    first = policy.infer(obs)["actions"]
    assert first.dtype == np.float32 and first.shape == (15, 8)
    assert not first[:, :7].any()
    np.testing.assert_array_equal(first[:, 7], np.repeat(obs[GRIPPER], 15))
    np.testing.assert_array_equal(first, policy.infer(obs)["actions"])
    restored = load_observation(tmp_path / "obs.npz")
    np.testing.assert_array_equal(first, create_policy().infer(restored)["actions"])
    assert not any(a.was_clipped for a in decode_chunk(first, expected_horizon=15))


@pytest.mark.parametrize("key,value", [
    (JOINTS, np.zeros(5)), (JOINTS, np.full(7, np.nan)),
    (WRIST, np.zeros((224, 224, 3))), (EXTERIOR, None),
    (GRIPPER, np.array([1.1])), ("prompt", " "),
])
def test_invalid_observation(obs, key, value):
    with pytest.raises(ValueError):
        create_policy().infer({**obs, key: value})


@pytest.mark.parametrize("reply", [
    {}, {"actions": np.zeros((14, 8))}, {"actions": np.zeros((15, 7))},
    {"actions": np.full((15, 8), np.nan)}, {"actions": np.full((15, 8), 1.1)},
    {"actions": np.full((15, 8), -0.1)},
])
def test_invalid_reply(reply):
    with pytest.raises(ValueError):
        validate_response(reply)


def test_unknown_policy():
    with pytest.raises(ValueError):
        create_policy("typo")


@pytest.mark.parametrize("mode", ["ok", "timeout", "text", "bad_shape"])
def test_websocket(monkeypatch, obs, mode):
    client, server = socket.socketpair()
    expected = np.zeros((15, 8), dtype=np.float64)
    expected[:, 0] = .125
    expected[:, -1] = .8

    def serve():
        with ServerConnection(server, ServerProtocol(), close_timeout=1) as ws:
            ws.handshake(timeout=3)
            ws.send(msgpack.packb({"model": "pi05_droid"}))
            request = msgpack.unpackb(ws.recv(timeout=3))
            assert request["prompt"] == obs["prompt"]
            for key in (JOINTS, GRIPPER, WRIST, EXTERIOR):
                record = request[key]
                assert record[b"__ndarray__"] is True
                array = np.frombuffer(record[b"data"], record[b"dtype"]).reshape(record[b"shape"])
                np.testing.assert_array_equal(array, obs[key])
            if mode == "timeout":
                list(ws)  # Wait for the client's close frame.
            elif mode == "text":
                ws.send("server error")
            else:
                a = expected if mode == "ok" else expected[:10]
                packet = {b"__ndarray__": True, b"data": a.tobytes(),
                          b"dtype": a.dtype.str, b"shape": a.shape}
                ws.send(msgpack.packb({"actions": packet, "server_timing": {}}))

    def local_connect(uri, **kwargs):
        return unix_connect(uri=uri, sock=client, **kwargs)

    monkeypatch.setattr(openpi_client, "connect", local_connect)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(serve)
        timeout = .2 if mode == "timeout" else 3
        with closing(create_policy("openpi", timeout=timeout)) as policy:
            assert policy.metadata["model"] == "pi05_droid"
            if mode == "ok":
                result = policy.infer(obs)
                assert set(result) == {"actions"}
                np.testing.assert_array_equal(result["actions"], expected.astype(np.float32))
            else:
                error = {"timeout": TimeoutError, "text": RuntimeError, "bad_shape": ValueError}
                with pytest.raises(error[mode]):
                    policy.infer(obs)
                with pytest.raises(RuntimeError, match="closed"):
                    policy.infer(obs)
        future.result(timeout=4)


def test_gripper_only_trajectory_and_strict_limits(obs):
    from kinematics.forward import RobotKinematics
    from kinematics.retargeting import MotionRetargeter
    from vla_mock.policy import decode_trajectory, panda_positions

    robot = RobotKinematics("tidybot.yaml")
    panda = RobotKinematics("panda.yaml")
    adapter = MotionRetargeter(panda, robot=robot)
    q = panda_positions(adapter, robot.q_home, panda.q_home)
    actions = create_policy().infer(obs)["actions"]
    actions[:, -1] = 1
    positions, fingers = decode_trajectory(adapter, actions, q, robot.q_home)
    np.testing.assert_array_equal(positions, np.tile(robot.q_home, (15, 1)))
    np.testing.assert_allclose(fingers, robot.profile["gripper"]["closed_position"])
    actions[0, 0] = 1.1
    with pytest.raises(ValueError, match="range"):
        decode_trajectory(adapter, actions, q, robot.q_home)


def test_final_frame_and_invalid_index():
    assert load_observation("data/one_cube.npz", 71)[JOINTS].shape == (7,)
    with pytest.raises(ValueError, match="index"):
        load_observation("data/one_cube.npz", 72)
