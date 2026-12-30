"""Acceptance tests for #7. No GPU, network listener or ROS required."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import json
import os
import socket
import time

import msgpack
import mujoco
import numpy as np
import pytest
from websockets.server import ServerProtocol
from websockets.sync.client import unix_connect
from websockets.sync.server import ServerConnection

from execution.closed_loop import run_loop
from execution.live_scene import capture, cube_scene
from kinematics.forward import RobotKinematics
from kinematics.retargeting import MotionRetargeter
from vla import create_policy, openpi_client
from vla.contracts import JOINTS, WRIST, EXTERIOR
from vla_mock.policy import PROMPT


@pytest.fixture
def scene():
    ctrl = cube_scene()
    adapter = MotionRetargeter(RobotKinematics("panda.yaml"), RobotKinematics("tidybot.yaml"))
    assert ctrl.model.site("blue_target").group[0] == 0
    return ctrl, adapter


class TestCamera:
    """Headless fixture encoding current physics time into the test image."""
    def update_scene(self, data, camera):
        self.stamp = round(data.time * 100) % 256

    def render(self):
        return np.full((180, 320, 3), self.stamp, dtype=np.uint8)


@pytest.fixture
def cameras(scene):
    if os.getenv("VLA_RENDER_TEST") != "1":
        yield TestCamera(), TestCamera()
        return
    ctrl, _ = scene
    with ExitStack() as stack:
        yield (stack.enter_context(mujoco.Renderer(ctrl.model, 180, 320)),
               stack.enter_context(mujoco.Renderer(ctrl.model, 240, 320)))


def test_late_response_does_not_reach_actuators(scene, cameras, tmp_path, monkeypatch):
    ctrl, adapter = scene
    path = tmp_path / "run"
    client, server = socket.socketpair()
    frames = []
    states = []

    def serve():
        with ServerConnection(server, ServerProtocol(), close_timeout=1) as ws:
            ws.handshake(timeout=5)
            ws.send(msgpack.packb({"model": "test"}))
            for i in range(3):
                req = msgpack.unpackb(ws.recv(timeout=5))
                frames.append(req[WRIST][b"data"])
                states.append(req[JOINTS][b"data"])
                assert req[EXTERIOR][b"shape"] == [224, 224, 3]
                actions = np.zeros((15, 8), np.float32)
                if i == 1:
                    actions[:, 7] = 1  # This delayed packet would close the fingers.
                    time.sleep(.35)
                else:
                    actions[:, 0] = .005
                ws.send(msgpack.packb({"actions": {b"__ndarray__": True,
                    b"dtype": actions.dtype.str, b"shape": actions.shape,
                    b"data": actions.tobytes()}}))

    def connect(uri, **kwargs):
        return unix_connect(uri=uri, sock=client, **kwargs)

    def observe(seed):
        return capture(ctrl, adapter, seed, *cameras, PROMPT)

    monkeypatch.setattr(openpi_client, "connect", connect)
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(serve)
        with closing(create_policy("openpi", timeout=5)) as policy:
            count = run_loop(policy, adapter, ctrl, observe, path, packets=3, max_age_ms=250)
        task.result(timeout=6)

    rows = [json.loads(line) for line in (path / "packets.jsonl").read_text().splitlines()]
    assert [r["dispatched"] for r in rows] == [15, 0, 15]
    assert rows[1]["latency_ms"] >= 250 and rows[1]["status"] == "expired"
    assert rows[1]["ctrl_unchanged"] and rows[1]["dropped"] == 15
    assert count == 30 and ctrl.get_gripper_target() == 0
    assert states[0] != states[1] and frames[0] != frames[1]
    actions = [json.loads(s) for s in (path / "actions.jsonl").read_text().splitlines()]
    assert {a["packet_index"] for a in actions} == {0, 2}


@pytest.mark.parametrize("failure", [TimeoutError, ValueError])
def test_inference_error_stops_before_dispatch(scene, tmp_path, failure):
    ctrl, adapter = scene
    before = ctrl.data.ctrl.copy()

    class Broken:
        def infer(self, observation):
            raise failure("no valid reply")

    path = tmp_path / "run"
    with pytest.raises(failure):
        run_loop(Broken(), adapter, ctrl, lambda q: {JOINTS: q}, path, packets=1, max_age_ms=5)
    row = json.loads((path / "packets.jsonl").read_text())
    assert row["dispatched"] == 0 and row["status"] in {"timeout", "error"}
    np.testing.assert_array_equal(before, ctrl.data.ctrl)


def test_expires_during_first_projection(scene, tmp_path, monkeypatch):
    """An on-time reply may still be stale when the first IK is ready."""
    from types import SimpleNamespace
    from execution import closed_loop

    ctrl, adapter = scene
    now = [0]
    original = adapter.project_action

    def slow_projection(*args, **kwargs):
        now[0] += 100_000_000
        return original(*args, **kwargs)

    monkeypatch.setattr(adapter, "project_action", slow_projection)
    monkeypatch.setattr(closed_loop, "time", SimpleNamespace(monotonic_ns=lambda: now[0]))
    path = tmp_path / "run"
    with pytest.raises(RuntimeError, match="incomplete"):
        run_loop(create_policy(), adapter, ctrl,
                 lambda q: capture(ctrl, adapter, q, TestCamera(), TestCamera(), PROMPT),
                 path, packets=1, max_age_ms=100)
    event = json.loads((path / "packets.jsonl").read_text())
    assert event["latency_ms"] == 0 and event["age_ms"] == 100
    assert event["status"] == "expired" and event["dispatched"] == 0
    assert event["ctrl_unchanged"]
