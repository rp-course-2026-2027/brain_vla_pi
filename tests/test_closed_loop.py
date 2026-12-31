"""Acceptance tests for #7. No GPU, network listener or ROS required."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, nullcontext
import json
import os
from pathlib import Path
import subprocess
import socket
import sys
import time

import msgpack
import mujoco
import numpy as np
import pytest
from websockets.server import ServerProtocol
from websockets.sync.client import unix_connect
from websockets.sync.server import ServerConnection

from execution.closed_loop import run_loop
from execution.execution_log import measured_pose
from execution.live_scene import CubeRetargeter, capture, cube_scene
from execution.task_metrics import TaskMetrics
from kinematics.inverse import solve_ik
from kinematics.forward import RobotKinematics
from kinematics.retargeting import MotionRetargeter
from vla import create_policy, openpi_client
from vla.contracts import GRIPPER, JOINTS, WRIST, EXTERIOR
from vla.observations import load_observation
from scripts import run_closed_loop
from vla_mock.policy import PROMPT


@pytest.fixture
def scene():
    ctrl = cube_scene(baseline=True)  # Recorded packets use the original pose.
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
    assert [r["dispatched"] for r in rows] == [8, 0, 8]
    assert rows[1]["latency_ms"] >= 250 and rows[1]["status"] == "expired"
    assert rows[1]["ctrl_unchanged"] and rows[1]["dropped"] == 15
    assert count == 16 and ctrl.get_gripper_target() == 0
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


@pytest.mark.parametrize("adaptive", [False, True])
def test_expires_during_first_projection(scene, tmp_path, monkeypatch, adaptive):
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
                 path, packets=1, max_age_ms=100, adaptive=adaptive)
    event = json.loads((path / "packets.jsonl").read_text())
    assert event["latency_ms"] == 0 and event["age_ms"] == 100
    assert event["status"] == "expired" and event["dispatched"] == 0
    assert event["ctrl_unchanged"]


# First pi05_droid packet from the Dec 30 one-cube run. Keep float32 precision.
RECORDED = np.array([
    [0.16917424, 0.05262698, -0.039386477, 0.58924884, -0.19245455, -0.08644933, 0.5334863, 0.017560147],
    [0.18169488, 0.081333205, -0.019139837, 0.65290207, -0.16384031, -0.06547622, 0.5814153, 0.017549867],
    [0.20547679, 0.14119469, 0.0044792495, 0.7045043, -0.09907626, -0.0077594775, 0.62972224, 0.01902732],
    [0.22393668, 0.20736304, 0.027265789, 0.75081253, -0.032431673, 0.05559349, 0.67554545, 0.016881652],
    [0.22030039, 0.28337428, 0.045407504, 0.77186185, 0.020133154, 0.104072414, 0.7055189, 0.024143182],
    [0.20963423, 0.3577007, 0.06441869, 0.766191, 0.054480314, 0.122667566, 0.7099192, 0.02544591],
    [0.19438371, 0.405156, 0.06822627, 0.7550873, 0.07812513, 0.10857058, 0.6842239, 0.026981825],
    [0.16927874, 0.4430634, 0.071901046, 0.6998783, 0.09431192, 0.08460993, 0.6368038, 0.028367506],
    [0.14150274, 0.46172792, 0.06199116, 0.6393023, 0.08824569, 0.05195055, 0.55823106, 0.02020082],
    [0.118598185, 0.45012316, 0.04718422, 0.55770737, 0.07947695, 0.00863734, 0.48709375, 0.018905066],
    [0.017480232, 0.012454839, -0.033376724, 0.023779364, 0.010415507, -0.022767004, 0.009774802, 0.016312392],
    [0.01120059, 0.008077827, -0.028381947, 0.010474673, 0.017319353, -0.024275497, -0.0026553909, 0.014913035],
    [0.008462231, 0.00676688, -0.031219212, 0.0054655364, 0.007968837, -0.021483846, -0.017961316, 0.017064454],
    [0.012575302, 0.0030580908, -0.02464034, 0.00288146, 0.0089684995, -0.02016418, -0.010317917, 0.015859546],
    [0.012763848, 0.00015870697, -0.027887557, -0.004213055, 0.013389349, -0.02608893, -0.020270025, 0.02241955],
], dtype=np.float32)


def _replay(scene, cameras, path, replies):
    ctrl, adapter = scene
    observations = []
    packets = iter(replies)

    class Replay:
        def infer(self, obs):
            observations.append(obs)
            return {"actions": next(packets)}

    def observe(seed):
        return capture(ctrl, adapter, seed, *cameras, PROMPT)

    count = run_loop(Replay(), adapter, ctrl, observe, path, packets=len(replies),
                     max_age_ms=2000, adaptive=True, horizon=15)
    events = [json.loads(s) for s in (path / "packets.jsonl").read_text().splitlines()]
    return count, observations, events


def test_recorded_packet_preflight_and_feedback(scene, cameras, tmp_path):
    path = tmp_path / "run"
    original = RECORDED.copy()
    count, obs, events = _replay(scene, cameras, path, [original, np.zeros_like(original)])
    assert count == 30
    np.testing.assert_array_equal(original, RECORDED)
    assert events[0]["attempts"][0]["rejected_index"] == 2
    assert events[0]["arm_scale"] == .125 and events[1]["arm_scale"] == 1
    assert not np.array_equal(obs[0][JOINTS], obs[1][JOINTS])
    assert not np.array_equal(obs[0][WRIST], obs[1][WRIST])
    rows = [json.loads(s) for s in (path / "actions.jsonl").read_text().splitlines()]
    assert len(rows) == 30
    np.testing.assert_array_equal([r["raw_action"] for r in rows[:15]], RECORDED)
    planned = np.array([r["planned_action"] for r in rows[:15]])
    np.testing.assert_array_equal(planned[:, :7], RECORDED[:, :7] * .125)
    np.testing.assert_array_equal(planned[:, 7], RECORDED[:, 7])


def test_adaptive_replans_once_without_partial_dispatch(scene, cameras, tmp_path, monkeypatch):
    ctrl, adapter = scene
    original = adapter.project_action
    before = ctrl.data.ctrl.copy()

    def blocked(q, targets, action, **kwargs):
        from types import SimpleNamespace
        if action.delta_q.any():
            return q, SimpleNamespace(success=False, reason="no_progress")
        return original(q, targets, action, **kwargs)

    monkeypatch.setattr(adapter, "project_action", blocked)
    hold = np.zeros_like(RECORDED)
    with pytest.raises(RuntimeError, match="incomplete"):
        _replay(scene, cameras, tmp_path / "stop", [RECORDED, RECORDED, hold])
    rows = (tmp_path / "stop" / "packets.jsonl").read_text().splitlines()
    assert [json.loads(s)["status"] for s in rows] == ["replan", "rejected"]
    drops = (tmp_path / "stop" / "actions.jsonl").read_text().splitlines()
    assert len(drops) == 30 and all(json.loads(s)["status"] == "dropped" for s in drops)
    np.testing.assert_array_equal(ctrl.data.ctrl, before)

    count, _, events = _replay(scene, cameras, tmp_path / "retry", [RECORDED, hold, hold])
    assert [r["status"] for r in events] == ["replan", "completed", "completed"]
    assert count == 30 and events[0]["dispatched"] == 0 and events[0]["dropped"] == 15
    assert events[1]["sim_time"] > events[0]["sim_time"]
    np.testing.assert_array_equal(ctrl.get_arm_targets(), before[ctrl.arm_actuator_ids])


def test_adaptive_rejects_malformed_reply_before_scaling(scene, cameras, tmp_path):
    ctrl, _ = scene
    before = ctrl.data.ctrl.copy()
    bad = RECORDED.copy()
    bad[-1, 0] = 1.01
    with pytest.raises(ValueError, match="DROID range"):
        _replay(scene, cameras, tmp_path / "invalid", [bad])
    np.testing.assert_array_equal(ctrl.data.ctrl, before)


def test_partial_packet_uses_fresh_observation(scene, cameras, tmp_path):
    # Repeat a recorded forecast to deliberately approach the workspace boundary.
    path = tmp_path / "partial"
    hold = np.zeros_like(RECORDED)
    count, obs, events = _replay(scene, cameras, path, [RECORDED] * 3 + [hold])
    assert [e["status"] for e in events] == ["completed", "completed", "partial", "completed"]
    partial = events[2]
    assert partial["arm_scale"] == .0625
    assert partial["attempts"][-1]["rejected_index"] >= 3
    assert partial["dispatched"] == 3 and partial["dropped"] == 12
    assert count == 48
    assert events[3]["sim_time"] - partial["sim_time"] == pytest.approx(.2)
    for key in (JOINTS, WRIST, EXTERIOR):
        assert not np.array_equal(obs[2][key], obs[3][key])
    rows = [json.loads(s) for s in (path / "actions.jsonl").read_text().splitlines()]
    rows = [row for row in rows if row["packet_index"] == 2]
    assert [r["status"] for r in rows] == ["accepted"] * 3 + ["dropped"] * 12
    np.testing.assert_array_equal([r["raw_action"] for r in rows], RECORDED)


def test_partial_packet_stops_before_first_failure(scene, cameras, tmp_path, monkeypatch):
    from types import SimpleNamespace

    ctrl, adapter = scene
    original = adapter.project_action

    def blocked(q, targets, action, **kwargs):
        if action.delta_q[0] < 0:
            return q, SimpleNamespace(success=False, reason="no_progress")
        return original(q, targets, action, **kwargs)

    monkeypatch.setattr(adapter, "project_action", blocked)
    hold = np.zeros_like(RECORDED)
    packet = hold.copy()
    packet[0, 0] = .01
    packet[1, 0] = -.01
    packet[1:, 7] = 1
    path = tmp_path / "one"
    count, _, events = _replay(scene, cameras, path, [hold, packet, hold])
    assert events[1]["status"] == "partial" and events[1]["dispatched"] == 1
    assert events[1]["dropped"] == 14 and count == 31
    rows = [json.loads(s) for s in (path / "actions.jsonl").read_text().splitlines()]
    assert all(r.get("gripper_target", 0) == 0 for r in rows)
    assert ctrl.get_gripper_target() == 0


def test_pick_ready_and_task_metrics():
    # A scripted trajectory checks physical contacts, independently of inference.
    ctrl = cube_scene()
    metrics = TaskMetrics(ctrl)
    start = metrics.summary()
    assert .08 < start["start_distance_m"] < .11
    assert start["final_xy_error_m"] < .005
    assert not start["picked"] and not start["placed"]

    robot = RobotKinematics("tidybot.yaml")
    q = ctrl.get_arm_targets()
    pos, rotation = robot.forward(q)
    for target, grip in [
        ([.553, -.085, .417], 0), ([.553, -.085, .417], 1),
        ([.553, -.085, .490], 1), ([.553, .095, .490], 1),
        ([.553, .095, .417], 1), ([.553, .095, .417], 0),
    ]:
        for point in np.linspace(pos, target, 31)[1:]:
            ik = solve_ik(robot, point, rotation, q)
            assert ik.success
            q = ik.q
            ctrl.set_targets(q, grip)
            ctrl.simulate(1 / 15)
            metrics.sample()
        pos = target
        if grip:
            assert not metrics.summary()["placed"]
    result = metrics.summary()
    assert result["picked"] and result["placed"]
    assert result["max_lift_m"] > .05
    assert result["final_target_xy_m"] < .02


def test_lift_without_contact_is_not_a_pick():
    ctrl = cube_scene()
    metrics = TaskMetrics(ctrl)
    joint = ctrl.model.body("cube_red_1").jntadr[0]
    ctrl.data.qpos[ctrl.model.jnt_qposadr[joint] + 2] += .04
    mujoco.mj_forward(ctrl.model, ctrl.data)
    metrics.sample()
    assert metrics.summary()["max_lift_m"] == pytest.approx(.04)
    assert not metrics.summary()["picked"]


@pytest.mark.parametrize("fail", [False, True])
def test_loop_artifacts_without_video(tmp_path, monkeypatch, fail):
    if os.getenv("VLA_RENDER_TEST") != "1":
        monkeypatch.setattr(mujoco, "Renderer", lambda *args: nullcontext(TestCamera()))

    class Policy:
        def infer(self, obs):
            directory, = tmp_path.iterdir()
            saved = load_observation(directory / "first_observation.npz")
            for key in obs:
                np.testing.assert_array_equal(saved[key], obs[key])
            assert saved[GRIPPER].dtype == saved[JOINTS].dtype == np.float32
            assert saved["prompt"] == PROMPT
            if os.getenv("VLA_RENDER_TEST") == "1":
                for key in (WRIST, EXTERIOR):
                    r, g, b = saved[key].astype(float).transpose(2, 0, 1)
                    assert np.count_nonzero((r > 90) & (r > g * 2) & (r > b * 2)) > 40
                r, g, b = saved[EXTERIOR].astype(float).transpose(2, 0, 1)
                assert np.count_nonzero((b > 90) & (b > r * 2) & (b > g * 1.5)) > 400
            if fail:
                raise TimeoutError("test timeout")
            return {"actions": np.zeros((15, 8), dtype=np.float32)}

        def close(self):
            pass

    monkeypatch.setattr(run_closed_loop, "create_policy", lambda *a, **kw: Policy())
    monkeypatch.setattr(sys, "argv", ["loop", "--output", str(tmp_path), "--packets", "1"])
    if fail:
        with pytest.raises(TimeoutError, match="test timeout"):
            run_closed_loop.main()
    else:
        run_closed_loop.main()
    directory, = tmp_path.iterdir()
    assert (directory / "input.png").is_file()
    metrics = json.loads((directory / "metrics.json").read_text())
    assert metrics["loop_complete"] == (not fail)
    assert not metrics["picked"] and not metrics["placed"]
    assert metrics["dispatched"] == (0 if fail else 8)
    assert len((directory / "trajectory.jsonl").read_text().splitlines()) == metrics["dispatched"] + 1


def test_black_frame_rejected_before_inference(scene):
    ctrl, adapter = scene

    class BlackCamera(TestCamera):
        def render(self):
            return np.zeros((180, 320, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="Black RGB"):
        capture(ctrl, adapter, adapter.panda.q_home, BlackCamera(), TestCamera(), PROMPT)


@pytest.mark.parametrize("baseline", [False, True])
def test_tool_axes_and_pose_round_trip(baseline):
    ctrl = cube_scene(baseline=baseline)
    adapter = CubeRetargeter()
    point, rotation = measured_pose(ctrl, adapter.robot)
    for measured, fk in zip((point, rotation), adapter.robot.forward(ctrl.get_arm_positions())):
        np.testing.assert_allclose(measured, fk, atol=1e-8)
    result = adapter.robot_to_panda(ctrl.get_arm_positions(), q_initial=adapter.panda.q_home)
    assert result.success
    pp, pr = adapter.panda.forward(result.q)
    # Check physical finger directions, not just two mutually inverse matrices.
    fingers = adapter.panda.data.body("left_finger").xpos - adapter.panda.data.body("right_finger").xpos
    pads = ctrl.data.body("left_pad").xpos - ctrl.data.body("right_pad").xpos
    assert np.dot(fingers, pads) / (np.linalg.norm(fingers) * np.linalg.norm(pads)) > .999
    assert np.dot(pr[:, 2], rotation[:, 2]) > .999
    target, orientation = adapter.panda_pose_to_robot(pp, pr)
    np.testing.assert_allclose(target, point, atol=1e-4)
    np.testing.assert_allclose(orientation, rotation, atol=1e-3)


@pytest.mark.parametrize("adaptive", [False, True])
def test_table_collision_checked_before_dispatch(tmp_path, adaptive):
    ctrl = cube_scene()
    adapter = CubeRetargeter()
    original = ctrl.data.ctrl.copy(), ctrl.data.qpos.copy(), ctrl.data.time
    path = tmp_path / "run"

    class Down:
        def infer(self, obs):
            actions = np.zeros((15, 8), np.float32)
            actions[:, 1] = .2  # Rotates the arm into the table within eight steps.
            return {"actions": actions}

    def run():
        return run_loop(Down(), adapter, ctrl,
                        lambda q: capture(ctrl, adapter, q, TestCamera(), TestCamera(), PROMPT),
                        path, packets=1, max_age_ms=2000, adaptive=adaptive)

    if adaptive:
        assert run() == 8
        assert ctrl.data.time - original[2] == pytest.approx(.534)
    else:
        with pytest.raises(RuntimeError, match="incomplete"):
            run()
        np.testing.assert_array_equal(original[0], ctrl.data.ctrl)
        np.testing.assert_array_equal(original[1], ctrl.data.qpos)
        assert ctrl.data.time == original[2]
    event = json.loads((path / "packets.jsonl").read_text())
    assert "collision:" in event["attempts"][0]["reason"]
    assert "table" in event["attempts"][0]["reason"]
    if adaptive:
        assert event["arm_scale"] < 1 and event["status"] == "completed"
        assert event["dropped"] == 7
    else:
        assert event["dispatched"] == 0 and event["status"] == "rejected"


def test_reverse_ik_failure_never_reaches_actuators(scene, tmp_path, monkeypatch):
    ctrl, adapter = scene
    before = ctrl.data.ctrl.copy()
    initial_time = ctrl.data.time
    obs = capture(ctrl, adapter, adapter.panda.q_home, TestCamera(), TestCamera(), PROMPT)

    def blocked(*args, **kwargs):
        raise RuntimeError("Panda IK: max_iterations")

    monkeypatch.setattr("execution.preflight.panda_positions", blocked)
    path = tmp_path / "run"
    with pytest.raises(RuntimeError, match="incomplete"):
        run_loop(create_policy(), adapter, ctrl, lambda seed: obs, path, packets=1,
                 max_age_ms=2000, adaptive=True)
    event = json.loads((path / "packets.jsonl").read_text())
    assert event["reason"].startswith("reverse_ik:")
    assert event["dispatched"] == 0 and ctrl.data.time == initial_time
    np.testing.assert_array_equal(before, ctrl.data.ctrl)


def test_horizon_discards_tail_and_keeps_clock(scene, cameras, tmp_path):
    ctrl, adapter = scene

    class Hold:
        def infer(self, obs):
            packet = np.zeros((15, 8), dtype=np.float32)
            packet[4:, 7] = 1
            return {"actions": packet}

    initial_time = ctrl.data.time
    path = tmp_path / "run"
    assert run_loop(Hold(), adapter, ctrl, lambda seed: capture(ctrl, adapter, seed, *cameras, PROMPT),
                    path, packets=3, horizon=4, max_age_ms=2000) == 12
    assert ctrl.data.time - initial_time == pytest.approx(.8)
    assert ctrl.get_gripper_target() == 0
    rows = [json.loads(line) for line in (path / "actions.jsonl").read_text().splitlines()]
    assert len(rows) == 45
    assert sum(row["reason"] == "refresh_observation" for row in rows) == 33


def test_synchronized_video(tmp_path, monkeypatch):
    import cv2

    class Camera:
        def __init__(self, model, height, width):
            self.size = (height, width, 3)

        def update_scene(self, data, camera):
            self.value = (190 if camera == "wrist" else 60) + round(15 * data.time)

        def render(self):
            return np.full(self.size, self.value, np.uint8)

    monkeypatch.setattr(mujoco, "Renderer", lambda *args: nullcontext(Camera(*args)))
    monkeypatch.setattr(sys, "argv", ["loop", "--output", str(tmp_path), "--packets", "1",
                                     "--video", "--horizon", "3"])
    run_closed_loop.main()
    directory, = tmp_path.iterdir()
    cap = cv2.VideoCapture(str(directory / "cameras.mp4"))
    try:
        assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(15)
        for _ in range(3):
            ok, frame = cap.read()
            assert ok and frame.shape == (240, 640, 3)
            assert frame[120, 480].mean() - frame[120, 160].mean() == pytest.approx(130, abs=6)
        assert not cap.read()[0]
    finally:
        cap.release()


@pytest.mark.parametrize("axis,value,failures", [(7, -.02, 1), (2, 1.01, 2), (0, -1.1, 3)])
def test_resample_invalid_openpi_packet(scene, cameras, tmp_path, monkeypatch, axis, value, failures):
    """Simulate an invalid tail after eight good replies, on one real WebSocket."""
    ctrl, adapter = scene
    client, server = socket.socketpair()
    path = tmp_path / "run"
    requests = []

    def serve():
        with ServerConnection(server, ServerProtocol(), close_timeout=1) as ws:
            ws.handshake(timeout=5)
            ws.send(msgpack.packb({}))
            for i, request in enumerate(ws):
                requests.append(request)
                actions = np.zeros((15, 8), np.float32)
                if 8 <= i < 8 + failures:
                    actions[:, 7] = 1  # Even the valid prefix must never execute.
                    actions[14, axis] = value
                ws.send(msgpack.packb({"actions": actions}, default=openpi_client._encode))

    monkeypatch.setattr(openpi_client, "connect",
                        lambda uri, **kw: unix_connect(uri=uri, sock=client, **kw))
    metrics = TaskMetrics(ctrl)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(serve)
        with closing(create_policy("openpi", timeout=5)) as policy:
            with pytest.raises(ValueError, match="DROID range") if failures == 3 else nullcontext():
                count = run_loop(policy, adapter, ctrl,
                                 lambda q: capture(ctrl, adapter, q, *cameras, PROMPT),
                                 path, packets=15, max_age_ms=2000, adaptive=True)
                assert count == 120
        future.result(timeout=5)

    events = [json.loads(line) for line in (path / "packets.jsonl").read_text().splitlines()]
    assert len(requests) == (11 if failures == 3 else 15 + failures)
    assert len(set(requests[8:8 + min(3, failures + 1)])) == 1
    assert events[8]["dispatched"] == (0 if failures == 3 else 8)
    assert events[8]["status"] == ("error" if failures == 3 else "completed")
    for reject in events[8]["range_rejections"]:
        assert (reject["row"], reject["axis"], reject["violations"]) == (14, axis, 1)
        assert reject["value"] == pytest.approx(value)
    metrics.save(path, loop_complete=failures < 3, baseline=True)
    assert json.loads((path / "metrics.json").read_text())["range_rejections"] == failures
    assert all(not json.loads(line).get("gripper_target")
               for line in (path / "actions.jsonl").read_text().splitlines())


def test_range_resampling_keeps_original_deadline(scene, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from execution import closed_loop
    from vla.contracts import validate_response

    ctrl, adapter = scene
    before = ctrl.data.ctrl.copy()
    now = [0]
    monkeypatch.setattr(closed_loop, "time", SimpleNamespace(monotonic_ns=lambda: now[0]))

    class Delayed:
        def infer(self, observation):
            now[0] += 60_000_000
            packet = np.zeros((15, 8), np.float32)
            packet[:, 7] = -0.01 if now[0] == 60_000_000 else 1.
            return validate_response({"actions": packet})

    path = tmp_path / "run"
    with pytest.raises(RuntimeError, match="incomplete"):
        run_loop(Delayed(), adapter, ctrl, lambda q: {JOINTS: q}, path,
                 packets=1, max_age_ms=100, adaptive=True)
    event = json.loads((path / "packets.jsonl").read_text())
    assert event["status"] == "expired" and event["latency_ms"] == 120
    assert event["ctrl_unchanged"] and event["dispatched"] == 0
    np.testing.assert_array_equal(before, ctrl.data.ctrl)


@pytest.mark.parametrize("flags,packets,horizon", [
    (["--clean"], 60, 2),
    (["--adaptive", "--clean"], 60, 2),
    (["--horizon", "8", "--clean"], 15, 8),
    (["--clean", "--horizon", "2"], 60, 2),
    (["--assist"], 15, 8),
    ([], 5, 8),
])
def test_experiment_schedule(flags, packets, horizon):
    script = Path(__file__).resolve().parents[1] / "scripts/run_experiment.sh"
    # Inspect the actual final command without loading weights or a renderer.
    args = subprocess.check_output(
        ["bash", str(script), "--mock", *flags],
        env={**os.environ, "VLA_PYTHON": "/bin/echo"}, text=True,
    ).split()
    assert int(args[args.index("--packets") + 1]) == packets
    assert int(args[args.index("--horizon") + 1]) == horizon
    for option in ("--assist", "--adaptive"):
        assert (option in flags) == (option in args)
    assert ("--probe-late" in args) == (not flags)


def test_two_step_observations_and_discarded_tail(scene, cameras, tmp_path):
    ctrl, adapter = scene
    observations = []
    times = []

    class Policy:
        def infer(self, obs):
            observations.append(obs)
            times.append(ctrl.data.time)
            actions = np.zeros((15, 8), np.float32)
            actions[:2, 0] = .025
            actions[2:, 7] = 1  # A reused tail would close the gripper.
            return {"actions": actions}

    path = tmp_path / "run"
    count = run_loop(Policy(), adapter, ctrl,
                     lambda q: capture(ctrl, adapter, q, *cameras, PROMPT),
                     path, packets=3, horizon=2, max_age_ms=2000)
    assert count == 6 and len(observations) == 3
    np.testing.assert_allclose(np.diff(times), 2 / 15, atol=ctrl.timestep)
    for prev, curr in zip(observations, observations[1:]):
        for key in (WRIST, EXTERIOR, JOINTS):
            assert not np.array_equal(prev[key], curr[key])
    assert ctrl.get_gripper_target() == 0
    events = [json.loads(row) for row in (path / "packets.jsonl").read_text().splitlines()]
    assert all(e["dispatched"] == 2 and e["dropped"] == 13 for e in events)
    actions = [json.loads(row) for row in (path / "actions.jsonl").read_text().splitlines()]
    assert sum(a["reason"] == "refresh_observation" for a in actions) == 39
