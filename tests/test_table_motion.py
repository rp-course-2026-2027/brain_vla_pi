"""Regression tests for the blocked third packet and the opt-in RGB controller."""
import json
import os

import mujoco
import numpy as np
import pytest

from execution.closed_loop import run_loop
from execution.live_scene import CubeRetargeter, capture, cube_scene
from execution.preflight import Preview
from execution.table_motion import VisualAssist, table_projection
from execution.task_metrics import TaskMetrics
from vla.contracts import EXTERIOR, JOINTS
from vla_mock.policy import PROMPT, panda_positions


def test_repeated_inward_motion_keeps_feedback(tmp_path):
    ctrl, adapter = cube_scene(), CubeRetargeter()
    raw = np.zeros((15, 8), np.float32)
    raw[:, 1] = .2

    class Down:
        def infer(self, obs):
            return {"actions": raw}

    def observe(seed):
        q = panda_positions(adapter, ctrl.get_arm_positions(), seed)
        return {JOINTS: q.astype(np.float32)}

    path = tmp_path / "run"
    samples = []

    def record():
        Preview(ctrl, adapter)._check_contacts()
        samples.append(ctrl.get_tcp_position())

    run_loop(Down(), adapter, ctrl, observe, path, packets=4, max_age_ms=2000,
             adaptive=True, record=record)
    events = [json.loads(line) for line in (path / "packets.jsonl").read_text().splitlines()]
    assert len(events) == 4
    first = next(event for event in events if event.get("table_projection"))
    assert first["attempts"][-1]["mode"] == "table_projection"
    assert all("table" in a["reason"] for a in first["attempts"][:-1])
    assert first["dispatched"] > 0
    assert len(samples) == sum(event["dispatched"] for event in events)
    assert np.all(raw[:, 1] == np.float32(.2))


def test_projection_keeps_gripper_and_checks_fallback(tmp_path, monkeypatch):
    ctrl, adapter = cube_scene(), CubeRetargeter()
    seed = panda_positions(adapter, ctrl.get_arm_positions(), adapter.panda.q_home)
    raw = np.zeros((15, 8), np.float32)
    raw[:8, 7] = np.linspace(0, 1, 8)
    projected = table_projection(adapter, ctrl, seed, raw, 8)
    np.testing.assert_array_equal(projected[:8, 7], raw[:8, 7])

    from execution.preflight import UnsafeStep

    def blocked(*args):
        raise UnsafeStep("collision: left_pad1 / table")

    monkeypatch.setattr(Preview, "advance", blocked)
    before = ctrl.data.qpos.copy()

    class Hold:
        def infer(self, obs):
            return {"actions": raw}

    with pytest.raises(RuntimeError, match="incomplete"):
        run_loop(Hold(), adapter, ctrl, lambda q: {JOINTS: seed}, tmp_path / "blocked",
                 packets=1, max_age_ms=2000, adaptive=True)
    np.testing.assert_array_equal(before, ctrl.data.qpos)
    event = json.loads((tmp_path / "blocked/packets.jsonl").read_text())
    assert event["dispatched"] == 0 and event["attempts"][-1]["mode"] == "table_projection"


def test_assist_requires_visible_cube():
    ctrl, adapter = cube_scene(), CubeRetargeter()
    with pytest.raises(ValueError, match="locate cube"):
        VisualAssist().plan(ctrl, adapter, {EXTERIOR: np.zeros((224, 224, 3), np.uint8)},
                            adapter.panda.q_home, np.zeros((15, 8)), {})


def test_visual_assist_pick_place(tmp_path):
    ctrl, adapter = cube_scene(), CubeRetargeter()
    metrics = TaskMetrics(ctrl)
    # Approximate pixel centers from the university server's saved input.
    image = np.zeros((224, 224, 3), np.uint8)
    image[138:150, 72:82, 0] = 220
    image[120:140, 132:163, 2] = 220
    path = tmp_path / "assist"

    class Forecast:
        def infer(self, obs):
            raw = np.zeros((15, 8), np.float32)
            raw[:, 1] = .2
            return {"actions": raw}

    def observe(seed):
        if render:
            return capture(ctrl, adapter, seed, wrist, exterior, PROMPT)
        return {JOINTS: panda_positions(adapter, ctrl.get_arm_positions(), seed).astype(np.float32),
                EXTERIOR: image}

    from contextlib import ExitStack
    render = os.getenv("VLA_RENDER_TEST") == "1"
    with ExitStack() as stack:
        if render:
            wrist = stack.enter_context(mujoco.Renderer(ctrl.model, 180, 320))
            exterior = stack.enter_context(mujoco.Renderer(ctrl.model, 240, 320))
        count = run_loop(Forecast(), adapter, ctrl, observe, path, packets=15, max_age_ms=2000,
                         assist=VisualAssist(), record=metrics.sample)
    assert count == 120
    result = metrics.summary()
    assert result["picked"] and result["placed"] and result["max_lift_m"] > .05
    rows = [json.loads(line) for line in (path / "actions.jsonl").read_text().splitlines()]
    assert all(row["raw_action"][7] == 0 for row in rows)
    assert any(row["assist_phase"] == "close" and row["gripper_target"] == 1
               for row in rows if row["status"] == "accepted")
