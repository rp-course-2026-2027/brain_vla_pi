import csv
import json
from types import SimpleNamespace
import mujoco
import numpy as np
from execution.chunk_executor import ChunkExecutor
from execution.execution_log import PacketTrace
from kinematics.retargeting import MotionRetargeter
from scripts.analyze_execution import summarize


class LinearArm:
    q_home = np.zeros(7)
    q_min = -np.ones(7)
    q_max = np.ones(7)
    profile = {"base_body":"base", "gripper":{"open_position":0, "closed_position":0.8}}

    def forward(self, q):
        return q[:3].copy(), np.eye(3)

    def jacobian(self, q):
        return np.eye(6, 7)


def run(tmp_path, actions, inject=False):
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><body name="base" pos="1 2 3" euler="0 0 90">
    <site name="pinch_site" pos=".1 0 0"/></body></worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    arm = LinearArm()
    ctrl = SimpleNamespace(data=data, get_arm_positions=lambda: arm.q_home,
                           get_gripper_position=lambda: 0.)
    adapter = MotionRetargeter(arm, arm)
    if inject:
        original = adapter.panda_pose_to_robot
        def transform(p, R):
            x, r = original(p, R)
            if x[0] > .055:
                x[0] += 10
            return x, r
        adapter.panda_pose_to_robot = transform
    path = tmp_path / "test.jsonl"
    trace = PacketTrace(path, 0, "test", arm, ctrl)
    ChunkExecutor(adapter).execute(actions, arm.q_home, arm.q_home,
                                   on_command=lambda cmd: None, trace=trace)
    return [json.loads(line) for line in path.read_text().splitlines()], path


def test_trace_failure(tmp_path):
    a = np.zeros((15, 8))
    a[:, 0] = .05
    rows, path = run(tmp_path, a, True)
    assert [r["status"] for r in rows] == ["accepted"]*5 + ["rejected"] + ["dropped"]*9
    assert rows[5]["target_position"][0] > 10
    assert rows[5]["ik_success"] is False
    assert "target_position" not in rows[6]
    with summarize(path).open(encoding="utf-8-sig") as f:
        summary = next(csv.DictReader(f))
    assert summary["ik_attempts"] == "6"


def test_trace_hold(tmp_path):
    rows, _ = run(tmp_path, np.zeros((15, 8)))
    assert len(rows) == 15
    assert all(r["ik_success"] is None for r in rows)
    np.testing.assert_allclose(rows[0]["actual_position"], [.1, 0, 0], atol=1e-10)
    np.testing.assert_allclose(rows[0]["actual_rotation"], np.eye(3), atol=1e-10)


def test_trace_bad_packet(tmp_path):
    rows, _ = run(tmp_path, np.zeros((14, 8)))
    assert len(rows) == 1 and rows[0]["status"] == "invalid_packet"


def test_trace_panda_limit(tmp_path):
    a = np.zeros((15, 8))
    a[:, 0] = 1.
    rows, _ = run(tmp_path, a)
    assert rows[5]["status"] == "rejected"
    assert "joint limits" in rows[5]["reason"]
    assert rows[5]["ik_success"] is None
