"""One JSON record per action. Positions in metres, angles in radians."""
import json
from pathlib import Path
import numpy as np


def measured_pose(controller, robot):
    data = controller.data
    base = data.body(robot.profile["base_body"])
    site = data.site("pinch_site")
    R = base.xmat.reshape(3, 3).T
    return R @ (site.xpos - base.xpos), R @ site.xmat.reshape(3, 3)


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


class PacketTrace:
    def __init__(self, path, packet_index, phase, robot, controller, *, original_actions=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.robot, self.ctrl = robot, controller
        self.meta = dict(packet_index=packet_index, phase=phase,
                         frame=robot.profile["base_body"], tcp="pinch_site")
        self.original_actions = original_actions
        self.actions = None

    def start(self, actions):
        self.actions = actions

    def write(self, index, status, reason, **extra):
        raw = self.actions if self.original_actions is None else self.original_actions
        if self.original_actions is not None and self.actions is not None and index is not None:
            extra["planned_action"] = self.actions[index]
        row = dict(self.meta, simulation_time=self.ctrl.data.time, action_index=index,
                   raw_action=None if index is None else raw[index],
                   status=status, reason=reason, **extra)
        with self.path.open("a", encoding="utf-8") as f:
            print(json.dumps(clean(row), ensure_ascii=False, allow_nan=False), file=f)

    def drop_packet(self, reason):
        for i in range(len(self.original_actions)):
            self.write(i, "dropped", reason)

    def invalid(self, reason):
        self.write(None, "invalid_packet", reason)

    def snapshot(self, ik):
        pos, rot = measured_pose(self.ctrl, self.robot)
        return dict(actual_position=pos, actual_rotation=rot,
                    q_robot_actual=self.ctrl.get_arm_positions(),
                    gripper_actual=self.ctrl.get_gripper_position(),
                    ik_success=getattr(ik, "success", None),
                    ik_reason=getattr(ik, "reason", None),
                    ik_iterations=getattr(ik, "iterations", None),
                    ik_position_error_m=getattr(ik, "position_error", None),
                    ik_rotation_error_rad=getattr(ik, "rotation_error", None),
                    target_position=getattr(ik, "target_position", None),
                    target_rotation=getattr(ik, "target_rotation", None))

    def reject(self, index, reason, q, ik):
        self.write(index, "rejected", reason, q_panda=q, **self.snapshot(ik))
        for i in range(index + 1, len(self.actions)):
            self.write(i, "dropped", "previous_rejection", rejected_index=index)

    def accept(self, cmd, ik, dispatched):
        row = self.snapshot(ik)
        p, R = self.robot.forward(cmd.q_robot)
        if ik is None:
            row.update(target_position=p, target_rotation=R)
        self.write(cmd.index, "accepted", "hold" if ik is None else "ik",
                   q_panda=cmd.q_panda, q_robot_target=cmd.q_robot,
                   gripper_target=cmd.gripper_closedness, dispatched=dispatched,
                   tracking_error_m=np.linalg.norm(row["actual_position"] - p)
                   if dispatched else None, **row)
