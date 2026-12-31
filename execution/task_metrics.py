"""Measure the simulated task independently of the policy and packet status."""
import json

import numpy as np


class TaskMetrics:
    def __init__(self, ctrl):
        self.ctrl = ctrl
        self.cube = ctrl.model.geom("red_cube").id
        self.table = ctrl.model.geom("table").id
        self.pads = [{ctrl.model.geom(f"{side}_pad{i}").id for i in (1, 2)}
                     for side in ("left", "right")]
        self.start_z = ctrl.data.geom_xpos[self.cube, 2]
        self.samples = []
        self.sample()

    def sample(self):
        data = self.ctrl.data
        cube = data.geom_xpos[self.cube]
        delta = self.ctrl.get_tcp_position() - cube
        target = data.site("blue_target").xpos
        # The target is world-aligned. Include the rotated cube's whole footprint.
        extent = abs(data.geom_xmat[self.cube].reshape(3, 3)) @ self.ctrl.model.geom_size[self.cube]
        offset = abs(cube[:2] - target[:2])
        inside = np.all(offset + extent[:2] <= self.ctrl.model.site("blue_target").size[:2])
        touching = set()
        for contact in data.contact:
            if contact.dist <= 0 and self.cube in contact.geom:
                touching.update(contact.geom)
        touching.discard(self.cube)
        self.samples.append(dict(
            sim_time_s=data.time, tcp_to_cube_m=float(np.linalg.norm(delta)),
            xy_error_m=float(np.linalg.norm(delta[:2])), lift_m=float(cube[2] - self.start_z),
            cube_to_target_xy_m=float(np.linalg.norm(offset)),
            both_pads=all(touching & pad for pad in self.pads),
            released_on_target=bool(inside and touching == {self.table}),
        ))

    def summary(self):
        rows = self.samples
        picked = any(s["both_pads"] and s["lift_m"] >= .01 for s in rows)
        placed = picked and len(rows) >= 3 and all(s["released_on_target"] for s in rows[-3:])
        return dict(start_distance_m=rows[0]["tcp_to_cube_m"],
                    min_distance_m=min(s["tcp_to_cube_m"] for s in rows),
                    final_distance_m=rows[-1]["tcp_to_cube_m"],
                    final_xy_error_m=rows[-1]["xy_error_m"],
                    max_lift_m=max(s["lift_m"] for s in rows),
                    final_target_xy_m=rows[-1]["cube_to_target_xy_m"],
                    picked=picked, placed=placed)

    def save(self, folder, *, loop_complete, baseline):
        packets = [json.loads(line) for line in (folder / "packets.jsonl").read_text().splitlines()]
        timings = [p["latency_ms"] for p in packets if "latency_ms" in p]
        attempts = [a["reason"] for packet in packets for a in packet.get("attempts", [])]
        summary = dict(scene="baseline" if baseline else "pick_ready", loop_complete=loop_complete,
                       visual_assist=any(p.get("visual_assist") for p in packets),
                       table_projections=sum(bool(p.get("table_projection")) for p in packets),
                       range_rejections=sum(len(p.get("range_rejections", [])) for p in packets),
                       horizon=packets[0]["horizon"] if packets else None,
                       collision_rejections=sum(s.startswith("collision:") for s in attempts),
                       reverse_ik_rejections=sum(s.startswith("reverse_ik:") for s in attempts),
                       packets=len(packets), dispatched=sum(p["dispatched"] for p in packets),
                       median_latency_ms=float(np.median(timings)) if timings else None,
                       **self.summary())
        (folder / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        with (folder / "trajectory.jsonl").open("w") as stream:
            for row in self.samples:
                print(json.dumps(row, allow_nan=False), file=stream)
        print("Task metrics:", json.dumps(summary), flush=True)
