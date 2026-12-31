"""Week 3: live dual-camera feedback in MuJoCo. No ROS or physical robot."""
import argparse
from contextlib import ExitStack, closing
from datetime import datetime
from pathlib import Path

import cv2
import mujoco
import numpy as np

from execution.closed_loop import DEFAULT_HORIZON, run_loop
from execution.live_scene import CubeRetargeter, capture, cube_scene
from execution.table_motion import VisualAssist
from execution.task_metrics import TaskMetrics
from kinematics.droid_actions import ACTION_HORIZON, CONTROL_HZ
from vla import create_policy
from vla.contracts import EXTERIOR, WRIST
from vla_mock.policy import PROMPT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("openpi", "deterministic"), default="deterministic")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--timeout", type=float, default=120, help="Transport timeout in seconds")
    parser.add_argument("--max-age-ms", type=float, default=500)
    parser.add_argument("--packets", type=int, default=5)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON, choices=range(1, ACTION_HORIZON + 1),
                        help="Steps per observation, default 8 (model returns 15)")
    parser.add_argument("--probe-late", action="store_true", help="Delay packet 1 after receipt")
    parser.add_argument("--adaptive", action="store_true",
                        help="Try the requested horizon down to 1/16 scale, then up to 3 reachable steps")
    parser.add_argument("--assist", action="store_true",
                        help="Use RGB waypoints, programmed grip and policy speed correction")
    parser.add_argument("--baseline", action="store_true", help="Original pose and cameras")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.assist and (args.adaptive or args.baseline or args.probe_late or args.horizon != 8 or args.packets != 15):
        parser.error("--assist needs pick_ready, --packets 15, --horizon 8, no --adaptive or delay probe")
    if args.assist:
        print("VISUAL ASSIST: RGB waypoints and scripted grip, model adjusts motion speed.")
    folder = args.output / datetime.now().strftime("loop_%Y%m%d_%H%M%S_%f")
    print("Run:", folder, flush=True)
    ctrl = cube_scene(baseline=args.baseline)
    metrics = TaskMetrics(ctrl)
    adapter = CubeRetargeter()
    with ExitStack() as stack:
        wrist = stack.enter_context(mujoco.Renderer(ctrl.model, 180, 320))
        exterior = stack.enter_context(mujoco.Renderer(ctrl.model, 240, 320))
        policy = stack.enter_context(closing(create_policy(
            args.backend, host=args.host, port=args.port, timeout=args.timeout,
        )))

        first = True

        def observe(seed):
            nonlocal first
            obs = capture(ctrl, adapter, seed, wrist, exterior, PROMPT)
            if first:
                np.savez_compressed(folder / "first_observation.npz", **obs)
                pair = np.hstack([obs[EXTERIOR], obs[WRIST]])
                if not cv2.imwrite(str(folder / "input.png"), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR)):
                    raise RuntimeError("Cannot write input preview")
                first = False
            return obs

        writers = {}

        def video(name, rgb):
            if name not in writers:
                height, width = rgb.shape[:2]
                writer = cv2.VideoWriter(str(folder / name), cv2.VideoWriter_fourcc(*"mp4v"),
                                         CONTROL_HZ, (width, height))
                stack.callback(writer.release)
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot open {name}")
                writers[name] = writer
            writers[name].write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        def record():
            metrics.sample()
            if args.video:
                exterior.update_scene(ctrl.data, camera="external_rgb")
                wrist.update_scene(ctrl.data, camera="wrist")
                front = exterior.render()
                hand = wrist.render()
                video("exterior.mp4", front)
                # Center the 16:9 wrist view without stretching it to 4:3.
                top = (front.shape[0] - hand.shape[0]) // 2
                padded = np.zeros_like(front)
                padded[top:top + hand.shape[0]] = hand
                video("cameras.mp4", np.hstack([front, padded]))

        complete = False
        try:
            count = run_loop(policy, adapter, ctrl, observe, folder, packets=args.packets,
                             max_age_ms=args.max_age_ms, probe_late=args.probe_late,
                             record=record, adaptive=args.adaptive, horizon=args.horizon,
                             assist=VisualAssist() if args.assist else None)
            complete = True
        finally:
            if (folder / "packets.jsonl").exists():
                metrics.save(folder, loop_complete=complete, baseline=args.baseline)
    if args.assist and not metrics.summary()["placed"]:
        raise SystemExit("Visual assist completed without a confirmed placement. See metrics.json")
    print(f"Feedback run complete: {args.backend}, {count} actions dispatched")


if __name__ == "__main__":
    main()
