"""Week 3: live dual-camera feedback in MuJoCo. No ROS or physical robot."""
import argparse
from contextlib import ExitStack, closing
from datetime import datetime
from pathlib import Path

import cv2
import mujoco
import numpy as np

from execution.closed_loop import run_loop
from execution.live_scene import capture, cube_scene
from execution.task_metrics import TaskMetrics
from kinematics.droid_actions import CONTROL_HZ
from kinematics.forward import RobotKinematics
from kinematics.retargeting import MotionRetargeter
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
    parser.add_argument("--probe-late", action="store_true", help="Delay packet 1 after receipt")
    parser.add_argument("--adaptive", action="store_true",
                        help="Try full packets down to 1/16 scale, then up to 3 reachable steps")
    parser.add_argument("--baseline", action="store_true", help="Original pose and cameras")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    folder = args.output / datetime.now().strftime("loop_%Y%m%d_%H%M%S_%f")
    print("Run:", folder, flush=True)
    ctrl = cube_scene(baseline=args.baseline)
    metrics = TaskMetrics(ctrl)
    adapter = MotionRetargeter(RobotKinematics("panda.yaml"), RobotKinematics("tidybot.yaml"))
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

        writer = None

        def record():
            nonlocal writer
            metrics.sample()
            if not args.video:
                return
            if writer is None:
                writer = cv2.VideoWriter(str(folder / "exterior.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), CONTROL_HZ, (320, 240))
                stack.callback(writer.release)
                if not writer.isOpened():
                    raise RuntimeError("Cannot open MP4 writer")
            exterior.update_scene(ctrl.data, camera="external_rgb")
            writer.write(cv2.cvtColor(exterior.render(), cv2.COLOR_RGB2BGR))

        complete = False
        try:
            count = run_loop(policy, adapter, ctrl, observe, folder, packets=args.packets,
                             max_age_ms=args.max_age_ms, probe_late=args.probe_late,
                             record=record, adaptive=args.adaptive)
            complete = True
        finally:
            if (folder / "packets.jsonl").exists():
                metrics.save(folder, loop_complete=complete, baseline=args.baseline)
    print(f"Feedback run complete: {args.backend}, {count} actions dispatched")


if __name__ == "__main__":
    main()
