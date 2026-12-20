"""Record paired RGB frames and measured robot state during a scripted transfer."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from sortbot_motion import Skills
from sortbot_sim import SortingSim
from sortbot_sim.camera import D435, IDEAL, SimCamera
from sortbot_sim.sim import ARM_JOINTS


ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "scenes" / "one_cube.xml"
PROMPT = "Pick up the red cube and place it on the blue square."
SAMPLE_PERIOD_NS = 200_000_000  # 5 Hz in simulation time


def record(output):
    sim = SortingSim(SCENE)
    skills = Skills(sim)
    cube_name = "cube_red_1"
    cube_pos = sim.body_pos(cube_name)
    cube_half_size = float(sim.model.geom("red_cube").size[0])
    target = sim.model.site("blue_target")
    target_pos = sim.data.site_xpos[target.id].copy()
    release_pos = target_pos + [0.0, 0.0, cube_half_size + 0.005]

    inspection_pos = (cube_pos + target_pos) / 2.0
    skills.look_down_at(inspection_pos)
    wrist = SimCamera(sim, sensor=replace(D435, width=320, height=180))
    exterior = SimCamera(sim, name="external_rgb", sensor=replace(IDEAL, width=320, height=240))
    observations = []
    next_stamp_ns = round(sim.time * 1e9)

    def capture():
        nonlocal next_stamp_ns
        stamp_ns = round(sim.time * 1e9)
        if stamp_ns < next_stamp_ns:
            return
        wrist_frame = wrist.capture()
        exterior_frame = exterior.capture()
        observations.append({
            "stamp_ns": stamp_ns,
            "rgb_wrist": wrist_frame.rgb,
            "rgb_exterior": exterior_frame.rgb,
            "world_from_wrist_optical": wrist_frame.world_from_camera,
            "world_from_exterior_optical": exterior_frame.world_from_camera,
            "joint_position_rad": sim.arm_q,
            "gripper_closure": sim.gripper_closure,
        })
        next_stamp_ns += SAMPLE_PERIOD_NS

    skills.on_step = capture
    try:
        capture()
        skills.pick(cube_pos, cube_yaw=0.0)
        if sim.body_pos(cube_name)[2] < cube_pos[2] + 0.05:
            raise RuntimeError("Scripted grasp did not lift the cube")
        skills.place(release_pos, yaw=0.0)
        skills.wait(0.5)
    finally:
        exterior.close()
        wrist.close()

    final_pos = sim.body_pos(cube_name)
    inside = np.all(np.abs(final_pos[:2] - target_pos[:2]) <= target.size[:2] - cube_half_size)
    on_table = abs(final_pos[2] - target_pos[2] - cube_half_size) < 0.005
    if not (inside and on_table):
        raise RuntimeError(f"Scripted transfer missed the blue square: {final_pos}")

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        prompt=PROMPT,
        joint_names=ARM_JOINTS,
        **{key: np.stack([sample[key] for sample in observations]) for key in observations[0]},
    )
    print(f"Transferred cube to {final_pos.round(4)} and saved {len(observations)} frame pairs to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "one_cube.npz")
    args = parser.parse_args()
    record(args.output)


if __name__ == "__main__":
    main()
