"""Record the shared youBot reference transfer as paired observations for VLA."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import mujoco
import numpy as np

from youbot_sim.physics import Simulation
from youbot_sim.platform import ROBOTS, Platform
from youbot_sim.reference import transfer
from youbot_sim.scene import WORKCELLS, ZONE_HALF, cameras_for
from youbot_sim.trajectory import Execution, Trajectory


PROMPT = "Pick up the red cube and place it on the blue square."
SAMPLE_PERIOD_NS = 200_000_000
MUJOCO_FROM_OPTICAL = np.diag([1.0, -1.0, -1.0])


def record(output, robot="youbot"):
    platform = Platform(robot=robot)
    cameras = cameras_for(robot)
    sim = Simulation(platform, cameras)
    observations = []
    next_stamp_ns = 0

    with ExitStack() as stack:
        renderers = {
            name: stack.enter_context(mujoco.Renderer(sim.model, width=camera.width, height=camera.height))
            for name, camera in cameras.items()
        }

        def capture():
            nonlocal next_stamp_ns
            stamp_ns = round(sim.data.time * 1e9)
            if stamp_ns < next_stamp_ns:
                return
            sim.sync()
            fingers = sim.positions(platform.gripper.joints)
            opening = (fingers - platform.gripper.lower) / (platform.gripper.upper - platform.gripper.lower)
            sample = {
                "stamp_ns": stamp_ns,
                "joint_position_rad": sim.positions(platform.arm.joints),
                "finger_position_m": fingers,
                "gripper_closure": float(1 - np.clip(opening, 0, 1).mean()),
            }
            for name, renderer in renderers.items():
                renderer.update_scene(sim.data, camera=name)
                sample[f"rgb_{name}"] = renderer.render().copy()
                camera = sim.data.camera(name)
                world_from_optical = np.eye(4)
                world_from_optical[:3, :3] = camera.xmat.reshape(3, 3) @ MUJOCO_FROM_OPTICAL
                world_from_optical[:3, 3] = camera.xpos
                sample[f"world_from_{name}_optical"] = world_from_optical
            observations.append(sample)
            next_stamp_ns += SAMPLE_PERIOD_NS

        capture()
        for controller, points in transfer(platform):
            trajectory = Trajectory(controller, sim.positions(controller.joints), controller.joints, points)
            execution = Execution(trajectory, sim.data.time)
            while (result := execution.update(sim)) is None:
                sim.step()
                capture()
            if result != "succeeded":
                raise RuntimeError(f"Reference {controller.name} trajectory {result}")

        settle_until = sim.data.time + 0.5
        while sim.data.time < settle_until:
            sim.step()
            capture()

    sim.sync()
    cube = sim.cube
    target = WORKCELLS[robot].target
    if np.max(np.abs(cube[:2] - target[:2])) >= ZONE_HALF or abs(cube[2] - target[2]) >= 0.005:
        raise RuntimeError(f"Reference transfer missed the blue square: {cube}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        np.savez_compressed(
            stream,
            robot=robot,
            prompt=PROMPT,
            joint_names=platform.arm.joints,
            finger_names=platform.gripper.joints,
            **{key: np.stack([sample[key] for sample in observations]) for key in observations[0]},
        )
    print(f"Transferred cube to {cube.round(4)} and saved {len(observations)} frame pairs to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/youbot_one_cube.npz"))
    parser.add_argument("--robot", choices=ROBOTS, default="youbot")
    args = parser.parse_args()
    record(args.output, args.robot)


if __name__ == "__main__":
    main()
