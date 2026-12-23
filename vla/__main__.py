"""Check a saved observation without starting ROS or sending trajectories."""
import argparse
from contextlib import closing
from pathlib import Path

import numpy as np

from . import create_policy
from .observations import load_observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("deterministic", "openpi"), default="deterministic")
    parser.add_argument("--input", type=Path, default=Path("data/one_cube.npz"))
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--timeout", type=float, default=5)
    parser.add_argument("--connect-timeout", type=float, default=10)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--save-observation", type=Path)
    args = parser.parse_args()
    obs = load_observation(args.input, args.frame)
    if args.save_observation:
        args.save_observation.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save_observation, **obs)
    with closing(create_policy(args.backend, host=args.host, port=args.port,
                                timeout=args.timeout, connect_timeout=args.connect_timeout)) as policy:
        actions = policy.infer(obs)["actions"]
        if args.backend == "deterministic":
            np.testing.assert_array_equal(actions, policy.infer(obs)["actions"])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, actions=actions)
    print(f"PASS {args.backend} frame={args.frame} {actions.shape} {actions.dtype}")


if __name__ == "__main__":
    main()
