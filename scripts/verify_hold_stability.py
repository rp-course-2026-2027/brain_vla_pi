from pathlib import Path

import numpy as np

from execution.chunk_executor import ChunkExecutor
from execution.tidybot_controller import TidyBotController

from kinematics.forward import RobotKinematics
from kinematics.retargeting import MotionRetargeter

from vla import create_policy

from vla.contracts import (
    JOINTS,
    GRIPPER,
    validate_observation,
    validate_response,
)

from vla.observations import load_observation


ROOT = Path(__file__).resolve().parents[1]

PACKETS = 10

ACTION_DURATION = 0.2


panda = RobotKinematics("panda.yaml")
tidybot = RobotKinematics("tidybot.yaml")

retargeter = MotionRetargeter(
    panda,
    robot=tidybot,
)

executor = ChunkExecutor(retargeter)


def run_experiment(use_commanded_state):

    controller = TidyBotController()

    controller.simulate(2.0)

    initial_tcp = controller.get_tcp_position()

    observation = load_observation(
        str(ROOT / "data" / "one_cube.npz")
    )

    policy = create_policy()

    q_panda = panda.q_home.copy()

    results = []

    try:

        for packet_index in range(PACKETS):

            measured_q = controller.get_arm_positions()

            commanded_q = controller.get_arm_targets()

            reverse = retargeter.robot_to_panda(
                measured_q,
                q_initial=q_panda,
            )

            if not reverse.success:
                raise RuntimeError(
                    f"Reverse IK failed: {reverse.reason}"
                )

            q_panda = reverse.q.copy()

            observation[JOINTS] = np.asarray(
                q_panda,
                dtype=np.float32,
            )

            gripper = (
                retargeter.robot_gripper_to_droid(
                    controller.get_gripper_position()
                )
            )

            observation[GRIPPER] = np.full_like(
                observation[GRIPPER],
                gripper,
                dtype=np.float32,
            )

            validate_observation(observation)

            response = validate_response(
                policy.infer(observation)
            )

            actions = response["actions"]

            if np.any(actions[:, :7] != 0):
                raise RuntimeError(
                    "Expected a zero-motion policy"
                )

            if use_commanded_state:

                execution_q = commanded_q

            else:

                execution_q = measured_q

            def on_command(command):

                controller.apply_command(command)

                controller.simulate(
                    ACTION_DURATION
                )

            result = executor.execute(
                action_chunk=actions,
                q_panda=q_panda,
                q_robot=execution_q,
                on_command=on_command,
            )

            if not result.success:
                raise RuntimeError(result.reason)

            controller.simulate(0.5)

            current_tcp = controller.get_tcp_position()

            displacement = np.linalg.norm(
                current_tcp - initial_tcp
            )

            results.append({
                "packet": packet_index + 1,
                "height_mm": current_tcp[2] * 1000,
                "displacement_mm": displacement * 1000,
            })

    finally:

        policy.close()

    return results


def main():

    print("=" * 70)
    print("HOLD STABILITY EXPERIMENT")
    print("=" * 70)

    print("\nRunning measured-state approach...")

    measured_results = run_experiment(
        use_commanded_state=False
    )

    print("Running commanded-state approach...")

    commanded_results = run_experiment(
        use_commanded_state=True
    )

    print("\n" + "=" * 70)

    print(
        f"{'Packet':<10}"
        f"{'Measured drift (mm)':<25}"
        f"{'Commanded drift (mm)':<25}"
    )

    print("-" * 70)

    for old, new in zip(
        measured_results,
        commanded_results,
    ):

        print(
            f"{old['packet']:<10}"
            f"{old['displacement_mm']:<25.6f}"
            f"{new['displacement_mm']:<25.6f}"
        )

    print("=" * 70)

    old_drift = measured_results[-1][
        "displacement_mm"
    ]

    new_drift = commanded_results[-1][
        "displacement_mm"
    ]

    print("\nFINAL RESULTS")

    print(
        "Measured-state final drift (mm):",
        old_drift,
    )

    print(
        "Commanded-state final drift (mm):",
        new_drift,
    )

    if old_drift > 0:

        improvement = (
            1 - new_drift / old_drift
        ) * 100

        print(
            f"Drift reduction: {improvement:.4f}%"
        )

    print(
        "Total packets per experiment:",
        PACKETS,
    )

    print(
        "Total actions per experiment:",
        PACKETS * 15,
    )


if __name__ == "__main__":
    main()