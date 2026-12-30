from execution.execution_log import PacketTrace, measured_pose
import time

from pathlib import Path

import mujoco.viewer
import numpy as np

from execution.chunk_executor import ChunkExecutor
from execution.tidybot_controller import TidyBotController

from kinematics.forward import RobotKinematics
from kinematics.retargeting import MotionRetargeter

from vla.contracts import (
    JOINTS,
    GRIPPER,
    validate_observation,
    validate_response,
)

from vla.observations import load_observation

from vla_mock.policy import (
    ScriptedPolicy,
    panda_positions,
)


ROOT = Path(__file__).resolve().parents[1]

ACTION_DURATION = 0.15

SETTLE_DURATION = 0.5


np.set_printoptions(
    precision=6,
    suppress=True,
)


def create_scenario(robot):

    home = robot.q_home.copy()

    left = home.copy()
    left[0] += 0.2

    right = home.copy()
    right[0] -= 0.2

    opened = np.array([0.0])

    closed = np.array([0.8])

    phases = [

        (
            "1. HOLD HOME",
            True,
            [(1.0, opened)],
        ),

        (
            "2. MOVE LEFT",
            False,
            [(1.0, left)],
        ),

        (
            "3. CLOSE GRIPPER",
            True,
            [(1.0, closed)],
        ),

        (
            "4. HOLD CLOSED",
            True,
            [(1.0, closed)],
        ),

        (
            "5. MOVE RIGHT",
            False,
            [(1.0, right)],
        ),

        (
            "6. OPEN GRIPPER",
            True,
            [(1.0, opened)],
        ),

        (
            "7. RETURN HOME",
            False,
            [(1.0, home)],
        ),
    ]

    return phases, closed


def simulate_realtime(
    controller,
    viewer,
    duration,
):

    steps = max(
        1,
        round(duration / controller.timestep),
    )

    start = time.perf_counter()

    for i in range(steps):

        if not viewer.is_running():
            raise KeyboardInterrupt

        controller.step()

        if i % 8 == 0:
            viewer.sync()

        expected = (
            start
            + (i + 1) * controller.timestep
        )

        remaining = (
            expected - time.perf_counter()
        )

        if remaining > 0:
            time.sleep(remaining)

    viewer.sync()


def main():

    print("=" * 70)
    print("TIDYBOT SCRIPTED POLICY DEMO")
    print("=" * 70)

    panda = RobotKinematics("panda.yaml")

    tidybot = RobotKinematics("tidybot.yaml")

    retargeter = MotionRetargeter(
        panda,
        robot=tidybot,
    )

    executor = ChunkExecutor(retargeter)

    controller = TidyBotController()

    scenario, grasp_reference = (
        create_scenario(tidybot)
    )

    policy_phases = [
        (hand_only, points)
        for _, hand_only, points in scenario
    ]

    policy = ScriptedPolicy(
        retargeter,
        policy_phases,
        grasp_reference=grasp_reference,
    )

    observation = load_observation(
        str(ROOT / "data" / "one_cube.npz")
    )

    q_panda = panda.q_home.copy()

    total_accepted = 0

    total_dropped = 0

    completed_phases = 0

    endpoint_errors = []

    from datetime import datetime
    folder = ROOT / "results" / datetime.now().strftime("tidybot_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    path = folder / "tidybot_execution.jsonl"
    print("Execution log:", path)

    with mujoco.viewer.launch_passive(
        controller.model,
        controller.data,
    ) as viewer:

        viewer.cam.distance = 2.2

        viewer.cam.azimuth = 135

        viewer.cam.elevation = -25

        viewer.cam.lookat[:] = [
            0.25,
            0.0,
            0.5,
        ]

        try:

            print("\nStabilizing robot...")

            simulate_realtime(
                controller,
                viewer,
                2.0,
            )

            initial_tcp = (
                controller.get_tcp_position()
            )

            print("Initial TCP:", initial_tcp)

            def on_command(command):

                controller.apply_command(
                    command
                )

                simulate_realtime(
                    controller,
                    viewer,
                    ACTION_DURATION,
                )

            for packet_id, (name, hand_only, points) in enumerate(scenario):

                print("\n" + "=" * 70)

                print(name)

                print("=" * 70)

                # Текущее физическое состояние.
                measured_q = (
                    controller.get_arm_positions()
                )

                commanded_q = (
                    controller.get_arm_targets()
                )

                # Преобразование TidyBot -> Panda.
                q_panda = panda_positions(
                    retargeter,
                    measured_q,
                    q_panda,
                )

                observation[JOINTS] = np.asarray(
                    q_panda,
                    dtype=np.float64,
                )

                gripper = (
                    retargeter.robot_gripper_to_droid(
                        controller.get_gripper_position()
                    )
                )

                observation[GRIPPER] = np.array(
                    [gripper],
                    dtype=np.float32,
                )

                validate_observation(
                    observation
                )

                # Получаем действия непосредственно
                # от сценарной политики команды.
                reply = policy.infer(
                    observation
                )

                actions = validate_response(
                    reply
                )["actions"]

                print(
                    "Policy:",
                    type(policy).__name__,
                )

                print(
                    "Actions shape:",
                    actions.shape,
                )

                print(
                    "Maximum arm action:",
                    np.max(np.abs(actions[:, :7])),
                )

                print(
                    "Gripper action:",
                    actions[0, 7],
                )

                # Последовательное исполнение пакета.
                result = executor.execute(
                    action_chunk=actions,
                    q_panda=q_panda,
                    q_robot=commanded_q,
                    on_command=on_command,
                    trace=PacketTrace(path, packet_id, name, tidybot, controller),
                )

                total_accepted += (
                    result.accepted_count
                )

                total_dropped += (
                    result.dropped_count
                )

                q_panda = (
                    result.final_q_panda.copy()
                )

                simulate_realtime(
                    controller,
                    viewer,
                    SETTLE_DURATION,
                )

                # Фактическое положение TCP.
                actual_tcp, _ = measured_pose(controller, tidybot)

                # Расчётное положение TCP.
                target_tcp, _ = tidybot.forward(
                    result.final_q_robot
                )

                tcp_error = np.linalg.norm(
                    actual_tcp - target_tcp
                ) * 1000

                endpoint_errors.append(
                    tcp_error
                )

                print(
                    "Success:",
                    result.success,
                )

                print(
                    "Reason:",
                    result.reason,
                )

                print(
                    "Accepted:",
                    result.accepted_count,
                )

                print(
                    "Rejected index:",
                    result.rejected_index,
                )

                print(
                    "Dropped:",
                    result.dropped_count,
                )

                print(
                    "Target TCP:",
                    target_tcp,
                )

                print(
                    "Actual TCP:",
                    actual_tcp,
                )

                print(
                    "TCP tracking error (mm):",
                    tcp_error,
                )

                print(
                    "Gripper position:",
                    controller.get_gripper_position(),
                )

                print(
                    "Gripper target:",
                    controller.get_gripper_target(),
                )

                if not result.success:

                    print(
                        "Execution stopped:",
                        result.reason,
                    )

                    break

                completed_phases += 1

            final_tcp = (
                controller.get_tcp_position()
            )

            return_error = np.linalg.norm(
                final_tcp - initial_tcp
            ) * 1000

            print("\n" + "=" * 70)
            print("FINAL SUMMARY")
            print("=" * 70)

            print(
                "Completed phases:",
                completed_phases,
                "/",
                len(scenario),
            )

            print(
                "Total accepted actions:",
                total_accepted,
            )

            print(
                "Total dropped actions:",
                total_dropped,
            )

            print(
                "Initial TCP:",
                initial_tcp,
            )

            print(
                "Final TCP:",
                final_tcp,
            )

            print(
                "Return error (mm):",
                return_error,
            )

            if endpoint_errors:

                print(
                    "Mean TCP error (mm):",
                    np.mean(endpoint_errors),
                )

                print(
                    "Maximum TCP error (mm):",
                    np.max(endpoint_errors),
                )

            print(
                "Simulation time:",
                controller.data.time,
            )

            if completed_phases == len(scenario):

                print("\nDEMO COMPLETED")

            else:

                print("\nDEMO INCOMPLETE")

            print("Close viewer to exit.")

            while viewer.is_running():

                viewer.sync()

                time.sleep(0.03)

        except KeyboardInterrupt:

            print("\nSimulation stopped.")


if __name__ == "__main__":
    main()
