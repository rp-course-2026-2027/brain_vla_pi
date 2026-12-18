import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from kinematics.forward import RobotKinematics
from kinematics.retargeting import MotionRetargeter


CASES = [
    ("hold", [0, 0, 0, 0, 0, 0, 0, 0], True, 0.0),

    ("joint1_positive",
     [0.5, 0, 0, 0, 0, 0, 0, 0], True, 0.0),

    ("joint1_negative",
     [-0.5, 0, 0, 0, 0, 0, 0, 0], True, 0.0),

    ("joint2_motion",
     [0, 0.25, 0, 0, 0, 0, 0, 0], True, 0.0),

    ("wrist_rotation",
     [0, 0, 0, 0, 0, 0, 0.25, 0], True, 0.0),

    ("combined_motion",
     [0.12, -0.1, 0.08, 0.05, 0, 0.03, 0, 0],
     True, 0.0),

    ("gripper_close",
     [0, 0, 0, 0, 0, 0, 0, 1], True, 1.0),

    ("gripper_half",
     [0, 0, 0, 0, 0, 0, 0, 0.5], False, 0.5)
]


def run_case(retargeter, name, action, binary, expected_gripper):

    panda = retargeter.panda
    tidybot = retargeter.tidybot

    q_panda = panda.q_home.copy()
    q_tidybot = tidybot.q_home.copy()

    p_p0, R_p0 = panda.forward(q_panda)
    p_t0, R_t0 = tidybot.forward(q_tidybot)

    # Независимо вычисляем ожидаемое движение Panda
    q_expected = q_panda + 0.2 * np.clip(
        np.array(action[:7]), -1, 1
    )

    p_expected, R_expected = panda.forward(q_expected)

    delta_expected = p_expected - p_p0
    rotation_expected = R_expected @ R_p0.T

    # Выполняем ретаргетинг
    result = retargeter.step(
        q_panda,
        q_tidybot,
        action,
        binary_gripper=binary
    )

    row = {
        "case": name,
        "success": result.success,
        "reason": result.ik.reason,
        "iterations": result.ik.iterations,
        "position_error_m": None,
        "rotation_error_rad": None,
        "expected_gripper": expected_gripper,
        "actual_gripper": result.gripper_closedness,
        "gripper_joint_target": result.gripper_joint_target,
        "reverse_success": None,
        "reverse_position_error_m": None,
        "reverse_rotation_error_rad": None
    }

    delta_actual = [None, None, None]

    if result.success:

        p_actual, R_actual = tidybot.forward(
            result.q_tidybot
        )

        delta_actual = p_actual - p_t0
        rotation_actual = R_actual @ R_t0.T

        row["position_error_m"] = np.linalg.norm(
            delta_expected - delta_actual
        )

        row["rotation_error_rad"] = (
            Rotation.from_matrix(
                rotation_expected @ rotation_actual.T
            ).magnitude()
        )

        # Проверяем обратное преобразование
        reverse = retargeter.tidybot_to_panda(
            result.q_tidybot,
            q_initial=q_panda
        )

        row["reverse_success"] = reverse.success
        row["reverse_position_error_m"] = reverse.position_error
        row["reverse_rotation_error_rad"] = reverse.rotation_error

    for i, axis in enumerate("xyz"):

        row[f"expected_d{axis}_m"] = delta_expected[i]
        row[f"actual_d{axis}_m"] = delta_actual[i]

    return row


def main():

    panda = RobotKinematics("panda.yaml")
    tidybot = RobotKinematics("tidybot.yaml")

    retargeter = MotionRetargeter(panda, tidybot)

    rows = [
        run_case(retargeter, *case)
        for case in CASES
    ]

    results_dir = Path(__file__).resolve().parent / "results"

    results_dir.mkdir(exist_ok=True)

    output = results_dir / "week1_retargeting.csv"

    with open(output, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    for row in rows:

        print(
            row["case"],
            "success:", row["success"],
            "position error:", row["position_error_m"],
            "rotation error:", row["rotation_error_rad"]
        )

    print("\nSaved:", output)


if __name__ == "__main__":
    main()