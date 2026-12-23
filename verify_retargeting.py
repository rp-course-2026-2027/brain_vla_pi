import csv
from pathlib import Path

from kinematics.forward import RobotKinematics
from kinematics.retargeting import MotionRetargeter
from kinematics.validation import CASES, run_case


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