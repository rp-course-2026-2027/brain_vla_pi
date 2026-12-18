import numpy as np

from kinematics.forward import RobotKinematics
from kinematics.inverse import solve_ik


for profile in ["panda.yaml", "tidybot.yaml"]:

    robot = RobotKinematics(profile)

    q_initial = robot.q_home.copy()

    p_initial, R_initial = robot.forward(q_initial)

    # Перемещаем захват на 3 см вдоль X
    target_position = (
        p_initial + np.array([0.03, 0.0, 0.0])
    )

    # Ориентацию оставляем неизменной
    target_rotation = R_initial.copy()

    result = solve_ik(
        robot,
        target_position,
        target_rotation,
        q_initial
    )

    p_actual, R_actual = robot.forward(result.q)

    print("\n" + "=" * 50)
    print("Robot:", robot.profile["name"])
    print("=" * 50)

    print("Success:", result.success)
    print("Reason:", result.reason)
    print("Iterations:", result.iterations)

    print("Initial position:", p_initial)
    print("Target position:", target_position)
    print("Actual position:", p_actual)

    print("Initial joints:", q_initial)
    print("Result joints:", result.q)
    print("Joint deltas:", result.q - q_initial)

    print("Position error:", result.position_error)
    print("Rotation error:", result.rotation_error)