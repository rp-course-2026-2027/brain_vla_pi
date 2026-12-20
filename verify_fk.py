import numpy as np

from kinematics.forward import RobotKinematics


for profile in ["panda.yaml", "tidybot.yaml"]:

    robot = RobotKinematics(profile)

    # Начальное состояние
    q_initial = robot.q_home.copy()

    p_initial, R_initial = robot.forward(q_initial)

    # Поворачиваем первый сустав на 0.1 рад
    q_new = q_initial.copy()
    q_new[0] += 0.1

    p_new, R_new = robot.forward(q_new)

    displacement = p_new - p_initial

    print("\nRobot:", robot.profile["name"])
    print("Initial position:", p_initial)
    print("New position:", p_new)
    print("Displacement:", displacement)
    print("Distance:", np.linalg.norm(displacement))
    print("New rotation:\n", R_new)