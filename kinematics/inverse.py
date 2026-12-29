from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class IKResult:
    success: bool
    q: np.ndarray
    iterations: int
    position_error: float
    rotation_error: float
    reason: str
    target_position: np.ndarray | None = None
    target_rotation: np.ndarray | None = None


def pose_error(robot, q, target_position, target_rotation):

    position, rotation = robot.forward(q)

    e_position = target_position - position

    e_rotation = Rotation.from_matrix(
        target_rotation @ rotation.T
    ).as_rotvec()

    return np.concatenate((e_position, e_rotation))


def solve_ik(
    robot,
    target_position,
    target_rotation,
    q_initial=None,
    max_iterations=100,
    damping=0.01,
    max_step=0.15,
    position_tolerance=1e-4,
    rotation_tolerance=1e-3
):

    target_position = np.asarray(target_position, dtype=float)
    target_rotation = np.asarray(target_rotation, dtype=float)

    if target_position.shape != (3,):
        raise ValueError("Invalid target position shape")

    if target_rotation.shape != (3, 3):
        raise ValueError("Invalid target rotation shape")

    if not np.all(np.isfinite(target_position)):
        raise ValueError("Invalid target position")

    if not np.all(np.isfinite(target_rotation)):
        raise ValueError("Invalid target rotation")

    if (
        not np.allclose(
            target_rotation.T @ target_rotation,
            np.eye(3),
            atol=1e-6
        )
        or not np.isclose(np.linalg.det(target_rotation), 1.0)
    ):
        raise ValueError("Invalid rotation matrix")

    if q_initial is None:
        q = robot.q_home.copy()
    else:
        q = np.asarray(q_initial, dtype=float).copy()

    # Относительный вес положения и ориентации
    weights = np.array([
        1.0, 1.0, 1.0,
        0.3, 0.3, 0.3
    ])

    for iteration in range(max_iterations + 1):

        error = pose_error(
            robot,
            q,
            target_position,
            target_rotation
        )

        position_error = np.linalg.norm(error[:3])
        rotation_error = np.linalg.norm(error[3:])

        # Проверяем достижение заданной точности
        if (
            position_error <= position_tolerance
            and rotation_error <= rotation_tolerance
        ):
            return IKResult(
                True, q, iteration,
                position_error, rotation_error,
                "converged"
            )

        if iteration == max_iterations:
            break

        J = robot.jacobian(q)

        # Взвешенный якобиан и вектор ошибки
        J_weighted = weights[:, None] * J
        error_weighted = weights * error

        # Метод Damped Least Squares
        dq = J_weighted.T @ np.linalg.solve(
            J_weighted @ J_weighted.T
            + damping**2 * np.eye(6),
            error_weighted
        )

        # Ограничиваем размер итерационного шага
        step_norm = np.max(np.abs(dq))

        if step_norm > max_step:
            dq *= max_step / step_norm

        # Ищем шаг, уменьшающий ошибку
        current_cost = np.linalg.norm(error_weighted)
        accepted = False

        for alpha in [1.0, 0.5, 0.25, 0.125, 0.0625]:

            candidate = np.clip(
                q + alpha * dq,
                robot.q_min,
                robot.q_max
            )

            candidate_error = pose_error(
                robot,
                candidate,
                target_position,
                target_rotation
            )

            candidate_cost = np.linalg.norm(
                weights * candidate_error
            )

            if candidate_cost < current_cost:
                q = candidate
                accepted = True
                break

        if not accepted:
            return IKResult(
                False, q, iteration,
                position_error, rotation_error,
                "no_progress"
            )

    return IKResult(
        False, q, max_iterations,
        position_error, rotation_error,
        "max_iterations"
    )
