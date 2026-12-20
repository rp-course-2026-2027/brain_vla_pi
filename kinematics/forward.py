from pathlib import Path

import mujoco
import numpy as np
import yaml


BASE_DIR = Path(__file__).resolve().parents[1]


class RobotKinematics:

    def __init__(self, profile_name, *, model=None, home_qpos=None):

        if isinstance(profile_name, dict):
            self.profile = profile_name
        else:
            profile_path = BASE_DIR / "profiles" / profile_name
            with open(profile_path, encoding="utf-8") as file:
                self.profile = yaml.safe_load(file)

        if model is None:
            model_path = BASE_DIR / self.profile["model_path"]
            model = mujoco.MjModel.from_xml_path(str(model_path))
        self.model = model

        self.data = mujoco.MjData(self.model)

        # Индексы суставов манипулятора
        self.joint_ids = [
            self.model.joint(name).id
            for name in self.profile["arm_joints"]
        ]

        self.qpos_ids = self.model.jnt_qposadr[
            self.joint_ids
        ]

        self.dof_ids = self.model.jnt_dofadr[
            self.joint_ids
        ]

        # Пределы суставов
        limited = self.model.jnt_limited[self.joint_ids]
        ranges = self.model.jnt_range[self.joint_ids]

        self.q_min = np.where(
            limited, ranges[:, 0], -np.inf
        )

        self.q_max = np.where(
            limited, ranges[:, 1], np.inf
        )

        # Начальная конфигурация
        self.home_id = self.model.key(self.profile["home_key"]).id if home_qpos is None else None
        self.home_qpos = None if home_qpos is None else np.asarray(home_qpos, dtype=float).copy()
        self.reset()

        self.q_home = self.data.qpos[
            self.qpos_ids
        ].copy()

        self.base_id = self.model.body(
            self.profile["base_body"]
        ).id

    def reset(self):
        if self.home_id is None:
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[:] = self.home_qpos
        else:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_id)

    def forward(self, q):

        q = np.asarray(q, dtype=float)

        # Проверяем входные данные
        if q.shape != self.q_home.shape:
            raise ValueError("Invalid joint vector shape")

        if not np.all(np.isfinite(q)):
            raise ValueError("Non-finite joint positions")

        if np.any(q < self.q_min) or np.any(q > self.q_max):
            raise ValueError("Joint limits exceeded")

        # Возвращаем остальные суставы в начальное состояние
        self.reset()

        # Устанавливаем углы манипулятора
        self.data.qpos[self.qpos_ids] = q

        # Пересчитываем кинематику
        mujoco.mj_forward(self.model, self.data)

        tcp = self.profile["tcp"]

        if tcp["type"] == "site":

            site_id = self.model.site(tcp["name"]).id

            position = self.data.site_xpos[site_id].copy()
            rotation = self.data.site_xmat[site_id].reshape(3, 3)

        else:

            body_id = self.model.body(tcp["body"]).id

            body_position = self.data.xpos[body_id]
            rotation = self.data.xmat[body_id].reshape(3, 3)

            position = (
                body_position
                + rotation @ np.array(tcp["offset"])
            )

        # Переводим позу TCP в систему основания
        base_position = self.data.xpos[self.base_id]

        base_rotation = self.data.xmat[
            self.base_id
        ].reshape(3, 3)

        local_position = base_rotation.T @ (
            position - base_position
        )

        local_rotation = base_rotation.T @ rotation

        return local_position, local_rotation

    def jacobian(self, q):

        # Устанавливаем конфигурацию робота
        local_position, _ = self.forward(q)

        # Полные якобианы модели
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))

        tcp = self.profile["tcp"]

        base_position = self.data.xpos[self.base_id]

        base_rotation = self.data.xmat[
            self.base_id
        ].reshape(3, 3)

        if tcp["type"] == "site":

            site_id = self.model.site(tcp["name"]).id

            mujoco.mj_jacSite(
                self.model,
                self.data,
                jacp,
                jacr,
                site_id
            )

        else:

            body_id = self.model.body(tcp["body"]).id

            # Положение TCP в мировых координатах
            world_position = (
                base_position
                + base_rotation @ local_position
            )

            mujoco.mj_jac(
                self.model,
                self.data,
                jacp,
                jacr,
                world_position,
                body_id
            )

        # Оставляем только суставы манипулятора
        jacp = jacp[:, self.dof_ids]
        jacr = jacr[:, self.dof_ids]

        # Переход в систему координат основания
        jacp = base_rotation.T @ jacp
        jacr = base_rotation.T @ jacr

        return np.vstack((jacp, jacr))
