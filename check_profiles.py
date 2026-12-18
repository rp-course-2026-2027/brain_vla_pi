from pathlib import Path

import mujoco
import numpy as np
import yaml

BASE_DIR = Path(__file__).resolve().parent

for profile_name in ["panda.yaml", "tidybot.yaml"]:

    profile_path = BASE_DIR / "profiles" / profile_name

    with open(profile_path, encoding="utf-8") as file:
        profile = yaml.safe_load(file)

    model_path = BASE_DIR / profile["model_path"]

    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    # Загружаем начальную конфигурацию
    key_id = model.key(profile["home_key"]).id

    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    # Получаем индексы суставов манипулятора
    joint_ids = [
        model.joint(name).id
        for name in profile["arm_joints"]
    ]

    qpos_ids = model.jnt_qposadr[joint_ids]

    # Получаем положение и ориентацию TCP
    tcp = profile["tcp"]

    if tcp["type"] == "site":

        site_id = model.site(tcp["name"]).id

        position = data.site_xpos[site_id].copy()
        rotation = data.site_xmat[site_id].reshape(3, 3).copy()

    else:

        body_id = model.body(tcp["body"]).id

        body_position = data.xpos[body_id]
        rotation = data.xmat[body_id].reshape(3, 3)

        offset = np.array(tcp["offset"])

        position = body_position + rotation @ offset

    # Переходим из мировой системы координат
    # в систему координат основания робота
    base_id = model.body(profile["base_body"]).id

    base_position = data.xpos[base_id]
    base_rotation = data.xmat[base_id].reshape(3, 3)

    local_position = base_rotation.T @ (
        position - base_position
    )

    local_rotation = base_rotation.T @ rotation

    print("\n" + "=" * 50)
    print(profile["name"])
    print("=" * 50)

    print("Arm qpos indices:", qpos_ids)
    print("Home joint positions:", data.qpos[qpos_ids])
    print("TCP world position:", position)
    print("TCP base position:", local_position)
    print("TCP base rotation:\n", local_rotation)