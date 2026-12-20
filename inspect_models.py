from pathlib import Path
import mujoco

BASE_DIR = Path(__file__).resolve().parent

MODELS = {
    "Panda": BASE_DIR / "external/mujoco_menagerie/franka_emika_panda/scene.xml",
    "TidyBot": BASE_DIR / "external/mujoco_menagerie/stanford_tidybot/scene.xml"
}

JOINT_TYPES = {
    0: "free",
    1: "ball",
    2: "slide",
    3: "hinge"
}

for name, path in MODELS.items():

    model = mujoco.MjModel.from_xml_path(str(path))

    print("\n" + "=" * 70)
    print(f"ROBOT: {name}")
    print("=" * 70)

    print("\n--- JOINTS ---")

    for i in range(model.njnt):

        joint_name = model.joint(i).name
        joint_type = JOINT_TYPES[int(model.jnt_type[i])]

        body_id = model.jnt_bodyid[i]
        body_name = model.body(body_id).name

        axis = model.jnt_axis[i]
        qpos_index = model.jnt_qposadr[i]
        qvel_index = model.jnt_dofadr[i]

        limits = (
            model.jnt_range[i]
            if model.jnt_limited[i]
            else "unlimited"
        )

        print(f"\nJoint {i}: {joint_name}")
        print(f"  Type: {joint_type}")
        print(f"  Body: {body_name}")
        print(f"  Axis: {axis}")
        print(f"  Limits: {limits}")
        print(f"  qpos index: {qpos_index}")
        print(f"  qvel index: {qvel_index}")

    print("\n--- SITES ---")

    for i in range(model.nsite):

        site_name = model.site(i).name
        body_name = model.body(model.site_bodyid[i]).name

        print(
            f"{i}: {site_name}, "
            f"body={body_name}, "
            f"pos={model.site_pos[i]}"
        )

    print("\n--- KEYFRAMES ---")

    for i in range(model.nkey):
        print(f"{model.key(i).name}: {model.key_qpos[i]}")