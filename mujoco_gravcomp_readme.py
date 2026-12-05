"""What MuJoCo makes of the gravity-compensation snippet in the README of allex_model (pull request #21).

    python3 mujoco_gravcomp_readme.py <path to the model folder>      # the folder that holds mjcf/

Needs `pip install mujoco` (3.2 or newer, for MjSpec).
It loads mjcf/scene.xml twice: as published, and through the README snippet, which sets gravcomp = 1 on
every body except the world body. For both models it prints the number of bodies with gravity
compensation, and how far each left arm joint ends from its target when the position actuators alone
hold the arm for five seconds with the shoulder pitch at -90 degrees and every other target at zero.
"""

import math
import pathlib
import sys

import mujoco

HELD_JOINT_NAME = "L_Shoulder_Pitch_Joint"
HELD_TARGET_RADIANS = -math.pi / 2.0
HOLD_SECONDS = 5.0
LEFT_ARM_JOINT_NAMES = (
    "L_Shoulder_Pitch_Joint",
    "L_Shoulder_Roll_Joint",
    "L_Shoulder_Yaw_Joint",
    "L_Elbow_Joint",
    "L_Wrist_Yaw_Joint",
    "L_Wrist_Roll_Joint",
    "L_Wrist_Pitch_Joint",
)
DEGREES_PER_RADIAN = 180.0 / math.pi
NOT_FOUND = -1
ARGUMENT_COUNT_WITH_MODEL_FOLDER = 2
USAGE_ERROR_EXIT_CODE = 2


def model_as_published(scene_path: pathlib.Path) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(scene_path))


def model_with_readme_snippet(scene_path: pathlib.Path) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(scene_path))
    for body in spec.bodies:
        if body.name != "world":
            body.gravcomp = 1
    return spec.compile()


def joint_id_of(model: mujoco.MjModel, joint_name: str) -> int:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id == NOT_FOUND:
        raise ValueError(f"the model has no joint named {joint_name}")
    return int(joint_id)


def actuator_id_of_joint(model: mujoco.MjModel, joint_id: int) -> int:
    for actuator_id in range(model.nu):
        if int(model.actuator_trnid[actuator_id][0]) == joint_id:
            return actuator_id
    raise ValueError(f"no actuator drives joint {joint_id}")


def left_arm_errors_degrees_after_hold(model: mujoco.MjModel) -> dict[str, float]:
    data = mujoco.MjData(model)
    held_joint_id = joint_id_of(model, HELD_JOINT_NAME)
    held_actuator_id = actuator_id_of_joint(model, held_joint_id)
    data.qpos[int(model.jnt_qposadr[held_joint_id])] = HELD_TARGET_RADIANS
    data.ctrl[held_actuator_id] = HELD_TARGET_RADIANS
    step_count = round(HOLD_SECONDS / float(model.opt.timestep))
    for _ in range(step_count):
        mujoco.mj_step(model, data)
    error_degrees_by_joint: dict[str, float] = {}
    for joint_name in LEFT_ARM_JOINT_NAMES:
        joint_id = joint_id_of(model, joint_name)
        target_radians = 0.0
        if joint_name == HELD_JOINT_NAME:
            target_radians = HELD_TARGET_RADIANS
        position_radians = float(data.qpos[int(model.jnt_qposadr[joint_id])])
        error_degrees_by_joint[joint_name] = (target_radians - position_radians) * DEGREES_PER_RADIAN
    return error_degrees_by_joint


def print_hold_result(label: str, model: mujoco.MjModel) -> None:
    error_degrees_by_joint = left_arm_errors_degrees_after_hold(model)
    error_texts = []
    for joint_name in LEFT_ARM_JOINT_NAMES:
        error_texts.append(f"{joint_name} {error_degrees_by_joint[joint_name]:+.2f}")
    print(f"{label}: bodies {int(model.nbody)}, with gravity compensation (ngravcomp) {int(model.ngravcomp)}")
    print(f"   target minus position after {HOLD_SECONDS:.0f} s [deg]: " + ", ".join(error_texts))


def print_gravity_compensation_check(model_folder: pathlib.Path) -> None:
    scene_path = model_folder / "mjcf" / "scene.xml"
    print("mujoco", mujoco.__version__)
    print(
        f"hold: {HELD_JOINT_NAME} at {HELD_TARGET_RADIANS * DEGREES_PER_RADIAN:.0f} deg, every other target at 0,"
        " position actuators only"
    )
    print_hold_result("as published", model_as_published(scene_path))
    try:
        snippet_model = model_with_readme_snippet(scene_path)
    except Exception as error:  # noqa: BLE001  (the point of this check is whether the snippet runs)
        print(f"with the README snippet: the snippet failed: {type(error).__name__}: {error}")
        return
    print_hold_result("with the README snippet", snippet_model)


def main() -> None:
    if len(sys.argv) != ARGUMENT_COUNT_WITH_MODEL_FOLDER:
        print("usage: python3 mujoco_gravcomp_readme.py <path to the model folder>")
        sys.exit(USAGE_ERROR_EXIT_CODE)
    print_gravity_compensation_check(pathlib.Path(sys.argv[1]))


if __name__ == "__main__":
    main()
