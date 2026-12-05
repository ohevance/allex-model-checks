"""MuJoCo's own numbers for compare_arm_statics.py: gravity torque and inertia about each left arm joint.

    python3 mujoco_arm_statics.py <model folder> --arm-inertials-from <older model folder>

Needs mujoco and numpy, and mjcf_inertials.py next to this file. It only reads the files.

B is the model as MuJoCo loads it. A is the same model after the mass, the centre of mass and the inertia of
the five arm links of each side (shoulder pitch link to forearm) were overwritten in memory with the values
of the older model; everything else is the same in A and B.

The gravity torque is -qfrc_bias at zero velocity. The inertia about the axis is the diagonal entry of the
joint-space inertia matrix (read with mj_mulM) minus the armature of that joint. After the first line, the
output has the layout of compare_arm_statics.py, so the two can be compared line by line.
"""

import pathlib
import sys

import mujoco
import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import mjcf_inertials  # noqa: E402

REPLACE_OPTION = "--arm-inertials-from"
ARGUMENT_COUNT_WITH_REPLACE_OPTION = 4
REPLACE_OPTION_POSITION = 2
USAGE_ERROR_EXIT_CODE = 2
WORLD_BODY_ID = 0
INERTIAL_FRAME_IS_NOT_THE_BODY_FRAME = 0


def model_of(model_folder: pathlib.Path) -> mujoco.MjModel:
    """Load the robot model of a model folder."""
    return mujoco.MjModel.from_xml_path(str(mjcf_inertials.model_file_of(model_folder)))


def joint_id_of(model: mujoco.MjModel, joint_name: str) -> int:
    """Id of a joint, or an error that names the joint."""
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id < 0:
        raise ValueError(f"the model has no joint named {joint_name}")
    return int(joint_id)


def overwrite_arm_inertials(model: mujoco.MjModel, older_records: list[mjcf_inertials.BodyRecord]) -> int:
    """Write the inertials of the older model's arm links into the loaded model; returns how many bodies."""
    older_index_by_joint = mjcf_inertials.index_by_joint_name(older_records)
    replaced_count = 0
    for joint_name in mjcf_inertials.arm_link_joint_names():
        older_record = older_records[older_index_by_joint[joint_name]]
        principal_moments, principal_quaternion = mjcf_inertials.principal_frame_of(older_record.inertia_matrix)
        body_id = int(model.jnt_bodyid[joint_id_of(model, joint_name)])
        model.body_mass[body_id] = older_record.mass
        model.body_ipos[body_id] = older_record.center_of_mass
        model.body_iquat[body_id] = principal_quaternion
        model.body_inertia[body_id] = principal_moments
        if hasattr(model, "body_sameframe"):
            model.body_sameframe[body_id] = INERTIAL_FRAME_IS_NOT_THE_BODY_FRAME
        replaced_count += 1
    return replaced_count


def is_at_or_below(model: mujoco.MjModel, body_id: int, top_body_id: int) -> bool:
    """Whether a body is `top_body_id` itself or hangs below it."""
    current_body_id = body_id
    while current_body_id != WORLD_BODY_ID:
        if current_body_id == top_body_id:
            return True
        current_body_id = int(model.body_parentid[current_body_id])
    return False


def mass_below_of(model: mujoco.MjModel, top_body_id: int) -> float:
    """Total mass of a body and of the bodies below it."""
    total_mass = 0.0
    for body_id in range(model.nbody):
        if is_at_or_below(model, body_id, top_body_id):
            total_mass += float(model.body_mass[body_id])
    return total_mass


def joint_loads_of(model: mujoco.MjModel, pose: dict[str, float]) -> dict[str, tuple[float, float, float]]:
    """For each left arm joint: gravity torque [N m], inertia about the axis [kg m^2], mass below [kg]."""
    data = mujoco.MjData(model)
    for joint_name, joint_angle in pose.items():
        data.qpos[int(model.jnt_qposadr[joint_id_of(model, joint_name)])] = joint_angle
    mujoco.mj_forward(model, data)
    loads = {}
    for joint_name in mjcf_inertials.LEFT_ARM_JOINT_NAMES:
        joint_id = joint_id_of(model, joint_name)
        dof_index = int(model.jnt_dofadr[joint_id])
        unit_velocity = numpy.zeros(model.nv)
        unit_velocity[dof_index] = 1.0
        inertia_times_velocity = numpy.zeros(model.nv)
        mujoco.mj_mulM(model, data, inertia_times_velocity, unit_velocity)
        gravity_torque = -float(data.qfrc_bias[dof_index])
        axis_inertia = float(inertia_times_velocity[dof_index]) - float(model.dof_armature[dof_index])
        loads[joint_name] = (gravity_torque, axis_inertia, mass_below_of(model, int(model.jnt_bodyid[joint_id])))
    return loads


def statics_rows_of(
    model_a: mujoco.MjModel, model_b: mujoco.MjModel, pose: dict[str, float]
) -> list[mjcf_inertials.StaticsRow]:
    """One row for each left arm joint at one pose."""
    loads_a = joint_loads_of(model_a, pose)
    loads_b = joint_loads_of(model_b, pose)
    rows = []
    for joint_name in mjcf_inertials.LEFT_ARM_JOINT_NAMES:
        torque_a, inertia_a, mass_a = loads_a[joint_name]
        torque_b, inertia_b, mass_b = loads_b[joint_name]
        rows.append(mjcf_inertials.StaticsRow(joint_name, torque_a, torque_b, inertia_a, inertia_b, mass_a, mass_b))
    return rows


def main() -> None:
    """Print MuJoCo's version, what A and B are, and the table for every pose."""
    arguments = sys.argv
    has_replace_form = len(arguments) == ARGUMENT_COUNT_WITH_REPLACE_OPTION
    if not has_replace_form or arguments[REPLACE_OPTION_POSITION] != REPLACE_OPTION:
        print(f"usage: python3 mujoco_arm_statics.py <model folder> {REPLACE_OPTION} <older model folder>")
        sys.exit(USAGE_ERROR_EXIT_CODE)
    model_text = arguments[1]
    older_text = arguments[REPLACE_OPTION_POSITION + 1]
    model_b = model_of(pathlib.Path(model_text))
    model_a = model_of(pathlib.Path(model_text))
    older_records = mjcf_inertials.body_records_of(pathlib.Path(older_text))
    replaced_count = overwrite_arm_inertials(model_a, older_records)
    print(f"mujoco {mujoco.__version__}")
    for header_line in mjcf_inertials.header_lines_for_replaced_inertials(model_text, older_text, replaced_count):
        print(header_line)
    for pose_name, pose in mjcf_inertials.POSES:
        mjcf_inertials.print_statics_table(pose_name, statics_rows_of(model_a, model_b, pose))


if __name__ == "__main__":
    main()
