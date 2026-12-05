"""Gravity torque and inertia about each left arm joint, for two sets of inertials.

    python3 compare_arm_statics.py <model folder A> <model folder B>
    python3 compare_arm_statics.py <model folder> --arm-inertials-from <older model folder>

Needs numpy, and mjcf_inertials.py next to this file. It only reads the mjcf/ALLEX.xml files.

The second form answers one question: what do the inertials of the arm links alone change? A is the model
with the inertials of the five arm links of each side (shoulder pitch link to forearm) taken from the older
model, B is the model as published; everything else is the same in A and B.

For three poses and each of the seven left arm joints it prints
  gravity torque = joint axis . sum over the bodies below the joint of (centre of mass - joint) x (mass x gravity)
  inertia about the axis = moment of inertia of the bodies below the joint about the joint axis, taken as one rigid body
The torque needed to hold the pose is the gravity torque with the opposite sign. Coupled joints stay at zero.
"""

import dataclasses
import pathlib
import sys

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import mjcf_inertials  # noqa: E402

GRAVITY = numpy.array([0.0, 0.0, -9.81])
REPLACE_OPTION = "--arm-inertials-from"
ARGUMENT_COUNT_WITH_TWO_FOLDERS = 3
ARGUMENT_COUNT_WITH_REPLACE_OPTION = 4
REPLACE_OPTION_POSITION = 2
USAGE_ERROR_EXIT_CODE = 2


@dataclasses.dataclass
class WorldFrames:
    """Where every body is at one pose: its origin, its frame after the joint turn, and its joint axis."""

    positions: list[numpy.ndarray]
    rotations: list[numpy.ndarray]
    joint_axes: list[numpy.ndarray | None]


def world_frames_of(records: list[mjcf_inertials.BodyRecord], pose: dict[str, float]) -> WorldFrames:
    """Forward kinematics; joints that the pose does not name stay at zero."""
    frames = WorldFrames([], [], [])
    for record in records:
        parent_position = numpy.zeros(3)
        parent_rotation = numpy.eye(3)
        if record.parent_index != mjcf_inertials.NO_PARENT:
            parent_position = frames.positions[record.parent_index]
            parent_rotation = frames.rotations[record.parent_index]
        position = parent_position + parent_rotation @ record.position_in_parent
        rotation = parent_rotation @ record.rotation_in_parent
        joint_axis_in_world = None
        if record.joint_name is not None:
            joint_axis_in_world = rotation @ record.joint_axis
            joint_angle = pose.get(record.joint_name, 0.0)
            rotation = rotation @ mjcf_inertials.rotation_about_axis(record.joint_axis, joint_angle)
        frames.positions.append(position)
        frames.rotations.append(rotation)
        frames.joint_axes.append(joint_axis_in_world)
    return frames


def indices_below(records: list[mjcf_inertials.BodyRecord], top_index: int) -> list[int]:
    """The body `top_index` and every body that hangs below it."""
    selected_indices = [top_index]
    for index in range(top_index + 1, len(records)):
        if records[index].parent_index in selected_indices:
            selected_indices.append(index)
    return selected_indices


def joint_load_of(
    records: list[mjcf_inertials.BodyRecord], frames: WorldFrames, joint_name: str
) -> tuple[float, float, float]:
    """Gravity torque about the joint axis [N m], inertia about the axis [kg m^2], mass below the joint [kg]."""
    joint_body_index = mjcf_inertials.index_by_joint_name(records)[joint_name]
    joint_position = frames.positions[joint_body_index]
    joint_axis = frames.joint_axes[joint_body_index]
    unit_axis = joint_axis / numpy.linalg.norm(joint_axis)
    gravity_torque = 0.0
    axis_inertia = 0.0
    mass_below = 0.0
    for index in indices_below(records, joint_body_index):
        record = records[index]
        if record.mass <= 0:
            continue
        rotation = frames.rotations[index]
        center_in_world = frames.positions[index] + rotation @ record.center_of_mass
        inertia_in_world = rotation @ record.inertia_matrix @ rotation.T
        lever = center_in_world - joint_position
        gravity_torque += float(unit_axis @ numpy.cross(lever, record.mass * GRAVITY))
        lever_across_axis = lever - float(lever @ unit_axis) * unit_axis
        axis_inertia += float(unit_axis @ inertia_in_world @ unit_axis)
        axis_inertia += record.mass * float(lever_across_axis @ lever_across_axis)
        mass_below += record.mass
    return gravity_torque, axis_inertia, mass_below


def statics_rows_of(
    records_a: list[mjcf_inertials.BodyRecord], records_b: list[mjcf_inertials.BodyRecord], pose: dict[str, float]
) -> list[mjcf_inertials.StaticsRow]:
    """One row for each left arm joint at one pose."""
    frames_a = world_frames_of(records_a, pose)
    frames_b = world_frames_of(records_b, pose)
    rows = []
    for joint_name in mjcf_inertials.LEFT_ARM_JOINT_NAMES:
        torque_a, inertia_a, mass_a = joint_load_of(records_a, frames_a, joint_name)
        torque_b, inertia_b, mass_b = joint_load_of(records_b, frames_b, joint_name)
        rows.append(mjcf_inertials.StaticsRow(joint_name, torque_a, torque_b, inertia_a, inertia_b, mass_a, mass_b))
    return rows


def records_and_header_lines() -> tuple[list[mjcf_inertials.BodyRecord], list[mjcf_inertials.BodyRecord], list[str]]:
    """Read the command line: the records of A, the records of B, and the lines that say what they are."""
    arguments = sys.argv
    if len(arguments) == ARGUMENT_COUNT_WITH_TWO_FOLDERS and REPLACE_OPTION not in arguments:
        records_a = mjcf_inertials.body_records_of(pathlib.Path(arguments[1]))
        records_b = mjcf_inertials.body_records_of(pathlib.Path(arguments[2]))
        return records_a, records_b, mjcf_inertials.header_lines_for_two_models(arguments[1], arguments[2])
    has_replace_form = len(arguments) == ARGUMENT_COUNT_WITH_REPLACE_OPTION
    if has_replace_form and arguments[REPLACE_OPTION_POSITION] == REPLACE_OPTION:
        model_text = arguments[1]
        older_text = arguments[REPLACE_OPTION_POSITION + 1]
        records_b = mjcf_inertials.body_records_of(pathlib.Path(model_text))
        older_records = mjcf_inertials.body_records_of(pathlib.Path(older_text))
        records_a, replaced_count = mjcf_inertials.records_with_arm_inertials_from(records_b, older_records)
        header_lines = mjcf_inertials.header_lines_for_replaced_inertials(model_text, older_text, replaced_count)
        return records_a, records_b, header_lines
    print("usage: python3 compare_arm_statics.py <model folder A> <model folder B>")
    print(f"   or: python3 compare_arm_statics.py <model folder> {REPLACE_OPTION} <older model folder>")
    sys.exit(USAGE_ERROR_EXIT_CODE)


def main() -> None:
    """Print the table for every pose."""
    records_a, records_b, header_lines = records_and_header_lines()
    for header_line in header_lines:
        print(header_line)
    for pose_name, pose in mjcf_inertials.POSES:
        mjcf_inertials.print_statics_table(pose_name, statics_rows_of(records_a, records_b, pose))


if __name__ == "__main__":
    main()
