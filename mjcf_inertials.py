"""Bodies, joints and inertials of an ALLEX MJCF file, and the table that the arm statics scripts print.

Shared by check_inertial_frames.py, compare_revision_inertials.py, compare_arm_statics.py,
mujoco_arm_statics.py and usd_arm_inertials.py. Needs numpy. It only reads <model folder>/mjcf/ALLEX.xml.
"""

import dataclasses
import math
import pathlib
import xml.etree.ElementTree as ElementTree

import numpy

NO_PARENT = -1
ARM_SIDE_PREFIXES = ("L_", "R_")
ARM_LINK_JOINT_STEMS = (
    "Shoulder_Pitch_Joint",
    "Shoulder_Roll_Joint",
    "Shoulder_Yaw_Joint",
    "Elbow_Joint",
    "Wrist_Yaw_Joint",
)
LEFT_ARM_JOINT_NAMES = (
    "L_Shoulder_Pitch_Joint",
    "L_Shoulder_Roll_Joint",
    "L_Shoulder_Yaw_Joint",
    "L_Elbow_Joint",
    "L_Wrist_Yaw_Joint",
    "L_Wrist_Roll_Joint",
    "L_Wrist_Pitch_Joint",
)
POSES = (
    ("all joints at zero (arms hanging)", {}),
    (
        "left shoulder pitch at -90 deg (arm held out forward)",
        {"L_Shoulder_Pitch_Joint": -math.pi / 2},
    ),
    ("left elbow at -90 deg", {"L_Elbow_Joint": -math.pi / 2}),
)
ZERO_VECTOR = (0.0, 0.0, 0.0)
IDENTITY_QUATERNION = (1.0, 0.0, 0.0, 0.0)
DEFAULT_JOINT_AXIS = (0.0, 0.0, 1.0)
HINGE_JOINT_TYPE = "hinge"
MAXIMUM_JOINTS_PER_BODY = 1


@dataclasses.dataclass
class BodyRecord:
    """One <body> of the MJCF: its frame in the parent, its joint and its inertial."""

    name: str
    parent_index: int
    position_in_parent: numpy.ndarray
    rotation_in_parent: numpy.ndarray
    joint_name: str | None
    joint_axis: numpy.ndarray | None
    has_inertial: bool
    mass: float
    center_of_mass: numpy.ndarray
    inertia_matrix: numpy.ndarray
    element: ElementTree.Element


@dataclasses.dataclass
class StaticsRow:
    """What one joint carries in model A and in model B at one pose."""

    joint_name: str
    gravity_torque_a: float
    gravity_torque_b: float
    axis_inertia_a: float
    axis_inertia_b: float
    mass_below_a: float
    mass_below_b: float


def numbers_of(text: str | None, default_values: tuple[float, ...]) -> numpy.ndarray:
    """The numbers of a whitespace-separated attribute, or the default when the attribute is absent."""
    if text is None:
        return numpy.array(default_values, dtype=float)
    return numpy.array([float(part) for part in text.split()], dtype=float)


def rotation_of_quaternion(quaternion: numpy.ndarray) -> numpy.ndarray:
    """Rotation matrix of a quaternion in MuJoCo's order (w, x, y, z)."""
    w, x, y, z = quaternion / numpy.linalg.norm(quaternion)
    return numpy.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def rotation_about_axis(axis: numpy.ndarray, angle: float) -> numpy.ndarray:
    """Rotation matrix for a turn of `angle` radians about `axis` (Rodrigues' formula)."""
    unit_axis = axis / numpy.linalg.norm(axis)
    cross_matrix = numpy.array(
        [
            [0.0, -unit_axis[2], unit_axis[1]],
            [unit_axis[2], 0.0, -unit_axis[0]],
            [-unit_axis[1], unit_axis[0], 0.0],
        ]
    )
    return numpy.eye(3) + math.sin(angle) * cross_matrix + (1 - math.cos(angle)) * cross_matrix @ cross_matrix


def inertia_matrix_of(inertial: ElementTree.Element) -> numpy.ndarray:
    """Inertia matrix about the centre of mass in the body frame, from fullinertia or from diaginertia and quat."""
    if inertial.get("fullinertia") is not None:
        ixx, iyy, izz, ixy, ixz, iyz = numbers_of(inertial.get("fullinertia"), ())
        return numpy.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
    principal_rotation = rotation_of_quaternion(numbers_of(inertial.get("quat"), IDENTITY_QUATERNION))
    principal_moments = numbers_of(inertial.get("diaginertia"), ZERO_VECTOR)
    return principal_rotation @ numpy.diag(principal_moments) @ principal_rotation.T


def model_file_of(model_folder: pathlib.Path) -> pathlib.Path:
    """The MJCF file of a model folder."""
    return model_folder / "mjcf" / "ALLEX.xml"


def model_root_of(model_folder: pathlib.Path) -> ElementTree.Element:
    """The root element of the MJCF file of a model folder."""
    return ElementTree.parse(model_file_of(model_folder)).getroot()


def body_record_of(element: ElementTree.Element, parent_index: int) -> BodyRecord:
    """Read one <body> element."""
    joints = element.findall("joint")
    if len(joints) > MAXIMUM_JOINTS_PER_BODY:
        raise ValueError(f"body {element.get('name')} has {len(joints)} joints; this reader expects at most one")
    joint_name = None
    joint_axis = None
    if joints:
        joint = joints[0]
        if joint.get("type", HINGE_JOINT_TYPE) != HINGE_JOINT_TYPE or joint.get("pos") is not None:
            raise ValueError(f"joint {joint.get('name')} is not a hinge at the body origin")
        joint_name = joint.get("name")
        joint_axis = numbers_of(joint.get("axis"), DEFAULT_JOINT_AXIS)
    inertial = element.find("inertial")
    mass = 0.0
    center_of_mass = numpy.zeros(3)
    inertia_matrix = numpy.zeros((3, 3))
    if inertial is not None:
        mass = float(inertial.get("mass"))
        center_of_mass = numbers_of(inertial.get("pos"), ZERO_VECTOR)
        inertia_matrix = inertia_matrix_of(inertial)
    return BodyRecord(
        name=element.get("name"),
        parent_index=parent_index,
        position_in_parent=numbers_of(element.get("pos"), ZERO_VECTOR),
        rotation_in_parent=rotation_of_quaternion(numbers_of(element.get("quat"), IDENTITY_QUATERNION)),
        joint_name=joint_name,
        joint_axis=joint_axis,
        has_inertial=inertial is not None,
        mass=mass,
        center_of_mass=center_of_mass,
        inertia_matrix=inertia_matrix,
        element=element,
    )


def body_records_of(model_folder: pathlib.Path) -> list[BodyRecord]:
    """Every body of the model in document order, so that a parent always comes before its children."""
    root = model_root_of(model_folder)
    records: list[BodyRecord] = []
    pending = [(element, NO_PARENT) for element in reversed(root.find("worldbody").findall("body"))]
    while pending:
        element, parent_index = pending.pop()
        records.append(body_record_of(element, parent_index))
        own_index = len(records) - 1
        for child_element in reversed(element.findall("body")):
            pending.append((child_element, own_index))
    return records


def index_by_joint_name(records: list[BodyRecord]) -> dict[str, int]:
    """Index of the body that each joint moves."""
    indices = {}
    for index, record in enumerate(records):
        if record.joint_name is not None:
            indices[record.joint_name] = index
    return indices


def arm_link_joint_names() -> list[str]:
    """The joints that move the five arm links of each side, from the shoulder pitch link to the forearm."""
    return [prefix + stem for prefix in ARM_SIDE_PREFIXES for stem in ARM_LINK_JOINT_STEMS]


def quaternion_of_rotation(rotation: numpy.ndarray) -> numpy.ndarray:
    """Quaternion (w, x, y, z) of a rotation matrix, computed from its largest diagonal combination."""
    trace = float(numpy.trace(rotation))
    candidates = numpy.array([trace, rotation[0, 0], rotation[1, 1], rotation[2, 2]])
    largest_index = int(numpy.argmax(candidates))
    quaternion = numpy.zeros(4)
    if largest_index == 0:
        quaternion[0] = trace + 1.0
        quaternion[1] = rotation[2, 1] - rotation[1, 2]
        quaternion[2] = rotation[0, 2] - rotation[2, 0]
        quaternion[3] = rotation[1, 0] - rotation[0, 1]
    else:
        first = largest_index - 1
        second = (first + 1) % 3
        third = (first + 2) % 3
        quaternion[0] = rotation[third, second] - rotation[second, third]
        quaternion[1 + first] = 1.0 + rotation[first, first] - rotation[second, second] - rotation[third, third]
        quaternion[1 + second] = rotation[second, first] + rotation[first, second]
        quaternion[1 + third] = rotation[third, first] + rotation[first, third]
    return quaternion / numpy.linalg.norm(quaternion)


def principal_frame_of(inertia_matrix: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Principal moments and the quaternion (w, x, y, z) of the principal axes of an inertia matrix."""
    principal_moments, principal_axes = numpy.linalg.eigh(inertia_matrix)
    if numpy.linalg.det(principal_axes) < 0:
        principal_axes[:, 0] = -principal_axes[:, 0]
    return principal_moments, quaternion_of_rotation(principal_axes)


def records_with_arm_inertials_from(
    records: list[BodyRecord], older_records: list[BodyRecord]
) -> tuple[list[BodyRecord], int]:
    """The records with the inertials of the arm links replaced by those of the older model, and how many."""
    index_by_joint = index_by_joint_name(records)
    older_index_by_joint = index_by_joint_name(older_records)
    changed_records = list(records)
    replaced_count = 0
    for joint_name in arm_link_joint_names():
        older_record = older_records[older_index_by_joint[joint_name]]
        index = index_by_joint[joint_name]
        changed_records[index] = dataclasses.replace(
            records[index],
            mass=older_record.mass,
            center_of_mass=older_record.center_of_mass,
            inertia_matrix=older_record.inertia_matrix,
        )
        replaced_count += 1
    return changed_records, replaced_count


def header_lines_for_two_models(model_text_a: str, model_text_b: str) -> list[str]:
    """The two lines that say what A and B are when two model folders are compared."""
    return [f"A: {model_text_a}", f"B: {model_text_b}"]


def header_lines_for_replaced_inertials(model_text: str, older_text: str, replaced_count: int) -> list[str]:
    """The two lines that say what A and B are when only the arm inertials are exchanged."""
    return [
        f"A: {model_text} with the inertials of the arm links taken from {older_text} ({replaced_count} bodies)",
        f"B: {model_text} as published",
    ]


def fixed_text(value: float, decimals: int) -> str:
    """A number with a fixed count of decimals; a rounded zero never prints as -0."""
    rounded_value = round(value, decimals)
    if rounded_value == 0:
        rounded_value = 0.0
    return f"{rounded_value:.{decimals}f}"


def vector_text(vector: numpy.ndarray, decimals: int) -> str:
    """A vector as (x, y, z) with a fixed count of decimals."""
    component_texts = [fixed_text(float(component), decimals) for component in vector]
    return "(" + ", ".join(component_texts) + ")"


def print_statics_table(pose_name: str, rows: list[StaticsRow]) -> None:
    """One pose: gravity torque about each joint axis, inertia about the axis, and the mass below the joint."""
    print(f"pose: {pose_name}")
    print(
        f"   {'joint':24s} {'gravity torque A':>16s} {'B':>9s} {'B - A':>9s} [N m] |"
        f" {'inertia about the axis A':>24s} {'B':>9s} {'B / A':>7s} [kg m^2] | {'mass below A':>12s} {'B':>8s} [kg]"
    )
    for row in rows:
        torque_difference = row.gravity_torque_b - row.gravity_torque_a
        inertia_ratio = row.axis_inertia_b / row.axis_inertia_a
        print(
            f"   {row.joint_name:24s} {fixed_text(row.gravity_torque_a, 3):>16s}"
            f" {fixed_text(row.gravity_torque_b, 3):>9s}"
            f" {fixed_text(torque_difference, 3):>9s}       |"
            f" {fixed_text(row.axis_inertia_a, 5):>24s} {fixed_text(row.axis_inertia_b, 5):>9s}"
            f" {fixed_text(inertia_ratio, 2):>7s}          |"
            f" {fixed_text(row.mass_below_a, 3):>12s} {fixed_text(row.mass_below_b, 3):>8s}"
        )
