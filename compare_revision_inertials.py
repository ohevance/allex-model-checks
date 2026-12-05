"""Compare the inertials of two ALLEX model folders link by link.

    python3 compare_revision_inertials.py <model folder A> <model folder B>

Needs numpy, and mjcf_inertials.py next to this file. It only reads the two mjcf/ALLEX.xml files.

Body names differ between releases, so a link is identified by the joint that moves it. For every joint
that both models have, it compares the body frame, the joint axis, the mass, the centre of mass and the
inertia matrix (both in the body frame). It prints the links whose inertial differs: first those with the
same mass, then those whose mass differs.
"""

import dataclasses
import pathlib
import sys

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import mjcf_inertials  # noqa: E402

FRAME_POSITION_TOLERANCE_METERS = 1e-6
FRAME_ROTATION_TOLERANCE = 1e-5
AXIS_TOLERANCE = 1e-9
MASS_TOLERANCE_KILOGRAMS = 1e-6
CENTER_TOLERANCE_METERS = 1e-4
MATRIX_TOLERANCE_FRACTION = 0.02
SMALLEST_INERTIA_SCALE = 1e-12
MILLIMETERS_PER_METER = 1000.0
PERCENT = 100.0
ARGUMENT_COUNT_WITH_TWO_FOLDERS = 3
USAGE_ERROR_EXIT_CODE = 2


@dataclasses.dataclass
class LinkDifference:
    """How the link moved by one joint differs between model A and model B."""

    joint_name: str
    body_name_a: str
    body_name_b: str
    has_same_frame: bool
    mass_a: float
    mass_b: float
    center_a: numpy.ndarray
    center_b: numpy.ndarray
    center_distance: float
    matrix_difference_fraction: float
    principal_difference_fraction: float


def has_same_frame_and_axis(record_a: mjcf_inertials.BodyRecord, record_b: mjcf_inertials.BodyRecord) -> bool:
    """Whether the two bodies sit in their parents the same way and turn about the same axis."""
    position_gap = numpy.abs(record_a.position_in_parent - record_b.position_in_parent).max()
    rotation_gap = numpy.abs(record_a.rotation_in_parent - record_b.rotation_in_parent).max()
    axis_gap = numpy.abs(record_a.joint_axis - record_b.joint_axis).max()
    if position_gap >= FRAME_POSITION_TOLERANCE_METERS:
        return False
    if rotation_gap >= FRAME_ROTATION_TOLERANCE:
        return False
    return bool(axis_gap < AXIS_TOLERANCE)


def difference_of(
    joint_name: str,
    record_a: mjcf_inertials.BodyRecord,
    record_b: mjcf_inertials.BodyRecord,
) -> LinkDifference:
    """Measure the difference between the two inertials of one link."""
    inertia_scale = max(float(numpy.abs(record_a.inertia_matrix).max()), SMALLEST_INERTIA_SCALE)
    matrix_gap = float(numpy.abs(record_a.inertia_matrix - record_b.inertia_matrix).max())
    principal_a = numpy.sort(numpy.linalg.eigvalsh(record_a.inertia_matrix))
    principal_b = numpy.sort(numpy.linalg.eigvalsh(record_b.inertia_matrix))
    principal_scale = max(float(principal_a.max()), SMALLEST_INERTIA_SCALE)
    return LinkDifference(
        joint_name=joint_name,
        body_name_a=record_a.name,
        body_name_b=record_b.name,
        has_same_frame=has_same_frame_and_axis(record_a, record_b),
        mass_a=record_a.mass,
        mass_b=record_b.mass,
        center_a=record_a.center_of_mass,
        center_b=record_b.center_of_mass,
        center_distance=float(numpy.linalg.norm(record_a.center_of_mass - record_b.center_of_mass)),
        matrix_difference_fraction=matrix_gap / inertia_scale,
        principal_difference_fraction=float(numpy.abs(principal_a - principal_b).max()) / principal_scale,
    )


def differences_of(model_folder_a: pathlib.Path, model_folder_b: pathlib.Path) -> list[LinkDifference]:
    """One entry for every joint that both models have and whose body carries an inertial in both."""
    records_a = mjcf_inertials.body_records_of(model_folder_a)
    records_b = mjcf_inertials.body_records_of(model_folder_b)
    index_a_by_joint = mjcf_inertials.index_by_joint_name(records_a)
    index_b_by_joint = mjcf_inertials.index_by_joint_name(records_b)
    differences = []
    for joint_name, index_a in index_a_by_joint.items():
        if joint_name not in index_b_by_joint:
            continue
        record_a = records_a[index_a]
        record_b = records_b[index_b_by_joint[joint_name]]
        if record_a.has_inertial and record_b.has_inertial:
            differences.append(difference_of(joint_name, record_a, record_b))
    return differences


def frame_text_of(difference: LinkDifference) -> str:
    """Whether the body frame and joint axis are the same in both models."""
    if difference.has_same_frame:
        return "same frame"
    return "frame differs"


def print_same_mass_section(differences: list[LinkDifference]) -> None:
    """Section 1: the mass is the same but the centre of mass or the inertia matrix is not."""
    rows = []
    for difference in differences:
        if abs(difference.mass_a - difference.mass_b) >= MASS_TOLERANCE_KILOGRAMS:
            continue
        center_differs = difference.center_distance > CENTER_TOLERANCE_METERS
        matrix_differs = difference.matrix_difference_fraction > MATRIX_TOLERANCE_FRACTION
        if center_differs or matrix_differs:
            rows.append(difference)
    print(
        "1. links with the same mass in A and B whose centre of mass is more than"
        f" {CENTER_TOLERANCE_METERS * MILLIMETERS_PER_METER:g} mm apart or whose inertia matrix differs by more than"
        f" {MATRIX_TOLERANCE_FRACTION * PERCENT:g} % of its largest entry: {len(rows)}"
    )
    for difference in rows:
        apart_text = mjcf_inertials.fixed_text(difference.center_distance * MILLIMETERS_PER_METER, 1)
        matrix_text = mjcf_inertials.fixed_text(difference.matrix_difference_fraction * PERCENT, 1)
        principal_text = mjcf_inertials.fixed_text(difference.principal_difference_fraction * PERCENT, 2)
        print(
            f"   {difference.joint_name:24s} A {difference.body_name_a:24s} B {difference.body_name_b:24s}"
            f" {frame_text_of(difference):13s} mass {mjcf_inertials.fixed_text(difference.mass_a, 6)} kg"
        )
        print(
            f"      centre of mass A {mjcf_inertials.vector_text(difference.center_a, 5)}"
            f" B {mjcf_inertials.vector_text(difference.center_b, 5)} m, {apart_text} mm apart;"
            f" inertia matrix differs by {matrix_text} %, principal moments by {principal_text} %"
        )


def print_other_mass_section(differences: list[LinkDifference]) -> None:
    """Section 2: the mass itself differs."""
    rows = []
    for difference in differences:
        if abs(difference.mass_a - difference.mass_b) >= MASS_TOLERANCE_KILOGRAMS:
            rows.append(difference)
    print(f"2. links whose mass differs between A and B: {len(rows)}")
    for difference in rows:
        apart_text = mjcf_inertials.fixed_text(difference.center_distance * MILLIMETERS_PER_METER, 1)
        print(
            f"   {difference.joint_name:24s} A {difference.body_name_a:24s} B {difference.body_name_b:24s}"
            f" {frame_text_of(difference):13s} mass A {mjcf_inertials.fixed_text(difference.mass_a, 6)}"
            f" B {mjcf_inertials.fixed_text(difference.mass_b, 6)} kg, centre of mass {apart_text} mm apart"
        )


def main() -> None:
    """Compare two model folders."""
    if len(sys.argv) != ARGUMENT_COUNT_WITH_TWO_FOLDERS:
        print("usage: python3 compare_revision_inertials.py <model folder A> <model folder B>")
        sys.exit(USAGE_ERROR_EXIT_CODE)
    differences = differences_of(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
    same_frame_count = sum(1 for difference in differences if difference.has_same_frame)
    print(f"A: {sys.argv[1]}")
    print(f"B: {sys.argv[2]}")
    print(
        f"joints in both models whose link carries an inertial: {len(differences)};"
        f" of these with the same body frame and joint axis: {same_frame_count}"
    )
    print_same_mass_section(differences)
    print_other_mass_section(differences)


if __name__ == "__main__":
    main()
