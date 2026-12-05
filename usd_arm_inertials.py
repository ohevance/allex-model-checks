"""Do the arm links carry the same inertial in usd/ALLEX.usd as in mjcf/ALLEX.xml?

    python3 usd_arm_inertials.py <path to the model folder>      # the folder that holds usd/ and mjcf/

Needs numpy, and check_usd.py, usdc_reader.py and mjcf_inertials.py next to this file; no USD libraries.
It only reads the two files.

The arm links are the bodies moved by the shoulder pitch, shoulder roll, shoulder yaw, elbow and wrist yaw
joints of each side. For each of them it prints physics:mass and physics:centerOfMass of the USD next to the
MJCF values, and how far the inertia matrix built from physics:diagonalInertia and physics:principalAxes is
from the MJCF one. The USD stores single-precision numbers, so values count as equal within a small tolerance.
"""

import pathlib
import sys

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import check_usd  # noqa: E402
import mjcf_inertials  # noqa: E402
from usdc_reader import Crate  # noqa: E402

MASS_TOLERANCE_KILOGRAMS = 1e-6
CENTER_TOLERANCE_METERS = 1e-6
MATRIX_TOLERANCE_FRACTION = 0.001
SMALLEST_INERTIA_SCALE = 1e-12
PERCENT = 100.0
ARGUMENT_COUNT_WITH_MODEL_FOLDER = 2
USAGE_ERROR_EXIT_CODE = 2
REAL_PART_POSITION_IN_USD_QUATERNION = 3
USD_CRATE_MAGIC = b"PXR-USDC"
NOT_A_CRATE_EXIT_CODE = 1


def usd_inertia_matrix_of(diagonal_inertia: object, principal_axes: object) -> numpy.ndarray:
    """Inertia matrix in the body frame from the two USD attributes (the quaternion is stored as x, y, z, w)."""
    stored_quaternion = [float(component) for component in principal_axes]
    real_part = stored_quaternion[REAL_PART_POSITION_IN_USD_QUATERNION]
    imaginary_part = stored_quaternion[:REAL_PART_POSITION_IN_USD_QUATERNION]
    rotation = mjcf_inertials.rotation_of_quaternion(numpy.array([real_part, *imaginary_part]))
    principal_moments = numpy.array([float(component) for component in diagonal_inertia])
    return rotation @ numpy.diag(principal_moments) @ rotation.T


def print_one_link(crate: Crate, body_path: str, record: mjcf_inertials.BodyRecord) -> bool:
    """Print one row; returns whether the USD values equal the MJCF values."""
    usd_mass = check_usd.default_value_of(crate, body_path, "physics:mass")
    usd_center = check_usd.default_value_of(crate, body_path, "physics:centerOfMass")
    usd_diagonal = check_usd.default_value_of(crate, body_path, "physics:diagonalInertia")
    usd_axes = check_usd.default_value_of(crate, body_path, "physics:principalAxes")
    if usd_mass is None or usd_center is None or usd_diagonal is None or usd_axes is None:
        print(f"   {record.name:26s} the USD has no value for at least one of the four attributes")
        return False
    usd_center_vector = numpy.array([float(component) for component in usd_center])
    usd_matrix = usd_inertia_matrix_of(usd_diagonal, usd_axes)
    matrix_scale = max(float(numpy.abs(record.inertia_matrix).max()), SMALLEST_INERTIA_SCALE)
    matrix_gap_fraction = float(numpy.abs(usd_matrix - record.inertia_matrix).max()) / matrix_scale
    mass_is_same = abs(float(usd_mass) - record.mass) <= MASS_TOLERANCE_KILOGRAMS
    center_is_same = float(numpy.abs(usd_center_vector - record.center_of_mass).max()) <= CENTER_TOLERANCE_METERS
    matrix_is_same = matrix_gap_fraction <= MATRIX_TOLERANCE_FRACTION
    is_same = mass_is_same and center_is_same and matrix_is_same
    same_text = "same" if is_same else "DIFFERENT"
    print(
        f"   {record.name:26s} mass USD {mjcf_inertials.fixed_text(float(usd_mass), 6)}"
        f" MJCF {mjcf_inertials.fixed_text(record.mass, 6)} kg |"
        f" centre of mass USD {mjcf_inertials.vector_text(usd_center_vector, 5)}"
        f" MJCF {mjcf_inertials.vector_text(record.center_of_mass, 5)} m |"
        f" inertia matrix differs by {mjcf_inertials.fixed_text(matrix_gap_fraction * PERCENT, 2)} % | {same_text}"
    )
    return is_same


def print_arm_links(model_folder: pathlib.Path) -> None:
    """Compare the ten arm links of one model folder."""
    usd_path = model_folder / "usd" / "ALLEX.usd"
    with usd_path.open("rb") as usd_file:
        first_bytes = usd_file.read(len(USD_CRATE_MAGIC))
    if first_bytes != USD_CRATE_MAGIC:
        print("usd/ALLEX.usd is not a USD crate file (a Git LFS pointer if the checkout was made without Git LFS)")
        sys.exit(NOT_A_CRATE_EXIT_CODE)
    records = mjcf_inertials.body_records_of(model_folder)
    index_by_joint = mjcf_inertials.index_by_joint_name(records)
    crate = Crate(usd_path)
    prim_paths = check_usd.prim_paths_of(crate)
    schemas_by_prim = check_usd.applied_schemas_by_prim(crate, prim_paths)
    body_path_by_name = check_usd.rigid_body_path_by_name(schemas_by_prim)
    joint_names = mjcf_inertials.arm_link_joint_names()
    print(
        "arm links (the bodies moved by the shoulder pitch, shoulder roll, shoulder yaw, elbow and wrist yaw"
        f" joints): {len(joint_names)}"
    )
    same_count = 0
    for joint_name in joint_names:
        record = records[index_by_joint[joint_name]]
        body_path = body_path_by_name.get(record.name)
        if body_path is None:
            print(f"   {record.name:26s} no rigid body of that name in the USD")
            continue
        if print_one_link(crate, body_path, record):
            same_count += 1
    print(
        "arm links whose USD mass, centre of mass and inertia matrix equal the MJCF values:"
        f" {same_count} of {len(joint_names)}"
    )


def main() -> None:
    """Compare the USD and the MJCF of one model folder."""
    if len(sys.argv) != ARGUMENT_COUNT_WITH_MODEL_FOLDER:
        print("usage: python3 usd_arm_inertials.py <path to the model folder>")
        sys.exit(USAGE_ERROR_EXIT_CODE)
    print_arm_links(pathlib.Path(sys.argv[1]))


if __name__ == "__main__":
    main()
