"""What MuJoCo does when the follower joints of the finger couplings get the limits that usd/ALLEX.usd stores.

    python3 mujoco_follower_limits.py <path to the model folder>      # the folder that holds mjcf/ and usd/

Needs `pip install mujoco`, numpy, and usd_joint_values.py and usdc_reader.py (next to this file).
The MJCF leaves the finger DIP and thumb IP joints without a range; the USD gives them limits. This script
loads mjcf/ALLEX.xml twice: as published, and from a temporary copy in which the USD limits are written as
the `range` of those joints. With contacts switched off, it drives every joint that such a follower follows
to the upper end of its range for three seconds. For each pair of the left hand it prints where the two
joints end, next to the angle that the polynomial of the equality gives for the reached angle of the
followed joint. The temporary copy is removed again.
After that it prints, without MuJoCo, from which angle of the followed joint the polynomial is above the USD
upper limit of the follower, and whether the motions in examples/motions drive a followed joint that far.
"""

import copy
import pathlib
import sys
from xml.etree import ElementTree

import mujoco
import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import usd_joint_values  # noqa: E402
from usdc_reader import Crate  # noqa: E402

DRIVE_SECONDS = 3.0
SHOWN_SIDE_PREFIX = "L_"
TEMPORARY_FILE_NAME = "ALLEX_usd_limits_check.xml"
NOT_FOUND = -1
ARGUMENT_COUNT_WITH_MODEL_FOLDER = 2
MOTION_FOLDER_PARTS = ("examples", "motions")
RANGE_SCAN_STEP_COUNT = 2000
BISECTION_STEP_COUNT = 50
USAGE_ERROR_EXIT_CODE = 2


def followers_without_mjcf_range(
    equalities: list[usd_joint_values.JointEquality], mjcf_values_by_joint: dict[str, dict[str, float]]
) -> list[usd_joint_values.JointEquality]:
    selected_equalities = []
    for equality in equalities:
        follower_values = mjcf_values_by_joint.get(equality.follower_name, {})
        if usd_joint_values.mjcf_limits_degrees_of(follower_values) is None:
            selected_equalities.append(equality)
    return selected_equalities


def usd_limits_degrees_by_follower(
    model_folder: pathlib.Path, equalities: list[usd_joint_values.JointEquality]
) -> dict[str, tuple[float, float]]:
    crate = Crate(model_folder / "usd" / "ALLEX.usd")
    joint_path_by_name = usd_joint_values.revolute_joint_path_by_name(crate)
    limits_by_follower: dict[str, tuple[float, float]] = {}
    for equality in equalities:
        limits = usd_joint_values.usd_limits_degrees_of(crate, joint_path_by_name.get(equality.follower_name))
        if limits is not None:
            limits_by_follower[equality.follower_name] = limits
    return limits_by_follower


def write_mjcf_with_limits(
    mjcf_root: ElementTree.Element, limits_degrees_by_joint: dict[str, tuple[float, float]], target_path: pathlib.Path
) -> None:
    limited_root = copy.deepcopy(mjcf_root)
    for joint_element in limited_root.find("worldbody").iter("joint"):
        limits_degrees = limits_degrees_by_joint.get(joint_element.get("name"))
        if limits_degrees is None:
            continue
        lower_radians = limits_degrees[0] / usd_joint_values.DEGREES_PER_RADIAN
        upper_radians = limits_degrees[1] / usd_joint_values.DEGREES_PER_RADIAN
        joint_element.set("range", f"{lower_radians:.9g} {upper_radians:.9g}")
    ElementTree.ElementTree(limited_root).write(target_path, encoding="utf-8", xml_declaration=True)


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


def joint_angle_degrees(model: mujoco.MjModel, data: mujoco.MjData, joint_name: str) -> float:
    joint_id = joint_id_of(model, joint_name)
    return float(data.qpos[int(model.jnt_qposadr[joint_id])]) * usd_joint_values.DEGREES_PER_RADIAN


def angles_after_drive(
    model: mujoco.MjModel,
    equalities: list[usd_joint_values.JointEquality],
    target_degrees_by_followed: dict[str, float],
) -> dict[str, tuple[float, float]]:
    model.opt.disableflags = int(model.opt.disableflags) | int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    data = mujoco.MjData(model)
    for followed_name, target_degrees in target_degrees_by_followed.items():
        actuator_id = actuator_id_of_joint(model, joint_id_of(model, followed_name))
        data.ctrl[actuator_id] = target_degrees / usd_joint_values.DEGREES_PER_RADIAN
    step_count = round(DRIVE_SECONDS / float(model.opt.timestep))
    for _ in range(step_count):
        mujoco.mj_step(model, data)
    angles_by_follower: dict[str, tuple[float, float]] = {}
    for equality in equalities:
        followed_degrees = joint_angle_degrees(model, data, equality.followed_name)
        follower_degrees = joint_angle_degrees(model, data, equality.follower_name)
        angles_by_follower[equality.follower_name] = (followed_degrees, follower_degrees)
    return angles_by_follower


def polynomial_degrees(equality: usd_joint_values.JointEquality, followed_degrees: float) -> float:
    followed_radians = followed_degrees / usd_joint_values.DEGREES_PER_RADIAN
    follower_radians = usd_joint_values.polynomial_value(equality.coefficients, followed_radians)
    return follower_radians * usd_joint_values.DEGREES_PER_RADIAN


def result_text(equality: usd_joint_values.JointEquality, angles: tuple[float, float]) -> str:
    followed_degrees, follower_degrees = angles
    return (
        f"joint2 {followed_degrees:7.2f}, joint1 {follower_degrees:6.2f},"
        f" polynomial of joint2 {polynomial_degrees(equality, followed_degrees):6.2f}"
    )


def first_followed_degrees_above_limit(
    equality: usd_joint_values.JointEquality, upper_limit_degrees: float, followed_limits_degrees: tuple[float, float]
) -> float | None:
    """The smallest angle of the followed joint at which the polynomial is above the upper limit of the follower."""
    range_start_degrees, range_end_degrees = followed_limits_degrees
    step_degrees = (range_end_degrees - range_start_degrees) / RANGE_SCAN_STEP_COUNT
    previous_degrees = range_start_degrees
    if polynomial_degrees(equality, previous_degrees) > upper_limit_degrees:
        return previous_degrees
    for step_index in range(1, RANGE_SCAN_STEP_COUNT + 1):
        current_degrees = range_start_degrees + step_index * step_degrees
        if polynomial_degrees(equality, current_degrees) > upper_limit_degrees:
            below_degrees = previous_degrees
            above_degrees = current_degrees
            for _ in range(BISECTION_STEP_COUNT):
                middle_degrees = 0.5 * (below_degrees + above_degrees)
                if polynomial_degrees(equality, middle_degrees) > upper_limit_degrees:
                    above_degrees = middle_degrees
                else:
                    below_degrees = middle_degrees
            return above_degrees
        previous_degrees = current_degrees
    return None


def passing_degrees_by_followed(
    equalities: list[usd_joint_values.JointEquality],
    limits_by_follower: dict[str, tuple[float, float]],
    mjcf_values_by_joint: dict[str, dict[str, float]],
) -> dict[str, float]:
    """For every pair whose polynomial gets above the USD upper limit: the followed joint and the angle from which."""
    passing_degrees: dict[str, float] = {}
    for equality in equalities:
        follower_limits = limits_by_follower.get(equality.follower_name)
        followed_limits = usd_joint_values.mjcf_limits_degrees_of(mjcf_values_by_joint.get(equality.followed_name, {}))
        if follower_limits is None or followed_limits is None:
            continue
        first_degrees = first_followed_degrees_above_limit(equality, follower_limits[1], followed_limits)
        if first_degrees is not None:
            passing_degrees[equality.followed_name] = first_degrees
    return passing_degrees


def print_where_the_polynomial_passes_the_limit(
    equalities: list[usd_joint_values.JointEquality],
    limits_by_follower: dict[str, tuple[float, float]],
    mjcf_values_by_joint: dict[str, dict[str, float]],
    passing_degrees: dict[str, float],
) -> None:
    print("from which angle of joint2 the polynomial is above the USD upper limit of joint1 [deg]:")
    for equality in equalities:
        if not equality.follower_name.startswith(SHOWN_SIDE_PREFIX):
            continue
        follower_limits = limits_by_follower.get(equality.follower_name)
        followed_limits = usd_joint_values.mjcf_limits_degrees_of(mjcf_values_by_joint.get(equality.followed_name, {}))
        if follower_limits is None or followed_limits is None:
            continue
        range_end_degrees = followed_limits[1]
        polynomial_at_the_end = polynomial_degrees(equality, range_end_degrees)
        limit_text = f"limit {follower_limits[1]:.2f}, polynomial at the end {polynomial_at_the_end:.2f}"
        if equality.followed_name in passing_degrees:
            first_degrees = passing_degrees[equality.followed_name]
            print(
                f"   {equality.follower_name}: from {equality.followed_name} = {first_degrees:.2f}"
                f" (its range ends at {range_end_degrees:.2f}; {limit_text})"
            )
        else:
            print(f"   {equality.follower_name}: nowhere in the range of {equality.followed_name} ({limit_text})")


def print_how_far_the_motions_go(model_folder: pathlib.Path, passing_degrees: dict[str, float]) -> None:
    motion_folder = model_folder.joinpath(*MOTION_FOLDER_PARTS)
    motion_paths = sorted(motion_folder.glob("*.npz"))
    print(f"motions in {'/'.join(MOTION_FOLDER_PARTS)} against these angles, both hands: {len(motion_paths)} files")
    for motion_path in motion_paths:
        with numpy.load(motion_path, allow_pickle=False) as motion:
            motion_joint_names = [str(name) for name in motion["joint_names"]]
            target_degrees = motion["q"].astype(float) * usd_joint_values.DEGREES_PER_RADIAN
        frame_count = int(target_degrees.shape[0])
        frame_is_past = numpy.zeros(frame_count, dtype=bool)
        largest_degrees = float("-inf")
        largest_name = "-"
        for followed_name, first_degrees in passing_degrees.items():
            if followed_name not in motion_joint_names:
                continue
            joint_targets = target_degrees[:, motion_joint_names.index(followed_name)]
            frame_is_past = numpy.logical_or(frame_is_past, joint_targets > first_degrees)
            if float(joint_targets.max()) > largest_degrees:
                largest_degrees = float(joint_targets.max())
                largest_name = followed_name
        past_frame_count = int(frame_is_past.sum())
        print(
            f"   {motion_path.name}: frames with a joint2 target past its angle {past_frame_count} of {frame_count};"
            f" largest target of such a joint2 {largest_degrees:.2f} ({largest_name})"
        )


def print_follower_limit_check(model_folder: pathlib.Path) -> None:
    mjcf_path = model_folder / "mjcf" / "ALLEX.xml"
    mjcf_root = ElementTree.parse(mjcf_path).getroot()
    mjcf_values_by_joint = usd_joint_values.mjcf_values_by_joint_name(mjcf_root)
    equalities = followers_without_mjcf_range(usd_joint_values.joint_equalities_of(mjcf_root), mjcf_values_by_joint)
    limits_by_follower = usd_limits_degrees_by_follower(model_folder, equalities)
    target_degrees_by_followed: dict[str, float] = {}
    for equality in equalities:
        followed_limits = usd_joint_values.mjcf_limits_degrees_of(mjcf_values_by_joint.get(equality.followed_name, {}))
        if followed_limits is not None:
            target_degrees_by_followed[equality.followed_name] = followed_limits[1]
    print("mujoco", mujoco.__version__)
    print(
        f"joint1 of an MJCF joint equality without an MJCF range: {len(equalities)}"
        f" | of these with limits in the USD: {len(limits_by_follower)}"
    )
    print(f"drive: every joint2 of these pairs to the upper end of its range for {DRIVE_SECONDS:.0f} s, contacts off")
    published_angles = angles_after_drive(
        mujoco.MjModel.from_xml_path(str(mjcf_path)), equalities, target_degrees_by_followed
    )
    temporary_path = mjcf_path.with_name(TEMPORARY_FILE_NAME)
    try:
        write_mjcf_with_limits(mjcf_root, limits_by_follower, temporary_path)
        limited_model = mujoco.MjModel.from_xml_path(str(temporary_path))
    finally:
        temporary_path.unlink(missing_ok=True)
    limited_angles = angles_after_drive(limited_model, equalities, target_degrees_by_followed)
    for equality in equalities:
        if not equality.follower_name.startswith(SHOWN_SIDE_PREFIX):
            continue
        print(
            f"{equality.follower_name} (joint1) follows {equality.followed_name} (joint2),"
            f" joint2 target {target_degrees_by_followed.get(equality.followed_name, float('nan')):.2f},"
            f" USD limits of joint1 {usd_joint_values.span_text(limits_by_follower.get(equality.follower_name))} [deg]"
        )
        print(f"   as published:        {result_text(equality, published_angles[equality.follower_name])}")
        print(f"   with the USD limits: {result_text(equality, limited_angles[equality.follower_name])}")
    passing_degrees = passing_degrees_by_followed(equalities, limits_by_follower, mjcf_values_by_joint)
    print_where_the_polynomial_passes_the_limit(equalities, limits_by_follower, mjcf_values_by_joint, passing_degrees)
    print_how_far_the_motions_go(model_folder, passing_degrees)


def main() -> None:
    if len(sys.argv) != ARGUMENT_COUNT_WITH_MODEL_FOLDER:
        print("usage: python3 mujoco_follower_limits.py <path to the model folder>")
        sys.exit(USAGE_ERROR_EXIT_CODE)
    print_follower_limit_check(pathlib.Path(sys.argv[1]))


if __name__ == "__main__":
    main()
