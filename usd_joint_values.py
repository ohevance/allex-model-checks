"""Joint parameters that usd/ALLEX.usd stores, joint by joint, against the same parameters of mjcf/ALLEX.xml.

    python3 usd_joint_values.py <path to the model folder>      # the folder that holds usd/ and mjcf/

Needs numpy and usdc_reader.py (next to this file); no USD libraries. It only reads the files.
For every revolute joint of the USD it compares, with the MJCF joint of the same name:
  limits     physics:lowerLimit and physics:upperLimit [deg]  against  range [rad]
  armature   physxJoint:armature, newton:armature and mjc:armature  against  armature
  friction   physxJoint:jointFriction, physxJointAxis:angular:staticFrictionEffort,
             physxJointAxis:angular:dynamicFrictionEffort and newton:friction  against  frictionloss
  damping    physxJointAxis:angular:viscousFrictionCoefficient  against  damping
  drive      drive:angular:physics:stiffness and drive:angular:physics:damping [per deg]
             against  kp and kv of the position actuator [per rad]
  effort     drive:angular:physics:maxForce  against  the upper end of actuatorfrcrange
It then lists the joint properties it did not compare, and, for each joint equality of the MJCF, the span
that the polynomial gives the follower joint over the range of the joint it follows, next to the limits
of the follower in the USD, the MJCF and the URDF.
"""

import dataclasses
import math
import pathlib
import sys
from xml.etree import ElementTree

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from usdc_reader import Crate  # noqa: E402

DEGREES_PER_RADIAN = 180.0 / math.pi
RELATIVE_TOLERANCE = 1e-5
ABSOLUTE_TOLERANCE = 1e-9
POLYNOMIAL_SAMPLE_COUNT = 2001
LIMIT_MARGIN_DEGREES = 0.005
NAMES_SHOWN_PER_GROUP = 4
VALUES_SHOWN_PER_PROPERTY = 3
ARGUMENT_COUNT_WITH_MODEL_FOLDER = 2
USAGE_ERROR_EXIT_CODE = 2
RANGE_VALUE_COUNT = 2
NOT_AUTHORED = "-"
DEFAULT_POLYNOMIAL_COEFFICIENTS = (0.0, 1.0, 0.0, 0.0, 0.0)

MJCF_LOWER_LIMIT = "range, lower end [deg]"
MJCF_UPPER_LIMIT = "range, upper end [deg]"
MJCF_ARMATURE = "armature"
MJCF_FRICTION_LOSS = "frictionloss"
MJCF_DAMPING = "damping"
MJCF_STIFFNESS_PER_DEGREE = "actuator kp [per deg]"
MJCF_DAMPING_GAIN_PER_DEGREE = "actuator kv [per deg]"
MJCF_EFFORT_LIMIT = "actuatorfrcrange, upper end"

STRUCTURAL_PROPERTY_NAMES = (
    "physics:axis",
    "physics:body0",
    "physics:body1",
    "physics:localPos0",
    "physics:localPos1",
    "physics:localRot0",
    "physics:localRot1",
)
COUPLING_PROPERTY_PREFIXES = ("newton:mimic", "mjc:target", "mjc:coef", "physxMimicJoint:")

EQUAL = "equal"
DIFFERENT = "different"
ONLY_IN_USD = "only in the USD"
ONLY_IN_MJCF = "only in the MJCF"
ZERO_ON_ONE_SIDE = "zero on one side, not set on the other"
NOT_SET = "not set on either side"


@dataclasses.dataclass(frozen=True)
class Comparison:
    usd_attribute_name: str
    mjcf_value_name: str
    zero_means_not_set: bool


COMPARISONS = (
    Comparison(usd_attribute_name="physics:lowerLimit", mjcf_value_name=MJCF_LOWER_LIMIT, zero_means_not_set=False),
    Comparison(usd_attribute_name="physics:upperLimit", mjcf_value_name=MJCF_UPPER_LIMIT, zero_means_not_set=False),
    Comparison(usd_attribute_name="physxJoint:armature", mjcf_value_name=MJCF_ARMATURE, zero_means_not_set=True),
    Comparison(usd_attribute_name="newton:armature", mjcf_value_name=MJCF_ARMATURE, zero_means_not_set=True),
    Comparison(usd_attribute_name="mjc:armature", mjcf_value_name=MJCF_ARMATURE, zero_means_not_set=True),
    Comparison(
        usd_attribute_name="physxJoint:jointFriction", mjcf_value_name=MJCF_FRICTION_LOSS, zero_means_not_set=True
    ),
    Comparison(
        usd_attribute_name="physxJointAxis:angular:staticFrictionEffort",
        mjcf_value_name=MJCF_FRICTION_LOSS,
        zero_means_not_set=True,
    ),
    Comparison(
        usd_attribute_name="physxJointAxis:angular:dynamicFrictionEffort",
        mjcf_value_name=MJCF_FRICTION_LOSS,
        zero_means_not_set=True,
    ),
    Comparison(usd_attribute_name="newton:friction", mjcf_value_name=MJCF_FRICTION_LOSS, zero_means_not_set=True),
    Comparison(
        usd_attribute_name="physxJointAxis:angular:viscousFrictionCoefficient",
        mjcf_value_name=MJCF_DAMPING,
        zero_means_not_set=True,
    ),
    Comparison(
        usd_attribute_name="drive:angular:physics:stiffness",
        mjcf_value_name=MJCF_STIFFNESS_PER_DEGREE,
        zero_means_not_set=False,
    ),
    Comparison(
        usd_attribute_name="drive:angular:physics:damping",
        mjcf_value_name=MJCF_DAMPING_GAIN_PER_DEGREE,
        zero_means_not_set=False,
    ),
    Comparison(
        usd_attribute_name="drive:angular:physics:maxForce", mjcf_value_name=MJCF_EFFORT_LIMIT, zero_means_not_set=False
    ),
)


@dataclasses.dataclass(frozen=True)
class JointEquality:
    follower_name: str
    followed_name: str
    coefficients: tuple[float, ...]


def last_name_of(prim_path: str) -> str:
    return prim_path.rsplit("/", 1)[-1]


def number_text(number: float) -> str:
    return f"{number:.7g}"


def numbers_of(text: str | None) -> list[float]:
    if text is None:
        return []
    return [float(part) for part in text.split()]


def store_number(values: dict[str, float], value_name: str, text: str | None, factor: float) -> None:
    if text is None:
        return
    values[value_name] = float(text) * factor


def mjcf_values_of_joint(
    joint_element: ElementTree.Element, actuator_element: ElementTree.Element | None
) -> dict[str, float]:
    values: dict[str, float] = {}
    range_values = numbers_of(joint_element.get("range"))
    if len(range_values) == RANGE_VALUE_COUNT:
        values[MJCF_LOWER_LIMIT] = range_values[0] * DEGREES_PER_RADIAN
        values[MJCF_UPPER_LIMIT] = range_values[1] * DEGREES_PER_RADIAN
    store_number(values, MJCF_ARMATURE, joint_element.get("armature"), 1.0)
    store_number(values, MJCF_FRICTION_LOSS, joint_element.get("frictionloss"), 1.0)
    store_number(values, MJCF_DAMPING, joint_element.get("damping"), 1.0)
    effort_range_values = numbers_of(joint_element.get("actuatorfrcrange"))
    if len(effort_range_values) == RANGE_VALUE_COUNT:
        values[MJCF_EFFORT_LIMIT] = effort_range_values[1]
    if actuator_element is not None:
        store_number(values, MJCF_STIFFNESS_PER_DEGREE, actuator_element.get("kp"), 1.0 / DEGREES_PER_RADIAN)
        store_number(values, MJCF_DAMPING_GAIN_PER_DEGREE, actuator_element.get("kv"), 1.0 / DEGREES_PER_RADIAN)
    return values


def mjcf_values_by_joint_name(mjcf_root: ElementTree.Element) -> dict[str, dict[str, float]]:
    actuator_by_joint_name: dict[str, ElementTree.Element] = {}
    actuator_section = mjcf_root.find("actuator")
    if actuator_section is not None:
        for actuator_element in actuator_section:
            joint_name = actuator_element.get("joint")
            if joint_name is not None:
                actuator_by_joint_name[joint_name] = actuator_element
    values_by_joint_name: dict[str, dict[str, float]] = {}
    for joint_element in mjcf_root.find("worldbody").iter("joint"):
        joint_name = joint_element.get("name")
        if joint_name is None:
            continue
        values_by_joint_name[joint_name] = mjcf_values_of_joint(joint_element, actuator_by_joint_name.get(joint_name))
    return values_by_joint_name


def revolute_joint_path_by_name(crate: Crate) -> dict[str, str]:
    path_by_name: dict[str, str] = {}
    for spec_path in crate.specs:
        if "." in spec_path:
            continue
        fields = crate.specs[spec_path][1]
        if "typeName" in fields and crate.value(fields["typeName"]) == "PhysicsRevoluteJoint":
            path_by_name[last_name_of(spec_path)] = spec_path
    return path_by_name


def usd_number_of(crate: Crate, joint_path: str, attribute_name: str) -> float | None:
    value = crate.get(f"{joint_path}.{attribute_name}", "default")
    if value is None or isinstance(value, (str, tuple, list, dict)):
        return None
    return float(value)


def values_agree(usd_value: float, mjcf_value: float) -> bool:
    return abs(usd_value - mjcf_value) <= ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * abs(mjcf_value)


def one_sided_category(value: float, comparison: Comparison, category_when_set: str) -> str:
    if comparison.zero_means_not_set and value == 0.0:
        return ZERO_ON_ONE_SIDE
    return category_when_set


def category_of(usd_value: float | None, mjcf_value: float | None, comparison: Comparison) -> str:
    if usd_value is None and mjcf_value is None:
        return NOT_SET
    if usd_value is None:
        return one_sided_category(mjcf_value, comparison, ONLY_IN_MJCF)
    if mjcf_value is None:
        return one_sided_category(usd_value, comparison, ONLY_IN_USD)
    if values_agree(usd_value, mjcf_value):
        return EQUAL
    return DIFFERENT


def grouped_names_text(names_by_value_text: dict[str, list[str]]) -> str:
    group_texts = []
    for value_text in sorted(names_by_value_text):
        names = names_by_value_text[value_text]
        shown_names = ", ".join(names[:NAMES_SHOWN_PER_GROUP])
        if len(names) > NAMES_SHOWN_PER_GROUP:
            shown_names += f", and {len(names) - NAMES_SHOWN_PER_GROUP} more"
        group_texts.append(f"{value_text} on {len(names)} ({shown_names})")
    return "; ".join(group_texts)


def joint_count_with_attribute(crate: Crate, joint_path_by_name: dict[str, str], attribute_name: str) -> int:
    count = 0
    for joint_path in joint_path_by_name.values():
        if usd_number_of(crate, joint_path, attribute_name) is not None:
            count += 1
    return count


def print_comparison(
    crate: Crate,
    joint_path_by_name: dict[str, str],
    mjcf_values_by_joint: dict[str, dict[str, float]],
    comparison: Comparison,
) -> None:
    if joint_count_with_attribute(crate, joint_path_by_name, comparison.usd_attribute_name) == 0:
        print(f"{comparison.usd_attribute_name}: on no joint of the USD")
        return
    count_by_category = dict.fromkeys((EQUAL, DIFFERENT, ONLY_IN_USD, ONLY_IN_MJCF, ZERO_ON_ONE_SIDE, NOT_SET), 0)
    different_rows = []
    usd_only_names_by_value: dict[str, list[str]] = {}
    mjcf_only_names_by_value: dict[str, list[str]] = {}
    for joint_name in sorted(joint_path_by_name):
        usd_value = usd_number_of(crate, joint_path_by_name[joint_name], comparison.usd_attribute_name)
        mjcf_value = mjcf_values_by_joint.get(joint_name, {}).get(comparison.mjcf_value_name)
        category = category_of(usd_value, mjcf_value, comparison)
        count_by_category[category] += 1
        if category == DIFFERENT:
            different_rows.append(
                f"      {joint_name:<28} USD {number_text(usd_value):<14} MJCF {number_text(mjcf_value):<14}"
                f" difference {number_text(usd_value - mjcf_value)}"
            )
        if category == ONLY_IN_USD:
            usd_only_names_by_value.setdefault(number_text(usd_value), []).append(joint_name)
        if category == ONLY_IN_MJCF:
            mjcf_only_names_by_value.setdefault(number_text(mjcf_value), []).append(joint_name)
    print(
        f"{comparison.usd_attribute_name} against MJCF {comparison.mjcf_value_name}:"
        f" equal {count_by_category[EQUAL]}, different {count_by_category[DIFFERENT]},"
        f" only in the USD {count_by_category[ONLY_IN_USD]}, only in the MJCF {count_by_category[ONLY_IN_MJCF]},"
        f" zero on one side and not set on the other {count_by_category[ZERO_ON_ONE_SIDE]}"
    )
    for different_row in different_rows:
        print(different_row)
    if usd_only_names_by_value:
        print(f"      only in the USD: {grouped_names_text(usd_only_names_by_value)}")
    if mjcf_only_names_by_value:
        print(f"      only in the MJCF: {grouped_names_text(mjcf_only_names_by_value)}")


def is_compared_or_structural(property_name: str) -> bool:
    if property_name in STRUCTURAL_PROPERTY_NAMES:
        return True
    if property_name.startswith(COUPLING_PROPERTY_PREFIXES):
        return True
    for comparison in COMPARISONS:
        if property_name == comparison.usd_attribute_name:
            return True
    return False


def value_summary_text(value: object) -> str:
    if value is None:
        return "no default value"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return number_text(float(value))
    return str(value)


def print_other_joint_properties(crate: Crate, joint_path_by_name: dict[str, str]) -> None:
    value_texts_by_property: dict[str, list[str]] = {}
    joint_paths = set(joint_path_by_name.values())
    for spec_path in crate.specs:
        if "." not in spec_path:
            continue
        prim_path, property_name = spec_path.split(".", 1)
        if prim_path not in joint_paths or is_compared_or_structural(property_name):
            continue
        value = crate.get(spec_path, "default")
        value_texts_by_property.setdefault(property_name, []).append(value_summary_text(value))
    print(f"joint properties that are not compared above: {len(value_texts_by_property)}")
    for property_name in sorted(value_texts_by_property):
        value_texts = value_texts_by_property[property_name]
        distinct_value_texts = sorted(set(value_texts))
        shown_values = ", ".join(distinct_value_texts[:VALUES_SHOWN_PER_PROPERTY])
        if len(distinct_value_texts) > VALUES_SHOWN_PER_PROPERTY:
            shown_values += f", and {len(distinct_value_texts) - VALUES_SHOWN_PER_PROPERTY} more values"
        print(f"   {property_name}: on {len(value_texts)} joints; values {shown_values}")


def joint_equalities_of(mjcf_root: ElementTree.Element) -> list[JointEquality]:
    equalities = []
    equality_section = mjcf_root.find("equality")
    if equality_section is None:
        return equalities
    for equality_element in equality_section.findall("joint"):
        coefficients = tuple(numbers_of(equality_element.get("polycoef")))
        if not coefficients:
            coefficients = DEFAULT_POLYNOMIAL_COEFFICIENTS
        equalities.append(
            JointEquality(
                follower_name=equality_element.get("joint1"),
                followed_name=equality_element.get("joint2"),
                coefficients=coefficients,
            )
        )
    return equalities


def polynomial_value(coefficients: tuple[float, ...], position: float) -> float:
    value = 0.0
    for power, coefficient in enumerate(coefficients):
        value += coefficient * position**power
    return value


def polynomial_span_degrees(
    coefficients: tuple[float, ...], lower_degrees: float, upper_degrees: float
) -> tuple[float, float]:
    follower_degrees = []
    for sample_index in range(POLYNOMIAL_SAMPLE_COUNT):
        fraction = sample_index / (POLYNOMIAL_SAMPLE_COUNT - 1)
        followed_radians = (lower_degrees + fraction * (upper_degrees - lower_degrees)) / DEGREES_PER_RADIAN
        follower_degrees.append(polynomial_value(coefficients, followed_radians) * DEGREES_PER_RADIAN)
    return min(follower_degrees), max(follower_degrees)


def urdf_limits_degrees_by_joint(model_folder: pathlib.Path) -> dict[str, tuple[float, float]]:
    urdf_path = model_folder / "urdf" / "ALLEX.urdf"
    limits_by_joint: dict[str, tuple[float, float]] = {}
    if not urdf_path.is_file():
        return limits_by_joint
    for joint_element in ElementTree.parse(urdf_path).getroot().findall("joint"):
        limit_element = joint_element.find("limit")
        if limit_element is None or limit_element.get("lower") is None or limit_element.get("upper") is None:
            continue
        lower_degrees = float(limit_element.get("lower")) * DEGREES_PER_RADIAN
        upper_degrees = float(limit_element.get("upper")) * DEGREES_PER_RADIAN
        limits_by_joint[joint_element.get("name")] = (lower_degrees, upper_degrees)
    return limits_by_joint


def usd_limits_degrees_of(crate: Crate, joint_path: str | None) -> tuple[float, float] | None:
    if joint_path is None:
        return None
    lower_degrees = usd_number_of(crate, joint_path, "physics:lowerLimit")
    upper_degrees = usd_number_of(crate, joint_path, "physics:upperLimit")
    if lower_degrees is None or upper_degrees is None:
        return None
    return lower_degrees, upper_degrees


def mjcf_limits_degrees_of(mjcf_values: dict[str, float]) -> tuple[float, float] | None:
    if MJCF_LOWER_LIMIT not in mjcf_values or MJCF_UPPER_LIMIT not in mjcf_values:
        return None
    return mjcf_values[MJCF_LOWER_LIMIT], mjcf_values[MJCF_UPPER_LIMIT]


def span_text(span: tuple[float, float] | None) -> str:
    if span is None:
        return NOT_AUTHORED
    return f"{span[0]:.2f} .. {span[1]:.2f}"


def beyond_limits_text(span: tuple[float, float] | None, limits: tuple[float, float] | None) -> str:
    if span is None or limits is None:
        return NOT_AUTHORED
    below_degrees = limits[0] - span[0]
    above_degrees = span[1] - limits[1]
    parts = []
    if below_degrees > LIMIT_MARGIN_DEGREES:
        parts.append(f"{below_degrees:.2f} below")
    if above_degrees > LIMIT_MARGIN_DEGREES:
        parts.append(f"{above_degrees:.2f} above")
    if not parts:
        return "inside"
    return ", ".join(parts)


def print_equalities(
    crate: Crate,
    joint_path_by_name: dict[str, str],
    mjcf_values_by_joint: dict[str, dict[str, float]],
    mjcf_root: ElementTree.Element,
    model_folder: pathlib.Path,
) -> None:
    equalities = joint_equalities_of(mjcf_root)
    urdf_limits_by_joint = urdf_limits_degrees_by_joint(model_folder)
    print(f"joint equalities of the MJCF: {len(equalities)} (joint1 = polynomial of joint2; all angles in degrees)")
    print(
        f"   {'joint1':<26} {'joint2':<26} {'polynomial over the range of joint2':<36} {'USD limits of joint1':<22}"
        f" {'MJCF range of joint1':<22} {'URDF limits of joint1':<22} polynomial against the USD limits"
    )
    for equality in equalities:
        followed_limits = mjcf_limits_degrees_of(mjcf_values_by_joint.get(equality.followed_name, {}))
        polynomial_span = None
        if followed_limits is not None:
            polynomial_span = polynomial_span_degrees(equality.coefficients, followed_limits[0], followed_limits[1])
        usd_limits = usd_limits_degrees_of(crate, joint_path_by_name.get(equality.follower_name))
        mjcf_limits = mjcf_limits_degrees_of(mjcf_values_by_joint.get(equality.follower_name, {}))
        urdf_limits = urdf_limits_by_joint.get(equality.follower_name)
        print(
            f"   {equality.follower_name:<26} {equality.followed_name:<26} {span_text(polynomial_span):<36}"
            f" {span_text(usd_limits):<22} {span_text(mjcf_limits):<22} {span_text(urdf_limits):<22}"
            f" {beyond_limits_text(polynomial_span, usd_limits)}"
        )


def print_joint_values(model_folder: pathlib.Path) -> None:
    crate = Crate(model_folder / "usd" / "ALLEX.usd")
    mjcf_root = ElementTree.parse(model_folder / "mjcf" / "ALLEX.xml").getroot()
    joint_path_by_name = revolute_joint_path_by_name(crate)
    mjcf_values_by_joint = mjcf_values_by_joint_name(mjcf_root)
    usd_joint_names = set(joint_path_by_name)
    mjcf_joint_names = set(mjcf_values_by_joint)
    print(
        f"revolute joints in the USD: {len(usd_joint_names)} | joints in the MJCF: {len(mjcf_joint_names)}"
        f" | in both: {len(usd_joint_names & mjcf_joint_names)}"
    )
    print(f"only in the USD: {sorted(usd_joint_names - mjcf_joint_names)}")
    print(f"only in the MJCF: {sorted(mjcf_joint_names - usd_joint_names)}")
    for comparison in COMPARISONS:
        print_comparison(crate, joint_path_by_name, mjcf_values_by_joint, comparison)
    print_other_joint_properties(crate, joint_path_by_name)
    print_equalities(crate, joint_path_by_name, mjcf_values_by_joint, mjcf_root, model_folder)


def main() -> None:
    if len(sys.argv) != ARGUMENT_COUNT_WITH_MODEL_FOLDER:
        print("usage: python3 usd_joint_values.py <path to the model folder>")
        sys.exit(USAGE_ERROR_EXIT_CODE)
    print_joint_values(pathlib.Path(sys.argv[1]))


if __name__ == "__main__":
    main()
