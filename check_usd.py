"""What usd/ALLEX.usd says about masses, collision filters and joint couplings, next to the MJCF.

    python3 check_usd.py <path to the model folder>      # the folder that holds usd/ and mjcf/

Needs numpy and usdc_reader.py (next to this file); no USD libraries.
A section that cannot be evaluated says so, and the sections after it still run.
"""

import collections
import pathlib
import re
import struct
import sys
import xml.etree.ElementTree as ET
from collections.abc import Callable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from usdc_reader import Crate  # noqa: E402

SCHEMA_LIST_KEYS = ("explicit", "prepended", "appended", "added")
TARGET_LIST_KEYS = ("explicit", "prepended", "appended")
RELATIVE_MASS_TOLERANCE = 2e-6
SMALLEST_MASS_FOR_THE_TOLERANCE = 1e-3
MOST_UNFILTERED_BODIES_TO_LIST = 4
THUMB_PROXIMAL_BODIES = ("L_Thumb_Proximal_Link", "R_Thumb_Proximal_Link")
THUMB_PROXIMAL_COLLIDERS = ("L_Thumb_Proximal_Collision1", "R_Thumb_Proximal_Collision1")
MIMIC_AXES = ("rotX", "rotY", "rotZ")
ERRORS_THAT_END_A_SECTION = (KeyError, IndexError, TypeError, ValueError, AttributeError, struct.error)


def last_name_of(prim_path: str) -> str:
    return prim_path.rsplit("/", 1)[-1]


def default_value_of(crate: Crate, prim_path: str, attribute_name: str) -> object:
    return crate.get(f"{prim_path}.{attribute_name}", "default")


def relationship_targets_of(crate: Crate, prim_path: str, relationship_name: str) -> list[str]:
    list_operation = crate.get(f"{prim_path}.{relationship_name}", "targetPaths")
    if not list_operation:
        return []
    target_paths = []
    for key in TARGET_LIST_KEYS:
        target_paths.extend(list_operation.get(key, []))
    return target_paths


def prim_paths_of(crate: Crate) -> list[str]:
    prim_paths = []
    for spec_path in crate.specs:
        if "." not in spec_path:
            prim_paths.append(spec_path)
    return prim_paths


def applied_schemas_by_prim(crate: Crate, prim_paths: list[str]) -> dict[str, list[str]]:
    schemas_by_prim = {}
    for prim_path in prim_paths:
        fields = crate.specs[prim_path][1]
        if "apiSchemas" not in fields:
            continue
        list_operation = crate.value(fields["apiSchemas"])
        schemas = []
        for key in SCHEMA_LIST_KEYS:
            schemas.extend(list_operation.get(key, []))
        schemas_by_prim[prim_path] = schemas
    return schemas_by_prim


def type_name_of(crate: Crate, prim_path: str) -> str | None:
    fields = crate.specs[prim_path][1]
    if "typeName" not in fields:
        return None
    return crate.value(fields["typeName"])


def rigid_body_path_by_name(schemas_by_prim: dict[str, list[str]]) -> dict[str, str]:
    body_path_by_name = {}
    for prim_path, schemas in schemas_by_prim.items():
        if "PhysicsRigidBodyAPI" in schemas:
            body_path_by_name[last_name_of(prim_path)] = prim_path
    return body_path_by_name


def mjcf_inertial_by_body_name(mjcf_root: ET.Element) -> dict[str, ET.Element | None]:
    inertial_by_body_name = {}
    for body in mjcf_root.iter("body"):
        inertial_by_body_name[body.get("name")] = body.find("inertial")
    return inertial_by_body_name


def mjcf_text_of(body_name: str, inertial_by_body_name: dict[str, ET.Element | None]) -> str:
    if body_name not in inertial_by_body_name:
        return "no body of this name"
    inertial = inertial_by_body_name[body_name]
    if inertial is None:
        return "no <inertial>"
    return f"mass {inertial.get('mass')}, diaginertia {inertial.get('diaginertia')}"


def mjcf_mass_of(body_name: str, inertial_by_body_name: dict[str, ET.Element | None]) -> float | None:
    inertial = inertial_by_body_name.get(body_name)
    if inertial is None:
        return None
    return float(inertial.get("mass"))


def print_mass_section(crate: Crate, mjcf_root: ET.Element, body_path_by_name: dict[str, str]) -> None:
    inertial_by_body_name = mjcf_inertial_by_body_name(mjcf_root)
    print("\n1. bodies whose USD mass differs from the MJCF <inertial> mass:")
    total_mass = 0.0
    names_without_mass = []
    mjcf_mass_of_bodies_without_mass = 0.0
    for body_name, body_path in body_path_by_name.items():
        usd_mass = default_value_of(crate, body_path, "physics:mass")
        mjcf_text = mjcf_text_of(body_name, inertial_by_body_name)
        reference_mass = mjcf_mass_of(body_name, inertial_by_body_name)
        if usd_mass is None:
            names_without_mass.append(body_name)
            if reference_mass is not None:
                mjcf_mass_of_bodies_without_mass = mjcf_mass_of_bodies_without_mass + reference_mass
            print(f"   {body_name:20s} USD has no physics:mass value | MJCF {mjcf_text}")
            continue
        total_mass = total_mass + usd_mass
        if reference_mass is not None:
            tolerance = RELATIVE_MASS_TOLERANCE * max(reference_mass, SMALLEST_MASS_FOR_THE_TOLERANCE)
            if abs(usd_mass - reference_mass) <= tolerance:
                continue
        inertia = default_value_of(crate, body_path, "physics:diagonalInertia")
        inertia_text = "none" if inertia is None else f"{inertia[0]:.4g}"
        print(f"   {body_name:20s} USD mass {usd_mass:.7g} kg, inertia {inertia_text} | MJCF {mjcf_text}")
    print(f"   total mass in the USD: {total_mass:.6f} kg")
    if names_without_mass:
        print(
            f"   rigid bodies without a physics:mass value: {len(names_without_mass)} (not part of the total);"
            f" their MJCF masses add up to {mjcf_mass_of_bodies_without_mass:.6f} kg"
        )


def filtered_body_pairs_of(crate: Crate, prim_paths: list[str]) -> set[frozenset[str]]:
    filtered_pairs = set()
    for prim_path in prim_paths:
        for target_path in relationship_targets_of(crate, prim_path, "physics:filteredPairs"):
            filtered_pairs.add(frozenset((last_name_of(prim_path), last_name_of(target_path))))
    return filtered_pairs


def names_of_bodies_with_collision_shapes(prim_paths: list[str], body_path_by_name: dict[str, str]) -> set[str]:
    names = set()
    for prim_path in prim_paths:
        if "Collision" not in last_name_of(prim_path):
            continue
        parent_name = last_name_of(prim_path.rsplit("/", 1)[0])
        if parent_name in body_path_by_name:
            names.add(parent_name)
    return names


def print_self_collision_line(crate: Crate, prim_paths: list[str]) -> None:
    authored_values = []
    for prim_path in prim_paths:
        value = default_value_of(crate, prim_path, "physxArticulation:enabledSelfCollisions")
        if value is not None:
            authored_values.append((last_name_of(prim_path), value))
    if len(authored_values) == 1 and authored_values[0][0] == "Base_Link":
        print(
            "   self collisions on the articulation root:"
            f" physxArticulation:enabledSelfCollisions = {authored_values[0][1]}"
        )
    else:
        print(f"   physxArticulation:enabledSelfCollisions is authored on: {authored_values}")


def print_filter_line_of_body(
    body_name: str,
    filtered_pairs: set[frozenset[str]],
    pair_count_by_body: collections.Counter,
    names_with_shapes: set[str],
) -> None:
    partner_names = set()
    for pair in filtered_pairs:
        if body_name not in pair:
            continue
        for other_name in pair:
            if other_name != body_name:
                partner_names.add(other_name)
    unfiltered_names = sorted(names_with_shapes - partner_names - {body_name})
    if len(unfiltered_names) <= MOST_UNFILTERED_BODIES_TO_LIST:
        unfiltered_text = f"not filtered against {unfiltered_names}"
    else:
        unfiltered_text = f"not filtered against {len(unfiltered_names)} bodies"
    only_pair_text = ""
    if len(partner_names) == 1:
        only_pair_text = f"; the one pair: {sorted(partner_names)}"
    print(f"   {body_name}: filtered against {pair_count_by_body[body_name]} bodies; {unfiltered_text}{only_pair_text}")


def print_collider_line(crate: Crate, prim_paths: list[str], collider_name: str) -> None:
    mesh_paths = []
    for prim_path in prim_paths:
        if last_name_of(prim_path) == collider_name and type_name_of(crate, prim_path) == "Mesh":
            mesh_paths.append(prim_path)
    enabled_texts = set()
    for mesh_path in mesh_paths:
        enabled_texts.add(str(default_value_of(crate, mesh_path, "physics:collisionEnabled")))
    print(
        f"   collider {collider_name}: {len(mesh_paths)} mesh prims,"
        f" physics:collisionEnabled {sorted(enabled_texts)} (None: not authored, so enabled)"
    )


def print_pairs_without_the_left_thumb(filtered_pairs: set[frozenset[str]]) -> None:
    other_pairs = []
    for pair in filtered_pairs:
        if "L_Thumb_Proximal_Link" not in pair:
            other_pairs.append(tuple(sorted(pair)))
    other_pairs.sort()
    if not other_pairs:
        print("   pairs without L_Thumb_Proximal_Link: 0")
        return
    example_texts = []
    for pair in other_pairs[:2]:
        example_texts.append(str(pair))
    print(f"   pairs without L_Thumb_Proximal_Link: {len(other_pairs)}, e.g. {', '.join(example_texts)}")


def print_collision_filter_section(crate: Crate, prim_paths: list[str], body_path_by_name: dict[str, str]) -> None:
    filtered_pairs = filtered_body_pairs_of(crate, prim_paths)
    pair_count_by_body = collections.Counter()
    for pair in filtered_pairs:
        for body_name in pair:
            pair_count_by_body[body_name] += 1
    names_with_shapes = names_of_bodies_with_collision_shapes(prim_paths, body_path_by_name)
    print(
        f"\n2. physics:filteredPairs: {len(filtered_pairs)} body pairs;"
        f" bodies with collision shapes: {len(names_with_shapes)}"
    )
    print_self_collision_line(crate, prim_paths)
    for body_name in THUMB_PROXIMAL_BODIES:
        print_filter_line_of_body(body_name, filtered_pairs, pair_count_by_body, names_with_shapes)
    for collider_name in THUMB_PROXIMAL_COLLIDERS:
        print_collider_line(crate, prim_paths, collider_name)
    collision_group_count = 0
    for prim_path in prim_paths:
        if type_name_of(crate, prim_path) == "PhysicsCollisionGroup":
            collision_group_count = collision_group_count + 1
    print(f"   PhysicsCollisionGroup prims: {collision_group_count}")
    print_pairs_without_the_left_thumb(filtered_pairs)


def number_text(value: object, width: int, decimals: int) -> str:
    if value is None:
        return f"{'(unset)':>{width}s}"
    return f"{value:{width}.{decimals}f}"


def newton_coupling_by_joint(crate: Crate, joint_path_by_name: dict[str, str]) -> dict[str, tuple]:
    coupling_by_joint = {}
    for joint_name, joint_path in joint_path_by_name.items():
        target_paths = relationship_targets_of(crate, joint_path, "newton:mimicJoint")
        if not target_paths:
            continue
        coefficient_0 = default_value_of(crate, joint_path, "newton:mimicCoef0")
        coefficient_1 = default_value_of(crate, joint_path, "newton:mimicCoef1")
        coupling_by_joint[joint_name] = (last_name_of(target_paths[0]), coefficient_0, coefficient_1)
    return coupling_by_joint


def physx_coupling_by_joint(crate: Crate, joint_path_by_name: dict[str, str]) -> dict[str, tuple]:
    coupling_by_joint = {}
    for joint_name, joint_path in joint_path_by_name.items():
        for axis in MIMIC_AXES:
            gearing = default_value_of(crate, joint_path, f"physxMimicJoint:{axis}:gearing")
            if gearing is None:
                continue
            reference_paths = relationship_targets_of(crate, joint_path, f"physxMimicJoint:{axis}:referenceJoint")
            reference_name = "(no reference)"
            if reference_paths:
                reference_name = last_name_of(reference_paths[0])
            offset = default_value_of(crate, joint_path, f"physxMimicJoint:{axis}:offset")
            coupling_by_joint[joint_name] = (reference_name, offset, gearing)
    return coupling_by_joint


def print_coupling_section(crate: Crate, prim_paths: list[str]) -> None:
    joint_path_by_name = {}
    for prim_path in prim_paths:
        if type_name_of(crate, prim_path) == "PhysicsRevoluteJoint":
            joint_path_by_name[last_name_of(prim_path)] = prim_path
    newton_by_joint = newton_coupling_by_joint(crate, joint_path_by_name)
    physx_by_joint = physx_coupling_by_joint(crate, joint_path_by_name)
    print(
        f"\n3. revolute joints: {len(joint_path_by_name)}; with newton:mimicJoint: {len(newton_by_joint)};"
        f" with a PhysX mimic joint: {len(physx_by_joint)}"
    )
    print(
        f"   {'joint':26s} {'Newton: follows':26s} {'coef0':>10s} {'coef1':>9s} |"
        f" {'PhysX: reference':24s} {'offset':>7s} {'gearing':>9s}"
    )
    for joint_name in sorted(set(newton_by_joint) | set(physx_by_joint)):
        is_right_hand = joint_name.startswith("R_")
        is_another_finger = "DIP" in joint_name and "Index" not in joint_name
        if is_right_hand or is_another_finger:
            continue  # the right hand and the other fingers repeat these values
        newton = newton_by_joint.get(joint_name)
        physx = physx_by_joint.get(joint_name)
        if newton is None:
            newton_text = f"{'-':26s} {'':10s} {'':9s}"
        else:
            newton_text = f"{newton[0]:26s} {number_text(newton[1], 10, 6)} {number_text(newton[2], 9, 6)}"
        if physx is None:
            physx_text = "-"
        else:
            physx_text = f"{physx[0]:24s} {number_text(physx[1], 7, 4)} {number_text(physx[2], 9, 6)}"
        print(f"   {joint_name:26s} {newton_text} | {physx_text}")
    mutual_pairs = set()
    for joint_name, newton in newton_by_joint.items():
        followed_name = newton[0]
        if followed_name in newton_by_joint and newton_by_joint[followed_name][0] == joint_name:
            mutual_pairs.add(tuple(sorted((joint_name, followed_name))))
    print(f"   joints that follow each other in the Newton schema: {sorted(mutual_pairs)}")


def without_user_name(absolute_path: str) -> str:
    shortened = re.sub(r"^/home/[^/]+/.*/([^/]+/[^/]+)$", r"/home/<user>/.../\1", absolute_path)
    if shortened != absolute_path:
        return shortened
    return re.sub(r"^/(home|Users)/[^/]+", r"/\1/<user>", absolute_path)


def print_layer_documentation_section(crate: Crate) -> None:
    documentation = crate.get("/", "documentation") or ""
    layer_paths = re.findall(r"root layer (\S+)", documentation)
    count_under_tmp = 0
    count_under_home = 0
    for layer_path in layer_paths:
        if layer_path.startswith("/tmp/"):
            count_under_tmp = count_under_tmp + 1
        if layer_path.startswith("/home/"):
            count_under_home = count_under_home + 1
    print(
        f"\n4. layer documentation: {len(layer_paths)} absolute paths of the machine that built the file "
        f"({count_under_tmp} under /tmp, {count_under_home} under a home directory)"
    )
    for layer_path in layer_paths:
        print("   " + without_user_name(layer_path))
    if not layer_paths:
        other_paths = re.findall(
            r"(?<![\w.:])/(?:tmp|home|Users|root|mnt|opt|var|workspace|data)/[^\s'\"]+", documentation
        )
        print(f"   documentation: {len(documentation)} characters; other absolute paths in it: {len(other_paths)}")
        for other_path in other_paths[:8]:
            print("   " + without_user_name(other_path))


def run_section(section_number: int, print_section: Callable[..., None], *arguments: object) -> None:
    try:
        print_section(*arguments)
    except ERRORS_THAT_END_A_SECTION as error:
        print(f"   section {section_number} stopped here: {type(error).__name__}: {error}")


def main() -> None:
    model_root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    crate = Crate(model_root / "usd" / "ALLEX.usd")
    mjcf_root = ET.parse(model_root / "mjcf" / "ALLEX.xml").getroot()
    prim_paths = prim_paths_of(crate)
    schemas_by_prim = applied_schemas_by_prim(crate, prim_paths)
    body_path_by_name = rigid_body_path_by_name(schemas_by_prim)
    creator_tokens = []
    for token in crate.tokens:
        if "Converter" in token:
            creator_tokens.append(token)
    print("creator:", creator_tokens, "| rigid bodies:", len(body_path_by_name))
    run_section(1, print_mass_section, crate, mjcf_root, body_path_by_name)
    run_section(2, print_collision_filter_section, crate, prim_paths, body_path_by_name)
    run_section(3, print_coupling_section, crate, prim_paths)
    run_section(4, print_layer_documentation_section, crate)


if __name__ == "__main__":
    main()
