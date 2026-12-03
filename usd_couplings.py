"""Every joint coupling that usd/ALLEX.usd stores, joint by joint, in the three schemas that can hold one.

    python3 usd_couplings.py <path to the model folder>      # the folder that holds usd/

Needs numpy and usdc_reader.py (next to this file); no USD libraries. It only reads the file.
For each revolute joint with a coupling, it prints the applied schemas (NewtonMimicAPI,
MjcEqualityJointAPI, PhysxMimicJointAPI:<axis>), the Newton attributes (newton:mimicJoint,
newton:mimicCoef0, newton:mimicCoef1, newton:mimicEnabled), the MuJoCo attributes
(mjc:target, mjc:coef0 to mjc:coef4, physics:jointEnabled) and the PhysX attributes
(physxMimicJoint:<axis>:referenceJoint, gearing, offset).
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from usdc_reader import Crate  # noqa: E402

SCHEMA_LIST_KEYS = ("explicit", "prepended", "appended", "added")
TARGET_LIST_KEYS = ("explicit", "prepended", "appended")
COUPLING_SCHEMA_PREFIXES = ("NewtonMimicAPI", "MjcEqualityJointAPI", "PhysxMimicJointAPI")
MIMIC_AXES = ("rotX", "rotY", "rotZ")
MUJOCO_COEFFICIENT_NAMES = ("mjc:coef0", "mjc:coef1", "mjc:coef2", "mjc:coef3", "mjc:coef4")
NOT_AUTHORED = "-"


def last_name_of(prim_path: str) -> str:
    return prim_path.rsplit("/", 1)[-1]


def value_text(value: object) -> str:
    if value is None:
        return NOT_AUTHORED
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def default_value_of(crate: Crate, prim_path: str, attribute_name: str) -> object:
    return crate.get(f"{prim_path}.{attribute_name}", "default")


def relationship_target_text(crate: Crate, prim_path: str, relationship_name: str) -> str:
    list_operation = crate.get(f"{prim_path}.{relationship_name}", "targetPaths")
    if not list_operation:
        return NOT_AUTHORED
    target_names = []
    for key in TARGET_LIST_KEYS:
        for target_path in list_operation.get(key, []):
            target_names.append(last_name_of(target_path))
    if not target_names:
        return NOT_AUTHORED
    return ", ".join(target_names)


def applied_schemas_of(crate: Crate, prim_path: str) -> list[str]:
    fields = crate.specs[prim_path][1]
    if "apiSchemas" not in fields:
        return []
    list_operation = crate.value(fields["apiSchemas"])
    schemas = []
    for key in SCHEMA_LIST_KEYS:
        schemas.extend(list_operation.get(key, []))
    return schemas


def coupling_schemas_of(crate: Crate, prim_path: str) -> list[str]:
    coupling_schemas = []
    for schema_name in applied_schemas_of(crate, prim_path):
        if schema_name.startswith(COUPLING_SCHEMA_PREFIXES):
            coupling_schemas.append(schema_name)
    return coupling_schemas


def property_names_by_prim(crate: Crate) -> dict[str, set[str]]:
    names_by_prim: dict[str, set[str]] = {}
    for spec_path in crate.specs:
        if "." not in spec_path:
            continue
        prim_path, property_name = spec_path.split(".", 1)
        names_by_prim.setdefault(prim_path, set()).add(property_name)
    return names_by_prim


def revolute_joint_paths_of(crate: Crate) -> list[str]:
    joint_paths = []
    for spec_path in crate.specs:
        if "." in spec_path:
            continue
        fields = crate.specs[spec_path][1]
        if "typeName" in fields and crate.value(fields["typeName"]) == "PhysicsRevoluteJoint":
            joint_paths.append(spec_path)
    return joint_paths


def has_coupling(coupling_schemas: list[str], property_names: set[str]) -> bool:
    if coupling_schemas:
        return True
    for property_name in property_names:
        if property_name.startswith(("newton:mimic", "mjc:target", "mjc:coef", "physxMimicJoint:")):
            return True
    return False


def newton_text(crate: Crate, joint_path: str) -> str:
    target = relationship_target_text(crate, joint_path, "newton:mimicJoint")
    coefficient_0 = value_text(default_value_of(crate, joint_path, "newton:mimicCoef0"))
    coefficient_1 = value_text(default_value_of(crate, joint_path, "newton:mimicCoef1"))
    enabled = value_text(default_value_of(crate, joint_path, "newton:mimicEnabled"))
    return f"newton: follows {target}, coef0 {coefficient_0}, coef1 {coefficient_1}, mimicEnabled {enabled}"


def mujoco_text(crate: Crate, joint_path: str) -> str:
    target = relationship_target_text(crate, joint_path, "mjc:target")
    coefficient_texts = []
    for coefficient_name in MUJOCO_COEFFICIENT_NAMES:
        coefficient_texts.append(value_text(default_value_of(crate, joint_path, coefficient_name)))
    enabled = value_text(default_value_of(crate, joint_path, "physics:jointEnabled"))
    return f"mjc: target {target}, coef0..4 {' '.join(coefficient_texts)}, jointEnabled {enabled}"


def physx_text(crate: Crate, joint_path: str) -> str:
    axis_texts = []
    for axis in MIMIC_AXES:
        reference = relationship_target_text(crate, joint_path, f"physxMimicJoint:{axis}:referenceJoint")
        gearing = default_value_of(crate, joint_path, f"physxMimicJoint:{axis}:gearing")
        if reference == NOT_AUTHORED and gearing is None:
            continue
        offset = value_text(default_value_of(crate, joint_path, f"physxMimicJoint:{axis}:offset"))
        axis_texts.append(f"{axis} reference {reference}, gearing {value_text(gearing)}, offset {offset}")
    if not axis_texts:
        return f"physx: {NOT_AUTHORED}"
    return "physx: " + "; ".join(axis_texts)


def print_joint(crate: Crate, joint_path: str, coupling_schemas: list[str]) -> None:
    schema_text = ", ".join(coupling_schemas) if coupling_schemas else NOT_AUTHORED
    print(f"{last_name_of(joint_path)}")
    print(f"   schemas: {schema_text}")
    print(f"   {newton_text(crate, joint_path)}")
    print(f"   {mujoco_text(crate, joint_path)}")
    print(f"   {physx_text(crate, joint_path)}")


def print_summary(
    crate: Crate, coupled_joints: list[tuple[str, list[str]]], names_by_prim: dict[str, set[str]]
) -> None:
    with_newton_schema = []
    with_newton_target = []
    with_mujoco_schema = []
    with_mujoco_target = []
    with_physx_schema = []
    for joint_path, coupling_schemas in coupled_joints:
        joint_name = last_name_of(joint_path)
        property_names = names_by_prim.get(joint_path, set())
        if "NewtonMimicAPI" in coupling_schemas:
            with_newton_schema.append(joint_name)
        if "newton:mimicJoint" in property_names:
            with_newton_target.append(joint_name)
        if "MjcEqualityJointAPI" in coupling_schemas:
            with_mujoco_schema.append(joint_name)
        if "mjc:target" in property_names:
            with_mujoco_target.append(joint_name)
        for schema_name in coupling_schemas:
            if schema_name.startswith("PhysxMimicJointAPI"):
                with_physx_schema.append(joint_name)
                break
    print("summary:")
    print(
        f"   NewtonMimicAPI applied: {len(with_newton_schema)}; newton:mimicJoint authored: {len(with_newton_target)}"
    )
    print(f"   newton:mimicJoint without NewtonMimicAPI: {sorted(set(with_newton_target) - set(with_newton_schema))}")
    print(f"   NewtonMimicAPI without newton:mimicJoint: {sorted(set(with_newton_schema) - set(with_newton_target))}")
    print(f"   MjcEqualityJointAPI applied: {len(with_mujoco_schema)}; mjc:target authored: {len(with_mujoco_target)}")
    print(f"   MjcEqualityJointAPI on: {sorted(with_mujoco_schema)}")
    print(f"   mjc:target without MjcEqualityJointAPI: {sorted(set(with_mujoco_target) - set(with_mujoco_schema))}")
    print(f"   PhysxMimicJointAPI applied: {len(with_physx_schema)}")


def main() -> None:
    model_root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    crate = Crate(model_root / "usd" / "ALLEX.usd")
    names_by_prim = property_names_by_prim(crate)
    coupled_joints = []
    for joint_path in sorted(revolute_joint_paths_of(crate), key=last_name_of):
        coupling_schemas = coupling_schemas_of(crate, joint_path)
        if has_coupling(coupling_schemas, names_by_prim.get(joint_path, set())):
            coupled_joints.append((joint_path, coupling_schemas))
    print(f"revolute joints with a coupling attribute or schema: {len(coupled_joints)}")
    for joint_path, coupling_schemas in coupled_joints:
        print_joint(crate, joint_path, coupling_schemas)
    print_summary(crate, coupled_joints, names_by_prim)


if __name__ == "__main__":
    main()
