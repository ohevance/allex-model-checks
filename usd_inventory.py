"""An inventory of usd/ALLEX.usd: the kinds of prims, the applied schemas and the physics attributes in the file.

    python3 usd_inventory.py <path to the model folder>      # the folder that holds usd/

Needs numpy and usdc_reader.py (next to this file); no USD libraries. It only reads the file.
"""

import collections
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from usdc_reader import Crate  # noqa: E402

SCHEMA_LIST_KEYS = ("explicit", "prepended", "appended", "added")
TARGET_LIST_KEYS = ("explicit", "prepended", "appended")
PHYSICS_NAME_PREFIXES = ("physics:", "physx", "newton:", "mjc:", "isaac:")
STAGE_FIELD_NAMES = ("defaultPrim", "metersPerUnit", "kilogramsPerUnit", "upAxis")
MASS_ATTRIBUTE_NAMES = (
    "physics:mass",
    "physics:density",
    "physics:centerOfMass",
    "physics:diagonalInertia",
    "physics:principalAxes",
)
COLLIDER_ATTRIBUTE_NAMES = ("physics:density", "physics:mass", "physics:collisionEnabled", "physics:approximation")
ENTRIES_PER_LINE = 5
NAMES_PER_LINE = 6
MOST_VALUES_TO_LIST = 6
MOST_FILTER_COUNTS_TO_LIST = 6
LONGEST_FIELD_TEXT = 90


def last_name_of(prim_path: str) -> str:
    return prim_path.rsplit("/", 1)[-1]


def default_value_of(crate: Crate, prim_path: str, attribute_name: str) -> object:
    return crate.get(f"{prim_path}.{attribute_name}", "default")


def type_name_of(crate: Crate, prim_path: str) -> str:
    fields = crate.specs[prim_path][1]
    if "typeName" not in fields:
        return "(none)"
    return str(crate.value(fields["typeName"]))


def applied_schemas_of(crate: Crate, prim_path: str) -> list[str]:
    fields = crate.specs[prim_path][1]
    if "apiSchemas" not in fields:
        return []
    list_operation = crate.value(fields["apiSchemas"])
    schemas = []
    for key in SCHEMA_LIST_KEYS:
        schemas.extend(list_operation.get(key, []))
    return schemas


def print_counter(title: str, counter: collections.Counter) -> None:
    entries = []
    for name, count in counter.most_common():
        entries.append(f"{name} {count}")
    print(f"{title} ({len(entries)}):")
    for start in range(0, len(entries), ENTRIES_PER_LINE):
        print("   " + ", ".join(entries[start : start + ENTRIES_PER_LINE]))


def short_text(value: object) -> str:
    text = str(value)
    if len(text) > LONGEST_FIELD_TEXT:
        return text[:LONGEST_FIELD_TEXT] + "..."
    return text


class Inventory:
    """The prims and the property specs of one crate file, grouped for the questions below."""

    def __init__(self, crate: Crate) -> None:
        self.crate = crate
        self.prim_paths = []
        self.property_names_by_prim = collections.defaultdict(list)
        self.child_paths_by_prim = collections.defaultdict(list)
        for spec_path in crate.specs:
            if "." in spec_path:
                prim_path, property_name = spec_path.split(".", 1)
                self.property_names_by_prim[prim_path].append(property_name)
                continue
            self.prim_paths.append(spec_path)
            if spec_path != "/":
                parent_path = spec_path.rsplit("/", 1)[0]
                if parent_path == "":
                    parent_path = "/"
                self.child_paths_by_prim[parent_path].append(spec_path)
        self.schemas_by_prim = {}
        for prim_path in self.prim_paths:
            self.schemas_by_prim[prim_path] = applied_schemas_of(crate, prim_path)

    def prims_with_schema(self, schema_name: str) -> list[str]:
        matching_paths = []
        for prim_path in self.prim_paths:
            if schema_name in self.schemas_by_prim[prim_path]:
                matching_paths.append(prim_path)
        return matching_paths


def print_file_and_stage(model_root: pathlib.Path, inventory: Inventory) -> None:
    usd_path = model_root / "usd" / "ALLEX.usd"
    crate = inventory.crate
    creator_tokens = []
    for token in crate.tokens:
        if "Converter" in token:
            creator_tokens.append(token)
    print(f"file: usd/ALLEX.usd, {usd_path.stat().st_size} bytes")
    print("creator:", creator_tokens)
    stage_texts = []
    for field_name in STAGE_FIELD_NAMES:
        stage_texts.append(f"{field_name} {crate.get('/', field_name)}")
    print("stage: " + " | ".join(stage_texts))
    property_count = 0
    for property_names in inventory.property_names_by_prim.values():
        property_count = property_count + len(property_names)
    print(f"specs: {len(inventory.prim_paths)} prims, {property_count} properties")


def print_kinds(inventory: Inventory) -> None:
    type_counter = collections.Counter()
    schema_counter = collections.Counter()
    for prim_path in inventory.prim_paths:
        type_counter[type_name_of(inventory.crate, prim_path)] += 1
        for schema_name in inventory.schemas_by_prim[prim_path]:
            schema_counter[schema_name] += 1
    print_counter("prim types", type_counter)
    print_counter("applied schemas", schema_counter)
    name_counter = collections.Counter()
    for property_names in inventory.property_names_by_prim.values():
        for property_name in property_names:
            if property_name.startswith(PHYSICS_NAME_PREFIXES):
                name_counter[property_name] += 1
    print_counter("physics property names, with the number of prims that carry each", name_counter)


def physics_property_names_of(inventory: Inventory, prim_path: str) -> list[str]:
    physics_property_names = []
    for property_name in inventory.property_names_by_prim.get(prim_path, []):
        if property_name.startswith(PHYSICS_NAME_PREFIXES):
            physics_property_names.append(property_name)
    return sorted(physics_property_names)


def child_texts_of(inventory: Inventory, body_path: str) -> list[str]:
    child_texts = []
    for child_path in inventory.child_paths_by_prim.get(body_path, []):
        if "PhysicsRigidBodyAPI" in inventory.schemas_by_prim[child_path]:
            continue
        child_texts.append(f"{last_name_of(child_path)}({type_name_of(inventory.crate, child_path)})")
    return sorted(child_texts)


def print_bodies_without_mass(inventory: Inventory, paths_without_mass: list[str]) -> None:
    paths_by_signature = collections.defaultdict(list)
    for body_path in paths_without_mass:
        signature = (
            f"schemas {inventory.schemas_by_prim[body_path]}"
            f" | physics properties {physics_property_names_of(inventory, body_path)}"
        )
        paths_by_signature[signature].append(body_path)
    print("   bodies without a physics:mass value, grouped by what they carry:")
    for signature, body_paths in paths_by_signature.items():
        body_names = []
        for body_path in body_paths:
            body_names.append(last_name_of(body_path))
        print(f"   {len(body_paths)} bodies: {signature}")
        for start in range(0, len(body_names), NAMES_PER_LINE):
            print("      " + ", ".join(body_names[start : start + NAMES_PER_LINE]))
        print(f"      children of {body_names[0]}: {child_texts_of(inventory, body_paths[0])}")
        print_property_fields(inventory, body_paths[0])


def print_property_fields(inventory: Inventory, prim_path: str) -> None:
    crate = inventory.crate
    print(f"      every property of {last_name_of(prim_path)}:")
    for property_name in sorted(inventory.property_names_by_prim.get(prim_path, [])):
        fields = crate.specs[f"{prim_path}.{property_name}"][1]
        field_texts = []
        for field_name, representation in fields.items():
            field_texts.append(f"{field_name}={short_text(crate.value(representation))}")
        print(f"         {property_name}: " + ", ".join(field_texts))


def print_rigid_bodies(inventory: Inventory) -> None:
    crate = inventory.crate
    body_paths = inventory.prims_with_schema("PhysicsRigidBodyAPI")
    paths_without_mass = []
    for body_path in body_paths:
        if default_value_of(crate, body_path, "physics:mass") is None:
            paths_without_mass.append(body_path)
    print(
        f"rigid bodies: {len(body_paths)} | with a physics:mass value: {len(body_paths) - len(paths_without_mass)}"
        f" | without: {len(paths_without_mass)}"
    )
    attribute_texts = []
    for attribute_name in MASS_ATTRIBUTE_NAMES:
        count = 0
        for body_path in body_paths:
            if default_value_of(crate, body_path, attribute_name) is not None:
                count = count + 1
        attribute_texts.append(f"{attribute_name} {count}")
    print("   rigid bodies with a value for: " + ", ".join(attribute_texts))
    mass_api_count = 0
    for body_path in body_paths:
        if "PhysicsMassAPI" in inventory.schemas_by_prim[body_path]:
            mass_api_count = mass_api_count + 1
    print(f"   rigid bodies with PhysicsMassAPI applied: {mass_api_count}")
    if paths_without_mass:
        print_bodies_without_mass(inventory, paths_without_mass)


def print_colliders(inventory: Inventory) -> None:
    crate = inventory.crate
    collider_paths = inventory.prims_with_schema("PhysicsCollisionAPI")
    type_counter = collections.Counter()
    for collider_path in collider_paths:
        type_counter[type_name_of(crate, collider_path)] += 1
    print(f"colliders (PhysicsCollisionAPI): {len(collider_paths)}; prim types {dict(type_counter.most_common())}")
    for attribute_name in COLLIDER_ATTRIBUTE_NAMES:
        value_counter = collections.Counter()
        for collider_path in collider_paths:
            value_counter[str(default_value_of(crate, collider_path, attribute_name))] += 1
        print(f"   {attribute_name} on the colliders: {dict(value_counter.most_common(MOST_VALUES_TO_LIST))}")
    collider_path_set = set(collider_paths)
    body_path_set = set(inventory.prims_with_schema("PhysicsRigidBodyAPI"))
    for attribute_name in ("physics:mass", "physics:density"):
        other_count = 0
        for prim_path in inventory.prim_paths:
            if prim_path in collider_path_set or prim_path in body_path_set:
                continue
            if default_value_of(crate, prim_path, attribute_name) is not None:
                other_count = other_count + 1
        print(f"   {attribute_name} on prims that are neither a rigid body nor a collider: {other_count}")


def tuple_text(value: object) -> str:
    if value is None:
        return "none"
    component_texts = []
    for component in value:
        component_texts.append(f"{component:.4g}")
    return "(" + ", ".join(component_texts) + ")"


def print_fingertips(inventory: Inventory) -> None:
    crate = inventory.crate
    print("fingertip bodies:")
    for body_path in inventory.prims_with_schema("PhysicsRigidBodyAPI"):
        body_name = last_name_of(body_path)
        if not body_name.endswith("_Fingertip"):
            continue
        mass = default_value_of(crate, body_path, "physics:mass")
        mass_text = "none" if mass is None else f"{mass:.7g} kg"
        inertia_text = tuple_text(default_value_of(crate, body_path, "physics:diagonalInertia"))
        centre_text = tuple_text(default_value_of(crate, body_path, "physics:centerOfMass"))
        print(f"   {body_name:20s} mass {mass_text}, diagonalInertia {inertia_text}, centerOfMass {centre_text}")


def print_filtered_pairs(inventory: Inventory) -> None:
    crate = inventory.crate
    filtered_pairs = set()
    for prim_path in inventory.prim_paths:
        list_operation = crate.get(f"{prim_path}.physics:filteredPairs", "targetPaths")
        if not list_operation:
            continue
        for key in TARGET_LIST_KEYS:
            for target_path in list_operation.get(key, []):
                filtered_pairs.add(frozenset((last_name_of(prim_path), last_name_of(target_path))))
    pair_count_by_body = collections.Counter()
    for pair in filtered_pairs:
        for body_name in pair:
            pair_count_by_body[body_name] += 1
    names_by_falling_count = sorted(
        pair_count_by_body, key=lambda body_name: (-pair_count_by_body[body_name], body_name)
    )
    count_texts = []
    for body_name in names_by_falling_count[:MOST_FILTER_COUNTS_TO_LIST]:
        count_texts.append(f"{body_name} {pair_count_by_body[body_name]}")
    print(f"filtered pairs: {len(filtered_pairs)}; bodies with the most partners: " + ", ".join(count_texts))


def main() -> None:
    model_root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    inventory = Inventory(Crate(model_root / "usd" / "ALLEX.usd"))
    print_file_and_stage(model_root, inventory)
    print_kinds(inventory)
    print_rigid_bodies(inventory)
    print_colliders(inventory)
    print_fingertips(inventory)
    print_filtered_pairs(inventory)


if __name__ == "__main__":
    main()
