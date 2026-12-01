"""What usd/ALLEX.usd says about masses, collision filters and joint couplings, next to the MJCF.

    python3 check_usd.py <path to allex_model>

Needs numpy and usdc_reader.py (next to this file); no USD libraries.
"""
import collections
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from usdc_reader import Crate  # noqa: E402


def targets(crate, path, rel):
    v = crate.get(f"{path}.{rel}", "targetPaths")
    return [] if not v else v.get("explicit", []) + v.get("prepended", []) + v.get("appended", [])


def main(root):
    root = pathlib.Path(root)
    crate = Crate(root / "usd" / "ALLEX.usd")
    mjcf = ET.parse(root / "mjcf" / "ALLEX.xml").getroot()
    attr = lambda path, name: crate.get(f"{path}.{name}", "default")
    prims = [p for p in crate.specs if "." not in p]
    schemas = {}
    for p in prims:
        fields = crate.specs[p][1]
        if "apiSchemas" in fields:
            v = crate.value(fields["apiSchemas"])
            schemas[p] = sum((v.get(k, []) for k in ("explicit", "prepended", "appended", "added")), [])
    name = lambda p: p.rsplit("/", 1)[1]
    bodies = {name(p): p for p, s in schemas.items() if "PhysicsRigidBodyAPI" in s}
    print("creator:", [t for t in crate.tokens if "Converter" in t], "| rigid bodies:", len(bodies))

    # 1. masses
    inertial = {b.get("name"): b.find("inertial") for b in mjcf.iter("body")}
    print("\n1. bodies whose USD mass differs from the MJCF <inertial> mass:")
    total = 0.0
    for n, p in bodies.items():
        mass = attr(p, "physics:mass")
        total += mass
        i = inertial[n]
        ref = float(i.get("mass")) if i is not None else None
        if ref is None or abs(mass - ref) > 2e-6 * max(ref, 1e-3):
            inertia = attr(p, "physics:diagonalInertia")
            print(f"   {n:20s} USD mass {mass:.7g} kg, inertia {inertia[0]:.4g} | MJCF "
                  + ("no <inertial>" if i is None else f"mass {i.get('mass')}, diaginertia {i.get('diaginertia')}"))
    print(f"   total mass in the USD: {total:.6f} kg")

    # 2. collision filters
    pairs = set()
    for p in prims:
        for t in targets(crate, p, "physics:filteredPairs"):
            pairs.add(frozenset((name(p), name(t))))
    per_body = collections.Counter(b for pair in pairs for b in pair)
    with_shapes = {name(p.rsplit("/", 1)[0]) for p in prims if "Collision" in name(p)} & set(bodies)
    print(f"\n2. physics:filteredPairs: {len(pairs)} body pairs; bodies with collision shapes: {len(with_shapes)}")
    print(f"   self collisions on the articulation root: physxArticulation:enabledSelfCollisions = "
          f"{attr(bodies['Base_Link'], 'physxArticulation:enabledSelfCollisions')}")
    for n in ("L_Thumb_Proximal_Link", "R_Thumb_Proximal_Link"):
        partners = {b for pair in pairs if n in pair for b in pair if b != n}
        free = sorted(with_shapes - partners - {n})
        print(f"   {n}: filtered against {per_body[n]} bodies; "
              + (f"not filtered against {free}" if len(free) < 5 else f"not filtered against {len(free)} bodies")
              + (f"; the one pair: {sorted(partners)}" if len(partners) == 1 else ""))
    for n in ("L_Thumb_Proximal_Collision1", "R_Thumb_Proximal_Collision1"):
        shapes = [p for p in prims if name(p) == n and "typeName" in crate.specs[p][1] and crate.value(crate.specs[p][1]["typeName"]) == "Mesh"]
        enabled = sorted({str(attr(p, "physics:collisionEnabled")) for p in shapes})
        print(f"   collider {n}: {len(shapes)} mesh prims, physics:collisionEnabled {enabled} (None: not authored, so enabled)")
    groups = [p for p in prims if "typeName" in crate.specs[p][1] and crate.value(crate.specs[p][1]["typeName"]) == "PhysicsCollisionGroup"]
    print(f"   PhysicsCollisionGroup prims: {len(groups)}")
    rest = sorted(tuple(sorted(pair)) for pair in pairs if "L_Thumb_Proximal_Link" not in pair)
    print(f"   pairs without L_Thumb_Proximal_Link: {len(rest)}, e.g. {rest[0]}, {rest[1]}")

    # 3. couplings
    joints = {name(p): p for p in prims if "typeName" in crate.specs[p][1] and crate.value(crate.specs[p][1]["typeName"]) == "PhysicsRevoluteJoint"}
    newton, physx = {}, {}
    for n, p in joints.items():
        t = targets(crate, p, "newton:mimicJoint")
        if t:
            newton[n] = (name(t[0]), attr(p, "newton:mimicCoef0"), attr(p, "newton:mimicCoef1"))
        for axis in ("rotX", "rotY", "rotZ"):
            gearing = attr(p, f"physxMimicJoint:{axis}:gearing")
            if gearing is not None:
                physx[n] = (name(targets(crate, p, f"physxMimicJoint:{axis}:referenceJoint")[0]), attr(p, f"physxMimicJoint:{axis}:offset"), gearing)
    print(f"\n3. revolute joints: {len(joints)}; with newton:mimicJoint: {len(newton)}; with a PhysX mimic joint: {len(physx)}")
    print(f"   {'joint':26s} {'Newton: follows':26s} {'coef0':>10s} {'coef1':>9s} | {'PhysX: reference':24s} {'offset':>7s} {'gearing':>9s}")
    for n in sorted(set(newton) | set(physx)):
        if n.startswith("R_") or ("DIP" in n and "Index" not in n):
            continue                                          # the right hand and the other fingers repeat these values
        a, b = newton.get(n), physx.get(n)
        coef0 = f"{a[1]:10.6f}" if a and a[1] is not None else f"{'(unset)':>10s}"
        left = f"{a[0]:26s} {coef0} {a[2]:9.6f}" if a else f"{'-':26s} {'':10s} {'':9s}"
        right = f"{b[0]:24s} {b[1]:7.4f} {b[2]:9.6f}" if b else "-"
        print(f"   {n:26s} {left} | {right}")
    loops = sorted({tuple(sorted((n, v[0]))) for n, v in newton.items() if v[0] in newton and newton[v[0]][0] == n})
    print(f"   joints that follow each other in the Newton schema: {loops}")

    # 4. layer documentation
    doc = crate.get("/", "documentation") or ""
    paths = re.findall(r"root layer (\S+)", doc)
    print(f"\n4. layer documentation: {len(paths)} absolute paths of the machine that built the file "
          f"({sum(p.startswith('/tmp/') for p in paths)} under /tmp, {sum(p.startswith('/home/') for p in paths)} under a home directory)")
    for p in paths:
        print("   " + re.sub(r"^/home/[^/]+/.*/([^/]+/[^/]+)$", r"/home/<user>/.../\1", p))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
