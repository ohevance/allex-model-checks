"""Bodies of the ALLEX MJCF that have no <inertial>: what mass does MuJoCo infer for them?

    python3 check_fingertip_mass.py <path to allex_model>

Needs numpy only. With the compiler defaults of the file (inertiafromgeom="auto",
inertiagrouprange="0 5"), MuJoCo infers the mass of a body without an <inertial> from
its geoms, visual ones included, at the geom density (default 1000 kg/m3). For a mesh
the default mesh/inertia="legacy" computes the volume as written in mesh_volume() below.
"""
import pathlib
import sys
import xml.etree.ElementTree as ET

import numpy as np


def read_stl(path):
    raw = path.read_bytes()
    n = int(np.frombuffer(raw, "<u4", 1, 80)[0])
    rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return np.frombuffer(raw, rec, n, 84)["v"].astype(np.float64)


def mesh_volume(tri):
    """(legacy volume, exact enclosed volume) of a triangle mesh.

    Legacy: pyramids from the area-weighted centroid of the faces give a centre of mass,
    then the absolute volumes of the pyramids from that centre of mass are summed.
    """
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1) / 2
    unit = n / (2 * area[:, None])
    cen = (a + b + c) / 3
    facecen = (cen * area[:, None]).sum(0) / area.sum()
    vol = np.abs(np.einsum("ij,ij->i", cen - facecen, unit) * area / 3)
    com = (vol[:, None] * (0.75 * cen + 0.25 * facecen)).sum(0) / vol.sum()
    legacy = np.abs(np.einsum("ij,ij->i", cen - com, unit) * area / 3).sum()
    exact = abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6
    return legacy, exact


def main(root):
    root = pathlib.Path(root)
    mj = ET.parse(root / "mjcf" / "ALLEX.xml").getroot()
    print("compiler:", dict(mj.find("compiler").attrib))
    for d in mj.find("default").findall("default"):
        print(f"default class {d.get('class')}: geom", dict(d.find("geom").attrib))
    mesh = {m.get("name"): (m.get("file"), float(m.get("scale").split()[0])) for m in mj.find("asset").findall("mesh")}

    parent = {child: body for body in mj.iter("body") for child in body.findall("body")}
    explicit = sum(float(b.find("inertial").get("mass")) for b in mj.iter("body") if b.find("inertial") is not None)
    inferred = 0.0
    print("\nbodies without <inertial>:")
    for body in mj.iter("body"):
        if body.find("inertial") is not None:
            continue
        geoms = body.findall("geom")
        if not geoms:
            print(f"  {body.get('name'):20s} no geom, no joint: stays massless")
            continue
        for g in geoms:
            file, scale = mesh[g.get("mesh")]
            legacy, exact = mesh_volume(read_stl(root / "meshes" / file) * scale)
            mass = 1000.0 * legacy
            inferred += mass
            up = parent[body]
            print(f"  {body.get('name'):20s} geom class {g.get('class')}, mesh {g.get('mesh'):20s} -> {1000 * mass:.4f} g"
                  f" (enclosed volume {1e6 * exact:.4f} cm3); parent {up.get('name')} {1000 * float(up.find('inertial').get('mass')):.2f} g")

    urdf = ET.parse(root / "urdf" / "ALLEX.urdf").getroot()
    urdf_mass = sum(float(l.find("inertial").find("mass").get("value")) for l in urdf.findall("link") if l.find("inertial") is not None)
    tips = [l.get("name") for l in urdf.findall("link") if "Fingertip" in l.get("name") and l.find("inertial") is None]
    print(f"\nURDF: {len(tips)} fingertip links without <inertial>; total mass {urdf_mass:.6f} kg")
    print(f"MJCF: <inertial> elements add up to {explicit:.6f} kg; inferred on top {1000 * inferred:.3f} g -> {explicit + inferred:.6f} kg")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
