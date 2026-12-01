"""Size of the collision meshes of the ALLEX model, and collision meshes that are copies of visual meshes.

    python3 check_collision_meshes.py <path to allex_model>

Needs numpy. With scipy installed it also prints the number of convex hull vertices,
the shape MuJoCo collides with for a mesh geom.
"""
import hashlib
import pathlib
import sys
import xml.etree.ElementTree as ET

import numpy as np

try:
    from scipy.spatial import ConvexHull
except ImportError:
    ConvexHull = None


def triangles(path):
    raw = path.read_bytes()
    n = int(np.frombuffer(raw, "<u4", 1, 80)[0])
    rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return np.frombuffer(raw, rec, n, 84)["v"]


def main(root):
    root = pathlib.Path(root)
    mjcf = ET.parse(root / "mjcf" / "ALLEX.xml").getroot()
    file = {m.get("name"): m.get("file") for m in mjcf.find("asset").findall("mesh")}
    used = {}
    for g in mjcf.iter("geom"):
        if g.get("mesh"):
            used.setdefault(g.get("class"), set()).add(file[g.get("mesh")])
    rows = []
    for name in sorted(used["collision"]):
        tri = triangles(root / "meshes" / name)
        hull = len(ConvexHull(np.unique(tri.reshape(-1, 3), axis=0)).vertices) if ConvexHull else None
        rows.append((len(tri), hull, name, (root / "meshes" / name).stat().st_size))
    rows.sort(reverse=True)
    total = sum(r[0] for r in rows)
    print(f"collision mesh files: {len(rows)}; triangles: {total}; median per file: {int(np.median([r[0] for r in rows]))}")
    if ConvexHull:
        print(f"convex hull vertices: {sum(r[1] for r in rows)} in total; median per file: {int(np.median([r[1] for r in rows]))}")
    print(f"\n{'file':34s} {'triangles':>9s} {'share':>6s} {'hull vertices':>13s} {'size':>8s}")
    for tri, hull, name, size in rows[:8]:
        print(f"{name:34s} {tri:9d} {100 * tri / total:5.1f}% {str(hull) if hull else '-':>13s} {size / 1e6:6.1f} MB")
    forearm = sum(r[0] for r in rows if r[2].startswith("Forearm_"))
    print(f"the three Forearm_Collision files: {forearm} triangles = {100 * forearm / total:.1f} % of all collision triangles")

    folder = sum(p.stat().st_size for p in (root / "meshes").glob("*.stl"))
    print(f"mesh folder: {folder / 1e6:.1f} MB in {len(list((root / 'meshes').glob('*.stl')))} files; the three Forearm_Collision files: "
          f"{sum(r[3] for r in rows if r[2].startswith('Forearm_')) / 1e6:.1f} MB")

    digest = {}
    for p in sorted((root / "meshes").glob("*.stl")):
        digest.setdefault(hashlib.sha256(p.read_bytes()).hexdigest(), []).append(p.name)
    print("\nbyte-identical mesh files:")
    for names in digest.values():
        if len(names) > 1:
            kinds = ["collision" if n in used["collision"] else "visual" for n in names]
            print("  " + " = ".join(f"{n} ({k})" for n, k in zip(names, kinds)) + f", {(root / 'meshes' / names[0]).stat().st_size / 1e6:.1f} MB each")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
