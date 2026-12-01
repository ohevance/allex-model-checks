"""Does the thumb proximal link reach the palm? A sweep of the two thumb base joints of each hand.

    python3 check_thumb_palm_sweep.py <path to allex_model>

Needs numpy and scipy. For 31 x 19 poses of the thumb yaw and CMC joints (their full
ranges; every other joint at zero) it intersects the convex hull of each collision piece
of the thumb proximal link with the convex hull of each collision piece of the palm,
ignoring the collision bits, and reports the pairs that overlap. The size of an overlap
is the diameter of the largest sphere that fits inside it (one linear program per pair).
It takes about two minutes.
"""
import pathlib
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull


def vec(text, default):
    return np.array([float(x) for x in (text or default).split()])


def rot(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def about(axis, angle):
    return rot(np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis / np.linalg.norm(axis)])


def hull(path):
    raw = path.read_bytes()
    n = int(np.frombuffer(raw, "<u4", 1, 80)[0])
    rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    verts = np.unique(np.frombuffer(raw, rec, n, 84)["v"].astype(np.float64).reshape(-1, 3), axis=0) * 0.001
    h = ConvexHull(verts)
    eq = np.unique(np.round(h.equations, 9), axis=0)          # one row per face plane: n.x + d <= 0 inside
    centre = verts[h.vertices].mean(0)
    return eq[:, :3], eq[:, 3], centre, np.linalg.norm(verts[h.vertices] - centre, axis=1).max()


def overlap(a, b):
    """Diameter of the largest sphere inside the intersection of two convex polytopes, 0 if they do not overlap."""
    normals = np.vstack([a[0], b[0]])
    res = linprog([0, 0, 0, -1], A_ub=np.c_[normals, np.ones(len(normals))], b_ub=-np.r_[a[1], b[1]],
                  bounds=[(None, None)] * 3 + [(None, 1.0)], method="highs")
    return 2 * max(res.x[3], 0.0) if res.status == 0 else 0.0


def main(root):
    root = pathlib.Path(root)
    mjcf = ET.parse(root / "mjcf" / "ALLEX.xml").getroot()
    file = {m.get("name"): m.get("file") for m in mjcf.find("asset").findall("mesh")}
    body = {b.get("name"): b for b in mjcf.iter("body")}
    pieces = lambda b: {g.get("mesh"): hull(root / "meshes" / file[g.get("mesh")]) for g in b.findall("geom") if g.get("class") == "collision"}
    for side in "LR":
        palm, yaw_link, prox = body[f"{side}_Palm_Link"], body[f"{side}_Thumb_Yaw_Link"], body[f"{side}_Thumb_Proximal_Link"]
        assert yaw_link in list(palm) and prox in list(yaw_link)
        palm_pieces, prox_pieces = pieces(palm), pieces(prox)
        j1, j2 = yaw_link.find("joint"), prox.find("joint")
        seen, poses, where_any = {}, 0, {}
        for yaw in np.linspace(*vec(j1.get("range"), None), 31):
            for cmc in np.linspace(*vec(j2.get("range"), None), 19):
                poses += 1
                r1 = rot(vec(yaw_link.get("quat"), "1 0 0 0")) @ about(vec(j1.get("axis"), None), yaw)
                r2 = rot(vec(prox.get("quat"), "1 0 0 0")) @ about(vec(j2.get("axis"), None), cmc)
                r, p = r1 @ r2, vec(yaw_link.get("pos"), None) + r1 @ vec(prox.get("pos"), None)   # proximal link in the palm frame
                for name, (n, d, c, radius) in prox_pieces.items():
                    moved = (n @ r.T, d - (n @ r.T) @ p, r @ c + p, radius)
                    for other, q in palm_pieces.items():
                        if np.linalg.norm(moved[2] - q[2]) < radius + q[3]:
                            size = overlap(moved, q)
                            if size > 1e-6:
                                where_any.setdefault(name, set()).add((yaw, cmc))
                                s = seen.setdefault((name, other), [0, 0.0, None])
                                s[0] += 1
                                if size > s[1]:
                                    s[1], s[2] = size, (yaw, cmc)
        print(f"{side} hand: {poses} poses, {len(prox_pieces)} thumb proximal pieces x {len(palm_pieces)} palm pieces")
        for (name, other), (count, size, where) in sorted(seen.items()):
            print(f"  {name:28s} x {other:24s} overlaps in {count} poses, at most {1000 * size:.2f} mm (yaw {where[0]:.3f}, CMC {where[1]:.3f} rad)")
        for name, hits in sorted(where_any.items()):
            print(f"  {name}: overlaps the palm in {len(hits)} of {poses} poses, all with |yaw| <= {max(abs(h[0]) for h in hits):.2f}"
                  f" and CMC >= {min(h[1] for h in hits):.2f} rad")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
