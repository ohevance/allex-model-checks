"""Left/right mesh pairs of the ALLEX model: is R_<name>.stl the mirror image of L_<name>.stl?

    python3 check_mesh_mirror.py <path to allex_model>

Needs numpy only. The mirror plane is y = 0 of the link frame, the plane the model itself
uses (the inertials of the left and right hand links are mirrored in y).

The distance printed is the Hausdorff distance between the convex hulls of the two meshes,
max over directions d of |h_A(d) - h_B(d)| with h the support function, sampled on 5000
directions. For a collision mesh this is the distance between the shapes MuJoCo collides
with, because MuJoCo uses the convex hull of a mesh geom. It does not depend on how the
two meshes are triangulated.
"""
import pathlib
import sys

import numpy as np

MIRROR = np.array([1.0, -1.0, 1.0])
LIMIT = 0.5  # mm; the pairs below it differ only by how each side was simplified


def read_stl(path):
    """Unique vertices of a binary STL (in the unit of the file, mm here) and its triangle count."""
    raw = path.read_bytes()
    n = int(np.frombuffer(raw, "<u4", 1, 80)[0])
    rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    assert len(raw) == 84 + n * rec.itemsize, f"{path.name}: not a binary STL"
    tri = np.frombuffer(raw, rec, n, 84)["v"].astype(np.float64)
    return np.unique(tri.reshape(-1, 3), axis=0), n


def directions(count=5000):
    """Unit vectors spread evenly over the sphere (Fibonacci lattice), plus the six axis directions."""
    k = np.arange(count) + 0.5
    z = 1 - 2 * k / count
    phi = k * np.pi * (3 - np.sqrt(5))
    r = np.sqrt(1 - z * z)
    return np.vstack([np.c_[r * np.cos(phi), r * np.sin(phi), z], np.eye(3), -np.eye(3)])


DIRS = directions()


def support(verts):
    """Support function of the convex hull of the vertices, on every direction of DIRS."""
    out = np.empty(len(DIRS))
    for i in range(0, len(DIRS), 250):
        out[i:i + 250] = (verts @ DIRS[i:i + 250].T).max(axis=0)
    return out


def hull_distance(a, b):
    return np.abs(support(a) - support(b)).max()


def main(root):
    meshes = pathlib.Path(root) / "meshes"
    names = sorted(p.name[2:-4] for p in meshes.glob("L_*.stl") if (meshes / ("R_" + p.name[2:])).exists())
    left = {n: read_stl(meshes / f"L_{n}.stl") for n in names}
    right = {n: read_stl(meshes / f"R_{n}.stl") for n in names}
    mirrored = {n: left[n][0] * MIRROR for n in names}
    dist = {n: hull_distance(mirrored[n], right[n][0]) for n in names}

    print(f"left/right mesh pairs: {len(names)}; hull distance above {LIMIT:.1f} mm: {sum(d > LIMIT for d in dist.values())}")
    print("hull distance of every pair [mm], largest first:")
    ranked = sorted(names, key=lambda n: -dist[n])
    for i in range(0, len(ranked), 3):
        print("  " + "   ".join(f"{n:26s}{dist[n]:6.2f}" for n in ranked[i:i + 3]))

    print(f"\npairs above {LIMIT:.1f} mm: box of the mirrored left | box of the right [mm]")
    for n in names:
        if dist[n] <= LIMIT:
            continue
        a, b = mirrored[n], right[n][0]
        print(f"{n:28s} {dist[n]:6.2f} mm   triangles {left[n][1]} | {right[n][1]}")
        for k, axis in enumerate("xyz"):
            print(f"{'':28s} {axis} {a[:, k].min():7.2f} .. {a[:, k].max():7.2f} | {b[:, k].min():7.2f} .. {b[:, k].max():7.2f}")

    # collision pieces of one link that are numbered differently on the two sides
    print("\npieces that match a piece with another number on the other side:")
    for n in names:
        if dist[n] > LIMIT and n[-1].isdigit():
            for other in names:
                if other != n and other[:-1] == n[:-1] and hull_distance(mirrored[n], right[other][0]) < 1.0:
                    print(f"  L_{n} ~ R_{other}: {hull_distance(mirrored[n], right[other][0]):.2f} mm")

    # the right thumb tip: the same meshes after moving them 2 mm along +x
    print("\nright thumb tip, hull distance to the mirrored left mesh [mm]:")
    for n in ("Thumb_Distal_Gray", "Thumb_Distal_Collision", "Thumb_Distal_Pad"):
        moved = right[n][0] + np.array([2.0, 0.0, 0.0])
        print(f"  {n:24s} as published {dist[n]:5.2f}   moved by +2 mm in x {hull_distance(mirrored[n], moved):5.2f}")

    print("\nx-extent of every thumb mesh of both hands [mm]; '<--' marks the ones not centred on x = 0:")
    for p in sorted(meshes.glob("?_Thumb_*.stl")):
        v, _ = read_stl(p)
        lo, hi = v[:, 0].min(), v[:, 0].max()
        print(f"  {p.name:34s} {lo:7.2f} .. {hi:6.2f}   centre {0.5 * (lo + hi):6.2f} {'<--' if abs(lo + hi) > 0.2 else ''}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
