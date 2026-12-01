"""Collision bits of the ALLEX MJCF: which collision geoms can meet which?

    python3 check_thumb_proximal_collision.py <path to allex_model>

Needs numpy. With scipy installed it also prints the convex hull volume of each collision
piece of the thumb proximal link (the pieces are consecutive slabs along the link).

MuJoCo lets two geoms collide when the contype of one shares a bit with the conaffinity
of the other (XML reference, body/geom/contype). The script applies that rule to every
pair of geoms that sit on different bodies; it does not apply the parent-child filter.
"""
import pathlib
import sys
import xml.etree.ElementTree as ET

import numpy as np


def collision_geoms(root):
    """(body, mesh, contype, conaffinity) of every geom, with the default classes resolved."""
    mj = ET.parse(pathlib.Path(root) / "mjcf" / "ALLEX.xml").getroot()
    classes = {}
    for d in mj.find("default").findall("default"):
        g = d.find("geom")
        classes[d.get("class")] = dict(g.attrib) if g is not None else {}
    geoms = []

    def walk(body):
        for g in body.findall("geom"):
            merged = {"contype": "1", "conaffinity": "1", **classes.get(g.get("class"), {}), **g.attrib}
            geoms.append((body.get("name"), g.get("mesh"), int(merged["contype"]), int(merged["conaffinity"])))
        for child in body.findall("body"):
            walk(child)

    for body in mj.find("worldbody").findall("body"):
        walk(body)
    return geoms


def can_collide(a, b):
    return bool(a[2] & b[3]) or bool(b[2] & a[3])


def read_stl(path):
    raw = path.read_bytes()
    n = int(np.frombuffer(raw, "<u4", 1, 80)[0])
    rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return np.frombuffer(raw, rec, n, 84)["v"].astype(np.float64)


def volumes(root):
    try:
        from scipy.spatial import ConvexHull
    except ImportError:
        print("\nscipy is not installed: the hull volumes are not computed")
        return
    meshes = pathlib.Path(root) / "meshes"
    print("\nthumb proximal link, convex hull of each collision piece (y runs along the link, from the CMC joint to the MCP joint):")
    for side in "LR":
        hulls = []
        for i in (1, 2, 3, 4):
            verts = np.unique(read_stl(meshes / f"{side}_Thumb_Proximal_Collision{i}.stl").reshape(-1, 3), axis=0)
            hulls.append(ConvexHull(verts))
        total = sum(h.volume for h in hulls)
        for i, h in enumerate(hulls, 1):
            v = h.points
            print(f"  {side} piece {i}: y {v[:, 1].min():7.2f} .. {v[:, 1].max():6.2f}   z {v[:, 2].min():7.2f} .. {v[:, 2].max():6.2f} mm"
                  f"   volume {h.volume:8.1f} mm3 = {100 * h.volume / total:4.1f} % of the four")
        print(f"  {side} sum of the four: {total:.1f} mm3")
        shell = np.unique(read_stl(meshes / f"{side}_Thumb_Proximal_Gray.stl").reshape(-1, 3), axis=0)
        print(f"  {side} visual shell ({side}_Thumb_Proximal_Gray): y {shell[:, 1].min():7.2f} .. {shell[:, 1].max():6.2f}"
              f"   z {shell[:, 2].min():7.2f} .. {shell[:, 2].max():6.2f} mm")


def main(root):
    geoms = collision_geoms(root)
    active = [g for g in geoms if g[2] or g[3]]
    print(f"geoms: {len(geoms)}; with contype = conaffinity = 0 (visual): {len(geoms) - len(active)}; others: {len(active)}")
    print("contype / conaffinity of the others:", sorted({(g[2], g[3]) for g in active}))
    print("geoms whose bits are not 1 / 1:")
    for g in active:
        if (g[2], g[3]) != (1, 1):
            print(f"  {g[1]} on {g[0]}: contype {g[2]}, conaffinity {g[3]}")
    obstacle = ("an object", "default geom", 1, 1)
    print("\npartners by the bit rule (geoms on other bodies), and whether a default geom (1 / 1) can touch it:")
    for name in ("L_Thumb_Proximal_Collision1", "R_Thumb_Proximal_Collision1",
                 "L_Thumb_Proximal_Collision2", "R_Thumb_Proximal_Collision2"):
        g = next(x for x in active if x[1] == name)
        others = [x for x in active if x[0] != g[0]]
        print(f"  {name}: {sum(can_collide(g, x) for x in others)} of {len(others)}; default geom: {can_collide(g, obstacle)}")
    volumes(root)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
