"""Left/right inertials of the ALLEX MJCF: is each right link the mirror image of the left one, or the same part?

    python3 check_inertial_mirror.py <path to allex_model>

Needs numpy only. For every L_/R_ body pair with an <inertial> it compares the centre of
mass and the inertia tensor (both in the link frame) twice: against the left values
mirrored in y, and against the left values unchanged. A link that is a mirrored part
passes the first test, a part shared by both arms passes the second, a link symmetric
in y passes both. A pair that passes neither with the same reading for the centre of
mass and for the tensor is reported.
"""
import pathlib
import sys
import xml.etree.ElementTree as ET

import numpy as np

M = np.diag([1.0, -1.0, 1.0])


def vec(text):
    return np.array([float(x) for x in text.split()])


def rot(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def main(root):
    mj = ET.parse(pathlib.Path(root) / "mjcf" / "ALLEX.xml").getroot()
    inertial = {}
    for body in mj.iter("body"):
        i = body.find("inertial")
        if i is not None:
            r = rot(vec(i.get("quat", "1 0 0 0")))
            diag = vec(i.get("diaginertia"))
            inertial[body.get("name")] = (float(i.get("mass")), vec(i.get("pos")), r @ np.diag(diag) @ r.T, np.sort(diag), i)
    pairs = sorted(n[2:] for n in inertial if n.startswith("L_") and "R_" + n[2:] in inertial)
    print(f"left/right body pairs with an inertial: {len(pairs)}")
    print(f"{'link':24s} {'centre of mass':>16s} {'inertia tensor':>16s}")
    for name in pairs:
        ml, cl, tl, dl, _ = inertial["L_" + name]
        mr, cr, tr, dr, _ = inertial["R_" + name]
        scale = np.abs(tl).max()
        com = {"mirrored": np.abs(M @ cl - cr).max() < 1e-6, "same": np.abs(cl - cr).max() < 1e-6}
        ten = {"mirrored": np.abs(M @ tl @ M - tr).max() < 1e-4 * scale, "same": np.abs(tl - tr).max() < 1e-4 * scale}
        word = lambda t: "both" if t["mirrored"] and t["same"] else "mirrored" if t["mirrored"] else "same" if t["same"] else "neither"
        consistent = (com["mirrored"] and ten["mirrored"]) or (com["same"] and ten["same"])
        notes = []
        if not consistent:
            notes.append("<-- no single reading fits")
        if ml != mr:
            notes.append(f"mass {ml} | {mr}")
        if np.abs(dl - dr).max() > 1e-9 * dl.max():
            notes.append(f"principal moments differ by up to {np.abs(dl - dr).max():.3g} kg m2 ({100 * np.abs(dl / dr - 1).max():.4f} %)")
        print(f"{name:24s} {word(com):>16s} {word(ten):>16s}   {'; '.join(notes)}")

    name = "Wrist_Pitch_Link"
    ml, cl, _, _, el = inertial["L_" + name]
    mr, cr, _, _, er = inertial["R_" + name]
    print(f"\nL_{name}: pos {el.get('pos')}  quat {el.get('quat')}")
    print(f"R_{name}: pos {er.get('pos')}  quat {er.get('quat')}")
    gap = np.linalg.norm(M @ cl - cr)
    print(f"distance between the right centre of mass and the mirror image of the left one: {1000 * gap:.1f} mm")
    print(f"mass {mr} kg -> gravity torque difference of up to m g d = {mr * 9.81 * gap:.4f} N m")
    for side in "LR":
        e = inertial[f"{side}_Upper_Arm_Link"][4]
        print(f"{side}_Upper_Arm_Link: diaginertia {e.get('diaginertia')}")

    # body frames: position and orientation of each right body in its parent, against the mirrored left one
    body = {b.get("name"): b for b in mj.iter("body")}
    names = sorted(n[2:] for n in body if n.startswith("L_") and "R_" + n[2:] in body)
    print(f"\nleft/right body pairs: {len(names)}; frames that are not mirror images (position above 1e-6 m or rotation above 1e-4):")
    for n in names:
        left, right = body["L_" + n], body["R_" + n]
        dp = np.abs(M @ vec(left.get("pos", "0 0 0")) - vec(right.get("pos", "0 0 0"))).max()
        dr = np.abs(M @ rot(vec(left.get("quat", "1 0 0 0"))) @ M - rot(vec(right.get("quat", "1 0 0 0")))).max()
        if dp > 1e-6 or dr > 1e-4:
            print(f"  {n}: L pos {left.get('pos')} | R pos {right.get('pos')} | difference {1000 * dp:.3f} mm, rotation {dr:.1e}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
