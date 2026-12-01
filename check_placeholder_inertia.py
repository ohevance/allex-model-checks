"""How much do the zero-mass placeholder inertials add to each joint's composite inertia? (MJCF, zero pose, numpy only)"""
import sys
import numpy as np
import xml.etree.ElementTree as ET
root = sys.argv[1]
mj = ET.parse(f"{root}/mjcf/ALLEX.xml").getroot()
def vec(s, default): return np.array([float(x) for x in s.split()], float) if s is not None else np.array(default, float)
def qR(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
bodies = {}
def walk(b, parent, Tp):
    R = Tp[0] @ qR(vec(b.get("quat"), [1, 0, 0, 0])); p = Tp[1] + Tp[0] @ vec(b.get("pos"), [0, 0, 0])
    i = b.find("inertial")
    mass = float(i.get("mass")) if i is not None else 0.0
    com = p + R @ vec(i.get("pos"), [0, 0, 0]) if i is not None else p
    Ri = R @ qR(vec(i.get("quat"), [1, 0, 0, 0])) if i is not None else R
    I = Ri @ np.diag(vec(i.get("diaginertia"), [0, 0, 0])) @ Ri.T if i is not None else np.zeros((3, 3))
    joints = [(j.get("name"), R @ vec(j.get("axis"), [0, 0, 1]), p) for j in b.findall("joint")]
    bodies[b.get("name")] = dict(parent=parent, mass=mass, com=com, I=I, joints=joints, placeholder=(i is not None and mass == 0.0 and np.abs(I).max() > 0), children=[])
    if parent: bodies[parent]["children"].append(b.get("name"))
    for c in b.findall("body"): walk(c, b.get("name"), (R, p))
for b in mj.find("worldbody").findall("body"): walk(b, None, (np.eye(3), np.zeros(3)))
def subtree(n):
    out = [n]
    for c in bodies[n]["children"]: out += subtree(c)
    return out
ph = [n for n, b in bodies.items() if b["placeholder"]]
print("zero-mass bodies with non-zero inertia:", ph)
for n in ph:
    b = bodies[n]; print(f"  {n}: parent={b['parent']}, children={b['children'][:8]}, own joints={[j[0] for j in b['joints']]}")
rows = []
for n, b in bodies.items():
    for jn, axis, origin in b["joints"]:
        sub = subtree(n)
        tot = 0.0; fake = 0.0
        for s in sub:
            sb = bodies[s]; r = sb["com"] - origin
            Ia = axis @ sb["I"] @ axis + sb["mass"] * (r @ r - (axis @ r) ** 2)
            tot += Ia
            if sb["placeholder"]: fake += axis @ sb["I"] @ axis
        if fake > 0: rows.append((jn, tot, fake, fake / (tot - fake) if tot > fake else float("inf")))
print("joint                          composite inertia about joint axis [kg m^2]   of which placeholder   placeholder / physical")
for jn, tot, fake, ratio in sorted(rows, key=lambda r: -r[3]):
    print(f"  {jn:28s} {tot:12.6f} {fake:22.6f} {ratio*100:18.1f} %")
arm = {j.get("name"): j.get("armature") for j in mj.find("worldbody").iter("joint")}
print("armature of the most affected joints:", {r[0]: arm.get(r[0]) for r in sorted(rows, key=lambda r: -r[3])[:8]})
