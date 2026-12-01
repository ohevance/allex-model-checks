"""Gravity compensation attributes of the ALLEX MJCF, and what holding gravity costs without them.

    python3 check_gravcomp.py <path to allex_model>

Needs numpy only. joint/actuatorgravcomp moves the gravity compensation force of a joint
from the passive forces to the actuator forces; the force itself comes from body/gravcomp,
which defaults to 0 (XML reference). The second part sweeps one joint at a time over its
range, the other joints at zero, and prints the largest gravity torque on that joint and
the position error a kp-only actuator needs to hold it.
"""
import pathlib
import sys
import xml.etree.ElementTree as ET

import numpy as np


def vec(text, default):
    return np.array([float(x) for x in (text or default).split()])


def rot(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def gravity_torque(mjcf, joint_name, angle):
    """Torque of gravity about one joint from every body below it, with that joint at `angle` and the others at zero."""
    total = 0.0

    def walk(body, r_parent, p_parent, origin, axis):
        nonlocal total
        r = r_parent @ rot(vec(body.get("quat"), "1 0 0 0"))
        p = p_parent + r_parent @ vec(body.get("pos"), "0 0 0")
        joint = body.find("joint")
        if joint is not None and joint.get("name") == joint_name:
            a = vec(joint.get("axis"), "0 0 1")
            r = r @ rot(np.r_[np.cos(angle / 2), np.sin(angle / 2) * a])
            origin, axis = p, r @ a
        inertial = body.find("inertial")
        if origin is not None and inertial is not None:
            com = p + r @ vec(inertial.get("pos"), "0 0 0")
            total += float(inertial.get("mass")) * np.dot(np.cross(com - origin, [0.0, 0.0, -9.81]), axis)
        for child in body.findall("body"):
            walk(child, r, p, origin, axis)

    for body in mjcf.find("worldbody").findall("body"):
        walk(body, np.eye(3), np.zeros(3), None, None)
    return total


def main(root):
    mjcf = ET.parse(pathlib.Path(root) / "mjcf" / "ALLEX.xml").getroot()
    joints = {j.get("name"): j for j in mjcf.iter("joint") if j.get("axis")}
    flagged = [n for n, j in joints.items() if j.get("actuatorgravcomp") == "true"]
    bodies = list(mjcf.iter("body"))
    with_gravcomp = [b.get("name") for b in bodies if b.get("gravcomp") is not None]
    in_defaults = [d.get("class") for d in mjcf.find("default").iter("default") if any(k == "gravcomp" for e in d for k in e.attrib)]
    print(f"joints with actuatorgravcomp=\"true\": {len(flagged)}")
    for i in range(0, len(flagged), 4):
        print("  " + ", ".join(flagged[i:i + 4]))
    print(f"bodies: {len(bodies)}; with a gravcomp attribute: {len(with_gravcomp)}; default classes that set gravcomp: {len(in_defaults)}")

    kp = {a.get("joint"): float(a.get("kp")) for a in mjcf.find("actuator")}
    print("\nlargest gravity torque over the joint's own range, and the error a kp-only actuator needs to hold it:")
    for name in flagged[:7]:
        lo, hi = vec(joints[name].get("range"), None)
        torque, angle = max((abs(gravity_torque(mjcf, name, a)), a) for a in np.linspace(lo, hi, 181))
        print(f"  {name:24s} {torque:6.2f} N m at {angle:6.3f} rad   kp {kp[name]:6.0f}   error {np.degrees(torque / kp[name]):.2f} deg")

    src = (pathlib.Path(root) / "examples" / "mujoco" / "replay.py").read_text().splitlines()
    print("\nexamples/mujoco/replay.py, lines that do the compensation by hand:")
    for no, line in enumerate(src, 1):
        if "qfrc_applied" in line or "jnt_actfrcrange[jid] =" in line or "return sd.qfrc_bias" in line:
            print(f"  {no}: {line.strip()}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
