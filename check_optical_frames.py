"""Camera frames of the ALLEX model: URDF *_optical_frame links against REP 103 and against the MJCF cameras.

    python3 check_optical_frames.py <path to allex_model>

Needs numpy only. REP 103 (Suffix Frames): a frame with the "_optical" suffix has z forward,
x right, y down. A MuJoCo camera looks along -Z of its frame, with +X right and +Y up.
All axes below are expressed in the frame of the camera's parent link (x forward, y left,
z up; the three camera links are mounted on Neck_Yaw_Link without rotation).
"""
import pathlib
import sys
import xml.etree.ElementTree as ET

import numpy as np


def from_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def from_quat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def word(v):
    names = {(1, 0, 0): "forward", (-1, 0, 0): "backward", (0, 1, 0): "left", (0, -1, 0): "right", (0, 0, 1): "up", (0, 0, -1): "down"}
    return names.get(tuple(int(round(float(c))) for c in v), str(np.round(v, 3)))


def main(root):
    root = pathlib.Path(root)
    urdf = ET.parse(root / "urdf" / "ALLEX.urdf").getroot()
    mjcf = ET.parse(root / "mjcf" / "ALLEX.xml").getroot()
    cameras = {c.get("name"): (b.get("name"), c) for b in mjcf.iter("body") for c in b.findall("camera")}

    print("camera links in the URDF (parent, rpy):")
    for j in urdf.findall("joint"):
        child = j.find("child").get("link")
        if child in {b for b, _ in cameras.values()}:
            print(f"  {child:18s} on {j.find('parent').get('link')}, rpy {j.find('origin').get('rpy')}")

    print("\nframe                            format  +X       +Y       +Z       looks    image right  image down")
    for j in urdf.findall("joint"):
        child = j.find("child").get("link")
        if not child.endswith("optical_frame"):
            continue
        o = j.find("origin")
        r = from_rpy(*[float(v) for v in o.get("rpy").split()])
        # a consumer of an optical frame takes +Z as the view direction, +X as image right, +Y as image down
        print(f"{child:32s} URDF    {word(r[:, 0]):8s} {word(r[:, 1]):8s} {word(r[:, 2]):8s} {word(r[:, 2]):8s} {word(r[:, 0]):12s} {word(r[:, 1])}")
        body, cam = cameras[child]
        q = from_quat(np.array([float(v) for v in cam.get("quat").split()]))
        print(f"{'':32s} MJCF    {word(q[:, 0]):8s} {word(q[:, 1]):8s} {word(q[:, 2]):8s} {word(-q[:, 2]):8s} {word(q[:, 0]):12s} {word(-q[:, 1])}")
        same_place = np.allclose([float(v) for v in o.get("xyz").split()], [float(v) for v in cam.get("pos").split()])
        # REP 103 optical frame of the MJCF camera: same view direction, x right, y down
        rep = np.c_[q[:, 0], -q[:, 1], -q[:, 2]]
        d = rep.T @ r
        angle = np.degrees(np.arccos(np.clip((np.trace(d) - 1) / 2, -1, 1)))
        axis = np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]]) / (2 * np.sin(np.radians(angle)))
        about = f"its {'+' if axis[2] > 0 else '-'}Z axis" if abs(abs(axis[2]) - 1) < 1e-6 else str(np.round(axis, 3))
        print(f"{'':32s} same position in both files: {same_place}; "
              f"URDF frame = REP 103 frame of the MJCF camera turned {angle:.1f} deg about {about}")

    r = from_rpy(-np.pi / 2, 0, -np.pi / 2)
    print(f"\nREP 103 optical frame on such a link, rpy = (-pi/2, 0, -pi/2): +X {word(r[:, 0])}, +Y {word(r[:, 1])}, +Z {word(r[:, 2])}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
