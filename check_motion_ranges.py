#!/usr/bin/env python3
"""Compare the joint targets of the ALLEX demo motions with the joint ranges of the MJCF.

Usage, from the root of a clone of wirobotics-rih/allex_model:

    python3 check_motion_ranges.py .

Needs numpy only. The motion files are loaded with allow_pickle=False.
"""

import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
mjcf = ET.parse(root / "mjcf" / "ALLEX.xml").getroot()

joint_range = {}
for joint in mjcf.iter("joint"):
    if joint.get("name") and joint.get("range"):
        low, high = (float(x) for x in joint.get("range").split())
        joint_range[joint.get("name")] = (low, high)

ctrl_range = {}
for actuator in mjcf.find("actuator"):
    if actuator.get("joint") and actuator.get("ctrlrange"):
        low, high = (float(x) for x in actuator.get("ctrlrange").split())
        ctrl_range[actuator.get("joint")] = (low, high)

print(f"MJCF: {len(joint_range)} joints with a range, {len(ctrl_range)} actuators with a ctrlrange")
differ = [n for n, r in ctrl_range.items() if n in joint_range and max(abs(r[0] - joint_range[n][0]), abs(r[1] - joint_range[n][1])) > 1e-5]
print(f"actuators whose ctrlrange differs from the joint range by more than 1e-5 rad: {len(differ)}")

TOL = 1e-6  # rad
for name in ("demo1", "hello"):
    data = np.load(root / "examples" / "motions" / f"{name}.npz", allow_pickle=False)
    names = [str(n) for n in data["joint_names"]]
    q, dt = data["q"], float(data["dt"])
    frames = q.shape[0]
    print(f"\n== {name}.npz: {frames} frames, dt {dt} s, {frames * dt:.2f} s, {len(names)} joints")
    unknown = [n for n in names if n not in joint_range]
    print(f"joints of the motion without a range in the MJCF: {unknown}")

    any_out = np.zeros(frames, dtype=bool)
    rows = []
    for column, joint in enumerate(names):
        if joint not in joint_range:
            continue
        low, high = joint_range[joint]
        target = q[:, column].astype(np.float64)
        excess = np.maximum(low - target, target - high)
        out = excess > TOL
        if out.any():
            any_out |= out
            times = np.nonzero(out)[0] * dt
            rows.append((joint, low, high, target.min(), target.max(), int(out.sum()), float(excess.max()), times[0], times[-1]))
    print(f"frames with at least one target outside its joint range: {int(any_out.sum())} of {frames} ({100 * any_out.mean():.1f} %)")
    print(f"{'joint':22s} {'range [rad]':>20s} {'target min':>11s} {'target max':>11s} {'frames out':>16s} {'max excess':>20s} {'first..last [s]':>16s}")
    for joint, low, high, tmin, tmax, count, worst, first, last in rows:
        print(
            f"{joint:22s} [{low:8.4f}, {high:7.4f}] {tmin:11.4f} {tmax:11.4f} "
            f"{count:6d} ({100 * count / frames:4.1f} %) {worst:8.4f} rad ({math.degrees(worst):5.1f} deg) {first:6.2f}..{last:5.2f}"
        )
