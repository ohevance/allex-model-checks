"""Joint couplings of the ALLEX model: which joint is the dependent one in each format?

    python3 check_coupling.py <path to allex_model>

Standard library only. MJCF: in <equality><joint joint1=.. joint2=..>, joint1 is the
dependent joint (XML reference, equality/joint). URDF: the joint that carries <mimic>
is the dependent one.
"""
import pathlib
import sys
import xml.etree.ElementTree as ET


def main(root):
    root = pathlib.Path(root)
    mjcf = ET.parse(root / "mjcf" / "ALLEX.xml").getroot()
    urdf = ET.parse(root / "urdf" / "ALLEX.urdf").getroot()
    actuated = {a.get("joint") for a in mjcf.find("actuator")}
    mimic = {j.get("name"): j.find("mimic") for j in urdf.findall("joint") if j.find("mimic") is not None}
    print(f"MJCF: {len(mjcf.find('equality'))} joint equalities, {len(actuated)} actuated joints; URDF: {len(mimic)} mimic joints")
    print(f"\n{'MJCF dependent (joint1)':28s} {'depends on (joint2)':26s} polycoef a0 a1   | URDF: who mimics whom")
    odd = 0
    for e in mjcf.find("equality"):
        j1, j2, coef = e.get("joint1"), e.get("joint2"), e.get("polycoef").split()
        flag = ""
        if j1 in actuated:
            odd += 1
            flag = "   <-- joint1 is the actuated joint"
        u = next((f"{n} mimics {m.get('joint')} x {m.get('multiplier')}" for n, m in mimic.items() if {n, m.get("joint")} == {j1, j2}), "none")
        print(f"{j1:28s} {j2:26s} {coef[0]:>9s} {coef[1]:>7s} | {u}{flag}")
    print(f"\nequalities whose dependent joint (joint1) is an actuated joint: {odd} of {len(mjcf.find('equality'))}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
