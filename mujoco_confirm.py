"""What MuJoCo itself makes of three points of the ALLEX MJCF.

    python3 mujoco_confirm.py <path to allex_model>

Needs `pip install mujoco` (3.2 or newer, for MjSpec).
1. The collision bits of piece 1 of the thumb proximal link on both hands, and the contacts
   of a 5 mm sphere with default bits placed at the centre of that piece.
2. The mass MuJoCo gives a fingertip body, and the total mass of the model.
3. The number of bodies with gravity compensation.
"""
import sys

import mujoco

path = sys.argv[1].rstrip("/") + "/mjcf/ALLEX.xml"
model = mujoco.MjModel.from_xml_path(path)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
print("mujoco", mujoco.__version__)


def geom_of_mesh(m, mesh):
    mesh_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, mesh)
    return next(g for g in range(m.ngeom) if m.geom_dataid[g] == mesh_id)


for side in "LR":
    mesh = f"{side}_Thumb_Proximal_Collision1"
    geom = geom_of_mesh(model, mesh)
    centre = [float(x) for x in data.geom_xpos[geom]]
    spec = mujoco.MjSpec.from_file(path)
    probe_body = spec.worldbody.add_body(name="probe", pos=centre)
    probe_body.add_geom(name="probe", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0])
    m2 = spec.compile()
    d2 = mujoco.MjData(m2)
    mujoco.mj_forward(m2, d2)
    probe = mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_GEOM, "probe")
    link = int(m2.geom_bodyid[geom_of_mesh(m2, mesh)])
    total = on_link = 0
    for i in range(d2.ncon):
        g1, g2 = int(d2.contact[i].geom[0]), int(d2.contact[i].geom[1])
        if probe in (g1, g2):
            total += 1
            on_link += int(m2.geom_bodyid[g2 if g1 == probe else g1]) == link
    print(f"{mesh}: contype {int(model.geom_contype[geom])}, conaffinity {int(model.geom_conaffinity[geom])}; "
          f"sphere at its centre: {total} contacts, {on_link} of them with the thumb proximal link")

tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "L_Index_Fingertip")
print(f"L_Index_Fingertip mass: {1000 * float(model.body_mass[tip]):.4f} g; total mass: {float(model.body_mass.sum()):.6f} kg")
print(f"bodies with gravity compensation (ngravcomp): {int(model.ngravcomp)}")
