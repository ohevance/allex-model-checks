# allex-model-checks

Small scripts that read the public ALLEX robot description ([wirobotics-rih/allex_model](https://github.com/wirobotics-rih/allex_model)) and print the numbers behind the issues I reported there. They only read the model; none of its files are copied here.

Checked against `allex_model` `main` at `5e12052` (README: v0.2.0). What each script printed at that commit is in [`expected/`](expected/).

## Use

```
git clone https://github.com/wirobotics-rih/allex_model
git clone https://github.com/ohevance/allex-model-checks
cd allex_model
python3 ../allex-model-checks/check_mesh_mirror.py .
```

Every script takes the path of the `allex_model` checkout as its only argument. For the layout of pull request [wirobotics-rih/allex_model#21](https://github.com/wirobotics-rih/allex_model/pull/21) (`v1/r1`, `v1/r2`), pass the revision folder instead, for example `v1/r2`.

| Script | What it prints | Needs |
| --- | --- | --- |
| `check_motion_ranges.py` | joint targets of the demo motions against the joint ranges of the MJCF | numpy |
| `check_placeholder_inertia.py` | what the zero-mass placeholder inertials add to the composite inertia of each joint | numpy |
| `check_mesh_mirror.py` | left/right mesh pairs: is `R_*.stl` the mirror image of `L_*.stl` | numpy |
| `check_thumb_proximal_collision.py` | collision bits: which collision geoms can meet which | numpy (scipy for the volumes) |
| `check_thumb_palm_sweep.py` | whether the thumb proximal link reaches the palm over the range of the two thumb base joints | numpy, scipy |
| `check_inertial_mirror.py` | left/right inertials: mirrored, shared, or neither | numpy |
| `check_fingertip_mass.py` | the mass MuJoCo infers for the bodies without `<inertial>` | numpy |
| `check_optical_frames.py` | the URDF `*_optical_frame` links against REP 103 and the MJCF cameras | numpy |
| `check_coupling.py` | which joint is the dependent one in each coupling, per format | standard library |
| `check_gravcomp.py` | gravity compensation attributes, and what holding gravity costs without them | numpy |
| `check_collision_meshes.py` | size of the collision meshes, and collision meshes that are copies of visual meshes | numpy (scipy for the hulls) |
| `check_motion_pickle.py` | whether the shipped motion files need pickle to load | numpy |
| `check_usd.py` | what `usd/ALLEX.usd` stores for masses, collision filters, joint couplings and layer documentation | numpy |
| `usd_inventory.py` | an inventory of `usd/ALLEX.usd`: prim types, applied schemas, physics attributes, and the rigid bodies without a mass | numpy |
| `usd_couplings.py` | every joint coupling in `usd/ALLEX.usd`, joint by joint, in the Newton, MuJoCo and PhysX schemas | numpy |
| `usd_joint_values.py` | joint limits, armature, friction and drive gains of `usd/ALLEX.usd` against the MJCF, and the polynomial of each MJCF joint equality against the limits of its follower joint | numpy |
| `check_inertial_frames.py` | whether the centre of mass of each link lies inside the convex hull of its visual meshes, and whether the axis of least inertia follows the long axis of the meshes | numpy, scipy |
| `compare_revision_inertials.py` | the inertials of two revisions of the model, joint by joint: mass, centre of mass, inertia matrix and principal moments | numpy |
| `compare_arm_statics.py` | gravity torque and inertia about each left arm joint for two sets of inertials, in three poses | numpy |
| `usd_arm_inertials.py` | mass, centre of mass and inertia matrix of the arm links in `usd/ALLEX.usd` against the MJCF | numpy |
| `mjcf_inertials.py` | reader for the bodies and inertials of the MJCF, used by the four scripts above and by `mujoco_arm_statics.py` | numpy |
| `usdc_reader.py` | minimal reader for USD crate files, used by the scripts that read `usd/ALLEX.usd` | numpy |
| `mujoco_confirm.py` | what MuJoCo itself reports for three of the points above | mujoco 3.2 or newer |
| `mujoco_gravcomp_readme.py` | the gravity compensation snippet of the `allex_model` README, run as written: the pose error with and without it | mujoco 3.2 or newer |
| `mujoco_follower_limits.py` | what MuJoCo does when the follower joints of the finger couplings get the limits that `usd/ALLEX.usd` stores, and how far the shipped motions drive those couplings | mujoco 3.2 or newer, numpy |
| `mujoco_arm_statics.py` | the table of `compare_arm_statics.py`, computed by MuJoCo itself | mujoco (run with 4.0.1), numpy |

## Notes

- `check_thumb_palm_sweep.py` takes about two minutes, the others a few seconds.
- `expected/` is what each script printed on my machine at the commit above.
- `expected/pr21_v1_r1_check_inertial_frames.txt` and `expected/pr21_v1_r1_arm_statics.txt` are the outputs of `check_inertial_frames.py v1/r1` and `compare_arm_statics.py v1/r1 --arm-inertials-from <checkout of tag v0.1.3>` at commit `8685abd` of pull request #21.
- License: BSD 3-Clause, the same as the description files of `allex_model`.
