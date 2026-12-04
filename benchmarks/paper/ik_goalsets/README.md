# IK goal sets: benchmark scenes with all IK solutions per goal (2026-12-03/04)

12 paper scenes in which every pick/place goal (welding: every weld waypoint) is a `GoalSet` of all IK solutions that
put the end effector at the **same pose** as the original goal. The gripper-to-object transform is the same, so object
placements and grasps don't change; only the arm configuration does. Goal 0 of every set is the paper scene's original
goal. For each scene there are also two reference bundles that fix one goal per task (`SingleGoal`).

No MRMG patches: the bundles load with dev/main as it is (checked on 609adca).

## Contents

| path | what |
|---|---|
| `bundles/<scene>_multi_ik/` | the scene with goal sets |
| `bundles/<scene>_cpbbest_ik/` | reference: the goals minimizing the critical-path bound (see below) as single goals |
| `bundles/<scene>_best_ik/` | reference used in the first figures: per arm, the goals minimizing its straight-line joint path (DP) |
| `goalsets/<scene>_goalsets.json` | generator report per task: end-effector frame, solutions, KOMO runs converged, hits per solution, distance to the original |
| `MANIFEST.json` | per scene: backend, sizes, bounds, generator options, source bundle and its manifest hash, sha256 of every bundle file |
| `tools/` | generator, checks, bound, planner runner and plotting (analysis tools as used; paths point at `~/git/pers`) |
| `out/verify.txt`, `out/figures/` | verification output, convergence figures |

## Loading

Same format as `benchmarks/paper/inputs` (FrozenRai bundle: `manifest.json`, `problem.json`, `scene.g`; no meshes):

```python
import sys; sys.path.insert(0, "<MRMG>/scripts/paper")
from frozen_inputs import build_env, convert_env
env, manifest = build_env("handover/ik_goalsets/bundles", "rai.spiral_tower_multi_ik")   # rai
cm = convert_env(env, "comotion", manifest)                                              # CoMotion
```

`mobile_strut` and `mobile_wall_four` don't convert to CoMotion (`a0_base_coll: rounded boxes must be converted
explicitly first`), so run those on rai.

## Scenes

Critical-path bound: transitions in sequence order. Between two of its own transitions an arm needs at least its
straight-line joint distance, so each transition's earliest possible cost is a longest path through the sequence,
plus 0.01 × the arms' straight-line lengths. It is a valid lower bound for any plan with a given goal choice, and a
tight one: plans end within 1–6% of the bound of their final goals.

| scene | backend | tasks | goal sets / goals | bound: original → optimal (tasks changed) | protocol s |
|---|---|---|---|---|---|
| rai.spiral_tower | CoMotion | 31 | 30 / 106 | 75.51 → 69.95 (10) | 150 |
| rai.three_robot_truss | CoMotion | 29 | 26 / 91 | 57.16 → 55.61 (3) | 150 |
| rai.cube_four | CoMotion | 49 | 47 / 172 | 93.45 → 88.43 (7) | 150 |
| rai.mobile_strut | rai | 91 | 90 / 695 (capped at 8 per task) | 263.88 → 219.56 (72) | 150 |
| rai.spiral_tower_two | CoMotion | 15 | 12 / 53 | 41.66 → 39.04 (2) | 90 |
| rai.mobile_wall_four | rai | 17 | 16 / 25 | 29.06 → 28.94 (2) | 150 |
| rai.box_stacking | CoMotion | 17 | 16 / 66 | 10.37 → 10.37 (0) | 150 |
| rai.box_rearrangement | CoMotion | 27 | 26 / 100 | 24.14 → 24.14 (0) | 150 |
| rai.eggcartons | CoMotion | 19 | 18 / 66 | 40.18 → 40.18 (0) | 90 |
| rai.pyramid | CoMotion | 13 | 12 / 65 | 13.84 → 13.84 (0) | 90 |
| rai.bottles | CoMotion | 9 | 8 / 28 | 13.70 → 13.70 (0) | 90 |
| rai.welding | CoMotion | 25 | 24 / 92 | 5.80 → 5.80 (0) | 150 |

The goal choice matters in the tower scenes and in `mobile_strut`. In the six scenes at the bottom the original goals
(KOMO near the home pose) are already bound-optimal, so they test that goal sets cost nothing. In those six,
`_cpbbest_ik` and `_best_ik` are the paper scene itself.

## How they were made (`tools/make_goalsets.py`, then `tools/filter_goalsets.py`)

- **IK target:** the end-effector frame's world pose at the original goal. The frame is `*gripper_center`,
  `*_ur_vacuum` or `*_gripper`, taken from the robot's task frames; welding uses `--ee-suffix _ur_vacuum --any-task`.
- **Solver:** KOMO from 200 random starts inside the joint limits, seed 0. Two stages, position then full pose,
  with joint limits, damping 1e-2 (undamped solves from random starts don't converge), only that robot's joints free.
- **A solution is kept** when all of these hold:
  - FK reproduces the pose (< 1e-6 m, < 1e-6 rad) and it lies inside the limits;
  - after mapping every joint to the 2π-equivalent angle closest to the original goal, it differs from every kept
    solution by more than 0.05 rad in some joint;
  - the robot, with what it holds, is collision-free in the task's mode and the next one. Other robots are
    ignored here.
- **Mobile robots** (`--max-solutions 8`): the original plus the 7 farthest from the kept set, greedily, because
  base redundancy gives dozens of solutions.
- **CoMotion filter:** drops goals that collide only after conversion to CoMotion. It dropped one (cube_four task 14,
  goal 3); not run for the two rai-only scenes.

Caveats:
- The welding waypoints only constrain position and one tool axis in the original env. These sets keep the full
  pose, so the scene has more freedom than represented here.
- A task with a single solution is a `SingleGoal`, except in `mobile_wall_four`, where it's a one-element `GoalSet`
  (the CoMotion filter, which normalizes this, doesn't run there). The two mean the same.
- The collision checks treat each arm on its own. A goal can still be blocked by another arm in some situations;
  the planner handles that.

## Verification (`tools/verify_bundles.py`, output in `out/verify.txt`)

Run from this folder on all 36 bundles:

```
PYTHONPATH=<MRMG>/src:<MRMG>/scripts/paper python tools/verify_bundles.py bundles goalsets <MRMG>/benchmarks/paper/inputs
```

It checks that:
- the manifest hashes match and the bundle builds (and converts to CoMotion where applicable);
- goal 0 equals the paper goal;
- every goal lies inside the limits, gives the same end-effector pose as goal 0, and is collision-free on rai and
  CoMotion;
- every reference bundle holds exactly the goals its assignment names.

Result: all ok (robotic 0.2.2, comotion-collision 8270630).

## Planning results so far (analysis only, MRMG unchanged; details in `aeon_mrmg/notes/ik_goalsets.md`)

Today's BiRRT* draws a uniform member of each `GoalSet` when it samples transitions, and keeps the first plan's goals
almost always. That makes goal sets **worse** than single goals. Two changes in the runner (`tools/run_goalset.py`)
fix most of it:
- **Bound prior** (`--cpb-soft 0.005` or `--cpb-prior 0.9`): before planning, a descent on the critical-path bound
  (0.1 s, counted as planning time). Transition sampling then prefers its goals; every goal keeps a positive
  probability.
- **Bound-guided root focus** (`--root-focus 0.5 --focus-len 100 --focus-cpb`): once a plan exists, half the samples
  aim at one goal change per episode that lowers the plan's bound.

| final cost at 150 s, 6 seeds, median (range) | spiral_tower | three_robot_truss | cube_four |
|---|---|---|---|
| single goal (paper scene) | 80.1 (78.8–80.5) | 58.6 (57.9–59.3) | 97.8 (97.3–98.6) |
| goal sets, today's planner | 84.7 (81.5–88.6) | 69.6 (65.1–73.7) | 130.7 (114.6–135.8) |
| goal sets + soft prior + root focus | 73.4 (72.5–75.0) | 57.0 (56.0–57.2) | 95.6 (94.2–97.1) |
| `_best_ik` (goals fixed in advance) | 72.8 (71.9–74.2) | 57.2 (56.8–57.6) | 94.1 (93.3–95.5) |

All on AC. Cube: single, soft prior and `_best_ik` come from the low-load rerun; "today's planner" comes from the first cube batch (load 14–20). The runs on the other nine scenes were
stopped because the laptop was on battery. Only 3 `mobile_strut` seeds finished, all on battery, so they compare
only among themselves (final cost per seed):
- single goal: 297 / 302 / 312
- goal sets, today's planner: 296 / 281 / 286
- soft prior + root focus: 274 / 266 / 274
- `_cpbbest_ik`: 270 / 258 / 273

To run all nine on AC: `tools/run_new_scenes_batch.sh`, about 75 min.

## Tools

| tool | use |
|---|---|
| `make_goalsets.py SCENE OUT [--starts N --min-dist D --ee-suffix S --any-task --max-solutions K]` | build `OUT/SCENE_multi_ik` + report |
| `filter_goalsets.py BUNDLES SCENE_multi_ik` | drop goals that collide on CoMotion (in place) |
| `assignment_bound.py BUNDLES SCENE_multi_ik [RUNS] [--write-best OUT] [--write-cpb-best OUT]` | bounds; reference bundles |
| `check_goalsets.py`, `verify_bundles.py` | checks (the first only for `gripper_center` scenes) |
| `run_goalset.py INPUTS SCENE SEED SECONDS OUT.json [options]` | one BiRRT* run, paper-protocol setup, goal index per incumbent |
| `run_variants.sh SCENE OUTDIR VARIANT...` (`S=`, `BACKEND=`, `SEEDS=`) | variant batches, 6 runs on cores 1–6 |
| `summarize_variants.py DIR VARIANTS`, `plot_goalsets.py DIR VARIANTS NAME TITLE [--logx/--loglog]` | tables, convergence plots |
| `run_prm.py`, `prm_batch.sh` | composite PRM as-is (defaults) on the same bundles |
