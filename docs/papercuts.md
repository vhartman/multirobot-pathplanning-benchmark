# Known Papercuts & Rough Edges

Running log of friction points, workarounds, and rough edges encountered across `mr_bench` (environment setup, backends, determinism, and packaging). Items stay here until properly fixed.

---

## Open

### 1. Ubuntu 24.04 (`noble`) + `robotic==0.2.2` missing runtime shared libraries
- **Symptom**: On a fresh Ubuntu 24.04 VM, `import robotic` fails with:
  - `ImportError: liblapack.so.3: cannot open shared object file`
  - `ImportError: libglut.so.3: cannot open shared object file`
- **Cause**: Minimal Ubuntu cloud images omit `liblapack3`/`libblas3`, and Ubuntu 24.04 bumped freeglut's SONAME from `libglut.so.3` to `libglut.so.3.12` (`libglut3.12`), while the `robotic==0.2.2` wheel links against `libglut.so.3`.
- **Current handling**: Automated in [`scripts/setup_ubuntu_vm.sh`](../scripts/setup_ubuntu_vm.sh) (`apt-get install liblapack3 libblas3 libglut3.12` + `libglut.so.3 -> libglut.so.3.12` symlink + `ldconfig`).
- **Proper fix**: Either keep `setup_ubuntu_vm.sh` / document in `readme.md`, or upgrade past `robotic==0.2.2` once the multi-DoF joint-limit & `Frame.info()` regressions in `0.2.7`/`0.2.9` are resolved.

### 2. `BiRRTstar` determinism depends on `PYTHONHASHSEED` and clean `env` state
- **Symptom**: Spawning multiple worker processes with the exact same `random.seed(s)` and `np.random.seed(s)` produced different initial solution costs (`71.91` vs `82.29`) until two things were added in [`scripts/benchmark_parallel_workers.py`](../scripts/benchmark_parallel_workers.py):
  1. Setting `PYTHONHASHSEED=0` before spawning workers (something in `BiRRTstar` / mode/node bookkeeping iterates an order-sensitive `set` or hash-dependent structure).
  2. Running warmup on a separate `env` instance rather than reusing the same `env` across `planner.plan()` calls (mutable state on `env`, e.g. `C` / `prev_mode` / caches, leaked from warmup into the timed run).
- **Proper fix**:
  - Audit `set` iterations in `rrtstar_base.py` / `planner_birrtstar.py` / `mode_validation.py` so seeded runs are deterministic regardless of `PYTHONHASHSEED`.
  - Ensure `env` resets cleanly (or `planner.plan()` resets `env.set_to_mode(env.start_mode)` & `C` state) at the start of every `plan()` call.

### 3. `--backend comotion` fails on `ssBox` (rounded-box) RAI scenes like `rai.box_stacking`
- **Symptom**: Running `get_env_by_name("rai.box_stacking", backend="comotion")` or `benchmark_parallel_workers.py --env rai.box_stacking --backend comotion` raises:
  `NotImplementedError: obj00: rounded boxes must be converted explicitly first` (in `problems/comotion/from_rai.py:101`).
- **Cause**: Deliberate guard in `from_rai.py` so `ry.ST.ssBox` isn't silently approximated as a sharp `box` (which changes collision margins). Many default RAI scenes still construct `ry.ST.ssBox` unless `sharp_boxes=True` is passed.
- **Proper fix**: Decide whether to expose an explicit opt-in flag (e.g. `convert_rounded_boxes=True` / `--sharp-boxes`) in `convert_env_backend` and CLI scripts, or add `sharp_boxes=True` variants where needed.

### 4. `rai.box_reorientation` / `rai.dep_box_reorientation` can fail IK on valid seeds (e.g. `instance_seed=0`)
- **Symptom**: `get_env_by_name("rai.box_reorientation", instance_seed=0)` raises `RuntimeError: No feasible pick/place keyframes for obj2` (`obj8` on `dep_box_reorientation`), while `instance_seed=1` succeeds.
- **Cause**: `make_box_pile_env` places random boxes first and then runs KOMO IK without resampling an unreachable/blocked box placement.
- **Proper fix**: Either retry box placement in `make_box_pile_env` when IK fails, or rely on pre-frozen snapshots for benchmarks.

### 5. Duplicate class names in `problems/rai/envs/manipulation.py`
- **Symptom**: `rai_ur10_arm_flex_assembly_env` and `rai_mobile_manip_wall` are each defined twice in `manipulation.py` (the second definition shadows the first at module scope; `@register` still binds both classes).
- **Proper fix**: Give each distinct class a unique name (e.g. `rai_ur10_arm_flex_assembly_dep_env`, `rai_mobile_manip_wall_small`) while keeping all registered names unchanged.

---

## Fixed

### `pyproject.toml` non-editable wheel build vs broken Drake URDF symlinks
- **Symptom**: Two files under `src/multi_robot_multi_goal_planning/assets/models/rai/kuka_drake/` (`iiwa14_primitive_collision.urdf`, `wsg_50_mesh_collision.urdf`) are dangling/absolute symlinks, breaking non-editable `pip install .` / wheel builds.
- **Fix**: Excluded both symlinks under `[tool.hatch.build] exclude` in `pyproject.toml`.

### `overlapping.py` `_solve_pose` leaked temporary `keyframe_target_*` frames onto `C` (and deleting them triggered FCL crash)
- **Symptom**: `UR5Cabinet` and `UR5CabinetStocking` had an extra `keyframe_target_0` frame after full build (causing `SceneDriftError` on `skip_ik=True` reload), and deleting it in-place on `C` triggered RAI's `fclInterface.cpp:step:134 CHECK_GE failed` crash because `FclInterface` caches frame count.
- **Fix** (`6bb05fa`): `_solve_pose` now solves on a scratch `ry.Config()` copy and copies only the solved joint state back to `C`.
