"""Multi-seed cuArms / RoboBallet comparison benchmark runner for mr_bench.

Runs the NVlabs/cuarms README scene suite (Tabletop pack/unpack/stack/hold/
pick_and_place + RoboBallet 4-arm and 8-arm welding) on CoMotion (native
MuJoCo -> CoMotion export) or MuJoCo, with optional vertical approach/retreat
waypoints (``--approach-lifts 0.0,0.12``), multi-process worker parallelism,
exact per-improvement convergence traces, and automatic resume.

Example (on a multi-core server):
    git clone --depth 1 https://github.com/NVlabs/cuarms ~/cuarms
    python scripts/run_cuarms_benchmark.py \\
        --preset step4 \\
        --cuarms-data ~/cuarms/applications \\
        --approach-lifts 0.0,0.12 \\
        --seeds 10 \\
        --workers 16 \\
        --budget-mode readme \\
        --save-paths \\
        --out-dir out/cuarms-step4-$(date +%Y%m%d)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
DEFAULT_PROTOCOL = REPO_ROOT / "benchmarks/paper/protocols/paper_fixed_sequence.json"

# Franka Panda joint velocity limits (rad/s) matching cuArms / cuRobo franka.yml
PANDA_V_MAX = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61], dtype=float)

# Step-4 multi-IK + 4-yaw GoalSet + velocity-scaled time-cost planner overrides
STEP4_PLANNER_OVERRIDES = {
    "anchor_transition_seeds": "always",
    "goal_set_prior": "cpb_soft",
    "goal_set_prior_temp": 0.005,
    "goal_set_prior_min_uniform": 0.05,
    "goal_set_prior_arm_weight": 0.25,
    "goal_set_entry_conditioned": True,
    "goal_set_lb_pruning": True,
    "goal_set_focus_prob": 0.15,
    "goal_set_orphan_bridge": True,
    "goal_set_bridge_polish": 30,
}

# Reference figures from NVlabs/cuarms README (RTX PRO 6000 GPU)
CUARMS_README_REF = {
    "pack": ("0.4 to 2.1 s", "3.4 to 14.3 s", "37 to 71 s"),
    "unpack": ("0.6 to 1.6 s", "3.3 to 13.3 s", "23 to 49 s"),
    "stack": ("0.4 to 1.0 s", "4.8 to 7.3 s", "4 to 11 s"),
    "hold": ("0.3 to 1.0 s", "2.1 to 2.6 s", "1 to 2 s"),
    "pick_and_place": ("-", "-", "-"),
    "rb_4r_10t": ("0.2 s", "5.8 s", "39 s"),
    "rb_4r_40t": ("0.6 s", "17.2 s", "114 s"),
    "rb_8r_40t": ("1.0 s", "15.4 s", "116 s"),
}

TABLETOP_GROUPS = {"pack", "unpack", "stack", "hold", "pick_and_place"}


def parse_seeds(spec: str) -> list[int]:
    if "," in spec:
        return [int(x.strip()) for x in spec.split(",") if x.strip()]
    return list(range(int(spec)))


def parse_floats(spec: str) -> list[float]:
    return [float(x.strip()) for x in spec.split(",") if x.strip()]


def load_planner_config(protocol_path: Path) -> dict:
    return json.loads(protocol_path.read_text())["planner_config"]


def compute_makespan_from_qs(
    qs: list[np.ndarray],
    terminal_flags: list[bool],
    n_robots: int,
) -> tuple[float, float]:
    """Return (task_makespan_s, full_makespan_s) using Panda joint velocity limits."""
    vel = np.tile(PANDA_V_MAX, n_robots)
    t_task = 0.0
    t_full = 0.0
    in_terminal = False
    for i in range(len(qs) - 1):
        if terminal_flags[i]:
            in_terminal = True
        dt = float(np.max(np.abs(qs[i + 1] - qs[i]) / vel))
        t_full += dt
        if not in_terminal:
            t_task += dt
    return t_task, t_full


def compute_path_makespan(path, env) -> tuple[float, float]:
    from multi_robot_multi_goal_planning.problems.dwell import _ParallelDwellBase

    if isinstance(env, _ParallelDwellBase):
        vel = np.tile(PANDA_V_MAX, len(env.robots))
        t_task = 0.0
        t_full = 0.0
        in_terminal = False
        for a, b in zip(path, path[1:]):
            if env.is_terminal_mode(a.mode):
                in_terminal = True
            qa = a.q.state()
            qb = b.q.state()
            dt_motion = float(np.max(np.abs(qb[env._phys_idx] - qa[env._phys_idx]) / vel))
            dt_clock = float(np.max(np.abs(qb[env._clock_idx] - qa[env._clock_idx])))
            dt = max(dt_motion, dt_clock)
            t_full += dt
            if not in_terminal:
                t_task += dt
        return t_task, t_full
    qs = [s.q.state() for s in path]
    flags = [env.is_terminal_mode(s.mode) for s in path]
    return compute_makespan_from_qs(qs, flags, len(env.robots))


def build_scene_specs(
    cuarms_data: str | None,
    budget_mode: str,
    budget_scale: float,
    groups_filter: set[str] | None,
) -> list[dict]:
    """Return the canonical list of cuArms README benchmark scenes."""
    readme = budget_mode == "readme"

    def b(fast_s: float, readme_s: float) -> float:
        return max(1.0, round((readme_s if readme else fast_s) * budget_scale, 2))

    specs: list[dict] = []
    # 1. Pack & Unpack (2, 3, 4, 6, 8 cubes) — cuarms tabletop_data has 15 seeds (s0..s14)
    for kind, r_budgets in (
        ("pack", [(2, 15, 37), (3, 15, 45), (4, 15, 52), (6, 20, 62), (8, 30, 71)]),
        ("unpack", [(2, 15, 23), (3, 15, 30), (4, 15, 36), (6, 20, 43), (8, 30, 49)]),
    ):
        for n, bf, br in r_budgets:
            specs.append(
                dict(
                    group=kind,
                    sublabel=f"{kind}_{n}",
                    env_name=f"cuarms.{kind}",
                    env_kwargs=dict(variant="cuarms", objects=n, geometry="panda_spheres"),
                    tabletop=True,
                    seed_arg="seed",
                    max_data_seed=14,
                    budget_s=b(bf, br),
                )
            )

    # 2. Stack (2, 3, 4 cubes)
    for n, bf, br in [(2, 10, 5), (3, 10, 8), (4, 12, 11)]:
        specs.append(
            dict(
                group="stack",
                sublabel=f"stack_{n}",
                env_name="cuarms.stack",
                env_kwargs=dict(objects=n, geometry="panda_spheres"),
                tabletop=True,
                seed_arg="seed",
                max_data_seed=14,
                budget_s=b(bf, br),
            )
        )

    # 3. Hold (2, 3, 4 arms)
    for r, bf, br in [(2, 5, 5), (3, 5, 5), (4, 5, 5)]:
        specs.append(
            dict(
                group="hold",
                sublabel=f"hold_{r}",
                env_name="cuarms.hold",
                env_kwargs=dict(robots=r, geometry="panda_spheres"),
                tabletop=True,
                seed_arg="seed",
                max_data_seed=14,
                budget_s=b(bf, br),
            )
        )

    # 4. Pick and place (2 arms, fixed geometry)
    specs.append(
        dict(
            group="pick_and_place",
            sublabel="pick_and_place",
            env_name="cuarms.pick_and_place",
            env_kwargs=dict(geometry="panda_spheres"),
            tabletop=True,
            seed_arg=None,
            max_data_seed=0,
            budget_s=b(10, 15),
        )
    )

    # 5. RoboBallet welding (4r 10t, 4r 40t, 8r 40t) — cuarms roboballet_data has 10 episodes (0..9)
    specs.append(
        dict(
            group="rb_4r_10t",
            sublabel="rb_4r_10t",
            env_name="roboballet.welding_4",
            env_kwargs=dict(variant="cuarms", targets=10),
            tabletop=False,
            seed_arg="episode",
            max_data_seed=9,
            budget_s=b(30, 40),
        )
    )
    specs.append(
        dict(
            group="rb_4r_40t",
            sublabel="rb_4r_40t",
            env_name="roboballet.welding_4",
            env_kwargs=dict(variant="cuarms", targets=40),
            tabletop=False,
            seed_arg="episode",
            max_data_seed=9,
            budget_s=b(60, 115),
        )
    )
    specs.append(
        dict(
            group="rb_8r_40t",
            sublabel="rb_8r_40t",
            env_name="roboballet.welding",
            env_kwargs=dict(variant="cuarms", targets=40),
            tabletop=False,
            seed_arg="episode",
            max_data_seed=9,
            budget_s=b(100, 120),
        )
    )

    if groups_filter is not None:
        specs = [s for s in specs if s["group"] in groups_filter or s["sublabel"] in groups_filter]

    for s in specs:
        if cuarms_data and s["group"] != "pick_and_place":
            s["env_kwargs"]["cuarms_data"] = cuarms_data
    return specs


def expand_jobs(
    specs: list[dict],
    seeds: list[int],
    approach_lifts: list[float],
    backend: str,
    planner_cfg: dict,
    save_paths: bool,
    paths_dir: Path,
    *,
    ik_options: int | None = None,
    welding_ik_options: int | None = None,
    grasp_yaws: int | None = None,
    use_time_cost: bool = False,
    use_dwell: bool = False,
    gripper_dwell_s: float = 0.2,
    weld_dwell_s: float = 0.5,
    skeletons: int = 1,
    tabletop_skeletons: int | None = None,
) -> list[dict]:
    jobs: list[dict] = []
    for lift in approach_lifts:
        for spec in specs:
            # approach_lift only applies to tabletop manipulation scenes;
            # run welding once (at the first lift value, stored with lift=0.0).
            if not spec["tabletop"] and lift != approach_lifts[0]:
                continue
            eff_lift = lift if spec["tabletop"] else 0.0
            eff_ik = ik_options if spec["tabletop"] else (welding_ik_options if welding_ik_options is not None else ik_options)
            eff_skels = (
                tabletop_skeletons
                if (spec["tabletop"] and tabletop_skeletons is not None)
                else skeletons
            )
            if spec["group"] in ("hold", "pick_and_place"):
                eff_skels = 1
            for seed in seeds:
                kw = dict(spec["env_kwargs"])
                if spec["seed_arg"] is not None:
                    # cuarms_data ships seeds 0..9; wrap instance seed if user asks >10 planner seeds
                    inst_seed = seed % (spec["max_data_seed"] + 1) if "cuarms_data" in kw else seed
                    kw[spec["seed_arg"]] = inst_seed
                if spec["tabletop"] and eff_lift > 0.0:
                    kw["approach_lift"] = eff_lift
                if eff_ik is not None:
                    kw["ik_options"] = int(eff_ik)
                if spec["tabletop"] and grasp_yaws is not None:
                    kw["grasp_yaws"] = int(grasp_yaws)
                lift_tag = "" if eff_lift == 0.0 else f"_lift{int(round(eff_lift * 100)):02d}"
                save_slug = f"{spec['sublabel']}{lift_tag}" if (save_paths and seed == seeds[0]) else None
                jobs.append(
                    dict(
                        group=spec["group"],
                        sublabel=spec["sublabel"],
                        env_name=spec["env_name"],
                        env_kwargs=kw,
                        tabletop=bool(spec["tabletop"]),
                        approach_lift=round(eff_lift, 4),
                        planner_seed=int(seed),
                        budget_s=float(spec["budget_s"]),
                        backend=backend,
                        planner_cfg=planner_cfg,
                        use_time_cost=bool(use_time_cost),
                        use_dwell=bool(use_dwell),
                        gripper_dwell_s=float(gripper_dwell_s),
                        weld_dwell_s=float(weld_dwell_s),
                        skeletons=int(max(1, eff_skels)),
                        save_slug=save_slug,
                        paths_dir=str(paths_dir),
                    )
                )
    return jobs


def _prebuild_one(item: tuple[str, dict]) -> tuple[str, float]:
    from multi_robot_multi_goal_planning.problems import get_env_by_name

    name, kw = item
    t0 = time.perf_counter()
    env = get_env_by_name(name, **kw)
    env.close()
    return name, time.perf_counter() - t0


def prebuild_instance_caches(jobs: list[dict], workers: int = 1) -> None:
    """Build and cache each unique (env_name, env_kwargs) once before planning.

    Deduplicating unique (env_name, env_kwargs) first guarantees distinct cache
    filenames so parallel pre-building is race-free and fast.
    """
    seen: set[str] = set()
    unique: list[tuple[str, dict]] = []
    for job in jobs:
        key = json.dumps([job["env_name"], job["env_kwargs"]], sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique.append((job["env_name"], job["env_kwargs"]))

    n_w = max(1, min(workers, len(unique)))
    print(f"Pre-building / verifying {len(unique)} unique scene instances (workers={n_w})...", flush=True)
    t0 = time.perf_counter()
    done = 0
    if n_w <= 1:
        for item in unique:
            name, dt = _prebuild_one(item)
            done += 1
            if dt > 0.5 or done == len(unique):
                print(f"  [{done}/{len(unique)}] {name} ({dt:.2f}s)", flush=True)
    else:
        ctx = get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_w, mp_context=ctx) as pool:
            futs = [pool.submit(_prebuild_one, item) for item in unique]
            for fut in as_completed(futs):
                name, dt = fut.result()
                done += 1
                if dt > 0.5 or done == len(unique) or done % 25 == 0:
                    print(f"  [{done}/{len(unique)}] {name} ({dt:.2f}s)", flush=True)
    print(f"Instance cache ready in {time.perf_counter() - t0:.1f}s.", flush=True)


def _apply_time_cost(env) -> None:
    from multi_robot_multi_goal_planning.problems.costs.joint_space import JointSpaceLength

    env.cost = JointSpaceLength(
        metric="max",
        reduction="max",
        sum_weight=0.01,
        joint_scales=tuple(1.0 / PANDA_V_MAX),
    )


def _worker_init(
    use_time_cost: bool = False,
    planner_cfg: dict | None = None,
    use_dwell: bool = False,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    # Warm up Numba JIT once per worker process before timed runs
    from multi_robot_multi_goal_planning.planners.planner_birrtstar import (
        BaseRRTConfig,
        BidirectionalRRTstar,
    )
    from multi_robot_multi_goal_planning.planners.termination_conditions import (
        RuntimeTerminationCondition,
    )
    from multi_robot_multi_goal_planning.problems import get_env_by_name
    from multi_robot_multi_goal_planning.problems.comotion.from_mujoco import (
        to_comotion_from_mujoco,
    )
    from multi_robot_multi_goal_planning.problems.dwell import (
        cuarms_dwell_map,
        with_parallel_dwell,
    )

    cfg = copy.deepcopy(planner_cfg) if planner_cfg is not None else load_planner_config(DEFAULT_PROTOCOL)
    w_mj = get_env_by_name("cuarms.pick_and_place", geometry="panda_spheres")
    if use_time_cost:
        _apply_time_cost(w_mj)
    w_cm = to_comotion_from_mujoco(w_mj)
    w_plan = with_parallel_dwell(w_cm, cuarms_dwell_map(w_cm, gripper_s=0.2, weld_s=0.5)) if use_dwell else w_cm
    random.seed(0)
    np.random.seed(0)
    BidirectionalRRTstar(w_plan, BaseRRTConfig(**cfg)).plan(
        ptc=RuntimeTerminationCondition(0.3), optimize=False
    )
    w_mj.close()


def _validate_in_mujoco(env_mj, path) -> bool:
    from multi_robot_multi_goal_planning.problems.planning_env import State

    mj_modes = [env_mj.start_mode]
    cur = env_mj.start_mode
    for i in range(1, len(path)):
        if list(path[i].mode.task_ids) != list(path[i - 1].mode.task_ids):
            q_cfg = env_mj.start_pos.from_flat(path[i].q.state())
            nxt = env_mj.get_next_modes(q_cfg, cur)
            matched = next(
                (m for m in nxt if list(m.task_ids) == list(path[i].mode.task_ids)),
                None,
            )
            if matched is None:
                return False
            cur = matched
        mj_modes.append(cur)
    mj_path = [State(env_mj.start_pos.from_flat(s.q.state()), m) for s, m in zip(path, mj_modes)]
    return bool(env_mj.is_valid_plan(mj_path))


def _generate_extra_tabletop_skeletons(
    base_instance: dict,
    *,
    n_skeletons: int,
    seed: int,
    approach_lift: float,
    ik_options: int,
    grasp_yaws: int,
) -> list[dict]:
    """Build up to `n_skeletons` distinct tabletop skeletons starting from `base_instance`.

    Skeleton #0 is always `base_instance`. Additional skeletons permute cube order
    (pack/unpack), vary balanced arm assignments (pack/unpack/stack), and resample
    collision-free placement spots on the goal surface (pack/unpack).
    """
    if n_skeletons <= 1:
        return [base_instance]

    import itertools
    from multi_robot_multi_goal_planning.problems.mujoco.envs.cuarms.scenes import (
        PLACE_GAP,
        SPOT_MARGIN,
        _box_top,
        _cube_radius,
        _quat_to_matrix,
        _quat_to_yaw,
        _sample_spot_on_surface,
        _solve_topdown_ik_candidates,
        _tool_rot_down,
    )
    from multi_robot_multi_goal_planning.problems.mujoco.envs.roboballet.env import (
        RoboBalletEnvironment,
    )
    from multi_robot_multi_goal_planning.problems.mujoco.envs.roboballet.instances import (
        default_assets,
    )
    from multi_robot_multi_goal_planning.problems.mujoco.envs.roboballet.models import (
        HOME,
        quaternion,
    )

    kind = base_instance.get("kind")
    if kind not in ("pack", "unpack", "stack"):
        return [base_instance]

    robots = int(base_instance["robots"])
    obstacles = copy.deepcopy(base_instance.get("obstacles", []))
    obs_by_id = {o["id"]: o for o in obstacles}
    base_objects = copy.deepcopy(base_instance["objects"])
    q_start = np.asarray(base_instance.get("start_pose", HOME), dtype=float)
    is_stack = kind == "stack"
    n_obj = len(base_objects)

    # Infer goal surface for each cube: platform (pack), floor (unpack), or stack chain
    if kind == "pack":
        goal_surface = {i: "platform" for i in range(n_obj)}
        canonical_order = list(range(n_obj))
    elif kind == "unpack":
        goal_surface = {i: "floor" for i in range(n_obj)}
        canonical_order = list(range(n_obj))
    else:
        # Infer stack bottom->top order from base_instance object goal z-coordinates
        canonical_order = sorted(range(n_obj), key=lambda i: float(base_objects[i]["goal"][2]))
        goal_surface = {canonical_order[0]: "platform"}
        for pos in range(1, n_obj):
            goal_surface[canonical_order[pos]] = canonical_order[pos - 1]

    # Reusable MuJoCo env for IK verification
    probe_inst = copy.deepcopy(base_instance)
    probe_inst["tasks"] = []
    probe_inst["dependencies"] = []
    env = RoboBalletEnvironment(default_assets(), probe_inst, geometry="panda_spheres")

    def _resting_sg(objs_data, placed_map):
        sg = {}
        for idx_o, o in enumerate(objs_data):
            p, q = placed_map.get(idx_o, (o["start"], o["start_quat"]))
            sg[f"block_{idx_o}"] = ("world", tuple(p), tuple(q))
        return sg

    stack_arm_plans: list[tuple[int, ...]] = []
    if is_stack:
        all_assigns = list(itertools.product(range(robots), repeat=n_obj))
        all_assigns.sort(key=lambda a: (abs(a.count(0) - a.count(1)), a))
        stack_arm_plans = all_assigns

    # Extract skeleton #0's arm assignment signature to avoid duplicates on stack
    base_sig = tuple(
        (int(t["object"]), int(t["robot"]))
        for t in base_instance.get("tasks", [])
        if t.get("action") == "pick"
    )
    out: list[dict] = [base_instance]
    seen_sigs: set = {base_sig}
    rng_master = np.random.default_rng(seed * 997 + 17)
    yaw_offsets = [k * (np.pi / 2.0) for k in range(max(1, grasp_yaws))]

    try:
        max_attempts = max(n_skeletons * 3, 24)
        for attempt in range(max_attempts):
            if len(out) >= n_skeletons:
                break
            if is_stack and attempt >= len(stack_arm_plans):
                break
            rng = np.random.default_rng(int(rng_master.integers(1, 10**7)))
            objs_data = copy.deepcopy(base_objects)
            tasks: list[dict] = []
            deps: list[list[str]] = []
            current_qs = [q_start.copy() for _ in range(robots)]
            per_robot_count = [0] * robots
            placed: dict[int, tuple[list[float], list[float]]] = {}

            def _solve_sym(robot, pos, base_yaw, R_obj, *, resting_objects, held_object, current_q, obj_idx_after):
                all_c: list[np.ndarray] = []
                all_a: list[np.ndarray] = []
                first_rot = None
                per_yaw = max(1, (ik_options + len(yaw_offsets) - 1) // len(yaw_offsets))
                for dy in yaw_offsets:
                    rot = _tool_rot_down(base_yaw + dy)
                    ha = None
                    if obj_idx_after is not None:
                        rel_q = quaternion(rot.T @ R_obj)
                        ha = (obj_idx_after, np.zeros(3), rel_q)
                    cands, above = _solve_topdown_ik_candidates(
                        env,
                        robot,
                        pos,
                        rot,
                        resting_objects=resting_objects,
                        held_object=held_object,
                        rng=rng,
                        current_q=current_q,
                        ik_options=per_yaw,
                        approach_lift=approach_lift,
                        held_after=ha,
                    )
                    if cands:
                        if first_rot is None:
                            first_rot = rot
                        for idx_c, qc in enumerate(cands):
                            if all(np.linalg.norm(qc - prev) > 0.08 for prev in all_c):
                                all_c.append(qc)
                                if above is not None:
                                    all_a.append(above[idx_c])
                return all_c, (all_a if approach_lift > 0.0 else None), first_rot

            def _add_act(act, robot, obj_i, cands, above):
                robot = int(robot)
                obj_i = int(obj_i)
                if approach_lift > 0.0 and above:
                    tasks.append(
                        dict(
                            name=f"pre_{act}_{obj_i}",
                            robot=robot,
                            q=above[0].tolist(),
                            q_candidates=[q.tolist() for q in above],
                        )
                    )
                tasks.append(
                    dict(
                        name=f"{act}_{obj_i}",
                        robot=robot,
                        action=act,
                        object=obj_i,
                        q=cands[0].tolist(),
                        q_candidates=[q.tolist() for q in cands],
                    )
                )
                if approach_lift > 0.0 and above:
                    tasks.append(
                        dict(
                            name=f"post_{act}_{obj_i}",
                            robot=robot,
                            q=above[0].tolist(),
                            q_candidates=[q.tolist() for q in above],
                        )
                    )
                current_qs[robot] = (above[0] if (approach_lift > 0.0 and above) else cands[0]).copy()

            order = [int(x) for x in (canonical_order if is_stack else rng.permutation(canonical_order))]
            forced_arms = stack_arm_plans[attempt] if is_stack else None
            if is_stack:
                cand_sig = tuple((int(order[k]), int(forced_arms[k])) for k in range(n_obj))
                if cand_sig in seen_sigs:
                    continue

            ok_skel = True
            assign_sig = []
            for step_idx, i in enumerate(order):
                o = objs_data[i]
                surf_ref = goal_surface[i]
                resting = _resting_sg(objs_data, placed)
                if forced_arms is not None:
                    arm_order = [int(forced_arms[step_idx])]
                else:
                    tie = rng.random(robots)
                    arm_order = sorted(range(robots), key=lambda r: (per_robot_count[r], float(tie[r])))

                solved_cube = False
                for robot in arm_order:
                    base_yaw = _quat_to_yaw(o["start_quat"])
                    R_obj_start = _quat_to_matrix(o["start_quat"])
                    pick_cands, pick_above, pick_rot = _solve_sym(
                        robot,
                        np.asarray(o["start"]),
                        base_yaw,
                        R_obj_start,
                        resting_objects=resting,
                        held_object=None,
                        current_q=current_qs[robot],
                        obj_idx_after=i,
                    )
                    if not pick_cands or pick_rot is None:
                        continue
                    rel_R = pick_rot.T @ R_obj_start
                    rel_q = quaternion(rel_R)

                    spot_tries = 1 if isinstance(surf_ref, int) else 25
                    for _ in range(spot_tries):
                        if isinstance(surf_ref, int):
                            below_p, below_q = placed[surf_ref]
                            below_size = objs_data[surf_ref]["size"]
                            goal_p = [
                                below_p[0],
                                below_p[1],
                                below_p[2] + (below_size[2] + o["size"][2]) / 2.0 + PLACE_GAP,
                            ]
                            goal_q = list(below_q)
                        elif surf_ref in obs_by_id:
                            surf = obs_by_id[surf_ref]
                            goal_z = _box_top(surf) + o["size"][2] / 2.0 + PLACE_GAP
                            taken_spots = [
                                (
                                    np.asarray(
                                        (placed[j][0] if j in placed else objs_data[j]["start"])[:2],
                                        dtype=float,
                                    ),
                                    _cube_radius(objs_data[j]["size"]),
                                )
                                for j in range(n_obj)
                                if j != i
                            ]
                            try:
                                goal_p, goal_q = _sample_spot_on_surface(
                                    rng,
                                    o["size"],
                                    surf,
                                    obstacles,
                                    taken_spots,
                                    z=goal_z,
                                    margin=SPOT_MARGIN if not is_stack else 0.004,
                                    max_tries=80,
                                )
                            except RuntimeError:
                                continue
                        else:
                            goal_p, goal_q = list(o["goal"]), list(o["goal_quat"])

                        R_obj_goal = _quat_to_matrix(goal_q)
                        goal_yaw = _quat_to_yaw(goal_q)
                        place_cands, place_above, _ = _solve_sym(
                            robot,
                            np.asarray(goal_p),
                            goal_yaw,
                            R_obj_goal,
                            resting_objects=resting,
                            held_object=(i, np.zeros(3), rel_q),
                            current_q=pick_cands[0],
                            obj_idx_after=None,
                        )
                        if place_cands:
                            o["goal"] = goal_p
                            o["goal_quat"] = goal_q
                            _add_act("pick", robot, i, pick_cands, pick_above)
                            _add_act("place", robot, i, place_cands, place_above)
                            placed[i] = (goal_p, goal_q)
                            per_robot_count[robot] += 1
                            assign_sig.append((int(i), int(robot)))
                            if isinstance(surf_ref, int):
                                if approach_lift > 0.0:
                                    deps.append([f"post_place_{surf_ref}", f"pre_place_{i}"])
                                else:
                                    deps.append([f"place_{surf_ref}", f"place_{i}"])
                            solved_cube = True
                            break
                    if solved_cube:
                        break
                if not solved_cube:
                    ok_skel = False
                    break

            if not ok_skel:
                continue
            if is_stack:
                seen_sigs.add(tuple(assign_sig))
            inst = copy.deepcopy(base_instance)
            inst["objects"] = objs_data
            inst["tasks"] = tasks
            inst["dependencies"] = deps
            out.append(inst)
    finally:
        env.close()

    return out


def _generate_extra_welding_skeletons(
    base_instance: dict,
    *,
    cuarms_data: str | None,
    n_skeletons: int,
    ik_options: int,
) -> list[dict]:
    """Generate up to `n_skeletons` welding skeletons via round-robin Hungarian perturbations."""
    if n_skeletons <= 1 or not cuarms_data:
        return [base_instance]

    from scipy.optimize import linear_sum_assignment
    from multi_robot_multi_goal_planning.problems.mujoco.envs.cuarms.scenes import (
        load_cuarms_roboballet_data,
        resolve_cuarms_data,
    )
    from multi_robot_multi_goal_planning.problems.mujoco.envs.roboballet.env import (
        RoboBalletEnvironment,
    )
    from multi_robot_multi_goal_planning.problems.mujoco.envs.roboballet.instances import (
        default_assets,
    )

    root = resolve_cuarms_data(cuarms_data)
    if root is None:
        return [base_instance]
    robots = int(base_instance["robots"])
    targets = len(base_instance["targets"])
    episode = int(base_instance.get("episode", 0))
    rb = load_cuarms_roboballet_data(root, robots, targets, episode)
    q_start = np.asarray(base_instance.get("start_pose", rb["start_pose"]), dtype=float)

    probe = copy.deepcopy(base_instance)
    probe["tasks"] = []
    env_check = RoboBalletEnvironment(default_assets(), probe, geometry="panda_spheres")
    n_goals_raw, best_q_raw = rb["n_goals"], rb["best_q"]
    banks: list[list[list[np.ndarray]]] = [[[] for _ in range(targets)] for _ in range(robots)]
    try:
        for t in range(targets):
            for r in range(robots):
                idx = env_check.robot_idx[env_check.robots[r]]
                for k in range(int(n_goals_raw[t, r])):
                    q = np.asarray(best_q_raw[t, r, k], dtype=float)[:7]
                    if not np.all(np.isfinite(q)):
                        continue
                    full = env_check.start_pos.state().copy()
                    full[idx] = q
                    if env_check.is_collision_free(full, env_check.start_mode):
                        banks[r][t].append(q)
    finally:
        env_check.close()

    def _assign(forbidden: set[tuple[int, int, int]]) -> list[dict[int, int]] | None:
        cur = [q_start.copy() for _ in range(robots)]
        unreached = set(range(targets))
        rounds: list[dict[int, int]] = []
        while unreached:
            cands = sorted(unreached)
            n = max(robots, len(cands))
            cost = np.full((n, n), 1e9, dtype=float)
            seeds: dict[tuple[int, int], np.ndarray] = {}
            for r in range(robots):
                for ci, t in enumerate(cands):
                    if (len(rounds), r, t) in forbidden or not banks[r][t]:
                        continue
                    best_c = 1e9
                    best_q = None
                    for q in banks[r][t]:
                        c = float(np.linalg.norm(cur[r] - q))
                        if c < best_c:
                            best_c, best_q = c, q
                    if best_q is not None:
                        cost[r, ci] = best_c
                        seeds[(r, ci)] = best_q
            rnd: dict[int, int] = {}
            for ri, ci in zip(*linear_sum_assignment(cost)):
                if ri < robots and ci < len(cands) and cost[ri, ci] < 1e9:
                    t = cands[ci]
                    rnd[int(ri)] = t
                    cur[int(ri)] = seeds[(int(ri), int(ci))]
            if not rnd:
                return None
            rounds.append(rnd)
            unreached -= set(rnd.values())
        return rounds

    base_rounds = _assign(set())
    if base_rounds is None:
        return [base_instance]

    def _sig(rounds: list[dict[int, int]]):
        seqs = [[] for _ in range(robots)]
        for rnd in rounds:
            for r, t in rnd.items():
                seqs[r].append(t)
        return tuple(tuple(s) for s in seqs)

    def _to_instance(rounds: list[dict[int, int]]) -> dict:
        tasks = []
        for rnd in rounds:
            for r in sorted(rnd):
                t = rnd[r]
                q_cands = [q.tolist() for q in banks[r][t][: max(1, ik_options)]]
                tasks.append(
                    dict(
                        name=f"weld_{t:02d}",
                        robot=int(r),
                        target=int(t),
                        q=q_cands[0],
                        q_candidates=q_cands,
                    )
                )
        inst = copy.deepcopy(base_instance)
        inst["tasks"] = tasks
        return inst

    out: list[dict] = [_to_instance(base_rounds)]
    seen = {_sig(base_rounds)}
    decisions = [(ri, r, t) for ri, rnd in enumerate(base_rounds) for r, t in sorted(rnd.items())]
    import itertools

    for k_drop in (1, 2):
        for comb in itertools.combinations(decisions, k_drop):
            if len(out) >= n_skeletons:
                break
            cand = _assign(set(comb))
            if cand is None:
                continue
            s = _sig(cand)
            if s not in seen:
                seen.add(s)
                out.append(_to_instance(cand))
        if len(out) >= n_skeletons:
            break
    return out


def _plan_single_instance(
    env_mj,
    job: dict,
    *,
    budget_s: float,
    seed: int,
) -> dict:
    """Wrap `env_mj` (CoMotion + optional dwell), plan for `budget_s`, and return metrics."""
    from multi_robot_multi_goal_planning.planners.planner_birrtstar import (
        BaseRRTConfig,
        BidirectionalRRTstar,
    )
    from multi_robot_multi_goal_planning.planners.termination_conditions import (
        RuntimeTerminationCondition,
    )
    from multi_robot_multi_goal_planning.problems.comotion.from_mujoco import (
        to_comotion_from_mujoco,
    )
    from multi_robot_multi_goal_planning.problems.dwell import (
        _ParallelDwellBase,
        cuarms_dwell_map,
        verify_parallel_dwell_path,
        with_parallel_dwell,
    )

    if job.get("use_time_cost", False):
        _apply_time_cost(env_mj)
    env_plan = to_comotion_from_mujoco(env_mj) if job["backend"] == "comotion" else env_mj
    if job.get("use_dwell", False):
        dmap = cuarms_dwell_map(
            env_plan,
            gripper_s=float(job.get("gripper_dwell_s", 0.2)),
            weld_s=float(job.get("weld_dwell_s", 0.5)),
        )
        env_plan = with_parallel_dwell(env_plan, dmap)
    n_tasks = len(env_plan.tasks)

    random.seed(seed)
    np.random.seed(seed)

    cfg = BaseRRTConfig(**copy.deepcopy(job["planner_cfg"]))
    t_init0 = time.perf_counter()
    planner = BidirectionalRRTstar(env_plan, cfg)
    init_s = time.perf_counter() - t_init0

    t_plan0 = time.perf_counter()
    path, info = planner.plan(
        ptc=RuntimeTerminationCondition(budget_s),
        optimize=True,
    )
    plan_s = time.perf_counter() - t_plan0

    solved = bool(path)
    valid_plan = False
    valid_mj = False
    t_init = None
    init_cost = None
    final_cost = None
    mk_task = None
    mk_full = None
    trace_times: list[float] = []
    trace_costs: list[float] = []
    trace_mk_task: list[float] = []

    if solved:
        if isinstance(env_plan, _ParallelDwellBase):
            ver = verify_parallel_dwell_path(path, env_plan, vel_limits_per_robot=PANDA_V_MAX)
            valid_plan = bool(ver["valid"]) and bool(env_plan.is_valid_plan(path))
            valid_mj = valid_plan
        else:
            valid_plan = bool(env_plan.is_valid_plan(path))
            valid_mj = valid_plan if job["backend"] == "mujoco" else _validate_in_mujoco(env_mj, path)
        raw_times = info.get("times") or []
        raw_costs = info.get("costs") or []
        raw_paths = info.get("paths") or []
        if raw_times and raw_costs:
            t_init = float(raw_times[0])
            init_cost = float(raw_costs[0])
            final_cost = float(raw_costs[-1])
            trace_times = [round(float(t), 5) for t in raw_times]
            trace_costs = [round(float(c), 5) for c in raw_costs]
            if len(raw_paths) == len(raw_times):
                for p in raw_paths:
                    mkt, _ = compute_path_makespan(p, env_plan)
                    trace_mk_task.append(round(mkt, 5))
        mk_task, mk_full = compute_path_makespan(path, env_plan)
        if not trace_mk_task and trace_costs and final_cost and final_cost > 0:
            ratio = mk_task / final_cost
            trace_mk_task = [round(c * ratio, 5) for c in trace_costs]

    return dict(
        n_tasks=n_tasks,
        init_s=init_s,
        plan_s=plan_s,
        path=path,
        solved=solved,
        valid_plan=valid_plan,
        valid_mj=valid_mj,
        t_init=t_init,
        init_cost=init_cost,
        final_cost=final_cost,
        mk_task=mk_task,
        mk_full=mk_full,
        trace_times=trace_times,
        trace_costs=trace_costs,
        trace_mk_task=trace_mk_task,
    )


def run_one_job(job: dict) -> tuple[dict, dict]:
    """Execute one benchmark run (1 or K skeletons) and return (summary_row, convergence_entry)."""
    from multi_robot_multi_goal_planning.problems import get_env_by_name
    from multi_robot_multi_goal_planning.problems.mujoco.envs.roboballet.env import (
        RoboBalletEnvironment,
    )
    from multi_robot_multi_goal_planning.problems.mujoco.envs.roboballet.instances import (
        default_assets,
    )

    n_skels_req = int(job.get("skeletons", 1))
    seed = int(job["planner_seed"])

    t0 = time.perf_counter()
    env_mj = get_env_by_name(job["env_name"], **job["env_kwargs"])
    build_s = time.perf_counter() - t0

    if n_skels_req <= 1:
        res = _plan_single_instance(env_mj, job, budget_s=float(job["budget_s"]), seed=seed)
        best_instance = env_mj.instance
        best_robots = list(env_mj.robots)
        env_mj.close()
        n_tasks = res["n_tasks"]
        init_s = res["init_s"]
        plan_s = res["plan_s"]
        solved = res["solved"]
        valid_plan = res["valid_plan"]
        valid_mj = res["valid_mj"]
        t_init = res["t_init"]
        init_cost = res["init_cost"]
        final_cost = res["final_cost"]
        mk_task = res["mk_task"]
        mk_full = res["mk_full"]
        trace_times = res["trace_times"]
        trace_costs = res["trace_costs"]
        trace_mk_task = res["trace_mk_task"]
        best_path = res["path"]
        skels_tried = 1
        skels_solved = int(solved and valid_plan)
    else:
        base_inst = copy.deepcopy(env_mj.instance)
        best_robots = list(env_mj.robots)
        env_mj.close()

        kw = job["env_kwargs"]
        if job.get("tabletop", True):
            skel_insts = _generate_extra_tabletop_skeletons(
                base_inst,
                n_skeletons=n_skels_req,
                seed=seed,
                approach_lift=float(job["approach_lift"]),
                ik_options=int(kw.get("ik_options", 4)),
                grasp_yaws=int(kw.get("grasp_yaws", 4)),
            )
        else:
            skel_insts = _generate_extra_welding_skeletons(
                base_inst,
                cuarms_data=kw.get("cuarms_data"),
                n_skeletons=n_skels_req,
                ik_options=int(kw.get("ik_options", 8)),
            )
        build_s = time.perf_counter() - t0
        per_budget = float(job["budget_s"]) / max(1, len(skel_insts))

        best_res = None
        best_instance = skel_insts[0]
        cum_plan_s = 0.0
        init_s = 0.0
        n_tasks = 0
        t_init = None
        init_cost = None
        best_mk_so_far = float("inf")
        trace_times = []
        trace_costs = []
        trace_mk_task = []
        skels_tried = len(skel_insts)
        skels_solved = 0

        for sk_idx, inst in enumerate(skel_insts):
            t_b = time.perf_counter()
            e_sk = RoboBalletEnvironment(default_assets(), inst, geometry="panda_spheres")
            build_s += time.perf_counter() - t_b
            res = _plan_single_instance(e_sk, job, budget_s=per_budget, seed=seed * 100 + sk_idx)
            e_sk.close()
            n_tasks = res["n_tasks"]
            init_s += res["init_s"]

            if res["solved"] and res["valid_plan"]:
                skels_solved += 1
                if t_init is None and res["t_init"] is not None:
                    t_init = cum_plan_s + res["t_init"]
                    init_cost = res["init_cost"]
                for rt, rc, rm in zip(res["trace_times"], res["trace_costs"], res["trace_mk_task"]):
                    if rm < best_mk_so_far - 1e-6:
                        best_mk_so_far = rm
                        trace_times.append(round(cum_plan_s + rt, 5))
                        trace_costs.append(round(rc, 5))
                        trace_mk_task.append(round(rm, 5))
                if best_res is None or res["mk_task"] < best_res["mk_task"]:
                    best_res = res
                    best_instance = inst
                    if res["mk_task"] < best_mk_so_far - 1e-6:
                        best_mk_so_far = res["mk_task"]
                        trace_times.append(round(cum_plan_s + res["plan_s"], 5))
                        trace_costs.append(round(res["final_cost"] or res["mk_task"], 5))
                        trace_mk_task.append(round(res["mk_task"], 5))
            cum_plan_s += res["plan_s"]

        plan_s = cum_plan_s
        solved = best_res is not None
        valid_plan = bool(best_res["valid_plan"]) if best_res else False
        valid_mj = bool(best_res["valid_mj"]) if best_res else False
        final_cost = best_res["final_cost"] if best_res else None
        mk_task = best_res["mk_task"] if best_res else None
        mk_full = best_res["mk_full"] if best_res else None
        best_path = best_res["path"] if best_res else []

    if solved and job["save_slug"]:
        paths_dir = Path(job["paths_dir"])
        paths_dir.mkdir(parents=True, exist_ok=True)
        payload = dict(
            slug=job["save_slug"],
            env_name=job["env_name"],
            env_kwargs=job["env_kwargs"],
            instance=best_instance,
            robots=best_robots,
            path_qs=[s.q.state().copy() for s in best_path],
            path_task_ids=[list(s.mode.task_ids) for s in best_path],
            metrics=dict(
                t_init=t_init,
                final_cost=final_cost,
                makespan_task_s=mk_task,
                makespan_full_s=mk_full,
                n_tasks=n_tasks,
            ),
        )
        with (paths_dir / f"{job['save_slug']}.pkl").open("wb") as pf:
            pickle.dump(payload, pf)

    row = dict(
        group=job["group"],
        sublabel=job["sublabel"],
        env_name=job["env_name"],
        backend=job["backend"],
        approach_lift=job["approach_lift"],
        n_tasks=n_tasks,
        planner_seed=seed,
        budget_s=job["budget_s"],
        skeletons_tried=skels_tried,
        skeletons_solved=skels_solved,
        build_s=round(build_s, 3),
        init_s=round(init_s, 4),
        plan_s=round(plan_s, 3),
        solved=solved,
        valid_plan=valid_plan,
        valid_mj=valid_mj,
        t_init=None if t_init is None else round(t_init, 4),
        initial_cost=None if init_cost is None else round(init_cost, 4),
        final_cost=None if final_cost is None else round(final_cost, 4),
        makespan_task_s=None if mk_task is None else round(mk_task, 4),
        makespan_full_s=None if mk_full is None else round(mk_full, 4),
        path_len=len(best_path) if solved else 0,
    )
    conv = dict(
        group=job["group"],
        sublabel=job["sublabel"],
        approach_lift=job["approach_lift"],
        planner_seed=seed,
        budget_s=job["budget_s"],
        init_s=round(init_s, 4),
        solved=solved,
        times=trace_times,
        costs=trace_costs,
        makespans_task=trace_mk_task,
    )
    return row, conv


def write_summary(rows: list[dict], summary_path: Path) -> None:
    lifts = sorted({r["approach_lift"] for r in rows})
    lines = [
        "# cuArms / RoboBallet Benchmark Summary",
        "",
        f"Total completed runs: **{len(rows)}** | Solved: **{sum(r['solved'] for r in rows)}/{len(rows)}** "
        f"| Valid (plan / MuJoCo): **{sum(r['valid_plan'] for r in rows)}/{sum(r['valid_mj'] for r in rows)}**",
        "",
    ]

    def fmt_med(vals: list[float | None]) -> str:
        clean = [v for v in vals if v is not None]
        if not clean:
            return "-"
        return f"{float(np.median(clean)):.2f}"

    for lift in lifts:
        lrows = [r for r in rows if r["approach_lift"] == lift]
        by_sub: dict[str, list[dict]] = {}
        by_group: dict[str, list[dict]] = {}
        for r in lrows:
            by_sub.setdefault(r["sublabel"], []).append(r)
            by_group.setdefault(r["group"], []).append(r)

        lines.extend(
            [
                f"## Per-Scene Results (`approach_lift={lift:.2f} m`)",
                "",
                "| Scene | Tasks | Solved (plan/mj) | Median `t_first` [s] | Median `Mk (task)` [s] | Median `Mk (full)` [s] | Median Cost | Budget [s] |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for sub in sorted(by_sub):
            rs = by_sub[sub]
            n_sol = sum(r["solved"] for r in rs)
            n_vp = sum(r["valid_plan"] for r in rs)
            n_mj = sum(r["valid_mj"] for r in rs)
            lines.append(
                f"| `{sub}` | {rs[0]['n_tasks']} | {n_sol}/{len(rs)} ({n_vp}/{n_mj}) | "
                f"{fmt_med([r['t_init'] for r in rs])} | "
                f"{fmt_med([r['makespan_task_s'] for r in rs])} | "
                f"{fmt_med([r['makespan_full_s'] for r in rs])} | "
                f"{fmt_med([r['final_cost'] for r in rs])} | "
                f"{rs[0]['budget_s']:.0f} |"
            )

        lines.extend(
            [
                "",
                f"### cuArms README Group Comparison (`approach_lift={lift:.2f} m`)",
                "",
                "| Benchmark | MRMG Solved | MRMG `t_first` | cuArms `t_first` | MRMG `Mk (task)` | cuArms Makespan | MRMG Budget | cuArms Time |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        group_labels = [
            ("pack", "Tabletop pack (2/3/4/6/8 cubes)"),
            ("unpack", "Tabletop unpack (2/3/4/6/8 cubes)"),
            ("stack", "Tabletop stack (2/3/4 cubes)"),
            ("hold", "Tabletop hold (2/3/4 arms)"),
            ("pick_and_place", "Tabletop pick_and_place (2 arms)"),
            ("rb_4r_10t", "RoboBallet 4 arms x 10 targets"),
            ("rb_4r_40t", "RoboBallet 4 arms x 40 targets"),
            ("rb_8r_40t", "RoboBallet 8 arms x 40 targets"),
        ]
        for gkey, glabel in group_labels:
            grs = by_group.get(gkey, [])
            if not grs:
                continue
            subs = sorted({r["sublabel"] for r in grs}, key=lambda x: (len(x), x))
            t_meds = [
                float(np.median([r["t_init"] for r in by_sub[s] if r["t_init"] is not None]))
                for s in subs
                if any(r["t_init"] is not None for r in by_sub[s])
            ]
            mk_meds = [
                float(np.median([r["makespan_task_s"] for r in by_sub[s] if r["makespan_task_s"] is not None]))
                for s in subs
                if any(r["makespan_task_s"] is not None for r in by_sub[s])
            ]
            budgets = sorted({int(round(r["budget_s"])) for r in grs})
            t_str = f"{min(t_meds):.2f} to {max(t_meds):.2f} s" if len(t_meds) > 1 else (f"{t_meds[0]:.2f} s" if t_meds else "-")
            mk_str = f"{min(mk_meds):.2f} to {max(mk_meds):.2f} s" if len(mk_meds) > 1 else (f"{mk_meds[0]:.2f} s" if mk_meds else "-")
            b_str = f"{min(budgets)} to {max(budgets)} s" if len(budgets) > 1 else f"{budgets[0]} s"
            ref_t, ref_mk, ref_pt = CUARMS_README_REF[gkey]
            n_sol = sum(r["solved"] for r in grs)
            lines.append(
                f"| {glabel} | {n_sol}/{len(grs)} | {t_str} | {ref_t} | {mk_str} | {ref_mk} | {b_str} | {ref_pt} |"
            )
        lines.append("")

    _atomic_write_text(summary_path, "\n".join(lines) + "\n")


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "out/cuarms-benchmark")
    parser.add_argument(
        "--preset",
        choices=("baseline", "step4"),
        default="baseline",
        help="Benchmark preset: 'baseline' (single-IK L2) or 'step4' (4-yaw multi-IK GoalSets + velocity-scaled time cost + CPB prior/focus/bridging).",
    )
    parser.add_argument(
        "--ik-options",
        type=int,
        default=None,
        help="IK solutions per pose for tabletop scenes (default: 4 for step4, environment default for baseline).",
    )
    parser.add_argument(
        "--welding-ik-options",
        type=int,
        default=None,
        help="IK solutions per weld target (default: 8 for step4, falls back to --ik-options for baseline).",
    )
    parser.add_argument(
        "--grasp-yaws",
        type=int,
        default=None,
        help="Symmetric cube grasp yaws for tabletop scenes (default: 4 for step4, 1 for baseline).",
    )
    parser.add_argument(
        "--time-cost",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use velocity-scaled time-optimal JointSpaceLength(metric='max', joint_scales=1/v_max) (default: True for step4, False for baseline).",
    )
    parser.add_argument(
        "--dwell",
        action="store_true",
        help="Enable exact native parallel dwell clocks (cuArms defaults: 0.2 s pick/place, 0.5 s weld).",
    )
    parser.add_argument("--gripper-dwell", type=float, default=0.2, help="Gripper dwell duration in seconds when --dwell is set.")
    parser.add_argument("--weld-dwell", type=float, default=0.5, help="Weld dwell duration in seconds when --dwell is set.")
    parser.add_argument(
        "--skeletons",
        type=int,
        default=1,
        help="Candidate skeletons per trial (splitting budget_s across skeletons, keeping best makespan; default: 1).",
    )
    parser.add_argument(
        "--tabletop-skeletons",
        type=int,
        default=None,
        help="Optional override of --skeletons for tabletop scenes only (e.g. 16 for pack/unpack/stack while keeping welding at 1).",
    )
    parser.add_argument(
        "--cuarms-data",
        type=str,
        default=os.environ.get("MRMG_CUARMS_DATA"),
        help="Path to NVlabs/cuarms/applications (defaults to $MRMG_CUARMS_DATA; procedural if omitted).",
    )
    parser.add_argument("--seeds", type=str, default="10", help="Count (e.g. '10') or comma list ('0,1,2').")
    parser.add_argument(
        "--approach-lifts",
        type=str,
        default="0.0,0.12",
        help="Comma-separated vertical approach lifts in meters for tabletop scenes (default: 0.0,0.12).",
    )
    parser.add_argument("--backend", choices=("comotion", "mujoco"), default="comotion")
    parser.add_argument("--budget-mode", choices=("readme", "fast"), default="readme")
    parser.add_argument("--budget-scale", type=float, default=1.0)
    parser.add_argument("--groups", type=str, default=None, help="Comma-separated group/sublabel filter.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes (1 = sequential).")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--save-paths", action="store_true", help="Save first-seed .pkl paths for rendering.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore any existing results.jsonl in out-dir.")
    parser.add_argument("--no-plot", action="store_true", help="Skip generating convergence plots on completion.")
    parser.add_argument(
        "--overlay-baseline",
        type=Path,
        default=None,
        help="Optional baseline convergence.json to overlay this run against in an extra comparison plot.",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    conv_path = out_dir / "convergence.json"
    summary_path = out_dir / "SUMMARY.md"
    paths_dir = out_dir / "paths"

    seeds = parse_seeds(args.seeds)
    lifts = parse_floats(args.approach_lifts)
    groups_filter = (
        {g.strip() for g in args.groups.split(",") if g.strip()} if args.groups else None
    )
    planner_cfg = load_planner_config(args.protocol)
    is_step4 = args.preset == "step4"
    if is_step4:
        planner_cfg = {**planner_cfg, **STEP4_PLANNER_OVERRIDES}
    ik_options = args.ik_options if args.ik_options is not None else (4 if is_step4 else None)
    welding_ik_options = (
        args.welding_ik_options
        if args.welding_ik_options is not None
        else (8 if is_step4 else ik_options)
    )
    grasp_yaws = args.grasp_yaws if args.grasp_yaws is not None else (4 if is_step4 else None)
    use_time_cost = bool(args.time_cost) if args.time_cost is not None else is_step4
    use_dwell = bool(args.dwell)

    _atomic_write_text(
        out_dir / "run_config.json",
        json.dumps(
            dict(
                preset=args.preset,
                ik_options=ik_options,
                welding_ik_options=welding_ik_options,
                grasp_yaws=grasp_yaws,
                use_time_cost=use_time_cost,
                use_dwell=use_dwell,
                gripper_dwell_s=float(args.gripper_dwell),
                weld_dwell_s=float(args.weld_dwell),
                skeletons=int(args.skeletons),
                tabletop_skeletons=args.tabletop_skeletons,
                approach_lifts=lifts,
                seeds=seeds,
                backend=args.backend,
                budget_mode=args.budget_mode,
                budget_scale=args.budget_scale,
                groups=sorted(groups_filter) if groups_filter else None,
                workers=args.workers,
                cuarms_data=args.cuarms_data,
                planner_cfg=planner_cfg,
            ),
            indent=2,
        ),
    )

    print(
        f"Preset: {args.preset} | ik_options={ik_options} (welding={welding_ik_options}) "
        f"| grasp_yaws={grasp_yaws} | time_cost={use_time_cost} | dwell={use_dwell} "
        f"| skeletons={args.skeletons} (tabletop={args.tabletop_skeletons})",
        flush=True,
    )
    if args.cuarms_data:
        print(f"Using external cuArms data: {args.cuarms_data}", flush=True)
    else:
        print("No --cuarms-data / $MRMG_CUARMS_DATA set: using procedural cuArms layouts.", flush=True)

    specs = build_scene_specs(args.cuarms_data, args.budget_mode, args.budget_scale, groups_filter)
    jobs = expand_jobs(
        specs,
        seeds,
        lifts,
        args.backend,
        planner_cfg,
        args.save_paths,
        paths_dir,
        ik_options=ik_options,
        welding_ik_options=welding_ik_options,
        grasp_yaws=grasp_yaws,
        use_time_cost=use_time_cost,
        use_dwell=use_dwell,
        gripper_dwell_s=float(args.gripper_dwell),
        weld_dwell_s=float(args.weld_dwell),
        skeletons=int(args.skeletons),
        tabletop_skeletons=args.tabletop_skeletons,
    )

    rows: list[dict] = []
    conv_by_key: dict[tuple[float, str, int], dict] = {}
    done_keys: set[tuple[float, str, int]] = set()
    if args.no_resume:
        for p in (results_path, conv_path):
            if p.is_file():
                p.unlink()
    elif results_path.is_file():
        for line in results_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                key = (round(float(r["approach_lift"]), 4), r["sublabel"], int(r["planner_seed"]))
                if key not in done_keys:
                    rows.append(r)
                    done_keys.add(key)
        if conv_path.is_file():
            for c in json.loads(conv_path.read_text()):
                ckey = (round(float(c["approach_lift"]), 4), c["sublabel"], int(c["planner_seed"]))
                conv_by_key[ckey] = c

    pending = [
        j for j in jobs
        if (round(float(j["approach_lift"]), 4), j["sublabel"], int(j["planner_seed"])) not in done_keys
    ]
    print(
        f"Total jobs: {len(jobs)} | Already done: {len(done_keys)} | Remaining: {len(pending)} | Workers: {args.workers}",
        flush=True,
    )
    if not pending:
        write_summary(rows, summary_path)
        print(f"Nothing remaining. Summary refreshed at {summary_path}", flush=True)
        return

    prebuild_instance_caches(pending, workers=args.workers)

    t_all = time.perf_counter()
    completed = 0
    errors = 0

    def record(row: dict, conv: dict) -> None:
        nonlocal completed
        completed += 1
        key = (round(float(row["approach_lift"]), 4), row["sublabel"], int(row["planner_seed"]))
        rows.append(row)
        conv_by_key[key] = conv
        with results_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
        _atomic_write_text(conv_path, json.dumps(list(conv_by_key.values())))
        write_summary(rows, summary_path)
        elapsed_s = time.perf_counter() - t_all
        eta_min = (elapsed_s / completed) * (len(pending) - completed) / 60.0
        t1_s = "-" if row["t_init"] is None else f"{row['t_init']:6.3f}s"
        mk_s = "-" if row["makespan_task_s"] is None else f"{row['makespan_task_s']:5.2f}s"
        c_s = "-" if row["final_cost"] is None else f"{row['final_cost']:6.2f}"
        print(
            f"[{completed:3d}/{len(pending)}] {row['sublabel']:14s} lift={row['approach_lift']:.2f} s={row['planner_seed']:2d} | "
            f"sol={int(row['solved'])} valid={int(row['valid_plan'])}/{int(row['valid_mj'])} "
            f"t1={t1_s} mk={mk_s} cost={c_s} (elapsed={elapsed_s/60.0:.1f}m, eta={eta_min:.1f}m)",
            flush=True,
        )

    if args.workers <= 1:
        _worker_init(use_time_cost, planner_cfg, use_dwell)
        for job in pending:
            try:
                record(*run_one_job(job))
            except Exception as exc:
                errors += 1
                print(f"[ERROR] {job['sublabel']} lift={job['approach_lift']} s={job['planner_seed']}: {exc}", flush=True)
    else:
        ctx = get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=ctx,
            initializer=_worker_init,
            initargs=(use_time_cost, planner_cfg, use_dwell),
        ) as pool:
            fut_to_job = {pool.submit(run_one_job, job): job for job in pending}
            for fut in as_completed(fut_to_job):
                job = fut_to_job[fut]
                try:
                    record(*fut.result())
                except Exception as exc:
                    errors += 1
                    print(f"[ERROR] {job['sublabel']} lift={job['approach_lift']} s={job['planner_seed']}: {exc}", flush=True)

    if not args.no_plot and conv_path.is_file():
        import subprocess
        import sys

        plot_script = REPO_ROOT / "scripts/analysis/plot_cuarms_convergence.py"
        fig_dir = out_dir / "figures"
        subprocess.run(
            [sys.executable, str(plot_script), "--convergence", str(conv_path), "--out-dir", str(fig_dir)],
            check=False,
        )
        if args.overlay_baseline is not None and args.overlay_baseline.is_file():
            ol_tag = f"{args.preset}+dwell" if use_dwell else args.preset
            subprocess.run(
                [
                    sys.executable,
                    str(plot_script),
                    "--convergence",
                    str(args.overlay_baseline),
                    "--overlay",
                    str(conv_path),
                    "--overlay-label",
                    f"BiRRT* ({ol_tag})",
                    "--makespan-name",
                    f"cuarms-{ol_tag}-vs-baseline",
                    "--skip-cost",
                    "--out-dir",
                    str(fig_dir),
                ],
                check=False,
            )

    print(
        f"\nCOMPLETE: {completed} runs ({errors} errors) in {(time.perf_counter() - t_all) / 60.0:.1f} min.\n"
        f"Summary: {summary_path}\nConvergence: {conv_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
