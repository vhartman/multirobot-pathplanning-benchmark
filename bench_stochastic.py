"""Stochastic skill planning benchmark & phase profiler (Table II compatible)."""
from __future__ import annotations

import argparse
import json
import random
import signal
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np

# Allow importing scripts/run_stochastic_experiments.py
SCRIPTS_DIR = Path(__file__).resolve().parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from multi_robot_multi_goal_planning.problems import get_env_by_name
from multi_robot_multi_goal_planning.problems.util import interpolate_path
from multi_robot_multi_goal_planning.planners.rrt_skills_conservative import (
    RRTSkillsConservative,
    RRTSkillsConservativeConfig,
)
from multi_robot_multi_goal_planning.planners.rrt_skills_reactive import (
    ReactiveRoadmap,
)
from multi_robot_multi_goal_planning.planners.reactive_batched import (
    batched_reactive_plan,
)
from multi_robot_multi_goal_planning.planners.termination_conditions import (
    RuntimeTerminationCondition,
)
from run_stochastic_experiments import (
    build_reactive_configs,
    evaluate_open_loop,
    evaluate_reactive_policy,
)

PLANAR_ENVS = [
    "rai.dep_stochastic_square_island",
    "rai.dep_stochastic_rectangle_island",
    "rai.dep_bimodal_shared_point",
]

SEQ_3D_ENVS = [
    "rai.stochastic_sequence_spread_stacking_2r_8b",
    "rai.stochastic_sequence_spread_stacking_3r_8b",
    "rai.stochastic_sequence_spread_stacking_4r_8b",
]

DEP_3D_ENVS = [
    "rai.dep_stochastic_spread_stacking_2r_8b",
    "rai.dep_stochastic_spread_stacking_3r_8b",
    "rai.dep_stochastic_spread_stacking_4r_8b",
]


def build_env(name: str, backend: str = "rai"):
    random.seed(0)
    np.random.seed(0)
    env = get_env_by_name(name)
    env.cost_metric = "euclidean"
    env.cost_reduction = "max"
    env.cost_model = "time"
    if backend == "comotion":
        sharp = "stacking" in name or "stress" in name
        env.set_collision_backend("comotion", sharp_boxes=sharp)
    return env


def classify_stoch_frame(names: list[str]) -> str:
    for n in names:
        if n in (
            "_compute_robot_collision_mask",
            "_collision_free_rows",
            "robot_frame_spheres",
            "lazy_validate_policy_mask",
        ):
            return "coll_mask"
        if n in (
            "_compute_skill_exit_values",
            "_boundary_values",
            "_repair_policy_exits",
            "evaluate_connection_costs",
            "evaluate_connection_cost",
        ):
            return "exit_values"
        if n in ("_solve_skill", "_bellman_vi_numba", "_vi_sweep"):
            return "skill_vi"
        if n in ("_solve_deterministic",):
            return "det_dijkstra"
        if n in ("build_nature_set", "product_nature_set", "rollout"):
            return "phase_b_rollouts"
        if n in (
            "build_inactive_roadmap",
            "build_inactive_roadmap_from_rrg",
            "build_inactive_lattice",
            "densify_inactive_roadmaps",
            "add_inactive_entry_bridges",
        ):
            return "phase_c_inactive"
        if n in (
            "iterative_policy_shortcut",
            "improve_det_chain",
            "improve_det_mode",
            "improve_skill_mode",
            "straighten",
        ):
            return "policy_shortcut"
        if n in ("plan", "_expand", "_expand_connect", "_expand_kinodynamic"):
            return "phase_a_rrg"
    return "other"


def run_one(
    env_name: str,
    planner_kind: str,
    backend: str,
    seed: int,
    budget_s: float,
    n_exec: int = 100,
    profile: bool = False,
    extra_opts: dict | None = None,
):
    env = build_env(env_name, backend)
    # Cross-validate execution paths on untouched ground-truth RAI
    env_eval = build_env(env_name, "rai")

    random.seed(seed)
    np.random.seed(seed)
    eval_base_seed = 10000 + seed * 1000

    counts = Counter()
    total_ticks = 0

    def handler(signum, frame):
        nonlocal total_ticks
        total_ticks += 1
        names = []
        f = frame
        while f is not None:
            names.append(f.f_code.co_name)
            f = f.f_back
        counts[classify_stoch_frame(names)] += 1

    if profile:
        signal.signal(signal.SIGALRM, handler)
        signal.setitimer(signal.ITIMER_REAL, 0.01, 0.01)

    t0 = time.perf_counter()
    t_first = None
    v_start = float("inf")
    n_modes = 0
    executions = []
    history = []
    planning_ok = False

    try:
        if planner_kind == "conservative":
            cfg = RRTSkillsConservativeConfig(
                extension_strategy="connect",
                connect_target_policy="transition",
                connect_add_all_nodes=True,
                skill_expansion_strategy="kinodynamic",
                init_mode_sampling_type="frontier",
                use_rrt_star=True,
                try_informed_sampling=True,
                try_shortcutting=True,
                sync_shortcut_to_tree=True,
                shortcut_max_iters=500,
                shortcut_period_improve=100,
                inactive_max_vel=2.0,
                inactive_transition_source="random_tree",
                tube_rollouts=200,
                kinodynamic_steps=5,
            )
            if extra_opts:
                for k, v in extra_opts.items():
                    setattr(cfg, k, v)
            planner = RRTSkillsConservative(env, config=cfg)
            path, info = planner.plan(
                ptc=RuntimeTerminationCondition(budget_s), optimize=True
            )
            n_modes = len(planner.reached_modes)
            if path is not None and len(path) > 1:
                planning_ok = True
                times = info.get("times", [])
                costs = info.get("costs", [])
                t_first = float(times[0]) if times else (time.perf_counter() - t0)
                v_start = float(costs[-1]) if costs else float("inf")
                history = [
                    {"t": float(t), "cost": float(c)} for t, c in zip(times, costs)
                ]
        elif planner_kind in ("reactive", "reactive_fast", "reactive_10x"):
            first_batch = min(60.0, max(15.0, 0.08 * budget_s))
            if planner_kind == "reactive_fast":
                first_batch = min(8.0, max(1.5, 0.10 * budget_s))
            elif planner_kind == "reactive_10x":
                first_batch = min(8.0, max(2.5, 0.12 * budget_s))
            opts = {
                "inactive_k_max": 10,
                "inactive_max_vel": 2.0,
                "n_mc": 500,
                "decision_frequency": 10,
                "nature_state": "position_time",
                "rrg_inactive_transition_source": "random_tree",
                "bin_tol_floor": 0.1,
                "vi_max_iters": 100,
                "rrg_runtime": min(500.0, max(30.0, 0.5 * budget_s)),
                "first_batch_seconds": first_batch,
                "batch_seconds": 0.75 * first_batch,
                "absorb_seconds": min(90.0, max(15.0, 0.15 * budget_s)),
                "shortcut_modes_per_round": 8,
                "inactive_n_samples": 300 if planner_kind == "reactive_10x" else 500,
                "growth_shortcutting": True,
                "skill_epoch_distance_weight": 0.01,
            }
            if extra_opts:
                opts.update(extra_opts)
            roadmap_cfg, mdp_cfg, shortcut_cfg, batched_cfg = build_reactive_configs(
                opts, budget_s, "time", env
            )
            if planner_kind == "reactive_10x":
                roadmap_cfg.fast_phase_a_seed = True
                roadmap_cfg.fast_phase_a_n_seeds = 4
                roadmap_cfg.fast_phase_a_seed_seconds = min(4.0, 0.5 * first_batch)
                roadmap_cfg.fast_phase_a_rrg_burst = min(1.5, 0.25 * first_batch)
                mdp_cfg.use_numba_vi = True
                mdp_cfg.lazy_swept_edge_check = True
            deadline = time.time() + budget_s
            roadmap = ReactiveRoadmap(env, roadmap_cfg)
            mdp, sh_hist = batched_reactive_plan(
                roadmap, mdp_cfg, shortcut_cfg, batched_cfg, deadline=deadline
            )
            n_modes = len(roadmap.modes)
            v_start = float(mdp.get_start_cost_to_go())
            planning_ok = bool(np.isfinite(v_start))
            # Extract t_first from shortcut_history wall clock
            wall = 0.0
            for h in sh_hist:
                wall += float(h.get("improve_time", 0.0)) + float(h.get("solve_time", 0.0))
                v = float(h.get("V_start", float("inf")))
                t_val = float(h.get("wall_time", wall))
                history.append({"t": t_val, "cost": v})
                if t_first is None and np.isfinite(v):
                    t_first = t_val
            if t_first is None and planning_ok:
                t_first = time.perf_counter() - t0
        else:
            raise ValueError(f"Unknown planner_kind: {planner_kind}")
    finally:
        if profile:
            signal.setitimer(signal.ITIMER_REAL, 0.0)

    plan_elapsed = time.perf_counter() - t0

    # Evaluate stochastic realizations outside profiling timer, using pure ground-truth RAI
    # for collision checking so CoMotion plans are 100% RAI-verified!
    if planning_ok and n_exec > 0:
        saved_cc = getattr(env, "_collision_checker", None)
        try:
            env._collision_checker = None
            if planner_kind == "conservative":
                nominal = interpolate_path(path, 0.05, kind="euclidean")
                executions, _ = evaluate_open_loop(env, nominal, n_exec, eval_base_seed)
            else:
                executions, _ = evaluate_reactive_policy(env, mdp, n_exec, eval_base_seed)
        finally:
            env._collision_checker = saved_cc

    succ_costs = [e["cost"] for e in executions if e["success"] and e["cost"] is not None]
    exec_succ_pct = (100.0 * len(succ_costs) / len(executions)) if executions else 0.0
    c_med = float(np.median(succ_costs)) if succ_costs else None
    c_mean = float(np.mean(succ_costs)) if succ_costs else None
    fail_reasons = dict(
        Counter(e["break_reason"] for e in executions if not e["success"])
    )
    prof_pcts = (
        {k: round(100.0 * v / total_ticks, 1) for k, v in counts.most_common()}
        if total_ticks > 0
        else {}
    )

    return {
        "env": env_name,
        "planner": planner_kind,
        "backend": backend,
        "seed": seed,
        "budget_s": budget_s,
        "plan_elapsed_s": round(plan_elapsed, 3),
        "n_modes": n_modes,
        "planning_ok": planning_ok,
        "t_first": round(t_first, 3) if t_first is not None else None,
        "v_start": round(v_start, 3) if np.isfinite(v_start) else None,
        "n_exec": len(executions),
        "exec_succ_pct": round(exec_succ_pct, 1),
        "c_med": round(c_med, 3) if c_med is not None else None,
        "c_mean": round(c_mean, 3) if c_mean is not None else None,
        "fail_reasons": fail_reasons,
        "history": history,
        "profile_pcts": prof_pcts,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planners", nargs="+", default=["conservative", "reactive"])
    ap.add_argument("--backends", nargs="+", default=["rai"])
    ap.add_argument("--envs", nargs="+", default=PLANAR_ENVS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--budget", type=float, default=60.0)
    ap.add_argument("--n-exec", type=int, default=100)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--extra-opts", type=str, default="{}")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    extra_opts = json.loads(args.extra_opts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for env_name in args.envs:
        for planner_kind in args.planners:
            for backend in args.backends:
                for seed in args.seeds:
                    do_prof = args.profile and (seed == args.seeds[0])
                    res = run_one(
                        env_name,
                        planner_kind,
                        backend,
                        seed,
                        args.budget,
                        n_exec=args.n_exec,
                        profile=do_prof,
                        extra_opts=extra_opts,
                    )
                    results.append(res)
                    t1s = f"{res['t_first']:.2f}s" if res["t_first"] is not None else "FAIL"
                    cms = f"{res['c_med']:.2f}" if res["c_med"] is not None else "-"
                    pstr = f" prof={res['profile_pcts']}" if do_prof else ""
                    fstr = f" fails={res['fail_reasons']}" if res["fail_reasons"] else ""
                    print(
                        f"{env_name:44s} {planner_kind:13s} {backend:8s} s={seed} | "
                        f"modes={res['n_modes']:3d} t1={t1s:7s} exec={res['exec_succ_pct']:5.1f}% "
                        f"Cmed={cms:6s}{fstr}{pstr}",
                        flush=True,
                    )
                    args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
