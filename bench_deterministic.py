"""Deterministic skill planning benchmark & stack-sampled profiler."""
from __future__ import annotations

import argparse
import json
import os
import random
import signal
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np

from multi_robot_multi_goal_planning.problems import get_env_by_name
from multi_robot_multi_goal_planning.planners.rrt_skills import (
    RRTSkills,
    RRTSkillsConfig,
)
from multi_robot_multi_goal_planning.planners.composite_prm_planner import (
    CompositePRM,
    CompositePRMConfig,
)
from multi_robot_multi_goal_planning.planners.prioritized_planner import (
    PrioritizedPlanner,
    PrioritizedPlannerConfig,
)
from multi_robot_multi_goal_planning.planners.termination_conditions import (
    RuntimeTerminationCondition,
)

ENVS = [
    "rai.multi_agent_bin_picking",
    "rai.multi_agent_bin_packing",
    "rai.dual_arm_transport",
    "rai.skill_handover",
]


def build_env(name: str, backend: str = "rai"):
    for attempt in range(10):
        random.seed(attempt)
        np.random.seed(attempt)
        try:
            env = get_env_by_name(name)
        except TypeError:
            if attempt == 9:
                raise
            continue
        # For rai.skill_handover, verify KOMO didn't produce a self-colliding
        # deterministic RelativePoseReaching skill from its SingleGoal initiation.
        if name == "rai.skill_handover":
            from multi_robot_multi_goal_planning.planners.birrt_skills import BiRRTSkills, BiRRTSkillsConfig
            chk = BiRRTSkills(env, BiRRTSkillsConfig())
            m0 = env.get_start_mode()
            # Mode [2, 2] starts from pre_handover SingleGoal (task 1)
            t1_goal = env.tasks[1].goal.sample(m0)
            m1 = env.get_next_modes(env.get_start_pos().from_flat(
                np.concatenate([env.tasks[0].goal.sample(m0), env.get_start_pos().state()[6:]])
            ), m0)
            ok_handover = True
            if m1:
                m2 = env.get_next_modes(env.get_start_pos().from_flat(t1_goal), m1[0])
                if m2:
                    arr, _ = chk._rollout_deterministic_skill_cached(m2[0], env.tasks[2], t1_goal)
                    if not np.all(env.batch_is_collision_free(arr, m2[0])):
                        ok_handover = False
            if not ok_handover and attempt < 9:
                continue
        break
    env.cost_metric = "euclidean"
    env.cost_reduction = "max"
    if backend == "comotion":
        sharp = "stacking" in name
        env.set_collision_backend("comotion", sharp_boxes=sharp)
    return env


def make_planner(planner_name: str, env):
    if planner_name == "rrt_skills":
        cfg = RRTSkillsConfig(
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
        )
        return RRTSkills(env, cfg)
    elif planner_name == "prm":
        cfg = CompositePRMConfig(
            skill_lane_strategy="incremental_frozen_lane",
            try_informed_sampling=True,
            try_shortcutting=True,
        )
        return CompositePRM(env, cfg)
    elif planner_name == "pp":
        cfg = PrioritizedPlannerConfig()
        return PrioritizedPlanner(env, cfg)
    elif planner_name == "bi_rrt_skills":
        from multi_robot_multi_goal_planning.planners.birrt_skills import (
            BiRRTSkills,
            BiRRTSkillsConfig,
        )
        return BiRRTSkills(env, BiRRTSkillsConfig())
    else:
        raise ValueError(f"Unknown planner: {planner_name}")


def classify_frame(names: list[str]) -> str:
    for n in names:
        if n in (
            "is_collision_free",
            "is_collision_free_np",
            "is_edge_collision_free",
            "is_collision_free_for_robot",
            "is_path_collision_free",
            "batch_is_collision_free",
            "batch_is_edge_collision_free",
            "valid",
            "edge_valid",
            "batch_valid",
            "batch_edge_valid",
        ):
            return "collision"
        if n in (
            "step",
            "done",
            "rollout",
            "_step_active_skill",
            "_is_skill_done",
            "_expand_kinodynamic",
            "_expand_single_step",
            "_skill_rollout",
        ):
            return "skill_rollout"
        if n in (
            "generate_samples",
            "generate_transitions",
            "_sample_informed",
            "_sample_transition_config",
            "sample_config_uniform_in_limits",
            "sample_mode",
        ):
            return "sampling"
        if n in (
            "robot_mode_shortcut",
            "_shortcut",
            "_sync_shortcut_to_tree",
            "remove_interpolated_nodes",
            "shortcut_path",
            "space_time_shortcut",
        ):
            return "shortcutting"
        if n in ("get_nearest", "_find_best_parent", "_rewire", "batch_config_dist", "batch_config_cost"):
            return "nn_rewire"
        if n in ("set_to_mode", "get_scenegraph_info_for_mode", "get_next_modes"):
            return "mode_sg"
    return "other"


def run_one(env_name: str, planner_name: str, backend: str, seed: int, budget_s: float, profile: bool = False):
    env = build_env(env_name, backend)

    random.seed(seed)
    np.random.seed(seed)
    planner = make_planner(planner_name, env)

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
        counts[classify_frame(names)] += 1

    if profile:
        signal.signal(signal.SIGALRM, handler)
        signal.setitimer(signal.ITIMER_REAL, 0.01, 0.01)

    t0 = time.perf_counter()
    try:
        path, info = planner.plan(
            ptc=RuntimeTerminationCondition(budget_s), optimize=True
        )
    finally:
        if profile:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
    elapsed = time.perf_counter() - t0

    solved = bool(path is not None and len(path) > 1)
    valid = False
    if solved:
        # Validate on pure RAI (ground truth) with exact same scene/keyframes
        saved_checker = getattr(env, "_collision_checker", None)
        env._collision_checker = None
        try:
            valid = bool(env.is_valid_plan(path))
        finally:
            env._collision_checker = saved_checker

    times = [float(x) for x in info.get("times", [])] if info else []
    costs = [float(x) for x in info.get("costs", [])] if info else []
    t1 = times[0] if times else None
    c0 = costs[0] if costs else None
    cf = costs[-1] if costs else None

    prof_pcts = (
        {k: round(100.0 * v / total_ticks, 1) for k, v in counts.most_common()}
        if total_ticks > 0
        else {}
    )
    return {
        "env": env_name,
        "planner": planner_name,
        "backend": backend,
        "seed": seed,
        "budget_s": budget_s,
        "elapsed_s": round(elapsed, 3),
        "solved": solved,
        "valid": valid,
        "t1": round(t1, 4) if t1 is not None else None,
        "c0": round(c0, 4) if c0 is not None else None,
        "cf": round(cf, 4) if cf is not None else None,
        "times": times,
        "costs": costs,
        "profile_pcts": prof_pcts,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planners", nargs="+", default=["rrt_skills"])
    ap.add_argument("--backends", nargs="+", default=["rai", "comotion"])
    ap.add_argument("--envs", nargs="+", default=ENVS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--budget", type=float, default=30.0)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for env_name in args.envs:
        for planner_name in args.planners:
            for backend in args.backends:
                for seed in args.seeds:
                    do_prof = args.profile and (seed == args.seeds[0])
                    res = run_one(env_name, planner_name, backend, seed, args.budget, profile=do_prof)
                    results.append(res)
                    t1s = f"{res['t1']:.2f}s" if res["t1"] is not None else "UNSOLVED"
                    cfs = f"{res['cf']:.2f}" if res["cf"] is not None else "-"
                    pstr = f" prof={res['profile_pcts']}" if do_prof else ""
                    print(
                        f"{env_name:28s} {planner_name:13s} {backend:8s} s={seed} | "
                        f"t1={t1s:8s} cf={cfs:6s} valid={res['valid']}{pstr}",
                        flush=True,
                    )
                    args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
