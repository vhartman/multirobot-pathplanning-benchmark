import time
from dataclasses import dataclass, replace

import numpy as np
from typing import Dict, List, Optional, Tuple

from .policy_shortcut import PolicyShortcutConfig, iterative_policy_shortcut
from .reactive_mdp import ReactiveMDP, ReactiveMDPConfig
from .rrt_skills_reactive import ReactiveRoadmap

@dataclass
class BatchedConfig:
    first_batch_seconds: float = 90.0
    batch_seconds: float = 60.0
    keep_batching_after_coverage: bool = True
    patience: int = 3
    min_absorb_headroom: float = 1.25
    absorb_seconds: float = 45.0
    stop_at_first_solution: bool = True
    growth_shortcutting: bool = True
    exact_planar_edges: bool = True
    inactive_batch_fraction: float = 0.25
    expand_early_modes: bool = True
    expand_early_seconds: float = 2.5
    expand_early_max_batches: int = 3

def prepare_batched_mdp_config(env, config: Optional[ReactiveMDPConfig],
                               cfg: BatchedConfig) -> ReactiveMDPConfig:
    """
    Resolve the environment-dependent safety defaults used by the batched driver
    """
    config = config or ReactiveMDPConfig()
    dims = getattr(env, "robot_dims", {})
    planar = bool(dims) and max(dims.values()) <= 2
    if cfg.exact_planar_edges and planar:
        return replace(
            config,
            det_edge_validation="solve",
            validate_exit_edges=True,
            exit_repair_rounds=max(64, config.exit_repair_rounds),
        )
    # 3D environments benefit significantly from lazy policy-only exit repair (fast via incremental VI)
    return replace(
        config,
        validate_exit_edges=True,
        exit_repair_rounds=max(24, config.exit_repair_rounds),
    )

def batched_reactive_plan(
    roadmap: ReactiveRoadmap,
    mdp_config: Optional[ReactiveMDPConfig] = None,
    shortcut_config: Optional[PolicyShortcutConfig] = None,
    cfg: Optional[BatchedConfig] = None,
    deadline: Optional[float] = None,
) -> Tuple[ReactiveMDP, List[Dict]]:
    """
    Grow the roadmap and the policy together until `deadline`. Returns (final MDP, history)
    """
    cfg = cfg or BatchedConfig()
    mdp_config = prepare_batched_mdp_config(roadmap.env, mdp_config, cfg)
    roadmap.config.build_shortcut = bool(cfg.growth_shortcutting)
    history: List[Dict] = []
    mdp: Optional[ReactiveMDP] = None
    flat = batch = 0
    absorb = 0.0
    last_solve = 0.0
    best_v = float("inf")

    def left() -> float:
        return float("inf") if deadline is None else deadline - time.time()

    while True:

        if left() <= 0:
            break
        covered = mdp is not None
        if covered and not cfg.keep_batching_after_coverage:
            break
        if flat >= cfg.patience:
            break

        seconds = cfg.first_batch_seconds if batch == 0 else cfg.batch_seconds
        # Decouple cold absorb/shortcut time from required solve headroom so later batches can run
        headroom = min(absorb, max(2.0 * last_solve, 4.0)) if batch > 0 else 0.0
        seconds = min(seconds, max(0.0, left() - cfg.min_absorb_headroom * headroom))
        if seconds <= 0:
            break

        t0 = time.time()
        added = roadmap.grow(
            seconds,
            stop_at_first_solution=(batch == 0 and cfg.stop_at_first_solution),
            inactive_fraction=cfg.inactive_batch_fraction,
        )
        grow_time = time.time() - t0
        prev_v = best_v
        t1 = time.time()
        batch_deadline = t1 + cfg.absorb_seconds

        if deadline is not None:
            batch_deadline = min(batch_deadline, deadline)

        mdp, rounds = iterative_policy_shortcut(
            roadmap, mdp_config, shortcut_config,
            deadline=batch_deadline, previous=mdp)

        # Demand-driven LAO* missing-branch bridge: bridge any undiscovered stochastic
        # ExitBranch — both when V(start)=inf AND on any on-policy concurrent skill mode
        # whose rare exit order wasn't explored yet (prevents execution-time unmodelled exits!).
        if hasattr(roadmap, "bridge_missing_branches") and left() > 1.0:
            if not np.isfinite(mdp.get_start_cost_to_go()):
                n_br = roadmap.bridge_missing_branches(mdp, deadline=batch_deadline)
            else:
                env_m = mdp.policy_reachable_modes()
                conc_m = [m for m in env_m if m in roadmap.joint_nature_sets]
                n_br = (
                    roadmap.bridge_missing_branches(
                        mdp, deadline=min(batch_deadline, time.time() + 1.5), target_modes=conc_m
                    )
                    if conc_m
                    else 0
                )
            if n_br > 0:
                mdp, rounds2 = iterative_policy_shortcut(
                    roadmap, mdp_config, shortcut_config,
                    deadline=batch_deadline, previous=mdp)
                rounds.extend(rounds2)

        # Demand-driven LAO* early-mode expansion: expand unmodelled early-goal / concurrent
        # skill successor modes on the optimal policy envelope so inactive robots can finish
        # their task and transition seamlessly during retries / long skill branches instead of
        # freezing outside their goal.
        if (
            cfg.expand_early_modes
            and batch < int(cfg.expand_early_max_batches)
            and hasattr(roadmap, "expand_early_skill_modes")
            and left() > 2.0
        ):
            early_dl = min(batch_deadline, time.time() + float(cfg.expand_early_seconds))
            n_early = 0
            if hasattr(roadmap, "expand_stalled_dag_modes") and time.time() < early_dl:
                n_early += roadmap.expand_stalled_dag_modes(mdp, deadline=early_dl)
            if time.time() < early_dl:
                n_early += roadmap.expand_early_skill_modes(mdp, deadline=early_dl)
            if n_early > 0 and left() > 1.0:
                mdp, rounds_e = iterative_policy_shortcut(
                    roadmap, mdp_config, shortcut_config,
                    deadline=batch_deadline, previous=mdp)
                rounds.extend(rounds_e)

        absorb = time.time() - t1
        last_solve = float(rounds[-1].get("solve_time", 0.0)) if rounds else 0.0
        v = mdp.get_start_cost_to_go()
        grow_v = float(rounds[0].get("V_start", v)) if rounds else v
        grow_helped = bool(np.isfinite(prev_v) and grow_v < prev_v * (1.0 - 1e-4))
        productive = bool(added["modes"] or added.get("inactive", 0)) or grow_helped
        flat = 0 if productive else flat + 1
        best_v = min(best_v, v)

        if rounds:
            rounds[0] = dict(rounds[0])
            rounds[0]["solve_time"] = float(rounds[0].get("solve_time", 0.0)) + grow_time
            history.extend(rounds)
        batch += 1

    if mdp is None:

        raise RuntimeError("batched planner absorbed no batch before the deadline; "
                           "first_batch_seconds is larger than the budget")

    if left() > 2.0 * last_solve:
        mdp, rounds = iterative_policy_shortcut(
            roadmap, mdp_config, shortcut_config,
            deadline=deadline, previous=mdp)
        history.extend(rounds)

    return mdp, history
