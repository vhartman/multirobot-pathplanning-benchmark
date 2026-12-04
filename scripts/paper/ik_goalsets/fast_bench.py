"""Fast parallel GoalSet benchmark harness for rapid iteration on ik_goalsets.

Example:
    PYTHONPATH=src:scripts/paper /tmp/backend-blog-20261119/venv/bin/python \
        scripts/paper/ik_goalsets/fast_bench.py \
        --seconds 20 --seeds 2 3 4 --workers 10 \
        --variants baseline cpb_soft_005 cpb_soft_010 dp_soft_005 orig_single cpbbest_oracle
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BUNDLES = REPO_ROOT / "benchmarks/paper/ik_goalsets/bundles"
DEFAULT_PAPER_INPUTS = REPO_ROOT / "benchmarks/paper/inputs"
DEFAULT_PROTOCOL = REPO_ROOT / "benchmarks/paper/protocols/paper_fixed_sequence.json"

DEFAULT_SCENES = [
    "rai.spiral_tower_two",
    "rai.spiral_tower",
    "rai.three_robot_truss",
    "rai.cube_four",
    "rai.box_rearrangement",
]

# Preset variants: name -> (bundle_kind, cfg_overrides)
# bundle_kind: "multi" | "orig_single" | "cpbbest"
PRESETS: Dict[str, Tuple[str, Dict[str, Any]]] = {
    "orig_single": ("orig_single", {}),
    "cpbbest_oracle": ("cpbbest", {}),
    "baseline": ("multi", {"goal_set_prior": "none", "goal_set_lb_pruning": False}),
    "lb_prune_only": ("multi", {"goal_set_prior": "none", "goal_set_lb_pruning": True}),
    "cpb_soft_005": (
        "multi",
        {
            "goal_set_prior": "cpb_soft",
            "goal_set_prior_temp": 0.005,
            "goal_set_prior_min_uniform": 0.05,
            "goal_set_lb_pruning": True,
        },
    ),
    "cpb_soft_005_noprune": (
        "multi",
        {
            "goal_set_prior": "cpb_soft",
            "goal_set_prior_temp": 0.005,
            "goal_set_prior_min_uniform": 0.05,
            "goal_set_lb_pruning": False,
        },
    ),
    "cpb_soft_010": (
        "multi",
        {
            "goal_set_prior": "cpb_soft",
            "goal_set_prior_temp": 0.01,
            "goal_set_prior_min_uniform": 0.05,
            "goal_set_lb_pruning": True,
        },
    ),
    "cpb_soft_020": (
        "multi",
        {
            "goal_set_prior": "cpb_soft",
            "goal_set_prior_temp": 0.02,
            "goal_set_prior_min_uniform": 0.05,
            "goal_set_lb_pruning": True,
        },
    ),
    "dp_soft_005": (
        "multi",
        {
            "goal_set_prior": "dp_soft",
            "goal_set_prior_temp": 0.005,
            "goal_set_prior_min_uniform": 0.05,
            "goal_set_lb_pruning": True,
        },
    ),
    "r1_hybrid": (
        "multi",
        {
            "goal_set_prior": "cpb_soft",
            "goal_set_prior_temp": 0.005,
            "goal_set_prior_min_uniform": 0.05,
            "goal_set_prior_arm_weight": 0.25,
            "goal_set_lb_pruning": True,
        },
    ),
    "r1_entry": (
        "multi",
        {
            "goal_set_prior": "cpb_soft",
            "goal_set_prior_temp": 0.005,
            "goal_set_prior_min_uniform": 0.05,
            "goal_set_prior_arm_weight": 0.25,
            "goal_set_entry_conditioned": True,
            "goal_set_lb_pruning": True,
        },
    ),
    "r2_focus_bridge": (
        "multi",
        {
            "goal_set_prior": "cpb_soft",
            "goal_set_prior_temp": 0.005,
            "goal_set_prior_min_uniform": 0.05,
            "goal_set_prior_arm_weight": 0.25,
            "goal_set_entry_conditioned": True,
            "goal_set_lb_pruning": True,
            "goal_set_focus_prob": 0.25,
            "goal_set_orphan_bridge": True,
            "goal_set_bridge_polish": 0,
        },
    ),
    "r2_focus_bridge_pol": (
        "multi",
        {
            "goal_set_prior": "cpb_soft",
            "goal_set_prior_temp": 0.005,
            "goal_set_prior_min_uniform": 0.05,
            "goal_set_prior_arm_weight": 0.25,
            "goal_set_entry_conditioned": True,
            "goal_set_lb_pruning": True,
            "goal_set_focus_prob": 0.25,
            "goal_set_orphan_bridge": True,
            "goal_set_bridge_polish": 40,
        },
    ),
    "r2_noprior_bridge": (
        "multi",
        {
            "goal_set_prior": "none",
            "goal_set_lb_pruning": True,
            "goal_set_focus_prob": 0.35,
            "goal_set_orphan_bridge": True,
            "goal_set_bridge_polish": 40,
        },
    ),
}


def _assignment(path, base, goalsets, robot_of) -> Dict[int, int]:
    out: Dict[int, int] = {}
    for left, right in zip(path, path[1:]):
        if left.mode == right.mode:
            continue
        q = left.q.state()
        for ta, tb in zip(left.mode.task_ids, right.mode.task_ids):
            if ta == tb or int(ta) in out:
                continue
            tid = int(ta)
            idx = np.concatenate([base.robot_idx[r] for r in robot_of[tid]])
            d = [float(np.max(np.abs(q[idx] - g))) for g in goalsets[tid]]
            out[tid] = int(np.argmin(d))
    return out


def _run_one(job: Dict[str, Any]) -> Dict[str, Any]:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    src_dir = str(REPO_ROOT / "src")
    paper_dir = str(REPO_ROOT / "scripts/paper")
    for p in (src_dir, paper_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    import robotic as ry
    from frozen_inputs import build_env, convert_env
    from multi_robot_multi_goal_planning.planners import (
        BaseRRTConfig,
        BidirectionalRRTstar,
    )
    from multi_robot_multi_goal_planning.planners.goal_set_bounds import GoalSetBounds
    from multi_robot_multi_goal_planning.planners.termination_conditions import (
        RuntimeTerminationCondition,
    )

    ry.params_add({"disableGui": True})

    scene_base = job["scene"]
    variant = job["variant"]
    bundle_kind = job["bundle_kind"]
    overrides = job["overrides"]
    seed = int(job["seed"])
    seconds = float(job["seconds"])
    backend = job["backend"]
    warmup_s = float(job["warmup_s"])
    protocol = json.loads(Path(job["protocol"]).read_text())

    source_seed = next(
        (s["source_seed"] for s in protocol["scenes"] if s["scene"] == scene_base), 0
    )
    cfg = BaseRRTConfig(**(protocol["planner_config"] | overrides))

    if bundle_kind == "orig_single":
        inputs_dir = Path(job["paper_inputs"])
        bundle_name = scene_base
    elif bundle_kind == "cpbbest":
        inputs_dir = Path(job["bundles"])
        bundle_name = f"{scene_base}_cpbbest_ik"
    else:
        inputs_dir = Path(job["bundles"])
        bundle_name = f"{scene_base}_multi_ik"

    random.seed(source_seed)
    np.random.seed(source_seed)
    base, manifest = build_env(inputs_dir, bundle_name)
    env = convert_env(base, backend, manifest)

    # For assignment & CPB reporting, always load the multi_ik goalsets
    multi_meta = json.loads(
        (Path(job["bundles"]) / f"{scene_base}_multi_ik" / "problem.json").read_text()
    )
    goalsets = {
        k: [
            np.asarray(g, dtype=float)
            for g in (t["goal"] if t["goal_type"] == "GoalSet" else [t["goal"]])
        ]
        for k, t in enumerate(multi_meta["tasks"])
    }
    robot_of = {k: list(t["robots"]) for k, t in enumerate(multi_meta["tasks"])}

    # Build a CPB evaluator on the multi_ik base if needed
    gsb_eval = GoalSetBounds.from_env(base, prior_mode="none")

    if warmup_s > 0:
        warm = convert_env(base, backend, manifest)
        random.seed(991)
        np.random.seed(991)
        try:
            BidirectionalRRTstar(warm, copy.deepcopy(cfg)).plan(
                RuntimeTerminationCondition(warmup_s), optimize=True
            )
        except Exception:
            pass
        del warm
        gc.collect()

    random.seed(seed)
    np.random.seed(seed)
    if hasattr(env, "_make_uniform_sampler"):
        env._uniform_sampler = env._make_uniform_sampler()

    history: List[Dict[str, Any]] = []
    last_path = []
    t0 = time.perf_counter()

    class TrackedBiRRT(BidirectionalRRTstar):
        def save_tree_data(self):
            pass

        def update_results_tracking(self, cost, path):
            nonlocal last_path
            super().update_results_tracking(cost, path)
            el = time.perf_counter() - t0
            if (
                path
                and self.env.is_terminal_mode(path[-1].mode)
                and np.isfinite(cost)
            ):
                if not history or cost < history[-1]["cost"] - 1e-12:
                    asg = _assignment(path, base, goalsets, robot_of)
                    last_path = list(path)
                    history.append(
                        dict(
                            t=round(el, 3),
                            cost=float(cost),
                            asg=asg,
                        )
                    )

    planner = TrackedBiRRT(env, cfg)
    prior_ms = (
        round(1000.0 * planner.goal_set_bounds.compute_time_s, 1)
        if planner.goal_set_bounds is not None
        else 0.0
    )
    remaining = max(0.05, seconds - (time.perf_counter() - t0))
    error = None
    try:
        planner.plan(RuntimeTerminationCondition(remaining), optimize=True)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"

    switches = 0
    if len(history) >= 2:
        prev_asg = history[0]["asg"]
        for entry in history[1:]:
            if entry["asg"] != prev_asg:
                switches += 1
                prev_asg = entry["asg"]

    first_cost = history[0]["cost"] if history else None
    first_t = history[0]["t"] if history else None
    final_cost = history[-1]["cost"] if history else None
    first_cpb = (
        round(gsb_eval.cpb(history[0]["asg"]), 2)
        if (history and gsb_eval is not None)
        else None
    )
    final_cpb = (
        round(gsb_eval.cpb(history[-1]["asg"]), 2)
        if (history and gsb_eval is not None)
        else None
    )
    final_non_orig = (
        sum(1 for v in history[-1]["asg"].values() if v != 0) if history else None
    )

    valid_final = None
    if last_path:
        ok = bool(env.done(last_path[-1].q, last_path[-1].mode))
        for st in last_path:
            if not env.is_collision_free(st.q, st.mode):
                ok = False
                break
        if ok:
            for left, right in zip(last_path, last_path[1:]):
                if left.mode != right.mode:
                    if not (
                        env.is_collision_free(left.q, right.mode)
                        and env.is_transition(left.q, left.mode)
                    ):
                        ok = False
                        break
                if not env.is_edge_collision_free(left.q, right.q, right.mode):
                    ok = False
                    break
        valid_final = ok
        if not ok and error is None:
            error = "INVALID_FINAL_PATH"

    return dict(
        scene=scene_base,
        variant=variant,
        seed=seed,
        solved=bool(history),
        valid_final=valid_final,
        first_cost=first_cost,
        first_t=first_t,
        final_cost=final_cost,
        first_cpb=first_cpb,
        final_cpb=final_cpb,
        switches=switches,
        improvements=len(history),
        final_non_orig=final_non_orig,
        prior_ms=prior_ms,
        error=error,
        history=[dict(t=h["t"], cost=round(h["cost"], 4)) for h in history],
    )


def _parse_variant(spec: str) -> Tuple[str, str, Dict[str, Any]]:
    if spec in PRESETS:
        kind, ov = PRESETS[spec]
        return spec, kind, dict(ov)
    # Custom format: name:json_dict
    if ":" in spec:
        name, raw = spec.split(":", 1)
        return name, "multi", json.loads(raw)
    raise ValueError(f"Unknown variant {spec!r}. Presets: {sorted(PRESETS)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=DEFAULT_SCENES)
    ap.add_argument(
        "--variants",
        nargs="+",
        default=["orig_single", "baseline", "cpb_soft_005", "cpbbest_oracle"],
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=[2, 3, 4])
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--warmup-s", type=float, default=0.5)
    ap.add_argument("--backend", default="comotion")
    ap.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 4))
    ap.add_argument("--bundles", type=Path, default=DEFAULT_BUNDLES)
    ap.add_argument("--paper-inputs", type=Path, default=DEFAULT_PAPER_INPUTS)
    ap.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    parsed_variants = [_parse_variant(v) for v in args.variants]
    jobs = []
    for scene in args.scenes:
        for vname, kind, ov in parsed_variants:
            for seed in args.seeds:
                jobs.append(
                    dict(
                        scene=scene,
                        variant=vname,
                        bundle_kind=kind,
                        overrides=ov,
                        seed=seed,
                        seconds=args.seconds,
                        warmup_s=args.warmup_s,
                        backend=args.backend,
                        bundles=str(args.bundles),
                        paper_inputs=str(args.paper_inputs),
                        protocol=str(args.protocol),
                    )
                )

    t_wall0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    print(
        f"Running {len(jobs)} jobs ({len(args.scenes)} scenes x {len(parsed_variants)} variants x {len(args.seeds)} seeds) "
        f"@ {args.seconds:.0f}s on {args.workers} workers...",
        flush=True,
    )
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(_run_one, jobs):
            results.append(r)
            if r["error"]:
                print(
                    f"  ERR {r['scene']} {r['variant']} s{r['seed']}: {r['error']}",
                    flush=True,
                )

    wall = time.perf_counter() - t_wall0
    print(f"Done in {wall:.1f}s wall time.\n")

    # Summary table
    header = (
        "| Scene | Variant | Solved | First cost @ t | Final med (min–max) | "
        "1st->Fin CPB | Switches | Prior ms |"
    )
    sep = "| --- | --- | --- | --- | --- | --- | --- | --- |"
    print(header)
    print(sep)
    for scene in args.scenes:
        for vname, _, _ in parsed_variants:
            rows = [r for r in results if r["scene"] == scene and r["variant"] == vname]
            sol = [r for r in rows if r["solved"]]
            n_sol = f"{len(sol)}/{len(rows)}"
            if not sol:
                print(f"| {scene} | {vname} | {n_sol} | - | - | - | - | - |")
                continue
            fc = float(np.median([r["first_cost"] for r in sol]))
            ft = float(np.median([r["first_t"] for r in sol]))
            fins = [r["final_cost"] for r in sol]
            f_med, f_lo, f_hi = float(np.median(fins)), min(fins), max(fins)
            cpb1 = [r["first_cpb"] for r in sol if r["first_cpb"] is not None]
            cpbf = [r["final_cpb"] for r in sol if r["final_cpb"] is not None]
            cpb_str = (
                f"{np.median(cpb1):.2f} -> {np.median(cpbf):.2f}"
                if (cpb1 and cpbf)
                else "-"
            )
            sw = float(np.median([r["switches"] for r in sol]))
            pm = float(np.median([r["prior_ms"] for r in sol]))
            print(
                f"| {scene} | {vname} | {n_sol} | {fc:.2f} @ {ft:.1f}s | "
                f"**{f_med:.2f}** ({f_lo:.2f}–{f_hi:.2f}) | {cpb_str} | {sw:.1f} | {pm:.1f} |"
            )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(args=vars(args), wall_s=wall, results=results), default=str, indent=2))
        print(f"\nSaved raw results to {args.out}")


if __name__ == "__main__":
    main()
