#!/usr/bin/env python3
"""Benchmark parallel experiment concurrency and per-worker slowdown.

Freezes the target environment once (or loads an existing snapshot JSON),
spawns N independent worker processes with a synchronized start barrier, and
measures per-worker performance across worker counts (default: 1,2,4,6,8,10)
for fixed-time planning runs.

Outputs plot-ready CSV/JSON summaries, an optional matplotlib plot, and a
compact slowdown summary on initial solution time (and iteration throughput).

Examples:
    python scripts/benchmark_parallel_workers.py --env rai.box_stacking --max-time 10
    python scripts/benchmark_parallel_workers.py --env rai.box_stacking --backend comotion \\
        --workers 1,2,4,6,8,10 --max-time 15 --out-dir out/parallel_bench
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime
import io
import json
import multiprocessing as mp
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from multi_robot_multi_goal_planning.planners.termination_conditions import (
    RuntimeTerminationCondition,
)


class CountingRuntimeTerminationCondition(RuntimeTerminationCondition):
    """Runtime termination condition that records iteration counts across planners."""

    def __init__(self, max_runtime_in_s: float):
        super().__init__(max_runtime_in_s)
        self.calls: int = 0
        self.last_iter: Optional[int] = None

    def should_terminate(
        self, current_iterations: int | None = None, current_time: float | None = None
    ) -> bool:
        self.calls += 1
        if current_iterations is not None:
            self.last_iter = int(current_iterations)
        return super().should_terminate(current_iterations, current_time)


def _get_machine_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count(),
        "physical_cores": None,
        "cpu_model": platform.processor() or None,
        "ram_gb": None,
    }
    try:
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
        sockets = 1
        cores_per_socket = None
        for line in out.splitlines():
            if ":" not in line:
                continue
            k, v = [part.strip() for part in line.split(":", 1)]
            if k == "Model name":
                info["cpu_model"] = v
            elif k == "Core(s) per socket":
                cores_per_socket = int(v)
            elif k == "Socket(s)":
                sockets = int(v)
        if cores_per_socket is not None:
            info["physical_cores"] = cores_per_socket * sockets
    except Exception:
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    info["ram_gb"] = round(kb / (1024 * 1024), 1)
                    break
    except Exception:
        pass
    return info


def _build_planner(planner_name: str, env, distance_metric: str):
    if planner_name == "birrt_star":
        from multi_robot_multi_goal_planning.planners.planner_birrtstar import (
            BaseRRTConfig,
            BidirectionalRRTstar,
        )

        cfg = BaseRRTConfig(distance_metric=distance_metric)
        return BidirectionalRRTstar(env, config=cfg)
    if planner_name == "rrt_star":
        from multi_robot_multi_goal_planning.planners.planner_rrtstar import (
            BaseRRTConfig,
            RRTstar,
        )

        cfg = BaseRRTConfig(distance_metric=distance_metric)
        return RRTstar(env, config=cfg)
    if planner_name == "aitstar":
        from multi_robot_multi_goal_planning.planners.planner_aitstar import (
            AITstar,
            BaseITConfig,
        )

        cfg = BaseITConfig(distance_metric=distance_metric)
        return AITstar(env, config=cfg)
    if planner_name == "eitstar":
        from multi_robot_multi_goal_planning.planners.planner_eitstar import (
            BaseITConfig,
            EITstar,
        )

        cfg = BaseITConfig(distance_metric=distance_metric)
        return EITstar(env, config=cfg)
    if planner_name == "composite_prm":
        from multi_robot_multi_goal_planning.planners.composite_prm_planner import (
            CompositePRM,
            CompositePRMConfig,
        )

        cfg = CompositePRMConfig(distance_metric=distance_metric)
        return CompositePRM(env, config=cfg)
    raise ValueError(f"Unsupported planner: {planner_name}")


def _worker_main(
    worker_idx: int,
    n_workers: int,
    repeat_idx: int,
    snapshot_path: str,
    backend: Optional[str],
    planner_name: str,
    distance_metric: str,
    max_time: float,
    warmup_s: float,
    optimize: bool,
    worker_seed: int,
    pin_core: Optional[int],
    single_thread: bool,
    verbose: bool,
    barrier,
    result_queue,
):
    if single_thread:
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["NUMEXPR_NUM_THREADS"] = "1"
        os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

    if pin_core is not None and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {pin_core})
        except OSError:
            pass

    try:
        from multi_robot_multi_goal_planning.problems.core.registry import (
            get_env_by_name,
        )

        stdout_ctx = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
        with stdout_ctx:
            if warmup_s > 0.0:
                warmup_env = get_env_by_name(snapshot_path, backend=backend)
                np.random.seed(worker_seed + 99991)
                random.seed(worker_seed + 99991)
                warmup_planner = _build_planner(planner_name, warmup_env, distance_metric)
                warmup_planner.plan(
                    ptc=RuntimeTerminationCondition(warmup_s),
                    optimize=True,
                )
                del warmup_planner, warmup_env

            t_load_0 = time.perf_counter()
            env = get_env_by_name(snapshot_path, backend=backend)
            load_time_s = time.perf_counter() - t_load_0

        # Synchronize all N workers so the timed run has full N-way overlap.
        barrier.wait()

        with stdout_ctx:
            np.random.seed(worker_seed)
            random.seed(worker_seed)
            planner = _build_planner(planner_name, env, distance_metric)
            ptc = CountingRuntimeTerminationCondition(max_time)

            cpu_0 = time.process_time()
            wall_0 = time.perf_counter()
            path, info = planner.plan(ptc=ptc, optimize=optimize)
            wall_time_s = time.perf_counter() - wall_0
            cpu_time_s = time.process_time() - cpu_0

        times = [float(t) for t in (info.get("times") or [])]
        costs = [float(c) for c in (info.get("costs") or [])]
        solved = path is not None and len(times) > 0
        t_init_s = times[0] if times else None
        initial_cost = costs[0] if costs else None
        final_cost = costs[-1] if costs else None
        iterations = ptc.last_iter if ptc.last_iter is not None else ptc.calls
        iters_per_s = float(iterations) / wall_time_s if wall_time_s > 0 else 0.0
        cpu_util = cpu_time_s / wall_time_s if wall_time_s > 0 else 0.0

        result_queue.put(
            {
                "ok": True,
                "workers": n_workers,
                "repeat": repeat_idx,
                "worker_idx": worker_idx,
                "seed": worker_seed,
                "pin_core": pin_core,
                "load_time_s": load_time_s,
                "wall_time_s": wall_time_s,
                "cpu_time_s": cpu_time_s,
                "cpu_util": cpu_util,
                "solved": solved,
                "t_init_s": t_init_s,
                "initial_cost": initial_cost,
                "final_cost": final_cost,
                "num_improvements": len(times),
                "iterations": int(iterations),
                "iters_per_s": iters_per_s,
                "cost_curve": [[t, c] for t, c in zip(times, costs)],
            }
        )
    except Exception as exc:
        try:
            barrier.abort()
        except Exception:
            pass
        result_queue.put(
            {
                "ok": False,
                "workers": n_workers,
                "repeat": repeat_idx,
                "worker_idx": worker_idx,
                "seed": worker_seed,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )


def _run_batch(
    n_workers: int,
    repeat_idx: int,
    snapshot_path: str,
    backend: Optional[str],
    planner_name: str,
    distance_metric: str,
    max_time: float,
    warmup_s: float,
    optimize: bool,
    base_seed: int,
    distinct_seeds: bool,
    pin_cores: bool,
    single_thread: bool,
    verbose: bool,
) -> List[Dict[str, Any]]:
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(n_workers)
    queue = ctx.Queue()

    avail_cpus: List[int] = []
    if pin_cores and hasattr(os, "sched_getaffinity"):
        avail_cpus = sorted(os.sched_getaffinity(0))

    procs = []
    for w in range(n_workers):
        worker_seed = (base_seed + w) if distinct_seeds else base_seed
        pin_core = avail_cpus[w % len(avail_cpus)] if avail_cpus else None
        p = ctx.Process(
            target=_worker_main,
            args=(
                w,
                n_workers,
                repeat_idx,
                snapshot_path,
                backend,
                planner_name,
                distance_metric,
                max_time,
                warmup_s,
                optimize,
                worker_seed,
                pin_core,
                single_thread,
                verbose,
                barrier,
                queue,
            ),
        )
        p.start()
        procs.append(p)

    records: List[Dict[str, Any]] = []
    for _ in range(n_workers):
        records.append(queue.get())

    for p in procs:
        p.join()

    records.sort(key=lambda r: r["worker_idx"])
    errors = [r for r in records if not r.get("ok")]
    if errors:
        raise RuntimeError(
            f"Worker failure at workers={n_workers}, repeat={repeat_idx}: {errors[0]['error']}"
        )
    return records


def _safe_median(vals: List[float]) -> Optional[float]:
    return statistics.median(vals) if vals else None


def _safe_mean(vals: List[float]) -> Optional[float]:
    return statistics.fmean(vals) if vals else None


def _safe_std(vals: List[float]) -> Optional[float]:
    return statistics.stdev(vals) if len(vals) >= 2 else (0.0 if len(vals) == 1 else None)


def _summarize(worker_counts: List[int], all_runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    baseline_w = 1 if 1 in worker_counts else worker_counts[0]
    by_w: Dict[int, List[Dict[str, Any]]] = {w: [] for w in worker_counts}
    for r in all_runs:
        by_w[r["workers"]].append(r)

    # Per-repeat baseline lookup for paired slowdown calculation when seeds match
    base_t_init_by_repeat: Dict[int, float] = {}
    base_ips_by_repeat: Dict[int, float] = {}
    for r in by_w[baseline_w]:
        if r["t_init_s"] is not None:
            base_t_init_by_repeat[r["repeat"]] = r["t_init_s"]
        if r["iters_per_s"] > 0:
            base_ips_by_repeat[r["repeat"]] = r["iters_per_s"]

    base_t_inits = [r["t_init_s"] for r in by_w[baseline_w] if r["t_init_s"] is not None]
    base_ips_list = [r["iters_per_s"] for r in by_w[baseline_w] if r["iters_per_s"] > 0]
    base_t_init_med = _safe_median(base_t_inits)
    base_t_init_mean = _safe_mean(base_t_inits)
    base_ips_med = _safe_median(base_ips_list)
    base_ips_mean = _safe_mean(base_ips_list)

    # Annotate individual runs with per-run slowdown vs baseline
    for r in all_runs:
        ref_t = base_t_init_by_repeat.get(r["repeat"], base_t_init_med)
        ref_ips = base_ips_by_repeat.get(r["repeat"], base_ips_med)
        r["t_init_slowdown"] = (
            r["t_init_s"] / ref_t
            if (r["t_init_s"] is not None and ref_t is not None and ref_t > 0)
            else None
        )
        r["iters_slowdown"] = (
            ref_ips / r["iters_per_s"]
            if (ref_ips is not None and r["iters_per_s"] > 0)
            else None
        )

    summary: List[Dict[str, Any]] = []
    for w in worker_counts:
        runs = by_w[w]
        t_inits = [r["t_init_s"] for r in runs if r["t_init_s"] is not None]
        t_init_slowdowns = [r["t_init_slowdown"] for r in runs if r["t_init_slowdown"] is not None]
        ips = [r["iters_per_s"] for r in runs if r["iters_per_s"] > 0]
        ips_slowdowns = [r["iters_slowdown"] for r in runs if r["iters_slowdown"] is not None]
        final_costs = [r["final_cost"] for r in runs if r["final_cost"] is not None]
        cpu_utils = [r["cpu_util"] for r in runs]

        t_med = _safe_median(t_inits)
        t_mean = _safe_mean(t_inits)
        ips_med = _safe_median(ips)
        ips_mean = _safe_mean(ips)

        # Prefer paired median slowdown (matches exact repeat seeds), fall back to ratio of medians
        t_slow_med = _safe_median(t_init_slowdowns) if t_init_slowdowns else (
            t_med / base_t_init_med if (t_med and base_t_init_med) else None
        )
        t_slow_mean = _safe_mean(t_init_slowdowns) if t_init_slowdowns else (
            t_mean / base_t_init_mean if (t_mean and base_t_init_mean) else None
        )
        ips_slow_med = _safe_median(ips_slowdowns) if ips_slowdowns else (
            base_ips_med / ips_med if (ips_med and base_ips_med) else None
        )
        agg_throughput_x = (
            (w * ips_mean / base_ips_mean)
            if (ips_mean is not None and base_ips_mean is not None and base_ips_mean > 0)
            else None
        )
        efficiency_pct = (
            (100.0 * agg_throughput_x / w) if agg_throughput_x is not None else None
        )

        summary.append(
            {
                "workers": w,
                "num_runs": len(runs),
                "solved_count": sum(1 for r in runs if r["solved"]),
                "t_init_median_s": t_med,
                "t_init_mean_s": t_mean,
                "t_init_std_s": _safe_std(t_inits),
                "t_init_min_s": min(t_inits) if t_inits else None,
                "t_init_max_s": max(t_inits) if t_inits else None,
                "t_init_slowdown_median": t_slow_med,
                "t_init_slowdown_mean": t_slow_mean,
                "t_init_slowdown_max": max(t_init_slowdowns) if t_init_slowdowns else None,
                "iters_per_s_median": ips_med,
                "iters_per_s_mean": ips_mean,
                "iters_per_s_std": _safe_std(ips),
                "iters_slowdown_median": ips_slow_med,
                "aggregate_throughput_x": agg_throughput_x,
                "parallel_efficiency_pct": efficiency_pct,
                "final_cost_median": _safe_median(final_costs),
                "final_cost_mean": _safe_mean(final_costs),
                "cpu_util_mean": _safe_mean(cpu_utils),
            }
        )
    return summary


def _fmt(val: Optional[float], spec: str, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{val:{spec}}{suffix}"


def _print_report(
    machine: Dict[str, Any],
    args: argparse.Namespace,
    summary: List[Dict[str, Any]],
) -> None:
    print("\n" + "=" * 92)
    print(
        f"Parallel Worker Scaling Benchmark | env={args.env} | backend={args.backend or 'native'} "
        f"| planner={args.planner} | max_time={args.max_time:.1f}s"
    )
    print(
        f"Machine: {machine.get('cpu_model') or 'unknown'} | "
        f"physical={machine.get('physical_cores')} cores, "
        f"logical={machine.get('logical_cpus')} CPUs, "
        f"RAM={machine.get('ram_gb')} GB"
    )
    print("=" * 92)
    header = (
        f"{'Workers':>7} | {'Solved':>6} | {'t_init med':>10} | {'t_init std':>10} | "
        f"{'Slowdown':>9} | {'iter/s med':>10} | {'iter slow':>9} | {'Agg x':>7} | "
        f"{'Cost med':>8} | {'CPU':>5}"
    )
    print(header)
    print("-" * len(header))
    for row in summary:
        solved_str = f"{row['solved_count']}/{row['num_runs']}"
        print(
            f"{row['workers']:>7d} | {solved_str:>6} | "
            f"{_fmt(row['t_init_median_s'], '.3f', 's'):>10} | "
            f"{_fmt(row['t_init_std_s'], '.3f', 's'):>10} | "
            f"{_fmt(row['t_init_slowdown_median'], '.2f', 'x'):>9} | "
            f"{_fmt(row['iters_per_s_median'], '.1f'):>10} | "
            f"{_fmt(row['iters_slowdown_median'], '.2f', 'x'):>9} | "
            f"{_fmt(row['aggregate_throughput_x'], '.2f', 'x'):>7} | "
            f"{_fmt(row['final_cost_median'], '.3f'):>8} | "
            f"{_fmt(row['cpu_util_mean'], '.2f'):>5}"
        )

    print("\nInitial solution time slowdown (vs baseline):")
    for row in summary:
        w = row["workers"]
        label = "1 worker " if w == 1 else f"{w} workers"
        slow = _fmt(row["t_init_slowdown_median"], ".2f", "x")
        slow_mean = _fmt(row["t_init_slowdown_mean"], ".2f", "x")
        t_med = _fmt(row["t_init_median_s"], ".3f", "s")
        print(f"  {label:>10}: {slow} (mean {slow_mean}, median t_init={t_med})")

    for thresh in (1.05, 1.10, 1.20):
        eligible = [
            row["workers"]
            for row in summary
            if row["t_init_slowdown_median"] is not None
            and row["t_init_slowdown_median"] <= thresh
        ]
        if eligible:
            print(f"  Max workers with <= {thresh:.2f}x t_init slowdown: {max(eligible)}")


def _save_outputs(
    out_dir: Path,
    machine: Dict[str, Any],
    args: argparse.Namespace,
    summary: List[Dict[str, Any]],
    all_runs: List[Dict[str, Any]],
    make_plot: bool,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "timestamp": datetime.datetime.now().isoformat(),
        "machine": machine,
        "config": {
            "env": args.env,
            "backend": args.backend,
            "planner": args.planner,
            "distance_metric": args.distance_metric,
            "workers": [row["workers"] for row in summary],
            "max_time": args.max_time,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "seed": args.seed,
            "instance_seed": args.instance_seed,
            "distinct_seeds": args.distinct_seeds,
            "optimize": not args.no_optimize,
            "pin_cores": args.pin_cores,
            "single_thread": not args.no_single_thread,
        },
        "summary": summary,
        "runs": all_runs,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Flat summary CSV (one row per worker count)
    summary_cols = list(summary[0].keys()) if summary else []
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_cols)
        writer.writeheader()
        writer.writerows(summary)

    # Flat per-run CSV (excluding nested cost_curve for easy pandas/matplotlib loading)
    run_cols = [
        "workers",
        "repeat",
        "worker_idx",
        "seed",
        "pin_core",
        "load_time_s",
        "wall_time_s",
        "cpu_time_s",
        "cpu_util",
        "solved",
        "t_init_s",
        "t_init_slowdown",
        "iterations",
        "iters_per_s",
        "iters_slowdown",
        "initial_cost",
        "final_cost",
        "num_improvements",
    ]
    with (out_dir / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=run_cols)
        writer.writeheader()
        for r in all_runs:
            writer.writerow({k: r.get(k) for k in run_cols})

    if make_plot:
        _plot_results(out_dir / "parallel_scaling.png", machine, args, summary, all_runs)


def _plot_results(
    plot_path: Path,
    machine: Dict[str, Any],
    args: argparse.Namespace,
    summary: List[Dict[str, Any]],
    all_runs: List[Dict[str, Any]],
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping plot (matplotlib unavailable: {exc})")
        return

    ws = [row["workers"] for row in summary]
    t_slow = [row["t_init_slowdown_median"] for row in summary]
    i_slow = [row["iters_slowdown_median"] for row in summary]
    agg_x = [row["aggregate_throughput_x"] for row in summary]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # Panel 1: Per-worker slowdown vs worker count
    ax = axes[0]
    run_ws_t = [r["workers"] for r in all_runs if r.get("t_init_slowdown") is not None]
    run_vals_t = [r["t_init_slowdown"] for r in all_runs if r.get("t_init_slowdown") is not None]
    if run_ws_t:
        ax.scatter(run_ws_t, run_vals_t, alpha=0.35, s=24, color="tab:blue", zorder=2)

    valid_t = [(w, v) for w, v in zip(ws, t_slow) if v is not None]
    if valid_t:
        ax.plot(
            [w for w, _ in valid_t],
            [v for _, v in valid_t],
            "-o",
            color="tab:blue",
            linewidth=2,
            label="Initial solution time slowdown (median)",
            zorder=3,
        )
        for w, v in valid_t:
            ax.annotate(f"{v:.2f}x", (w, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)

    valid_i = [(w, v) for w, v in zip(ws, i_slow) if v is not None]
    if valid_i:
        ax.plot(
            [w for w, _ in valid_i],
            [v for _, v in valid_i],
            "--s",
            color="tab:orange",
            linewidth=1.8,
            label="Iteration rate slowdown (1 / iter/s)",
            zorder=3,
        )

    ax.axhline(1.0, color="black", linewidth=0.9, linestyle=":")
    ax.axhline(1.05, color="tab:green", linewidth=0.9, linestyle="--", alpha=0.7, label="1.05x (+5%)")
    ax.axhline(1.10, color="tab:red", linewidth=0.9, linestyle="--", alpha=0.7, label="1.10x (+10%)")
    ax.set_xticks(ws)
    ax.set_xlabel("Parallel workers")
    ax.set_ylabel("Slowdown vs baseline (lower is better)")
    ax.set_title("Per-worker contention slowdown")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Aggregate throughput speedup
    ax2 = axes[1]
    ax2.plot(ws, ws, ":", color="gray", label="Ideal linear scaling")
    valid_a = [(w, v) for w, v in zip(ws, agg_x) if v is not None]
    if valid_a:
        ax2.plot(
            [w for w, _ in valid_a],
            [v for _, v in valid_a],
            "-o",
            color="tab:purple",
            linewidth=2,
            label="Measured aggregate iter/s speedup",
        )
        for w, v in valid_a:
            ax2.annotate(f"{v:.2f}x", (w, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
    phys = machine.get("physical_cores")
    if phys is not None and min(ws) <= phys <= max(ws):
        ax2.axvline(phys, color="tab:gray", linestyle="--", alpha=0.7, label=f"Physical cores ({phys})")
    ax2.set_xticks(ws)
    ax2.set_xlabel("Parallel workers")
    ax2.set_ylabel("Aggregate throughput speedup (vs 1 worker)")
    ax2.set_title("Aggregate experiment throughput")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    env_label = args.env
    if env_label.endswith(".json") and Path(env_label).exists():
        try:
            env_label = json.loads(Path(env_label).read_text(encoding="utf-8")).get("env_name") or Path(env_label).name
        except Exception:
            env_label = Path(env_label).name
    fig.suptitle(
        f"Parallel scaling: {env_label} ({args.backend or 'native'}, {args.planner}, {args.max_time:.0f}s)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def _parse_workers(spec: str) -> List[int]:
    vals = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        w = int(part)
        if w < 1:
            raise argparse.ArgumentTypeError(f"Worker count must be >= 1, got {w}")
        vals.append(w)
    if not vals:
        raise argparse.ArgumentTypeError("Provide at least one worker count")
    return sorted(set(vals))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure per-worker slowdown across parallel planning processes."
    )
    parser.add_argument(
        "--env",
        type=str,
        default="rai.box_stacking",
        help="Registered env name or path to a saved snapshot .json (default: rai.box_stacking)",
    )
    parser.add_argument(
        "--backend",
        choices=["rai", "comotion", "mujoco"],
        default=None,
        help="Optional target collision backend (default: native env backend)",
    )
    parser.add_argument(
        "--planner",
        choices=["birrt_star", "rrt_star", "aitstar", "eitstar", "composite_prm"],
        default="birrt_star",
        help="Planner to benchmark (default: birrt_star)",
    )
    parser.add_argument(
        "--distance-metric",
        choices=["euclidean", "sum_euclidean", "max", "max_euclidean"],
        default="max_euclidean",
        help="Distance metric (default: max_euclidean)",
    )
    parser.add_argument(
        "--workers",
        type=_parse_workers,
        default=[1, 2, 4, 6, 8, 10],
        help="Comma-separated worker counts to sweep (default: 1,2,4,6,8,10)",
    )
    parser.add_argument(
        "--max-time",
        type=float,
        default=10.0,
        help="Fixed planning time per worker in seconds (default: 10.0)",
    )
    parser.add_argument(
        "--warmup",
        type=float,
        default=1.5,
        help="Per-worker warmup planning time before synchronized start barrier (default: 1.5s)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Number of repeated batches per worker count (default: 1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Base planner RNG seed (default: 1)",
    )
    parser.add_argument(
        "--instance-seed",
        type=int,
        default=0,
        help="Instance generation seed when freezing a registered env name (default: 0)",
    )
    parser.add_argument(
        "--distinct-seeds",
        action="store_true",
        help="Give each worker in a batch a distinct seed (default: same seed per repeat for low-variance contention timing)",
    )
    parser.add_argument(
        "--no-optimize",
        action="store_true",
        help="Stop each worker at first solution instead of optimizing for the full --max-time",
    )
    parser.add_argument(
        "--pin-cores",
        action="store_true",
        help="Pin each worker to a dedicated CPU core via sched_setaffinity",
    )
    parser.add_argument(
        "--no-single-thread",
        action="store_true",
        help="Do not set OPENBLAS/OMP/MKL_NUM_THREADS=1 in worker processes",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Directory to write results.json, summary.csv, runs.csv, and parallel_scaling.png",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating parallel_scaling.png even when --out-dir is set",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show planner stdout inside workers",
    )
    args = parser.parse_args()

    single_thread = not args.no_single_thread
    os.environ.setdefault("PYTHONHASHSEED", "0")
    if single_thread:
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["NUMEXPR_NUM_THREADS"] = "1"
        os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

    machine = _get_machine_info()
    print(
        f"Host: {machine.get('cpu_model') or 'unknown'} "
        f"(physical={machine.get('physical_cores')}, logical={machine.get('logical_cpus')}, "
        f"RAM={machine.get('ram_gb')} GB)"
    )

    out_dir_path = Path(args.out_dir) if args.out_dir else None
    temp_dir_ctx = None
    env_arg_path = Path(args.env)

    try:
        if env_arg_path.suffix == ".json" and env_arg_path.exists():
            snapshot_path = str(env_arg_path.resolve())
            print(f"Using existing snapshot: {snapshot_path}")
        else:
            from multi_robot_multi_goal_planning.problems.core.registry import (
                get_env_by_name,
            )
            from multi_robot_multi_goal_planning.problems.serialization import (
                save_snapshot,
            )

            if out_dir_path is not None:
                out_dir_path.mkdir(parents=True, exist_ok=True)
                snap_file = out_dir_path / "problem_snapshot.json"
            else:
                temp_dir_ctx = tempfile.TemporaryDirectory(prefix="mrmg_parallel_bench_")
                snap_file = Path(temp_dir_ctx.name) / "problem_snapshot.json"

            print(
                f"Freezing '{args.env}' (instance_seed={args.instance_seed}) -> {snap_file} ..."
            )
            t0 = time.perf_counter()
            base_env = get_env_by_name(args.env, instance_seed=args.instance_seed)
            save_snapshot(base_env, snap_file)
            print(f"Frozen in {time.perf_counter() - t0:.2f}s (workers will reload via skip_ik).")
            snapshot_path = str(snap_file)

        all_runs: List[Dict[str, Any]] = []
        for n_workers in args.workers:
            for rep in range(args.repeats):
                rep_seed = args.seed + rep * (1000 if args.distinct_seeds else 1)
                t0 = time.perf_counter()
                records = _run_batch(
                    n_workers=n_workers,
                    repeat_idx=rep,
                    snapshot_path=snapshot_path,
                    backend=args.backend,
                    planner_name=args.planner,
                    distance_metric=args.distance_metric,
                    max_time=args.max_time,
                    warmup_s=args.warmup,
                    optimize=not args.no_optimize,
                    base_seed=rep_seed,
                    distinct_seeds=args.distinct_seeds,
                    pin_cores=args.pin_cores,
                    single_thread=single_thread,
                    verbose=args.verbose,
                )
                batch_wall = time.perf_counter() - t0
                all_runs.extend(records)
                t_inits = [r["t_init_s"] for r in records if r["t_init_s"] is not None]
                ips = [r["iters_per_s"] for r in records]
                print(
                    f"  workers={n_workers:>2d} repeat={rep+1}/{args.repeats} "
                    f"solved={len(t_inits)}/{n_workers} "
                    f"t_init_med={_fmt(_safe_median(t_inits), '.3f', 's')} "
                    f"iter/s_med={_fmt(_safe_median(ips), '.1f')} "
                    f"(batch wall {batch_wall:.1f}s)"
                )

        summary = _summarize(args.workers, all_runs)
        _print_report(machine, args, summary)

        if out_dir_path is not None:
            _save_outputs(
                out_dir_path,
                machine,
                args,
                summary,
                all_runs,
                make_plot=not args.no_plot,
            )
            print(f"\nSaved results to {out_dir_path}/ (results.json, summary.csv, runs.csv"
                  + ("" if args.no_plot else ", parallel_scaling.png") + ")")
    finally:
        if temp_dir_ctx is not None:
            temp_dir_ctx.cleanup()


if __name__ == "__main__":
    main()
