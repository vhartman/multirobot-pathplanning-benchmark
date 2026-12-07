"""Generate publication-quality figures for the stochastic-skills exploration report.

Reads all JSON benchmark logs from `out/skills-explore/results/` and writes
crisp PNG + SVG figures directly to the conversation artifact directory.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"
ART_DIR = Path(
    "/home/valentin/.gemini/antigravity/brain/7217502c-7ca6-40be-a584-827ea28f8ed2"
)

# Clean publication styling (matching previous mr_bench blog posts)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
        "figure.dpi": 160,
    }
)

# Okabe-Ito / colorblind-safe palette
C_BASE = "#6e7781"      # slate gray (Baseline RAI)
C_CONS = "#d95f02"      # burnt orange (Conservative)
C_STEP4 = "#2b8cbe"     # steel blue (Step 4 Low-Hanging + CoMotion)
C_RRT_CM = "#7570b3"    # purple (RRTSkills polished + CoMotion)
C_BIRRT_R = "#66a61e"   # olive green (BiRRTSkills* RAI)
C_10X = "#0072b2"       # deep blue (10x / BiRRTSkills* CoMotion / Reactive-10x)
C_ACCENT = "#1b9e77"    # emerald teal (Reactive-10x highlight)
C_FAIL = "#cc3311"      # crimson (failure)


def load_json(name: str) -> list:
    p = RESULTS_DIR / name
    if not p.exists():
        return []
    return json.loads(p.read_text())


def save_fig(fig, stem: str):
    ART_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(ART_DIR / f"{stem}.{ext}", bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"Saved {ART_DIR / (stem + '.png')}")


# ---------------------------------------------------------------------------
# Figure 1: Deterministic Skills Convergence & Phase Profiles (4 envs)
# ---------------------------------------------------------------------------


def make_fig1_deterministic():
    base = (
        load_json("det_baseline_rrt.json")
        + load_json("det_baseline_rrt_part2a.json")
        + load_json("det_baseline_rrt_part2b.json")
    )
    rrt_v3 = load_json("det_final_rrt_v3.json")
    birrt_v3 = load_json("det_final_birrt_v3.json")

    envs = [
        ("rai.multi_agent_bin_picking", "Bin Picking (12 DoF)"),
        ("rai.multi_agent_bin_packing", "Bin Packing (12 DoF)"),
        ("rai.dual_arm_transport", "Dual-Arm Transport (12 DoF)"),
        ("rai.skill_handover", "Skill Handover (12 DoF)"),
    ]

    series = [
        ("RRTSkills Baseline (RAI)", base, "rrt_skills", "rai", C_BASE, "--"),
        ("RRTSkills + CoMotion (v3)", rrt_v3, "rrt_skills", "comotion", C_RRT_CM, "-."),
        ("BiRRTSkills* (RAI)", birrt_v3, "bi_rrt_skills", "rai", C_BIRRT_R, ":"),
        ("BiRRTSkills* (CoMotion)", birrt_v3, "bi_rrt_skills", "comotion", C_10X, "-"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 6.8), gridspec_kw={"height_ratios": [1.35, 1.0]})
    t_grid = np.geomspace(0.02, 20.0, 200)

    # Top row: convergence curves (median + min/max band)
    for col, (env_id, title) in enumerate(envs):
        ax = axes[0, col]
        ax.set_title(title)
        for label, rows, pl, be, color, ls in series:
            sub = [
                r for r in rows
                if r["env"] == env_id and r["planner"] == pl and r["backend"] == be
            ]
            if not sub:
                continue
            curves = []
            t1s = []
            for r in sub:
                if not r.get("valid") or not r.get("times"):
                    continue
                ts = np.asarray(r["times"], dtype=np.float64)
                cs = np.asarray(r["costs"], dtype=np.float64)
                t1s.append(float(ts[0]))
                vals = np.full_like(t_grid, np.nan)
                for idx_t, tg in enumerate(t_grid):
                    m = ts <= tg
                    if m.any():
                        vals[idx_t] = cs[m][-1]
                curves.append(vals)
            if not curves:
                continue
            arr = np.asarray(curves)
            valid_cols = np.sum(np.isfinite(arr), axis=0) == len(curves)
            if not valid_cols.any():
                valid_cols = np.any(np.isfinite(arr), axis=0)
            med = np.nanmedian(arr[:, valid_cols], axis=0)
            lo = np.nanmin(arr[:, valid_cols], axis=0)
            hi = np.nanmax(arr[:, valid_cols], axis=0)
            tg_v = t_grid[valid_cols]
            lbl = f"{label}" if col == 0 else None
            ax.plot(tg_v, med, color=color, ls=ls, lw=2.1, label=lbl)
            ax.fill_between(tg_v, lo, hi, color=color, alpha=0.14)
            # Mark median t1
            ax.scatter([tg_v[0]], [med[0]], color=color, s=26, zorder=5)

        ax.set_xscale("log")
        ax.set_xlim(0.02, 22.0)
        ax.set_xlabel("Wall time (s)")
        if col == 0:
            ax.set_ylabel("Path Cost (max-makespan)")

    # Bottom row: phase breakdown stacked bars
    phase_order = [
        ("collision", "Collision", "#4c78a8"),
        ("shortcutting", "Shortcutting", "#54a24b"),
        ("nn_rewire", "NN / Rewire", "#e45756"),
        ("skill_rollout", "Skill Rollout", "#f58518"),
        ("sampling", "Sampling", "#b279a2"),
        ("mode_sg", "Mode / SG", "#72b7b2"),
        ("other", "Other", "#bab0ac"),
    ]

    for col, (env_id, _) in enumerate(envs):
        ax = axes[1, col]
        bar_specs = [
            ("Base\n(RAI)", base, "rrt_skills", "rai"),
            ("RRT v3\n(CM)", rrt_v3, "rrt_skills", "comotion"),
            ("BiRRT*\n(CM)", birrt_v3, "bi_rrt_skills", "comotion"),
        ]
        y_pos = np.arange(len(bar_specs))
        for yi, (blbl, rows, pl, be) in enumerate(bar_specs):
            sub = [
                r for r in rows
                if r["env"] == env_id and r["planner"] == pl and r["backend"] == be and r.get("profile_pcts")
            ]
            prof = sub[0]["profile_pcts"] if sub else {}
            left = 0.0
            for pkey, plbl, pcol in phase_order:
                val = float(prof.get(pkey, 0.0))
                if val <= 0:
                    continue
                ax.barh(
                    yi,
                    val,
                    left=left,
                    height=0.58,
                    color=pcol,
                    edgecolor="white",
                    linewidth=0.5,
                    label=plbl if (col == 0 and yi == 0) else None,
                )
                left += val
            # Annotate t1 speedup next to bar
            all_sub = [
                r for r in rows
                if r["env"] == env_id and r["planner"] == pl and r["backend"] == be
            ]
            t1s = [r["t1"] for r in all_sub if r.get("valid") and r.get("t1") is not None]
            t1_txt = f"t1={np.median(t1s):.2f}s" if t1s else "UNSOLVED"
            ax.text(101.5, yi, t1_txt, va="center", ha="left", fontsize=8.0, fontweight="bold")

        ax.set_yticks(y_pos)
        ax.set_yticklabels([b[0] for b in bar_specs], fontsize=8.5)
        ax.set_xlim(0, 136)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("% of Wall Time")
        ax.invert_yaxis()

    handles0, labels0 = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles0, labels0, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03), fontsize=9.2)
    handles1, labels1 = axes[1, 0].get_legend_handles_labels()
    if handles1:
        fig.legend(handles1, labels1, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.04), fontsize=8.5)
    fig.suptitle("Deterministic Skill Planning: Convergence & Wall-Time Profiles (3 seeds, 20 s budget)", y=1.08, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "skills_fig1_deterministic_convergence_profiles")


# ---------------------------------------------------------------------------
# Figure 2: Table II 3D Stochastic Stacking (All 6 envs: Seq & Dep 2R/3R/4R)
# ---------------------------------------------------------------------------


def _agg_stoch(rows, env_id, planner, backend=None):
    sub = [
        r for r in rows
        if r["env"] == env_id and r["planner"] == planner and (backend is None or r["backend"] == backend)
    ]
    if not sub:
        return None
    t1s = [r["t_first"] for r in sub if r.get("planning_ok") and r.get("t_first") is not None]
    execs = [r["exec_succ_pct"] for r in sub]
    cmeds = [r["c_med"] for r in sub if r.get("c_med") is not None and r.get("exec_succ_pct", 0) > 0]
    return {
        "n": len(sub),
        "plan_pct": 100.0 * sum(1 for r in sub if r.get("planning_ok")) / len(sub),
        "t1_med": float(np.median(t1s)) if t1s else None,
        "t1_min": float(np.min(t1s)) if t1s else None,
        "t1_max": float(np.max(t1s)) if t1s else None,
        "exec_mean": float(np.mean(execs)),
        "cmed_med": float(np.median(cmeds)) if cmeds else None,
        "cmed_min": float(np.min(cmeds)) if cmeds else None,
        "cmed_max": float(np.max(cmeds)) if cmeds else None,
    }


def make_fig2_table2():
    base_3d = load_json("stoch_baseline_3d.json") + load_json("stoch_step4_3r_rai.json")
    step4_cons = load_json("stoch_final_table2_step4_cons.json")
    step5_10x = load_json("stoch_final_table2_10x_3seed.json")

    envs = [
        ("rai.stochastic_sequence_spread_stacking_2r_8b", "Seq 2R"),
        ("rai.stochastic_sequence_spread_stacking_3r_8b", "Seq 3R"),
        ("rai.stochastic_sequence_spread_stacking_4r_8b", "Seq 4R"),
        ("rai.dep_stochastic_spread_stacking_2r_8b", "Dep 2R"),
        ("rai.dep_stochastic_spread_stacking_3r_8b", "Dep 3R"),
        ("rai.dep_stochastic_spread_stacking_4r_8b", "Dep 4R"),
    ]

    methods = [
        ("Reactive (RAI, 120s)*", base_3d, "reactive", "rai", C_BASE),
        ("Conservative (CoMotion, 60s)", step4_cons, "conservative", "comotion", C_CONS),
        ("Step 4 Reactive (CoMotion, 60s)", step4_cons, "reactive", "comotion", C_STEP4),
        ("Step 5 Reactive-10x (CoMotion, 60s)", step5_10x, "reactive_10x", "comotion", C_ACCENT),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    x = np.arange(len(envs))
    w = 0.20

    # Panel A: Time to First Policy (log scale)
    ax = axes[0]
    for mi, (mlbl, rows, pl, be, col) in enumerate(methods):
        vals = []
        for eid, _ in envs:
            ag = _agg_stoch(rows, eid, pl, be)
            vals.append(ag["t1_med"] if (ag and ag["t1_med"] is not None) else np.nan)
        offs = x + (mi - 1.5) * w
        bars = ax.bar(offs, np.nan_to_num(vals, nan=0.0), width=w * 0.92, color=col, label=mlbl, edgecolor="white")
        for xi, v in zip(offs, vals):
            if np.isfinite(v):
                ax.text(xi, v * 1.12, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
            else:
                ax.text(xi, 1.3, "✗", ha="center", va="bottom", fontsize=8.5, color=C_FAIL, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(1.0, 160.0)
    ax.set_xticks(x)
    ax.set_xticklabels([e[1] for e in envs])
    ax.set_ylabel("Time to First Policy t₁ (s, log)")
    ax.set_title("A. First-Solution Speedup (lower is better)")

    # Panel B: Ground-Truth Pure-RAI Execution Success (%)
    ax = axes[1]
    for mi, (mlbl, rows, pl, be, col) in enumerate(methods):
        vals = []
        for eid, _ in envs:
            ag = _agg_stoch(rows, eid, pl, be)
            vals.append(ag["exec_mean"] if ag else 0.0)
        offs = x + (mi - 1.5) * w
        ax.bar(offs, vals, width=w * 0.92, color=col, edgecolor="white")
        for xi, v in zip(offs, vals):
            if v < 99.5:
                ax.text(xi, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.8, rotation=90)
    ax.set_ylim(0, 118)
    ax.set_xticks(x)
    ax.set_xticklabels([e[1] for e in envs])
    ax.set_ylabel("Pure-RAI Execution Success (%)")
    ax.set_title("B. Closed-Loop Execution Reliability (100 rollouts)")

    # Panel C: Median Realized Makespan C_med (s)
    ax = axes[2]
    for mi, (mlbl, rows, pl, be, col) in enumerate(methods):
        vals = []
        for eid, _ in envs:
            ag = _agg_stoch(rows, eid, pl, be)
            vals.append(ag["cmed_med"] if (ag and ag["cmed_med"] is not None) else np.nan)
        offs = x + (mi - 1.5) * w
        ax.bar(offs, np.nan_to_num(vals, nan=0.0), width=w * 0.92, color=col, edgecolor="white")
        for xi, v in zip(offs, vals):
            if np.isfinite(v):
                ax.text(xi, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax.set_ylim(0, 96)
    ax.set_xticks(x)
    ax.set_xticklabels([e[1] for e in envs])
    ax.set_ylabel("Median Realized Makespan C_med (s)")
    ax.set_title("C. Realized Execution Cost (lower is better)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.05), fontsize=9.0)
    fig.suptitle("3D Multi-Arm Stochastic Stacking (Paper Table II: 8 Boxes, 2R–4R Sequence & Dependency)", y=1.12, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "skills_fig2_stochastic_table2")


# ---------------------------------------------------------------------------
# Figure 3: Stochastic Phase-Profile Ablation & Anytime Value Convergence
# ---------------------------------------------------------------------------


def make_fig3_ablation_and_anytime():
    base_3d = load_json("stoch_baseline_3d.json")
    step4_3d = [
        r for r in load_json("stoch_final_table2_step4_cons.json")
        if r.get("planner") == "reactive"
    ]
    if not step4_3d:
        step4_3d = load_json("stoch_step4_3d_comotion.json")
    step5_10x = load_json("stoch_final_table2_10x_3seed.json")
    stress_10x = load_json("stoch_final_stress_10x_3seed.json")

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.0, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Stacked phase breakdown across stages on Seq 4R & Dep 4R
    phases = [
        ("phase_a_rrg", "Phase A (RRG/Seed)", "#4c78a8"),
        ("phase_b_rollouts", "Phase B (Nature)", "#f58518"),
        ("phase_c_inactive", "Phase C (Inactive RM)", "#e45756"),
        ("coll_mask", "Collision Mask", "#72b7b2"),
        ("exit_values", "Exit Values", "#b279a2"),
        ("det_dijkstra", "Det Dijkstra", "#ff9da6"),
        ("skill_vi", "Skill VI", "#edc948"),
        ("policy_shortcut", "Policy Shortcut (Opt)", "#54a24b"),
        ("other", "Other", "#bab0ac"),
    ]

    bar_rows = [
        ("Seq 2R — Base (RAI)", base_3d, "rai.stochastic_sequence_spread_stacking_2r_8b"),
        ("Seq 2R — 10x (CM)", step5_10x, "rai.stochastic_sequence_spread_stacking_2r_8b"),
        ("Seq 4R — Base (RAI)", base_3d, "rai.stochastic_sequence_spread_stacking_4r_8b"),
        ("Seq 4R — Step 4 (CM)", step4_3d, "rai.stochastic_sequence_spread_stacking_4r_8b"),
        ("Seq 4R — 10x (CM)", step5_10x, "rai.stochastic_sequence_spread_stacking_4r_8b"),
        ("Dep 4R — Base (RAI)", base_3d, "rai.dep_stochastic_spread_stacking_4r_8b"),
        ("Dep 4R — 10x (CM)", step5_10x, "rai.dep_stochastic_spread_stacking_4r_8b"),
        ("Dep 6R 36-DoF — 10x", stress_10x, "rai.stress_dep_stacking_6r_9b"),
    ]

    y = np.arange(len(bar_rows))
    for yi, (lbl, rows, eid) in enumerate(bar_rows):
        sub = [r for r in rows if r["env"] == eid and r.get("profile_pcts")]
        prof = sub[0]["profile_pcts"] if sub else {}
        t1 = sub[0].get("t_first") if sub else None
        left = 0.0
        for pkey, plbl, pcol in phases:
            val = float(prof.get(pkey, 0.0))
            if val <= 0:
                continue
            axL.barh(yi, val, left=left, height=0.62, color=pcol, edgecolor="white", lw=0.5)
            left += val
        if t1 is not None:
            axL.text(101.5, yi, f"t₁={t1:.1f}s", va="center", ha="left", fontsize=8.0, fontweight="bold")
    from matplotlib.patches import Patch
    phase_handles = [Patch(facecolor=pcol, edgecolor="white", label=plbl) for _, plbl, pcol in phases]
    axL.set_yticks(y)
    axL.set_yticklabels([b[0] for b in bar_rows], fontsize=8.5)
    axL.set_xlim(0, 122)
    axL.set_xticks([0, 25, 50, 75, 100])
    axL.set_xlabel("% of Planning Wall Time")
    axL.set_title("A. Phase-Time Elimination Ladder (Baseline → Step 4 → 10x)")
    axL.invert_yaxis()
    axL.legend(handles=phase_handles, loc="lower center", bbox_to_anchor=(0.48, -0.35), ncol=3, fontsize=8.0)

    # Right: Anytime V(start) vs Wall Time
    anytime_specs = [
        ("Dep 4R — Baseline (RAI)", base_3d, "rai.dep_stochastic_spread_stacking_4r_8b", C_BASE, "--"),
        ("Dep 4R — Step 4 (CM)", step4_3d, "rai.dep_stochastic_spread_stacking_4r_8b", C_STEP4, "-."),
        ("Dep 4R — Reactive-10x (CM)", step5_10x, "rai.dep_stochastic_spread_stacking_4r_8b", C_ACCENT, "-"),
        ("Seq 4R — Reactive-10x (CM)", step5_10x, "rai.stochastic_sequence_spread_stacking_4r_8b", C_10X, "-"),
        ("Dep 6R 36-DoF — Reactive-10x", stress_10x, "rai.stress_dep_stacking_6r_9b", C_RRT_CM, "-"),
    ]
    for lbl, rows, eid, col, ls in anytime_specs:
        sub = [r for r in rows if r["env"] == eid and r.get("history")]
        if not sub:
            continue
        hist = [h for h in sub[0]["history"] if np.isfinite(h["cost"])]
        if not hist:
            continue
        ts = [h["t"] for h in hist]
        cs = [h["cost"] for h in hist]
        axR.step(ts, cs, where="post", color=col, ls=ls, lw=2.2, label=lbl)
        axR.scatter([ts[0]], [cs[0]], color=col, s=36, zorder=5)
    axR.set_xscale("log")
    axR.set_xlim(2.0, 130.0)
    axR.set_ylim(47.0, 88.0)
    axR.set_xlabel("Planning Wall Time (s, log)")
    axR.set_ylabel("MDP Expected Cost-to-Go V(start)")
    axR.set_title("B. Anytime Policy Value Convergence")
    axR.legend(loc="center left", bbox_to_anchor=(0.01, 0.34), fontsize=8.2)

    fig.suptitle("Stochastic MDP Profiling & Anytime Convergence", y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "skills_fig3_stochastic_ablation_anytime")


# ---------------------------------------------------------------------------
# Figure 4: 5 New Ambitious Stress-Test Environments (incl. 36-DoF 6R!)
# ---------------------------------------------------------------------------


def make_fig4_stress_tests():
    s_10x = load_json("stoch_final_stress_10x_3seed.json")
    s_base = load_json("stoch_final_stress_baselines_2seed.json")

    envs = [
        ("rai.stress_retry_grasp_2r", "Retry-Grasp\n2R (12 DoF)"),
        ("rai.stress_continuous_jitter_2r", "Cont. Jitter\n2R (12 DoF)"),
        ("rai.stress_coupled_3r_bystander", "Coupled 3R\n(18 DoF)"),
        ("rai.stress_seq_stacking_6r_9b", "Seq 6R 9B\n(36 DoF)"),
        ("rai.stress_dep_stacking_6r_9b", "Dep 6R 9B\n(36 DoF)"),
    ]

    methods = [
        ("Conservative (CoMotion)", s_base, "conservative", C_CONS),
        ("Standard Reactive (CoMotion)", s_base, "reactive", C_STEP4),
        ("Reactive-10x (CoMotion)", s_10x, "reactive_10x", C_ACCENT),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8))
    x = np.arange(len(envs))
    w = 0.25

    # Panel A: Pure-RAI Execution Success (%)
    ax = axes[0]
    for mi, (mlbl, rows, pl, col) in enumerate(methods):
        vals = []
        for eid, _ in envs:
            ag = _agg_stoch(rows, eid, pl)
            vals.append(ag["exec_mean"] if ag else 0.0)
        offs = x + (mi - 1) * w
        ax.bar(offs, vals, width=w * 0.92, color=col, label=mlbl, edgecolor="white")
        for xi, v in zip(offs, vals):
            ax.text(xi, v + 2.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", rotation=90)
    ax.set_ylim(0, 122)
    ax.set_xticks(x)
    ax.set_xticklabels([e[1] for e in envs], fontsize=8.5)
    ax.set_ylabel("Pure-RAI Execution Success (%)")
    ax.set_title("A. Execution Reliability on Stress Tests")

    # Panel B: Time to First Policy t1 (s)
    ax = axes[1]
    for mi, (mlbl, rows, pl, col) in enumerate(methods):
        vals = []
        for eid, _ in envs:
            ag = _agg_stoch(rows, eid, pl)
            vals.append(ag["t1_med"] if (ag and ag["t1_med"] is not None) else np.nan)
        offs = x + (mi - 1) * w
        ax.bar(offs, np.nan_to_num(vals, nan=0.0), width=w * 0.92, color=col, edgecolor="white")
        for xi, v in zip(offs, vals):
            if np.isfinite(v):
                ax.text(xi, v + 0.8, f"{v:.1f}s", ha="center", va="bottom", fontsize=7.2, rotation=90)
            else:
                ax.text(xi, 1.5, "FAIL", ha="center", va="bottom", fontsize=7.0, color=C_FAIL, fontweight="bold", rotation=90)
    ax.set_ylim(0, 52)
    ax.set_xticks(x)
    ax.set_xticklabels([e[1] for e in envs], fontsize=8.5)
    ax.set_ylabel("Time to First Policy t₁ (s)")
    ax.set_title("B. First-Policy Discovery Time (45 s budget)")

    # Panel C: Median Realized Makespan C_med (s)
    ax = axes[2]
    for mi, (mlbl, rows, pl, col) in enumerate(methods):
        vals = []
        for eid, _ in envs:
            ag = _agg_stoch(rows, eid, pl)
            vals.append(ag["cmed_med"] if (ag and ag["cmed_med"] is not None) else np.nan)
        offs = x + (mi - 1) * w
        ax.bar(offs, np.nan_to_num(vals, nan=0.0), width=w * 0.92, color=col, edgecolor="white")
        for xi, v in zip(offs, vals):
            if np.isfinite(v):
                ax.text(xi, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, rotation=90)
    ax.set_ylim(0, 148)
    ax.set_xticks(x)
    ax.set_xticklabels([e[1] for e in envs], fontsize=8.5)
    ax.set_ylabel("Median Realized Makespan C_med (s)")
    ax.set_title("C. Realized Execution Makespan (100 rollouts)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.05), fontsize=9.2)
    fig.suptitle("New Stress-Test Suite: Retry Loops, Continuous 3D Jitter, Coupled 3R, and 36-DoF 6R Stacking", y=1.12, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "skills_fig4_stress_tests")


# ---------------------------------------------------------------------------
# Figure 5: Planar Stochastic Envs + CoMotion & Numba VI Microbenchmarks
# ---------------------------------------------------------------------------


def make_fig5_planar_and_microbench():
    planar = load_json("stoch_final_2d_3seed.json")
    cm_mb = load_json("microbench_comotion_skills.json")
    vi_mb = load_json("microbench_numba_vi.json")

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.6))

    # Panel A: Planar stochastic benchmarks (exec % + Cmed)
    ax = axes[0]
    p_envs = [
        ("rai.dep_stochastic_square_island", "Square\nIsland"),
        ("rai.dep_stochastic_rectangle_island", "Rect.\nIsland"),
        ("rai.dep_bimodal_shared_point", "Bimodal\nShared Pt"),
    ]
    p_methods = [
        ("Conservative", "conservative", C_CONS),
        ("Reactive (Step 4)", "reactive", C_STEP4),
        ("Reactive-10x", "reactive_10x", C_ACCENT),
    ]
    x = np.arange(len(p_envs))
    w = 0.25
    for mi, (mlbl, pl, col) in enumerate(p_methods):
        vals = []
        execs = []
        for eid, _ in p_envs:
            ag = _agg_stoch(planar, eid, pl)
            vals.append(ag["cmed_med"] if (ag and ag["cmed_med"] is not None) else np.nan)
            execs.append(ag["exec_mean"] if ag else 0.0)
        offs = x + (mi - 1) * w
        ax.bar(offs, np.nan_to_num(vals, nan=0.0), width=w * 0.9, color=col, label=mlbl, edgecolor="white")
        for xi, v, ex in zip(offs, vals, execs):
            if np.isfinite(v):
                ax.text(xi, v + 0.6, f"{v:.1f}\n({ex:.0f}%)", ha="center", va="bottom", fontsize=7.0)
            else:
                ax.text(xi, 1.0, "0%\nFAIL", ha="center", va="bottom", fontsize=7.2, color=C_FAIL, fontweight="bold")
    ax.set_ylim(0, 38)
    ax.set_xticks(x)
    ax.set_xticklabels([e[1] for e in p_envs])
    ax.set_ylabel("Median Cost C_med (with Exec %)")
    ax.set_title("A. Planar Stochastic Envs (3 seeds)")
    ax.legend(loc="upper right", fontsize=8.0)

    # Panel B: CoMotion SIMD Speedup (State & Edge across 4–36 DoF)
    ax = axes[1]
    if cm_mb:
        labels_cm = [r["label"].replace(" (", "\n(") for r in cm_mb]
        s_sp = [r["state_speedup"] for r in cm_mb]
        e_sp = [r["edge_speedup"] for r in cm_mb]
        x2 = np.arange(len(cm_mb))
        w2 = 0.36
        ax.bar(x2 - w2 / 2, s_sp, width=w2 * 0.92, color=C_10X, label="Batch State CC", edgecolor="white")
        ax.bar(x2 + w2 / 2, e_sp, width=w2 * 0.92, color=C_ACCENT, label="Batch Edge CC", edgecolor="white")
        for xi, vs, ve in zip(x2, s_sp, e_sp):
            ax.text(xi - w2 / 2, vs + 0.4, f"{vs:.1f}×", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
            ax.text(xi + w2 / 2, ve + 0.4, f"{ve:.1f}×", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.axhline(1.0, color="#666666", ls=":", lw=1.0)
        ax.set_xticks(x2)
        ax.set_xticklabels(labels_cm, fontsize=7.8)
        ax.set_ylim(0, max(max(s_sp), max(e_sp)) * 1.22)
        ax.legend(loc="upper right", fontsize=8.0)
    ax.set_ylabel("Speedup over RAI (×)")
    ax.set_title("B. CoMotion SIMD Collision Speedup")

    # Panel C: Numba CSR Bellman VI vs NumPy VI
    ax = axes[2]
    if vi_mb:
        labels_vi = [
            "3D Stack\n(200×30)",
            "Cont. Jitter\n(400×120)",
            "Conc. 2-Sk\n(500×250)",
            "Retry Cyclic\n(300×80×25)",
        ][: len(vi_mb)]
        np_ms = [r["numpy_ms"] for r in vi_mb]
        nb_ms = [r["numba_ms"] for r in vi_mb]
        x3 = np.arange(len(vi_mb))
        w3 = 0.36
        ax.bar(x3 - w3 / 2, np_ms, width=w3 * 0.92, color=C_BASE, label="NumPy VI", edgecolor="white")
        ax.bar(x3 + w3 / 2, nb_ms, width=w3 * 0.92, color=C_10X, label="Numba CSR VI", edgecolor="white")
        for xi, v1, v2 in zip(x3, np_ms, nb_ms):
            ax.text(xi, max(v1, v2) * 1.12, f"{v1/v2:.1f}×", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_10X)
        ax.set_yscale("log")
        ax.set_ylim(1.0, max(np_ms) * 2.5)
        ax.set_xticks(x3)
        ax.set_xticklabels(labels_vi, fontsize=8.0)
        ax.legend(loc="upper left", fontsize=8.0)
    ax.set_ylabel("VI Solve Time (ms, log)")
    ax.set_title("C. Numba CSR Bellman VI Microbenchmark")

    fig.suptitle("Planar Stochastic Benchmarks & Core Systems Microbenchmarks", y=1.04, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "skills_fig5_planar_and_microbench")


if __name__ == "__main__":
    make_fig1_deterministic()
    make_fig2_table2()
    make_fig3_ablation_and_anytime()
    make_fig4_stress_tests()
    make_fig5_planar_and_microbench()
    print("All 5 figures generated successfully.")
