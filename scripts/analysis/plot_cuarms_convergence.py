"""Plot strictly monotone convergence curves for cuArms / RoboBallet benchmarks.

Uses ``np.inf``-initialized per-seed cost/makespan step functions and sorted
quantiles (median + IQR) matching the blog plotting style, so curves never
jump upward when slower seeds first find a solution. Supports overlaying
multiple ``approach_lift`` settings (e.g. ``0.0`` and ``0.12``) alongside
the NVlabs/cuarms README reference points.

Usage:
    python scripts/analysis/plot_cuarms_convergence.py \\
        --convergence out/cuarms-server-20261204/convergence.json \\
        --out-dir out/cuarms-server-20261204/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# Blog palette (Okabe-Ito)
PALETTE = ["#d55e00", "#009e73", "#cc79a7", "#e69f00"]
CUARMS_BLUE = "#0072b2"

# Exact per-scene reference points from NVlabs/cuarms README (RTX PRO 6000 GPU):
# sublabel -> (title, cuarms_t_first_s, cuarms_total_plan_s, cuarms_makespan_s)
README_PANELS = [
    ("rb_4r_10t", "Welding 4 arms / 10 targets", 0.2, 39.0, 5.8),
    ("rb_4r_40t", "Welding 4 arms / 40 targets", 0.6, 114.0, 17.2),
    ("rb_8r_40t", "Welding 8 arms / 40 targets", 1.0, 116.0, 15.4),
    None,
    ("pack_2", "Pack (2 cubes)", 0.4, 37.0, 3.4),
    ("pack_8", "Pack (8 cubes)", 2.1, 71.0, 14.3),
    ("unpack_2", "Unpack (2 cubes)", 0.6, 23.0, 3.3),
    ("unpack_8", "Unpack (8 cubes)", 1.6, 49.0, 13.3),
    ("stack_2", "Stack (2 cubes)", 0.4, 4.0, 4.8),
    ("stack_4", "Stack (4 cubes)", 1.0, 11.0, 7.3),
    ("hold_2", "Hold (2 arms)", 0.3, 1.0, 2.1),
    ("hold_4", "Hold (4 arms)", 1.0, 2.0, 2.6),
]

ALL_SCENES = [
    ("pack_2", "Pack 2"),
    ("pack_3", "Pack 3"),
    ("pack_4", "Pack 4"),
    ("pack_6", "Pack 6"),
    ("pack_8", "Pack 8"),
    ("unpack_2", "Unpack 2"),
    ("unpack_3", "Unpack 3"),
    ("unpack_4", "Unpack 4"),
    ("unpack_6", "Unpack 6"),
    ("unpack_8", "Unpack 8"),
    ("stack_2", "Stack 2"),
    ("stack_3", "Stack 3"),
    ("stack_4", "Stack 4"),
    ("hold_2", "Hold 2"),
    ("hold_3", "Hold 3"),
    ("hold_4", "Hold 4"),
    ("pick_and_place", "Pick & Place"),
    ("rb_4r_10t", "Weld 4r 10t"),
    ("rb_4r_40t", "Weld 4r 40t"),
    ("rb_8r_40t", "Weld 8r 40t"),
]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Helvetica", "Arial"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 8.5,
            "axes.edgecolor": "#cccccc",
            "axes.linewidth": 0.7,
            "grid.color": "#e8e8e8",
            "grid.linewidth": 0.6,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
        }
    )


def draw_monotone(
    ax,
    curves: list[tuple[list[float], list[float]]],
    budget: float,
    color: str,
    *,
    show_seeds: bool = True,
) -> tuple[list[float], list[float]]:
    """Plot strictly non-increasing median + IQR step curves using inf-initialized quantiles."""
    if not curves:
        return [], []
    # Keep each seed trace monotonically non-increasing (running minimum)
    normed: list[tuple[list[float], list[float]]] = []
    for ts, ys in curves:
        if not ts or not ys:
            continue
        best = float("inf")
        mt, my = [], []
        for t, y in zip(ts, ys):
            if y < best:
                best = float(y)
            mt.append(float(t))
            my.append(best)
        normed.append((mt, my))

    if not normed:
        return [], []

    n = len(normed)
    if show_seeds:
        for ts, ys in normed:
            ax.step(ts + [budget], ys + [ys[-1]], where="post", color=color, lw=0.7, alpha=0.22)

    grid = sorted({t for ts, _ in normed for t in ts} | {budget})
    mat = np.full((n, len(grid)), np.inf)
    for r, (ts, ys) in enumerate(normed):
        idx = np.searchsorted(ts, grid, side="right") - 1
        ok = idx >= 0
        mat[r, ok] = np.asarray(ys)[idx[ok]]

    xs = np.asarray(grid, dtype=float)
    with np.errstate(invalid="ignore"):
        q25 = np.quantile(mat, 0.25, axis=0)
        med = np.quantile(mat, 0.50, axis=0)
        q75 = np.quantile(mat, 0.75, axis=0)

    fin = np.isfinite(med)
    if np.any(fin):
        ax.step(xs[fin], med[fin], where="post", color=color, lw=2.0, zorder=3)
    band = np.isfinite(q25) & np.isfinite(q75)
    if np.any(band):
        ax.fill_between(xs[band], q25[band], q75[band], step="post", color=color, alpha=0.14, lw=0, zorder=2)

    all_t = [t for ts, _ in normed for t in ts] + [budget]
    all_y = [y for _, ys in normed for y in ys]
    return all_t, all_y


def normalize_entries(raw) -> list[dict]:
    """Accept list[dict], {"results": [...]}, or legacy dict[sublabel, list]."""
    if isinstance(raw, dict) and isinstance(raw.get("results"), list):
        raw = raw["results"]
    if isinstance(raw, list):
        out: list[dict] = []
        for item in raw:
            mks = item.get("makespans_task")
            if mks is None:
                mks = item.get("task_makespans", [])
            out.append(
                dict(
                    sublabel=item["sublabel"],
                    approach_lift=round(float(item.get("approach_lift", 0.0)), 4),
                    planner_seed=int(item.get("planner_seed", item.get("seed", 0))),
                    budget_s=float(item.get("budget_s", 0.0)),
                    solved=bool(item.get("times")),
                    times=item.get("times", []),
                    costs=item.get("costs", []),
                    makespans_task=mks,
                )
            )
        return out
    entries: list[dict] = []
    for sublabel, items in raw.items():
        for item in items:
            mks = item.get("makespans_task")
            if mks is None:
                mks = item.get("task_makespans", [])
            entries.append(
                dict(
                    sublabel=sublabel,
                    approach_lift=round(float(item.get("approach_lift", 0.0)), 4),
                    planner_seed=int(item.get("planner_seed", item.get("seed", 0))),
                    budget_s=float(item.get("budget_s", 0.0)),
                    solved=bool(item.get("times")),
                    times=item.get("times", []),
                    costs=item.get("costs", []),
                    makespans_task=mks,
                )
            )
    return entries


CUARMS_TFIRST = {spec[0]: spec[2] for spec in README_PANELS if spec is not None}


def _annotate_cuarms_tfirst(ax, cu_t1: float) -> None:
    """Draw cuArms README t_first vertical dotted line and compact label."""
    ax.axvline(cu_t1, color=CUARMS_BLUE, lw=1.2, ls=":", alpha=0.85, zorder=2)
    ax.annotate(
        f"t₁={cu_t1:g}s",
        xy=(cu_t1, 0.97),
        xycoords=("data", "axes fraction"),
        xytext=(3, -2),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=7.0,
        color=CUARMS_BLUE,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.78),
        zorder=7,
    )


def plot_readme_makespan(
    entries: list[dict],
    out_dir: Path,
    *,
    base_label: str = "BiRRT* + CoMotion (single-IK",
    overlay_entries: list[dict] | None = None,
    overlay_label: str = "Step 4 multi-IK",
    present_only: bool = False,
    filename_stem: str = "cuarms-readme-convergence-makespan",
) -> None:
    lifts = sorted({round(float(e["approach_lift"]), 4) for e in entries})
    lift_colors = {lift: PALETTE[i % 2] for i, lift in enumerate(lifts)}

    by_key: dict[tuple[str, float], list[dict]] = {}
    for e in entries:
        by_key.setdefault((e["sublabel"], round(float(e["approach_lift"]), 4)), []).append(e)

    ov_lifts: list[float] = []
    ov_by_key: dict[tuple[str, float], list[dict]] = {}
    ov_colors: dict[float, str] = {}
    if overlay_entries:
        ov_lifts = sorted({round(float(e["approach_lift"]), 4) for e in overlay_entries})
        # Use distinct Okabe-Ito colors (amber for lift=0, purple for lift>0)
        for i, lift in enumerate(ov_lifts):
            ov_colors[lift] = PALETTE[3] if lift == 0.0 else PALETTE[2]
        for e in overlay_entries:
            ov_by_key.setdefault((e["sublabel"], round(float(e["approach_lift"]), 4)), []).append(e)

    if present_only:
        source_keys = set(ov_by_key.keys()) if overlay_entries else set(by_key.keys())
        present_subs = {sub for sub, _ in source_keys}
        panels = [spec for spec in README_PANELS if spec is not None and spec[0] in present_subs]
        ncols = min(3, len(panels)) if panels else 1
        nrows = (len(panels) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.55 * ncols, 3.25 * nrows + 0.9), constrained_layout=False)
        axes_flat = np.atleast_1d(axes).ravel()
        fig.subplots_adjust(left=0.065, right=0.985, top=0.92, bottom=0.17, wspace=0.25, hspace=0.42)
    else:
        panels = README_PANELS
        nrows, ncols = 3, 4
        fig, axes = plt.subplots(nrows, ncols, figsize=(13.6, 7.6), constrained_layout=False)
        axes_flat = axes.ravel()
        fig.subplots_adjust(left=0.055, right=0.985, top=0.93, bottom=0.14, wspace=0.25, hspace=0.40)

    for idx, spec in enumerate(panels):
        ax = axes_flat[idx]
        if spec is None:
            ax.axis("off")
            continue
        sub, title, cu_t1, cu_tp, cu_mk = spec
        xs_all, ys_all = [cu_t1, cu_tp], [cu_mk]

        for lift in lifts:
            rs = by_key.get((sub, lift), [])
            if not rs:
                continue
            budget = max(float(r["budget_s"]) for r in rs)
            curves = [
                (r["times"], r["makespans_task"])
                for r in rs
                if r.get("times") and r.get("makespans_task")
            ]
            t_pts, y_pts = draw_monotone(
                ax, curves, budget, lift_colors[lift],
                show_seeds=(len(lifts) == 1 and not overlay_entries),
            )
            xs_all.extend(t_pts)
            ys_all.extend(y_pts)

        for lift in ov_lifts:
            rs = ov_by_key.get((sub, lift), [])
            if not rs:
                continue
            budget = max(float(r["budget_s"]) for r in rs)
            curves = [
                (r["times"], r["makespans_task"])
                for r in rs
                if r.get("times") and r.get("makespans_task")
            ]
            t_pts, y_pts = draw_monotone(ax, curves, budget, ov_colors[lift], show_seeds=True)
            xs_all.extend(t_pts)
            ys_all.extend(y_pts)

        _annotate_cuarms_tfirst(ax, cu_t1)
        ax.scatter(
            [cu_tp], [cu_mk],
            marker="*", s=115, color=CUARMS_BLUE,
            edgecolors="#0b2545", linewidths=0.65, zorder=6,
        )
        y_off = 8 if sub in ("rb_4r_40t", "rb_8r_40t") else 7
        ax.annotate(
            f"{cu_mk:g}s @ {cu_tp:g}s",
            xy=(cu_tp, cu_mk),
            xytext=(-7, y_off),
            textcoords="offset points",
            ha="right", va="bottom",
            fontsize=7.3, fontweight="bold", color=CUARMS_BLUE,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.78),
            zorder=7,
        )

        ax.set_xscale("log")
        ax.set_yscale("log")
        pos_x = [x for x in xs_all if x > 0]
        pos_y = [y for y in ys_all if y > 0]
        if pos_x:
            ax.set_xlim(min(pos_x) * 0.72, max(pos_x) * 1.45)
        if pos_y:
            ax.set_ylim(min(pos_y) * 0.85, max(pos_y) * 1.25)
        ax.grid(True, which="major", alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(title, pad=5)
        if idx % ncols == 0:
            ax.set_ylabel("makespan [s]")
        if idx >= (nrows - 1) * ncols:
            ax.set_xlabel("time [s]")

    for idx in range(len(panels), len(axes_flat)):
        axes_flat[idx].axis("off")

    handles = []
    for lift in lifts:
        if base_label.endswith("(") or "(" in base_label and not base_label.endswith(")"):
            lbl = f"{base_label}, lift=0)" if lift == 0.0 else f"{base_label}, lift={lift:.2f} m)"
        else:
            lbl = f"{base_label} (lift=0)" if lift == 0.0 else f"{base_label} (lift={lift:.2f} m)"
        handles.append(Line2D([0], [0], color=lift_colors[lift], lw=2.2, label=lbl))
    for lift in ov_lifts:
        lbl = (
            f"{overlay_label} (lift=0)"
            if lift == 0.0
            else f"{overlay_label} (lift={lift:.2f} m)"
        )
        handles.append(Line2D([0], [0], color=ov_colors[lift], lw=2.2, label=lbl))
    handles.extend(
        [
            Line2D(
                [0], [0], marker="*", color="none", markerfacecolor=CUARMS_BLUE,
                markeredgecolor="#0b2545", markersize=9.5, label="cuArms README final (RTX PRO 6000 GPU)",
            ),
            Line2D([0], [0], color=CUARMS_BLUE, lw=1.2, ls=":", label="cuArms README t_first"),
        ]
    )
    ncol_leg = 3 if len(handles) > 4 else 2
    fig.legend(handles=handles, loc="lower center", ncol=ncol_leg, frameon=False, bbox_to_anchor=(0.5, 0.01))
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"{filename_stem}.{ext}", dpi=220)
    plt.close(fig)


def plot_all_cost(
    entries: list[dict],
    out_dir: Path,
    *,
    filename_stem: str = "cuarms-all-convergence-cost",
) -> None:
    lifts = sorted({round(float(e["approach_lift"]), 4) for e in entries})
    lift_colors = {lift: PALETTE[i % len(PALETTE)] for i, lift in enumerate(lifts)}

    by_key: dict[tuple[str, float], list[dict]] = {}
    for e in entries:
        by_key.setdefault((e["sublabel"], round(float(e["approach_lift"]), 4)), []).append(e)

    present = [(s, t) for s, t in ALL_SCENES if any((s, l) in by_key for l in lifts)]
    if not present:
        return

    ncols = 4
    nrows = (len(present) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.6, 2.35 * nrows + 1.0), constrained_layout=False)
    axes_flat = np.atleast_1d(axes).ravel()
    fig.subplots_adjust(left=0.055, right=0.985, top=0.95, bottom=0.10, wspace=0.25, hspace=0.45)

    has_any_t1 = False
    for idx, (sub, title) in enumerate(present):
        ax = axes_flat[idx]
        xs_all, ys_all = [], []
        for lift in lifts:
            rs = by_key.get((sub, lift), [])
            if not rs:
                continue
            budget = max(float(r["budget_s"]) for r in rs)
            curves = [(r["times"], r["costs"]) for r in rs if r.get("times") and r.get("costs")]
            t_pts, y_pts = draw_monotone(ax, curves, budget, lift_colors[lift], show_seeds=(len(lifts) == 1))
            xs_all.extend(t_pts)
            ys_all.extend(y_pts)

        cu_t1 = CUARMS_TFIRST.get(sub)
        if cu_t1 is not None:
            _annotate_cuarms_tfirst(ax, cu_t1)
            xs_all.append(cu_t1)
            has_any_t1 = True

        ax.set_xscale("log")
        ax.set_yscale("log")
        pos_x = [x for x in xs_all if x > 0]
        pos_y = [y for y in ys_all if y > 0]
        if pos_x:
            ax.set_xlim(min(pos_x) * 0.75, max(pos_x) * 1.25)
        if pos_y:
            ax.set_ylim(min(pos_y) * 0.85, max(pos_y) * 1.20)
        ax.grid(True, which="major", alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(title, pad=4)
        if idx % ncols == 0:
            ax.set_ylabel("joint path cost")
        if idx >= (nrows - 1) * ncols:
            ax.set_xlabel("time [s]")

    for idx in range(len(present), len(axes_flat)):
        axes_flat[idx].axis("off")

    handles = [
        Line2D(
            [0], [0], color=lift_colors[lift], lw=2.2,
            label="BiRRT* + CoMotion (baseline, lift=0)" if lift == 0.0 else f"BiRRT* + CoMotion (approach_lift={lift:.2f} m)",
        )
        for lift in lifts
    ]
    if has_any_t1:
        handles.append(
            Line2D([0], [0], color=CUARMS_BLUE, lw=1.2, ls=":", label="cuArms README t_first")
        )
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0.01))
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"{filename_stem}.{ext}", dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--convergence", type=Path, required=True)
    parser.add_argument("--base-label", type=str, default="BiRRT* + CoMotion (single-IK")
    parser.add_argument("--overlay", type=Path, default=None, help="Optional second convergence JSON to overlay on README makespan panels.")
    parser.add_argument("--overlay-label", type=str, default="Step 4 multi-IK")
    parser.add_argument("--present-only", action="store_true", help="Only plot README panels present in the dataset (or overlay).")
    parser.add_argument("--makespan-name", type=str, default="cuarms-readme-convergence-makespan")
    parser.add_argument("--skip-cost", action="store_true", help="Skip generating the all-scenes joint-cost figure.")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or (args.convergence.parent / "figures")
    setup_style()
    entries = normalize_entries(json.loads(args.convergence.read_text()))
    overlay_entries = (
        normalize_entries(json.loads(args.overlay.read_text()))
        if args.overlay is not None
        else None
    )
    plot_readme_makespan(
        entries,
        out_dir,
        base_label=args.base_label,
        overlay_entries=overlay_entries,
        overlay_label=args.overlay_label,
        present_only=args.present_only,
        filename_stem=args.makespan_name,
    )
    if not args.skip_cost:
        plot_all_cost(entries, out_dir)
    print(f"Wrote monotone convergence figures to {out_dir}")


if __name__ == "__main__":
    main()
