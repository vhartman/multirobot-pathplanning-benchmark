"""plot_goalsets.py DIR: spiral tower on CoMotion, cost of the best plan so far over planning time for the variants
in DIR (run_goalset.py output {single,multi,best}_s{seed}.json): thin per seed, bold median, first plans above the
zoomed range as triangles on the top edge. Writes ik_goalsets/fig_spiral_goalsets_convergence.png."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOGLOG = "--loglog" in sys.argv
LOGX = "--logx" in sys.argv  # log time, linear (zoomed) cost
sys.argv = [x for x in sys.argv if x not in ("--loglog", "--logx")]
D = Path(sys.argv[1]); HERE = Path(__file__).resolve().parents[1]
ALL = {"single": ("single goal (paper instance)", "#52514e"),
       "multi": ("goal sets, today's planner", "#1baf7a"),
       "prior90": ("goal sets, precomputed choice sampled with p 0.9", "#e377c2"),
       "swapvia": ("goal sets + goal swaps (polished, via home)", "#9b59b6"),
       "best": ("precomputed choice as single goals", "#2a78d6"),
       "focus50": ("goal sets + root focus (random roots)", "#c4a000"),
       "focuscpb": ("goal sets + root focus (roots that lower the bound)", "#d0702c"),
       "focuscpbpool": ("goal sets + bound-guided root focus + pool", "#9b59b6"),
       "cpb90": ("goal sets, bound-optimal goals sampled with p 0.9", "#a05195"),
       "cpb90focus": ("goal sets, bound-optimal goals p 0.9 + bound-guided root focus", "#0f8b8d"),
       "cpbsoft005focus": ("goal sets, soft bound weights + bound-guided root focus", "#7f7f2a")}
VERS = [(v, *ALL[v]) for v in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["single", "multi", "best"])]
SURF, INK, INK2, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 10, "axes.titlecolor": INK, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})
T = np.logspace(-1, np.log10(150), 1500) if (LOGLOG or LOGX) else np.linspace(0, 150, 1501)
step = lambda tr, t: next((c for tt, c in reversed(tr) if tt <= t), np.inf)
fig, ax = plt.subplots(figsize=(9, 5))
finals, firsts = [], []
for v, lab, col in VERS:
    trs = [[(h["seconds"], h["cost"]) for h in json.loads(f.read_text())["history"]]
           for f in sorted(D.glob(f"{v}_s*.json")) if "-path" not in f.name]
    for tr in trs:
        t = [x[0] for x in tr] + [150]; c = [x[1] for x in tr] + [tr[-1][1]]
        ax.step(t, c, where="post", color=col, lw=0.8, alpha=0.35)
        firsts.append((t[0], c[0], col)); finals.append(c[-1])
    med = np.median([[step(tr, t) for t in T] for tr in trs], 0)
    ok = np.isfinite(med)
    ax.plot(T[ok], med[ok], color=col, lw=2.2, label=f"{lab}: median final {np.median([tr[-1][1] for tr in trs]):.1f}")
if LOGLOG:  # whole range: first plans as dots, log time and log cost
    top = 1.05 * max(c for _, c, _ in firsts); bot = 0.97 * min(finals)
    for t0, c0, col in firsts:
        ax.plot(t0, c0, "o", color=col, ms=4, alpha=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(bot, top); ax.set_xlim(0.9 * min(t for t, _, _ in firsts), 160)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
    nice = [m * 10.0 ** e for e in range(-1, 4) for m in (1, 1.2, 1.5, 2, 3, 4, 5, 6, 7, 8, 9)]
    xnice = [m * 10.0 ** e for e in range(-1, 3) for m in (1, 2, 5)] + [150]
    for axis, lo, hi, n, cand in ((ax.xaxis, *ax.get_xlim(), 12, xnice), (ax.yaxis, *ax.get_ylim(), 12, nice)):
        ticks = [t for t in cand if lo <= t <= hi]
        while len(ticks) > n:  # thin out evenly in log space
            ticks = ticks[::2]
        axis.set_major_locator(FixedLocator(ticks)); axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); axis.set_minor_formatter(NullFormatter())
else:
    top = 1.45 * max(finals); bot = 0.97 * min(finals)
    for t0, c0, col in firsts:
        ax.plot(t0, min(c0, top), "^" if c0 > top else "o", color=col, ms=5, alpha=0.8, clip_on=False)
    ax.set_ylim(bot, top); ax.set_xlim(0, 151)
    if LOGX:
        from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
        ax.set_xscale("log"); ax.set_xlim(0.9 * min(t for t, _, _ in firsts), 160)
        lo, hi = ax.get_xlim()
        ax.xaxis.set_major_locator(FixedLocator([t for t in [m * 10.0 ** e for e in range(-1, 3) for m in (1, 2, 5)] + [150] if lo <= t <= hi]))
        ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_xlabel("planning time [s]"); ax.set_ylabel("cost of the best plan so far")
ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
if LOGLOG or LOGX:  # below the axes: the lower left is not free on log axes
    LEG = ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=1, fontsize=8.5); LEG.set_in_layout(False)
else:
    ax.legend(loc="upper right", fontsize=8.5)
TITLE = sys.argv[4] if len(sys.argv) > 4 else "Spiral tower (4 UR arms, 31 tasks)"
ax.set_title(f"{TITLE}, CoMotion, BiRRT* with the paper protocol, 6 seeds\n"
             + ("thin: per seed; bold: median; dots: first plans; both axes logarithmic" if LOGLOG else
                "thin: per seed; bold: median; triangles: first plans above the shown range"
                + ("; time axis logarithmic" if LOGX else "")), loc="left")
fig.tight_layout()
out = HERE / (sys.argv[3] if len(sys.argv) > 3 else "fig_spiral_goalsets_convergence.png"); fig.savefig(out, dpi=150, **(dict(bbox_inches="tight", bbox_extra_artists=[LEG]) if (LOGLOG or LOGX) else {})); print(out)
