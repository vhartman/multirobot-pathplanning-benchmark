"""summarize_variants.py DIR VARIANTS [REF]: per variant (run_goalset.py output DIR/<variant>_s<seed>.json) the median (range)
over seeds of the cost of the best plan so far at 5/10/30/60/150 s, the first plan's time and cost, and the time to
reach the median 150 s cost of REF (default single) and REF - 3% / - 5%; 'n/6' = seeds that reach it within 150 s.
Also: validation (any invalid final path), planner errors, power."""
import json, sys
from pathlib import Path
import numpy as np

D = Path(sys.argv[1]); VARS = sys.argv[2].split(","); REF = sys.argv[3] if len(sys.argv) > 3 else "single"
step = lambda tr, t: next((c for tt, c in reversed(tr) if tt <= t), np.inf)


def load(v):
    out = []
    for f in sorted(D.glob(f"{v}_s*.json")):
        if "-path" in f.name:
            continue
        r = json.loads(f.read_text())
        bad = [n for n, e in r["validation"].items() if any(e[x] for x in ("states", "edges", "bounds", "transitions")) or not e["terminal"]]
        out.append(dict(tr=[(h["seconds"], h["cost"]) for h in r["history"]], bad=bad, err=r.get("planner_error"),
                        ac=r["ac_online"], focus=r.get("focus_stats", {})))
    return out


runs = {v: load(v) for v in VARS + ([REF] if REF not in VARS else [])}
ref = float(np.median([r["tr"][-1][1] for r in runs[REF]]))
targets = [ref, 0.97 * ref, 0.95 * ref]
fmt = lambda xs: f"{np.median(xs):6.1f} ({min(xs):.1f}-{max(xs):.1f})" if xs else "-"
print(f"{D}: reference {REF} median final {ref:.2f}; power {sorted({tuple(r['ac']) for rs in runs.values() for r in rs})}")
print(f"{'variant':18s} {'first plan [s]':>16s} {'first cost':>20s} " + " ".join(f"{'@' + str(t) + 's':>20s}" for t in (5, 10, 30, 60, 150))
      + "  " + " ".join(f"{'t to ' + format(x, '.1f'):>16s}" for x in targets) + "  switches  invalid/errors")
for v in VARS:
    rs = [r for r in runs[v] if r["tr"]]
    tt = []
    for x in targets:
        ts = [next((t for t, c in r["tr"] if c <= x), np.inf) for r in rs]
        n = sum(np.isfinite(ts)); m = np.median(ts)
        tt.append((f"{m:6.1f} s {n}/{len(ts)}" if np.isfinite(m) else f"  >150 s {n}/{len(ts)}").rjust(16))
    print(f"{v:18s} {fmt([r['tr'][0][0] for r in rs]):>16s} {fmt([r['tr'][0][1] for r in rs]):>20s} "
          + " ".join(f"{fmt([step(r['tr'], t) for r in rs]):>20s}" for t in (5, 10, 30, 60, 150)) + "  " + " ".join(tt)
          + f"  {sum(r['focus'].get('switched', 0) for r in rs):8d}  {sum(bool(r['bad']) for r in rs)}/{sum(bool(r['err']) for r in rs)}"
          + (f"  unsolved {len(runs[v]) - len(rs)}" if len(rs) < len(runs[v]) else ""))
