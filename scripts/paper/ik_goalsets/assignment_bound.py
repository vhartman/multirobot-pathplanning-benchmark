"""assignment_bound.py BUNDLES_DIR SCENE [RUN_DIR] [--write-best OUT_DIR]: how good can a goal assignment be?
For an assignment (one goal per task), every robot has to travel at least the straight lines (joint-space L2, the
cost's metric) start -> its goals in sequence order; with the path cost sum_e [max_r d_r(e) + w sum_r d_r(e)]
(JointSpaceLength, reduction max, sum_weight w) the plan cost is >= max_r L_r + w sum_r L_r.
Per robot the L_r-minimal assignment is a shortest path through its chain of goal sets (DP), so the bound's minimum
over all assignments is exact. Prints the bound for the original goals (index 0 everywhere), for the DP-best assignment,
and for the final assignment of each goal-set run in RUN_DIR (multi_s*.json). --write-best: a bundle with the DP-best
goal as a SingleGoal per task (OUT_DIR/SCENE_best_ik)."""
import argparse, copy, hashlib, json, shutil
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("bundles", type=Path)
ap.add_argument("scene")
ap.add_argument("runs", type=Path, nargs="?")
ap.add_argument("--write-best", type=Path)
ap.add_argument("--write-cpb-best", type=Path, help="bundle OUT_DIR/SCENE_cpbbest_ik: the critical-path-bound descent's "
                "choice (from the original goals and from the DP choice, as run_goalset.py --cpb-prior) as single goals")
a = ap.parse_args()
d = a.bundles / a.scene
meta = json.loads((d / "problem.json").read_text())
w = meta["cost"].get("sum_weight", 0.0)
robots = meta["robots"]
ridx = {r: np.asarray(meta["robot_idx"][r]) for r in robots}
start = np.asarray(meta["start"], dtype=float)
tasks = meta["tasks"]
goals = [[np.asarray(g, dtype=float) for g in (t["goal"] if t["goal_type"] == "GoalSet" else [t["goal"]])] for t in tasks]
seq = meta["sequence"]


def chain(r):
    """tasks of robot r in sequence order, with the slice of each task's goal that belongs to r"""
    out = []
    for k in seq:
        t = tasks[k]
        if r not in t["robots"]:
            continue
        off = 0
        for rr in t["robots"]:
            n = len(ridx[rr])
            if rr == r:
                out.append((k, slice(off, off + n)))
            off += n
    return out


def length(r, choice):
    q, L = start[ridx[r]], 0.0
    for k, sl in chain(r):
        g = goals[k][choice.get(k, 0)][sl]
        L += float(np.linalg.norm(g - q)); q = g
    return L


def bound(choice):
    Ls = [length(r, choice) for r in robots]
    return max(Ls) + w * sum(Ls), Ls


def cpb(choice):
    """Critical-path bound: transitions happen in sequence order; between two of its own transitions an arm needs at
    least its straight-line distance (edge cost >= each arm's displacement), so the cumulative cost at a transition is
    >= max(cost at the previous transition, for each of its arms: cost at the arm's previous transition + distance).
    Bound = cost at the last transition + w * sum of the arms' straight-line lengths."""
    T, last_q, last_T, L = 0.0, {r: start[ridx[r]] for r in robots}, {r: 0.0 for r in robots}, {r: 0.0 for r in robots}
    for k in seq:
        t = tasks[k]; off = 0; need = T
        g = goals[k][choice.get(k, 0)]
        parts = {}
        for rr in t["robots"]:
            n = len(ridx[rr]); parts[rr] = g[off:off + n]; off += n
            d = float(np.linalg.norm(parts[rr] - last_q[rr]))
            need = max(need, last_T[rr] + d); L[rr] += d
        T = need
        for rr, q in parts.items():
            last_q[rr], last_T[rr] = q, T
    return T + w * sum(L.values())


best = {}
for r in robots:
    ch = chain(r)
    # DP over the chain: state = goal index of the current task
    prev = {None: (0.0, [])}
    qprev = {None: start[ridx[r]]}
    for k, sl in ch:
        cur, qcur = {}, {}
        for j, g in enumerate(goals[k]):
            gq = g[sl]
            c, path = min(((pc + float(np.linalg.norm(gq - qprev[i])), pp) for i, (pc, pp) in prev.items()), key=lambda x: x[0])
            cur[j] = (c, path + [(k, j)]); qcur[j] = gq
        prev, qprev = cur, qcur
    c, path = min(prev.values(), key=lambda x: x[0])
    for k, j in path:
        if len(tasks[k]["robots"]) == 1:
            best[k] = j
orig = {k: 0 for k in range(len(tasks))}
bo, Lo = bound(orig); bb, Lb = bound(best)
print(f"{a.scene}: path-cost lower bound (max_r L_r + {w} sum_r L_r)")
print(f"  original goals: {bo:7.2f}  per robot {np.round(Lo, 2).tolist()}")
print(f"  DP-best goals : {bb:7.2f}  per robot {np.round(Lb, 2).tolist()}  ({sum(1 for v in best.values() if v)} tasks off the original goal)")
print(f"critical-path bound (sequence order): original {cpb(orig):7.2f}, DP-best (per-robot choice) {cpb(best):7.2f}")
if a.runs:
    for f in sorted(p for p in a.runs.glob("multi_s*.json") if "-path" not in p.name):
        r = json.loads(f.read_text())
        if not r["history"]:
            continue
        fin = {int(k): v for k, v in r["history"][-1]["goals"].items()}
        fst = {int(k): v for k, v in r["history"][0]["goals"].items()}
        print(f"  {f.stem}: bound of first-plan goals {bound(fst)[0]:7.2f} / critical path {cpb(fst):7.2f}, of final goals {bound(fin)[0]:7.2f} / {cpb(fin):7.2f}; final cost {r['history'][-1]['cost']:.2f}")
    for f in sorted(p for p in a.runs.glob("single_s*.json") if "-path" not in p.name):
        r = json.loads(f.read_text())
        if r["history"]:
            print(f"  {f.stem}: final cost {r['history'][-1]['cost']:.2f} (bound {bo:.2f})")
def descent(choice):
    multi = [k for k in range(len(tasks)) if len(goals[k]) > 1]
    c = cpb(choice)
    while True:
        bst = (c, None)
        for k in multi:
            for j in range(len(goals[k])):
                if j != choice.get(k, 0):
                    cc = cpb({**choice, k: j})
                    if cc < bst[0] - 1e-12:
                        bst = (cc, (k, j))
        if bst[1] is None:
            return choice, c
        choice = {**choice, bst[1][0]: bst[1][1]}; c = bst[0]


cpb_best, cpb_b = min((descent({}), descent(dict(best))), key=lambda x: x[1])
print(f"critical-path bound descent: {cpb_b:7.2f} ({sum(1 for v in cpb_best.values() if v)} tasks off the original goal)")


def write_bundle(choice, suffix, info):
    out = (a.write_best or a.write_cpb_best) / a.scene.replace("_multi_ik", suffix)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(d / "scene.g", out / "scene.g")
    new = copy.deepcopy(meta)
    for k, t in enumerate(new["tasks"]):
        if t["goal_type"] == "GoalSet":
            t["goal_type"] = "SingleGoal"; t["goal"] = goals[k][choice.get(k, 0)].tolist()
    (out / "problem.json").write_text(json.dumps(new))
    man = json.loads((d / "manifest.json").read_text())
    man["files"] = {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in ("problem.json", "scene.g")}
    man[suffix.strip("_")] = {"from": str(d), "assignment": {str(k): v for k, v in sorted(choice.items())}, **info}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print("wrote", out)


if a.write_cpb_best:
    write_bundle(cpb_best, "_cpbbest_ik", {"cpb": cpb_b, "cpb_original": cpb(orig)})
if a.write_best:
    out = a.write_best / a.scene.replace("_multi_ik", "_best_ik")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(d / "scene.g", out / "scene.g")
    new = copy.deepcopy(meta)
    for k, t in enumerate(new["tasks"]):
        if t["goal_type"] == "GoalSet":
            t["goal_type"] = "SingleGoal"; t["goal"] = goals[k][best.get(k, 0)].tolist()
    (out / "problem.json").write_text(json.dumps(new))
    man = json.loads((d / "manifest.json").read_text())
    man["files"] = {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in ("problem.json", "scene.g")}
    man["best_ik"] = {"from": str(d), "assignment": {str(k): v for k, v in sorted(best.items())}, "bound": bb, "bound_original": bo}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print("wrote", out)
