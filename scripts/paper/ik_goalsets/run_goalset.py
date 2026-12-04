"""run_goalset.py INPUTS SCENE SEED SECONDS OUT.json [--backend comotion] [cfg=value ...]: one BiRRT* run on a frozen
bundle, set up like scripts/paper/run.py's worker (source seed before the build, conversion, the paper protocol's
planner config, 1 s warm-up on a disposable copy with seed 991, then the run seed), plus per incumbent the goal each
task's transition uses (index into the task's GoalSet, 0 = the original goal) and the incumbent's cost.
Writes OUT.json: history [{seconds, cost, goals}], first/final assignment, validation of first and final path,
path files next to it. MRMG source via PYTHONPATH (with scripts/paper for frozen_inputs). Analysis only."""
import argparse, copy, dataclasses, gc, json, random, sys, time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("inputs", type=Path)
ap.add_argument("scene")
ap.add_argument("seed", type=int)
ap.add_argument("seconds", type=float)
ap.add_argument("out", type=Path)
ap.add_argument("--backend", default="comotion")
ap.add_argument("--protocol", type=Path,
                default=REPO_ROOT / "benchmarks/paper/protocols/paper_fixed_sequence.json")
ap.add_argument("--warmup-s", type=float, default=1.0)
ap.add_argument("--goal-prior", default=None,
                help="MANIFEST.json:P - analysis-only override of GoalSet.sample on the planned env: the goal of the "
                     "manifest's best_ik assignment with probability P, the others uniform with 1-P (all > 0)")
ap.add_argument("--goal-swap", type=int, default=0,
                help="analysis-only refinement operator for the shortcut allocator: N goal-swap proposals per chunk "
                     "(0 = off). A proposal takes one task of the incumbent with a GoalSet and another goal of it, "
                     "moves the task's robot in straight lines (path waypoints as time) from its state after its "
                     "previous transition through the new goal to its next transition, other robots unchanged; kept "
                     "if collision-free and cheaper")
ap.add_argument("--swap-polish", type=int, default=0,
                help="with --goal-swap: shortcut the affected stretch of a collision-free swap and of the unswapped "
                     "path for M proposals each (tree_compatible) and keep the swap if its polished stretch is cheaper "
                     "than the polished original (an improvement of the original stretch alone is kept as well)")
ap.add_argument("--swap-via-home", action="store_true",
                help="with --swap-polish: if the straight reroute collides, try routing the robot through its start "
                     "configuration on the way to the new goal, on the way out, or both (the stretch densified first)")
ap.add_argument("--root-focus", type=float, default=0.0,
                help="once a plan exists, share of samples that are focus samples for one (task, other goal) pair per "
                     "episode: the exact transition with the new goal (share --focus-trans) or states of the arm's "
                     "straight reroute through it (densified) with noise --focus-sigma on that arm's joints")
ap.add_argument("--focus-len", type=int, default=300, help="focus samples per episode")
ap.add_argument("--focus-sigma", type=float, default=0.3)
ap.add_argument("--focus-trans", type=float, default=0.2)
ap.add_argument("--focus-polish", type=int, default=0,
                help="with --root-focus: when the tree has a transition node with the focus goal, build the full plan "
                     "through it (tree route to it + the incumbent after it, the arm moving straight from the new goal "
                     "to its next transition), shortcut it M proposals and adopt it if then cheaper than the incumbent")
ap.add_argument("--focus-cpb", action="store_true",
                help="with --root-focus: choose the episode's (task, goal) among the single goal changes that lower the "
                     "critical-path bound of the incumbent's assignment (weighted by the decrease, divided by 1 + earlier "
                     "tries of the pair); no episode if none lowers it")
ap.add_argument("--pool", type=float, default=0.0,
                help="share of the time since the first plan for shortcut chunks on a pool of candidate plans (focus "
                     "routes through new roots, incumbents replaced by another assignment) whose critical-path bound is "
                     "below the incumbent's cost; lowest bound first; a candidate cheaper than the incumbent is adopted")
ap.add_argument("--pool-size", type=int, default=10)
ap.add_argument("--cpb-prior", type=float, default=0.0,
                help="before planning (time counted as planning time): an assignment minimizing the critical-path bound "
                     "(steepest descent over single goal changes from the original goals and from the per-arm "
                     "straight-line DP choice); GoalSet.sample on the planned env draws its goal with probability P, "
                     "the others uniform with 1-P (all > 0)")
ap.add_argument("--cpb-soft", type=float, default=0.0,
                help="instead of --cpb-prior: goal j of task k with weight exp(-(cpb(best with k->j) - cpb(best)) / "
                     "(T * cpb(best))), T = this value")
ap.add_argument("--log-insertions", action="store_true",
                help="after the first plan, per new transition node of a GoalSet task: its goal vs the incumbent's, the "
                     "next mode's tree size, the rewiring radius, nodes within it, nearest distance, nodes rewired to it")
ap.add_argument("cfg", nargs="*")
a = ap.parse_args()

import robotic as ry  # noqa: E402
from frozen_inputs import build_env, convert_env  # noqa: E402
from multi_robot_multi_goal_planning.planners import BidirectionalRRTstar, BaseRRTConfig  # noqa: E402
from multi_robot_multi_goal_planning.planners.termination_conditions import RuntimeTerminationCondition  # noqa: E402

ry.params_add({"disableGui": True})
ac = lambda: next(iter(Path("/sys/class/power_supply").glob("A*/online"))).read_text().strip()
protocol = json.loads(a.protocol.read_text())
_key = a.scene.replace("_multi_ik", "").replace("_cpbbest_ik", "").replace("_best_ik", "")
source_seed = next((s["source_seed"] for s in protocol["scenes"] if s["scene"] == _key), 0)
overrides = {}
for kv in a.cfg:
    k, v = kv.split("=", 1)
    try:
        overrides[k] = json.loads(v)
    except json.JSONDecodeError:
        overrides[k] = v
cfg = BaseRRTConfig(**(protocol["planner_config"] | overrides))

random.seed(source_seed); np.random.seed(source_seed)
t_setup = time.perf_counter()
base, manifest = build_env(a.inputs, a.scene)
convert = lambda: convert_env(base, a.backend, manifest)
env = convert()
goalsets = {k: [np.asarray(g, dtype=float) for g in (t.goal.goals if hasattr(t.goal, "goals") else [t.goal.goal])]
            for k, t in enumerate(base.tasks)}
robot_of = {k: list(t.robots) for k, t in enumerate(base.tasks)}
setup_s = time.perf_counter() - t_setup


_meta = json.loads((a.inputs / a.scene / "problem.json").read_text())
W_SUM = float(_meta["cost"].get("sum_weight", 0.0))
SEQ = list(_meta["sequence"]) if _meta.get("sequence") is not None else None
START = np.asarray(_meta["start"], dtype=float)


def cpb_of(choice):
    """Critical-path bound of an assignment (task -> goal index; missing: 0): transitions in sequence order, each
    arm needs its straight-line distance between its own transitions; + W_SUM * the arms' straight-line lengths."""
    T, L = 0.0, 0.0
    last_q = {r: START[base.robot_idx[r]] for r in base.robots}
    last_T = {r: 0.0 for r in base.robots}
    for k in SEQ:
        t = base.tasks[k]; g = goalsets[k][choice.get(k, 0)]; off = 0; need = T; parts = {}
        for rr in t.robots:
            n = len(base.robot_idx[rr]); parts[rr] = g[off:off + n]; off += n
            d = float(np.linalg.norm(parts[rr] - last_q[rr])); need = max(need, last_T[rr] + d); L += d
        T = need
        for rr, q in parts.items():
            last_q[rr], last_T[rr] = q, T
    return T + W_SUM * L


def cpb_descent(choice):
    """Steepest descent of cpb_of over single goal changes."""
    multi = [k for k, g in goalsets.items() if len(g) > 1]
    c = cpb_of(choice)
    while True:
        best = (c, None)
        for k in multi:
            for j in range(len(goalsets[k])):
                if j != choice.get(k, 0):
                    cc = cpb_of({**choice, k: j})
                    if cc < best[0] - 1e-12:
                        best = (cc, (k, j))
        if best[1] is None:
            return choice, c
        choice = {**choice, best[1][0]: best[1][1]}; c = best[0]


def arm_dp_choice():
    """Per arm, the goals minimizing its straight-line length through its tasks (assignment_bound.py's DP)."""
    out = {}
    for r in base.robots:
        prev, qprev = {None: (0.0, [])}, {None: START[base.robot_idx[r]]}
        for k in SEQ:
            t = base.tasks[k]
            if r not in t.robots:
                continue
            off = 0
            for rr in t.robots:
                n = len(base.robot_idx[rr])
                if rr == r:
                    sl = slice(off, off + n)
                off += n
            cur, qcur = {}, {}
            for j, g in enumerate(goalsets[k]):
                c, p = min(((pc + float(np.linalg.norm(g[sl] - qprev[i])), pp) for i, (pc, pp) in prev.items()),
                           key=lambda x: x[0])
                cur[j] = (c, p + [(k, j)]); qcur[j] = g[sl]
            prev, qprev = cur, qcur
        for k, j in min(prev.values(), key=lambda x: x[0])[1]:
            if len(base.tasks[k].robots) == 1:
                out[k] = j
    return out


def assignment(path):
    """task id -> (goal index, distance) for every transition in the path."""
    out = {}
    for left, right in zip(path, path[1:]):
        if left.mode == right.mode:
            continue
        q = left.q.state()
        for r_idx, (ta, tb) in enumerate(zip(left.mode.task_ids, right.mode.task_ids)):
            if ta == tb or ta in out:
                continue
            idx = np.concatenate([base.robot_idx[r] for r in robot_of[ta]])
            d = [float(np.max(np.abs(q[idx] - g))) for g in goalsets[ta]]
            out[int(ta)] = (int(np.argmin(d)), min(d))
    return out


def validate(env, path):  # scripts/paper/run.py's validate
    errors = dict(states=[], edges=[], bounds=[], transitions=[], terminal=False)
    for i, state in enumerate(path):
        if not env.is_collision_free(state.q, state.mode): errors['states'].append(i)
        q = state.q.state()
        if np.any(q < env.limits[0] - 1e-8) or np.any(q > env.limits[1] + 1e-8): errors['bounds'].append(i)
    for i, (left, right) in enumerate(zip(path, path[1:])):
        if left.mode != right.mode:
            if not env.is_collision_free(left.q, right.mode): errors['states'].append(i)
            if not env.is_transition(left.q, left.mode): errors['transitions'].append(i)
        if not env.is_edge_collision_free(left.q, right.q, right.mode): errors['edges'].append(i)
    errors['terminal'] = bool(env.done(path[-1].q, path[-1].mode))
    return errors


if a.warmup_s:
    warm = convert()
    random.seed(991); np.random.seed(991)
    try:
        BidirectionalRRTstar(warm, copy.deepcopy(cfg)).plan(RuntimeTerminationCondition(a.warmup_s), optimize=True)
    except Exception:
        pass
    del warm; gc.collect()
prior_info = None
if a.goal_prior:
    mpath, P = a.goal_prior.rsplit(":", 1); P = float(P)
    pref = {int(k): v for k, v in json.loads(Path(mpath).read_text())["best_ik"]["assignment"].items()}

    def weighted(goal, w):
        def sample(mode):
            return goal.goals[int(np.random.choice(len(goal.goals), p=w))]
        return sample
    prior_info = {}
    for k, t in enumerate(env.tasks):
        if hasattr(t.goal, "goals") and len(t.goal.goals) > 1:
            n = len(t.goal.goals); j = pref.get(k, 0)
            w = np.full(n, (1 - P) / (n - 1)); w[j] = P
            t.goal.sample = weighted(t.goal, w)
            prior_info[k] = {"preferred": j, "p": P}
random.seed(a.seed); np.random.seed(a.seed)
if hasattr(env, "_make_uniform_sampler"):
    env._uniform_sampler = env._make_uniform_sampler()
history, paths = [], {}
insert_log = []
from multi_robot_multi_goal_planning.planners import rrtstar_base as _rb  # noqa: E402


from multi_robot_multi_goal_planning.planners import shortcut_allocation as _sa  # noqa: E402
from multi_robot_multi_goal_planning.problems.util import path_cost  # noqa: E402
from multi_robot_multi_goal_planning.problems.planning_env import State  # noqa: E402

GOAL_SWAP = "goal_swap"
swap_stats = dict(chunks=0, proposals=0, collision=0, not_cheaper=0, accepted=0, gain=0.0, seconds=0.0,
                  polish_kept_original=0, polish_gain_original=0.0)
from multi_robot_multi_goal_planning.planners.shortcutting import robot_mode_shortcut  # noqa: E402
from multi_robot_multi_goal_planning.problems.util import interpolate_path  # noqa: E402
swap_stats["via_home_used"] = 0


def reroute(best, p, i_t, e, idx, g_new, via_in, via_out, home, densify=False):
    """The robot's joints on best[p..e] replaced: q_p -> (home) -> g_new at the transition -> (home) -> q_e, piecewise
    linear over the states of the stretch, densified (resolution 0.25) when a via point is used. Returns the new
    path and the index range of the changed stretch in it."""
    seg = best[p:e + 1]
    if via_in or via_out or densify:
        seg = interpolate_path(seg, 0.25)
    jt = next(j for j in range(len(seg) - 1) if seg[j].mode != seg[j + 1].mode
              and np.max(np.abs(seg[j].q.state() - best[i_t].q.state())) < 1e-12)
    q_p, q_e = seg[0].q.state()[idx], seg[-1].q.state()[idx]

    def knots_value(k, knots):
        for (k0, v0), (k1, v1) in zip(knots, knots[1:]):
            if k0 <= k <= k1:
                return v0 if k1 == k0 else v0 + (k - k0) / (k1 - k0) * (v1 - v0)
        return knots[-1][1]
    first = [(0, q_p)] + ([(jt // 2, home)] if via_in and jt >= 2 else []) + [(jt, g_new)]
    last = len(seg) - 1
    second = [(jt + 1, g_new)] + ([((jt + 1 + last) // 2, home)] if via_out and last - jt >= 3 else []) + [(last, q_e)]
    out = []
    for k, st in enumerate(seg):
        qr = knots_value(k, first) if k <= jt else knots_value(k, second)
        q = st.q.state().copy(); q[idx] = qr
        out.append(State(st.q.from_flat(q), st.mode))
    new = best[:p] + out + best[e + 1:]
    return new, p + jt, p, p + len(out) - 1


def polish(env, seg, m, should_stop):
    out, res = robot_mode_shortcut(env, seg, m, run_choice="tree_compatible", should_stop=should_stop,
                                   interpolation_resolution=0.5, resolution=env.collision_resolution,
                                   tolerance=env.collision_tolerance)
    return out, path_cost(out, env.cost)


def goal_swap_chunk(env, path, cost, n, should_stop):
    best, best_cost = path, cost
    for _ in range(n):
        if should_stop():
            break
        trans = []  # (index of the transition state in the old mode, robot index, finished task)
        for i in range(len(best) - 1):
            ma, mb = best[i].mode, best[i + 1].mode
            if ma == mb:
                continue
            for r_idx, (ta, tb) in enumerate(zip(ma.task_ids, mb.task_ids)):
                if ta != tb:
                    trans.append((i, r_idx, int(ta)))
        cands = [x for x in trans if len(goalsets.get(x[2], ())) > 1 and len(robot_of[x[2]]) == 1]
        if not cands:
            break
        i_t, r_idx, t = cands[np.random.randint(len(cands))]
        idx = base.robot_idx[robot_of[t][0]]
        cur = best[i_t].q.state()[idx]
        others = [j for j, g in enumerate(goalsets[t]) if np.max(np.abs(g - cur)) > 1e-9]
        if not others:
            continue
        g_new = goalsets[t][others[np.random.randint(len(others))]]
        swap_stats["proposals"] += 1
        prev = [i for (i, ri, _) in trans if ri == r_idx and i < i_t]
        nxt = [i for (i, ri, _) in trans if ri == r_idx and i > i_t]
        p = prev[-1] + 1 if prev else 0  # first state after the robot's previous transition (kept)
        e = nxt[0] if nxt else len(best) - 1  # the robot's next transition (kept)
        home = base.start_pos.state()[idx]
        variants = [(False, False)] + ([(True, False), (False, True), (True, True)] if a.swap_via_home else [])
        found = None
        for via_in, via_out in variants:
            new, jt, p2, e2 = reroute(best, p, i_t, e, idx, g_new, via_in, via_out, home)
            lo, hi = max(p2 - 1, 0), min(e2 + 2, len(new))
            if not a.swap_polish:
                found = (new, jt, lo, hi); break
            if env.is_transition(new[jt].q, new[jt].mode) and env.is_path_collision_free(
                    new[lo:hi], resolution=env.collision_resolution, tolerance=env.collision_tolerance):
                found = (new, jt, lo, hi)
                swap_stats["via_home_used"] += int(via_in or via_out)
                break
        if found is None:
            swap_stats["collision"] += 1
            # where: the new goal itself, at the transition, against everything (other robots included)?
            new0, jt0, _, _ = reroute(best, p, i_t, e, idx, g_new, False, False, home)
            if not (env.is_collision_free(new0[jt0].q, new0[jt0].mode) and env.is_collision_free(new0[jt0 + 1].q, new0[jt0 + 1].mode)):
                swap_stats["collision_at_goal"] = swap_stats.get("collision_at_goal", 0) + 1
                qq = new0[jt0].q.state()
                if not env.is_collision_free_for_robot(robot_of[t][0], qq, new0[jt0].mode):
                    swap_stats["collision_at_goal_world"] = swap_stats.get("collision_at_goal_world", 0) + 1
            continue
        new, i_t2, lo, hi = found
        lo_old, hi_old = max(p - 1, 0), min(e + 2, len(best))
        c = path_cost(new, env.cost)
        if not a.swap_polish:
            if c >= best_cost:
                swap_stats["not_cheaper"] += 1
                continue
            if not (env.is_transition(new[i_t2].q, new[i_t2].mode)
                    and env.is_path_collision_free(new[lo:hi], resolution=env.collision_resolution,
                                                   tolerance=env.collision_tolerance)):
                swap_stats["collision"] += 1
                continue
            swap_stats["accepted"] += 1; swap_stats["gain"] += float(best_cost - c)
            best, best_cost = new, c
            continue
        # polished comparison (the swapped stretch is collision-free here)
        seg_new, c_new = polish(env, new[lo:hi], a.swap_polish, should_stop)
        seg_old, c_old = polish(env, best[lo_old:hi_old], a.swap_polish, should_stop)
        old_seg_cost = path_cost(best[lo_old:hi_old], env.cost)
        if c_new < c_old and c_new < old_seg_cost:
            cand = best[:lo_old] + list(seg_new) + best[hi_old:]
            cc = path_cost(cand, env.cost)
            if cc < best_cost:
                swap_stats["accepted"] += 1; swap_stats["gain"] += float(best_cost - cc)
                best, best_cost = cand, cc
                continue
        swap_stats["not_cheaper"] += 1
        if c_old < old_seg_cost:
            cand = best[:lo_old] + list(seg_old) + best[hi_old:]
            cc = path_cost(cand, env.cost)
            if cc < best_cost:
                swap_stats["polish_kept_original"] += 1; swap_stats["polish_gain_original"] += float(best_cost - cc)
                best, best_cost = cand, cc
    return best, best_cost


class SwapAllocator(_sa.ShortcutAllocator):
    def __init__(self, planner):
        super().__init__(planner)
        self.ops.append(GOAL_SWAP)
        for lst in (self._expected, self._fresh):
            lst.append(None)
        self._on_new_path.append(False); self._skipped.append(0)
        for k in ("chunks", "seconds", "gain"):
            self.stats[k][GOAL_SWAP] = 0 if k == "chunks" else 0.0

    def _run(self, op, path, cost, proposals=None):
        if op != GOAL_SWAP:
            return super()._run(op, path, cost, proposals)
        t0 = time.perf_counter()
        new_path, new_cost = goal_swap_chunk(self.planner.env, path, cost, proposals or a.goal_swap,
                                             self.planner._planning_expired)
        seconds = time.perf_counter() - t0
        self.stats["seconds"][op] += seconds; self.stats["chunks"][op] += 1
        swap_stats["chunks"] += 1; swap_stats["seconds"] += seconds
        return (new_path if new_cost < cost else None), min(new_cost, cost), seconds


pool_stats = dict(added_focus=0, added_incumbent=0, rejected_bound=0, merged=0, pruned=0, stale=0, chunks=0,
                  improved=0, adopted=0, gain=0.0, seconds=0.0, log=[])


def with_duplicates(path):
    """The planner's shortcut format: a transition state also listed in the next mode."""
    out = []
    for i, st in enumerate(path):
        out.append(st)
        if i + 1 < len(path) and path[i + 1].mode != st.mode and np.max(np.abs(path[i + 1].q.state() - st.q.state())) > 1e-12:
            out.append(State(st.q, path[i + 1].mode))
    return out


focus_stats = dict(episodes=0, samples=0, transition_samples=0, switched=0, no_candidate=0, log=[],
                   cand_built=0, cand_suffix_collision=0, cand_adopted=0, cand_gain=0.0, cand_seconds=0.0)
from multi_robot_multi_goal_planning.planners.shortcut_allocation import remove_interpolated_nodes  # noqa: E402


def _transitions(path):
    out = []
    for i in range(len(path) - 1):
        ma, mb = path[i].mode, path[i + 1].mode
        if ma == mb:
            continue
        for r_idx, (ta, tb) in enumerate(zip(ma.task_ids, mb.task_ids)):
            if ta != tb:
                out.append((i, r_idx, int(ta)))
    return out


class Record(BidirectionalRRTstar):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        if a.goal_swap and self.shortcut_allocator is not None:
            self.shortcut_allocator = SwapAllocator(self)
        self._focus = None
        self._tries = {}
        self._pool = []
        self._pool_time = 0.0
        self._t_first = None
        self._last_inc = None  # (path, cost, assignment) of the current incumbent

    # --- candidate pool -------------------------------------------------------------------------------------------
    def _pool_add(self, path, cost, source):
        if not a.pool:
            return
        asg = {k: v[0] for k, v in assignment(path).items()}
        c = cpb_of(asg)
        if c >= self.operation.cost:
            pool_stats["rejected_bound"] += 1; return
        for e in self._pool:
            if e["asg"] == asg:  # same goals: keep the cheaper plan
                pool_stats["merged"] += 1
                if cost < e["cost"]:
                    e.update(path=with_duplicates(path), cost=float(cost), stale=0)
                return
        self._pool.append(dict(path=with_duplicates(path), cost=float(cost), cpb=c, asg=asg, chunks=0, stale=0,
                               source=source))
        pool_stats["added_" + source] += 1
        self._pool.sort(key=lambda e: e["cpb"])
        del self._pool[a.pool_size:]

    def _pool_prune(self):
        n = len(self._pool)
        self._pool = [e for e in self._pool if e["cpb"] < self.operation.cost]
        pool_stats["pruned"] += n - len(self._pool)

    def _pool_chunk(self):
        e = self._pool[0]  # lowest bound
        out, _ = robot_mode_shortcut(env, e["path"], 100, run_choice="tree_compatible", should_stop=self._planning_expired,
                                     interpolation_resolution=0.5, resolution=env.collision_resolution,
                                     tolerance=env.collision_tolerance)
        c = path_cost(out, env.cost)
        pool_stats["chunks"] += 1; e["chunks"] += 1
        if c < e["cost"] - 1e-9:
            e["path"], e["cost"], e["stale"] = out, float(c), 0
            pool_stats["improved"] += 1
        else:
            e["stale"] += 1
        if e["cost"] < self.operation.cost:
            self._pool.remove(e)
            pool_stats["adopted"] += 1; pool_stats["gain"] += float(self.operation.cost - e["cost"])
            pool_stats["log"].append(dict(t=time.perf_counter() - t0, cost=e["cost"], incumbent=float(self.operation.cost),
                                          cpb=e["cpb"], chunks=e["chunks"], source=e["source"]))
            final = remove_interpolated_nodes(e["path"]) if self.config.remove_redundant_nodes else e["path"]
            self.update_results_tracking(e["cost"], final)
            self.tree_extension(final)
        elif e["stale"] >= 10:  # no progress in 10 chunks: drop
            self._pool.remove(e); pool_stats["stale"] += 1

    # --- root focus ----------------------------------------------------------------------------------------------
    def _focus_root_status(self, f):
        """Did the tree make a transition node with the focus goal in the task's mode, and its cost-to-come vs the
        incumbent's cost-to-come at the same transition."""
        G = f["guide"]; st = G["states"][G["jt"]]; mode = st.mode; idx = G["idx"]
        g = goalsets[f["task"]][f["goal_idx"]]
        tree = self.trees.get(mode)
        best_c = np.inf
        for nid in self.transition_node_ids.get(mode, ()):
            n = (tree.subtree.get(nid) or tree.subtree_b.get(nid)) if tree is not None else None
            if n is not None and np.max(np.abs(n.state.q.state()[idx] - g)) < 1e-9:
                best_c = min(best_c, float(n.cost))
        path = self.operation.path_shortcutting
        inc = np.inf
        for i in range(len(path) - 1):
            if path[i].mode == mode and path[i + 1].mode != mode:
                inc = float(path_cost(path[:i + 1], env.cost)); break
        return dict(root_node=bool(np.isfinite(best_c) or best_c != np.inf and best_c is not None) if best_c != np.inf else False,
                    root_cost_to_come=best_c if np.isfinite(best_c) else None, incumbent_cost_to_come=inc)

    def _focus_root_node(self, f):
        G = f["guide"]; mode = G["states"][G["jt"]].mode; idx = G["idx"]
        g = goalsets[f["task"]][f["goal_idx"]]
        tree = self.trees.get(mode)
        best = None
        for nid in self.transition_node_ids.get(mode, ()):
            n = (tree.subtree.get(nid) or tree.subtree_b.get(nid)) if tree is not None else None
            if n is not None and np.isfinite(n.cost) and np.max(np.abs(n.state.q.state()[idx] - g)) < 1e-9:
                if best is None or n.cost < best.cost:
                    best = n
        return best

    def _evaluate_focus_root(self, f):
        """Full plan through the focus root, polished, adopted if cheaper. Returns True if adopted."""
        n_f = self._focus_root_node(f)
        if n_f is None:
            return False
        t_start = time.perf_counter()
        # prefix: tree route start -> n_f, transition states doubled as in generate_path
        pre, n = [], n_f
        while n is not None:
            pre.append(n.state)
            if n.parent is not None and n.parent.state.mode != n.state.mode:
                pre.append(State(n.parent.state.q, n.state.mode))
            n = n.parent
        pre = pre[::-1]
        if pre[0].mode != env.start_mode:
            return False
        inc = self.operation.path_shortcutting
        trans = _transitions(inc)
        hit = [(i, ri) for (i, ri, tt) in trans if tt == f["task"]]
        if not hit:
            return False
        i_t, r_idx = hit[0]
        nxt = [i for (i, ri, _) in trans if ri == r_idx and i > i_t]
        e = nxt[0] if nxt else len(inc) - 1
        idx = f["guide"]["idx"]; g = n_f.state.q.state()[idx]
        m_next = inc[i_t + 1].mode
        stretch = interpolate_path(inc[i_t + 1:e + 1], 0.25)
        q_e = stretch[-1].q.state()[idx]
        suf = [State(n_f.state.q, m_next)]
        for k in range(1, len(stretch)):
            q = stretch[k].q.state().copy()
            s_ = k / (len(stretch) - 1)
            q[idx] = g + s_ * (q_e - g)
            suf.append(State(stretch[k].q.from_flat(q), stretch[k].mode))
        cand = pre + suf + inc[e + 1:]
        focus_stats["cand_built"] += 1
        if not env.is_path_collision_free(cand, resolution=env.collision_resolution, tolerance=env.collision_tolerance):
            focus_stats["cand_suffix_collision"] += 1
            focus_stats["cand_seconds"] += time.perf_counter() - t_start
            return False
        if a.pool:  # refined later in the pool, if its bound allows
            self._pool_add(cand, path_cost(cand, env.cost), "focus")
            focus_stats["cand_seconds"] += time.perf_counter() - t_start
            return False
        pol, res = robot_mode_shortcut(env, cand, a.focus_polish, run_choice="tree_compatible",
                                       should_stop=self._planning_expired, interpolation_resolution=0.5,
                                       resolution=env.collision_resolution, tolerance=env.collision_tolerance)
        c = path_cost(pol, env.cost)
        focus_stats["cand_seconds"] += time.perf_counter() - t_start
        f.setdefault("cand", []).append(dict(raw=float(path_cost(cand, env.cost)), polished=float(c),
                                             incumbent=float(self.operation.cost)))
        if c < self.operation.cost:
            focus_stats["cand_adopted"] += 1; focus_stats["cand_gain"] += float(self.operation.cost - c)
            final = remove_interpolated_nodes(pol) if self.config.remove_redundant_nodes else pol
            self.update_results_tracking(c, final)
            self.tree_extension(final)
            return True
        return False

    def _end_episode(self, success):
        f = self._focus
        if f is not None and not success and (a.focus_polish or a.pool):
            self._focus = None  # update_results_tracking below must not end it twice
            try:
                success = self._evaluate_focus_root(f)
            finally:
                self._focus = f
        if f is not None:
            status = self._focus_root_status(f) if not success else {}
            focus_stats["log"].append(dict(task=f["task"], goal=f["goal_idx"], samples=a.focus_len - f["left"],
                                           success=success, t=time.perf_counter() - t0, cand=f.get("cand"), **status))
            focus_stats["switched"] += int(success)
        self._focus = None

    def _guide(self, path, t, g_new):
        trans = _transitions(path)
        hit = [(i, ri) for (i, ri, tt) in trans if tt == t]
        if not hit:
            return None
        i_t, r_idx = hit[0]
        prev = [i for (i, ri, _) in trans if ri == r_idx and i < i_t]
        nxt = [i for (i, ri, _) in trans if ri == r_idx and i > i_t]
        p = prev[-1] + 1 if prev else 0
        e = nxt[0] if nxt else len(path) - 1
        idx = base.robot_idx[robot_of[t][0]]
        new, jt, p2, e2 = reroute(path, p, i_t, e, idx, g_new, False, False, None, densify=True)
        return dict(states=new[p2:e2 + 1], jt=jt - p2, idx=idx)

    def _new_episode(self, path):
        trans = _transitions(path)
        cands = [x for x in trans if len(goalsets.get(x[2], ())) > 1 and len(robot_of[x[2]]) == 1]
        if not cands:
            focus_stats["no_candidate"] += 1
            return False
        if a.focus_cpb:
            asg = {k: v[0] for k, v in assignment(path).items()}
            c0 = cpb_of(asg)
            opts = []
            for (_, _, t_) in cands:
                for j_ in range(len(goalsets[t_])):
                    if j_ != asg.get(t_, 0):
                        dc = cpb_of({**asg, t_: j_}) - c0
                        if dc < -1e-9:
                            opts.append((t_, j_, -dc / (1 + self._tries.get((t_, j_), 0))))
            focus_stats["cpb_options"] = focus_stats.get("cpb_options", 0) + len(opts)
            if not opts:
                focus_stats["no_improving_swap"] = focus_stats.get("no_improving_swap", 0) + 1
                return False
            wts = np.array([o[2] for o in opts]); pick = opts[int(np.random.choice(len(opts), p=wts / wts.sum()))]
            t, j = pick[0], pick[1]
            self._tries[(t, j)] = self._tries.get((t, j), 0) + 1
        else:
            i_t, r_idx, t = cands[np.random.randint(len(cands))]
            idx = base.robot_idx[robot_of[t][0]]
            cur = path[i_t].q.state()[idx]
            others = [j for j, g in enumerate(goalsets[t]) if np.max(np.abs(g - cur)) > 1e-9]
            if not others:
                return False
            j = others[np.random.randint(len(others))]
        guide = self._guide(path, t, goalsets[t][j])
        if guide is None:
            return False
        self._focus = dict(task=t, goal_idx=j, left=a.focus_len, path_id=id(path), guide=guide)
        focus_stats["episodes"] += 1
        return True

    def _focus_sample(self):
        path = self.operation.path_shortcutting
        if not path:
            return None
        f = self._focus
        if f is not None and f["left"] <= 0:
            self._end_episode(False); f = None
        if f is None:
            if not self._new_episode(path):
                return None
            f = self._focus
        if f["path_id"] != id(path):  # incumbent changed: same pair, new guide
            g = self._guide(path, f["task"], goalsets[f["task"]][f["goal_idx"]])
            if g is None:
                self._end_episode(False); return None
            f["guide"], f["path_id"] = g, id(path)
        f["left"] -= 1
        focus_stats["samples"] += 1
        G = f["guide"]
        if np.random.random() < a.focus_trans:
            focus_stats["transition_samples"] += 1
            st = G["states"][G["jt"]]
            return State(st.q, st.mode)
        st = G["states"][np.random.randint(len(G["states"]))]
        q = st.q.state().copy()
        q[G["idx"]] += np.random.normal(0.0, a.focus_sigma, len(G["idx"]))
        q = np.clip(q, env.limits[0], env.limits[1])
        return State(st.q.from_flat(q), st.mode)

    def sample_state(self, mode=None):
        if a.pool and self.operation.init_sol and self._pool:
            now = time.perf_counter()
            if self._t_first is None:
                self._t_first = now
            if self._pool_time < a.pool * (now - self._t_first):
                self._pool_chunk()
                self._pool_time += time.perf_counter() - now
                pool_stats["seconds"] = self._pool_time
        if a.root_focus and mode is None and self.operation.init_sol and np.random.random() < a.root_focus:
            st = self._focus_sample()
            if st is not None:
                if self.shortcut_allocator is not None:
                    self.shortcut_allocator.resume()
                return st
        return super().sample_state(mode)

    def convert_node_to_transition_node(self, mode, n, *, local_rewiring=False):
        if not (a.log_insertions and self.operation.init_sol and history):
            return super().convert_node_to_transition_node(mode, n, local_rewiring=local_rewiring)
        before = len(n.children)
        super().convert_node_to_transition_node(mode, n, local_rewiring=local_rewiring)
        try:
            nxt = [m for m in self.env.get_next_modes(n.state.q, mode) if m in self.trees]
        except Exception:
            return
        for m in nxt:
            done = [int(ta) for ta, tb in zip(mode.task_ids, m.task_ids) if ta != tb]
            if not done or len(goalsets.get(done[0], ())) < 2:
                continue
            t = done[0]; idx = np.concatenate([base.robot_idx[r] for r in robot_of[t]])
            q = n.state.q.state(); g = int(np.argmin([np.max(np.abs(q[idx] - x)) for x in goalsets[t]]))
            tree = self.trees[m]; sub = "A" if tree.order == 1 else "B"
            batch = tree.get_batch_subtree(sub)
            ids = tree.get_node_ids_subtree(sub)
            d = _rb.batch_config_dist(n.state.q, batch, self.config.distance_metric)
            d = d[ids != n.id]
            V = tree.get_number_of_nodes_in_tree()
            r = min(self.gamma_rrtstar * (np.log(V) / V) ** (1 / self.d), self.connection_radius(m)) if V > 1 else 0.0
            insert_log.append(dict(t=time.perf_counter() - t0, task=t, goal=g,
                                   incumbent_goal=int(history[-1]["goals"].get(str(t), -1)), tree=int(len(d)),
                                   radius=float(r), near=int(np.sum(d <= r)), nn=float(d.min()) if len(d) else None,
                                   rewired=len(n.children) - before))

    def save_tree_data(self):
        pass

    def update_results_tracking(self, cost, path):
        super().update_results_tracking(cost, path)
        el = time.perf_counter() - t0
        if path and self.env.is_terminal_mode(path[-1].mode) and el <= a.seconds and np.isfinite(cost):
            if not history or cost < history[-1]["cost"]:
                asg = assignment(path)
                if a.pool:
                    if self._t_first is None:
                        self._t_first = time.perf_counter()
                    goals_now = {k: v[0] for k, v in asg.items()}
                    if self._last_inc is not None and self._last_inc[2] != goals_now:
                        self._pool_add(self._last_inc[0], self._last_inc[1], "incumbent")
                    self._last_inc = (list(path), float(cost), goals_now)
                    self._pool_prune()
                f = getattr(self, "_focus", None)
                if f is not None and asg.get(f["task"], (None,))[0] == f["goal_idx"]:
                    self._end_episode(True)
                history.append(dict(seconds=el, cost=float(cost), goals={str(k): v[0] for k, v in sorted(asg.items())},
                                    max_goal_dist=max((v[1] for v in asg.values()), default=0.0)))
                paths.setdefault("first", list(path)); paths["final"] = list(path)




def install_cpb_prior():
    """--cpb-prior / --cpb-soft: GoalSet.sample on the planned env weighted towards the bound-minimizing assignment."""
    tp = time.perf_counter()
    runs = [cpb_descent({}), cpb_descent(arm_dp_choice())]
    best, b = min(runs, key=lambda x: x[1])
    info = dict(cpb_original=cpb_of({}), cpb_from_original=runs[0][1], cpb_from_dp=runs[1][1], cpb_best=b,
                assignment={str(k): int(v) for k, v in sorted(best.items())}, weights={})

    def weighted(goal, w):
        def sample(mode):
            return goal.goals[int(np.random.choice(len(goal.goals), p=w))]
        return sample
    for k, t in enumerate(env.tasks):
        if not (hasattr(t.goal, "goals") and len(t.goal.goals) > 1):
            continue
        n = len(t.goal.goals); j = best.get(k, 0)
        if a.cpb_soft:
            d = np.array([cpb_of({**best, k: i}) - b for i in range(n)])
            w = np.exp(-d / (a.cpb_soft * b)); w /= w.sum()
        else:
            w = np.full(n, (1 - a.cpb_prior) / (n - 1)); w[j] = a.cpb_prior
        t.goal.sample = weighted(t.goal, w)
        info["weights"][str(k)] = [round(float(x), 4) for x in w]
    info["seconds"] = time.perf_counter() - tp
    return info


ac0 = ac()
t0 = time.perf_counter()
cpb_prior_info = install_cpb_prior() if (a.cpb_prior or a.cpb_soft) else None
planner = Record(env, cfg)
try:
    planner.plan(RuntimeTerminationCondition(a.seconds - (time.perf_counter() - t0)), optimize=True)
except Exception as e:
    import traceback
    print("planner exception", type(e).__name__, e)
    traceback.print_exc()
    planner_error = f"{type(e).__name__}: {e}"
else:
    planner_error = None
wall = time.perf_counter() - t0
res = dict(scene=a.scene, backend=a.backend, seed=a.seed, seconds=a.seconds, setup_s=setup_s, wall_s=wall,
           ac_online=[ac0, ac()], config=dataclasses.asdict(cfg), overrides=overrides,
           goalset_sizes={str(k): len(v) for k, v in goalsets.items()}, history=history, goal_prior=a.goal_prior,
           goal_swap=a.goal_swap, swap_polish=a.swap_polish, swap_stats=swap_stats, planner_error=planner_error,
           root_focus=dict(p=a.root_focus, length=a.focus_len, sigma=a.focus_sigma, trans=a.focus_trans,
                           polish=a.focus_polish),
           cpb_prior=dict(p=a.cpb_prior, soft=a.cpb_soft, info=cpb_prior_info),
           focus_stats=focus_stats, pool=dict(share=a.pool, size=a.pool_size, focus_cpb=a.focus_cpb), pool_stats=pool_stats,
           allocator_stats=getattr(getattr(planner, "shortcut_allocator", None), "stats", None),
           solved=bool(history), validation={}, insert_log=insert_log)
for name, path in paths.items():
    res["validation"][name] = validate(env, path)
    (a.out.parent / f"{a.out.stem}-{name}-path.json").write_text(json.dumps(
        [dict(q=s.q.state().tolist(), task_ids=[int(x) for x in s.mode.task_ids]) for s in path]))
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(res))
h = history
print(f"{a.scene} s{a.seed}: " + (f"first {h[0]['cost']:.2f} @{h[0]['seconds']:.1f}s final {h[-1]['cost']:.2f} "
      f"({len(h)} improvements) non-original goals in final {sum(1 for v in h[-1]['goals'].values() if v)}"
      + (f" swaps {swap_stats}" if a.goal_swap else "")
      + (f" focus {dict((k, v) for k, v in focus_stats.items() if k != 'log')}" if a.root_focus else "")
      + (f" pool {dict((k, v) for k, v in pool_stats.items() if k != 'log')}" if a.pool else "")
      if h else "no solution"))
