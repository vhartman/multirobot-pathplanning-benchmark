"""Elastic progress-space schedule compactor for DependencyGraphMixin environments.

Composite-space sampling-based planners (BiRRT*, RRT*) fix a global interleaving of
independent robots' mode transitions when discovering a path. Standard constant-task
shortcutting (``robot_mode_shortcut``) can only straighten robots *within* their
existing task intervals and cannot slide one robot's mode transition earlier than an
unrelated robot's mode transition. On multi-arm DAG problems (e.g., 4–8 arm welding,
multi-cube packing/unpacking, hold), this artificial serialization can double the
makespan even when every individual robot's path is already short.

This module extracts each robot's local-time trajectory ``q_r(tau_r)`` along its own
task chain (preserving exact dwell durations and velocity limits) and represents the
composite schedule as a monotone progress matrix ``tau[k, r]``. It then performs
deadlock-free, window-local elastic shifts of ``tau[:, r]`` subject to:
  1. exact cross-robot DAG precedence constraints from ``env.graph``;
  2. exact mode reconstruction via ``env.get_next_modes`` whenever any robot crosses a
     task boundary (preserving ``ConditionalGoal`` branch identity and scenegraphs);
  3. exact collision checking strictly inside the modified window ``[k1..k2]``; and
  4. strict ``env.cost`` improvement before accepting the resulting path.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from multi_robot_multi_goal_planning.problems.planning_env import BaseProblem, Mode, State
from multi_robot_multi_goal_planning.problems.util import path_cost

from .shortcutting import remove_interpolated_nodes


def _extract_robot_timelines(env: BaseProblem, path: List[State]) -> List[dict]:
    """Extract per-robot local-time curves ``q_r(tau_r)`` and task completion timestamps."""
    n_r = len(env.robots)
    slices = [tuple(int(x) for x in s) for s in env.get_start_pos()._array_slice]
    geom = getattr(env.cost, "joint_norm_geometry", None)
    is_euclid = bool(geom is not None and geom.metric == "euclidean")
    full_scales = env.cost.scale_vector(len(path[0].q.state())) if geom is not None else None

    def _seg_dt(r_idx: int, qa: NDArray, qb: NDArray) -> float:
        diff = qb - qa
        if full_scales is not None:
            s, e = slices[r_idx]
            diff = diff * full_scales[s:e]
        if is_euclid:
            return float(np.sqrt(np.dot(diff, diff)))
        return float(np.max(np.abs(diff)))

    timelines: List[dict] = []
    for r in range(n_r):
        s, e = slices[r]
        q0 = path[0].q.state()[s:e].copy()
        ts = [0.0]
        qs = [q0]
        task_seq = [int(path[0].mode.task_ids[r])]
        task_end_t: List[float] = []
        for i in range(len(path) - 1):
            ta = int(path[i].mode.task_ids[r])
            tb = int(path[i + 1].mode.task_ids[r])
            qb = path[i + 1].q.state()[s:e]
            if ta != tb:
                task_end_t.append(ts[-1])
                task_seq.append(tb)
                if float(np.max(np.abs(qb - qs[-1]))) > 1e-12:
                    dt = _seg_dt(r, qs[-1], qb)
                    ts.append(ts[-1] + dt)
                    qs.append(qb.copy())
            else:
                dt = _seg_dt(r, qs[-1], qb)
                if dt > 1e-12:
                    ts.append(ts[-1] + dt)
                    qs.append(qb.copy())
        task_end_t.append(ts[-1])
        timelines.append(
            dict(
                ts=np.asarray(ts, dtype=np.float64),
                qs=np.vstack(qs).astype(np.float64),
                task_seq=task_seq,
                task_end_t=task_end_t,
                total_t=float(ts[-1]),
                slice=(s, e),
            )
        )
    return timelines


def _eval_robot(tl: dict, tau: float) -> NDArray:
    ts = tl["ts"]
    qs = tl["qs"]
    if tau <= 0.0 or len(ts) == 1:
        return qs[0]
    if tau >= ts[-1]:
        return qs[-1]
    ix = int(np.searchsorted(ts, tau, side="right")) - 1
    ix = min(max(0, ix), len(ts) - 2)
    dt = ts[ix + 1] - ts[ix]
    if dt <= 1e-15:
        return qs[ix + 1]
    u = (tau - ts[ix]) / dt
    return (1.0 - u) * qs[ix] + u * qs[ix + 1]


def _extract_dag_deps(env: BaseProblem) -> Dict[int, set[int]]:
    graph = getattr(env, "graph", None)
    if graph is None or not hasattr(graph, "dependencies"):
        return {}
    name_to_id = {t.name: k for k, t in enumerate(env.tasks)}
    deps: Dict[int, set[int]] = {}
    for name, pnames in graph.dependencies.items():
        if name not in name_to_id:
            continue
        k = name_to_id[name]
        deps[k] = {name_to_id[p] for p in pnames if p in name_to_id}
    return deps


def _extract_initial_progress(
    env: BaseProblem, path: List[State], timelines: List[dict], dt_grid: float
) -> NDArray:
    n_r = len(env.robots)
    slices = [tl["slice"] for tl in timelines]
    geom = getattr(env.cost, "joint_norm_geometry", None)
    is_euclid = bool(geom is not None and geom.metric == "euclidean")
    full_scales = env.cost.scale_vector(len(path[0].q.state())) if geom is not None else None

    def _seg_dt(r_idx: int, qa: NDArray, qb: NDArray) -> float:
        diff = qb - qa
        if full_scales is not None:
            s, e = slices[r_idx]
            diff = diff * full_scales[s:e]
        if is_euclid:
            return float(np.sqrt(np.dot(diff, diff)))
        return float(np.max(np.abs(diff)))

    cur_tau = np.zeros(n_r, dtype=np.float64)
    rows = [cur_tau.copy()]
    for i in range(len(path) - 1):
        if path[i].mode != path[i + 1].mode:
            continue
        dts = np.zeros(n_r, dtype=np.float64)
        for r in range(n_r):
            s, e = slices[r]
            dts[r] = _seg_dt(r, path[i].q.state()[s:e], path[i + 1].q.state()[s:e])
        step_t = float(np.max(dts))
        if step_t <= 1e-12:
            continue
        n_sub = max(1, int(np.ceil(step_t / dt_grid)))
        for s_i in range(1, n_sub + 1):
            rows.append(cur_tau + (s_i / float(n_sub)) * dts)
        cur_tau = cur_tau + dts
    tau = np.vstack(rows)
    for r in range(n_r):
        tau[:, r] = np.clip(tau[:, r], 0.0, timelines[r]["total_t"])
        tau[-1, r] = timelines[r]["total_t"]
    return tau


def _materialize_window(
    env: BaseProblem,
    tau_slice: NDArray,
    timelines: List[dict],
    start_mode: Mode,
    start_u: List[int],
    *,
    expected_end_mode: Optional[Mode] = None,
) -> Optional[Tuple[List[State], Mode, List[int]]]:
    """Materialize States strictly for ``tau_slice[0..L]`` starting in ``(start_mode, start_u)``."""
    n_r = tau_slice.shape[1]
    from_flat = env.get_start_pos().from_flat
    dim = len(env.get_start_pos().state())

    def _q_at(tau_vec: NDArray) -> NDArray:
        q = np.empty(dim, dtype=np.float64)
        for r in range(n_r):
            s, e = timelines[r]["slice"]
            q[s:e] = _eval_robot(timelines[r], float(tau_vec[r]))
        return q

    u_idx = list(start_u)
    cur_mode = start_mode
    q0 = from_flat(_q_at(tau_slice[0]))
    out: List[State] = [State(q0, cur_mode)]

    def _try_advance_modes(tau_vec: NDArray, q_cfg) -> bool:
        nonlocal cur_mode
        while True:
            ready = []
            for r in range(n_r):
                if u_idx[r] < len(timelines[r]["task_seq"]) - 1:
                    if tau_vec[r] >= timelines[r]["task_end_t"][u_idx[r]] - 1e-9:
                        ready.append(r)
            if not ready:
                return True
            if not env.is_transition(q_cfg, cur_mode):
                return False
            nxts = env.get_next_modes(q_cfg, cur_mode)
            if not nxts:
                return False
            best_m = None
            best_adv = 0
            for m in nxts:
                adv = 0
                ok = True
                for r in range(n_r):
                    ct = int(cur_mode.task_ids[r])
                    nt = int(m.task_ids[r])
                    if nt != ct:
                        if r in ready and nt == timelines[r]["task_seq"][u_idx[r] + 1]:
                            adv += 1
                        else:
                            ok = False
                            break
                if ok and adv > best_adv:
                    best_adv = adv
                    best_m = m
            if best_m is None:
                return False
            for r in range(n_r):
                if int(best_m.task_ids[r]) != int(cur_mode.task_ids[r]):
                    u_idx[r] += 1
            cur_mode = best_m
            out.append(State(q_cfg, cur_mode))

    for k in range(tau_slice.shape[0] - 1):
        t0 = tau_slice[k]
        t1 = tau_slice[k + 1]
        if float(np.max(t1 - t0)) <= 1e-12:
            continue
        fracs = {1.0}
        for r in range(n_r):
            d_r = t1[r] - t0[r]
            if d_r <= 1e-12:
                continue
            for u in range(u_idx[r], len(timelines[r]["task_seq"]) - 1):
                te = timelines[r]["task_end_t"][u]
                if t0[r] - 1e-12 < te <= t1[r] + 1e-12:
                    a = min(1.0, max(0.0, (te - t0[r]) / d_r))
                    if a > 1e-10:
                        fracs.add(a)
        for a in sorted(fracs):
            tv = t0 + a * (t1 - t0)
            for r in range(n_r):
                if u_idx[r] < len(timelines[r]["task_seq"]) - 1:
                    te = timelines[r]["task_end_t"][u_idx[r]]
                    if abs(tv[r] - te) < 1e-8:
                        tv[r] = te
            q_cfg = from_flat(_q_at(tv))
            out.append(State(q_cfg, cur_mode))
            if not _try_advance_modes(tv, q_cfg):
                return None

    if expected_end_mode is not None and cur_mode != expected_end_mode:
        return None
    return out, cur_mode, u_idx


def _check_window_cf(
    env: BaseProblem,
    states: List[State],
    resolution: float,
    tolerance: float,
) -> bool:
    return bool(
        env.is_path_collision_free(
            states,
            resolution=resolution,
            tolerance=tolerance,
            check_start_and_end=True,
            check_edges_in_order=True,
            binary_order=False,
        )
    )


def _compute_grid_modes(
    env: BaseProblem, tau: NDArray, timelines: List[dict]
) -> Optional[Tuple[List[Mode], List[List[int]]]]:
    n_r = tau.shape[1]
    modes: List[Mode] = [env.start_mode]
    us: List[List[int]] = [[0] * n_r]
    cur_m = env.start_mode
    cur_u = [0] * n_r
    for k in range(tau.shape[0] - 1):
        res = _materialize_window(env, tau[k : k + 2], timelines, cur_m, cur_u)
        if res is None:
            return None
        _, cur_m, cur_u = res
        modes.append(cur_m)
        us.append(list(cur_u))
    return modes, us


def dag_compact_chunk(
    env: BaseProblem,
    path: List[State],
    *,
    budget_s: float = 0.35,
    dt_grid: float = 0.14,
    max_rounds: int = 8,
    resolution: Optional[float] = None,
    tolerance: Optional[float] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Tuple[List[State], float]:
    """Run one bounded elastic DAG compaction chunk on ``path``.

    Returns ``(new_path, cost_gain)``. Guaranteed never to increase ``path_cost``
    and only returns strictly collision-free, DAG-valid paths.
    """
    if (
        getattr(env, "graph", None) is None
        or not path
        or len(path) < 3
        or len(env.robots) < 2
    ):
        return path, 0.0

    geom = getattr(env.cost, "joint_norm_geometry", None)
    if geom is None or geom.reduction != "max":
        return path, 0.0

    n_r = len(env.robots)
    term_tid = next(
        (k for k, t in enumerate(env.tasks) if t.name == "terminal"),
        len(env.tasks) - 1,
    )
    for k, t in enumerate(env.tasks):
        if k != term_tid and len(t.robots) != 1:
            return path, 0.0

    res = float(env.collision_resolution if resolution is None else resolution)
    tol = float(env.collision_tolerance if tolerance is None else tolerance)
    deadline = time.monotonic() + float(budget_s)

    def _expired() -> bool:
        return time.monotonic() >= deadline or (
            should_stop is not None and should_stop()
        )

    orig_cost = float(path_cost(path, env.cost))
    timelines = _extract_robot_timelines(env, path)
    lb_full = max(tl["total_t"] for tl in timelines)
    sum_w = float(geom.sum_weight)
    lb_cost = lb_full + sum_w * sum(tl["total_t"] for tl in timelines)
    # Already within 1.5% of the single-robot lower bound: skip immediately
    if orig_cost <= lb_cost * 1.015:
        return path, 0.0

    deps = _extract_dag_deps(env)
    task_owner: Dict[int, int] = {}
    for r in range(n_r):
        for tk in timelines[r]["task_seq"]:
            if tk != term_tid:
                task_owner[tk] = r

    cross_deps: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    rev_cross_deps: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for r in range(n_r):
        for u, tk in enumerate(timelines[r]["task_seq"]):
            if tk == term_tid:
                continue
            cd = [
                (task_owner[p], p)
                for p in deps.get(tk, ())
                if p in task_owner and task_owner[p] != r
            ]
            if cd:
                cross_deps[(r, u)] = cd
                for pr, p_tid in cd:
                    p_u = timelines[pr]["task_seq"].index(p_tid)
                    rev_cross_deps.setdefault((pr, p_u), []).append((r, u))

    tau = _extract_initial_progress(env, path, timelines, dt_grid=dt_grid)
    gm = _compute_grid_modes(env, tau, timelines)
    if gm is None:
        return path, 0.0
    grid_modes, grid_us = gm
    totals = np.array([tl["total_t"] for tl in timelines], dtype=np.float64)

    def _tau_cost(tau_mat: NDArray) -> Tuple[float, float]:
        diffs = np.diff(tau_mat, axis=0)
        mk = float(np.sum(np.max(diffs, axis=1)))
        # Slight tie-breaker favoring pulling ANY robot earlier to unlock downstream slack
        slack_tie = 1e-4 * float(np.mean(np.sum(totals[None, :] - tau_mat, axis=0)))
        return mk + slack_tie, mk

    cur_score, cur_mk = _tau_cost(tau)
    best_tau = tau.copy()
    best_mk = cur_mk

    def _dep_caps_for_robot(tau_mat: NDArray, r: int) -> NDArray:
        M1 = tau_mat.shape[0]
        cap = np.full(M1, timelines[r]["total_t"], dtype=np.float64)
        for u in range(len(timelines[r]["task_seq"])):
            cd = cross_deps.get((r, u))
            if not cd:
                continue
            k_ready = 0
            for pr, p_tid in cd:
                p_u = timelines[pr]["task_seq"].index(p_tid)
                p_end = timelines[pr]["task_end_t"][p_u]
                k_p = int(np.searchsorted(tau_mat[:, pr], p_end - 1e-9, side="left"))
                k_ready = max(k_ready, k_p)
            t_lim = 0.0 if u == 0 else timelines[r]["task_end_t"][u - 1]
            if k_ready > 0:
                cap[:k_ready] = np.minimum(cap[:k_ready], t_lim)
        return cap

    def _dep_floors_for_robot(tau_mat: NDArray, r: int) -> NDArray:
        """Minimum allowed tau[k, r] so pushing r later never violates outgoing cross-deps."""
        M1 = tau_mat.shape[0]
        flr = np.zeros(M1, dtype=np.float64)
        for u in range(len(timelines[r]["task_seq"])):
            rcd = rev_cross_deps.get((r, u))
            if not rcd:
                continue
            t_end = timelines[r]["task_end_t"][u]
            k_needed = M1
            for dr, d_u in rcd:
                d_start = 0.0 if d_u == 0 else timelines[dr]["task_end_t"][d_u - 1]
                k_d = int(np.searchsorted(tau_mat[:, dr], d_start + 1e-9, side="right")) - 1
                k_needed = min(k_needed, max(0, k_d))
            if k_needed < M1:
                flr[k_needed:] = np.maximum(flr[k_needed:], t_end)
        return flr

    def _pull_window(
        tau_mat: NDArray, r: int, k1: int, k2: int, boost: float = 1.0
    ) -> NDArray:
        cand = tau_mat.copy()
        caps = _dep_caps_for_robot(tau_mat, r)
        orig_dts = np.max(np.diff(tau_mat[k1 : k2 + 1], axis=0), axis=1)
        avail = boost * orig_dts
        t_hi = float(tau_mat[k2, r])
        for i in range(k2 - k1):
            k = k1 + i
            nxt = min(cand[k, r] + avail[i], float(caps[k + 1]), t_hi)
            cand[k + 1, r] = max(cand[k, r], nxt)
        return cand

    def _push_window(tau_mat: NDArray, r: int, k1: int, k2: int) -> NDArray:
        """Delay robot r as much as possible inside [k1..k2] (used for yield shifts)."""
        cand = tau_mat.copy()
        flrs = _dep_floors_for_robot(tau_mat, r)
        orig_dts = np.max(np.diff(tau_mat[k1 : k2 + 1], axis=0), axis=1)
        t_lo = float(tau_mat[k1, r])
        for i in range(k2 - k1 - 1, -1, -1):
            k = k1 + i
            prv = max(cand[k + 1, r] - orig_dts[i], float(flrs[k]), t_lo)
            cand[k, r] = min(cand[k + 1, r], prv)
        return cand

    def _try_window_cand(tau_cand: NDArray, k1: int, k2: int) -> bool:
        nonlocal tau, grid_modes, grid_us, cur_score, cur_mk, best_tau, best_mk
        new_score, new_mk = _tau_cost(tau_cand)
        if new_score >= cur_score - 1e-5:
            return False
        res_win = _materialize_window(
            env,
            tau_cand[k1 : k2 + 1],
            timelines,
            grid_modes[k1],
            grid_us[k1],
            expected_end_mode=grid_modes[k2],
        )
        if res_win is None:
            return False
        st_win, _, _ = res_win
        if not _check_window_cf(env, st_win, res, tol):
            return False
        cur_m = grid_modes[k1]
        cur_u = list(grid_us[k1])
        new_m_slice = [cur_m]
        new_u_slice = [list(cur_u)]
        for kk in range(k1, k2):
            step_res = _materialize_window(env, tau_cand[kk : kk + 2], timelines, cur_m, cur_u)
            if step_res is None:
                return False
            _, cur_m, cur_u = step_res
            new_m_slice.append(cur_m)
            new_u_slice.append(list(cur_u))
        tau = tau_cand
        grid_modes[k1 : k2 + 1] = new_m_slice
        grid_us[k1 : k2 + 1] = new_u_slice
        cur_score, cur_mk = new_score, new_mk
        if cur_mk < best_mk - 1e-6:
            best_mk = cur_mk
            best_tau = tau.copy()
        return True

    def _compress_grid() -> None:
        nonlocal tau, grid_modes, grid_us
        keep = [0]
        for k in range(1, tau.shape[0]):
            if float(np.max(tau[k] - tau[keep[-1]])) > 1e-9 or k == tau.shape[0] - 1:
                keep.append(k)
        if len(keep) < tau.shape[0]:
            tau = tau[keep]
            grid_modes = [grid_modes[k] for k in keep]
            grid_us = [grid_us[k] for k in keep]

    for rnd in range(max_rounds):
        if _expired():
            break
        improved = False
        M = tau.shape[0] - 1
        if M < 2:
            break
        step_diffs = np.diff(tau, axis=0)
        step_max = np.max(step_diffs, axis=1, keepdims=True)
        bn_counts = np.sum(step_diffs >= step_max - 1e-9, axis=0)
        robot_order = list(np.argsort(-bn_counts))
        # Least-bottleneck robots are yield candidates when a bottleneck pull collides
        yield_cands = [int(r) for r in np.argsort(bn_counts)[:2]]

        if n_r >= 6:
            chunk_schedule = (8, 4, 2) if rnd < 2 else (12, 6, 3)
        elif n_r >= 4:
            chunk_schedule = (2, 4, 1, 8) if rnd < 2 else (4, 8)
        else:
            chunk_schedule = (1, 2, 4, 8) if rnd < 2 else (2, 4, 8)
        for r in robot_order:
            if _expired():
                break
            r = int(r)
            for n_chunks in chunk_schedule:
                if _expired():
                    break
                if n_chunks == 1:
                    wins = [(0, M)]
                else:
                    step_w = max(2, M // n_chunks)
                    offset = (step_w // 2) if (rnd % 2 == 1) else 0
                    wins = []
                    k1 = offset
                    while k1 < M - 1:
                        k2 = min(M, k1 + step_w)
                        if k2 - k1 >= 2:
                            wins.append((k1, k2))
                        k1 += step_w
                win_improved = False
                for k1, k2 in wins:
                    if _expired():
                        break
                    if tau[k2, r] - tau[k1, r] <= 1e-6:
                        continue
                    fast_w = _pull_window(tau, r, k1, k2, boost=1.0)
                    accepted_here = False
                    for alpha in (1.0, 0.5, 0.25):
                        cand = tau.copy()
                        cand[k1 : k2 + 1, r] = (1.0 - alpha) * tau[k1 : k2 + 1, r] + alpha * fast_w[k1 : k2 + 1, r]
                        cand[k1 : k2 + 1, r] = np.maximum.accumulate(cand[k1 : k2 + 1, r])
                        if _try_window_cand(cand, k1, k2):
                            improved = True
                            win_improved = True
                            accepted_here = True
                            break
                    # If pulling bottleneck robot r failed on a sub-window, try a joint
                    # pull(r) + yield(r_slack) to let a slack robot step aside!
                    if not accepted_here and n_chunks >= 2 and bn_counts[r] > 0:
                        for ry in yield_cands:
                            if ry == r or _expired():
                                continue
                            if tau[k2, ry] - tau[k1, ry] <= 1e-6:
                                continue
                            push_y = _push_window(tau, ry, k1, k2)
                            cand = tau.copy()
                            cand[k1 : k2 + 1, r] = 0.5 * tau[k1 : k2 + 1, r] + 0.5 * fast_w[k1 : k2 + 1, r]
                            cand[k1 : k2 + 1, r] = np.maximum.accumulate(cand[k1 : k2 + 1, r])
                            cand[k1 : k2 + 1, ry] = 0.5 * tau[k1 : k2 + 1, ry] + 0.5 * push_y[k1 : k2 + 1, ry]
                            cand[k1 : k2 + 1, ry] = np.maximum.accumulate(cand[k1 : k2 + 1, ry])
                            if _try_window_cand(cand, k1, k2):
                                improved = True
                                win_improved = True
                                break
                if n_chunks == 1 and win_improved:
                    break
        _compress_grid()
        if not improved:
            break

    if best_mk >= cur_mk - 1e-9 and best_mk >= orig_cost - 1e-6:
        # Check whether best_tau strictly beats orig_cost
        pass
    res_fin = _materialize_window(env, best_tau, timelines, env.start_mode, [0] * n_r)
    if res_fin is None:
        return path, 0.0
    raw_st, _, _ = res_fin
    if not env.done(raw_st[-1].q, raw_st[-1].mode):
        return path, 0.0
    final_st = remove_interpolated_nodes(raw_st)
    if not _check_window_cf(env, final_st, res, tol):
        if _check_window_cf(env, raw_st, res, tol):
            final_st = raw_st
        else:
            return path, 0.0
    new_cost = float(path_cost(final_st, env.cost))
    if new_cost < orig_cost - 1e-6:
        return final_st, orig_cost - new_cost
    return path, 0.0
