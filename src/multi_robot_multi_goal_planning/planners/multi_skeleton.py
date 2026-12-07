"""CPB-screened Successive Halving multi-skeleton planner with live tree resume.

Accelerates multi-schedule planning across both tabletop manipulation scenes
(pack / unpack / stack) and RoboBallet multi-arm welding scenes by combining:
  1. Pure-numpy velocity-scaled + dwell critical-path lower bound (CPB) screening
     directly from candidate skeleton dicts (~0.3 ms/skeleton, no MuJoCo build).
  2. Makespan-balanced + 2-opt TSP + bottleneck-rebalanced welding skeleton
     generation for unordered target sets.
  3. Successive Halving (SHA) with dynamic CPB pruning (skipping any skeleton
     whose CPB >= current incumbent makespan) and live ``BidirectionalRRTstar``
     tree resumption (``resume=True``) so promoted schedules keep 100% of their
     RRT* trees and shortcutting statistics.
"""

from __future__ import annotations

import copy
import random
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

PANDA_V_MAX_DEFAULT = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61], dtype=np.float64)


def _vel_dist(qa: NDArray, qb: NDArray, inv_vel: NDArray) -> float:
    return float(np.max(np.abs(qb - qa) * inv_vel))


def _task_dwell_s(task: dict, gripper_dwell_s: float, weld_dwell_s: float) -> float:
    act = task.get("action")
    name = str(task.get("name", ""))
    if act in ("pick", "place"):
        return float(gripper_dwell_s)
    if name.startswith("weld_"):
        return float(weld_dwell_s)
    return 0.0


def skeleton_cpb_lower_bound(
    instance: dict,
    *,
    vel_limits: NDArray = PANDA_V_MAX_DEFAULT,
    use_dwell: bool = True,
    gripper_dwell_s: float = 0.2,
    weld_dwell_s: float = 0.5,
) -> Tuple[float, float, List[float]]:
    """Compute velocity-scaled multi-IK critical-path lower bound (seconds) from an instance dict.

    Returns ``(cpb_task_s, sum_robot_s, per_robot_s)`` in < 1 ms without building MuJoCo.
    For DAGs with cross-robot dependencies, performs a topological earliest-completion
    pass combining each robot's multi-IK shortest-path lower bound with precedence waits.
    """
    n_r = int(instance["robots"])
    inv_vel = 1.0 / np.asarray(vel_limits, dtype=np.float64)
    q_start = np.asarray(instance["start_pose"], dtype=np.float64)[: len(inv_vel)]
    tasks = instance.get("tasks", [])
    deps = instance.get("dependencies", [])

    per_r_tasks: List[List[Tuple[int, dict]]] = [[] for _ in range(n_r)]
    name_to_idx: Dict[str, int] = {}
    for idx, t in enumerate(tasks):
        r = int(t["robot"])
        per_r_tasks[r].append((idx, t))
        name_to_idx[str(t["name"])] = idx

    # Extract candidate arrays for each task
    cands_list: List[NDArray] = []
    dwell_list: List[float] = []
    for t in tasks:
        raw_c = t.get("q_candidates") or [t["q"]]
        arr = np.asarray(raw_c, dtype=np.float64)[:, : len(inv_vel)]
        cands_list.append(arr)
        dwell_list.append(_task_dwell_s(t, gripper_dwell_s, weld_dwell_s) if use_dwell else 0.0)

    # Check if cross-robot dependencies exist
    preds: Dict[int, List[int]] = {i: [] for i in range(len(tasks))}
    for b_name, a_name in deps:
        if b_name in name_to_idx and a_name in name_to_idx:
            preds[name_to_idx[a_name]].append(name_to_idx[b_name])

    # Exact per-robot multi-IK DP (min time to finish each task i in robot r's chain)
    # dp_end[task_idx] = array of min completion times ending at each candidate j of task_idx
    dp_end: Dict[int, NDArray] = {}
    # Also compute predecessor task within same robot
    same_r_prev: Dict[int, Optional[int]] = {}
    for r in range(n_r):
        prev_t: Optional[int] = None
        for idx, _ in per_r_tasks[r]:
            same_r_prev[idx] = prev_t
            prev_t = idx

    # Topological order combining same-robot chain + cross-robot deps
    indeg = [0] * len(tasks)
    succs: List[List[int]] = [[] for _ in range(len(tasks))]
    for i in range(len(tasks)):
        all_p = set(preds[i])
        if same_r_prev[i] is not None:
            all_p.add(same_r_prev[i])
        indeg[i] = len(all_p)
        for p in all_p:
            succs[p].append(i)

    queue = [i for i in range(len(tasks)) if indeg[i] == 0]
    topo: List[int] = []
    while queue:
        u = queue.pop(0)
        topo.append(u)
        for v in succs[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)

    for i in topo:
        C_cur = cands_list[i]  # (M_i, D)
        dw = dwell_list[i]
        p_same = same_r_prev[i]
        if p_same is None:
            # First task of this robot: from q_start
            d0 = np.max(np.abs(C_cur - q_start[None, :]) * inv_vel[None, :], axis=1)
            arr_t = d0
        else:
            C_prev = cands_list[p_same]  # (M_p, D)
            dp_p = dp_end[p_same]  # (M_p,)
            # Check if coupled approach_lift (pre/act/post on same object with identical cand count)
            n_cur = str(tasks[i]["name"])
            n_prev = str(tasks[p_same]["name"])
            coupled = (
                len(C_cur) == len(C_prev)
                and (
                    (n_prev.startswith("pre_") and n_cur == n_prev[4:])
                    or (n_cur.startswith("post_") and n_prev == n_cur[5:])
                )
            )
            if coupled:
                step = np.max(np.abs(C_cur - C_prev) * inv_vel[None, :], axis=1)
                arr_t = dp_p + step
            else:
                # Pairwise velocity-scaled distance matrix (M_p, M_i)
                diff = np.abs(C_prev[:, None, :] - C_cur[None, :, :]) * inv_vel[None, None, :]
                dmat = np.max(diff, axis=2)
                arr_t = np.min(dp_p[:, None] + dmat, axis=0)

        # Cross-robot dependency earliest start: task i cannot finish before any cross-dep finishes
        dep_wait = 0.0
        for p_dep in preds[i]:
            if p_dep in dp_end:
                dep_wait = max(dep_wait, float(np.min(dp_end[p_dep])))
        dp_end[i] = np.maximum(arr_t, dep_wait) + dw

    per_robot_s: List[float] = []
    for r in range(n_r):
        if not per_r_tasks[r]:
            per_robot_s.append(0.0)
        else:
            last_idx = per_r_tasks[r][-1][0]
            per_robot_s.append(float(np.min(dp_end[last_idx])))

    cpb_task_s = max(per_robot_s) if per_robot_s else 0.0
    sum_robot_s = float(sum(per_robot_s))
    return cpb_task_s, sum_robot_s, per_robot_s


def _tour_time_exact_ik(
    q_start: NDArray,
    target_ids: Sequence[int],
    banks_r: Sequence[List[NDArray]],
    inv_vel: NDArray,
    dwell_s: float,
) -> float:
    """Exact multi-IK DP duration for one robot visiting ``target_ids`` in order."""
    if not target_ids:
        return 0.0
    prev_c = np.asarray([q_start], dtype=np.float64)
    dp = np.zeros(1, dtype=np.float64)
    for t in target_ids:
        cur_c = np.asarray(banks_r[t], dtype=np.float64)
        diff = np.abs(prev_c[:, None, :] - cur_c[None, :, :]) * inv_vel[None, None, :]
        dmat = np.max(diff, axis=2)
        dp = np.min(dp[:, None] + dmat, axis=0) + dwell_s
        prev_c = cur_c
    return float(np.min(dp))


def _two_opt_robot_tour(
    q_start: NDArray,
    seq: List[int],
    banks_r: Sequence[List[NDArray]],
    inv_vel: NDArray,
    dwell_s: float,
    max_passes: int = 8,
) -> Tuple[List[int], float]:
    """Fast 2-opt + single-node relocate local search on one robot's weld tour."""
    best = list(seq)
    best_t = _tour_time_exact_ik(q_start, best, banks_r, inv_vel, dwell_s)
    m = len(best)
    if m <= 2:
        return best, best_t
    for _ in range(max_passes):
        improved = False
        # 2-opt segment reversals
        for i in range(m - 1):
            for j in range(i + 1, m):
                cand = best[:i] + best[i : j + 1][::-1] + best[j + 1 :]
                ct = _tour_time_exact_ik(q_start, cand, banks_r, inv_vel, dwell_s)
                if ct < best_t - 1e-5:
                    best = cand
                    best_t = ct
                    improved = True
        # Relocate single target
        for i in range(m):
            item = best[i]
            rem = best[:i] + best[i + 1 :]
            for j in range(m):
                if j == i:
                    continue
                cand = rem[:j] + [item] + rem[j:]
                ct = _tour_time_exact_ik(q_start, cand, banks_r, inv_vel, dwell_s)
                if ct < best_t - 1e-5:
                    best = cand
                    best_t = ct
                    improved = True
                    break
        if not improved:
            break
    return best, best_t


def generate_makespan_welding_skeletons(
    base_instance: dict,
    *,
    cuarms_data: Optional[str],
    n_skeletons: int,
    ik_options: int = 8,
    seed: int = 0,
    vel_limits: NDArray = PANDA_V_MAX_DEFAULT,
    weld_dwell_s: float = 0.5,
) -> List[dict]:
    """Generate diverse, makespan-balanced, 2-opt TSP welding skeletons.

    Always includes ``base_instance`` as entry 0 so results never regress below
    the canonical skeleton. Uses min-max cumulative-time assignment, 2-opt multi-IK
    tour optimization, and bottleneck target rebalancing across reachable arms.
    """
    if n_skeletons <= 1 or not cuarms_data:
        return [base_instance]

    from multi_robot_multi_goal_planning.problems.mujoco.envs.cuarms.scenes import (
        load_cuarms_roboballet_data,
        resolve_cuarms_data,
    )
    from multi_robot_multi_goal_planning.problems.mujoco.envs.roboballet.env import (
        RoboBalletEnvironment,
    )
    from multi_robot_multi_goal_planning.problems.mujoco.envs.roboballet.instances import (
        default_assets,
    )

    root = resolve_cuarms_data(cuarms_data)
    if root is None:
        return [base_instance]

    robots = int(base_instance["robots"])
    targets = len(base_instance["targets"])
    episode = int(base_instance.get("episode", 0))
    rb = load_cuarms_roboballet_data(root, robots, targets, episode)
    inv_vel = 1.0 / np.asarray(vel_limits, dtype=np.float64)
    q_start = np.asarray(base_instance.get("start_pose", rb["start_pose"]), dtype=np.float64)[: len(inv_vel)]

    probe = copy.deepcopy(base_instance)
    probe["tasks"] = []
    env_check = RoboBalletEnvironment(default_assets(), probe, geometry="panda_spheres")
    n_goals_raw, best_q_raw = rb["n_goals"], rb["best_q"]
    banks: List[List[List[NDArray]]] = [[[] for _ in range(targets)] for _ in range(robots)]
    try:
        for t in range(targets):
            for r in range(robots):
                idx = env_check.robot_idx[env_check.robots[r]]
                for k in range(int(n_goals_raw[t, r])):
                    q = np.asarray(best_q_raw[t, r, k], dtype=np.float64)[: len(inv_vel)]
                    if not np.all(np.isfinite(q)):
                        continue
                    full = env_check.start_pos.state().copy()
                    full[idx] = q
                    if env_check.is_collision_free(full, env_check.start_mode):
                        banks[r][t].append(q)
                        if len(banks[r][t]) >= max(1, ik_options):
                            break
    finally:
        env_check.close()

    # Precompute min pairwise velocity-scaled distances per robot (and from q_start)
    start_d = np.full((robots, targets), np.inf, dtype=np.float64)
    for r in range(robots):
        for t in range(targets):
            if banks[r][t]:
                arr = np.asarray(banks[r][t], dtype=np.float64)
                start_d[r, t] = float(np.min(np.max(np.abs(arr - q_start[None, :]) * inv_vel[None, :], axis=1)))

    reachable_robots = [[r for r in range(robots) if banks[r][t]] for t in range(targets)]
    if any(len(rr) == 0 for rr in reachable_robots):
        return [base_instance]

    def _to_instance(seqs: List[List[int]]) -> dict:
        # Interleave round-robin across robots for balanced DAG presentation
        tasks_out = []
        max_len = max((len(s) for s in seqs), default=0)
        for step in range(max_len):
            for r in range(robots):
                if step < len(seqs[r]):
                    t = seqs[r][step]
                    q_cands = [q.tolist() for q in banks[r][t][: max(1, ik_options)]]
                    tasks_out.append(
                        dict(
                            name=f"weld_{t:02d}",
                            robot=int(r),
                            target=int(t),
                            q=q_cands[0],
                            q_candidates=q_cands,
                        )
                    )
        inst = copy.deepcopy(base_instance)
        inst["tasks"] = tasks_out
        return inst

    def _rebalance(seqs: List[List[int]], max_iters: int = 20) -> Tuple[List[List[int]], List[float]]:
        seqs = [list(s) for s in seqs]
        times = [_tour_time_exact_ik(q_start, seqs[r], banks[r], inv_vel, weld_dwell_s) for r in range(robots)]
        for _ in range(max_iters):
            r_max = int(np.argmax(times))
            t_max = times[r_max]
            if len(seqs[r_max]) <= 1:
                break
            best_move = None
            best_gain = 1e-4
            # Try moving one target from bottleneck r_max to a faster reachable arm
            for pos_i, t in enumerate(seqs[r_max]):
                alt_arms = [r for r in reachable_robots[t] if r != r_max and times[r] < t_max - 0.1]
                if not alt_arms:
                    continue
                rem_src = seqs[r_max][:pos_i] + seqs[r_max][pos_i + 1 :]
                t_src_new = _tour_time_exact_ik(q_start, rem_src, banks[r_max], inv_vel, weld_dwell_s)
                for r_dst in alt_arms:
                    # Try best insertion position in r_dst
                    best_ins_t = float("inf")
                    best_ins_seq = None
                    for ins_k in range(len(seqs[r_dst]) + 1):
                        cand_dst = seqs[r_dst][:ins_k] + [t] + seqs[r_dst][ins_k:]
                        t_dst_new = _tour_time_exact_ik(q_start, cand_dst, banks[r_dst], inv_vel, weld_dwell_s)
                        if t_dst_new < best_ins_t:
                            best_ins_t = t_dst_new
                            best_ins_seq = cand_dst
                    new_pair_max = max(t_src_new, best_ins_t)
                    gain = t_max - new_pair_max
                    if gain > best_gain:
                        best_gain = gain
                        best_move = (r_max, rem_src, t_src_new, r_dst, best_ins_seq, best_ins_t)
            if best_move is None:
                break
            r_src, s_src, ts_new, r_dst, s_dst, td_new = best_move
            seqs[r_src] = s_src
            times[r_src] = ts_new
            seqs[r_dst] = s_dst
            times[r_dst] = td_new
        # Final 2-opt polish on every robot
        for r in range(robots):
            seqs[r], times[r] = _two_opt_robot_tour(q_start, seqs[r], banks[r], inv_vel, weld_dwell_s)
        return seqs, times

    # Extract baseline signature
    base_seqs: List[List[int]] = [[] for _ in range(robots)]
    for t_dict in base_instance.get("tasks", []):
        if "target" in t_dict:
            base_seqs[int(t_dict["robot"])].append(int(t_dict["target"]))
    seen = {tuple(tuple(s) for s in base_seqs)}
    out: List[dict] = [base_instance]

    # Candidate 1: Pure 2-opt + rebalance on baseline assignment!
    if all(len(s) > 0 for s in base_seqs):
        opt_base, _ = _rebalance(base_seqs)
        sig_b = tuple(tuple(s) for s in opt_base)
        if sig_b not in seen:
            seen.add(sig_b)
            out.append(_to_instance(opt_base))

    rng = np.random.default_rng(int(seed) + 1729)
    max_attempts = max(n_skeletons * 4, 24)
    for attempt in range(max_attempts):
        if len(out) >= n_skeletons:
            break
        # Min-max greedy randomized assignment with varying noise temperature
        temp = 0.0 if attempt == 0 else (0.15 + 0.65 * ((attempt % 6) / 5.0))
        # Assign scarce targets (only 1 reachable arm) first or greedily by least-loaded arm
        seqs: List[List[int]] = [[] for _ in range(robots)]
        cur_q = [q_start.copy() for _ in range(robots)]
        cum_t = np.zeros(robots, dtype=np.float64)
        unassigned = set(range(targets))

        # First assign targets reachable by only 1 arm
        for t in sorted(list(unassigned)):
            if len(reachable_robots[t]) == 1:
                r = reachable_robots[t][0]
                seqs[r].append(t)
                unassigned.remove(t)
        for r in range(robots):
            if seqs[r]:
                seqs[r], cum_t[r] = _two_opt_robot_tour(q_start, seqs[r], banks[r], inv_vel, weld_dwell_s, max_passes=3)
                cur_q[r] = banks[r][seqs[r][-1]][0]

        while unassigned:
            # Pick robot with smallest cum_t that can reach >=1 remaining target
            cand_r = [r for r in range(robots) if any(banks[r][t] for t in unassigned)]
            if not cand_r:
                break
            r_scores = [cum_t[r] + (rng.uniform(0.0, temp) if temp > 0 else 0.0) for r in cand_r]
            r = cand_r[int(np.argmin(r_scores))]
            avail_t = [t for t in sorted(unassigned) if banks[r][t]]
            best_t = None
            best_q = None
            best_sc = float("inf")
            for t in avail_t:
                arr = np.asarray(banks[r][t], dtype=np.float64)
                dists = np.max(np.abs(arr - cur_q[r][None, :]) * inv_vel[None, :], axis=1)
                k_best = int(np.argmin(dists))
                d_val = float(dists[k_best])
                # Slight scarcity bonus: prefer taking targets few other robots can reach
                scarcity = 0.12 / max(1, len(reachable_robots[t]))
                sc = d_val - scarcity + (rng.uniform(0.0, temp) if temp > 0 else 0.0)
                if sc < best_sc:
                    best_sc = sc
                    best_t = t
                    best_q = arr[k_best]
            seqs[r].append(best_t)
            cum_t[r] += _vel_dist(cur_q[r], best_q, inv_vel) + weld_dwell_s
            cur_q[r] = best_q
            unassigned.remove(best_t)

        if unassigned:
            continue
        seqs, _ = _rebalance(seqs)
        sig = tuple(tuple(s) for s in seqs)
        if sig not in seen:
            seen.add(sig)
            out.append(_to_instance(seqs))

    return out


def plan_multi_skeleton_sha(
    skel_insts: List[dict],
    *,
    total_budget_s: float,
    planner_cfg: dict,
    seed: int,
    backend: str = "comotion",
    use_time_cost: bool = True,
    use_dwell: bool = True,
    gripper_dwell_s: float = 0.2,
    weld_dwell_s: float = 0.5,
    vel_limits: NDArray = PANDA_V_MAX_DEFAULT,
    max_screen: Optional[int] = None,
    stage1_frac: float = 0.25,
    stage2_frac: float = 0.25,
) -> dict:
    """Run CPB-screened Successive Halving with live BidirectionalRRTstar tree resume.

    Returns a summary dict matching ``_plan_single_instance`` plus SHA telemetry
    (``skels_pool``, ``skels_screened``, ``skels_pruned_cpb``, ``skels_solved``,
    ``winner_idx``, ``winner_cpb_s``, ``best_instance``, ``best_robots``).
    """
    from multi_robot_multi_goal_planning.planners.planner_birrtstar import (
        BaseRRTConfig,
        BidirectionalRRTstar,
    )
    from multi_robot_multi_goal_planning.planners.termination_conditions import (
        RuntimeTerminationCondition,
    )
    from multi_robot_multi_goal_planning.problems.comotion.from_mujoco import (
        to_comotion_from_mujoco,
    )
    from multi_robot_multi_goal_planning.problems.costs.joint_space import JointSpaceLength
    from multi_robot_multi_goal_planning.problems.dwell import (
        _ParallelDwellBase,
        cuarms_dwell_map,
        verify_parallel_dwell_path,
        with_parallel_dwell,
    )
    from multi_robot_multi_goal_planning.problems.mujoco.envs.roboballet.env import (
        RoboBalletEnvironment,
    )
    from multi_robot_multi_goal_planning.problems.mujoco.envs.roboballet.instances import (
        default_assets,
    )

    def _compute_mk(path, env_plan) -> Tuple[float, float]:
        vel = np.tile(vel_limits, len(env_plan.robots))
        t_task = 0.0
        t_full = 0.0
        in_term = False
        if isinstance(env_plan, _ParallelDwellBase):
            for a, b in zip(path, path[1:]):
                if env_plan.is_terminal_mode(a.mode):
                    in_term = True
                qa, qb = a.q.state(), b.q.state()
                dt = max(
                    float(np.max(np.abs(qb[env_plan._phys_idx] - qa[env_plan._phys_idx]) / vel)),
                    float(np.max(np.abs(qb[env_plan._clock_idx] - qa[env_plan._clock_idx]))),
                )
                t_full += dt
                if not in_term:
                    t_task += dt
        else:
            for a, b in zip(path, path[1:]):
                if env_plan.is_terminal_mode(a.mode):
                    in_term = True
                dt = float(np.max(np.abs(b.q.state() - a.q.state()) / vel))
                t_full += dt
                if not in_term:
                    t_task += dt
        return t_task, t_full

    def _build_env_and_planner(inst: dict, sk_seed: int):
        env_mj = RoboBalletEnvironment(default_assets(), inst, geometry="panda_spheres")
        if use_time_cost:
            env_mj.cost = JointSpaceLength(
                metric="max",
                reduction="max",
                sum_weight=0.01,
                joint_scales=tuple(1.0 / np.asarray(vel_limits, dtype=float)),
            )
        env_plan = to_comotion_from_mujoco(env_mj) if backend == "comotion" else env_mj
        if use_dwell:
            dmap = cuarms_dwell_map(env_plan, gripper_s=gripper_dwell_s, weld_s=weld_dwell_s)
            env_plan = with_parallel_dwell(env_plan, dmap)
        random.seed(sk_seed)
        np.random.seed(sk_seed)
        cfg = BaseRRTConfig(**copy.deepcopy(planner_cfg))
        planner = BidirectionalRRTstar(env_plan, cfg)
        return env_mj, env_plan, planner

    t_wall0 = time.perf_counter()

    # Step 1: Pure-numpy CPB screening across entire pool (< 20 ms)
    scored = []
    for idx, inst in enumerate(skel_insts):
        cpb_t, sum_r, _ = skeleton_cpb_lower_bound(
            inst,
            vel_limits=vel_limits,
            use_dwell=use_dwell,
            gripper_dwell_s=gripper_dwell_s,
            weld_dwell_s=weld_dwell_s,
        )
        scored.append((cpb_t, sum_r, idx, inst))

    # Pick top K_screen by CPB (always including canonical idx=0 for safety)
    if max_screen is None:
        if total_budget_s <= 20.0:
            max_screen = 6
        elif total_budget_s <= 60.0:
            max_screen = 8
        else:
            max_screen = 10
    k_screen = min(len(scored), max(1, int(max_screen)))
    scored_sorted = sorted(scored, key=lambda x: (x[0], x[1], x[2]))
    chosen = scored_sorted[:k_screen]
    if all(x[2] != 0 for x in chosen):
        base_entry = next(x for x in scored if x[2] == 0)
        chosen[-1] = base_entry
        chosen.sort(key=lambda x: (x[0], x[1], x[2]))

    # Anytime tracking
    best_mk_task = float("inf")
    best_entry: Optional[dict] = None
    trace_times: List[float] = []
    trace_costs: List[float] = []
    trace_mk_task: List[float] = []
    t_init: Optional[float] = None
    init_cost: Optional[float] = None
    cum_plan_s = 0.0
    skels_pruned_cpb = 0
    skels_solved = 0

    def _update_from_run(entry: dict, path, info, seg_start_s: float) -> None:
        nonlocal best_mk_task, best_entry, t_init, init_cost, skels_solved
        if not path:
            return
        env_plan = entry["env_plan"]
        if isinstance(env_plan, _ParallelDwellBase):
            ver = verify_parallel_dwell_path(path, env_plan, vel_limits_per_robot=vel_limits)
            ok = bool(ver["valid"]) and bool(env_plan.is_valid_plan(path))
        else:
            ok = bool(env_plan.is_valid_plan(path))
        if not ok:
            return
        if not entry["solved"]:
            skels_solved += 1
        entry["solved"] = True
        entry["valid"] = True
        entry["path"] = path
        mk_t, mk_f = _compute_mk(path, env_plan)
        entry["mk_task"] = mk_t
        entry["mk_full"] = mk_f
        entry["final_cost"] = float(info["costs"][-1]) if info.get("costs") else mk_f
        raw_t = info.get("times") or []
        raw_c = info.get("costs") or []
        raw_p = info.get("paths") or []
        prior_el = entry["prior_plan_s"]
        if t_init is None and raw_t:
            t_init = seg_start_s + max(0.0, float(raw_t[0]) - prior_el)
            init_cost = float(raw_c[0]) if raw_c else mk_f
        # Emit new anytime records strictly from this stage
        for rt, rc, rp in zip(raw_t[entry["seen_trace"] :], raw_c[entry["seen_trace"] :], raw_p[entry["seen_trace"] :]):
            rm, _ = _compute_mk(rp, env_plan)
            if rm < best_mk_task - 1e-6:
                best_mk_task = rm
                t_at = seg_start_s + max(0.0, float(rt) - prior_el)
                trace_times.append(round(t_at, 5))
                trace_costs.append(round(float(rc), 5))
                trace_mk_task.append(round(rm, 5))
        entry["seen_trace"] = len(raw_t)
        if best_entry is None or mk_t < best_entry["mk_task"] - 1e-9:
            best_entry = entry
            if mk_t < best_mk_task - 1e-6:
                best_mk_task = mk_t
                trace_times.append(round(cum_plan_s, 5))
                trace_costs.append(round(entry["final_cost"], 5))
                trace_mk_task.append(round(mk_t, 5))

    # Stage 1: Screen top k_screen skeletons
    s1_total = max(0.5 * k_screen, float(total_budget_s) * stage1_frac)
    s1_each = min(3.5, max(0.55, s1_total / max(1, k_screen)))
    # Ensure Stage 1 doesn't consume more than 45% of total budget
    if s1_each * k_screen > 0.45 * total_budget_s:
        s1_each = max(0.35, 0.45 * total_budget_s / max(1, k_screen))

    live_entries: List[dict] = []
    k2_cap = max(2, min(3, k_screen // 3))
    try:
        for rank_i, (cpb_t, sum_r, orig_idx, inst) in enumerate(chosen):
            rem_total = float(total_budget_s) - cum_plan_s
            if rem_total <= 0.25:
                break
            # Dynamic CPB pruning: skip if provably unable to beat current incumbent
            if best_entry is not None and cpb_t >= best_entry["mk_task"] - 0.015:
                skels_pruned_cpb += 1
                continue
            env_mj, env_plan, planner = _build_env_and_planner(inst, seed * 100 + orig_idx)
            robots_list = list(env_mj.robots)
            if backend == "comotion":
                env_mj.close()
                env_mj = None
            entry = dict(
                orig_idx=orig_idx,
                cpb_s=cpb_t,
                sum_r=sum_r,
                inst=inst,
                robots=robots_list,
                env_mj=env_mj,
                env_plan=env_plan,
                planner=planner,
                solved=False,
                valid=False,
                path=[],
                mk_task=float("inf"),
                mk_full=float("inf"),
                final_cost=float("inf"),
                prior_plan_s=0.0,
                seen_trace=0,
            )
            seg_t0 = cum_plan_s
            bud = min(s1_each, rem_total)
            t0 = time.perf_counter()
            path, info = planner.plan(ptc=RuntimeTerminationCondition(bud), optimize=True, resume=False)
            dt = time.perf_counter() - t0
            cum_plan_s += dt
            _update_from_run(entry, path, info, seg_t0)
            entry["prior_plan_s"] = getattr(planner, "_elapsed_prior_s", dt)
            live_entries.append(entry)
            # Keep memory bounded: evict worst planner beyond top k2_cap immediately
            if len(live_entries) > k2_cap:
                live_entries.sort(key=lambda e: (0 if e["solved"] else 1, e["mk_task"], e["cpb_s"]))
                evicted = live_entries.pop()
                if evicted["env_mj"] is not None:
                    evicted["env_mj"].close()
                evicted["planner"] = None
                evicted["env_plan"] = None

        # Rank survivors (already bounded to <= k2_cap)
        live_entries.sort(key=lambda e: (0 if e["solved"] else 1, e["mk_task"], e["cpb_s"]))
        survivors = live_entries[:k2_cap]
        surv_ids = {id(e) for e in survivors}
        for e in live_entries:
            if id(e) not in surv_ids:
                if e["env_mj"] is not None:
                    e["env_mj"].close()
        live_entries = survivors

        # Stage 2: Resume top K2 survivors (if > 1 survivor and budget remains)
        rem_total = float(total_budget_s) - cum_plan_s
        if len(live_entries) > 1 and rem_total > 1.0:
            s2_total = min(rem_total * 0.40, float(total_budget_s) * stage2_frac)
            s2_each = s2_total / len(live_entries)
            for e in live_entries:
                rem_now = float(total_budget_s) - cum_plan_s
                if rem_now <= 0.25:
                    break
                if best_entry is not None and e is not best_entry and e["cpb_s"] >= best_entry["mk_task"] - 0.015:
                    skels_pruned_cpb += 1
                    continue
                seg_t0 = cum_plan_s
                bud = min(s2_each, rem_now)
                t0 = time.perf_counter()
                path, info = e["planner"].plan(
                    ptc=RuntimeTerminationCondition(bud), optimize=True, resume=True
                )
                dt = time.perf_counter() - t0
                cum_plan_s += dt
                _update_from_run(e, path, info, seg_t0)
                e["prior_plan_s"] = getattr(e["planner"], "_elapsed_prior_s", e["prior_plan_s"] + dt)

        # Pick Stage 3 winner (close all other survivors to free RAM)
        if live_entries:
            live_entries.sort(key=lambda e: (0 if e["solved"] else 1, e["mk_task"], e["cpb_s"]))
            winner = live_entries[0]
            for e in live_entries[1:]:
                if e["env_mj"] is not None:
                    e["env_mj"].close()
                e["planner"] = None
                e["env_plan"] = None
            live_entries = [winner]

            # Stage 3: Deep polish on #1 winner with all remaining budget!
            rem_now = float(total_budget_s) - cum_plan_s
            if rem_now > 0.2:
                seg_t0 = cum_plan_s
                t0 = time.perf_counter()
                path, info = winner["planner"].plan(
                    ptc=RuntimeTerminationCondition(rem_now), optimize=True, resume=True
                )
                dt = time.perf_counter() - t0
                cum_plan_s += dt
                _update_from_run(winner, path, info, seg_t0)

        final_best = best_entry
        best_robots = list(final_best["robots"]) if final_best is not None else []
        n_tasks = len(final_best["env_plan"].tasks) if (final_best is not None and final_best["env_plan"] is not None) else 0
        out_res = dict(
            solved=final_best is not None,
            valid_plan=bool(final_best["valid"]) if final_best else False,
            valid_mj=bool(final_best["valid"]) if final_best else False,
            t_init=t_init,
            init_cost=init_cost,
            final_cost=final_best["final_cost"] if final_best else None,
            mk_task=final_best["mk_task"] if final_best else None,
            mk_full=final_best["mk_full"] if final_best else None,
            plan_s=cum_plan_s,
            wall_s=time.perf_counter() - t_wall0,
            n_tasks=n_tasks,
            path=final_best["path"] if final_best else [],
            best_instance=final_best["inst"] if final_best else skel_insts[0],
            best_robots=best_robots,
            trace_times=trace_times,
            trace_costs=trace_costs,
            trace_mk_task=trace_mk_task,
            skels_pool=len(skel_insts),
            skels_screened=len(chosen),
            skels_pruned_cpb=skels_pruned_cpb,
            skels_solved=skels_solved,
            winner_idx=final_best["orig_idx"] if final_best else None,
            winner_cpb_s=round(final_best["cpb_s"], 4) if final_best else None,
            base_cpb_s=round(scored[0][0], 4) if scored else None,
            min_pool_cpb_s=round(scored_sorted[0][0], 4) if scored_sorted else None,
        )
    finally:
        for e in live_entries:
            try:
                e["env_mj"].close()
            except Exception:
                pass
    return out_res
