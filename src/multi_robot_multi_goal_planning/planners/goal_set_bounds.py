"""Lower-bound goal-set analysis, strictly-positive sampling priors, and admissible remaining-cost bounds.

All sampling priors computed here mix a Gibbs/softmax weighting over lower-bound
marginal penalties with a strictly positive uniform floor ``min_uniform > 0``,
guaranteeing ``p_k(j) >= min_uniform / |G_k| > 0`` for every goal ``j`` in every
``GoalSet``. Together with admissible per-robot backward-DP remaining-cost lower
bounds, this preserves both probabilistic completeness and asymptotic optimality
of sampling-based planners (RRT*, BiRRT*, PRM, AIT*/EIT*).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from multi_robot_multi_goal_planning.problems.core.goals import (
    ConditionalGoal,
    GoalSet,
    SingleGoal,
)
from multi_robot_multi_goal_planning.problems.planning_env import BaseProblem


def _goal_list(task) -> Optional[List[NDArray]]:
    """Return finite list of 1-D goal vectors for SingleGoal / GoalSet / ConditionalGoal, else None."""
    g = task.goal
    if isinstance(g, SingleGoal):
        return [np.asarray(g.goal, dtype=np.float64).reshape(-1)]
    if isinstance(g, (GoalSet, ConditionalGoal)) and len(g.goals) > 0:
        return [np.asarray(x, dtype=np.float64).reshape(-1) for x in g.goals]
    return None


def _pair_dist_matrix(
    a: NDArray, b: NDArray, is_euclid: bool, scales: Optional[NDArray] = None
) -> NDArray:
    """Pairwise distances between rows of ``a`` (N, d) and ``b`` (M, d)."""
    diff = a[:, None, :] - b[None, :, :]
    if scales is not None:
        diff = diff * scales[None, None, :]
    if is_euclid:
        return np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
    return np.max(np.abs(diff), axis=2)


class GoalSetBounds:
    """Per-robot DP, fast critical-path lower bounds, and entry-conditioned priors."""

    def __init__(
        self,
        env: BaseProblem,
        *,
        prior_mode: str = "cpb_soft",
        temp: float = 0.005,
        min_uniform: float = 0.05,
        arm_weight: float = 0.25,
    ) -> None:
        if prior_mode not in ("none", "cpb_soft", "dp_soft"):
            raise ValueError("prior_mode must be 'none', 'cpb_soft', or 'dp_soft'")
        if not np.isfinite(temp) or temp <= 0.0:
            raise ValueError("temp must be finite and positive")
        if not np.isfinite(min_uniform) or not (0.0 < min_uniform <= 1.0):
            raise ValueError("min_uniform must be in (0, 1]")
        if not np.isfinite(arm_weight) or arm_weight < 0.0:
            raise ValueError("arm_weight must be finite and nonnegative")

        t0 = time.perf_counter()
        self.env = env
        self.prior_mode = prior_mode
        self.temp = float(temp)
        self.min_uniform = float(min_uniform)
        self.arm_weight = float(arm_weight)
        self.geom = getattr(env.cost, "joint_norm_geometry", None)
        self.is_euclid = bool(self.geom is not None and self.geom.metric == "euclidean")
        self.is_max = bool(self.geom is not None and self.geom.reduction == "max")
        self.sum_weight = float(self.geom.sum_weight) if self.geom is not None else 0.0

        tasks = getattr(env, "tasks", ())
        self._task_id_by_obj: Dict[int, int] = {id(t): k for k, t in enumerate(tasks)}
        self._start_q = env.get_start_pos().state().astype(np.float64, copy=False)
        self._robot_to_idx: Dict[str, int] = {r: i for i, r in enumerate(env.robots)}
        self._robot_slices: List[Tuple[int, int]] = [
            tuple(int(x) for x in s) for s in env.get_start_pos()._array_slice
        ]
        self._robot_scales: List[Optional[NDArray]] = [None] * len(env.robots)
        if self.geom is not None and getattr(self.geom, "joint_scales", None) is not None:
            full_s = env.cost.scale_vector(len(self._start_q))
            self._robot_scales = [
                np.ascontiguousarray(full_s[s:e]) for (s, e) in self._robot_slices
            ]

        # Pre-extracted goal arrays per task id: task_id -> list of (r_idx, goals_2d (K, d_r))
        self._task_robot_goals: Dict[int, List[Tuple[int, NDArray]]] = {}
        self._goal_counts: Dict[int, int] = {}
        for k, task in enumerate(tasks):
            glist = _goal_list(task)
            if glist is None:
                continue
            self._goal_counts[k] = len(glist)
            gmat = np.vstack(glist)
            parts: List[Tuple[int, NDArray]] = []
            off = 0
            for r in task.robots:
                dim = env.robot_dims[r]
                parts.append(
                    (self._robot_to_idx[r], np.ascontiguousarray(gmat[:, off : off + dim]))
                )
                off += dim
            self._task_robot_goals[k] = parts

        self.seq: Optional[List[int]] = None
        self.is_dag: bool = False
        self._dag_preds: Dict[int, List[int]] = {}
        self._ordered_robots: Optional[set[int]] = None
        raw_seq = getattr(env, "sequence", None)
        if raw_seq is not None:
            self.seq = [int(k) for k in raw_seq]
        else:
            graph = getattr(env, "graph", None)
            if graph is not None and hasattr(graph, "dependencies"):
                topo, preds, ordered_robots = self._extract_dag_order(graph, tasks)
                if topo:
                    self.seq = topo
                    self.is_dag = True
                    self._dag_preds = preds
                    self._ordered_robots = ordered_robots

        # Per-robot backward/forward DP over sequence/DAG tasks with finite goals.
        # robot_bwd_dp[r_idx][task_id] = (goals_2d (K, d_r), bwd_tails (K,))
        self.robot_bwd_dp: List[Dict[int, Tuple[NDArray, NDArray]]] = [
            {} for _ in env.robots
        ]
        self.robot_fwd_dp: List[Dict[int, NDArray]] = [{} for _ in env.robots]
        self.dp_assignment: Dict[int, int] = {}
        # Root task_id -> list of (follower_task_id, mapping_list[j_root] -> j_follower)
        self._coupled_followers: Dict[int, List[Tuple[int, List[int]]]] = {}

        # Precomputed step distance tables along `seq` for O(len(seq)) table-lookup cpb().
        # Each entry: (task_id, [(r_idx, prev_task_id_or_neg1, dmat_2d_or_1d), ...])
        self._seq_steps: List[Tuple[int, List[Tuple[int, int, NDArray]]]] = []
        self._n_tasks = len(tasks)

        if self.geom is not None and self.seq is not None:
            self._compute_per_robot_dp()
            self._build_seq_step_tables()

        self.multi_tasks: List[int] = [
            k
            for k, n in self._goal_counts.items()
            if n > 1 and isinstance(tasks[k].goal, GoalSet)
        ]
        self.best_assignment: Dict[int, int] = {}
        self.orig_bound: float = float("nan")
        self.best_bound: float = float("nan")
        self.task_weights: Dict[int, NDArray] = {}
        self._task_cdfs: Dict[int, NDArray] = {}
        self._cond_cache: Dict[Tuple[int, int], Tuple[NDArray, NDArray]] = {}
        self.marginal_penalties: Dict[int, NDArray] = {}
        self.cpb_penalties: Dict[int, NDArray] = {}
        self.arm_penalties: Dict[int, NDArray] = {}

        if (
            self.geom is not None
            and self.seq is not None
            and self.multi_tasks
            and prior_mode != "none"
        ):
            self._compute_prior()

        self.compute_time_s = time.perf_counter() - t0

    @classmethod
    def from_env(
        cls,
        env: BaseProblem,
        *,
        prior_mode: str = "cpb_soft",
        temp: float = 0.005,
        min_uniform: float = 0.05,
        arm_weight: float = 0.25,
    ) -> Optional["GoalSetBounds"]:
        """Build GoalSetBounds when the environment exposes tasks and joint norm geometry."""
        if not hasattr(env, "tasks") or getattr(env.cost, "joint_norm_geometry", None) is None:
            return None
        has_goalset = any(
            isinstance(t.goal, GoalSet) and len(t.goal.goals) > 1 for t in env.tasks
        )
        if not has_goalset:
            return None
        return cls(
            env,
            prior_mode=prior_mode,
            temp=temp,
            min_uniform=min_uniform,
            arm_weight=arm_weight,
        )

    def _extract_dag_order(
        self, graph, tasks
    ) -> Tuple[List[int], Dict[int, List[int]], set[int]]:
        """Topological sort of a DependencyGraph plus per-robot total-order certification."""
        name_to_id = {t.name: k for k, t in enumerate(tasks)}
        deps_raw = graph.dependencies
        nodes = [name_to_id[name] for name in deps_raw if name in name_to_id]
        preds: Dict[int, List[int]] = {}
        succs: Dict[int, List[int]] = {k: [] for k in nodes}
        indeg: Dict[int, int] = {k: 0 for k in nodes}
        for name, pnames in deps_raw.items():
            if name not in name_to_id:
                continue
            k = name_to_id[name]
            plist = [name_to_id[pn] for pn in pnames if pn in name_to_id]
            preds[k] = plist
            indeg[k] = len(plist)
            for p in plist:
                succs[p].append(k)
        # Deterministic Kahn's topological sort
        ready = sorted(k for k, d in indeg.items() if d == 0)
        topo: List[int] = []
        while ready:
            u = ready.pop(0)
            topo.append(u)
            for v in succs.get(u, ()):
                indeg[v] -= 1
                if indeg[v] == 0:
                    ready.append(v)
                    ready.sort()
        if len(topo) != len(nodes):
            return [], {}, set()

        # Ancestor sets in topological order to certify which robots have totally ordered chains
        ancestors: Dict[int, set[int]] = {}
        for k in topo:
            anc: set[int] = set()
            for p in preds.get(k, ()):
                anc.add(p)
                anc.update(ancestors[p])
            ancestors[k] = anc

        ordered_robots: set[int] = set()
        for r_idx, robot in enumerate(self.env.robots):
            r_tasks = [k for k in topo if robot in tasks[k].robots]
            if all(r_tasks[i] in ancestors[r_tasks[i + 1]] for i in range(len(r_tasks) - 1)):
                ordered_robots.add(r_idx)
        return topo, preds, ordered_robots

    def _compute_per_robot_dp(self) -> None:
        """Exact forward & backward chain DP per robot over finite-goal tasks in sequence/DAG."""
        assert self.seq is not None
        seq_counts: Dict[int, int] = {}
        for k in self.seq:
            seq_counts[k] = seq_counts.get(k, 0) + 1

        for r_idx in range(len(self.env.robots)):
            if self._ordered_robots is not None and r_idx not in self._ordered_robots:
                continue
            chain: List[Tuple[int, NDArray]] = []
            for k in self.seq:
                parts = self._task_robot_goals.get(k)
                if parts is None:
                    continue
                for pr_idx, g2d in parts:
                    if pr_idx == r_idx:
                        chain.append((k, g2d))
                        break
            if not chain:
                continue

            m = len(chain)
            # Precompute pairwise transition distance matrices along the robot's chain,
            # enforcing exact condition matching for ConditionalGoal steps (+inf on mismatch).
            step_dmats: List[NDArray] = []
            step_cond_maps: List[Optional[List[int]]] = []
            for i in range(m - 1):
                k_prev, g_prev = chain[i]
                k_nxt, g_nxt = chain[i + 1]
                dmat = _pair_dist_matrix(
                    g_prev, g_nxt, self.is_euclid, self._robot_scales[r_idx]
                )
                nxt_goal = self.env.tasks[k_nxt].goal
                if isinstance(nxt_goal, ConditionalGoal):
                    conds = np.vstack(nxt_goal.conditions)
                    cdist = _pair_dist_matrix(g_prev, conds, True)
                    match = cdist < 1e-5
                    if np.any(match):
                        dmat = np.where(match, dmat, np.inf)
                        cmap = [
                            int(np.argmin(cdist[j_p])) if np.any(match[j_p]) else 0
                            for j_p in range(g_prev.shape[0])
                        ]
                        step_cond_maps.append(cmap)
                    else:
                        step_cond_maps.append(None)
                else:
                    step_cond_maps.append(None)
                step_dmats.append(dmat)

            # Build transitive coupled chains rooted at each non-ConditionalGoal task
            i = 0
            while i < m - 1:
                if step_cond_maps[i] is not None:
                    root_k = chain[i][0]
                    cur_map = list(step_cond_maps[i])
                    followers: List[Tuple[int, List[int]]] = [(chain[i + 1][0], cur_map)]
                    j_step = i + 1
                    while j_step < m - 1 and step_cond_maps[j_step] is not None:
                        nxt_map = step_cond_maps[j_step]
                        cur_map = [nxt_map[idx_c] for idx_c in cur_map]
                        followers.append((chain[j_step + 1][0], cur_map))
                        j_step += 1
                    self._coupled_followers[root_k] = followers
                    i = j_step
                else:
                    i += 1

            bwd_list: List[NDArray] = [np.zeros(chain[-1][1].shape[0], dtype=np.float64)] * m
            bwd_list[-1] = np.zeros(chain[-1][1].shape[0], dtype=np.float64)
            for i in range(m - 2, -1, -1):
                bwd_list[i] = np.min(step_dmats[i] + bwd_list[i + 1][None, :], axis=1)

            s_i, e_i = self._robot_slices[r_idx]
            q0 = self._start_q[s_i:e_i][None, :]
            fwd_list: List[NDArray] = []
            backptr: List[NDArray] = []
            d0 = _pair_dist_matrix(
                q0, chain[0][1], self.is_euclid, self._robot_scales[r_idx]
            )[0]
            fwd_list.append(d0)
            backptr.append(np.full(chain[0][1].shape[0], -1, dtype=np.int64))
            for i in range(1, m):
                tot = fwd_list[i - 1][:, None] + step_dmats[i - 1]
                best_prev = np.argmin(tot, axis=0)
                fwd_list.append(tot[best_prev, np.arange(chain[i][1].shape[0])])
                backptr.append(best_prev)

            for i, (k, g_cur) in enumerate(chain):
                if seq_counts.get(k, 0) == 1:
                    self.robot_bwd_dp[r_idx][k] = (g_cur, bwd_list[i])
                    self.robot_fwd_dp[r_idx][k] = fwd_list[i]

            cur_j = int(np.argmin(fwd_list[-1]))
            for i in range(m - 1, -1, -1):
                k = chain[i][0]
                if len(self.env.tasks[k].robots) == 1 and k not in self.dp_assignment:
                    self.dp_assignment[k] = cur_j
                cur_j = int(backptr[i][cur_j])

    def _build_seq_step_tables(self) -> None:
        """Precompute pairwise robot-goal distance tables along ``seq`` for fast ``cpb()``."""
        assert self.seq is not None
        n_rob = len(self.env.robots)
        prev_tid = [-1] * n_rob
        prev_g2d: List[NDArray] = [
            self._start_q[s:e][None, :] for (s, e) in self._robot_slices
        ]
        steps: List[Tuple[int, List[Tuple[int, int, NDArray]]]] = []
        for k in self.seq:
            parts = self._task_robot_goals.get(k)
            if parts is None:
                continue
            step_parts: List[Tuple[int, int, NDArray]] = []
            for r_idx, g2d in parts:
                dmat = _pair_dist_matrix(
                    prev_g2d[r_idx], g2d, self.is_euclid, self._robot_scales[r_idx]
                )
                if prev_tid[r_idx] == -1:
                    step_parts.append((r_idx, -1, dmat[0]))
                else:
                    step_parts.append((r_idx, prev_tid[r_idx], dmat))
                prev_tid[r_idx] = k
                prev_g2d[r_idx] = g2d
            steps.append((k, step_parts))
        self._seq_steps = steps

    def _cpb_arr(self, choice_arr: List[int]) -> float:
        """Fast table-lookup critical-path bound (exact for fixed sequences and DAGs)."""
        n_rob = len(self.env.robots)
        last_T = [0.0] * n_rob
        T = 0.0
        sum_L = 0.0
        is_max = self.is_max
        if self.is_dag:
            task_T = [0.0] * self._n_tasks
            dag_preds = self._dag_preds
            for k, step_parts in self._seq_steps:
                j = choice_arr[k]
                need = 0.0
                if is_max:
                    for p in dag_preds.get(k, ()):
                        tp = task_T[p]
                        if tp > need:
                            need = tp
                for r_idx, p_tid, dmat in step_parts:
                    d = float(dmat[j]) if p_tid < 0 else float(dmat[choice_arr[p_tid], j])
                    sum_L += d
                    if is_max:
                        t_r = last_T[r_idx] + d
                        if t_r > need:
                            need = t_r
                if is_max:
                    task_T[k] = need
                    if need > T:
                        T = need
                    for r_idx, _, _ in step_parts:
                        last_T[r_idx] = need
            if is_max:
                return T + self.sum_weight * sum_L
            return sum_L

        for k, step_parts in self._seq_steps:
            j = choice_arr[k]
            need = T
            for r_idx, p_tid, dmat in step_parts:
                d = float(dmat[j]) if p_tid < 0 else float(dmat[choice_arr[p_tid], j])
                sum_L += d
                if is_max:
                    t_r = last_T[r_idx] + d
                    if t_r > need:
                        need = t_r
            if is_max:
                T = need
                for r_idx, _, _ in step_parts:
                    last_T[r_idx] = T
        if is_max:
            return T + self.sum_weight * sum_L
        return sum_L

    def cpb(self, choice: Dict[int, int]) -> float:
        """Critical-path lower bound (or exact sum-of-lengths lower bound for sum reduction)."""
        arr = [0] * self._n_tasks
        for k, j in choice.items():
            if 0 <= k < self._n_tasks:
                arr[k] = int(j)
        return self._cpb_arr(arr)

    def _set_choice_coupled(self, arr: List[int], k: int, j: int) -> None:
        arr[k] = j
        for kf, cmap in self._coupled_followers.get(k, ()):
            arr[kf] = cmap[j]

    def _cpb_steepest_descent(self, init_choice: Dict[int, int]) -> Tuple[Dict[int, int], float]:
        """Steepest single-task coordinate descent on ``cpb`` (coupled ConditionalGoal chains move atomically)."""
        arr = [0] * self._n_tasks
        for k, j in init_choice.items():
            if 0 <= k < self._n_tasks:
                arr[k] = int(j)
        for k in self.multi_tasks:
            self._set_choice_coupled(arr, k, arr[k])
        cur_c = self._cpb_arr(arr)
        seq_set = {k for k, _ in self._seq_steps}
        seq_multi = [k for k in self.multi_tasks if k in seq_set]
        while True:
            best_c = cur_c
            best_move = None
            for k in seq_multi:
                old_j = arr[k]
                n_g = self._goal_counts[k]
                for j in range(n_g):
                    if j == old_j:
                        continue
                    self._set_choice_coupled(arr, k, j)
                    cc = self._cpb_arr(arr)
                    if cc < best_c - 1e-12:
                        best_c = cc
                        best_move = (k, j)
                self._set_choice_coupled(arr, k, old_j)
            if best_move is None:
                out = {k: arr[k] for k in self.multi_tasks}
                for k in self.multi_tasks:
                    for kf, _ in self._coupled_followers.get(k, ()):
                        out[kf] = arr[kf]
                return out, cur_c
            self._set_choice_coupled(arr, best_move[0], best_move[1])
            cur_c = best_c

    def _softmax_with_floor(self, penalties: NDArray, scale: float) -> NDArray:
        """Strictly positive softmax mixed with uniform floor ``min_uniform``."""
        n = len(penalties)
        pen = np.maximum(0.0, penalties - float(np.min(penalties)))
        denom = max(float(scale), 1e-9)
        z = -pen / denom
        z -= float(np.max(z))
        w = np.exp(np.maximum(z, -700.0))
        s = float(np.sum(w))
        p_soft = w / s if s > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)
        eps = self.min_uniform
        p = (1.0 - eps) * p_soft + eps / n
        return p / float(np.sum(p))

    def _compute_arm_penalty(self, k: int) -> Optional[NDArray]:
        """Per-robot forward+backward DP excess length for each goal j of task k."""
        task = self.env.tasks[k]
        n_g = self._goal_counts[k]
        acc = np.zeros(n_g, dtype=np.float64)
        found = False
        for r in task.robots:
            r_idx = self._robot_to_idx[r]
            fwd = self.robot_fwd_dp[r_idx].get(k)
            bwd_entry = self.robot_bwd_dp[r_idx].get(k)
            if fwd is not None and bwd_entry is not None and len(fwd) == n_g:
                tot = fwd + bwd_entry[1]
                acc += tot - float(np.min(tot))
                found = True
        return acc if found else None

    def _compute_prior(self) -> None:
        self.orig_bound = self._cpb_arr([0] * self._n_tasks)
        for k in self.multi_tasks:
            ap = self._compute_arm_penalty(k)
            if ap is not None:
                self.arm_penalties[k] = ap

        if self.prior_mode == "dp_soft":
            self.best_assignment = dict(self.dp_assignment)
            self.best_bound = self.cpb(self.best_assignment)
            scale = self.temp * max(self.best_bound, 1e-9)
            base_arr = [0] * self._n_tasks
            for k, j in self.best_assignment.items():
                base_arr[k] = j
            for k in self.multi_tasks:
                ap = self.arm_penalties.get(k)
                if ap is not None:
                    self.marginal_penalties[k] = ap
                    self.task_weights[k] = self._softmax_with_floor(ap, scale)
                    continue
                n_g = self._goal_counts[k]
                old_j = base_arr[k]
                pen = np.empty(n_g, dtype=np.float64)
                for j in range(n_g):
                    base_arr[k] = j
                    pen[j] = max(0.0, self._cpb_arr(base_arr) - self.best_bound)
                base_arr[k] = old_j
                self.marginal_penalties[k] = pen
                self.task_weights[k] = self._softmax_with_floor(pen, scale)
            return

        # "cpb_soft": steepest CPB coordinate descent from both DP-optimal and original goals
        cand_dp, b_dp = self._cpb_steepest_descent(self.dp_assignment)
        cand_orig, b_orig = self._cpb_steepest_descent({})
        if b_dp <= b_orig:
            best, best_b = cand_dp, b_dp
        else:
            best, best_b = cand_orig, b_orig
        self.best_assignment = best
        self.best_bound = best_b

        scale = self.temp * max(best_b, 1e-9)
        probe = [0] * self._n_tasks
        for k, j in best.items():
            probe[k] = j
        for k in self.multi_tasks:
            n_g = self._goal_counts[k]
            old_j = probe[k]
            cpb_pen = np.empty(n_g, dtype=np.float64)
            for j in range(n_g):
                self._set_choice_coupled(probe, k, j)
                cpb_pen[j] = max(0.0, self._cpb_arr(probe) - best_b)
            self._set_choice_coupled(probe, k, old_j)
            self.cpb_penalties[k] = cpb_pen
            # Hybrid penalty: CPB marginal + arm_weight * per-arm DP penalty, eliminating
            # critical-path flatness on non-critical arms while keeping critical-path priority.
            pen = cpb_pen
            if self.arm_weight > 0.0:
                ap = self.arm_penalties.get(k)
                if ap is not None:
                    # Anchor arm penalty relative to best_assignment[k] so argmin stays at best[k]
                    # unless another goal strictly beats both CPB and arm length.
                    pen = cpb_pen + self.arm_weight * np.maximum(0.0, ap - float(ap[old_j]))
            self.marginal_penalties[k] = pen
            self.task_weights[k] = self._softmax_with_floor(pen, scale)

    def task_id_for(self, task) -> Optional[int]:
        return self._task_id_by_obj.get(id(task))

    def weights_for_task(self, task) -> Optional[NDArray]:
        tid = self._task_id_by_obj.get(id(task))
        if tid is None:
            return None
        return self.task_weights.get(tid)

    def _weights_and_cdf_conditioned(
        self, task, entry_q: NDArray, mode_id: Optional[int] = None
    ) -> Optional[Tuple[NDArray, NDArray]]:
        tid = self._task_id_by_obj.get(id(task))
        if tid is None or tid not in self._goal_counts or self._goal_counts[tid] <= 1:
            return None
        cache_key = (mode_id, tid) if mode_id is not None else None
        if cache_key is not None:
            cached = self._cond_cache.get(cache_key)
            if cached is not None:
                return cached
        n_g = self._goal_counts[tid]
        # Compute remaining lower bound from actual entry_q for task's robots
        rem_sum = np.zeros(n_g, dtype=np.float64)
        rem_max = np.zeros(n_g, dtype=np.float64)
        has_bwd = False
        for r in task.robots:
            r_idx = self._robot_to_idx[r]
            bwd_entry = self.robot_bwd_dp[r_idx].get(tid)
            if bwd_entry is None or bwd_entry[0].shape[0] != n_g:
                continue
            g2d, tails = bwd_entry
            s_i, e_i = self._robot_slices[r_idx]
            diff = g2d - entry_q[s_i:e_i][None, :]
            sc = self._robot_scales[r_idx]
            if sc is not None:
                diff = diff * sc[None, :]
            if self.is_euclid:
                d = np.sqrt(np.einsum("ij,ij->i", diff, diff))
            else:
                d = np.max(np.abs(diff), axis=1)
            lr = d + tails
            rem_sum += lr
            np.maximum(rem_max, lr, out=rem_max)
            has_bwd = True
        if not has_bwd:
            w = self.task_weights.get(tid)
            if w is None:
                return None
            cdf = self._task_cdfs.get(tid)
            if cdf is None:
                cdf = np.cumsum(w)
                cdf[-1] = 1.0
                self._task_cdfs[tid] = cdf
            res = (w, cdf)
        else:
            rem = (rem_max + self.sum_weight * rem_sum) if self.is_max else rem_sum
            cond_pen = rem - float(np.min(rem))
            cpb_pen = self.cpb_penalties.get(tid)
            if cpb_pen is not None and len(cpb_pen) == n_g:
                pen = cpb_pen + max(self.arm_weight, 0.25) * cond_pen
            else:
                pen = cond_pen
            scale = self.temp * max(self.best_bound if np.isfinite(self.best_bound) else 10.0, 1e-9)
            w = self._softmax_with_floor(pen, scale)
            cdf = np.cumsum(w)
            cdf[-1] = 1.0
            res = (w, cdf)
        if cache_key is not None:
            if len(self._cond_cache) >= 8192:
                self._cond_cache.clear()
            self._cond_cache[cache_key] = res
        return res

    def weights_for_task_conditioned(
        self, task, entry_q: NDArray, mode_id: Optional[int] = None
    ) -> Optional[NDArray]:
        """Strictly-positive weights conditioned on the actual reached mode entry state ``entry_q``.

        Combines exact remaining lower bound ``d(entry_q_r, g_j) + bwd_dp[k][j]`` with the
        global CPB marginal penalty so initial seeding adapts cleanly if an earlier task
        deviated from ``best_assignment`` (e.g., due to obstacles).
        """
        wc = self._weights_and_cdf_conditioned(task, entry_q, mode_id=mode_id)
        return wc[0] if wc is not None else None

    def preferred_goal_index(self, task) -> Optional[int]:
        tid = self._task_id_by_obj.get(id(task))
        if tid is None:
            return None
        return self.best_assignment.get(tid)

    def sample_goal(self, task, mode, entry_q: Optional[NDArray] = None) -> NDArray:
        """Draw a goal for ``task``, using strictly-positive prior weights when available."""
        if not isinstance(task.goal, GoalSet) or len(task.goal.goals) <= 1:
            return task.goal.sample(mode)
        cdf = None
        if entry_q is not None:
            wc = self._weights_and_cdf_conditioned(
                task, entry_q, mode_id=getattr(mode, "id", None)
            )
            if wc is not None:
                cdf = wc[1]
        else:
            tid = self._task_id_by_obj.get(id(task))
            if tid is not None:
                cdf = self._task_cdfs.get(tid)
                if cdf is None:
                    w = self.task_weights.get(tid)
                    if w is not None:
                        cdf = np.cumsum(w)
                        cdf[-1] = 1.0
                        self._task_cdfs[tid] = cdf
        if cdf is not None and len(cdf) == len(task.goal.goals):
            j = int(np.searchsorted(cdf, float(np.random.random())))
            if j >= len(cdf):
                j = len(cdf) - 1
            return np.asarray(task.goal.goals[j], dtype=np.float64)
        return task.goal.sample(mode)

    def sample_feasible_goal(
        self, task, feasible_indices: Sequence[int], feasible_goals: Sequence[NDArray]
    ) -> NDArray:
        """Draw among ``feasible_goals`` proportionally to the prior weights (all > 0)."""
        if len(feasible_goals) == 1:
            return feasible_goals[0]
        w = self.weights_for_task(task)
        if w is not None:
            sub_w = w[np.asarray(feasible_indices, dtype=np.int64)]
            s = float(np.sum(sub_w))
            if s > 0.0:
                idx = int(np.random.choice(len(feasible_goals), p=sub_w / s))
                return feasible_goals[idx]
        return feasible_goals[int(np.random.randint(len(feasible_goals)))]
