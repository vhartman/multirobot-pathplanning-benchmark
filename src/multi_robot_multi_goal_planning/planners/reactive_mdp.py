import heapq
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import numba as _numba
    _HAS_NUMBA = True
except Exception:
    _numba = None
    _HAS_NUMBA = False


if _HAS_NUMBA:
    @_numba.njit(cache=True)
    def _bellman_vi_numba(
        n_v: int,
        n_nu: int,
        row_ptr: np.ndarray,
        col_dst: np.ndarray,
        edge_sI: np.ndarray,
        edge_mI: np.ndarray,
        k_ptr: np.ndarray,
        k_next: np.ndarray,
        k_prob: np.ndarray,
        k_mA: np.ndarray,
        k_sA: np.ndarray,
        order_rev: np.ndarray,
        blocked: np.ndarray,
        exit_values: np.ndarray,
        inh_v: np.ndarray,
        inh_vals: np.ndarray,
        blk_keys: np.ndarray,
        is_sum: bool,
        is_time: bool,
        w: float,
        duration: float,
        dist_wt: float,
        smooth_wt: float,
        progress_first: bool,
        vi_tie_tol: float,
        vi_tol: float,
        max_sweeps: int,
    ):
        # Store V_T / pi_T as (n_nu, n_v) so every nature slice V_T[nx, :] is
        # L1-cache-contiguous across vertices (eliminates strided column misses).
        V_T = np.zeros((n_nu, n_v), dtype=np.float64)
        pi_T = np.full((n_nu, n_v), -1, dtype=np.int64)
        exit_T = np.ascontiguousarray(exit_values.T)
        blk_T = np.ascontiguousarray(blocked.T)
        n_blk = len(blk_keys)
        n_inh = len(inh_v)

        for oi in range(n_nu):
            nu = order_rev[oi]
            ks = k_ptr[nu]
            ke = k_ptr[nu + 1]
            blk_row = blk_T[nu]
            exit_row = exit_T[nu]
            v_out = V_T[nu]
            pi_out = pi_T[nu]

            for v in range(n_v):
                if blk_row[v]:
                    v_out[v] = np.inf
                    pi_out[v] = -1
                    continue

                es = row_ptr[v]
                ee = row_ptr[v + 1]
                best_q = np.inf
                best_dst = -1
                best_gi = np.inf
                best_onw = np.inf

                for e in range(es, ee):
                    if n_blk > 0:
                        key = e * n_nu + nu
                        lo_b = 0
                        hi_b = n_blk - 1
                        is_blk = False
                        while lo_b <= hi_b:
                            mid_b = (lo_b + hi_b) >> 1
                            kv = blk_keys[mid_b]
                            if kv == key:
                                is_blk = True
                                break
                            elif kv < key:
                                lo_b = mid_b + 1
                            else:
                                hi_b = mid_b - 1
                        if is_blk:
                            continue

                    dst_v = col_dst[e]
                    sI = edge_sI[e]
                    mI = edge_mI[e]
                    smooth_pen = smooth_wt * mI * mI if is_time else 0.0
                    q_val = 0.0
                    onw_exp = 0.0
                    for ki in range(ks, ke):
                        nx = k_next[ki]
                        p = k_prob[ki]
                        onward = exit_row[dst_v] if nx < 0 else V_T[nx, dst_v]
                        if not np.isfinite(onward):
                            q_val = np.inf
                            break
                        if is_sum:
                            g = sI + k_sA[ki]
                        else:
                            mA = k_mA[ki]
                            mx = mI if mI >= mA else mA
                            g = mx + w * (sI + k_sA[ki])
                        if is_time:
                            g = g * dist_wt + smooth_pen + duration
                        q_val += p * (g + onward)
                        onw_exp += p * onward

                    if not np.isfinite(q_val):
                        continue
                    gi = sI if is_sum else mI
                    if not np.isfinite(best_q):
                        best_q = q_val
                        best_dst = dst_v
                        best_gi = gi
                        best_onw = onw_exp
                    else:
                        tol = 1e-12 + vi_tie_tol * abs(best_q)
                        if q_val < best_q - tol:
                            best_q = q_val
                            best_dst = dst_v
                            best_gi = gi
                            best_onw = onw_exp
                        elif q_val <= best_q + tol:
                            better = False
                            if progress_first:
                                if onw_exp < best_onw - 1e-9:
                                    better = True
                                elif abs(onw_exp - best_onw) <= 1e-9:
                                    if gi < best_gi - 1e-12 or (abs(gi - best_gi) <= 1e-12 and q_val < best_q):
                                        better = True
                            else:
                                if gi < best_gi - 1e-12 or (abs(gi - best_gi) <= 1e-12 and q_val < best_q):
                                    better = True
                            if better:
                                best_q = q_val
                                best_dst = dst_v
                                best_gi = gi
                                best_onw = onw_exp

                v_out[v] = best_q
                pi_out[v] = best_dst if np.isfinite(best_q) else -1

            for ii in range(n_inh):
                iv = inh_v[ii]
                if not blk_row[iv]:
                    val_i = inh_vals[ii, nu]
                    v_out[iv] = val_i
                    pi_out[iv] = iv if np.isfinite(val_i) else -1

        return np.ascontiguousarray(V_T.T), np.ascontiguousarray(pi_T.T), 1

    @_numba.njit(cache=True)
    def _bellman_vi_numba_cyclic(
        n_v: int,
        n_nu: int,
        row_ptr: np.ndarray,
        col_dst: np.ndarray,
        edge_sI: np.ndarray,
        edge_mI: np.ndarray,
        k_ptr: np.ndarray,
        k_next: np.ndarray,
        k_prob: np.ndarray,
        k_mA: np.ndarray,
        k_sA: np.ndarray,
        order_rev: np.ndarray,
        blocked: np.ndarray,
        exit_values: np.ndarray,
        inh_v: np.ndarray,
        inh_vals: np.ndarray,
        blk_keys: np.ndarray,
        is_sum: bool,
        is_time: bool,
        w: float,
        duration: float,
        dist_wt: float,
        smooth_wt: float,
        progress_first: bool,
        vi_tie_tol: float,
        vi_tol: float,
        max_sweeps: int,
    ):
        V_T = np.zeros((n_nu, n_v), dtype=np.float64)
        pi_T = np.full((n_nu, n_v), -1, dtype=np.int64)
        exit_T = np.ascontiguousarray(exit_values.T)
        blk_T = np.ascontiguousarray(blocked.T)
        prev_col = np.empty(n_v, dtype=np.float64)
        n_blk = len(blk_keys)
        n_inh = len(inh_v)
        n_iters = 0

        for _ in range(max_sweeps):
            delta = 0.0
            for oi in range(n_nu):
                nu = order_rev[oi]
                v_out = V_T[nu]
                pi_out = pi_T[nu]
                blk_row = blk_T[nu]
                exit_row = exit_T[nu]
                for v in range(n_v):
                    prev_col[v] = v_out[v]
                ks = k_ptr[nu]
                ke = k_ptr[nu + 1]
                for v in range(n_v):
                    if blk_row[v]:
                        v_out[v] = np.inf
                        pi_out[v] = -1
                        continue

                    es = row_ptr[v]
                    ee = row_ptr[v + 1]
                    best_q = np.inf
                    best_dst = -1
                    best_gi = np.inf
                    best_onw = np.inf

                    for e in range(es, ee):
                        if n_blk > 0:
                            key = e * n_nu + nu
                            lo_b = 0
                            hi_b = n_blk - 1
                            is_blk = False
                            while lo_b <= hi_b:
                                mid_b = (lo_b + hi_b) >> 1
                                kv = blk_keys[mid_b]
                                if kv == key:
                                    is_blk = True
                                    break
                                elif kv < key:
                                    lo_b = mid_b + 1
                                else:
                                    hi_b = mid_b - 1
                            if is_blk:
                                continue

                        dst_v = col_dst[e]
                        sI = edge_sI[e]
                        mI = edge_mI[e]
                        smooth_pen = smooth_wt * mI * mI if is_time else 0.0
                        q_val = 0.0
                        onw_exp = 0.0
                        for ki in range(ks, ke):
                            nx = k_next[ki]
                            p = k_prob[ki]
                            onward = exit_row[dst_v] if nx < 0 else V_T[nx, dst_v]
                            if not np.isfinite(onward):
                                q_val = np.inf
                                break
                            if is_sum:
                                g = sI + k_sA[ki]
                            else:
                                mA = k_mA[ki]
                                mx = mI if mI >= mA else mA
                                g = mx + w * (sI + k_sA[ki])
                            if is_time:
                                g = g * dist_wt + smooth_pen + duration
                            q_val += p * (g + onward)
                            onw_exp += p * onward

                        if not np.isfinite(q_val):
                            continue
                        gi = sI if is_sum else mI
                        if not np.isfinite(best_q):
                            best_q = q_val
                            best_dst = dst_v
                            best_gi = gi
                            best_onw = onw_exp
                        else:
                            tol = 1e-12 + vi_tie_tol * abs(best_q)
                            if q_val < best_q - tol:
                                best_q = q_val
                                best_dst = dst_v
                                best_gi = gi
                                best_onw = onw_exp
                            elif q_val <= best_q + tol:
                                better = False
                                if progress_first:
                                    if onw_exp < best_onw - 1e-9:
                                        better = True
                                    elif abs(onw_exp - best_onw) <= 1e-9:
                                        if gi < best_gi - 1e-12 or (abs(gi - best_gi) <= 1e-12 and q_val < best_q):
                                            better = True
                                else:
                                    if gi < best_gi - 1e-12 or (abs(gi - best_gi) <= 1e-12 and q_val < best_q):
                                        better = True
                                if better:
                                    best_q = q_val
                                    best_dst = dst_v
                                    best_gi = gi
                                    best_onw = onw_exp

                    v_out[v] = best_q
                    pi_out[v] = best_dst if np.isfinite(best_q) else -1

                for ii in range(n_inh):
                    iv = inh_v[ii]
                    if not blk_row[iv]:
                        val_i = inh_vals[ii, nu]
                        v_out[iv] = val_i
                        pi_out[iv] = iv if np.isfinite(val_i) else -1

                for v in range(n_v):
                    fn = np.isfinite(v_out[v])
                    fo = np.isfinite(prev_col[v])
                    if fn != fo:
                        delta = np.inf
                    elif fn:
                        diff = abs(v_out[v] - prev_col[v])
                        if diff > delta:
                            delta = diff

            n_iters += 1
            if delta < vi_tol:
                break

        return np.ascontiguousarray(V_T.T), np.ascontiguousarray(pi_T.T), n_iters

from multi_robot_multi_goal_planning.problems.core.configuration import (
    batch_config_cost,
    _batch_config_cost_impl,
)
from multi_robot_multi_goal_planning.problems.planning_env import Mode

from .rrt_skills_reactive import (
    DONE,
    ReactiveRoadmap,
    active_skill_tasks,
    frame_positions,
    inactive_robot_slices,
    inactive_step_radius,
    is_legal_mode_successor,
    quantize_to_nature_key,
    robot_frame_spheres,
    subspace_indices,
)

def kernel_is_layered(nature) -> bool:
    """
    True when every nature transition moves strictly forward in decision epoch, i.e. the kernel is a
    layered DAG
    """
    if not nature.time_indexed:
        return False
    epochs = nature.epochs
    for i, successors in enumerate(nature.kernel):
        for j, _ in successors:
            if j != DONE and epochs[j] <= epochs[i]:
                return False
    return True

@dataclass
class ReactiveMDPConfig:
    """Configuration parameters for MDP construction and Bellman solving"""
    mask_bin_samples: int = 8
    connect_k: int = 25
    validate_exit_edges: bool = False
    det_edge_validation: str = "solve"
    exit_repair_rounds: int = 6
    validate_edges: bool = True
    lazy_edge_validation: bool = True
    objective: str = "geometric"
    skill_epoch_distance_weight: float = 0.01
    vel_smoothness_weight: float = 0.01
    progress_first_tie_break: bool = True
    block_unmodelled_early_goals: bool = True
    allow_wait: bool = True
    vi_max_iters: int = 100
    vi_tie_tol: float = 1e-9
    vi_tol: float = 1e-4
    max_sum_weight: Optional[float] = None
    use_numba_vi: bool = True
    lazy_swept_edge_check: bool = True
    swept_edge_rounds: int = 6
    swept_edge_substeps: int = 3

class ReactiveMDP:
    _EXIT_EDGE_CACHE_MAX = 2_000_000
    _ENTRY_MARGIN_HOPS = 3
    _WIDE_CANDIDATE_CAP = 200

    def __init__(self, roadmap: ReactiveRoadmap, config: Optional[ReactiveMDPConfig] = None):
        """Initialize an MDP over the reactive roadmap"""
        self.roadmap = roadmap
        self.env = roadmap.env
        self.config = config or ReactiveMDPConfig()
        self.template = np.asarray(self.env.get_start_pos().state(), dtype=np.float64)
        self.slice = self.env.get_start_pos()._array_slice
        self.det_nodes: Dict[Mode, list] = {}
        self.det_pos: Dict[Mode, dict] = {}
        self.V_det: Dict[Mode, np.ndarray] = {}
        self.pi_det: Dict[Mode, np.ndarray] = {}
        self.det_boundary: Dict[Mode, np.ndarray] = {}
        self.V_skill: Dict[Mode, np.ndarray] = {}
        self.pi_skill: Dict[Mode, np.ndarray] = {}
        self.blocked: Dict[Mode, np.ndarray] = {}
        self.exit_values: Dict[Mode, np.ndarray] = {}
        self.inherited: Dict[Mode, Dict[int, np.ndarray]] = {}
        self.det_exit: Dict[Mode, Dict[int, object]] = {}
        self._connect_cache: Dict[Mode, tuple] = {}
        self.stats: Dict[str, float] = {}
        self._edge_cache: Dict[Tuple[int, int], bool] = {}
        self._edge_cache_keepalive: set = set()
        planner = getattr(roadmap, "planner", None)
        for attr, ref in (("_roadmap_validated", "_roadmap_validated_nodes"),
                          ("_tree_edges_validated", "_tree_edges_validated_nodes")):
            for key in getattr(planner, attr, ()) or ():
                self._edge_cache[key] = True
            self._edge_cache_keepalive |= set(getattr(planner, ref, ()) or ())
        self.stats["edges_inherited"] = len(self._edge_cache)
        self._mask_cache: Dict[Mode, np.ndarray] = {}
        self._exit_edge_cache: Dict[Tuple[Mode, bytes, int], bool] = {}
        self._exit_choice: Dict[Tuple[Mode, bytes], int] = {}
        self._state_cc_cache: Dict[Tuple[Mode, bytes], bool] = {}
        self._swept_edge_cache: Dict[Tuple[Mode, int, int, int], bool] = {}

    def _cost(self, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Evaluates the environment's exact multi-robot cost between batch configuration pairs"""
        if self.config.max_sum_weight is None:
            return batch_config_cost(starts, ends, self.env.cost_metric,
                                     self.env.cost_reduction, tmp_agent_slice=self.slice)
        return batch_config_cost(starts, ends, self.env.cost_metric, self.env.cost_reduction,
                                 w=self.config.max_sum_weight, tmp_agent_slice=self.slice)

    def _cost_from_diff(self, diff: np.ndarray) -> np.ndarray:
        """_cost for pairs whose DIFFERENCE is already known"""
        w = 0.01 if self.config.max_sum_weight is None else self.config.max_sum_weight
        return _batch_config_cost_impl(diff, self.slice, self.env.cost_metric,
                                       self.env.cost_reduction, w)

    def _compose_full_config(self, graph, vertices: np.ndarray, active_idx, active_q) -> np.ndarray:
        """Assembles full multi-robot configuration vectors from active and inactive components"""
        q = np.tile(self.template, (len(vertices), 1))
        q[:, graph.indices] = graph.vertices[vertices]
        q[:, active_idx] = active_q
        return q

    def _is_state_collision_free(self, q: np.ndarray, mode: Mode) -> bool:
        """Collision check for a raw configuration vector"""
        return bool(self.env.is_collision_free_np(q, mode))

    def _is_edge_collision_free(self, a, b, mode: Mode) -> bool:
        """Validate deterministic roadmap edges at a fine resolution"""
        key = (id(a), id(b)) if id(a) < id(b) else (id(b), id(a))
        if key not in self._edge_cache:
            _t = time.perf_counter()
            free = bool(self.env.is_edge_collision_free(
                a.state.q,
                b.state.q,
                mode,
            ))
            self._edge_cache[key] = free

            self._edge_cache_keepalive.add(a)
            self._edge_cache_keepalive.add(b)
            self.stats["n_det_edge_cc"] = self.stats.get("n_det_edge_cc", 0) + 1
            self.stats["t_det_edge_cc"] = self.stats.get("t_det_edge_cc", 0.0) + (time.perf_counter() - _t)
            if not free:
                self.stats["n_det_edge_blocked"] = self.stats.get("n_det_edge_blocked", 0) + 1
                tree = (getattr(a, "parent", None) is b) or (getattr(b, "parent", None) is a)
                if tree:
                    self.stats["n_det_tree_edge_blocked"] = (
                        self.stats.get("n_det_tree_edge_blocked", 0) + 1)
            else:
                tree = (getattr(a, "parent", None) is b) or (getattr(b, "parent", None) is a)
                if tree:
                    self.stats["n_det_tree_edge_cc"] = self.stats.get("n_det_tree_edge_cc", 0) + 1
        return self._edge_cache[key]

    def _edge_known_blocked(self, a, b) -> bool:
        """True only when this edge has ALREADY been checked and found in collision"""
        key = (id(a), id(b)) if id(a) < id(b) else (id(b), id(a))
        return self._edge_cache.get(key) is False

    def _mode_nature(self, mode: Mode):
        """Everything the solver needs to treat a skill mode PER ROBOT rather than per "the" skill"""
        tasks = self.roadmap.mode_active_tasks(mode)
        nature = self.roadmap.joint_nature_sets.get(mode)
        if nature is None:
            nature = self.roadmap.nature_sets[tasks[0].name]
        active_idx = subspace_indices(self.env, [r for t in tasks for r in t.robots])
        return tasks, nature, active_idx

    def _get_successor_mode(self, mode: Mode, task, still_active: bool) -> Optional[Mode]:
        """Finds successor mode where the skill task either continues running or has terminated"""
        for (src, dst) in self.roadmap.seams:
            if src != mode:
                continue
            running = any(t.name == task.name for t in active_skill_tasks(self.env, dst))
            if running == still_active:
                return dst
        return None

    def _get_successor_mode_for(self, mode: Mode, finished: Tuple[str, ...]) -> Optional[Mode]:
        """The mode reached when EXACTLY the skills named in `finished` complete and the rest keep running"""
        active = self.roadmap.mode_active_tasks(mode)
        want = {t.name for t in active} - set(finished)
        for (src, dst) in self.roadmap.seams:
            if src != mode:
                continue
            running = {t.name for t in active_skill_tasks(self.env, dst)}
            if running & (want | set(finished)) == want:
                return dst
        # Fallback for simultaneous multi-skill completion when the target mode is already
        # modelled in the roadmap even without a direct seam from `mode`
        fin_ids = [self.env.tasks.index(t) for t in active if t.name in set(finished)]
        if fin_ids:
            try:
                nxts = self.env.get_next_modes(self.env.get_start_pos(), mode, completed_task_ids=fin_ids)
                for cand in nxts:
                    if cand in self.V_det or cand in self.V_skill:
                        return cand
            except Exception:
                pass
        return None

    def _useful_modes(self) -> set:
        """Prune unreachable and dead-end modes that cannot lie on any start->terminal path."""
        modes = set(self.roadmap.modes)
        if not modes:
            return modes
        adj = {m: [] for m in modes}
        radj = {m: [] for m in modes}
        for src, dst in self.roadmap.seams:
            if src in modes and dst in modes:
                adj[src].append(dst)
                radj[dst].append(src)

        start_mode = self.env.get_start_mode()
        fwd = set()
        if start_mode in modes:
            q = deque([start_mode])
            fwd.add(start_mode)
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if v not in fwd:
                        fwd.add(v)
                        q.append(v)
        else:
            fwd = set(modes)

        terminals = [m for m in fwd if self.env.is_terminal_mode(m)]
        if not terminals:
            return fwd
        bwd = set(terminals)
        q = deque(terminals)
        while q:
            u = q.popleft()
            for v in radj[u]:
                if v in fwd and v not in bwd:
                    bwd.add(v)
                    q.append(v)
        return bwd

    def _ancestors_of(self, seeds: set, useful: set) -> set:
        """All modes in ``useful`` that can reach any mode in ``seeds`` (inclusive)."""
        radj = {m: [] for m in useful}
        for src, dst in self.roadmap.seams:
            if src in useful and dst in useful:
                radj[dst].append(src)
        dirty = {m for m in seeds if m in useful}
        q = deque(dirty)
        while q:
            u = q.popleft()
            for p in radj[u]:
                if p not in dirty:
                    dirty.add(p)
                    q.append(p)
        return dirty

    def copy_cached_solutions_from(self, previous: "ReactiveMDP", keep_modes: set) -> None:
        """Reuse already-solved mode solutions for modes unaffected by incremental edits."""
        for mode in keep_modes:
            if mode in previous.V_det:
                self.det_nodes[mode] = previous.det_nodes[mode]
                self.det_pos[mode] = previous.det_pos[mode]
                self.V_det[mode] = previous.V_det[mode]
                self.pi_det[mode] = previous.pi_det[mode]
                self.det_boundary[mode] = previous.det_boundary[mode]
                self.det_exit[mode] = previous.det_exit[mode]
                if mode in previous._connect_cache:
                    self._connect_cache[mode] = previous._connect_cache[mode]
            elif mode in previous.V_skill:
                self.V_skill[mode] = previous.V_skill[mode]
                self.pi_skill[mode] = previous.pi_skill[mode]
                self.blocked[mode] = previous.blocked[mode]
                self.exit_values[mode] = previous.exit_values[mode]
                self.inherited[mode] = previous.inherited[mode]
                if hasattr(previous, "inherited_modes") and mode in previous.inherited_modes:
                    if not hasattr(self, "inherited_modes"):
                        self.inherited_modes = {}
                    self.inherited_modes[mode] = previous.inherited_modes[mode]

    def solve(self, dirty_modes: Optional[set] = None,
              previous: Optional["ReactiveMDP"] = None) -> "ReactiveMDP":
        """
        Solves the global MDP backwards from terminal goals to the start mode. Sweeps modes in reverse
        topological order, calling exact backward Dijkstra for deterministic modes and backward
        expectimax for skill modes.

        When ``previous`` and ``dirty_modes`` are provided, reuses solutions for all modes that do
        not depend on ``dirty_modes``.
        """
        t0 = time.time()
        self._check_memory_budget()
        useful = self._useful_modes()
        self.stats["n_modes_total"] = len(self.roadmap.modes)

        to_solve = useful
        if previous is not None and dirty_modes is not None:
            # Any mode newly added or missing from previous must also be solved
            missing = {
                m for m in useful
                if (m in self.roadmap.skill_modes and m not in previous.V_skill)
                or (m not in self.roadmap.skill_modes and m not in previous.V_det)
            }
            seeds = set(dirty_modes) | missing
            to_solve = self._ancestors_of(seeds, useful)
            keep = useful - to_solve
            self.copy_cached_solutions_from(previous, keep)
            for m in to_solve:
                self._connect_cache.pop(m, None)

        self.stats["n_modes_solved"] = len(to_solve)
        for mode in reversed(self._topological_mode_order(useful)):
            if mode not in to_solve:
                continue
            if mode in self.roadmap.skill_modes:
                prepared = self._prepare_skill(mode)
                self._run_skill_vi(mode, prepared)
                max_outer = max(
                    int(self.config.exit_repair_rounds) if self.config.validate_exit_edges else 0,
                    int(self.config.swept_edge_rounds) if self.config.lazy_swept_edge_check else 0,
                )
                for r_idx in range(max_outer):
                    changed_any = False
                    if (
                        self.config.lazy_swept_edge_check
                        and r_idx < int(self.config.swept_edge_rounds)
                    ):
                        _ts = time.perf_counter()
                        n_blk = self._certify_policy_swept_edges(mode, prepared)
                        self.stats["t_swept_cert"] = (
                            self.stats.get("t_swept_cert", 0.0) + (time.perf_counter() - _ts)
                        )
                        if n_blk:
                            changed_any = True
                            self.stats["n_swept_edges_blocked"] = (
                                self.stats.get("n_swept_edges_blocked", 0) + n_blk
                            )
                    if (
                        self.config.exit_repair_rounds
                        and self.config.validate_exit_edges
                        and r_idx < int(self.config.exit_repair_rounds)
                    ):
                        _tr = time.perf_counter()
                        changed = self._repair_policy_exits_inplace(mode, prepared)
                        self.stats["t_exit_repair"] = (
                            self.stats.get("t_exit_repair", 0.0) + (time.perf_counter() - _tr)
                        )
                        if changed:
                            changed_any = True
                            self.stats["n_exit_repair_rounds"] = (
                                self.stats.get("n_exit_repair_rounds", 0) + 1
                            )
                    if not changed_any:
                        break
                    self._run_skill_vi(mode, prepared)
            else:
                _td = time.perf_counter()
                self._solve_deterministic(mode)
                self.stats["t_det"] = self.stats.get("t_det", 0.0) + (time.perf_counter() - _td)
        self.stats["solve_time"] = time.time() - t0
        self.stats["edges_validated"] = len(self._edge_cache)
        return self

    def _check_memory_budget(self) -> None:
        """
        Predicts the value-table footprint BEFORE allocating it, and refuses rather than letting the OOM
        killer take the machine down
        """
        budget = self._available_memory_bytes()
        rows = []
        for mode in self.roadmap.skill_modes:
            graph = self.roadmap.inactive_roadmaps.get(mode)
            if graph is None or not active_skill_tasks(self.env, mode):
                continue
            try:
                _, nature, _ = self._mode_nature(mode)
            except KeyError:
                continue
            rows.append((mode, graph.n_vertices, nature.n_states,
                         graph.n_vertices * nature.n_states * 24))
        if not rows:
            return
        peak = max(r[3] for r in rows)
        self.stats["predicted_table_bytes"] = float(peak)
        if budget is None or peak < 0.35 * budget:
            return
        if peak > 0.8 * budget:
            raise MemoryError(
                f"reactive MDP needs ~{peak / 1e9:.1f} GB for one skill mode but only "
                f"{budget / 1e9:.1f} GB is available; refusing to start rather than "
                f"triggering the OOM killer. See the [MEMORY] report above.")

    @staticmethod
    def _available_memory_bytes() -> Optional[float]:
        """MemAvailable from /proc/meminfo, or None where that is not readable"""
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return float(line.split()[1]) * 1024.0
        except Exception:
            pass
        return None

    def _topological_mode_order(self, subset: Optional[set] = None) -> List[Mode]:
        """Computes a topological ordering of modes from start to terminal goals"""
        modes_list = (list(self.roadmap.modes) if subset is None
                      else [m for m in self.roadmap.modes if m in subset])
        successors = {m: [] for m in modes_list}
        indegree = {m: 0 for m in modes_list}
        for src, dst in self.roadmap.seams:
            if src in successors and dst in indegree:
                successors[src].append(dst)
                indegree[dst] += 1
        queue = deque([m for m in modes_list if indegree[m] == 0])
        order = []
        while queue:
            mode = queue.popleft()
            order.append(mode)
            for nxt in successors[mode]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)
        if len(order) != len(modes_list):
            stuck = [m for m in modes_list if m not in set(order)]
            residual = [(a.task_ids, b.task_ids) for a, b in self.roadmap.seams
                        if a in stuck and b in stuck]
            raise RuntimeError(
                f"mode graph is not a DAG; the backward sweep needs one. "
                f"{len(stuck)} of {len(modes_list)} modes are in the cycle: "
                f"{[m.task_ids for m in stuck[:12]]}; seams among them: {residual[:20]}")
        return order

    def _get_successor_node_value(self, child) -> float:
        """
        Returns the optimal cost-to-go of a node located in an already-solved successor mode. Acts as a
        bridge between modes during backward induction, providing exact terminal costs
        """
        mode = child.state.mode
        if mode in self.V_det:
            i = self.det_pos[mode].get(id(child))
            return float(self.V_det[mode][i]) if i is not None else np.inf
        if mode in self.V_skill:
            graph = self.roadmap.inactive_roadmaps[mode]
            _, nature, _ = self._mode_nature(mode)
            v = self._find_nearest_vertex(graph, np.asarray(child.state.q.state())[graph.indices])
            return float(self.V_skill[mode][v, nature.initial])
        return np.inf

    @staticmethod
    def _find_nearest_vertex(graph, q_sub: np.ndarray) -> int:
        """Returns the index of the closest vertex in graph.vertices to q_sub"""
        return int(np.argmin(np.linalg.norm(graph.vertices - q_sub, axis=1)))

    @staticmethod
    def _value_delta(v_new: np.ndarray, v_old: np.ndarray) -> float:
        """Max |V - V_prev| between two Gauss-Seidel sweeps, restricted to entries finite in both"""
        finite_new, finite_old = np.isfinite(v_new), np.isfinite(v_old)
        if not np.array_equal(finite_new, finite_old):
            return np.inf
        if not finite_new.any():
            return 0.0
        return float(np.max(np.abs(v_new[finite_new] - v_old[finite_new])))

    def evaluate_connection_cost(self, q: np.ndarray, mode: Mode, validate: bool = True,
                                 wide: bool = False) -> Tuple[float, int]:
        """
        Evaluates cost-to-go from an off-roadmap (continuous) configuration q by connecting it into
        mode's (deterministic) roadmap
        """
        _t0 = time.perf_counter()
        self.stats["n_connect_calls"] = self.stats.get("n_connect_calls", 0) + 1
        if mode not in self.V_det:
            self.stats["n_connect_state_blocked"] = self.stats.get("n_connect_state_blocked", 0) + 1
            return np.inf, -1

        qb = q.tobytes()
        free = self._state_cc_cache.get((mode, qb))
        if free is None:
            free = self._is_state_collision_free(q, mode)
            self._state_cc_cache[(mode, qb)] = free
        else:
            self.stats["n_connect_state_cc_cached"] = self.stats.get("n_connect_state_cc_cached", 0) + 1
        self.stats["t_connect_state_cc"] = self.stats.get("t_connect_state_cc", 0.0) + (time.perf_counter() - _t0)
        if not free:
            self.stats["n_connect_state_blocked"] = self.stats.get("n_connect_state_blocked", 0) + 1
            return np.inf, -1
        node_q, values, reachable = self._connect_table(mode)
        if len(reachable) == 0:
            return np.inf, -1

        proved = self._exit_choice.get((mode, qb))
        if proved is not None:
            if proved < 0:
                if not wide:
                    return np.inf, -1

            else:
                where = np.nonzero(reachable == proved)[0]
                if len(where):
                    i = int(where[0])
                    return float(self._cost_from_diff(q[None, :] - node_q[i:i + 1])[0] + values[i]), proved

        geo_cost = self._cost_from_diff(q[None, :] - node_q)
        total_cost = geo_cost + values
        candidates = self._connect_candidates(geo_cost[None, :], total_cost[None, :])[0]
        cost, node = self._first_free_candidate(q, mode, candidates, total_cost, reachable, validate)
        if node < 0 and wide and validate and len(reachable) > len(candidates):

            allc = self._connect_candidates(geo_cost[None, :], total_cost[None, :],
                                            k=min(len(reachable), self._WIDE_CANDIDATE_CAP))[0]
            cost, node = self._first_free_candidate(q, mode, allc, total_cost, reachable, validate)
            key = "n_connect_widened_rescue" if node >= 0 else "n_connect_widened_failed"
            self.stats[key] = self.stats.get(key, 0) + 1
        if validate:

            self._exit_choice[(mode, q.tobytes())] = int(node)
        return cost, node

    def _connect_table(self, mode: Mode):
        """(node_q, V, index) for the reachable vertices of a deterministic mode's roadmap, memoized"""
        if mode not in self._connect_cache:
            V = self.V_det[mode]
            reachable = np.nonzero(np.isfinite(V))[0]
            node_q = (np.stack([np.asarray(self.det_nodes[mode][i].state.q.state()) for i in reachable])
                      if len(reachable) else np.zeros((0, len(self.template))))
            self._connect_cache[mode] = (node_q, V[reachable], reachable)
        return self._connect_cache[mode]

    def _connect_candidates(self, geo_cost: np.ndarray, total_cost: np.ndarray,
                            k: Optional[int] = None) -> np.ndarray:
        """The connect_k spatially nearest roadmap vertices per row, ordered by cost-to-go"""
        n_nodes = geo_cost.shape[1]
        k = min(n_nodes, self.config.connect_k if k is None else k)
        if k < n_nodes:
            nearest = np.argpartition(geo_cost, k - 1, axis=1)[:, :k]
        else:
            nearest = np.broadcast_to(np.arange(n_nodes), (geo_cost.shape[0], n_nodes))
        rows = np.arange(geo_cost.shape[0])[:, None]
        return np.take_along_axis(nearest, np.argsort(total_cost[rows, nearest], axis=1), axis=1)

    def _first_free_candidate(self, q, mode, candidates, total_cost, reachable, validate=True):
        """
        Walks the ordered candidates and returns the first whose connecting edge is free. With
        validate=False the first candidate is taken unchecked -- see
        ReactiveMDPConfig.validate_exit_edges for when that is sound and what it costs
        """
        if not validate:
            if len(candidates) == 0:
                return np.inf, -1
            c = candidates[0]
            return float(total_cost[c]), int(reachable[c])
        config = self.env.get_start_pos().from_flat(q)
        _t = time.perf_counter()
        qb = q.tobytes()
        cache = self._exit_edge_cache
        for c in candidates:
            target = self.det_nodes[mode][reachable[c]]
            self.stats["n_connect_edge_cc"] = self.stats.get("n_connect_edge_cc", 0) + 1
            ck = (mode, qb, id(target))
            free = cache.get(ck)
            if free is None:
                free = bool(self.env.is_edge_collision_free(
                    config,
                    target.state.q,
                    mode,
                ))

                if len(cache) < self._EXIT_EDGE_CACHE_MAX:
                    cache[ck] = free
            else:
                self.stats["n_connect_edge_cc_cached"] = (
                    self.stats.get("n_connect_edge_cc_cached", 0) + 1)
            if free:
                self.stats["t_connect_edge_cc"] = self.stats.get("t_connect_edge_cc", 0.0) + (time.perf_counter() - _t)
                return float(total_cost[c]), int(reachable[c])
        self.stats["t_connect_edge_cc"] = self.stats.get("t_connect_edge_cc", 0.0) + (time.perf_counter() - _t)
        self.stats["n_connect_all_blocked"] = self.stats.get("n_connect_all_blocked", 0) + 1
        return np.inf, -1

    def evaluate_connection_costs(self, configs: np.ndarray, mode: Mode,
                                  validate: bool = True) -> np.ndarray:
        """Vectorized batch evaluation of connection cost-to-go into a deterministic mode."""
        n = len(configs)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        if mode not in self.V_det:
            return np.full(n, np.inf, dtype=np.float64)

        node_q, values, reachable = self._connect_table(mode)
        if len(reachable) == 0:
            return np.full(n, np.inf, dtype=np.float64)

        configs = np.asarray(configs, dtype=np.float64)
        out = np.full(n, np.inf, dtype=np.float64)

        # 1) Batch state collision check for all uncached configs (SIMD in CoMotion)
        _t0 = time.perf_counter()
        qbytes = [q.tobytes() for q in configs]
        free_mask = np.zeros(n, dtype=bool)
        uncached_idx = []
        for idx, qb in enumerate(qbytes):
            cached = self._state_cc_cache.get((mode, qb))
            if cached is None:
                uncached_idx.append(idx)
            else:
                free_mask[idx] = cached
                self.stats["n_connect_state_cc_cached"] = (
                    self.stats.get("n_connect_state_cc_cached", 0) + 1)
        if uncached_idx:
            if hasattr(self.env, "batch_is_collision_free"):
                res = self.env.batch_is_collision_free(configs[uncached_idx], mode)
            else:
                self.env.set_to_mode(mode)
                res = np.asarray(
                    [bool(self.env.is_collision_free_np(configs[i], mode, set_mode=False))
                     for i in uncached_idx], dtype=bool)
            for idx, ok in zip(uncached_idx, res):
                ok_b = bool(ok)
                self._state_cc_cache[(mode, qbytes[idx])] = ok_b
                free_mask[idx] = ok_b
        self.stats["n_connect_calls"] = self.stats.get("n_connect_calls", 0) + n
        self.stats["t_connect_state_cc"] = (
            self.stats.get("t_connect_state_cc", 0.0) + (time.perf_counter() - _t0))

        alive_idx = np.nonzero(free_mask)[0]
        if len(alive_idx) == 0:
            return out

        # Map reachable node id -> position in node_q / values for O(1) proved lookup
        reach_pos = {int(r): p for p, r in enumerate(reachable)}

        need_idx = []
        for idx in alive_idx:
            proved = self._exit_choice.get((mode, qbytes[idx]))
            if proved is not None:
                if proved >= 0:
                    pos = reach_pos.get(int(proved))
                    if pos is not None:
                        out[idx] = float(
                            self._cost_from_diff(configs[idx:idx + 1] - node_q[pos:pos + 1])[0]
                            + values[pos]
                        )
                        continue
                else:
                    # Proved blocked
                    continue
            need_idx.append(idx)

        if not need_idx:
            return out

        need_arr = np.asarray(need_idx, dtype=int)
        n_nodes = len(reachable)
        # Chunked vectorized cost evaluation (keeps memory bounded while eliminating Python loop)
        chunk_rows = max(1, 200_000 // max(1, n_nodes * max(1, configs.shape[1])))
        for start in range(0, len(need_arr), chunk_rows):
            sub = need_arr[start:start + chunk_rows]
            sub_q = configs[sub]  # (B, D)
            # diff: (B, M, D) -> flatten to (B*M, D) for _cost_from_diff
            diff = (sub_q[:, None, :] - node_q[None, :, :]).reshape(-1, configs.shape[1])
            geo_cost = self._cost_from_diff(diff).reshape(len(sub), n_nodes)
            total_cost = geo_cost + values[None, :]
            cands = self._connect_candidates(geo_cost, total_cost)
            if not validate:
                best_c = cands[:, 0]
                out[sub] = total_cost[np.arange(len(sub)), best_c]
            else:
                for row_i, orig_idx in enumerate(sub):
                    c_val, node = self._first_free_candidate(
                        configs[orig_idx], mode, cands[row_i],
                        total_cost[row_i], reachable, validate=True)
                    self._exit_choice[(mode, qbytes[orig_idx])] = int(node)
                    out[orig_idx] = c_val
        return out

    def _solve_deterministic(self, mode: Mode):
        """Computes exact cost-to-go and policy for a deterministic mode using backward Dijkstra"""
        subtree = self.roadmap.planner.tree.subtrees[mode]
        nodes = [n for n in subtree.nodes[: subtree.size] if not n.state.is_skill_waypoint]
        position = {id(n): i for i, n in enumerate(nodes)}
        V = np.full(len(nodes), np.inf)
        pi = np.full(len(nodes), -1, dtype=int)
        reweight = None
        if self.config.max_sum_weight is not None:
            starts, ends, keys = [], [], []
            for i, node in enumerate(nodes):
                for neighbour, _, kind in node.edges:
                    j = position.get(id(neighbour))
                    if kind == "geometric" and j is not None:
                        starts.append(node.state.q.state())
                        ends.append(neighbour.state.q.state())
                        keys.append((i, j))
            if keys:
                values = self._cost(np.asarray(starts, dtype=np.float64),
                                    np.asarray(ends, dtype=np.float64))
                reweight = dict(zip(keys, (float(v) for v in values)))

        boundary = np.full(len(nodes), np.inf)
        heap, exits = [], {}
        for i, node in enumerate(nodes):
            best, via = (0.0 if self.env.done(node.state.q, mode) else np.inf), None
            for child in node.children:
                if child.state.mode != mode:

                    if not is_legal_mode_successor(self.env, mode, child.state.mode):
                        continue
                    value = self._get_successor_node_value(child)
                    if value < best:
                        best, via = value, child
            if np.isfinite(best):
                V[i] = boundary[i] = best
                if via is not None:
                    exits[i] = via
                heapq.heappush(heap, (best, i))

        lazy = self.config.validate_edges and self.config.lazy_edge_validation
        check_at_pop = self.config.det_edge_validation != "execution"
        lazy = lazy or not check_at_pop
        settled = np.zeros(len(nodes), dtype=bool)
        while heap:
            d, i = heapq.heappop(heap)

            if settled[i] or abs(d - V[i]) > 1e-12:
                continue
            if (lazy and check_at_pop and pi[i] >= 0
                    and not self._is_edge_collision_free(nodes[i], nodes[pi[i]], mode)):

                V[i], pi[i] = boundary[i], -1
                for neighbour, weight, kind in nodes[i].edges:
                    j = position.get(id(neighbour))
                    if kind != "geometric" or j is None or not settled[j]:
                        continue
                    if reweight is not None:

                        weight = reweight.get((j, i), weight)
                    candidate = V[j] + weight
                    if candidate < V[i] - 1e-12 and not self._edge_known_blocked(nodes[i], nodes[j]):
                        V[i], pi[i] = candidate, j
                if np.isfinite(V[i]):
                    heapq.heappush(heap, (V[i], i))
                continue

            settled[i] = True
            for neighbour, weight, kind in nodes[i].edges:
                j = position.get(id(neighbour))
                if reweight is not None and j is not None:
                    weight = reweight.get((i, j), weight)
                if kind != "geometric" or j is None or d + weight >= V[j] - 1e-12:
                    continue
                if lazy:

                    if self._edge_known_blocked(nodes[j], nodes[i]):
                        continue
                elif self.config.validate_edges and not self._is_edge_collision_free(nodes[j], nodes[i], mode):
                    continue
                V[j], pi[j] = d + weight, i
                heapq.heappush(heap, (V[j], j))

        self.det_nodes[mode], self.det_pos[mode] = nodes, position
        self.V_det[mode], self.pi_det[mode] = V, pi
        self.det_exit[mode] = exits
        self.det_boundary[mode] = boundary

    @staticmethod
    def _position_groups(nature) -> np.ndarray:
        """Maps each nature state to the index of its active-robot POSITION bin"""
        groups, group_of = {}, np.empty(nature.n_states, dtype=int)
        for nu in range(nature.n_states):
            key = quantize_to_nature_key(nature.configs[nu], nature.bin_tol)
            group_of[nu] = groups.setdefault(key, len(groups))
        return group_of

    def _compute_robot_collision_mask(self, mode, graph, nature, active_idx, group_of) -> np.ndarray:
        """Precomputes robot-robot collision mask of shape (n_vertices, n_nature)"""
        n_groups = int(group_of.max()) + 1
        cached = self._mask_cache.get(mode)

        if cached is not None and (cached.shape[1] != n_groups
                                  or cached.shape[0] > graph.n_vertices):
            cached = None
        n_old = 0 if cached is None else cached.shape[0]

        if n_old < graph.n_vertices:
            new_idx = np.arange(n_old, graph.n_vertices)
            new = self._collision_free_rows(mode, graph, nature, active_idx, group_of,
                                            new_idx, n_groups)
            cached = new if cached is None else np.vstack([cached, new])
            self._mask_cache[mode] = cached

        return ~cached[:, group_of]

    def _collision_free_rows(self, mode, graph, nature, active_idx, group_of,
                             new_idx, n_groups) -> np.ndarray:
        """The (new vertices x position bins) FREE mask, evaluated without checking every pair"""
        env = self.env
        free = np.ones((len(new_idx), n_groups), dtype=bool)
        if len(new_idx) == 0:
            return free

        active_robots = [r for t in self.roadmap.mode_active_tasks(mode) for r in t.robots]
        inactive_robots_ = list(graph.robots)
        env.set_to_mode(mode)

        rep = np.full(n_groups, -1, dtype=int)
        for nu in range(nature.n_states):
            g = int(group_of[nu])
            if rep[g] < 0:
                rep[g] = nu

        ref = self._compose_full_config(graph, new_idx, active_idx, nature.configs[int(rep[0])])
        has_batch = hasattr(env, "batch_is_collision_free")
        if has_batch:
            blocked_v = ~env.batch_is_collision_free(ref, mode, robots=inactive_robots_)
        else:
            blocked_v = np.asarray(
                [not env.is_collision_free_for_robot(inactive_robots_, q, mode, set_mode=False)
                 for q in ref], dtype=bool)
        free[blocked_v, :] = False
        n_checks = len(new_idx)

        try:
            a_frames, a_radii = robot_frame_spheres(env, active_robots, ref[0])
            i_frames, i_radii = robot_frame_spheres(env, inactive_robots_, ref[0])
        except Exception:
            a_frames, i_frames = [], []
            a_radii = i_radii = np.zeros(0)
        use_broadphase = len(a_frames) > 0 and len(i_frames) > 0
        self.stats["broadphase_modes"] = self.stats.get("broadphase_modes", 0) + 1
        self.stats["broadphase_on"] = self.stats.get("broadphase_on", 0) + int(use_broadphase)

        if use_broadphase:
            i_pos = np.empty((len(new_idx), len(i_frames), 3))
            for k, q in enumerate(ref):
                i_pos[k] = frame_positions(env, i_frames, q)
            a_pos = np.empty((n_groups, len(a_frames), 3))
            probe = ref[0].copy()
            for g in range(n_groups):
                probe[active_idx] = nature.configs[int(rep[g])]
                a_pos[g] = frame_positions(env, a_frames, probe)

            pair_reach2 = (i_radii[:, None] + a_radii[None, :]) ** 2

        alive = np.nonzero(~blocked_v)[0]
        if use_broadphase:
            alive_flat = np.ascontiguousarray(i_pos[alive].reshape(-1, 3))
            alive_sq = np.einsum("ij,ij->i", alive_flat, alive_flat)
            n_i = len(i_frames)
            pair_reach2_flat = np.tile(pair_reach2, (len(alive), 1)) if len(alive) else pair_reach2

        # Batch-check active robot self/env collisions across all n_groups in one call
        active_probes = np.tile(ref[0], (n_groups, 1))
        for g in range(n_groups):
            active_probes[g, active_idx] = nature.configs[int(rep[g])]
        if has_batch:
            active_free = env.batch_is_collision_free(active_probes, mode, robots=active_robots)
        else:
            active_free = np.asarray(
                [env.is_collision_free_for_robot(active_robots, active_probes[g], mode, set_mode=False)
                 for g in range(n_groups)], dtype=bool)
        n_checks += n_groups

        n_pruned = 0
        # Collect primary probe (candidate_k, g) pairs across ALL groups for a single SIMD batch call
        batch_rows = []
        batch_k = []
        batch_g = []
        extra_probes_by_g = {}
        for g in range(n_groups):
            if not active_free[g]:
                free[:, g] = False
                continue
            if len(alive) == 0:
                continue
            if use_broadphase:
                ap = a_pos[g]
                d2 = (alive_sq[:, None]
                      + np.einsum("ij,ij->i", ap, ap)[None, :]
                      - 2.0 * (alive_flat @ ap.T))
                touching = (d2 <= pair_reach2_flat).reshape(len(alive), n_i * len(ap))
                candidates = alive[touching.any(axis=1)]
                n_pruned += len(alive) - len(candidates)
            else:
                candidates = alive
            if len(candidates) == 0:
                continue

            active_q = nature.configs[int(rep[g])]
            configs = self._compose_full_config(graph, new_idx[candidates], active_idx, active_q)
            batch_rows.append(configs)
            batch_k.append(candidates)
            batch_g.append(np.full(len(candidates), g, dtype=int))

            if self.config.mask_bin_samples > 1 and nature.samples is not None:
                extra = np.asarray(nature.samples[int(rep[g])], dtype=np.float64)
                if len(extra) > 1:
                    extra_probes_by_g[g] = extra[1:min(len(extra), self.config.mask_bin_samples)]

        if batch_rows:
            all_configs = np.vstack(batch_rows)
            all_k = np.concatenate(batch_k)
            all_g = np.concatenate(batch_g)
            n_checks += len(all_configs)
            if has_batch:
                primary_ok = env.batch_is_collision_free(all_configs, mode)
            else:
                env.set_to_mode(mode)
                primary_ok = np.asarray(
                    [env.is_collision_free_np(q, mode, set_mode=False) for q in all_configs],
                    dtype=bool)
            free[all_k, all_g] = primary_ok

            # Extra bin samples: only check surviving (k, g) pairs, batched across all groups
            if extra_probes_by_g:
                surv_mask = primary_ok
                surv_k = all_k[surv_mask]
                surv_g = all_g[surv_mask]
                if len(surv_k):
                    ex_rows = []
                    ex_k = []
                    ex_g = []
                    for g, extra_arr in extra_probes_by_g.items():
                        ks = surv_k[surv_g == g]
                        if len(ks) == 0:
                            continue
                        for probe_q in extra_arr:
                            ex_rows.append(
                                self._compose_full_config(graph, new_idx[ks], active_idx, probe_q))
                            ex_k.append(ks)
                            ex_g.append(np.full(len(ks), g, dtype=int))
                    if ex_rows:
                        ex_configs = np.vstack(ex_rows)
                        ex_k_arr = np.concatenate(ex_k)
                        ex_g_arr = np.concatenate(ex_g)
                        n_checks += len(ex_configs)
                        if has_batch:
                            ex_ok = env.batch_is_collision_free(ex_configs, mode)
                        else:
                            env.set_to_mode(mode)
                            ex_ok = np.asarray(
                                [env.is_collision_free_np(q, mode, set_mode=False)
                                 for q in ex_configs], dtype=bool)
                        bad = ~ex_ok
                        if bad.any():
                            free[ex_k_arr[bad], ex_g_arr[bad]] = False

        self.stats["n_collision_checks"] = self.stats.get("n_collision_checks", 0) + n_checks
        self.stats["n_broadphase_pruned"] = self.stats.get("n_broadphase_pruned", 0) + n_pruned
        return free

    def _mode_entry_vertices(self, mode: Mode, graph) -> List[int]:
        """The inactive-roadmap vertices this skill mode can be ENTERED at, plus a margin"""
        entries = set()
        for (_, dst), qs in self.roadmap.seams.items():
            if dst != mode:
                continue
            for q in qs:
                entries.add(self._find_nearest_vertex(graph, np.asarray(q)[graph.indices]))
        if not entries and mode == self.env.get_start_mode():
            q = np.asarray(self.env.get_start_pos().state())
            entries.add(self._find_nearest_vertex(graph, q[graph.indices]))

        frontier, seen = deque((v, 0) for v in entries), set(entries)
        while frontier:
            v, d = frontier.popleft()
            if d >= self._ENTRY_MARGIN_HOPS:
                continue
            for j, _ in graph.adjacency[v]:
                if j not in seen:
                    seen.add(j)
                    frontier.append((j, d + 1))
        return sorted(seen)

    def _policy_exit_states(self, mode, graph, nature) -> List[Tuple[int, int]]:
        """
        The (vertex, nature state) pairs at which the CURRENT policy actually leaves this mode. A
        forward sweep of pi over the counted nature kernel from the mode's entry states
        """
        pi = self.pi_skill.get(mode)
        if pi is None:
            return []

        reached = {x for nu in range(nature.n_states) for x, _ in nature.kernel[nu] if x != DONE}
        sources = [nu for nu in range(nature.n_states) if nu not in reached] or [nature.initial]
        exits, seen = set(), set()
        stack = [(v, nu) for v in self._mode_entry_vertices(mode, graph) for nu in sources]
        while stack:
            state = stack.pop()
            if state in seen:
                continue
            seen.add(state)
            v, nu = state
            if v < 0 or v >= pi.shape[0] or nu < 0 or nu >= pi.shape[1]:
                continue
            nxt_v = int(pi[v, nu])
            if nxt_v < 0:
                continue
            for x, _ in nature.kernel[nu]:
                if x == DONE:
                    exits.add((nxt_v, nu))
                else:
                    stack.append((nxt_v, x))
        self.stats["n_policy_exit_states"] = (
            self.stats.get("n_policy_exit_states", 0) + len(exits))
        return sorted(exits)

    def _repair_policy_exits(self, mode, tasks, graph, nature, active_idx) -> int:
        """
        Collision-checks the exit edges the policy actually uses, and returns how many of them turned
        out to be blocked at their optimistic choice. The whole point of lazy exit validation: the
        optimistic pass priced every exit off its NEAREST candidate without checking it, and the memory
        `project_validate_exit_edges_time` records what that costs -- under --cost_model time the
        inactive robots' in-window motion is free, so VI parks them wherever it likes and then believes
        an exit exists from those parked states
        """
        repaired = 0
        for v, nu in self._policy_exit_states(mode, graph, nature):
            for nxt, active_config in self._exit_targets(mode, tasks, nature, nu):
                if nxt is None or nxt not in self.V_det:
                    continue
                q = self._compose_full_config(graph, [v], active_idx, active_config)[0]
                if (nxt, q.tobytes()) in self._exit_choice:
                    continue
                _, node = self.evaluate_connection_cost(q, nxt, validate=True, wide=True)

                if node != self._optimistic_choice(q, nxt):
                    repaired += 1
        self.stats["n_exit_repairs"] = self.stats.get("n_exit_repairs", 0) + repaired
        return repaired

    def _optimistic_choice(self, q: np.ndarray, mode: Mode) -> int:
        """
        The roadmap node an UNVALIDATED evaluate_connection_cost would have picked for `q`: the cheapest
        (edge cost + V) candidate, taken without a collision check
        """
        if mode not in self.V_det:
            return -1
        node_q, values, reachable = self._connect_table(mode)
        if len(reachable) == 0:
            return -1
        geo_cost = self._cost_from_diff(q[None, :] - node_q)
        candidates = self._connect_candidates(geo_cost[None, :], (geo_cost + values)[None, :])[0]
        return int(reachable[candidates[0]]) if len(candidates) else -1

    def _exit_targets(self, mode, tasks, nature, nu):
        """(successor mode, active-block configuration) for every way the mode can end at nature state `nu`"""
        if not nature.is_joint:
            if nu not in nature.exits:
                return []
            return [(self._get_successor_mode(mode, tasks[0], still_active=False),
                     nature.exits[nu])]
        return [(self._get_successor_mode_for(mode, b.finished), b.active_config)
                for b in (nature.exit_branches or {}).get(nu, [])]

    def _compute_skill_exit_values(self, mode, tasks, graph, nature, active_idx) -> np.ndarray:
        """Evaluates cost-to-go when the mode ENDS, i.e. when a skill running in it finishes"""
        out = np.full((graph.n_vertices, nature.n_states), np.inf)
        all_vertices = np.arange(graph.n_vertices)

        if not nature.is_joint:
            nxt = self._get_successor_mode(mode, tasks[0], still_active=False)
            if nxt is None:
                return out

            cache = {}
            for nu in nature.exits:
                key = quantize_to_nature_key(nature.exits[nu], nature.bin_tol)
                if key not in cache:
                    cache[key] = self._boundary_values(
                        nxt, graph, all_vertices, active_idx, nature.exits[nu], None)
                out[:, nu] = cache[key]
            return out

        cache = {}
        for nu, branches in nature.exit_branches.items():
            column = np.zeros(graph.n_vertices)
            for branch in branches:
                nxt = self._get_successor_mode_for(mode, branch.finished)
                key = (nxt, branch.finished, branch.remaining,
                       quantize_to_nature_key(branch.active_config, nature.bin_tol))
                if key not in cache:
                    cache[key] = self._boundary_values(
                        nxt, graph, all_vertices, active_idx, branch.active_config,
                        branch, nature.components)
                column = column + branch.prob * cache[key]
            out[:, nu] = column
        return out

    def _boundary_values(self, nxt, graph, vertices, active_idx, active_config,
                         branch=None, components=None) -> np.ndarray:
        """Cost-to-go just after the mode ends, for every inactive vertex, on ONE exit branch"""
        n = len(vertices)
        if nxt is None:
            return np.full(n, np.inf)
        configs = self._compose_full_config(graph, vertices, active_idx, active_config)

        if nxt in self.V_det:

            eager = self.config.validate_exit_edges and not self.config.exit_repair_rounds
            return self.evaluate_connection_costs(configs, nxt, eager)

        if nxt not in self.V_skill:
            return np.full(n, np.inf)

        other = self.roadmap.inactive_roadmaps[nxt]
        nu_next = self._successor_nature_state(nxt, branch, components)
        if nu_next is None:
            return np.full(n, np.inf)

        _, nxt_nature, nxt_active_idx = self._mode_nature(nxt)
        projected = np.ascontiguousarray(configs[:, other.indices])
        verts = other.vertices
        sq_verts = np.einsum("ij,ij->i", verts, verts)
        nearest = np.empty(len(projected), dtype=np.intp)
        chunk = max(1, 32_000_000 // max(1, len(verts)))
        for start in range(0, len(projected), chunk):
            block = projected[start:start + chunk]
            d2 = sq_verts[None, :] - 2.0 * (block @ verts.T)
            nearest[start:start + len(block)] = np.argmin(d2, axis=1)
        targets = self._compose_full_config(
            other, nearest, nxt_active_idx, nxt_nature.configs[nu_next])
        values = self.V_skill[nxt][nearest, nu_next]
        out_vals = self._cost(configs, targets) + values

        # Enforce one-epoch per-robot reach consistency on skill->skill seams when at least
        # one finite within-reach exit vertex exists, preventing VI from hallucinating large
        # alignment teleports into the next skill mode.
        other_slices = inactive_robot_slices(self.env, other.robots)
        if other_slices and len(projected) > 0:
            reach = inactive_step_radius(self.roadmap.config, self.env)
            matched = verts[nearest]
            max_r_dist = np.zeros(len(projected), dtype=np.float64)
            for a, b in other_slices:
                d_r = np.linalg.norm(projected[:, a:b] - matched[:, a:b], axis=1)
                np.maximum(max_r_dist, d_r, out=max_r_dist)
            within = (max_r_dist <= reach + 1e-6) & np.isfinite(out_vals)
            if within.any():
                out_vals = np.where(max_r_dist <= reach + 1e-6, out_vals, np.inf)
        return out_vals

    def _successor_nature_state(self, nxt, branch, components) -> Optional[int]:
        """The nature state `nxt` is entered at, once the previous mode ended"""
        _, nxt_nature, _ = self._mode_nature(nxt)
        survivors = ({} if branch is None or components is None else
                     {name: state for name, state in zip(components, branch.remaining)
                      if state != DONE})

        def state_of(name: str) -> Optional[int]:
            if name in survivors:
                return int(survivors[name])
            fresh = self.roadmap.nature_sets.get(name)
            return None if fresh is None else int(fresh.initial)

        if nxt_nature.is_joint:
            key = tuple(state_of(name) for name in nxt_nature.components)
            if any(k is None for k in key):
                return None
            return nxt_nature.index.get(key)
        return state_of(self.roadmap.mode_active_tasks(nxt)[0].name)

    def _compute_early_goal_values(self, mode, graph, nature, active_idx=None) -> Dict[int, np.ndarray]:
        """
        Extracts downstream cost-to-go columns for vertices where an inactive robot completes its task
        early while the mode's skills are all still running — supporting BOTH:
          (1) geometric-only early completions (active skill set unchanged), and
          (2) concurrent-skill co-entry (an inactive robot enters a new skill mid-mode,
              e.g. [0, 4] -> [1, 4], shrinking `other.indices` and entering a joint NatureSet).
        """
        if graph.n_vertices == 0:
            return {}
        cur_tasks = self.roadmap.mode_active_tasks(mode)
        cur_names = [t.name for t in cur_tasks]
        if active_idx is None:
            active_idx = subspace_indices(self.env, [r for t in cur_tasks for r in t.robots])

        # Gather all vertices on or near an inactive robot's geometric task goal
        cand_set = set(int(v) for v in graph.seeds.get("task_goal", []))
        inact_slices = inactive_robot_slices(self.env, graph.robots)
        for r_name, (a, b) in zip(graph.robots, inact_slices):
            r_idx = self.env.robots.index(r_name)
            tid = mode.task_ids[r_idx]
            task = self.env.tasks[tid]
            if task.goal is None or getattr(task, "skill", None) is not None:
                continue
            try:
                g_pt = task.goal.sample(mode)
            except Exception:
                continue
            if g_pt is None or len(g_pt) != (b - a):
                continue
            dists = np.linalg.norm(graph.vertices[:, a:b] - np.asarray(g_pt, dtype=np.float64), axis=1)
            hits = np.nonzero(dists < 1e-2)[0]
            cand_set.update(int(v) for v in hits)

        if not cand_set:
            return {}

        # Reverse index for current nature state -> component tuple (if already joint)
        cur_rev = None
        if nature.is_joint and nature.index is not None:
            cur_rev = {idx: tup for tup, idx in nature.index.items()}

        graph_idx_pos = {int(c): k for k, c in enumerate(graph.indices)}
        inherited: Dict[int, np.ndarray] = {}
        inherited_modes: Dict[int, Mode] = {}

        for v in sorted(cand_set):
            q = self._compose_full_config(graph, [v], active_idx, nature.configs[nature.initial])[0]
            cfg = self.env.get_start_pos().from_flat(q)
            try:
                if not self.env.is_transition(cfg, mode):
                    continue
                nxts = self.env.get_next_modes(cfg, mode)
            except ValueError:
                continue
            if not nxts:
                continue

            # Pick the best modelled successor skill mode (prefer one with finite V)
            nxt = None
            for cand_m in nxts:
                if cand_m in self.V_skill and np.isfinite(self.V_skill[cand_m]).any():
                    nxt = cand_m
                    break
            if nxt is None:
                continue

            other = self.roadmap.inactive_roadmaps[nxt]
            _, nxt_nature, _ = self._mode_nature(nxt)

            # Case 1: active skill set unchanged (inactive robot completed a geometric task)
            if (np.array_equal(graph.indices, other.indices)
                    and nxt_nature.n_states == nature.n_states):
                v_other = self._find_nearest_vertex(other, graph.vertices[v])
                other_slices = inactive_robot_slices(self.env, other.robots)
                if other_slices:
                    reach = inactive_step_radius(self.roadmap.config, self.env)
                    max_gap = max(
                        float(np.linalg.norm(other.vertices[v_other, a:b] - graph.vertices[v, a:b]))
                        for a, b in other_slices
                    )
                    if max_gap > reach + 1e-6:
                        continue
                col = self.V_skill[nxt][v_other]
                if np.isfinite(col).any():
                    inherited[int(v)] = col.copy()
                    inherited_modes[int(v)] = nxt
                continue

            # Case 2: concurrent-skill co-entry (an inactive robot starts a NEW skill mid-mode!)
            if nxt_nature.is_joint and nxt_nature.components and nxt_nature.index is not None:
                if not set(cur_names).issubset(set(nxt_nature.components)):
                    continue
                if len(other.indices) == 0:
                    v_other = 0
                else:
                    if not all(int(c) in graph_idx_pos for c in other.indices):
                        continue
                    proj_pos = [graph_idx_pos[int(c)] for c in other.indices]
                    q_other_sub = graph.vertices[v, proj_pos]
                    v_other = self._find_nearest_vertex(other, q_other_sub)
                    # Enforce one-epoch per-robot reach consistency on remaining inactive robots
                    other_slices = inactive_robot_slices(self.env, other.robots)
                    if other_slices:
                        reach = inactive_step_radius(self.roadmap.config, self.env)
                        max_gap = max(
                            float(np.linalg.norm(other.vertices[v_other, a:b] - q_other_sub[a:b]))
                            for a, b in other_slices
                        )
                        if max_gap > reach + 1e-6:
                            continue

                col = np.full(nature.n_states, np.inf, dtype=np.float64)
                nxt_v_row = self.V_skill[nxt][v_other]
                for nu in range(nature.n_states):
                    if cur_rev is not None:
                        tup = cur_rev.get(nu)
                        if tup is None:
                            continue
                        cur_map = {name: int(st) for name, st in zip(nature.components, tup)}
                    else:
                        cur_map = {cur_names[0]: int(nu)}
                    key_list = []
                    ok_key = True
                    for cname in nxt_nature.components:
                        if cname in cur_map:
                            key_list.append(cur_map[cname])
                        else:
                            fresh_nat = self.roadmap.nature_sets.get(cname)
                            if fresh_nat is None:
                                ok_key = False
                                break
                            key_list.append(int(fresh_nat.initial))
                    if not ok_key:
                        continue
                    nxt_nu = nxt_nature.index.get(tuple(key_list))
                    if nxt_nu is not None:
                        val = float(nxt_v_row[nxt_nu])
                        if np.isfinite(val):
                            col[nu] = val
                if np.isfinite(col).any():
                    inherited[int(v)] = col
                    inherited_modes[int(v)] = nxt

        if not hasattr(self, "inherited_modes"):
            self.inherited_modes = {}
        self.inherited_modes[mode] = inherited_modes
        return inherited

    def _unmodelled_early_goal_vertices(self, mode, graph, nature, active_idx, inherited=None) -> List[int]:
        """
        Inactive-roadmap vertices where the EXECUTOR would leave this mode into a mode the model does
        not contain (or cannot map into via `inherited`).
        """
        if graph.n_vertices == 0 or self.config.block_unmodelled_early_goals is False:
            return []
        cand_set = set(int(v) for v in graph.seeds.get("task_goal", []))
        # Also include any vertex near a geometric goal of an inactive robot's current task
        inact_slices = inactive_robot_slices(self.env, graph.robots)
        for r_name, (a, b) in zip(graph.robots, inact_slices):
            r_idx = self.env.robots.index(r_name)
            tid = mode.task_ids[r_idx]
            task = self.env.tasks[tid]
            if task.goal is None or getattr(task, "skill", None) is not None:
                continue
            try:
                g_pt = task.goal.sample(mode)
            except Exception:
                continue
            if g_pt is None or len(g_pt) != (b - a):
                continue
            dists = np.linalg.norm(graph.vertices[:, a:b] - np.asarray(g_pt, dtype=np.float64), axis=1)
            hits = np.nonzero(dists < 1e-2)[0]
            cand_set.update(int(v) for v in hits)

        if not cand_set:
            return []
        out: List[int] = []
        for v in sorted(cand_set):
            if inherited is not None and int(v) in inherited:
                continue
            q = self._compose_full_config(graph, [v], active_idx, nature.configs[nature.initial])[0]
            config = self.env.get_start_pos().from_flat(q)
            try:
                if not self.env.is_transition(config, mode):
                    continue
                nxt = self.env.get_next_modes(config, mode)
            except ValueError:
                continue

            if nxt and not any(
                (m in self.V_skill and np.isfinite(self.V_skill[m]).any())
                or (m in self.det_nodes and m in self.V_det and np.isfinite(self.V_det[m]).any())
                for m in nxt
            ):
                out.append(int(v))
        return out

    @staticmethod
    def _topological_nature_order(nature) -> List[int]:
        """Computes topological ordering of discrete nature states from start to finish"""
        indegree = [0] * nature.n_states
        for i, successors in enumerate(nature.kernel):
            for j, _ in successors:
                if j != DONE and j != i:
                    indegree[j] += 1
        queue = deque([i for i in range(nature.n_states) if indegree[i] == 0])
        order = []
        while queue:
            i = queue.popleft()
            order.append(i)
            for j, _ in nature.kernel[i]:
                if j != DONE and j != i:
                    indegree[j] -= 1
                    if indegree[j] == 0:
                        queue.append(j)
        if len(order) != nature.n_states:
            remaining = [i for i in range(nature.n_states) if indegree[i] > 0]
            order.extend(remaining)
        return order

    def _repair_policy_exits_inplace(self, mode: Mode, prepared: dict) -> int:
        """
        Collision-checks only the exit edges the current policy actually uses, patching
        ``prepared['exit_values']`` in-place so exit repair only re-runs VI (not mask/exits/chunks).
        """
        tasks = prepared["tasks"]
        graph = prepared["graph"]
        nature = prepared["nature"]
        active_idx = prepared["active_idx"]
        exit_values = prepared["exit_values"]

        repaired = 0
        touched_cells = set()
        for v, nu in self._policy_exit_states(mode, graph, nature):
            for nxt, active_config in self._exit_targets(mode, tasks, nature, nu):
                if nxt is None or nxt not in self.V_det:
                    continue
                q = self._compose_full_config(graph, [v], active_idx, active_config)[0]
                if (nxt, q.tobytes()) in self._exit_choice:
                    continue
                _, node = self.evaluate_connection_cost(q, nxt, validate=True, wide=True)
                if node != self._optimistic_choice(q, nxt):
                    repaired += 1
                    touched_cells.add((v, nu))

        # Recompute ONLY the modified (v, nu) cells in exit_values
        if touched_cells:
            for v, nu in touched_cells:
                v_arr = np.array([v], dtype=int)
                if not nature.is_joint:
                    nxt = self._get_successor_mode(mode, tasks[0], still_active=False)
                    val = self._boundary_values(
                        nxt, graph, v_arr, active_idx, nature.exits[nu], None)[0]
                    exit_values[v, nu] = val
                else:
                    branches = (nature.exit_branches or {}).get(nu, [])
                    total_v = 0.0
                    for branch in branches:
                        nxt = self._get_successor_mode_for(mode, branch.finished)
                        bv = self._boundary_values(
                            nxt, graph, v_arr, active_idx, branch.active_config,
                            branch, nature.components)[0]
                        total_v += branch.prob * bv
                    exit_values[v, nu] = total_v

        self.stats["n_exit_repairs"] = self.stats.get("n_exit_repairs", 0) + repaired
        return repaired

    def _prepare_skill(self, mode: Mode) -> dict:
        """Precomputes mask, exit values, chunk costs, and action graph ONCE per skill mode."""
        graph = self.roadmap.inactive_roadmaps[mode]
        tasks, nature, active_idx = self._mode_nature(mode)
        n_vertices, n_nature = graph.n_vertices, nature.n_states
        src, dst = [], []
        for i, adjacent in enumerate(graph.adjacency):
            if self.config.allow_wait:
                src.append(i)
                dst.append(i)
            for j, _ in adjacent:
                src.append(i)
                dst.append(j)
        src, dst = np.asarray(src, dtype=int), np.asarray(dst, dtype=int)
        self.stats["n_actions"] = self.stats.get("n_actions", 0) + len(src)
        self.stats["n_nature"] = self.stats.get("n_nature", 0) + n_nature
        self.stats["n_skill_vertices"] = self.stats.get("n_skill_vertices", 0) + n_vertices
        group_of = self._position_groups(nature)
        self.stats["n_position_groups"] = (
            self.stats.get("n_position_groups", 0) + int(group_of.max()) + 1)
        _t0 = time.perf_counter()
        blocked = self._compute_robot_collision_mask(mode, graph, nature, active_idx, group_of)
        _t1 = time.perf_counter()
        self.stats["t_mask"] = self.stats.get("t_mask", 0.0) + (_t1 - _t0)
        exit_values = self._compute_skill_exit_values(mode, tasks, graph, nature, active_idx)
        _t2 = time.perf_counter()
        self.stats["t_exit"] = self.stats.get("t_exit", 0.0) + (_t2 - _t1)
        inherited = self._compute_early_goal_values(mode, graph, nature, active_idx=active_idx)

        for v in self._unmodelled_early_goal_vertices(mode, graph, nature, active_idx, inherited=inherited):
            blocked[v, :] = True
        self.exit_values[mode], self.inherited[mode] = exit_values, inherited

        order = self._topological_nature_order(nature)
        no_choice = graph.n_vertices <= 1
        exit_finite = np.isfinite(exit_values).any(axis=0)
        dead = blocked.all(axis=0).copy()
        if no_choice:
            for nu in reversed(order):
                if dead[nu]:
                    continue
                alive = False
                for x, _ in nature.kernel[nu]:
                    if (exit_finite[nu] if x == DONE else not dead[x]):
                        alive = True
                        break
                dead[nu] = not alive
        kernel = nature.kernel
        if dead.any():
            kernel = []
            for nu in range(nature.n_states):
                keep = [(x, p) for x, p in nature.kernel[nu] if x == DONE or not dead[x]]
                total_p = sum(p for _, p in keep)
                kernel.append([(x, p / total_p) for x, p in keep] if total_p > 0.0
                              else list(nature.kernel[nu]))

        w = self.config.max_sum_weight if self.config.max_sum_weight is not None else 0.01
        active_q_dummy = nature.configs[0]
        starts_I = self._compose_full_config(graph, src, active_idx, active_q_dummy)
        ends_I = self._compose_full_config(graph, dst, active_idx, active_q_dummy)
        s_I = batch_config_cost(starts_I, ends_I, self.env.cost_metric, "sum", tmp_agent_slice=self.slice)
        m_I = batch_config_cost(starts_I, ends_I, self.env.cost_metric, "max", w=0.0, tmp_agent_slice=self.slice)

        # Vectorized chunk_costs across all (nu, x) transitions in one batch call
        trans_pairs = []
        geometry_keys_seen = set()
        for nu in range(n_nature):
            for x, _ in kernel[nu]:
                if x == DONE:
                    end_config = nature.exits[nu]
                    key = (int(group_of[nu]), quantize_to_nature_key(end_config, nature.bin_tol))
                else:
                    end_config = nature.configs[x]
                    key = (int(group_of[nu]), int(group_of[x]))
                trans_pairs.append((nu, x, nature.configs[nu], end_config))
                geometry_keys_seen.add(key)

        chunk_costs = {}
        if trans_pairs:
            n_tr = len(trans_pairs)
            starts_A = np.tile(self.template, (n_tr, 1))
            ends_A = np.tile(self.template, (n_tr, 1))
            for k_tr, (_, _, q_s, q_e) in enumerate(trans_pairs):
                starts_A[k_tr, active_idx] = q_s
                ends_A[k_tr, active_idx] = q_e
            s_A_arr = batch_config_cost(starts_A, ends_A, self.env.cost_metric, "sum", tmp_agent_slice=self.slice)
            m_A_arr = batch_config_cost(starts_A, ends_A, self.env.cost_metric, "max", w=0.0, tmp_agent_slice=self.slice)
            for k_tr, (nu, x, _, _) in enumerate(trans_pairs):
                chunk_costs[(nu, x)] = (float(m_A_arr[k_tr]), float(s_A_arr[k_tr]))

        mode_bytes = 5 * len(src) * 8 + 2 * len(chunk_costs) * 8
        self.stats["n_transitions"] = self.stats.get("n_transitions", 0) + len(chunk_costs)
        self.stats["n_geometry_keys"] = self.stats.get("n_geometry_keys", 0) + len(geometry_keys_seen)
        self.stats["n_skill_modes"] = self.stats.get("n_skill_modes", 0) + 1
        self.stats["geometry_peak_bytes"] = max(
            self.stats.get("geometry_peak_bytes", 0), mode_bytes)
        self.stats["geometry_sum_bytes"] = (
            self.stats.get("geometry_sum_bytes", 0) + mode_bytes)
        _t3 = time.perf_counter()
        self.stats["t_chunk"] = self.stats.get("t_chunk", 0.0) + (_t3 - _t2)

        layered = kernel_is_layered(nature)
        self.stats["vi_layered_modes"] = self.stats.get("vi_layered_modes", 0) + int(layered)

        # Build CSR representation for Numba-JIT Bellman VI and O(1) edge lookup
        row_ptr = np.zeros(n_vertices + 1, dtype=np.int64)
        for v_i, adjacent in enumerate(graph.adjacency):
            deg = len(adjacent) + (1 if self.config.allow_wait else 0)
            row_ptr[v_i + 1] = row_ptr[v_i] + deg
        edge_lookup: Dict[Tuple[int, int], int] = {}
        for e_i in range(len(src)):
            edge_lookup[(int(src[e_i]), int(dst[e_i]))] = e_i

        k_ptr = np.zeros(n_nature + 1, dtype=np.int64)
        k_next_l: List[int] = []
        k_prob_l: List[float] = []
        k_mA_l: List[float] = []
        k_sA_l: List[float] = []
        for nu in range(n_nature):
            for x, p in kernel[nu]:
                k_next_l.append(-1 if x == DONE else int(x))
                k_prob_l.append(float(p))
                m_A_v, s_A_v = chunk_costs[(nu, x)]
                k_mA_l.append(m_A_v)
                k_sA_l.append(s_A_v)
            k_ptr[nu + 1] = len(k_next_l)

        inh_v = np.asarray(list(inherited.keys()), dtype=np.int64)
        inh_vals = (
            np.asarray([inherited[int(v)] for v in inh_v], dtype=np.float64)
            if len(inh_v)
            else np.zeros((0, n_nature), dtype=np.float64)
        )

        # Pre-seed any previously known colliding swept edges from _swept_edge_cache
        blocked_edge_keys: set = set()
        if self._swept_edge_cache:
            for (c_mode, c_v, c_nv, c_nu), is_ok in self._swept_edge_cache.items():
                if not is_ok and c_mode == mode and c_nu < n_nature:
                    e_idx = edge_lookup.get((c_v, c_nv))
                    if e_idx is not None:
                        blocked_edge_keys.add(e_idx * n_nature + c_nu)

        return {
            "graph": graph,
            "tasks": tasks,
            "nature": nature,
            "active_idx": active_idx,
            "src": src,
            "dst": dst,
            "s_I": np.ascontiguousarray(s_I, dtype=np.float64),
            "m_I": np.ascontiguousarray(m_I, dtype=np.float64),
            "w": w,
            "blocked": np.ascontiguousarray(blocked, dtype=np.bool_),
            "exit_values": np.ascontiguousarray(exit_values, dtype=np.float64),
            "inherited": inherited,
            "order": order,
            "order_rev": np.asarray(list(reversed(order)), dtype=np.int64),
            "kernel": kernel,
            "chunk_costs": chunk_costs,
            "layered": layered,
            "row_ptr": row_ptr,
            "col_dst": np.ascontiguousarray(dst, dtype=np.int64),
            "edge_lookup": edge_lookup,
            "k_ptr": k_ptr,
            "k_next": np.asarray(k_next_l, dtype=np.int64),
            "k_prob": np.asarray(k_prob_l, dtype=np.float64),
            "k_mA": np.asarray(k_mA_l, dtype=np.float64),
            "k_sA": np.asarray(k_sA_l, dtype=np.float64),
            "inh_v": inh_v,
            "inh_vals": inh_vals,
            "blocked_edge_keys": blocked_edge_keys,
        }

    def _certify_policy_swept_edges(self, mode: Mode, prepared: dict) -> int:
        """Lazy-MDP swept-edge certification: forward-sweep the current policy pi_skill[mode]
        from entry vertices and batch-validate interpolated mid-epoch states for every
        policy-used (v -> v', nu -> nu') transition in ONE CoMotion SIMD call.
        Any colliding transition is blocked in ``prepared['blocked_edge_keys']``."""
        pi = self.pi_skill.get(mode)
        if pi is None:
            return 0
        graph = prepared["graph"]
        nature = prepared["nature"]
        active_idx = prepared["active_idx"]
        edge_lookup = prepared["edge_lookup"]
        blocked_edge_keys = prepared["blocked_edge_keys"]
        n_nature = nature.n_states
        n_sub = max(1, int(self.config.swept_edge_substeps))

        if graph.n_vertices == 0 or len(graph.indices) == 0:
            return 0

        # Collect all (v, v_next, nu, x) transitions reachable under current policy pi
        reached = {x for nu in range(n_nature) for x, _ in nature.kernel[nu] if x != DONE}
        sources = [nu for nu in range(n_nature) if nu not in reached] or [nature.initial]
        seen = set()
        stack = [(v, nu) for v in self._mode_entry_vertices(mode, graph) for nu in sources]
        to_check = []  # list of (v, nxt_v, nu, x_or_DONE, q_a_start, q_a_end)
        queued_triples = set()

        while stack:
            state = stack.pop()
            if state in seen:
                continue
            seen.add(state)
            v, nu = state
            if v < 0 or v >= pi.shape[0] or nu < 0 or nu >= pi.shape[1]:
                continue
            nxt_v = int(pi[v, nu])
            if nxt_v < 0:
                continue
            for x, _ in nature.kernel[nu]:
                if x != DONE:
                    stack.append((nxt_v, x))
                cache_key = (mode, v, nxt_v, nu)
                if cache_key in self._swept_edge_cache or (v, nxt_v, nu) in queued_triples:
                    continue
                q_a0 = nature.configs[nu]
                if x == DONE:
                    q_a1 = nature.exits.get(nu, q_a0)
                else:
                    q_a1 = nature.configs[x]
                to_check.append((v, nxt_v, nu, q_a0, q_a1))
                queued_triples.add((v, nxt_v, nu))

        if not to_check:
            return 0

        # Build all mid-epoch interpolated configurations in one contiguous matrix
        alphas = np.linspace(0.0, 1.0, n_sub + 2, dtype=np.float64)[1:-1]
        n_tr = len(to_check)
        n_tot = n_tr * len(alphas)
        configs = np.tile(self.template, (n_tot, 1))
        inact_idx = graph.indices
        verts = graph.vertices
        row = 0
        for v, nxt_v, _, q_a0, q_a1 in to_check:
            qi0 = verts[v]
            qi1 = verts[nxt_v]
            di = qi1 - qi0
            da = q_a1 - q_a0
            for a in alphas:
                configs[row, inact_idx] = qi0 + a * di
                configs[row, active_idx] = q_a0 + a * da
                row += 1

        if hasattr(self.env, "batch_is_collision_free"):
            ok_flat = self.env.batch_is_collision_free(configs, mode)
        else:
            self.env.set_to_mode(mode)
            ok_flat = np.asarray(
                [self.env.is_collision_free_np(q, mode, set_mode=False) for q in configs],
                dtype=bool,
            )
        ok_mat = ok_flat.reshape(n_tr, len(alphas)).all(axis=1)
        self.stats["n_swept_cc"] = self.stats.get("n_swept_cc", 0) + n_tot

        newly_blocked = 0
        for idx_t, (v, nxt_v, nu, _, _) in enumerate(to_check):
            is_free = bool(ok_mat[idx_t])
            cache_key = (mode, v, nxt_v, nu)
            # Only mark cache True if all outgoing nature branches at (v, nxt_v, nu) passed
            prev = self._swept_edge_cache.get(cache_key)
            if prev is None:
                self._swept_edge_cache[cache_key] = is_free
            elif not is_free:
                self._swept_edge_cache[cache_key] = False
            if not is_free:
                e_idx = edge_lookup.get((v, nxt_v))
                if e_idx is not None:
                    ek = e_idx * n_nature + nu
                    if ek not in blocked_edge_keys:
                        blocked_edge_keys.add(ek)
                        newly_blocked += 1
        return newly_blocked

    def _run_skill_vi(self, mode: Mode, prepared: dict) -> None:
        """Runs the backward expectimax Bellman sweep for a prepared skill mode.
        Uses Numba-JIT CSR kernel when available (20-50x faster on dense/cyclic MDPs)."""
        _t3 = time.perf_counter()
        graph = prepared["graph"]
        nature = prepared["nature"]
        src = prepared["src"]
        dst = prepared["dst"]
        s_I = prepared["s_I"]
        m_I = prepared["m_I"]
        w = prepared["w"]
        blocked = prepared["blocked"]
        exit_values = prepared["exit_values"]
        inherited = prepared["inherited"]
        order = prepared["order"]
        kernel = prepared["kernel"]
        chunk_costs = prepared["chunk_costs"]
        layered = prepared["layered"]
        blocked_edge_keys = prepared["blocked_edge_keys"]

        n_vertices, n_nature = graph.n_vertices, nature.n_states
        is_sum = self.env.cost_reduction == "sum"
        is_time = self.config.objective == "time"
        duration = self.env.v_ref / self.roadmap.config.decision_frequency if is_time else 0.0
        dist_wt = self.config.skill_epoch_distance_weight if is_time else 1.0
        step_r = max(1e-6, float(inactive_step_radius(self.roadmap.config, self.env)))
        smooth_wt = float(self.config.vel_smoothness_weight) / step_r if is_time else 0.0
        progress_first = bool(self.config.progress_first_tie_break)
        max_sweeps = 1 if layered else self.config.vi_max_iters

        if _HAS_NUMBA and self.config.use_numba_vi and n_vertices > 0 and n_nature > 0:
            blk_arr = (
                np.asarray(sorted(blocked_edge_keys), dtype=np.int64)
                if blocked_edge_keys
                else np.empty(0, dtype=np.int64)
            )
            fn = _bellman_vi_numba if max_sweeps == 1 else _bellman_vi_numba_cyclic
            V, pi, n_iters = fn(
                n_vertices,
                n_nature,
                prepared["row_ptr"],
                prepared["col_dst"],
                s_I,
                m_I,
                prepared["k_ptr"],
                prepared["k_next"],
                prepared["k_prob"],
                prepared["k_mA"],
                prepared["k_sA"],
                prepared["order_rev"],
                blocked,
                exit_values,
                prepared["inh_v"],
                prepared["inh_vals"],
                blk_arr,
                is_sum,
                is_time,
                float(w),
                float(duration),
                float(dist_wt),
                float(smooth_wt),
                progress_first,
                float(self.config.vi_tie_tol),
                float(self.config.vi_tol),
                int(max_sweeps),
            )
        else:
            n_iters = 0
            w_sI = w * s_I
            smooth_vec = smooth_wt * (m_I ** 2) if is_time else np.zeros_like(m_I)
            geo_buf = np.empty(len(src))
            term_buf = np.empty(len(src))
            onw_buf = np.empty(len(src))
            V = np.zeros((n_vertices, n_nature))
            pi = np.full((n_vertices, n_nature), -1, dtype=int)
            blk_by_nu: Dict[int, List[int]] = {}
            for ek in blocked_edge_keys:
                e_i, nu_i = divmod(ek, n_nature)
                blk_by_nu.setdefault(nu_i, []).append(e_i)
            for _ in range(max_sweeps):
                delta = 0.0
                for nu in reversed(order):
                    previous_column = V[:, nu].copy() if max_sweeps > 1 else None
                    total = np.zeros(len(src))
                    onw_total = np.zeros(len(src))

                    for x, p in kernel[nu]:
                        if x == DONE:
                            onward = exit_values[:, nu]
                        else:
                            onward = V[:, x]
                        m_A, s_A = chunk_costs[(nu, x)]
                        if is_sum:
                            np.add(s_I, s_A, out=geo_buf)
                        else:
                            np.maximum(m_I, m_A, out=geo_buf)
                            geo_buf += w_sI
                            geo_buf += w * s_A
                        if is_time:
                            geo_buf *= dist_wt
                            geo_buf += smooth_vec
                            geo_buf += duration

                        np.take(onward, dst, out=onw_buf)
                        onw_total += p * onw_buf
                        np.add(onw_buf, geo_buf, out=term_buf)
                        term_buf *= p
                        total += term_buf

                    if nu in blk_by_nu:
                        total[blk_by_nu[nu]] = np.inf

                    column = np.full(n_vertices, np.inf)
                    np.minimum.at(column, src, total)

                    tol = 1e-12 + self.config.vi_tie_tol * np.abs(column[src])
                    tie = np.nonzero(total <= column[src] + tol)[0]
                    gi = s_I if is_sum else m_I
                    if progress_first:
                        tie = tie[np.lexsort((-gi[tie], -np.round(onw_total[tie], 8)))]
                    else:
                        tie = tie[np.argsort(-gi[tie], kind="stable")]
                    choice = np.full(n_vertices, -1, dtype=int)
                    choice[src[tie]] = dst[tie]

                    V[:, nu], pi[:, nu] = column, choice
                    V[blocked[:, nu], nu] = np.inf

                    for v, values in inherited.items():
                        if blocked[v, nu]:
                            continue
                        V[v, nu], pi[v, nu] = values[nu], v
                    pi[~np.isfinite(V[:, nu]), nu] = -1

                    if previous_column is not None:
                        delta = max(delta, self._value_delta(V[:, nu], previous_column))

                n_iters += 1
                if delta < self.config.vi_tol:
                    break

        _t4 = time.perf_counter()
        self.stats["t_vi"] = self.stats.get("t_vi", 0.0) + (_t4 - _t3)
        self.stats["vi_iterations"] = max(self.stats.get("vi_iterations", 0), int(n_iters))
        self.V_skill[mode], self.pi_skill[mode], self.blocked[mode] = V, pi, blocked

    def policy_reachable_modes(self) -> List[Mode]:
        """LAO* policy envelope: modes actually reachable from start_mode under the
        current optimal policy (pi_det, pi_skill). Used to focus policy shortcutting
        and inactive densification strictly where the optimal policy spends mass."""
        start_mode = self.env.get_start_mode()
        visited = []
        seen = set()
        queue = deque([start_mode])
        seen.add(start_mode)

        while queue:
            mode = queue.popleft()
            visited.append(mode)
            if self.env.is_terminal_mode(mode):
                continue
            if mode in self.V_det:
                exits = self.det_exit.get(mode, {})
                pi = self.pi_det.get(mode)
                V = self.V_det[mode]
                # Follow policy from entry nodes (or global start) to find chosen exit modes
                entry_qs = self.roadmap.get_mode_entry_configs(mode)
                if mode == start_mode:
                    entry_qs = [np.asarray(self.env.get_start_pos().state(), dtype=np.float64)] + list(entry_qs)
                nodes = self.det_nodes[mode]
                node_qs = np.stack([np.asarray(n.state.q.state()) for n in nodes]) if nodes else None
                next_modes = set()
                if node_qs is not None and len(nodes):
                    for q_e in entry_qs[:12]:
                        d = np.linalg.norm(node_qs - q_e, axis=1)
                        # Prefer nearest finite node
                        fin = np.isfinite(V)
                        if not fin.any():
                            continue
                        d_masked = np.where(fin, d, np.inf)
                        i = int(np.argmin(d_masked))
                        seen_i = set()
                        while i >= 0 and i not in seen_i:
                            seen_i.add(i)
                            nxt_i = int(pi[i])
                            if nxt_i < 0:
                                break
                            i = nxt_i
                        child = exits.get(i)
                        if child is not None:
                            next_modes.add(child.state.mode)
                if not next_modes:
                    for child in exits.values():
                        next_modes.add(child.state.mode)
                for nm in next_modes:
                    if nm not in seen:
                        seen.add(nm)
                        queue.append(nm)
            elif mode in self.V_skill:
                tasks, nature, _ = self._mode_nature(mode)
                graph = self.roadmap.inactive_roadmaps.get(mode)
                if graph is None:
                    continue
                next_modes = set()
                for v_ex, nu in self._policy_exit_states(mode, graph, nature):
                    for nxt, _ in self._exit_targets(mode, tasks, nature, nu):
                        if nxt is not None:
                            next_modes.add(nxt)
                # Also follow any early-goal inherited skill mode reached by the policy!
                inh_map = getattr(self, "inherited_modes", {}).get(mode, {})
                if inh_map:
                    pi_m = self.pi_skill.get(mode)
                    if pi_m is not None:
                        reached_v = set(int(x) for x in np.unique(pi_m) if x >= 0)
                        for v_inh, m_inh in inh_map.items():
                            if v_inh in reached_v:
                                next_modes.add(m_inh)
                if not next_modes:
                    for src_m, dst_m in self.roadmap.seams:
                        if src_m == mode:
                            next_modes.add(dst_m)
                for nm in next_modes:
                    if nm not in seen:
                        seen.add(nm)
                        queue.append(nm)
        return visited

    def _solve_skill(self, mode: Mode):
        """Solves optimal reactive policy in a skill mode via backward expectimax Bellman updates"""
        prepared = self._prepare_skill(mode)
        self._run_skill_vi(mode, prepared)

    def validated_chain(self, mode: Mode, node: int, max_repairs: int = 8) -> List[int]:
        """
        The pi_det chain out of `node`, with every edge on it proved collision-free. This is where
        det_edge_validation="execution" pays its bill
        """
        for _ in range(max_repairs + 1):
            nodes, policy = self.det_nodes[mode], self.pi_det[mode]
            if node >= len(nodes):
                return []
            chain, i, seen, blocked = [], int(node), set(), False
            while i >= 0 and i not in seen:
                seen.add(i)
                chain.append(i)
                j = int(policy[i])
                if j < 0:
                    break
                if not self._is_edge_collision_free(nodes[i], nodes[j], mode):
                    self.stats["n_chain_edges_blocked"] = (
                        self.stats.get("n_chain_edges_blocked", 0) + 1)
                    blocked = True
                    break
                i = j
            if not blocked:
                return chain
            self.stats["n_chain_repairs"] = self.stats.get("n_chain_repairs", 0) + 1
            self._connect_cache.pop(mode, None)
            self._solve_deterministic(mode)
        return chain

    def min_epochs_to_exit(self, mode: Mode, nu: int) -> int:
        """Minimum number of decision epochs from nature state `nu` before DONE can occur.
        Returns 1 if DONE is reachable in one step from `nu`, >= 2 if the skill is guaranteed
        to run for at least that many epochs (e.g., right after starting a retry attempt)."""
        cache = getattr(self, "_min_exit_epochs_cache", None)
        if cache is None:
            cache = {}
            self._min_exit_epochs_cache = cache
        dist = cache.get(mode)
        if dist is None:
            _, nature, _ = self._mode_nature(mode)
            n = nature.n_states
            dist = np.full(n, 999, dtype=np.int32)
            radj: List[List[int]] = [[] for _ in range(n)]
            q = deque()
            for s in range(n):
                for nx, p in nature.kernel[s]:
                    if p <= 0.0:
                        continue
                    if nx == DONE:
                        if dist[s] > 1:
                            dist[s] = 1
                            q.append(s)
                    elif 0 <= nx < n:
                        radj[nx].append(s)
            while q:
                u = q.popleft()
                du = int(dist[u]) + 1
                for prev in radj[u]:
                    if du < dist[prev]:
                        dist[prev] = du
                        q.append(prev)
            cache[mode] = dist
        if 0 <= nu < len(dist):
            return int(dist[nu])
        return 1

    def get_start_cost_to_go(self) -> float:
        """
        Returns the expected total cost-to-go from the initial start state. Queries the nearest roadmap
        node in the starting mode (deterministic or skill)
        """
        mode = self.env.get_start_mode()
        q = np.asarray(self.env.get_start_pos().state())
        if mode in self.V_skill:
            graph = self.roadmap.inactive_roadmaps[mode]
            _, nature, _ = self._mode_nature(mode)
            return float(self.V_skill[mode][self._find_nearest_vertex(graph, q[graph.indices]), nature.initial])
        nodes = self.det_nodes[mode]
        distances = [float(np.linalg.norm(np.asarray(n.state.q.state()) - q)) for n in nodes]
        return float(self.V_det[mode][int(np.argmin(distances))])
