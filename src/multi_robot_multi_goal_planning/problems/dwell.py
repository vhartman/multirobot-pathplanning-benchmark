"""Exact native parallel dwell-time wrapper for multi-robot multi-goal planning.

Each robot ``r`` with dwelling tasks receives a cumulative scalar dwell clock
``tau_r in [0, D_r]`` appended to its configuration slice with unit time scale
(``scale = 1.0``). Under ``JointSpaceLength(metric="max", reduction="max")``,
every edge duration becomes:

    dt = max(max_{r, j} |dq_{r,j}| / v_{max,r,j}, max_r |dtau_r|).

For each task ``k`` of robot ``r`` with dwell duration ``d_k > 0``:
- A follow-up ``dwell_<name>`` task is inserted immediately after ``k`` in the
  task sequence / dependency graph.
- Its goal is a robot-scoped ``ConditionalGoal`` requiring robot ``r`` to reach
  ``[q_r*, C_{r,j-1} + d_k]`` conditioned on its entry state ``[q_r*, C_{r,j-1}]``.
- Throughout every mode where robot ``r`` is executing ``dwell_<name>``,
  ``mode_sampling_bounds(mode)`` pins robot ``r``'s physical joints to ``q_r*``
  and restricts ``tau_r`` to ``[C_{r,j-1}, C_{r,j}]``, while all non-dwelling
  robots remain completely free to move and transition modes in parallel.

By the triangle inequality, any feasible path from ``tau_r = C_{r,j-1}`` to
``tau_r = C_{r,j}`` satisfies ``sum dt >= sum |dtau_r| >= d_k``, and the bound
is tight whenever other robots' concurrent motion covers ``d_k``.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import NDArray

from .core.configuration import Configuration, NpConfiguration
from .core.dependency_graph import DependencyGraph
from .core.goals import ConditionalGoal, GoalSet, SingleGoal
from .costs.joint_space import JointSpaceLength
from .planning_env import (
    BaseModeLogic,
    BaseProblem,
    DependencyGraphMixin,
    Mode,
    SequenceMixin,
    State,
    Task,
)


def cuarms_dwell_map(
    env: BaseProblem,
    *,
    gripper_s: float = 0.2,
    weld_s: float = 0.5,
) -> Dict[str, float]:
    """Return cuArms README dwell durations: 0.2 s at pick/place, 0.5 s at welds."""
    out: Dict[str, float] = {}
    for task in getattr(env, "tasks", ()):
        t_type = getattr(task, "type", None)
        if t_type in ("pick", "place"):
            if gripper_s > 0.0:
                out[task.name] = float(gripper_s)
        elif task.name.startswith("weld_"):
            if weld_s > 0.0:
                out[task.name] = float(weld_s)
    return out


def _extract_robot_ordered_tasks(env: BaseProblem) -> Tuple[List[int], Dict[int, List[int]]]:
    """Return topological task order and per-robot ordered task ID lists (excluding terminal)."""
    tasks = env.tasks
    n_tasks = len(tasks)
    if getattr(env, "sequence", None) is not None:
        topo = [int(k) for k in env.sequence]
    else:
        graph = getattr(env, "graph", None)
        if graph is None or not hasattr(graph, "dependencies"):
            raise ValueError("ParallelDwellEnvironment requires SequenceMixin or DependencyGraphMixin")
        name_to_id = {t.name: k for k, t in enumerate(tasks)}
        deps_raw = graph.dependencies
        nodes = [name_to_id[name] for name in deps_raw if name in name_to_id]
        succs: Dict[int, List[int]] = {k: [] for k in nodes}
        indeg: Dict[int, int] = {k: 0 for k in nodes}
        for name, pnames in deps_raw.items():
            if name not in name_to_id:
                continue
            k = name_to_id[name]
            plist = [name_to_id[pn] for pn in pnames if pn in name_to_id]
            indeg[k] = len(plist)
            for p in plist:
                succs[p].append(k)
        ready = sorted(k for k, d in indeg.items() if d == 0)
        topo = []
        while ready:
            u = ready.pop(0)
            topo.append(u)
            for v in succs.get(u, ()):
                indeg[v] -= 1
                if indeg[v] == 0:
                    ready.append(v)
                    ready.sort()
        if len(topo) != len(nodes):
            raise ValueError("DependencyGraph has a cycle or disconnected tasks")

    per_robot: Dict[int, List[int]] = {i: [] for i in range(len(env.robots))}
    robot_to_idx = {r: i for i, r in enumerate(env.robots)}
    for k in topo:
        if k < 0 or k >= n_tasks:
            continue
        t = tasks[k]
        if len(t.robots) == len(env.robots) and t.name == "terminal":
            continue
        for r in t.robots:
            per_robot[robot_to_idx[r]].append(k)
    return topo, per_robot


def _goal_vectors(goal) -> List[NDArray]:
    if isinstance(goal, SingleGoal):
        return [np.asarray(goal.goal, dtype=np.float64).reshape(-1)]
    if isinstance(goal, (GoalSet, ConditionalGoal)):
        return [np.asarray(g, dtype=np.float64).reshape(-1) for g in goal.goals]
    raise TypeError(f"ParallelDwellEnvironment does not support goal type {type(goal).__name__}")


def _append_clock_to_vec(
    vec: NDArray,
    robots: Sequence[str],
    phys_dims: Dict[str, int],
    clock_vals: Dict[str, float],
) -> NDArray:
    parts = []
    off = 0
    for r in robots:
        d = phys_dims[r]
        parts.append(np.concatenate([vec[off : off + d], [clock_vals[r]]]))
        off += d
    return np.concatenate(parts)


class _ParallelDwellBase(BaseProblem):
    """Shared implementation for sequence and dependency-graph parallel dwell wrappers."""

    def __init__(
        self,
        inner_env: BaseProblem,
        task_dwells: Dict[Union[int, str], float],
    ) -> None:
        self._inner = inner_env
        self.robots = list(inner_env.robots)
        self._robot_to_idx = {r: i for i, r in enumerate(self.robots)}
        self._phys_dims = {r: int(inner_env.robot_dims[r]) for r in self.robots}
        self._phys_dims_list = [self._phys_dims[r] for r in self.robots]

        # Normalize dwell map to inner task index -> positive float duration
        inner_name_to_id = {t.name: k for k, t in enumerate(inner_env.tasks)}
        dwell_by_inner_id: Dict[int, float] = {}
        for k_ref, dur in task_dwells.items():
            d_val = float(dur)
            if d_val <= 0.0:
                continue
            if isinstance(k_ref, str):
                if k_ref in inner_name_to_id:
                    dwell_by_inner_id[inner_name_to_id[k_ref]] = d_val
            else:
                if 0 <= int(k_ref) < len(inner_env.tasks):
                    dwell_by_inner_id[int(k_ref)] = d_val

        # Every robot gets +1 scalar cumulative dwell clock coordinate
        self.robot_dims = {r: self._phys_dims[r] + 1 for r in self.robots}
        self.robot_idx: Dict[str, NDArray] = {}
        self._clock_idx: List[int] = []
        self._phys_slice_outer: List[Tuple[int, int]] = []
        phys_idx_parts: List[NDArray] = []
        off = 0
        for i, r in enumerate(self.robots):
            d_p = self._phys_dims[r]
            d_tot = d_p + 1
            self.robot_idx[r] = np.arange(off, off + d_tot, dtype=int)
            self._phys_slice_outer.append((off, off + d_p))
            self._clock_idx.append(off + d_p)
            phys_idx_parts.append(np.arange(off, off + d_p, dtype=int))
            off += d_tot
        self._total_dim = off
        self._phys_idx = np.concatenate(phys_idx_parts)
        self._inner_slices = inner_env.start_pos._array_slice

        # Determine cumulative dwell clock per inner task
        topo, _ = _extract_robot_ordered_tasks(inner_env)
        cum_clock = {r: 0.0 for r in self.robots}
        inner_task_clock_in: Dict[int, Dict[str, float]] = {}
        inner_task_clock_out: Dict[int, Dict[str, float]] = {}
        for k in topo:
            t = inner_env.tasks[k]
            inner_task_clock_in[k] = {r: cum_clock[r] for r in t.robots}
            d_k = dwell_by_inner_id.get(k, 0.0)
            if d_k > 0.0:
                if len(t.robots) != 1:
                    raise ValueError(
                        f"ParallelDwellEnvironment currently requires single-robot dwell tasks, got {t.name} with {t.robots}"
                    )
                cum_clock[t.robots[0]] += d_k
            inner_task_clock_out[k] = {r: cum_clock[r] for r in t.robots}

        self._robot_total_dwell = [cum_clock[r] for r in self.robots]

        # Build start_pos and joint limits (with clock bounds [0, D_r])
        start_parts = [
            np.concatenate([np.asarray(inner_env.start_pos.robot_state(i), dtype=np.float64), [0.0]])
            for i in range(len(self.robots))
        ]
        self.start_pos = NpConfiguration.from_list(start_parts)

        inner_lims = np.asarray(inner_env.limits, dtype=np.float64)
        limits = np.zeros((2, self._total_dim), dtype=np.float64)
        for i, r in enumerate(self.robots):
            s_in, e_in = self._inner_slices[i]
            s_out, e_out = self._phys_slice_outer[i]
            limits[0, s_out:e_out] = inner_lims[0, s_in:e_in]
            limits[1, s_out:e_out] = inner_lims[1, s_in:e_in]
            c_idx = self._clock_idx[i]
            limits[0, c_idx] = 0.0
            # Keep strictly positive global box width so C-space volume / PHS stay non-degenerate
            # even for robots with zero dwell (mode_sampling_bounds still pins their clock to 0).
            limits[1, c_idx] = max(self._robot_total_dwell[i], 1.0)
        self.limits = limits

        if hasattr(inner_env, "safe_pose"):
            self.safe_pose = {
                r: np.concatenate([np.asarray(inner_env.safe_pose[r], dtype=np.float64), [0.0]])
                for r in self.robots
            }

        # Build velocity-scaled cost with unit scale (1.0) on every dwell clock coordinate
        inner_cost = inner_env.cost
        if isinstance(inner_cost, JointSpaceLength):
            inner_scales = inner_cost.scale_vector(int(self._inner_slices[-1][-1]))
            scales_parts = []
            for i, r in enumerate(self.robots):
                s_in, e_in = self._inner_slices[i]
                if inner_scales is not None:
                    scales_parts.append(inner_scales[s_in:e_in])
                else:
                    scales_parts.append(np.ones(self._phys_dims[r], dtype=np.float64))
                scales_parts.append(np.array([1.0], dtype=np.float64))
            full_scales = tuple(float(x) for x in np.concatenate(scales_parts))
            self.cost = JointSpaceLength(
                metric=inner_cost.metric,
                reduction=inner_cost.reduction,
                sum_weight=inner_cost.sum_weight,
                joint_scales=full_scales,
            )
        else:
            self.cost = copy.deepcopy(inner_cost)

        # Build expanded tasks list and task mappings
        self.tasks: List[Task] = []
        self._outer_to_inner_id: Dict[int, int] = {}
        self._inner_to_outer_id: Dict[int, int] = {}
        self._inner_to_dwell_outer_id: Dict[int, int] = {}
        self._dwell_task_info: Dict[int, Tuple[int, float, float]] = {}  # outer_tid -> (r_idx, c_lo, c_hi)
        self._travel_task_clock: Dict[int, Dict[int, float]] = {}  # outer_tid -> {r_idx: fixed_clock}

        # Track previous clock at entry of each inner task per robot (needed for ConditionalGoal conditions)
        prev_clock_for_robot = {r: 0.0 for r in self.robots}
        entry_clock_by_inner: Dict[int, Dict[str, float]] = {}
        for k in topo:
            t = inner_env.tasks[k]
            entry_clock_by_inner[k] = {r: prev_clock_for_robot[r] for r in t.robots}
            d_k = dwell_by_inner_id.get(k, 0.0)
            if d_k > 0.0:
                prev_clock_for_robot[t.robots[0]] += d_k

        # Create outer tasks for all inner tasks first (preserving inner task ordering), then append dwell tasks
        for k, inner_task in enumerate(inner_env.tasks):
            robots = list(inner_task.robots)
            is_term = (len(robots) == len(self.robots) and inner_task.name == "terminal")
            if is_term:
                c_map = {r: cum_clock[r] for r in robots}
            else:
                c_map = inner_task_clock_in.get(k, {r: 0.0 for r in robots})

            if isinstance(inner_task.goal, SingleGoal):
                g_ext = _append_clock_to_vec(
                    np.asarray(inner_task.goal.goal, dtype=np.float64).reshape(-1),
                    robots,
                    self._phys_dims,
                    c_map,
                )
                ext_goal = SingleGoal(g_ext)
            elif isinstance(inner_task.goal, GoalSet):
                ext_goal = GoalSet(
                    [
                        _append_clock_to_vec(
                            np.asarray(g, dtype=np.float64).reshape(-1),
                            robots,
                            self._phys_dims,
                            c_map,
                        )
                        for g in inner_task.goal.goals
                    ]
                )
            elif isinstance(inner_task.goal, ConditionalGoal):
                r_idx = inner_task.goal.robot_idx
                r_name = self.robots[r_idx]
                c_in = entry_clock_by_inner.get(k, {r_name: 0.0})[r_name]
                c_out = c_map[r_name]
                ext_conds = [
                    np.concatenate([np.asarray(c, dtype=np.float64).reshape(-1), [c_in]])
                    for c in inner_task.goal.conditions
                ]
                ext_goals = [
                    np.concatenate([np.asarray(g, dtype=np.float64).reshape(-1), [c_out]])
                    for g in inner_task.goal.goals
                ]
                ext_goal = ConditionalGoal(ext_conds, ext_goals, robot_idx=r_idx)
            else:
                raise TypeError(f"Unsupported goal type {type(inner_task.goal).__name__}")

            out_id = len(self.tasks)
            self.tasks.append(
                Task(
                    inner_task.name,
                    robots,
                    ext_goal,
                    type=inner_task.type,
                    frames=inner_task.frames,
                    side_effect=inner_task.side_effect,
                    side_effect_data=inner_task.side_effect_data,
                    constraints=list(inner_task.constraints),
                )
            )
            self._outer_to_inner_id[out_id] = k
            self._inner_to_outer_id[k] = out_id
            self._travel_task_clock[out_id] = {
                self._robot_to_idx[r]: c_map[r] for r in robots
            }

        # Append one dwell ConditionalGoal task per dwelling inner task
        for k in topo:
            d_k = dwell_by_inner_id.get(k, 0.0)
            if d_k <= 0.0:
                continue
            inner_task = inner_env.tasks[k]
            r_name = inner_task.robots[0]
            r_idx = self._robot_to_idx[r_name]
            c_lo = inner_task_clock_in[k][r_name]
            c_hi = inner_task_clock_out[k][r_name]
            phys_goals = _goal_vectors(inner_task.goal)
            conds = [np.concatenate([g, [c_lo]]) for g in phys_goals]
            goals = [np.concatenate([g, [c_hi]]) for g in phys_goals]
            dwell_goal = ConditionalGoal(conds, goals, robot_idx=r_idx)
            dwell_id = len(self.tasks)
            self.tasks.append(Task(f"dwell_{inner_task.name}", [r_name], dwell_goal))
            self._inner_to_dwell_outer_id[k] = dwell_id
            self._dwell_task_info[dwell_id] = (r_idx, c_lo, c_hi)

        self.collision_resolution = inner_env.collision_resolution
        self.collision_tolerance = inner_env.collision_tolerance
        self.manipulating_env = inner_env.manipulating_env
        self.spec = copy.deepcopy(inner_env.spec)
        self.constraints = list(getattr(inner_env, "constraints", []))
        self.has_fast_batch_collision = getattr(inner_env, "has_fast_batch_collision", False)
        self.supports_partial_collision_checks = getattr(
            inner_env, "supports_partial_collision_checks", False
        )
        self._inner_mode_cache: Dict[int, Mode] = {}
        self._bounds_cache: Dict[int, Tuple[NDArray, NDArray]] = {}

        # Build sequence or dependency graph with dwell tasks spliced directly after each source task
        self._build_mode_graph(inner_env)

        BaseProblem.__init__(self)
        BaseModeLogic.__init__(self)
        self._inner_mode_cache[self.start_mode.id] = inner_env.start_mode

    def _build_mode_graph(self, inner_env: BaseProblem) -> None:
        raise NotImplementedError

    def _to_inner_flat(self, q_flat: NDArray) -> NDArray:
        return np.ascontiguousarray(q_flat[self._phys_idx], dtype=np.float64)

    def _to_inner_q(self, q: Union[Configuration, Sequence[NDArray]]) -> Configuration:
        if isinstance(q, Configuration):
            return self._inner.start_pos.from_flat(self._to_inner_flat(q.state()))
        parts = [
            np.asarray(q[i], dtype=np.float64)[: self._phys_dims_list[i]]
            for i in range(len(self.robots))
        ]
        return self._inner.start_pos.from_list(parts)

    def _inner_mode_for(self, mode: Mode) -> Mode:
        cached = self._inner_mode_cache.get(mode.id)
        if cached is not None:
            return cached
        if mode.prev_mode is None:
            self._inner_mode_cache[mode.id] = self._inner.start_mode
            return self._inner.start_mode

        prev_outer = mode.prev_mode
        prev_inner = self._inner_mode_for(prev_outer)

        # Find which robot(s) changed task between prev_outer and mode
        changed_prev_tids = [
            prev_outer.task_ids[i]
            for i in range(len(self.robots))
            if prev_outer.task_ids[i] != mode.task_ids[i]
        ]
        # Completing a dwell task does NOT change the physical inner scenegraph/mode!
        if changed_prev_tids and all(tid in self._dwell_task_info for tid in changed_prev_tids):
            self._inner_mode_cache[mode.id] = prev_inner
            return prev_inner

        # Otherwise an inner task completed -> advance prev_inner using entry_configuration
        q_in = self._to_inner_q(mode.entry_configuration)
        candidates = self._inner.get_next_modes(q_in, prev_inner)
        if len(candidates) == 1:
            matched = candidates[0]
        else:
            # Match by expected inner task_ids: if robot i is in dwell_k, inner_env already
            # moved past k; match any candidate whose non-dwelling robot task_ids agree.
            matched = None
            for cand in candidates:
                ok = True
                for i, out_tid in enumerate(mode.task_ids):
                    if out_tid in self._outer_to_inner_id:
                        if cand.task_ids[i] != self._outer_to_inner_id[out_tid]:
                            ok = False
                            break
                if ok:
                    matched = cand
                    break
            if matched is None:
                matched = candidates[0] if candidates else prev_inner
        self._inner_mode_cache[mode.id] = matched
        return matched

    def mode_sampling_bounds(self, mode: Mode) -> Optional[Tuple[NDArray, NDArray]]:
        """Pin dwelling robots' physical joints and non-dwelling robots' clocks."""
        cached = self._bounds_cache.get(mode.id)
        if cached is not None:
            return cached
        lo = self.limits[0].copy()
        hi = self.limits[1].copy()
        for r_idx, out_tid in enumerate(mode.task_ids):
            c_idx = self._clock_idx[r_idx]
            if out_tid in self._dwell_task_info:
                _, c_lo, c_hi = self._dwell_task_info[out_tid]
                # Backtrack to find robot r_idx's exact pinned physical configuration at entry of dwell
                cur = mode
                while cur.prev_mode is not None and cur.prev_mode.task_ids[r_idx] == out_tid:
                    cur = cur.prev_mode
                if cur.entry_configuration is not None:
                    s_out, e_out = self._phys_slice_outer[r_idx]
                    q_pin = np.asarray(cur.entry_configuration[r_idx], dtype=np.float64)[
                        : self._phys_dims_list[r_idx]
                    ]
                    lo[s_out:e_out] = q_pin
                    hi[s_out:e_out] = q_pin
                lo[c_idx] = c_lo
                hi[c_idx] = c_hi
            else:
                # Non-dwelling task: pin robot r_idx's clock to its fixed cumulative value
                c_map = self._travel_task_clock.get(out_tid)
                c_val = c_map.get(r_idx, 0.0) if c_map is not None else 0.0
                lo[c_idx] = c_val
                hi[c_idx] = c_val
        if len(self._bounds_cache) >= 8192:
            self._bounds_cache.clear()
        self._bounds_cache[mode.id] = (lo, hi)
        return lo, hi

    def get_scenegraph_info_for_mode(self, mode: Mode, is_start_mode: bool = False):
        if is_start_mode or mode.prev_mode is None:
            return self._inner.get_scenegraph_info_for_mode(self._inner.start_mode, is_start_mode=True)
        return self._inner.get_scenegraph_info_for_mode(self._inner_mode_for(mode), is_start_mode=False)

    def set_to_mode(self, mode: Mode) -> None:
        self._inner.set_to_mode(self._inner_mode_for(mode))

    def is_collision_free(self, q: Configuration, mode: Mode) -> bool:
        return bool(self._inner.is_collision_free(self._to_inner_q(q), self._inner_mode_for(mode)))

    def is_collision_free_np(self, q: NDArray, mode: Mode, collision_tolerance=None, set_mode: bool = True) -> bool:
        return bool(
            self._inner.is_collision_free_np(
                self._to_inner_flat(q),
                self._inner_mode_for(mode),
                collision_tolerance=collision_tolerance,
                set_mode=set_mode,
            )
        )

    def batch_is_collision_free(self, qs: NDArray, mode: Mode) -> NDArray:
        q_phys = np.ascontiguousarray(qs[:, self._phys_idx], dtype=np.float64)
        return self._inner.batch_is_collision_free(q_phys, self._inner_mode_for(mode))

    def is_collision_free_for_robot(
        self, r, q: NDArray, mode: Mode, collision_tolerance=None, set_mode: bool = True
    ) -> bool:
        return bool(
            self._inner.is_collision_free_for_robot(
                r,
                self._to_inner_flat(q),
                self._inner_mode_for(mode),
                collision_tolerance=collision_tolerance,
                set_mode=set_mode,
            )
        )

    def is_edge_collision_free(
        self,
        q1: Configuration,
        q2: Configuration,
        mode: Mode,
        resolution: Optional[float] = None,
        include_endpoints: bool = False,
        tolerance: Optional[float] = None,
        **kwargs,
    ) -> bool:
        if self._dwell_task_info:
            q1_arr = q1.state()
            q2_arr = q2.state()
            for r_idx, tid in enumerate(mode.task_ids):
                if tid in self._dwell_task_info:
                    s_out, e_out = self._phys_slice_outer[r_idx]
                    if float(np.max(np.abs(q2_arr[s_out:e_out] - q1_arr[s_out:e_out]))) > 1e-6:
                        return False
        q1_in = self._to_inner_q(q1)
        q2_in = self._to_inner_q(q2)
        inner_mode = self._inner_mode_for(mode)
        if np.array_equal(q1_in.state(), q2_in.state()):
            return bool(self._inner.is_collision_free(q1_in, inner_mode))
        return bool(
            self._inner.is_edge_collision_free(
                q1_in,
                q2_in,
                inner_mode,
                resolution=resolution,
                include_endpoints=include_endpoints,
                tolerance=tolerance,
                **kwargs,
            )
        )

    def show(self, blocking: bool = True):
        return self._inner.show(blocking=blocking)

    def show_config(self, q: Configuration, blocking: bool = True):
        return self._inner.show_config(self._to_inner_q(q), blocking=blocking)

    def close(self):
        if hasattr(self._inner, "close"):
            self._inner.close()


class ParallelDwellDependencyEnvironment(DependencyGraphMixin, _ParallelDwellBase):
    def __init__(self, inner_env: BaseProblem, task_dwells: Dict[Union[int, str], float]) -> None:
        _ParallelDwellBase.__init__(self, inner_env, task_dwells)

    def _build_mode_graph(self, inner_env: BaseProblem) -> None:
        inner_deps = inner_env.graph.dependencies
        inner_name_to_id = {t.name: k for k, t in enumerate(inner_env.tasks)}
        new_graph = DependencyGraph()
        # Add every original task, replacing any dependency on a dwelling task k
        # with a dependency on dwell_<k> so dwell must complete before any successor starts.
        for name, preds in inner_deps.items():
            new_graph.add_node(name)
            for pname in preds:
                pid = inner_name_to_id.get(pname)
                if pid is not None and pid in self._inner_to_dwell_outer_id:
                    dwell_tid = self._inner_to_dwell_outer_id[pid]
                    new_graph.add_dependency(name, self.tasks[dwell_tid].name)
                else:
                    new_graph.add_dependency(name, pname)
        # Add each dwell task depending solely on its source task
        for inner_k, dwell_tid in self._inner_to_dwell_outer_id.items():
            src_name = inner_env.tasks[inner_k].name
            new_graph.add_dependency(self.tasks[dwell_tid].name, src_name)
        self.graph = new_graph


class ParallelDwellSequenceEnvironment(SequenceMixin, _ParallelDwellBase):
    def __init__(self, inner_env: BaseProblem, task_dwells: Dict[Union[int, str], float]) -> None:
        _ParallelDwellBase.__init__(self, inner_env, task_dwells)

    def _build_mode_graph(self, inner_env: BaseProblem) -> None:
        new_seq: List[int] = []
        for inner_k in inner_env.sequence:
            new_seq.append(self._inner_to_outer_id[int(inner_k)])
            if int(inner_k) in self._inner_to_dwell_outer_id:
                new_seq.append(self._inner_to_dwell_outer_id[int(inner_k)])
        self.sequence = new_seq


def with_parallel_dwell(
    env: BaseProblem,
    task_dwells: Dict[Union[int, str], float],
) -> BaseProblem:
    """Wrap ``env`` with exact parallel dwell clocks for every task in ``task_dwells``."""
    if not any(float(v) > 0.0 for v in task_dwells.values()):
        return env
    if isinstance(env, SequenceMixin) or getattr(env, "sequence", None) is not None:
        return ParallelDwellSequenceEnvironment(env, task_dwells)
    if isinstance(env, DependencyGraphMixin) or getattr(env, "graph", None) is not None:
        return ParallelDwellDependencyEnvironment(env, task_dwells)
    raise TypeError(f"with_parallel_dwell requires SequenceMixin or DependencyGraphMixin, got {type(env).__name__}")


def verify_parallel_dwell_path(
    path: Sequence[State],
    env: _ParallelDwellBase,
    *,
    vel_limits_per_robot: Optional[NDArray] = None,
    pin_tol: float = 1e-6,
    time_tol: float = 1e-6,
) -> Dict[str, object]:
    """Independently verify collisions, dwell pins, and exact parallel dwell durations.

    Computes wall-clock timestamps from ``dt_i = max(motion_time_i, max_r |dtau_{r,i}|)``
    and verifies that during every dwell task ``dwell_k`` of robot ``r``:
      1. robot ``r``'s physical joints remain stationary within ``pin_tol``; and
      2. elapsed wall-clock time across the dwell span is ``>= d_k - time_tol``.
    """
    if not path:
        return dict(valid=False, reason="empty_path")
    if not env.done(path[-1].q, path[-1].mode):
        return dict(valid=False, reason="not_done")

    # Build physical-velocity scale vector (matching env.cost if velocity-scaled)
    if vel_limits_per_robot is not None:
        v_one = np.asarray(vel_limits_per_robot, dtype=np.float64)
        phys_scales = np.tile(1.0 / v_one, len(env.robots))
    elif isinstance(env.cost, JointSpaceLength):
        full_s = env.cost.scale_vector(env._total_dim)
        phys_scales = full_s[env._phys_idx] if full_s is not None else np.ones(len(env._phys_idx))
    else:
        phys_scales = np.ones(len(env._phys_idx))

    # Collision & transition verification
    for st in path:
        if not env.is_collision_free(st.q, st.mode):
            return dict(valid=False, reason="point_collision")
    for a, b in zip(path, path[1:]):
        if a.mode != b.mode:
            if not (env.is_collision_free(a.q, b.mode) and env.is_transition(a.q, a.mode)):
                return dict(valid=False, reason="invalid_transition")
        if not env.is_edge_collision_free(a.q, b.q, b.mode):
            return dict(valid=False, reason="edge_collision")

    # Reconstruct wall-clock time along path
    times = [0.0]
    task_time = 0.0
    in_term = False
    for a, b in zip(path, path[1:]):
        if env.is_terminal_mode(a.mode):
            in_term = True
        qa = a.q.state()
        qb = b.q.state()
        dt_motion = float(np.max(np.abs(qb[env._phys_idx] - qa[env._phys_idx]) * phys_scales))
        dt_clock = float(np.max(np.abs(qb[env._clock_idx] - qa[env._clock_idx])))
        dt = max(dt_motion, dt_clock)
        times.append(times[-1] + dt)
        if not in_term:
            task_time += dt

    # Verify every dwell span (pin + elapsed wall time >= d_k)
    dwell_spans_checked = 0
    for r_idx in range(len(env.robots)):
        s_out, e_out = env._phys_slice_outer[r_idx]
        i = 0
        while i < len(path):
            tid = path[i].mode.task_ids[r_idx]
            if tid not in env._dwell_task_info:
                i += 1
                continue
            _, c_lo, c_hi = env._dwell_task_info[tid]
            req_dur = c_hi - c_lo
            j = i
            q_ref = path[i].q.state()[s_out:e_out]
            while j + 1 < len(path) and path[j + 1].mode.task_ids[r_idx] == tid:
                j += 1
                if float(np.max(np.abs(path[j].q.state()[s_out:e_out] - q_ref))) > pin_tol:
                    return dict(valid=False, reason=f"dwell_pin_violated:{env.tasks[tid].name}")
            # Include the exit transition point j+1 (which lies at the end of dwell tid)
            t_end_idx = min(j + 1, len(path) - 1) if (j + 1 < len(path) and path[j + 1].mode != path[j].mode) else j
            if float(np.max(np.abs(path[t_end_idx].q.state()[s_out:e_out] - q_ref))) > pin_tol:
                return dict(valid=False, reason=f"dwell_exit_pin_violated:{env.tasks[tid].name}")
            elapsed = times[t_end_idx] - times[i]
            if elapsed < req_dur - time_tol:
                return dict(
                    valid=False,
                    reason=f"dwell_too_short:{env.tasks[tid].name}:{elapsed:.4f}<{req_dur:.4f}",
                )
            dwell_spans_checked += 1
            i = j + 1

    return dict(
        valid=True,
        makespan_task_s=task_time,
        makespan_full_s=times[-1],
        dwell_spans_checked=dwell_spans_checked,
    )
