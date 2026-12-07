"""BiRRTSkills*: Bidirectional multi-modal skill planner with cached pre-rolled
skill bridges, lookahead inactive-robot steering, and space-time shortcutting.

Key ideas:
1. Cached deterministic skill trajectories: deterministic skills from a given
   (mode, task, q_init_active) are rolled out once with explicit scenegraph
   mode sync and cached for O(1) lookup.
2. Lookahead goal inference: for every (mode, robot), infer the robot's next
   geometric or skill-initiation goal in the mode sequence/graph so inactive
   robots proactively move toward their upcoming goals during active skills and
   at mode transitions (critical under max-makespan cost).
3. Direct Space-Time Skill Bridges + Cached Kinodynamic Fallback: when entering
   a skill mode, immediately attempt velocity-bounded straight-line, hold, and
   perturbed space-time bridges for inactive robots across the cached active
   trajectory, validated in a single batched collision check (CoMotion SIMD).
   Falls back to cached kinodynamic space-time RRT if direct bridges collide.
4. Bidirectional RRT-Connect in every non-skill mode using per-robot L1 step
   limits (avoiding tiny 0.1-step tree blowup) with KD-tree / vectorized NN.
5. Anytime refinement: fast batched tree+gain shortcutting, cross-skill
   velocity-bounded inactive-robot shortcutting, mode-boundary transition
   sliding, and informed bidirectional re-planning.
"""
from __future__ import annotations

import dataclasses
import math
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from multi_robot_multi_goal_planning.problems.planning_env import (
    BaseProblem,
    Mode,
    State,
    Task,
)
from multi_robot_multi_goal_planning.problems.core.configuration import (
    Configuration,
    batch_config_dist,
)
from multi_robot_multi_goal_planning.problems.skills import (
    BaseDeterministicTimedSkill,
    BaseStochasticTimedSkill,
    DeterministicBaseSkill,
    DualRobotGrasping,
    ModelBasedInsertion,
)
from multi_robot_multi_goal_planning.problems.util import (
    path_cost,
    skill_edge_seconds,
)
from multi_robot_multi_goal_planning.planners.baseplanner import BasePlanner
from multi_robot_multi_goal_planning.planners.termination_conditions import (
    PlannerTerminationCondition,
)


@dataclasses.dataclass
class BiRRTSkillsConfig:
    # Per-robot L1 step limit in non-skill modes (matches faster-mrmg BiRRT*)
    l1_step_size: float = 3.0
    # Max connect steps per BiRRT-Connect extension
    connect_max_steps: int = 16
    # Inactive robot velocity bound during skills (rad/s or m/s)
    inactive_max_vel: float = 2.0
    # Number of transition seeds to try per non-skill mode
    init_transition_seeds: int = 8
    # Max skill rollout steps for untimed deterministic skills
    max_skill_steps: int = 400
    # Kinodynamic fallback steps per RRT edge in tight skill modes
    kino_steps: int = 5
    # Max kinodynamic attempts per skill bridge fallback
    kino_max_iters: int = 200
    # Max simultaneous active skills to co-enter (1 matches ReactiveMDP single-step mode transitions)
    max_concurrent_skills: int = 1
    # Probabilities for inactive robot transition seeding
    p_lookahead_transition: float = 0.45
    p_anchor_transition: float = 0.35
    # Refinement parameters
    shortcut_iters_initial: int = 250
    shortcut_iters_round: int = 120
    boundary_slide_passes: int = 3
    # Re-planning / informed search bias
    p_informed: float = 0.70
    verbose: bool = False


class _TreeNode:
    __slots__ = ("q", "q_flat", "mode", "parent", "cost", "cost_to_parent", "is_skill", "skill_edge", "skill_steps")

    def __init__(
        self,
        q: Configuration,
        mode: Mode,
        parent: Optional["_TreeNode"] = None,
        cost: float = 0.0,
        cost_to_parent: float = 0.0,
        is_skill: bool = False,
        skill_edge: Optional[np.ndarray] = None,
        skill_steps: Optional[Dict[str, int]] = None,
    ):
        self.q = q
        self.q_flat = np.asarray(q.state(), dtype=np.float64)
        self.mode = mode
        self.parent = parent
        self.cost = cost
        self.cost_to_parent = cost_to_parent
        self.is_skill = is_skill
        self.skill_edge = skill_edge
        self.skill_steps = skill_steps or {}


class _FlatTree:
    """Fast vectorized tree with contiguous numpy coordinate storage."""

    def __init__(self, dim: int):
        self.dim = dim
        self.nodes: List[_TreeNode] = []
        self._cap = 256
        self._coords = np.empty((self._cap, dim), dtype=np.float64)

    @property
    def size(self) -> int:
        return len(self.nodes)

    @property
    def coords(self) -> np.ndarray:
        return self._coords[: len(self.nodes)]

    def add(self, node: _TreeNode) -> int:
        idx = len(self.nodes)
        if idx >= self._cap:
            new_cap = self._cap * 2
            new_arr = np.empty((new_cap, self.dim), dtype=np.float64)
            new_arr[:idx] = self._coords[:idx]
            self._coords = new_arr
            self._cap = new_cap
        self._coords[idx] = node.q_flat
        self.nodes.append(node)
        return idx

    def nearest(self, q_flat: np.ndarray) -> _TreeNode:
        diff = self._coords[: len(self.nodes)] - q_flat
        d2 = np.einsum("ij,ij->i", diff, diff)
        return self.nodes[int(np.argmin(d2))]


class BiRRTSkills(BasePlanner):
    """Bidirectional multi-modal RRT-Connect/Star with pre-rolled skill bridges."""

    def __init__(self, env: BaseProblem, config: Optional[BiRRTSkillsConfig] = None):
        self.env = env
        self.config = config or BiRRTSkillsConfig()
        self.q_template = env.get_start_pos()
        self.dim = len(self.q_template.state())
        self.robot_slices: List[Tuple[int, int]] = []
        off = 0
        for r in env.robots:
            d = env.robot_dims[r]
            self.robot_slices.append((off, off + d))
            off += d
        self.lo = np.asarray(env.limits[0], dtype=np.float64)
        self.hi = np.asarray(env.limits[1], dtype=np.float64)

        # Caches
        self._skill_traj_cache: Dict[Tuple, Tuple[np.ndarray, float]] = {}
        self._lookahead_cache: Dict[Tuple[int, int], Optional[np.ndarray]] = {}
        self._active_skill_cache: Dict[Tuple[int, ...], List[Task]] = {}

        # Mode graph state
        self.modes: List[Mode] = []
        self.mode_set = set()
        self.fwd_trees: Dict[Mode, _FlatTree] = {}
        self.bwd_trees: Dict[Mode, _FlatTree] = {}
        # Links from a bwd root node in mode `m` to the mode's entry node in `m_next`
        self.bwd_targets: Dict[Mode, List[Tuple[_TreeNode, Mode]]] = {}
        # Solved mode bridges: (src_mode, entry_node) -> list of (dst_mode, exit_state_seq)
        self.best_path: Optional[List[State]] = None
        self.best_cost: float = float("inf")
        self.times: List[float] = []
        self.costs: List[float] = []
        self._best_mode_exits: Dict[Tuple[int, ...], np.ndarray] = {}

    # ------------------------------------------------------------------
    # Helpers: skills, lookahead goals, L1 steering
    # ------------------------------------------------------------------

    def _active_skill_tasks(self, mode: Mode) -> List[Task]:
        if self.env.is_terminal_mode(mode):
            return []
        key = tuple(mode.task_ids)
        if key not in self._active_skill_cache:
            seen = set()
            out = []
            for tid in mode.task_ids:
                if tid in seen:
                    continue
                seen.add(tid)
                t = self.env.tasks[tid]
                if getattr(t, "skill", None) is not None:
                    out.append(t)
            self._active_skill_cache[key] = out
        return self._active_skill_cache[key]

    def _task_indices(self, tasks: List[Task]) -> np.ndarray:
        robots = set()
        for t in tasks:
            robots.update(t.robots)
        idx = []
        for r_i, r in enumerate(self.env.robots):
            if r in robots:
                lo, hi = self.robot_slices[r_i]
                idx.extend(range(lo, hi))
        return np.asarray(idx, dtype=np.int64)

    def _lookahead_goal_for_robot(self, mode: Mode, r_idx: int) -> Optional[np.ndarray]:
        """Find robot r_idx's nearest upcoming geometric or skill-initiation goal."""
        tid = int(mode.task_ids[r_idx])
        key = (tid, r_idx)
        if key in self._lookahead_cache:
            return self._lookahead_cache[key]

        r_name = self.env.robots[r_idx]
        # Walk forward along tasks starting from tid (or sequence if available)
        candidates: List[int] = [tid]
        if hasattr(self.env, "sequence") and self.env.sequence:
            seq = list(self.env.sequence)
            if tid in seq:
                pos = seq.index(tid)
                candidates = seq[pos:]
        else:
            candidates = list(range(tid, len(self.env.tasks)))

        goal_vec = None
        for cand_tid in candidates:
            t = self.env.tasks[cand_tid]
            if r_name not in t.robots:
                continue
            g = t.goal if t.goal is not None else getattr(t, "initiation_goal", None)
            if g is None:
                continue
            try:
                sample = g.sample(mode)
            except Exception:
                continue
            if sample is None:
                continue
            # Extract slice for r_name
            off = 0
            for tr in t.robots:
                d = self.env.robot_dims[tr]
                if tr == r_name:
                    goal_vec = np.asarray(sample[off : off + d], dtype=np.float64).copy()
                    break
                off += d
            if goal_vec is not None:
                break

        self._lookahead_cache[key] = goal_vec
        return goal_vec

    def _rollout_deterministic_skill_cached(
        self, mode: Mode, task: Task, q_full_init: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """Roll out active robot(s) for `task`. Deterministic skills are cached for O(1) lookup;
        stochastic skills draw a fresh rollout via `skill.rollout(...)`."""
        indices = self._task_indices([task])
        q_sub_init = q_full_init[indices].copy()
        skill = task.skill
        is_stoch = (not getattr(skill, "is_deterministic", True)) or isinstance(
            skill, BaseStochasticTimedSkill
        )
        if is_stoch:
            self.env.set_to_mode(mode)
            all_joints = self.env.get_joint_names()
            q_orig = self.env.C.getJointState().copy()
            try:
                self.env.C.setJointState(q_full_init)
                res = skill.rollout(q_sub_init, task, all_joints, self.env, t0=0.0)
                arr = np.asarray(res.trajectory, dtype=np.float64)
            finally:
                self.env.C.selectJoints(all_joints)
                self.env.C.setJointState(q_orig)
            return arr, float(getattr(skill, "dt", 0.05))

        # ModelBasedInsertion checks collisions against the full scene (including
        # inactive robots), so only cache pure kinematics/static skills by active q.
        cacheable = not isinstance(skill, ModelBasedInsertion)
        cache_key = (
            tuple(mode.task_ids),
            task.name,
            tuple(np.round(q_sub_init, 5).tolist()),
        )
        if cacheable and cache_key in self._skill_traj_cache:
            return self._skill_traj_cache[cache_key]

        # Sync RAI config to exact mode before stepping!
        self.env.set_to_mode(mode)
        all_joints = self.env.get_joint_names()
        q_orig = self.env.C.getJointState().copy()
        traj = [q_sub_init.copy()]
        dt = float(getattr(skill, "dt", 0.1))

        try:
            self.env.C.setJointState(q_full_init)
            self.env.C.selectJoints(skill.joints)
            q_curr = q_sub_init.copy()

            if isinstance(skill, BaseDeterministicTimedSkill):
                n_steps = max(1, int(round(skill.duration / dt)))
                for i in range(n_steps):
                    t_norm = (i + 1) / n_steps
                    q_curr = np.asarray(skill.step(t_norm, q_curr, self.env), dtype=np.float64)
                    traj.append(q_curr.copy())
                    if skill.done(t_norm, q_curr, self.env):
                        break
            else:
                for _ in range(self.config.max_skill_steps):
                    if skill.done(q_curr, self.env):
                        break
                    q_curr = np.asarray(skill.step(q_curr, self.env), dtype=np.float64)
                    traj.append(q_curr.copy())
                    if skill.done(q_curr, self.env):
                        break
        finally:
            self.env.C.selectJoints(all_joints)
            self.env.C.setJointState(q_orig)

        arr = np.asarray(traj, dtype=np.float64)
        if cacheable:
            self._skill_traj_cache[cache_key] = (arr, dt)
        return arr, dt

    def _steer_l1(self, q_from: np.ndarray, q_to: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Per-robot L1-bounded step from q_from toward q_to."""
        diff = q_to - q_from
        max_l1 = 0.0
        for lo, hi in self.robot_slices:
            l1 = float(np.sum(np.abs(diff[lo:hi])))
            if l1 > max_l1:
                max_l1 = l1
        if max_l1 <= self.config.l1_step_size or max_l1 < 1e-12:
            return q_to.copy(), True
        scale = self.config.l1_step_size / max_l1
        return q_from + scale * diff, False

    def _edge_cost(self, q1_flat: np.ndarray, q2_flat: np.ndarray) -> float:
        q1 = self.q_template.from_flat(q1_flat)
        q2 = self.q_template.from_flat(q2_flat)
        return float(self.env.config_cost(q1, q2))

    def _effective_tol(self) -> float:
        return float(self.env.collision_tolerance)

    def _check_segment_batch(self, waypoints: np.ndarray, mode: Mode) -> bool:
        """Validate all states and consecutive edges in waypoints using batch SIMD."""
        if len(waypoints) < 2:
            return True
        tol = self._effective_tol()
        if not np.all(self.env.batch_is_collision_free(waypoints, mode, tol)):
            return False
        edges = [
            (
                self.q_template.from_flat(waypoints[i]),
                self.q_template.from_flat(waypoints[i + 1]),
                mode,
            )
            for i in range(len(waypoints) - 1)
        ]
        return bool(
            np.all(
                self.env.batch_is_edge_collision_free(
                    edges, include_endpoints=False, tolerance=tol
                )
            )
        )

    # ------------------------------------------------------------------
    # Direct Space-Time Skill Bridge + Cached Kinodynamic Fallback
    # ------------------------------------------------------------------

    def _build_inactive_bridge_waypoints(
        self,
        q_start: np.ndarray,
        active_trajs: List[Tuple[np.ndarray, np.ndarray]],
        dt: float,
        q_inact_target: np.ndarray,
        midpoint_offset: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Construct (T+1, D) space-time waypoints with velocity-bounded inactive motion."""
        n_steps = min(len(t) - 1 for _, t in active_trajs)
        waypoints = np.empty((n_steps + 1, self.dim), dtype=np.float64)
        waypoints[0] = q_start

        active_mask = np.zeros(self.dim, dtype=bool)
        for idx, _ in active_trajs:
            active_mask[idx] = True

        max_step_per_dt = self.config.inactive_max_vel * dt

        if midpoint_offset is None:
            # Direct velocity-bounded linear motion toward q_inact_target
            q_curr = q_start.copy()
            for step in range(1, n_steps + 1):
                q_next = q_curr.copy()
                delta = q_inact_target - q_curr
                delta[active_mask] = 0.0
                # Per-robot L2 speed cap
                max_norm = 0.0
                for lo, hi in self.robot_slices:
                    nrm = float(np.linalg.norm(delta[lo:hi]))
                    if nrm > max_norm:
                        max_norm = nrm
                if max_norm > 1e-12:
                    s = min(1.0, max_step_per_dt / max_norm)
                    q_next = q_curr + s * delta
                for idx, traj in active_trajs:
                    q_next[idx] = traj[step]
                waypoints[step] = q_next
                q_curr = q_next
        else:
            # Two-leg detour via midpoint (for escaping obstacle/active robot conflict)
            mid_step = max(1, n_steps // 2)
            q_mid = np.clip(
                0.5 * (q_start + q_inact_target) + midpoint_offset, self.lo, self.hi
            )
            q_curr = q_start.copy()
            for step in range(1, n_steps + 1):
                tgt = q_mid if step <= mid_step else q_inact_target
                delta = tgt - q_curr
                delta[active_mask] = 0.0
                max_norm = 0.0
                for lo, hi in self.robot_slices:
                    nrm = float(np.linalg.norm(delta[lo:hi]))
                    if nrm > max_norm:
                        max_norm = nrm
                q_next = q_curr.copy()
                if max_norm > 1e-12:
                    s = min(1.0, max_step_per_dt / max_norm)
                    q_next = q_curr + s * delta
                for idx, traj in active_trajs:
                    q_next[idx] = traj[step]
                waypoints[step] = q_next
                q_curr = q_next

        return waypoints

    def _cross_skill_mode(
        self,
        mode: Mode,
        entry_q: np.ndarray,
        rng_attempts: int = 8,
        continuing_trajs: Optional[Dict[str, Tuple[np.ndarray, float]]] = None,
    ) -> Tuple[Optional[np.ndarray], List[int], Dict[str, Tuple[np.ndarray, float]]]:
        """Cross a (possibly concurrent, deterministic or stochastic) skill mode.
        Returns (waypoints, finished_task_ids, remaining_continuing_trajs)."""
        skill_tasks = self._active_skill_tasks(mode)
        if not skill_tasks:
            return None, [], {}

        active_trajs: List[Tuple[np.ndarray, np.ndarray]] = []
        task_trajs: List[Tuple[Task, np.ndarray, float]] = []
        dt = float(skill_tasks[0].skill.dt)
        for task in skill_tasks:
            if continuing_trajs and task.name in continuing_trajs:
                arr, t_dt = continuing_trajs[task.name]
            else:
                arr, t_dt = self._rollout_deterministic_skill_cached(mode, task, entry_q)
            idx = self._task_indices([task])
            active_trajs.append((idx, arr))
            task_trajs.append((task, arr, t_dt))
            dt = max(dt, t_dt)

        n_steps = min(len(t) - 1 for _, t in active_trajs)
        finished_tids = []
        next_cont: Dict[str, Tuple[np.ndarray, float]] = {}
        for task, arr, t_dt in task_trajs:
            if len(arr) - 1 <= n_steps:
                finished_tids.append(self.env.tasks.index(task))
            else:
                next_cont[task.name] = (arr[n_steps:], t_dt)

        active_mask = np.zeros(self.dim, dtype=bool)
        for idx, _ in active_trajs:
            active_mask[idx] = True

        # Available displacement budget for inactive robots during this skill:
        # - Under time-based cost (`cost_model == "time"`), inactive motion during
        #   a timed skill of duration `n_steps * dt` is free up to `v_max * T`!
        # - Under geometric distance cost, budget equals active-robot path length.
        d_active_skill = 0.0
        for idx, traj in active_trajs:
            if len(traj) > 1:
                d_active_skill = max(
                    d_active_skill,
                    float(np.sum(np.linalg.norm(np.diff(traj[: n_steps + 1], axis=0), axis=1))),
                )
        skill_dur = float(n_steps) * float(dt)
        if getattr(self.env, "cost_model", "distance") == "time":
            inact_budget = max(d_active_skill, skill_dur * float(self.config.inactive_max_vel))
        else:
            inact_budget = d_active_skill

        # Build lookahead target advancing inactive robots up to `inact_budget`
        q_lookahead = entry_q.copy()
        q_balanced = entry_q.copy()
        for r_i in range(len(self.env.robots)):
            lo, hi = self.robot_slices[r_i]
            if np.any(active_mask[lo:hi]):
                continue
            g = self._lookahead_goal_for_robot(mode, r_i)
            if g is not None:
                q_lookahead[lo:hi] = g
                d_inact = float(np.linalg.norm(g - entry_q[lo:hi]))
                if d_inact > 1e-9 and inact_budget > 1e-9:
                    alpha_bal = min(1.0, inact_budget / d_inact)
                    q_balanced[lo:hi] = entry_q[lo:hi] + alpha_bal * (g - entry_q[lo:hi])
                else:
                    q_balanced[lo:hi] = g

        # Clean two-tier skill crossing:
        # 1) Direct velocity-bounded connect (lookahead progress, or hold-in-place)
        # 2) On collision, fall back immediately to time-indexed space-time RRT
        wp_chosen = None
        for tgt in (q_balanced, entry_q.copy()):
            wp = self._build_inactive_bridge_waypoints(
                entry_q, active_trajs, dt, tgt, midpoint_offset=None
            )
            if self._check_segment_batch(wp, mode):
                wp_chosen = wp
                break

        if wp_chosen is None:
            # Fallback: time-indexed space-time RRT in Q_inactive x [0, T]
            wp_chosen = self._kino_skill_fallback(mode, entry_q, active_trajs, dt, active_mask, q_balanced)
            if wp_chosen is None:
                return None, finished_tids, next_cont

        # Mid-skill early transition detection: when enabled (for concurrent-skill
        # discovery seeds), if an inactive robot reaches its own task goal mid-way
        # along `wp_chosen`, truncate cleanly at that step and carry the running skill(s)
        # forward in `continuing_trajs` so Phase A discovers genuine concurrent-skill modes!
        if (
            getattr(self, "_allow_mid_skill_truncation", False)
            and len(skill_tasks) < 2
            and len(wp_chosen) > 2
            and random.random() < 0.75
        ):
            for step_i in range(1, len(wp_chosen) - 1):
                q_step_cfg = self.q_template.from_flat(wp_chosen[step_i])
                try:
                    if not self.env.is_transition(q_step_cfg, mode):
                        continue
                    early_nxts = self.env.get_next_modes(q_step_cfg, mode)
                except Exception:
                    continue
                if not early_nxts:
                    continue
                early_cont = {
                    task.name: (arr[step_i:], t_dt)
                    for task, arr, t_dt in task_trajs
                    if len(arr) - 1 > step_i
                }
                return wp_chosen[: step_i + 1], [], early_cont

        return wp_chosen, finished_tids, next_cont

    def _kino_skill_fallback(
        self,
        mode: Mode,
        entry_q: np.ndarray,
        active_trajs: List[Tuple[np.ndarray, np.ndarray]],
        dt: float,
        active_mask: np.ndarray,
        q_lookahead: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Lightweight cached space-time RRT for tight skill modes."""
        n_total = min(len(t) - 1 for _, t in active_trajs)
        max_step = self.config.inactive_max_vel * dt
        k_steps = self.config.kino_steps

        # Nodes stored as (step_idx, q_flat, parent_idx, sub_waypoints)
        nodes = [(0, entry_q.copy(), -1, None)]
        for it in range(self.config.kino_max_iters):
            # Bias toward deeper steps + random exploration
            if random.random() < 0.65:
                parent_i = max(range(len(nodes)), key=lambda i: nodes[i][0] + random.random() * 4.0)
            else:
                parent_i = random.randrange(len(nodes))
            step0, q0, _, _ = nodes[parent_i]
            if step0 >= n_total:
                continue

            if random.random() < 0.35:
                tgt = q_lookahead
            else:
                tgt = self.lo + np.random.rand(self.dim) * (self.hi - self.lo)

            steps = min(k_steps, n_total - step0)
            sub = np.empty((steps + 1, self.dim), dtype=np.float64)
            sub[0] = q0
            q_curr = q0.copy()
            for s in range(1, steps + 1):
                delta = tgt - q_curr
                delta[active_mask] = 0.0
                max_n = 0.0
                for lo, hi in self.robot_slices:
                    nrm = float(np.linalg.norm(delta[lo:hi]))
                    if nrm > max_n:
                        max_n = nrm
                q_next = q_curr.copy()
                if max_n > 1e-12:
                    q_next = q_curr + min(1.0, max_step / max_n) * delta
                for idx, traj in active_trajs:
                    q_next[idx] = traj[step0 + s]
                sub[s] = q_next
                q_curr = q_next

            # Validate full chunk; on collision, truncate to longest valid prefix
            valid_states = self.env.batch_is_collision_free(sub[1:], mode)
            valid_len = 0
            for s in range(steps):
                if not valid_states[s]:
                    break
                if not self.env.is_edge_collision_free(
                    self.q_template.from_flat(sub[s]),
                    self.q_template.from_flat(sub[s + 1]),
                    mode,
                ):
                    break
                valid_len = s + 1

            if valid_len == 0:
                continue
            new_step = step0 + valid_len
            chunk = sub[: valid_len + 1]
            nodes.append((new_step, chunk[-1].copy(), parent_i, chunk))
            if new_step >= n_total:
                # Reconstruct full trajectory
                chunks = []
                cur = len(nodes) - 1
                while cur > 0:
                    chunks.append(nodes[cur][3][1:])
                    cur = nodes[cur][2]
                chunks.reverse()
                return np.vstack([entry_q[None, :]] + chunks)
        return None

    # ------------------------------------------------------------------
    # Bidirectional Connect in Non-Skill Mode
    # ------------------------------------------------------------------

        # Collect best-known transition configurations per mode for informed local perturbation
        self._best_mode_exits: Dict[Tuple[int, ...], np.ndarray] = {}

    def _update_best_mode_exits(self, path: List[State]):
        exits: Dict[Tuple[int, ...], np.ndarray] = {}
        for i in range(len(path) - 1):
            if path[i].mode != path[i + 1].mode:
                exits[tuple(path[i].mode.task_ids)] = path[i].q.state().copy()
        self._best_mode_exits = exits

    def _sample_mode_goal_config(
        self, mode: Mode, entry_q: np.ndarray, strategy: str = "lookahead"
    ) -> Optional[np.ndarray]:
        """Sample a collision-free transition configuration exiting non-skill `mode`."""
        tol = self._effective_tol()
        next_combos = self.env.get_valid_next_task_combinations(mode)
        if not next_combos:
            if self.env.is_terminal_mode(mode):
                t = self.env.tasks[mode.task_ids[0]]
                g = t.goal.sample(mode)
                if g is not None:
                    q_arr = np.asarray(g, dtype=np.float64)
                    if self.env.is_collision_free_np(q_arr, mode, tol):
                        return q_arr
            return None

        # Concurrent-skill co-entry: when multiple robots have ready transitions into
        # skill tasks (e.g. DependencyGraph pre_pick tasks), simultaneously drive up to
        # `max_concurrent_skills` robots to their skill-initiation goals in one leg!
        if strategy == "concurrent_skill" and self.config.max_concurrent_skills >= 2 and len(next_combos) >= 2:
            skill_entry_tasks: List[Task] = []
            seen_robots = set()
            shuffled = list(next_combos)
            random.shuffle(shuffled)
            for combo in shuffled:
                cand_t = self.env.get_active_task(mode, combo)
                # Check if finishing cand_t enters a skill task for those robots
                enters_skill = False
                for r_i, (old_tid, new_tid) in enumerate(zip(mode.task_ids, combo)):
                    if old_tid != new_tid and getattr(self.env.tasks[new_tid], "skill", None) is not None:
                        enters_skill = True
                        break
                if not enters_skill:
                    continue
                if any(r in seen_robots for r in cand_t.robots):
                    continue
                if cand_t.goal is None and getattr(cand_t, "initiation_goal", None) is None:
                    continue
                skill_entry_tasks.append(cand_t)
                seen_robots.update(cand_t.robots)
                if len(skill_entry_tasks) >= self.config.max_concurrent_skills:
                    break
            if len(skill_entry_tasks) >= 2:
                for attempt in range(24):
                    q = entry_q.copy()
                    ok_all = True
                    d_act = 0.0
                    for ct in skill_entry_tasks:
                        g_obj = ct.goal if ct.goal is not None else getattr(ct, "initiation_goal", None)
                        g_s = g_obj.sample(mode) if g_obj is not None else None
                        if g_s is None:
                            ok_all = False
                            break
                        off = 0
                        for tr in ct.robots:
                            r_i = self.env.robots.index(tr)
                            lo, hi = self.robot_slices[r_i]
                            d = hi - lo
                            q[lo:hi] = g_s[off : off + d]
                            d_act = max(d_act, float(np.linalg.norm(q[lo:hi] - entry_q[lo:hi])))
                            off += d
                    if not ok_all:
                        continue
                    for r_i, r_name in enumerate(self.env.robots):
                        if r_name in seen_robots:
                            continue
                        lo, hi = self.robot_slices[r_i]
                        if attempt < 8:
                            lg = self._lookahead_goal_for_robot(mode, r_i)
                            if lg is not None:
                                d_in = float(np.linalg.norm(lg - entry_q[lo:hi]))
                                alpha = min(1.0, d_act / d_in) if (d_in > 1e-9 and d_act > 1e-9) else 0.0
                                q[lo:hi] = (1.0 - alpha) * entry_q[lo:hi] + alpha * lg
                        elif attempt >= 14:
                            q[lo:hi] = self.lo[lo:hi] + np.random.rand(hi - lo) * (self.hi[lo:hi] - self.lo[lo:hi])
                    if self.env.is_collision_free_np(q, mode, tol):
                        return q

        next_ids = random.choice(next_combos)
        active_task = self.env.get_active_task(mode, next_ids)
        goal_obj = active_task.goal if active_task.goal is not None else getattr(active_task, "initiation_goal", None)
        if goal_obj is None:
            return None

        constrained = set(active_task.robots)
        best_exit = self._best_mode_exits.get(tuple(mode.task_ids))
        for attempt in range(40):
            g_sample = goal_obj.sample(mode)
            if g_sample is None:
                continue
            q = np.empty(self.dim, dtype=np.float64)
            off = 0
            for tr in active_task.robots:
                r_i = self.env.robots.index(tr)
                lo, hi = self.robot_slices[r_i]
                d = hi - lo
                q[lo:hi] = g_sample[off : off + d]
                off += d

            # Active robot displacement on this mode (for makespan-balanced lookahead)
            d_act = 0.0
            for tr in active_task.robots:
                r_i_act = self.env.robots.index(tr)
                alo, ahi = self.robot_slices[r_i_act]
                d_act = max(d_act, float(np.linalg.norm(q[alo:ahi] - entry_q[alo:ahi])))

            mode_strat = strategy if attempt < 6 else ("anchor" if attempt < 14 else "uniform")
            for r_i, r_name in enumerate(self.env.robots):
                if r_name in constrained:
                    continue
                lo, hi = self.robot_slices[r_i]
                if mode_strat == "informed" and best_exit is not None:
                    sigma = 0.20 if attempt < 3 else 0.55
                    q[lo:hi] = np.clip(
                        best_exit[lo:hi] + np.random.normal(0.0, sigma, size=hi - lo),
                        self.lo[lo:hi],
                        self.hi[lo:hi],
                    )
                elif mode_strat == "lookahead":
                    lg = self._lookahead_goal_for_robot(mode, r_i)
                    if lg is not None:
                        d_in = float(np.linalg.norm(lg - entry_q[lo:hi]))
                        # Analytical makespan-optimal progress: move up to d_act for FREE
                        # under max-reduction cost, without making r_i the bottleneck!
                        if attempt == 0 and d_in > 1e-9 and d_act > 1e-9:
                            alpha = min(1.0, d_act / d_in)
                        elif attempt == 1 and d_in > 1e-9 and d_act > 1e-9:
                            alpha = min(1.0, 0.75 * d_act / d_in)
                        else:
                            alpha = random.uniform(0.15, 1.0)
                        q[lo:hi] = (1.0 - alpha) * entry_q[lo:hi] + alpha * lg
                    else:
                        q[lo:hi] = entry_q[lo:hi]
                elif mode_strat == "anchor":
                    if attempt == 0 or random.random() < 0.5:
                        q[lo:hi] = entry_q[lo:hi]
                    else:
                        q[lo:hi] = np.clip(
                            entry_q[lo:hi] + np.random.normal(0.0, 0.5, size=hi - lo),
                            self.lo[lo:hi],
                            self.hi[lo:hi],
                        )
                else:
                    q[lo:hi] = self.lo[lo:hi] + np.random.rand(hi - lo) * (self.hi[lo:hi] - self.lo[lo:hi])

            if self.env.is_collision_free_np(q, mode, tol):
                return q
        return None

    def _connect_trees_in_mode(
        self,
        mode: Mode,
        q_start: np.ndarray,
        goal_seeds: List[np.ndarray],
        deadline: float,
        max_iters: int = 800,
    ) -> Optional[np.ndarray]:
        """Bidirectional RRT-Connect inside a single non-skill mode."""
        if not goal_seeds:
            return None

        # Fast direct-line attempt first (often succeeds immediately in open space!)
        tol = self._effective_tol()
        q_start_cfg = self.q_template.from_flat(q_start)
        edges_direct = [(q_start_cfg, self.q_template.from_flat(g), mode) for g in goal_seeds]
        direct_ok = self.env.batch_is_edge_collision_free(edges_direct, include_endpoints=False, tolerance=tol)
        best_direct = None
        best_direct_c = float("inf")
        for g, ok in zip(goal_seeds, direct_ok):
            if ok:
                c = self._edge_cost(q_start, g)
                if c < best_direct_c:
                    best_direct_c = c
                    best_direct = np.vstack([q_start, g])
        if best_direct is not None:
            return best_direct

        t_a = _FlatTree(self.dim)
        t_b = _FlatTree(self.dim)
        t_a.add(_TreeNode(self.q_template.from_flat(q_start), mode))
        for g in goal_seeds:
            t_b.add(_TreeNode(self.q_template.from_flat(g), mode))

        swapped = False
        for it in range(max_iters):
            if (it & 15) == 0 and time.perf_counter() >= deadline:
                return None

            # Sample random target (occasionally bias toward opposite tree root)
            if random.random() < 0.08:
                q_rand = t_b.nodes[random.randrange(t_b.size)].q_flat
            else:
                q_rand = self.lo + np.random.rand(self.dim) * (self.hi - self.lo)

            # Extend t_a one L1-bounded step
            n_near = t_a.nearest(q_rand)
            q_new, _ = self._steer_l1(n_near.q_flat, q_rand)
            if not self.env.is_collision_free_np(q_new, mode, tol):
                t_a, t_b = t_b, t_a
                swapped = not swapped
                continue
            if not self.env.is_edge_collision_free(
                n_near.q, self.q_template.from_flat(q_new), mode, tolerance=tol
            ):
                t_a, t_b = t_b, t_a
                swapped = not swapped
                continue
            n_new = _TreeNode(
                self.q_template.from_flat(q_new), mode, parent=n_near
            )
            t_a.add(n_new)

            # Greedy connect t_b toward n_new
            n_b = t_b.nearest(q_new)
            curr_b = n_b
            connected = False
            for _ in range(self.config.connect_max_steps):
                q_step, reached = self._steer_l1(curr_b.q_flat, q_new)
                if not reached and not self.env.is_collision_free_np(q_step, mode, tol):
                    break
                if not self.env.is_edge_collision_free(
                    curr_b.q, self.q_template.from_flat(q_step), mode, tolerance=tol
                ):
                    break
                if reached:
                    connected = True
                    break
                nxt = _TreeNode(
                    self.q_template.from_flat(q_step), mode, parent=curr_b
                )
                t_b.add(nxt)
                curr_b = nxt

            if connected:
                # Reconstruct path from start to goal
                chain_a = []
                c = n_new
                while c is not None:
                    chain_a.append(c.q_flat)
                    c = c.parent
                chain_a.reverse()

                chain_b = []
                c = curr_b
                while c is not None:
                    chain_b.append(c.q_flat)
                    c = c.parent

                if not swapped:
                    pts = chain_a + chain_b
                else:
                    chain_b.reverse()
                    chain_a.reverse()
                    pts = chain_b + chain_a
                return np.asarray(pts, dtype=np.float64)

            t_a, t_b = t_b, t_a
            swapped = not swapped

        return None

    # ------------------------------------------------------------------
    # End-to-End Multi-Modal Forward Rollout (BiRRT per non-skill mode +
    # Direct Space-Time Bridge per skill mode)
    # ------------------------------------------------------------------

    def _solve_one_full_path(
        self,
        deadline: float,
        strategy_bias: str = "lookahead",
        start_mode: Optional[Mode] = None,
        start_q: Optional[np.ndarray] = None,
    ) -> Optional[List[State]]:
        """Solve start_mode -> terminal across all modes using BiRRT-Connect + Skill Bridges."""
        mode = self.env.get_start_mode() if start_mode is None else start_mode
        q_curr = (
            np.asarray(self.env.get_start_pos().state(), dtype=np.float64)
            if start_q is None
            else np.asarray(start_q, dtype=np.float64).copy()
        )
        full_states: List[State] = [State(self.q_template.from_flat(q_curr), mode)]
        continuing_trajs: Dict[str, Tuple[np.ndarray, float]] = {}
        continuing_step_offsets: Dict[str, int] = {}

        max_mode_hops = max(80, 4 * len(self.env.tasks))
        for _ in range(max_mode_hops):
            if time.perf_counter() >= deadline:
                return None

            skill_tasks = self._active_skill_tasks(mode)
            if skill_tasks:
                wp, finished_tids, next_cont = self._cross_skill_mode(
                    mode, q_curr, continuing_trajs=continuing_trajs
                )
                if wp is None:
                    return None
                # Append skill waypoints
                base_steps = {t.name: continuing_step_offsets.get(t.name, 0) for t in skill_tasks}
                for step_i in range(1, len(wp)):
                    step_counts = {t.name: base_steps[t.name] + step_i for t in skill_tasks}
                    full_states.append(
                        State(
                            self.q_template.from_flat(wp[step_i]),
                            mode,
                            is_skill_waypoint=True,
                            skill_steps=step_counts,
                        )
                    )
                q_curr = wp[-1].copy()
                q_cfg = self.q_template.from_flat(q_curr)
                if self.env.done(q_cfg, mode):
                    return full_states
                try:
                    next_modes = self.env.get_next_modes(
                        q_cfg, mode, completed_task_ids=finished_tids if finished_tids else None
                    )
                except Exception:
                    next_modes = self.env.get_next_modes(q_cfg, mode)
                if not next_modes:
                    return None
                mode = random.choice(next_modes)
                continuing_trajs = next_cont
                continuing_step_offsets = {
                    t.name: base_steps[t.name] + (len(wp) - 1)
                    for t in skill_tasks
                    if t.name in next_cont
                }
                full_states.append(
                    State(
                        q_cfg,
                        mode,
                        is_skill_waypoint=bool(continuing_step_offsets),
                        skill_steps=dict(continuing_step_offsets),
                    )
                )
            else:
                continuing_trajs = {}
                continuing_step_offsets = {}
                # Non-skill mode: sample goal seeds (lookahead + anchor + uniform)
                seeds: List[np.ndarray] = []
                if self.env.is_terminal_mode(mode):
                    g = self._sample_mode_goal_config(mode, q_curr, strategy="anchor")
                    if g is not None:
                        seeds.append(g)
                else:
                    if strategy_bias == "informed" and tuple(mode.task_ids) in self._best_mode_exits:
                        strats = ["informed", "informed", "concurrent_skill", "lookahead", "anchor", "uniform"]
                    elif strategy_bias == "lookahead":
                        strats = ["concurrent_skill", "lookahead", "lookahead", "anchor", "anchor", "uniform"]
                    else:
                        strats = ["concurrent_skill", "anchor", "uniform", "lookahead", "uniform", "anchor"]
                    for st in strats[: self.config.init_transition_seeds]:
                        g = self._sample_mode_goal_config(mode, q_curr, strategy=st)
                        if g is not None:
                            seeds.append(g)
                if not seeds:
                    return None

                pts = self._connect_trees_in_mode(
                    mode, q_curr, seeds, deadline=deadline
                )
                if pts is None:
                    return None

                for p in pts[1:]:
                    full_states.append(State(self.q_template.from_flat(p), mode))
                q_curr = pts[-1].copy()
                q_cfg = self.q_template.from_flat(q_curr)
                if self.env.done(q_cfg, mode):
                    return full_states
                next_modes = self.env.get_next_modes(q_cfg, mode)
                if not next_modes:
                    return None
                mode = random.choice(next_modes)
                full_states.append(State(q_cfg, mode))
                # Chain simultaneous zero-time transitions (e.g. 2 robots reaching
                # pre_pick initiation goals together enter a concurrent skill mode!).
                for _ in range(self.config.max_concurrent_skills):
                    if self.env.is_terminal_mode(mode):
                        break
                    if len(self._active_skill_tasks(mode)) >= self.config.max_concurrent_skills:
                        break
                    if not self.env.is_transition(q_cfg, mode):
                        break
                    chained = self.env.get_next_modes(q_cfg, mode)
                    if not chained:
                        break
                    mode = random.choice(chained)
                    full_states.append(State(q_cfg, mode))

        return None

    # ------------------------------------------------------------------
    # Space-Time Skill-Aware Batched Shortcutting & Boundary Sliding
    # ------------------------------------------------------------------

    def _is_skill_active_for_robot(self, state: State, r_idx: int) -> bool:
        tid = state.mode.task_ids[r_idx]
        t = self.env.tasks[tid]
        return getattr(t, "skill", None) is not None and self.env.robots[r_idx] in t.robots

    def _shortcut_path_fast(
        self, path: List[State], max_iters: int, deadline: float
    ) -> List[State]:
        """Fast batched per-robot shortcutting + cross-skill velocity-bounded
        inactive-robot shortcutting + mode-boundary transition sliding."""
        from multi_robot_multi_goal_planning.planners.shortcutting_new import (
            robot_mode_shortcut,
            remove_interpolated_nodes,
        )

        # 1. Run tree/gain shortcutting over non-skill constant-task runs
        tol = self._effective_tol()
        rem_s = max(0.0, deadline - time.perf_counter())
        sc_path, _ = robot_mode_shortcut(
            self.env,
            path,
            max_iters,
            resolution=self.env.collision_resolution,
            tolerance=tol,
            interpolation_resolution=0.1,
            run_choice="tree",
            deadline=time.time() + rem_s,
        )
        sc_path = remove_interpolated_nodes(sc_path)
        if not self.env.is_path_collision_free(sc_path, tolerance=tol, check_start_and_end=True):
            sc_path = path

        # 2. Cross-skill makespan-overlap optimization: push inactive robot motion
        # into concurrent skill windows (where its cost is hidden under max-makespan!)
        sc_path = self._cross_skill_inactive_shortcut(sc_path, deadline)

        # 3. Mode-boundary inactive-robot coordinate sliding (pulls transition
        # waypoints toward the straight line between their neighbors!)
        sc_path = self._slide_mode_boundaries(sc_path, deadline)

        return sc_path

    def _cross_skill_inactive_shortcut(
        self, path: List[State], deadline: float
    ) -> List[State]:
        if len(path) < 4 or time.perf_counter() >= deadline:
            return path
        work = [
            State(
                self.q_template.from_flat(s.q.state().copy()),
                s.mode,
                is_skill_waypoint=getattr(s, "is_skill_waypoint", False),
                skill_steps=dict(getattr(s, "skill_steps", None) or {}),
            )
            for s in path
        ]
        n = len(work)
        n_robots = len(self.env.robots)

        for r_idx in range(n_robots):
            if time.perf_counter() >= deadline:
                break
            lo, hi = self.robot_slices[r_idx]
            r_name = self.env.robots[r_idx]

            # Find maximal contiguous spans [a, b] where robot r_idx is NOT
            # goal-pinned at internal mode switches and NOT executing a skill.
            a = 0
            while a < n - 2:
                if self._is_skill_active_for_robot(work[a], r_idx):
                    a += 1
                    continue
                b = a + 1
                has_skill_in_span = False
                while b < n:
                    if self._is_skill_active_for_robot(work[b], r_idx):
                        break
                    # Check if a mode switch between b-1 and b pins robot r_idx
                    if work[b].mode != work[b - 1].mode:
                        prev_tid = work[b - 1].mode.task_ids[r_idx]
                        curr_tid = work[b].mode.task_ids[r_idx]
                        if prev_tid != curr_tid:
                            # Robot r_idx finished a task here -> endpoint must stay fixed!
                            break
                    if getattr(work[b], "is_skill_waypoint", False):
                        has_skill_in_span = True
                    b += 1
                # Include b-1 as right endpoint
                end = min(b, n - 1)
                if has_skill_in_span and end - a >= 2:
                    # Try pulling robot r_idx linearly from work[a] to work[end],
                    # respecting inactive_max_vel during skill steps!
                    q_a = work[a].q.state()[lo:hi]
                    q_b = work[end].q.state()[lo:hi]
                    # Compute per-step slack (how much the OTHER robots move on step k)
                    # Under max-makespan cost, moving robot r_idx up to the other robots'
                    # displacement on step k is FREE!
                    other_disp = np.zeros(end - a, dtype=np.float64)
                    max_step_caps = np.full(end - a, np.inf, dtype=np.float64)
                    for k in range(end - a):
                        s0, s1 = work[a + k], work[a + k + 1]
                        if s0.mode != s1.mode:
                            other_disp[k] = 0.0
                            max_step_caps[k] = 0.0
                        else:
                            # Max L2 displacement of OTHER robots on this step
                            d_other = 0.0
                            q0s, q1s = s0.q.state(), s1.q.state()
                            for rr, (rlo, rhi) in enumerate(self.robot_slices):
                                if rr == r_idx:
                                    continue
                                d_other = max(d_other, float(np.linalg.norm(q1s[rlo:rhi] - q0s[rlo:rhi])))
                            sk_sec = skill_edge_seconds(self.env, s0, s1)
                            if sk_sec is not None:
                                cap_k = sk_sec * self.config.inactive_max_vel
                                max_step_caps[k] = cap_k
                                # Skill step: prefer absorbing up to min(cap_k, d_other) or cap_k!
                                other_disp[k] = max(d_other, cap_k)
                            else:
                                other_disp[k] = max(1e-4, d_other)

                    total_dist = float(np.linalg.norm(q_b - q_a))
                    tol = self._effective_tol()
                    # Try two allocations: (1) free-slack allocation weighted by other_disp
                    # (clamped by skill velocity caps), (2) uniform-over-free-slack!
                    weight_modes = [other_disp]
                    if np.sum(np.minimum(other_disp, max_step_caps)) >= total_dist and total_dist > 1e-6:
                        # Pure free-slack allocation: move robot r_idx ONLY where other robots move!
                        w_free = np.minimum(other_disp, max_step_caps)
                        weight_modes.insert(0, w_free)

                    for weights in weight_modes:
                        total_w = float(np.sum(weights))
                        if total_w <= 1e-9:
                            continue
                        frac = np.cumsum(weights) / total_w
                        proposed_r = np.empty((end - a + 1, hi - lo), dtype=np.float64)
                        proposed_r[0] = q_a
                        ok_vel = True
                        for k in range(end - a):
                            nxt_r = q_a + frac[k] * (q_b - q_a)
                            step_d = float(np.linalg.norm(nxt_r - proposed_r[k]))
                            if step_d > max_step_caps[k] + 1e-6:
                                ok_vel = False
                                break
                            proposed_r[k + 1] = nxt_r

                        if not ok_vel:
                            continue
                        old_sub = work[a : end + 1]
                        cand_sub = []
                        for k in range(end - a + 1):
                            q_new = old_sub[k].q.state().copy()
                            q_new[lo:hi] = proposed_r[k]
                            cand_sub.append(
                                State(
                                    self.q_template.from_flat(q_new),
                                    old_sub[k].mode,
                                    is_skill_waypoint=old_sub[k].is_skill_waypoint,
                                    skill_steps=dict(old_sub[k].skill_steps),
                                )
                            )
                        old_c = path_cost(old_sub, self.env.batch_config_cost, env=self.env)
                        new_c = path_cost(cand_sub, self.env.batch_config_cost, env=self.env)
                        if new_c < old_c - 1e-6:
                            edges = [
                                (cand_sub[k].q, cand_sub[k + 1].q, cand_sub[k].mode)
                                for k in range(len(cand_sub) - 1)
                                if cand_sub[k].mode == cand_sub[k + 1].mode
                            ]
                            states_ok = True
                            by_mode: Dict[Mode, List[np.ndarray]] = {}
                            for st in cand_sub[1:-1]:
                                by_mode.setdefault(st.mode, []).append(st.q.state())
                            for m_k, qs_m in by_mode.items():
                                if not np.all(
                                    self.env.batch_is_collision_free(
                                        np.asarray(qs_m), m_k, tol
                                    )
                                ):
                                    states_ok = False
                                    break
                            if states_ok and np.all(
                                self.env.batch_is_edge_collision_free(
                                    edges, include_endpoints=False, tolerance=tol
                                )
                            ):
                                work[a : end + 1] = cand_sub
                                break
                a = max(a + 1, end)
        return work

    def _slide_mode_boundaries(
        self, path: List[State], deadline: float
    ) -> List[State]:
        """Slide inactive-robot DoFs at non-skill mode transitions toward their
        adjacent waypoints' midpoint to eliminate kinks at mode boundaries."""
        if len(path) < 4:
            return path
        work = list(path)
        for _ in range(self.config.boundary_slide_passes):
            if time.perf_counter() >= deadline:
                break
            improved = False
            i = 1
            while i < len(work) - 2:
                if work[i].mode != work[i + 1].mode:
                    m_prev = work[i].mode
                    m_next = work[i + 1].mode
                    # Only slide if neither adjacent segment is a skill step
                    if (
                        not getattr(work[i], "is_skill_waypoint", False)
                        and not getattr(work[i + 1], "is_skill_waypoint", False)
                        and not self._active_skill_tasks(m_prev)
                        and not self._active_skill_tasks(m_next)
                        and np.allclose(work[i].q.state(), work[i + 1].q.state(), atol=1e-6)
                    ):
                        q_before = work[i - 1].q.state()
                        q_here = work[i].q.state()
                        q_after = work[i + 2].q.state()
                        q_mid = q_here.copy()
                        changed_any = False
                        tol = self._effective_tol()
                        for r_idx in range(len(self.env.robots)):
                            if m_prev.task_ids[r_idx] == m_next.task_ids[r_idx]:
                                lo, hi = self.robot_slices[r_idx]
                                # Compute max displacement of OTHER robots before and after
                                # the boundary for exact analytical makespan-optimal t*!
                                d_other_1 = 0.0
                                d_other_2 = 0.0
                                for rr, (rlo, rhi) in enumerate(self.robot_slices):
                                    if rr == r_idx:
                                        continue
                                    d_other_1 = max(
                                        d_other_1,
                                        float(np.linalg.norm(q_here[rlo:rhi] - q_before[rlo:rhi])),
                                    )
                                    d_other_2 = max(
                                        d_other_2,
                                        float(np.linalg.norm(q_after[rlo:rhi] - q_here[rlo:rhi])),
                                    )
                                denom = d_other_1 + d_other_2
                                t_star = (d_other_1 / denom) if denom > 1e-9 else 0.5
                                q_mid[lo:hi] = (1.0 - t_star) * q_before[lo:hi] + t_star * q_after[lo:hi]
                                changed_any = True
                        if changed_any:
                            old_c = self._edge_cost(q_before, q_here) + self._edge_cost(q_here, q_after)
                            new_c = self._edge_cost(q_before, q_mid) + self._edge_cost(q_mid, q_after)
                            if new_c < old_c - 1e-6:
                                q_mid_cfg = self.q_template.from_flat(q_mid)
                                if (
                                    self.env.is_collision_free_np(q_mid, m_prev, tol)
                                    and self.env.is_collision_free_np(q_mid, m_next, tol)
                                    and self.env.is_edge_collision_free(work[i - 1].q, q_mid_cfg, m_prev, tolerance=tol)
                                    and self.env.is_edge_collision_free(q_mid_cfg, work[i + 2].q, m_next, tolerance=tol)
                                ):
                                    work[i] = State(q_mid_cfg, m_prev)
                                    work[i + 1] = State(q_mid_cfg, m_next)
                                    improved = True
                    i += 2
                else:
                    i += 1
            if not improved:
                break
        return work

    def _connect_trees_informed(
        self,
        mode: Mode,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        deadline: float,
        max_iters: int = 160,
        step_l1: float = 1.2,
    ) -> Optional[np.ndarray]:
        """Fast locally-informed BiRRT-Connect between fixed endpoints in one non-skill mode."""
        tol = self._effective_tol()
        q_start_cfg = self.q_template.from_flat(q_start)
        q_goal_cfg = self.q_template.from_flat(q_goal)
        if self.env.is_edge_collision_free(q_start_cfg, q_goal_cfg, mode, tolerance=tol):
            return np.vstack([q_start, q_goal])

        mid = 0.5 * (q_start + q_goal)
        span = np.abs(q_goal - q_start)
        pad = np.maximum(0.45, 0.75 * span)
        box_lo = np.maximum(self.lo, mid - pad)
        box_hi = np.minimum(self.hi, mid + pad)

        def steer_local(q_from: np.ndarray, q_to: np.ndarray) -> Tuple[np.ndarray, bool]:
            diff = q_to - q_from
            max_l1 = 0.0
            for lo, hi in self.robot_slices:
                l1 = float(np.sum(np.abs(diff[lo:hi])))
                if l1 > max_l1:
                    max_l1 = l1
            if max_l1 <= step_l1 or max_l1 < 1e-12:
                return q_to.copy(), True
            return q_from + (step_l1 / max_l1) * diff, False

        t_a = _FlatTree(self.dim)
        t_b = _FlatTree(self.dim)
        t_a.add(_TreeNode(q_start_cfg, mode))
        t_b.add(_TreeNode(q_goal_cfg, mode))
        swapped = False
        for it in range(max_iters):
            if (it & 15) == 0 and time.perf_counter() >= deadline:
                return None
            r = random.random()
            if r < 0.12:
                q_rand = t_b.nodes[random.randrange(t_b.size)].q_flat
            elif r < 0.78:
                q_rand = box_lo + np.random.rand(self.dim) * (box_hi - box_lo)
            else:
                q_rand = self.lo + np.random.rand(self.dim) * (self.hi - self.lo)

            n_near = t_a.nearest(q_rand)
            q_new, _ = steer_local(n_near.q_flat, q_rand)
            if not self.env.is_collision_free_np(q_new, mode, tol):
                t_a, t_b = t_b, t_a
                swapped = not swapped
                continue
            q_new_cfg = self.q_template.from_flat(q_new)
            if not self.env.is_edge_collision_free(n_near.q, q_new_cfg, mode, tolerance=tol):
                t_a, t_b = t_b, t_a
                swapped = not swapped
                continue
            n_new = _TreeNode(q_new_cfg, mode, parent=n_near)
            t_a.add(n_new)

            curr_b = t_b.nearest(q_new)
            connected = False
            for _ in range(10):
                q_step, reached = steer_local(curr_b.q_flat, q_new)
                if not reached and not self.env.is_collision_free_np(q_step, mode, tol):
                    break
                q_step_cfg = self.q_template.from_flat(q_step)
                if not self.env.is_edge_collision_free(curr_b.q, q_step_cfg, mode, tolerance=tol):
                    break
                if reached:
                    connected = True
                    break
                nxt = _TreeNode(q_step_cfg, mode, parent=curr_b)
                t_b.add(nxt)
                curr_b = nxt

            if connected:
                chain_a = []
                c = n_new
                while c is not None:
                    chain_a.append(c.q_flat)
                    c = c.parent
                chain_a.reverse()
                chain_b = []
                c = curr_b
                while c is not None:
                    chain_b.append(c.q_flat)
                    c = c.parent
                if not swapped:
                    pts = chain_a + chain_b
                else:
                    chain_b.reverse()
                    chain_a.reverse()
                    pts = chain_b + chain_a
                return np.asarray(pts, dtype=np.float64)

            t_a, t_b = t_b, t_a
            swapped = not swapped
        return None

    def _fast_leg_shortcut(self, pts: np.ndarray, mode: Mode, iters: int = 24) -> np.ndarray:
        """Ultra-fast single-mode polyline shortcutting on a small waypoint array."""
        if len(pts) <= 2:
            return pts
        tol = self._effective_tol()
        # Subdivide slightly so chord shortcuts can graze tighter around obstacles (e.g. bin rims)
        dense = [pts[0]]
        for k in range(len(pts) - 1):
            seg_d = float(np.linalg.norm(pts[k + 1] - pts[k]))
            n_sub = max(1, min(8, int(math.ceil(seg_d / 0.25))))
            for s in range(1, n_sub + 1):
                dense.append(pts[k] + (s / n_sub) * (pts[k + 1] - pts[k]))
        work = dense
        for _ in range(iters):
            n = len(work)
            if n <= 2:
                break
            a = random.randint(0, n - 3)
            b = random.randint(a + 2, n - 1)
            old_c = sum(self._edge_cost(work[k], work[k + 1]) for k in range(a, b))
            new_c = self._edge_cost(work[a], work[b])
            if new_c >= old_c - 1e-6:
                continue
            if self.env.is_edge_collision_free(
                self.q_template.from_flat(work[a]),
                self.q_template.from_flat(work[b]),
                mode,
                tolerance=tol,
            ):
                work = work[: a + 1] + work[b:]
        return np.asarray(work, dtype=np.float64)

    def _replan_bottleneck_modes(
        self, path: List[State], deadline: float, n_trials: int = 4
    ) -> List[State]:
        """Adaptive Bottleneck-Focused Replanning: find non-skill mode legs with the
        largest detour above straight-line lower bound and replan them with locally
        informed BiRRT-Connect + leg shortcutting."""
        if len(path) < 3 or time.perf_counter() >= deadline:
            return path
        work = list(path)
        for _ in range(n_trials):
            if time.perf_counter() >= deadline:
                break
            # Identify non-skill mode spans and compute detour above direct lower bound
            spans = []
            i = 0
            while i < len(work) - 1:
                m = work[i].mode
                j = i
                while j + 1 < len(work) and work[j + 1].mode == m:
                    j += 1
                if j > i and not self._active_skill_tasks(m):
                    leg_c = float(path_cost(work[i : j + 1], self.env.batch_config_cost, env=self.env))
                    lb = self._edge_cost(work[i].q.state(), work[j].q.state())
                    detour = max(0.0, leg_c - lb)
                    if detour > 0.03:
                        spans.append((detour, i, j, m, leg_c))
                i = j + 1
            if not spans:
                break

            weights = np.asarray([s[0] ** 2 for s in spans], dtype=np.float64)
            probs = weights / float(np.sum(weights))
            pick = int(np.random.choice(len(spans), p=probs))
            _, a, b, m, old_c = spans[pick]
            q_a = work[a].q.state()
            q_b = work[b].q.state()

            leg_deadline = min(deadline, time.perf_counter() + 0.08)
            step_l1 = random.choice([0.8, 1.2, 1.8])
            pts = self._connect_trees_informed(
                m, q_a, q_b, deadline=leg_deadline, max_iters=140, step_l1=step_l1
            )
            if pts is None:
                continue
            pts = self._fast_leg_shortcut(pts, m, iters=32)
            cand_states = [State(self.q_template.from_flat(p), m) for p in pts]
            new_c = float(path_cost(cand_states, self.env.batch_config_cost, env=self.env))
            if new_c < old_c - 1e-5:
                work = work[:a] + cand_states + work[b + 1 :]
        return work

    # ------------------------------------------------------------------
    # Main Anytime Plan Loop
    # ------------------------------------------------------------------

    def plan(
        self,
        ptc: PlannerTerminationCondition,
        optimize: bool = True,
    ) -> Tuple[Optional[List[State]], Dict]:
        t0 = time.perf_counter()
        max_rt = getattr(ptc, "max_runtime_in_s", 30.0)
        deadline = t0 + float(max_rt)

        attempt = 0
        while not ptc.should_terminate(attempt, time.perf_counter() - t0):
            attempt += 1

            # Once we have a valid incumbent, dedicate most iterations to bottleneck-focused
            # mode replanning + global multi-mode shortcutting on best_path, interleaving
            # periodic fresh global restarts to escape homotopy traps / explore new mode orders.
            do_full_restart = (self.best_path is None) or (attempt % 4 == 1)

            if do_full_restart:
                if self.best_path is None:
                    strat = "lookahead" if attempt % 2 == 1 else "diversify"
                else:
                    cycle = ["informed", "informed", "lookahead", "diversify"]
                    strat = cycle[(attempt - 1) % len(cycle)]
                raw_path = self._solve_one_full_path(deadline=deadline, strategy_bias=strat)
                if raw_path is None:
                    continue

                raw_cost = float(path_cost(raw_path, self.env.batch_config_cost, env=self.env))
                now = time.perf_counter() - t0
                if raw_cost < self.best_cost - 1e-7:
                    self.best_cost = raw_cost
                    self.best_path = raw_path
                    self._update_best_mode_exits(raw_path)
                    self.times.append(now)
                    self.costs.append(raw_cost)

                if not optimize:
                    break

                sc_iters = (
                    self.config.shortcut_iters_initial
                    if attempt == 1
                    else self.config.shortcut_iters_round
                )
                sc_path = self._shortcut_path_fast(raw_path, sc_iters, deadline)
                sc_cost = float(path_cost(sc_path, self.env.batch_config_cost, env=self.env))
                now = time.perf_counter() - t0
                if sc_cost < self.best_cost - 1e-7:
                    self.best_cost = sc_cost
                    self.best_path = sc_path
                    self._update_best_mode_exits(sc_path)
                    self.times.append(now)
                    self.costs.append(sc_cost)
            else:
                # Bottleneck-focused replanning + persistent polishing on incumbent best_path
                cand = self._replan_bottleneck_modes(self.best_path, deadline, n_trials=4)
                cand = self._shortcut_path_fast(cand, self.config.shortcut_iters_round, deadline)
                cand_c = float(path_cost(cand, self.env.batch_config_cost, env=self.env))
                if cand_c < self.best_cost - 1e-7:
                    self.best_cost = cand_c
                    self.best_path = cand
                    self._update_best_mode_exits(cand)
                    self.times.append(time.perf_counter() - t0)
                    self.costs.append(cand_c)

        info = {
            "times": self.times,
            "costs": self.costs,
            "attempts": attempt,
        }
        return self.best_path, info
