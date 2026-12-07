from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from multi_robot_multi_goal_planning.problems.planning_env import State
from multi_robot_multi_goal_planning.problems.util import path_cost

from .reactive_mdp import ReactiveMDP
from .rrt_skills_reactive import (
    decision_epoch_indices,
    inactive_step_radius,
    inactive_robot_slices,
    nature_key,
    subspace_indices,
)

def build_nature_index(nature):
    """
    Lookup tables for projecting an online observation onto a nature state: exact key -> index, and
    the same keys as a float array for nearest-neighbour fallback
    """
    return ({key: i for i, key in enumerate(nature.keys)},
            np.asarray(nature.keys, dtype=np.float64))

def project_observation(nature, index, features, q_active, epoch):
    """
    Maps a continuous active-robot observation to the closest discrete nature state.
    """
    key = nature_key(q_active, epoch, nature.bin_tol, nature.time_indexed)
    exact = index.get(key)
    if exact is not None:
        return exact

    candidates = None
    if nature.time_indexed:
        layer = min(epoch, int(nature.epochs.max()))
        candidates = np.nonzero(nature.epochs == layer)[0]
        features = features[candidates][:, :-1]
        key = key[:-1]
    distances = np.linalg.norm(features - np.asarray(key, dtype=np.float64), axis=1)
    nearest = int(np.argmin(distances))
    if candidates is not None:
        nearest = int(candidates[nearest])
    return nearest

@dataclass
class Execution:
    """Results from one closed-loop execution"""
    path: List[State] = field(default_factory=list)
    reached_goal: bool = False
    cost: float = float("inf")
    skill_epochs: int = 0
    skill_seconds: float = 0.0
    skill_seconds_by_task: Dict[str, float] = field(default_factory=dict)
    failure: Optional[str] = None

class ReactiveExecutor:
    """Runs the policy once per call, each time against a fresh draw of the skill"""
    MAX_EPOCHS = 5000

    def __init__(self, mdp: ReactiveMDP, shortcut_iters: int = 1000, smooth_steering: bool = True):
        """
        shortcut_iters is the budget for shortcutting each non-skill leg at execution time; 0 disables
        it. smooth_steering enables online 2-hop corridor corner smoothing and smooth retry-tail
        pacing during guaranteed multi-epoch skill tails.
        """
        self.shortcut_iters = shortcut_iters
        self.smooth_steering = smooth_steering
        self.mdp = mdp
        self.env = mdp.env
        self.roadmap = mdp.roadmap
        self.config = mdp.roadmap.config
        tables = {name: build_nature_index(nature)
                  for name, nature in self.roadmap.nature_sets.items()}
        self._index = {name: table[0] for name, table in tables.items()}
        self._features = {name: table[1] for name, table in tables.items()}

    def _quantize_observation(self, name, nature, q_active, epoch):
        """Projects an online observation onto a discrete nature state; see project_observation"""
        return project_observation(nature, self._index[name], self._features[name],
                                   q_active, epoch)

    def _is_mode_modelled(self, mode) -> bool:
        """True if `mode` has a finite-value policy in the MDP (deterministic, skill, or terminal)."""
        if self.env.is_terminal_mode(mode):
            return True
        if mode in self.mdp.V_skill and np.isfinite(self.mdp.V_skill[mode]).any():
            return True
        if mode in self.mdp.det_nodes and mode in self.mdp.V_det and np.isfinite(self.mdp.V_det[mode]).any():
            return True
        return False

    def _advance_mode(self, q: np.ndarray, mode, completed=None):
        """
        Queries environment transition logic and advances the mode state machine. Returns (mode, hops),
        where hops lists every DISTINCT mode entered along the way, in order (empty if the mode did not
        change). When multiple legal successor modes exist (e.g. DAG branching), prefers a modelled
        mode with finite value in the MDP over an unmodelled one.
        """
        config = self.env.get_start_pos().from_flat(q)
        pending = list(completed) if completed else []
        hops = []
        for _ in range(len(self.env.tasks)):
            if self.env.is_terminal_mode(mode):
                break
            try:
                if pending:
                    nxt = self.env.get_next_modes(config, mode, completed_task_ids=[pending.pop(0)])
                elif self.env.is_transition(config, mode):
                    nxt = self.env.get_next_modes(config, mode)
                else:
                    break
            except ValueError:
                break
            if not nxt:
                break
            chosen = None
            for cand in nxt:
                if self._is_mode_modelled(cand):
                    chosen = cand
                    break
            mode = chosen if chosen is not None else nxt[0]
            hops.append(mode)
        return mode, hops

    def run(self) -> Execution:
        """Executes a complete closed-loop trial against a fresh stochastic realization"""
        env = self.env
        result = Execution()
        mode = env.get_start_mode()
        q = np.asarray(env.get_start_pos().state(), dtype=np.float64)
        result.path.append(State(env.get_start_pos().from_flat(q), mode))

        skills = {}
        skill_vertices = {}

        for _ in range(self.MAX_EPOCHS):
            if env.done(env.get_start_pos().from_flat(q), mode):
                result.reached_goal = True
                break

            tasks = self.roadmap.mode_active_tasks(mode)
            if tasks:
                q, mode, skills = self._step_skill_epoch(
                    q, mode, tasks, skills, skill_vertices, result)
            else:
                skills = {}
                skill_vertices.clear()
                q, mode = self._execute_deterministic_chain(q, mode, result)
            if result.failure:
                break

        if not result.failure and not result.reached_goal:
            result.failure = "step limit reached"
        if len(result.path) > 1:
            result.cost = float(path_cost(result.path, env.batch_config_cost, env=env))
        return result

    def _joint_nature_state(self, mode, nature, components, q, epoch):
        """The joint nature state, from the per-skill states the observation projected onto"""
        if not nature.is_joint:
            return components[0]
        key = tuple(components)
        exact = nature.index.get(key)
        if exact is not None:
            return exact
        layer = np.nonzero(nature.epochs == min(epoch, int(nature.epochs.max())))[0]
        if len(layer) == 0:
            layer = np.arange(nature.n_states)
        distances = np.linalg.norm(nature.configs[layer] - q, axis=1)
        nearest = int(layer[int(np.argmin(distances))])
        return nearest

    def _resolve_skill_vertex(self, q, mode, graph, result, nu=None):
        """Resolve a skill-mode entry configuration to an inactive-roadmap vertex.

        Searches ALL modeled vertices in ``graph.vertices`` (preferring vertices
        with a valid policy / finite value when ``nu`` is provided), rather than
        restricting to ``graph.seeds['entry']`` which can miss vertices added by
        later grow batches, shortcuts, or skill->skill transitions.
        """
        q_inactive = q[graph.indices]
        if graph.n_vertices == 0:
            result.failure = f"skill mode {mode.task_ids} has an empty inactive roadmap"
            return None, 0.0

        V_mode = self.mdp.V_skill.get(mode)
        pi_mode = self.mdp.pi_skill.get(mode)
        all_dists = np.linalg.norm(graph.vertices - q_inactive, axis=1)

        # Prefer vertices that actually have a valid policy at the current nature state
        valid_mask = np.ones(graph.n_vertices, dtype=bool)
        if V_mode is not None and nu is not None and 0 <= nu < V_mode.shape[1]:
            valid_mask = np.isfinite(V_mode[:, nu])
            if pi_mode is not None:
                valid_mask &= (pi_mode[:, nu] >= 0)
        elif V_mode is not None:
            valid_mask = np.isfinite(V_mode).any(axis=1)

        candidates = np.nonzero(valid_mask)[0]
        if len(candidates) == 0:
            candidates = np.arange(graph.n_vertices, dtype=int)

        dists = all_dists[candidates]
        nearest_idx = int(np.argmin(dists))
        vertex = int(candidates[nearest_idx])
        gap = float(dists[nearest_idx])
        return vertex, gap

    def _step_skill_epoch(self, q, mode, tasks, skills, skill_vertices, result):
        """
        Executes one decision epoch of a skill mode, with ANY number of skills running at once. Every
        running skill advances by exactly one decision epoch, which is what makes the joint nature model
        well defined: the product kernel moves all components together
        """
        env = self.env
        graph = self.roadmap.inactive_roadmaps.get(mode)
        if graph is None or mode not in self.mdp.pi_skill:
            result.failure = (f"no policy for skill mode {mode.task_ids}: phase A never explored "
                              f"it, so it has no inactive roadmap")
            return q, mode, skills

        _, nature, _ = self.mdp._mode_nature(mode)

        for task in tasks:
            if task.name in skills:
                continue
            active_idx = subspace_indices(env, task.robots)
            trajectory = np.asarray(
                task.skill.rollout(q[active_idx], task, env.get_joint_names(), env, t0=0.0).trajectory,
                dtype=np.float64)
            skills[task.name] = {
                "traj": trajectory,
                "idx": decision_epoch_indices(len(trajectory), task.skill.dt,
                                              self.config.decision_frequency),
                "epoch": 0,
                "active_idx": active_idx,
                "task": task,
            }
            realized_seconds = (len(trajectory) - 1) * task.skill.dt
            result.skill_seconds = max(result.skill_seconds, realized_seconds)
            result.skill_seconds_by_task[task.name] = realized_seconds

        live = [skills[t.name] for t in tasks]
        components = []
        for entry in live:
            task, epoch = entry["task"], entry["epoch"]
            component_nature = self.roadmap.nature_sets[task.name]
            nu_i = self._quantize_observation(
                task.name, component_nature, entry["traj"][entry["idx"][epoch]], epoch)
            components.append(nu_i)

        joint_epoch = max(entry["epoch"] for entry in live)
        q_active = np.concatenate([entry["traj"][entry["idx"][entry["epoch"]]] for entry in live])
        nu = self._joint_nature_state(mode, nature, components, q_active, joint_epoch)

        reach = inactive_step_radius(self.config, env)
        slices = inactive_robot_slices(env, graph.robots)
        tolerance = max(1e-8, 1e-6 * reach)
        start = q[graph.indices].copy()

        def _per_robot_max_dist(a_vec: np.ndarray, b_vec: np.ndarray) -> float:
            if not slices:
                return 0.0
            return max(float(np.linalg.norm(b_vec[a:b] - a_vec[a:b])) for a, b in slices)

        if mode not in skill_vertices:
            vertex, _ = self._resolve_skill_vertex(q, mode, graph, result, nu=nu)
            if vertex is None:
                return q, mode, skills
            skill_vertices[mode] = vertex

        current_vertex = int(skill_vertices[mode])
        current_gap = float(np.linalg.norm(graph.vertices[current_vertex] - start))
        aligned = current_gap <= tolerance

        spans = []
        for entry in live:
            epoch, indices, trajectory = entry["epoch"], entry["idx"], entry["traj"]
            low = indices[epoch]
            high = indices[epoch + 1] if epoch + 1 < len(indices) else low
            spans.append((low, high, trajectory, entry["active_idx"]))

        n_sub = max(1, max(high - low for low, high, _, _ in spans))

        def _epoch_motion_to_vec(end_vec: np.ndarray):
            """Micro-step states steering inactive robots linearly from ``start`` to ``end_vec``."""
            states = []
            for step in range(1, n_sub + 1):
                alpha = step / n_sub
                q_step = q.copy()
                steps = {}
                for (low, high, trajectory, active_idx), entry in zip(spans, live):
                    idx = min(low + int(round(alpha * (high - low))), len(trajectory) - 1)
                    q_step[active_idx] = trajectory[idx]
                    steps[entry["task"].name] = idx
                q_step[graph.indices] = start + alpha * (end_vec - start)
                states.append((q_step, steps))
            return states

        # Check if ending an epoch at `end_vec` would trigger a transition into an unmodelled
        # mode (either mid-skill early completion OR a final-epoch double-hop into an unmodelled mode).
        completed_end = [
            env.tasks.index(entry["task"])
            for entry, (_, high, trajectory, _) in zip(live, spans)
            if high >= len(trajectory) - 1
        ]

        def _triggers_unmodelled_early_mode(end_vec: np.ndarray) -> bool:
            q_probe = q.copy()
            for (_, high, trajectory, a_idx) in spans:
                q_probe[a_idx] = trajectory[min(high, len(trajectory) - 1)]
            q_probe[graph.indices] = end_vec
            nxt_mode, hops = self._advance_mode(q_probe, mode, completed=completed_end)
            if not hops:
                return False
            return not self._is_mode_modelled(nxt_mode)

        def _motion_collision_free(motion_states) -> bool:
            if not motion_states:
                return True
            if hasattr(env, "batch_is_collision_free"):
                qs_arr = np.asarray([q_step for q_step, _ in motion_states], dtype=np.float64)
                return bool(np.all(env.batch_is_collision_free(qs_arr, mode)))
            return all(env.is_collision_free_np(q_step, mode, set_mode=False)
                       for q_step, _ in motion_states)

        env.set_to_mode(mode)
        V_mode = self.mdp.V_skill.get(mode)
        next_nu_list = [x for x, _ in nature.kernel[nu] if x >= 0]

        def _score_vertex(v_idx: int) -> float:
            if V_mode is None:
                return 0.0
            if v_idx < 0 or v_idx >= V_mode.shape[0]:
                return float("inf")
            if next_nu_list:
                vals = [float(V_mode[v_idx, x]) for x in next_nu_list if x < V_mode.shape[1]]
                if vals:
                    return float(np.mean(vals))
            if nu < V_mode.shape[1]:
                return float(V_mode[v_idx, nu])
            return float("inf")

        target_vertex = -1
        target_end_vec = None
        motion = []
        tried_vecs = 0

        if aligned:
            adjacency = [int(neighbour) for neighbour, _ in graph.adjacency[current_vertex]]
            adj_set = set(adjacency)
            nominal_target = int(self.mdp.pi_skill[mode][current_vertex, nu])
            targets = []
            if nominal_target >= 0:
                targets.append(nominal_target)
            if self.mdp.config.allow_wait and current_vertex not in targets:
                targets.append(current_vertex)
            # Q-ranked neighbor fallback for out-of-bin / continuous realizations
            other_nbs = [nb for nb in adjacency if nb not in targets]
            if other_nbs:
                other_nbs.sort(key=_score_vertex)
                targets.extend(other_nbs)

            tried = set()
            for cand_target in targets:
                if cand_target < 0 or cand_target in tried:
                    continue
                if cand_target != current_vertex and cand_target not in adj_set:
                    continue
                tried.add(cand_target)
                tried_vecs += 1
                policy_edge_distance = _per_robot_max_dist(
                    graph.vertices[current_vertex], graph.vertices[cand_target])
                if policy_edge_distance > reach + tolerance:
                    continue
                if cand_target != current_vertex and _triggers_unmodelled_early_mode(graph.vertices[cand_target]):
                    continue
                cand_motion = _epoch_motion_to_vec(graph.vertices[cand_target])
                if _motion_collision_free(cand_motion):
                    target_vertex = cand_target
                    target_end_vec = graph.vertices[cand_target]
                    motion = cand_motion
                    break
        else:
            # Off-roadmap entry (e.g., from a skill->skill seam or continuous drift):
            # 1) Try stepping directly onto any modeled vertex within one-epoch reach (best V first).
            if graph.n_vertices > 0 and slices:
                max_r_dists = np.zeros(graph.n_vertices, dtype=np.float64)
                for a, b in slices:
                    d_r = np.linalg.norm(graph.vertices[:, a:b] - start[a:b], axis=1)
                    np.maximum(max_r_dists, d_r, out=max_r_dists)
                in_reach = np.nonzero(max_r_dists <= reach + tolerance)[0]
            else:
                in_reach = np.arange(graph.n_vertices, dtype=int)

            cand_list = list(int(v) for v in in_reach)
            if cand_list:
                cand_list.sort(key=lambda v: (_score_vertex(v), float(np.linalg.norm(graph.vertices[v] - start))))
                for cand_target in cand_list[:16]:
                    if _triggers_unmodelled_early_mode(graph.vertices[cand_target]):
                        continue
                    tried_vecs += 1
                    cand_motion = _epoch_motion_to_vec(graph.vertices[cand_target])
                    if _motion_collision_free(cand_motion):
                        target_vertex = cand_target
                        target_end_vec = graph.vertices[cand_target]
                        motion = cand_motion
                        break

            # 2) If no modeled vertex is within one-epoch reach (or all collided), take a
            # velocity-bounded collision-checked alignment step toward the policy target / nearest vertex.
            if target_end_vec is None:
                goal_v = int(self.mdp.pi_skill[mode][current_vertex, nu])
                if goal_v < 0:
                    goal_v = current_vertex
                steered = start.copy()
                goal_vec = graph.vertices[goal_v]
                for a, b in slices:
                    diff = goal_vec[a:b] - start[a:b]
                    dn = float(np.linalg.norm(diff))
                    if dn > reach:
                        steered[a:b] = start[a:b] + diff * (reach / dn)
                    else:
                        steered[a:b] = goal_vec[a:b]
                fallback_vecs = [(goal_v, steered)]
                if self.mdp.config.allow_wait:
                    fallback_vecs.append((current_vertex, start.copy()))
                for cand_v, cand_vec in fallback_vecs:
                    if cand_v != current_vertex and _triggers_unmodelled_early_mode(cand_vec):
                        continue
                    tried_vecs += 1
                    cand_motion = _epoch_motion_to_vec(cand_vec)
                    if _motion_collision_free(cand_motion):
                        target_vertex = cand_v
                        target_end_vec = cand_vec
                        motion = cand_motion
                        break

        if target_end_vec is None:
            if tried_vecs:
                result.failure = (f"no collision-free action from the realized configuration at "
                                  f"mode {mode.task_ids}, epoch {joint_epoch}")
            else:
                result.failure = f"no feasible action at mode {mode.task_ids}, epoch {joint_epoch}"
            return q, mode, skills

        # Continuous lookahead corner smoothing & smooth retry-tail pacing
        if (
            self.smooth_steering
            and len(graph.indices) > 0
            and target_vertex >= 0
            and float(np.linalg.norm(target_end_vec - start)) > 1e-3
        ):
            inh_set = self.mdp.inherited.get(mode, {})
            if target_vertex not in inh_set:
                pi_mode = self.mdp.pi_skill.get(mode)
                # Most likely non-DONE next nature state
                nu_next = -1
                best_p = -1.0
                for x_nx, p_nx in nature.kernel[nu]:
                    if x_nx >= 0 and p_nx > best_p:
                        best_p = p_nx
                        nu_next = int(x_nx)
                if pi_mode is not None and 0 <= nu_next < pi_mode.shape[1] and target_vertex < pi_mode.shape[0]:
                    v2 = int(pi_mode[target_vertex, nu_next])
                    if v2 >= 0 and v2 != target_vertex and v2 != current_vertex and v2 not in inh_set:
                        # 2-hop lookahead corner smoothing: ONLY cut genuine PRM bends (cos < 0.92)
                        # and match nominal step speed so it eliminates kinks without adding speed ripple!
                        v2_vec = graph.vertices[v2]
                        d1 = target_end_vec - start
                        d2 = v2_vec - target_end_vec
                        n1 = float(np.linalg.norm(d1))
                        n2 = float(np.linalg.norm(d2))
                        cos_th = float(np.dot(d1, d2) / (n1 * n2)) if (n1 > 1e-6 and n2 > 1e-6) else 1.0
                        if cos_th < 0.92:
                            steered_2 = start.copy()
                            for a, b in slices:
                                diff = v2_vec[a:b] - start[a:b]
                                dn = float(np.linalg.norm(diff))
                                nom_r = float(np.linalg.norm(target_end_vec[a:b] - start[a:b]))
                                cap_r = min(reach, max(nom_r * 1.12, 0.5 * reach))
                                if dn > cap_r:
                                    steered_2[a:b] = start[a:b] + diff * (cap_r / dn)
                                else:
                                    steered_2[a:b] = v2_vec[a:b]
                            if (
                                float(np.linalg.norm(steered_2 - target_end_vec)) > 1e-3
                                and not _triggers_unmodelled_early_mode(steered_2)
                            ):
                                cand_m2 = _epoch_motion_to_vec(steered_2)
                                if _motion_collision_free(cand_m2):
                                    v_near2 = int(np.argmin(np.linalg.norm(graph.vertices - steered_2, axis=1)))
                                    if (
                                        _per_robot_max_dist(steered_2, graph.vertices[v_near2]) <= reach + tolerance
                                        and _score_vertex(v_near2) <= _score_vertex(target_vertex) + 1e-3
                                    ):
                                        target_end_vec = steered_2
                                        target_vertex = v_near2
                                        motion = cand_m2
                    elif v2 == target_vertex:
                        # True constant-velocity retry-tail pacing: if Bellman VI plans to wait at
                        # target_vertex AND active skill has k_min >= 2 guaranteed epochs left,
                        # glide at uniform speed (1/eff_k of remaining distance per epoch) so there
                        # is ZERO abrupt freeze, ZERO jerk, and ZERO makespan penalty!
                        k_min = self.mdp.min_epochs_to_exit(mode, nu)
                        if k_min >= 2:
                            rem_dist = float(np.linalg.norm(target_end_vec - start))
                            eff_k = min(int(k_min), 10)
                            if rem_dist > 0.05 and rem_dist / eff_k < 0.025:
                                eff_k = max(2, int(rem_dist / 0.025))
                            frac = 1.0 / float(eff_k)
                            paced = start + frac * (target_end_vec - start)
                            if not _triggers_unmodelled_early_mode(paced):
                                cand_mp = _epoch_motion_to_vec(paced)
                                if _motion_collision_free(cand_mp):
                                    target_end_vec = paced
                                    motion = cand_mp

        result.skill_epochs += 1

        for q_step, steps in motion:
            q = q_step
            result.path.append(State(env.get_start_pos().from_flat(q), mode,
                                     is_skill_waypoint=True, skill_steps=steps))

        q[graph.indices] = target_end_vec
        # Update tracked vertex: exact match if landed on target_vertex, else nearest valid vertex
        if float(np.linalg.norm(graph.vertices[target_vertex] - target_end_vec)) <= tolerance:
            skill_vertices[mode] = target_vertex
        else:
            v_near, _ = self._resolve_skill_vertex(q, mode, graph, result, nu=nu)
            skill_vertices[mode] = target_vertex if v_near is None else v_near

        completed = []
        for entry, (low, high, trajectory, _) in zip(live, spans):
            entry["epoch"] += 1
            if high >= len(trajectory) - 1:
                completed.append(env.tasks.index(entry["task"]))
                skills.pop(entry["task"].name, None)

        new_mode, hops = self._advance_mode(q, mode, completed=completed)
        boundary_steps = {entry["task"].name: high
                          for entry, (_, high, _, _) in zip(live, spans)}
        for hop_mode in hops:
            continuing_steps = {
                task.name: boundary_steps[task.name]
                for task in self.roadmap.mode_active_tasks(hop_mode)
                if task.name in boundary_steps
            }
            result.path.append(State(
                env.get_start_pos().from_flat(q), hop_mode,
                is_skill_waypoint=bool(continuing_steps), skill_steps=continuing_steps,
            ))
        if new_mode != mode:
            skill_vertices.pop(mode, None)
        return q, new_mode, skills

    def _append_interpolated_states(self, q: np.ndarray, mode, result: Execution,
                                   interpolate_from: Optional[np.ndarray] = None, resolution: float = 0.05):
        """Appends configuration(s) to result.path with linear edge interpolation and state deduplication"""
        env = self.env
        if interpolate_from is not None and len(result.path) > 0:
            start = interpolate_from
            dist = float(np.linalg.norm(q - start))
            n_steps = max(1, int(np.ceil(dist / resolution)))
            for s in range(1, n_steps + 1):
                alpha = s / n_steps
                q_interp = start + alpha * (q - start)
                if len(result.path) > 0 and np.allclose(result.path[-1].q.state(), q_interp, atol=1e-6):
                    self._replace_last(result, q_interp, mode)
                else:
                    result.path.append(State(env.get_start_pos().from_flat(q_interp), mode))
        else:
            if len(result.path) > 0 and np.allclose(result.path[-1].q.state(), q, atol=1e-6):
                self._replace_last(result, q, mode)
            else:
                result.path.append(State(env.get_start_pos().from_flat(q), mode))

    def _replace_last(self, result: Execution, q: np.ndarray, mode) -> None:
        """Collapses a within-1e-6 duplicate onto the NEWER configuration"""
        result.path[-1].q = self.env.get_start_pos().from_flat(q)
        result.path[-1].mode = mode

    def _bridge_into_det_mode(self, q_start: np.ndarray, mode, max_iters: int = 160):
        """Fast online single-mode RRT-Connect bridge from a continuous realized exit config
        `q_start` to one of the nearest finite-V nodes in `mdp.det_nodes[mode]`. Verified 100%
        with the environment's active collision checker (including untouched pure RAI)."""
        from .rrt_skills_reactive import _subspace_rrt_connect, _shortcut_subspace_path

        env = self.env
        if mode not in self.mdp.V_det or mode not in self.mdp.det_nodes:
            return [], -1
        if not env.is_collision_free_np(q_start, mode):
            return [], -1
        nodes = self.mdp.det_nodes[mode]
        V = self.mdp.V_det[mode]
        fin = np.nonzero(np.isfinite(V))[0]
        if len(fin) == 0:
            return [], -1
        node_qs = np.asarray([np.asarray(nodes[i].state.q.state(), dtype=np.float64) for i in fin])
        dists = np.linalg.norm(node_qs - q_start[None, :], axis=1)
        order = np.argsort(dists)[:5]

        lower = np.asarray(env.limits[0], dtype=np.float64)
        upper = np.asarray(env.limits[1], dtype=np.float64)
        rng = np.random.default_rng(12345 + hash(tuple(mode.task_ids)) % 9973)

        def _free(q_vec: np.ndarray) -> bool:
            return bool(env.is_collision_free_np(q_vec, mode))

        def _edge_free(a: np.ndarray, b: np.ndarray) -> bool:
            return bool(env.is_edge_collision_free(
                env.get_start_pos().from_flat(a),
                env.get_start_pos().from_flat(b),
                mode,
            ))

        for pos in order:
            target_idx = int(fin[int(pos)])
            q_tgt = node_qs[int(pos)]
            pts = _subspace_rrt_connect(
                q_start, q_tgt, _free, _edge_free, lower, upper,
                step_size=1.2, rng=rng, max_iters=max_iters,
            )
            if pts is not None:
                pts = _shortcut_subspace_path(pts, _edge_free, rng, n_iters=16)
                return pts, target_idx
        return [], -1

    def _execute_deterministic_chain(self, q, mode, result):
        """Follows the deterministic policy across an ENTIRE contiguous run of non-skill
        modes (until the next skill mode or terminal), applies cross-mode robot shortcutting
        with pinned start/end endpoints so intermediate random seams are straightened out,
        and appends the verified collision-free trajectory."""
        import contextlib, io
        from . import shortcutting, shortcutting_new

        env = self.env
        q_cur = np.asarray(q, dtype=np.float64).copy()
        m_cur = mode
        raw_states: List[State] = [State(env.get_start_pos().from_flat(q_cur), m_cur)]
        visited_modes = set()
        end_mode = m_cur

        # 1. Roll out all consecutive deterministic modes until hitting a skill mode or terminal
        for _ in range(len(env.tasks) + 4):
            if env.done(env.get_start_pos().from_flat(q_cur), m_cur):
                end_mode = m_cur
                break
            if self.roadmap.mode_active_tasks(m_cur):
                end_mode = m_cur
                break
            if m_cur in visited_modes:
                result.failure = f"deterministic mode cycle at {m_cur.task_ids}"
                return q_cur, m_cur
            visited_modes.add(m_cur)

            _, node = self.mdp.evaluate_connection_cost(q_cur, m_cur, wide=True)
            if node < 0:
                # Continuous off-bin skill exit fallback: fast single-mode RRT-Connect local
                # bridge into the nearest finite-V deterministic roadmap node in m_cur!
                bridge_pts, node = self._bridge_into_det_mode(q_cur, m_cur)
                if node < 0:
                    result.failure = f"cannot enter mode {m_cur.task_ids} from the realized configuration"
                    return q_cur, m_cur
                for bp in bridge_pts[1:]:
                    if not np.allclose(raw_states[-1].q.state(), bp, atol=1e-9):
                        raw_states.append(State(env.get_start_pos().from_flat(bp), m_cur))
                    q_cur = bp.copy()

            chain = self.mdp.validated_chain(m_cur, node)
            nodes = self.mdp.det_nodes[m_cur]
            last_i = node
            for idx_n in chain:
                st_n = nodes[idx_n].state
                if not np.allclose(raw_states[-1].q.state(), st_n.q.state(), atol=1e-9):
                    raw_states.append(State(st_n.q, m_cur))
                q_cur = np.asarray(st_n.q.state(), dtype=np.float64).copy()
                last_i = idx_n

            child = self.mdp.det_exit[m_cur].get(last_i)
            if child is not None:
                q_exit = np.asarray(child.state.q.state(), dtype=np.float64).copy()
                if not np.allclose(raw_states[-1].q.state(), q_exit, atol=1e-9):
                    raw_states.append(State(env.get_start_pos().from_flat(q_exit), m_cur))
                m_next = child.state.mode
                # Doubled mode-switch state ONLY if continuing into another DET mode;
                # if m_next is a skill mode, keep raw_states ending cleanly at m_cur's exit!
                q_cur = q_exit
                end_mode = m_next
                if self.roadmap.mode_active_tasks(m_next):
                    break
                raw_states.append(State(env.get_start_pos().from_flat(q_exit), m_next))
                m_cur = m_next
            elif env.done(nodes[last_i].state.q, m_cur):
                end_mode = m_cur
                break
            else:
                result.failure = f"policy stalled inside mode {m_cur.task_ids}"
                return q_cur, m_cur

        # 2. Cross-mode robot shortcutting across the entire contiguous deterministic stretch
        #    (start q and final q_cur entering the next skill/terminal remain strictly pinned!)
        chosen_states = raw_states
        if self.shortcut_iters > 0 and len(raw_states) >= 3:
            try:
                import time as _time
                with contextlib.redirect_stdout(io.StringIO()):
                    sc, _ = shortcutting_new.robot_mode_shortcut(
                        env,
                        raw_states,
                        max_iter=int(self.shortcut_iters),
                        resolution=env.collision_resolution,
                        tolerance=env.collision_tolerance,
                        interpolation_resolution=0.1,
                        deadline=_time.time() + 0.25,
                        verbose=False,
                    )
                    sc = shortcutting.remove_interpolated_nodes(sc, tolerance=1e-5)
                # Verify exact endpoints & every intermediate mode transition stayed valid
                if (
                    len(sc) >= 2
                    and np.allclose(sc[0].q.state(), raw_states[0].q.state(), atol=1e-6)
                    and np.allclose(sc[-1].q.state(), raw_states[-1].q.state(), atol=1e-6)
                ):
                    ok_sc = True
                    for k in range(len(sc) - 1):
                        if sc[k].mode != sc[k + 1].mode:
                            if not (
                                env.is_transition(sc[k].q, sc[k].mode)
                                and env.is_collision_free(sc[k].q, sc[k + 1].mode)
                            ):
                                ok_sc = False
                                break
                    if ok_sc:
                        chosen_states = sc
            except Exception:
                chosen_states = raw_states

        # 3. Emit the smoothed trajectory into result.path with clean mode-switch markers
        q_run = np.asarray(q, dtype=np.float64).copy()
        for k in range(1, len(chosen_states)):
            prev_st = chosen_states[k - 1]
            cur_st = chosen_states[k]
            q_tgt = np.asarray(cur_st.q.state(), dtype=np.float64)
            if cur_st.mode != prev_st.mode:
                if not np.allclose(q_run, q_tgt, atol=1e-6):
                    self._append_interpolated_states(q_tgt, prev_st.mode, result, interpolate_from=q_run)
                    q_run = q_tgt.copy()
                result.path.append(State(env.get_start_pos().from_flat(q_run), cur_st.mode))
            else:
                self._append_interpolated_states(q_tgt, cur_st.mode, result, interpolate_from=q_run)
                q_run = q_tgt.copy()

        # If the stretch ended by entering a skill mode, emit its initial state marker
        if end_mode != chosen_states[-1].mode:
            result.path.append(State(env.get_start_pos().from_flat(q_run), end_mode))

        return q_run, end_mode

    def _execute_deterministic_mode(self, q, mode, result):
        """
        Follows the deterministic policy across one non-skill mode, shortcutting the chain before
        driving it
        """
        env = self.env
        _, node = self.mdp.evaluate_connection_cost(q, mode, wide=True)
        if node < 0:
            result.failure = f"cannot enter mode {mode.task_ids} from the realized configuration"
            return q, mode

        chain = self.mdp.validated_chain(mode, node)
        nodes = self.mdp.det_nodes[mode]
        mode_states = [State(env.get_start_pos().from_flat(q), mode)]
        last_i = node
        for i in chain:
            mode_states.append(nodes[i].state)
            last_i = i

        for s in mode_states[1:]:
            q_target = np.asarray(s.q.state(), dtype=np.float64)
            self._append_interpolated_states(q_target, mode, result, interpolate_from=q)
            q = q_target

        child = self.mdp.det_exit[mode].get(last_i)
        if child is not None:
            q_target = np.asarray(child.state.q.state(), dtype=np.float64)
            self._append_interpolated_states(q_target, mode, result, interpolate_from=q)
            mode = child.state.mode

            result.path.append(State(env.get_start_pos().from_flat(q_target), mode))
            q = q_target
        elif not env.done(nodes[last_i].state.q, mode):
            result.failure = f"policy stalled inside mode {mode.task_ids}"

        return q, mode
