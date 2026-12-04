"""Goal-spanning focus sampling and orphan-root bridging for discrete GoalSet tasks.

Preserves probabilistic completeness and asymptotic optimality:
- Focus sampling only claims a bounded fraction ``focus_prob < 1`` of post-solution
  samples (and drops to 0 when no alternative goal can beat the incumbent's bound or
  actual arm segment length), keeping full informed/uniform support over the state space.
- Orphan-root bridging only inserts collision-checked, exact-cost edges into the RRT*
  trees (and optionally polishes a candidate via ``robot_mode_shortcut`` + ``tree_extension``
  only when it strictly lowers the incumbent cost).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from multi_robot_multi_goal_planning.planners.shortcutting import (
    remove_interpolated_nodes,
    robot_mode_shortcut,
)
from multi_robot_multi_goal_planning.problems.core.goals import GoalSet
from multi_robot_multi_goal_planning.problems.planning_env import Mode, State
from multi_robot_multi_goal_planning.problems.util import interpolate_path, path_cost


def _extract_transitions(path: List[State]) -> List[Tuple[int, int, int]]:
    """Return list of (state_idx, robot_idx, finished_task_id) at mode switches."""
    out: List[Tuple[int, int, int]] = []
    for i in range(len(path) - 1):
        ma, mb = path[i].mode, path[i + 1].mode
        if ma == mb:
            continue
        for r_idx, (ta, tb) in enumerate(zip(ma.task_ids, mb.task_ids)):
            if ta != tb:
                out.append((i, r_idx, int(ta)))
    return out


class GoalSetFocusController:
    """Manages post-solution alternative-goal focus episodes and orphan-root bridging."""

    def __init__(self, planner: Any) -> None:
        self.planner = planner
        self.env = planner.env
        self.gsb = planner.goal_set_bounds
        cfg = planner.config
        self.focus_prob: float = float(cfg.goal_set_focus_prob)
        self.focus_len: int = int(cfg.goal_set_focus_len)
        self.focus_sigma: float = float(cfg.goal_set_focus_sigma)
        self.focus_trans_prob: float = float(cfg.goal_set_focus_trans_prob)
        self.orphan_bridge: bool = bool(cfg.goal_set_orphan_bridge)
        self.bridge_polish: int = int(cfg.goal_set_bridge_polish)

        self._geom = getattr(self.env.cost, "joint_norm_geometry", None)
        self._is_euclid = bool(self._geom is not None and self._geom.metric == "euclidean")
        self._robot_idx = {r: np.asarray(self.env.robot_idx[r], dtype=int) for r in self.env.robots}

        self._goalsets: Dict[int, List[NDArray]] = {}
        self._single_robot_tasks: Dict[int, int] = {}
        coupled_roots = set(self.gsb._coupled_followers) if self.gsb is not None else set()
        for k, task in enumerate(getattr(self.env, "tasks", ())):
            if isinstance(task.goal, GoalSet) and len(task.goal.goals) > 1:
                self._goalsets[k] = [
                    np.asarray(g, dtype=np.float64).reshape(-1) for g in task.goal.goals
                ]
                if len(task.robots) == 1 and k not in coupled_roots:
                    self._single_robot_tasks[k] = self.env.robots.index(task.robots[0])

        self._focus: Optional[Dict[str, Any]] = None
        self._tries: Dict[Tuple[int, int], int] = {}
        self._bridged_for_path: Dict[Tuple[int, int], int] = {}
        self._inc_cache_id: int = -1
        self._inc_asg: Dict[int, int] = {}
        self._inc_trans: List[Tuple[int, int, int]] = []

    def enabled(self) -> bool:
        return bool(self._single_robot_tasks) and (
            self.focus_prob > 0.0 or self.orphan_bridge
        )

    def _dist(self, a: NDArray, b: NDArray) -> float:
        diff = a - b
        if self._is_euclid:
            return float(np.sqrt(np.dot(diff, diff)))
        return float(np.max(np.abs(diff)))

    def _incumbent_info(self, path: List[State]) -> Tuple[List[Tuple[int, int, int]], Dict[int, int]]:
        pid = id(path)
        if pid == self._inc_cache_id:
            return self._inc_trans, self._inc_asg
        trans = _extract_transitions(path)
        asg: Dict[int, int] = {}
        for i_t, _, tid in trans:
            if tid in asg or tid not in self._goalsets:
                continue
            task = self.env.tasks[tid]
            idx = np.concatenate([self._robot_idx[r] for r in task.robots])
            q_part = path[i_t].q.state()[idx]
            dists = [float(np.max(np.abs(q_part - g))) for g in self._goalsets[tid]]
            asg[tid] = int(np.argmin(dists))
        self._inc_cache_id = pid
        self._inc_trans = trans
        self._inc_asg = asg
        return trans, asg

    def on_new_incumbent(self, path: List[State]) -> None:
        if not path or self._focus is None:
            return
        _, asg = self._incumbent_info(path)
        if asg.get(self._focus["task"]) == self._focus["goal_idx"]:
            self._focus = None

    def _build_guide(
        self, path: List[State], tid: int, g_new: NDArray
    ) -> Optional[Dict[str, Any]]:
        trans, _ = self._incumbent_info(path)
        hit = [(i, ri) for (i, ri, tt) in trans if tt == tid]
        if not hit:
            return None
        i_t, r_idx = hit[0]
        prev = [i for (i, ri, _) in trans if ri == r_idx and i < i_t]
        nxt = [i for (i, ri, _) in trans if ri == r_idx and i > i_t]
        p = prev[-1] + 1 if prev else 0
        e = nxt[0] if nxt else len(path) - 1
        idx = self._robot_idx[self.env.robots[r_idx]]
        seg = interpolate_path(path[p : e + 1], 0.35)
        q_t = path[i_t].q.state()
        jt = next(
            (
                j
                for j in range(len(seg) - 1)
                if seg[j].mode != seg[j + 1].mode
                and float(np.max(np.abs(seg[j].q.state() - q_t))) < 1e-10
            ),
            None,
        )
        if jt is None:
            return None
        q_p = seg[0].q.state()[idx]
        q_e = seg[-1].q.state()[idx]
        last = len(seg) - 1
        states: List[State] = []
        for k, st in enumerate(seg):
            q = st.q.state().copy()
            if k <= jt:
                s = 1.0 if jt == 0 else k / jt
                q[idx] = q_p + s * (g_new - q_p)
            else:
                denom = max(1, last - (jt + 1))
                s = (k - (jt + 1)) / denom
                q[idx] = g_new + s * (q_e - g_new)
            states.append(State(st.q.from_flat(q), st.mode))
        return dict(states=states, jt=jt, idx=idx, p=p, e=e, i_t=i_t, r_idx=r_idx)

    def _start_episode(self, path: List[State]) -> bool:
        trans, asg = self._incumbent_info(path)
        cands = [(i, ri, tid) for (i, ri, tid) in trans if tid in self._single_robot_tasks]
        if not cands:
            return False

        use_cpb = self.gsb is not None and self.gsb.seq is not None
        c0 = self.gsb.cpb(asg) if use_cpb else 0.0
        opts: List[Tuple[int, int, float]] = []

        for i_t, r_idx, tid in cands:
            cur_j = asg.get(tid, 0)
            goals = self._goalsets[tid]
            idx = self._robot_idx[self.env.robots[r_idx]]
            prev = [i for (i, ri, _) in trans if ri == r_idx and i < i_t]
            nxt = [i for (i, ri, _) in trans if ri == r_idx and i > i_t]
            p = prev[-1] + 1 if prev else 0
            e = nxt[0] if nxt else len(path) - 1

            # Actual incumbent robot travel length across [p..e]
            inc_len = 0.0
            for m in range(p, e):
                inc_len += self._dist(path[m].q.state()[idx], path[m + 1].q.state()[idx])
            q_p = path[p].q.state()[idx]
            q_e = path[e].q.state()[idx]

            for j, g_vec in enumerate(goals):
                if j == cur_j:
                    continue
                alt_lb = self._dist(q_p, g_vec) + self._dist(g_vec, q_e)
                s_act = max(0.0, inc_len - alt_lb)
                s_cpb = 0.0
                if use_cpb:
                    s_cpb = max(0.0, c0 - self.gsb.cpb({**asg, tid: j}))
                # Combine CPB reduction (global makespan) + actual segment savings (obstacle detours!)
                raw_score = s_cpb + 0.35 * s_act
                if raw_score > 1e-3:
                    w = raw_score / (1.0 + self._tries.get((tid, j), 0))
                    opts.append((tid, j, w))

        if not opts:
            return False
        weights = np.asarray([o[2] for o in opts], dtype=np.float64)
        pick = opts[int(np.random.choice(len(opts), p=weights / np.sum(weights)))]
        tid, j = pick[0], pick[1]
        self._tries[(tid, j)] = self._tries.get((tid, j), 0) + 1
        guide = self._build_guide(path, tid, self._goalsets[tid][j])
        if guide is None:
            return False
        self._focus = dict(
            task=tid,
            goal_idx=j,
            left=self.focus_len,
            path_id=id(path),
            guide=guide,
        )
        return True

    def maybe_sample_focus_state(self) -> Optional[State]:
        """Return a goal-spanning focus sample with probability ``focus_prob``, else None."""
        if self.focus_prob <= 0.0 or not self.planner.operation.init_sol:
            return None
        if np.random.random() >= self.focus_prob:
            return None
        path = self.planner.operation.path_shortcutting
        if not path:
            return None

        f = self._focus
        if f is not None and f["left"] <= 0:
            self._focus = None
            f = None
        if f is None:
            if not self._start_episode(path):
                return None
            f = self._focus
        if f["path_id"] != id(path):
            _, asg = self._incumbent_info(path)
            if asg.get(f["task"]) == f["goal_idx"]:
                self._focus = None
                return None
            g = self._build_guide(path, f["task"], self._goalsets[f["task"]][f["goal_idx"]])
            if g is None:
                self._focus = None
                return None
            f["guide"] = g
            f["path_id"] = id(path)

        f["left"] -= 1
        G = f["guide"]
        if np.random.random() < self.focus_trans_prob:
            st = G["states"][G["jt"]]
            return State(st.q, st.mode)
        st = G["states"][int(np.random.randint(len(G["states"])))]
        q = st.q.state().copy()
        idx = G["idx"]
        q[idx] = np.clip(
            q[idx] + np.random.normal(0.0, self.focus_sigma, len(idx)),
            self.env.limits[0, idx],
            self.env.limits[1, idx],
        )
        return State(st.q.from_flat(q), st.mode)

    def maybe_bridge_orphan_root(
        self, mode: Mode, n_trans: Any, next_mode: Mode
    ) -> None:
        """Bridge a newly-added alternative-goal transition node across the next-mode chasm.

        Only runs when ``n_trans`` is an orphan root in ``next_mode`` (0 children in
        ``next_mode``), uses a GoalSet alternative differing from the incumbent, and passes
        the admissible remaining-cost lower bound ``n_trans.cost + h < c_best``.
        """
        if (
            not self.orphan_bridge
            or not self.planner.operation.init_sol
            or self.planner.has_path_constraints
        ):
            return
        if not np.isfinite(n_trans.cost) or n_trans.cost >= self.planner.operation.cost:
            return

        # Identify finished single-robot GoalSet task
        done = [
            int(ta)
            for ta, tb in zip(mode.task_ids, next_mode.task_ids)
            if ta != tb
        ]
        if len(done) != 1 or done[0] not in self._single_robot_tasks:
            return
        tid = done[0]
        r_idx = self._single_robot_tasks[tid]
        idx = self._robot_idx[self.env.robots[r_idx]]
        q_part = n_trans.state.q.state()[idx]
        g_idx = int(np.argmin([float(np.max(np.abs(q_part - g))) for g in self._goalsets[tid]]))

        path = self.planner.operation.path_shortcutting
        if not path:
            return
        trans, asg = self._incumbent_info(path)
        if asg.get(tid) == g_idx:
            return

        # Admissible pruning check: skip if n_trans cannot possibly beat incumbent
        h_arr = self.planner._remaining_cost_lb_batch(
            n_trans.state.q.state()[None, :], next_mode
        )
        if h_arr is not None and n_trans.cost + float(h_arr[0]) >= self.planner.operation.cost:
            return

        # Rate-limit: at most once per (tid, g_idx) per incumbent path
        key = (tid, g_idx)
        if self._bridged_for_path.get(key) == id(path):
            return
        self._bridged_for_path[key] = id(path)

        # Find matching transition & robot's next transition on incumbent
        hit = [i for (i, ri, tt) in trans if tt == tid and ri == r_idx]
        if not hit:
            return
        i_t = hit[0]
        nxt = [i for (i, ri, _) in trans if ri == r_idx and i > i_t]
        e = nxt[0] if nxt else len(path) - 1
        if i_t + 1 >= len(path):
            return

        # Construct straight-rerouted suffix for robot r_idx from n_trans to path[e],
        # holding interpolation progress constant across duplicate mode-switch states.
        stretch = interpolate_path(path[i_t + 1 : e + 1], 0.4)
        if len(stretch) < 2:
            return
        g_new = n_trans.state.q.state()[idx]
        q_e = stretch[-1].q.state()[idx]
        progress = [0]
        for k in range(1, len(stretch)):
            step = 0 if stretch[k].mode != stretch[k - 1].mode else 1
            progress.append(progress[-1] + step)
        total_steps = max(1, progress[-1])
        suf: List[State] = [State(n_trans.state.q, next_mode)]
        for k in range(1, len(stretch)):
            q = stretch[k].q.state().copy()
            q[idx] = g_new + (progress[k] / total_steps) * (q_e - g_new)
            suf.append(State(stretch[k].q.from_flat(q), stretch[k].mode))

        # Check suffix collision-freedom and insert valid prefix directly into the RRT* trees
        from multi_robot_multi_goal_planning.planners.rrtstar_base import Node

        cur_node = n_trans
        cur_mode = next_mode
        all_valid = True
        for st in suf[1:]:
            if self.planner._planning_expired():
                all_valid = False
                break
            m = st.mode
            if m not in self.planner.trees:
                all_valid = False
                break
            if m != cur_mode:
                # Duplicate mode-switch state: same q, switch mode on cur_node
                if not (
                    self.planner._collision_free(cur_node.state.q, m)
                    and self.env.is_transition(cur_node.state.q, cur_mode)
                ):
                    all_valid = False
                    break
                self.planner.mark_node_as_transition(cur_mode, cur_node)
                self.planner.trees[m].add_transition_node_as_start_node(cur_node)
                cur_mode = m
                if float(np.max(np.abs(st.q.state() - cur_node.state.q.state()))) < 1e-12:
                    continue
            if not (
                self.planner._check_config_cf(st.q, m)
                and self.planner._check_edge_cf(cur_node.state.q, st.q, m)
            ):
                all_valid = False
                break
            edge_cost = float(self.env.cost.edge_cost(cur_node.state, st))
            n_new = Node(st, self.planner.operation)
            n_new.parent = cur_node
            n_new.cost_to_parent = edge_cost
            cur_node.children.append(n_new)
            tree_obj = self.planner.trees[m]
            sub = "A" if getattr(tree_obj, "order", 1) == 1 else "B"
            tree_obj.add_node(n_new, sub)
            self.planner.operation.costs = tree_obj.ensure_capacity(
                self.planner.operation.costs, n_new.id
            )
            n_new.cost = cur_node.cost + edge_cost
            cur_node = n_new

        if not all_valid:
            return

        if self.env.is_transition(cur_node.state.q, cur_mode) or self.env.done(
            cur_node.state.q, cur_mode
        ):
            self.planner.mark_node_as_transition(cur_mode, cur_node)

        # Rewire at the bridge endpoint in cur_mode
        tree_obj = self.planner.trees[cur_mode]
        sub = "A" if getattr(tree_obj, "order", 1) == 1 else "B"
        ids = tree_obj.get_node_ids_subtree(sub)
        pos = np.flatnonzero(ids == cur_node.id)
        if len(pos) > 0 and len(ids) > 1:
            N_near_batch, n_near_costs, node_indices = self.planner.near(
                cur_mode, cur_node, int(pos[0]), tree=sub
            )
            batch_cost = self.env.cost.batch_edge_cost(cur_node.state.q, N_near_batch)
            if self.planner.rewire(
                cur_mode,
                node_indices,
                cur_node,
                batch_cost,
                n_near_costs,
                sub,
                near_batch=N_near_batch,
            ):
                self.planner.update_cost(cur_mode, cur_node)

        # Optional local stretch polish (strictly collision-checked, adopted only if < incumbent)
        if self.bridge_polish > 0 and not self.planner._planning_expired():
            # Build full candidate: tree prefix start -> n_trans + suf + incumbent[e+1:]
            pre: List[State] = []
            node = n_trans
            while node is not None:
                pre.append(node.state)
                if node.parent is not None and node.parent.state.mode != node.state.mode:
                    pre.append(State(node.parent.state.q, node.state.mode))
                node = node.parent
            pre.reverse()
            if not pre or pre[0].mode != self.env.start_mode:
                return
            cand = pre + suf + list(path[e + 1 :])
            pol, _ = robot_mode_shortcut(
                self.env,
                cand,
                self.bridge_polish,
                run_choice="tree_compatible",
                should_stop=self.planner._planning_expired,
                interpolation_resolution=0.5,
                resolution=self.env.collision_resolution,
                tolerance=self.env.collision_tolerance,
            )
            c_pol = float(path_cost(pol, self.env.cost))
            if c_pol < self.planner.operation.cost - 1e-9:
                final = (
                    remove_interpolated_nodes(pol)
                    if self.planner.config.remove_redundant_nodes
                    else pol
                )
                self.planner.update_results_tracking(c_pol, final)
                self.planner.tree_extension(final)
