"""Goal-spanning focus sampling and symmetric/orphan-root bridging for discrete GoalSet tasks.

Preserves probabilistic completeness and asymptotic optimality:
- Focus sampling only claims a bounded fraction ``focus_prob < 1`` of post-solution
  samples (and drops to 0 when no alternative goal can beat the incumbent's bound or
  actual arm segment length), keeping full informed/uniform support over the state space.
- Symmetric prefix+suffix reroute probes and orphan-root bridging only insert
  collision-checked, exact-cost paths/edges into the RRT* trees (and adopt a candidate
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
from multi_robot_multi_goal_planning.problems.core.goals import ConditionalGoal, GoalSet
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


def _knots_value(pos: float, knots: List[Tuple[float, NDArray]]) -> NDArray:
    for (k0, v0), (k1, v1) in zip(knots, knots[1:]):
        if k0 <= pos <= k1:
            return v0 if k1 <= k0 else v0 + ((pos - k0) / (k1 - k0)) * (v1 - v0)
    return knots[-1][1]


class GoalSetFocusController:
    """Manages post-solution alternative-goal switching (direct+via-home bridge + corridor focus)."""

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
        self._home_q = self.env.get_start_pos().state().astype(np.float64, copy=False)

        self._goalsets: Dict[int, List[NDArray]] = {}
        self._single_robot_tasks: Dict[int, int] = {}
        self._coupled_followers: Dict[int, List[Tuple[int, List[int]]]] = (
            dict(self.gsb._coupled_followers) if self.gsb is not None else {}
        )
        for k, task in enumerate(getattr(self.env, "tasks", ())):
            if isinstance(task.goal, GoalSet) and len(task.goal.goals) > 1:
                self._goalsets[k] = [
                    np.asarray(g, dtype=np.float64).reshape(-1) for g in task.goal.goals
                ]
                if len(task.robots) == 1:
                    self._single_robot_tasks[k] = self.env.robots.index(task.robots[0])
            elif isinstance(task.goal, ConditionalGoal) and len(task.goal.goals) > 1:
                self._goalsets[k] = [
                    np.asarray(g, dtype=np.float64).reshape(-1) for g in task.goal.goals
                ]

        self._focus: Optional[Dict[str, Any]] = None
        self._tries: Dict[Tuple[int, int], int] = {}
        self._bridged_for_path: Dict[Tuple[int, int], int] = {}
        self._probed_for_path: Dict[Tuple[int, int], int] = {}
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

    def _chain_span(
        self, path: List[State], trans: List[Tuple[int, int, int]], tid: int, r_idx: int
    ) -> Optional[Tuple[int, int, List[Tuple[int, int]]]]:
        """Return (p, e, [(i_t0, tid), (i_t1, f1), ...]) spanning task ``tid`` and any coupled followers."""
        followers = self._coupled_followers.get(tid, ())
        chain_tids = [tid] + [kf for kf, _ in followers]
        hits: List[Tuple[int, int]] = []
        for tk in chain_tids:
            found = [i for (i, ri, tt) in trans if tt == tk and ri == r_idx]
            if not found:
                return None
            hits.append((found[0], tk))
        i_first = hits[0][0]
        i_last = hits[-1][0]
        prev = [i for (i, ri, _) in trans if ri == r_idx and i < i_first]
        nxt = [i for (i, ri, _) in trans if ri == r_idx and i > i_last]
        p = prev[-1] + 1 if prev else 0
        e = nxt[0] if nxt else len(path) - 1
        return p, e, hits

    def _chain_goals(self, tid: int, j: int) -> List[NDArray]:
        goals = [self._goalsets[tid][j]]
        for kf, cmap in self._coupled_followers.get(tid, ()):
            goals.append(self._goalsets[kf][cmap[j]])
        return goals

    def _reroute_segment(
        self,
        path: List[State],
        p: int,
        e: int,
        hits: List[Tuple[int, int]],
        r_idx: int,
        chain_goals: List[NDArray],
        via_in: bool = False,
        via_out: bool = False,
    ) -> Optional[Tuple[List[State], int]]:
        """Piecewise-linear reroute of robot ``r_idx`` on ``path[p..e]`` through ``chain_goals``.

        Holds progress constant across duplicate mode-switch states and rebuilds modes via
        ``env.get_next_modes`` when ``ConditionalGoal`` tasks are present so mode hashes and
        scenegraphs remain exact. Returns ``(new_seg, first_jt)`` or None on failure.
        """
        idx = self._robot_idx[self.env.robots[r_idx]]
        seg = interpolate_path(path[p : e + 1], 0.35)
        if len(seg) < 2:
            return None

        # Locate transition indices in densified seg matching each hit
        jts: List[int] = []
        search_from = 0
        for i_h, _ in hits:
            q_h = path[i_h].q.state()
            m_h = path[i_h].mode
            found_jt = None
            for k in range(search_from, len(seg) - 1):
                if (
                    seg[k].mode == m_h
                    and seg[k + 1].mode != m_h
                    and float(np.max(np.abs(seg[k].q.state() - q_h))) < 1e-10
                ):
                    found_jt = k
                    break
            if found_jt is None:
                return None
            jts.append(found_jt)
            search_from = found_jt + 1

        # Monotone step counter that stays constant across duplicate mode-switch pairs
        prog = [0.0]
        for k in range(1, len(seg)):
            step = 0.0 if seg[k].mode != seg[k - 1].mode else 1.0
            prog.append(prog[-1] + step)

        q_p = seg[0].q.state()[idx]
        q_e = seg[-1].q.state()[idx]
        home_r = self._home_q[idx]

        # Build piecewise knot schedule over `prog`
        knots: List[Tuple[float, NDArray]] = [(prog[0], q_p)]
        if via_in and prog[jts[0]] - prog[0] >= 2.0:
            knots.append((0.5 * (prog[0] + prog[jts[0]]), home_r))
        for jt_k, g_k in zip(jts, chain_goals):
            knots.append((prog[jt_k], g_k))
        if via_out and prog[-1] - prog[jts[-1]] >= 2.0:
            knots.append((0.5 * (prog[jts[-1]] + prog[-1]), home_r))
        knots.append((prog[-1], q_e))

        has_coupled = len(hits) > 1
        out: List[State] = []
        cur_mode = seg[0].mode
        for k, st in enumerate(seg):
            q = st.q.state().copy()
            q[idx] = _knots_value(prog[k], knots)
            cfg = st.q.from_flat(q)
            if k > 0 and st.mode != seg[k - 1].mode:
                if has_coupled:
                    # Recompute exact mode (preserving ConditionalGoal branch hash & updated sg)
                    prev_q = out[-1].q
                    if not self.env.is_transition(prev_q, cur_mode):
                        return None
                    next_modes = self.env.get_next_modes(prev_q, cur_mode)
                    if not next_modes:
                        return None
                    target_ids = tuple(st.mode.task_ids)
                    matched = next(
                        (m for m in next_modes if tuple(m.task_ids) == target_ids),
                        next_modes[0],
                    )
                    cur_mode = matched
                else:
                    cur_mode = st.mode
            out.append(State(cfg, cur_mode))

        # Ensure trailing suffix modes match if a coupled triplet changed mode identity
        if has_coupled and out[-1].mode != path[e].mode:
            return None
        return out, jts[0]

    def _validate_segment(self, seg: List[State]) -> bool:
        for st in seg:
            if not self.planner._check_config_cf(st.q, st.mode):
                return False
        for l, r in zip(seg, seg[1:]):
            if l.mode != r.mode:
                if not (
                    self.planner._collision_free(l.q, r.mode)
                    and self.env.is_transition(l.q, l.mode)
                ):
                    return False
            elif not self.planner._check_edge_cf(l.q, r.q, r.mode):
                return False
        return True

    def _try_direct_swap(
        self,
        path: List[State],
        p: int,
        e: int,
        hits: List[Tuple[int, int]],
        r_idx: int,
        tid: int,
        j: int,
    ) -> bool:
        """Fast collision-checked direct (or via-home) prefix+suffix reroute probe.

        If collision-free and (after optional local polish) strictly cheaper than the
        incumbent, adopts the new path and inserts it into the RRT* trees via
        ``tree_extension``. Returns True if adopted.
        """
        if self.planner.has_path_constraints:
            return False
        key = (tid, j)
        if self._probed_for_path.get(key) == id(path):
            return False
        self._probed_for_path[key] = id(path)

        chain_goals = self._chain_goals(tid, j)
        found_seg = None
        for via_in, via_out in ((False, False), (True, False), (False, True), (True, True)):
            if self.planner._planning_expired():
                return False
            res = self._reroute_segment(
                path, p, e, hits, r_idx, chain_goals, via_in=via_in, via_out=via_out
            )
            if res is None:
                continue
            seg_cand, _ = res
            if self._validate_segment(seg_cand):
                found_seg = seg_cand
                break
        if found_seg is None:
            return False

        # Stitch full candidate path and verify boundary connections
        cand = list(path[:p]) + found_seg + list(path[e + 1 :])
        if p > 0 and not self.planner._check_edge_cf(cand[p - 1].q, cand[p].q, cand[p].mode):
            return False
        end_idx = p + len(found_seg) - 1
        if end_idx + 1 < len(cand):
            if cand[end_idx].mode != cand[end_idx + 1].mode:
                if not (
                    self.planner._collision_free(cand[end_idx].q, cand[end_idx + 1].mode)
                    and self.env.is_transition(cand[end_idx].q, cand[end_idx].mode)
                ):
                    return False
            elif not self.planner._check_edge_cf(
                cand[end_idx].q, cand[end_idx + 1].q, cand[end_idx + 1].mode
            ):
                return False

        c_raw = float(path_cost(cand, self.env.cost))
        pol_path = cand
        c_best = c_raw
        if self.bridge_polish > 0 and not self.planner._planning_expired():
            # Polish ONLY the affected stretch [lo..hi] to keep runtime < 10 ms
            lo = max(0, p - 1)
            hi = min(len(cand), end_idx + 2)
            pol_seg, _ = robot_mode_shortcut(
                self.env,
                cand[lo:hi],
                self.bridge_polish,
                run_choice="tree_compatible",
                should_stop=self.planner._planning_expired,
                interpolation_resolution=0.5,
                resolution=self.env.collision_resolution,
                tolerance=self.env.collision_tolerance,
            )
            cand_pol = cand[:lo] + list(pol_seg) + cand[hi:]
            c_pol = float(path_cost(cand_pol, self.env.cost))
            if c_pol < c_best:
                pol_path = cand_pol
                c_best = c_pol

        if c_best < self.planner.operation.cost - 1e-9:
            final = (
                remove_interpolated_nodes(pol_path)
                if self.planner.config.remove_redundant_nodes
                else pol_path
            )
            # Ensure any newly-created ConditionalGoal branch modes exist in planner.trees
            tree_type = type(next(iter(self.planner.trees.values())))
            for st in final:
                if st.mode not in self.planner.trees:
                    self.planner.modes.append(st.mode)
                    self.planner._mode_entry_q[st.mode] = st.q
                    self.planner.add_tree(st.mode, tree_type)
                    if hasattr(self.planner.trees[st.mode], "connected"):
                        self.planner.trees[st.mode].connected = True
            self.planner.update_results_tracking(c_best, final)
            self.planner.tree_extension(final)
            return True
        return False

    def _build_guide(
        self, path: List[State], tid: int, j: int
    ) -> Optional[Dict[str, Any]]:
        trans, _ = self._incumbent_info(path)
        r_idx = self._single_robot_tasks.get(tid)
        if r_idx is None:
            return None
        span = self._chain_span(path, trans, tid, r_idx)
        if span is None:
            return None
        p, e, hits = span
        chain_goals = self._chain_goals(tid, j)
        res = self._reroute_segment(path, p, e, hits, r_idx, chain_goals)
        if res is None:
            return None
        states, jt = res
        idx = self._robot_idx[self.env.robots[r_idx]]
        return dict(states=states, jt=jt, idx=idx, p=p, e=e, hits=hits, r_idx=r_idx)

    def _start_episode(self, path: List[State]) -> bool:
        trans, asg = self._incumbent_info(path)
        cands = [(i, ri, tid) for (i, ri, tid) in trans if tid in self._single_robot_tasks]
        if not cands:
            return False

        use_cpb = self.gsb is not None and self.gsb.seq is not None
        c0 = self.gsb.cpb(asg) if use_cpb else 0.0
        opts: List[Tuple[int, int, int, int, int, List[Tuple[int, int]], float]] = []

        for _, r_idx, tid in cands:
            cur_j = asg.get(tid, 0)
            goals = self._goalsets[tid]
            span = self._chain_span(path, trans, tid, r_idx)
            if span is None:
                continue
            p, e, hits = span
            idx = self._robot_idx[self.env.robots[r_idx]]

            # Actual incumbent robot travel length across [p..e]
            inc_len = 0.0
            for m in range(p, e):
                inc_len += self._dist(path[m].q.state()[idx], path[m + 1].q.state()[idx])
            q_p = path[p].q.state()[idx]
            q_e = path[e].q.state()[idx]

            for j in range(len(goals)):
                if j == cur_j:
                    continue
                c_goals = self._chain_goals(tid, j)
                alt_lb = self._dist(q_p, c_goals[0])
                for a_g, b_g in zip(c_goals, c_goals[1:]):
                    alt_lb += self._dist(a_g, b_g)
                alt_lb += self._dist(c_goals[-1], q_e)
                s_act = max(0.0, inc_len - alt_lb)

                s_cpb = 0.0
                if use_cpb:
                    alt_asg = dict(asg)
                    alt_asg[tid] = j
                    for kf, cmap in self._coupled_followers.get(tid, ()):
                        alt_asg[kf] = cmap[j]
                    s_cpb = max(0.0, c0 - self.gsb.cpb(alt_asg))

                # Combine CPB reduction (global makespan) + actual segment savings (obstacle detours!)
                raw_score = s_cpb + 0.35 * s_act
                if raw_score > 1e-3:
                    w = raw_score / (1.0 + self._tries.get((tid, j), 0))
                    opts.append((tid, j, r_idx, p, e, hits, w))

        if not opts:
            return False
        weights = np.asarray([o[6] for o in opts], dtype=np.float64)
        pick = opts[int(np.random.choice(len(opts), p=weights / np.sum(weights)))]
        tid, j, r_idx, p, e, hits, _ = pick
        self._tries[(tid, j)] = self._tries.get((tid, j), 0) + 1

        # Fast symmetric direct + via-home prefix/suffix bridge probe first
        if self.orphan_bridge and self._try_direct_swap(path, p, e, hits, r_idx, tid, j):
            return False

        # Fall back to prefix-biased focus corridor sampling if direct+via-home collided
        if len(hits) > 1:
            return False
        guide = self._build_guide(path, tid, j)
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
            g = self._build_guide(path, f["task"], f["goal_idx"])
            if g is None:
                self._focus = None
                return None
            f["guide"] = g
            f["path_id"] = id(path)

        f["left"] -= 1
        G = f["guide"]
        jt = G["jt"]
        if np.random.random() < self.focus_trans_prob:
            st = G["states"][jt]
            return State(st.q, st.mode)
        # Bias 70% of corridor samples onto the incoming prefix [0..jt] so the tree reaches
        # g_new fast, letting maybe_bridge_orphan_root complete the suffix in one shot.
        if jt > 0 and np.random.random() < 0.7:
            k_pick = int(np.random.randint(0, jt + 1))
        else:
            k_pick = int(np.random.randint(len(G["states"])))
        st = G["states"][k_pick]
        q = st.q.state().copy()
        idx = G["idx"]
        q[idx] = np.clip(
            q[idx] + np.random.normal(0.0, self.focus_sigma, len(idx)),
            self.env.limits[0, idx],
            self.env.limits[1, idx],
        )
        mb = self.env.mode_sampling_bounds(st.mode)
        if mb is not None:
            q = np.clip(q, mb[0], mb[1])
        return State(st.q.from_flat(q), st.mode)

    def maybe_bridge_orphan_root(
        self, mode: Mode, n_trans: Any, next_mode: Mode
    ) -> None:
        """Bridge a newly-added alternative-goal transition node across the next-mode chasm."""
        if (
            not self.orphan_bridge
            or not self.planner.operation.init_sol
            or self.planner.has_path_constraints
        ):
            return
        if not np.isfinite(n_trans.cost) or n_trans.cost >= self.planner.operation.cost:
            return

        done = [
            int(ta)
            for ta, tb in zip(mode.task_ids, next_mode.task_ids)
            if ta != tb
        ]
        if len(done) != 1 or done[0] not in self._single_robot_tasks:
            return
        tid = done[0]
        if tid in self._coupled_followers:
            return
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

        h_arr = self.planner._remaining_cost_lb_batch(
            n_trans.state.q.state()[None, :], next_mode
        )
        if h_arr is not None and n_trans.cost + float(h_arr[0]) >= self.planner.operation.cost:
            return

        key = (tid, g_idx)
        if self._bridged_for_path.get(key) == id(path):
            return
        self._bridged_for_path[key] = id(path)

        hit = [i for (i, ri, tt) in trans if tt == tid and ri == r_idx]
        if not hit:
            return
        i_t = hit[0]
        nxt = [i for (i, ri, _) in trans if ri == r_idx and i > i_t]
        e = nxt[0] if nxt else len(path) - 1
        if i_t + 1 >= len(path):
            return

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

        if self.bridge_polish > 0 and not self.planner._planning_expired():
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
