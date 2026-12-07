import contextlib
import io
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from multi_robot_multi_goal_planning.problems.planning_env import Mode, State
from multi_robot_multi_goal_planning.problems.util import skill_edge_seconds

from . import shortcutting
from . import shortcutting_new
from .reactive_mdp import ReactiveMDP, ReactiveMDPConfig
from .rrt_skills import Node
from .rrt_skills_reactive import (
    ReactiveRoadmap,
    add_inactive_vertices,
    inactive_feasibility,
    sample_kernel_trajectory,
)

_MARGIN = 1e-3
_SHORTCUT_MAX_ITER = 220
_ABS_MARGIN = 1e-6
_COLD_SOLVE_DISCOUNT = 0.6

@dataclass
class PolicyShortcutConfig:
    enabled: bool = True
    n_iters: int = 12
    n_starts: int = 2
    n_rollouts: int = 2
    patience: int = 3
    do_det_modes: bool = True
    do_skill_modes: bool = True
    do_det_chains: bool = True
    do_skill_crossing_seams: bool = True
    do_full_rollout_xmode: bool = True
    full_rollout_xmode_rollouts: int = 2
    full_rollout_xmode_iters: int = 350
    chain_window: Optional[int] = None
    modes_per_round: Optional[int] = None
    chain_heads_per_round: Optional[int] = None
    seed: int = 0

def _copy_state(st: State, mode: Mode) -> State:
    q = np.asarray(st.q.state(), dtype=np.float64)
    return State(st.q.from_flat(q), mode)

def _edge_exists(a: Node, b: Node) -> bool:
    """
    The _add_roadmap_edge silently skips duplicates, so ask BEFORE calling it, otherwise a round that
    only re-asserts existing edges reports work it did not do, and `added` stops being a convergence
    signal
    """
    return any(nb is b for nb, _, _ in a.edges)

def _config_path_cost(env, qs: Sequence) -> float:
    """
    Cost of a configuration sequence measured EXACTLY as the roadmap measures it: the env's
    config_cost summed over consecutive pairs
    """
    return float(sum(env.config_cost(a, b) for a, b in zip(qs, qs[1:])))

def _sum_robot_length(env, states: Sequence[State]) -> float:
    """Total per-robot Euclidean path length (breaks ties for non-bottleneck arms under max cost)."""
    if len(states) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(states, states[1:]):
        for ri in range(len(env.robots)):
            total += float(np.linalg.norm(b.q[ri] - a.q[ri]))
    return total

def _leg_improved(env, old_states: Sequence[State], new_states: Sequence[State]) -> bool:
    """Lexicographic improvement check: accept if composite cost drops OR ties while
    total per-robot Euclidean path length strictly shrinks (eliminates idle-arm wandering)."""
    old_c = _leg_cost(env, old_states)
    new_c = _leg_cost(env, new_states)
    if new_c < old_c - _ABS_MARGIN:
        return True
    if new_c <= old_c + _ABS_MARGIN:
        return _sum_robot_length(env, new_states) < _sum_robot_length(env, old_states) - 1e-3
    return False

def _leg_cost(env, states: Sequence[State]) -> float:
    """
    Cost of one proposal, measured so that the two sides of an accept test are comparable. max +
    w*sum is NOT partition-invariant across a turn, and the two sides arrive partitioned
    differently: `shortcut` has been through robot_mode_shortcut's interpolate_path, the policy
    chain has not
    """
    collapsed = shortcutting.remove_interpolated_nodes(list(states), tolerance=1e-5)
    if getattr(env, "cost_model", "geometric") == "time":
        total = 0.0
        for a, b in zip(collapsed, collapsed[1:]):
            seconds = skill_edge_seconds(env, a, b)
            total += seconds * env.v_ref if seconds is not None else env.config_cost(a.q, b.q)
        return total
    return _config_path_cost(env, [s.q for s in collapsed])

def _path_is_collision_free(env, qs: Sequence, mode: Mode) -> bool:
    """Validate shortcut waypoints as well as the open intervals between them"""
    if not qs:
        return True
    if hasattr(env, "batch_is_collision_free"):
        q_arr = np.asarray([q.state() for q in qs], dtype=np.float64)
        if not bool(np.all(env.batch_is_collision_free(q_arr, mode))):
            return False
    elif not all(env.is_collision_free(q, mode) for q in qs):
        return False
    if len(qs) < 2:
        return True
    if hasattr(env, "batch_is_edge_collision_free"):
        edges = [(a, b, mode) for a, b in zip(qs, qs[1:])]
        return bool(np.all(env.batch_is_edge_collision_free(edges, include_endpoints=False)))
    return all(env.is_edge_collision_free(a, b, mode) for a, b in zip(qs, qs[1:]))

def _polyline_length(path: np.ndarray) -> float:
    if len(path) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))

def _rollout_starts(entries: List[int], n_available: int, n_starts: int, rng) -> List[int]:
    """Where this round's rollouts begin: the mode's known entries first, then uniform samples"""
    if n_available == 0:
        return []
    entries = list(dict.fromkeys(int(v) for v in entries))

    if len(entries) > n_starts:
        entries = [int(v) for v in rng.choice(entries, size=n_starts, replace=False)]
    extra = max(0, n_starts - len(entries))
    uniform = rng.integers(0, n_available, size=extra) if extra else []
    return list(dict.fromkeys(entries + [int(v) for v in uniform]))[:n_starts]

def _rotate_starts(roadmap: ReactiveRoadmap, key, starts: List[int], cap: Optional[int]) -> List[int]:
    """Rotate a capped set of shortcut starts across rounds"""
    if cap is None or len(starts) <= cap:
        return starts
    cursor = getattr(roadmap, "_shortcut_entry_cursor", None)
    if cursor is None:
        cursor = {}
        roadmap._shortcut_entry_cursor = cursor
    i0 = cursor.get(key, 0) % len(starts)
    out = [starts[(i0 + i) % len(starts)] for i in range(cap)]
    cursor[key] = (i0 + cap) % len(starts)
    return out

def _rotating_window(roadmap: ReactiveRoadmap, attr: str, items: List,
                     cap: Optional[int]) -> List:
    """Return a persistent round-robin window over ``items``"""
    if cap is None or len(items) <= cap:
        return items
    i0 = int(getattr(roadmap, attr, 0)) % len(items)
    out = [items[(i0 + i) % len(items)] for i in range(max(1, cap))]
    setattr(roadmap, attr, (i0 + len(out)) % len(items))
    return out

def _persistent_rng(roadmap: ReactiveRoadmap, attr: str, seed: int):
    """Keep a shortcut sampling stream alive across batched policy-loop calls"""
    rng = getattr(roadmap, attr, None)
    if rng is None:
        rng = np.random.default_rng(seed)
        setattr(roadmap, attr, rng)
    return rng

def policy_chain(mdp: ReactiveMDP, mode: Mode, start: int) -> List[int]:
    """
    Node indices along pi_det from `start` until the policy leaves the mode. This is the leg
    _execute_deterministic_mode drives
    """
    pi = mdp.pi_det[mode]
    chain, seen, i = [], set(), start
    while i >= 0 and i not in seen:
        seen.add(i)
        chain.append(i)
        i = int(pi[i])
    return chain

def det_entry_nodes(env, roadmap: ReactiveRoadmap, mdp: ReactiveMDP, mode: Mode) -> List[int]:
    """Roadmap nodes for the seam configurations this mode is entered at, plus the global start"""
    configs = [np.asarray(q, dtype=np.float64) for q in roadmap.get_mode_entry_configs(mode)]
    if mode == env.get_start_mode():
        configs.append(np.asarray(env.get_start_pos().state(), dtype=np.float64))

    out: List[int] = []
    for q in configs:
        _, node = mdp.evaluate_connection_cost(q, mode)
        if node >= 0 and node not in out:
            out.append(int(node))
    return out

def _interp_resolution(planner) -> float:
    """
    The build-time pass's working-path spacing, so the offline operator samples the same geometry
    RRTSkills._shortcut does
    """
    return float(getattr(planner.config, "shortcutting_interpolation_resolution", 0.1))

def shortcut_states(env, states: List[State],
                    interpolation_resolution: float = 0.1,
                    deadline: Optional[float] = None) -> List[State]:
    """Shortcut one policy leg using the fast batched shortcutter"""
    with contextlib.redirect_stdout(io.StringIO()):
        shortcut, _ = shortcutting_new.robot_mode_shortcut(
            env, states,
            max_iter=_SHORTCUT_MAX_ITER,
            resolution=env.collision_resolution,
            tolerance=env.collision_tolerance,
            interpolation_resolution=interpolation_resolution,
            deadline=deadline,
            verbose=False,
        )
        return shortcutting.remove_interpolated_nodes(shortcut, tolerance=1e-5)

def insert_chain(planner, mode: Mode, first: Node, last: Node,
                 states: Sequence[State]) -> int:
    """Inserts an accepted leg as first -> s1 -> ... -> sk -> last"""
    env = planner.env
    qs = [first.state.q] + [s.q for s in states[1:-1]] + [last.state.q]

    if not _path_is_collision_free(env, qs, mode):
        return 0

    subtree = planner.tree.subtrees[mode]
    prev, added = first, 0
    for st in states[1:-1]:
        node = Node(_copy_state(st, mode), parent=prev)
        node.cost_to_parent = env.config_cost(prev.state.q, node.state.q)
        node.cost = prev.cost + node.cost_to_parent
        prev.children.append(node)
        subtree.add_node(node)
        planner._roadmap_add_node(node, mode, is_skill=False)
        prev, added = node, added + 1

    if prev is not last and not _edge_exists(prev, last):
        planner._add_roadmap_edge(
            prev, last, env.config_cost(prev.state.q, last.state.q), kind="geometric")
        added += 1
    return added

def improve_det_mode(roadmap: ReactiveRoadmap, mdp: ReactiveMDP, mode: Mode,
                     cfg: PolicyShortcutConfig, rng, deadline: Optional[float] = None) -> int:
    """
    One round for a single non-skill mode. deadline: optional absolute time.time() after which the
    start loop stops
    """
    if mode not in mdp.V_det:
        return 0
    env, planner, nodes = roadmap.env, roadmap.planner, mdp.det_nodes[mode]
    entries = det_entry_nodes(env, roadmap, mdp, mode)
    reachable = np.nonzero(np.isfinite(mdp.V_det[mode]))[0]
    if len(reachable) == 0:
        return 0

    entries = list(dict.fromkeys(int(v) for v in entries))
    extra = max(0, cfg.n_starts - len(entries))
    uniform = rng.choice(reachable, size=min(extra, len(reachable)), replace=False)
    starts = list(dict.fromkeys(entries + [int(v) for v in uniform]))
    added = 0
    for start in starts:
        if deadline is not None and time.time() > deadline:
            break
        chain = policy_chain(mdp, mode, start)
        if len(chain) < 3:
            continue
        states = [nodes[i].state for i in chain]
        shortcut = shortcut_states(env, states, _interp_resolution(planner), deadline=deadline)
        if len(shortcut) < 2:
            continue

        if not _leg_improved(env, states, shortcut):
            continue

        added += insert_chain(planner, mode, nodes[chain[0]], nodes[chain[-1]], shortcut)
    return added

def det_chain_heads(roadmap: ReactiveRoadmap, mdp: ReactiveMDP) -> List[Mode]:
    """
    Maximal on-policy deterministic chain heads: modes inside the active policy envelope
    that have a det -> det transition leaving them and are NOT themselves preceded by
    another on-policy det mode (i.e. start mode + every det mode right after a skill exit).
    Falls back to all det -> det sources when start V is infinite.
    """
    skill = set(roadmap.skill_modes)
    envelope = (
        set(mdp.policy_reachable_modes())
        if np.isfinite(mdp.get_start_cost_to_go())
        else set(mdp.V_det.keys())
    )
    det_sources = set()
    det_targets = set()
    for src, dst in roadmap.seams:
        if src in skill or dst in skill:
            continue
        if src in mdp.V_det and dst in mdp.V_det:
            if src in envelope and dst in envelope:
                det_sources.add(src)
                det_targets.add(dst)
    # Prefer maximal heads (entered from start or from a skill mode)
    maximal = [m for m in roadmap.modes if m in det_sources and m not in det_targets]
    if maximal:
        return maximal
    # Fallback: preserve deterministic order over all on-policy det sources
    return [m for m in roadmap.modes if m in det_sources]

class ChainRollout:
    """One forward rollout of pi_det across a run of deterministic modes"""
    __slots__ = ("states", "first", "last", "seams")

    def __init__(self, states: List[State], first: Node, last: Node,
                 seams: List[Tuple[Node, Node]]):
        self.states, self.first, self.last, self.seams = states, first, last, seams

def policy_rollout_chain(mdp: ReactiveMDP, skill_modes, mode: Mode, start: int,
                         window: Optional[int] = 2) -> Optional[ChainRollout]:
    """
    Walks pi_det from `start`, crossing every seam the POLICY chooses until it would leave the
    deterministic world or the window is full
    """
    states: List[State] = []
    seams: List[Tuple[Node, Node]] = []
    node_idx, first_node, last_node = start, None, None
    visited_modes = set()

    while True:
        nodes, pi = mdp.det_nodes[mode], mdp.pi_det[mode]
        if not (0 <= node_idx < len(nodes)):
            return None
        visited_modes.add(mode)

        i, last_i, seen = node_idx, node_idx, set()
        while i >= 0 and i not in seen:
            seen.add(i)
            states.append(nodes[i].state)
            last_i = i
            i = int(pi[i])
        if first_node is None:
            first_node = nodes[node_idx]
        last_node = nodes[last_i]

        if window is not None and len(visited_modes) >= window:
            break
        child = mdp.det_exit[mode].get(last_i)
        if child is None:
            break
        nxt_mode = child.state.mode

        if (nxt_mode in skill_modes or nxt_mode not in mdp.V_det
                or nxt_mode in visited_modes):
            break
        nxt = mdp.det_pos[nxt_mode].get(id(child))
        if nxt is None:
            break
        states.append(child.state)
        seams.append((nodes[last_i], child))
        mode, node_idx, last_node = nxt_mode, nxt, child

    if first_node is None or last_node is None or len(states) < 3:
        return None
    return ChainRollout(states, first_node, last_node, seams)

def split_on_mode_change(states: Sequence[State]) -> List[List[State]]:
    """
    Contiguous runs of equal mode. With the doubled seam convention every run after the first begins
    with its own copy of the seam configuration, so the runs tile the trajectory and each one is a
    complete leg through a single mode
    """
    legs: List[List[State]] = []
    for st in states:
        if legs and legs[-1][0].mode == st.mode:
            legs[-1].append(st)
        else:
            legs.append([st])
    return legs

def insert_chain_open(planner, mode: Mode, first: Node,
                      states: Sequence[State]) -> Tuple[int, Optional[Node]]:
    """
    insert_chain with the LAST waypoint materialised as a real node instead of being merged into a
    pinned endpoint
    """
    env = planner.env
    qs = [first.state.q] + [s.q for s in states[1:]]
    if not _path_is_collision_free(env, qs, mode):
        return 0, None

    subtree = planner.tree.subtrees[mode]
    prev, added = first, 0
    for st in states[1:]:
        node = Node(_copy_state(st, mode), parent=prev)
        node.cost_to_parent = env.config_cost(prev.state.q, node.state.q)
        node.cost = prev.cost + node.cost_to_parent
        prev.children.append(node)
        subtree.add_node(node)
        planner._roadmap_add_node(node, mode, is_skill=False)
        prev, added = node, added + 1
    return added, prev

def synthesize_seam(planner, exit_node: Node, mode_next: Mode) -> Optional[Node]:
    """Hangs a transition twin in `mode_next` off a freshly created exit node. Returns the twin"""
    env = planner.env
    q = exit_node.state.q
    if not env.is_collision_free(q, mode_next):
        return None

    seed = Node(State(q.from_flat(np.asarray(q.state(), dtype=np.float64)), mode_next),
                parent=exit_node)
    seed.cost_to_parent = 0.0
    seed.cost = exit_node.cost
    exit_node.children.append(seed)
    planner.tree.subtrees[mode_next].add_node(seed)
    planner._roadmap_add_node(seed, mode_next, is_skill=False)
    return seed

def inject_chain(planner, env, rollout: ChainRollout, states: Sequence[State]) -> int:
    """Puts a shortcut multi-mode trajectory back into the roadmap. Returns elements added"""
    legs = split_on_mode_change(states)
    if len(legs) != len(rollout.seams) + 1:
        return 0

    added, first = 0, rollout.first
    for k, leg in enumerate(legs):
        mode = leg[0].mode
        if k + 1 == len(legs):
            return added + insert_chain(planner, mode, first, rollout.last, leg)

        exit_a, seed_b = rollout.seams[k]

        if not np.allclose(np.asarray(leg[-1].q.state(), dtype=np.float64),
                           np.asarray(legs[k + 1][0].q.state(), dtype=np.float64), atol=1e-9):
            return added

        if np.allclose(np.asarray(leg[-1].q.state(), dtype=np.float64),
                       np.asarray(exit_a.state.q.state(), dtype=np.float64), atol=1e-9):
            added += insert_chain(planner, mode, first, exit_a, leg)
            first = seed_b
            continue

        if not env.is_transition(leg[-1].q, mode):
            return added
        n, new_exit = insert_chain_open(planner, mode, first, leg)
        added += n
        if new_exit is None:
            return added
        new_seed = synthesize_seam(planner, new_exit, legs[k + 1][0].mode)
        if new_seed is None:
            return added
        added += 1
        first = new_seed
    return added

def improve_det_chain(roadmap: ReactiveRoadmap, mdp: ReactiveMDP, head: Mode,
                      cfg: PolicyShortcutConfig, rng,
                      deadline: Optional[float] = None) -> int:
    """
    One round for rollouts STARTING in a single deterministic mode and crossing whatever seams the
    policy takes them across
    """
    env, planner = roadmap.env, roadmap.planner
    if head not in mdp.V_det or head not in mdp.pi_det:
        return 0
    skill_modes = set(roadmap.skill_modes)
    reachable = np.nonzero(np.isfinite(mdp.V_det[head]))[0]
    if len(reachable) == 0:
        return 0

    entries = [v for v in det_entry_nodes(env, roadmap, mdp, head) if np.isfinite(mdp.V_det[head][v])]
    entries = list(dict.fromkeys(int(v) for v in entries))
    extra = max(0, cfg.n_starts - len(entries))
    uniform = rng.choice(reachable, size=min(extra, len(reachable)), replace=False)
    starts = list(dict.fromkeys(entries + [int(v) for v in uniform]))
    starts = _rotate_starts(roadmap, ("chain", head), starts, cfg.n_starts)
    added = 0
    for start in starts:
        if deadline is not None and time.time() > deadline:
            break
        rollout = policy_rollout_chain(mdp, skill_modes, head, start, cfg.chain_window)

        if rollout is None or not rollout.seams:
            continue
        shortcut = shortcut_states(env, rollout.states, _interp_resolution(planner), deadline=deadline)
        if len(shortcut) < 2:
            continue

        if not _leg_improved(env, rollout.states, shortcut):
            continue
        added += inject_chain(planner, env, rollout, shortcut)
    return added


def improve_skill_crossing_seams(
    roadmap: ReactiveRoadmap,
    mdp: ReactiveMDP,
    cfg: PolicyShortcutConfig,
    deadline: Optional[float] = None,
) -> int:
    """Cross-skill-boundary seam alignment for DET -> SKILL -> DET triples.

    When an inactive robot keeps the same task across (m_prev -> m_skill -> m_next),
    Phase-A seams often force it to detour out to a random 7-DoF pose at the skill entry
    and back again after the skill exits. This operator synthesizes monotonic chord
    seams (stay-put or linear interpolation between m_prev entry and m_next target) for
    the constant-task inactive robot(s), inserts the entry seam into m_prev, injects a
    subdivided chord into m_skill's inactive roadmap, and lets Bellman VI choose it only
    where collision-free across all stochastic skill branches.
    """
    from .rrt_skills_reactive import inactive_step_radius, inactive_robot_slices

    env, planner = roadmap.env, roadmap.planner
    if planner is None or not np.isfinite(mdp.get_start_cost_to_go()):
        return 0
    envelope = set(mdp.policy_reachable_modes())
    skill_set = set(roadmap.skill_modes)
    q_tmpl = env.get_start_pos()
    step_r = max(0.15, float(inactive_step_radius(roadmap.config, env)))
    added = 0

    for m_prev in [m for m in roadmap.modes if m in envelope and m not in skill_set and m in mdp.pi_det]:
        if deadline is not None and time.time() > deadline:
            break
        entries = [v for v in det_entry_nodes(env, roadmap, mdp, m_prev) if np.isfinite(mdp.V_det[m_prev][v])]
        if not entries:
            continue
        nodes_prev = mdp.det_nodes[m_prev]
        # Take the best-value on-policy entry of m_prev
        start_idx = min(entries, key=lambda v: float(mdp.V_det[m_prev][v]))
        chain_prev = policy_chain(mdp, m_prev, start_idx)
        if not chain_prev:
            continue
        last_prev = chain_prev[-1]
        child_sk = mdp.det_exit[m_prev].get(last_prev)
        if child_sk is None or child_sk.state.mode not in skill_set:
            continue
        m_skill = child_sk.state.mode
        graph = roadmap.inactive_roadmaps.get(m_skill)
        if graph is None or graph.n_vertices == 0 or len(graph.indices) == 0:
            continue
        if m_skill not in mdp.pi_skill:
            continue

        # Identify nominal downstream det mode m_next reached after m_skill exits
        tasks_sk = roadmap.mode_active_tasks(m_skill)
        if len(tasks_sk) != 1:
            continue
        nature = roadmap.nature_sets.get(tasks_sk[0].name)
        if nature is None or not nature.exits:
            continue
        # Find successor mode in envelope
        m_next = None
        for src, dst in roadmap.seams:
            if src == m_skill and dst in envelope and dst not in skill_set and dst in mdp.V_det:
                m_next = dst
                break
        if m_next is None:
            continue

        # Constant-task inactive robots across m_prev -> m_skill -> m_next
        inact_robots = list(graph.robots)
        const_robots = [
            r for r in inact_robots
            if (
                m_prev.task_ids[env.robots.index(r)]
                == m_skill.task_ids[env.robots.index(r)]
                == m_next.task_ids[env.robots.index(r)]
            )
        ]
        if not const_robots:
            continue

        q_start_full = np.asarray(nodes_prev[start_idx].state.q.state(), dtype=np.float64)
        q_seam_orig = np.asarray(child_sk.state.q.state(), dtype=np.float64)

        # Target inactive pose in m_next: follow m_next's best exit (or task goal!)
        q_target_full = q_start_full.copy()
        best_next_v = int(np.argmin(mdp.V_det[m_next]))
        if np.isfinite(mdp.V_det[m_next][best_next_v]):
            ch_nxt = policy_chain(mdp, m_next, best_next_v)
            if ch_nxt:
                q_target_full = np.asarray(
                    mdp.det_nodes[m_next][ch_nxt[-1]].state.q.state(), dtype=np.float64
                )

        # Check if original seam actually detours for any constant-task inactive robot
        cur_detour = 0.0
        for r in const_robots:
            sl = env.robot_idx[r]
            d_direct = float(np.linalg.norm(q_target_full[sl] - q_start_full[sl]))
            d_via = float(
                np.linalg.norm(q_seam_orig[sl] - q_start_full[sl])
                + np.linalg.norm(q_target_full[sl] - q_seam_orig[sl])
            )
            cur_detour += max(0.0, d_via - d_direct)
        if cur_detour < 0.25:
            continue

        # Nominal skill exit active config (for checking downstream connectivity into m_next)
        exit_q_act = next(iter(nature.exits.values()))
        act_idx = np.asarray(
            [j for r in tasks_sk[0].robots for j in env.robot_idx[r]], dtype=int
        )
        free_inact, _ = inactive_feasibility(env, m_skill, graph.robots, graph.indices)

        # Try monotonic chord entry/exit fractions for constant-task inactive robots
        for alpha_in, alpha_out in ((0.0, 0.0), (0.0, 0.50), (0.35, 0.75), (0.50, 1.0)):
            if deadline is not None and time.time() > deadline:
                break
            q_seam = q_seam_orig.copy()
            q_out = q_seam_orig.copy()
            for r in const_robots:
                sl = env.robot_idx[r]
                q_seam[sl] = (1.0 - alpha_in) * q_start_full[sl] + alpha_in * q_target_full[sl]
                q_out[sl] = (1.0 - alpha_out) * q_start_full[sl] + alpha_out * q_target_full[sl]

            q_seam_cfg = q_tmpl.from_flat(q_seam)
            if not (env.is_collision_free(q_seam_cfg, m_prev) and env.is_collision_free(q_seam_cfg, m_skill)):
                continue
            if not env.is_transition(q_seam_cfg, m_prev):
                continue
            if not env.is_edge_collision_free(nodes_prev[start_idx].state.q, q_seam_cfg, m_prev):
                continue

            # Build subdivided inactive chord across m_skill from q_seam[inact] -> q_out[inact]
            v_in = q_seam[graph.indices]
            v_out = q_out[graph.indices]
            dist_inact = float(np.linalg.norm(v_out - v_in))
            n_sub = max(1, int(np.ceil(dist_inact / step_r)))
            chord_pts = [
                v_in + (k / n_sub) * (v_out - v_in) for k in range(n_sub + 1)
            ]
            if not all(free_inact(pt) for pt in chord_pts):
                continue

            # Materialize the smooth seam in m_prev + twin in m_skill + inactive chord in graph
            n_ins, new_exit = insert_chain_open(
                planner, m_prev, nodes_prev[start_idx],
                [nodes_prev[start_idx].state, State(q_seam_cfg, m_prev)],
            )
            if new_exit is None:
                continue
            twin = Node(State(q_tmpl.from_flat(q_seam), m_skill), parent=new_exit)
            twin.cost_to_parent = 0.0
            twin.cost = new_exit.cost
            new_exit.children.append(twin)
            planner.tree.subtrees[m_skill].add_node(twin)
            planner._roadmap_add_node(twin, m_skill, is_skill=True)
            added += n_ins + 1

            n_iv = int(add_inactive_vertices(
                env, graph, chord_pts, roadmap.config,
                k_connect=roadmap.config.inactive_k_max,
            ))
            added += n_iv

            # Also seed exit point into m_next if directly connectable to m_next's target!
            q_exit_full = q_out.copy()
            q_exit_full[act_idx] = exit_q_act
            q_exit_cfg = q_tmpl.from_flat(q_exit_full)
            if env.is_collision_free(q_exit_cfg, m_next):
                target_node = mdp.det_nodes[m_next][ch_nxt[-1]] if ch_nxt else None
                if target_node is not None and env.is_edge_collision_free(
                    q_exit_cfg, target_node.state.q, m_next
                ):
                    nx_node = Node(State(q_exit_cfg, m_next), parent=twin)
                    nx_node.cost_to_parent = 0.0
                    nx_node.cost = twin.cost
                    twin.children.append(nx_node)
                    planner.tree.subtrees[m_next].add_node(nx_node)
                    planner._roadmap_add_node(nx_node, m_next, is_skill=False)
                    planner._add_roadmap_edge(
                        nx_node, target_node,
                        env.config_cost(nx_node.state.q, target_node.state.q),
                        kind="geometric",
                    )
                    added += 2
            break  # one clean cross-skill chord per (m_prev, m_skill) per round
    return added


def _fold_full_rollout_into_roadmap(
    roadmap: ReactiveRoadmap,
    mdp: ReactiveMDP,
    shortcut_path: Sequence[State],
) -> int:
    """Fold a cross-mode shortcutted full trajectory (containing both DET and SKILL legs)
    back into the ReactiveRoadmap (planner tree/roadmap + skill inactive_roadmaps).

    Every DET leg is validated and added to planner.tree & roadmap; every shifted DET->DET
    or DET->SKILL seam gets a valid transition twin; every SKILL leg's smoothed inactive-robot
    waypoints are injected into `inactive_roadmaps[mode]` (subdivided to `inactive_step_radius`).
    Stochastic safety across ALL skill branches is subsequently certified by `ReactiveMDP.solve()`.
    """
    env, planner = roadmap.env, roadmap.planner
    if planner is None or len(shortcut_path) < 2:
        return 0

    # Map mode.task_ids -> canonical Mode instance already in roadmap.modes
    canon = {tuple(m.task_ids): m for m in roadmap.modes}
    skill_set = set(roadmap.skill_modes)
    q_tmpl = env.get_start_pos()

    legs = split_on_mode_change(shortcut_path)
    if len(legs) < 2:
        return 0

    def _nearest_det_node(mode: Mode, q_arr: np.ndarray, tol: float = 1e-4) -> Optional[Node]:
        nodes = mdp.det_nodes.get(mode)
        if not nodes:
            return None
        qs = np.asarray([n.state.q.state() for n in nodes], dtype=np.float64)
        dists = np.linalg.norm(qs - q_arr[None, :], axis=1)
        idx = int(np.argmin(dists))
        if float(dists[idx]) <= tol:
            return nodes[idx]
        return None

    added = 0
    prev_anchor: Optional[Node] = None  # last materialized node in previous mode

    for leg_i, raw_leg in enumerate(legs):
        m = canon.get(tuple(raw_leg[0].mode.task_ids))
        if m is None or m not in planner.tree.subtrees:
            prev_anchor = None
            continue
        is_sk = m in skill_set

        # Deduplicate near-identical consecutive states inside this leg
        leg: List[State] = [raw_leg[0]]
        for st in raw_leg[1:]:
            if not np.allclose(st.q.state(), leg[-1].q.state(), atol=1e-6):
                leg.append(st)

        if not is_sk:
            # --- Deterministic mode leg ---
            q_first = np.asarray(leg[0].q.state(), dtype=np.float64)
            q_last = np.asarray(leg[-1].q.state(), dtype=np.float64)

            # Anchor entry node in `m`
            if leg_i == 0 and m == env.get_start_mode():
                entry_node = planner.tree.root
            elif prev_anchor is not None and prev_anchor.state.mode == m:
                entry_node = prev_anchor
            else:
                entry_node = _nearest_det_node(m, q_first, tol=1e-3)
                if entry_node is None and prev_anchor is not None:
                    # Synthesize entry node from previous mode's exit
                    if env.is_collision_free(leg[0].q, m):
                        entry_node = Node(State(q_tmpl.from_flat(q_first), m), parent=prev_anchor)
                        entry_node.cost_to_parent = 0.0
                        entry_node.cost = prev_anchor.cost
                        prev_anchor.children.append(entry_node)
                        planner.tree.subtrees[m].add_node(entry_node)
                        planner._roadmap_add_node(entry_node, m, is_skill=False)
                        added += 1
            if entry_node is None:
                prev_anchor = None
                continue

            # If this leg has multiple waypoints, validate & insert the chain
            if len(leg) == 1:
                exit_node = entry_node
            else:
                # Check if exit already matches an existing det node (e.g. terminal)
                existing_end = _nearest_det_node(m, q_last, tol=1e-4)
                if existing_end is not None and leg_i + 1 == len(legs):
                    added += insert_chain(planner, m, entry_node, existing_end, leg)
                    exit_node = existing_end
                else:
                    # Validate transition if exiting into another mode
                    if leg_i + 1 < len(legs) and not env.is_transition(leg[-1].q, m):
                        prev_anchor = None
                        continue
                    n_ins, exit_node = insert_chain_open(planner, m, entry_node, leg)
                    if exit_node is None:
                        prev_anchor = None
                        continue
                    added += n_ins

            # Connect exit_node to existing nearby det nodes in `m` if terminal or last leg
            if env.done(exit_node.state.q, m):
                if exit_node not in planner.terminal_nodes:
                    planner.terminal_nodes.append(exit_node)

            # Synthesize transition twin into next mode (DET or SKILL)
            if leg_i + 1 < len(legs):
                m_next = canon.get(tuple(legs[leg_i + 1][0].mode.task_ids))
                if m_next is not None and m_next in planner.tree.subtrees:
                    q_seam = np.asarray(exit_node.state.q.state(), dtype=np.float64)
                    q_seam_cfg = q_tmpl.from_flat(q_seam)
                    if env.is_collision_free(q_seam_cfg, m_next):
                        twin = Node(State(q_seam_cfg, m_next), parent=exit_node)
                        twin.cost_to_parent = 0.0
                        twin.cost = exit_node.cost
                        exit_node.children.append(twin)
                        planner.tree.subtrees[m_next].add_node(twin)
                        planner._roadmap_add_node(twin, m_next, is_skill=(m_next in skill_set))
                        added += 1
                        prev_anchor = twin
                    else:
                        prev_anchor = None
                else:
                    prev_anchor = None
            else:
                prev_anchor = exit_node
        else:
            # --- Skill mode leg: selectively fold smoothed inactive-robot corridor into
            # inactive_roadmaps[m], respecting a tight vertex cap so VI stays fast! ---
            graph = roadmap.inactive_roadmaps.get(m)
            v_cap = min(
                getattr(graph, "max_vertices", None) or 999999,
                int(getattr(roadmap.config, "inactive_densify_cap", 380) or 380),
            ) if graph is not None else 0
            if graph is not None and graph.n_vertices > 0 and len(graph.indices) > 0 and graph.n_vertices < v_cap:
                pts_all = [np.asarray(st.q.state(), dtype=np.float64)[graph.indices] for st in leg]
                # Only inject if the leg moves meaningfully (avoids adding duplicate stationary points)
                leg_disp = sum(
                    float(np.linalg.norm(pts_all[k + 1] - pts_all[k]))
                    for k in range(len(pts_all) - 1)
                )
                if leg_disp > 0.15:
                    if len(pts_all) > 6:
                        pick_idx = sorted(set(
                            [0, len(pts_all) - 1]
                            + [int(round(f * (len(pts_all) - 1))) for f in np.linspace(0.0, 1.0, 6)]
                        ))
                        pts_inject = [pts_all[idx] for idx in pick_idx]
                    else:
                        pts_inject = pts_all
                    n_iv = int(add_inactive_vertices(
                        env, graph, pts_inject, roadmap.config,
                        k_connect=roadmap.config.inactive_k_max,
                    ))
                    added += n_iv

            # Also seed the skill exit twin into the next mode if DET so the new inactive exit connects!
            if leg_i + 1 < len(legs) and prev_anchor is not None:
                m_next = canon.get(tuple(legs[leg_i + 1][0].mode.task_ids))
                if m_next is not None and m_next in planner.tree.subtrees and m_next not in skill_set:
                    q_exit_sk = np.asarray(legs[leg_i + 1][0].q.state(), dtype=np.float64)
                    q_exit_cfg = q_tmpl.from_flat(q_exit_sk)
                    if env.is_collision_free(q_exit_cfg, m_next):
                        nx_twin = Node(State(q_exit_cfg, m_next), parent=prev_anchor)
                        nx_twin.cost_to_parent = 0.0
                        nx_twin.cost = prev_anchor.cost
                        prev_anchor.children.append(nx_twin)
                        planner.tree.subtrees[m_next].add_node(nx_twin)
                        planner._roadmap_add_node(nx_twin, m_next, is_skill=False)
                        added += 1
                        prev_anchor = nx_twin
                    else:
                        prev_anchor = None
                else:
                    prev_anchor = None
            else:
                prev_anchor = None

    return added


def improve_full_rollout_xmode(
    roadmap: ReactiveRoadmap,
    mdp: ReactiveMDP,
    cfg: PolicyShortcutConfig,
    rng,
    deadline: Optional[float] = None,
) -> int:
    """Full-rollout skill-pinned cross-mode shortcutting.

    1. Samples `cfg.full_rollout_xmode_rollouts` on-policy closed-loop rollouts.
    2. Runs `robot_mode_shortcut` (with `run_choice='longest', robot_choice='round_robin'`)
       over the ENTIRE multi-mode trajectory (DET + SKILL modes together!). Active skill
       robots are automatically frozen by `constant_task_runs`, while inactive robots are
       shortcut freely RIGHT THROUGH skill modes and across all intermediate mode seams!
    3. Folds improved DET legs, shifted seams, and smoothed SKILL inactive corridors back
       into `ReactiveRoadmap`, leaving global multi-branch safety certification to `ReactiveMDP`.
    """
    from .reactive_policy import ReactiveExecutor

    env, planner = roadmap.env, roadmap.planner
    if planner is None or not np.isfinite(mdp.get_start_cost_to_go()):
        return 0

    ex = ReactiveExecutor(mdp, shortcut_iters=0)
    # Collect all rollouts BEFORE mutating roadmap/inactive_roadmaps (keeps mdp.V_skill shapes exact!)
    rollouts = []
    for _ in range(max(1, int(cfg.full_rollout_xmode_rollouts))):
        if deadline is not None and time.time() > deadline:
            break
        res = ex.run()
        if res.reached_goal and len(res.path) >= 4:
            rollouts.append(res.path)

    added = 0
    for rpath in rollouts:
        if deadline is not None and time.time() > deadline:
            break

        # Compress dense interpolated non-skill waypoints while keeping skill micro-steps intact!
        compact: List[State] = [rpath[0]]
        for st in rpath[1:]:
            if st.mode != compact[-1].mode:
                compact.append(st)
            elif getattr(st, "is_skill_waypoint", False) or getattr(compact[-1], "is_skill_waypoint", False):
                compact.append(st)
            elif not np.allclose(st.q.state(), compact[-1].q.state(), atol=1e-6):
                compact.append(st)

        old_sum = _sum_robot_length(env, compact)
        old_cost = _leg_cost(env, compact)

        sc_dl = min(deadline, time.time() + 1.2) if deadline is not None else (time.time() + 1.2)
        with contextlib.redirect_stdout(io.StringIO()):
            sc, _ = shortcutting_new.robot_mode_shortcut(
                env,
                compact,
                max_iter=int(cfg.full_rollout_xmode_iters),
                resolution=env.collision_resolution,
                tolerance=env.collision_tolerance,
                robot_choice="round_robin",
                run_choice="longest",
                interpolation_resolution=0.12,
                deadline=sc_dl,
                verbose=False,
            )
            sc = shortcutting.remove_interpolated_nodes(sc, tolerance=1e-5)

        if len(sc) < 2:
            continue
        new_sum = _sum_robot_length(env, sc)
        new_cost = _leg_cost(env, sc)
        if new_cost <= old_cost + 1e-4 and (new_cost < old_cost - 1e-3 or new_sum < old_sum - 0.05):
            added += _fold_full_rollout_into_roadmap(roadmap, mdp, sc)
    return added

def rollout_skill_indices(mdp: ReactiveMDP, mode: Mode, v0: int, rng) -> List[int]:
    """One (nature realization, policy response) pair, as the VERTEX INDICES the policy visits"""
    _, nature, _ = mdp._mode_nature(mode)
    pi = mdp.pi_skill[mode]
    v = int(v0)
    if v < 0 or v >= pi.shape[0]:
        return []
    visited = [v]
    for nu in sample_kernel_trajectory(nature, rng):
        if v < 0 or v >= pi.shape[0] or nu < 0 or nu >= pi.shape[1]:
            break
        nxt = int(pi[v, nu])
        if nxt < 0 or nxt >= pi.shape[0]:
            break
        v = nxt
        visited.append(v)
    return visited

def rollout_skill(mdp: ReactiveMDP, mode: Mode, v0: int, rng) -> np.ndarray:
    """The same rollout as an inactive-subspace polyline, which is what straighten() consumes"""
    graph = mdp.roadmap.inactive_roadmaps[mode]
    visited = rollout_skill_indices(mdp, mode, v0, rng)
    return np.asarray(graph.vertices[visited], dtype=np.float64)

def straighten(env, graph, path: np.ndarray, rng) -> np.ndarray:
    """Straightens an inactive-subspace polyline while KEEPING THE NUMBER OF WAYPOINTS FIXED"""
    n = len(path)
    if n < 3:
        return path
    free, _ = inactive_feasibility(env, graph.mode, graph.robots, graph.indices)
    has_batch = hasattr(env, "batch_is_collision_free")
    template = np.asarray(env.get_start_pos().state(), dtype=np.float64) if has_batch else None
    path = np.array(path, dtype=np.float64, copy=True)

    for _ in range(4 * n):
        i, j = (int(x) for x in np.sort(rng.integers(0, n, size=2)))
        if j - i < 2:
            continue
        if np.linalg.norm(path[j] - path[i]) >= _polyline_length(path[i: j + 1]) - 1e-9:
            continue
        chord = path[i] + np.linspace(0.0, 1.0, j - i + 1)[:, None] * (path[j] - path[i])
        inner = chord[1:-1]
        if has_batch:
            full = np.tile(template, (len(inner), 1))
            full[:, graph.indices] = inner
            ok = bool(np.all(env.batch_is_collision_free(full, graph.mode, robots=graph.robots)))
        else:
            ok = all(free(q) for q in inner)
        if ok:
            path[i: j + 1] = chord
    return path

def improve_skill_mode(roadmap: ReactiveRoadmap, mdp: ReactiveMDP, mode: Mode,
                       cfg: PolicyShortcutConfig, rng) -> int:
    """
    One round for a single skill mode. Several realizations per start because the response IS
    realization-dependent: one rollout would straighten one branch of a bimodal skill and ignore the
    other
    """
    graph = roadmap.inactive_roadmaps.get(mode)
    if graph is None or graph.n_vertices == 0 or len(graph.indices) == 0:
        return 0
    if mode not in mdp.pi_skill:
        return 0

    n_pi = min(graph.n_vertices, mdp.pi_skill[mode].shape[0])
    if n_pi <= 0:
        return 0
    entries = list(dict.fromkeys(int(v) for v in graph.seeds.get("entry", []) if 0 <= int(v) < n_pi))
    starts = _rotate_starts(roadmap, ("skill", mode), entries, cfg.n_starts)
    extra = max(0, cfg.n_starts - len(starts))
    if extra:
        uniform = rng.integers(0, n_pi, size=extra)
        starts = list(dict.fromkeys(starts + [int(v) for v in uniform]))[:cfg.n_starts]
    proposals: List[np.ndarray] = []
    for v0 in starts:
        for _ in range(cfg.n_rollouts):
            path = rollout_skill(mdp, mode, v0, rng)
            if len(path) < 3:
                continue
            straightened = straighten(roadmap.env, graph, path, rng)

            if _polyline_length(straightened) >= _polyline_length(path) * (1.0 - _MARGIN):
                continue
            proposals.extend(straightened[1:-1])

    if not proposals:
        return 0

    inserted = int(add_inactive_vertices(
        roadmap.env, graph, proposals, roadmap.config,
        k_connect=roadmap.config.inactive_k_max))
    return inserted

def iterative_policy_shortcut(
    roadmap: ReactiveRoadmap,
    mdp_config: Optional[ReactiveMDPConfig] = None,
    cfg: Optional[PolicyShortcutConfig] = None,
    deadline: Optional[float] = None,
    previous: Optional[ReactiveMDP] = None,
) -> Tuple[ReactiveMDP, List[Dict]]:
    """Returns (final MDP, per-round history)"""
    cfg = cfg or PolicyShortcutConfig()
    mdp_config = mdp_config or ReactiveMDPConfig()
    rng = _persistent_rng(roadmap, "_shortcut_rng", cfg.seed)

    def solve(previous: Optional[ReactiveMDP], dirty_modes: Optional[set] = None) -> ReactiveMDP:
        mdp = ReactiveMDP(roadmap, mdp_config)
        if previous is not None:
            mdp._edge_cache = previous._edge_cache
            mdp._mask_cache = previous._mask_cache
            mdp._exit_edge_cache = previous._exit_edge_cache
            mdp._exit_choice = previous._exit_choice
            mdp._state_cc_cache = previous._state_cc_cache
            mdp._swept_edge_cache = previous._swept_edge_cache
        return mdp.solve(dirty_modes=dirty_modes, previous=previous)

    history: List[Dict] = []
    mdp = solve(previous)
    history.append(_snapshot(0, mdp, added=0, improve_time=0.0))
    if not cfg.enabled:
        return mdp, history

    chain_rng = _persistent_rng(roadmap, "_shortcut_chain_rng", cfg.seed + 7717)
    flat = 0
    barren_modes = 0
    carried_improve = 0.0
    last_round = 0.0
    sweep_start = int(getattr(roadmap, "_shortcut_sweep_start", 0))
    for k in range(1, cfg.n_iters + 1):

        if deadline is not None and time.time() + last_round > deadline:
            break
        t0 = time.time()
        added = 0
        dirty_modes: set = set()
        improve_deadline = None
        if deadline is not None:
            reserve = float(mdp.stats.get("solve_time", 0.0))
            improve_deadline = deadline - reserve * (_COLD_SOLVE_DISCOUNT if k == 1 else 1.0)

        # Compute the active policy envelope BEFORE any operator mutates inactive_roadmaps
        # (prevents stale mdp.pi_skill shape mismatch when new inactive vertices are added).
        envelope = mdp.policy_reachable_modes() if np.isfinite(mdp.get_start_cost_to_go()) else []

        if cfg.do_det_chains:
            _np_state = np.random.get_state()
            heads = _rotating_window(
                roadmap, "_shortcut_chain_head_cursor", det_chain_heads(roadmap, mdp),
                cfg.chain_heads_per_round)
            for head in heads:
                if improve_deadline is not None and time.time() > improve_deadline:
                    break
                n_ch = improve_det_chain(roadmap, mdp, head, cfg, chain_rng,
                                         deadline=improve_deadline)
                if n_ch:
                    added += n_ch
                    dirty_modes = None  # chain can span multiple downstream modes
            np.random.set_state(_np_state)

        if cfg.do_skill_crossing_seams:
            n_skc = improve_skill_crossing_seams(
                roadmap, mdp, cfg, deadline=improve_deadline
            )
            if n_skc:
                added += n_skc
                dirty_modes = None

        # Focus shortcutting strictly on the LAO* active policy envelope when finite
        # (avoids wasting 40%+ wall time on off-policy / dead-end modes!)
        order = envelope if envelope else list(roadmap.modes)
        swept = 0
        n_sweep = (len(order) if cfg.modes_per_round is None
                   else min(len(order), max(1, cfg.modes_per_round)))
        for j in range(n_sweep):
            if improve_deadline is not None and time.time() > improve_deadline:
                break
            mode = order[(sweep_start + j) % len(order)]
            n_m = 0
            if mode in roadmap.skill_modes:
                if cfg.do_skill_modes:
                    n_m = improve_skill_mode(roadmap, mdp, mode, cfg, rng)
            elif cfg.do_det_modes:
                n_m = improve_det_mode(roadmap, mdp, mode, cfg, rng, deadline=improve_deadline)
            if n_m:
                added += n_m
                if dirty_modes is not None:
                    dirty_modes.add(mode)
            swept += 1
        sweep_start = (sweep_start + swept) % max(1, len(order))
        roadmap._shortcut_sweep_start = sweep_start

        if cfg.do_full_rollout_xmode and (improve_deadline is None or time.time() < improve_deadline):
            _np_state2 = np.random.get_state()
            n_fxm = improve_full_rollout_xmode(
                roadmap, mdp, cfg, rng, deadline=improve_deadline
            )
            np.random.set_state(_np_state2)
            if n_fxm:
                added += n_fxm
                dirty_modes = None

        improve_time = time.time() - t0

        if added == 0 and swept == 0:
            break
        barren_modes = barren_modes + swept if added == 0 else 0
        if added == 0 and barren_modes >= len(order):
            break
        if added == 0:
            last_round = time.time() - t0
            carried_improve += last_round
            continue

        v_old = mdp.get_start_cost_to_go()
        if cfg.do_det_chains or cfg.do_skill_crossing_seams or cfg.do_full_rollout_xmode:
            roadmap._extract_mode_transitions()
        mdp = solve(mdp, dirty_modes=dirty_modes)
        history.append(_snapshot(k, mdp, added, improve_time + carried_improve))
        carried_improve = 0.0

        v_new = mdp.get_start_cost_to_go()
        gain = (v_old - v_new) / abs(v_old) if np.isfinite(v_old) and v_old else np.inf

        last_round = time.time() - t0
        flat = flat + 1 if gain < _MARGIN else 0
        if flat >= cfg.patience:
            break

    return mdp, history

def _snapshot(k: int, mdp: ReactiveMDP, added: int, improve_time: float) -> Dict:
    return {
        "iter": k,
        "V_start": float(mdp.get_start_cost_to_go()),
        "added": int(added),
        "improve_time": float(improve_time),
        "solve_time": float(mdp.stats.get("solve_time", 0.0)),
    }
