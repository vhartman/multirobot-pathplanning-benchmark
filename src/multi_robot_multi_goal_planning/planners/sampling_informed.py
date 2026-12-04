import numpy as np
import random
from collections import OrderedDict
from copy import deepcopy
from typing import List, Tuple, Optional
from numpy.typing import NDArray

from multi_robot_multi_goal_planning.problems.planning_env import (
    State,
    BaseProblem,
    Mode,
)
from multi_robot_multi_goal_planning.problems.core.configuration import (
    Configuration, NpConfiguration, _batch_config_cost_impl)
from multi_robot_multi_goal_planning.problems.core.goals import GoalSet
from multi_robot_multi_goal_planning.problems.costs.joint_space import JointSpaceLength
from multi_robot_multi_goal_planning.problems.constraint_set import ConstraintProvider
from .sampling_bounded_phs import PreparedBoundedPHS, joint_bounds
from .sampling_joint_cost import JointCostSampler, joint_cost, warm_joint_cost_kernel
from .sampling_affine_informed import (
    AffineInformedSampler,
    AffineInformedSetup,
    warm_affine_cost_kernel,
)


# Bound the work spent looking for an improvable path interval.
MAX_CONFIGURATION_INTERVAL_ATTEMPTS = 500
MAX_TRANSITION_INTERVAL_ATTEMPTS = 1000
LOCAL_INTERVAL_ATTEMPTS = 30  # index pairs tried for a local interval with slack
LOCAL_INTERVAL_MIN_SLACK = 1e-3  # relative to the interval's cost: below this the informed set is degenerate


def sample_unit_ball(dim, n=1):
    """Return uniform unit-ball samples as columns, shape (dim, n)."""
    unit = np.random.normal(size=(dim, n))
    norms = np.linalg.norm(unit, axis=0)
    while np.any(norms == 0):
        zero = norms == 0
        unit[:, zero] = np.random.normal(size=(dim, int(zero.sum())))
        norms = np.linalg.norm(unit, axis=0)
    return unit * (np.random.random(n) ** (1. / dim) / norms)


def compute_PHS_matrices(a, b, c):
    """Return an ellipsoid transform and center, including coincident foci."""
    phs = PreparedBoundedPHS.from_endpoints(
        a, b, c, np.full(len(a), -np.inf), np.full(len(a), np.inf))
    return phs.u * phs.singular, phs.center


def sample_phs_with_given_matrices(rot, center, n=1):
    return rot @ sample_unit_ball(len(center), n) + center[:, None]


# Visualize a two-dimensional PHS sample cloud.
# import matplotlib.pyplot as plt
# transform, center = compute_PHS_matrices(np.array([-1., 0.]), np.array([1., 0.]), 3.)
# points = sample_phs_with_given_matrices(transform, center, n=500)
# plt.scatter(points[0], points[1])
# plt.axis("equal")
# plt.show()


class InformedSampling:
    """Locally and globally informed sampling with batched bounds/cost checks.

    The environment's declared metric/reduction determine proposal geometry;
    candidate costs are evaluated through its batch_config_cost method.
    L2 sum/max costs use bounded per-robot ellipsoids, otherwise proposals
    use the environment's uniform sampler. Custom costs without this geometry
    must disable try_direct_sampling. Collision checking is scalar and stops
    when the requested number of samples is reached.

    Affine proposals include constraints, bounds and transition goal pins before
    cost rejection. Hit-and-run can walk inside their joint cost region, retaining
    polytope proposals in 10% of intervals. Unconstrained transitions remain
    independent. Short chains are correlated, not IID uniform samples.
    """

    # Equality geometry per (constraint set, pinned coordinates). Scenes with many modes and transitions cycle through
    # more than 64 keys (52-DoF two carriers: 23% misses at 64), and each miss refactors the affine system.
    AFFINE_GEOMETRY_CACHE = 512

    def __init__(
        self,
        env: BaseProblem,
        locally_informed_sampling: bool = False,
        include_lb: bool = False,
        proposal: str = "independent",
        walk_steps: int = 1,
        proposal_batch_size: int = 10,
        affine_sampling: bool = True,
        cache_setup: bool = True,
        reuse_affine_geometry: bool = False,
        informed_transitions: bool = False,
        mode_aware_intervals: bool = True,
        local_share: float = 0.0,
        goal_set_bounds=None,
    ):
        if (isinstance(proposal_batch_size, bool)
                or not isinstance(proposal_batch_size, int) or proposal_batch_size < 1):
            raise ValueError("proposal_batch_size must be a positive integer")
        if proposal not in ("independent", "hit_and_run"):
            raise ValueError("proposal must be 'independent' or 'hit_and_run'")
        if isinstance(walk_steps, bool) or not isinstance(walk_steps, int) or walk_steps < 1:
            raise ValueError("walk_steps must be a positive integer")
        self.env = env
        self.proposal = proposal
        self.walk_steps = walk_steps
        self.affine_sampling = affine_sampling
        self.cache_setup = cache_setup
        self._setup_cache = OrderedDict()
        self._costs_path, self._costs_len, self._costs = None, -1, None  # edge costs of the current path
        self._inbetween_cache = {}  # get_inbetween_modes results, valid for one Mode.graph_version
        self._inbetween_version = None
        self.reuse_affine_geometry = reuse_affine_geometry
        self._affine_geometry = OrderedDict()
        self.affine_geometry_stats = dict(hits=0, misses=0)
        self.constraint_provider = ConstraintProvider(env)
        self.proposal_batch_size = proposal_batch_size
        self.lower, self.upper = joint_bounds(env)
        geometry = env.cost.joint_norm_geometry
        self.cost_settings = ((geometry.metric == "euclidean", geometry.reduction == "max")
                              if geometry is not None
                              and geometry.sum_weight == 0.01
                              and geometry.joint_scales is None
                              else None)
        if proposal == "hit_and_run" and self.cost_settings is not None:
            warm_joint_cost_kernel()
            if affine_sampling:
                warm_affine_cost_kernel()
        self.locally_informed_sampling = locally_informed_sampling
        self.include_lb = include_lb
        # Unconstrained transitions: draw from the interval's informed proposal (per-robot PHS, or hit-and-run)
        # instead of the whole joint space. The proposal covers the cost region, so after the exact cost filter the
        # samples have the same distribution; far fewer candidates are rejected.
        self.informed_transitions = informed_transitions
        # Locally informed configuration samples for a requested mode: draw the interval among those whose
        # in-between modes contain the mode, instead of drawing blindly and rejecting. Same distribution of the
        # accepted interval (see _select_interval_for_mode).
        self.mode_aware_intervals = mode_aware_intervals
        # Share of the informed samples whose interval lies inside the sample's own mode (transitions: inside the
        # two modes at the switch); see _local_interval. 0: every interval is drawn over the whole path.
        if not 0.0 <= local_share <= 1.0:
            raise ValueError("local_share must be in [0, 1]")
        self.local_share = local_share
        self.goal_set_bounds = goal_set_bounds
        self._transition_mode = None  # the mode a transition sample is requested for
        self._local_path, self._local_len = None, -1  # the path the mode segments below belong to
        self._local_first, self._local_modes, self._local_index = None, None, {}
        self._requested_mode = None
        self._pairs_path = None  # the path the segment tables belong to (kept alive, so `is` is a safe identity test)
        self._pairs_len = -1
        self._pairs_version = None
        self._segment_first = None  # first path index of each mode segment, plus len(path)
        self._segment_modes = None  # the mode of each segment
        self._segment_pairs = {}  # requested mode id -> (segment i, segment j, cumulative number of index pairs)
        self._inbetween_hashes = {}  # (start mode id, end mode id) -> hashes of the in-between modes
        self._segment_ids = ()  # ids of the path's segment modes, in path order
        self._contains_cache = {}  # (segment mode ids, requested mode id) -> segment x segment containment table

    def sample_mode(
        self, reached_modes: List[Mode], mode_sampling_type: str = "uniform_reached"
    ) -> Mode:
        """
        Selects a mode based on the specified sampling strategy.

        Args:
            reached_modes (List[Mode]): List of modes that have been reached.
            mode_sampling_type (str): Mode sampling strategy to use.

        Returns:
            Mode: Sampled mode according to the specified strategy.
        """

        assert mode_sampling_type == "uniform_reached"
        return random.choice(reached_modes)

    def get_inbetween_modes(self, start_mode: Mode, end_mode: Mode) -> List[Mode]:
        """
        Find all modes lying on any path from start_mode to end_mode in O(V + E).
        """
        # Forward traversal from start_mode (do not expand past end_mode, matching path termination).
        by_id = {start_mode.id: start_mode}
        rev = {}
        stack = [start_mode]
        end_ids = []
        while stack:
            cur = stack.pop()
            if cur == end_mode:
                end_ids.append(cur.id)
                continue
            if cur.next_modes:
                for nxt in cur.next_modes:
                    nid = nxt.id
                    rev.setdefault(nid, []).append(cur.id)
                    if nid not in by_id:
                        by_id[nid] = nxt
                        stack.append(nxt)

        in_between = {start_mode, end_mode}
        if end_ids:
            visited = set(end_ids)
            bstack = list(end_ids)
            while bstack:
                cid = bstack.pop()
                in_between.add(by_id[cid])
                for pid in rev.get(cid, ()):
                    if pid not in visited:
                        visited.add(pid)
                        bstack.append(pid)

        return sorted(in_between, key=lambda m: m.id)

    def _cached_inbetween_modes(self, start_mode: Mode, end_mode: Mode) -> List[Mode]:
        """get_inbetween_modes(start_mode, end_mode), reused across calls while the mode tree has not grown.

        The result depends only on the next_modes links below start_mode and on the modes' equality, which does not
        change after a mode is attached; Mode.graph_version counts attachments. Keyed by mode id: equal but distinct
        modes keep their own entries, exactly as recomputing would. Callers only read the returned list.
        """
        if self._inbetween_version != Mode.graph_version:
            self._inbetween_cache.clear()
            self._inbetween_version = Mode.graph_version
        key = (start_mode.id, end_mode.id)
        result = self._inbetween_cache.get(key)
        if result is None:
            result = self._inbetween_cache[key] = self.get_inbetween_modes(start_mode, end_mode)
        return result

    def lb_cost_from_start(
        self, state: State, g, lb_attribute_name="lb_cost_from_start"
    ):
        if state.mode not in g.reverse_transition_node_array_cache:
            g.reverse_transition_node_array_cache[state.mode] = np.array(
                [o.state.q.q for o in g.reverse_transition_nodes[state.mode]],
                dtype=np.float64,
            )

        if state.mode not in g.rev_transition_node_lb_cache:
            g.rev_transition_node_lb_cache[state.mode] = np.array(
                [
                    getattr(o, lb_attribute_name)
                    for o in g.reverse_transition_nodes[state.mode]
                ],
                dtype=np.float64,
            )

        costs_to_transitions = self.env.cost.batch_lower_bound(
            state.q,
            g.reverse_transition_node_array_cache[state.mode],
        )

        min_cost = np.min(
            g.rev_transition_node_lb_cache[state.mode] + costs_to_transitions
        )

        return min_cost

    def lb_cost_from_goal(self, state: State, g, lb_attribute_name="lb_cost_to_goal"):
        if state.mode not in g.transition_nodes:
            return np.inf

        if state.mode not in g.transition_node_array_cache:
            g.transition_node_array_cache[state.mode] = np.array(
                [o.state.q.q for o in g.transition_nodes[state.mode]],
                dtype=np.float64,
            )

        if state.mode not in g.transition_node_lb_cache:
            g.transition_node_lb_cache[state.mode] = np.array(
                [getattr(o, lb_attribute_name) for o in g.transition_nodes[state.mode]],
                dtype=np.float64,
            )

        costs_to_transitions = self.env.cost.batch_lower_bound(
            state.q,
            g.transition_node_array_cache[state.mode],
        )

        min_cost = np.min(g.transition_node_lb_cache[state.mode] + costs_to_transitions)

        return min_cost

    def can_improve(
        self,
        rnd_state: State,
        path: List[State],
        start_index: int,
        end_index: int,
        path_segment_costs: NDArray,
        g=None,
    ) -> bool:
        """
        Determines if a segment of the path can be improved by comparing its cost to a lower-bound estimate.

        Args:
            rnd_state (State): Reference state used for computing lower-bound costs.
            path (List[State]): Sequence of states representing current path.
            start_index (int): Index marking the start of the segment to evaluate.
            end_index (int): Index marking the end of the segment to evaluate.
            path_segment_costs (NDArray):Costs associated with each segment between consecutive states in the path.

        Returns:
            bool: True if the segment's actual cost exceeds lower-bound estimate (indicating potential improvement); otherwise, False.
        """


        path_cost_cumsum = np.cumsum(path_segment_costs)
        path_cost = path_cost_cumsum[-1]

        path_cost_from_start_to_index = path_cost_cumsum[start_index-1]
        if start_index == 0:
            path_cost_from_start_to_index = 0

        path_cost_from_goal_to_index = path_cost - path_cost_cumsum[end_index-1]

        if start_index == 0:
            assert path_cost_from_start_to_index == 0
        if end_index == len(path) - 1:
            assert path_cost_from_goal_to_index == 0

        path_cost_from_index_to_index = (
            path_cost - path_cost_from_goal_to_index - path_cost_from_start_to_index
        )


        tmp = self.env.cost.batch_lower_bound(
            rnd_state.q, np.array([path[start_index].q.state(), path[end_index].q.state()])
        )
        lb_cost_from_start_index_to_state = tmp[0]
        lb_cost_from_state_to_end_index = tmp[1]

        if self.include_lb:
            if path[start_index].mode != rnd_state.mode:
                start_state = path[start_index]
                lb_cost_from_start_to_state = self.lb_cost_from_start(rnd_state, g)
                if not np.isinf(lb_cost_from_start_to_state):
                    lb_cost_from_start_to_index = self.lb_cost_from_start(start_state, g)
                    if not np.isinf(lb_cost_from_start_to_index):
                        lb_cost_from_start_index_to_state = max(
                            (lb_cost_from_start_to_state - lb_cost_from_start_to_index),
                            lb_cost_from_start_index_to_state,
                        )


        if self.include_lb:
            if path[end_index].mode != rnd_state.mode:
                goal_state = path[end_index]
                lb_cost_from_goal_to_state = self.lb_cost_from_goal(rnd_state, g)
                if not np.isinf(lb_cost_from_goal_to_state):
                    lb_cost_from_goal_to_index = self.lb_cost_from_goal(goal_state, g)
                    if not np.isinf(lb_cost_from_goal_to_index):
                        lb_cost_from_state_to_end_index = max(
                            (lb_cost_from_goal_to_state - lb_cost_from_goal_to_index),
                            lb_cost_from_state_to_end_index,
                        )


        if (
            path_cost_from_index_to_index
            > lb_cost_from_start_index_to_state + lb_cost_from_state_to_end_index
        ):
            return True

        return False

    def can_transition_improve(
        self,
        transition: Tuple[Configuration, Mode, Mode],
        path: List[State],
        start_index: int,
        end_index: int,
        g=None,
    ):
        """
        Determines if current path segment can be improved by comparing its actual cost to a lower-bound estimate.

        Args:
            transition (Tuple[Configuration, Mode, Mode]): Tuple containing a configuration and two mode identifiers, used to construct reference states for lower-bound cost calculations.
            path (List[State]): A sequence of states representing current path.
            start_index (int): Index marking the beginning of the segment to evaluate.
            end_index (int): Index marking the end of the segment to evaluate.

        Returns:
            bool: True if the segment's actual cost exceeds lower-bound estimate (indicating potential improvement); otherwise, False.
        """
        path_segment_costs = self.env.cost.batch_edge_cost(path[:-1], path[1:])

        path_cost_from_start_to_index = np.sum(path_segment_costs[:start_index])
        path_cost_from_goal_to_index = np.sum(path_segment_costs[end_index:])
        path_cost = np.sum(path_segment_costs)

        if start_index == 0:
            assert path_cost_from_start_to_index == 0
        if end_index == len(path) - 1:
            assert path_cost_from_goal_to_index == 0

        path_cost_from_index_to_index = (
            path_cost - path_cost_from_goal_to_index - path_cost_from_start_to_index
        )

        rnd_state_mode_1 = State(transition[0], transition[1])
        rnd_state_mode_2 = State(transition[0], transition[2])

        lb_cost_from_start_index_to_state = self.env.cost.lower_bound(
            rnd_state_mode_1.q, path[start_index].q
        )
        if self.include_lb:
            if path[start_index].mode != rnd_state_mode_1.mode:
                start_state = path[start_index]
                lb_cost_from_start_to_state = self.lb_cost_from_start(
                    rnd_state_mode_1, g
                )
                if not np.isinf(lb_cost_from_start_to_state):
                    lb_cost_from_start_to_index = self.lb_cost_from_start(start_state, g)
                    if not np.isinf(lb_cost_from_start_to_index):
                        lb_cost_from_start_index_to_state = max(
                            (lb_cost_from_start_to_state - lb_cost_from_start_to_index),
                            lb_cost_from_start_index_to_state,
                        )

        lb_cost_from_state_to_end_index = self.env.cost.lower_bound(
            rnd_state_mode_2.q, path[end_index].q
        )
        if self.include_lb:
            if path[end_index].mode != rnd_state_mode_2.mode:
                goal_state = path[end_index]
                lb_cost_from_goal_to_state = self.lb_cost_from_goal(rnd_state_mode_2, g)
                if not np.isinf(lb_cost_from_goal_to_state):
                    lb_cost_from_goal_to_index = self.lb_cost_from_goal(goal_state, g)
                    if not np.isinf(lb_cost_from_goal_to_index):
                        lb_cost_from_state_to_end_index = max(
                            (lb_cost_from_goal_to_state - lb_cost_from_goal_to_index),
                            lb_cost_from_state_to_end_index,
                        )


        if (
            path_cost_from_index_to_index
            > lb_cost_from_start_index_to_state + lb_cost_from_state_to_end_index
        ):
            return True

        return False

    def _select_interval(self, path, prefix, transitions=False):
        if not self.locally_informed_sampling:
            return 0, len(path) - 1
        if len(path) < 4:
            return None
        mode = self._transition_mode if transitions else self._requested_mode
        if self.local_share > 0 and mode is not None and random.random() < self.local_share:
            interval = self._local_interval(path, prefix, mode, transitions)
            if interval is not None:
                return interval  # otherwise (mode not on the path, or no slack): the rule below
        if not transitions and self._requested_mode is not None:
            return self._select_interval_for_mode(path, prefix, self._requested_mode, transitions=False)
        if transitions and self.mode_aware_intervals and self._transition_mode is not None:
            return self._select_interval_for_mode(path, prefix, self._transition_mode, transitions=True)
        max_attempts = (MAX_TRANSITION_INTERVAL_ATTEMPTS if transitions
                        else MAX_CONFIGURATION_INTERVAL_ATTEMPTS)
        for _ in range(max_attempts):
            start = random.randrange(len(path))
            end = random.randrange(len(path))
            if end - start <= 2:
                continue
            if transitions and path[start].mode == path[end].mode:
                continue
            if self.env.cost.lower_bound(path[start].q, path[end].q) < prefix[end] - prefix[start]:
                return start, end
        return None

    def _local_interval(self, path, prefix, mode, transitions):
        """An interval inside the sample's own mode, or None.

        The informed set of an interval is defined with the configuration distance as lower bound. Across mode
        switches that distance ignores the goals the robots have to visit in between, so for an interval that
        spans several modes the set is close to the whole space, or at least far larger than what can pay: 97-99%
        of the configuration samples drawn that way cannot shorten the path within their mode, and the other 1-3%
        produce nearly all of the tree's improvements. Inside one mode the bound is exact up to collisions:
          - configuration sample for `mode`: both ends in the mode's segment of the path;
          - transition sample out of `mode`: one end in the mode's segment, the other in its successor's.
        Intervals whose slack is below LOCAL_INTERVAL_MIN_SLACK of their cost are skipped.

        Local samples refine the route the path already takes. Only intervals over the whole path can find another
        one, so local_share should stay below 1 (see BaseRRTConfig.informed_local_share).
        """
        if path is not self._local_path or len(path) != self._local_len:
            first, modes = [], []
            for i, s in enumerate(path):
                if not modes or s.mode is not modes[-1]:
                    modes.append(s.mode)
                    first.append(i)
            self._local_path, self._local_len = path, len(path)  # keeps the path alive: `is` is a safe test
            self._local_first, self._local_modes = first + [len(path)], modes
            self._local_index = {}
            for k, m in enumerate(modes):
                self._local_index.setdefault(m.id, k)
        modes = self._local_modes
        k = self._local_index.get(mode.id)
        if k is None:
            k = next((i for i, m in enumerate(modes) if m == mode), None)
        if k is None:
            return None
        if not transitions:
            return self._draw_local_interval(path, prefix, k, k)
        for k2 in (k - 1, k + 1):  # the informed path may run goal-to-start
            if 0 <= k2 < len(modes) and modes[k2].prev_mode is not None and modes[k2].prev_mode == mode:
                return self._draw_local_interval(path, prefix, min(k, k2), max(k, k2))
        return None

    def _draw_local_interval(self, path, prefix, lo, hi):
        """An index pair (i in segment lo, j in segment hi, j - i > 2) with slack, or None."""
        first = self._local_first
        a1, n1 = first[lo], first[lo + 1] - first[lo]
        a2, n2 = first[hi], first[hi + 1] - first[hi]
        lower_bound = self.env.cost.lower_bound
        for _ in range(LOCAL_INTERVAL_ATTEMPTS):
            i, j = a1 + random.randrange(n1), a2 + random.randrange(n2)
            if j < i and lo == hi:
                i, j = j, i
            if j - i <= 2:
                continue
            budget = prefix[j] - prefix[i]
            if budget - lower_bound(path[i].q, path[j].q) > LOCAL_INTERVAL_MIN_SLACK * budget:
                return i, j
        return None

    def _select_interval_for_mode(self, path, prefix, mode, transitions=False):
        """An interval whose in-between modes contain `mode` (cross-mode when transitions=True).

        _select_interval draws index pairs blindly and generate_samples rejects those whose in-between modes do not
        contain the requested mode (most of them: on a path with K mode segments about 2 / K pass). Here the pair
        is drawn uniformly among the pairs that pass, and only the lower-bound test is left to rejection. The
        accepted interval has the same distribution; the random stream differs.

        The pairs are not enumerated (their number is quadratic in the path length, and shortcut paths have several
        hundred to about 1000 states). A pair of mode segments is drawn with probability proportional to its number
        of index pairs, then one index in each segment; pairs with end - start <= 2 are redrawn. That is uniform
        over the same set, with tables of size (segments)^2.
        """
        first = self._segment_first_indices(path)
        I, J, cumulative = self._mode_segment_pairs(mode, transitions=transitions)
        if not len(cumulative):
            return None  # no interval contains the mode: caller stops, as after exhausted attempts
        lower_bound = self.env.cost.lower_bound
        max_attempts = (MAX_TRANSITION_INTERVAL_ATTEMPTS if transitions
                        else MAX_CONFIGURATION_INTERVAL_ATTEMPTS)
        tests = redraws = 0
        while tests < max_attempts and redraws < 20 * max_attempts:
            k = min(int(np.searchsorted(cumulative, random.random() * cumulative[-1], side="right")),
                    len(cumulative) - 1)
            i, j = int(I[k]), int(J[k])
            if i == j:  # two distinct states of one segment
                size = int(first[i + 1] - first[i])
                a = random.randrange(size)
                b = random.randrange(size - 1)
                b += b >= a
                start, end = int(first[i]) + min(a, b), int(first[i]) + max(a, b)
            else:
                start = int(first[i]) + random.randrange(int(first[i + 1] - first[i]))
                end = int(first[j]) + random.randrange(int(first[j + 1] - first[j]))
            if end - start <= 2:
                redraws += 1
                continue
            tests += 1
            if lower_bound(path[start].q, path[end].q) < prefix[end] - prefix[start]:
                return start, end
        return None

    def _segment_first_indices(self, path):
        """First path index of each mode segment, plus len(path) (cached per path and mode-tree version)."""
        if (path is not self._pairs_path or len(path) != self._pairs_len
                or self._pairs_version != Mode.graph_version):
            if self._pairs_version != Mode.graph_version:
                self._inbetween_hashes.clear()
                self._contains_cache.clear()
            self._pairs_path, self._pairs_len, self._pairs_version = path, len(path), Mode.graph_version
            first, modes = [], []
            for i, s in enumerate(path):
                if not modes or s.mode is not modes[-1]:
                    modes.append(s.mode)
                    first.append(i)
            self._segment_first = np.array(first + [len(path)], dtype=np.int64)
            self._segment_modes = modes
            self._segment_ids = tuple(m.id for m in modes)
            self._segment_pairs = {}
        return self._segment_first

    def _mode_segment_pairs(self, mode, transitions=False):
        """Segment pairs (i <= j) whose in-between modes contain `mode`, with their cumulative index-pair counts."""
        key = (mode.id, transitions)
        table = self._segment_pairs.get(key)
        if table is None:
            contains = self._contains_table(self._segment_modes, mode)
            if transitions:
                seg_modes = self._segment_modes
                contains = contains.copy()
                for i in range(len(seg_modes)):
                    contains[i, i] = False
                    for j in range(i + 1, len(seg_modes)):
                        if contains[i, j] and (seg_modes[i] == seg_modes[j] or seg_modes[j] == mode):
                            contains[i, j] = False
            n = np.diff(self._segment_first)
            I, J = np.nonzero(contains)
            weight = np.where(I == J, n[I] * (n[I] - 1) // 2, n[I] * n[J]).astype(np.float64)
            keep = weight > 0
            table = self._segment_pairs[key] = (I[keep], J[keep], np.cumsum(weight[keep]))
        return table

    def _contains_table(self, seg_modes, mode):
        """contains[i, j] for i <= j: is `mode` among the in-between modes of path segments i and j?

        The table depends only on the segment modes, the requested mode and the mode tree, not on the path's
        states. A new path usually keeps its mode sequence, so the table is kept per (segment mode ids, mode id)
        while the mode tree does not grow, instead of being rebuilt with K * (K + 1) / 2 lookups for every path.
        """
        key = (self._segment_ids, mode.id)
        contains = self._contains_cache.get(key)
        if contains is None:
            if len(self._contains_cache) >= 4096:
                self._contains_cache.clear()
            contains = np.zeros((len(seg_modes), len(seg_modes)), dtype=bool)
            for i in range(len(seg_modes)):
                for j in range(i, len(seg_modes)):
                    contains[i, j] = self._inbetween_contains(seg_modes[i], seg_modes[j], mode)
            self._contains_cache[key] = contains
        return contains

    def _inbetween_contains(self, start_mode, end_mode, mode):
        """`mode in get_inbetween_modes(start_mode, end_mode)`, with Mode.__eq__ semantics, via O(1) prefilter."""
        key = start_mode.id, end_mode.id
        entry = self._inbetween_hashes.get(key)
        if entry is None:
            modes = self._cached_inbetween_modes(start_mode, end_mode)
            entry = self._inbetween_hashes[key] = (
                frozenset(hash(m) for m in modes),
                frozenset(m.id for m in modes),
            )
        hashes, ids = entry
        if mode.id in ids:
            return True
        if hash(mode) not in hashes:
            return False
        return mode in self._cached_inbetween_modes(start_mode, end_mode)

    def _interval_mode(self, reached_modes, path, start, end, cache, requested_mode=None):
        if not self.locally_informed_sampling:
            modes = reached_modes
        else:
            key = path[start].mode, path[end].mode
            if key not in cache:
                cache[key] = self._cached_inbetween_modes(*key)
            modes = cache[key]
        if requested_mode is not None:
            return requested_mode if requested_mode in modes else None
        return random.choice(modes) if modes else None

    def _project_candidates(self, rows, project):
        """Project before checking costs; rejected proposals are discarded."""
        projected = []
        for row in rows:
            q = project(self.env.start_pos.from_flat(row.copy()))
            if q is not None:
                projected.append(q.state())
        return np.asarray(projected).reshape((-1, rows.shape[1]))

    def _filter_by_bounds_and_cost(self, rows, endpoints, budget):
        """Reject invalid bounds and costs before constructing collision queries."""
        rows = np.asarray(rows, dtype=float)
        valid = (np.all(np.isfinite(rows), axis=1)
                 & np.all(rows >= self.lower, axis=1)
                 & np.all(rows <= self.upper, axis=1))
        rows = rows[valid]
        if not len(rows):
            return rows
        cost = self.env.cost
        if (type(cost).batch_lower_bound is JointSpaceLength.batch_lower_bound
                and isinstance(self.env.start_pos, NpConfiguration)):
            # JointSpaceLength's own batch bound, on the arrays it would build from Configuration objects (bit-identical).
            slices = self.env.start_pos._array_slice
            scales = cost.scale_vector(rows.shape[1]) if cost.joint_scales is not None else None
            if scales is not None:
                costs = sum(_batch_config_cost_impl(
                    (rows - np.asarray(endpoint, dtype=np.float64)) * scales, slices,
                    cost.metric, cost.reduction, cost.sum_weight)
                    for endpoint in endpoints)
            else:
                costs = sum(_batch_config_cost_impl(rows - np.asarray(endpoint, dtype=np.float64), slices,
                                                    cost.metric, cost.reduction, cost.sum_weight)
                            for endpoint in endpoints)
            return rows[np.isfinite(costs) & (costs < budget)]
        candidates = [self.env.start_pos.from_flat(row) for row in rows]
        costs = sum(np.asarray(self.env.cost.batch_lower_bound(
            candidates, [self.env.start_pos.from_flat(endpoint)] * len(candidates)))
                    for endpoint in endpoints)
        return rows[np.isfinite(costs) & (costs < budget)]

    def _reuse_setup(self, key, create, stateful=False):
        """Bounded geometry cache; stateful proposals restart from pristine setup."""
        if not self.cache_setup:
            return create()
        if key in self._setup_cache:
            value = self._setup_cache.pop(key)
            self._setup_cache[key] = value
            if not stateful:
                return value
            return value.clone() if hasattr(value, "clone") else deepcopy(value)
        value = create()
        self._setup_cache[key] = (
            (value.clone() if hasattr(value, "clone") else deepcopy(value))
            if stateful else value
        )
        if len(self._setup_cache) > 64:
            self._setup_cache.popitem(last=False)
        return value

    def _proposal_geometry_key(self, endpoints, budget):
        return (endpoints.shape, endpoints.tobytes(), float(budget), self.cost_settings,
                self.env.start_pos._array_slice.tobytes(),
                self.lower.tobytes(), self.upper.tobytes())

    def _prepare_proposal(self, endpoints, budget, mode, direct, seed_q=None):
        if not direct or self.cost_settings is None:
            return None
        active = self.constraint_provider.for_mode(mode)
        if self.affine_sampling:
            affine = self._prepare_affine_proposal(endpoints, budget, active, seed_q=seed_q)
            if affine is not None:
                return affine
        has_affine = bool(active.eq_aff or active.ineq_aff)
        if self.proposal == "hit_and_run" and not has_affine:
            if np.random.random() >= 0.1:
                try:
                    return JointCostSampler(self.env, endpoints, budget,
                                            self.cost_settings, self.walk_steps)
                except ValueError:
                    pass
        if not self.cost_settings[0] or np.any(self.lower == self.upper):
            return None
        key = ("phs", self._proposal_geometry_key(endpoints, budget))
        return self._reuse_setup(key, lambda: self._prepare_phs(endpoints, budget))

    def _prepare_phs(self, endpoints, budget):
        distances = np.array([np.linalg.norm(endpoints[1, s:e] - endpoints[0, s:e])
                              for s, e in self.env.start_pos._array_slice])
        proposals = []
        for i, (start, end) in enumerate(self.env.start_pos._array_slice):
            bound = budget if self.cost_settings[1] else budget - (distances.sum() - distances[i])
            try:
                proposals.append(PreparedBoundedPHS.from_endpoints(
                    endpoints[0, start:end], endpoints[1, start:end], bound,
                    self.lower[start:end], self.upper[start:end]))
            except ValueError:
                return []
        return proposals

    def _prepare_affine_proposal(self, endpoints, budget, active, fixed=None, seed_q=None):
        has_affine = bool(active.eq_aff or active.ineq_aff)
        if (self.local_share > 0 and fixed and self.affine_sampling and self.cost_settings is not None
                and not has_affine):
            return self._prepare_pinned_proposal(endpoints, budget, active, fixed)
        if not self.affine_sampling or self.cost_settings is None or not has_affine:
            return None
        walk = self.proposal == "hit_and_run" and np.random.random() >= 0.1
        fixed = fixed or {}
        if walk and seed_q is not None:
            try:
                return self._make_affine_proposal(
                    endpoints, budget, active, fixed, walk, seed_q=seed_q)
            except (ValueError, np.linalg.LinAlgError):
                pass
        # Constraint sets are immutable; provider.clear() supplies new identities.
        key = ("affine", active, tuple(fixed.items()), self.walk_steps, walk,
               self._proposal_geometry_key(endpoints, budget))
        try:
            return self._reuse_setup(key, lambda: self._make_affine_proposal(
                endpoints, budget, active, fixed, walk), stateful=True)
        except (ValueError, np.linalg.LinAlgError):
            # Preparation failure is not proof that the region is empty.
            return None

    def _prepare_pinned_proposal(self, endpoints, budget, active, fixed):
        """Proposal for an unconstrained transition: the informed set with the switching robots at their goal.

        A transition sample has the coordinates of the robots that switch task pinned to the goal. Drawing from
        the informed set of all coordinates and pinning afterwards leaves almost nothing that passes the cost
        filter once intervals are local (0.35% on rai.cube_four). Here the candidates come from a hit-and-run walk
        in the set restricted to the pinned coordinates.

        The walk needs a feasible start, and the cheapest configuration of the pinned set is known (_pinned_seed).
        Without slack against it the set is empty or degenerate: [] is returned, nothing is drawn, and the caller
        moves on to the next interval. None: no proposal could be built; the caller falls back.
        """
        seed = self._pinned_seed(endpoints, fixed)
        slices = np.array(self.env.start_pos._array_slice, dtype=np.int64, order="C")
        a, b = np.array(endpoints, dtype=float, copy=True)
        if budget - joint_cost(seed, a, b, slices, *self.cost_settings) <= LOCAL_INTERVAL_MIN_SLACK * budget:
            return []
        key = ("pinned", tuple(fixed.items()), self.walk_steps,
               self._proposal_geometry_key(endpoints, budget))
        try:
            return self._reuse_setup(
                key,
                lambda: JointCostSampler.from_pinned(
                    self.env, endpoints, budget, self.cost_settings, fixed, seed,
                    steps=self.walk_steps, warmup_sweeps=2,
                ),
                stateful=True,
            )
        except ValueError:
            return None

    def _pinned_seed(self, endpoints, fixed):
        """The cheapest configuration between the interval's ends that has the pinned coordinates at the goal.

        The pinned robots are at the goal. Every other robot is on its straight line between the ends, at the
        fraction of the way that the pinned robots' first leg takes of their whole way (if another robot's line
        is longer than both legs together: the middle of the fractions that keep both legs below it). Its cost is
        the larger of the pinned legs and the longest straight line, plus the sum term of straight lines: the
        minimum over the set, for the max and for the sum reduction.
        """
        a, b = np.asarray(endpoints[0], dtype=float), np.asarray(endpoints[1], dtype=float)
        idx = np.fromiter(fixed, dtype=int); goal = np.fromiter(fixed.values(), dtype=float)
        first = last = longest = 0.0
        for s_, e_ in self.env.start_pos._array_slice:
            mask = (idx >= s_) & (idx < e_)
            if mask.any():
                via = a[s_:e_].copy(); via[idx[mask] - s_] = goal[mask]
                first = max(first, float(np.linalg.norm(via - a[s_:e_])))
                last = max(last, float(np.linalg.norm(b[s_:e_] - via)))
            else:
                longest = max(longest, float(np.linalg.norm(b[s_:e_] - a[s_:e_])))
        if first + last <= 0.0:
            fraction = 0.5
        elif longest <= first + last:
            fraction = first / (first + last)
        else:
            fraction = 0.5 * (first / longest + 1.0 - last / longest)
        seed = a + fraction * (b - a)
        seed[idx] = goal
        return seed

    def _make_affine_proposal(self, endpoints, budget, active, fixed, walk, reuse=None, seed_q=None):
        setup = None
        if self.reuse_affine_geometry if reuse is None else reuse:
            key = (active, tuple(fixed.items()))
            if key in self._affine_geometry:
                self.affine_geometry_stats['hits'] += 1
                self._affine_geometry.move_to_end(key)
            else:
                self.affine_geometry_stats['misses'] += 1
                self._affine_geometry[key] = AffineInformedSetup(active, fixed)
                if len(self._affine_geometry) > self.AFFINE_GEOMETRY_CACHE:
                    self._affine_geometry.popitem(last=False)
            setup = self._affine_geometry[key]
        warmup = 2 if seed_q is not None else None
        return AffineInformedSampler(self.env, active, fixed, endpoints, budget,
                                     self.cost_settings, self.walk_steps, walk,
                                     setup=setup, seed_q=seed_q, warmup_sweeps=warmup)

    def _draw_candidates(self, proposal, count):
        if proposal is None:
            return np.array([self.env.sample_config_uniform_in_limits().state().copy()
                             for _ in range(count)])
        if isinstance(proposal, (JointCostSampler, AffineInformedSampler)):
            return proposal.sample(count)
        if not proposal:
            return np.empty((0, len(self.lower)))
        parts = [p.sample(count, max_draws=4 * count)[0] for p in proposal]
        accepted = min(part.shape[1] for part in parts)
        return np.concatenate([part[:, :accepted] for part in parts], axis=0).T

    def _draw_nonlinear_informed_candidates(
        self, proposal, count, path, start, end, mode, endpoints, budget
    ):
        """Mix chord-biased perturbations of on-manifold path vertices with ambient informed draws."""
        interior = [
            (k, path[k].q.state())
            for k in range(start + 1, end)
            if path[k].mode == mode
        ]
        if not interior or count < 2:
            return self._draw_candidates(proposal, count)
        n_local = count // 2
        n_global = count - n_local
        a, b = endpoints[0], endpoints[1]
        straight = float(self.env.cost.lower_bound(path[start].q, path[end].q))
        slack = max(0.0, float(budget) - straight)
        sigma = min(0.25, max(0.02, 0.25 * slack))
        span = float(end - start)
        dim = len(a)
        local_rows = np.empty((n_local, dim), dtype=float)
        for idx_i in range(n_local):
            k, q_k = interior[random.randrange(len(interior))]
            u = (k - start) / span
            q_chord = (1.0 - u) * a + u * b
            alpha = np.random.uniform(0.15, 0.75)
            prop = (1.0 - alpha) * q_k + alpha * q_chord + np.random.normal(0.0, sigma, dim)
            local_rows[idx_i] = np.clip(prop, self.lower, self.upper)
        global_rows = self._draw_candidates(proposal, n_global)
        if len(global_rows) == 0:
            return local_rows
        return np.vstack((local_rows, global_rows))

    def _path_costs(self, path):
        """(edge costs, prefix sums) of the path, computed once per path object instead of on every call."""
        if path is not self._costs_path or len(path) != self._costs_len:
            segment_costs = self.env.cost.batch_edge_cost(path[:-1], path[1:])
            self._costs_path, self._costs_len = path, len(path)  # keeps the path alive: `is` is a safe test
            self._costs = (segment_costs, np.r_[0., np.cumsum(segment_costs)])
        return self._costs

    def generate_samples(
        self, reached_modes: List[Mode], batch_size: int, path: List[State],
        max_attempts_per_sample: int = 200, try_direct_sampling: bool = True,
        g=None, requested_mode: Optional[Mode] = None, seed: Optional[int] = None,
        *, max_samples: Optional[int] = None, project_candidate=None, should_stop=None,
    ) -> List[State]:
        """Return states from at most batch_size informed intervals.

        max_samples limits returned states (default: batch_size). Use the requested
        mode directly, skipping incompatible intervals. Without a requested mode,
        draw one from the interval.
        Bounds/costs are filtered in batches; collision queries retain draw order.
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        sample_limit = batch_size if max_samples is None else max_samples
        if len(path) < 2 or not reached_modes or sample_limit <= 0:
            return []
        self._requested_mode = (requested_mode if self.mode_aware_intervals and self.locally_informed_sampling
                                else None)
        segment_costs, prefix = self._path_costs(path)
        mode_cache = {}
        samples = []
        for _ in range(batch_size):
            if should_stop is not None and should_stop():
                return samples
            interval = self._select_interval(path, prefix)
            if interval is None:
                break
            start, end = interval
            mode = self._interval_mode(
                reached_modes, path, start, end, mode_cache, requested_mode)
            if mode is None:
                continue
            endpoints = np.array([path[start].q.state(), path[end].q.state()])
            budget = prefix[end] - prefix[start]
            active = self.constraint_provider.for_mode(mode) if project_candidate is not None else None
            is_nl = active is not None and active.has_nonlinear
            interior = (
                [(k, path[k].q.state()) for k in range(start + 1, end) if path[k].mode == mode]
                if (active is not None and (active.eq_aff or active.ineq_aff))
                else []
            )
            seed_q = interior[len(interior) // 2][1] if interior else None
            proposal = self._prepare_proposal(
                endpoints, budget, mode, try_direct_sampling, seed_q=seed_q
            )
            needs_project = (
                project_candidate is not None
                and active is not None
                and (
                    is_nl
                    or (bool(active.constraints) and not isinstance(proposal, AffineInformedSampler))
                )
            )
            found = False
            for offset in range(0, max_attempts_per_sample, self.proposal_batch_size):
                count = min(self.proposal_batch_size, max_attempts_per_sample - offset)
                if should_stop is not None and should_stop():
                    return samples
                if needs_project and is_nl:
                    rows = self._draw_nonlinear_informed_candidates(
                        proposal, count, path, start, end, mode, endpoints, budget
                    )
                else:
                    rows = self._draw_candidates(proposal, count)
                mb = self.env.mode_sampling_bounds(mode)
                if mb is not None and len(rows) > 0:
                    rows = np.clip(rows, mb[0], mb[1])
                if needs_project:
                    for row in rows:
                        if should_stop is not None and should_stop():
                            return samples
                        q = project_candidate(self.env.start_pos.from_flat(row.copy()), mode)
                        if q is None:
                            continue
                        if not len(self._filter_by_bounds_and_cost(
                                q.state().reshape(1, -1), endpoints, budget)):
                            continue
                        state = State(q, mode)
                        if (self.include_lb
                                and not self.can_improve(state, path, start, end, segment_costs, g)):
                            continue
                        if not self.env.is_collision_free(q, mode):
                            continue
                        samples.append(state)
                        found = True
                        if len(samples) == sample_limit:
                            return samples
                else:
                    filtered = self._filter_by_bounds_and_cost(rows, endpoints, budget)
                    need = sample_limit - len(samples)
                    if (
                        need > 1
                        and len(filtered) >= 8
                        and getattr(self.env, "has_fast_batch_collision", False)
                    ):
                        # Only batch when multiple samples are needed (avoids discarding
                        # extra valid hits in a SIMD wave when sample_limit == 1).
                        if self.include_lb:
                            cand_states = []
                            cand_rows = []
                            for row in filtered:
                                q = self.env.start_pos.from_flat(row.copy())
                                state = State(q, mode)
                                if self.can_improve(state, path, start, end, segment_costs, g):
                                    cand_states.append(state)
                                    cand_rows.append(row)
                            if cand_rows:
                                arr = np.asarray(cand_rows, dtype=np.float64)
                                wave = max(8, min(len(arr), 2 * need))
                                for w0 in range(0, len(arr), wave):
                                    valid = self.env.batch_is_collision_free(arr[w0 : w0 + wave], mode)
                                    for idx_v in np.flatnonzero(valid):
                                        samples.append(cand_states[w0 + int(idx_v)])
                                        found = True
                                        if len(samples) == sample_limit:
                                            return samples
                        else:
                            wave = max(8, min(len(filtered), 2 * need))
                            for w0 in range(0, len(filtered), wave):
                                chunk = filtered[w0 : w0 + wave]
                                valid = self.env.batch_is_collision_free(chunk, mode)
                                for idx_v in np.flatnonzero(valid):
                                    q = self.env.start_pos.from_flat(chunk[idx_v])
                                    samples.append(State(q, mode))
                                    found = True
                                    if len(samples) == sample_limit:
                                        return samples
                    else:
                        for row in filtered:
                            q = self.env.start_pos.from_flat(row.copy())
                            state = State(q, mode)
                            if (self.include_lb
                                    and not self.can_improve(state, path, start, end, segment_costs, g)):
                                continue
                            if not self.env.is_collision_free(q, mode):
                                continue
                            samples.append(state)
                            found = True
                            if len(samples) == sample_limit:
                                return samples
                if found:
                    break
        # Visualize graph samples per robot (first two or three coordinates).
        # import matplotlib.pyplot as plt
        # fig, ax = plt.subplots()
        # for robot in range(len(self.env.robots)):
        #     points = np.array([state.q[robot] for state in samples])
        #     ax.scatter(points[:, 0], points[:, 1], label=str(robot))
        # ax.legend()
        # plt.show()
        # fig = plt.figure()
        # ax = fig.add_subplot(projection="3d")
        # robot = 0
        # points = np.array([state.q[robot] for state in samples])
        # ax.scatter(points[:, 0], points[:, 1], points[:, 2])
        # plt.show()
        return samples

    def generate_transitions(
        self, reached_modes: List[Mode], batch_size: int, path: List[State],
        max_attempts_per_sample: int = 100, g=None,
        requested_mode: Optional[Mode] = None, seed: Optional[int] = None,
        *, max_samples: Optional[int] = None, project_transition=None, should_stop=None,
        validate_successor=None,
    ) -> List[Tuple[Configuration, Mode, List[Mode]]]:
        """Return (configuration, mode, successor modes) transition samples.

        Search at most batch_size intervals; return at most max_samples results
        (default: batch_size). Use the requested mode, or sample an interval mode.
        Free coordinates share a goal; joint limits are checked after insertion.
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        sample_limit = batch_size if max_samples is None else max_samples
        if len(self.env.tasks) == 1 or len(path) < 2 or not reached_modes or sample_limit <= 0:
            return []
        prefix = self._path_costs(path)[1]
        self._transition_mode = requested_mode
        mode_cache = {}
        transitions = []
        for _ in range(batch_size):
            if should_stop is not None and should_stop():
                return transitions
            interval = self._select_interval(path, prefix, transitions=True)
            if interval is None:
                break
            start, end = interval
            if requested_mode is not None:
                mode = requested_mode
            else:
                mode = self._interval_mode(reached_modes, path, start, end, mode_cache)
            if mode is None or self.env.is_terminal_mode(mode):
                continue
            combinations = self.env.get_valid_next_task_combinations(mode)
            if len(combinations) == 0:
                continue
            next_ids = random.choice(combinations)
            task = self.env.get_active_task(mode, next_ids)
            indices = np.concatenate([self.env.robot_idx[r] for r in task.robots]).astype(int)
            endpoints = np.array([path[start].q.state(), path[end].q.state()])
            budget = prefix[end] - prefix[start]
            check_pinned_lb = (
                type(self.env.cost).batch_lower_bound is JointSpaceLength.batch_lower_bound
            )

            def _goal_feasible(goal_vec):
                if (not np.all(np.isfinite(goal_vec))
                        or np.any(goal_vec < self.lower[indices])
                        or np.any(goal_vec > self.upper[indices])):
                    return False
                if check_pinned_lb:
                    # Every candidate has the goal at `indices` (project_transition preserves
                    # pinned task.robots coordinates). Moving only those coordinates gives a
                    # lower bound on any candidate's cost between the interval's endpoints.
                    pinned = endpoints.copy()
                    pinned[:, indices] = goal_vec
                    if (self.env.cost.lower_bound(path[start].q, self.env.start_pos.from_flat(pinned[0]))
                            + self.env.cost.lower_bound(self.env.start_pos.from_flat(pinned[1]), path[end].q)
                            >= budget):
                        return False
                return True

            if isinstance(task.goal, GoalSet) and len(task.goal.goals) > 0:
                feasible_indices = []
                feasible_goals = []
                for g_idx, g_raw in enumerate(task.goal.goals):
                    g_vec = np.asarray(g_raw, dtype=float).reshape(-1)
                    if _goal_feasible(g_vec):
                        feasible_indices.append(g_idx)
                        feasible_goals.append(g_vec)
                if not feasible_goals:
                    continue
                if self.goal_set_bounds is not None:
                    goal = self.goal_set_bounds.sample_feasible_goal(
                        task, feasible_indices, feasible_goals
                    )
                else:
                    goal = random.choice(feasible_goals)
            else:
                goal = np.asarray(task.goal.sample(mode)).reshape(-1)
                if not _goal_feasible(goal):
                    continue
            active = self.constraint_provider.for_transition(mode, next_ids)
            fixed_map = dict(zip(indices, goal))
            trans_anchors = []
            if active.has_nonlinear or active.eq_aff or active.ineq_aff:
                target_ids = tuple(next_ids)
                for k in range(start, min(end, len(path) - 1)):
                    if (path[k].mode == mode and path[k + 1].mode != mode
                            and tuple(path[k + 1].mode.task_ids) == target_ids):
                        q_k = path[k].q.state()
                        if np.allclose(q_k[indices], goal, atol=1e-7):
                            trans_anchors.append(q_k)
            seed_q = trans_anchors[0] if trans_anchors else None
            proposal = None
            if self.affine_sampling and self.cost_settings is not None:
                proposal = self._prepare_affine_proposal(
                    endpoints, budget, active, fixed_map, seed_q=seed_q
                )
            if (proposal is None and self.informed_transitions
                    and not (active.eq_aff or active.ineq_aff)):
                proposal = self._prepare_proposal(endpoints, budget, mode, True)
            nl_anchors = trans_anchors if (project_transition is not None and active.has_nonlinear) else []
            pinned_target = self._pinned_seed(endpoints, fixed_map) if nl_anchors else None
            found = False
            for offset in range(0, max_attempts_per_sample, self.proposal_batch_size):
                count = min(self.proposal_batch_size, max_attempts_per_sample - offset)
                if should_stop is not None and should_stop():
                    return transitions
                if nl_anchors and count >= 2:
                    n_local = count // 2
                    n_global = count - n_local
                    straight = float(self.env.cost.lower_bound(path[start].q, path[end].q))
                    sigma = min(0.25, max(0.02, 0.25 * max(0.0, float(budget) - straight)))
                    local_rows = np.empty((n_local, len(self.lower)), dtype=float)
                    for idx_i in range(n_local):
                        q_k = nl_anchors[random.randrange(len(nl_anchors))]
                        alpha = np.random.uniform(0.10, 0.50)
                        prop = (
                            (1.0 - alpha) * q_k
                            + alpha * pinned_target
                            + np.random.normal(0.0, sigma, len(self.lower))
                        )
                        local_rows[idx_i] = np.clip(prop, self.lower, self.upper)
                    global_rows = self._draw_candidates(proposal, n_global)
                    rows = (
                        np.vstack((local_rows, global_rows))
                        if len(global_rows)
                        else local_rows
                    )
                else:
                    rows = self._draw_candidates(proposal, count)
                mb = self.env.mode_sampling_bounds(mode)
                if mb is not None and len(rows) > 0:
                    rows = np.clip(rows, mb[0], mb[1])
                rows[:, indices] = goal
                if project_transition is not None:
                    for row in rows:
                        if should_stop is not None and should_stop():
                            return transitions
                        q = project_transition(
                            self.env.start_pos.from_flat(row.copy()), mode, next_ids, task)
                        if q is None:
                            continue
                        if not len(self._filter_by_bounds_and_cost(
                                q.state().reshape(1, -1), endpoints, budget)):
                            continue
                        if not self.env.is_collision_free(q, mode):
                            continue
                        next_modes = self.env.get_next_modes(q, mode)
                        if validate_successor is not None and next_ids and not any(
                            tuple(m.task_ids) == tuple(next_ids) and validate_successor(q, m)
                            for m in next_modes
                        ):
                            continue
                        improving = [m for m in next_modes if not self.include_lb
                                     or self.can_transition_improve((q, mode, m), path, start, end, g)]
                        if not improving:
                            continue
                        transitions.append((q, mode, improving))
                        if len(transitions) == sample_limit:
                            return transitions
                        found = True
                        break
                else:
                    filtered = self._filter_by_bounds_and_cost(rows, endpoints, budget)
                    if (
                        sample_limit - len(transitions) > 1
                        and len(filtered) >= 8
                        and getattr(self.env, "has_fast_batch_collision", False)
                    ):
                        wave = min(len(filtered), 8)
                        for w0 in range(0, len(filtered), wave):
                            chunk = filtered[w0 : w0 + wave]
                            valid = self.env.batch_is_collision_free(chunk, mode)
                            for idx_v in np.flatnonzero(valid):
                                q = self.env.start_pos.from_flat(chunk[idx_v])
                                next_modes = self.env.get_next_modes(q, mode)
                                if validate_successor is not None and next_ids and not any(
                                    tuple(m.task_ids) == tuple(next_ids) and validate_successor(q, m)
                                    for m in next_modes
                                ):
                                    continue
                                improving = [m for m in next_modes if not self.include_lb
                                             or self.can_transition_improve((q, mode, m), path, start, end, g)]
                                if not improving:
                                    continue
                                transitions.append((q, mode, improving))
                                if len(transitions) == sample_limit:
                                    return transitions
                                found = True
                                break
                            if found:
                                break
                    else:
                        for row in filtered:
                            q = self.env.start_pos.from_flat(row.copy())
                            if not self.env.is_collision_free(q, mode):
                                continue
                            next_modes = self.env.get_next_modes(q, mode)
                            if validate_successor is not None and next_ids and not any(
                                tuple(m.task_ids) == tuple(next_ids) and validate_successor(q, m)
                                for m in next_modes
                            ):
                                continue
                            improving = [m for m in next_modes if not self.include_lb
                                         or self.can_transition_improve((q, mode, m), path, start, end, g)]
                            if not improving:
                                continue
                            transitions.append((q, mode, improving))
                            if len(transitions) == sample_limit:
                                return transitions
                            found = True
                            break
                if found:
                    break
        return transitions
