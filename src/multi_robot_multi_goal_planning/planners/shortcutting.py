import heapq
import time
import random

import numpy as np

from typing import Callable, List, Optional

from multi_robot_multi_goal_planning.problems.planning_env import State, BaseProblem

from multi_robot_multi_goal_planning.problems.core.configuration import config_dist
from .shortcutting_compatible import CompatibleSubsetProposer
from .shortcutting_nonlinear import project_segment, segment_satisfied
from .shortcutting_affine import AffineIndexGroups, CoordinateProposals, shortcut_atoms
from multi_robot_multi_goal_planning.problems.constraint_set import ConstraintProvider
from multi_robot_multi_goal_planning.problems.util import interpolate_path, path_cost


def _path_constraint_provider(env, path):
    provider = ConstraintProvider(env)
    required = provider.required_types()
    if not required:
        return None
    if not provider.path_satisfied(path):
        raise ValueError("Input path violates constraints or bounds")
    return provider


def single_mode_shortcut(env: BaseProblem, path: List[State], max_iter: int = 1000,
                        *, nonlinear_projection="backtracking"):
    """
    Shortcutting the composite path a single mode at a time.
    I.e. we never shortcut over mode transitions, even if it would be possible.

    Works by randomly sampling indices of the path, and attempting to do a shortcut if it is in the same mode.
    """
    constraints = _path_constraint_provider(env, path)
    nonlinear = constraints is not None and any(
        constraints.for_mode(state.mode).has_nonlinear for state in path)
    if nonlinear_projection not in ("backtracking", "slsqp_bands"):
        raise ValueError("Unknown nonlinear projection method")
    new_path = (_interpolate_compatible_path(
        env, path, 0.05, env.collision_resolution, env.collision_tolerance, constraints,
    ) if nonlinear else interpolate_path(path, 0.05))

    cur_cost = path_cost(new_path, env.cost)
    costs = [cur_cost]
    times = [0.0]

    start_time = time.time()

    cnt = 0

    for _ in range(max_iter):
        i = np.random.randint(0, len(new_path))
        j = np.random.randint(0, len(new_path))

        if i > j:
            tmp = i
            i = j
            j = tmp

        if abs(j - i) < 2:
            continue

        if any(state.mode != new_path[i].mode for state in new_path[i:j + 1]):
            continue

        q0 = new_path[i].q
        q1 = new_path[j].q
        mode = new_path[i].mode

        candidate = _shortcut_candidate(env, new_path, i, j, range(len(env.robots)))
        interval_nonlinear = nonlinear and constraints.for_mode(mode).has_nonlinear
        if interval_nonlinear:
            candidate = project_segment(constraints, candidate, range(len(q0.state())),
                                        nonlinear_projection)
            if candidate is None or not segment_satisfied(
                    constraints, candidate, env.collision_resolution):
                continue
        # Evaluate the representation that will actually be retained.
        if path_cost(candidate, env.cost) >= path_cost(
            new_path[i:j + 1], env.cost
        ):
            continue

        cnt += 1

        robots_to_shortcut = [r for r in range(len(env.robots))]
        if False:
            random.shuffle(robots_to_shortcut)
            num_robots = np.random.randint(0, len(robots_to_shortcut))
            robots_to_shortcut = robots_to_shortcut[:num_robots]

        if interval_nonlinear:
            free, _ = _check_shortcut(env, candidate, env.collision_resolution,
                                      env.collision_tolerance, False)
            if free:
                new_path[i:j + 1] = candidate
            times.append(time.time() - start_time)
            costs.append(path_cost(new_path, env.cost))
            continue

        # this is wrong for partial shortcuts atm.
        if constraints is not None and not constraints.for_mode(mode).edge_satisfied(q0, q1):
            continue
        if env.is_edge_collision_free(
            q0,
            q1,
            mode,
            resolution=env.collision_resolution,
            tolerance=env.collision_tolerance,
        ):
            new_path[i:j + 1] = candidate

        current_time = time.time()
        times.append(current_time - start_time)
        costs.append(path_cost(new_path, env.cost))

    return new_path, [costs, times]


def constant_task_runs(path: List[State], robot: int, min_span: int = 2):
    """
    The index ranges over which the task of `robot` does not change.

    Returns maximal contiguous runs as inclusive (first, last) index pairs.
    A run must span at least min_span edges. Equal task IDs separated by a
    different task belong to separate runs.
    """
    task_ids = [s.mode.task_ids[robot] for s in path]

    runs = []
    start = 0
    for k in range(1, len(path) + 1):
        if k == len(path) or task_ids[k] != task_ids[start]:
            if k - 1 - start >= min_span:
                runs.append((start, k - 1))
            start = k

    return runs


def _shortcut_candidate(env, path, first, last, robots=(), *, indices=None):
    """Straighten selected coordinates without moving mode-switch duplicates."""
    start, end = path[first].q, path[last].q
    if indices is None:
        indices = [idx for r in robots for idx in env.robot_idx[env.robots[r]]]
    indices = np.asarray(indices, dtype=int)
    # A mode switch is not a motion step, including at either interval end.
    progress = np.r_[0, np.cumsum([
        path[k].mode == path[k - 1].mode for k in range(first + 1, last + 1)
    ])]
    selected_start = start.state()[indices]
    selected_end = end.state()[indices]
    delta = selected_end - selected_start
    candidate = []
    for offset, step in enumerate(progress):
        flat = path[first + offset].q.state().copy()
        if progress[-1]:
            if step == 0:
                flat[indices] = selected_start
            elif step == progress[-1]:
                flat[indices] = selected_end
            else:
                flat[indices] = selected_start + delta * (step / progress[-1])
        candidate.append(State(start.from_flat(flat), path[first + offset].mode))
    return candidate


def full_run_gain(env: BaseProblem, path: List[State], robot: int, lo: int, hi: int,
                  *, indices=None) -> float:
    """Composite-cost decrease from straightening a robot or selected coordinates.

    This evaluates the candidate's cost without collision checking. The result
    can be negative, even when that robot's individual path becomes shorter.
    """
    candidate = _shortcut_candidate(env, path, lo, hi, (robot,), indices=indices)
    return (path_cost(path[lo:hi + 1], env.cost)
            - path_cost(candidate, env.cost))


def _check_shortcut(env, candidate, resolution, tolerance, observe_failure, ordered=False):
    """Check a candidate and optionally locate the first reported failure.

    The failure offset identifies a failing state or the start of a failing
    edge in the candidate. It is None if the checker cannot identify one.
    Observation wrappers are removed even when collision checking raises.
    """
    failing_q = [None]
    originals = {}
    missing = object()
    if observe_failure:
        for name in ("is_edge_collision_free", "is_collision_free"):
            original = getattr(env, name)
            originals[name] = env.__dict__.get(name, missing)
            def observe(q, *args, _check=original, **kwargs):
                free = _check(q, *args, **kwargs)
                if not free:
                    failing_q[0] = q
                return free
            setattr(env, name, observe)
    try:
        options = dict(check_edges_in_order=True, binary_order=False) if ordered else {}
        free = env.is_path_collision_free(
            candidate, resolution=resolution, tolerance=tolerance,
            check_start_and_end=False, **options,
        )
    finally:
        for name, original in originals.items():
            if original is missing:
                delattr(env, name)
            else:
                setattr(env, name, original)
    failure = next((k for k, state in enumerate(candidate)
                    if state.q is failing_q[0]), None) if not free else None
    return free, failure


# The last path robot_mode_shortcut returned, its env, a snapshot of its states, and the settings it was validated
# with. Its edges passed this call's checks (the path check below or the shortcut checks), so when the next call gets
# the same path back and subdivides nothing, the full path check would only repeat them.
_certified = None


def _path_snapshot(path):
    return (b"".join(state.q.state().tobytes() for state in path), tuple(id(state.mode) for state in path))


def _interpolate_compatible_path(env, path, spacing, resolution, tolerance, constraints=None, certified=False):
    """Keep mode boundaries intact; retain raw edges if subdivision is invalid.

    certified: the path's edges already passed these checks at these settings (the previous call's output); if no
    edge is subdivided the dense path equals it and is returned without checking it again.
    """
    dense = []
    subdivided = False
    for start, end in zip(path, path[1:]):
        steps = (max(1, int(config_dist(start.q, end.q, "max") / spacing))
                 if start.mode == end.mode else 1)
        subdivided |= steps > 1
        delta = (end.q.state() - start.q.state()) / steps
        for k in range(steps):
            dense.append(State(start.q.from_flat(start.q.state() + delta * k), start.mode))
    dense.append(State(path[-1].q.from_flat(path[-1].q.state().copy()), path[-1].mode))
    if certified and not subdivided:
        return dense
    options = dict(resolution=resolution, tolerance=tolerance,
                   check_start_and_end=True, check_edges_in_order=True, binary_order=False)
    if ((constraints is None or segment_satisfied(constraints, dense, resolution))
            and env.is_path_collision_free(dense, **options)):
        return dense
    if ((constraints is not None and not segment_satisfied(constraints, path, resolution))
            or not env.is_path_collision_free(path, **options)):
        raise ValueError("Input path failed constraint or collision validation at the configured resolution")
    return [State(state.q.from_flat(state.q.state().copy()), state.mode) for state in path]


def robot_mode_shortcut(
    env: BaseProblem,
    path: List[State],
    max_iter: int = 1000,
    resolution=0.001,
    tolerance=0.01,
    robot_choice = "round_robin",
    interpolation_resolution: float=0.5,
    max_attempts: Optional[int] = None,
    run_choice: str = "tree_compatible",
    *,
    deadline: Optional[float] = None,
    statistics: Optional[dict] = None,
    nonlinear_projection: str = "backtracking",
    should_stop: Optional[Callable[[], bool]] = None,
):
    """Reduce path cost by straightening robots within constant-task runs.

    Selected robots are interpolated between two path indices; other robots
    retain their coordinates. Candidates must reduce env.batch_config_cost
    and pass collision checking at resolution/tolerance before being applied.
    Input paths must represent mode switches with duplicate configurations.

    The tree proposes entire single-robot runs, longest first, and splits
    colliding intervals at observed failure indices. Compatible-subset sampling
    chooses a subset size, robot subset, compatible run, and endpoint indices
    uniformly at each level. A compatible run contains no task change for any
    selected robot; subsets are neither enumerated nor cached.

    run_choice selects the proposal schedule:
      - tree_compatible (default): alternate tree and compatible-subset draws, then use
        subsets alone when the tree is exhausted.
      - tree_then_compatible: exhaust the tree, then sample compatible subsets.
      - compatible: sample compatible subsets only.
      - tree: exhaust the tree, then use single-robot gain scheduling.
      - atom_tree: the same tree/gain schedule over equality-coupled coordinate
        groups sharing a robot set, keeping private arm coordinates separate.
      - gain: use single-robot gain scheduling only.
      - tree_random: exhaust the tree, then use span scheduling.
      - span: use span scheduling only.
      - index_endpoints: random coordinate subset and path endpoints; close
        the subset over equality supports active within that interval.
      - index_compatible: random equality-closed coordinate subset and run.
      - index_tree: alternate full/block tree intervals and coordinate subsets.
      - index_full: alternate full configurations and coordinate subsets.
      - mechanism_compatible: sample groups of equality blocks sharing the
        same owning robots, such as a shared base or a private arm.
      - mechanism_full: alternate full configurations and mechanism groups.
      - full / full_compatible: full configurations with endpoints / runs.

    Index/full policies ignore robot_choice. Compatible index policies close
    groups over all path modes; every touched robot must keep its task. Tree
    roots are full configurations and equality-connected blocks; failed index
    tree intervals split at their midpoint. Affine-only intervals reject
    inequality violations. Nonlinear intervals project selected coordinates,
    preserve endpoints and mode switches, and recheck polyline cost and edges.

    Gain scheduling ranks runs by potential cost decrease, acceptance evidence,
    and draw count; overlapping gains are updated after accepted shortcuts.
    Span scheduling selects robots according to robot_choice (round_robin or
    random), then maximizes run span divided by one plus its draw count.

    max_iter bounds collision-checked proposals. max_attempts bounds draws,
    including rejected pairs; its default is max(2500, 5 * max_iter).
    All policies require a strictly positive cost improvement.
    deadline is an absolute time.monotonic() limit; should_stop can cancel work.
    statistics, if supplied, receives draw/check/acceptance counts.
    Returns the copied path and [costs, elapsed_times].
    """
    start_time = time.monotonic()
    def stopped():
        return ((deadline is not None and time.monotonic() >= deadline)
                or (should_stop is not None and should_stop()))

    use_atoms = run_choice == 'atom_tree'
    if use_atoms:
        run_choice = 'tree'
    index_policies = {"index_compatible": ("compatible", "index_groups"),
                      "index_tree": ("tree_group", "index_groups"),
                      "index_full": ("full_group", "index_groups"),
                      "full_compatible": ("compatible", "full"),
                      "mechanism_compatible": ("mechanism_group", "index_groups"),
                      "mechanism_full": ("full_mechanism", "index_groups")}
    coordinate_policy = run_choice in (*index_policies, "index_endpoints", "full")
    stats = dict(draws=0, compatible=0, checked=0, accepted=0, constraint=0, cost=0,
                 projection=0, accepted_nonlinear=0)
    if statistics is not None:
        statistics.update(stats)
    schedules = {"tree_compatible": "interleaved", "tree_then_compatible": "sequenced",
                 "compatible": "subset"}
    if run_choice not in ("tree", "tree_random", "gain", "span", *schedules) and not coordinate_policy:
        raise ValueError(f"Unknown run_choice: {run_choice}")
    if not path:
        return [], [[0.0], [0.0]]
    if interpolation_resolution <= 0 or not np.isfinite(interpolation_resolution):
        raise ValueError("interpolation_resolution must be finite and positive")
    if nonlinear_projection not in ("backtracking", "slsqp_bands"):
        raise ValueError("Unknown nonlinear projection method")
    constraints = _path_constraint_provider(env, path)
    has_nonlinear = constraints is not None and any(
        constraints.for_mode(state.mode).has_nonlinear for state in path)
    scalable = run_choice in schedules
    # Keep the original edge partition. The input edges have already been
    # collision checked, while joining collinear edges changes the collision
    # checker's discretization and can turn a certified path into an invalid one.
    global _certified
    certify_key = (interpolation_resolution, resolution, tolerance, has_nonlinear)
    certified = (
        _certified is not None
        and _certified[0] is path
        and _certified[1] is env
        and _certified[3] == certify_key
        and _certified[2] == _path_snapshot(path)
    )
    new_path = _interpolate_compatible_path(
        env, path, interpolation_resolution, resolution, tolerance,
        constraints if has_nonlinear else None, certified=certified,
    )
    if has_nonlinear:
        nonlinear_prefix = np.r_[0, np.cumsum([
            constraints.for_mode(state.mode).has_nonlinear for state in new_path
        ])]
    
    cur_cost = path_cost(new_path, env.cost)
    costs = [cur_cost]
    times = [0.0]

    cnt = 0
    if max_attempts is None:
        max_attempts = max(250 * 10, 5 * max_iter)
    iter = 0

    rr_robot = 0

    # the ranges each robot may be shortcut within, and how often we have drawn from each of them
    atoms = atom_robots = None
    if use_atoms:
        atoms, atom_robots = shortcut_atoms(env, new_path)
        runs = []
        for owners in atom_robots:
            signatures = [tuple(s.mode.task_ids[r] for r in owners) for s in new_path]
            boundaries = [0] + [i for i in range(1, len(signatures))
                                if signatures[i] != signatures[i-1]] + [len(signatures)]
            runs.append([(a, b-1) for a, b in zip(boundaries[:-1], boundaries[1:]) if b-a >= 3])
    else:
        runs = [constant_task_runs(new_path, r) for r in range(len(env.robots))]

    def run_gain(unit, first, last):
        return full_run_gain(env, new_path, unit, first, last,
                             indices=atoms[unit] if atoms is not None else None)

    runs_used = [[0] * len(r) for r in runs]

    if not any(runs) and not coordinate_policy:
        _certified = (new_path, env, _path_snapshot(new_path), certify_key)
        return new_path, [costs, times]

    proposer = (CompatibleSubsetProposer(
        new_path, runs, np.random.default_rng(np.random.randint(0, 2**32)), schedules[run_choice],
    ) if scalable else None)
    coordinate_proposer = (CoordinateProposals(env, new_path, *index_policies[run_choice])
                           if run_choice in index_policies else None)
    index_groups = (AffineIndexGroups(env, new_path)
                    if run_choice == "index_endpoints" else None)
    gains = runs_prop = runs_acc = None
    tree_heap = []
    tree_serial = 0

    if run_choice == "gain":
        # remaining gain per (robot, run), and a floor so converged runs keep a small
        # exploration share instead of never being drawn again
        gains = [
            [max(0.0, run_gain(r, lo, hi)) for lo, hi in runs[r]]
            for r in range(len(runs))
        ]
        all_gains = [g for per_robot in gains for g in per_robot]
        mean_gain = sum(all_gains) / len(all_gains)
        gain_floor = 0.05 * mean_gain if mean_gain > 0 else 1.0
        # per-run acceptance evidence. The gain alone says what a straight line can WIN, not
        # whether it is collision-free -- on paths whose high-gain runs are blocked, the raw
        # score parks the budget on runs that never accept. The Beta-posterior factor
        # (1 + accepts) / (2 + proposals) starts at 0.5 for every run (identical ranking to
        # the raw score) and then moves with the evidence: failing runs sink, productive runs
        # rise. No tuned constant.
        runs_prop = [[0] * len(rs) for rs in runs]
        runs_acc = [[0] * len(rs) for rs in runs]
    elif run_choice in ("tree", "tree_random"):
        # The structural prefix: each maximal constant-task run enters the frontier as one
        # broad work item. A broader interval is always proposed before every interval it
        # contains (random tie-breaking only among equal spans). On collision the interval
        # splits at the first failing edge the checker reports; every other outcome drops it.
        for r, rs in enumerate(runs):
            for lo, hi in rs:
                heapq.heappush(tree_heap, (-(hi - lo), random.random(), tree_serial, r, lo, hi))
                tree_serial += 1

    while True:
        iter += 1
        if (cnt >= max_iter or iter >= max_attempts
                or stopped()):
            break
        stats['draws'] += 1
        active_indices = None
        if len(new_path) < 3:
            break

        from_tree = False
        if coordinate_policy:
            if coordinate_proposer is not None:
                proposal = coordinate_proposer()
                if proposal is None:
                    continue
                i, j, active_indices = proposal
            else:
                i, j = sorted(np.random.randint(0, len(new_path), size=2))
                if j - i < 2:
                    continue
                dimension = len(new_path[0].q.state())
                if index_groups is None:
                    active_indices = list(range(dimension))
                else:
                    size = np.random.randint(1, dimension + 1)
                    selected = np.random.choice(dimension, size=size, replace=False)
                    active_indices = index_groups.close(i, j, selected)
            selected = set(active_indices)
            robots_to_shortcut = [r for r, name in enumerate(env.robots)
                                 if selected.intersection(env.robot_idx[name])]
        elif proposer is not None:
            proposal = proposer()
            if proposal is None:
                continue
            i, j, robots_to_shortcut = proposal.first, proposal.last, proposal.robots
            from_tree = proposal.from_tree
        elif run_choice in ("tree", "tree_random") and tree_heap:
            # structural prefix: broadest interval first, robot and interval from the frontier
            from_tree = True
            _, _, _, r, i, j = heapq.heappop(tree_heap)
            robots_to_shortcut = list(atom_robots[r]) if atoms is not None else [r]
            active_indices = atoms[r] if atoms is not None else None
            tree_last = (r, i, j)
        else:
            if run_choice == "tree" and gains is None:
                # Initialize gain scheduling once the tree is exhausted.
                gains = [
                    [max(0.0, run_gain(r, lo, hi)) for lo, hi in runs[r]]
                    for r in range(len(runs))
                ]
                all_gains = [g for per_robot in gains for g in per_robot]
                mean_gain = sum(all_gains) / len(all_gains)
                gain_floor = 0.05 * mean_gain if mean_gain > 0 else 1.0
                runs_prop = [[0] * len(rs) for rs in runs]
                runs_acc = [[0] * len(rs) for rs in runs]
            if run_choice in ("gain", "tree"):
                # pick the (robot, run) with the most remaining REALIZABLE gain per draw already
                # spent on it: the gain times the Beta-posterior acceptance estimate. The robot
                # falls out of the choice, so robot_choice does not apply here.
                r, run = max(
                    ((rr, k) for rr in range(len(runs)) for k in range(len(runs[rr]))),
                    key=lambda arm: (
                        gains[arm[0]][arm[1]]
                        * (1.0 + runs_acc[arm[0]][arm[1]])
                        / (2.0 + runs_prop[arm[0]][arm[1]])
                        + gain_floor
                    )
                    / (runs_used[arm[0]][arm[1]] + 1),
                )
                robots_to_shortcut = list(atom_robots[r]) if atoms is not None else [r]
                active_indices = atoms[r] if atoms is not None else None
            else:
                if robot_choice == "round_robin":
                    robots_to_shortcut = [rr_robot % len(env.robots)]
                    rr_robot += 1
                else:
                    robots_to_shortcut = [np.random.randint(0, len(env.robots))]

                # Prioritize runs by span divided by one plus their draw count.
                r = robots_to_shortcut[0]
                if not runs[r]:
                    continue

                run = max(
                    range(len(runs[r])),
                    key=lambda k: (runs[r][k][1] - runs[r][k][0]) / (runs_used[r][k] + 1),
                )
            runs_used[r][run] += 1
            lo, hi = runs[r][run]

            i = np.random.randint(lo, hi + 1)
            j = np.random.randint(lo, hi + 1)

            if i > j:
                q = i
                i = j
                j = q

            if abs(j - i) < 2:
                continue

            if gains is not None:
                # keep the picked pair: the loops below reuse `r` as their loop variable
                sel_r, sel_run = r, run
                runs_prop[sel_r][sel_run] += 1

        # Selected robots must retain their tasks across the shortcut interval.
        can_shortcut_this = True
        for r in robots_to_shortcut:
            if any(s.mode.task_ids[r] != new_path[i].mode.task_ids[r] for s in new_path[i:j + 1]):
                can_shortcut_this = False
                break

        if not can_shortcut_this:
            continue

        stats['compatible'] += 1
        q0 = new_path[i].q
        q1 = new_path[j].q

        path_element = _shortcut_candidate(env, new_path, i, j, robots_to_shortcut,
                                          indices=active_indices)
        def _split_tree(fail_idx):
            if not from_tree:
                return
            if proposer is not None:
                proposer.collision(proposal, fail_idx)
            else:
                nonlocal tree_serial
                tr, ti, tj = tree_last
                if fail_idx is not None and ti < fail_idx < tj:
                    for lo_s, hi_s in ((ti, fail_idx), (fail_idx, tj)):
                        if hi_s - lo_s >= 2:
                            heapq.heappush(tree_heap, (-(hi_s - lo_s), random.random(), tree_serial, tr, lo_s, hi_s))
                            tree_serial += 1

        interval_nonlinear = (has_nonlinear
                              and nonlinear_prefix[j + 1] != nonlinear_prefix[i])
        if interval_nonlinear:
            selected = (active_indices if active_indices is not None else
                        [idx for r in robots_to_shortcut for idx in env.robot_idx[env.robots[r]]])
            proj_fail = []
            path_element = project_segment(
                constraints, path_element, selected, nonlinear_projection,
                should_stop=stopped,
                state_valid_fn=env.is_collision_free,
                recursive_midpoint=True,
                failure_out=proj_fail,
            )
            if path_element is None:
                if proj_fail and proj_fail[0] == "collision":
                    cnt += 1
                    stats["checked"] += 1
                    if coordinate_proposer is not None:
                        coordinate_proposer.feedback('collision')
                    _split_tree(i + proj_fail[1])
                else:
                    stats['projection'] += 1
                    if coordinate_proposer is not None:
                        coordinate_proposer.feedback('constraint')
                continue
        # Evaluate the polyline retained after projection.
        improvement = (path_cost(new_path[i:j + 1], env.cost)
                       - path_cost(path_element, env.cost))
        if not np.isfinite(improvement) or improvement <= 0.0:
            stats['cost'] += 1
            if coordinate_proposer is not None:
                coordinate_proposer.feedback('cost')
            continue

        valid = (segment_satisfied(
            constraints, path_element, resolution,
            should_stop=stopped,
            vertices_checked=True,
        ) if interval_nonlinear else
            constraints is None or constraints.path_satisfied(path_element))
        if not valid:
            stats['constraint'] += 1
            if coordinate_proposer is not None:
                coordinate_proposer.feedback('constraint')
            continue

        assert np.linalg.norm(path_element[0].q.state() - q0.state()) < 1e-6
        assert np.linalg.norm(path_element[-1].q.state() - q1.state()) < 1e-6

        if stopped():
            break
        cnt += 1
        stats["checked"] += 1

        free, fail_offset = _check_shortcut(
            env, path_element, resolution, tolerance, from_tree, ordered=scalable,
        )
        fail_k = i + fail_offset if fail_offset is not None else None

        if coordinate_proposer is not None:
            coordinate_proposer.feedback('accepted' if free else 'collision')
        if free:
            stats['accepted'] += 1
            stats['accepted_nonlinear'] += int(interval_nonlinear)
            for k in range(j - i + 1):
                new_path[i + k].q = path_element[k].q
            cur_cost -= improvement

            if gains is not None and not from_tree:
                runs_acc[sel_r][sel_run] += 1
                # the composite cost takes a max over the robots, so an accepted shortcut on one
                # robot changes the remaining gain of EVERY run that overlaps it
                for rr in range(len(runs)):
                    for k, (lo_k, hi_k) in enumerate(runs[rr]):
                        if lo_k < j and i < hi_k:
                            gains[rr][k] = max(
                                0.0, run_gain(rr, lo_k, hi_k)
                            )
        elif from_tree:
            _split_tree(fail_k)
        current_time = time.monotonic()
        times.append(current_time - start_time)
        costs.append(cur_cost)

    if statistics is not None:
        statistics.update(stats)
        if coordinate_proposer is not None:
            statistics['proposer'] = dict(coordinate_proposer.stats)

    assert new_path[-1].mode == path[-1].mode
    assert np.linalg.norm(new_path[-1].q.state() - path[-1].q.state()) < 1e-6
    assert np.linalg.norm(new_path[0].q.state() - path[0].q.state()) < 1e-6

    _certified = (new_path, env, _path_snapshot(new_path), certify_key)
    return new_path, [costs, times]


def damped_shortcut_chunk(env: BaseProblem, path: List[State], proposals: int, steps=(1.0, 0.5, 0.25),
                          resolution=None, tolerance=None, *,
                          constraints=None, nonlinear_projection: str = "backtracking",
                          should_stop: Optional[Callable[[], bool]] = None,
                          deadline: Optional[float] = None):
    """`proposals` damped shortcuts on a path with duplicated mode switches.

    A proposal picks a robot (or equality-coupled mechanism subset when
    constrained), a compatible run in which its owning robots' tasks do not
    change, and two indices in it. The selected coordinates between them are
    moved a fraction alpha of the way from the current sub-path to its
    straight-line version (alpha = 1 is the ordinary shortcut); on nonlinear
    intervals each candidate is projected back onto the constraint manifold and
    edge-verified before collision checking. The first alpha in `steps` that
    lowers the cost and is valid is applied.

    Returns (path, cost reduction, number of accepted proposals).
    """
    path = list(path)
    def stopped():
        return ((deadline is not None and time.monotonic() >= deadline)
                or (should_stop is not None and should_stop()))

    if constraints is None:
        runs = [constant_task_runs(path, r) for r in range(len(env.robots))]
        gain, accepted = 0.0, 0
        for _ in range(proposals):
            if stopped():
                break
            r = random.randrange(len(env.robots))
            if not runs[r]:
                continue
            lo, hi = random.choice(runs[r])
            i = random.randint(lo, hi - 2)
            j = random.randint(i + 2, hi)
            old = path[i:j + 1]
            straight = _shortcut_candidate(env, path, i, j, (r,))
            old_cost = path_cost(old, env.cost)
            if path_cost(straight, env.cost) >= old_cost - 1e-9:
                continue
            idx = np.asarray(env.robot_idx[env.robots[r]], dtype=int)
            old_flat = [s.q.state() for s in old]
            straight_flat = [s.q.state() for s in straight]
            for alpha in steps:
                if alpha >= 1.0:
                    candidate = straight
                else:
                    candidate = []
                    for k, s in enumerate(old):
                        flat = old_flat[k].copy()
                        flat[idx] = (1.0 - alpha) * old_flat[k][idx] + alpha * straight_flat[k][idx]
                        candidate.append(State(s.q.from_flat(flat), s.mode))
                new_cost = path_cost(candidate, env.cost)
                if new_cost >= old_cost - 1e-9:
                    continue
                if env.is_path_collision_free(candidate, resolution=resolution, tolerance=tolerance,
                                              check_start_and_end=False):
                    path[i:j + 1] = candidate
                    gain += old_cost - new_cost
                    accepted += 1
                    break
        return path, gain, accepted

    # Constrained path: propose equality-coupled mechanism subsets so shared
    # affine equalities remain intact, then project nonlinear sub-segments.
    has_nonlinear = any(constraints.for_mode(s.mode).has_nonlinear for s in path)
    if has_nonlinear:
        nonlinear_prefix = np.r_[0, np.cumsum([
            constraints.for_mode(s.mode).has_nonlinear for s in path
        ])]
    atoms, atom_robots = shortcut_atoms(env, path)
    tasks = np.asarray([s.mode.task_ids for s in path], dtype=int)
    n_atoms = len(atoms)
    if n_atoms == 0:
        return path, 0.0, 0
    res_check = env.collision_resolution if resolution is None else resolution
    tol_check = env.collision_tolerance if tolerance is None else tolerance

    gain, accepted = 0.0, 0
    for _ in range(proposals):
        if stopped():
            break
        size = random.randint(1, n_atoms)
        chosen = random.sample(range(n_atoms), size)
        selected = sorted({idx for a in chosen for idx in atoms[a]})
        robots = sorted({r for a in chosen for r in atom_robots[a]})
        signatures = tasks[:, robots]
        changes = np.flatnonzero(np.any(signatures[1:] != signatures[:-1], axis=1)) + 1
        boundaries = [0, *changes.tolist(), len(tasks)]
        runs = [(a, b - 1) for a, b in zip(boundaries[:-1], boundaries[1:]) if b - a >= 3]
        if not runs:
            continue
        lo, hi = random.choice(runs)
        i = random.randint(lo, hi - 2)
        j = random.randint(i + 2, hi)
        old = path[i:j + 1]
        straight = _shortcut_candidate(env, path, i, j, indices=selected)
        old_cost = path_cost(old, env.cost)
        idx = np.asarray(selected, dtype=int)
        old_flat = [s.q.state() for s in old]
        straight_flat = [s.q.state() for s in straight]
        interval_nonlinear = (has_nonlinear
                              and nonlinear_prefix[j + 1] != nonlinear_prefix[i])
        for alpha in steps:
            if stopped():
                break
            if alpha >= 1.0:
                candidate = straight
            else:
                candidate = []
                for k, s in enumerate(old):
                    flat = old_flat[k].copy()
                    flat[idx] = (1.0 - alpha) * old_flat[k][idx] + alpha * straight_flat[k][idx]
                    candidate.append(State(s.q.from_flat(flat), s.mode))
            if interval_nonlinear:
                candidate = project_segment(
                    constraints, candidate, selected, nonlinear_projection,
                    should_stop=stopped,
                    state_valid_fn=env.is_collision_free,
                    recursive_midpoint=(alpha >= 1.0),
                )
                if candidate is None:
                    continue
            new_cost = path_cost(candidate, env.cost)
            if not np.isfinite(new_cost) or new_cost >= old_cost - 1e-9:
                continue
            valid = (segment_satisfied(
                constraints, candidate, res_check,
                should_stop=stopped, vertices_checked=True,
            ) if interval_nonlinear else constraints.path_satisfied(candidate))
            if not valid:
                continue
            if env.is_path_collision_free(candidate, resolution=res_check, tolerance=tol_check,
                                          check_start_and_end=False):
                path[i:j + 1] = candidate
                gain += old_cost - new_cost
                accepted += 1
                break
    return path, gain, accepted


def remove_interpolated_nodes(path: List[State], tolerance=1e-15) -> List[State]:
    """
    Preserve a path's certified edge partition.

    Returns a shallow copy without joining collinear edges. A joined edge
    follows the same geometry, but changes the finite collision checker's
    sample locations and therefore requires a separate collision check.

    Args:
        path (List[Object]): Sequence of states representing original path.
        tolerance (float, optional): Unused; no nodes are removed.

    Returns:
        List[Object]: A shallow copy of the input path.
    """

    # Joining collinear edges changes the finite collision-check sampling grid.
    # Without recertifying the merged edge, preserving all checked edges is the
    # only correctness-preserving behavior.
    return list(path)


def compress_collinear_certified(
    env: BaseProblem,
    path: List[State],
    constraint_provider=None,
    tol: float = 1e-8,
    should_stop: Optional[Callable[[], bool]] = None,
) -> List[State]:
    """Collapse collinear same-mode sub-runs when the merged edge passes validation.

    Preserves mode boundaries and all non-collinear vertices. A merged edge is
    accepted only if it passes collision checking (and nonlinear edge checking
    when applicable) at the environment's configured resolution and tolerance.
    """
    if len(path) <= 2:
        return list(path)

    out: List[State] = [path[0]]
    n = len(path)
    i = 0
    while i < n - 1:
        if should_stop is not None and should_stop():
            out.extend(path[i + 1 :])
            return out
        mode = path[i].mode
        if path[i + 1].mode != mode:
            out.append(path[i + 1])
            i += 1
            continue

        # Find the end of the current same-mode run.
        run_end = i + 1
        while run_end + 1 < n and path[run_end + 1].mode == mode:
            run_end += 1

        # Greedily collapse maximal collinear segments within [i, run_end].
        cur = i
        active = (
            constraint_provider.for_mode(mode)
            if constraint_provider is not None
            else None
        )
        while cur < run_end:
            q0 = path[cur].q.state()
            nxt = cur + 1
            # Skip exact duplicates within the same mode.
            while nxt < run_end and np.max(np.abs(path[nxt].q.state() - q0)) <= tol:
                nxt += 1
            if nxt == cur + 1 and np.max(np.abs(path[nxt].q.state() - q0)) <= tol:
                cur = nxt
                continue
            d0 = path[nxt].q.state() - q0
            d0_norm_sq = float(np.dot(d0, d0))
            last = nxt
            if d0_norm_sq > 0.0:
                prev_proj = 1.0
                cand = nxt + 1
                while cand <= run_end:
                    qc = path[cand].q.state()
                    diff = qc - q0
                    proj = float(np.dot(diff, d0)) / d0_norm_sq
                    if proj < prev_proj - tol:
                        break
                    err = np.max(np.abs(diff - proj * d0))
                    if err > tol:
                        break
                    prev_proj = proj
                    last = cand
                    cand += 1

            if last > cur + 1:
                if should_stop is not None and should_stop():
                    out.extend(path[cur + 1 :])
                    return out
                q_a, q_b = path[cur].q, path[last].q
                ok = True
                if active is not None and active.has_nonlinear:
                    ok = active.edge_satisfied(
                        q_a, q_b, should_stop=should_stop, endpoints_checked=True
                    )
                if ok:
                    ok = env.is_edge_collision_free(q_a, q_b, mode)
                if ok:
                    out.append(path[last])
                    cur = last
                    continue
                # Merged edge failed recertification: retain the original edges.
                out.extend(path[cur + 1 : last + 1])
                cur = last
            else:
                out.append(path[last])
                cur = last
        i = run_end
    return out
