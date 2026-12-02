"""Projection and edge validation for nonlinear shortcut polylines."""
from collections import deque

import numpy as np

from multi_robot_multi_goal_planning.problems.planning_env import State


def segment_satisfied(
    provider, segment, resolution, should_stop=None, *, vertices_checked=False,
    failure_out=None,
):
    """Check vertices, discretized edges and identical mode-switch states."""
    if not vertices_checked:
        n_seg = len(segment)
        idx = 0
        while idx < n_seg:
            if should_stop is not None and should_stop():
                return False
            mode = segment[idx].mode
            end = idx + 1
            while end < n_seg and segment[end].mode is mode:
                end += 1
            cs = provider.for_mode(mode)
            if end - idx >= 4 and cs.has_fast_batch_eval:
                arr = np.asarray([segment[k].q.state() for k in range(idx, end)], dtype=np.float64)
                ok = cs.batch_satisfied(arr)
                if not np.all(ok):
                    bad = int(np.flatnonzero(~ok)[0])
                    if failure_out is not None:
                        failure_out[:] = [idx + bad]
                    return False
            else:
                for k in range(idx, end):
                    if should_stop is not None and should_stop():
                        return False
                    if not cs.satisfied(segment[k].q):
                        if failure_out is not None:
                            failure_out[:] = [k]
                        return False
            idx = end
    n_edges = len(segment) - 1
    if n_edges <= 0:
        return True
    if failure_out is None and should_stop is None:
        # Fast batched edge validation over contiguous same-mode runs (e.g. path certification).
        idx = 0
        while idx < n_edges:
            left, right = segment[idx], segment[idx + 1]
            if left.mode != right.mode:
                if not np.array_equal(left.q.state(), right.q.state()):
                    return False
                idx += 1
                continue
            mode = left.mode
            end = idx + 1
            while end < n_edges and segment[end].mode == mode and segment[end + 1].mode == mode:
                end += 1
            cs = provider.for_mode(mode)
            if cs.has_nonlinear:
                if end - idx >= 4 and cs.has_fast_batch_eval:
                    a1 = np.asarray([segment[k].q.state() for k in range(idx, end)], dtype=np.float64)
                    a2 = np.asarray([segment[k + 1].q.state() for k in range(idx, end)], dtype=np.float64)
                    if not np.all(cs.batch_edge_satisfied(a1, a2, resolution, endpoints_checked=True)):
                        return False
                else:
                    for k in range(idx, end):
                        if not cs.edge_satisfied(
                            segment[k].q, segment[k + 1].q, resolution, endpoints_checked=True
                        ):
                            return False
            idx = end
        return True
    # Check edges in breadth-first binary order so long curved chords fail fast
    # near their midpoint before checking every short sub-edge sequentially.
    queue = deque([(0, n_edges - 1)])
    while queue:
        lo, hi = queue.popleft()
        if lo > hi:
            continue
        mid = (lo + hi) // 2
        left, right = segment[mid], segment[mid + 1]
        if left.mode != right.mode:
            if not np.array_equal(left.q.state(), right.q.state()):
                if failure_out is not None:
                    failure_out[:] = [mid]
                return False
        elif not provider.for_mode(left.mode).edge_satisfied(
                left.q, right.q, resolution, should_stop=should_stop, endpoints_checked=True):
            if failure_out is not None:
                failure_out[:] = [mid]
            return False
        if lo <= mid - 1:
            queue.append((lo, mid - 1))
        if mid + 1 <= hi:
            queue.append((mid + 1, hi))
    return True


def project_segment(
    provider,
    segment,
    active_indices,
    method,
    should_stop=None,
    *,
    state_valid_fn=None,
    recursive_midpoint=False,
    failure_out=None,
):
    """Project interior points with unselected coordinates pinned.

    Mode-switch copies share one projected configuration, checked in every
    involved scene. Endpoints remain exact to preserve adjacent edges.

    Interior blocks are projected in breadth-first binary order (midpoint first).
    When ``state_valid_fn`` is supplied, each projected vertex is validated
    immediately so colliding chords abort in O(1) projections instead of O(L).
    When ``recursive_midpoint`` is True, each interior block's active coordinates
    are initialized from the linear midpoint of its already-projected enclosing
    endpoints (binary manifold subdivision), keeping unselected coordinates exact.
    """
    n_dim = len(segment[0].q.state())
    active_set = set(active_indices)
    inactive = sorted(set(range(n_dim)) - active_set)
    active_arr = np.asarray(sorted(active_set), dtype=int) if recursive_midpoint else None

    blocks = []
    first = 0
    while first < len(segment):
        last = first
        while last + 1 < len(segment) and segment[last].mode != segment[last + 1].mode:
            if not np.array_equal(segment[last].q.state(), segment[last + 1].q.state()):
                if failure_out is not None:
                    failure_out[:] = ["projection", first]
                return None
            last += 1
        blocks.append((first, last))
        first = last + 1

    n_blocks = len(blocks)
    projected = [None] * n_blocks

    # Verify unchanged endpoints first.
    for b_idx in (0, n_blocks - 1) if n_blocks > 1 else (0,):
        if should_stop is not None and should_stop():
            return None
        b_first, b_last = blocks[b_idx]
        states = segment[b_first:b_last + 1]
        q = states[0].q
        fixed = {i: q.state()[i] for i in inactive}
        if not all(provider.for_mode(s.mode).satisfied(q, fixed) for s in states):
            if failure_out is not None:
                failure_out[:] = ["projection", b_first]
            return None
        projected[b_idx] = q

    if n_blocks > 2:
        queue = deque([(0, n_blocks - 1)])
        while queue:
            lo, hi = queue.popleft()
            if hi - lo <= 1:
                continue
            if should_stop is not None and should_stop():
                return None
            mid = (lo + hi) // 2
            b_first, b_last = blocks[mid]
            states = segment[b_first:b_last + 1]
            constraints = [provider.for_mode(state.mode) for state in states]
            base_vals = states[0].q.state()
            fixed = {i: base_vals[i] for i in inactive}

            if recursive_midpoint and len(active_arr):
                u = (mid - lo) / (hi - lo)
                init_vals = base_vals.copy()
                init_vals[active_arr] = (
                    (1.0 - u) * projected[lo].state()[active_arr]
                    + u * projected[hi].state()[active_arr]
                )
                q_init = states[0].q.from_flat(init_vals)
            else:
                q_init = states[0].q

            active = next((c for c in constraints if c.has_nonlinear), constraints[0])
            q = active.project(q_init, fixed, nonlinear_method=method)
            if q is None:
                if failure_out is not None:
                    failure_out[:] = ["projection", b_first]
                return None

            # Restore exact pins before verifying the combined constraints.
            values = q.state().copy()
            verified = None
            if np.array_equal(values[inactive], base_vals[inactive]):
                verified = active
            values[inactive] = base_vals[inactive]
            q = q.from_flat(values)
            if not all(c is verified or c.satisfied(q, fixed) for c in constraints):
                if failure_out is not None:
                    failure_out[:] = ["projection", b_first]
                return None

            if state_valid_fn is not None and not all(state_valid_fn(q, s.mode) for s in states):
                if failure_out is not None:
                    failure_out[:] = ["collision", b_first]
                return None

            projected[mid] = q
            queue.append((lo, mid))
            queue.append((mid, hi))

    out = []
    for b_idx, (b_first, b_last) in enumerate(blocks):
        q = projected[b_idx]
        out.extend(State(q, state.mode) for state in segment[b_first:b_last + 1])
    return out
