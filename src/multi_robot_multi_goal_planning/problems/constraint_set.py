"""Collect mode-local path constraints independently of sampling and projection."""

from collections import OrderedDict
import numpy as np

from .affine_system import AffineSystem

_UNSET = object()


class _ModeBoundConstraint:
    """Evaluate a constraint in a fixed scene mode during dual-mode transition projection."""

    def __init__(self, constraint, bound_mode):
        self._constraint = constraint
        self._bound_mode = bound_mode
        self.type = constraint.type
        if hasattr(constraint, "eps"):
            self.eps = constraint.eps
        if hasattr(constraint, "epsilon"):
            self.epsilon = constraint.epsilon
        if hasattr(constraint, "residual_is_fulfilled"):
            self.residual_is_fulfilled = constraint.residual_is_fulfilled

    def is_fulfilled(self, q, mode, env):
        return self._constraint.is_fulfilled(q, self._bound_mode, env)

    def F(self, q, mode, env):
        return self._constraint.F(q, self._bound_mode, env)

    def J(self, q, mode, env):
        return self._constraint.J(q, self._bound_mode, env)

    def FJ(self, q, mode, env):
        if hasattr(self._constraint, "FJ"):
            return self._constraint.FJ(q, self._bound_mode, env)
        return self._constraint.F(q, self._bound_mode, env), self._constraint.J(q, self._bound_mode, env)

    def G(self, q, mode, env):
        return self._constraint.G(q, self._bound_mode, env)

    def dG(self, q, mode, env):
        return self._constraint.dG(q, self._bound_mode, env)

    def GJ(self, q, mode, env):
        if hasattr(self._constraint, "GJ"):
            return self._constraint.GJ(q, self._bound_mode, env)
        return self._constraint.G(q, self._bound_mode, env), self._constraint.dG(q, self._bound_mode, env)


class ConstraintSet:
    """Constraint references grouped by type, deduplicated by object identity."""

    def __init__(self, env, mode, constraints):
        self.env, self.mode = env, mode
        unique = {id(c): c for c in constraints}
        self.constraints = tuple(unique.values())
        groups = {kind: [] for kind in (
            "affine_equality", "affine_inequality",
            "nonlinear_equality", "nonlinear_inequality",
        )}
        for constraint in self.constraints:
            kind = getattr(constraint, "type", None)
            if kind not in groups:
                raise ValueError(f"Unsupported constraint kind: {kind!r}")
            groups[kind].append(constraint)
        self.eq_aff = tuple(groups["affine_equality"])
        self.ineq_aff = tuple(groups["affine_inequality"])
        self.eq_nl = tuple(groups["nonlinear_equality"])
        self.ineq_nl = tuple(groups["nonlinear_inequality"])
        self._nl_all = self.eq_nl + self.ineq_nl
        self._nl_prep = tuple(
            (c, getattr(c, "prepare_edge_certifier", None))
            for c in self._nl_all
        )
        # Affine constraints with tolerance >= 1e-8 are already certified by self.affine.satisfied(x).
        self._check_tight_aff = tuple(
            c for c in self.constraints
            if not c.type.startswith("nonlinear")
            and getattr(c, "eps", getattr(c, "epsilon", 1e-8)) < 1e-8
        )
        self._check_constraints = self._check_tight_aff + self._nl_all
        self.kinds = frozenset(kind for kind, values in groups.items() if values)
        self._affine = None
        self._fixed_affine = OrderedDict()
        self._compiled_nl = _UNSET
        self._compiled_backend = _UNSET

    def _get_compiled_nl(self):
        backend = getattr(self.env, "_constraint_backend", "numba")
        if self._compiled_nl is _UNSET or self._compiled_backend != backend:
            self._compiled_backend = backend
            if not self._nl_all or self.mode is None:
                self._compiled_nl = None
            else:
                from .fast_constraints import compile_nonlinear_constraints
                self._compiled_nl = compile_nonlinear_constraints(
                    self.env, self.mode, self._nl_all, backend=backend
                )
        return self._compiled_nl

    @property
    def has_nonlinear(self):
        return bool(self.eq_nl or self.ineq_nl)

    def _affine_system(self, fixed=None):
        if not fixed:
            key = ()
            values = ()
        else:
            key = tuple(fixed)
            values = tuple(fixed.values())
        if key in self._fixed_affine:
            self._fixed_affine.move_to_end(key)
            previous, system = self._fixed_affine[key]
            if values != previous:
                base_len = len(system.b) - len(values)
                rhs = system.b.copy()
                rhs[base_len:] = values
                system = system.with_equality_rhs(rhs)
                self._fixed_affine[key] = (values, system)
            return system
        dimension = len(self.env.get_start_pos().state())
        equalities = [(c.mat, c.constraint_pose) for c in self.eq_aff]
        if fixed:
            indices = np.asarray(key, dtype=int)
            if np.any(indices < 0) or np.any(indices >= dimension):
                raise ValueError("Pinned coordinate outside configuration")
            equalities.append((np.eye(dimension)[indices], values))
        system = AffineSystem(
            dimension,
            equalities,
            [(c.mat, c.constraint_pose) for c in self.ineq_aff],
            getattr(self.env, "limits", None),
        )
        self._fixed_affine[key] = (values, system)
        if len(self._fixed_affine) > 32:
            self._fixed_affine.popitem(last=False)
        return system

    @property
    def affine(self):
        if self._affine is None:
            self._affine = self._affine_system()
        return self._affine

    def satisfied(self, q, fixed=None):
        x = q.state()
        if fixed:
            n = len(x)
            for i, value in fixed.items():
                if i < 0 or i >= n:
                    raise ValueError("Pinned coordinate outside configuration")
                if abs(x[i] - value) > 1e-8:
                    return False
        aff = self._affine
        if aff is None:
            aff = self.affine
        if not self._check_tight_aff and self._nl_all:
            comp = self._get_compiled_nl()
            if comp is not None:
                return comp.satisfied_with_affine_vec(x, aff)
        if not aff.satisfied(x):
            return False
        if self._check_tight_aff:
            for c in self._check_tight_aff:
                if not c.is_fulfilled(q, self.mode, self.env):
                    return False
        if not self._nl_all:
            return True
        comp = self._get_compiled_nl()
        if comp is not None:
            return comp.satisfied_vec(x)
        for c in self._nl_all:
            if not c.is_fulfilled(q, self.mode, self.env):
                return False
        return True

    def edge_satisfied(self, q1, q2, resolution=None, should_stop=None, *, endpoints_checked=False):
        """Check the straight segment; nonlinear feasibility is discretized.

        Affine feasibility follows from the endpoints. Nonlinear checks also
        include interior samples, with at least a midpoint for short edges.
        endpoints_checked is for callers that just verified both unchanged vertices.
        """
        if should_stop is not None and should_stop():
            return False
        if not endpoints_checked and (not self.satisfied(q1) or not self.satisfied(q2)):
            return False
        if not self.has_nonlinear:
            return True
        resolution = self.env.collision_resolution if resolution is None else resolution
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError("Constraint edge resolution must be positive and finite")
        origin = q1.state()
        target = q2.state()
        comp = self._get_compiled_nl()
        if comp is not None:
            return comp.edge_satisfied_res_vec(origin, target, resolution)
        delta = target - origin
        steps = max(2, int(np.ceil(np.max(np.abs(delta)) / resolution)))
        # Prepare optional per-edge certifiers once before subdividing.
        active_plain = []
        active_cert = []
        for c, prep in self._nl_prep:
            res = prep(delta, self.mode, self.env, steps) if prep is not None else None
            if res is True:
                continue  # certified invariant/satisfied on entire edge
            if callable(res):
                active_cert.append((c, res))
            else:
                active_plain.append(c)
        if not active_plain and not active_cert:
            return True
        if not active_cert:
            # Fast path: no subsegment certifiers needed (zero extra overhead).
            nl = tuple(active_plain)
            intervals = [(1, steps - 1)]
            while intervals:
                lo, hi = intervals.pop()
                if lo > hi:
                    continue
                if should_stop is not None and should_stop():
                    return False
                mid = (lo + hi) // 2
                q = q1.from_flat(origin + delta * (mid / steps))
                if not all(c.is_fulfilled(q, self.mode, self.env) for c in nl):
                    return False
                intervals.extend(((mid + 1, hi), (lo, mid - 1)))
            return True

        # General path: prune certifiable constraints as subsegments narrow.
        initial = tuple((c, None) for c in active_plain) + tuple(active_cert)
        intervals = [(0, steps, initial)]
        while intervals:
            lo, hi, active = intervals.pop()
            if hi - lo <= 1 or not active:
                continue
            if should_stop is not None and should_stop():
                return False
            mid = (lo + hi) // 2
            q = q1.from_flat(origin + delta * (mid / steps))
            if not all(c.is_fulfilled(q, self.mode, self.env) for c, _ in active):
                return False
            span = hi - lo
            if span <= 2:
                continue
            if span >= 4:
                max_half_span = max(mid - lo, hi - mid) / steps
                remaining = tuple(
                    pair for pair in active
                    if pair[1] is None or not pair[1](q, max_half_span)
                )
                if not remaining:
                    continue
                active = remaining
            intervals.extend(((mid, hi, active), (lo, mid, active)))
        return True

    def project(self, q, fixed=None, *, nonlinear_method="backtracking"):
        """Find a feasible configuration, preserving bounds and pinned coordinates.

        Affine-only modes project equalities and reject violated inequalities.
        Nonlinear modes use a local solve; this is not a uniform sampler.
        """
        if nonlinear_method not in ("backtracking", "slsqp_bands"):
            raise ValueError("Unknown nonlinear projection method")
        if self.satisfied(q, fixed):
            return q.from_flat(q.state().copy())
        system = self._affine_system(fixed) if fixed else self.affine
        if self.has_nonlinear:
            if nonlinear_method == "backtracking":
                comp = self._get_compiled_nl()
                if comp is not None:
                    status, x_out = comp.project_backtracking_vec(q.state(), system)
                    if status == 1:
                        candidate = q.from_flat(x_out)
                        if not self._check_tight_aff or self.satisfied(candidate, fixed):
                            return candidate
                        return None
                    if status == 0:
                        return None
                    # status == -1: fall through to Python solver (SLSQP affine repair)
            from .nonlinear_projection import project_backtracking, project_slsqp_bands
            solver = (project_backtracking if nonlinear_method == "backtracking"
                      else project_slsqp_bands)
            candidate = solver(q, self.constraints, mode=self.mode, env=self.env,
                               affine_system=system)
        else:
            x = system.project(q.state())
            candidate = None if x is None else q.from_flat(x)
        if candidate is None or not self.satisfied(candidate, fixed):
            return None
        return candidate


class ConstraintProvider:
    """Cache definitions by mode identity; call clear() after editing constraints."""

    def __init__(self, env):
        self.env = env
        self._cache = {}

    def clear(self):
        self._cache.clear()

    def _task_constraints(self, task_ids):
        for task_id in dict.fromkeys(task_ids):
            task = self.env.tasks[task_id]
            if all(task_ids[self.env.robots.index(r)] == task_id for r in task.robots):
                yield from task.constraints

    def required_types(self):
        """Include all tasks, not just those active in the initial mode."""
        constraints = list(getattr(self.env, "constraints", ()))
        for task in self.env.tasks:
            constraints.extend(task.constraints)
        return ConstraintSet(self.env, None, constraints).kinds

    def for_mode(self, mode):
        key = id(mode)
        if key not in self._cache:
            constraints = list(getattr(self.env, "constraints", ()))
            if mode is not None:
                constraints.extend(self._task_constraints(mode.task_ids))
            self._cache[key] = ConstraintSet(self.env, mode, constraints)
        return self._cache[key]

    def fixed_robots(self, pinned):
        fixed = {}
        for robot, values in (pinned or {}).items():
            indices = np.asarray(self.env.robot_idx[robot], dtype=int).reshape(-1)
            values = np.asarray(values, dtype=float).reshape(-1)
            if len(indices) != len(values) or not np.all(np.isfinite(values)):
                raise ValueError("Invalid pinned robot configuration")
            for index, value in zip(indices, values):
                if index in fixed and fixed[index] != value:
                    raise ValueError("Conflicting pinned coordinates")
                fixed[int(index)] = float(value)
        return fixed

    def path_satisfied(self, path):
        """Check vertices once, and outgoing constraints at mode boundaries."""
        previous = None
        for state in path:
            if not self.for_mode(state.mode).satisfied(state.q):
                return False
            if (previous is not None and previous.mode is not state.mode
                    and not self.for_mode(previous.mode).satisfied(state.q)):
                return False
            previous = state
        return True

    def incoming_nonlinear_constraints(self, mode, next_task_ids):
        """Return nonlinear constraints newly introduced in next_task_ids."""
        next_task_ids = () if next_task_ids is None else tuple(next_task_ids)
        if not next_task_ids:
            return ()
        key = ("incoming_nl", id(mode), next_task_ids)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        outgoing_ids = {id(c) for c in self.for_mode(mode).constraints}
        incoming = tuple(
            c for c in self._task_constraints(next_task_ids)
            if c.type.startswith("nonlinear") and id(c) not in outgoing_ids
        )
        self._cache[key] = incoming
        return incoming

    def for_transition(self, mode, next_task_ids, successor_mode=None):
        """Project in the outgoing scene, including incoming constraints.

        Incoming affine constraints are always included. When ``successor_mode``
        is supplied and ``next_task_ids`` introduces new nonlinear constraints,
        those constraints are bound to ``successor_mode`` and projected jointly
        with the outgoing constraints.
        """
        next_task_ids = () if next_task_ids is None else tuple(next_task_ids)
        if not next_task_ids:
            return self.for_mode(mode)
        if successor_mode is not None:
            incoming_nl = self.incoming_nonlinear_constraints(mode, next_task_ids)
            if incoming_nl:
                key = ("joint", id(mode), id(successor_mode))
                if key not in self._cache:
                    constraints = list(self.for_mode(mode).constraints)
                    constraints.extend(
                        c for c in self._task_constraints(next_task_ids)
                        if c.type in ("affine_equality", "affine_inequality")
                    )
                    constraints.extend(
                        _ModeBoundConstraint(c, successor_mode) for c in incoming_nl
                    )
                    self._cache[key] = ConstraintSet(self.env, mode, constraints)
                return self._cache[key]
        key = (id(mode), next_task_ids)
        if key not in self._cache:
            constraints = list(self.for_mode(mode).constraints)
            constraints.extend(c for c in self._task_constraints(next_task_ids)
                               if c.type in ("affine_equality", "affine_inequality"))
            active = ConstraintSet(self.env, mode, constraints)
            self._cache[key] = active
        return self._cache[key]
