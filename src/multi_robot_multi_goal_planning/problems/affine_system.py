"""Equality projection with rejection against inequalities and bounds."""
import math
import numpy as np
from copy import copy
from numba import njit


@njit(cache=True, boundscheck=False)
def _affine_satisfied_nb(x, lower, upper, A, b, G, h, tol):
    n = lower.shape[0]
    if x.shape[0] != n:
        return False
    for i in range(n):
        xi = x[i]
        if not math.isfinite(xi):
            return False
        if xi < lower[i] - tol or xi > upper[i] + tol:
            return False
    mA = A.shape[0]
    for i in range(mA):
        s = -b[i]
        for j in range(n):
            s += A[i, j] * x[j]
        if s > tol or s < -tol:
            return False
    mG = G.shape[0]
    for i in range(mG):
        s = -h[i]
        for j in range(n):
            s += G[i, j] * x[j]
        if s > tol:
            return False
    return True


@njit(cache=True, boundscheck=False)
def _affine_project_nb(x, origin, Z, lower, upper, A, b, G, h, tol, try_clip):
    n = origin.shape[0]
    if x.shape[0] != n:
        return False, np.empty(0, dtype=np.float64)
    for i in range(n):
        if not math.isfinite(x[i]):
            return False, np.empty(0, dtype=np.float64)
    k = Z.shape[1]
    cand = np.empty(n, dtype=np.float64)
    if k == n:
        # Unconstrained equality (Z == I): skip O(n^2) projection
        for i in range(n):
            cand[i] = x[i]
    elif k == 0:
        for i in range(n):
            cand[i] = origin[i]
    else:
        dx = np.empty(n, dtype=np.float64)
        for i in range(n):
            dx[i] = x[i] - origin[i]
        z0 = np.empty(k, dtype=np.float64)
        for j in range(k):
            s = 0.0
            for i in range(n):
                s += Z[i, j] * dx[i]
            z0[j] = s
        for i in range(n):
            s = origin[i]
            for j in range(k):
                s += Z[i, j] * z0[j]
            cand[i] = s
    if _affine_satisfied_nb(cand, lower, upper, A, b, G, h, tol):
        return True, cand
    if try_clip:
        clipped = np.empty(n, dtype=np.float64)
        for i in range(n):
            v = cand[i]
            lo = lower[i]
            hi = upper[i]
            if v < lo:
                v = lo
            elif v > hi:
                v = hi
            clipped[i] = v
        if _affine_satisfied_nb(clipped, lower, upper, A, b, G, h, tol):
            return True, clipped
    return False, cand


@njit(cache=True, boundscheck=False)
def _with_rhs_nb(pinv, A, rhs):
    n = pinv.shape[0]
    m = rhs.shape[0]
    for i in range(m):
        if not math.isfinite(rhs[i]):
            return False, False, np.empty(0, dtype=np.float64)
    origin = np.empty(n, dtype=np.float64)
    for i in range(n):
        s = 0.0
        for j in range(m):
            s += pinv[i, j] * rhs[j]
        origin[i] = s
    consistent = True
    for i in range(m):
        s = -rhs[i]
        for j in range(n):
            s += A[i, j] * origin[j]
        if s > 1e-8 or s < -1e-8:
            consistent = False
            break
    return True, consistent, origin


@njit(cache=True, boundscheck=False)
def _batch_affine_satisfied_nb(xs, lower, upper, A, b, G, h, tol):
    m = xs.shape[0]
    out = np.empty(m, dtype=np.bool_)
    for i in range(m):
        out[i] = _affine_satisfied_nb(xs[i], lower, upper, A, b, G, h, tol)
    return out


@njit(cache=True, boundscheck=False)
def _batch_affine_project_nb(xs, origin, Z, lower, upper, A, b, G, h, tol, clip_bounds):
    m = xs.shape[0]
    d = xs.shape[1]
    ok_arr = np.empty(m, dtype=np.bool_)
    out = np.empty((m, d), dtype=np.float64)
    for i in range(m):
        ok, cand = _affine_project_nb(
            xs[i], origin, Z, lower, upper, A, b, G, h, tol, clip_bounds
        )
        ok_arr[i] = ok
        if ok:
            for j in range(d):
                out[i, j] = cand[j]
    return ok_arr, out


class AffineSystem:
    """A closed convex set, with a cached equality nullspace decomposition."""

    def __init__(self, dimension, equalities=(), inequalities=(), bounds=None):
        self.dimension = dimension
        self.A, self.b = self._stack(equalities)
        self.G, self.h = self._stack(inequalities)
        self._G_ineq, self._h_ineq = self.G, self.h
        self._lower = np.full(dimension, -np.inf, dtype=np.float64)
        self._upper = np.full(dimension, np.inf, dtype=np.float64)
        self._append_bounds(bounds)
        self._prepare_equalities()

    def _append_bounds(self, bounds):
        dimension = self.dimension
        if bounds is not None:
            bounds = np.asarray(bounds, dtype=float)
            if bounds.shape != (2, dimension) or np.any(np.isnan(bounds)):
                raise ValueError("Invalid configuration bounds")
            lower, upper = bounds
            # The environment represents unbounded joints by reversed limits.
            bounded = lower <= upper
            self._lower = np.maximum(self._lower, np.where(bounded, lower, -np.inf))
            self._upper = np.minimum(self._upper, np.where(bounded, upper, np.inf))
            eye = np.eye(dimension)
            lo = bounded & np.isfinite(lower)
            hi = bounded & np.isfinite(upper)
            self.G = np.vstack((self.G, -eye[lo], eye[hi]))
            self.h = np.concatenate((self.h, -lower[lo], upper[hi]))

    def _prepare_equalities(self):
        dimension = self.dimension
        if len(self.A):
            u, s, vt = np.linalg.svd(self.A, full_matrices=True)
            threshold = max(self.A.shape) * np.finfo(float).eps * (s[0] if len(s) else 0)
            rank = int(np.sum(s > threshold))
            self.pinv = (vt[:rank].T / s[:rank]) @ u[:, :rank].T
            self.origin = self.pinv @ self.b
            self.Z = vt[rank:].T
        else:
            self.pinv = np.zeros((dimension, 0))
            self.origin = np.zeros(dimension)
            self.Z = np.eye(dimension)
        self.A = np.ascontiguousarray(self.A, dtype=np.float64)
        self.b = np.ascontiguousarray(self.b, dtype=np.float64)
        self.origin = np.ascontiguousarray(self.origin, dtype=np.float64)
        self.Z = np.ascontiguousarray(self.Z, dtype=np.float64)
        self._Z_is_eye = (len(self.A) == 0)
        self.consistent = bool(np.all(np.abs(self.A @ self.origin - self.b) <= 1e-8))

    def with_equality_rhs(self, rhs):
        """Reuse equality geometry when only the prescribed values change."""
        if type(rhs) is not np.ndarray or rhs.dtype != np.float64 or rhs.ndim != 1:
            rhs = np.asarray(rhs, dtype=np.float64).reshape(-1)
        if rhs.shape != self.b.shape:
            raise ValueError("Invalid equality right-hand side")
        rhs_copy = rhs.copy()
        ok, consistent, origin = _with_rhs_nb(self.pinv, self.A, rhs_copy)
        if not ok:
            raise ValueError("Invalid equality right-hand side")
        result = copy(self)
        result.b = rhs_copy
        result.origin = origin
        result.consistent = consistent
        return result

    def with_bounds(self, bounds):
        """Add coordinate bounds without recomputing immutable equality geometry."""
        result = copy(self)
        result._append_bounds(bounds)
        return result

    def _stack(self, blocks):
        blocks = list(blocks)
        if not blocks:
            return np.empty((0, self.dimension)), np.empty(0)
        matrices, rhs = zip(*blocks)
        A = np.vstack(matrices).astype(float)
        b = np.concatenate([np.asarray(v, dtype=float).reshape(-1) for v in rhs])
        if A.shape != (len(b), self.dimension) or not np.all(np.isfinite(A)) or not np.all(np.isfinite(b)):
            raise ValueError("Invalid affine matrix/RHS dimensions or nonfinite coefficients")
        return A, b

    def satisfied(self, x, tolerance=1e-8):
        if type(x) is not np.ndarray or x.dtype != np.float64 or x.ndim != 1:
            x = np.asarray(x, dtype=np.float64).reshape(-1)
        return _affine_satisfied_nb(
            x, self._lower, self._upper, self.A, self.b,
            self._G_ineq, self._h_ineq, float(tolerance),
        )

    def batch_satisfied(self, xs, tolerance=1e-8):
        arr = xs if (isinstance(xs, np.ndarray) and xs.dtype == np.float64 and xs.ndim == 2) else np.asarray(xs, dtype=np.float64).reshape(-1, self.dimension)
        if arr.shape[0] == 0:
            return np.empty(0, dtype=np.bool_)
        return _batch_affine_satisfied_nb(
            arr, self._lower, self._upper, self.A, self.b,
            self._G_ineq, self._h_ineq, float(tolerance),
        )

    def project(self, x):
        """Project onto equalities; reject if inequalities or bounds are violated."""
        if not self.consistent:
            return None
        if type(x) is not np.ndarray or x.dtype != np.float64 or x.ndim != 1:
            x = np.asarray(x, dtype=np.float64).reshape(-1)
        ok, candidate = _affine_project_nb(
            x, self.origin, self.Z, self._lower, self._upper,
            self.A, self.b, self._G_ineq, self._h_ineq, 1e-8, False,
        )
        return candidate if ok else None

    def batch_project(self, xs):
        """Project a batch (M, D) onto equalities; returns (ok_mask[M], xs_out[M, D])."""
        arr = xs if (isinstance(xs, np.ndarray) and xs.dtype == np.float64 and xs.ndim == 2) else np.asarray(xs, dtype=np.float64).reshape(-1, self.dimension)
        m = arr.shape[0]
        if m == 0:
            return np.empty(0, dtype=np.bool_), np.empty((0, self.dimension), dtype=np.float64)
        if not self.consistent:
            return np.zeros(m, dtype=np.bool_), np.empty((m, self.dimension), dtype=np.float64)
        return _batch_affine_project_nb(
            arr, self.origin, self.Z, self._lower, self._upper,
            self.A, self.b, self._G_ineq, self._h_ineq, 1e-8, False,
        )

    def project_feasible(self, x):
        """Repair a seed by Euclidean projection onto equalities and inequalities.

        This is not a random sampler. Return None on infeasibility or failure.
        """
        if not self.consistent:
            return None
        if type(x) is not np.ndarray or x.dtype != np.float64 or x.ndim != 1:
            x = np.asarray(x, dtype=np.float64).reshape(-1)
        ok, candidate = _affine_project_nb(
            x, self.origin, self.Z, self._lower, self._upper,
            self.A, self.b, self._G_ineq, self._h_ineq, 1e-8, True,
        )
        if ok:
            return candidate
        if candidate.size == 0 or self.Z.shape[1] == 0:
            return None
        from scipy.optimize import linprog, minimize
        z0 = self.Z.T @ (x - self.origin)
        G, h = self.G @ self.Z, self.h - self.G @ self.origin
        constraints = {"type": "ineq", "fun": lambda z: h - G @ z,
                       "jac": lambda z: -G}

        def solve(start):
            return minimize(lambda z: 0.5 * np.dot(z - z0, z - z0), start,
                            jac=lambda z: z - z0, constraints=constraints,
                            method="SLSQP", options={"maxiter": 100, "ftol": 1e-11})

        result = solve(z0)
        if not result.success:
            feasible = linprog(np.zeros(len(z0)), A_ub=G, b_ub=h,
                               bounds=[(None, None)] * len(z0), method="highs",
                               options={"time_limit": 2.0})
            if not feasible.success:
                return None
            result = solve(feasible.x)
        candidate = self.origin + self.Z @ result.x
        return candidate if result.success and self.satisfied(candidate) else None
