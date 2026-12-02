"""Backend-agnostic kinematic chains, constraint IR specs, and evaluator interface.

Environments expose ``get_kinematic_chain(mode, frame_name) -> KinematicChain | None``
and constraints expose ``compile_spec() -> ConstraintSpec | None``. Compiled
evaluators (Numba by default, or pluggable native backends) consume only these
plain-array structures, decoupling fast constraint evaluation and projection
from RAI or any specific environment class.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray

# Elementary constraint IR kind codes.
CK_FRAME_ORI = 0        # AffineFrameOrientationConstraint (eq, m=3, <= tol)
CK_REL_ORI = 1          # AffineRelativeFrameOrientationConstraint (eq, m=3, < tol)
CK_CONE = 2             # FrameAxisConeConstraint (ineq, m=1, <= tol)
CK_TASK_POS_EQ = 3      # AffineTaskSpaceEqualityConstraint pos-only (eq, m<=3, <= tol)
CK_TASK_POS_INEQ = 4    # AffineTaskSpaceInequalityConstraint pos-only (ineq, m<=3, < 0)
CK_REL_POS_EQ = 5       # RelativeAffineTaskSpaceEqualityConstraint pos-only (eq, m<=3, < tol)
CK_REL_POS_INEQ = 6     # RelativeAffineTaskSpaceInequalityConstraint pos-only (ineq, m<=3, <= 0)


@dataclass(frozen=True)
class KinematicChain:
    """Collapsed ancestor joint chain from world root to a single frame.

    Each step k applies fixed rigid offset ``(pre_t[k], pre_R[k])`` followed by
    a 1-DOF elementary joint motion ``q[q_idx[k]]`` of kind ``jkind[k]``
    (0 = hinge rotation, 1 = translation) along local axis ``jaxis[k]``
    (0 = X, 1 = Y, 2 = Z). After all K steps, ``(post_t, post_R)`` maps to the
    target frame.
    """

    pre_t: NDArray      # (K, 3) float64
    pre_R: NDArray      # (K, 3, 3) float64
    q_idx: NDArray      # (K,) int64
    jkind: NDArray      # (K,) int64
    jaxis: NDArray      # (K,) int64
    post_t: NDArray     # (3,) float64
    post_R: NDArray     # (3, 3) float64


@dataclass(frozen=True)
class ConstraintSpec:
    """Backend-agnostic descriptor for a compilable nonlinear constraint."""

    kind: int
    frames: Tuple[str, ...]
    rows: int
    axis: int = 0
    mat: Optional[NDArray] = None
    vec: Optional[NDArray] = None
    tol: Optional[NDArray] = None
    scalar: float = 0.0
    max_angle: float = 0.0


class CompiledConstraintEvaluator(ABC):
    """Interface for pluggable compiled nonlinear constraint backends."""

    # Subclasses that override batch_* with native/vectorized loops set this True.
    has_native_batch: bool = False

    @abstractmethod
    def satisfied_vec(self, q_vec: NDArray) -> bool:
        """Return True iff all compiled nonlinear constraints hold at q_vec."""

    @abstractmethod
    def satisfied_with_affine_vec(self, q_vec: NDArray, affine) -> bool:
        """Return True iff both the affine system and all nonlinear constraints hold."""

    @abstractmethod
    def edge_satisfied_res_vec(self, q1_vec: NDArray, q2_vec: NDArray, resolution: float) -> bool:
        """Check nonlinear constraints along the straight edge [q1_vec, q2_vec]."""

    @abstractmethod
    def project_backtracking_vec(
        self, x_init: NDArray, system, max_iters: int = 80, damping: float = 1e-6
    ) -> Tuple[int, Optional[NDArray]]:
        """Damped Gauss-Newton backtracking projection onto affine + nonlinear constraints.

        Returns ``(status, x_out)`` where status is:
          1 = converged feasible (x_out is ndarray),
          0 = failed/infeasible,
         -1 = needs fallback solver (e.g. SLSQP affine inequality repair).
        """

    def batch_satisfied_vec(self, qs: NDArray) -> NDArray:
        """Default loop fallback for batch nonlinear satisfaction over (M, D)."""
        m = qs.shape[0]
        out = np.empty(m, dtype=np.bool_)
        for i in range(m):
            out[i] = self.satisfied_vec(qs[i])
        return out

    def batch_satisfied_with_affine_vec(self, qs: NDArray, affine) -> NDArray:
        """Default loop fallback for batch affine + nonlinear satisfaction over (M, D)."""
        m = qs.shape[0]
        out = np.empty(m, dtype=np.bool_)
        for i in range(m):
            out[i] = self.satisfied_with_affine_vec(qs[i], affine)
        return out

    def batch_edge_satisfied_res_vec(
        self, q1s: NDArray, q2s: NDArray, resolution: float
    ) -> NDArray:
        """Default loop fallback for batch edge constraint checks over (M, D) pairs."""
        m = q1s.shape[0]
        out = np.empty(m, dtype=np.bool_)
        for i in range(m):
            out[i] = self.edge_satisfied_res_vec(q1s[i], q2s[i], resolution)
        return out

    def batch_project_backtracking_vec(
        self, xs_init: NDArray, system, max_iters: int = 80, damping: float = 1e-6
    ) -> Tuple[NDArray, NDArray]:
        """Default loop fallback for batch backtracking projection over (M, D).

        Returns ``(statuses, xs_out)`` where ``statuses`` has shape ``(M,)`` int8
        (1 = converged, 0 = failed, -1 = needs fallback) and ``xs_out`` has shape ``(M, D)``.
        """
        m, d = xs_init.shape
        statuses = np.empty(m, dtype=np.int8)
        xs_out = np.empty((m, d), dtype=np.float64)
        for i in range(m):
            st, x = self.project_backtracking_vec(xs_init[i], system, max_iters, damping)
            statuses[i] = st
            if st == 1 and x is not None:
                xs_out[i] = x
        return statuses, xs_out


def quat_wxyz_to_R(q) -> NDArray:
    """Convert unit quaternion [w, x, y, z] to a 3x3 rotation matrix."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
