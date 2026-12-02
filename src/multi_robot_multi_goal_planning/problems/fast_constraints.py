"""Backend-agnostic compiled nonlinear constraint evaluation and projection.

Consumes ``KinematicChain`` objects from ``env.get_kinematic_chain(mode, frame)``
and ``ConstraintSpec`` descriptors from ``constraint.compile_spec()``, packs
them into a flat ``PackedConstraintProgram``, and compiles them through the
active constraint backend (Numba by default, or any registered/custom backend
implementing ``CompiledConstraintEvaluator``).

Any constraint or kinematic chain that cannot be compiled falls back
transparently to the standard reference evaluation path.
"""

from dataclasses import dataclass
import math
import numpy as np
from numba import njit

from .affine_system import _affine_satisfied_nb, _affine_project_nb
from .core.kinematics import (
    CK_CONE,
    CK_FRAME_ORI,
    CK_REL_ORI,
    CK_REL_POS_EQ,
    CK_REL_POS_INEQ,
    CK_TASK_POS_EQ,
    CK_TASK_POS_INEQ,
    CompiledConstraintEvaluator,
    ConstraintSpec,
    KinematicChain,
)


@dataclass(frozen=True)
class PackedConstraintProgram:
    """Flat, contiguous array representation of unique frame chains and constraints."""

    ch_start: np.ndarray
    ch_end: np.ndarray
    pre_t: np.ndarray
    pre_R: np.ndarray
    q_idx: np.ndarray
    jkind: np.ndarray
    jaxis: np.ndarray
    post_t: np.ndarray
    post_R: np.ndarray
    c_kind: np.ndarray
    c_f0: np.ndarray
    c_f1: np.ndarray
    c_axis: np.ndarray
    c_rows: np.ndarray
    c_mat: np.ndarray
    c_vec: np.ndarray
    c_tol: np.ndarray
    c_scalar: np.ndarray
    c_max_angle: np.ndarray
    total_rows: int


@njit(cache=True, boundscheck=False)
def _eval_chain_pose(q, pre_t, pre_R, q_idx, jkind, jaxis, s0, s1, post_t, post_R, p_out, R_out):
    """Evaluate world pose (p_out, R_out) for a single collapsed chain slice [s0, s1)."""
    px = 0.0
    py = 0.0
    pz = 0.0
    r00 = 1.0; r01 = 0.0; r02 = 0.0
    r10 = 0.0; r11 = 1.0; r12 = 0.0
    r20 = 0.0; r21 = 0.0; r22 = 1.0

    for k in range(s0, s1):
        # p += R @ pre_t[k]
        tx = pre_t[k, 0]; ty = pre_t[k, 1]; tz = pre_t[k, 2]
        px += r00 * tx + r01 * ty + r02 * tz
        py += r10 * tx + r11 * ty + r12 * tz
        pz += r20 * tx + r21 * ty + r22 * tz

        # R = R @ pre_R[k]
        a00 = pre_R[k, 0, 0]; a01 = pre_R[k, 0, 1]; a02 = pre_R[k, 0, 2]
        a10 = pre_R[k, 1, 0]; a11 = pre_R[k, 1, 1]; a12 = pre_R[k, 1, 2]
        a20 = pre_R[k, 2, 0]; a21 = pre_R[k, 2, 1]; a22 = pre_R[k, 2, 2]
        n00 = r00 * a00 + r01 * a10 + r02 * a20
        n01 = r00 * a01 + r01 * a11 + r02 * a21
        n02 = r00 * a02 + r01 * a12 + r02 * a22
        n10 = r10 * a00 + r11 * a10 + r12 * a20
        n11 = r10 * a01 + r11 * a11 + r12 * a21
        n12 = r10 * a02 + r11 * a12 + r12 * a22
        n20 = r20 * a00 + r21 * a10 + r22 * a20
        n21 = r20 * a01 + r21 * a11 + r22 * a21
        n22 = r20 * a02 + r21 * a12 + r22 * a22
        r00 = n00; r01 = n01; r02 = n02
        r10 = n10; r11 = n11; r12 = n12
        r20 = n20; r21 = n21; r22 = n22

        v = q[q_idx[k]]
        ax = jaxis[k]
        if jkind[k] == 0:
            c = math.cos(v)
            s = math.sin(v)
            if ax == 0:
                c1 = r01 * c + r02 * s; c2 = -r01 * s + r02 * c; r01 = c1; r02 = c2
                c1 = r11 * c + r12 * s; c2 = -r11 * s + r12 * c; r11 = c1; r12 = c2
                c1 = r21 * c + r22 * s; c2 = -r21 * s + r22 * c; r21 = c1; r22 = c2
            elif ax == 1:
                c0 = r00 * c - r02 * s; c2 = r00 * s + r02 * c; r00 = c0; r02 = c2
                c0 = r10 * c - r12 * s; c2 = r10 * s + r12 * c; r10 = c0; r12 = c2
                c0 = r20 * c - r22 * s; c2 = r20 * s + r22 * c; r20 = c0; r22 = c2
            else:
                c0 = r00 * c + r01 * s; c1 = -r00 * s + r01 * c; r00 = c0; r01 = c1
                c0 = r10 * c + r11 * s; c1 = -r10 * s + r11 * c; r10 = c0; r11 = c1
                c0 = r20 * c + r21 * s; c1 = -r20 * s + r21 * c; r20 = c0; r21 = c1
        else:
            if ax == 0:
                px += r00 * v; py += r10 * v; pz += r20 * v
            elif ax == 1:
                px += r01 * v; py += r11 * v; pz += r21 * v
            else:
                px += r02 * v; py += r12 * v; pz += r22 * v

    # Post rigid transform
    tx = post_t[0]; ty = post_t[1]; tz = post_t[2]
    p_out[0] = px + r00 * tx + r01 * ty + r02 * tz
    p_out[1] = py + r10 * tx + r11 * ty + r12 * tz
    p_out[2] = pz + r20 * tx + r21 * ty + r22 * tz

    a00 = post_R[0, 0]; a01 = post_R[0, 1]; a02 = post_R[0, 2]
    a10 = post_R[1, 0]; a11 = post_R[1, 1]; a12 = post_R[1, 2]
    a20 = post_R[2, 0]; a21 = post_R[2, 1]; a22 = post_R[2, 2]
    R_out[0, 0] = r00 * a00 + r01 * a10 + r02 * a20
    R_out[0, 1] = r00 * a01 + r01 * a11 + r02 * a21
    R_out[0, 2] = r00 * a02 + r01 * a12 + r02 * a22
    R_out[1, 0] = r10 * a00 + r11 * a10 + r12 * a20
    R_out[1, 1] = r10 * a01 + r11 * a11 + r12 * a21
    R_out[1, 2] = r10 * a02 + r11 * a12 + r12 * a22
    R_out[2, 0] = r20 * a00 + r21 * a10 + r22 * a20
    R_out[2, 1] = r20 * a01 + r21 * a11 + r22 * a21
    R_out[2, 2] = r20 * a02 + r21 * a12 + r22 * a22


@njit(cache=True, boundscheck=False)
def _eval_chain_pose_and_axes(
    q, pre_t, pre_R, q_idx, jkind, jaxis, s0, s1, post_t, post_R,
    p_out, R_out, origins_out, axes_out,
):
    """Evaluate world pose plus per-joint world origins and axes for analytical Jacobians."""
    px = 0.0; py = 0.0; pz = 0.0
    r00 = 1.0; r01 = 0.0; r02 = 0.0
    r10 = 0.0; r11 = 1.0; r12 = 0.0
    r20 = 0.0; r21 = 0.0; r22 = 1.0

    for k in range(s0, s1):
        tx = pre_t[k, 0]; ty = pre_t[k, 1]; tz = pre_t[k, 2]
        px += r00 * tx + r01 * ty + r02 * tz
        py += r10 * tx + r11 * ty + r12 * tz
        pz += r20 * tx + r21 * ty + r22 * tz

        a00 = pre_R[k, 0, 0]; a01 = pre_R[k, 0, 1]; a02 = pre_R[k, 0, 2]
        a10 = pre_R[k, 1, 0]; a11 = pre_R[k, 1, 1]; a12 = pre_R[k, 1, 2]
        a20 = pre_R[k, 2, 0]; a21 = pre_R[k, 2, 1]; a22 = pre_R[k, 2, 2]
        n00 = r00 * a00 + r01 * a10 + r02 * a20
        n01 = r00 * a01 + r01 * a11 + r02 * a21
        n02 = r00 * a02 + r01 * a12 + r02 * a22
        n10 = r10 * a00 + r11 * a10 + r12 * a20
        n11 = r10 * a01 + r11 * a11 + r12 * a21
        n12 = r10 * a02 + r11 * a12 + r12 * a22
        n20 = r20 * a00 + r21 * a10 + r22 * a20
        n21 = r20 * a01 + r21 * a11 + r22 * a21
        n22 = r20 * a02 + r21 * a12 + r22 * a22
        r00 = n00; r01 = n01; r02 = n02
        r10 = n10; r11 = n11; r12 = n12
        r20 = n20; r21 = n21; r22 = n22

        origins_out[k, 0] = px
        origins_out[k, 1] = py
        origins_out[k, 2] = pz
        ax = jaxis[k]
        if ax == 0:
            axes_out[k, 0] = r00; axes_out[k, 1] = r10; axes_out[k, 2] = r20
        elif ax == 1:
            axes_out[k, 0] = r01; axes_out[k, 1] = r11; axes_out[k, 2] = r21
        else:
            axes_out[k, 0] = r02; axes_out[k, 1] = r12; axes_out[k, 2] = r22

        v = q[q_idx[k]]
        if jkind[k] == 0:
            c = math.cos(v)
            s = math.sin(v)
            if ax == 0:
                c1 = r01 * c + r02 * s; c2 = -r01 * s + r02 * c; r01 = c1; r02 = c2
                c1 = r11 * c + r12 * s; c2 = -r11 * s + r12 * c; r11 = c1; r12 = c2
                c1 = r21 * c + r22 * s; c2 = -r21 * s + r22 * c; r21 = c1; r22 = c2
            elif ax == 1:
                c0 = r00 * c - r02 * s; c2 = r00 * s + r02 * c; r00 = c0; r02 = c2
                c0 = r10 * c - r12 * s; c2 = r10 * s + r12 * c; r10 = c0; r12 = c2
                c0 = r20 * c - r22 * s; c2 = r20 * s + r22 * c; r20 = c0; r22 = c2
            else:
                c0 = r00 * c + r01 * s; c1 = -r00 * s + r01 * c; r00 = c0; r01 = c1
                c0 = r10 * c + r11 * s; c1 = -r10 * s + r11 * c; r10 = c0; r11 = c1
                c0 = r20 * c + r21 * s; c1 = -r20 * s + r21 * c; r20 = c0; r21 = c1
        else:
            if ax == 0:
                px += r00 * v; py += r10 * v; pz += r20 * v
            elif ax == 1:
                px += r01 * v; py += r11 * v; pz += r21 * v
            else:
                px += r02 * v; py += r12 * v; pz += r22 * v

    tx = post_t[0]; ty = post_t[1]; tz = post_t[2]
    p_out[0] = px + r00 * tx + r01 * ty + r02 * tz
    p_out[1] = py + r10 * tx + r11 * ty + r12 * tz
    p_out[2] = pz + r20 * tx + r21 * ty + r22 * tz

    a00 = post_R[0, 0]; a01 = post_R[0, 1]; a02 = post_R[0, 2]
    a10 = post_R[1, 0]; a11 = post_R[1, 1]; a12 = post_R[1, 2]
    a20 = post_R[2, 0]; a21 = post_R[2, 1]; a22 = post_R[2, 2]
    R_out[0, 0] = r00 * a00 + r01 * a10 + r02 * a20
    R_out[0, 1] = r00 * a01 + r01 * a11 + r02 * a21
    R_out[0, 2] = r00 * a02 + r01 * a12 + r02 * a22
    R_out[1, 0] = r10 * a00 + r11 * a10 + r12 * a20
    R_out[1, 1] = r10 * a01 + r11 * a11 + r12 * a21
    R_out[1, 2] = r10 * a02 + r11 * a12 + r12 * a22
    R_out[2, 0] = r20 * a00 + r21 * a10 + r22 * a20
    R_out[2, 1] = r20 * a01 + r21 * a11 + r22 * a21
    R_out[2, 2] = r20 * a02 + r21 * a12 + r22 * a22


@njit(cache=True, boundscheck=False)
def _check_all_constraints_nb(
    q,
    ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
    c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar,
    active_mask,
    p_buf, R_buf, frame_done,
):
    """Return True iff every constraint with active_mask[ci] != 0 is satisfied."""
    n_frames = ch_start.shape[0]
    for fi in range(n_frames):
        frame_done[fi] = 0

    n_c = c_kind.shape[0]
    for ci in range(n_c):
        if active_mask[ci] == 0:
            continue
        f0 = c_f0[ci]
        if frame_done[f0] == 0:
            _eval_chain_pose(
                q, pre_t, pre_R, q_idx, jkind, jaxis,
                ch_start[f0], ch_end[f0], post_t[f0], post_R[f0],
                p_buf[f0], R_buf[f0],
            )
            frame_done[f0] = 1
        f1 = c_f1[ci]
        if f1 >= 0 and frame_done[f1] == 0:
            _eval_chain_pose(
                q, pre_t, pre_R, q_idx, jkind, jaxis,
                ch_start[f1], ch_end[f1], post_t[f1], post_R[f1],
                p_buf[f1], R_buf[f1],
            )
            frame_done[f1] = 1

        ck = c_kind[ci]
        if ck == 0:  # CK_FRAME_ORI
            col = c_axis[ci]
            for i in range(3):
                if abs(R_buf[f0, i, col] - c_vec[ci, i]) > c_tol[ci, i]:
                    return False
        elif ck == 1:  # CK_REL_ORI
            col = c_axis[ci]
            u0 = R_buf[f0, 0, col]; u1 = R_buf[f0, 1, col]; u2 = R_buf[f0, 2, col]
            eps = c_tol[ci, 0]
            for i in range(3):
                v = R_buf[f1, 0, i] * u0 + R_buf[f1, 1, i] * u1 + R_buf[f1, 2, i] * u2
                if abs(v - c_vec[ci, i]) >= eps:
                    return False
        elif ck == 2:  # CK_CONE
            col = c_axis[ci]
            dot = (
                c_vec[ci, 0] * R_buf[f0, 0, col]
                + c_vec[ci, 1] * R_buf[f0, 1, col]
                + c_vec[ci, 2] * R_buf[f0, 2, col]
            )
            if c_scalar[ci] - dot > c_tol[ci, 0]:
                return False
        elif ck == 3:  # CK_TASK_POS_EQ
            m = c_rows[ci]
            p0 = p_buf[f0, 0]; p1 = p_buf[f0, 1]; p2 = p_buf[f0, 2]
            for i in range(m):
                val = (
                    c_mat[ci, i, 0] * p0
                    + c_mat[ci, i, 1] * p1
                    + c_mat[ci, i, 2] * p2
                    - c_vec[ci, i]
                )
                if abs(val) > c_tol[ci, i]:
                    return False
        elif ck == 4:  # CK_TASK_POS_INEQ
            m = c_rows[ci]
            p0 = p_buf[f0, 0]; p1 = p_buf[f0, 1]; p2 = p_buf[f0, 2]
            for i in range(m):
                val = (
                    c_mat[ci, i, 0] * p0
                    + c_mat[ci, i, 1] * p1
                    + c_mat[ci, i, 2] * p2
                    - c_vec[ci, i]
                )
                if val >= 0.0:
                    return False
        elif ck == 5:  # CK_REL_POS_EQ
            dx = p_buf[f1, 0] - p_buf[f0, 0]
            dy = p_buf[f1, 1] - p_buf[f0, 1]
            dz = p_buf[f1, 2] - p_buf[f0, 2]
            rx = R_buf[f0, 0, 0] * dx + R_buf[f0, 1, 0] * dy + R_buf[f0, 2, 0] * dz - c_vec[ci, 0]
            ry = R_buf[f0, 0, 1] * dx + R_buf[f0, 1, 1] * dy + R_buf[f0, 2, 1] * dz - c_vec[ci, 1]
            rz = R_buf[f0, 0, 2] * dx + R_buf[f0, 1, 2] * dy + R_buf[f0, 2, 2] * dz - c_vec[ci, 2]
            m = c_rows[ci]
            eps = c_tol[ci, 0]
            for i in range(m):
                val = c_mat[ci, i, 0] * rx + c_mat[ci, i, 1] * ry + c_mat[ci, i, 2] * rz
                if abs(val) >= eps:
                    return False
        elif ck == 6:  # CK_REL_POS_INEQ
            dx = p_buf[f1, 0] - p_buf[f0, 0]
            dy = p_buf[f1, 1] - p_buf[f0, 1]
            dz = p_buf[f1, 2] - p_buf[f0, 2]
            rx = R_buf[f0, 0, 0] * dx + R_buf[f0, 1, 0] * dy + R_buf[f0, 2, 0] * dz
            ry = R_buf[f0, 0, 1] * dx + R_buf[f0, 1, 1] * dy + R_buf[f0, 2, 1] * dz
            rz = R_buf[f0, 0, 2] * dx + R_buf[f0, 1, 2] * dy + R_buf[f0, 2, 2] * dz
            m = c_rows[ci]
            for i in range(m):
                val = (
                    c_mat[ci, i, 0] * rx
                    + c_mat[ci, i, 1] * ry
                    + c_mat[ci, i, 2] * rz
                    - c_vec[ci, i]
                )
                if val > 0.0:
                    return False
    return True


@njit(cache=True, boundscheck=False)
def _edge_satisfied_nb(
    q1, q2, steps,
    ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
    c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar, c_max_angle,
):
    """Binary-order nonlinear edge validation with invariant & Lipschitz pruning."""
    n = q1.shape[0]
    n_frames = ch_start.shape[0]
    n_c = c_kind.shape[0]
    if n_c == 0 or steps <= 1:
        return True

    delta = np.empty(n, dtype=np.float64)
    for i in range(n):
        delta[i] = q2[i] - q1[i]

    # Precompute per-frame motion flags and total hinge angular variation
    frame_moved = np.zeros(n_frames, dtype=np.int8)
    frame_rot_sum = np.zeros(n_frames, dtype=np.float64)
    for fi in range(n_frames):
        s0 = ch_start[fi]
        s1 = ch_end[fi]
        rot_s = 0.0
        mv = 0
        for k in range(s0, s1):
            d = abs(delta[q_idx[k]])
            if d > 0.0:
                mv = 1
                if jkind[k] == 0:
                    rot_s += d
        frame_moved[fi] = mv
        frame_rot_sum[fi] = rot_s

    # Build initial active mask (bitmask up to 64 constraints) and per-constraint alpha_full
    init_mask = np.uint64(0)
    alpha_full = np.zeros(n_c, dtype=np.float64)
    can_cert = np.zeros(n_c, dtype=np.int8)
    inv_steps = 1.0 / float(steps)

    for ci in range(n_c):
        f0 = c_f0[ci]
        f1 = c_f1[ci]
        if frame_moved[f0] == 0 and (f1 < 0 or frame_moved[f1] == 0):
            continue  # invariant on entire edge
        ck = c_kind[ci]
        if ck == 0:  # CK_FRAME_ORI
            af = frame_rot_sum[f0]
            if af == 0.0:
                continue  # pure translation does not change orientation
            alpha_full[ci] = af
            tol_min = min(c_tol[ci, 0], min(c_tol[ci, 1], c_tol[ci, 2]))
            if af * (2.0 * inv_steps) < tol_min:
                can_cert[ci] = 1
        elif ck == 1:  # CK_REL_ORI
            af = frame_rot_sum[f0] + frame_rot_sum[f1]
            if af == 0.0:
                continue
            alpha_full[ci] = af
            if af * (2.0 * inv_steps) < c_tol[ci, 0]:
                can_cert[ci] = 1
        elif ck == 2:  # CK_CONE
            af = frame_rot_sum[f0]
            if af == 0.0:
                continue
            alpha_full[ci] = af
            if af * (2.0 * inv_steps) < c_max_angle[ci]:
                can_cert[ci] = 1
        init_mask |= (np.uint64(1) << np.uint64(ci))

    if init_mask == np.uint64(0):
        return True

    # Explicit stack for binary-order bisection: max depth <= 64
    stack_lo = np.empty(128, dtype=np.int64)
    stack_hi = np.empty(128, dtype=np.int64)
    stack_mask = np.empty(128, dtype=np.uint64)
    sp = 0
    stack_lo[0] = 0
    stack_hi[0] = steps
    stack_mask[0] = init_mask
    sp = 1

    q_mid = np.empty(n, dtype=np.float64)
    p_buf = np.empty((n_frames, 3), dtype=np.float64)
    R_buf = np.empty((n_frames, 3, 3), dtype=np.float64)
    frame_done = np.empty(n_frames, dtype=np.int8)

    while sp > 0:
        sp -= 1
        lo = stack_lo[sp]
        hi = stack_hi[sp]
        mask = stack_mask[sp]
        span = hi - lo
        if span <= 1 or mask == np.uint64(0):
            continue
        mid = (lo + hi) >> 1
        u = float(mid) * inv_steps
        for i in range(n):
            q_mid[i] = q1[i] + delta[i] * u

        for fi in range(n_frames):
            frame_done[fi] = 0

        # Evaluate active constraints at q_mid and optionally prune certified ones
        check_cert = span >= 4
        max_half_span = float(max(mid - lo, hi - mid)) * inv_steps
        next_mask = mask

        for ci in range(n_c):
            bit = np.uint64(1) << np.uint64(ci)
            if (mask & bit) == np.uint64(0):
                continue
            f0 = c_f0[ci]
            if frame_done[f0] == 0:
                _eval_chain_pose(
                    q_mid, pre_t, pre_R, q_idx, jkind, jaxis,
                    ch_start[f0], ch_end[f0], post_t[f0], post_R[f0],
                    p_buf[f0], R_buf[f0],
                )
                frame_done[f0] = 1
            f1 = c_f1[ci]
            if f1 >= 0 and frame_done[f1] == 0:
                _eval_chain_pose(
                    q_mid, pre_t, pre_R, q_idx, jkind, jaxis,
                    ch_start[f1], ch_end[f1], post_t[f1], post_R[f1],
                    p_buf[f1], R_buf[f1],
                )
                frame_done[f1] = 1

            ck = c_kind[ci]
            if ck == 0:  # CK_FRAME_ORI
                col = c_axis[ci]
                e0 = abs(R_buf[f0, 0, col] - c_vec[ci, 0])
                e1 = abs(R_buf[f0, 1, col] - c_vec[ci, 1])
                e2 = abs(R_buf[f0, 2, col] - c_vec[ci, 2])
                if e0 > c_tol[ci, 0] or e1 > c_tol[ci, 1] or e2 > c_tol[ci, 2]:
                    return False
                if check_cert and can_cert[ci] != 0:
                    alpha = max_half_span * alpha_full[ci]
                    if (
                        e0 + alpha <= c_tol[ci, 0] - 1e-12
                        and e1 + alpha <= c_tol[ci, 1] - 1e-12
                        and e2 + alpha <= c_tol[ci, 2] - 1e-12
                    ):
                        next_mask &= ~bit
            elif ck == 1:  # CK_REL_ORI
                col = c_axis[ci]
                u0 = R_buf[f0, 0, col]; u1 = R_buf[f0, 1, col]; u2 = R_buf[f0, 2, col]
                v0 = R_buf[f1, 0, 0] * u0 + R_buf[f1, 1, 0] * u1 + R_buf[f1, 2, 0] * u2
                v1 = R_buf[f1, 0, 1] * u0 + R_buf[f1, 1, 1] * u1 + R_buf[f1, 2, 1] * u2
                v2 = R_buf[f1, 0, 2] * u0 + R_buf[f1, 1, 2] * u1 + R_buf[f1, 2, 2] * u2
                e0 = abs(v0 - c_vec[ci, 0])
                e1 = abs(v1 - c_vec[ci, 1])
                e2 = abs(v2 - c_vec[ci, 2])
                eps = c_tol[ci, 0]
                if e0 >= eps or e1 >= eps or e2 >= eps:
                    return False
                if check_cert and can_cert[ci] != 0:
                    alpha = max_half_span * alpha_full[ci]
                    eps_s = eps - 1e-12
                    if e0 + alpha < eps_s and e1 + alpha < eps_s and e2 + alpha < eps_s:
                        next_mask &= ~bit
            elif ck == 2:  # CK_CONE
                col = c_axis[ci]
                dot = (
                    c_vec[ci, 0] * R_buf[f0, 0, col]
                    + c_vec[ci, 1] * R_buf[f0, 1, col]
                    + c_vec[ci, 2] * R_buf[f0, 2, col]
                )
                if c_scalar[ci] - dot > c_tol[ci, 0]:
                    return False
                if check_cert and can_cert[ci] != 0:
                    alpha = max_half_span * alpha_full[ci]
                    if alpha < c_max_angle[ci] - 1e-12:
                        d_cl = dot
                        if d_cl > 1.0:
                            d_cl = 1.0
                        elif d_cl < -1.0:
                            d_cl = -1.0
                        if math.acos(d_cl) + alpha <= c_max_angle[ci] - 1e-12:
                            next_mask &= ~bit
            elif ck == 3:  # CK_TASK_POS_EQ
                m = c_rows[ci]
                p0 = p_buf[f0, 0]; p1 = p_buf[f0, 1]; p2 = p_buf[f0, 2]
                for i in range(m):
                    val = (
                        c_mat[ci, i, 0] * p0
                        + c_mat[ci, i, 1] * p1
                        + c_mat[ci, i, 2] * p2
                        - c_vec[ci, i]
                    )
                    if abs(val) > c_tol[ci, i]:
                        return False
            elif ck == 4:  # CK_TASK_POS_INEQ
                m = c_rows[ci]
                p0 = p_buf[f0, 0]; p1 = p_buf[f0, 1]; p2 = p_buf[f0, 2]
                for i in range(m):
                    val = (
                        c_mat[ci, i, 0] * p0
                        + c_mat[ci, i, 1] * p1
                        + c_mat[ci, i, 2] * p2
                        - c_vec[ci, i]
                    )
                    if val >= 0.0:
                        return False
            elif ck == 5:  # CK_REL_POS_EQ
                dx = p_buf[f1, 0] - p_buf[f0, 0]
                dy = p_buf[f1, 1] - p_buf[f0, 1]
                dz = p_buf[f1, 2] - p_buf[f0, 2]
                rx = R_buf[f0, 0, 0] * dx + R_buf[f0, 1, 0] * dy + R_buf[f0, 2, 0] * dz - c_vec[ci, 0]
                ry = R_buf[f0, 0, 1] * dx + R_buf[f0, 1, 1] * dy + R_buf[f0, 2, 1] * dz - c_vec[ci, 1]
                rz = R_buf[f0, 0, 2] * dx + R_buf[f0, 1, 2] * dy + R_buf[f0, 2, 2] * dz - c_vec[ci, 2]
                m = c_rows[ci]
                eps = c_tol[ci, 0]
                for i in range(m):
                    val = c_mat[ci, i, 0] * rx + c_mat[ci, i, 1] * ry + c_mat[ci, i, 2] * rz
                    if abs(val) >= eps:
                        return False
            elif ck == 6:  # CK_REL_POS_INEQ
                dx = p_buf[f1, 0] - p_buf[f0, 0]
                dy = p_buf[f1, 1] - p_buf[f0, 1]
                dz = p_buf[f1, 2] - p_buf[f0, 2]
                rx = R_buf[f0, 0, 0] * dx + R_buf[f0, 1, 0] * dy + R_buf[f0, 2, 0] * dz
                ry = R_buf[f0, 0, 1] * dx + R_buf[f0, 1, 1] * dy + R_buf[f0, 2, 1] * dz
                rz = R_buf[f0, 0, 2] * dx + R_buf[f0, 1, 2] * dy + R_buf[f0, 2, 2] * dz
                m = c_rows[ci]
                for i in range(m):
                    val = (
                        c_mat[ci, i, 0] * rx
                        + c_mat[ci, i, 1] * ry
                        + c_mat[ci, i, 2] * rz
                        - c_vec[ci, i]
                    )
                    if val > 0.0:
                        return False

        if span <= 2 or next_mask == np.uint64(0):
            continue
        stack_lo[sp] = mid
        stack_hi[sp] = hi
        stack_mask[sp] = next_mask
        sp += 1
        stack_lo[sp] = lo
        stack_hi[sp] = mid
        stack_mask[sp] = next_mask
        sp += 1

    return True


@njit(cache=True, boundscheck=False)
def _edge_satisfied_res_nb(
    q1, q2, resolution,
    ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
    c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar, c_max_angle,
):
    """Compute discretization steps from resolution and run binary-order edge check."""
    n = q1.shape[0]
    max_d = 0.0
    for i in range(n):
        d = abs(q2[i] - q1[i])
        if d > max_d:
            max_d = d
    steps = int(math.ceil(max_d / resolution))
    if steps < 2:
        steps = 2
    return _edge_satisfied_nb(
        q1, q2, steps,
        ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
        c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar, c_max_angle,
    )


@njit(cache=True, boundscheck=False)
def _edge_levels_nb(
    q1, q2, steps, depth,
    ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
    c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar,
    active_mask, p_buf, R_buf, frame_done,
):
    """The points of the first `depth` levels of _edge_satisfied_nb's bisection of [0, steps] (mid = (lo + hi) >> 1,
    q1 + delta * (mid * (1 / steps))): the same configurations and predicates (_check_all_constraints_nb), so a
    violation here is a violation of the full check. At most 2**depth - 1 points."""
    n = q1.shape[0]
    if c_kind.shape[0] == 0 or steps <= 1:
        return True
    inv_steps = 1.0 / float(steps)
    q_mid = np.empty(n, dtype=np.float64)
    lo_s = np.empty(64, dtype=np.int64)
    hi_s = np.empty(64, dtype=np.int64)
    d_s = np.empty(64, dtype=np.int64)
    lo_s[0] = 0
    hi_s[0] = steps
    d_s[0] = 1
    sp = 1
    while sp > 0:
        sp -= 1
        lo = lo_s[sp]
        hi = hi_s[sp]
        d = d_s[sp]
        if hi - lo <= 1 or d > depth:
            continue
        mid = (lo + hi) >> 1
        u = float(mid) * inv_steps
        for i in range(n):
            q_mid[i] = q1[i] + (q2[i] - q1[i]) * u
        if not _check_all_constraints_nb(
            q_mid, ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
            c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar,
            active_mask, p_buf, R_buf, frame_done,
        ):
            return False
        lo_s[sp] = mid; hi_s[sp] = hi; d_s[sp] = d + 1; sp += 1
        lo_s[sp] = lo; hi_s[sp] = mid; d_s[sp] = d + 1; sp += 1
    return True


@njit(cache=True, boundscheck=False)
def _edge_levels_res_nb(
    q1, q2, resolution, depth,
    ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
    c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar,
    active_mask, p_buf, R_buf, frame_done,
):
    """_edge_levels_nb with the step count of _edge_satisfied_res_nb (same arithmetic)."""
    n = q1.shape[0]
    max_d = 0.0
    for i in range(n):
        d = abs(q2[i] - q1[i])
        if d > max_d:
            max_d = d
    steps = int(math.ceil(max_d / resolution))
    if steps < 2:
        steps = 2
    return _edge_levels_nb(
        q1, q2, steps, depth,
        ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
        c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar,
        active_mask, p_buf, R_buf, frame_done,
    )


@njit(cache=True, boundscheck=False)
def _satisfied_combined_nb(
    q, lower, upper, A, b, G, h,
    ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
    c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar,
    active_mask, p_buf, R_buf, frame_done,
):
    if not _affine_satisfied_nb(q, lower, upper, A, b, G, h, 1e-8):
        return False
    return _check_all_constraints_nb(
        q,
        ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
        c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar,
        active_mask, p_buf, R_buf, frame_done,
    )


@njit(cache=True, boundscheck=False)
def _eval_residuals_and_jac_nb(
    q, need_jac,
    ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
    c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar,
    p_buf, R_buf, origins_buf, axes_buf, frame_done,
    r_out, J_out,
):
    """Evaluate stacked residual vector r_out (with ineq clamped >=0), feasibility flag, and optional J_out."""
    n = q.shape[0]
    n_frames = ch_start.shape[0]
    n_c = c_kind.shape[0]
    for fi in range(n_frames):
        frame_done[fi] = 0

    feasible = True
    row = 0

    for ci in range(n_c):
        f0 = c_f0[ci]
        if frame_done[f0] == 0:
            if need_jac:
                _eval_chain_pose_and_axes(
                    q, pre_t, pre_R, q_idx, jkind, jaxis,
                    ch_start[f0], ch_end[f0], post_t[f0], post_R[f0],
                    p_buf[f0], R_buf[f0], origins_buf, axes_buf,
                )
            else:
                _eval_chain_pose(
                    q, pre_t, pre_R, q_idx, jkind, jaxis,
                    ch_start[f0], ch_end[f0], post_t[f0], post_R[f0],
                    p_buf[f0], R_buf[f0],
                )
            frame_done[f0] = 1
        f1 = c_f1[ci]
        if f1 >= 0 and frame_done[f1] == 0:
            if need_jac:
                _eval_chain_pose_and_axes(
                    q, pre_t, pre_R, q_idx, jkind, jaxis,
                    ch_start[f1], ch_end[f1], post_t[f1], post_R[f1],
                    p_buf[f1], R_buf[f1], origins_buf, axes_buf,
                )
            else:
                _eval_chain_pose(
                    q, pre_t, pre_R, q_idx, jkind, jaxis,
                    ch_start[f1], ch_end[f1], post_t[f1], post_R[f1],
                    p_buf[f1], R_buf[f1],
                )
            frame_done[f1] = 1

        ck = c_kind[ci]
        m = c_rows[ci]
        if need_jac:
            for i in range(m):
                for j in range(n):
                    J_out[row + i, j] = 0.0

        if ck == 0:  # CK_FRAME_ORI (m=3)
            col = c_axis[ci]
            u0 = R_buf[f0, 0, col]; u1 = R_buf[f0, 1, col]; u2 = R_buf[f0, 2, col]
            r0 = u0 - c_vec[ci, 0]; r1 = u1 - c_vec[ci, 1]; r2 = u2 - c_vec[ci, 2]
            r_out[row] = r0; r_out[row + 1] = r1; r_out[row + 2] = r2
            if abs(r0) > c_tol[ci, 0] or abs(r1) > c_tol[ci, 1] or abs(r2) > c_tol[ci, 2]:
                feasible = False
            if need_jac:
                for k in range(ch_start[f0], ch_end[f0]):
                    if jkind[k] == 0:
                        qj = q_idx[k]
                        ax = axes_buf[k, 0]; ay = axes_buf[k, 1]; az = axes_buf[k, 2]
                        J_out[row, qj] += ay * u2 - az * u1
                        J_out[row + 1, qj] += az * u0 - ax * u2
                        J_out[row + 2, qj] += ax * u1 - ay * u0

        elif ck == 1:  # CK_REL_ORI (m=3)
            col = c_axis[ci]
            u0 = R_buf[f0, 0, col]; u1 = R_buf[f0, 1, col]; u2 = R_buf[f0, 2, col]
            eps = c_tol[ci, 0]
            for i in range(3):
                v = R_buf[f1, 0, i] * u0 + R_buf[f1, 1, i] * u1 + R_buf[f1, 2, i] * u2 - c_vec[ci, i]
                r_out[row + i] = v
                if abs(v) >= eps:
                    feasible = False
            if need_jac:
                for k in range(ch_start[f0], ch_end[f0]):
                    if jkind[k] == 0:
                        qj = q_idx[k]
                        ax = axes_buf[k, 0]; ay = axes_buf[k, 1]; az = axes_buf[k, 2]
                        cx = ay * u2 - az * u1
                        cy = az * u0 - ax * u2
                        cz = ax * u1 - ay * u0
                        for i in range(3):
                            J_out[row + i, qj] += (
                                R_buf[f1, 0, i] * cx + R_buf[f1, 1, i] * cy + R_buf[f1, 2, i] * cz
                            )
                for k in range(ch_start[f1], ch_end[f1]):
                    if jkind[k] == 0:
                        qj = q_idx[k]
                        ax = axes_buf[k, 0]; ay = axes_buf[k, 1]; az = axes_buf[k, 2]
                        cx = ay * u2 - az * u1
                        cy = az * u0 - ax * u2
                        cz = ax * u1 - ay * u0
                        for i in range(3):
                            J_out[row + i, qj] -= (
                                R_buf[f1, 0, i] * cx + R_buf[f1, 1, i] * cy + R_buf[f1, 2, i] * cz
                            )

        elif ck == 2:  # CK_CONE (ineq, m=1)
            col = c_axis[ci]
            u0 = R_buf[f0, 0, col]; u1 = R_buf[f0, 1, col]; u2 = R_buf[f0, 2, col]
            dx = c_vec[ci, 0]; dy = c_vec[ci, 1]; dz = c_vec[ci, 2]
            raw = c_scalar[ci] - (dx * u0 + dy * u1 + dz * u2)
            if raw > c_tol[ci, 0]:
                feasible = False
            if raw > 0.0:
                r_out[row] = raw
                if need_jac:
                    for k in range(ch_start[f0], ch_end[f0]):
                        if jkind[k] == 0:
                            qj = q_idx[k]
                            ax = axes_buf[k, 0]; ay = axes_buf[k, 1]; az = axes_buf[k, 2]
                            cx = ay * u2 - az * u1
                            cy = az * u0 - ax * u2
                            cz = ax * u1 - ay * u0
                            J_out[row, qj] -= dx * cx + dy * cy + dz * cz
            else:
                r_out[row] = 0.0

        elif ck == 3 or ck == 4:  # CK_TASK_POS_EQ / INEQ
            p0 = p_buf[f0, 0]; p1 = p_buf[f0, 1]; p2 = p_buf[f0, 2]
            any_active = False
            for i in range(m):
                raw = (
                    c_mat[ci, i, 0] * p0
                    + c_mat[ci, i, 1] * p1
                    + c_mat[ci, i, 2] * p2
                    - c_vec[ci, i]
                )
                if ck == 3:
                    r_out[row + i] = raw
                    if abs(raw) > c_tol[ci, i]:
                        feasible = False
                    any_active = True
                else:
                    if raw >= 0.0:
                        feasible = False
                    if raw > 0.0:
                        r_out[row + i] = raw
                        any_active = True
                    else:
                        r_out[row + i] = 0.0
            if need_jac and any_active:
                for k in range(ch_start[f0], ch_end[f0]):
                    qj = q_idx[k]
                    if jkind[k] == 0:
                        ax = axes_buf[k, 0]; ay = axes_buf[k, 1]; az = axes_buf[k, 2]
                        rx = p0 - origins_buf[k, 0]
                        ry = p1 - origins_buf[k, 1]
                        rz = p2 - origins_buf[k, 2]
                        jx = ay * rz - az * ry
                        jy = az * rx - ax * rz
                        jz = ax * ry - ay * rx
                    else:
                        jx = axes_buf[k, 0]; jy = axes_buf[k, 1]; jz = axes_buf[k, 2]
                    for i in range(m):
                        if ck == 3 or r_out[row + i] > 0.0:
                            J_out[row + i, qj] += (
                                c_mat[ci, i, 0] * jx + c_mat[ci, i, 1] * jy + c_mat[ci, i, 2] * jz
                            )

        elif ck == 5 or ck == 6:  # CK_REL_POS_EQ / INEQ
            dx = p_buf[f1, 0] - p_buf[f0, 0]
            dy = p_buf[f1, 1] - p_buf[f0, 1]
            dz = p_buf[f1, 2] - p_buf[f0, 2]
            prx = R_buf[f0, 0, 0] * dx + R_buf[f0, 1, 0] * dy + R_buf[f0, 2, 0] * dz
            pry = R_buf[f0, 0, 1] * dx + R_buf[f0, 1, 1] * dy + R_buf[f0, 2, 1] * dz
            prz = R_buf[f0, 0, 2] * dx + R_buf[f0, 1, 2] * dy + R_buf[f0, 2, 2] * dz
            any_active = False
            if ck == 5:
                ex = prx - c_vec[ci, 0]; ey = pry - c_vec[ci, 1]; ez = prz - c_vec[ci, 2]
                eps = c_tol[ci, 0]
                for i in range(m):
                    raw = c_mat[ci, i, 0] * ex + c_mat[ci, i, 1] * ey + c_mat[ci, i, 2] * ez
                    r_out[row + i] = raw
                    if abs(raw) >= eps:
                        feasible = False
                any_active = True
            else:
                for i in range(m):
                    raw = (
                        c_mat[ci, i, 0] * prx
                        + c_mat[ci, i, 1] * pry
                        + c_mat[ci, i, 2] * prz
                        - c_vec[ci, i]
                    )
                    if raw > 0.0:
                        feasible = False
                        r_out[row + i] = raw
                        any_active = True
                    else:
                        r_out[row + i] = 0.0
            if need_jac and any_active:
                p1x = p_buf[f1, 0]; p1y = p_buf[f1, 1]; p1z = p_buf[f1, 2]
                # Contribution from f1 (+)
                for k in range(ch_start[f1], ch_end[f1]):
                    qj = q_idx[k]
                    if jkind[k] == 0:
                        ax = axes_buf[k, 0]; ay = axes_buf[k, 1]; az = axes_buf[k, 2]
                        rx = p1x - origins_buf[k, 0]
                        ry = p1y - origins_buf[k, 1]
                        rz = p1z - origins_buf[k, 2]
                        wx = ay * rz - az * ry
                        wy = az * rx - ax * rz
                        wz = ax * ry - ay * rx
                    else:
                        wx = axes_buf[k, 0]; wy = axes_buf[k, 1]; wz = axes_buf[k, 2]
                    lx = R_buf[f0, 0, 0] * wx + R_buf[f0, 1, 0] * wy + R_buf[f0, 2, 0] * wz
                    ly = R_buf[f0, 0, 1] * wx + R_buf[f0, 1, 1] * wy + R_buf[f0, 2, 1] * wz
                    lz = R_buf[f0, 0, 2] * wx + R_buf[f0, 1, 2] * wy + R_buf[f0, 2, 2] * wz
                    for i in range(m):
                        if ck == 5 or r_out[row + i] > 0.0:
                            J_out[row + i, qj] += (
                                c_mat[ci, i, 0] * lx + c_mat[ci, i, 1] * ly + c_mat[ci, i, 2] * lz
                            )
                # Contribution from f0 (-)
                for k in range(ch_start[f0], ch_end[f0]):
                    qj = q_idx[k]
                    if jkind[k] == 0:
                        ax = axes_buf[k, 0]; ay = axes_buf[k, 1]; az = axes_buf[k, 2]
                        rx = p1x - origins_buf[k, 0]
                        ry = p1y - origins_buf[k, 1]
                        rz = p1z - origins_buf[k, 2]
                        wx = ay * rz - az * ry
                        wy = az * rx - ax * rz
                        wz = ax * ry - ay * rx
                    else:
                        wx = axes_buf[k, 0]; wy = axes_buf[k, 1]; wz = axes_buf[k, 2]
                    lx = R_buf[f0, 0, 0] * wx + R_buf[f0, 1, 0] * wy + R_buf[f0, 2, 0] * wz
                    ly = R_buf[f0, 0, 1] * wx + R_buf[f0, 1, 1] * wy + R_buf[f0, 2, 1] * wz
                    lz = R_buf[f0, 0, 2] * wx + R_buf[f0, 1, 2] * wy + R_buf[f0, 2, 2] * wz
                    for i in range(m):
                        if ck == 5 or r_out[row + i] > 0.0:
                            J_out[row + i, qj] -= (
                                c_mat[ci, i, 0] * lx + c_mat[ci, i, 1] * ly + c_mat[ci, i, 2] * lz
                            )

        row += m

    return feasible


@njit(cache=True, boundscheck=False)
def _solve_spd(A, b, x_out):
    """Cholesky solver for small SPD linear system A x = b (returns False if not SPD)."""
    m = b.shape[0]
    L = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        for j in range(i + 1):
            s = A[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                if s <= 1e-30 or not math.isfinite(s):
                    return False
                L[i, j] = math.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    # Forward solve L y = b
    y = np.empty(m, dtype=np.float64)
    for i in range(m):
        s = b[i]
        for k in range(i):
            s -= L[i, k] * y[k]
        y[i] = s / L[i, i]
    # Backward solve L^T x = y
    for i in range(m - 1, -1, -1):
        s = y[i]
        for k in range(i + 1, m):
            s -= L[k, i] * x_out[k]
        x_out[i] = s / L[i, i]
    return True


@njit(cache=True, boundscheck=False)
def _project_backtracking_nb(
    x_init, max_iters, damping,
    origin, Z, lower, upper, A, b, G, h,
    ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
    c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar,
    total_rows,
):
    """Compiled damped Gauss-Newton backtracking projection.

    Returns ``(status, x_out)`` where status is:
      1 = converged feasible, 0 = failed/infeasible, -1 = needs fallback SLSQP affine repair.
    """
    n = x_init.shape[0]
    k = Z.shape[1]
    n_frames = ch_start.shape[0]
    total_steps = pre_t.shape[0]

    ok, x = _affine_project_nb(x_init, origin, Z, lower, upper, A, b, G, h, 1e-8, True)
    if not ok:
        return -1, np.empty(0, dtype=np.float64)

    p_buf = np.empty((n_frames, 3), dtype=np.float64)
    R_buf = np.empty((n_frames, 3, 3), dtype=np.float64)
    origins_buf = np.empty((max(total_steps, 1), 3), dtype=np.float64)
    axes_buf = np.empty((max(total_steps, 1), 3), dtype=np.float64)
    frame_done = np.empty(n_frames, dtype=np.int8)

    r = np.empty(total_rows, dtype=np.float64)
    r_trial = np.empty(total_rows, dtype=np.float64)
    J = np.empty((total_rows, n), dtype=np.float64)
    J_dummy = np.empty((1, 1), dtype=np.float64)
    reduced = np.empty((total_rows, k), dtype=np.float64)
    direction = np.empty(n, dtype=np.float64)
    step = np.empty(k, dtype=np.float64)
    x_cand = np.empty(n, dtype=np.float64)

    m = total_rows
    if m < k:
        gram = np.empty((m, m), dtype=np.float64)
        sol = np.empty(m, dtype=np.float64)
    else:
        gram = np.empty((k, k), dtype=np.float64)
        rhs = np.empty(k, dtype=np.float64)

    for iteration in range(max_iters + 1):
        feas = _eval_residuals_and_jac_nb(
            x, True,
            ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
            c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar,
            p_buf, R_buf, origins_buf, axes_buf, frame_done,
            r, J,
        )
        merit = 0.0
        for i in range(m):
            merit += r[i] * r[i]
        if not math.isfinite(merit):
            return 0, np.empty(0, dtype=np.float64)
        if feas:
            return 1, x
        if iteration == max_iters or k == 0:
            return 0, np.empty(0, dtype=np.float64)

        # reduced = J @ Z (m x k)
        for i in range(m):
            for col in range(k):
                s = 0.0
                for j in range(n):
                    s += J[i, j] * Z[j, col]
                if not math.isfinite(s):
                    return 0, np.empty(0, dtype=np.float64)
                reduced[i, col] = s

        if m < k:
            for i in range(m):
                for j in range(i + 1):
                    s = 0.0
                    for col in range(k):
                        s += reduced[i, col] * reduced[j, col]
                    if i == j:
                        s += damping
                    gram[i, j] = s
                    gram[j, i] = s
            if not _solve_spd(gram, r, sol):
                return 0, np.empty(0, dtype=np.float64)
            for col in range(k):
                s = 0.0
                for i in range(m):
                    s += reduced[i, col] * sol[i]
                step[col] = -s
        else:
            for i in range(k):
                for j in range(i + 1):
                    s = 0.0
                    for row_i in range(m):
                        s += reduced[row_i, i] * reduced[row_i, j]
                    if i == j:
                        s += damping
                    gram[i, j] = s
                    gram[j, i] = s
                sr = 0.0
                for row_i in range(m):
                    sr += reduced[row_i, i] * r[row_i]
                rhs[i] = -sr
            if not _solve_spd(gram, rhs, step):
                return 0, np.empty(0, dtype=np.float64)

        for j in range(n):
            s = 0.0
            for col in range(k):
                s += Z[j, col] * step[col]
            direction[j] = s

        accepted = False
        scale = 1.0
        for _ in range(12):
            for j in range(n):
                x_cand[j] = x[j] + scale * direction[j]
            ok_t, trial = _affine_project_nb(
                x_cand, origin, Z, lower, upper, A, b, G, h, 1e-8, True
            )
            if not ok_t:
                # If fast box-clip couldn't repair affine inequalities, let fallback handle it
                if G.shape[0] > 0:
                    return -1, np.empty(0, dtype=np.float64)
                scale *= 0.5
                continue
            feas_t = _eval_residuals_and_jac_nb(
                trial, False,
                ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
                c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar,
                p_buf, R_buf, origins_buf, axes_buf, frame_done,
                r_trial, J_dummy,
            )
            t_merit = 0.0
            for i in range(m):
                t_merit += r_trial[i] * r_trial[i]
            if math.isfinite(t_merit) and t_merit < merit:
                if feas_t:
                    return 1, trial
                x = trial
                accepted = True
                break
            scale *= 0.5

        if not accepted:
            return 0, np.empty(0, dtype=np.float64)

    return 0, np.empty(0, dtype=np.float64)


@njit(cache=True, boundscheck=False)
def _batch_satisfied_nb(
    qs,
    ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
    c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar,
    active_mask, p_buf, R_buf, frame_done,
):
    m = qs.shape[0]
    out = np.empty(m, dtype=np.bool_)
    for i in range(m):
        out[i] = _check_all_constraints_nb(
            qs[i],
            ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
            c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar,
            active_mask, p_buf, R_buf, frame_done,
        )
    return out


@njit(cache=True, boundscheck=False)
def _batch_satisfied_combined_nb(
    qs, lower, upper, A, b, G, h,
    ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
    c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar,
    active_mask, p_buf, R_buf, frame_done,
):
    m = qs.shape[0]
    out = np.empty(m, dtype=np.bool_)
    for i in range(m):
        q = qs[i]
        if not _affine_satisfied_nb(q, lower, upper, A, b, G, h, 1e-8):
            out[i] = False
        else:
            out[i] = _check_all_constraints_nb(
                q,
                ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
                c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar,
                active_mask, p_buf, R_buf, frame_done,
            )
    return out


@njit(cache=True, boundscheck=False)
def _batch_edge_satisfied_res_nb(
    q1s, q2s, resolution,
    ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
    c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar, c_max_angle,
):
    m = q1s.shape[0]
    out = np.empty(m, dtype=np.bool_)
    for i in range(m):
        out[i] = _edge_satisfied_res_nb(
            q1s[i], q2s[i], resolution,
            ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
            c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar, c_max_angle,
        )
    return out


@njit(cache=True, boundscheck=False)
def _batch_project_backtracking_nb(
    xs_init, max_iters, damping,
    origin, Z, lower, upper, A, b, G, h,
    ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
    c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar,
    total_rows,
):
    m = xs_init.shape[0]
    d = xs_init.shape[1]
    statuses = np.empty(m, dtype=np.int8)
    xs_out = np.empty((m, d), dtype=np.float64)
    for i in range(m):
        st, x = _project_backtracking_nb(
            xs_init[i], max_iters, damping,
            origin, Z, lower, upper, A, b, G, h,
            ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
            c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar,
            total_rows,
        )
        statuses[i] = st
        if st == 1:
            for j in range(d):
                xs_out[i, j] = x[j]
    return statuses, xs_out


class NumbaConstraintEvaluator(CompiledConstraintEvaluator):
    """Numba-compiled implementation of ``CompiledConstraintEvaluator``."""

    has_native_batch = True

    def __init__(self, program: PackedConstraintProgram):
        self.program = program
        self.ch_start = program.ch_start
        self.ch_end = program.ch_end
        self.pre_t = program.pre_t
        self.pre_R = program.pre_R
        self.q_idx = program.q_idx
        self.jkind = program.jkind
        self.jaxis = program.jaxis
        self.post_t = program.post_t
        self.post_R = program.post_R
        self.c_kind = program.c_kind
        self.c_f0 = program.c_f0
        self.c_f1 = program.c_f1
        self.c_axis = program.c_axis
        self.c_rows = program.c_rows
        self.c_mat = program.c_mat
        self.c_vec = program.c_vec
        self.c_tol = program.c_tol
        self.c_scalar = program.c_scalar
        self.c_max_angle = program.c_max_angle
        self.total_rows = int(program.total_rows)
        n_frames = program.ch_start.shape[0]
        self._active_all = np.ones(program.c_kind.shape[0], dtype=np.int8)
        self._p_buf = np.empty((n_frames, 3), dtype=np.float64)
        self._R_buf = np.empty((n_frames, 3, 3), dtype=np.float64)
        self._frame_done = np.empty(n_frames, dtype=np.int8)

    def satisfied_vec(self, q_vec):
        if type(q_vec) is not np.ndarray or q_vec.dtype != np.float64 or q_vec.ndim != 1:
            q_vec = np.asarray(q_vec, dtype=np.float64).reshape(-1)
        return _check_all_constraints_nb(
            q_vec,
            self.ch_start, self.ch_end, self.pre_t, self.pre_R,
            self.q_idx, self.jkind, self.jaxis, self.post_t, self.post_R,
            self.c_kind, self.c_f0, self.c_f1, self.c_axis, self.c_rows,
            self.c_mat, self.c_vec, self.c_tol, self.c_scalar,
            self._active_all,
            self._p_buf, self._R_buf, self._frame_done,
        )

    def satisfied_with_affine_vec(self, q_vec, affine):
        if type(q_vec) is not np.ndarray or q_vec.dtype != np.float64 or q_vec.ndim != 1:
            q_vec = np.asarray(q_vec, dtype=np.float64).reshape(-1)
        return _satisfied_combined_nb(
            q_vec, affine._lower, affine._upper, affine.A, affine.b,
            affine._G_ineq, affine._h_ineq,
            self.ch_start, self.ch_end, self.pre_t, self.pre_R,
            self.q_idx, self.jkind, self.jaxis, self.post_t, self.post_R,
            self.c_kind, self.c_f0, self.c_f1, self.c_axis, self.c_rows,
            self.c_mat, self.c_vec, self.c_tol, self.c_scalar,
            self._active_all,
            self._p_buf, self._R_buf, self._frame_done,
        )

    def edge_satisfied_res_vec(self, q1_vec, q2_vec, resolution):
        if type(q1_vec) is not np.ndarray or q1_vec.dtype != np.float64:
            q1_vec = np.asarray(q1_vec, dtype=np.float64).reshape(-1)
        if type(q2_vec) is not np.ndarray or q2_vec.dtype != np.float64:
            q2_vec = np.asarray(q2_vec, dtype=np.float64).reshape(-1)
        return _edge_satisfied_res_nb(
            q1_vec, q2_vec, float(resolution),
            self.ch_start, self.ch_end, self.pre_t, self.pre_R,
            self.q_idx, self.jkind, self.jaxis, self.post_t, self.post_R,
            self.c_kind, self.c_f0, self.c_f1, self.c_axis, self.c_rows,
            self.c_mat, self.c_vec, self.c_tol, self.c_scalar, self.c_max_angle,
        )

    def edge_satisfied_vec(self, q1_vec, q2_vec, steps):
        if type(q1_vec) is not np.ndarray or q1_vec.dtype != np.float64:
            q1_vec = np.asarray(q1_vec, dtype=np.float64).reshape(-1)
        if type(q2_vec) is not np.ndarray or q2_vec.dtype != np.float64:
            q2_vec = np.asarray(q2_vec, dtype=np.float64).reshape(-1)
        return _edge_satisfied_nb(
            q1_vec, q2_vec, int(steps),
            self.ch_start, self.ch_end, self.pre_t, self.pre_R,
            self.q_idx, self.jkind, self.jaxis, self.post_t, self.post_R,
            self.c_kind, self.c_f0, self.c_f1, self.c_axis, self.c_rows,
            self.c_mat, self.c_vec, self.c_tol, self.c_scalar, self.c_max_angle,
        )

    def edge_levels_vec(self, q1_vec, q2_vec, resolution, depth):
        """The first `depth` bisection levels of the points edge_satisfied_res_vec(q1, q2, resolution) checks."""
        if type(q1_vec) is not np.ndarray or q1_vec.dtype != np.float64:
            q1_vec = np.asarray(q1_vec, dtype=np.float64).reshape(-1)
        if type(q2_vec) is not np.ndarray or q2_vec.dtype != np.float64:
            q2_vec = np.asarray(q2_vec, dtype=np.float64).reshape(-1)
        return _edge_levels_res_nb(
            q1_vec, q2_vec, float(resolution), int(depth),
            self.ch_start, self.ch_end, self.pre_t, self.pre_R,
            self.q_idx, self.jkind, self.jaxis, self.post_t, self.post_R,
            self.c_kind, self.c_f0, self.c_f1, self.c_axis, self.c_rows,
            self.c_mat, self.c_vec, self.c_tol, self.c_scalar,
            self._active_all, self._p_buf, self._R_buf, self._frame_done,
        )

    def project_backtracking_vec(self, x_init, system, max_iters=80, damping=1e-6):
        if not system.consistent:
            return 0, None
        if type(x_init) is not np.ndarray or x_init.dtype != np.float64 or x_init.ndim != 1:
            x_init = np.asarray(x_init, dtype=np.float64).reshape(-1)
        status, x_out = _project_backtracking_nb(
            x_init, int(max_iters), float(damping),
            system.origin, system.Z, system._lower, system._upper,
            system.A, system.b, system._G_ineq, system._h_ineq,
            self.ch_start, self.ch_end, self.pre_t, self.pre_R,
            self.q_idx, self.jkind, self.jaxis, self.post_t, self.post_R,
            self.c_kind, self.c_f0, self.c_f1, self.c_axis, self.c_rows,
            self.c_mat, self.c_vec, self.c_tol, self.c_scalar,
            self.total_rows,
        )
        return int(status), (x_out if status == 1 else None)

    def batch_satisfied_vec(self, qs):
        arr = qs if (isinstance(qs, np.ndarray) and qs.dtype == np.float64 and qs.ndim == 2) else np.asarray(qs, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] == 0:
            return np.empty(0, dtype=np.bool_)
        return _batch_satisfied_nb(
            arr,
            self.ch_start, self.ch_end, self.pre_t, self.pre_R,
            self.q_idx, self.jkind, self.jaxis, self.post_t, self.post_R,
            self.c_kind, self.c_f0, self.c_f1, self.c_axis, self.c_rows,
            self.c_mat, self.c_vec, self.c_tol, self.c_scalar,
            self._active_all,
            self._p_buf, self._R_buf, self._frame_done,
        )

    def batch_satisfied_with_affine_vec(self, qs, affine):
        arr = qs if (isinstance(qs, np.ndarray) and qs.dtype == np.float64 and qs.ndim == 2) else np.asarray(qs, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] == 0:
            return np.empty(0, dtype=np.bool_)
        return _batch_satisfied_combined_nb(
            arr, affine._lower, affine._upper, affine.A, affine.b,
            affine._G_ineq, affine._h_ineq,
            self.ch_start, self.ch_end, self.pre_t, self.pre_R,
            self.q_idx, self.jkind, self.jaxis, self.post_t, self.post_R,
            self.c_kind, self.c_f0, self.c_f1, self.c_axis, self.c_rows,
            self.c_mat, self.c_vec, self.c_tol, self.c_scalar,
            self._active_all,
            self._p_buf, self._R_buf, self._frame_done,
        )

    def batch_edge_satisfied_res_vec(self, q1s, q2s, resolution):
        a1 = q1s if (isinstance(q1s, np.ndarray) and q1s.dtype == np.float64 and q1s.ndim == 2) else np.asarray(q1s, dtype=np.float64)
        a2 = q2s if (isinstance(q2s, np.ndarray) and q2s.dtype == np.float64 and q2s.ndim == 2) else np.asarray(q2s, dtype=np.float64)
        if a1.ndim == 1:
            a1 = a1.reshape(1, -1)
        if a2.ndim == 1:
            a2 = a2.reshape(1, -1)
        if a1.shape[0] == 0:
            return np.empty(0, dtype=np.bool_)
        return _batch_edge_satisfied_res_nb(
            a1, a2, float(resolution),
            self.ch_start, self.ch_end, self.pre_t, self.pre_R,
            self.q_idx, self.jkind, self.jaxis, self.post_t, self.post_R,
            self.c_kind, self.c_f0, self.c_f1, self.c_axis, self.c_rows,
            self.c_mat, self.c_vec, self.c_tol, self.c_scalar, self.c_max_angle,
        )

    def batch_project_backtracking_vec(self, xs_init, system, max_iters=80, damping=1e-6):
        arr = xs_init if (isinstance(xs_init, np.ndarray) and xs_init.dtype == np.float64 and xs_init.ndim == 2) else np.asarray(xs_init, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        m = arr.shape[0]
        if m == 0:
            return np.empty(0, dtype=np.int8), np.empty((0, arr.shape[1]), dtype=np.float64)
        if not system.consistent:
            return np.zeros(m, dtype=np.int8), np.empty_like(arr)
        return _batch_project_backtracking_nb(
            arr, int(max_iters), float(damping),
            system.origin, system.Z, system._lower, system._upper,
            system.A, system.b, system._G_ineq, system._h_ineq,
            self.ch_start, self.ch_end, self.pre_t, self.pre_R,
            self.q_idx, self.jkind, self.jaxis, self.post_t, self.post_R,
            self.c_kind, self.c_f0, self.c_f1, self.c_axis, self.c_rows,
            self.c_mat, self.c_vec, self.c_tol, self.c_scalar,
            self.total_rows,
        )


# Backwards-compatible alias
CompiledNonlinearConstraints = NumbaConstraintEvaluator

_CONSTRAINT_BACKENDS = {
    "numba": NumbaConstraintEvaluator,
    "reference": lambda program: None,
    "rai": lambda program: None,
    "python": lambda program: None,
    "none": lambda program: None,
}


def register_constraint_backend(name: str, compiler):
    """Register a custom compiled constraint backend (e.g. C++ or CoMotion FK).

    ``compiler`` is called with a ``PackedConstraintProgram`` and must return a
    ``CompiledConstraintEvaluator`` instance (or ``None`` to fall back).
    """
    _CONSTRAINT_BACKENDS[name] = compiler


def pack_constraint_program(env, mode, nonlinear_constraints):
    """Build a backend-agnostic ``PackedConstraintProgram`` via env & constraint interfaces."""
    n_c = len(nonlinear_constraints)
    if n_c == 0 or n_c > 64:
        return None
    get_chain = getattr(env, "get_kinematic_chain", None)
    if get_chain is None:
        return None

    frame_map = {}  # (id(c_mode), frame_name) -> int frame slot
    chains = []

    def get_frame_slot(c_mode, frame_name):
        key = (id(c_mode), frame_name)
        idx = frame_map.get(key)
        if idx is not None:
            return idx
        chain = get_chain(c_mode, frame_name)
        if chain is None:
            return None
        idx = len(chains)
        frame_map[key] = idx
        chains.append(chain)
        return idx

    c_kind = np.empty(n_c, dtype=np.int64)
    c_f0 = np.empty(n_c, dtype=np.int64)
    c_f1 = np.full(n_c, -1, dtype=np.int64)
    c_axis = np.zeros(n_c, dtype=np.int64)
    c_rows = np.zeros(n_c, dtype=np.int64)
    c_mat = np.zeros((n_c, 3, 3), dtype=np.float64)
    c_vec = np.zeros((n_c, 3), dtype=np.float64)
    c_tol = np.zeros((n_c, 3), dtype=np.float64)
    c_scalar = np.zeros(n_c, dtype=np.float64)
    c_max_angle = np.zeros(n_c, dtype=np.float64)

    total_rows = 0
    for ci, raw_c in enumerate(nonlinear_constraints):
        c = getattr(raw_c, "_constraint", raw_c)
        c_mode = getattr(raw_c, "_bound_mode", mode)
        spec_fn = getattr(c, "compile_spec", None)
        spec = spec_fn() if spec_fn is not None else None
        if spec is None:
            return None

        f0 = get_frame_slot(c_mode, spec.frames[0])
        if f0 is None:
            return None
        f1 = -1
        if len(spec.frames) > 1:
            f1 = get_frame_slot(c_mode, spec.frames[1])
            if f1 is None:
                return None

        c_kind[ci] = spec.kind
        c_f0[ci] = f0
        c_f1[ci] = f1
        c_axis[ci] = spec.axis
        c_rows[ci] = spec.rows
        if spec.mat is not None:
            m = spec.mat.shape[0]
            c_mat[ci, :m, :] = spec.mat
        if spec.vec is not None:
            v = np.asarray(spec.vec, dtype=np.float64).reshape(-1)
            c_vec[ci, : len(v)] = v
        if spec.tol is not None:
            t = np.asarray(spec.tol, dtype=np.float64).reshape(-1)
            c_tol[ci, : len(t)] = t
        c_scalar[ci] = spec.scalar
        c_max_angle[ci] = spec.max_angle
        total_rows += spec.rows

    n_frames = len(chains)
    ch_start = np.empty(n_frames, dtype=np.int64)
    ch_end = np.empty(n_frames, dtype=np.int64)
    post_t = np.empty((n_frames, 3), dtype=np.float64)
    post_R = np.empty((n_frames, 3, 3), dtype=np.float64)

    total_steps = sum(len(ch.q_idx) for ch in chains)
    pre_t = np.empty((max(total_steps, 1), 3), dtype=np.float64)
    pre_R = np.empty((max(total_steps, 1), 3, 3), dtype=np.float64)
    q_idx = np.empty(max(total_steps, 1), dtype=np.int64)
    jkind = np.empty(max(total_steps, 1), dtype=np.int64)
    jaxis = np.empty(max(total_steps, 1), dtype=np.int64)

    offset = 0
    for fi, ch in enumerate(chains):
        k_len = len(ch.q_idx)
        ch_start[fi] = offset
        ch_end[fi] = offset + k_len
        if k_len:
            pre_t[offset : offset + k_len] = ch.pre_t
            pre_R[offset : offset + k_len] = ch.pre_R
            q_idx[offset : offset + k_len] = ch.q_idx
            jkind[offset : offset + k_len] = ch.jkind
            jaxis[offset : offset + k_len] = ch.jaxis
        post_t[fi] = ch.post_t
        post_R[fi] = ch.post_R
        offset += k_len

    return PackedConstraintProgram(
        ch_start, ch_end, pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R,
        c_kind, c_f0, c_f1, c_axis, c_rows, c_mat, c_vec, c_tol, c_scalar, c_max_angle,
        total_rows,
    )


def compile_nonlinear_constraints(env, mode, nonlinear_constraints, backend=None):
    """Compile nonlinear constraints through the environment's selected backend."""
    selected = getattr(env, "_constraint_backend", "numba") if backend is None else backend
    if selected in (None, "none", "reference", "rai", "python"):
        return None
    compiler = selected if callable(selected) else _CONSTRAINT_BACKENDS.get(selected)
    if compiler is None:
        raise ValueError(f"Unknown constraint backend: {selected!r}")
    program = pack_constraint_program(env, mode, nonlinear_constraints)
    if program is None:
        return None
    return compiler(program)


_KERNELS_WARM = False


def warm_up_kernels():
    """Compile (or load from numba's cache) every compiled constraint and affine kernel once, on a small synthetic
    program through the same evaluator methods and array types as real use, so that the first planning call does not
    pay for it (a cold cache costs ~10 s). Idempotent; cheap when already warm."""
    global _KERNELS_WARM
    if _KERNELS_WARM:
        return
    from .affine_system import AffineSystem
    from .core.kinematics import ConstraintSpec

    class _Chains:
        # two frames on a 3-joint chain (hinge Z, hinge X, prismatic X)
        def get_kinematic_chain(self, mode, frame):
            k = 3 if frame == "f1" else 2
            return KinematicChain(
                pre_t=np.full((k, 3), 0.1), pre_R=np.tile(np.eye(3), (k, 1, 1)),
                q_idx=np.arange(k, dtype=np.int64), jkind=np.array([0, 0, 1][:k], dtype=np.int64),
                jaxis=np.array([2, 0, 0][:k], dtype=np.int64), post_t=np.zeros(3), post_R=np.eye(3))

    class _C:
        def __init__(self, spec):
            self._spec = spec

        def compile_spec(self):
            return self._spec

    e3, z3 = np.eye(3), np.zeros(3)
    specs = [
        ConstraintSpec(CK_FRAME_ORI, ("f0",), 3, axis=2, vec=np.array([0.0, 0.0, 1.0]), tol=np.full(3, 0.5)),
        ConstraintSpec(CK_REL_ORI, ("f0", "f1"), 3, axis=2, vec=np.array([0.0, 0.0, 1.0]), tol=np.full(3, 0.5)),
        ConstraintSpec(CK_CONE, ("f0",), 1, axis=2, vec=np.array([0.0, 0.0, 1.0]), tol=np.zeros(1), scalar=0.0,
                       max_angle=1.5),
        ConstraintSpec(CK_TASK_POS_EQ, ("f0",), 1, mat=e3[2:], vec=np.array([0.2]), tol=np.array([1.0])),
        ConstraintSpec(CK_TASK_POS_INEQ, ("f0",), 1, mat=e3[:1], vec=np.array([5.0])),
        ConstraintSpec(CK_REL_POS_EQ, ("f0", "f1"), 3, mat=e3, vec=z3, tol=np.array([2.0])),
        ConstraintSpec(CK_REL_POS_INEQ, ("f0", "f1"), 1, mat=e3[:1], vec=np.array([5.0])),
    ]
    program = pack_constraint_program(_Chains(), None, [_C(s) for s in specs])
    ev = NumbaConstraintEvaluator(program)
    limits = np.array([[-3.0] * 3, [3.0] * 3])
    q1, q2 = np.array([0.1, 0.2, 0.0]), np.array([0.3, -0.1, 0.05])
    qs_batch = np.vstack((q1, q2))
    q1s_batch = np.vstack((q1, q2))
    q2s_batch = np.vstack((q2, q1))
    for system in (AffineSystem(3, (), (), limits),
                   AffineSystem(3, [(np.array([[0.0, 0.0, 1.0]]), np.array([0.0]))],
                                [(np.array([[1.0, 0.0, 0.0]]), np.array([2.0]))], limits)):
        ev.satisfied_vec(q1)
        ev.satisfied_with_affine_vec(q1, system)
        ev.project_backtracking_vec(q2, system, max_iters=3)
        ev.batch_satisfied_vec(qs_batch)
        ev.batch_satisfied_with_affine_vec(qs_batch, system)
        ev.batch_project_backtracking_vec(qs_batch, system, max_iters=3)
        system.satisfied(q1)
        system.batch_satisfied(qs_batch)
        system.project(q2)
        system.batch_project(qs_batch)
        if len(system.b):
            system.with_equality_rhs(system.b.copy())
    ev.edge_satisfied_res_vec(q1, q2, 0.05)
    ev.edge_satisfied_vec(q1, q2, 4)
    ev.batch_edge_satisfied_res_vec(q1s_batch, q2s_batch, 0.05)
    if hasattr(ev, "edge_levels_vec"):  # (staged edge checks)
        ev.edge_levels_vec(q1, q2, 0.05, 3)
    _KERNELS_WARM = True
