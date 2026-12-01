"""Tests for backend-agnostic KinematicChain, ConstraintSpec, and compiled constraint backends."""
import numpy as np
import pytest

from multi_robot_multi_goal_planning.problems import get_env_by_name
from multi_robot_multi_goal_planning.problems.constraint_set import ConstraintProvider
from multi_robot_multi_goal_planning.problems.core.constraints import (
    AffineFrameOrientationConstraint,
    AffineRelativeFrameOrientationConstraint,
    AffineTaskSpaceEqualityConstraint,
    Constraint,
    FrameAxisConeConstraint,
    RelativeAffineTaskSpaceEqualityConstraint,
)
from multi_robot_multi_goal_planning.problems.core.kinematics import (
    CompiledConstraintEvaluator,
    KinematicChain,
)
from multi_robot_multi_goal_planning.problems.fast_constraints import (
    _eval_chain_pose,
    _eval_residuals_and_jac_nb,
    compile_nonlinear_constraints,
    register_constraint_backend,
)


def test_rai_kinematic_chain_and_jacobians_transxyphi():
    env = get_env_by_name("rai.piano")
    c1 = AffineTaskSpaceEqualityConstraint("a1", np.array([[1.0, 0, 0, 0, 0, 0, 0]]), np.array([[0.1]]), 1e-3)
    c2 = RelativeAffineTaskSpaceEqualityConstraint(
        ["a1", "a2"], np.eye(3, 7), np.array([0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), 1e-3
    )
    c3 = AffineRelativeFrameOrientationConstraint(["a1", "a2"], "x", np.array([1.0, 0.0, 0.0]), 1e-3)
    nl = (c1, c2, c3)

    comp = compile_nonlinear_constraints(env, env.start_mode, nl)
    assert isinstance(comp, CompiledConstraintEvaluator)

    rng = np.random.default_rng(42)
    q0 = env.start_pos.state()
    n = len(q0)
    r_out = np.empty(comp.total_rows)
    J_out = np.empty((comp.total_rows, n))
    orig = np.empty((max(comp.pre_t.shape[0], 1), 3))
    ax = np.empty((max(comp.pre_t.shape[0], 1), 3))

    for _ in range(8):
        qr = q0 + rng.uniform(-0.8, 0.8, size=n)
        rs, Js = [], []
        for c in nl:
            f, j = c.FJ(qr, env.start_mode, env)
            rs.append(np.asarray(f).reshape(-1))
            Js.append(np.asarray(j).reshape(-1, n))
        _eval_residuals_and_jac_nb(
            qr, True,
            comp.ch_start, comp.ch_end, comp.pre_t, comp.pre_R,
            comp.q_idx, comp.jkind, comp.jaxis, comp.post_t, comp.post_R,
            comp.c_kind, comp.c_f0, comp.c_f1, comp.c_axis, comp.c_rows,
            comp.c_mat, comp.c_vec, comp.c_tol, comp.c_scalar,
            comp._p_buf, comp._R_buf, orig, ax, comp._frame_done,
            r_out, J_out,
        )
        assert np.max(np.abs(np.concatenate(rs) - r_out)) < 1e-12
        assert np.max(np.abs(np.vstack(Js) - J_out)) < 1e-12


def test_constraint_backend_switching_and_custom_fallback():
    env = get_env_by_name("rai.ur5_cabinet_stocking")
    prov = ConstraintProvider(env)
    # Find first mode/task with nonlinear constraints
    nl = [c for t in env.tasks for c in t.constraints if c.type.startswith("nonlinear")]
    assert nl

    # Reference backend disables compilation
    env.set_constraint_backend("reference")
    assert compile_nonlinear_constraints(env, env.start_mode, tuple(nl)) is None

    # Default numba backend compiles cleanly
    env.set_constraint_backend("numba")
    comp = compile_nonlinear_constraints(env, env.start_mode, tuple(nl))
    assert isinstance(comp, CompiledConstraintEvaluator)

    # Custom constraint without compile_spec falls back cleanly to None
    class _CustomNL(Constraint):
        type = "nonlinear_equality"
        def is_fulfilled(self, q, mode, env):
            return True

    assert compile_nonlinear_constraints(env, env.start_mode, (_CustomNL(),)) is None

    # Pluggable backend registry hook receives PackedConstraintProgram
    seen = []
    def _dummy_backend(program):
        seen.append(program.total_rows)
        return None

    register_constraint_backend("_test_dummy", _dummy_backend)
    env.set_constraint_backend("_test_dummy")
    assert compile_nonlinear_constraints(env, env.start_mode, tuple(nl)) is None
    assert len(seen) == 1 and seen[0] > 0


def test_comotion_kinematic_chain_matches_rai():
    pytest.importorskip("comotion")
    env = get_env_by_name("rai.ur5_cabinet_stocking")
    ch_rai = env.get_kinematic_chain(env.start_mode, "a1_ur_gripper_center")
    assert isinstance(ch_rai, KinematicChain)

    cm = env.set_collision_backend("comotion")
    ch_cm = cm.get_kinematic_chain(env.start_mode, "a1_ur_gripper_center")
    assert isinstance(ch_cm, KinematicChain)

    rng = np.random.default_rng(11)
    q0 = env.start_pos.state()
    for _ in range(5):
        qr = np.clip(q0 + rng.uniform(-0.5, 0.5, size=len(q0)), env.limits[0], env.limits[1])
        p1, R1 = np.empty(3), np.empty((3, 3))
        p2, R2 = np.empty(3), np.empty((3, 3))
        _eval_chain_pose(
            qr, ch_rai.pre_t, ch_rai.pre_R, ch_rai.q_idx, ch_rai.jkind, ch_rai.jaxis,
            0, len(ch_rai.q_idx), ch_rai.post_t, ch_rai.post_R, p1, R1,
        )
        _eval_chain_pose(
            qr, ch_cm.pre_t, ch_cm.pre_R, ch_cm.q_idx, ch_cm.jkind, ch_cm.jaxis,
            0, len(ch_cm.q_idx), ch_cm.post_t, ch_cm.post_R, p2, R2,
        )
        assert np.max(np.abs(p1 - p2)) < 1e-12
        assert np.max(np.abs(R1 - R2)) < 1e-12
