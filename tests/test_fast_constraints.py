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


def test_batch_constraint_interface_and_fallback():
    """Verify ConstraintSet.batch_* and CompiledConstraintEvaluator base loop fallback match scalar exactly."""
    from multi_robot_multi_goal_planning.problems.core.kinematics import CompiledConstraintEvaluator

    env = get_env_by_name("rai.dual_stick_upright")
    cp = ConstraintProvider(env)
    mode = env.start_mode
    cs = cp.for_mode(mode)
    if not cs.has_nonlinear:
        for m2 in env.get_next_modes(env.start_pos, mode):
            if cp.for_mode(m2).has_nonlinear:
                mode = m2
                cs = cp.for_mode(m2)
                break
    assert cs.has_nonlinear and cs.has_fast_batch_eval

    rng = np.random.default_rng(7)
    q0 = env.start_pos.state()
    xs = np.clip(q0 + rng.normal(0.0, 0.3, size=(16, len(q0))), env.limits[0], env.limits[1])
    cfgs = [env.start_pos.from_flat(x) for x in xs]

    # 1. batch_satisfied matches scalar
    s_sat = np.array([cs.satisfied(q) for q in cfgs], dtype=bool)
    b_sat = cs.batch_satisfied(xs)
    assert np.array_equal(s_sat, b_sat)

    # 2. batch_project_vec matches scalar
    s_proj = [cs.project(q) for q in cfgs]
    ok_b, out_b = cs.batch_project_vec(xs)
    assert np.array_equal([p is not None for p in s_proj], ok_b)
    for i in np.flatnonzero(ok_b):
        assert np.allclose(s_proj[i].state(), out_b[i], atol=1e-12)

    # 3. batch_edge_satisfied matches scalar
    feas = out_b[ok_b]
    a1, a2 = feas[:-1], feas[1:]
    c1 = [env.start_pos.from_flat(x) for x in a1]
    c2 = [env.start_pos.from_flat(x) for x in a2]
    s_ed = np.array([cs.edge_satisfied(u, v, endpoints_checked=True) for u, v in zip(c1, c2)], dtype=bool)
    b_ed = cs.batch_edge_satisfied(a1, a2, endpoints_checked=True)
    assert np.array_equal(s_ed, b_ed)

    # 4. Base CompiledConstraintEvaluator for-loop fallback matches Numba native batch
    comp = cs._get_compiled_nl()
    assert comp is not None and comp.has_native_batch
    assert np.array_equal(
        CompiledConstraintEvaluator.batch_satisfied_vec(comp, xs),
        comp.batch_satisfied_vec(xs),
    )
    assert np.array_equal(
        CompiledConstraintEvaluator.batch_satisfied_with_affine_vec(comp, xs, cs.affine),
        comp.batch_satisfied_with_affine_vec(xs, cs.affine),
    )
    assert np.array_equal(
        CompiledConstraintEvaluator.batch_edge_satisfied_res_vec(comp, a1, a2, env.collision_resolution),
        comp.batch_edge_satisfied_res_vec(a1, a2, env.collision_resolution),
    )
    st_fb, x_fb = CompiledConstraintEvaluator.batch_project_backtracking_vec(comp, xs[:4], cs.affine)
    st_nb, x_nb = comp.batch_project_backtracking_vec(xs[:4], cs.affine)
    assert np.array_equal(st_fb, st_nb)
    for i in np.flatnonzero(st_nb == 1):
        assert np.allclose(x_fb[i], x_nb[i], atol=1e-12)

    # 5. Scalar fallback on uncompiled/reference backend still works cleanly
    env.set_constraint_backend("reference")
    assert not cs.has_fast_batch_eval
    assert np.array_equal(cs.batch_satisfied(xs[:4]), s_sat[:4])
    assert np.array_equal(cs.batch_edge_satisfied(a1[:3], a2[:3], endpoints_checked=True), s_ed[:3])
    env.set_constraint_backend("numba")
