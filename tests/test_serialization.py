"""Round-trip tests for general problem snapshot serialization, goals, constraints, and instance_seed."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from multi_robot_multi_goal_planning.problems import (
    SceneDriftError,
    collect_provenance,
    compute_scene_fingerprint,
    get_env_by_name,
    load_snapshot,
    save_snapshot,
    validate_path,
    validate_snapshot_feasibility,
)
from multi_robot_multi_goal_planning.problems.core.configuration import NpConfiguration
from multi_robot_multi_goal_planning.problems.core.constraints import (
    CONSTRAINT_REGISTRY,
    AffineConfigurationSpaceEqualityConstraint,
    AffineConfigurationSpaceInequalityConstraint,
    AffineFrameOrientationConstraint,
    AffineRelativeFrameOrientationConstraint,
    AffineTaskSpaceEqualityConstraint,
    AffineTaskSpaceInequalityConstraint,
    ConfigurationSpacePathConstraint,
    FrameAxisConeConstraint,
    RelativeAffineTaskSpaceEqualityConstraint,
    RelativeAffineTaskSpaceInequalityConstraint,
    TaskSpacePathConstraint,
    deserialize_constraint,
    serialize_constraint,
)
from multi_robot_multi_goal_planning.problems.core.goals import (
    ConditionalGoal,
    GoalRegion,
    GoalSet,
    NonlinearGoal,
    SingleGoal,
    deserialize_goal,
    serialize_goal,
)
from multi_robot_multi_goal_planning.problems.core.registry import REGISTRY, register
from multi_robot_multi_goal_planning.problems.costs import JointSpaceLength, make_cost, serialize_cost
from multi_robot_multi_goal_planning.problems.planning_env import (
    BaseModeLogic,
    BaseProblem,
    SequenceMixin,
    State,
    Task,
)


def _has_module(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


# --- 1. Goal serialization (all 4 data-backed goal types + NonlinearGoal guard) ---


def test_goal_roundtrip_all_types():
    goals = [
        SingleGoal(np.array([0.1, -0.2, 0.3])),
        GoalSet([np.array([0.1, 0.2]), np.array([-0.5, 0.4])]),
        GoalRegion(np.array([[-1.0, -2.0], [1.0, 2.0]])),
        ConditionalGoal(
            [np.array([0.0, 0.0]), np.array([1.0, 1.0])],
            [np.array([0.5, -0.5]), np.array([-0.5, 0.5])],
        ),
    ]
    for g in goals:
        payload = json.loads(json.dumps(serialize_goal(g)))
        restored = deserialize_goal(payload)
        assert type(restored) is type(g)
        if isinstance(g, SingleGoal):
            np.testing.assert_allclose(restored.goal, g.goal)
        elif isinstance(g, GoalSet):
            assert len(restored.goals) == len(g.goals)
            for a, b in zip(restored.goals, g.goals):
                np.testing.assert_allclose(a, b)
        elif isinstance(g, GoalRegion):
            np.testing.assert_allclose(restored.limits, g.limits)
        elif isinstance(g, ConditionalGoal):
            assert len(restored.conditions) == len(g.conditions)
            for a, b in zip(restored.conditions, g.conditions):
                np.testing.assert_allclose(a, b)
            for a, b in zip(restored.goals, g.goals):
                np.testing.assert_allclose(a, b)

    nl = NonlinearGoal(lambda q, m: True, lambda m: np.zeros(2))
    with pytest.raises(TypeError):
        serialize_goal(nl)
    with pytest.raises(NotImplementedError):
        nl.serialize()


# --- 2. Constraint serialization (all 11 classes in CONSTRAINT_REGISTRY) ---


def test_constraint_roundtrip_all_classes():
    mat7 = np.zeros((2, 7))
    mat7[0, 0] = 1.0
    mat7[1, 2] = 1.0
    mat_q = np.array([[1.0, 0.0, -1.0, 0.0]])

    instances = [
        AffineTaskSpaceEqualityConstraint("ee", mat7, np.array([0.2, 0.5]), eps=1e-2),
        AffineTaskSpaceInequalityConstraint("ee", mat7, np.array([0.5, 1.0])),
        RelativeAffineTaskSpaceEqualityConstraint(["a1", "a2"], mat7, np.array([0.1, 0.0]), eps=2e-2),
        RelativeAffineTaskSpaceInequalityConstraint(["a1", "a2"], mat7, np.array([0.3, 0.4])),
        AffineConfigurationSpaceEqualityConstraint(mat_q, np.array([0.0]), eps=1e-3),
        AffineConfigurationSpaceInequalityConstraint(mat_q, np.array([0.25]), eps=1e-8),
        AffineRelativeFrameOrientationConstraint(["a1", "a2"], "y", np.array([0.0, 1.0, 0.0]), 5e-2),
        AffineFrameOrientationConstraint("obj", "z", np.array([0.0, 0.0, 1.0]), np.array([1e-2])),
        TaskSpacePathConstraint("ee", [np.array([0.0, 0.0]), np.array([1.0, 1.0])], mat7, 1e-2),
        ConfigurationSpacePathConstraint([np.array([0.0]), np.array([1.0])], mat_q, 1e-2),
        FrameAxisConeConstraint("obj", "z", np.array([0.0, 0.0, 1.0]), 0.15, eps=1e-7),
    ]
    assert {type(c).__name__ for c in instances} == set(CONSTRAINT_REGISTRY.keys())

    for c in instances:
        payload = json.loads(json.dumps(serialize_constraint(c)))
        restored = deserialize_constraint(payload)
        assert type(restored) is type(c)
        assert serialize_constraint(restored) == payload


# --- 3. Cost serialization ---


def test_joint_cost_roundtrip():
    cost = JointSpaceLength(metric="max", reduction="sum", sum_weight=0.05)
    data = json.loads(json.dumps(serialize_cost(cost)))
    restored = make_cost(None, data)
    assert restored == cost


# --- 4. Synthetic skip_ik + drift + instance_seed + validate_path (no simulator required) ---


class _DummySeqEnv(SequenceMixin, BaseProblem):
    ik_calls = 0

    def __init__(self, skip_ik: bool = False):
        self.robots = ["r1", "r2"]
        self.robot_dims = {"r1": 2, "r2": 2}
        self.robot_idx = {"r1": [0, 1], "r2": [2, 3]}
        self.limits = np.array([[-1.0, -1.0, -1.0, -1.0], [1.0, 1.0, 1.0, 1.0]])
        self.start_pos = NpConfiguration.from_list([np.array([0.0, 0.0]), np.array([0.0, 0.0])])
        self.collision_resolution = 0.05
        self.collision_tolerance = 0.0
        self.manipulating_env = False
        self.cost = JointSpaceLength()
        self.constraints = [
            AffineConfigurationSpaceEqualityConstraint(
                np.array([[1.0, 0.0, -1.0, 0.0]]), np.array([0.0]), eps=1e-3
            )
        ]
        if skip_ik:
            self.tasks = [Task("placeholder", self.robots, SingleGoal(np.zeros(4)))]
            self.sequence = [0]
        else:
            type(self).ik_calls += 1
            g1 = np.random.uniform(-0.5, 0.5, size=2)
            self.tasks = [
                Task("t0", ["r1"], SingleGoal(g1)),
                Task(
                    "t1",
                    ["r2"],
                    GoalRegion(np.array([[-0.2, -0.2], [0.2, 0.2]])),
                ),
                Task("terminal", self.robots, SingleGoal(np.zeros(4))),
            ]
            self.sequence = [0, 1, 2]
        BaseProblem.__init__(self)
        BaseModeLogic.__init__(self)

    def is_collision_free(self, q, mode, collision_tolerance=None):
        return True

    def is_edge_collision_free(self, q1, q2, mode, resolution=None, tolerance=None, **kw):
        return True

    def set_to_mode(self, mode):
        pass

    def get_scenegraph_info_for_mode(self, mode, is_start_mode: bool = False):
        return {}

    def show_config(self, q):
        pass

    def show(self, blocking=False):
        pass


def test_skip_ik_and_drift_and_instance_seed(tmp_path: Path):
    name = "test._dummy_seq_repro"
    if name not in REGISTRY:
        register(name)(_DummySeqEnv)

    # Caller RNG must not be perturbed by instance_seed
    random.seed(12345)
    np.random.seed(12345)
    expected_next = np.random.random()
    random.seed(12345)
    np.random.seed(12345)

    _DummySeqEnv.ik_calls = 0
    env0 = get_env_by_name(name, instance_seed=0)
    assert np.random.random() == pytest.approx(expected_next)
    env7 = get_env_by_name(name, instance_seed=7)
    assert not np.allclose(env0.tasks[0].goal.goal, env7.tasks[0].goal.goal)
    assert _DummySeqEnv.ik_calls == 2

    snap_file = tmp_path / "dummy.json"
    save_snapshot(env7, snap_file)

    # Reload via get_env_by_name(snap_file) must automatically pass skip_ik=True
    reloaded = get_env_by_name(snap_file)
    assert _DummySeqEnv.ik_calls == 2  # IK was skipped!
    np.testing.assert_allclose(reloaded.tasks[0].goal.goal, env7.tasks[0].goal.goal)
    assert isinstance(reloaded.tasks[1].goal, GoalRegion)
    assert len(reloaded.constraints) == 1
    assert reloaded._instance_seed == 7

    # Drift detection: tamper with scene fingerprint
    raw = json.loads(snap_file.read_text())
    raw["scene_fingerprint"]["sha256"] = "0" * 64
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(raw))
    with pytest.raises(SceneDriftError):
        load_snapshot(tampered)
    with pytest.warns(RuntimeWarning):
        reloaded_drift = load_snapshot(tampered, allow_scene_drift=True)
    np.testing.assert_allclose(reloaded_drift.tasks[0].goal.goal, env7.tasks[0].goal.goal)

    # validate_path detects constraint violations
    q_ok = reloaded.start_pos
    q_bad = reloaded.start_pos.from_flat(np.array([0.5, 0.0, 0.0, 0.0]))  # q[0] != q[2]
    audit_bad = validate_path(reloaded, [State(q_ok, reloaded.start_mode), State(q_bad, reloaded.start_mode)])
    assert 1 in audit_bad["constraints"]
    assert audit_bad["terminal"] is False

    prov = collect_provenance(env=reloaded, snapshot_path=snap_file, include_native=False)
    assert prov["env_name"] == name
    assert prov["instance_seed"] == 7
    assert prov["snapshot_sha256"]


# --- 5. Real RAI & CoMotion end-to-end round-trips (unconstrained, constrained, all 4 mixins) ---


@pytest.mark.skipif(not _has_module("robotic"), reason="robotic (RAI) not installed")
@pytest.mark.parametrize(
    "env_name",
    [
        "rai.simple",                 # SequenceMixin, unconstrained
        "rai.constrained_pose",       # SequenceMixin, affine constraint
        "rai.dual_stick_upright",     # SequenceMixin, nonlinear task-space + orientation constraints
        "rai.panda_welding_4",        # DependencyGraphMixin, GoalSet/SingleGoal + exclusions
        "rai.unordered",              # UnorderedButAssignedMixin
        "rai.unassigned_tsp",         # FreeMixin
    ],
)
def test_rai_snapshot_roundtrip(tmp_path: Path, env_name: str):
    env = get_env_by_name(env_name, instance_seed=0)
    fp_before = compute_scene_fingerprint(env)
    snap_path = tmp_path / f"{env_name}.json"
    save_snapshot(env, snap_path)

    loaded = get_env_by_name(snap_path)
    assert compute_scene_fingerprint(loaded)["sha256"] == fp_before["sha256"]
    np.testing.assert_allclose(loaded.start_pos.state(), env.start_pos.state())
    assert len(loaded.tasks) == len(env.tasks)
    assert len(getattr(loaded, "constraints", [])) == len(getattr(env, "constraints", []))
    for t_a, t_b in zip(env.tasks, loaded.tasks):
        assert t_a.name == t_b.name
        assert t_a.robots == t_b.robots
        assert serialize_goal(t_a.goal) == serialize_goal(t_b.goal)
        assert [serialize_constraint(c) for c in t_a.constraints] == [
            serialize_constraint(c) for c in t_b.constraints
        ]
    assert validate_snapshot_feasibility(loaded)["ok"]


@pytest.mark.skipif(
    not (_has_module("robotic") and _has_module("comotion")),
    reason="robotic and comotion required",
)
def test_constrained_snapshot_cross_backend_comotion(tmp_path: Path):
    env_rai = get_env_by_name("rai.dual_stick_upright", instance_seed=0)
    snap_path = tmp_path / "dual_stick.json"
    save_snapshot(env_rai, snap_path)

    env_cm = get_env_by_name(snap_path, backend="comotion")
    assert getattr(env_cm, "has_fast_batch_collision", False)
    assert validate_snapshot_feasibility(env_cm)["ok"]
    assert len(env_cm.tasks) == len(env_rai.tasks)
    # Check per-task nonlinear constraints survived cross-backend conversion
    nl_count = sum(len(t.constraints) for t in env_cm.tasks)
    assert nl_count > 0


@pytest.mark.skipif(not _has_module("robotic"), reason="robotic (RAI) not installed")
@pytest.mark.parametrize(
    "env_name",
    [
        "rai.random_2d",
        "rai.random_2d_single_goal",
        "rai.bottles",
        "rai.dual_stick_upright",
        "rai.dual_stick_maze",
        "rai.shared_bin_2",
        "rai.ur5_cabinet",
        "rai.ur5_shared_rail_2",
        "rai.unassigned_piano",
    ],
)
def test_rai_skip_ik_matches_full_build(tmp_path: Path, env_name: str):
    env_full = get_env_by_name(env_name, instance_seed=0)
    fp_full = compute_scene_fingerprint(env_full)["sha256"]
    snap_path = tmp_path / f"{env_name}.json"
    save_snapshot(env_full, snap_path)

    # Loading must use skip_ik=True (and layout where applicable) with identical scene hash
    raw = json.loads(snap_path.read_text())
    if env_name in ("rai.random_2d", "rai.random_2d_single_goal", "rai.shared_bin_2"):
        assert raw["layout"] is not None
    loaded = get_env_by_name(snap_path)
    assert compute_scene_fingerprint(loaded)["sha256"] == fp_full
    assert validate_snapshot_feasibility(loaded)["ok"]
    assert len(loaded.tasks) == len(env_full.tasks)

