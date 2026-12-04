"""Unit tests for native parallel dwell-time planning (ParallelDwellEnvironment)."""

from __future__ import annotations

import random

import numpy as np

from multi_robot_multi_goal_planning.planners import BaseRRTConfig, BidirectionalRRTstar
from multi_robot_multi_goal_planning.planners.goal_set_bounds import GoalSetBounds
from multi_robot_multi_goal_planning.planners.termination_conditions import (
    RuntimeTerminationCondition,
)
from multi_robot_multi_goal_planning.problems.core.configuration import NpConfiguration
from multi_robot_multi_goal_planning.problems.core.dependency_graph import DependencyGraph
from multi_robot_multi_goal_planning.problems.core.goals import SingleGoal
from multi_robot_multi_goal_planning.problems.costs.joint_space import JointSpaceLength
from multi_robot_multi_goal_planning.problems.dwell import (
    cuarms_dwell_map,
    verify_parallel_dwell_path,
    with_parallel_dwell,
)
from multi_robot_multi_goal_planning.problems.planning_env import (
    AgentType,
    BaseModeLogic,
    BaseProblem,
    ConstraintType,
    DependencyGraphMixin,
    DependencyType,
    DynamicsType,
    GoalType,
    ManipulationType,
    ProblemSpec,
    SafePoseType,
    Task,
)


class _TwoRobotToyEnv(DependencyGraphMixin, BaseProblem):
    """Two 1-DoF robots with unit speed: r0 moves 0->1 then dwells 2.0 s; r1 moves 0->3.

    Under exact parallel dwell, r0's 2.0 s dwell overlaps with r1's 3.0 s motion,
    so the optimal task makespan is max(1.0 + 2.0, 3.0) = 3.0 s (NOT 5.0 s).
    """

    def __init__(self) -> None:
        self.robots = ["r0", "r1"]
        self.robot_dims = {"r0": 1, "r1": 1}
        self.robot_idx = {"r0": np.array([0]), "r1": np.array([1])}
        self.limits = np.array([[-1.0, -1.0], [5.0, 5.0]], dtype=float)
        self.start_pos = NpConfiguration.from_list([np.array([0.0]), np.array([0.0])])
        self.collision_resolution = 0.05
        self.collision_tolerance = 0.0
        self.manipulating_env = False
        self.cost = JointSpaceLength(metric="max", reduction="max", sum_weight=0.01)
        self.tasks = [
            Task("t0", ["r0"], SingleGoal(np.array([1.0]))),
            Task("t1", ["r1"], SingleGoal(np.array([3.0]))),
            Task("terminal", ["r0", "r1"], SingleGoal(np.array([1.0, 3.0]))),
        ]
        g = DependencyGraph()
        g.add_node("t0")
        g.add_node("t1")
        g.add_dependency("terminal", "t0")
        g.add_dependency("terminal", "t1")
        self.graph = g
        self.spec = ProblemSpec(
            agent_type=AgentType.MULTI_AGENT,
            constraints=ConstraintType.UNCONSTRAINED,
            manipulation=ManipulationType.STATIC,
            dependency=DependencyType.UNORDERED,
            dynamics=DynamicsType.GEOMETRIC,
            goals=GoalType.SINGLE_GOAL,
            home_pose=SafePoseType.HAS_SAFE_HOME_POSE,
        )
        BaseProblem.__init__(self)
        BaseModeLogic.__init__(self)

    def get_scenegraph_info_for_mode(self, mode, is_start_mode=False):
        return {}

    def set_to_mode(self, mode):
        pass

    def is_collision_free(self, q, mode):
        return True

    def is_collision_free_np(self, q, mode, collision_tolerance=None, set_mode=True):
        return True

    def is_collision_free_for_robot(self, r, q, mode, collision_tolerance=None, set_mode=True):
        return True

    def is_edge_collision_free(self, q1, q2, mode, resolution=None, include_endpoints=False, tolerance=None, **kwargs):
        return True

    def show(self, blocking=True):
        pass

    def show_config(self, q, blocking=True):
        pass


def test_parallel_dwell_overlaps_concurrent_motion():
    """r0's 2.0 s dwell must overlap r1's 3.0 s motion -> makespan ~ 3.0 s, not 5.0 s."""
    base = _TwoRobotToyEnv()
    dw = with_parallel_dwell(base, {"t0": 2.0})
    assert len(dw.tasks) == 4  # t0, t1, terminal, dwell_t0

    random.seed(0)
    np.random.seed(0)
    cfg = BaseRRTConfig(shortcutting=True, transition_nodes=5)
    planner = BidirectionalRRTstar(dw, cfg)
    path, info = planner.plan(RuntimeTerminationCondition(2.5), optimize=True)
    assert path and dw.done(path[-1].q, path[-1].mode)

    ver = verify_parallel_dwell_path(path, dw)
    assert ver["valid"], f"Dwell verification failed: {ver}"
    assert ver["dwell_spans_checked"] == 1
    # Exact optimal makespan is 3.0 s; sequential (no overlap) would be >= 5.0 s!
    assert 3.0 - 1e-4 <= ver["makespan_task_s"] <= 3.35, f"Expected parallel overlap ~3.0s, got {ver}"


def test_parallel_dwell_on_cuarms_hold_with_4yaw_goalsets():
    """Verify native parallel dwell (0.2 s) + 4-yaw GoalSet + ConditionalGoal on cuarms.hold."""
    from multi_robot_multi_goal_planning.problems import get_env_by_name

    v_max = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61], dtype=float)
    env = get_env_by_name(
        "cuarms.hold",
        robots=2,
        seed=0,
        geometry="panda_spheres",
        approach_lift=0.12,
        ik_options=4,
        grasp_yaws=4,
    )
    try:
        env.cost = JointSpaceLength(
            metric="max", reduction="max", sum_weight=0.01, joint_scales=tuple(1.0 / v_max)
        )
        dmap = cuarms_dwell_map(env, gripper_s=0.2, weld_s=0.5)
        assert len(dmap) == 2  # pick_0, pick_1
        dw = with_parallel_dwell(env, dmap)

        gsb = GoalSetBounds.from_env(dw, prior_mode="cpb_soft", temp=0.005, min_uniform=0.05)
        assert gsb is not None and gsb.is_dag and np.isfinite(gsb.best_bound)

        random.seed(0)
        np.random.seed(0)
        cfg = BaseRRTConfig(
            goal_set_prior="cpb_soft",
            goal_set_entry_conditioned=True,
            goal_set_lb_pruning=True,
            goal_set_focus_prob=0.15,
            goal_set_orphan_bridge=True,
        )
        planner = BidirectionalRRTstar(dw, cfg)
        path, info = planner.plan(RuntimeTerminationCondition(3.0), optimize=True)
        assert path and dw.done(path[-1].q, path[-1].mode)

        ver = verify_parallel_dwell_path(path, dw, vel_limits_per_robot=v_max)
        assert ver["valid"], f"cuarms.hold dwell verification failed: {ver}"
        assert ver["dwell_spans_checked"] == 2
        assert ver["makespan_task_s"] >= gsb.best_bound - 0.1  # admissible lower bound sanity
    finally:
        env.close()
