"""Unit tests for GoalSetBounds: DP, critical-path bound, strictly-positive prior, and admissible pruning."""

from pathlib import Path
import sys
import numpy as np
import pytest

from multi_robot_multi_goal_planning.planners.goal_set_bounds import GoalSetBounds
from multi_robot_multi_goal_planning.planners.planner_birrtstar import BidirectionalRRTstar
from multi_robot_multi_goal_planning.planners.rrtstar_base import BaseRRTConfig
from multi_robot_multi_goal_planning.planners.termination_conditions import (
    RuntimeTerminationCondition,
)
from multi_robot_multi_goal_planning.problems.util import path_cost

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLES_DIR = REPO_ROOT / "benchmarks/paper/ik_goalsets/bundles"


def _load_bundle(scene: str):
    paper_dir = str(REPO_ROOT / "scripts/paper")
    if paper_dir not in sys.path:
        sys.path.insert(0, paper_dir)
    from frozen_inputs import build_env

    return build_env(BUNDLES_DIR, scene)


@pytest.mark.skipif(not BUNDLES_DIR.exists(), reason="ik_goalsets bundles not present")
def test_cpb_matches_manifest_and_strictly_positive():
    env, _ = _load_bundle("rai.spiral_tower_multi_ik")
    gsb = GoalSetBounds.from_env(env, prior_mode="cpb_soft", temp=1e-4, min_uniform=0.05)
    assert gsb is not None
    assert abs(gsb.orig_bound - 75.51) < 0.05
    assert abs(gsb.best_bound - 69.95) < 0.05
    assert gsb.compute_time_s < 1.0

    # Even at extreme temperature (1e-4), every goal keeps strictly positive probability >= eps / |G_k|.
    for k, w in gsb.task_weights.items():
        assert np.isclose(np.sum(w), 1.0, atol=1e-12)
        assert np.all(w >= 0.05 / len(w) - 1e-12)
        assert int(np.argmax(w)) == gsb.best_assignment.get(k, 0)


@pytest.mark.skipif(not BUNDLES_DIR.exists(), reason="ik_goalsets bundles not present")
def test_goalset_remaining_lb_is_admissible_on_real_path():
    env, _ = _load_bundle("rai.spiral_tower_two_multi_ik")
    np.random.seed(2)
    cfg = BaseRRTConfig(
        goal_set_prior="cpb_soft",
        goal_set_lb_pruning=True,
        shortcutting=False,
    )
    planner = BidirectionalRRTstar(env, cfg)
    path, info = planner.plan(RuntimeTerminationCondition(5.0), optimize=False)
    assert path and len(path) >= 2

    # Check admissibility h(s_i) <= true remaining cost of suffix path[i:]
    suffix_costs = np.zeros(len(path), dtype=float)
    for i in range(len(path) - 2, -1, -1):
        suffix_costs[i] = suffix_costs[i + 1] + float(
            env.cost.edge_cost(path[i], path[i + 1])
        )

    for i, st in enumerate(path[:-1]):
        h_arr = planner._remaining_cost_lb_batch(st.q.state()[None, :], st.mode)
        assert h_arr is not None
        assert float(h_arr[0]) <= suffix_costs[i] + 1e-7


def test_conditional_goal_interleaving_and_dag_coupled_bounds():
    """Verify robot-scoped ConditionalGoal under multi-robot interleaving and exact DAG coupled DP/CPB."""
    from multi_robot_multi_goal_planning.problems import get_env_by_name
    from multi_robot_multi_goal_planning.problems.core.goals import ConditionalGoal, GoalSet

    env = get_env_by_name(
        "cuarms.hold",
        robots=4,
        seed=0,
        geometry="panda_spheres",
        approach_lift=0.12,
        ik_options=4,
    )
    try:
        n_gs = sum(isinstance(t.goal, GoalSet) for t in env.tasks)
        n_cg = sum(isinstance(t.goal, ConditionalGoal) for t in env.tasks)
        assert n_gs == 4 and n_cg == 8

        gsb = GoalSetBounds.from_env(
            env, prior_mode="cpb_soft", temp=0.005, min_uniform=0.05, arm_weight=0.25
        )
        assert gsb is not None
        assert gsb.is_dag
        assert len(gsb._coupled_followers) == 4
        assert np.isfinite(gsb.best_bound) and gsb.best_bound <= gsb.orig_bound + 1e-9

        # Simulate robot 0 entering ConditionalGoal pick_0 on branch 1, then robot 1
        # transitioning on its own pre_pick_1 (interleaving!) — robot 0's ConditionalGoal
        # must still resolve branch 1 via _entry_q backtracking.
        m0 = env.start_mode
        r0_pre = env.tasks[m0.task_ids[0]]
        assert isinstance(r0_pre.goal, GoalSet) and len(r0_pre.goal.goals) >= 2
        q1 = env.start_pos.state().copy()
        q1[env.robot_idx[env.robots[0]]] = r0_pre.goal.goals[1]
        m1 = env.get_next_modes(env.start_pos.from_flat(q1), m0)[0]
        r0_pick = env.tasks[m1.task_ids[0]]
        assert isinstance(r0_pick.goal, ConditionalGoal)
        assert r0_pick.goal.matched_index(m1) == 1

        # Interleave: robot 1 finishes its pre_pick while robot 0 is halfway through pick_0
        r1_pre = env.tasks[m1.task_ids[1]]
        q2 = q1.copy()
        q2[env.robot_idx[env.robots[0]]] = 0.5 * (
            r0_pre.goal.goals[1] + r0_pick.goal.goals[1]
        )
        q2[env.robot_idx[env.robots[1]]] = r1_pre.goal.goals[0]
        m2 = env.get_next_modes(env.start_pos.from_flat(q2), m1)[0]
        assert r0_pick.goal.matched_index(m2) == 1
        assert np.allclose(r0_pick.goal.sample(m2), r0_pick.goal.goals[1])

        # Verify distinct branch 0 creates a distinct mode hash (no branch merging)
        q1_b0 = env.start_pos.state().copy()
        q1_b0[env.robot_idx[env.robots[0]]] = r0_pre.goal.goals[0]
        m1_b0 = env.get_next_modes(env.start_pos.from_flat(q1_b0), m0)[0]
        assert m1_b0 != m1
        assert r0_pick.goal.matched_index(m1_b0) == 0
    finally:
        env.close()


def test_obstacle_misled_ik_switches_to_true_optimum():
    """Verify BiRRT* escapes a misleading straight-line lower bound blocked by an obstacle wall."""
    import random
    from multi_robot_multi_goal_planning.problems.core.configuration import NpConfiguration
    from multi_robot_multi_goal_planning.problems.core.goals import GoalSet, SingleGoal
    from multi_robot_multi_goal_planning.problems.planning_env import (
        AgentType,
        BaseModeLogic,
        BaseProblem,
        ConstraintType,
        DependencyType,
        DynamicsType,
        GoalType,
        ManipulationType,
        ProblemSpec,
        SafePoseType,
        SequenceMixin,
        Task,
    )

    class _WallMisledEnv(SequenceMixin, BaseProblem):
        def __init__(self):
            self.robots = ["r0"]
            self.robot_idx = {"r0": [0, 1]}
            self.robot_dims = {"r0": 2}
            self.limits = np.array([[-3.0, -3.0], [3.0, 3.0]], dtype=float)
            self.start_pos = NpConfiguration.from_list([np.array([0.0, 0.0])])
            self.collision_resolution = 0.05
            self.collision_tolerance = 0.0
            self.manipulating_env = False
            self.constraints = []
            # g0=(0, 1.5) has smaller straight-line bound (3.0) than g1=(0, -2.0) (4.0),
            # but a wide wall at y in [0.6, 0.9], x in [-2.5, 2.5] forces a >9.5 detour to g0!
            self.tasks = [
                Task("visit", ["r0"], GoalSet([np.array([0.0, 1.5]), np.array([0.0, -2.0])])),
                Task("home", ["r0"], SingleGoal(np.array([0.0, 0.0]))),
            ]
            self.sequence = [0, 1]
            self.spec = ProblemSpec(
                agent_type=AgentType.SINGLE_AGENT,
                constraints=ConstraintType.UNCONSTRAINED,
                manipulation=ManipulationType.STATIC,
                dependency=DependencyType.FULLY_ORDERED,
                dynamics=DynamicsType.GEOMETRIC,
                goals=GoalType.MULTI_GOAL,
                home_pose=SafePoseType.HAS_SAFE_HOME_POSE,
            )
            BaseProblem.__init__(self)
            BaseModeLogic.__init__(self)

        def is_collision_free_np(self, q, m, collision_tolerance=None, set_mode=True):
            x, y = float(q[0]), float(q[1])
            if -2.5 <= x <= 2.5 and 0.6 <= y <= 0.9:
                return False
            return True

        def is_collision_free(self, q, m):
            arr = q.state() if hasattr(q, "state") else np.asarray(q)
            return self.is_collision_free_np(arr, m)

        def is_edge_collision_free(self, q1, q2, m, resolution=None, tolerance=None, include_endpoints=False):
            a = q1.state() if hasattr(q1, "state") else np.asarray(q1)
            b = q2.state() if hasattr(q2, "state") else np.asarray(q2)
            res = float(resolution or self.collision_resolution)
            n = max(2, int(np.ceil(np.linalg.norm(b - a) / res)) + 1)
            for s in np.linspace(0.0, 1.0, n):
                if not self.is_collision_free_np(a + s * (b - a), m):
                    return False
            return True

        def is_collision_free_for_robot(self, r, q, m=None, collision_tolerance=None, set_mode=True):
            arr = q.state() if hasattr(q, "state") else np.asarray(q)
            return self.is_collision_free_np(arr, m)

        def get_scenegraph_info_for_mode(self, mode, is_start_mode=False):
            return {}

        def set_to_mode(self, mode):
            pass

        def show(self, blocking=True):
            pass

        def show_config(self, q, blocking=True):
            pass

    env = _WallMisledEnv()
    gsb = GoalSetBounds.from_env(env, prior_mode="cpb_soft", temp=0.01, min_uniform=0.05)
    assert gsb is not None
    # Confirm the static straight-line lower bound IS misled into preferring g0!
    assert gsb.best_assignment[0] == 0
    assert gsb.best_bound < 3.2

    random.seed(7)
    np.random.seed(7)
    cfg = BaseRRTConfig(
        goal_set_prior="cpb_soft",
        goal_set_prior_temp=0.01,
        goal_set_prior_min_uniform=0.05,
        goal_set_lb_pruning=True,
        goal_set_focus_prob=0.25,
        goal_set_orphan_bridge=True,
        goal_set_bridge_polish=30,
    )
    planner = BidirectionalRRTstar(env, cfg)
    path, info = planner.plan(RuntimeTerminationCondition(3.0), optimize=True)
    assert path and env.done(path[-1].q, path[-1].mode)
    # Planner must escape the misled g0 (~10+) and converge to the true optimum g1 (~4.04)
    final_cost = float(info["costs"][-1])
    assert final_cost < 4.5, f"Expected switch to g1 (~4.04), got {final_cost:.2f}"


def test_velocity_scaled_time_cost_and_4yaw_cuarms():
    """Verify JointSpaceLength(joint_scales=1/v_max) and 4-yaw cuArms GoalSet + ConditionalGoal."""
    from multi_robot_multi_goal_planning.problems import get_env_by_name
    from multi_robot_multi_goal_planning.problems.costs.joint_space import JointSpaceLength
    from multi_robot_multi_goal_planning.problems.core.goals import ConditionalGoal, GoalSet

    v_max = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61], dtype=float)
    cost = JointSpaceLength(
        metric="max", reduction="max", sum_weight=0.01, joint_scales=tuple(1.0 / v_max)
    )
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
        env.cost = cost
        gs_sizes = [len(t.goal.goals) for t in env.tasks if isinstance(t.goal, GoalSet)]
        cg_count = sum(isinstance(t.goal, ConditionalGoal) for t in env.tasks)
        assert len(gs_sizes) == 2 and all(s >= 4 for s in gs_sizes)
        assert cg_count == 4
        gsb = GoalSetBounds.from_env(env, prior_mode="cpb_soft", temp=0.005, min_uniform=0.05)
        assert gsb is not None and gsb.is_dag and np.isfinite(gsb.best_bound)
        # Verify edge_cost scales exact max_j |dq_j| / v_max[j]
        q0 = env.start_pos
        q1_arr = q0.state().copy()
        q1_arr[0] += 2.175  # 1.0 s on joint 0
        q1 = q0.from_flat(q1_arr)
        assert np.isclose(cost.edge_cost(q0, q1), 1.01, atol=1e-9)
        assert gsb.best_bound < 10.0
    finally:
        env.close()


def test_mode_validation_goalset_checks_all_goals():
    """ModeValidation must only blacklist a GoalSet mode when ALL goals collide."""
    from multi_robot_multi_goal_planning.planners.mode_validation import ModeValidation
    from multi_robot_multi_goal_planning.problems.core.configuration import NpConfiguration
    from multi_robot_multi_goal_planning.problems.core.goals import GoalSet
    from multi_robot_multi_goal_planning.problems.planning_env import Mode, Task

    class _StubEnv:
        robots = ["r0"]
        robot_dims = {"r0": 2}
        robot_idx = {"r0": [0, 1]}
        start_pos = NpConfiguration.from_list([np.array([0.0, 0.0])])
        start_mode = Mode([0], start_pos)
        tasks = [
            Task("t0", ["r0"], GoalSet([np.array([9.0, 9.0]), np.array([1.0, 0.0])])),
            Task("t1", ["r0"], GoalSet([np.array([9.0, 9.0]), np.array([8.0, 8.0])])),
        ]

        def is_terminal_mode(self, mode):
            return False

        def get_valid_next_task_combinations(self, mode):
            return [[mode.task_ids[0]]]

        def get_active_task(self, mode, next_ids):
            return self.tasks[next_ids[0]]

        def is_collision_free_for_robot(self, robot, q, mode, collision_tolerance=None, set_mode=True):
            # Only goals with x < 5.0 are collision-free
            return bool(q[0] < 5.0)

    env = _StubEnv()
    mv = ModeValidation(env, apply=True)
    m_mixed = Mode([0], env.start_pos)
    m_all_bad = Mode([1], env.start_pos)
    # m_mixed has colliding goal [9, 9] first and valid goal [1, 0] second -> must be valid!
    assert mv.get_valid_modes(env.start_mode, [m_mixed]) == [m_mixed]
    assert m_mixed not in mv.blacklist_modes
    # m_all_bad has ALL goals colliding -> must be blacklisted!
    assert mv.get_valid_modes(env.start_mode, [m_all_bad]) == []
    assert m_all_bad in mv.blacklist_modes



