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

