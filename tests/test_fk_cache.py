"""The RAI forward-kinematics cache (rai_env.set_joint_state_cached) skips a joint-state write when the configuration
equals the last cached one. Every other writer of env.C must therefore invalidate it, or a later check of the cached
configuration runs on whatever the other writer left."""
import numpy as np

from multi_robot_multi_goal_planning.problems import get_env_by_name
from multi_robot_multi_goal_planning.problems.core.constraints import TaskSpacePathConstraint, _set_env_state


def _setup():
    env = get_env_by_name("rai.ur5_three_arm_panel")
    mode = env.start_mode
    q_a = env.start_pos.state().copy()
    q_b = q_a + 0.05
    return env, mode, q_a, q_b


def test_path_constraint_does_not_leave_a_stale_fk_cache():
    env, mode, q_a, q_b = _setup()
    frame = env.C.getFrameNames()[-1]  # any frame works for the constraint's pose query
    c = TaskSpacePathConstraint(frame, np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), np.eye(7)[:3], 1e-3)
    _set_env_state(q_a, mode, env)  # cached state: q_a
    c.is_fulfilled(env.start_pos.from_flat(q_b.copy()), mode, env)  # writes q_b into env.C
    env.is_collision_free(env.start_pos.from_flat(q_a.copy()), mode)
    assert np.allclose(env.C.getJointState(), q_a), "collision check ran on a stale configuration"


def test_cached_writes_still_skip_repeats():
    env, mode, q_a, _ = _setup()
    _set_env_state(q_a, mode, env)
    assert env._last_fk_C is env.C and np.array_equal(env._last_fk_q, q_a)
