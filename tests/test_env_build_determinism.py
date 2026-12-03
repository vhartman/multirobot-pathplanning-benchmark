"""An environment's instance must not depend on what ran before it in the same process.

KOMO solves draw from rai's own random generator (rai::rnd), which the registry's fixed random / np.random seeds
do not cover; before the registry reseeded it, an environment built after any KOMO solve got other keyframes
than the same environment built first.
"""
import numpy as np
import pytest

ry = pytest.importorskip("robotic")

from multi_robot_multi_goal_planning.problems import get_env_by_name  # noqa: E402


def _goal_values(goal):
    # read the stored values (GoalSet.sample draws one at random)
    if hasattr(goal, "goals"):
        return np.concatenate([np.asarray(g, dtype=float).ravel() for g in goal.goals])
    return np.asarray(goal.goal, dtype=float).ravel()


def _instance(env):
    return np.asarray(env.start_pos.state(), dtype=float), [_goal_values(t.goal) for t in env.tasks]


def _solve_some_komo():
    C = ry.Config()
    C.addFile(ry.raiPath("panda/panda.g"))
    komo = ry.KOMO(C, 1, 1, 0, False)
    komo.addObjective([], ry.FS.position, ["gripper"], ry.OT.eq, [1e1], [0.4, 0.2, 0.8])
    komo.addControlObjective([], 0, 1e-1)
    ry.NLP_Solver(komo.nlp(), verbose=0).solve()


@pytest.mark.parametrize("name", ["rai.simple", "rai.handover"])
def test_build_independent_of_previous_komo_solves(name):
    first = _instance(get_env_by_name(name))
    _solve_some_komo()
    get_env_by_name("rai.box_stacking")  # a whole other build in between
    again = _instance(get_env_by_name(name))
    assert np.array_equal(first[0], again[0])
    assert len(first[1]) == len(again[1])
    for a, b in zip(first[1], again[1]):
        assert np.array_equal(a, b)
