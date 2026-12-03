"""Tests for cuArms-compatible environments, variants, VAMP spheres, and external data loading."""

import json
import os
import pytest
import numpy as np

mujoco = pytest.importorskip("mujoco")

from multi_robot_multi_goal_planning.problems import get_env_by_name
from multi_robot_multi_goal_planning.problems.core.goals import GoalSet, SingleGoal
from multi_robot_multi_goal_planning.problems.mujoco.envs.roboballet.instances import default_assets
from multi_robot_multi_goal_planning.problems.mujoco.envs.roboballet.models import (
    CUARMS_PICK_PLACE_START,
    CUARMS_TABLETOP_START,
    CUARMS_WELDING_START,
    HOME,
)


def _has_roboballet_assets() -> bool:
    assets = os.environ.get("MRMG_ROBOBALLET_ASSETS")
    return assets is not None or (default_assets() / "data/mujoco_world").is_dir()


pytestmark = pytest.mark.skipif(
    not _has_roboballet_assets(),
    reason="RoboBallet assets not found",
)


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("MRMG_CUARMS_DATA", raising=False)


def test_legacy_cuarms_pack_and_unpack_unchanged():
    env = get_env_by_name("cuarms.pack")
    try:
        assert len(env.robots) == 2
        assert env.geometry == "source"
        assert np.allclose(env.start_pos[0], HOME)
        assert np.allclose(env.model.body("panda1").pos, [-0.58, 0.0, 0.003])
        assert np.allclose(env.model.body("panda2").pos, [0.58, 0.0, 0.003])
        assert np.allclose(env.model.geom("block_geom_0").size, [0.03, 0.03, 0.03])
        assert all(isinstance(t.goal, SingleGoal) for t in env.tasks)
        assert env.is_collision_free(env.start_pos, env.start_mode)
    finally:
        env.close()


@pytest.mark.parametrize("kind,n,plat_xy", [("pack", 2, 0.4), ("unpack", 2, 0.2), ("unpack", 6, 0.4)])
def test_cuarms_variant_exact_tabletop_geometry(kind, n, plat_xy):
    env = get_env_by_name(f"cuarms.{kind}", variant="cuarms", objects=n)
    try:
        assert len(env.robots) == 2
        assert np.allclose(env.start_pos[0], CUARMS_TABLETOP_START)
        assert np.allclose(env.model.body("panda1").pos, [-0.5, 0.0, 0.0])
        assert np.allclose(env.model.body("panda2").pos, [0.5, 0.0, 0.0])
        assert np.allclose(env.model.geom("platform").size, [plat_xy / 2.0, plat_xy / 2.0, 0.005])
        assert np.allclose(env.model.geom("floor").size, [0.3, 0.5, 0.05])
        assert env.model.geom("platform").contype != 0
        assert np.allclose(env.model.geom("block_geom_0").size, [0.025, 0.025, 0.025])
        assert len(env.tasks) == 2 * n + 1
        assert all(isinstance(t.goal, GoalSet) for t in env.tasks[:-1])
        assert env.is_collision_free(env.start_pos, env.start_mode)
    finally:
        env.close()


def test_cuarms_granular_overrides():
    env = get_env_by_name(
        "cuarms.pack",
        variant="cuarms",
        objects=2,
        ik_options=1,
        start_pose="home",
        geometry="panda_spheres",
    )
    try:
        assert np.allclose(env.start_pos[0], HOME)
        assert env.geometry == "panda_spheres"
        assert all(isinstance(t.goal, SingleGoal) for t in env.tasks)
        assert env.is_collision_free(env.start_pos, env.start_mode)
    finally:
        env.close()


def test_cuarms_stack_and_dependencies():
    env = get_env_by_name("cuarms.stack", objects=3)
    try:
        assert len(env.robots) == 2
        assert np.allclose(env.model.geom("platform").size, [0.05, 0.05, 0.005])
        assert env.instance["dependencies"] == [["place_2", "place_1"], ["place_1", "place_0"]]
        assert env.is_collision_free(env.start_pos, env.start_mode)
    finally:
        env.close()

    for seq_seed in range(4):
        env_seq = get_env_by_name("cuarms.stack_sequence", objects=3, sequence_seed=seq_seed)
        try:
            names = [env_seq.tasks[i].name for i in env_seq.sequence]
            pos = {name: idx for idx, name in enumerate(names)}
            assert pos["place_2"] < pos["place_1"] < pos["place_0"]
            for i in range(3):
                assert pos[f"pick_{i}"] < pos[f"place_{i}"]
        finally:
            env_seq.close()


@pytest.mark.parametrize("robots", [2, 3, 4])
def test_cuarms_hold_multi_arm(robots):
    env = get_env_by_name("cuarms.hold", robots=robots)
    try:
        assert len(env.robots) == robots
        assert len(env.tasks) == robots + 1
        assert all(t.type == "pick" for t in env.tasks[:-1])
        expected_ys = [-0.5 * (robots - 1) + i for i in range(robots)]
        for i, y in enumerate(expected_ys):
            assert np.allclose(env.model.body(f"panda{i+1}").pos, [0.0, y, 0.0])
            assert np.allclose(env.model.geom(f"platform{i}").pos, [0.5, y, 0.005])
        assert env.is_collision_free(env.start_pos, env.start_mode)
    finally:
        env.close()


def test_cuarms_pick_and_place():
    env = get_env_by_name("cuarms.pick_and_place")
    try:
        assert len(env.robots) == 2
        assert len(env.tasks) == 5
        assert np.allclose(env.start_pos[0], CUARMS_PICK_PLACE_START)
        assert np.allclose(env.model.geom("table").size, [0.6, 0.5, 0.05])
        assert env.is_collision_free(env.start_pos, env.start_mode)
    finally:
        env.close()


def test_cuarms_approach_lift_toggle():
    env = get_env_by_name("cuarms.stack", objects=2, approach_lift=0.12)
    try:
        # 2 cubes * (3 pick tasks + 3 place tasks) + terminal = 13 tasks
        assert len(env.tasks) == 13
        names = [t.name for t in env.tasks]
        assert "pre_pick_1" in names and "post_pick_1" in names
        assert "pre_place_1" in names and "post_place_1" in names
        assert env.instance["dependencies"] == [["post_place_1", "pre_place_0"]]
        assert env.is_collision_free(env.start_pos, env.start_mode)
    finally:
        env.close()


def test_external_cuarms_tabletop_loader(tmp_path):
    tabletop_dir = tmp_path / "tabletop_data"
    tabletop_dir.mkdir()
    problem = {
        "scene": {
            "robots": [
                {"id": "arm0", "model": "franka", "base": [-0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], "start": CUARMS_TABLETOP_START.tolist()},
                {"id": "arm1", "model": "franka", "base": [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], "start": CUARMS_TABLETOP_START.tolist()},
            ],
            "obstacles": [
                {"type": "box", "id": "platform", "size": [0.4, 0.4, 0.01], "pose": [0.0, 0.0, 0.005, 1.0, 0.0, 0.0, 0.0]},
                {"type": "box", "id": "floor", "size": [0.6, 1.0, 0.1], "pose": [0.0, 0.0, -0.05, 1.0, 0.0, 0.0, 0.0]},
            ],
            "objects": [
                {"type": "box", "id": "cuboid0", "size": [0.05, 0.05, 0.05], "pose": [0.04, 0.33, 0.036, 1.0, 0.0, 0.0, 0.0]},
                {"type": "box", "id": "cuboid1", "size": [0.05, 0.05, 0.05], "pose": [-0.06, -0.35, 0.036, 1.0, 0.0, 0.0, 0.0]},
            ],
        },
        "task": {"kind": "place", "goals": {"cuboid0": {"on": "platform"}, "cuboid1": {"on": "platform"}}},
    }
    (tabletop_dir / "pack2_s0.json").write_text(json.dumps(problem))

    env = get_env_by_name("cuarms.pack", variant="cuarms", objects=2, seed=0, cuarms_data=tmp_path)
    try:
        assert np.allclose(env.initial_objects["block_0"][1], [0.04, 0.33, 0.036])
        assert np.allclose(env.initial_objects["block_1"][1], [-0.06, -0.35, 0.036])
        assert env.is_collision_free(env.start_pos, env.start_mode)
    finally:
        env.close()


def test_vamp_spheres_and_tableless_welding():
    from multi_robot_multi_goal_planning.problems.mujoco.envs.roboballet.env import RoboBalletEnvironment

    # Build on top of the frozen legacy welding_4 instance to verify geometry & include_table fast.
    base = get_env_by_name("roboballet.welding_4")
    inst = dict(base.instance)
    base.close()
    inst["include_table"] = False
    inst["start_pose"] = CUARMS_WELDING_START.tolist()

    env = RoboBalletEnvironment(instance=inst, geometry="panda_spheres")
    try:
        assert np.allclose(env.start_pos[0], CUARMS_WELDING_START)
        assert env.is_collision_free(env.start_pos, env.start_mode)
        sphere_names = [env.model.geom(g).name for g in range(env.model.ngeom) if "panda_sphere_" in env.model.geom(g).name]
        assert any("tool_tool_base" in n for n in sphere_names)
        assert any("tool_tool_arm" in n for n in sphere_names)
        assert any("tool_tool_tip" in n for n in sphere_names)
        # Ensure table/floor and replaced tool meshes have collisions disabled.
        for g in range(env.model.ngeom):
            name = env.model.geom(g).name
            if name == "floor":
                assert env.model.geom_contype[g] == 0 and env.model.geom_conaffinity[g] == 0
            if env.model.geom_type[g] == int(mujoco.mjtGeom.mjGEOM_MESH):
                mesh_name = env.model.mesh(int(env.model.geom_dataid[g])).name
                if "quad_table" in mesh_name or "adjustable_tool_" in mesh_name:
                    assert env.model.geom_contype[g] == 0 and env.model.geom_conaffinity[g] == 0
    finally:
        env.close()
