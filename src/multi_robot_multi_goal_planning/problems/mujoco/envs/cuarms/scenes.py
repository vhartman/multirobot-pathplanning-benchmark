"""cuArms-compatible tabletop scene builders and optional external data loader.

Constructs exact-geometry recreations of the NVlabs/cuarms tabletop benchmarks
(pack, unpack, stack, hold, and pick_and_place) using the packaged RoboBallet
Panda MuJoCo model. Optionally reads external NVlabs/cuarms `applications/`
data (`tabletop_data/*.json` and `roboballet_data/*`) via ``cuarms_data`` or
``$MRMG_CUARMS_DATA`` without vendoring non-commercial data files.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..roboballet.env import RoboBalletEnvironment
from ..roboballet.ik import solve_ik
from ..roboballet.models import (
    CUARMS_PICK_PLACE_START,
    CUARMS_TABLETOP_START,
    CUARMS_WELDING_START,
    HOME,
    quaternion,
)

CUBE_SIZE = [0.05, 0.05, 0.05]
PLACE_GAP = 0.003
SPOT_MARGIN = 0.01
REST_Z_FLOOR = 0.036
REST_Z_PLATFORM = 0.046

_IDENTITY_QUAT = [1.0, 0.0, 0.0, 0.0]


def resolve_cuarms_data(cuarms_data=None) -> Path | None:
    """Resolve an optional NVlabs/cuarms ``applications/`` (or repo root) directory."""
    raw = cuarms_data if cuarms_data is not None else os.environ.get("MRMG_CUARMS_DATA")
    if not raw:
        return None
    root = Path(raw).expanduser().resolve()
    if (root / "applications").is_dir():
        root = root / "applications"
    if not root.is_dir():
        raise FileNotFoundError(f"cuarms_data directory not found: {root}")
    return root


def resolve_start_pose(start_pose, *, default: np.ndarray) -> np.ndarray:
    """Resolve named or numeric 7-DoF start pose."""
    if start_pose is None:
        return np.asarray(default, dtype=float).copy()
    if isinstance(start_pose, str):
        presets = {
            "home": HOME,
            "default": HOME,
            "roboballet": HOME,
            "cuarms_tabletop": CUARMS_TABLETOP_START,
            "cuarms_welding": CUARMS_WELDING_START,
            "cuarms_pick_and_place": CUARMS_PICK_PLACE_START,
        }
        if start_pose not in presets:
            raise ValueError(f"Unknown start_pose preset: {start_pose!r}")
        return presets[start_pose].copy()
    arr = np.asarray(start_pose, dtype=float)
    if arr.shape != (7,) or not np.isfinite(arr).all():
        raise ValueError("start_pose must be a preset name or a finite 7-element vector")
    return arr.copy()


def _yaw_quat(yaw: float) -> list[float]:
    x, y, z, w = Rotation.from_euler("z", yaw).as_quat()
    return [float(w), float(x), float(y), float(z)]


def _quat_to_yaw(quat) -> float:
    w, x, y, z = map(float, quat)
    return float(Rotation.from_quat([x, y, z, w]).as_euler("zyx")[0])


def _tool_rot_down(yaw: float) -> np.ndarray:
    return (Rotation.from_euler("z", yaw) * Rotation.from_euler("x", np.pi)).as_matrix()


def _quat_to_matrix(quat) -> np.ndarray:
    w, x, y, z = map(float, quat)
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def _box_top(obs: dict) -> float:
    return float(obs["pose"][2]) + float(obs["size"][2]) / 2.0


def _circle_overlaps_box(xy: np.ndarray, r: float, obs: dict) -> bool:
    center = np.asarray(obs["pose"][:2], dtype=float)
    half = np.asarray(obs["size"][:2], dtype=float) / 2.0
    nearest = np.clip(xy, center - half, center + half)
    return float(np.linalg.norm(xy - nearest)) < r


def _cube_radius(size) -> float:
    return float(np.hypot(size[0], size[1])) / 2.0


def _sample_spot_on_surface(
    rng: np.random.Generator,
    cube_size,
    surface: dict,
    all_obstacles: list[dict],
    taken: list[tuple[np.ndarray, float]],
    *,
    z: float,
    margin: float = SPOT_MARGIN,
    max_tries: int = 400,
) -> tuple[list[float], list[float]]:
    r = _cube_radius(cube_size) + margin
    half = np.asarray(surface["size"][:2], dtype=float) / 2.0 - r
    if np.any(half < 0):
        half = np.maximum(half, 0.0)
    center = np.asarray(surface["pose"][:2], dtype=float)
    blocked = [
        o for o in all_obstacles if o["id"] != surface["id"] and _box_top(o) > _box_top(surface)
    ]
    for _ in range(max_tries):
        xy = center + rng.uniform(-half, half)
        if any(_circle_overlaps_box(xy, r, o) for o in blocked):
            continue
        if any(np.linalg.norm(xy - p) < r + q for p, q in taken):
            continue
        yaw = float(rng.uniform(-np.pi, np.pi))
        return [float(xy[0]), float(xy[1]), float(z)], _yaw_quat(yaw)
    raise RuntimeError(f"Could not sample collision-free spot on {surface['id']!r}")


def _cuarms_tabletop_layout(kind: str, *, robots: int, object_count: int):
    """Exact robot bases and box obstacles matching NVlabs/cuarms tabletop cells."""
    if kind == "hold":
        ys = [-0.5 * (robots - 1) + i for i in range(robots)]
        bases = [[0.0, float(y), 0.0, 1.0, 0.0, 0.0, 0.0] for y in ys]
        obstacles = [
            {
                "id": f"platform{i}",
                "size": [0.2, 0.2, 0.01],
                "pose": [0.5, float(y), 0.005, 1.0, 0.0, 0.0, 0.0],
            }
            for i, y in enumerate(ys)
        ]
        return bases, obstacles

    bases = [
        [-0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ]
    if kind == "pick_and_place":
        obstacles = [
            {
                "id": "table",
                "size": [1.2, 1.0, 0.1],
                "pose": [0.0, 0.0, -0.05, 1.0, 0.0, 0.0, 0.0],
            }
        ]
        return bases, obstacles

    if kind == "pack":
        plat_xy = 0.4
    elif kind == "unpack":
        plat_xy = 0.2 if object_count <= 4 else 0.4
    elif kind == "stack":
        plat_xy = 0.1
    else:
        raise ValueError(f"Unknown tabletop kind: {kind!r}")

    obstacles = [
        {
            "id": "platform",
            "size": [plat_xy, plat_xy, 0.01],
            "pose": [0.0, 0.0, 0.005, 1.0, 0.0, 0.0, 0.0],
        },
        {
            "id": "floor",
            "size": [0.6, 1.0, 0.1],
            "pose": [0.0, 0.0, -0.05, 1.0, 0.0, 0.0, 0.0],
        },
    ]
    return bases, obstacles


def _load_external_tabletop_json(cuarms_root: Path, kind: str, count: int, seed: int) -> dict:
    path = cuarms_root / "tabletop_data" / f"{kind}{count}_s{seed}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing cuArms tabletop instance file: {path} "
            f"(expected under tabletop_data/ for kind={kind}, count={count}, seed={seed})"
        )
    return json.loads(path.read_text())


def _solve_topdown_ik_candidates(
    env: RoboBalletEnvironment,
    robot: int,
    pos: np.ndarray,
    rot: np.ndarray,
    *,
    resting_objects: dict,
    held_object: tuple[int, np.ndarray, np.ndarray] | None,
    rng: np.random.Generator,
    current_q: np.ndarray,
    ik_options: int,
    max_attempts: int = 60,
    approach_lift: float = 0.0,
    held_after: tuple[int, np.ndarray, np.ndarray] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
    """Find up to ``ik_options`` distinct collision-free 7-DoF IKs for one TCP pose.

    When ``approach_lift > 0``, each grasp/release IK is paired with a lifted IK
    ``approach_lift`` meters straight above (seeded from the grasp IK) and verified
    collision-free along both the approach (``held_object``) and retreat
    (``held_after``) linear segments.
    """
    idx = env.robot_idx[env.robots[robot]]
    lo, hi = env.limits[:, idx]
    start_q = env.start_pos.state()
    r_home = start_q[idx]

    class _ModeProxy:
        def __init__(self, sg):
            self.sg = sg

    def _make_mode(held_spec):
        sg = dict(resting_objects)
        if held_spec is not None:
            obj_idx, rel_p, rel_q = held_spec
            sg[f"block_{obj_idx}"] = (env.robots[robot], tuple(rel_p), tuple(rel_q))
        return _ModeProxy(sg)

    mode_before = _make_mode(held_object)
    mode_after = _make_mode(held_after) if approach_lift > 0.0 else None

    target = dict(position=np.asarray(pos, dtype=float), rotation=np.asarray(rot, dtype=float))
    above_target = (
        dict(
            position=np.asarray(pos, dtype=float) + np.array([0.0, 0.0, approach_lift]),
            rotation=np.asarray(rot, dtype=float),
        )
        if approach_lift > 0.0
        else None
    )
    candidates: list[np.ndarray] = []
    above_candidates: list[np.ndarray] | None = [] if approach_lift > 0.0 else None
    min_sep = 0.15
    for attempt in range(max_attempts):
        if attempt == 0:
            seed = current_q
        elif attempt == 1:
            seed = r_home
        elif attempt < 18:
            seed = np.clip(r_home + rng.normal(0.0, 0.8, 7), lo, hi)
        else:
            seed = rng.uniform(lo, hi)
        q = solve_ik(env, robot, target, seed)
        if q is None:
            continue
        full = start_q.copy()
        full[idx] = q
        if not env.is_collision_free(full, mode_before):
            continue
        if not all(np.linalg.norm(q - c) > min_sep for c in candidates):
            continue

        if above_target is not None:
            q_above = solve_ik(env, robot, above_target, q)
            if q_above is None:
                continue
            full_above = start_q.copy()
            full_above[idx] = q_above
            cfg_g = env.start_pos.from_flat(full)
            cfg_a = env.start_pos.from_flat(full_above)
            if not (
                env.is_collision_free(full_above, mode_before)
                and env.is_collision_free(full_above, mode_after)
                and env.is_edge_collision_free(cfg_a, cfg_g, mode_before)
                and env.is_edge_collision_free(cfg_g, cfg_a, mode_after)
            ):
                continue
            above_candidates.append(q_above)

        candidates.append(q)
        if len(candidates) >= max(ik_options, 1):
            break
    return candidates, above_candidates


def _stack_order(goals: dict) -> list[str]:
    """Return object ids bottom-up so each cube comes after the cube it rests on."""
    order: list[str] = []
    while len(order) < len(goals):
        added = [
            c for c, g in goals.items()
            if c not in order and (g["on"] not in goals or g["on"] in order)
        ]
        if not added:
            raise ValueError("Cyclic stack goal specification")
        order.extend(added)
    return order


def make_cuarms_tabletop_instance(
    assets,
    *,
    kind: str,
    robots: int | None = None,
    object_count: int | None = None,
    seed: int = 0,
    geometry: str = "source",
    ik_options: int = 4,
    start_pose=None,
    cuarms_data=None,
    approach_lift: float = 0.0,
    grasp_yaws: int = 1,
) -> dict:
    """Build a cuArms-exact tabletop instance (pack, unpack, stack, hold, or pick_and_place)."""
    if kind not in ("pack", "unpack", "stack", "hold", "pick_and_place"):
        raise ValueError(f"Unsupported cuArms tabletop kind: {kind!r}")
    if seed < 0 or ik_options < 1 or approach_lift < 0.0 or grasp_yaws < 1:
        raise ValueError("seed must be nonnegative, ik_options >= 1, grasp_yaws >= 1, and approach_lift >= 0")

    cuarms_root = resolve_cuarms_data(cuarms_data)

    if kind == "hold":
        if robots is None and object_count is not None:
            robots = object_count
        robots = 4 if robots is None else int(robots)
        if robots not in (2, 3, 4):
            raise ValueError("cuarms.hold supports robots in (2, 3, 4)")
        object_count = robots
    elif kind == "pick_and_place":
        if robots not in (None, 2):
            raise ValueError("cuarms.pick_and_place uses 2 robots")
        if object_count not in (None, 2):
            raise ValueError("cuarms.pick_and_place uses 2 cubes")
        robots = 2
        object_count = 2
    else:
        if robots not in (None, 2):
            raise ValueError(f"cuarms.{kind} uses 2 robots")
        robots = 2
        allowed_counts = (2, 3, 4) if kind == "stack" else (2, 3, 4, 6, 8)
        object_count = 4 if object_count is None else int(object_count)
        if object_count not in allowed_counts:
            raise ValueError(f"cuarms.{kind} supports objects in {allowed_counts}")

    default_start = CUARMS_PICK_PLACE_START if kind == "pick_and_place" else CUARMS_TABLETOP_START
    q_start = resolve_start_pose(start_pose, default=default_start)
    rng = np.random.default_rng(seed)

    # 1. Scene layout (exact external JSON if cuarms_data is provided, else exact procedural layout)
    external_problem = None
    if cuarms_root is not None and kind != "pick_and_place":
        external_problem = _load_external_tabletop_json(cuarms_root, kind, object_count, seed)
        scene_dict = external_problem["scene"]
        robot_bases = [list(map(float, r["base"])) for r in scene_dict["robots"]]
        if start_pose is None:
            q_start = np.asarray(scene_dict["robots"][0]["start"], dtype=float)
        obstacles = [
            {
                "id": str(o["id"]),
                "size": list(map(float, o["size"])),
                "pose": list(map(float, o["pose"])),
            }
            for o in scene_dict["obstacles"]
        ]
        raw_objects = scene_dict["objects"]
        task_spec = external_problem["task"]
    else:
        robot_bases, obstacles = _cuarms_tabletop_layout(
            kind, robots=robots, object_count=object_count
        )
        obs_by_id = {o["id"]: o for o in obstacles}
        raw_objects = []
        if kind == "pick_and_place":
            raw_objects = [
                {"id": "red", "size": list(CUBE_SIZE), "pose": [-0.15, -0.25, 0.035, *_IDENTITY_QUAT]},
                {"id": "blue", "size": list(CUBE_SIZE), "pose": [0.15, 0.25, 0.035, *_IDENTITY_QUAT]},
            ]
            task_spec = {
                "kind": "pick_and_place",
                "goals": {
                    "red": {"pos": [-0.15, 0.25, 0.028], "quat": list(_IDENTITY_QUAT), "robot": 0},
                    "blue": {"pos": [0.15, -0.25, 0.028], "quat": list(_IDENTITY_QUAT), "robot": 1},
                },
            }
        elif kind == "hold":
            for i in range(robots):
                plat = obs_by_id[f"platform{i}"]
                pos, quat = _sample_spot_on_surface(
                    rng, CUBE_SIZE, plat, obstacles, [], z=REST_Z_PLATFORM, margin=0.005
                )
                raw_objects.append({"id": f"cuboid{i}", "size": list(CUBE_SIZE), "pose": pos + quat})
            task_spec = {
                "kind": "hold",
                "goals": {f"cuboid{i}": {"held_by": f"arm{i}"} for i in range(robots)},
            }
        else:
            start_surface = obs_by_id["platform"] if kind == "unpack" else obs_by_id["floor"]
            start_z = REST_Z_PLATFORM if kind == "unpack" else REST_Z_FLOOR
            taken: list[tuple[np.ndarray, float]] = []
            for i in range(object_count):
                pos, quat = _sample_spot_on_surface(
                    rng,
                    CUBE_SIZE,
                    start_surface,
                    obstacles,
                    taken,
                    z=start_z,
                    margin=0.005 if kind == "unpack" else SPOT_MARGIN,
                )
                taken.append((np.asarray(pos[:2], dtype=float), _cube_radius(CUBE_SIZE)))
                raw_objects.append({"id": f"cuboid{i}", "size": list(CUBE_SIZE), "pose": pos + quat})
            if kind == "pack":
                goals = {f"cuboid{i}": {"on": "platform"} for i in range(object_count)}
            elif kind == "unpack":
                goals = {f"cuboid{i}": {"on": "floor"} for i in range(object_count)}
            else:  # stack
                goals = {
                    f"cuboid{i}": {
                        "on": "platform" if i == object_count - 1 else f"cuboid{i + 1}"
                    }
                    for i in range(object_count)
                }
            task_spec = {"kind": "place", "goals": goals}

    # Build initial object list (goal positions filled as placements are planned)
    obj_index = {o["id"]: i for i, o in enumerate(raw_objects)}
    objects_data = [
        {
            "id": o["id"],
            "size": list(map(float, o["size"])),
            "start": list(map(float, o["pose"][:3])),
            "start_quat": list(map(float, o["pose"][3:])),
            "goal": list(map(float, o["pose"][:3])),
            "goal_quat": list(map(float, o["pose"][3:])),
        }
        for o in raw_objects
    ]

    instance = {
        "kind": kind,
        "variant": "cuarms",
        "robots": robots,
        "robot_bases": robot_bases,
        "obstacles": obstacles,
        "start_pose": q_start.tolist(),
        "targets": [],
        "boxes": [],
        "tasks": [],
        "dependencies": [],
        "seed": seed,
        "objects": objects_data,
        "collision_resolution": 0.05,
        "ik_options": int(ik_options),
        "geometry_note": (
            f"cuArms exact tabletop {kind} ({robots} arms, {object_count} cubes, 5 cm cubes"
            + (", loaded from external cuarms_data" if external_problem is not None else ", procedural layout")
            + ")."
        ),
        "objective_note": "Geometric joint-space cost with fixed grasp transforms.",
    }

    env = RoboBalletEnvironment(assets, instance, geometry=geometry)
    if not env.is_collision_free(env.start_pos, env.start_mode):
        pairs = env.colliding_pairs()
        env.close()
        raise ValueError(f"cuArms tabletop start collides: {pairs}")

    obs_by_id = {o["id"]: o for o in obstacles}
    current_qs = [q_start.copy() for _ in range(robots)]
    per_robot_count = [0] * robots
    base_xy = [np.asarray(b[:2], dtype=float) for b in robot_bases]

    def _resting_sg(placed_poses: dict[str, tuple[list[float], list[float]]]):
        sg = {}
        for o in objects_data:
            oid = o["id"]
            idx = obj_index[oid]
            if oid in placed_poses:
                p, q = placed_poses[oid]
                sg[f"block_{idx}"] = ("world", tuple(p), tuple(q))
            else:
                sg[f"block_{idx}"] = ("world", tuple(o["start"]), tuple(o["start_quat"]))
        return sg

    max_goal_opts = max(ik_options, 2 * grasp_yaws) if grasp_yaws > 1 else ik_options

    def _add_task(
        name: str,
        robot: int,
        obj_idx: int | None,
        action: str | None,
        cands: list[np.ndarray],
    ):
        chosen = min(cands, key=lambda q: np.linalg.norm(q - current_qs[robot]))
        entry = {
            "name": name,
            "robot": int(robot),
            "q": chosen.tolist(),
        }
        if action is not None:
            entry["object"] = int(obj_idx)
            entry["action"] = action
        if max_goal_opts > 1 and len(cands) > 1:
            ordered = sorted(cands, key=lambda q: np.linalg.norm(q - current_qs[robot]))
            entry["q_candidates"] = [q.tolist() for q in ordered[:max_goal_opts]]
        instance["tasks"].append(entry)
        current_qs[robot] = chosen

    def _add_action_with_approach(
        action: str,
        robot: int,
        obj_idx: int,
        cands: list[np.ndarray],
        above_cands: list[np.ndarray] | None,
    ):
        if approach_lift > 0.0 and above_cands:
            if max_goal_opts > 1 and len(cands) > 1 and len(above_cands) == len(cands):
                # Keep (q_above, q_grasp) 1-to-1 paired and ordered by distance from current_qs[robot].
                # pre_action exposes the GoalSet choice once; action & post_action lock onto the
                # matching IK branch via robot-scoped ConditionalGoal.
                pairs = sorted(
                    zip(above_cands, cands),
                    key=lambda pair: float(np.linalg.norm(pair[0] - current_qs[robot])),
                )[:max_goal_opts]
                a_list = [p[0] for p in pairs]
                g_list = [p[1] for p in pairs]
                instance["tasks"].append(
                    {
                        "name": f"pre_{action}_{obj_idx}",
                        "robot": int(robot),
                        "q": a_list[0].tolist(),
                        "q_candidates": [q.tolist() for q in a_list],
                    }
                )
                instance["tasks"].append(
                    {
                        "name": f"{action}_{obj_idx}",
                        "robot": int(robot),
                        "object": int(obj_idx),
                        "action": action,
                        "q": g_list[0].tolist(),
                        "conditional_from": [q.tolist() for q in a_list],
                        "conditional_goals": [q.tolist() for q in g_list],
                    }
                )
                instance["tasks"].append(
                    {
                        "name": f"post_{action}_{obj_idx}",
                        "robot": int(robot),
                        "q": a_list[0].tolist(),
                        "conditional_from": [q.tolist() for q in g_list],
                        "conditional_goals": [q.tolist() for q in a_list],
                    }
                )
                current_qs[robot] = a_list[0]
            else:
                _add_task(f"pre_{action}_{obj_idx}", robot, None, None, above_cands)
                _add_task(f"{action}_{obj_idx}", robot, obj_idx, action, cands)
                _add_task(f"post_{action}_{obj_idx}", robot, None, None, above_cands)
        else:
            _add_task(f"{action}_{obj_idx}", robot, obj_idx, action, cands)

    if approach_lift > 0.0:
        instance["approach_lift"] = float(approach_lift)
    if grasp_yaws > 1:
        instance["grasp_yaws"] = int(grasp_yaws)

    def _solve_symmetric_yaw_candidates(
        robot: int,
        pos: np.ndarray,
        base_yaw: float,
        R_obj: np.ndarray,
        *,
        resting_objects: dict,
        held_object: tuple[int, np.ndarray, np.ndarray] | None,
        current_q: np.ndarray,
        obj_idx_after: int | None,
    ) -> tuple[list[np.ndarray], list[np.ndarray] | None, np.ndarray | None]:
        """Solve top-down IKs for 1 yaw (legacy) or across all symmetric 90-deg cube yaws."""
        if grasp_yaws <= 1:
            best_c: list[np.ndarray] = []
            best_a: list[np.ndarray] | None = None
            best_r = None
            for k in range(4):
                rot = _tool_rot_down(base_yaw + k * np.pi / 2.0)
                ha = (obj_idx_after, np.zeros(3), quaternion(rot.T @ R_obj)) if obj_idx_after is not None else None
                cands, above = _solve_topdown_ik_candidates(
                    env, robot, pos, rot,
                    resting_objects=resting_objects, held_object=held_object,
                    rng=rng, current_q=current_q, ik_options=ik_options,
                    approach_lift=approach_lift, held_after=ha,
                )
                if len(cands) > len(best_c):
                    best_c, best_a, best_r = cands, above, rot
                if len(best_c) >= ik_options:
                    break
            return best_c, best_a, best_r

        per_yaw = max(1, (max_goal_opts + min(4, grasp_yaws) - 1) // min(4, grasp_yaws))
        all_c: list[np.ndarray] = []
        all_a: list[np.ndarray] | None = [] if approach_lift > 0.0 else None
        first_rot = None
        for k in range(min(4, grasp_yaws)):
            rot = _tool_rot_down(base_yaw + k * np.pi / 2.0)
            ha = (obj_idx_after, np.zeros(3), quaternion(rot.T @ R_obj)) if obj_idx_after is not None else None
            cands, above = _solve_topdown_ik_candidates(
                env, robot, pos, rot,
                resting_objects=resting_objects, held_object=held_object,
                rng=rng, current_q=current_q, ik_options=per_yaw,
                approach_lift=approach_lift, held_after=ha,
            )
            if cands and first_rot is None:
                first_rot = rot
            for idx_c, q_c in enumerate(cands):
                if all(float(np.linalg.norm(q_c - prev)) > 0.25 for prev in all_c):
                    all_c.append(q_c)
                    if all_a is not None and above is not None:
                        all_a.append(above[idx_c])
        return all_c, all_a, first_rot

    try:
        if kind == "hold":
            resting = _resting_sg({})
            for oid, g in task_spec["goals"].items():
                i = obj_index[oid]
                robot = int(str(g["held_by"]).replace("arm", ""))
                o = objects_data[i]
                base_yaw = _quat_to_yaw(o["start_quat"])
                R_obj_start = _quat_to_matrix(o["start_quat"])
                best_cands, best_above, _ = _solve_symmetric_yaw_candidates(
                    robot, np.asarray(o["start"]), base_yaw, R_obj_start,
                    resting_objects=resting, held_object=None,
                    current_q=current_qs[robot], obj_idx_after=i,
                )
                if not best_cands:
                    raise RuntimeError(f"No hold pick IK for robot {robot}, {oid}")
                _add_action_with_approach("pick", robot, i, best_cands, best_above)

        elif kind == "pick_and_place":
            placed: dict[str, tuple[list[float], list[float]]] = {}
            for oid, g in task_spec["goals"].items():
                i = obj_index[oid]
                robot = int(g["robot"])
                o = objects_data[i]
                o["goal"] = list(g["pos"])
                o["goal_quat"] = list(g["quat"])
                rot_pick = _tool_rot_down(0.0)
                R_obj_start = _quat_to_matrix(o["start_quat"])
                rel_R = rot_pick.T @ R_obj_start
                rel_q = quaternion(rel_R)
                resting = _resting_sg(placed)
                pick_cands, pick_above = _solve_topdown_ik_candidates(
                    env,
                    robot,
                    np.asarray(o["start"]),
                    rot_pick,
                    resting_objects=resting,
                    held_object=None,
                    rng=rng,
                    current_q=current_qs[robot],
                    ik_options=ik_options,
                    approach_lift=approach_lift,
                    held_after=(i, np.zeros(3), rel_q),
                )
                if not pick_cands:
                    raise RuntimeError(f"No pick IK for {oid} (robot {robot})")
                R_obj_goal = _quat_to_matrix(o["goal_quat"])
                rot_place = R_obj_goal @ rel_R.T
                place_cands, place_above = _solve_topdown_ik_candidates(
                    env,
                    robot,
                    np.asarray(o["goal"]),
                    rot_place,
                    resting_objects=resting,
                    held_object=(i, np.zeros(3), rel_q),
                    rng=rng,
                    current_q=pick_cands[0],
                    ik_options=ik_options,
                    approach_lift=approach_lift,
                    held_after=None,
                )
                if not place_cands:
                    raise RuntimeError(f"No place IK for {oid} (robot {robot})")
                _add_action_with_approach("pick", robot, i, pick_cands, pick_above)
                _add_action_with_approach("place", robot, i, place_cands, place_above)
                placed[oid] = (o["goal"], o["goal_quat"])

        else:
            # pack, unpack, stack
            goals = task_spec["goals"]
            order = (
                _stack_order(goals)
                if any(g["on"] in goals for g in goals.values())
                else list(goals)
            )
            placed = {}
            remaining = list(order)
            while remaining:
                progress = False
                deferred: list[str] = []
                for oid in remaining:
                    i = obj_index[oid]
                    o = objects_data[i]
                    surface_id = goals[oid]["on"]
                    if surface_id in obj_index and surface_id not in placed:
                        deferred.append(oid)
                        continue
                    resting = _resting_sg(placed)

                    # Candidate arms: least-loaded first, tie-broken by proximity to cube start
                    arm_order = sorted(
                        range(robots),
                        key=lambda r: (
                            per_robot_count[r],
                            float(np.linalg.norm(np.asarray(o["start"][:2]) - base_xy[r])),
                        ),
                    )

                    solved_cube = False
                    for robot in arm_order:
                        base_yaw = _quat_to_yaw(o["start_quat"])
                        R_obj_start = _quat_to_matrix(o["start_quat"])
                        pick_cands, pick_above, pick_rot = _solve_symmetric_yaw_candidates(
                            robot, np.asarray(o["start"]), base_yaw, R_obj_start,
                            resting_objects=resting, held_object=None,
                            current_q=current_qs[robot], obj_idx_after=i,
                        )
                        if not pick_cands or pick_rot is None:
                            continue

                        rel_R = pick_rot.T @ R_obj_start
                        rel_q = quaternion(rel_R)

                        # Candidate placement poses
                        spot_tries = 1 if surface_id in obj_index else 30
                        for _ in range(spot_tries):
                            if surface_id in obj_index:
                                below_p, below_q = placed[surface_id]
                                below_size = objects_data[obj_index[surface_id]]["size"]
                                goal_p = [
                                    below_p[0],
                                    below_p[1],
                                    below_p[2] + (below_size[2] + o["size"][2]) / 2.0 + PLACE_GAP,
                                ]
                                goal_q = list(below_q)
                            else:
                                surf = obs_by_id[surface_id]
                                goal_z = _box_top(surf) + o["size"][2] / 2.0 + PLACE_GAP
                                taken_spots = [
                                    (
                                        np.asarray(
                                            (placed[other["id"]][0] if other["id"] in placed else other["start"])[:2],
                                            dtype=float,
                                        ),
                                        _cube_radius(other["size"]),
                                    )
                                    for other in objects_data
                                    if other["id"] != oid
                                ]
                                try:
                                    goal_p, goal_q = _sample_spot_on_surface(
                                        rng,
                                        o["size"],
                                        surf,
                                        obstacles,
                                        taken_spots,
                                        z=goal_z,
                                        margin=SPOT_MARGIN if kind != "stack" else 0.004,
                                        max_tries=80,
                                    )
                                except RuntimeError:
                                    continue

                            R_obj_goal = _quat_to_matrix(goal_q)
                            if grasp_yaws > 1:
                                goal_yaw = _quat_to_yaw(goal_q)
                                place_cands, place_above, _ = _solve_symmetric_yaw_candidates(
                                    robot, np.asarray(goal_p), goal_yaw, R_obj_goal,
                                    resting_objects=resting, held_object=(i, np.zeros(3), rel_q),
                                    current_q=pick_cands[0], obj_idx_after=None,
                                )
                            else:
                                rot_place = R_obj_goal @ rel_R.T
                                place_cands, place_above = _solve_topdown_ik_candidates(
                                    env,
                                    robot,
                                    np.asarray(goal_p),
                                    rot_place,
                                    resting_objects=resting,
                                    held_object=(i, np.zeros(3), rel_q),
                                    rng=rng,
                                    current_q=pick_cands[0],
                                    ik_options=ik_options,
                                    approach_lift=approach_lift,
                                    held_after=None,
                                )
                            if place_cands:
                                o["goal"] = goal_p
                                o["goal_quat"] = goal_q
                                _add_action_with_approach("pick", robot, i, pick_cands, pick_above)
                                _add_action_with_approach("place", robot, i, place_cands, place_above)
                                placed[oid] = (goal_p, goal_q)
                                per_robot_count[robot] += 1
                                if surface_id in obj_index:
                                    below_idx = obj_index[surface_id]
                                    if approach_lift > 0.0:
                                        instance["dependencies"].append(
                                            [f"post_place_{below_idx}", f"pre_place_{i}"]
                                        )
                                    else:
                                        instance["dependencies"].append(
                                            [f"place_{below_idx}", f"place_{i}"]
                                        )
                                solved_cube = True
                                progress = True
                                break
                        if solved_cube:
                            break
                    if not solved_cube:
                        deferred.append(oid)
                if not progress:
                    raise RuntimeError(
                        f"Could not find collision-free pick/place IK for {deferred[0]} in cuarms.{kind}"
                    )
                remaining = deferred
    finally:
        env.close()

    return instance


def load_cuarms_roboballet_data(cuarms_root: Path, robots: int, targets: int, episode: int):
    """Load workpiece boxes, start pose, weld targets, and precomputed IKs from cuarms_data."""
    rb_dir = cuarms_root / "roboballet_data"
    cell_path = rb_dir / f"cell_{robots}r.json"
    npz_path = rb_dir / f"{robots}r_{targets}t.npz"
    if not cell_path.is_file() or not npz_path.is_file():
        raise FileNotFoundError(
            f"Missing cuArms RoboBallet data files: {cell_path} / {npz_path}"
        )
    cell = json.loads(cell_path.read_text())
    boxes = [
        {
            "position": list(map(float, b["pose"][:3])),
            "quaternion": list(map(float, b["pose"][3:])),
            "size": list(map(float, b["size"])),
        }
        for b in cell["workpiece"]
    ]
    start_pose = np.asarray(cell["start"], dtype=float)
    with np.load(npz_path) as data:
        if not 0 <= episode < len(data["targets"]):
            raise ValueError(f"Episode {episode} out of range for {npz_path.name}")
        raw_targets = data["targets"][episode]
        n_goals = data["n_goals"][episode]
        best_q = data["best_q"][episode]
    target_list = [
        {
            "position": list(map(float, row[:3])),
            "rotation": _quat_to_matrix(row[3:]).tolist(),
        }
        for row in raw_targets
    ]
    return dict(
        boxes=boxes,
        start_pose=start_pose,
        targets=target_list,
        n_goals=n_goals,
        best_q=best_q,
    )
