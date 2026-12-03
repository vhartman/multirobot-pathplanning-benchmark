"""General problem snapshot serialization, scene fingerprinting, and provenance.

Freezes the non-deterministic / IK-computed definition of any planning problem
(start pose, tasks, all data-backed goals, global & per-task constraints, mode
logic, cost, and a canonical geometric scene fingerprint) to JSON without
dumping simulator-specific `.g` / `.xml` geometry files.

On load:
  1. Reconstructs the base scene from the registered builder (passing
     ``skip_ik=True`` automatically if the builder accepts it).
  2. Verifies the canonical scene fingerprint against the snapshot (raising
     ``SceneDriftError`` with a readable diff on mismatch unless
     ``allow_scene_drift=True``).
  3. Hydrates ``start_pos``, ``tasks`` (goals + per-task constraints), global
     ``constraints``, mode logic (``Sequence``, ``DependencyGraph``,
     ``UnorderedButAssigned``, ``Free``), and ``cost``, then re-initializes
     ``BaseModeLogic``.
  4. Optionally converts to another collision backend (``rai``, ``comotion``,
     ``mujoco``) and validates start/goal feasibility.
"""

from __future__ import annotations

import copy
import dataclasses
import datetime
import hashlib
import importlib.util
import inspect
import json
import platform
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .constraint_set import ConstraintProvider
from .core.constraints import deserialize_constraint, serialize_constraint
from .core.dependency_graph import DependencyGraph
from .core.goals import (
    ConditionalGoal,
    GoalRegion,
    GoalSet,
    SingleGoal,
    deserialize_goal,
    serialize_goal,
)
from .costs import make_cost, serialize_cost
from .planning_env import (
    BaseModeLogic,
    BaseProblem,
    DependencyGraphMixin,
    FreeMixin,
    ProblemSpec,
    SequenceMixin,
    Task,
    UnorderedButAssignedMixin,
)

SNAPSHOT_FORMAT = "mr-bench-snapshot-v1"


class SceneDriftError(ValueError):
    """Raised when a reconstructed scene's canonical fingerprint differs from a snapshot."""


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: str | Path) -> str:
    return _sha256_bytes(Path(path).read_bytes())


def _round_list(arr, decimals: int = 5) -> List[float]:
    a = np.atleast_1d(np.round(np.asarray(arr, dtype=float), decimals)).copy()
    a[a == 0.0] = 0.0  # normalize -0.0 -> 0.0
    return a.tolist()


def _canonical_pose(pose, decimals: int = 5) -> List[float]:
    p = np.asarray(pose, dtype=float).copy()
    if len(p) == 7:
        q = p[3:]
        for val in q:
            if abs(val) > 1e-12:
                if val < 0:
                    p[3:] = -q
                break
    return _round_list(p, decimals)


def detect_backend(env: BaseProblem) -> str:
    """Return a canonical backend name for an environment instance."""
    mod = type(env).__module__
    if ".problems.comotion." in mod:
        return "comotion"
    if ".problems.mujoco." in mod:
        return "mujoco"
    if ".problems.pinocchio." in mod:
        return "pinocchio"
    if ".problems.vampmr." in mod:
        return "vampmr"
    if ".problems.rai." in mod or hasattr(env, "C"):
        checker = getattr(env, "_collision_checker", None)
        if checker is not None:
            cmod = type(checker).__module__
            if ".comotion." in cmod:
                return "comotion"
            if ".mujoco." in cmod:
                return "mujoco"
        return "rai"
    return "abstract"


def _get_rai_config(env: BaseProblem):
    if hasattr(env, "C_base"):
        return env.C_base
    if hasattr(env, "C"):
        return env.C
    rai_inner = getattr(env, "_rai_env", None)
    if rai_inner is not None:
        return getattr(rai_inner, "C_base", getattr(rai_inner, "C", None))
    return None


def compute_scene_fingerprint(env: BaseProblem) -> Dict[str, Any]:
    """Compute a library-format-independent canonical geometric fingerprint."""
    robots = list(getattr(env, "robots", []))
    robot_idx_raw = getattr(env, "robot_idx", None)
    robot_idx = (
        {r: [int(i) for i in robot_idx_raw[r]] for r in robots if r in robot_idx_raw}
        if robot_idx_raw is not None
        else None
    )
    limits = _round_list(env.limits, 6) if getattr(env, "limits", None) is not None else None

    payload: Dict[str, Any] = {
        "robots": robots,
        "robot_idx": robot_idx,
        "limits": limits,
    }
    summary: Dict[str, Any] = {
        "robots": robots,
        "robot_idx": robot_idx,
        "limits_sha256": _sha256_bytes(_canonical_json_bytes(limits)) if limits is not None else None,
    }

    C = _get_rai_config(env)
    if C is not None and hasattr(C, "getFrames") and hasattr(C, "getJointNames"):
        joint_names = list(C.getJointNames())
        prev_q = C.getJointState().copy() if len(joint_names) else None
        try:
            if prev_q is not None:
                C.setJointState(np.zeros(len(prev_q), dtype=float))
            frames_data = []
            for f in C.getFrames():
                parent = f.getParent()
                parent_name = parent.name if parent is not None else None
                pose = (
                    f.getPose()
                    if parent is None
                    else np.concatenate([f.getRelativePosition(), f.getRelativeQuaternion()])
                )
                info = f.info()
                shape = info.get("shape")
                size = _round_list(f.getSize(), 5) if shape is not None else None
                contact = int(info.get("contact", 0)) if info.get("contact") is not None else 0
                joint = info.get("joint")
                frames_data.append(
                    {
                        "name": f.name,
                        "parent": parent_name,
                        "joint": str(joint) if joint is not None else None,
                        "shape": str(shape) if shape is not None else None,
                        "size": size,
                        "contact": contact,
                        "pose": _canonical_pose(pose, 5),
                    }
                )
        finally:
            if prev_q is not None:
                C.setJointState(prev_q)

        payload["joint_names"] = joint_names
        payload["frames"] = frames_data
        summary["joint_names"] = joint_names
        summary["frame_count"] = len(frames_data)
        summary["frame_names_sha256"] = _sha256_bytes(
            _canonical_json_bytes([f["name"] for f in frames_data])
        )

    return {
        "sha256": _sha256_bytes(_canonical_json_bytes(payload)),
        "summary": summary,
    }


def diff_scene_fingerprints(expected: Dict[str, Any], actual: Dict[str, Any]) -> str:
    """Return a concise human-readable summary of fingerprint differences."""
    exp_sum = expected.get("summary", {})
    act_sum = actual.get("summary", {})
    diffs = []
    for key in ("robots", "robot_idx", "joint_names", "frame_count", "frame_names_sha256", "limits_sha256"):
        if exp_sum.get(key) != act_sum.get(key):
            diffs.append(f"{key}: expected {exp_sum.get(key)!r}, got {act_sum.get(key)!r}")
    if not diffs:
        diffs.append("frame poses, shapes, sizes, or contact flags changed (same frame names and joint order)")
    return "; ".join(diffs)


def _serialize_mode_logic(env: BaseProblem) -> Dict[str, Any]:
    if isinstance(env, SequenceMixin):
        return {
            "type": "sequence",
            "sequence": [int(x) for x in env.sequence],
        }
    if isinstance(env, DependencyGraphMixin):
        deps = {
            str(node): sorted(str(d) for d in dep_set)
            for node, dep_set in env.graph.dependencies.items()
        }
        return {
            "type": "dependency_graph",
            "dependencies": deps,
        }
    if isinstance(env, UnorderedButAssignedMixin):
        return {
            "type": "unordered_assigned",
            "per_robot_tasks": [[int(t) for t in row] for row in env.per_robot_tasks],
            "task_dependencies": {
                str(int(k)): [int(v) for v in vs]
                for k, vs in getattr(env, "task_dependencies", {}).items()
            },
            "terminal_task": int(env.terminal_task),
        }
    if isinstance(env, FreeMixin):
        return {
            "type": "free",
            "task_groups": [
                [[int(a), int(b)] for a, b in group] for group in env.task_groups
            ],
            "task_dependencies": {
                str(int(k)): [int(v) for v in vs]
                for k, vs in getattr(env, "task_dependencies", {}).items()
            },
            "terminal_task": int(env.terminal_task),
        }
    raise TypeError(
        f"Unsupported mode-logic mixin on {type(env).__name__}; expected one of "
        "SequenceMixin, DependencyGraphMixin, UnorderedButAssignedMixin, FreeMixin"
    )


def _hydrate_mode_logic(env: BaseProblem, mode_logic: Dict[str, Any]) -> None:
    kind = mode_logic["type"]
    if kind == "sequence":
        if not isinstance(env, SequenceMixin):
            raise TypeError(f"Snapshot expects SequenceMixin, got {type(env).__name__}")
        env.sequence = [int(x) for x in mode_logic["sequence"]]
    elif kind == "dependency_graph":
        if not isinstance(env, DependencyGraphMixin):
            raise TypeError(f"Snapshot expects DependencyGraphMixin, got {type(env).__name__}")
        graph = DependencyGraph()
        for node in mode_logic["dependencies"]:
            graph.add_node(node)
        for node, deps in mode_logic["dependencies"].items():
            for dep in deps:
                graph.add_dependency(node, dep)
        env.graph = graph
    elif kind == "unordered_assigned":
        if not isinstance(env, UnorderedButAssignedMixin):
            raise TypeError(f"Snapshot expects UnorderedButAssignedMixin, got {type(env).__name__}")
        env.per_robot_tasks = [[int(t) for t in row] for row in mode_logic["per_robot_tasks"]]
        env.task_dependencies = {
            int(k): [int(v) for v in vs]
            for k, vs in mode_logic.get("task_dependencies", {}).items()
        }
        env.terminal_task = int(mode_logic["terminal_task"])
    elif kind == "free":
        if not isinstance(env, FreeMixin):
            raise TypeError(f"Snapshot expects FreeMixin, got {type(env).__name__}")
        env.task_groups = [
            [(int(a), int(b)) for a, b in group] for group in mode_logic["task_groups"]
        ]
        env.task_dependencies = {
            int(k): [int(v) for v in vs]
            for k, vs in mode_logic.get("task_dependencies", {}).items()
        }
        env.terminal_task = int(mode_logic["terminal_task"])
    else:
        raise ValueError(f"Unsupported mode_logic type: {kind!r}")

    fn = getattr(env, "get_valid_next_task_combinations", None)
    if fn is not None and hasattr(fn, "cache_clear"):
        fn.cache_clear()


def _serialize_spec(spec: Optional[ProblemSpec]) -> Optional[Dict[str, Any]]:
    if spec is None:
        return None
    return {
        f.name: getattr(spec, f.name).value
        for f in dataclasses.fields(ProblemSpec)
    }


def _deserialize_spec(data: Optional[Dict[str, Any]]) -> Optional[ProblemSpec]:
    if data is None:
        return None
    return ProblemSpec(
        **{f.name: f.type(data[f.name]) for f in dataclasses.fields(ProblemSpec)}
    )


def _serialize_task(task: Task) -> Dict[str, Any]:
    sed = task.side_effect_data
    return {
        "name": task.name,
        "robots": list(task.robots),
        "goal": serialize_goal(task.goal),
        "type": task.type,
        "frames": list(task.frames) if task.frames is not None else None,
        "side_effect": task.side_effect,
        "side_effect_data": np.asarray(sed, dtype=float).tolist() if sed is not None else None,
        "constraints": [serialize_constraint(c) for c in (task.constraints or [])],
    }


def _deserialize_task(data: Dict[str, Any]) -> Task:
    sed = data.get("side_effect_data")
    return Task(
        name=data["name"],
        robots=list(data["robots"]),
        goal=deserialize_goal(data["goal"]),
        type=data.get("type"),
        frames=list(data["frames"]) if data.get("frames") is not None else None,
        side_effect=data.get("side_effect"),
        side_effect_data=np.asarray(sed, dtype=float) if sed is not None else None,
        constraints=[deserialize_constraint(c) for c in data.get("constraints", [])],
    )


def _json_safe_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in kwargs.items():
        if isinstance(v, Path):
            out[k] = str(v)
        elif isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (np.integer, np.floating)):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def snapshot_to_dict(
    env: BaseProblem,
    *,
    env_name: Optional[str] = None,
    env_kwargs: Optional[Dict[str, Any]] = None,
    instance_seed: Optional[int] = None,
    layout: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Serialize a constructed environment's tasks, goals, constraints, and fingerprint."""
    resolved_name = env_name if env_name is not None else getattr(env, "_registry_name", None)
    if resolved_name is None:
        raise ValueError(
            "env_name must be provided for environments not constructed via get_env_by_name()"
        )
    resolved_kwargs = (
        env_kwargs
        if env_kwargs is not None
        else getattr(env, "_registry_kwargs", {})
    )
    resolved_seed = (
        int(instance_seed)
        if instance_seed is not None
        else int(getattr(env, "_instance_seed", 0))
    )

    backend = detect_backend(env)
    source_backend = getattr(env, "_source_backend", backend)
    if backend == "comotion" and resolved_name.startswith("rai."):
        source_backend = "rai"

    safe_pose_raw = getattr(env, "safe_pose", None)
    safe_pose = (
        {r: np.asarray(v, dtype=float).tolist() for r, v in safe_pose_raw.items()}
        if isinstance(safe_pose_raw, dict)
        else None
    )
    exclusions_raw = getattr(env, "collision_exclusions", None)
    exclusions = (
        sorted([sorted(list(pair)) for pair in exclusions_raw])
        if exclusions_raw
        else None
    )

    robot_idx_raw = getattr(env, "robot_idx", None)
    robot_idx = (
        {r: [int(i) for i in robot_idx_raw[r]] for r in env.robots if r in robot_idx_raw}
        if robot_idx_raw is not None
        else None
    )

    cost_data = serialize_cost(env.cost) if getattr(env, "cost", None) is not None else None

    scene_fp = getattr(env, "_source_scene_fingerprint", None)
    if scene_fp is None:
        scene_fp = compute_scene_fingerprint(env)

    return {
        "format": SNAPSHOT_FORMAT,
        "env_name": resolved_name,
        "env_kwargs": _json_safe_kwargs(dict(resolved_kwargs)),
        "instance_seed": resolved_seed,
        "source_backend": source_backend,
        "preferred_backend": backend,
        "scene_fingerprint": scene_fp,
        "robots": list(env.robots),
        "robot_idx": robot_idx,
        "start": np.asarray(env.start_pos.state(), dtype=float).tolist(),
        "limits": np.asarray(env.limits, dtype=float).tolist(),
        "collision_resolution": float(env.collision_resolution),
        "collision_tolerance": float(env.collision_tolerance),
        "manipulating_env": bool(getattr(env, "manipulating_env", False)),
        "spec": _serialize_spec(getattr(env, "spec", None)),
        "safe_pose": safe_pose,
        "collision_exclusions": exclusions,
        "cost": cost_data,
        "constraints": [
            serialize_constraint(c) for c in (getattr(env, "constraints", None) or [])
        ],
        "tasks": [_serialize_task(t) for t in env.tasks],
        "mode_logic": _serialize_mode_logic(env),
        "layout": layout if layout is not None else getattr(env, "_scene_layout", None),
        "provenance": collect_provenance(include_native=False),
    }


def save_snapshot(
    env: BaseProblem,
    path: str | Path,
    *,
    env_name: Optional[str] = None,
    env_kwargs: Optional[Dict[str, Any]] = None,
    instance_seed: Optional[int] = None,
    layout: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write a problem snapshot JSON atomically to ``path``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = snapshot_to_dict(
        env,
        env_name=env_name,
        env_kwargs=env_kwargs,
        instance_seed=instance_seed,
        layout=layout,
    )
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(out)
    return out


def hydrate_env(
    env: BaseProblem,
    snapshot: Dict[str, Any],
    *,
    allow_scene_drift: bool = False,
    validate: bool = True,
) -> BaseProblem:
    """Verify scene fingerprint and apply snapshot tasks/goals/constraints/mode-logic onto ``env``."""
    if snapshot.get("format") != SNAPSHOT_FORMAT:
        raise ValueError(
            f"Unsupported snapshot format {snapshot.get('format')!r} (expected {SNAPSHOT_FORMAT!r})"
        )

    expected_fp = snapshot.get("scene_fingerprint")
    if expected_fp is not None:
        actual_fp = compute_scene_fingerprint(env)
        if actual_fp["sha256"] != expected_fp["sha256"]:
            diff = diff_scene_fingerprints(expected_fp, actual_fp)
            msg = (
                f"Scene fingerprint mismatch for {snapshot.get('env_name')!r}: {diff}. "
                f"(expected {expected_fp['sha256'][:12]}, got {actual_fp['sha256'][:12]})"
            )
            if allow_scene_drift:
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
            else:
                raise SceneDriftError(msg)

    if list(env.robots) != list(snapshot["robots"]):
        raise ValueError(f"Robot list mismatch: {env.robots!r} vs {snapshot['robots']!r}")

    start_arr = np.asarray(snapshot["start"], dtype=float)
    env.limits = np.asarray(snapshot["limits"], dtype=float)
    env.start_pos = env.start_pos.from_flat(start_arr)
    if hasattr(env, "C") and hasattr(env.C, "setJointState"):
        env.C.setJointState(start_arr)
        if hasattr(env, "C_base") and hasattr(env.C_base, "setJointState"):
            env.C_base.setJointState(start_arr)
        if hasattr(env, "C_orig") and hasattr(env.C_orig, "setJointState"):
            env.C_orig.setJointState(start_arr)
        if hasattr(env, "C_cache") and isinstance(env.C_cache, dict):
            env.C_cache.clear()
        if hasattr(env, "_last_fk_C"):
            env._last_fk_C = None
        if hasattr(env, "_frame_chain_cache") and isinstance(env._frame_chain_cache, dict):
            env._frame_chain_cache.clear()

    env.collision_resolution = float(snapshot["collision_resolution"])
    env.collision_tolerance = float(snapshot["collision_tolerance"])
    env.manipulating_env = bool(snapshot.get("manipulating_env", False))

    if snapshot.get("spec") is not None:
        env.spec = _deserialize_spec(snapshot["spec"])
    if snapshot.get("safe_pose") is not None:
        env.safe_pose = {
            r: np.asarray(v, dtype=float) for r, v in snapshot["safe_pose"].items()
        }
    if snapshot.get("collision_exclusions") is not None:
        env.collision_exclusions = frozenset(
            frozenset(pair) for pair in snapshot["collision_exclusions"]
        )

    env.constraints = [
        deserialize_constraint(c) for c in snapshot.get("constraints", [])
    ]
    env.tasks = [_deserialize_task(t) for t in snapshot["tasks"]]

    if snapshot.get("cost") is not None:
        env.cost = make_cost(env, snapshot["cost"])

    _hydrate_mode_logic(env, snapshot["mode_logic"])
    BaseModeLogic.__init__(env)
    if hasattr(env, "prev_mode"):
        env.prev_mode = env.start_mode
    if hasattr(env, "_make_uniform_sampler"):
        env._uniform_sampler = env._make_uniform_sampler()

    env._registry_name = snapshot["env_name"]
    env._registry_kwargs = copy.deepcopy(snapshot.get("env_kwargs", {}))
    env._instance_seed = int(snapshot.get("instance_seed", 0))
    env._source_backend = snapshot.get("source_backend", detect_backend(env))
    env._snapshot_scene_hash = expected_fp["sha256"] if expected_fp else None

    if validate:
        report = validate_snapshot_feasibility(env)
        if not report["ok"]:
            raise ValueError(
                f"Hydrated snapshot failed feasibility validation: {report['errors']}"
            )
    return env


def _accepts_kwarg(factory, kwarg: str) -> bool:
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return False
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD or p.name == kwarg:
            return True
    return False


def _has_any_constraints(env: BaseProblem) -> bool:
    if getattr(env, "constraints", None):
        return True
    return any(bool(t.constraints) for t in getattr(env, "tasks", ()))


def convert_env_backend(env: BaseProblem, backend: str) -> BaseProblem:
    """Convert an environment to the requested collision backend.

    For unconstrained sequence/dependency-graph RAI problems, produces a standalone
    converted environment (``to_comotion`` / ``to_mujoco``). For constrained or
    unordered/free RAI problems, attaches the requested collision checker via
    ``env.set_collision_backend(backend)`` so RAI continues evaluating constraints
    while CoMotion/MuJoCo accelerates collision queries.
    """
    current = detect_backend(env)
    if backend == current:
        return env
    is_rai_source = ".problems.rai." in type(env).__module__ or hasattr(env, "C")
    if is_rai_source and backend == "rai" and hasattr(env, "set_collision_backend"):
        env.set_collision_backend("rai")
        return env
    if is_rai_source and backend in ("comotion", "mujoco"):
        use_checker = (
            _has_any_constraints(env)
            or not isinstance(env, (SequenceMixin, DependencyGraphMixin))
        )
        if use_checker and hasattr(env, "set_collision_backend"):
            env.set_collision_backend(backend)
            return env
        if backend == "comotion":
            from .comotion.from_rai import to_comotion

            converted = to_comotion(env)
        else:
            from .mujoco.from_rai import to_mujoco

            converted = to_mujoco(env)
    elif current == "mujoco" and backend == "rai":
        from .rai.from_mujoco import to_rai

        converted = to_rai(env)
    elif current == "mujoco" and backend == "comotion":
        from .comotion.from_mujoco import to_comotion_from_mujoco

        converted = to_comotion_from_mujoco(env)
    else:
        raise ValueError(f"Unsupported backend conversion: {current!r} -> {backend!r}")

    source_fp = getattr(env, "_source_scene_fingerprint", None)
    if source_fp is None:
        source_fp = compute_scene_fingerprint(env)
    for attr in ("_registry_name", "_registry_kwargs", "_instance_seed", "_source_backend", "_snapshot_path"):
        if hasattr(env, attr):
            setattr(converted, attr, getattr(env, attr))
    converted._source_scene_fingerprint = source_fp
    return converted


def load_snapshot(
    path: str | Path,
    *,
    backend: Optional[str] = None,
    allow_scene_drift: bool = False,
    validate: bool = True,
) -> BaseProblem:
    """Load a frozen snapshot JSON, reconstruct & verify its scene, hydrate, and optionally convert backend."""
    from .core.registry import REGISTRY, _load_optional_backend, _OPTIONAL_BACKENDS, get_env_by_name

    snap_path = Path(path)
    snapshot = json.loads(snap_path.read_text())
    if snapshot.get("format") != SNAPSHOT_FORMAT:
        raise ValueError(
            f"Unsupported snapshot format {snapshot.get('format')!r} in {snap_path}"
        )

    env_name = snapshot["env_name"]
    env_kwargs = dict(snapshot.get("env_kwargs", {}))
    instance_seed = int(snapshot.get("instance_seed", 0))

    prefix = env_name.partition(".")[0]
    if env_name not in REGISTRY and prefix in _OPTIONAL_BACKENDS:
        _load_optional_backend(prefix, required=True)
    factory = REGISTRY.get(env_name)
    if factory is not None:
        if _accepts_kwarg(factory, "skip_ik") and "skip_ik" not in env_kwargs:
            env_kwargs["skip_ik"] = True
        if (
            snapshot.get("layout") is not None
            and _accepts_kwarg(factory, "layout")
            and "layout" not in env_kwargs
        ):
            env_kwargs["layout"] = snapshot["layout"]

    env = get_env_by_name(env_name, instance_seed=instance_seed, **env_kwargs)
    hydrate_env(env, snapshot, allow_scene_drift=allow_scene_drift, validate=validate)
    env._snapshot_path = str(snap_path.resolve())

    target_backend = backend if backend is not None else snapshot.get("preferred_backend")
    if target_backend is not None and target_backend != detect_backend(env):
        env = convert_env_backend(env, target_backend)
        if validate:
            report = validate_snapshot_feasibility(env)
            if not report["ok"]:
                raise ValueError(
                    f"Converted {target_backend!r} snapshot failed validation: {report['errors']}"
                )
    return env


def validate_snapshot_feasibility(env: BaseProblem) -> Dict[str, Any]:
    """Check start configuration, constraints, and goal bounds on a hydrated environment."""
    errors: List[str] = []
    q0 = np.asarray(env.start_pos.state(), dtype=float)
    lo, hi = np.asarray(env.limits[0], dtype=float), np.asarray(env.limits[1], dtype=float)
    if not np.all(np.isfinite(q0)):
        errors.append("start_pos contains non-finite values")
    elif np.any(q0 < lo - 1e-8) or np.any(q0 > hi + 1e-8):
        errors.append("start_pos is outside joint limits")

    if not env.is_collision_free(env.start_pos, env.start_mode):
        errors.append("start_pos is in collision in start_mode")

    provider = ConstraintProvider(env)
    start_cs = provider.for_mode(env.start_mode)
    if start_cs.constraints and not start_cs.satisfied(env.start_pos):
        errors.append("start_pos violates start_mode constraints")

    robot_idx = getattr(env, "robot_idx", None)
    if robot_idx is not None:
        for t in env.tasks:
            indices = np.concatenate([robot_idx[r] for r in t.robots])
            t_lo, t_hi = lo[indices], hi[indices]
            goal = t.goal
            if isinstance(goal, SingleGoal):
                pts = [np.asarray(goal.goal, dtype=float)]
            elif isinstance(goal, GoalSet):
                pts = [np.asarray(g, dtype=float) for g in goal.goals]
            elif isinstance(goal, ConditionalGoal):
                pts = [np.asarray(g, dtype=float) for g in goal.goals]
            elif isinstance(goal, GoalRegion):
                lim = np.asarray(goal.limits, dtype=float)
                if lim.shape != (2, len(indices)):
                    errors.append(f"task {t.name!r}: GoalRegion shape {lim.shape} mismatch")
                elif np.any(lim[0] > lim[1] + 1e-8):
                    errors.append(f"task {t.name!r}: GoalRegion lower > upper")
                continue
            else:
                continue
            for idx_g, g in enumerate(pts):
                if g.shape != (len(indices),) or not np.all(np.isfinite(g)):
                    errors.append(f"task {t.name!r}: invalid goal[{idx_g}] shape/values")
                elif np.any(g < t_lo - 1e-8) or np.any(g > t_hi + 1e-8):
                    errors.append(f"task {t.name!r}: goal[{idx_g}] outside joint limits")

    return {"ok": len(errors) == 0, "errors": errors}


def validate_path(env: BaseProblem, path) -> Dict[str, Any]:
    """Validate collisions, joint limits, transitions, terminal goal, and path constraints."""
    audit: Dict[str, Any] = {
        "states": [],
        "edges": [],
        "bounds": [],
        "transitions": [],
        "constraints": [],
        "constraint_edges": [],
        "terminal": False,
    }
    if not path:
        return audit

    lo = np.asarray(env.limits[0], dtype=float)
    hi = np.asarray(env.limits[1], dtype=float)
    provider = ConstraintProvider(env)

    for i, state in enumerate(path):
        q = np.asarray(state.q.state(), dtype=float)
        if np.any(q < lo - 1e-8) or np.any(q > hi + 1e-8):
            audit["bounds"].append(i)
        if not env.is_collision_free(state.q, state.mode):
            audit["states"].append(i)
        cs = provider.for_mode(state.mode)
        if cs.constraints and not cs.satisfied(state.q):
            audit["constraints"].append(i)

    for i, (left, right) in enumerate(zip(path, path[1:])):
        if left.mode != right.mode:
            if not env.is_collision_free(left.q, right.mode):
                audit["states"].append(i)
            if not env.is_transition(left.q, left.mode):
                audit["transitions"].append(i)
            cs_next = provider.for_mode(right.mode)
            if cs_next.constraints and not cs_next.satisfied(left.q):
                audit["constraints"].append(i)
        if not env.is_edge_collision_free(left.q, right.q, right.mode):
            audit["edges"].append(i)
        cs_edge = provider.for_mode(right.mode)
        if cs_edge.constraints and not cs_edge.edge_satisfied(left.q, right.q):
            audit["constraint_edges"].append(i)

    audit["terminal"] = bool(env.done(path[-1].q, path[-1].mode))
    return audit


def _backend_native_hashes() -> Dict[str, Dict[str, str]]:
    result: Dict[str, Dict[str, str]] = {}
    for pkg in ("robotic", "comotion", "mujoco"):
        spec = importlib.util.find_spec(pkg)
        if spec is None or spec.origin is None:
            continue
        base = Path(spec.origin).parent
        so_files = sorted(p for p in base.rglob("*.so") if p.is_file())
        if so_files:
            result[pkg] = {str(p.relative_to(base)): file_sha256(p) for p in so_files}
    return result


def collect_provenance(
    *,
    env: Optional[BaseProblem] = None,
    snapshot_path: Optional[str | Path] = None,
    include_native: bool = True,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Collect lightweight experiment provenance metadata (git, versions, native hashes)."""
    repo_root = Path(__file__).resolve().parents[3]
    git_commit = None
    git_dirty = None
    try:
        git_commit = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        git_dirty = bool(status)
    except Exception:
        pass

    prov: Dict[str, Any] = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    if include_native:
        prov["native_backends"] = _backend_native_hashes()
    if env is not None:
        prov["env_name"] = getattr(env, "_registry_name", None)
        prov["instance_seed"] = getattr(env, "_instance_seed", None)
        prov["backend"] = detect_backend(env)
        prov["scene_hash"] = compute_scene_fingerprint(env)["sha256"]
    if snapshot_path is not None:
        sp = Path(snapshot_path)
        prov["snapshot_path"] = str(sp.resolve())
        if sp.exists():
            prov["snapshot_sha256"] = file_sha256(sp)
    if extra:
        prov.update(extra)
    return prov
