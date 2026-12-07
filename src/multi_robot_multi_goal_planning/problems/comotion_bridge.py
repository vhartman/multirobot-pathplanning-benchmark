"""Native SIMD CoMotion collision checking bridge for skill environments.

Ported and extended from dev/main's problems/comotion/{from_rai,scene}.py:
- Supports simultaneous multi-task transitions (needed for concurrent skills in
  DependencyGraph environments).
- Supports partial-robot batched queries (`batch_valid(..., robots=...)`) for
  fast inactive-roadmap & MDP collision-mask construction.
- Supports `sharp_boxes=True` to export rounded `ssBox` cubes (e.g. stacking
  environments) as sharp `box` primitives cleanly.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
import numpy as np

_JOINTS = {
    **{f"hinge{a}": [(0, i)] for i, a in enumerate("XYZ")},
    **{f"trans{a}": [(1, i)] for i, a in enumerate("XYZ")},
    "transXY": [(1, 0), (1, 1)],
    "trans3": [(1, 0), (1, 1), (1, 2)],
    "transXYPhi": [(1, 0), (1, 1), (0, 2)],
    "phiTransXY": [(0, 2), (1, 0), (1, 1)],
}


def export_rai_scene(source, *, sharp_boxes: bool = False):
    """Export a rai_env's collision geometry and mode actions to a CoMotion definition."""
    import robotic as ry

    C = ry.Config()
    C.addConfigurationCopy(source.C_base)
    names = list(C.getJointNames())
    for robot in source.robots:
        coordinates = [
            name
            for joint in source.robot_joints[robot]
            for name in names
            if name == joint or name.startswith(joint + ":")
        ]
        if [names[int(i)] for i in source.robot_idx[robot]] != coordinates:
            raise NotImplementedError("Configuration and RAI joint orders differ")
    active_frames = {name.split(":")[0] for name in names}

    def frozen_joint(frame):
        seen = set()
        while frame.name not in seen:
            seen.add(frame.name)
            if frame.name in active_frames:
                return False
            info = frame.info()
            if not info.get("mimic"):
                return info.get("joint_active") is False
            frame = C.getFrame(info["mimic"])
        return False

    C.setJointState(np.zeros(len(names)))
    frames = C.getFrames()
    frame_names = [f.name for f in frames]
    index = {name: i for i, name in enumerate(frame_names)}
    parents, poses, has_joint, contacts = [], [], [], []
    joints = [None] * len(names)
    shape_frames, kinds, sizes = [], [], []
    movable = sorted(
        {
            t.frames[1]
            for t in source.tasks
            if t.type not in (None, "goto") and t.frames and len(t.frames) > 1
        }
    )

    for f in frames:
        info = f.info()
        parent = f.getParent()
        parents.append(-1 if parent is None else index[parent.name])
        poses.append(
            [*f.getPosition(), *f.getQuaternion()]
            if parent is None
            else [*f.getRelativePosition(), *f.getRelativeQuaternion()]
        )
        has_joint.append(info.get("joint") is not None)
        contacts.append(int(info.get("contact", 0)))
        kind = info.get("joint")
        if f.name in movable and kind not in (None, "rigid"):
            raise NotImplementedError("Manipulated roots must be rigid objects")
        if kind not in (None, "rigid") and not frozen_joint(f):
            if (
                kind not in _JOINTS
                or info.get("mimic")
                or info.get("joint_scale", info.get("scale", 1.0)) != 1.0
            ):
                raise NotImplementedError(f"{f.name}: unsupported joint {info}")
            axes = _JOINTS[kind]
            for k, (typ, axis) in enumerate(axes):
                name = f.name if len(axes) == 1 else f"{f.name}:{k}"
                if name not in names:
                    raise NotImplementedError(f"Inactive or coupled joint {name}")
                joints[names.index(name)] = [index[f.name], typ, *np.eye(3)[axis]]
        if not contacts[-1] and f.name not in movable:
            continue
        shape = info.get("shape")
        size = np.asarray(f.getSize())
        if shape in (None, "none", "marker"):
            continue
        if shape == "sphere":
            typ, dims = 0, [float(size[-1]), 0.0, 0.0]
        elif shape in ("capsule", "cylinder"):
            typ, dims = (1 if shape == "capsule" else 3), [
                float(size[-1]),
                float(size[-2] / 2.0),
                0.0,
            ]
        elif shape == "box" or (shape == "ssBox" and (size[-1] == 0 or sharp_boxes)):
            typ, dims = 2, (size[:3] / 2.0).tolist()
        elif shape == "mesh":
            raise NotImplementedError(
                f"{f.name}: CoMotion does not support collision meshes"
            )
        elif shape == "ssBox":
            raise NotImplementedError(
                f"{f.name}: rounded ssBox requires sharp_boxes=True"
            )
        else:
            raise NotImplementedError(f"{f.name}: unsupported collision shape {shape}")
        shape_frames.append(index[f.name])
        kinds.append(typ)
        sizes.append(dims)

    if any(j is None for j in joints):
        raise NotImplementedError("Not all active coordinates could be exported")

    actions = []
    for t in source.tasks:
        se_data = getattr(t, "side_effect_data", None)
        actions.append(
            dict(
                type=t.type,
                frames=list(t.frames or []),
                indices=np.concatenate(
                    [source.robot_idx[r] for r in t.robots]
                ).tolist(),
                side_effect=getattr(t, "side_effect", None),
                side_effect_data=(
                    None if se_data is None else np.asarray(se_data).tolist()
                ),
            )
        )

    lims = np.asarray(source.limits, dtype=np.float64)

    definition = dict(
        frame_names=frame_names,
        joint_names=names,
        parents=parents,
        poses=poses,
        joints=joints,
        shape_frames=shape_frames,
        kinds=kinds,
        sizes=sizes,
        limits=lims.T.tolist(),
        movable=movable,
        robot_names=list(source.robots),
        frame_robot={
            j.split(":")[0]: i
            for i, r in enumerate(source.robots)
            for j in source.robot_joints[r]
        },
        start_q=source.start_pos.state().tolist(),
        tolerance=float(source.collision_tolerance),
        has_joint=has_joint,
        contacts=contacts,
        actions=actions,
    )
    shape_index = {frame_names[f]: i for i, f in enumerate(shape_frames)}
    excluded = []
    for pair in getattr(source, "collision_exclusions", ()):
        if len(pair) != 2 or not set(pair).issubset(shape_index):
            raise ValueError(f"Unknown collision shape in excluded pair: {pair}")
        excluded.append(sorted(shape_index[n] for n in pair))
    definition["excluded_pairs"] = sorted(excluded)
    return definition


class CoMotionScene:
    """Wrapper around comotion.Scene with multi-task transition & batch robot queries."""

    def __init__(self, definition, *, implementation="generic"):
        from comotion import Scene

        if not np.isfinite(definition["tolerance"]) or definition["tolerance"] < 0:
            raise ValueError("Invalid collision tolerance")
        self.edge_packing = "binary"
        self.edge_early_exit = True
        self.implementation = implementation
        self.definition = definition
        self.frame_names = definition["frame_names"]
        self.frame_index = {name: i for i, name in enumerate(self.frame_names)}
        self.joint_names = definition["joint_names"]
        self.robot_names = definition["robot_names"]
        self._robot_index = {name: i for i, name in enumerate(self.robot_names)}
        self._empty_group = []
        self.movable = definition["movable"]
        self.actions = definition["actions"]
        self.tolerance = float(definition["tolerance"])
        self.kernel = Scene(definition, implementation=implementation)
        self._state_valid = self.kernel.state_valid
        self._batch_valid = self.kernel.batch_valid
        self._edge_valid = self.kernel.edge_valid
        self._batch_edge_valid = self.kernel.batch_edge_valid
        self._initial = self.kernel.initial()
        self._handle = self._initial
        self._mode = None
        self._mode_cache = OrderedDict()
        self._last_q = np.asarray(definition["start_q"], dtype=np.float64)
        self._last_q_edge = None
        self._dim = len(self._last_q)
        self.stats = dict(queries=0, mode_updates=0)

    def __deepcopy__(self, memo):
        result = type(self)(
            copy.deepcopy(self.definition, memo), implementation=self.implementation
        )
        memo[id(self)] = result
        result.edge_packing = self.edge_packing
        result.edge_early_exit = self.edge_early_exit
        if self._mode is not None:
            result.set_mode(copy.deepcopy(self._mode, memo))
        return result

    def _apply_task_transition(self, handle, task_id, entry_q):
        action = self.actions[task_id]
        parent = obj = -1
        effect = 0
        appear = []
        if action["type"] not in (None, "goto"):
            if not action["frames"] or len(action["frames"]) < 2:
                return handle
            parent, obj = (self.frame_index[n] for n in action["frames"][:2])
            if self.frame_names[obj] not in self.movable:
                raise NotImplementedError("Unknown manipulated object")
            if action["side_effect"] == "make_appear":
                effect, appear = 1, action["side_effect_data"]
            elif action["side_effect"] == "remove":
                effect = 2
            elif action["side_effect"] is not None:
                raise NotImplementedError("Unsupported manipulation side effect")
        elif action["side_effect"] is not None:
            raise NotImplementedError("Unsupported side effect on non-manipulation task")
        self.stats["mode_updates"] += 1
        return self.kernel.transition(
            handle, action["indices"], entry_q, obj, parent, effect, appear
        )

    def _transition(self, previous, mode):
        changed = sorted(
            {
                a
                for a, b in zip(mode.prev_mode.task_ids, mode.task_ids)
                if a != b
            }
        )
        if not changed:
            return previous
        entry_q = mode.entry_configuration.state()
        handle = previous
        for tid in changed:
            handle = self._apply_task_transition(handle, tid, entry_q)
        return handle

    def set_mode(self, mode):
        if mode is self._mode:
            return
        if mode is None or not self.actions:
            self._mode = mode
            return
        missing, ancestor = [], mode
        while ancestor is not None and id(ancestor) not in self._mode_cache:
            missing.append(ancestor)
            ancestor = ancestor.prev_mode
        handle = (
            self._initial if ancestor is None else self._mode_cache[id(ancestor)][1]
        )
        for node in reversed(missing):
            if node.prev_mode is not None:
                handle = self._transition(handle, node)
            self._mode_cache[id(node)] = (node, handle)
            if len(self._mode_cache) > 512:
                self._mode_cache.popitem(last=False)
        self._handle, self._mode = handle, mode

    def _group_ids(self, robots):
        if robots is None:
            return self._empty_group
        if isinstance(robots, str):
            return [self._robot_index[robots]]
        return [self._robot_index[r] for r in robots]

    def valid(self, q=None, mode=None, tolerance=None, *, set_mode=True, robots=None):
        if set_mode and mode is not self._mode:
            self.set_mode(mode)
        if q is None:
            q_arr = self._last_q
        else:
            raw = q.state() if hasattr(q, "state") else q
            q_arr = (
                raw
                if (isinstance(raw, np.ndarray) and raw.dtype == np.float64)
                else np.asarray(raw, dtype=np.float64)
            )
        group = self._group_ids(robots)
        if robots is not None and not group:
            return True
        self._last_q = q_arr
        self.stats["queries"] += 1
        return self._state_valid(
            q_arr,
            self._handle,
            group,
            self.tolerance if tolerance is None else tolerance,
        )

    def edge_valid(
        self, start, end, mode, n, begin, limit, endpoints, tolerance=None
    ):
        if mode is not self._mode:
            self.set_mode(mode)
        valid, last, checked = self._edge_valid(
            start,
            end,
            self._handle,
            n,
            begin,
            limit,
            endpoints,
            self.tolerance if tolerance is None else tolerance,
            self.edge_packing,
            self.edge_early_exit,
        )
        self.stats["queries"] += checked
        return valid

    def batch_valid(self, qs, mode=None, tolerance=None, *, robots=None):
        if mode is not self._mode:
            self.set_mode(mode)
        if isinstance(qs, np.ndarray):
            arr = (
                np.ascontiguousarray(qs, dtype=np.float64)
                if qs.dtype != np.float64 or not qs.flags["C_CONTIGUOUS"]
                else qs
            )
        else:
            arr = np.asarray(
                [q.state() if hasattr(q, "state") else q for q in qs],
                dtype=np.float64,
            )
        if arr.size == 0:
            return np.empty(0, dtype=bool)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        group = self._group_ids(robots)
        if robots is not None and not group:
            return np.ones(len(arr), dtype=bool)
        self.stats["queries"] += len(arr)
        return self._batch_valid(
            arr,
            self._handle,
            group,
            True,
            self.tolerance if tolerance is None else tolerance,
        )

    def batch_edge_valid(
        self, starts, ends, mode, counts, *, include_endpoints=False, tolerance=None
    ):
        if mode is not self._mode:
            self.set_mode(mode)
        if len(counts) == 0:
            return np.empty(0, dtype=bool)
        s_arr = np.ascontiguousarray(starts, dtype=np.float64)
        e_arr = np.ascontiguousarray(ends, dtype=np.float64)
        c_arr = np.ascontiguousarray(counts, dtype=np.int32)
        self.stats["queries"] += int(np.sum(c_arr))
        return self._batch_edge_valid(
            s_arr,
            e_arr,
            self._handle,
            c_arr,
            include_endpoints,
            self.tolerance if tolerance is None else tolerance,
            self.edge_packing,
        )
