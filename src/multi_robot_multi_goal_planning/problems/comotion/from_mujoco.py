"""Export primitive MuJoCo planning environments directly to independent CoMotion environments."""

from __future__ import annotations

import copy
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from multi_robot_multi_goal_planning.problems.planning_env import (
    BaseModeLogic,
    BaseProblem,
    DependencyGraphMixin,
    DynamicsType,
    SequenceMixin,
)
from multi_robot_multi_goal_planning.problems.costs.joint_space import JointSpaceLength
from multi_robot_multi_goal_planning.problems.core.goals import (
    ConditionalGoal,
    GoalSet,
    SingleGoal,
)
from multi_robot_multi_goal_planning.problems.comotion.scene import CoMotionScene
from multi_robot_multi_goal_planning.problems.comotion.converted_env import (
    ConvertedDependencyEnvironment,
    ConvertedPrimitiveEnvironment,
    ConvertedSequenceEnvironment,
)
from multi_robot_multi_goal_planning.problems.rai.from_mujoco import _collision_pairs


def _quat_from_matrix(R: np.ndarray) -> list[float]:
    return np.roll(Rotation.from_matrix(R).as_quat(), 1).tolist()


def _rot_from_quat(q: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(np.roll(q, -1)).as_matrix()


def _compose_pose(p_a, q_a, p_b, q_b):
    Ra = _rot_from_quat(q_a)
    Rb = _rot_from_quat(q_b)
    p = np.asarray(p_a, dtype=float) + Ra @ np.asarray(p_b, dtype=float)
    q = _quat_from_matrix(Ra @ Rb)
    return [*p.tolist(), *q]


def export_mujoco_scene(source) -> dict:
    """Export a primitive-geometry MuJoCo planning environment to a CoMotion Scene dict.

    All active collision geoms must be primitives (sphere, capsule, box, cylinder);
    visual-only meshes and disabled collision geoms are skipped. MuJoCo's static
    pair masks and body exclusions are preserved via ``excluded_pairs``.
    """
    model = source.model
    metadata = source.get_conversion_metadata()
    if model.nflex or model.nplugin:
        raise NotImplementedError("Flex and plugin MuJoCo models are not supported")

    data = mujoco.MjData(model)
    data.qpos[:] = source.data.qpos
    data.mocap_pos[:] = source.data.mocap_pos
    data.mocap_quat[:] = source.data.mocap_quat
    data.qpos[source._all_robot_idx] = source.start_pos.state()
    mujoco.mj_kinematics(model, data)

    # Identify active robot joints and map MuJoCo joint id -> coordinate index
    joint_to_coord: dict[int, int] = {}
    joint_names: list[str | None] = [None] * len(source.start_pos.state())
    frame_robot: dict[str, int] = {}
    for r_idx, robot in enumerate(source.robots):
        for coord_idx, jname in zip(source.robot_idx[robot], source.robot_joints[robot]):
            jid = model.joint(jname).id
            jtype = int(model.jnt_type[jid])
            if jtype not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                raise NotImplementedError(f"Unsupported active joint type for {jname}")
            joint_to_coord[jid] = int(coord_idx)
            joint_names[int(coord_idx)] = jname

    if any(n is None for n in joint_names):
        raise ValueError("Robot coordinates do not partition the configuration")

    movable = sorted(metadata.get("attachments", {}).keys())
    movable_set = set(movable)

    frame_names: list[str] = []
    parents: list[int] = []
    poses: list[list[float]] = []
    has_joint: list[bool] = []
    contacts: list[int] = []
    joints: list[list | None] = [None] * len(joint_names)

    def add_frame(name: str, parent_idx: int, pose: list[float], *, is_joint: bool = False, contact: int = 0) -> int:
        idx = len(frame_names)
        frame_names.append(name)
        parents.append(parent_idx)
        poses.append([float(v) for v in pose])
        has_joint.append(bool(is_joint))
        contacts.append(int(contact))
        return idx

    body_frame: dict[int, int] = {}
    body_frame[0] = add_frame("world", -1, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])

    # Map every MuJoCo body -> CoMotion frame tree (preserving exact joint axes & pivots)
    for b in range(1, model.nbody):
        bname = model.body(b).name or f"__mj_body_{b}"
        parent_b = int(model.body_parentid[b])
        parent_f = body_frame[parent_b]
        j_ids = list(range(model.body_jntadr[b], model.body_jntadr[b] + model.body_jntnum[b]))
        is_floating = any(int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE) for j in j_ids)
        if is_floating or model.body_mocapid[b] >= 0:
            if any(j in joint_to_coord for j in j_ids):
                raise NotImplementedError(f"Active floating body {bname!r} is not supported")
            pose = [*data.xpos[b].tolist(), *data.xquat[b].tolist()]
            body_frame[b] = add_frame(bname, 0, pose, is_joint=(bname in movable_set))
            continue

        # Body's nominal local frame relative to its parent
        cur_f = add_frame(
            f"__mj_origin_{b}",
            parent_f,
            [*model.body_pos[b].tolist(), *model.body_quat[b].tolist()],
        )
        # Apply joints on this body (active robot joints or frozen passive joints like fingers)
        active_here = [j for j in j_ids if j in joint_to_coord]
        passive_here = [j for j in j_ids if j not in joint_to_coord]

        if not active_here and not passive_here:
            body_frame[b] = add_frame(bname, cur_f, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
            continue

        for j in passive_here:
            jtype = int(model.jnt_type[j])
            qval = float(data.qpos[model.jnt_qposadr[j]])
            jpos = model.jnt_pos[j]
            jaxis = model.jnt_axis[j]
            if jtype == int(mujoco.mjtJoint.mjJNT_SLIDE):
                p = (jaxis * qval).tolist()
                cur_f = add_frame(f"__mj_passive_{j}", cur_f, [*p, 1.0, 0.0, 0.0, 0.0])
            elif jtype == int(mujoco.mjtJoint.mjJNT_HINGE):
                R = Rotation.from_rotvec(jaxis * qval).as_matrix()
                p = (jpos - R @ jpos).tolist()
                cur_f = add_frame(f"__mj_passive_{j}", cur_f, [*p, *_quat_from_matrix(R)])
            else:
                raise NotImplementedError(f"Unsupported passive joint type on body {bname!r}")

        for j in active_here:
            coord_idx = joint_to_coord[j]
            jtype = int(model.jnt_type[j])
            jpos = model.jnt_pos[j]
            jaxis = model.jnt_axis[j]
            # Joint frame at pivot jpos; child offset -jpos restores body frame origin
            if np.linalg.norm(jpos) > 1e-12:
                cur_f = add_frame(f"__mj_jpos_{j}", cur_f, [*jpos.tolist(), 1.0, 0.0, 0.0, 0.0])
            jframe_name = f"__mj_joint_{j}"
            cur_f = add_frame(jframe_name, cur_f, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], is_joint=True)
            cm_jkind = 0 if jtype == int(mujoco.mjtJoint.mjJNT_HINGE) else 1
            joints[coord_idx] = [cur_f, cm_jkind, *np.asarray(jaxis, dtype=float).tolist()]
            # Map frame_robot to the owning robot index
            for r_idx, robot in enumerate(source.robots):
                if coord_idx in source.robot_idx[robot]:
                    frame_robot[jframe_name] = r_idx
                    break
            if np.linalg.norm(jpos) > 1e-12:
                cur_f = add_frame(f"__mj_jneg_{j}", cur_f, [*( -jpos).tolist(), 1.0, 0.0, 0.0, 0.0])

        body_frame[b] = add_frame(bname, cur_f, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])

    # Export sites (needed as attachment parents such as panda1/grasp_tcp)
    for s in range(model.nsite):
        sname = model.site(s).name
        if not sname:
            continue
        sb = int(model.site_bodyid[s])
        pose = [*model.site_pos[s].tolist(), *model.site_quat[s].tolist()]
        add_frame(sname, body_frame[sb], pose)

    # Export active collision geoms (primitives only)
    valid_pairs = _collision_pairs(model)
    active_geoms = sorted({g for pair in valid_pairs for g in pair})
    geom_to_shape: dict[int, int] = {}
    shape_frames: list[int] = []
    kinds: list[int] = []
    sizes: list[list[float]] = []

    for g in active_geoms:
        gtype = int(model.geom_type[g])
        gsize = model.geom_size[g]
        gname = model.geom(g).name or f"__mj_geom_{g}"
        if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            cm_kind, dims = 0, [float(gsize[0]), 0.0, 0.0]
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            cm_kind, dims = 1, [float(gsize[0]), float(gsize[1]), 0.0]
        elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            cm_kind, dims = 2, [float(gsize[0]), float(gsize[1]), float(gsize[2])]
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            cm_kind, dims = 3, [float(gsize[0]), float(gsize[1]), 0.0]
        else:
            raise NotImplementedError(
                f"Geom {gname!r} has non-primitive type {mujoco.mjtGeom(gtype).name}; "
                "use geometry='panda_spheres' or 'primitives' for CoMotion export"
            )
        gb = int(model.geom_bodyid[g])
        gpose = [*model.geom_pos[g].tolist(), *model.geom_quat[g].tolist()]
        sf = add_frame(f"__mj_shape_{g}_{gname}", body_frame[gb], gpose, contact=1)
        geom_to_shape[g] = len(shape_frames)
        shape_frames.append(sf)
        kinds.append(cm_kind)
        sizes.append(dims)

    # Compute exact static excluded_pairs from MuJoCo's valid_pairs complement
    excluded_pairs: list[list[int]] = []
    n_shapes = len(active_geoms)
    for i in range(n_shapes):
        ga = active_geoms[i]
        for j in range(i + 1, n_shapes):
            gb = active_geoms[j]
            pair = (ga, gb) if ga < gb else (gb, ga)
            if pair not in valid_pairs:
                excluded_pairs.append([i, j])

    # Also apply any static robot-object attachment exclusions if fingers/hand can touch held block
    # (for standard 5cm cubes at finger_joint=0.035 there is >11mm clearance, so we only exclude
    # if a robot's grasping geoms are explicitly excluded in metadata? Note: static excluded_pairs
    # would disable hand-block collision even when NOT held, so we do NOT statically exclude them!)

    actions = [
        dict(
            type=t.type,
            frames=list(t.frames or []),
            indices=np.concatenate([source.robot_idx[r] for r in t.robots]).tolist(),
            side_effect=t.side_effect,
            side_effect_data=(
                None if t.side_effect_data is None else np.asarray(t.side_effect_data).tolist()
            ),
        )
        for t in source.tasks
    ]

    if any(j is None for j in joints):
        raise RuntimeError("Not all active robot joints were exported")

    return dict(
        frame_names=frame_names,
        joint_names=joint_names,
        parents=parents,
        poses=poses,
        joints=joints,
        shape_frames=shape_frames,
        kinds=kinds,
        sizes=sizes,
        limits=np.asarray(source.limits).T.tolist(),
        movable=movable,
        robot_names=list(source.robots),
        frame_robot=frame_robot,
        start_q=source.start_pos.state().tolist(),
        tolerance=float(source.collision_tolerance),
        has_joint=has_joint,
        contacts=contacts,
        actions=actions,
        excluded_pairs=excluded_pairs,
    )


def to_comotion_from_mujoco(source):
    """Convert a primitive-geometry MuJoCo planning environment to a CoMotion environment."""
    if getattr(source, "constraints", []) or any(t.constraints for t in source.tasks):
        raise NotImplementedError("Path constraints are not exported to CoMotion")
    if source.spec.dynamics != DynamicsType.GEOMETRIC:
        raise NotImplementedError("Only geometric problems are converted to CoMotion")
    if type(source.cost) is not JointSpaceLength:
        raise NotImplementedError("Only joint-space costs are exported to CoMotion")
    if any(type(t.goal) not in (SingleGoal, GoalSet, ConditionalGoal) for t in source.tasks):
        raise NotImplementedError("Only SingleGoal / GoalSet / ConditionalGoal tasks are exported to CoMotion")

    definition = export_mujoco_scene(source)
    if isinstance(source, SequenceMixin):
        cls = ConvertedSequenceEnvironment
    elif isinstance(source, DependencyGraphMixin):
        cls = ConvertedDependencyEnvironment
    else:
        raise NotImplementedError("Only sequence/dependency-graph mode logic is supported")

    env = cls.__new__(cls)
    env.scene = CoMotionScene(definition)
    for name in (
        "robots",
        "robot_idx",
        "robot_dims",
        "robot_joints",
        "limits",
        "start_pos",
        "tasks",
        "spec",
        "cost",
        "collision_resolution",
        "collision_tolerance",
        "manipulating_env",
        "sequence",
        "graph",
        "safe_pose",
    ):
        if hasattr(source, name):
            setattr(env, name, copy.deepcopy(getattr(source, name)))
    env.constraints = []
    BaseProblem.__init__(env)
    BaseModeLogic.__init__(env)
    return env
