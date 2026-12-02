import robotic as ry
import numpy as np

from typing import List, Optional
from numpy.typing import NDArray

from .config import get_robot_joints
from ..planning_env import (
    BaseProblem,
    Mode,
    State,
    Task,
    ProblemSpec,
    AgentType,
    GoalType,
    ConstraintType,
    DynamicsType,
    ManipulationType,
    DependencyType,
    SafePoseType,
)
from ..core.configuration import Configuration, NpConfiguration, config_dist, compute_linf_dist_1d

from ..planning_env import generate_binary_search_indices

import time

import os
import sys
from contextlib import contextmanager
from functools import wraps
import copy

DEVNULL = os.open(os.devnull, os.O_WRONLY)


def close_devnull():
    """Closes the global /dev/null file descriptor."""
    global DEVNULL
    if DEVNULL is not None:
        os.close(DEVNULL)
        DEVNULL = None


@contextmanager
def silence_output():
    """
    Context manager to silence all output (stdout and stderr) using a persistent /dev/null.
    """
    # Backup original file descriptors
    stdout_fd = sys.stdout.fileno()
    stderr_fd = sys.stderr.fileno()
    saved_stdout_fd = os.dup(stdout_fd)
    saved_stderr_fd = os.dup(stderr_fd)

    # Redirect stdout and stderr to the persistent /dev/null
    os.dup2(DEVNULL, stdout_fd)
    os.dup2(DEVNULL, stderr_fd)

    try:
        yield
    finally:
        # Restore original file descriptors
        os.dup2(saved_stdout_fd, stdout_fd)
        os.dup2(saved_stderr_fd, stderr_fd)
        os.close(saved_stdout_fd)
        os.close(saved_stderr_fd)


# Decorator version
def silence_function(func):
    """
    Decorator to silence all output from a function.
    """

    def wrapper(*args, **kwargs):
        with silence_output():
            return func(*args, **kwargs)

    return wrapper


class FilterManager:
    def __init__(self, filter_func):
        self.filter_func = filter_func
        self.read_fd = None
        self.write_fd = None
        self.saved_stdout_fd = None
        self.saved_stderr_fd = None

    def start(self):
        if self.read_fd is None or self.write_fd is None:
            self.read_fd, self.write_fd = os.pipe()
        self.saved_stdout_fd = os.dup(sys.stdout.fileno())
        self.saved_stderr_fd = os.dup(sys.stderr.fileno())
        os.dup2(self.write_fd, sys.stdout.fileno())
        os.dup2(self.write_fd, sys.stderr.fileno())

    def stop(self):
        if self.saved_stdout_fd is None or self.saved_stderr_fd is None:
            return  # Avoid double stopping
        os.dup2(self.saved_stdout_fd, sys.stdout.fileno())
        os.dup2(self.saved_stderr_fd, sys.stderr.fileno())
        os.close(self.saved_stdout_fd)
        os.close(self.saved_stderr_fd)
        self.saved_stdout_fd = None
        self.saved_stderr_fd = None

        if self.write_fd is not None:
            os.close(self.write_fd)
            self.write_fd = None

        # Read from the pipe and apply the filter
        if self.read_fd is not None:
            with os.fdopen(self.read_fd, "r") as pipe:
                for line in pipe:
                    if self.filter_func(line):
                        sys.stdout.write(line)
                        sys.stdout.flush()
            self.read_fd = None


# Decorator version
def reusable_filter_output(filter_func):
    """
    Decorator to filter output using a reusable FilterManager.
    """
    manager = FilterManager(filter_func)

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            manager.start()
            try:
                return func(*args, **kwargs)
            finally:
                manager.stop()

        return wrapper

    return decorator


@contextmanager
def fast_capture_and_filter_output(filter_func):
    """
    Captures and filters output directly from file descriptors, bypassing os.fdopen.
    """
    # Backup original file descriptors
    stdout_fd = sys.stdout.fileno()
    stderr_fd = sys.stderr.fileno()
    saved_stdout_fd = os.dup(stdout_fd)
    saved_stderr_fd = os.dup(stderr_fd)

    # Create a pipe for capturing output
    read_fd, write_fd = os.pipe()

    # Redirect stdout and stderr to the write end of the pipe
    os.dup2(write_fd, stdout_fd)
    os.dup2(write_fd, stderr_fd)

    try:
        yield
    finally:
        # Close the write end to signal EOF
        os.close(write_fd)

        # Restore original file descriptors
        os.dup2(saved_stdout_fd, stdout_fd)
        os.dup2(saved_stderr_fd, stderr_fd)
        os.close(saved_stdout_fd)
        os.close(saved_stderr_fd)

        # Read directly from the pipe and filter the output
        while True:
            chunk = os.read(read_fd, 4096)  # Read in chunks
            if not chunk:
                break
            for line in chunk.decode().splitlines():
                if filter_func(line):
                    sys.stdout.write(line + "\n")
                    sys.stdout.flush()

        os.close(read_fd)


def filter_output(filter_func):
    """
    Decorator that filters output based on the provided function
    """

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            with fast_capture_and_filter_output(filter_func):
                return func(*args, **kwargs)

        return wrapper

    return decorator


def hide_pair_collision(line):
    """Filter out lines containing 'debug'"""
    return "pairCollision.cpp:libccd:" not in line


def get_joint_limits(C: ry.Config) -> NDArray:
    """Lower and upper joint limits, shape (2, n), in C.getJointNames() order.

    Multi-dof joints are read from their frame's own limit list
    [lo_0, hi_0, lo_1, hi_1, ...]: from robotic 0.2.7 on, C.getJointLimits()
    returns those joints' limits reshaped row-wise, so for transXY / transXYPhi
    joints its rows are not lower and upper bounds (0.2.2 is correct;
    0.2.9 also renames Frame.info() to asDict()).
    """
    names = C.getJointNames()  # first: rai builds its joint index lazily
    limits = np.asarray(C.getJointLimits(), dtype=float).copy()
    i = 0
    while i < len(names):
        frame = names[i].split(":")[0]
        j = i + 1
        while j < len(names) and ":" in names[j] and names[j].split(":")[0] == frame:
            j += 1
        if j - i > 1:
            f = C.getFrame(frame)
            own = (f.info() if hasattr(f, "info") else f.asDict()).get("limits")
            if own is not None and len(own) >= 2 * (j - i):
                limits[:, i:j] = np.asarray(own[: 2 * (j - i)], dtype=float).reshape(j - i, 2).T
        i = j
    return limits


def get_joint_indices(C: ry.Config, prefix: str) -> List[int]:
    all_joints_weird = C.getJointNames()

    indices = []
    for idx, j in enumerate(all_joints_weird):
        if prefix in j:
            indices.append(idx)

    return indices


def get_robot_state(C: ry.Config, robot_prefix: str) -> NDArray:
    idx = get_joint_indices(C, robot_prefix)
    q = C.getJointState()[idx]

    return q


# def delete_visual_only_frames(C):
#     C_coll = ry.Config()
#     C_coll.addConfigurationCopy(C)

#     collidable_pairs = C_coll.getCollidablePairs()
#     collidable_objects = set()
#     for pair in collidable_pairs:
#         collidable_objects.add(pair)

#     # go through all frames, and delete the ones that are only visual
#     # that is, the frames that do not have a child, and are not
#     # contact frames
#     for f in C_coll.getFrames():
#         if hasattr(f, 'info'):
#             info = f.info()
#             if "shape" in info and info["shape"] == "mesh":
#                 C_coll.delFrame(f.name)
#         # else:
#         #     if f.name not in collidable_objects:
#         #         C_coll.delFrame(f.name)

#     return C_coll


def delete_visual_only_frames(C):
    C_coll = ry.Config()
    C_coll.addConfigurationCopy(C)

    def visual_only(f):
        info = f.info()
        return info.get("shape") == "mesh" and not info.get("contact")

    # delFrame ORPHANS children (parent=None), so a mesh may be removed only if nothing that
    # survives hangs off it. Keep every non-(visual-only) frame -- collision shapes incl.
    # collision MESHES, joints, markers -- and all of their ancestors; delete the rest of the
    # pure-visual mesh subtrees.
    keep = set()
    for f in C_coll.getFrames():
        if not visual_only(f):
            g = f
            while g is not None and g.name not in keep:
                keep.add(g.name)
                g = g.getParent()

    for f in list(C_coll.getFrames()):
        if visual_only(f) and f.name not in keep:
            C_coll.delFrame(f.name)

    return C_coll


# def set_robot_active(C: ry.Config, robot_prefix: str) -> None:
#     robot_joints = get_robot_joints(C, robot_prefix)
#     C.selectJoints(robot_joints)


class rai_env(BaseProblem):
    supports_partial_collision_checks = True
    _last_fk_C = None
    _last_fk_q = None
    _collision_checker = None

    def frame_positions(self, frame_names):
        """Return private forward kinematics for robot-fixed workspace frames."""
        from multi_robot_multi_goal_planning.problems.rai.forward_kinematics import RaiFramePositions
        return RaiFramePositions(self, frame_names)

    # robot things
    C: ry.Config
    limits: NDArray

    # sequence things
    sequence: List[int]
    tasks: List[Task]
    start_mode: Mode

    # misc
    collision_tolerance: float
    collision_resolution: float

    def __init__(self, delete_visual_only=True):
        super().__init__()

        self.robot_idx = {}
        self.robot_dims = {}
        self.robot_joints = {}

        for r in self.robots:
            self.robot_joints[r] = get_robot_joints(self.C, r)
            self.robot_idx[r] = get_joint_indices(self.C, r)
            self.robot_dims[r] = len(get_joint_indices(self.C, r))

        self.start_pos = NpConfiguration.from_list(
            [get_robot_state(self.C, r) for r in self.robots]
        )

        self._uniform_sampler = self._make_uniform_sampler()

        self.manipulating_env = False

        self.limits = get_joint_limits(self.C)

        self.collision_tolerance = 0.01
        self.collision_resolution = 0.01

        self.cost_metric = "euclidean"
        self.cost_reduction = "max"

        self.C_cache = {}

        self.C.view_recopyMeshes()

        self.C_orig = ry.Config()
        self.C_orig.addConfigurationCopy(self.C)

        if delete_visual_only:
            C_coll = delete_visual_only_frames(self.C)

            self.C.clear()
            self.C.addConfigurationCopy(C_coll)

        self.C_base = ry.Config()
        self.C_base.addConfigurationCopy(self.C)

        self.spec = ProblemSpec(
            agent_type=AgentType.MULTI_AGENT,
            constraints=ConstraintType.UNCONSTRAINED,
            manipulation=ManipulationType.MANIPULATION,
            dependency=DependencyType.FULLY_ORDERED,
            dynamics=DynamicsType.GEOMETRIC,
            goals=GoalType.MULTI_GOAL,
            home_pose=SafePoseType.HAS_NO_SAFE_HOME_POSE,
        )

    def _set_default_safe_pose(self):
        self.spec.home_pose = SafePoseType.HAS_SAFE_HOME_POSE
        q = self.C.getJointState()
        self.safe_pose = {
            r: np.array(q[self.robot_idx[r]]) for r in self.robots
        }

    def __deepcopy__(self, memo):
        if getattr(self, "_collision_checker", None) is not None:
            raise NotImplementedError("Disable the collision bridge before copying an environment")

        # Save the C attribute
        C = self.C
        C_base = self.C_base
        C_orig = self.C_orig

        # Temporarily remove C to allow deepcopy of other attributes
        self.C = None
        self.C_base = None
        self.C_orig = None

        self._uniform_sampler = None

        # Create a deep copy of self without C
        new_env = copy.deepcopy(super(), memo)

        new_env._uniform_sampler = self._make_uniform_sampler()
        self._uniform_sampler = self._make_uniform_sampler()

        # Restore C in both objects
        self.C = C
        new_env.C = ry.Config()
        new_env.C.addConfigurationCopy(self.C)

        self.C_base = C_base
        new_env.C_base = ry.Config()
        new_env.C_base.addConfigurationCopy(self.C_base)

        self.C_orig = C_orig
        new_env.C_orig = ry.Config()
        new_env.C_orig.addConfigurationCopy(self.C_orig)

        return new_env

    def _make_uniform_sampler(self, batch_size=1000):
        while True:
            batch = np.random.uniform(
                low=self.limits[0, :],
                high=self.limits[1, :],
                size=(batch_size, self.limits.shape[1]),
            )
            for i in range(batch_size):
                yield self.start_pos.from_flat(batch[i])

    def sample_config_uniform_in_limits(self) -> NpConfiguration:
        return next(self._uniform_sampler)

    # def sample_config_uniform_in_limits_old(self) -> NpConfiguration:
    #     rnd = np.random.uniform(low=self.limits[0, :], high=self.limits[1, :])
    #     q = self.start_pos.from_flat(rnd)

    #     return q

    def sample_goal_configuration(self, mode, task):
        goals_to_sample = task.robots
        goal_sample = task.goal.sample(mode)

        q = []
        for i in range(len(self.robots)):
            r = self.robots[i]
            if r in goals_to_sample:
                offset = 0
                for _, task_robot in enumerate(task.robots):
                    if task_robot == r:
                        q.append(
                            goal_sample[offset : offset + self.robot_dims[task_robot]]
                        )
                        break
                    offset += self.robot_dims[task_robot]
            else:  # uniform sample
                lims = self.limits[:, self.robot_idx[r]]
                if lims[0, 0] < lims[1, 0]:
                    qr = (
                        np.random.rand(self.robot_dims[r]) * (lims[1, :] - lims[0, :])
                        + lims[0, :]
                    )
                else:
                    qr = np.random.rand(self.robot_dims[r]) * 6 - 3

                q.append(qr)

        q = NpConfiguration.from_list(q)

        return q



    def get_kinematic_chain(self, mode: Optional[Mode], frame_name: str):
        """Extract and cache a collapsed KinematicChain from root to frame_name."""
        checker = getattr(self, "_collision_checker", None)
        if checker is not None and hasattr(checker, "get_kinematic_chain"):
            return checker.get_kinematic_chain(mode, frame_name)
        return self._extract_rai_kinematic_chain(mode, frame_name)

    def _extract_rai_kinematic_chain(self, mode: Optional[Mode], frame_name: str):
        from ..core.kinematics import KinematicChain, quat_wxyz_to_R
        from ..fast_constraints import _eval_chain_pose

        _ELEM_JOINTS = {
            "hingeX": ((0, 0),),
            "hingeY": ((0, 1),),
            "hingeZ": ((0, 2),),
            "transX": ((1, 0),),
            "transY": ((1, 1),),
            "transZ": ((1, 2),),
            "transXY": ((1, 0), (1, 1)),
            "trans3": ((1, 0), (1, 1), (1, 2)),
            "transXYPhi": ((1, 0), (1, 1), (0, 2)),
            "phiTransXY": ((0, 2), (1, 0), (1, 1)),
        }

        C = getattr(self, "C", None)
        if C is None or not hasattr(C, "getFrame") or not hasattr(C, "getJointNames"):
            return None
        if mode is not None and mode is not self.prev_mode:
            self.set_to_mode(mode)
        C = self.C
        cache = getattr(self, "_compiled_chain_cache", None)
        if cache is None:
            cache = {}
            self._compiled_chain_cache = cache
        key = (id(C), frame_name)
        hit = cache.get(key)
        if hit is not None and hit[0] is C:  # (the entry keeps C alive, so its id is not reused for another config)
            return hit[1]

        frame = C.getFrame(frame_name)
        if frame is None:
            cache[key] = (C, None)
            return None

        jnames = list(C.getJointNames())
        jidx = {jn: i for i, jn in enumerate(jnames)}
        active_frame_names = {jn.split(":")[0] for jn in jnames}

        anc = []
        cur = frame
        while cur is not None:
            anc.append(cur)
            cur = cur.getParent()
        anc.reverse()

        for node in anc:
            info = node.info()
            jt = info.get("joint")
            if jt in (None, "rigid"):
                continue
            if node.name in active_frame_names:
                if (
                    jt not in _ELEM_JOINTS
                    or info.get("mimic")
                    or info.get("joint_scale", info.get("scale", 1.0)) != 1.0
                ):
                    cache[key] = (C, None)
                    return None
            elif info.get("mimic"):
                cache[key] = (C, None)
                return None

        q_save = np.asarray(C.getJointState(), dtype=np.float64).copy()
        C.setJointState(np.zeros_like(q_save))
        self._last_fk_C = None

        pre_t_list, pre_R_list = [], []
        q_idx_list, jkind_list, jaxis_list = [], [], []
        t_acc = np.zeros(3, dtype=np.float64)
        R_acc = np.eye(3, dtype=np.float64)
        for node in anc:
            if node.getParent() is None:
                tp = np.asarray(node.getPosition(), dtype=np.float64)
                Rp = quat_wxyz_to_R(node.getQuaternion())
            else:
                tp = np.asarray(node.getRelativePosition(), dtype=np.float64)
                Rp = quat_wxyz_to_R(node.getRelativeQuaternion())
            t_acc = t_acc + R_acc @ tp
            R_acc = R_acc @ Rp

            if node.name in active_frame_names:
                jt = node.info().get("joint")
                if jt and jt != "rigid":
                    axes = _ELEM_JOINTS[jt]
                    for k, (kind, ax) in enumerate(axes):
                        nm = node.name if len(axes) == 1 else f"{node.name}:{k}"
                        if nm not in jidx:
                            C.setJointState(q_save)
                            cache[key] = (C, None)
                            return None
                        pre_t_list.append(t_acc.copy())
                        pre_R_list.append(R_acc.copy())
                        q_idx_list.append(jidx[nm])
                        jkind_list.append(kind)
                        jaxis_list.append(ax)
                        t_acc = np.zeros(3, dtype=np.float64)
                        R_acc = np.eye(3, dtype=np.float64)

        post_t = t_acc.copy()
        post_R = R_acc.copy()

        C.setJointState(q_save)
        p_rai = np.asarray(frame.getPosition(), dtype=np.float64)
        R_rai = np.asarray(frame.getRotationMatrix(), dtype=np.float64)

        K = len(q_idx_list)
        pre_t = np.array(pre_t_list, dtype=np.float64).reshape(K, 3)
        pre_R = np.array(pre_R_list, dtype=np.float64).reshape(K, 3, 3)
        q_idx = np.array(q_idx_list, dtype=np.int64)
        jkind = np.array(jkind_list, dtype=np.int64)
        jaxis = np.array(jaxis_list, dtype=np.int64)

        p_chk = np.empty(3, dtype=np.float64)
        R_chk = np.empty((3, 3), dtype=np.float64)
        _eval_chain_pose(q_save, pre_t, pre_R, q_idx, jkind, jaxis, 0, K, post_t, post_R, p_chk, R_chk)
        if np.max(np.abs(p_rai - p_chk)) > 1e-9 or np.max(np.abs(R_rai - R_chk)) > 1e-9:
            cache[key] = (C, None)
            return None

        chain = KinematicChain(pre_t, pre_R, q_idx, jkind, jaxis, post_t, post_R)
        cache[key] = (C, chain)
        return chain

    def set_joint_state_cached(
        self, q_vec: NDArray, mode: Optional[Mode] = None
    ) -> None:
        """Set mode and joint state on self.C, skipping redundant FK if unchanged."""
        if mode is not None and mode is not self.prev_mode:
            self.set_to_mode(mode)
        last_q = self._last_fk_q
        if (
            self._last_fk_C is self.C
            and last_q is not None
            and last_q.shape == q_vec.shape
            and (q_vec is last_q or q_vec.tobytes() == last_q.tobytes())
        ):
            return
        self.C.setJointState(q_vec)
        self._last_fk_C = self.C
        if last_q is None or last_q.shape != q_vec.shape:
            self._last_fk_q = np.array(q_vec, dtype=float, copy=True)
        else:
            np.copyto(last_q, q_vec)

    def show_config(self, q: Configuration, blocking: bool = True):
        self._last_fk_C = None
        self.C.setJointState(q.state())
        self.C.view(blocking)

    def show(self, blocking: bool = True):
        # self.C.view_close()
        self.C.view(blocking)

    @property
    def has_fast_batch_collision(self) -> bool:
        checker = getattr(self, "_collision_checker", None)
        return checker is not None and hasattr(checker, "batch_valid")

    def batch_is_collision_free(
        self,
        qs,
        mode: Optional[Mode] = None,
        collision_tolerance: Optional[float] = None,
    ) -> NDArray:
        checker = getattr(self, "_collision_checker", None)
        if checker is not None and hasattr(checker, "batch_valid"):
            return checker.batch_valid(qs, mode, collision_tolerance)
        if isinstance(qs, np.ndarray):
            return np.array(
                [self.is_collision_free_np(q, mode, collision_tolerance, set_mode=(i == 0))
                 for i, q in enumerate(qs)],
                dtype=bool,
            )
        return np.array(
            [self.is_collision_free(q, mode, collision_tolerance) for q in qs],
            dtype=bool,
        )

    def batch_is_edge_collision_free(
        self,
        edges,
        *,
        include_endpoints: bool = False,
        resolution: float | None = None,
        tolerance: float | None = None,
    ) -> NDArray:
        if not edges:
            return np.empty(0, dtype=bool)
        resolution = self.collision_resolution if resolution is None else resolution
        checker = getattr(self, "_collision_checker", None)
        if checker is not None and hasattr(checker, "batch_edge_valid"):
            if not np.isfinite(resolution) or resolution <= 0:
                raise ValueError("Invalid collision resolution")
            free = np.empty(len(edges), dtype=bool)
            dim = checker._dim
            inv_res = 1.0 / resolution
            begin = 0
            while begin < len(edges):
                mode = edges[begin][2]
                end = begin + 1
                while end < len(edges) and edges[end][2] is mode:
                    end += 1
                count = end - begin
                starts = np.empty((count, dim), dtype=np.float64)
                ends = np.empty((count, dim), dtype=np.float64)
                counts = np.empty(count, dtype=np.int32)
                for k, (a_cfg, b_cfg, _) in enumerate(edges[begin:end]):
                    a = a_cfg.q if type(a_cfg) is NpConfiguration else (a_cfg.state() if hasattr(a_cfg, "state") else np.asarray(a_cfg, dtype=np.float64))
                    b = b_cfg.q if type(b_cfg) is NpConfiguration else (b_cfg.state() if hasattr(b_cfg, "state") else np.asarray(b_cfg, dtype=np.float64))
                    starts[k] = a
                    ends[k] = b
                    n = int(compute_linf_dist_1d(a, b) * inv_res) + 1
                    counts[k] = 2 if n < 2 else n
                free[begin:end] = checker.batch_edge_valid(
                    starts, ends, mode, counts,
                    include_endpoints=include_endpoints,
                    tolerance=tolerance,
                )
                begin = end
            return free
        return np.array(
            [
                self.is_edge_collision_free(
                    a, b, m,
                    resolution=resolution,
                    tolerance=tolerance,
                    include_endpoints=include_endpoints,
                )
                for a, b, m in edges
            ],
            dtype=bool,
        )

    def set_collision_backend(self, backend="rai", *, plain_boxes=False):
        """Select RAI, MuJoCo, or CoMotion for collision queries.

        RAI still evaluates task constraints and their Jacobians. Re-select the
        backend after changing geometry or task actions. CoMotion requires
        supported primitives in the source; it never approximates geometry.
        plain_boxes applies only to the MuJoCo bridge.
        """
        if backend == "rai":
            self._collision_checker = None
        elif backend == "mujoco":
            from ..mujoco.rai_scene import RaiMujocoScene
            checker = RaiMujocoScene(self, plain_boxes=plain_boxes)
            self._collision_checker = checker
        elif backend == "comotion":
            if plain_boxes:
                raise ValueError("Define sharp boxes in the source scene before exporting to CoMotion")
            from ..comotion.from_rai import export_rai_scene
            from ..comotion.scene import CoMotionScene
            self._collision_checker = CoMotionScene(export_rai_scene(self))
        else:
            raise ValueError("Collision backend must be 'rai', 'mujoco', or 'comotion'")
        return getattr(self, "_collision_checker", None)

    def _collision_free_with_exclusions(self, tolerance):
        """Check the current configuration, omitting explicit shape pairs."""
        self.C.computeCollisions()
        penetration = 0.0
        for first, second, distance in self.C.getCollisions():
            if distance < 0 and frozenset((first, second)) not in self.collision_exclusions:
                penetration -= distance
                if penetration > tolerance:
                    return False
        return True

    # Environment functions: collision checking
    # @filter_output(hide_pair_collision)
    # @silence_function
    # @reusable_filter_output(hide_pair_collision)
    def is_collision_free(
        self,
        q: Optional[Configuration],
        m: Optional[Mode],
        collision_tolerance: Optional[float] = None,
    ) -> bool:
        checker = getattr(self, "_collision_checker", None)
        if checker is not None:
            return checker.valid(q, m, collision_tolerance)

        if collision_tolerance is None:
            collision_tolerance = self.collision_tolerance

        # print(q)
        # self.C.setJointState(q)

        if q is not None:
            if m is not None:
                self.set_to_mode(m)
            if getattr(self, "_last_fk_C", None) is self.C:
                self.set_joint_state_cached(q.state(), None)
            else:
                self.C.setJointState(q.state())

        # self.C.view()

        if getattr(self, "collision_exclusions", None):
            return self._collision_free_with_exclusions(collision_tolerance)

        binary_collision_free = self.C.getCollisionFree()
        if binary_collision_free:
            return True

        col = self.C.getCollisionsTotalPenetration()
        # print(col)
        # colls = self.C.getCollisions()
        # for c in colls:
        #     if c[2] < 0:
        #         print(c)
        # print()

        # self.C.view(False)
        if col > collision_tolerance:
            # self.C.view(False)
            return False

        return True

    def is_collision_free_np(
        self,
        q: Optional[NDArray],
        m: Optional[Mode],
        collision_tolerance: Optional[float] = None,
        set_mode: bool = True,
    ) -> bool:
        checker = getattr(self, "_collision_checker", None)
        if checker is not None:
            return checker.valid(q, m, collision_tolerance, set_mode=set_mode)

        if collision_tolerance is None:
            collision_tolerance = self.collision_tolerance

        # print(q)
        # self.C.setJointState(q)

        if q is not None:
            if set_mode:
                self.set_to_mode(m)
            self.C.setJointState(q)
            self._last_fk_C = None

        # self.C.view()

        # self.C.computeCollisions()

        if getattr(self, "collision_exclusions", None):
            return self._collision_free_with_exclusions(collision_tolerance)

        binary_collision_free = self.C.getCollisionFree()
        if binary_collision_free:
            return True

        col = self.C.getCollisionsTotalPenetration()
        # print(col)
        # self.C.view(False)
        if col > collision_tolerance:
            # self.C.view(False)
            # print(m)
            return False

        # print(col)
        # colls = self.C.getCollisions()
        # for c in colls:
        #     if c[2] < 0:
        #         print(c)
        # print()

        return True

    def is_collision_free_for_robot(
        self,
        r: List[str] | str,
        q: NDArray,
        m: Mode | None = None,
        collision_tolerance: float | None = None,
        set_mode: bool = True,
    ) -> bool:
        """Check selected robots and their attachments against each other and the world.

        Other movable robots (including their attachments) are ignored. This is
        a necessary-condition check, not a full configuration collision check.
        """
        checker = getattr(self, "_collision_checker", None)
        if checker is not None:
            return checker.valid(q, m, collision_tolerance, set_mode=set_mode, robots=r)

        if collision_tolerance is None:
            collision_tolerance = self.collision_tolerance
        selected = {r} if isinstance(r, str) else set(r)
        if not selected.issubset(self.robots):
            raise ValueError("Unknown robot in partial collision query")
        if set_mode:
            self.set_to_mode(m)
        if getattr(self, "_last_fk_C", None) is self.C:
            self.set_joint_state_cached(q, None)
        else:
            self.C.setJointState(q)
        self.C.computeCollisions()
        if self.C.getCollisionFree():
            return True
        if self.C.getCollisionsTotalPenetration() <= collision_tolerance:
            return True

        robot_by_frame = {joint: robot for robot, joints in self.robot_joints.items() for joint in joints}

        def get_robot_from_frame(frame_name):
            uncached_frames = []
            frame = self.C.getFrame(frame_name)
            while frame is not None and frame.name not in robot_by_frame:
                uncached_frames.append(frame.name)
                frame = frame.getParent()
            robot = robot_by_frame.get(frame.name) if frame is not None else None
            for frame_name in uncached_frames:
                robot_by_frame[frame_name] = robot
            return robot

        penetration = 0.0
        excluded = getattr(self, "collision_exclusions", ())
        for first, second, distance in self.C.getCollisions():
            if excluded and frozenset((first, second)) in excluded:
                continue
            if distance >= 0:
                continue
            first_robot, second_robot = get_robot_from_frame(first), get_robot_from_frame(second)
            if ((first_robot in selected or second_robot in selected)
                    and (first_robot is None or first_robot in selected)
                    and (second_robot is None or second_robot in selected)):
                penetration -= distance
                if penetration > collision_tolerance:
                    return False
        return True

    # @silence_function
    def is_edge_collision_free(
        self,
        q1: Configuration,
        q2: Configuration,
        m: Mode,
        resolution: float | None = None,
        tolerance: float | None = None,
        include_endpoints: bool = False,
        N_start: int = 0,
        N_max: int | None = None,
        N: int | None = None,
    ) -> bool:
        if resolution is None:
            resolution = self.collision_resolution

        if tolerance is None:
            tolerance = self.collision_tolerance

        # print('q1', q1)
        # print('q2', q2)
        if N is None:
            N = int(config_dist(q1, q2, "max") / resolution) + 1
            N = max(2, N)

        if N_start > N:
            assert False

        if N_max is None:
            N_max = N

        N_max = min(N, N_max)

        # for a distance < resolution * 2, we do not do collision checking
        # if N == 0:
        #     return True

        checker = getattr(self, "_collision_checker", None)
        if checker is not None and hasattr(checker, "edge_valid"):
            return checker.edge_valid(
                q1.state(), q2.state(), m, N, N_start, N_max, include_endpoints, tolerance
            )

        idx = generate_binary_search_indices(N)

        is_collision_free = self.is_collision_free_np

        q1_state = q1.state()
        q2_state = q2.state()
        dir = (q2_state - q1_state) / (N - 1)
        set_mode = True
        for i in idx[N_start:N_max]:
            if not include_endpoints and (i == 0 or i == N - 1):
                continue

            # print(i / (N-1))
            q = q1_state + dir * (i)
            # q_conf = NpConfiguration(q, q1.array_slice)
            if not is_collision_free(
                q, m, collision_tolerance=tolerance, set_mode=set_mode
            ):
                # print('coll')
                return False
            set_mode = False

        return True

    def get_scenegraph_info_for_mode(self, mode: Mode, is_start_mode: bool = False):
        if not self.manipulating_env:
            return {}

        if mode.prev_mode is not None:
            active_task = self.get_active_task(mode.prev_mode, mode.task_ids)
            prev_idx = mode.prev_mode.task_ids[self.robots.index(active_task.robots[0])]
            prev_task = self.tasks[prev_idx]
            if prev_task.type is None or (prev_task.type == "goto" and prev_task.side_effect is None):
                mode._cached_hash = None
                return dict(mode.prev_mode.sg)

            checker = getattr(self, "_collision_checker", None)
            if checker is not None and hasattr(checker, "kernel") and hasattr(checker, "frame_names"):
                from ..core.kinematics import quat_wxyz_to_R

                checker.set_mode(mode)
                sg = dict(mode.prev_mode.sg)
                for fidx, pidx, pose in checker.kernel.info(checker._handle):
                    fname = checker.frame_names[fidx]
                    if "obj" not in fname:
                        continue
                    if pidx < 0:
                        sg.pop(fname, None)
                        continue
                    mat = np.eye(4, dtype=np.float64)
                    mat[:3, :3] = quat_wxyz_to_R(pose[3:7])
                    mat[:3, 3] = pose[:3]
                    relative_pose = np.round(mat, 3)
                    relative_pose = np.where(abs(relative_pose) < 1e-6, 0.0, relative_pose)
                    relative_pose.flags.writeable = False
                    sg[fname] = (checker.frame_names[pidx], relative_pose.tobytes())
                mode._cached_hash = None
                return sg

        self.set_to_mode(mode, place_in_cache=False, use_cached=False)

        sg = {}
        for frame in self.C.getFrames():
            if "obj" in frame.name:
                relative_pose = np.round(frame.getRelativeTransform(), 3)
                relative_pose = np.where(abs(relative_pose) < 1e-6, 0.0, relative_pose)
                relative_pose.flags.writeable = False

                sg[frame.name] = (
                    frame.getParent().name,
                    relative_pose.tobytes(),
                )
        mode._cached_hash = None
        return sg

    def set_to_mode(
        self, m: Mode, config=None, use_cached: bool = True, place_in_cache: bool = True
    ):
        if not self.manipulating_env:
            return

        # The prev_mode dedup only applies when updating self.C.
        # When an explicit config is provided the caller manages its own state,
        # so we must not skip the call or mutate self.prev_mode.
        if config is None:
            if use_cached and m is self.prev_mode:
                return
            self.prev_mode = m
            self._last_fk_C = None

        if use_cached and m in self.C_cache and config is None:
            # Note: the cache is built from C_base (collision geometry).
            # When config is provided it typically comes from C_orig (visual
            # geometry), so we skip the cache to avoid overwriting it.
            self.C = self.C_cache[m]
            return

        tmp = ry.Config()

        if config is not None:
            # Use the caller-supplied config as the base so that its geometry
            # (e.g. visual meshes from C_orig) is preserved.  The caller is
            # responsible for resetting config to the desired starting state.
            tmp.addConfigurationCopy(config)
        else:
            tmp.addConfigurationCopy(self.C_base)

        mode_sequence = []

        current_mode = m
        while True:
            if current_mode.prev_mode is None:
                break

            mode_sequence.append(current_mode)
            current_mode = current_mode.prev_mode

        mode_sequence.append(current_mode)
        mode_sequence = mode_sequence[::-1]

        # print(mode_sequence)

        # if m.task_ids == [9,9]:
        #     print(m.sg)
        #     print(hash(m))

        show_stuff = False

        for i, mode in enumerate(mode_sequence[:-1]):
            next_mode = mode_sequence[i + 1]

            # for j in range(2):
            #     if (
            #         mode.task_ids[j] in [1, 3, 5, 7, 11, 9]
            #         and next_mode.task_ids[j] == 13
            #         and m.task_ids == [13, 13]
            #     ):
            #         show_stuff = True

            active_task = self.get_active_task(mode, next_mode.task_ids)

            # mode_switching_robots = self.get_goal_constrained_robots(mode)
            mode_switching_robots = active_task.robots

            # set robot to config
            prev_mode_index = mode.task_ids[self.robots.index(mode_switching_robots[0])]
            # robot = self.robots[mode_switching_robots]

            q_new = []
            joint_names = []
            for r in mode_switching_robots:
                joint_names.extend(self.robot_joints[r])
                q_new.append(next_mode.entry_configuration[self.robots.index(r)])

            assert mode is not None
            assert mode.entry_configuration is not None

            q = np.concatenate(q_new)
            tmp.setJointState(q, joint_names)

            # if m.task_ids == [9, 9]:
            #     print(mode, next_mode, active_task.name, mode_switching_robots, [self.tasks[i].name for i in next_mode.task_ids])
            #     tmp.view(True)

            if self.tasks[prev_mode_index].type is not None:
                if self.tasks[prev_mode_index].side_effect == "make_appear":
                    make_appear_at_pose = self.tasks[prev_mode_index].side_effect_data
                    tmp.getFrame(self.tasks[prev_mode_index].frames[1]).setRelativePosition(make_appear_at_pose[:3])
                    tmp.getFrame(self.tasks[prev_mode_index].frames[1]).setRelativeQuaternion(make_appear_at_pose[3:])
                    tmp.getFrame(self.tasks[prev_mode_index].frames[1]).setContact(1)

                if self.tasks[prev_mode_index].type == "goto":
                    pass
                else:
                    tmp.attach(
                        self.tasks[prev_mode_index].frames[0],
                        self.tasks[prev_mode_index].frames[1],
                    )
                    frame = tmp.getFrame(self.tasks[prev_mode_index].frames[1])
                    info = frame.info()
                    if frame.getShapeType() != ry.ST.none and info.get("contact"):
                        tmp.getFrame(self.tasks[prev_mode_index].frames[1]).setContact(-1)

                # postcondition
                if self.tasks[prev_mode_index].side_effect == "remove":
                    box = self.tasks[prev_mode_index].frames[1]
                    tmp.delFrame(box)


            if show_stuff:
                tmp.view(True)

        if place_in_cache:
            self.C_cache[m] = tmp

            viewer = self.C.get_viewer()
            self.C_cache[m].set_viewer(viewer)
            try:
                self.C_cache[m].view_recopyMeshes()
            except:
                pass
            self.C = self.C_cache[m]

        elif config is not None:
            config.clear()
            config.addConfigurationCopy(tmp)
        else:
            viewer = self.C.get_viewer()
            tmp.set_viewer(viewer)
            self.C = tmp

        # self.C.computeCollisions()
        # self.C.view(False)

    def display_path(
        self,
        path: List[State],
        stop: bool = True,
        export: bool = False,
        pause_time: float = 0.01,
        stop_at_end=False,
        adapt_to_max_distance: bool = False,
        stop_at_mode: bool = False,
    ) -> None:
        for i in range(len(path)):
            self.set_to_mode(path[i].mode)
            for k in range(len(self.robots)):
                q = path[i].q[k]
                self._last_fk_C = None
                self.C.setJointState(q, get_robot_joints(self.C, self.robots[k]))

                # print(q)

            if stop_at_mode and i < len(path) - 1:
                if path[i].mode != path[i + 1].mode:
                    print(i)
                    print("Current mode:", path[i].mode)
                    print("Next mode:", path[i + 1].mode)
                    self.C.view(True)

            self.C.view(stop)

            if export:
                os.makedirs("./z.vid", exist_ok=True)
                self.C.view_savePng("./z.vid/")

            dt = pause_time
            if adapt_to_max_distance:
                if i < len(path) - 1:
                    v = 5
                    diff = config_dist(path[i].q, path[i + 1].q, "max_euclidean")
                    dt = diff / v
                    dt = max(dt, 0.01)

            time.sleep(dt)

        if stop_at_end:
            self.C.view(True)

    def _viser_set_step(
        self,
        i: int,
        path: List[State],
        C_display: "ry.Config",
        C_display_base: "ry.Config",
        handles: dict,
        mode_label=None,
        step_annotations=None,
    ) -> None:
        """Apply path[i] to C_display and push updated world poses to viser handles."""
        state = path[i]

        # Reset C_display to the visual base (C_orig copy) so that set_to_mode
        # always starts from a clean state regardless of jump direction.
        C_display.clear()
        C_display.addConfigurationCopy(C_display_base)

        # Apply scene-graph modifications (object attachments, side-effects) for
        # the current mode directly onto C_display without touching self.C or the
        # planning cache.
        self.set_to_mode(state.mode, config=C_display, use_cached=False, place_in_cache=False)

        for k, robot in enumerate(self.robots):
            C_display.setJointState(state.q[k], get_robot_joints(C_display, robot))

        for frame in C_display.getFrames():
            if frame.name not in handles:
                continue
            handles[frame.name].position = np.array(frame.getPosition(), dtype=np.float32)
            # viser wxyz convention: (w, x, y, z)
            q = frame.getQuaternion()  # ry returns [w, x, y, z]
            handles[frame.name].wxyz = np.array(q, dtype=np.float32)

        if mode_label is not None:
            m = state.mode
            task_names = [self.tasks[tid].name for tid in m.task_ids]
            task_names_str = "  \n".join(task_names)
            content = (
                f"**Step:** {i} / {len(path) - 1}  \n"
                f"**Mode:** `{m.task_ids}`  \n"
                f"**Tasks:**   \n {task_names_str}"
            )
            if step_annotations is not None and i < len(step_annotations):
                content += "\n\n---\n\n" + step_annotations[i]
            mode_label.content = content

    def display_path_viser(
        self,
        paths: "List[List[State]] | List[State]",
        pause_time: float = 0.05,
        port: int = 8080,
        path_labels: Optional[List[str]] = None,
        primitives_only: bool = False,
        step_annotations: "Optional[List[str]]" = None,
    ) -> None:
        """Display one or more planned paths interactively in a viser web viewer.

        Opens a viser server at http://localhost:<port>.  The GUI shows a path
        selector dropdown, a step slider, and playback controls.

        Args:
            paths: A single path (List[State]) or a list of paths to compare.
            pause_time: Initial time between frames during playback (seconds).
            port: Port for the viser HTTP server.
            path_labels: Optional display names for each path (defaults to "Path 0", …).
            primitives_only: If True, skip file-loaded mesh shapes (shape type
                ``'mesh'``) and only show primitives (box, sphere, cylinder, …).
            step_annotations: Optional per-step markdown strings appended to the
                mode label panel (one entry per step in the single/first path).
        """
        # Accept a single path for convenience.
        if paths and not isinstance(paths[0], list):
            paths = [paths]
        try:
            import viser
        except ImportError:
            raise ImportError("viser is required for display_path_viser. Install with: pip install viser")

        # C_display_base is the clean visual starting state (C_orig with meshes).
        # C_display is reset to it before each mode application so that arbitrary
        # slider jumps always produce a correct scene.
        C_display_base = ry.Config()
        C_display_base.addConfigurationCopy(self.C_orig)
        C_display = ry.Config()
        C_display.addConfigurationCopy(self.C_orig)

        # --- build scene: one mesh handle per frame that has geometry ---
        server = viser.ViserServer(port=port)
        server.scene.set_up_direction("+z")
        server.scene.world_axes.visible = False

        handles: dict = {}
        for frame in C_display.getFrames():
            if primitives_only and frame.info().get("shape") == "mesh":
                continue

            verts = np.asarray(frame.getMeshPoints(), dtype=np.float32)
            tris = np.asarray(frame.getMeshTriangles(), dtype=np.uint32)
            if verts.ndim < 2 or tris.ndim < 2:
                continue

            # view_recopyMeshes() (called in __init__ before C_orig is made)
            # strips color from frame.info(), but getMeshColors() retains
            # per-vertex RGBA uint8 colors. Use those as the primary source.
            mesh_colors = np.asarray(frame.getMeshColors())
            if mesh_colors.ndim == 2 and len(mesh_colors) > 0:
                first = mesh_colors[0]  # [R, G, B, A] in 0-255
                color_rgb = (int(first[0]), int(first[1]), int(first[2]))
                alpha = int(first[3]) if len(first) > 3 else 255
                opacity = alpha / 255.0 if alpha < 255 else None
            else:
                # fallback for configs not yet through view_recopyMeshes
                info = frame.info()
                raw = info.get("color", [0.7, 0.7, 0.7])
                color_rgb = tuple(int(c * 255) for c in raw[:3])
                opacity = float(raw[3]) if len(raw) > 3 and raw[3] < 1.0 else None

            handles[frame.name] = server.scene.add_mesh_simple(
                name=f"frames/{frame.name}",
                vertices=verts,
                faces=tris,
                color=color_rgb,
                flat_shading=False,
                opacity=opacity,
            )

        if path_labels is None:
            path_labels = [f"Path {i} ({len(p)} steps)" for i, p in enumerate(paths)]

        # --- GUI controls ---
        path_dropdown = server.gui.add_dropdown(
            label="Path",
            options=path_labels,
            initial_value=path_labels[-1],
        )
        # Slider max is fixed to the longest path; the step is clamped when
        # switching to a shorter path so we never index out of bounds.
        max_steps = max(len(p) for p in paths)
        step_slider = server.gui.add_slider(
            label="Step",
            min=0,
            max=max_steps - 1,
            step=1,
            initial_value=0,
        )
        play_checkbox = server.gui.add_checkbox("Play", initial_value=False)
        pause_time_field = server.gui.add_number(
            "Pause time (s)", initial_value=pause_time, min=0.0, step=0.001
        )
        step_size_field = server.gui.add_number(
            "Step size", initial_value=1, min=1, step=1
        )
        prev_btn = server.gui.add_button("◀ Prev")
        next_btn = server.gui.add_button("Next ▶")
        stop_btn = server.gui.add_button("Stop")
        mode_label = server.gui.add_markdown("")

        _stopped = False

        def current_path() -> "List[State]":
            idx = path_labels.index(path_dropdown.value)
            return paths[idx]

        def clamped_step() -> int:
            return min(step_slider.value, len(current_path()) - 1)

        @stop_btn.on_click
        def _(_):
            nonlocal _stopped
            _stopped = True

        @prev_btn.on_click
        def _(_):
            play_checkbox.value = False
            step = max(clamped_step() - int(step_size_field.value), 0)
            step_slider.value = step
            self._viser_set_step(
                step, current_path(), C_display, C_display_base, handles, mode_label, step_annotations
            )

        @next_btn.on_click
        def _(_):
            play_checkbox.value = False
            step = min(clamped_step() + int(step_size_field.value), len(current_path()) - 1)
            step_slider.value = step
            self._viser_set_step(
                step, current_path(), C_display, C_display_base, handles, mode_label, step_annotations
            )

        @path_dropdown.on_update
        def _(_):
            play_checkbox.value = False
            step_slider.value = 0
            self._viser_set_step(
                0, current_path(), C_display, C_display_base, handles, mode_label, step_annotations
            )

        @step_slider.on_update
        def _(event):
            if not play_checkbox.value:
                step = min(event.target.value, len(current_path()) - 1)
                self._viser_set_step(
                    step, current_path(), C_display, C_display_base, handles, mode_label, step_annotations
                )

        # show initial frame
        self._viser_set_step(0, current_path(), C_display, C_display_base, handles, mode_label, step_annotations)

        print(f"[viser] Open http://localhost:{port} to view the path.")
        print("[viser] Press Stop in the GUI or Ctrl-C to exit.")

        try:
            while not _stopped:
                if play_checkbox.value:
                    path = current_path()
                    next_step = (clamped_step() + int(step_size_field.value)) % len(path)
                    step_slider.value = next_step
                    self._viser_set_step(
                        next_step, path, C_display, C_display_base, handles, mode_label, step_annotations
                    )
                time.sleep(pause_time_field.value)
        except KeyboardInterrupt:
            pass
        finally:
            server.stop()
