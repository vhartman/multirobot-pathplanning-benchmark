import numpy as np
from scipy.spatial.transform import Rotation as R

from abc import ABC, abstractmethod

from typing import List, Dict, Optional, Any, Tuple
from numpy.typing import NDArray

from .configuration import Configuration
from .kinematics import (
    CK_CONE,
    CK_FRAME_ORI,
    CK_REL_ORI,
    CK_REL_POS_EQ,
    CK_REL_POS_INEQ,
    CK_TASK_POS_EQ,
    CK_TASK_POS_INEQ,
    ConstraintSpec,
)

# from .rai_base_env import rai_env
import robotic

_HINGE_JOINTS = frozenset(("hingeX", "hingeY", "hingeZ"))
_TRANS_JOINTS = frozenset(("transX", "transY", "transZ"))


def _set_env_state(q_vec, mode, env):
    """Set mode and joint state on env.C, using cached FK when supported."""
    fn = getattr(env, "set_joint_state_cached", None)
    if fn is not None:
        fn(q_vec, mode)
        return
    if mode is not None:
        env.set_to_mode(mode)
    env.C.setJointState(q_vec)


def _frame_chain_joints(env, mode, frame_name):
    """Return (all_idx, rot_idx, rot_exact) for the ancestor joint chain of frame_name.

    Cached per (id(env.C), frame_name) because mode switches swap env.C.
    ``rot_exact`` is True iff every active ancestor joint is a pure hinge or
    pure translation (no unrecognized/multi-DOF orientation joint).
    """
    C = getattr(env, "C", None)
    if C is None or not hasattr(C, "getFrame") or not hasattr(C, "getJointNames"):
        return None
    cache = getattr(env, "_frame_chain_cache", None)
    if cache is None:
        cache = {}
        env._frame_chain_cache = cache
    key = (id(C), frame_name)
    cached = cache.get(key)
    if cached is not None:
        return cached
    if mode is not None and hasattr(env, "set_to_mode"):
        env.set_to_mode(mode)
        C = env.C
        key = (id(C), frame_name)
        cached = cache.get(key)
        if cached is not None:
            return cached
    frame = C.getFrame(frame_name)
    if frame is None:
        return None
    jnames = list(C.getJointNames())
    name_to_idx = {}
    for idx, jn in enumerate(jnames):
        base = jn.split(":")[0]
        name_to_idx.setdefault(base, []).append(idx)
    all_idx = []
    rot_idx = []
    rot_exact = True
    cur = frame
    while cur is not None:
        idxs = name_to_idx.get(cur.name)
        if idxs:
            jtype = cur.info().get("joint")
            all_idx.extend(idxs)
            if jtype in _HINGE_JOINTS and len(idxs) == 1:
                rot_idx.extend(idxs)
            elif jtype in _TRANS_JOINTS:
                pass
            else:
                rot_exact = False
        cur = cur.getParent()
    result = (
        np.asarray(sorted(set(all_idx)), dtype=int),
        np.asarray(sorted(set(rot_idx)), dtype=int),
        rot_exact,
    )
    cache[key] = result
    return result


class Constraint(ABC):
    @abstractmethod
    def is_fulfilled(self, q: Configuration, mode, env) -> bool:
        """
        Method to check if a constraint is fulfilled.
        Returns boolean only.
        """
        pass

    def to_dict(self) -> Dict[str, Any]:
        """Serialize constraint parameters to a JSON-compatible dictionary."""
        raise NotImplementedError(
            f"Constraint type {type(self).__name__!r} does not implement to_dict()"
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Constraint":
        """Reconstruct a constraint from a dictionary produced by to_dict()."""
        raise NotImplementedError(
            f"Constraint type {cls.__name__!r} does not implement from_dict()"
        )

    def compile_spec(self) -> Optional[ConstraintSpec]:
        """Optional backend-agnostic IR descriptor for compiled constraint evaluators."""
        return None

    def prepare_edge_certifier(self, delta: NDArray, mode, env, steps: int):
        """Optional per-edge certification hook for ConstraintSet.edge_satisfied.

        Called once per edge (after endpoints are verified) with ``delta = q2 - q1``
        and discretization count ``steps``. Return:
          - ``True``: constraint is mathematically guaranteed to hold on the
            entire edge (pruned immediately with zero interior checks).
          - ``callable(q_mid, max_half_span) -> bool``: per-subsegment certifier
            called after ``is_fulfilled(q_mid, mode, env)`` succeeded.
          - ``None`` (default): use standard discretization with zero overhead.
        """
        return None


def get_axes_from_quaternion(quat):
    """
    Returns the x, y, z unit vectors of the frame defined by the quaternion.
    Each axis is a 3D vector in world coordinates.
    """
    rot = R.from_quat([quat[1], quat[2], quat[3], quat[0]])
    rot_matrix = rot.as_matrix()  # 3x3 rotation matrix
    x_axis = rot_matrix[:, 0]
    y_axis = rot_matrix[:, 1]
    z_axis = rot_matrix[:, 2]
    return x_axis, y_axis, z_axis


# constraint of the form 
# A * frame_pose = b
# can be used to e.g. constrain the end effector to a certain pose
class AffineTaskSpaceEqualityConstraint(Constraint):
    def __init__(self, frame_name, projection_matrix, pose, eps=1e-3):
        self.frame_name = frame_name

        self.mat = np.asarray(projection_matrix, dtype=float)
        self.constraint_pose = np.asarray(pose, dtype=float)
        self._target_flat = self.constraint_pose.reshape(-1)
        self.eps = eps
        self._tol = 1e-8 + np.asarray(eps, dtype=float) * np.abs(self._target_flat)
        self.type = "nonlinear_equality"

        assert self.mat.shape[0] == len(self.constraint_pose)
        assert self.mat.shape[1] == 7

    def residual_is_fulfilled(self, residual):
        return bool(np.all(np.abs(np.asarray(residual, dtype=float).reshape(-1)) <= self._tol))

    def is_fulfilled(self, q: Configuration, mode, env) -> bool:
        _set_env_state(q.state(), mode, env)
        frame_pose = env.C.getFrame(self.frame_name).getPose()
        return bool(np.all(np.abs(self.mat @ frame_pose - self._target_flat) <= self._tol))

    def compile_spec(self) -> Optional[ConstraintSpec]:
        if np.any(self.mat[:, 3:]) or self.mat.shape[0] > 3:
            return None
        return ConstraintSpec(
            kind=CK_TASK_POS_EQ,
            frames=(self.frame_name,),
            rows=int(self.mat.shape[0]),
            mat=self.mat[:, :3],
            vec=self._target_flat,
            tol=self._tol,
        )

    def prepare_edge_certifier(self, delta, mode, env, steps):
        info = _frame_chain_joints(env, mode, self.frame_name)
        if info is not None and not np.any(delta[info[0]]):
            return True
        return None

    def F(self, q_vec, mode, env):
        _set_env_state(q_vec, mode, env)
        if not np.any(self.mat[:, 3:]):
            pos = env.C.getFrame(self.frame_name).getPosition()
            return self.mat[:, :3] @ pos - self._target_flat
        [y, J] = env.C.eval(robotic.FS.pose, [self.frame_name], self.mat, self.constraint_pose)
        return y

    def J(self, q_vec, mode, env):
        _set_env_state(q_vec, mode, env)
        [y, J] = env.C.eval(robotic.FS.pose, [self.frame_name], self.mat, self.constraint_pose)
        return J

    def FJ(self, q_vec, mode, env):
        _set_env_state(q_vec, mode, env)
        return env.C.eval(robotic.FS.pose, [self.frame_name], self.mat, self.constraint_pose)

# constraint of the form 
# A * frame_pose <= b
# can be used to e.g. constrain the end effector to a certain pose
class AffineTaskSpaceInequalityConstraint(Constraint):
    def __init__(self, frame_name, projection_matrix, pose):
        self.frame_name = frame_name

        self.mat = np.asarray(projection_matrix, dtype=float)
        self.constraint_pose = np.asarray(pose, dtype=float)
        self._target_flat = self.constraint_pose.reshape(-1)
        self._pos_only = not np.any(self.mat[:, 3:])
        self.type = "nonlinear_inequality"

        assert self.mat.shape[0] == len(self.constraint_pose)
        assert self.mat.shape[1] == 7

    def residual_is_fulfilled(self, residual):
        return bool(np.all(np.asarray(residual, dtype=float).reshape(-1) < 0.0))

    def is_fulfilled(self, q: Configuration, mode, env) -> bool:
        _set_env_state(q.state(), mode, env)
        if self._pos_only:
            pos = env.C.getFrame(self.frame_name).getPosition()
            return bool(np.all(self.mat[:, :3] @ pos < self._target_flat))
        frame_pose = env.C.getFrame(self.frame_name).getPose()
        return bool(np.all(self.mat @ frame_pose < self._target_flat))

    def compile_spec(self) -> Optional[ConstraintSpec]:
        if not self._pos_only or self.mat.shape[0] > 3:
            return None
        return ConstraintSpec(
            kind=CK_TASK_POS_INEQ,
            frames=(self.frame_name,),
            rows=int(self.mat.shape[0]),
            mat=self.mat[:, :3],
            vec=self._target_flat,
        )

    def prepare_edge_certifier(self, delta, mode, env, steps):
        info = _frame_chain_joints(env, mode, self.frame_name)
        if info is not None and not np.any(delta[info[0]]):
            return True
        return None

    def GJ(self, q_vec, mode, env):
        _set_env_state(q_vec, mode, env)
        if self._pos_only:
            pos, J_pos = env.C.eval(robotic.FS.position, [self.frame_name])
            return self.mat[:, :3] @ pos - self._target_flat, self.mat[:, :3] @ J_pos
        pose, J_pose = env.C.eval(robotic.FS.pose, [self.frame_name])
        return self.mat @ pose - self._target_flat, self.mat @ J_pose

    def G(self, q_vec, mode, env):
        _set_env_state(q_vec, mode, env)
        if self._pos_only:
            pos = env.C.getFrame(self.frame_name).getPosition()
            return self.mat[:, :3] @ pos - self._target_flat
        pose = env.C.getFrame(self.frame_name).getPose()
        return self.mat @ pose - self._target_flat

    def dG(self, q_vec, mode, env):
        return self.GJ(q_vec, mode, env)[1]


def relative_pose(a, b):
    """
    a, b: 7D poses [x, y, z, qw, qx, qy, qz]
    returns: relative pose b_in_a as [x, y, z, qw, qx, qy, qz]
    """
    pa, qa = np.array(a[:3]), np.array(a[3:])
    pb, qb = np.array(b[:3]), np.array(b[3:])

    # rotation matrices (scipy expects xyzw by default across all versions)
    Ra = R.from_quat([qa[1], qa[2], qa[3], qa[0]])
    Rb = R.from_quat([qb[1], qb[2], qb[3], qb[0]])

    # relative position
    prel = Ra.inv().apply(pb - pa)

    # relative orientation
    qxyzw = (Ra.inv() * Rb).as_quat()
    qrel = np.array([qxyzw[3], qxyzw[0], qxyzw[1], qxyzw[2]])  # (w,x,y,z)

    return np.concatenate([prel, qrel])


# constraint of the form
# A * (frame_pose_1 - frame_pose_2) = b
# TODO: possibly change to A * frame_pose_1 - A_2 * frame_pose_2 = b
class RelativeAffineTaskSpaceEqualityConstraint(Constraint):
    def __init__(self, frame_names: List[str], mat, rel_pose, eps: float = 1e-3):
        self.frames = frame_names
        self.mat = np.asarray(mat, dtype=float)
        self.desired_relative_pose = np.asarray(rel_pose, dtype=float)
        self._pos_only = not bool(np.any(self.mat[:, 3:]))
        self._target_pos = self.desired_relative_pose.reshape(-1)[:3] if self._pos_only else None
        self.eps = eps
        self.type ="nonlinear_equality"

        # assert self.mat.shape[0] == len(self.desired_relative_pose)
        assert self.mat.shape[1] == 7

    def residual_is_fulfilled(self, residual):
        return bool(np.all(np.abs(residual) < self.eps))

    def is_fulfilled(self, q, mode, env):
        residual = self.F(q.state(), mode, env)
        return self.residual_is_fulfilled(residual)

    def compile_spec(self) -> Optional[ConstraintSpec]:
        if not self._pos_only or self.mat.shape[0] > 3:
            return None
        return ConstraintSpec(
            kind=CK_REL_POS_EQ,
            frames=(self.frames[0], self.frames[1]),
            rows=int(self.mat.shape[0]),
            mat=self.mat[:, :3],
            vec=self._target_pos,
            tol=np.array([float(self.eps)], dtype=np.float64),
        )

    def prepare_edge_certifier(self, delta, mode, env, steps):
        i0 = _frame_chain_joints(env, mode, self.frames[0])
        i1 = _frame_chain_joints(env, mode, self.frames[1])
        if (i0 is not None and i1 is not None
                and not np.any(delta[i0[0]])
                and not np.any(delta[i1[0]])):
            return True
        return None

    def J(self, q, mode, env):
        _set_env_state(q, mode, env)
        [y, J] = env.C.eval(robotic.FS.poseRel, [self.frames[1], self.frames[0]], self.mat, self.desired_relative_pose)
        return J

    def F(self, q, mode, env):
        _set_env_state(q, mode, env)
        if self._pos_only:
            fa = env.C.getFrame(self.frames[0])
            fb = env.C.getFrame(self.frames[1])
            prel = fa.getRotationMatrix().T @ (fb.getPosition() - fa.getPosition())
            return self.mat[:, :3] @ (prel - self._target_pos)
        [y, J] = env.C.eval(robotic.FS.poseRel, [self.frames[1], self.frames[0]], self.mat, self.desired_relative_pose)
        return y

    def FJ(self, q, mode, env):
        _set_env_state(q, mode, env)
        [y, J] = env.C.eval(robotic.FS.poseRel, [self.frames[1], self.frames[0]], self.mat, self.desired_relative_pose)
        return y, J


# constraint of the form
# A * (frame_pose_1 - frame_pose_2) = b
# TODO: possibly change to A * frame_pose_1 - A_2 * frame_pose_2 = b
class RelativeAffineTaskSpaceInequalityConstraint(Constraint):
    def __init__(self, frame_names: List[str], mat, rel_pose):
        self.frames = frame_names
        self.mat = np.asarray(mat, dtype=float)
        self.desired_relative_pose = np.asarray(rel_pose, dtype=float)
        self._pos_only = not bool(np.any(self.mat[:, 3:]))
        self._rhs_flat = self.desired_relative_pose.reshape(-1)
        self.type ="nonlinear_inequality"

        # could possibly change in the future.
        assert len(frame_names) == 2

        assert self.mat.shape[0] == len(self.desired_relative_pose)
        assert self.mat.shape[1] == 7

    def residual_is_fulfilled(self, residual):
        return bool(np.all(residual <= 0.0))

    def is_fulfilled(self, q, mode, env):
        return self.residual_is_fulfilled(self.G(q.state(), mode, env))

    def compile_spec(self) -> Optional[ConstraintSpec]:
        if not self._pos_only or self.mat.shape[0] > 3:
            return None
        return ConstraintSpec(
            kind=CK_REL_POS_INEQ,
            frames=(self.frames[0], self.frames[1]),
            rows=int(self.mat.shape[0]),
            mat=self.mat[:, :3],
            vec=self._rhs_flat,
        )

    def prepare_edge_certifier(self, delta, mode, env, steps):
        i0 = _frame_chain_joints(env, mode, self.frames[0])
        i1 = _frame_chain_joints(env, mode, self.frames[1])
        if (i0 is not None and i1 is not None
                and not np.any(delta[i0[0]])
                and not np.any(delta[i1[0]])):
            return True
        return None

    def GJ(self, q_vec, mode, env):
        _set_env_state(q_vec, mode, env)
        pose, jacobian = env.C.eval(robotic.FS.poseRel, [self.frames[1], self.frames[0]])
        return (
            self.mat @ pose - self._rhs_flat,
            self.mat @ jacobian,
        )

    def G(self, q_vec, mode, env):
        if self._pos_only:
            _set_env_state(q_vec, mode, env)
            fa = env.C.getFrame(self.frames[0])
            fb = env.C.getFrame(self.frames[1])
            prel = fa.getRotationMatrix().T @ (fb.getPosition() - fa.getPosition())
            return self.mat[:, :3] @ prel - self._rhs_flat
        return self.GJ(q_vec, mode, env)[0]

    def dG(self, q_vec, mode, env):
        return self.GJ(q_vec, mode, env)[1]


# constraint of the form 
# A * q = b
# can be used to e.g. constrain the configuration space pose to a certain value
# or to ensure that two values in the pose are the same
class AffineConfigurationSpaceEqualityConstraint(Constraint):
    def __init__(self, projection_matrix, pose, eps=1e-3):
        self.mat = np.asarray(projection_matrix, dtype=float)
        self.constraint_pose = np.asarray(pose, dtype=float).reshape(-1, 1)
        self.rhs = self.constraint_pose  # alias
        self.eps = eps
        self.type = "affine_equality"

        assert self.mat.shape[0] == len(self.constraint_pose)

    def is_fulfilled(self, q: Configuration, mode, env) -> bool:
        return bool(np.all(np.abs(self.F(q.state(), mode, env)) <= self.eps))
    
    def F(self, q_vec: np.ndarray, mode, env) -> np.ndarray:
        """Residual F(q) = A q - b (zero when satisfied)."""
        return self.mat @ q_vec[:, None] - self.constraint_pose

    def J(self, q_vec: np.ndarray, mode, env) -> np.ndarray:
        """Jacobian: constant A for affine constraints."""
        return self.mat



# constraint of the form 
# A * q <= b
# can be used to e.g. constrain the configuration space pose to a certain value
# or to ensure that two values in the pose are the same
class AffineConfigurationSpaceInequalityConstraint(Constraint):
    def __init__(self, projection_matrix, pose, eps=1e-9):
        self.mat = np.asarray(projection_matrix, dtype=float)
        self.constraint_pose = np.asarray(pose, dtype=float).reshape(-1, 1)
        self.rhs = self.constraint_pose  # <-- alias for compatibility
        self.eps = eps
        self.type = "affine_inequality"

        assert self.mat.shape[0] == len(self.constraint_pose)

    def is_fulfilled(self, q: Configuration, mode, env) -> bool:
        return bool(np.all(self.G(q.state(), mode, env) <= self.eps))
    
    def G(self, q_vec: NDArray, mode, env) -> np.ndarray:
        """
        Inequality residual: G(q) = A q - b <= 0  (feasible when negative or zero)
        """
        return self.mat @ q_vec[:, None] - self.constraint_pose

    def dG(self, q_vec: NDArray, mode, env) -> np.ndarray:
        """Jacobian of G(q): constant A."""
        return self.mat

# This might currently still be a bit overcomplicated?
class AffineRelativeFrameOrientationConstraint(Constraint):
    def __init__(self, frame_names, vector, desired_orientation_vector, epsilon):
        self.frame_names = frame_names
        self.desired_orientation_vector = np.asarray(desired_orientation_vector, dtype=float)
        self.epsilon = epsilon
        self.vector = vector
        self.type = "nonlinear_equality"

        assert self.vector in ["x", "y", "z"]
        self._axis_col = {"x": 0, "y": 1, "z": 2}[self.vector]

    def residual_is_fulfilled(self, residual):
        return bool(np.all(np.abs(residual) < self.epsilon))

    def is_fulfilled(self, q, mode, env):
        residual = self.F(q.state(), mode, env)
        return self.residual_is_fulfilled(residual)


    def compile_spec(self) -> Optional[ConstraintSpec]:
        return ConstraintSpec(
            kind=CK_REL_ORI,
            frames=(self.frame_names[0], self.frame_names[1]),
            rows=3,
            axis=self._axis_col,
            vec=self.desired_orientation_vector,
            tol=np.array([float(self.epsilon)], dtype=np.float64),
        )

    def prepare_edge_certifier(self, delta, mode, env, steps):
        i0 = _frame_chain_joints(env, mode, self.frame_names[0])
        i1 = _frame_chain_joints(env, mode, self.frame_names[1])
        if i0 is None or i1 is None:
            return None
        if not np.any(delta[i0[0]]) and not np.any(delta[i1[0]]):
            return True
        if not (i0[2] and i1[2]):
            return None
        alpha_full = float(np.sum(np.abs(delta[i0[1]])) + np.sum(np.abs(delta[i1[1]])))
        if alpha_full == 0.0:
            return True
        if alpha_full * (2.0 / steps) >= self.epsilon:
            return None
        eps_safe = self.epsilon - 1e-12

        def _cert(q_mid, max_half_span):
            alpha = max_half_span * alpha_full
            if alpha >= eps_safe:
                return False
            res = np.asarray(self.F(q_mid.state(), mode, env), dtype=float).reshape(-1)
            return bool(np.all(np.abs(res) + alpha < eps_safe))

        return _cert

    def J(self, q, mode, env):
        _set_env_state(q, mode, env)
        if self.vector == "x":
            fs = robotic.FS.vectorXRel
        elif self.vector == "y":
            fs = robotic.FS.vectorYRel
        elif self.vector == "z":
            fs = robotic.FS.vectorZRel
        else:
            raise ValueError
        [y, J] = env.C.eval(fs, [self.frame_names[0], self.frame_names[1]], 1, self.desired_orientation_vector)
        return J

    def F(self, q, mode, env):
        _set_env_state(q, mode, env)
        R0 = env.C.getFrame(self.frame_names[0]).getRotationMatrix()
        R1 = env.C.getFrame(self.frame_names[1]).getRotationMatrix()
        return R1.T @ R0[:, self._axis_col] - self.desired_orientation_vector

    def FJ(self, q, mode, env):
        _set_env_state(q, mode, env)
        if self.vector == "x":
            fs = robotic.FS.vectorXRel
        elif self.vector == "y":
            fs = robotic.FS.vectorYRel
        elif self.vector == "z":
            fs = robotic.FS.vectorZRel
        else:
            raise ValueError
        [y, J] = env.C.eval(fs, [self.frame_names[0], self.frame_names[1]], 1, self.desired_orientation_vector)
        return y, J


# This might currently still be a bit overcomplicated?
class AffineFrameOrientationConstraint(Constraint):
    def __init__(self, frame_name, vector, desired_orientation_vector, epsilon):
        self.frame_name = frame_name
        self.desired_orientation_vector = np.asarray(desired_orientation_vector, dtype=float)
        self.epsilon = epsilon
        self.vector = vector
        self.type = "nonlinear_equality"

        assert self.vector in ["x", "y", "z"]
        self._axis_col = {"x": 0, "y": 1, "z": 2}[self.vector]
        self._tol = self.epsilon + 1e-5 * np.abs(self.desired_orientation_vector)
        self._tol_min = float(np.min(self._tol))

    def residual_is_fulfilled(self, residual):
        # Match np.isclose's default relative tolerance (1e-5).
        return bool(np.all(np.abs(residual) <= self._tol))

    def is_fulfilled(self, q, mode, env):
        _set_env_state(q.state(), mode, env)
        rotation = env.C.getFrame(self.frame_name).getRotationMatrix()
        axis_to_check = rotation[:, self._axis_col]
        return bool(np.all(np.abs(axis_to_check - self.desired_orientation_vector) <= self._tol))

    def compile_spec(self) -> Optional[ConstraintSpec]:
        return ConstraintSpec(
            kind=CK_FRAME_ORI,
            frames=(self.frame_name,),
            rows=3,
            axis=self._axis_col,
            vec=self.desired_orientation_vector,
            tol=self._tol,
        )

    def prepare_edge_certifier(self, delta, mode, env, steps):
        info = _frame_chain_joints(env, mode, self.frame_name)
        if info is None:
            return None
        all_idx, rot_idx, rot_exact = info
        if not rot_exact:
            return True if not np.any(delta[all_idx]) else None
        alpha_full = float(np.sum(np.abs(delta[rot_idx])))
        if alpha_full == 0.0:
            return True
        if alpha_full * (2.0 / steps) >= self._tol_min:
            return None
        tol_safe = self._tol - 1e-12
        tol_min = self._tol_min - 1e-12
        axis_col = self._axis_col
        desired = self.desired_orientation_vector
        frame_name = self.frame_name

        def _cert(q_mid, max_half_span):
            alpha = max_half_span * alpha_full
            if alpha >= tol_min:
                return False
            _set_env_state(q_mid.state(), mode, env)
            axis_mid = env.C.getFrame(frame_name).getRotationMatrix()[:, axis_col]
            return bool(np.all(np.abs(axis_mid - desired) + alpha <= tol_safe))

        return _cert

    def J(self, q, mode, env):
        _set_env_state(q, mode, env)
        fs = robotic.FS.vectorX
        if self.vector == "y":
            fs = robotic.FS.vectorY
        elif self.vector == "z":
            fs = robotic.FS.vectorZ
        elif self.vector != "x":
            raise ValueError
        [y, J] = env.C.eval(fs, [self.frame_name], 1, self.desired_orientation_vector)
        return J

    def F(self, q, mode, env):
        _set_env_state(q, mode, env)
        rotation = env.C.getFrame(self.frame_name).getRotationMatrix()
        axis = rotation[:, self._axis_col]
        return axis - self.desired_orientation_vector

    def FJ(self, q, mode, env):
        _set_env_state(q, mode, env)
        fs = robotic.FS.vectorX
        if self.vector == "y":
            fs = robotic.FS.vectorY
        elif self.vector == "z":
            fs = robotic.FS.vectorZ
        elif self.vector != "x":
            raise ValueError
        [y, J] = env.C.eval(fs, [self.frame_name], 1, self.desired_orientation_vector)
        return y, J

    


# projects the pose of a frame to a path 
class TaskSpacePathConstraint(Constraint):
    """
    Describes a constraint that imposes that we move a long a specified path.
    This is a proxy for a skill.

    Ideally this would have timing/phase information as well, but this is currently not supported by the rest of the framework.
    """

    def __init__(self, frame_name, path, mat, epsilon):
        self.frame_name = frame_name
        self.path = path
        self.mat = mat
        self.epsilon = epsilon
        self.type = "nonlinear_inequality" # TODO: check

    def _get_closest_point(self, frame_pose):
        pose_proj = self.mat @ frame_pose
        min_dist = float('inf')
        closest_point = None

        for i in range(len(self.path) - 1):
            p1 = self.path[i]
            p2 = self.path[i + 1]
            v = p2 - p1
            if np.allclose(v, 0):
                continue

            # TODO: this might be an issue, we likely do not want to project
            # the quaternion
            
            # Project q onto the segment [p1, p2]
            t = np.dot(pose_proj - p1, v) / np.dot(v, v)
            t = np.clip(t, 0.0, 1.0)
            proj = p1 + t * v

            dist = np.linalg.norm(pose_proj - proj)
            if dist < min_dist:
                min_dist = dist
                closest_point = proj

        return closest_point, min_dist


    def is_fulfilled(self, q, mode, env):
        _set_env_state(q.state(), mode, env)  # (keeps the env's FK cache consistent)
        frame_pose = env.C.getFrame(self.frame_name).getPose()

        _, dist = self._get_closest_point(frame_pose)
        
        if dist < self.epsilon:
            return True
        
        return False
            
    # TODO
    def J(self, q, mode, env):
        _set_env_state(q.state(), mode, env)  # (keeps the env's FK cache consistent)
        frame_pose = env.C.getFrame(self.frame_name).getPose()

        point, _ = self._get_closest_point(frame_pose)
        
        [y, J] = env.C.eval(robotic.FS.pose, [self.frame_name], self.mat, point)
        return J

    def F(self, q, mode, env):
        _set_env_state(q.state(), mode, env)  # (keeps the env's FK cache consistent)
        frame_pose = env.C.getFrame(self.frame_name).getPose()

        point, _ = self._get_closest_point(frame_pose)
        
        [y, J] = env.C.eval(robotic.FS.pose, [self.frame_name], self.mat, point)
        return y

# projects the pose of a frame to a path 
class ConfigurationSpacePathConstraint(Constraint):
    """
    Describes a constraint that imposes that we move a long a specified path.
    This is a proxy for a skill.

    Ideally this would have timing/phase information as well, but this is currently not supported by the rest of the framework.
    """

    def __init__(self, path, mat, epsilon):
        self.path = path
        self.mat = mat
        self.epsilon = epsilon
        self.type = "affine_equality" # TODO: check

    def _get_closest_point(self, q):
        q_proj = self.mat @ q
        min_dist = float('inf')
        closest_point = None

        for i in range(len(self.path) - 1):
            p1 = self.path[i]
            p2 = self.path[i + 1]
            v = p2 - p1
            if np.allclose(v, 0):
                continue

            # Project q onto the segment [p1, p2]
            t = np.dot(q_proj - p1, v) / np.dot(v, v)
            t = np.clip(t, 0.0, 1.0)
            proj = p1 + t * v

            dist = np.linalg.norm(q_proj - proj)
            if dist < min_dist:
                min_dist = dist
                closest_point = proj

        return closest_point, min_dist


    def is_fulfilled(self, q, mode, env):
        # find closest element on path
        _, dist = self._get_closest_point(q)
        
        if dist < self.epsilon:
            return True
        
        return False
    
    def J(self, q, mode, env):
        point, _ = self._get_closest_point(q)
        
        [y, J] = env.C.eval(robotic.FS.qItself, [], self.mat, point)
        return J

    def F(self, q, mode, env):
        point, _ = self._get_closest_point(q)
        
        [y, J] = env.C.eval(robotic.FS.qItself, [], self.mat, point)
        return y


class FrameAxisConeConstraint(Constraint):
    """Keep a frame axis within max_angle radians of a world-space direction."""

    type = "nonlinear_inequality"

    def __init__(self, frame_name, axis, direction, max_angle, eps=1e-8):
        features = {"x": robotic.FS.vectorX, "y": robotic.FS.vectorY, "z": robotic.FS.vectorZ}
        direction = np.asarray(direction, dtype=float)
        length = np.linalg.norm(direction)
        if (axis not in features or direction.shape != (3,)
                or not np.isfinite(length) or length == 0
                or not np.isfinite(max_angle) or not 0 <= max_angle <= np.pi
                or not np.isfinite(eps) or eps < 0):
            raise ValueError("Expected an axis, nonzero direction, angle in [0, pi] and nonnegative tolerance")
        self.frame_name = frame_name
        self.axis = axis
        self._axis_col = {"x": 0, "y": 1, "z": 2}[axis]
        self.feature = features[axis]
        self.direction = direction / length
        self.max_angle = float(max_angle)
        self._cos_max_angle = float(np.cos(self.max_angle))
        self.eps = float(eps)

    def GJ(self, q_vec, mode, env):
        _set_env_state(q_vec, mode, env)
        axis, jacobian = env.C.eval(self.feature, [self.frame_name])
        return (np.array([self._cos_max_angle - self.direction @ axis]),
                -(self.direction @ jacobian)[None, :])

    def G(self, q_vec, mode, env):
        _set_env_state(q_vec, mode, env)
        rotation = env.C.getFrame(self.frame_name).getRotationMatrix()
        axis = rotation[:, self._axis_col]
        return np.array([self._cos_max_angle - self.direction @ axis])

    def compile_spec(self) -> Optional[ConstraintSpec]:
        return ConstraintSpec(
            kind=CK_CONE,
            frames=(self.frame_name,),
            rows=1,
            axis=self._axis_col,
            vec=self.direction,
            tol=np.array([float(self.eps)], dtype=np.float64),
            scalar=float(self._cos_max_angle),
            max_angle=float(self.max_angle),
        )

    def prepare_edge_certifier(self, delta, mode, env, steps):
        info = _frame_chain_joints(env, mode, self.frame_name)
        if info is None:
            return None
        all_idx, rot_idx, rot_exact = info
        if not rot_exact:
            return True if not np.any(delta[all_idx]) else None
        alpha_full = float(np.sum(np.abs(delta[rot_idx])))
        if alpha_full == 0.0:
            return True
        if alpha_full * (2.0 / steps) >= self.max_angle:
            return None
        max_angle_safe = self.max_angle - 1e-12
        axis_col = self._axis_col
        direction = self.direction
        frame_name = self.frame_name

        def _cert(q_mid, max_half_span):
            alpha = max_half_span * alpha_full
            if alpha >= max_angle_safe:
                return False
            _set_env_state(q_mid.state(), mode, env)
            axis_mid = env.C.getFrame(frame_name).getRotationMatrix()[:, axis_col]
            dot = float(np.clip(direction @ axis_mid, -1.0, 1.0))
            return float(np.arccos(dot)) + alpha <= max_angle_safe

        return _cert

    def dG(self, q_vec, mode, env):
        return self.GJ(q_vec, mode, env)[1]

    def residual_is_fulfilled(self, residual):
        return bool(np.all(residual <= self.eps))

    def is_fulfilled(self, q, mode, env):
        return self.residual_is_fulfilled(self.G(q.state(), mode, env))


def _scalar_or_list(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [float(x) for x in value]
    return float(value)


def _from_scalar_or_array(value):
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=float)
    return float(value)


def _attach_constraint_serialization():
    AffineTaskSpaceEqualityConstraint.to_dict = lambda self: {
        "frame_name": self.frame_name,
        "projection_matrix": self.mat.tolist(),
        "pose": self.constraint_pose.tolist(),
        "eps": _scalar_or_list(self.eps),
    }
    AffineTaskSpaceEqualityConstraint.from_dict = classmethod(
        lambda cls, d: cls(
            d["frame_name"],
            np.asarray(d["projection_matrix"], dtype=float),
            np.asarray(d["pose"], dtype=float),
            _from_scalar_or_array(d.get("eps", 1e-3)),
        )
    )

    AffineTaskSpaceInequalityConstraint.to_dict = lambda self: {
        "frame_name": self.frame_name,
        "projection_matrix": self.mat.tolist(),
        "pose": self.constraint_pose.tolist(),
    }
    AffineTaskSpaceInequalityConstraint.from_dict = classmethod(
        lambda cls, d: cls(
            d["frame_name"],
            np.asarray(d["projection_matrix"], dtype=float),
            np.asarray(d["pose"], dtype=float),
        )
    )

    RelativeAffineTaskSpaceEqualityConstraint.to_dict = lambda self: {
        "frame_names": list(self.frames),
        "mat": self.mat.tolist(),
        "rel_pose": self.desired_relative_pose.tolist(),
        "eps": _scalar_or_list(self.eps),
    }
    RelativeAffineTaskSpaceEqualityConstraint.from_dict = classmethod(
        lambda cls, d: cls(
            list(d["frame_names"]),
            np.asarray(d["mat"], dtype=float),
            np.asarray(d["rel_pose"], dtype=float),
            _from_scalar_or_array(d.get("eps", 1e-3)),
        )
    )

    RelativeAffineTaskSpaceInequalityConstraint.to_dict = lambda self: {
        "frame_names": list(self.frames),
        "mat": self.mat.tolist(),
        "rel_pose": self.desired_relative_pose.tolist(),
    }
    RelativeAffineTaskSpaceInequalityConstraint.from_dict = classmethod(
        lambda cls, d: cls(
            list(d["frame_names"]),
            np.asarray(d["mat"], dtype=float),
            np.asarray(d["rel_pose"], dtype=float),
        )
    )

    AffineConfigurationSpaceEqualityConstraint.to_dict = lambda self: {
        "projection_matrix": self.mat.tolist(),
        "pose": self.constraint_pose.tolist(),
        "eps": _scalar_or_list(self.eps),
    }
    AffineConfigurationSpaceEqualityConstraint.from_dict = classmethod(
        lambda cls, d: cls(
            np.asarray(d["projection_matrix"], dtype=float),
            np.asarray(d["pose"], dtype=float),
            _from_scalar_or_array(d.get("eps", 1e-3)),
        )
    )

    AffineConfigurationSpaceInequalityConstraint.to_dict = lambda self: {
        "projection_matrix": self.mat.tolist(),
        "pose": self.constraint_pose.tolist(),
        "eps": _scalar_or_list(self.eps),
    }
    AffineConfigurationSpaceInequalityConstraint.from_dict = classmethod(
        lambda cls, d: cls(
            np.asarray(d["projection_matrix"], dtype=float),
            np.asarray(d["pose"], dtype=float),
            _from_scalar_or_array(d.get("eps", 1e-9)),
        )
    )

    AffineRelativeFrameOrientationConstraint.to_dict = lambda self: {
        "frame_names": list(self.frame_names),
        "vector": self.vector,
        "desired_orientation_vector": self.desired_orientation_vector.tolist(),
        "epsilon": _scalar_or_list(self.epsilon),
    }
    AffineRelativeFrameOrientationConstraint.from_dict = classmethod(
        lambda cls, d: cls(
            list(d["frame_names"]),
            d["vector"],
            np.asarray(d["desired_orientation_vector"], dtype=float),
            _from_scalar_or_array(d["epsilon"]),
        )
    )

    AffineFrameOrientationConstraint.to_dict = lambda self: {
        "frame_name": self.frame_name,
        "vector": self.vector,
        "desired_orientation_vector": self.desired_orientation_vector.tolist(),
        "epsilon": _scalar_or_list(self.epsilon),
    }
    AffineFrameOrientationConstraint.from_dict = classmethod(
        lambda cls, d: cls(
            d["frame_name"],
            d["vector"],
            np.asarray(d["desired_orientation_vector"], dtype=float),
            _from_scalar_or_array(d["epsilon"]),
        )
    )

    TaskSpacePathConstraint.to_dict = lambda self: {
        "frame_name": self.frame_name,
        "path": [np.asarray(p, dtype=float).tolist() for p in self.path],
        "mat": np.asarray(self.mat, dtype=float).tolist(),
        "epsilon": _scalar_or_list(self.epsilon),
    }
    TaskSpacePathConstraint.from_dict = classmethod(
        lambda cls, d: cls(
            d["frame_name"],
            [np.asarray(p, dtype=float) for p in d["path"]],
            np.asarray(d["mat"], dtype=float),
            _from_scalar_or_array(d["epsilon"]),
        )
    )

    ConfigurationSpacePathConstraint.to_dict = lambda self: {
        "path": [np.asarray(p, dtype=float).tolist() for p in self.path],
        "mat": np.asarray(self.mat, dtype=float).tolist(),
        "epsilon": _scalar_or_list(self.epsilon),
    }
    ConfigurationSpacePathConstraint.from_dict = classmethod(
        lambda cls, d: cls(
            [np.asarray(p, dtype=float) for p in d["path"]],
            np.asarray(d["mat"], dtype=float),
            _from_scalar_or_array(d["epsilon"]),
        )
    )

    FrameAxisConeConstraint.to_dict = lambda self: {
        "frame_name": self.frame_name,
        "axis": self.axis,
        "direction": self.direction.tolist(),
        "max_angle": float(self.max_angle),
        "eps": float(self.eps),
    }
    FrameAxisConeConstraint.from_dict = classmethod(
        lambda cls, d: cls(
            d["frame_name"],
            d["axis"],
            np.asarray(d["direction"], dtype=float),
            float(d["max_angle"]),
            float(d.get("eps", 1e-8)),
        )
    )


_attach_constraint_serialization()

CONSTRAINT_REGISTRY: Dict[str, type[Constraint]] = {
    "AffineTaskSpaceEqualityConstraint": AffineTaskSpaceEqualityConstraint,
    "AffineTaskSpaceInequalityConstraint": AffineTaskSpaceInequalityConstraint,
    "RelativeAffineTaskSpaceEqualityConstraint": RelativeAffineTaskSpaceEqualityConstraint,
    "RelativeAffineTaskSpaceInequalityConstraint": RelativeAffineTaskSpaceInequalityConstraint,
    "AffineConfigurationSpaceEqualityConstraint": AffineConfigurationSpaceEqualityConstraint,
    "AffineConfigurationSpaceInequalityConstraint": AffineConfigurationSpaceInequalityConstraint,
    "AffineRelativeFrameOrientationConstraint": AffineRelativeFrameOrientationConstraint,
    "AffineFrameOrientationConstraint": AffineFrameOrientationConstraint,
    "TaskSpacePathConstraint": TaskSpacePathConstraint,
    "ConfigurationSpacePathConstraint": ConfigurationSpacePathConstraint,
    "FrameAxisConeConstraint": FrameAxisConeConstraint,
}


def serialize_constraint(constraint: Constraint) -> Dict[str, Any]:
    name = type(constraint).__name__
    if name not in CONSTRAINT_REGISTRY:
        raise TypeError(f"Constraint type {name!r} is not serializable")
    return {"type": name, "data": constraint.to_dict()}


def deserialize_constraint(payload: Dict[str, Any]) -> Constraint:
    name = payload["type"]
    if name not in CONSTRAINT_REGISTRY:
        raise ValueError(f"Unsupported constraint type: {name!r}")
    return CONSTRAINT_REGISTRY[name].from_dict(payload["data"])

