import numpy as np

from abc import ABC, abstractmethod
import robotic

from dataclasses import dataclass
from typing import Optional, List
from scipy.spatial.transform import Rotation as R, Slerp
from scipy.interpolate import interp1d

import time

##########
# Note: might be a cooler demo if we also have skills that are 'env aware'
# might also be more interesting planning wise.
##########

# TODO:
# - enable choosing only subset of joints to plan for -> enables planning for e.g. grippers/dex hands
# - unify interface -> merge (t,q) into 'state' or somethign like that to make life easier

@dataclass
class SkillRolloutResult:
  trajectory: np.ndarray
  times: np.ndarray
  is_deterministic: bool = True
  branch_idx: Optional[int] = None # Which branch this rollout commits to (None=unimodal)

# abstract class for skills. 
class DeterministicBaseSkill(ABC):
  def __init__(self, joints, dt=0.1):
    self.joints = joints # Store joint names when passed by planner
    self.dt = dt

  @abstractmethod
  def step(self, q, env):
    pass

  # TODO: move to step itself? two return values?
  @abstractmethod
  def done(self, q, env):
    pass


  def rollout(self, q_init, task, all_joints, env, t0, max_steps=1000):
    """
    Rollout deterministic untimed skill till convergence
    """
    env.C.selectJoints(all_joints)
    q_orig = env.C.getJointState()
    q = q_init.copy()
    trajectory = [q]
    times = [t0]
    try:
      env.C.selectJoints(task.skill.joints) # Restrict to subspace
      for _ in range(max_steps):
          q = self.step(q, env)
          times.append(times[-1] + self.dt)
          trajectory.append(q)
          
          if self.done(q, env):
              break
    finally:
      env.C.selectJoints(all_joints) # Restore full space
      env.C.setJointState(q_orig)
    return SkillRolloutResult(
        trajectory=np.array(trajectory),
        times=np.array(times),
    )

# abstract class for stochastic skills.
class StochasticBaseSkill(ABC):
  def __init__(self, joints, dt=0.1):
    self.joints = joints
    self.dt = dt

  def _bridge_noise(self, n, dt_norm, time_left, noise_bound):
    sigma = noise_bound / np.sqrt(n)
    noise_var = sigma**2 * dt_norm * max(time_left - dt_norm, 0.0) / max(time_left, 1e-5)
    return np.random.normal(0, np.sqrt(noise_var), size=n)

  @abstractmethod
  def step(self, q, env):
    pass

  @abstractmethod
  def done(self, q, env):
    pass

  def rollout(self, q_init, task, all_joints, env, t0, max_steps=1000):
    """
    Rollout stochastic untimed skill till convergence or max_steps.
    """
    env.C.selectJoints(all_joints)
    q_orig = env.C.getJointState()
    q = q_init.copy()
    trajectory = [q]
    times = [t0]
    try:
      env.C.selectJoints(task.skill.joints)
      for _ in range(max_steps):
          q = self.step(q, env)
          times.append(times[-1] + self.dt)
          trajectory.append(q)
          
          if self.done(q, env):
              break
    finally:
      env.C.selectJoints(all_joints)
      env.C.setJointState(q_orig)
    return SkillRolloutResult(
        trajectory=np.array(trajectory),
        times=np.array(times),
    )

  def exact_branches(self, q_init, task, all_joints, env):
    """Optional hook for discrete-outcome skills to enumerate exact (prob, trajectory) pairs.

    Returns None by default so planners fall back to Monte Carlo rollouts.
    """
    return None

# abstract class for deterministic timed skills.
class BaseDeterministicTimedSkill(ABC):
  def __init__(self, joints, dt=0.01):
    self.joints = joints
    self.dt = dt

  # TODO: should likely simply merge q and t to 'state'
  @abstractmethod
  def step(self, t, q, env):
    raise NotImplementedError

  @abstractmethod
  def done(self, t, q, env):
    pass
  
  def rollout(self, q_init, task, all_joints, env, t0):
    """
    Rollout deterministic timed skill for fixed duration
    """
    env.C.selectJoints(all_joints)
    q_orig = env.C.getJointState()
    n_steps = max(1, round(self.duration / self.dt))
    q = q_init.copy()
    trajectory = [q]
    times = [t0]
    try:
      env.C.selectJoints(task.skill.joints) # Restrict to subspace
      for i in range(n_steps):
          t_norm = (i + 1) / n_steps
          q = self.step(t_norm, q, env)
          times.append(times[-1] + self.dt)
          trajectory.append(q)
          
          if self.done(t_norm, q, env):
              break
    finally:
      env.C.selectJoints(all_joints) # Restore full space
      env.C.setJointState(q_orig)
    return SkillRolloutResult(
        trajectory=np.array(trajectory),
        times=np.array(times),
    )

# abstract class for stochastic timed skills.
class BaseStochasticTimedSkill(ABC):
  def __init__(self, joints, dt=0.01):
    self.joints = joints
    self.dt = dt

  def _bridge_noise(self, n, dt_norm, time_left, noise_bound):
    sigma = noise_bound / np.sqrt(n)
    noise_var = sigma**2 * dt_norm * max(time_left - dt_norm, 0.0) / max(time_left, 1e-5)
    return np.random.normal(0, np.sqrt(noise_var), size=n)

  @abstractmethod
  def step(self, t, q, env):
    raise NotImplementedError

  @abstractmethod
  def done(self, t, q, env):
    pass

  def rollout(self, q_init, task, all_joints, env, t0):
    """
    Rollout stochastic timed skill for fixed duration
    """
    env.C.selectJoints(all_joints)
    q_orig = env.C.getJointState()
    n_steps = max(1, round(self.duration / self.dt))
    q = q_init.copy()
    trajectory = [q]
    times = [t0]
    try:
      env.C.selectJoints(task.skill.joints)
      for i in range(n_steps):
          t_norm = (i + 1) / n_steps
          q = self.step(t_norm, q, env)
          times.append(times[-1] + self.dt)
          trajectory.append(q)
          
          if self.done(t_norm, q, env):
              break
    finally:
      env.C.selectJoints(all_joints)
      env.C.setJointState(q_orig)
    return SkillRolloutResult(
        trajectory=np.array(trajectory),
        times=np.array(times),
        is_deterministic=False
    )

  def exact_branches(self, q_init, task, all_joints, env):
    """Optional hook for discrete-outcome skills to enumerate exact (prob, trajectory) pairs.

    Returns None by default so planners fall back to Monte Carlo rollouts.
    """
    return None
class EEPositionGoalReaching(DeterministicBaseSkill):
  def __init__(self, joints, goal, ee_name, dt=0.1, ik_gain=1.0):
    super().__init__(joints, dt=dt)

    self.goal_position = goal
    self.ee_name = ee_name
    self.ik_gain = ik_gain

    self.qdot_clip = 0.2

  def step(self, q, env):
    # get jacobian
    env.C.setJointState(q, self.joints)
    [err, jac] = env.C.eval(robotic.FS.position, [self.ee_name], 1, self.goal_position)
    
    # compute pid law
    q_dot = np.linalg.pinv(jac) @ err

    # integrate to get next pos
    q_new = q - self.ik_gain * q_dot
    return q_new

  def done(self, q, env):
    env.C.setJointState(q, self.joints)
    err = env.C.getFrame(self.ee_name).getPosition() - self.goal_position
    return bool(np.linalg.norm(err) < 1e-3)

# simple pid controller
class EEPoseGoalReaching(DeterministicBaseSkill):
  def __init__(self, joints, goal, ee_name, dt=0.1, ik_gain=1.0, scale_stepsize=False, max_step=0.5):
    super().__init__(joints, dt=dt)
    
    self.goal_pose = goal
    self.ee_name = ee_name
    self.ik_gain = ik_gain

    self.scale_stepsize = scale_stepsize
    self.max_step = max_step

  def step(self, q, env):
    # get jacobian
    env.C.setJointState(q, self.joints)

    ee_pose = env.C.getFrame(self.ee_name).getPose()

    mod_goal_pose = self.goal_pose * 1.
    if np.dot(ee_pose[3:], self.goal_pose[3:]) < 0:
      mod_goal_pose[3:] = -mod_goal_pose[3:]

    [err, jac] = env.C.eval(robotic.FS.pose, [self.ee_name], 1, mod_goal_pose)

    # compute pid law
    q_dot = np.linalg.pinv(jac) @ err

    if self.scale_stepsize:
      current_speed = np.linalg.norm(q_dot)
      if current_speed > self.max_step:
          q_dot = (q_dot / current_speed) * self.max_step

    # integrate to get next pos and clamp strictly inside env joint limits
    q_new = q - self.ik_gain * q_dot
    if hasattr(env, "limits") and hasattr(env, "get_joint_names"):
      idx = getattr(self, "_limit_idx", None)
      if idx is None or getattr(self, "_limit_env_id", None) != id(env):
        all_names = env.get_joint_names()
        name_to_i = {n: i for i, n in enumerate(all_names)}
        if all(j in name_to_i for j in self.joints):
          idx = np.asarray([name_to_i[j] for j in self.joints], dtype=np.int64)
        else:
          idx = False
        self._limit_idx = idx
        self._limit_env_id = id(env)
      if idx is not False:
        q_new = np.clip(q_new, env.limits[0, idx], env.limits[1, idx])

    return q_new

  def done(self, q, env):
    env.C.setJointState(q, self.joints)
    ee_pose = env.C.getFrame(self.ee_name).getPose()
    mod_goal_pose = self.goal_pose * 1.0
    if np.dot(ee_pose[3:], self.goal_pose[3:]) < 0:
      mod_goal_pose[3:] = -mod_goal_pose[3:]
    return bool(np.linalg.norm(ee_pose - mod_goal_pose) < 1e-3)

# Should probably do this for all the other pose reaching things as well
# This can for example be used for a handover
class RelativePoseReaching(DeterministicBaseSkill):
  def __init__(self, joints, frame_1_name, frame_2_name, transformation, dt=0.1):
    super().__init__(joints, dt=dt)
    
    self.frame_1_name = frame_1_name
    self.frame_2_name = frame_2_name
    self.relative_transformation = transformation

    # To deal with the double covering of the quaternions
    self.mod_rel_transformation = 1. * self.relative_transformation
    self.mod_rel_transformation[3:] = -self.mod_rel_transformation[3:]

  def step(self, q, env):
    env.C.setJointState(q, self.joints)

    # TODO: Pretty sure this could be done better??
    [err_1, jac_1] = env.C.eval(robotic.FS.poseRel, [self.frame_1_name, self.frame_2_name], 1, self.relative_transformation)
    [err_2, jac_2] = env.C.eval(robotic.FS.poseRel, [self.frame_1_name, self.frame_2_name], 1, self.mod_rel_transformation)

    if np.linalg.norm(err_1) < np.linalg.norm(err_2):
      q_dot = np.linalg.pinv(jac_1) @ err_1
    else:
      q_dot = np.linalg.pinv(jac_2) @ err_2

    # integrate to get next pos
    q_new = q - self.dt * q_dot
    
    return q_new

  def done(self, q, env):
    env.C.setJointState(q, self.joints)

    [err_1, jac_1] = env.C.eval(robotic.FS.poseRel, [self.frame_1_name, self.frame_2_name], 1, self.relative_transformation)
    [err_2, jac_2] = env.C.eval(robotic.FS.poseRel, [self.frame_1_name, self.frame_2_name], 1, self.mod_rel_transformation)

    if np.linalg.norm(err_1) < 1e-3 or np.linalg.norm(err_2) < 1e-3:
      return True

    return False

# question: can the mode be changed in a skill?
# or does it need to be two skills?
class VacuumGrasping(BaseDeterministicTimedSkill):
  def __init__(self, joints, box_pos):
    super().__init__(joints)


  def step(self, t, q, env):
    raise NotImplementedError

  def done(self, t, q, env):
    raise NotImplementedError

class EndEffectorPoseFollowing(BaseDeterministicTimedSkill):
  def __init__(self, joints, ee_name, poses, times=None, dt=0.01, ik_gain=0.1):
    super().__init__(joints, dt=dt)
    
    self.line_start_pos = line_start_pos
    self.line_goal_pos = line_goal_pos

    self.duration = 1
    self.ik_gain = ik_gain

    self.ee_name = ee_name

    self.poses = np.array(poses)
    num_poses = len(self.poses)
    
    if times is None:
        self.times = np.linspace(0,1,num_poses)
    else:
        self.times = np.array(times)
    
    self.pos_interp = interp1d(self.times, self.poses[:, :3], axis=0, kind='linear')

    self.key_rots = R.from_quat(self.poses[:, 3:], scalar_first=True)
    self.slerp = Slerp(self.times, self.key_rots)

  def _get_desired_obj_pose_at_time(self, t):
    t = np.clip(t, self.times[0], self.times[-1])
    
    # Interpolate position
    p_new = self.pos_interp(t)
    
    # Interpolate rotation
    R_t = self.slerp([t])[0]
    q = R_t.as_quat(scalar_first=True)

    return np.concatenate([p_new, q])    
    
  def step(self, t, q, env):
    # look up where we are on the trajctory
    desired_next_pos = self._get_desired_pose_at_time(t)

    q_new = 1. * q

    for _ in range(100):
      env.C.setJointState(q_new, self.joints)
      [err, jac] = env.C.eval(robotic.FS.pose, [self.ee_name], 1, desired_next_pos)

      # compute pid law
      q_dot = np.linalg.pinv(jac) @ err

      # integrate to get next pos
      q_new = q_new - self.ik_gain * q_dot
    
    return q_new

  def done(self, t, q, env):
    desired_next_pos = self._get_desired_pose_at_time(self.duration)

    env.C.setJointState(q, self.joints)
    [err, jac] = env.C.eval(robotic.FS.pose, [self.ee_name], 1, desired_next_pos)
    
    if np.linalg.norm(err) < 1e-3:
      return True

    return False

class EndEffectorPositionFollowing(BaseDeterministicTimedSkill):
  def __init__(self, joints, ee_name, positions, times=None, dt=0.01, ik_gain=1.0):
    super().__init__(joints, dt=dt)

    self.duration = 1
    self.ik_gain = ik_gain

    self.ee_name = ee_name

    self.positions = np.array(positions)
    num_poses = len(self.positions)
    
    if times is None:
        self.times = np.linspace(0,1,num_poses)
    else:
        self.times = np.array(times)
    
    self.pos_interp = interp1d(self.times, self.positions[:, :3], axis=0, kind='linear')

  def _get_desired_position_at_time(self, t):
    t = np.clip(t, self.times[0], self.times[-1])
    
    # Interpolate position
    p_new = self.pos_interp(t)

    return p_new

  def step(self, t, q, env):
    # look up where we are on the trajctory and get next position
    desired_position = self._get_desired_position_at_time(t)

    q_new = 1. * q
    for _ in range(100):
      env.C.setJointState(q_new, self.joints)
      [err, jac] = env.C.eval(robotic.FS.position, [self.ee_name], 1, desired_position)

      if np.linalg.norm(err) < 1e-3:
        break

      # compute pid law
      q_dot = np.linalg.pinv(jac) @ err

      # integrate to get next pos
      q_new = q_new - self.ik_gain * q_dot

    # env.C.view(False)
    # time.sleep(0.1)

    return q_new

  def done(self, t, q, env):
    desired_position = self._get_desired_position_at_time(self.duration)

    env.C.setJointState(q, self.joints)
    [err, jac] = env.C.eval(robotic.FS.position, [self.ee_name], 1, desired_position)

    if np.linalg.norm(err) < 1e-3:
      return True

    return False

def compute_end_effector_pose(obj_pose, transform):
  p_o = obj_pose[:3]
  q_o = obj_pose[3:]

  p_eo = transform[:3]
  q_eo = transform[3:]

  R_wo = R.from_quat(q_o, scalar_first=True)
  R_eo = R.from_quat(q_eo, scalar_first=True)

  # Invert EE→object
  R_oe = R_eo.inv()
  p_oe = -R_oe.apply(p_eo)

  # Compose: ^wT_e = ^wT_o * ^oT_e
  R_we = R_wo * R_oe
  p_we = p_o + R_wo.apply(p_oe)

  return np.concatenate([p_we, R_we.as_quat(scalar_first=True)])

# cool because it includes multiple robots.
class DualRobotGrasping(BaseDeterministicTimedSkill):
  """Skill for a given object trajectory, where the robots end effectors keep a constant 
  transformation to the object.
  """
  def __init__(self, joints, ee_names, transformations, poses, times=None, dt=0.01, ik_gain=1.0):
    super().__init__(joints, dt=dt)
    
    self.duration = 1
    self.max_num_ik_iters = 100
    self.ik_gain = ik_gain

    self.ee_names = ee_names

    # we assume that ee_pose + transformation == obj_pose
    self.transformation = transformations
    
    self.poses = np.array(poses)
    num_poses = len(self.poses)
    
    if times is None:
        self.times = np.linspace(0,1,num_poses)
    else:
        self.times = np.array(times)
    
    self.pos_interp = interp1d(self.times, self.poses[:, :3], axis=0, kind='linear')

    self.key_rots = R.from_quat(self.poses[:, 3:], scalar_first=True)
    self.slerp = Slerp(self.times, self.key_rots)

  def _get_desired_obj_pose_at_time(self, t):
    t = np.clip(t, self.times[0], self.times[-1])
    
    # Interpolate position
    p_new = self.pos_interp(t)
    
    # Interpolate rotation
    R_t = self.slerp([t])[0]
    q = R_t.as_quat(scalar_first=True)

    return np.concatenate([p_new, q])    
    
  def step(self, t, q, env):
    env.C.setJointState(q, self.joints)
    desired_pose = self._get_desired_obj_pose_at_time(t)
    q_new = q.copy()

    # # TODO (version 1) This implementation is somewhat inefficient/computationally expensive as is
    # for i in range(len(self.ee_names)):
    #   desired_ee_pose = compute_end_effector_pose(desired_pose, self.transformation[i])
      
    #   for j in range(self.max_num_ik_iters):
    #     env.C.setJointState(q_new, self.joints)
    #     [err, jac] = env.C.eval(robotic.FS.pose, [self.ee_names[i]], 1, desired_ee_pose)

    #     if np.linalg.norm(err) < 1e-3:
    #       break

    #     q_dot = np.linalg.pinv(jac) @ err
    #     q_new = q_new - self.ik_gain * q_dot # dt for rollout (traj discretization), not IK convergence

    # env.C.view(False)
    # time.sleep(0.1)

    # Hoist desired EE poses out of the IK loop and align quaternion double-cover!
    desired_ee_poses = [
        compute_end_effector_pose(desired_pose, self.transformation[i])
        for i in range(len(self.ee_names))
    ]
    for j in range(self.max_num_ik_iters):
      env.C.setJointState(q_new, self.joints)
      errs, jacs = [], []

      for i in range(len(self.ee_names)):
        ee_pose = env.C.getFrame(self.ee_names[i]).getPose()
        tgt = desired_ee_poses[i]
        if np.dot(ee_pose[3:], tgt[3:]) < 0:
          tgt = tgt.copy()
          tgt[3:] = -tgt[3:]
        [err, jac] = env.C.eval(robotic.FS.pose, [self.ee_names[i]], 1, tgt)
        errs.append(err)
        jacs.append(jac)

      err = np.concatenate(errs)
      if np.linalg.norm(err) < 1e-3:
        break
      jac = np.vstack(jacs)

      q_dot = np.linalg.pinv(jac) @ err
      q_new = q_new - self.ik_gain * q_dot

    return q_new

  def done(self, t, q, env):
    if t >= 1.0:
      return True

    return False

# basically the same thing as pose reaching, but with obstacle avoidance
class ModelBasedInsertion(DeterministicBaseSkill):
  def __init__(self, joints, goal, ee_name, dt=0.1):
    super().__init__(joints, dt=dt)
    
    self.goal_pose = goal
    self.ee_name = ee_name

    self.qdot_clip = 0.2

  def step(self, q, env):
    # get jacobian
    env.C.setJointState(q, self.joints)

    ee_pose = env.C.getFrame(self.ee_name).getPose()

    mod_goal_pose = self.goal_pose * 1.
    if np.dot(ee_pose[3:], self.goal_pose[3:]) < 0:
      mod_goal_pose[3:] = -mod_goal_pose[3:]

    [pose_err, pose_jac] = env.C.eval(robotic.FS.pose, [self.ee_name], 1, mod_goal_pose)

    # # TODO (Liam) double check -> idea: use nullspace (avoids fighting between pid and "collision"-corrector) and no need for 100 iterations..
    # # Check for collisions at current state
    # env.C.computeCollisions()
    # [coll_err, coll_jac] = env.C.eval(robotic.FS.accumulatedCollisions, [])
    
    # # Primary task: collision avoidance (want coll_err -> 0)
    # coll_pinv = np.linalg.pinv(coll_jac)
    # coll_q_dot = coll_pinv @ coll_err

    # # Secondary task: pose reaching (in null-space of collision avoidance task)
    # coll_null = np.eye(len(q)) - coll_pinv @ coll_jac
    # pose_jac_projected = pose_jac @ coll_null

    # # Compute pose velocity in nullspace (collision correction already applide)
    # pose_q_dot_null = np.linalg.pinv(pose_jac_projected) @ (pose_err - pose_jac @ coll_q_dot)

    # total_q_dot = coll_q_dot + pose_q_dot_null

    # # integrate to get next pos
    # q_new = q - self.dt * total_q_dot

    # return q_new

    # compute pid law
    pose_q_dot = np.linalg.pinv(pose_jac) @ pose_err

    # integrate to get next pos
    q_new = q - self.dt * pose_q_dot

    # correct position such that we are not in collision
    for _ in range(100):
      env.C.setJointState(q_new, self.joints)
      env.C.computeCollisions()
      [coll_err, coll_jac] = env.C.eval(robotic.FS.accumulatedCollisions, [])

      if np.linalg.norm(coll_err) < 1e-6:
        break
  
      coll_q_dot = np.linalg.pinv(coll_jac) @ coll_err
      q_new = q_new - coll_q_dot

    # env.C.setJointState(q_new, self.joints)
    # env.C.view(True)

    return q_new

  def done(self, q, env):
    env.C.setJointState(q, self.joints)
    ee_pose = env.C.getFrame(self.ee_name).getPose()
    mod_goal_pose = self.goal_pose * 1.0
    if np.dot(ee_pose[3:], self.goal_pose[3:]) < 0:
      mod_goal_pose[3:] = -mod_goal_pose[3:]
    return bool(np.linalg.norm(ee_pose - mod_goal_pose) < 1e-3)

class Insertion(StochasticBaseSkill):
  def __init__(self, joints, dt=0.1):
    super().__init__(joints, dt=dt)

  def step(self, q, env):
    # query the policy
    # onnx?
    # decide noise level ourselves?
    pass

  def done(self, q, env):
    raise NotImplementedError

class DexterousGrasping(StochasticBaseSkill):
  def __init__(self, joints, dt=0.1):
    super().__init__(joints, dt=dt)

  def step(self, q, env):
    pass

  def done(self, q, env):
    raise NotImplementedError

class Handover(DeterministicBaseSkill):
  def __init__(self, joints, dt=0.1):
    super().__init__(joints, dt=dt)

  def step(self, q, env):
    pass

  def done(self, q, env):
    raise NotImplementedError

class JogJoint(BaseDeterministicTimedSkill):
  """Skill for simple jogging (=moving a single joint in config space) of a joint
  at a given speed.
  """
  def __init__(self, joints, speed, idx, duration, dt=0.01):
    super().__init__(joints, dt=dt)
    
    self.speed = speed
    self.idx = idx
    self.duration = duration

  def step(self, t, q, env):
    qn = q.copy()
    qn[self.idx] += self.speed * self.dt
    return qn

  def done(self, t, q, env):
    #if t > self.duration:
    #print(t%10)
    if t >= 1.0:
      return True

    return False

# Scrwing should actually also go down compared to just joint jogging
# Technically based on sensor/force feedback
class Screw(DeterministicBaseSkill):
  def __init__(self, joints, speed, ee_name, dt=0.1):
    super().__init__(joints, dt=dt)
    
    self.speed = speed
    self.ee_name = ee_name

  def step(self, q, env):
    pass

  def done(self, q, env):
    raise NotImplementedError

# It might be more efficient to precompute/rollout a distribution compared to rolling it out
# in the planning loop.
class PrecomputedSkillDistribution(StochasticBaseSkill):
  """Stoachstic skill with precomputed end-distributions/precomputed trajectory distributions.
  Enables not requiring a learned/scripted function for the rollout.
  """
  def __init__(self, joints, dt=0.1):
    super().__init__(joints, dt=dt)
    
  def step(self, q, env):
    pass

  def done(self, q, env):
    raise NotImplementedError

# this can model bin picking form a bin where we do not care which item we take
# could e.g. be a bin of all the same objects, and we do not care
class StochasticBinPick(StochasticBaseSkill):
  def __init__(self, joints, dt=0.1):
    super().__init__(joints, dt=dt)

  def step(self, q, env):
    pass

  def done(self, q, env):
    raise NotImplementedError

# TODO stochastic skills
class DummyStochasticTimedSkill(BaseStochasticTimedSkill):
  def __init__(self, joints, goal_state, dt=0.01, noise_bound=0.2, is_deterministic=False, duration=1.0):
    super().__init__(joints, dt=dt)
    self.goal_state = np.array(goal_state)
    self.duration = duration
    self.noise_bound = noise_bound
    self.is_deterministic = is_deterministic

  def step(self, t, q, env):
    dt_norm = self.dt / self.duration
    time_left = 1.0 - t + dt_norm
    if time_left <= 1e-5:
      return self.goal_state.copy()
    
    # Ideal deterministic step towards goal 
    step_direction = (self.goal_state - q) / time_left * dt_norm
    
    if not self.is_deterministic:
      noise = self._bridge_noise(len(q), dt_norm, time_left, self.noise_bound)
    else:
      noise = 0.0
      
    q_new = q + step_direction + noise
    
    if t >= 1.0:
      q_new = self.goal_state.copy()
      
    return q_new

  def done(self, t, q, env):
    return t >= 1.0
  
class VariableDurationTimedSkill(BaseStochasticTimedSkill):
  def __init__(self, joints, goal_state, duration_min, duration_max, dt=0.05, distribution="uniform"):
    super().__init__(joints, dt=dt)
    self.goal_state = np.array(goal_state)
    self.duration_min = duration_min
    self.duration_max = duration_max
    self.duration = duration_max
    self.distribution = distribution
    self.is_deterministic = True # Motion is noise-free, only the timing is random

  def step(self, t, q, env):
    dt_norm = self.dt / self.duration
    time_left = 1.0 - t + dt_norm
    if time_left <= 1e-5:
      return self.goal_state.copy()

    # Ideal deterministic step toward the goal (no bridge noise)
    step_direction = (self.goal_state - q) / time_left * dt_norm
    q_new = q + step_direction

    if t >= 1.0:
      q_new = self.goal_state.copy()

    return q_new

  def done(self, t, q, env):
    return t >= 1.0

  def rollout(self, q_init, task, all_joints, env, t0):
    # Sample the completion time up front, then delegate to the fixed-duration base loop
    if self.distribution == "bimodal":
      duration_choice = float(np.random.choice([self.duration_min, self.duration_max]))
      branch = 0 if duration_choice == self.duration_min else 1
      self.duration = duration_choice
    else:
      self.duration = float(np.random.uniform(self.duration_min, self.duration_max))
      branch = None
    result = super().rollout(q_init, task, all_joints, env, t0)
    result.branch_idx = branch
    self.duration = self.duration_max  # restore default
    return result

  def exact_branches(self, q_init, task, all_joints, env):
    if not self.is_deterministic or self.distribution != "bimodal":
      return None
    orig = self.duration
    out = []
    try:
      for dur in (float(self.duration_min), float(self.duration_max)):
        self.duration = dur
        res = super().rollout(q_init, task, all_joints, env, t0=0.0)
        out.append((0.5, np.asarray(res.trajectory, dtype=np.float64)))
    finally:
      self.duration = orig
    return out

class VariableDurationEESkill(BaseStochasticTimedSkill):
  """
  Similar to VariableDurationTimedSkill, but interpolates in Euclidean space (using EEPoseGoalReaching)
  instead of joint space, moving the end effector to a target pose over a random duration
  """
  def __init__(self, joints, ee_name, goal_pose, duration_min, duration_max, dt=0.05, distribution="uniform", ik_gain=1.0, max_step=0.1):
    super().__init__(joints, dt=dt)
    self.ee_name = ee_name
    self.goal_pose = np.asarray(goal_pose, dtype=np.float64)
    self.duration_min = duration_min
    self.duration_max = duration_max
    self.duration = duration_max
    self.distribution = distribution
    self.is_deterministic = True

    self.servo = EEPoseGoalReaching(joints, self.goal_pose, ee_name, dt=dt, ik_gain=ik_gain, scale_stepsize=True, max_step=max_step)

  def step(self, t, q, env):
    dt_norm = self.dt / self.duration
    time_left = 1.0 - t + dt_norm
    if time_left <= 1e-5:
      return self.servo.step(q, env)

    env.C.setJointState(q, self.joints)
    current_pose = env.C.getFrame(self.ee_name).getPose()

    # Interpolate pose
    interp_pose = current_pose + (self.goal_pose - current_pose) * (dt_norm / time_left)
    if np.dot(current_pose[3:], self.goal_pose[3:]) < 0:
      interp_pose[3:] = current_pose[3:] + (-self.goal_pose[3:] - current_pose[3:]) * (dt_norm / time_left)

    interp_pose[3:] = interp_pose[3:] / np.linalg.norm(interp_pose[3:])

    self.servo.goal_pose = interp_pose
    q_new = self.servo.step(q, env)
    self.servo.goal_pose = self.goal_pose # restore

    return q_new

  def done(self, t, q, env):
    return t >= 1.0

  def rollout(self, q_init, task, all_joints, env, t0):
    if self.distribution == "bimodal":
      duration_choice = float(np.random.choice([self.duration_min, self.duration_max]))
      branch = 0 if duration_choice == self.duration_min else 1
      self.duration = duration_choice
    else:
      self.duration = float(np.random.uniform(self.duration_min, self.duration_max))
      branch = None
    result = super().rollout(q_init, task, all_joints, env, t0)
    result.branch_idx = branch
    self.duration = self.duration_max
    return result

  def exact_branches(self, q_init, task, all_joints, env):
    if not self.is_deterministic or self.distribution != "bimodal":
      return None
    orig = self.duration
    out = []
    try:
      for dur in (float(self.duration_min), float(self.duration_max)):
        self.duration = dur
        res = super().rollout(q_init, task, all_joints, env, t0=0.0)
        out.append((0.5, np.asarray(res.trajectory, dtype=np.float64)))
    finally:
      self.duration = orig
    return out

class DummyStochasticUntimedSkill(StochasticBaseSkill):
  """
  Untimed version of DummyStochasticSkill
  Moves towards goal_state with fixed step size and noise
  """
  def __init__(self, joints, goal_state, step_size=0.1, noise_bound=0.02, is_deterministic=False, dt=0.01):
    super().__init__(joints, dt=dt)
    self.goal_state = np.array(goal_state)
    self.step_size = step_size
    self.noise_bound = noise_bound
    self.is_deterministic = is_deterministic

  def step(self, q, env):
    dist = np.linalg.norm(self.goal_state - q)
    if dist <= self.step_size:
      return self.goal_state.copy()
    
    step_direction = (self.goal_state - q) / dist * self.step_size
    
    if not self.is_deterministic:
      noise = self._bridge_noise(len(q), self.step_size, dist, self.noise_bound)
    else:
      noise = 0.0
      
    q_new = q + step_direction + noise
    return q_new

  def done(self, q, env):
    dist = np.linalg.norm(self.goal_state - q)
    return dist <= 1e-3

class BimodalStochasticSkill(BaseStochasticTimedSkill):
  def __init__(self, joints, branches, dt=0.01, noise_bound=0.2, is_deterministic=False,
               duration=1.0, branch_dim=0, commit_eps=1e-3, branch_bias=0.5):
    super().__init__(joints, dt=dt)
    self.branches = [
      {"target": np.array(m["target"], dtype=np.float64), "arrival_frac": m["arrival_frac"]}
      for m in branches
    ]
    self.duration = duration
    self.noise_bound = noise_bound
    self.is_deterministic = is_deterministic
    self.branch_dim = branch_dim
    self.commit_eps = commit_eps
    self.branch_bias = branch_bias
    self.branch_idx = 0

  def step(self, t, q, env):
    branch = self.branches[self.branch_idx]

    target = branch["target"]
    arrival = branch["arrival_frac"]

    dt_norm = self.dt / self.duration
    time_left = arrival - t + dt_norm
    if time_left <= 1e-5:
      return target.copy()

    step_direction = (target - q) / time_left * dt_norm

    if not self.is_deterministic:
      noise = self._bridge_noise(len(q), dt_norm, time_left, self.noise_bound)
    else:
      noise = 0.0

    q_new = q + step_direction + noise

    if t >= arrival:
      q_new = target.copy()

    return q_new

  def done(self, t, q, env):
    branch = self.branches[self.branch_idx]
    return t >= branch["arrival_frac"]
  
  def rollout(self, q_init, task, all_joints, env, t0):
    v = q_init[self.branch_dim]
    if abs(v) < self.commit_eps:
      idx = 0 if np.random.uniform() < self.branch_bias else 1
    else:
      idx = 0 if v >= 0 else 1
    self.branch_idx = idx

    result = super().rollout(q_init, task, all_joints, env, t0)
    result.branch_idx = idx
    self.branch_idx = 0
    return result

class ReconvergingBimodalStochasticSkill(BaseStochasticTimedSkill):
  """
  Branches lead through 0..N waypoints and then re-converge onto one shared target.
  Covers both "reconverge with no intermediate waypoint" (branches=[{"waypoints": []}, ...])
  and "reconverge via a corridor of waypoints" (branches=[{"waypoints": [v1, v2]}, ...])
  """
  def __init__(self, joints, branches, target, dt=0.01, noise_bound=0.2, is_deterministic=False,
               duration=1.0, branch_dim=0, commit_eps=1e-3, branch_bias=0.5, checkpoint_times=None, durations=None, constant_speed=False):
    super().__init__(joints, dt=dt)
    self.branches = [
      {"waypoints": [np.array(w, dtype=np.float64) for w in b["waypoints"]]}
      for b in branches
    ]
    self.target = np.array(target, dtype=np.float64)
    self.duration = duration
    self.durations = durations
    self.noise_bound = noise_bound
    self.is_deterministic = is_deterministic
    self.branch_dim = branch_dim
    self.commit_eps = commit_eps
    self.branch_bias = branch_bias
    self.branch_idx = 0
    self.constant_speed = constant_speed
    
    n_checkpoints = len(self.branches[0]["waypoints"]) + 1 # + final target
    self.checkpoint_times = (
      np.asarray(checkpoint_times, dtype=np.float64) if checkpoint_times is not None
      else np.linspace(1.0 / n_checkpoints, 1.0, n_checkpoints)
    )

  def step(self, t, q, env):
    dt_norm = self.dt / self.duration

    checkpoints = self.branches[self.branch_idx]["waypoints"] + [self.target]

    seg = min(int(np.searchsorted(self.checkpoint_times, t, side="right")), len(checkpoints) - 1)
    current_target = checkpoints[seg]
    t_next = self.checkpoint_times[seg]

    time_left = max(t_next - t + dt_norm, 1e-5)
    step_direction = (current_target - q) / time_left * dt_norm

    if not self.is_deterministic:
      noise = self._bridge_noise(len(q), dt_norm, time_left, self.noise_bound)
    else:
      noise = 0.0
      
    q_new = q + step_direction + noise
    
    if t >= 1.0:
      q_new = self.target.copy()
      
    return q_new

  def done(self, t, q, env):
    return t >= 1.0

  def rollout(self, q_init, task, all_joints, env, t0):
    v = q_init[self.branch_dim]
    if abs(v) < self.commit_eps:
      idx = 0 if np.random.uniform() < self.branch_bias else 1
    else:
      idx = 0 if v >= 0 else 1
    self.branch_idx = idx
    if self.durations is not None:
      self.duration = self.durations[idx]

    if self.constant_speed:
      checkpoints = [q_init] + self.branches[idx]["waypoints"] + [self.target]
      dists = [np.linalg.norm(checkpoints[i+1] - checkpoints[i]) for i in range(len(checkpoints)-1)]
      total_dist = sum(dists)
      if total_dist > 1e-6:
          self.checkpoint_times = np.cumsum(dists) / total_dist
      else:
          n_checkpoints = len(self.branches[idx]["waypoints"]) + 1
          self.checkpoint_times = np.linspace(1.0 / n_checkpoints, 1.0, n_checkpoints)
    
    result = super().rollout(q_init, task, all_joints, env, t0)
    result.branch_idx = idx
    self.branch_idx = 0
    return result

class ReconvergingBimodalStochasticUntimedSkill(StochasticBaseSkill):
  """
  Untimed version of ReconvergingBimodalStochasticSkill: same branch/waypoint/target and the 
  same up-front branch draw, but driven by distance/step_size instead of a fixed duration
  """
  def __init__(self, joints, branches, target, dt=0.01, noise_bound=0.2, is_deterministic=False,
               step_size=0.02, branch_dim=0, commit_eps=1e-3, branch_bias=0.5):
    super().__init__(joints, dt=dt)
    self.branches = [
      {"waypoints": [np.array(w, dtype=np.float64) for w in b["waypoints"]]}
      for b in branches
    ]
    self.target = np.array(target, dtype=np.float64)
    self.step_size = step_size
    self.noise_bound = noise_bound
    self.is_deterministic = is_deterministic
    self.branch_dim = branch_dim
    self.commit_eps = commit_eps
    self.branch_bias = branch_bias
    self.branch_idx = 0
    self._current_wp = 0

  def step(self, q, env):
    checkpoints = self.branches[self.branch_idx]["waypoints"] + [self.target]
    current_target = checkpoints[self._current_wp]

    dist = np.linalg.norm(current_target - q)

    # Ensures we have (like in timed env) a snap to reach exact config of the final target
    if dist <= self.step_size:
      if self._current_wp < len(checkpoints) - 1:
        self._current_wp += 1
      return current_target.copy()

    step_direction = (current_target - q) / dist * self.step_size

    if not self.is_deterministic:
      noise = self._bridge_noise(len(q), self.step_size, dist, self.noise_bound)
    else:
      noise = np.zeros_like(q)

    return q + step_direction + noise

  def done(self, q, env):
    return np.linalg.norm(self.target - q) <= 1e-9 # Small as snaps are exact

  def rollout(self, q_init, task, all_joints, env, t0, max_steps=1000):
    v = q_init[self.branch_dim]
    if abs(v) < self.commit_eps:
      idx = 0 if np.random.uniform() < self.branch_bias else 1
    else:
      idx = 0 if v >= 0 else 1
    self.branch_idx = idx
    self._current_wp = 0

    result = super().rollout(q_init, task, all_joints, env, t0, max_steps=max_steps)
    result.branch_idx = idx
    self.branch_idx = 0
    self._current_wp = 0
    return result

class StochasticEEGraspSkill(BaseStochasticTimedSkill):
    def __init__(
        self,
        joints,
        ee_name,
        grasp_pose_outcomes,
        standoff_pose_outcomes,
        outcome_probs=None,
        dt=0.05,
        duration=1.5,
        ik_gain=1.0,
        max_step=0.1,
    ):
        super().__init__(joints, dt=dt)

        def servo(pose):
            return EEPoseGoalReaching(
                joints,
                np.asarray(pose, dtype=np.float64),
                ee_name,
                dt=dt,
                ik_gain=ik_gain,
                scale_stepsize=True,
                max_step=max_step,
            )

        self.grasp_servos = [servo(p) for p in grasp_pose_outcomes]
        self.standoff_servos = [servo(p) for p in standoff_pose_outcomes]

        if outcome_probs is None:
            self.outcome_probs = np.ones(len(self.grasp_servos)) / len(
                self.grasp_servos
            )
        else:
            p = np.asarray(outcome_probs, dtype=np.float64)
            self.outcome_probs = p / p.sum()

        self.duration = duration
        self.branch_idx = 0
        self._reached_standoff = False

    def step(self, t, q, env):
        i = self.branch_idx
        if not self._reached_standoff:
            if self.standoff_servos[i].done(q, env):
                self._reached_standoff = True
                
        servo = self.grasp_servos[i] if self._reached_standoff else self.standoff_servos[i]
        return servo.step(q, env)

    def done(self, t, q, env):
        if t >= 1.0:
            return True
        return self.grasp_servos[self.branch_idx].done(q, env)

    def rollout(self, q_init, task, all_joints, env, t0):
        self.branch_idx = int(
            np.random.choice(len(self.outcome_probs), p=self.outcome_probs)
        )
        self._reached_standoff = False
        result = super().rollout(q_init, task, all_joints, env, t0)
        result.branch_idx = self.branch_idx
        self.branch_idx = 0
        return result

    def exact_branches(self, q_init, task, all_joints, env):
        out = []
        orig_idx = self.branch_idx
        try:
            for idx, prob in enumerate(self.outcome_probs):
                if prob <= 0.0:
                    continue
                self.branch_idx = idx
                self._reached_standoff = False
                res = super().rollout(q_init, task, all_joints, env, t0=0.0)
                out.append((float(prob), np.asarray(res.trajectory, dtype=np.float64)))
        finally:
            self.branch_idx = orig_idx
            self._reached_standoff = False
        return out