"""Ambitious stress-test environments for deterministic and stochastic skill planning.

Environments registered here:
1. `rai.stress_seq_stacking_6r_9b` & `rai.stress_dep_stacking_6r_9b`:
   6 UR10 arms (36 DoF!) stacking 9 boxes with stochastic pick durations under
   Sequence and DependencyGraph mode logic. Stresses high-DoF SIMD collision
   checking, high-branching mode graphs, dead-end pruning, and fast Phase-A seeding.
2. `rai.stress_retry_grasp_2r`:
   Dual-arm 3D manipulation with `StochasticRetryGraspSkill` (grasp fails with
   p=0.40, retracts to standoff, shifts laterally, and retries up to 3 attempts).
   Stresses multimodal long-tail horizons and spatial re-visitation (cyclic/non-monotone).
3. `rai.stress_continuous_jitter_2r`:
   Dual-arm 3D manipulation with `ContinuousJitterEESkill` (continuous truncated
   lognormal duration in [1.0s, 4.0s] + continuous 3D spatial Gaussian wobble).
   Stresses genuine Monte Carlo binning, multi-sample collision masks, Lazy-MDP
   swept-edge certification, and online execution fallback.
4. `rai.stress_coupled_3r_bystander`:
   3 UR10 arms (18 DoF) where `a1_ur_` and `a2_ur_` execute a coupled 2-robot
   (12-DoF active!) bimodal-arc stochastic transport skill across the shared
   workspace while bystander arm `a3_ur_` concurrently navigates pick-and-place
   tasks across the same workspace.
"""
from __future__ import annotations

import math
import random
from typing import List, Optional

import numpy as np
import robotic as ry

from multi_robot_multi_goal_planning.problems.core.registry import register
from multi_robot_multi_goal_planning.problems.core.dependency_graph import DependencyGraph
from multi_robot_multi_goal_planning.problems.core.goals import SingleGoal
from multi_robot_multi_goal_planning.problems.planning_env import (
    BaseModeLogic,
    DependencyGraphMixin,
    DependencyType,
    SafePoseType,
    SequenceMixin,
    Task,
)
from multi_robot_multi_goal_planning.problems.rai import rai_config
from multi_robot_multi_goal_planning.problems.rai.rai_skill_envs import (
    rai_stochastic_stacking_base,
)
from multi_robot_multi_goal_planning.problems.rai_base_env import rai_env
from multi_robot_multi_goal_planning.problems.skills import (
    BaseStochasticTimedSkill,
    SkillRolloutResult,
)


# ---------------------------------------------------------------------------
# New Stress-Test Stochastic Skills
# ---------------------------------------------------------------------------


class StochasticRetryGraspSkill(BaseStochasticTimedSkill):
    """Stochastic grasp skill with physically realistic angled failure & retry loops.

    Each attempt descends toward `q_grasp` over `attempt_duration` seconds. With
    probability `p_fail` (up to `max_attempts - 1` failures), the grasp misses at
    an off-axis near-box pose `q_miss_k`, retracts cleanly, re-orients the end
    effector to a distinct KOMO-solved angled approach standoff `q_standoff_{k+1}`
    (rotated wrist yaw + tilted approach axis), and re-approaches from the new
    angle until seating cleanly onto `q_grasp`.
    """

    def __init__(
        self,
        joints: List[str],
        q_standoff: np.ndarray,
        q_grasp: np.ndarray,
        p_fail: float = 0.40,
        max_attempts: int = 3,
        attempt_duration: float = 1.2,
        retract_duration: float = 0.9,
        retry_duration: Optional[float] = None,
        bump_dwell: float = 0.0,
        local_backoff: bool = False,
        reapproach_jitter: float = 0.08,
        attempt_standoffs: Optional[List[np.ndarray]] = None,
        attempt_misses: Optional[List[np.ndarray]] = None,
        dt: float = 0.05,
    ):
        super().__init__(joints, dt=dt)
        self.q_standoff = np.asarray(q_standoff, dtype=np.float64).copy()
        self.q_grasp = np.asarray(q_grasp, dtype=np.float64).copy()
        self.p_fail = float(p_fail)
        self.max_attempts = max(1, int(max_attempts))
        self.attempt_duration = float(attempt_duration)
        self.retract_duration = float(retract_duration)
        self.retry_duration = (
            float(retry_duration) if retry_duration is not None else float(attempt_duration)
        )
        self.bump_dwell = float(bump_dwell)
        self.local_backoff = bool(local_backoff)
        self.reapproach_jitter = float(reapproach_jitter)
        self.attempt_standoffs = (
            [np.asarray(q, dtype=np.float64).copy() for q in attempt_standoffs]
            if attempt_standoffs is not None
            else None
        )
        self.attempt_misses = (
            [np.asarray(q, dtype=np.float64).copy() for q in attempt_misses]
            if attempt_misses is not None
            else None
        )
        self.duration = self.attempt_duration
        self.is_deterministic = False
        self._active_waypoints: Optional[np.ndarray] = None

    def _smoothstep(self, ts: np.ndarray) -> np.ndarray:
        return 3.0 * (ts ** 2) - 2.0 * (ts ** 3)

    def _build_attempt_trajectory(self, q_init: np.ndarray, n_attempts: int) -> np.ndarray:
        n_desc0 = max(2, int(round(self.attempt_duration / self.dt)))
        n_desc_retry = max(2, int(round(self.retry_duration / self.dt)))
        n_retr = max(2, int(round(self.retract_duration / self.dt)))
        n_dwell = max(0, int(round(self.bump_dwell / self.dt)))
        segs = [q_init.copy()[None, :]]
        q_cur = q_init.copy()

        for att in range(n_attempts):
            is_final = (att + 1 == n_attempts)
            if not is_final and self.attempt_misses is not None and att < len(self.attempt_misses):
                q_target = self.attempt_misses[att]
            else:
                q_target = self.q_grasp

            n_desc = n_desc0 if att == 0 else n_desc_retry
            ts = self._smoothstep(np.linspace(0.0, 1.0, n_desc + 1)[1:])
            if self.local_backoff or att == 0:
                # Direct, crisp linear-in-joint smoothstep descent (no sweeping arc)
                pts = (1.0 - ts)[:, None] * q_cur[None, :] + ts[:, None] * q_target[None, :]
            elif self.attempt_standoffs is not None:
                q_mid = 0.55 * q_cur + 0.45 * q_target
                pts = (
                    ((1.0 - ts) ** 2)[:, None] * q_cur[None, :]
                    + (2.0 * (1.0 - ts) * ts)[:, None] * q_mid[None, :]
                    + (ts ** 2)[:, None] * q_target[None, :]
                )
            else:
                offset = np.zeros_like(q_cur)
                offset[0] = self.reapproach_jitter * (1.0 if att % 2 == 1 else -1.0)
                offset[1] = -0.5 * self.reapproach_jitter
                q_mid = 0.5 * (q_cur + q_target) + offset
                pts = (
                    ((1.0 - ts) ** 2)[:, None] * q_cur[None, :]
                    + (2.0 * (1.0 - ts) * ts)[:, None] * q_mid[None, :]
                    + (ts ** 2)[:, None] * q_target[None, :]
                )
            segs.append(pts)
            q_cur = q_target.copy()

            if not is_final:
                # Brief tactile contact/bump hesitation before local micro-lift
                if n_dwell > 0:
                    segs.append(np.repeat(q_cur[None, :], n_dwell, axis=0))
                if (
                    self.attempt_standoffs is not None
                    and (att + 1) < len(self.attempt_standoffs)
                ):
                    q_retract = self.attempt_standoffs[att + 1].copy()
                else:
                    q_retract = self.q_standoff.copy()
                    q_retract[0] += self.reapproach_jitter * (0.6 if att % 2 == 0 else -0.6)
                ts_r = self._smoothstep(np.linspace(0.0, 1.0, n_retr + 1)[1:])
                if self.local_backoff:
                    # Short local vertical backoff directly above the object (no sky-high dance)
                    pts_r = (1.0 - ts_r)[:, None] * q_cur[None, :] + ts_r[:, None] * q_retract[None, :]
                else:
                    q_lift = 0.5 * (self.q_standoff + q_retract)
                    pts_r = (
                        ((1.0 - ts_r) ** 2)[:, None] * q_cur[None, :]
                        + (2.0 * (1.0 - ts_r) * ts_r)[:, None] * q_lift[None, :]
                        + (ts_r ** 2)[:, None] * q_retract[None, :]
                    )
                segs.append(pts_r)
                q_cur = q_retract

        return np.vstack(segs)

    def sample_duration(self) -> float:
        n_att = 1
        while n_att < self.max_attempts and np.random.uniform() < self.p_fail:
            n_att += 1
        return (
            self.attempt_duration
            + (n_att - 1) * (self.bump_dwell + self.retract_duration + self.retry_duration)
        )

    def step(self, t, q, env):
        # Fallback step for step-by-step callers (RRTSkills kinodynamic expansion)
        return (1.0 - t) * self.q_standoff + t * self.q_grasp

    def done(self, t, q, env):
        return t >= 1.0

    def rollout(self, q_init, task, all_joints, env, t0=0.0):
        n_att = 1
        while n_att < self.max_attempts and np.random.uniform() < self.p_fail:
            n_att += 1
        traj = self._build_attempt_trajectory(np.asarray(q_init, dtype=np.float64), n_att)
        times = t0 + np.arange(len(traj), dtype=np.float64) * self.dt
        res = SkillRolloutResult(trajectory=traj, times=times, is_deterministic=False, branch_idx=n_att - 1)
        return res

    def exact_branches(self, q_init, task, all_joints, env):
        q0 = np.asarray(q_init, dtype=np.float64)
        out = []
        rem = 1.0
        for n_att in range(1, self.max_attempts + 1):
            p = rem if n_att == self.max_attempts else rem * (1.0 - self.p_fail)
            rem -= p
            if p > 0.0:
                out.append((float(p), self._build_attempt_trajectory(q0, n_att)))
        return out


class StochasticVarDurationGraspSkill(BaseStochasticTimedSkill):
    """Smooth straight top-down grasp with discrete stochastic execution durations (no retries).

    Models visual-servoing / tactile-settling duration uncertainty along a single clean
    descent `q_standoff -> q_grasp` with exact discrete branches `(prob, duration)`.
    """

    def __init__(
        self,
        joints: List[str],
        q_standoff: np.ndarray,
        q_grasp: np.ndarray,
        durations: Tuple[float, ...] = (0.85, 1.45, 2.35),
        probs: Tuple[float, ...] = (0.55, 0.30, 0.15),
        dt: float = 0.05,
    ):
        super().__init__(joints, dt=dt)
        self.q_standoff = np.asarray(q_standoff, dtype=np.float64).copy()
        self.q_grasp = np.asarray(q_grasp, dtype=np.float64).copy()
        self.durations = tuple(float(d) for d in durations)
        p_arr = np.asarray(probs, dtype=np.float64)
        self.probs = tuple(float(x) for x in (p_arr / p_arr.sum()))
        self.duration = float(sum(p * d for p, d in zip(self.probs, self.durations)))
        self.is_deterministic = False

    def _build_traj(self, q_init: np.ndarray, dur: float) -> np.ndarray:
        n_steps = max(2, int(round(dur / self.dt)))
        ts = np.linspace(0.0, 1.0, n_steps + 1)
        s = 3.0 * (ts ** 2) - 2.0 * (ts ** 3)
        traj = (1.0 - s)[:, None] * q_init[None, :] + s[:, None] * self.q_grasp[None, :]
        traj[0] = q_init
        traj[-1] = self.q_grasp
        return traj

    def sample_duration(self) -> float:
        idx = int(np.random.choice(len(self.durations), p=self.probs))
        return self.durations[idx]

    def step(self, t, q, env):
        return (1.0 - t) * self.q_standoff + t * self.q_grasp

    def done(self, t, q, env):
        return t >= 1.0

    def rollout(self, q_init, task, all_joints, env, t0=0.0):
        idx = int(np.random.choice(len(self.durations), p=self.probs))
        traj = self._build_traj(np.asarray(q_init, dtype=np.float64), self.durations[idx])
        times = t0 + np.arange(len(traj), dtype=np.float64) * self.dt
        return SkillRolloutResult(trajectory=traj, times=times, is_deterministic=False, branch_idx=idx)

    def exact_branches(self, q_init, task, all_joints, env):
        q0 = np.asarray(q_init, dtype=np.float64)
        return [(p, self._build_traj(q0, d)) for p, d in zip(self.probs, self.durations)]


class ContinuousJitterEESkill(BaseStochasticTimedSkill):
    """Continuous-duration + continuous 3D spatial-jitter manipulation skill.

    Draws a continuous duration from a truncated lognormal distribution in
    `[duration_min, duration_max]` and adds a smooth continuous Gaussian spatial
    wobble (`sin(pi * s) * delta_q`) that vanishes at endpoints `s=0` and `s=1`.
    Cannot be collapsed to 2 discrete branches — tests genuine MC nature-set
    binning, multi-sample collision masks, and Lazy-MDP swept-edge safety.
    """

    def __init__(
        self,
        joints: List[str],
        q_standoff: np.ndarray,
        q_grasp: np.ndarray,
        duration_min: float = 1.0,
        duration_max: float = 4.0,
        lognorm_mu: float = 0.65,
        lognorm_sigma: float = 0.45,
        joint_jitter_std: float = 0.12,
        dt: float = 0.05,
    ):
        super().__init__(joints, dt=dt)
        self.q_standoff = np.asarray(q_standoff, dtype=np.float64).copy()
        self.q_grasp = np.asarray(q_grasp, dtype=np.float64).copy()
        self.duration_min = float(duration_min)
        self.duration_max = float(duration_max)
        self.lognorm_mu = float(lognorm_mu)
        self.lognorm_sigma = float(lognorm_sigma)
        self.joint_jitter_std = float(joint_jitter_std)
        self.duration = 0.5 * (self.duration_min + self.duration_max)
        self.is_deterministic = False

    def sample_duration(self) -> float:
        d = float(np.random.lognormal(self.lognorm_mu, self.lognorm_sigma))
        return float(np.clip(d, self.duration_min, self.duration_max))

    def step(self, t, q, env):
        return (1.0 - t) * self.q_standoff + t * self.q_grasp

    def done(self, t, q, env):
        return t >= 1.0

    def rollout(self, q_init, task, all_joints, env, t0=0.0):
        q0 = np.asarray(q_init, dtype=np.float64)
        dur = self.sample_duration()
        n_steps = max(2, int(round(dur / self.dt)))
        ts = np.linspace(0.0, 1.0, n_steps + 1)
        # Smooth continuous joint-space excursion: lateral base yaw + gentle upward
        # shoulder clearance + wrist variation, tapering smoothly as sin^2(pi*t) so
        # the arm sweeps a continuous 3D jitter volume without plunging into the table.
        delta = np.zeros_like(q0)
        if len(q0) >= 1:
            delta[0] = np.clip(
                np.random.normal(0.0, self.joint_jitter_std),
                -1.8 * self.joint_jitter_std,
                1.8 * self.joint_jitter_std,
            )
        if len(q0) >= 2:
            # Upward-biased shoulder perturbation keeps EE clear of table/box rims
            delta[1] = -abs(np.clip(np.random.normal(0.0, 0.55 * self.joint_jitter_std), -0.10, 0.10))
        if len(q0) >= 3:
            delta[2] = np.clip(np.random.normal(0.0, 0.40 * self.joint_jitter_std), -0.06, 0.06)
        bell = (np.sin(math.pi * ts) ** 2)[:, None]
        traj = (1.0 - ts)[:, None] * q0[None, :] + ts[:, None] * self.q_grasp[None, :] + bell * delta[None, :]
        traj[0] = q0
        traj[-1] = self.q_grasp
        times = t0 + np.arange(len(traj), dtype=np.float64) * self.dt
        return SkillRolloutResult(trajectory=traj, times=times, is_deterministic=False)


class StochasticCoupledDualArmSkill(BaseStochasticTimedSkill):
    """Coupled 2-robot (12-DoF active) bimodal-arc stochastic skill.

    Two arms simultaneously sweep from `q_init` to `q_goal` along one of two
    stochastic arcs (branch 0: fast low-retracted sweep; branch 1: slow high/wide
    sweep) with small continuous perturbation, forcing a 3rd bystander arm to
    reactively observe the committed arc and thread through the free corridor.
    """

    def __init__(
        self,
        joints: List[str],
        q_start: np.ndarray,
        q_goal: np.ndarray,
        mid_offsets: List[np.ndarray],
        durations: List[float],
        branch_probs: Optional[List[float]] = None,
        jitter_std: float = 0.04,
        dt: float = 0.05,
    ):
        super().__init__(joints, dt=dt)
        self.q_start = np.asarray(q_start, dtype=np.float64).copy()
        self.q_goal = np.asarray(q_goal, dtype=np.float64).copy()
        self.mid_offsets = [np.asarray(o, dtype=np.float64).copy() for o in mid_offsets]
        self.durations = [float(d) for d in durations]
        probs = (
            np.ones(len(durations), dtype=np.float64) / len(durations)
            if branch_probs is None
            else np.asarray(branch_probs, dtype=np.float64)
        )
        self.branch_probs = probs / probs.sum()
        self.jitter_std = float(jitter_std)
        self.duration = float(np.mean(self.durations))
        self.is_deterministic = False

    def sample_duration(self) -> float:
        idx = int(np.random.choice(len(self.durations), p=self.branch_probs))
        return self.durations[idx]

    def step(self, t, q, env):
        return (1.0 - t) * self.q_start + t * self.q_goal

    def done(self, t, q, env):
        return t >= 1.0

    def rollout(self, q_init, task, all_joints, env, t0=0.0):
        q0 = np.asarray(q_init, dtype=np.float64)
        idx = int(np.random.choice(len(self.durations), p=self.branch_probs))
        dur = self.durations[idx]
        n_steps = max(2, int(round(dur / self.dt)))
        ts = np.linspace(0.0, 1.0, n_steps + 1)
        bell = np.sin(math.pi * ts)[:, None]
        noise = np.clip(
            np.random.normal(0.0, self.jitter_std, size=q0.shape),
            -2.0 * self.jitter_std,
            2.0 * self.jitter_std,
        )
        q_mid_delta = self.mid_offsets[idx] + noise
        traj = (
            (1.0 - ts)[:, None] * q0[None, :]
            + ts[:, None] * self.q_goal[None, :]
            + bell * q_mid_delta[None, :]
        )
        traj[0] = q0
        traj[-1] = self.q_goal
        times = t0 + np.arange(len(traj), dtype=np.float64) * self.dt
        res = SkillRolloutResult(trajectory=traj, times=times, is_deterministic=False, branch_idx=idx)
        return res


# ---------------------------------------------------------------------------
# 1. 6-Robot (36-DoF), 9-Box Stochastic Stacking (Sequence & Dependency)
# ---------------------------------------------------------------------------


@register([("rai.stress_seq_stacking_6r_9b", {"num_robots": 6, "num_boxes": 9})])
class rai_stress_seq_stacking_6r_9b(SequenceMixin, rai_stochastic_stacking_base):
    def __init__(self, num_robots: int = 6, num_boxes: int = 9, noise: float = 1.0, seed: int = 0):
        rai_stochastic_stacking_base.__init__(
            self,
            num_robots=num_robots,
            num_boxes=num_boxes,
            skill_place=False,
            noise=noise,
            seed=seed,
            num_stacks=1,
            spread_picks=True,
            spread_pick_fraction=0.45,
        )
        sequence_names = []
        placed = set()
        for place_name in self.place_tasks_in_order:
            if place_name in placed:
                continue
            for r, chains in self.robot_chains.items():
                for chain in chains:
                    if chain[-1] == place_name:
                        sequence_names.extend(chain)
                        placed.add(place_name)
        for home_name in self.home_names:
            sequence_names.append(home_name)
        sequence_names.append("terminal")
        self.sequence = self._make_sequence_from_names(sequence_names)
        BaseModeLogic.__init__(self)
        self.prev_mode = self.start_mode


@register([("rai.stress_dep_stacking_6r_9b", {"num_robots": 6, "num_boxes": 9})])
class rai_stress_dep_stacking_6r_9b(DependencyGraphMixin, rai_stochastic_stacking_base):
    def __init__(self, num_robots: int = 6, num_boxes: int = 9, noise: float = 1.0, seed: int = 0):
        rai_stochastic_stacking_base.__init__(
            self,
            num_robots=num_robots,
            num_boxes=num_boxes,
            skill_place=False,
            noise=noise,
            seed=seed,
            num_stacks=1,
            spread_picks=True,
            spread_pick_fraction=0.45,
        )
        self.graph = DependencyGraph()
        for dependent, dependency in self.chain_edges:
            self.graph.add_dependency(dependent, dependency)
        for lower, upper_head in zip(self.place_tasks_in_order, self.place_chain_heads[1:]):
            self.graph.add_dependency(upper_head, lower)
        for home_name in self.home_names:
            self.graph.add_dependency("terminal", home_name)
        BaseModeLogic.__init__(self)
        self.prev_mode = self.start_mode
        self.spec.dependency = DependencyType.UNORDERED


# ---------------------------------------------------------------------------
# 2. Retry-Loop Grasp Skill 3D Manipulation (2R, 4 Boxes, Dependency)
# ---------------------------------------------------------------------------


@register([("rai.stress_retry_grasp_2r", {})])
class rai_stress_retry_grasp_2r(DependencyGraphMixin, rai_env):
    def __init__(self, num_robots: int = 2, num_boxes: int = 4, seed: int = 0):
        random.seed(seed)
        np.random.seed(seed)
        self.C, keyframes, self.robots = rai_config.make_box_stacking_env(
            num_robots,
            num_boxes,
            skill_starts=True,
            round_robin_assignment=True,
            num_stacks=1,
            spread_picks=True,
            spread_pick_fraction=0.45,
        )
        rai_env.__init__(self)
        self.manipulating_env = True
        home_pose = self.C.getJointState()
        self.tasks = []
        last_task = {r: None for r in self.robots}
        chain_edges = []
        place_order = []
        place_heads = []

        from multi_robot_multi_goal_planning.problems.rai.rai_config import solve_komo_problem

        def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            w1, x1, y1, z1 = a
            w2, x2, y2, z2 = b
            q = np.array([
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ], dtype=np.float64)
            n = float(np.linalg.norm(q))
            return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])

        def _axis_angle_quat(axis: np.ndarray, angle_deg: float) -> np.ndarray:
            rad = 0.5 * math.radians(angle_deg)
            ax = np.asarray(axis, dtype=np.float64)
            ax = ax / max(1e-12, float(np.linalg.norm(ax)))
            return np.array([math.cos(rad), *(math.sin(rad) * ax)], dtype=np.float64)

        def _solve_pose_ik(r_name: str, ee: str, target_pose: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
            c_tmp = ry.Config()
            c_tmp.addConfigurationCopy(self.C)
            c_tmp.selectJointsBySubtree(c_tmp.getFrame(r_name + "base"))
            ik = ry.KOMO(c_tmp, phases=1, slicesPerPhase=1, kOrder=0, enableCollisions=False)
            ik.addObjective([], ry.FS.pose, [ee], ry.OT.eq, [1e1], target=target_pose)
            ik.addObjective([], ry.FS.qItself, [], ry.OT.sos, [1e-1], target=q_ref)
            ret = solve_komo_problem(ik, 1, c_tmp, False, 1, -1.0)
            q_sol = np.asarray(ret[-1], dtype=np.float64) if (ret is not None and len(ret) > 0) else q_ref.copy()
            r_idx = self.robot_idx[r_name]
            lo = self.limits[0, r_idx] + 1e-4
            hi = self.limits[1, r_idx] - 1e-4
            return np.clip(q_sol, lo, hi)

        for count, (r, b, qs, g) in enumerate(keyframes):
            ee_name = r + "gripper_center"
            pick_name, place_name = f"{r}pick_{b}_{count}", f"{r}place_{b}_{count}"
            q_grasp = np.asarray(qs[0], dtype=np.float64)
            q_place = np.asarray(qs[1], dtype=np.float64)

            self.C.setJointState(q_grasp, self.robot_joints[r])
            grasp_pose = self.C.getFrame(ee_name).getPose().copy()
            grasp_quat = grasp_pose[3:].copy()

            # Attempt 0 standoff: nominal top-down (+20 cm Z)
            p_st0 = grasp_pose.copy()
            p_st0[2] += 0.20
            q_standoff = _solve_pose_ik(r, ee_name, p_st0, q_grasp)

            # Attempt 1 standoff: angled side approach (+45 deg yaw, +22 deg tilt, +8 cm lateral)
            p_st1 = grasp_pose.copy()
            p_st1[0] += 0.08
            p_st1[1] += 0.05
            p_st1[2] += 0.21
            q_rot1 = _quat_mul(_axis_angle_quat([0, 0, 1], 45.0), _axis_angle_quat([1, 0, 0], 22.0))
            p_st1[3:] = _quat_mul(q_rot1, grasp_quat)
            q_st1 = _solve_pose_ik(r, ee_name, p_st1, q_standoff)

            # Attempt 2 standoff: opposite angled approach (-45 deg yaw, -22 deg tilt, -8 cm lateral)
            p_st2 = grasp_pose.copy()
            p_st2[0] -= 0.08
            p_st2[1] -= 0.05
            p_st2[2] += 0.21
            q_rot2 = _quat_mul(_axis_angle_quat([0, 0, 1], -45.0), _axis_angle_quat([1, 0, 0], -22.0))
            p_st2[3:] = _quat_mul(q_rot2, grasp_quat)
            q_st2 = _solve_pose_ik(r, ee_name, p_st2, q_standoff)

            # Off-axis near-box miss poses (4.5 cm above box, slightly tilted so miss is clearly visible & collision-free)
            p_m0 = grasp_pose.copy()
            p_m0[0] += 0.025
            p_m0[2] += 0.045
            p_m0[3:] = _quat_mul(_axis_angle_quat([1, 0, 0], 14.0), grasp_quat)
            q_miss0 = _solve_pose_ik(r, ee_name, p_m0, q_grasp)

            p_m1 = grasp_pose.copy()
            p_m1[0] -= 0.025
            p_m1[1] += 0.020
            p_m1[2] += 0.045
            p_m1[3:] = _quat_mul(_quat_mul(_axis_angle_quat([0, 0, 1], 30.0), _axis_angle_quat([1, 0, 0], 18.0)), grasp_quat)
            q_miss1 = _solve_pose_ik(r, ee_name, p_m1, q_st1)

            self.C.setJointState(home_pose)

            pre_name = "pre_" + pick_name
            self.tasks.append(Task(pre_name, [r], SingleGoal(q_standoff)))
            retry_skill = StochasticRetryGraspSkill(
                joints=self.robot_joints[r],
                q_standoff=q_standoff,
                q_grasp=q_grasp,
                p_fail=0.40,
                max_attempts=3,
                attempt_duration=1.2,
                retract_duration=0.9,
                reapproach_jitter=0.07,
                attempt_standoffs=[q_standoff, q_st1, q_st2],
                attempt_misses=[q_miss0, q_miss1],
                dt=0.05,
            )
            self.tasks.append(
                Task(
                    pick_name,
                    [r],
                    initiation_goal=SingleGoal(q_standoff),
                    type="pick",
                    frames=[ee_name, b],
                    skill=retry_skill,
                )
            )
            self.tasks.append(
                Task(place_name, [r], SingleGoal(q_place), type="place", frames=["table", b])
            )

            chain = [pre_name, pick_name, place_name]
            chain_edges += list(zip(chain[1:], chain))
            if last_task[r] is not None:
                chain_edges.append((chain[0], last_task[r]))
            last_task[r] = place_name
            place_order.append(place_name)
            place_heads.append(place_name)

        home_names = []
        for r in self.robots:
            hname = f"{r}home"
            self.tasks.append(Task(hname, [r], SingleGoal(np.array(home_pose[self.robot_idx[r]]))))
            home_names.append(hname)
            if last_task[r] is not None:
                chain_edges.append((hname, last_task[r]))
        self.tasks.append(Task("terminal", self.robots, SingleGoal(home_pose)))

        self.collision_tolerance = 0.001
        self.collision_resolution = 0.005
        self.graph = DependencyGraph()
        for dep, req in chain_edges:
            self.graph.add_dependency(dep, req)
        for lower, upper_head in zip(place_order, place_heads[1:]):
            self.graph.add_dependency(upper_head, lower)
        for hname in home_names:
            self.graph.add_dependency("terminal", hname)
        BaseModeLogic.__init__(self)
        self.prev_mode = self.start_mode
        self.spec.home_pose = SafePoseType.HAS_SAFE_HOME_POSE
        self.safe_pose = {r: np.array(home_pose[self.robot_idx[r]]) for r in self.robots}
        self.spec.dependency = DependencyType.UNORDERED


# ---------------------------------------------------------------------------
# 3. Continuous Lognormal-Duration + Spatial-Jitter 3D Manipulation (2R, 4B)
# ---------------------------------------------------------------------------


@register([("rai.stress_continuous_jitter_2r", {})])
class rai_stress_continuous_jitter_2r(DependencyGraphMixin, rai_env):
    def __init__(self, num_robots: int = 2, num_boxes: int = 4, seed: int = 0):
        random.seed(seed)
        np.random.seed(seed)
        self.C, keyframes, self.robots = rai_config.make_box_stacking_env(
            num_robots,
            num_boxes,
            skill_starts=True,
            round_robin_assignment=True,
            num_stacks=1,
            spread_picks=True,
            spread_pick_fraction=0.45,
        )
        rai_env.__init__(self)
        self.manipulating_env = True
        home_pose = self.C.getJointState()
        self.tasks = []
        last_task = {r: None for r in self.robots}
        chain_edges = []
        place_order = []
        place_heads = []

        from multi_robot_multi_goal_planning.problems.rai.rai_config import solve_komo_problem

        for count, (r, b, qs, g) in enumerate(keyframes):
            ee_name = r + "gripper_center"
            pick_name, place_name = f"{r}pick_{b}_{count}", f"{r}place_{b}_{count}"
            q_grasp = np.asarray(qs[0], dtype=np.float64)
            q_place = np.asarray(qs[1], dtype=np.float64)

            self.C.setJointState(q_grasp, self.robot_joints[r])
            grasp_pose = self.C.getFrame(ee_name).getPose()
            standoff_pose = grasp_pose.copy()
            standoff_pose[2] += 0.22

            c_tmp = ry.Config()
            c_tmp.addConfigurationCopy(self.C)
            c_tmp.selectJointsBySubtree(c_tmp.getFrame(r + "base"))
            ik = ry.KOMO(c_tmp, phases=1, slicesPerPhase=1, kOrder=0, enableCollisions=False)
            ik.addObjective([], ry.FS.pose, [ee_name], ry.OT.eq, [1e1], target=standoff_pose)
            ik.addObjective([], ry.FS.qItself, [], ry.OT.sos, [1e-1], target=q_grasp)
            ret = solve_komo_problem(ik, 1, c_tmp, False, 1, -1.0)
            q_standoff = np.asarray(ret[-1], dtype=np.float64) if (ret is not None and len(ret) > 0) else q_grasp.copy()
            self.C.setJointState(home_pose)

            pre_name = "pre_" + pick_name
            self.tasks.append(Task(pre_name, [r], SingleGoal(q_standoff)))
            jitter_skill = ContinuousJitterEESkill(
                joints=self.robot_joints[r],
                q_standoff=q_standoff,
                q_grasp=q_grasp,
                duration_min=1.0,
                duration_max=4.0,
                lognorm_mu=0.65,
                lognorm_sigma=0.45,
                joint_jitter_std=0.10,
                dt=0.05,
            )
            self.tasks.append(
                Task(
                    pick_name,
                    [r],
                    initiation_goal=SingleGoal(q_standoff),
                    type="pick",
                    frames=[ee_name, b],
                    skill=jitter_skill,
                )
            )
            self.tasks.append(
                Task(place_name, [r], SingleGoal(q_place), type="place", frames=["table", b])
            )

            chain = [pre_name, pick_name, place_name]
            chain_edges += list(zip(chain[1:], chain))
            if last_task[r] is not None:
                chain_edges.append((chain[0], last_task[r]))
            last_task[r] = place_name
            place_order.append(place_name)
            place_heads.append(place_name)

        home_names = []
        for r in self.robots:
            hname = f"{r}home"
            self.tasks.append(Task(hname, [r], SingleGoal(np.array(home_pose[self.robot_idx[r]]))))
            home_names.append(hname)
            if last_task[r] is not None:
                chain_edges.append((hname, last_task[r]))
        self.tasks.append(Task("terminal", self.robots, SingleGoal(home_pose)))

        self.collision_tolerance = 0.001
        self.collision_resolution = 0.005
        self.graph = DependencyGraph()
        for dep, req in chain_edges:
            self.graph.add_dependency(dep, req)
        for lower, upper_head in zip(place_order, place_heads[1:]):
            self.graph.add_dependency(upper_head, lower)
        for hname in home_names:
            self.graph.add_dependency("terminal", hname)
        BaseModeLogic.__init__(self)
        self.prev_mode = self.start_mode
        self.spec.home_pose = SafePoseType.HAS_SAFE_HOME_POSE
        self.safe_pose = {r: np.array(home_pose[self.robot_idx[r]]) for r in self.robots}
        self.spec.dependency = DependencyType.UNORDERED


# ---------------------------------------------------------------------------
# 4. 3-Arm Coupled Dual-Arm Stochastic Skill + Concurrent 3rd-Arm Bystander
# ---------------------------------------------------------------------------


@register([("rai.stress_coupled_3r_bystander", {})])
class rai_stress_coupled_3r_bystander(DependencyGraphMixin, rai_env):
    """3 UR10 arms (18 DoF): arms a1 & a2 perform a coupled 12-DoF stochastic
    bimodal-arc coordinated sweep while bystander arm a3 concurrently picks and
    places boxes across the shared table workspace."""

    def __init__(self, seed: int = 0):
        random.seed(seed)
        np.random.seed(seed)
        self.C, keyframes, self.robots = rai_config.make_box_stacking_env(
            num_robots=3,
            num_boxes=3,
            skill_starts=True,
            round_robin_assignment=True,
            num_stacks=1,
            spread_picks=True,
            spread_pick_fraction=0.45,
        )
        rai_env.__init__(self)
        self.manipulating_env = True
        home_pose = self.C.getJointState()

        r1, r2, r3 = self.robots[0], self.robots[1], self.robots[2]
        # Extract keyframes per robot
        kf_by_r = {r: [] for r in self.robots}
        for r, b, qs, g in keyframes:
            kf_by_r[r].append((b, np.asarray(qs[0], dtype=np.float64), np.asarray(qs[1], dtype=np.float64)))

        q1_home = np.asarray(home_pose[self.robot_idx[r1]], dtype=np.float64)
        q2_home = np.asarray(home_pose[self.robot_idx[r2]], dtype=np.float64)
        q3_home = np.asarray(home_pose[self.robot_idx[r3]], dtype=np.float64)

        # Coupled 2-robot start & goal (arms 1 & 2 move synchronously from home to pick poses & back)
        q1_tgt = kf_by_r[r1][0][1] if kf_by_r[r1] else q1_home.copy()
        q2_tgt = kf_by_r[r2][0][1] if kf_by_r[r2] else q2_home.copy()
        q12_start = np.concatenate([q1_home, q2_home])
        q12_goal = np.concatenate([q1_tgt, q2_tgt])

        # Bimodal mid-arc offsets (branch 0: fast retracted; branch 1: slow high/wide sweep)
        off_fast = np.zeros_like(q12_start)
        off_fast[1] = -0.18
        off_fast[7] = -0.18
        off_slow = np.zeros_like(q12_start)
        off_slow[0] = 0.25
        off_slow[1] = -0.35
        off_slow[6] = -0.25
        off_slow[7] = -0.35

        coupled_skill = StochasticCoupledDualArmSkill(
            joints=self.robot_joints[r1] + self.robot_joints[r2],
            q_start=q12_start,
            q_goal=q12_goal,
            mid_offsets=[off_fast, off_slow],
            durations=[1.5, 3.8],
            branch_probs=[0.5, 0.5],
            jitter_std=0.03,
            dt=0.05,
        )

        # Bystander r3 tasks: pick its box, place it on the stack, return home
        b3, q3_pick, q3_place = kf_by_r[r3][0]
        ee3 = r3 + "gripper_center"

        self.tasks = [
            Task(
                "coupled_sweep",
                [r1, r2],
                initiation_goal=SingleGoal(q12_start),
                skill=coupled_skill,
            ),
            Task("r12_return", [r1, r2], SingleGoal(q12_start)),
            Task("r3_pick", [r3], SingleGoal(q3_pick), type="pick", frames=[ee3, b3]),
            Task("r3_place", [r3], SingleGoal(q3_place), type="place", frames=["table", b3]),
            Task("r3_home", [r3], SingleGoal(q3_home)),
            Task("terminal", self.robots, SingleGoal(home_pose)),
        ]

        self.collision_tolerance = 0.001
        self.collision_resolution = 0.005

        self.graph = DependencyGraph()
        self.graph.add_dependency("r12_return", "coupled_sweep")
        self.graph.add_dependency("r3_place", "r3_pick")
        self.graph.add_dependency("r3_home", "r3_place")
        self.graph.add_dependency("terminal", "r12_return")
        self.graph.add_dependency("terminal", "r3_home")

        BaseModeLogic.__init__(self)
        self.prev_mode = self.start_mode
        self.spec.home_pose = SafePoseType.HAS_SAFE_HOME_POSE
        self.safe_pose = {r: np.array(home_pose[self.robot_idx[r]]) for r in self.robots}
        self.spec.dependency = DependencyType.UNORDERED


# ---------------------------------------------------------------------------
# 5. 3D Bimodal Workspace-Crossing Corridor (2R, 12 DoF — True Reactive Dodge)
# ---------------------------------------------------------------------------


@register([("rai.stress_crossing_2r", {})])
class rai_stress_crossing_2r(DependencyGraphMixin, rai_env):
    """2 facing UR10 arms (12 DoF) with zero cross-robot task dependency.

    Arm `a1` executes a long bimodal spatial sweep across the shared central
    workspace (branch 0: fast low/front sweep blocking the central pick corridor;
    branch 1: slow high overhead sweep leaving the corridor open underneath).
    Arm `a2` concurrently picks a central box and places it across the table.
    Conservative planning must treat the union of both arcs as solid for the
    worst-case 4.2s horizon, whereas a reactive policy threads `a2` directly
    underneath on the high branch and times its entry cleanly on the low branch.
    """

    def __init__(self, seed: int = 0):
        random.seed(seed)
        np.random.seed(seed)
        self.C, keyframes, self.robots = rai_config.make_box_stacking_env(
            num_robots=2,
            num_boxes=2,
            skill_starts=True,
            round_robin_assignment=True,
            num_stacks=1,
            spread_picks=True,
            spread_pick_fraction=0.45,
        )
        rai_env.__init__(self)
        self.manipulating_env = True
        home_pose = self.C.getJointState()

        r1, r2 = self.robots[0], self.robots[1]
        q1_home = np.asarray(home_pose[self.robot_idx[r1]], dtype=np.float64)
        q2_home = np.asarray(home_pose[self.robot_idx[r2]], dtype=np.float64)

        kf_by_r = {r: [] for r in self.robots}
        for r, b, qs, g in keyframes:
            kf_by_r[r].append((b, np.asarray(qs[0], dtype=np.float64), np.asarray(qs[1], dtype=np.float64)))

        # Arm a1 sweeps from home across the center to a far pose and back
        q1_goal = kf_by_r[r1][0][1].copy()
        # Branch 0 (2.2s): low front sweep dipping across the center corridor
        off_low = np.zeros_like(q1_home)
        off_low[0] = -0.35
        off_low[1] = 0.10
        off_low[2] = 0.15
        # Branch 1 (4.2s): high retracted overhead arch leaving center open underneath
        off_high = np.zeros_like(q1_home)
        off_high[0] = 0.25
        off_high[1] = -0.55
        off_high[2] = -0.25

        sweep_skill = StochasticCoupledDualArmSkill(
            joints=self.robot_joints[r1],
            q_start=q1_home,
            q_goal=q1_goal,
            mid_offsets=[off_low, off_high],
            durations=[2.2, 4.2],
            branch_probs=[0.5, 0.5],
            jitter_std=0.02,
            dt=0.05,
        )

        # Arm a2 independently picks its box and places it at the center, then returns home
        b2, q2_pick, q2_place = kf_by_r[r2][0]
        ee2 = r2 + "gripper_center"

        self.tasks = [
            Task("a1_sweep", [r1], initiation_goal=SingleGoal(q1_home), skill=sweep_skill),
            Task("a1_home", [r1], SingleGoal(q1_home)),
            Task("a2_pick", [r2], SingleGoal(q2_pick), type="pick", frames=[ee2, b2]),
            Task("a2_place", [r2], SingleGoal(q2_place), type="place", frames=["table", b2]),
            Task("a2_home", [r2], SingleGoal(q2_home)),
            Task("terminal", self.robots, SingleGoal(home_pose)),
        ]

        self.collision_tolerance = 0.001
        self.collision_resolution = 0.005

        self.graph = DependencyGraph()
        self.graph.add_dependency("a1_home", "a1_sweep")
        self.graph.add_dependency("a2_place", "a2_pick")
        self.graph.add_dependency("a2_home", "a2_place")
        self.graph.add_dependency("terminal", "a1_home")
        self.graph.add_dependency("terminal", "a2_home")

        BaseModeLogic.__init__(self)
        self.prev_mode = self.start_mode
        self.spec.home_pose = SafePoseType.HAS_SAFE_HOME_POSE
        self.safe_pose = {r: np.array(home_pose[self.robot_idx[r]]) for r in self.robots}
        self.spec.dependency = DependencyType.UNORDERED


# ---------------------------------------------------------------------------
# 6. 6-Robot (36-DoF), 9-Box, 3-Independent-Tower DAG Stacking
# ---------------------------------------------------------------------------


@register([("rai.stress_dep_multistack_6r_9b", {"num_robots": 6, "num_boxes": 9})])
class rai_stress_dep_multistack_6r_9b(DependencyGraphMixin, rai_env):
    """6 UR10 arms (36 DoF) stacking 9 boxes onto 3 spatially separate towers
    (3 boxes per tower). Only within-tower ordering is enforced so arms working
    on different towers move concurrently without single-tower serialization."""

    def __init__(self, num_robots: int = 6, num_boxes: int = 9, seed: int = 0):
        random.seed(seed)
        np.random.seed(seed)
        self.C, keyframes, self.robots = rai_config.make_box_stacking_env(
            num_robots=num_robots,
            num_boxes=num_boxes,
            skill_starts=True,
            round_robin_assignment=True,
            num_stacks=1,
            spread_picks=True,
            spread_pick_fraction=0.45,
        )
        rai_env.__init__(self)
        self.manipulating_env = True
        home_pose = self.C.getJointState()

        from multi_robot_multi_goal_planning.problems.rai.rai_config import solve_komo_problem
        from multi_robot_multi_goal_planning.problems.skills import VariableDurationEESkill

        # 3 spatially distinct tower bases around the central table
        tower_xy = [(-0.26, 0.08), (0.26, 0.08), (0.00, -0.26)]
        tower_counts = [0, 0, 0]
        box_h = 0.056
        table_top_z = 0.24

        self.tasks = []
        last_task = {r: None for r in self.robots}
        chain_edges = []
        tower_places: List[List[str]] = [[], [], []]

        for count, (r, b, qs, g_frame) in enumerate(keyframes):
            ee_name = r + "gripper_center"
            pick_name, place_name = f"{r}pick_{b}_{count}", f"{r}place_{b}_{count}"
            q_grasp = np.asarray(qs[0], dtype=np.float64)

            # Assign each box to the nearest tower to its robot base (balanced 3 per tower)
            t_idx = count % 3
            lvl = tower_counts[t_idx]
            tower_counts[t_idx] += 1
            gx, gy = tower_xy[t_idx]
            gz = table_top_z + lvl * box_h

            # Update visual goal marker frame position to match the 3-tower layout
            if isinstance(g_frame, str) and self.C.getFrame(g_frame) is not None:
                self.C.getFrame(g_frame).setPosition([gx, gy, gz])

            # Solve clean IK for the tower placement & pick standoff
            self.C.setJointState(q_grasp, self.robot_joints[r])
            grasp_pose = self.C.getFrame(ee_name).getPose()
            standoff_pose = grasp_pose.copy()
            standoff_pose[2] += 0.16

            # Standoff IK
            c_tmp = ry.Config()
            c_tmp.addConfigurationCopy(self.C)
            c_tmp.selectJointsBySubtree(c_tmp.getFrame(r + "base"))
            ik_s = ry.KOMO(c_tmp, phases=1, slicesPerPhase=1, kOrder=0, enableCollisions=False)
            ik_s.addObjective([], ry.FS.pose, [ee_name], ry.OT.eq, [1e1], target=standoff_pose)
            ik_s.addObjective([], ry.FS.qItself, [], ry.OT.sos, [1e-1], target=q_grasp)
            ret_s = solve_komo_problem(ik_s, 1, c_tmp, False, 1, -1.0)
            q_standoff = np.asarray(ret_s[-1], dtype=np.float64) if (ret_s is not None and len(ret_s) > 0) else q_grasp.copy()

            # Tower place IK (keep downward gripper orientation from original place pose)
            q_place_orig = np.asarray(qs[1], dtype=np.float64)
            self.C.setJointState(q_place_orig, self.robot_joints[r])
            place_pose = self.C.getFrame(ee_name).getPose().copy()
            place_pose[0] = gx
            place_pose[1] = gy
            place_pose[2] = gz + 0.04
            c_tmp2 = ry.Config()
            c_tmp2.addConfigurationCopy(self.C)
            c_tmp2.selectJointsBySubtree(c_tmp2.getFrame(r + "base"))
            ik_p = ry.KOMO(c_tmp2, phases=1, slicesPerPhase=1, kOrder=0, enableCollisions=False)
            ik_p.addObjective([], ry.FS.pose, [ee_name], ry.OT.eq, [1e1], target=place_pose)
            ik_p.addObjective([], ry.FS.qItself, [], ry.OT.sos, [1e-1], target=q_place_orig)
            ret_p = solve_komo_problem(ik_p, 1, c_tmp2, False, 1, -1.0)
            q_place = np.asarray(ret_p[-1], dtype=np.float64) if (ret_p is not None and len(ret_p) > 0) else q_place_orig.copy()
            # Clamp strictly inside env limits
            r_idx_arr = self.robot_idx[r]
            q_standoff = np.clip(q_standoff, self.limits[0, r_idx_arr], self.limits[1, r_idx_arr])
            q_place = np.clip(q_place, self.limits[0, r_idx_arr], self.limits[1, r_idx_arr])
            self.C.setJointState(home_pose)

            pre_name = "pre_" + pick_name
            self.tasks.append(Task(pre_name, [r], SingleGoal(q_standoff)))
            pick_skill = VariableDurationEESkill(
                joints=self.robot_joints[r],
                ee_name=ee_name,
                goal_pose=grasp_pose,
                duration_min=1.0,
                duration_max=3.0,
                dt=0.05,
                distribution="bimodal",
            )
            self.tasks.append(
                Task(
                    pick_name,
                    [r],
                    initiation_goal=SingleGoal(q_standoff),
                    type="pick",
                    frames=[ee_name, b],
                    skill=pick_skill,
                )
            )
            self.tasks.append(
                Task(place_name, [r], SingleGoal(q_place), type="place", frames=["table", b])
            )

            chain = [pre_name, pick_name, place_name]
            chain_edges += list(zip(chain[1:], chain))
            if last_task[r] is not None:
                chain_edges.append((chain[0], last_task[r]))
            last_task[r] = place_name
            tower_places[t_idx].append(place_name)

        # Keep C_base in sync with updated visual goal frames
        self.C_base = ry.Config()
        self.C_base.addConfigurationCopy(self.C)

        home_names = []
        for r in self.robots:
            hname = f"{r}home"
            self.tasks.append(Task(hname, [r], SingleGoal(np.array(home_pose[self.robot_idx[r]]))))
            home_names.append(hname)
            if last_task[r] is not None:
                chain_edges.append((hname, last_task[r]))
        self.tasks.append(Task("terminal", self.robots, SingleGoal(home_pose)))

        self.collision_tolerance = 0.001
        self.collision_resolution = 0.005

        self.graph = DependencyGraph()
        for dep, req in chain_edges:
            self.graph.add_dependency(dep, req)
        # Enforce ordering ONLY within each of the 3 independent towers!
        for t_list in tower_places:
            for lower, upper in zip(t_list, t_list[1:]):
                self.graph.add_dependency(upper, lower)
        for hname in home_names:
            self.graph.add_dependency("terminal", hname)

        BaseModeLogic.__init__(self)
        self.prev_mode = self.start_mode
        self.spec.home_pose = SafePoseType.HAS_SAFE_HOME_POSE
        self.safe_pose = {r: np.array(home_pose[self.robot_idx[r]]) for r in self.robots}
        self.spec.dependency = DependencyType.UNORDERED
# ---------------------------------------------------------------------------
# 6. Bimanual OpenArm Bin-Grasping & Color Sorting (2 x 7-DoF = 14 DoF)
# ---------------------------------------------------------------------------


@register([
    ("rai.stress_openarm_bin_sort", {"skill_type": "bump_retry", "p_fail": 0.22, "layout": "split"}),
    ("rai.stress_openarm_bin_sort_var_dur", {"skill_type": "var_duration", "layout": "split"}),
    ("rai.stress_openarm_bin_sort_scattered", {"skill_type": "bump_retry", "p_fail": 0.22, "layout": "scattered"}),
    ("rai.stress_openarm_bin_sort_scattered_var_dur", {"skill_type": "var_duration", "layout": "scattered"}),
])
class rai_stress_openarm_bin_sort(DependencyGraphMixin, rai_env):
    """Tabletop bimanual OpenArm v2 (14 DoF) grasping & sorting from a shared central bin.

    Two 7-DoF OpenArm manipulators (`a1_` left, `a2_` right) mounted on a central torso
    pick 6 colored blocks (3 orange, 3 blue) from a shared walled source bin and sort them
    into left (orange) and right (blue) destination trays.

    Options:
      - `layout="split"`: orange/blue blocks start mostly on their own half of the bin.
      - `layout="scattered"`: forward-canted ergonomic torso (`±32°` shoulder cant) gives
        both arms a wide overlapping central workspace (`y in [-0.08, +0.08]`), and 4 of
        the 6 blocks start on the OPPOSITE half of the bin so the arms genuinely cross
        paths and block each other during sorting!
      - `skill_type="bump_retry"` (`p_fail=0.22`): straight top-down descent with tactile
        bump-pause (`0.15 s`) and tight `3.5 cm` local micro-backoff on miss.
      - `skill_type="var_duration"`: straight top-down grasp without retries (`0.85/1.45/2.35 s`).
    """

    def __init__(
        self,
        num_pairs: int = 3,
        skill_type: str = "bump_retry",
        p_fail: float = 0.22,
        layout: str = "split",
        seed: int = 0,
    ):
        import pathlib
        from scipy.optimize import least_squares

        if layout not in ("split", "scattered"):
            raise ValueError(f"Unknown layout: {layout!r} (expected 'split' or 'scattered')")

        random.seed(seed)
        np.random.seed(seed)

        assets = (
            pathlib.Path(__file__).resolve().parents[2]
            / "assets"
            / "models"
            / "rai"
            / "openarm"
        )
        C = ry.Config()

        # Tabletop at z = 0.0
        C.addFrame("table").setShape(ry.ST.box, [0.95, 1.38, 0.06]).setPosition(
            [0.32, 0.0, -0.03]
        ).setColor([0.78, 0.75, 0.70]).setContact(1)

        if layout == "scattered":
            # Forward-canted ergonomic bimanual torso (±32° yaw cant, z_shoulder = 0.35 m)
            # creates a wide overlapping cross-centerline workspace (y in [-0.08, +0.08])
            # so both arms reach across the shared bin and genuinely block each other!
            C.addFrame("torso").setShape(ry.ST.box, [0.16, 0.24, 0.42]).setPosition(
                [-0.04, 0.0, 0.21]
            ).setColor([0.26, 0.29, 0.34]).setContact(1)
            C.addFrame("chest_panel").setShape(ry.ST.box, [0.012, 0.18, 0.18]).setPosition(
                [0.046, 0.0, 0.27]
            ).setColor([0.45, 0.49, 0.54]).setContact(1)
            cz, sz = math.cos(math.radians(-32.0) / 2.0), math.sin(math.radians(-32.0) / 2.0)
            m_l = C.addFrame("a1_mount", "torso").setRelativePosition(
                [0.02, 0.125, 0.14]
            ).setRelativeQuaternion([cz, 0.0, 0.0, sz])
            C.addFile(str(assets / "left_openarm.g"), namePrefix="a1_").setParent(m_l)
            m_r = C.addFrame("a2_mount", "torso").setRelativePosition(
                [0.02, -0.125, 0.14]
            ).setRelativeQuaternion([cz, 0.0, 0.0, -sz])
            C.addFile(str(assets / "right_openarm.g"), namePrefix="a2_").setParent(m_r)
        else:
            # Stationary OpenArm bimanual torso (shoulders at z = 0.40 m above tabletop)
            C.addFrame("torso").setShape(ry.ST.box, [0.16, 0.28, 0.46]).setPosition(
                [-0.02, 0.0, 0.23]
            ).setColor([0.26, 0.29, 0.34]).setContact(1)
            C.addFrame("chest_panel").setShape(ry.ST.box, [0.012, 0.20, 0.20]).setPosition(
                [0.066, 0.0, 0.31]
            ).setColor([0.45, 0.49, 0.54]).setContact(1)
            m_l = C.addFrame("a1_mount", "torso").setRelativePosition([0.0, 0.16, 0.17])
            C.addFile(str(assets / "left_openarm.g"), namePrefix="a1_").setParent(m_l)
            m_r = C.addFrame("a2_mount", "torso").setRelativePosition([0.0, -0.16, 0.17])
            C.addFile(str(assets / "right_openarm.g"), namePrefix="a2_").setParent(m_r)

        # Clean elevated ready/home pose: hands hover cleanly above the side trays,
        # clear of both the central bin (including cross-reaching partner!) and filled trays.
        j2_home = 0.72 if layout == "scattered" else 0.38
        q_l_ready = np.array([-0.40, j2_home, 0.0, -1.75, 0.0, -0.35, 0.0], dtype=np.float64)
        q_r_ready = np.array([-0.40, -j2_home, 0.0, -1.75, 0.0, -0.35, 0.0], dtype=np.float64)
        C.setJointState(np.concatenate([q_l_ready, q_r_ready]))

        def _add_tray(name, center, size, rim_h, color):
            C.addFrame(name, "table").setShape(ry.ST.box, [*size, 0.016]).setPosition(
                center
            ).setColor(color).setContact(1)
            for ax in range(2):
                for side in (-1, 1):
                    dims = [*size, rim_h]
                    dims[ax] = 0.014
                    off = [0.0, 0.0, 0.008 + rim_h / 2]
                    off[ax] = side * (size[ax] / 2 - 0.007)
                    C.addFrame(f"{name}_rim_{ax}_{side}", name).setShape(
                        ry.ST.box, dims
                    ).setRelativePosition(off).setColor(color).setContact(1)

        box_sz = [0.034, 0.034, 0.088]
        z_bin = 0.016 + box_sz[2] / 2 + 0.001

        if layout == "scattered":
            # Compact central bin + side sorting trays; 4 of 6 blocks start on the OPPOSITE
            # side of the bin so left & right arms genuinely cross paths and block each other!
            _add_tray("source_bin", [0.27, 0.0, 0.008], [0.30, 0.48], 0.060, [0.44, 0.48, 0.54])
            _add_tray("orange_tray", [0.26, 0.38, 0.008], [0.28, 0.20], 0.030, [0.88, 0.50, 0.22])
            _add_tray("blue_tray", [0.26, -0.38, 0.008], [0.28, 0.20], 0.030, [0.22, 0.50, 0.84])
            all_specs = [
                # Pair 0: BOTH blocks sit on the OPPOSITE side of the bin -> arms directly block each other!
                ("obj_o0", "a1_", [0.21, -0.058, z_bin], [0.18,  0.38, z_bin], [0.95, 0.45, 0.12]),
                ("obj_b0", "a2_", [0.21,  0.058, z_bin], [0.18, -0.38, z_bin], [0.15, 0.48, 0.92]),
                # Pair 1: AGAIN on the OPPOSITE side of the bin -> second direct cross-bin conflict!
                ("obj_o1", "a1_", [0.32, -0.055, z_bin], [0.26,  0.38, z_bin], [0.95, 0.54, 0.18]),
                ("obj_b1", "a2_", [0.32,  0.055, z_bin], [0.26, -0.38, z_bin], [0.18, 0.58, 0.95]),
                # Pair 2: Outer bin blocks finishing the sort
                ("obj_o2", "a1_", [0.27,  0.155, z_bin], [0.34,  0.38, z_bin], [0.90, 0.36, 0.10]),
                ("obj_b2", "a2_", [0.27, -0.155, z_bin], [0.34, -0.38, z_bin], [0.12, 0.38, 0.86]),
            ][: 2 * max(1, min(3, int(num_pairs)))]
        else:
            # Shared central walled source bin + left orange tray + right blue tray
            _add_tray("source_bin", [0.25, 0.0, 0.008], [0.30, 0.50], 0.062, [0.44, 0.48, 0.54])
            _add_tray("orange_tray", [0.24, 0.39, 0.008], [0.28, 0.20], 0.030, [0.88, 0.50, 0.22])
            _add_tray("blue_tray", [0.24, -0.39, 0.008], [0.28, 0.20], 0.030, [0.22, 0.50, 0.84])
            all_specs = [
                # Pair 0: back-outer bin blocks (>=11 cm clearance from rims & neighbors)
                ("obj_o0", "a1_", [0.19,  0.165, z_bin], [0.16,  0.39, z_bin], [0.95, 0.45, 0.12]),
                ("obj_b0", "a2_", [0.19, -0.165, z_bin], [0.16, -0.39, z_bin], [0.15, 0.48, 0.92]),
                # Pair 1: front-outer bin blocks
                ("obj_o1", "a1_", [0.305,  0.165, z_bin], [0.24,  0.39, z_bin], [0.95, 0.54, 0.18]),
                ("obj_b1", "a2_", [0.305, -0.165, z_bin], [0.24, -0.39, z_bin], [0.18, 0.58, 0.95]),
                # Pair 2: inner center-zone bin blocks (picked after outer pairs clear space)
                ("obj_o2", "a1_", [0.220,  0.092, z_bin], [0.32,  0.39, z_bin], [0.90, 0.36, 0.10]),
                ("obj_b2", "a2_", [0.220, -0.092, z_bin], [0.32, -0.39, z_bin], [0.12, 0.38, 0.86]),
            ][: 2 * max(1, min(3, int(num_pairs)))]

        for name, r, pos, dst, col in all_specs:
            C.addFrame(name, "table").setShape(ry.ST.box, box_sz).setPosition(pos).setColor(
                col
            ).setContact(1).setJoint(ry.JT.rigid)

        self.C = C
        self.robots = ["a1_", "a2_"]
        rai_env.__init__(self)
        self.manipulating_env = True

        home_pose = self.C.getJointState().copy()
        j_all = list(self.C.getJointNames())

        def _solve_arm_ik(
            c_ref: ry.Config,
            r_name: str,
            target_pos: List[float],
            target_vec_z: np.ndarray,
            q_seed: np.ndarray,
            ignore_frames: Tuple[str, ...] = (),
            check_edge_to: Optional[np.ndarray] = None,
        ) -> np.ndarray:
            c_tmp = ry.Config()
            c_tmp.addConfigurationCopy(c_ref)
            ee = r_name + "gripper_center"
            r_idx = self.robot_idx[r_name]
            tf = c_tmp.addFrame("ik_tgt")
            tf.setPosition(target_pos)
            lo = self.limits[0, r_idx] + 2e-3
            hi = self.limits[1, r_idx] - 2e-3
            vz = np.asarray(target_vec_z, dtype=np.float64)
            vz = vz / max(1e-12, float(np.linalg.norm(vz)))

            def ev(x, jac=False):
                q_full = home_pose.copy()
                q_full[r_idx] = x
                c_tmp.setJointState(q_full)
                yp, Jp = c_tmp.eval(ry.FS.positionDiff, [ee, "ik_tgt"])
                yz, Jz = c_tmp.eval(ry.FS.vectorZ, [ee])
                res_z = (yz - vz) * 0.25
                if jac:
                    return np.vstack([Jp[:, r_idx], Jz[:, r_idx] * 0.25])
                return np.concatenate([yp, res_z])

            def _max_pen(x_vec):
                q_full = home_pose.copy()
                q_full[r_idx] = x_vec
                c_tmp.setJointState(q_full)
                c_tmp.computeCollisions()
                bad = [
                    -d
                    for a, b, d in c_tmp.getCollisions()
                    if d < -2e-4 and a not in ignore_frames and b not in ignore_frames
                ]
                return max(bad) if bad else 0.0

            rng = np.random.default_rng(11)
            best_x = None
            best_pen = float("inf")
            for att in range(18):
                x0 = np.clip(
                    q_seed + (0.0 if att == 0 else rng.normal(0.0, 0.45, len(q_seed))),
                    lo,
                    hi,
                )
                fit = least_squares(
                    ev,
                    x0,
                    jac=lambda x: ev(x, True),
                    bounds=(lo, hi),
                    ftol=1e-5,
                    xtol=1e-5,
                    max_nfev=60,
                )
                if float(np.linalg.norm(fit.fun[:3])) > 4e-3 or float(np.linalg.norm(fit.fun[3:])) > 5e-2:
                    continue
                x_cand = np.clip(fit.x, lo, hi)
                pen_mag = _max_pen(x_cand)
                if pen_mag == 0.0 and check_edge_to is not None:
                    for u in (0.2, 0.4, 0.6, 0.8):
                        pen_mag = max(pen_mag, _max_pen((1.0 - u) * x_cand + u * check_edge_to))
                        if pen_mag > 0.0:
                            break
                if pen_mag == 0.0:
                    return x_cand
                if pen_mag < best_pen:
                    best_pen = pen_mag
                    best_x = x_cand
            if best_x is not None:
                return best_x
            raise RuntimeError(f"OpenArm IK failed for {r_name} target={target_pos}")

        self.tasks = []
        last_task = {r: None for r in self.robots}
        chain_edges = []

        # Solve grasps & placements sequentially with already-sorted blocks moved to trays
        c_sim = ry.Config()
        c_sim.addConfigurationCopy(self.C)

        for count, (obj_name, r, pos, dst, _col) in enumerate(all_specs):
            ee_name = r + "gripper_center"
            r_idx = self.robot_idx[r]
            q0 = home_pose[r_idx].copy()

            # Nominal top-down grasp + clean bin-rim standoff (edge-checked!)
            q_grasp = _solve_arm_ik(
                c_sim, r, [pos[0], pos[1], pos[2] + 0.022], np.array([0.0, 0.0, -1.0]), q0
            )
            q_standoff = _solve_arm_ik(
                c_sim, r, [pos[0], pos[1], pos[2] + 0.135], np.array([0.0, 0.0, -1.0]), q_grasp,
                check_edge_to=q_grasp,
            )

            if skill_type == "bump_retry":
                # Subtle tactile-bump misses right at the top rim of the block + tight local 3.5 cm
                # backoff (no sweeping sky-high dance — just bump, pause 0.15s, micro-lift, re-seat!)
                ysign = 1.0 if r == "a1_" else -1.0
                cant1 = np.array([math.sin(math.radians(5)), ysign * math.sin(math.radians(3)), -math.cos(math.radians(6))])
                cant2 = np.array([-math.sin(math.radians(5)), -ysign * math.sin(math.radians(3)), -math.cos(math.radians(6))])
                q_miss0 = _solve_arm_ik(
                    c_sim, r, [pos[0] + 0.006, pos[1] + ysign * 0.004, pos[2] + 0.056], cant1, q_grasp,
                    check_edge_to=q_standoff,
                )
                q_backoff1 = _solve_arm_ik(
                    c_sim, r, [pos[0] + 0.003, pos[1], pos[2] + 0.092], np.array([0.0, 0.0, -1.0]), q_miss0,
                    check_edge_to=q_grasp,
                )
                q_miss1 = _solve_arm_ik(
                    c_sim, r, [pos[0] - 0.006, pos[1] - ysign * 0.004, pos[2] + 0.056], cant2, q_grasp,
                    check_edge_to=q_backoff1,
                )
                q_backoff2 = _solve_arm_ik(
                    c_sim, r, [pos[0] - 0.003, pos[1], pos[2] + 0.092], np.array([0.0, 0.0, -1.0]), q_miss1,
                    check_edge_to=q_grasp,
                )

            # Attach object to EE in c_sim at q_grasp so q_place is verified collision-free WITH the block!
            q_full_g = home_pose.copy()
            q_full_g[r_idx] = q_grasp
            c_sim.setJointState(q_full_g)
            c_sim.attach(ee_name, obj_name)
            q_place = _solve_arm_ik(
                c_sim, r, [dst[0], dst[1], dst[2] + 0.022], np.array([0.0, 0.0, -1.0]), q_grasp
            )
            # Detach at destination tray so subsequent picks see the cleared bin & occupied tray slot
            q_full_p = home_pose.copy()
            q_full_p[r_idx] = q_place
            c_sim.setJointState(q_full_p)
            c_sim.attach("table", obj_name)
            c_sim.setJointState(home_pose)

            pick_name = f"{r}pick_{obj_name}_{count}"
            place_name = f"{r}place_{obj_name}_{count}"
            pre_name = "pre_" + pick_name

            self.tasks.append(Task(pre_name, [r], SingleGoal(q_standoff)))
            if skill_type == "var_duration":
                pick_skill = StochasticVarDurationGraspSkill(
                    joints=self.robot_joints[r],
                    q_standoff=q_standoff,
                    q_grasp=q_grasp,
                    durations=(0.85, 1.45, 2.35),
                    probs=(0.55, 0.30, 0.15),
                    dt=0.05,
                )
            else:
                pick_skill = StochasticRetryGraspSkill(
                    joints=self.robot_joints[r],
                    q_standoff=q_standoff,
                    q_grasp=q_grasp,
                    p_fail=p_fail,
                    max_attempts=3,
                    attempt_duration=0.95,
                    retry_duration=0.55,
                    retract_duration=0.35,
                    bump_dwell=0.15,
                    local_backoff=True,
                    reapproach_jitter=0.02,
                    attempt_standoffs=[q_standoff, q_backoff1, q_backoff2],
                    attempt_misses=[q_miss0, q_miss1],
                    dt=0.05,
                )
            self.tasks.append(
                Task(
                    pick_name,
                    [r],
                    initiation_goal=SingleGoal(q_standoff),
                    type="pick",
                    frames=[ee_name, obj_name],
                    skill=pick_skill,
                )
            )
            self.tasks.append(
                Task(place_name, [r], SingleGoal(q_place), type="place", frames=["table", obj_name])
            )

            chain = [pre_name, pick_name, place_name]
            chain_edges += list(zip(chain[1:], chain))
            if last_task[r] is not None:
                chain_edges.append((chain[0], last_task[r]))
            last_task[r] = place_name

        home_names = []
        for r in self.robots:
            hname = f"{r}home"
            self.tasks.append(Task(hname, [r], SingleGoal(np.array(home_pose[self.robot_idx[r]]))))
            home_names.append(hname)
            if last_task[r] is not None:
                chain_edges.append((hname, last_task[r]))
        self.tasks.append(Task("terminal", self.robots, SingleGoal(home_pose)))

        self.collision_tolerance = 0.001
        self.collision_resolution = 0.005

        self.graph = DependencyGraph()
        for dep, req in chain_edges:
            self.graph.add_dependency(dep, req)
        for hname in home_names:
            self.graph.add_dependency("terminal", hname)

        BaseModeLogic.__init__(self)
        self.prev_mode = self.start_mode
        self.spec.home_pose = SafePoseType.HAS_SAFE_HOME_POSE
        self.safe_pose = {r: np.array(home_pose[self.robot_idx[r]]) for r in self.robots}
        self.spec.dependency = DependencyType.UNORDERED
