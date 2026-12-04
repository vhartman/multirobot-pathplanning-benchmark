from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Protocol

import numpy as np
from numpy.typing import NDArray

from multi_robot_multi_goal_planning.problems.core.configuration import Configuration
from multi_robot_multi_goal_planning.problems.planning_env import BaseProblem, Mode


PinnedRobots = Dict[str, NDArray]
SeedFn = Callable[[Mode], Configuration]
ActiveTaskFn = Callable[[Mode], Any]


@dataclass
class CollisionFreeSamplerConfig:
    sampler: str = "auto"
    sampler_gibbs_sweeps: int = 1
    sampler_auto_warmup: int = 20
    affine_sampler: str = "polytope"
    p_home_bias: float = 0.0
    max_per_robot_attempts: int = 100

    @classmethod
    def from_planner_config(cls, config: Any) -> "CollisionFreeSamplerConfig":
        return cls(
            sampler=getattr(config, "sampler", cls.sampler),
            affine_sampler=getattr(config, "affine_sampler", cls.affine_sampler),
            sampler_gibbs_sweeps=getattr(
                config, "sampler_gibbs_sweeps", cls.sampler_gibbs_sweeps
            ),
            sampler_auto_warmup=getattr(
                config, "sampler_auto_warmup", cls.sampler_auto_warmup
            ),
            p_home_bias=getattr(config, "p_home_bias", cls.p_home_bias),
            max_per_robot_attempts=getattr(
                config, "max_per_robot_attempts", cls.max_per_robot_attempts
            ),
        )


@dataclass
class SamplingResult:
    q: Configuration | None
    collision_checks: int = 0
    sampler_name: str = ""


class CollisionFreeSampler(Protocol):
    def sample(
        self, mode: Mode, pinned: PinnedRobots | None = None
    ) -> Configuration | None:
        pass

    def sample_batch(
        self,
        mode: Mode,
        batch_size: int,
        pinned: PinnedRobots | None = None,
    ) -> List[Configuration]:
        pass


class BaseCollisionFreeSampler:
    def __init__(self, env: BaseProblem, config: CollisionFreeSamplerConfig):
        self.env = env
        self.config = config

    def sample(
        self, mode: Mode, pinned: PinnedRobots | None = None
    ) -> Configuration | None:
        return self._sample_result(mode, pinned or {}).q

    def sample_batch(
        self,
        mode: Mode,
        batch_size: int,
        pinned: PinnedRobots | None = None,
    ) -> List[Configuration]:
        samples = []
        attempts = 0
        max_attempts = max(1, 100 * batch_size)
        while len(samples) < batch_size and attempts < max_attempts:
            attempts += 1
            q = self.sample(mode, pinned)
            if q is not None:
                samples.append(self._copy_config(q))
        return samples

    def _sample_result(self, mode: Mode, pinned: PinnedRobots) -> SamplingResult:
        raise NotImplementedError

    def selected_sampler_name(self, mode: Mode | None = None) -> str:
        return self.config.sampler

    def _mode_bounds(self, mode: Mode) -> tuple[NDArray, NDArray]:
        mb = self.env.mode_sampling_bounds(mode)
        if mb is not None:
            return mb
        limits = np.asarray(self.env.limits, dtype=np.float64)
        return limits[0], limits[1]

    def _sample_uniform_in_mode(self, mode: Mode) -> Configuration:
        mb = self.env.mode_sampling_bounds(mode)
        if mb is None:
            return self.env.sample_config_uniform_in_limits()
        lo, hi = mb
        return self.env.get_start_pos().from_flat(lo + np.random.random(len(lo)) * (hi - lo))

    def _apply_pinned(self, q: Configuration, pinned: PinnedRobots) -> None:
        for robot, values in pinned.items():
            i = self.env.robots.index(robot)
            q[i] = values

    def _copy_config(self, q: Configuration) -> Configuration:
        return q.from_flat(q.state().copy())


class JointRejectionSampler(BaseCollisionFreeSampler):
    def __init__(self, env: BaseProblem, config: CollisionFreeSamplerConfig):
        super().__init__(env, config)
        self._batch_buf: Dict[Mode, List[tuple[NDArray, int]]] = {}
        self._batch_sizes: Dict[Mode, int] = {}

    def _draw_batch_rows(self, count: int, pinned: PinnedRobots, mode: Mode | None = None) -> NDArray:
        if mode is not None:
            lo, hi = self._mode_bounds(mode)
        else:
            limits = np.asarray(self.env.limits, dtype=np.float64)
            lo, hi = limits[0], limits[1]
        span = hi - lo
        qs = lo + np.random.random((count, len(lo))) * span
        if pinned:
            for robot, values in pinned.items():
                qs[:, self.env.robot_idx[robot]] = values
        return qs

    def _sample_result(self, mode: Mode, pinned: PinnedRobots) -> SamplingResult:
        if not pinned and getattr(self.env, "has_fast_batch_collision", False):
            buf = self._batch_buf.get(mode)
            if buf:
                row, checks = buf.pop()
                return SamplingResult(
                    self.env.get_start_pos().from_flat(row),
                    collision_checks=checks,
                    sampler_name="joint",
                )
            batch_n = self._batch_sizes.get(mode, 32)
            qs = self._draw_batch_rows(batch_n, pinned, mode=mode)
            valid = self.env.batch_is_collision_free(qs, mode)
            idx = np.flatnonzero(valid)
            n_free = len(idx)
            if n_free > 0:
                if n_free < 4 and batch_n < 256:
                    self._batch_sizes[mode] = min(256, batch_n * 2)
                elif n_free >= 16 and batch_n > 32:
                    self._batch_sizes[mode] = max(32, batch_n // 2)
                else:
                    self._batch_sizes[mode] = batch_n
                base, rem = divmod(batch_n, n_free)
                entries = [
                    (qs[i], base + (1 if k < rem else 0))
                    for k, i in enumerate(idx)
                ]
                row, checks = entries.pop()
                if entries:
                    self._batch_buf[mode] = entries
                return SamplingResult(
                    self.env.get_start_pos().from_flat(row),
                    collision_checks=checks,
                    sampler_name="joint",
                )
            self._batch_sizes[mode] = min(256, batch_n * 2)
            return SamplingResult(None, collision_checks=batch_n, sampler_name="joint")

        q = self._sample_uniform_in_mode(mode)
        self._apply_pinned(q, pinned)
        if self.env.is_collision_free(q, mode):
            return SamplingResult(q, collision_checks=1, sampler_name="joint")
        return SamplingResult(None, collision_checks=1, sampler_name="joint")

    def sample_batch(
        self,
        mode: Mode,
        batch_size: int,
        pinned: PinnedRobots | None = None,
    ) -> List[Configuration]:
        if not getattr(self.env, "has_fast_batch_collision", False):
            return super().sample_batch(mode, batch_size, pinned)
        pinned = pinned or {}
        samples: List[Configuration] = []
        start_pos = self.env.get_start_pos()
        max_attempts = max(1, 100 * batch_size)
        attempts = 0
        chunk = max(32, min(256, batch_size * 2))
        while len(samples) < batch_size and attempts < max_attempts:
            n = min(chunk, max_attempts - attempts)
            attempts += n
            qs = self._draw_batch_rows(n, pinned, mode=mode)
            valid = self.env.batch_is_collision_free(qs, mode)
            for i in np.flatnonzero(valid):
                samples.append(start_pos.from_flat(qs[i]))
                if len(samples) == batch_size:
                    break
        return samples


class PerRobotRejectionSampler(BaseCollisionFreeSampler):
    def _sample_result(self, mode: Mode, pinned: PinnedRobots) -> SamplingResult:
        lo, hi = self._mode_bounds(mode)
        q = self._sample_uniform_in_mode(mode)
        self._apply_pinned(q, pinned)
        collision_checks = 0

        for i, robot in enumerate(self.env.robots):
            if robot in pinned:
                continue

            r_idx = self.env.robot_idx[robot]
            r_lo, r_hi = lo[r_idx], hi[r_idx]
            for _ in range(self.config.max_per_robot_attempts):
                collision_checks += 1
                if self.env.is_collision_free_for_robot([robot], q.state(), mode):
                    break
                q[i] = np.random.uniform(r_lo, r_hi)
            else:
                return SamplingResult(
                    None, collision_checks=collision_checks, sampler_name="per_robot"
                )

        collision_checks += 1
        if self.env.is_collision_free(q, mode):
            return SamplingResult(
                q, collision_checks=collision_checks, sampler_name="per_robot"
            )
        return SamplingResult(
            None, collision_checks=collision_checks, sampler_name="per_robot"
        )


class GibbsSampler(BaseCollisionFreeSampler):
    """
    Approximate Gibbs sampler over robots.

    Intermediate states in the first sweep can be invalid; each robot gets a
    bounded number of proposals and the final full configuration is validated.
    This mirrors the previous RRT* implementation while making the sampler
    reusable by graph-based planners later.
    """

    def __init__(
        self,
        env: BaseProblem,
        config: CollisionFreeSamplerConfig,
        seed_fn: SeedFn | None = None,
    ):
        super().__init__(env, config)
        self.seed_fn = seed_fn

    def _sample_result(self, mode: Mode, pinned: PinnedRobots) -> SamplingResult:
        lo, hi = self._mode_bounds(mode)
        seed = (
            self.seed_fn(mode)
            if self.seed_fn is not None
            else self.env.get_start_pos()
        )
        q = self.env.get_start_pos().from_flat(np.clip(seed.state(), lo, hi))
        self._apply_pinned(q, pinned)

        collision_checks = 0
        for _ in range(self.config.sampler_gibbs_sweeps):
            for i, robot in enumerate(self.env.robots):
                if robot in pinned:
                    continue
                r_idx = self.env.robot_idx[robot]
                r_lo, r_hi = lo[r_idx], hi[r_idx]
                for _ in range(self.config.max_per_robot_attempts):
                    q[i] = np.random.uniform(r_lo, r_hi)
                    collision_checks += 1
                    if self.env.is_collision_free(q, mode):
                        break

        collision_checks += 1
        if self.env.is_collision_free(q, mode):
            return SamplingResult(
                q, collision_checks=collision_checks, sampler_name="gibbs"
            )
        return SamplingResult(
            None, collision_checks=collision_checks, sampler_name="gibbs"
        )


class AutoCollisionFreeSampler(BaseCollisionFreeSampler):
    def __init__(
        self,
        env: BaseProblem,
        config: CollisionFreeSamplerConfig,
        joint_sampler: BaseCollisionFreeSampler,
        gibbs_sampler: BaseCollisionFreeSampler,
    ):
        super().__init__(env, config)
        self.joint_sampler = joint_sampler
        self.gibbs_sampler = gibbs_sampler
        self._joint_sampling_stats: Dict[Mode, List[int]] = {}
        self._gibbs_sampling_stats: Dict[Mode, List[int]] = {}

    def selected_sampler_name(self, mode: Mode | None = None) -> str:
        if mode is None:
            return "joint"

        joint_stats = self._joint_sampling_stats.get(mode)
        if joint_stats is None or joint_stats[0] < self.config.sampler_auto_warmup:
            return "joint"

        joint_attempts, joint_successes = joint_stats
        expected_joint = joint_attempts / max(joint_successes, 1e-9)
        gibbs_stats = self._gibbs_sampling_stats.get(mode)
        if gibbs_stats is None:
            return "gibbs" if joint_successes == 0 else "joint"
        if gibbs_stats[1] == 0:
            return "joint"

        expected_gibbs = gibbs_stats[0] / gibbs_stats[1]
        return "gibbs" if expected_gibbs < expected_joint else "joint"

    def _sample_result(self, mode: Mode, pinned: PinnedRobots) -> SamplingResult:
        sampler_name = self.selected_sampler_name(mode)
        if sampler_name == "gibbs":
            result = self.gibbs_sampler._sample_result(mode, pinned)
            stats = self._gibbs_sampling_stats.setdefault(mode, [0, 0])
            stats[0] += result.collision_checks
            stats[1] += result.q is not None
            return result

        result = self.joint_sampler._sample_result(mode, pinned)
        stats = self._joint_sampling_stats.setdefault(mode, [0, 0])
        stats[0] += max(1, result.collision_checks)
        stats[1] += result.q is not None
        return result


class AffineSampler(BaseCollisionFreeSampler):
    """Sample affine-feasible proposals, then reject collisions.

    Bounds and pins are included in the polytope. Unconstrained modes delegate
    unchanged. Unavailable decompositions fall back to equality projection and
    inequality rejection; that fallback is not volume-uniform.
    """

    cache_size = 32

    def __init__(self, unconstrained, provider):
        super().__init__(unconstrained.env, unconstrained.config)
        self.unconstrained = unconstrained
        self.provider = provider
        if self.config.affine_sampler not in ("polytope", "rejection"):
            raise ValueError("affine_sampler must be 'polytope' or 'rejection'")
        self._samplers = OrderedDict()

    def selected_sampler_name(self, mode=None):
        if mode is not None and self.provider.for_mode(mode).constraints:
            return "affine"
        return self.unconstrained.selected_sampler_name(mode)

    def sample(self, mode, pinned=None, *, constraints=None):
        active = constraints if constraints is not None else self.provider.for_mode(mode)
        if not active.constraints:
            return self.unconstrained.sample(mode, pinned)
        if active.has_nonlinear:
            raise NotImplementedError("Only affine sampling is supported")
        fixed = self.provider.fixed_robots(pinned)
        if self.config.affine_sampler == "polytope":
            sampler = self._polytope_sampler(active, fixed)
            if sampler is not None:
                x = sampler.draw()
                if x is None:
                    return None
                q = self.env.get_start_pos().from_flat(x)
                if active.satisfied(q, fixed) and self.env.is_collision_free(q, mode):
                    return q
                return None
        q = self.env.sample_config_uniform_in_limits()
        q = active.project(q, fixed)
        if q is not None and self.env.is_collision_free(q, mode):
            return q
        return None

    def _polytope_sampler(self, active, fixed):
        from .sampling_affine import AffinePolytopeSampler

        key = (active, tuple(sorted(fixed.items())))
        if key not in self._samplers:
            system = active._affine_system(fixed) if fixed else active.affine
            try:
                sampler = AffinePolytopeSampler(system)
            except (ValueError, np.linalg.LinAlgError):
                sampler = None
            self._samplers[key] = sampler
            if len(self._samplers) > self.cache_size:
                self._samplers.popitem(last=False)
        self._samplers.move_to_end(key)
        return self._samplers[key]


class ConstraintSampler(AffineSampler):
    """Dispatch affine sampling or joint proposals with nonlinear projection.

    Nonlinear projection preserves pins and bounds, then rejects collisions.
    Its output is neither uniform on the manifold nor a Gibbs sample.
    """

    def __init__(self, unconstrained, provider, nonlinear_method="backtracking", *,
                 seed_fn=None, seeded_probability=0.0, seeded_block="local",
                 local_sigma=0.4):
        super().__init__(unconstrained, provider)
        if nonlinear_method not in ("backtracking", "slsqp_bands"):
            raise ValueError("Unknown nonlinear projection method")
        self.nonlinear_method = nonlinear_method
        if not np.isfinite(seeded_probability) or not 0 <= seeded_probability <= 1:
            raise ValueError("Nonlinear seeded probability must be finite and in [0, 1]")
        if seeded_block not in ("robot", "coordinate", "local"):
            raise ValueError("Nonlinear seeded block must be 'robot', 'coordinate', or 'local'")
        if not np.isfinite(local_sigma) or local_sigma <= 0:
            raise ValueError("Nonlinear local sigma must be finite and positive")
        self.seed_fn = seed_fn
        self.seeded_probability = seeded_probability
        self.seeded_block = seeded_block
        self.local_sigma = float(local_sigma)

    def _proposal(self, mode, pinned, active=None, fixed=None):
        """Resample a free block or local neighborhood of a tree state, or propose globally.

        When affine inequalities coexist with nonlinear constraints, draw the
        global seed uniformly from the affine polytope rather than projecting an
        infeasible box sample onto the polytope boundary.
        """
        if (self.seeded_probability > 0 and self.seed_fn is not None
                and np.random.random() < self.seeded_probability):
            seed = self.seed_fn(mode)
            if seed is not None:
                q = self._copy_config(seed)
                free = [r for r in self.env.robots if r not in (pinned or {})]
                if free:
                    if self.seeded_block == "local":
                        indices = np.asarray(
                            [i for r in free for i in self.env.robot_idx[r]], dtype=int
                        )
                        vals = q.state()
                        vals[indices] = np.clip(
                            vals[indices] + np.random.normal(0.0, self.local_sigma, len(indices)),
                            self.env.limits[0, indices],
                            self.env.limits[1, indices],
                        )
                    elif self.seeded_block == "coordinate":
                        indices = [i for r in free for i in self.env.robot_idx[r]]
                        index = np.random.choice(indices)
                        lower, upper = self.env.limits[:, index]
                        q.state()[index] = np.random.uniform(lower, upper)
                    else:
                        robot = np.random.choice(free)
                        lower, upper = self.env.limits[:, self.env.robot_idx[robot]]
                        q[self.env.robots.index(robot)] = np.random.uniform(lower, upper)
                self._apply_pinned(q, pinned or {})
                return q
        if (active is not None and active.ineq_aff
                and self.config.affine_sampler == "polytope"):
            sampler = self._polytope_sampler(active, fixed or {})
            if sampler is not None:
                x = sampler.draw()
                if x is not None:
                    return self.env.get_start_pos().from_flat(x)
        return self.env.sample_config_uniform_in_limits()

    def selected_sampler_name(self, mode=None):
        if mode is not None and self.provider.for_mode(mode).has_nonlinear:
            return "projected"
        return super().selected_sampler_name(mode)

    def sample(self, mode, pinned=None, *, constraints=None):
        active = constraints if constraints is not None else self.provider.for_mode(mode)
        if not active.has_nonlinear:
            return super().sample(mode, pinned, constraints=active)
        fixed = self.provider.fixed_robots(pinned)
        q = self._proposal(mode, pinned, active, fixed)
        q = active.project(q, fixed, nonlinear_method=self.nonlinear_method)
        if q is not None and self.env.is_collision_free(q, mode):
            return q
        return None

    def sample_attempts(self, mode, pinned=None, *, constraints=None, attempts=1, should_stop=None):
        """Try up to ``attempts`` proposals, using progressive SIMD + batch projection after a first miss."""
        active = constraints if constraints is not None else self.provider.for_mode(mode)
        if attempts <= 0:
            return None
        if should_stop is not None and should_stop():
            return None
        # Attempt 0: single scalar proposal (zero wasted work when acceptance is high).
        q = self.sample(mode, pinned, constraints=active)
        if q is not None or attempts == 1:
            return q
        remaining = attempts - 1
        use_batch = (
            active.has_nonlinear
            and self.nonlinear_method == "backtracking"
            and active.has_fast_batch_eval
            and getattr(self.env, "has_fast_batch_collision", False)
        )
        if not use_batch:
            for _ in range(remaining):
                if should_stop is not None and should_stop():
                    return None
                q = self.sample(mode, pinned, constraints=active)
                if q is not None:
                    return q
            return None

        fixed = self.provider.fixed_robots(pinned)
        start_pos = self.env.get_start_pos()
        wave = 8
        done = 0
        while done < remaining:
            if should_stop is not None and should_stop():
                return None
            count = min(wave, remaining - done)
            done += count
            xs = np.empty((count, len(start_pos.state())), dtype=np.float64)
            for i in range(count):
                xs[i] = self._proposal(mode, pinned, active, fixed).state()
            ok_proj, proj_xs = active.batch_project_vec(xs, fixed, nonlinear_method=self.nonlinear_method)
            p_idx = np.flatnonzero(ok_proj)
            if len(p_idx):
                cands = proj_xs[p_idx]
                cf = self.env.batch_is_collision_free(cands, mode)
                cf_idx = np.flatnonzero(cf)
                if len(cf_idx):
                    return start_pos.from_flat(cands[int(cf_idx[0])])
            if wave < 16:
                wave = 16
        return None


def make_collision_free_sampler(
    env: BaseProblem,
    planner_config: Any,
    seed_fn: SeedFn | None = None,
) -> BaseCollisionFreeSampler:
    config = CollisionFreeSamplerConfig.from_planner_config(planner_config)
    joint = JointRejectionSampler(env, config)
    per_robot = PerRobotRejectionSampler(env, config)
    gibbs = GibbsSampler(env, config, seed_fn)

    if config.sampler == "auto":
        return AutoCollisionFreeSampler(env, config, joint, gibbs)
    if config.sampler == "gibbs":
        return gibbs
    if config.sampler == "per_robot":
        return per_robot
    return joint
