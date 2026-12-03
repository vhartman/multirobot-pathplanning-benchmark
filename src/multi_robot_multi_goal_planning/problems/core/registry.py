import copy
from pathlib import Path
from typing import Callable, Dict, Optional
from importlib import import_module
from functools import partial, wraps
import random
import sys
import warnings

import numpy as np
from multi_robot_multi_goal_planning.problems.planning_env import BaseProblem

EnvFactory = Callable[..., BaseProblem]
REGISTRY: Dict[str, EnvFactory] = {}

# Environment prefix -> module and installation hint.
_OPTIONAL_BACKENDS = {
    "comotion": ("comotion.envs", "Install the CoMotion collision package; see the [comotion] extra."),
    "rai": ("rai.envs", "Install the robotic package for RAI environments."),
    "vampmr": ("vampmr.envs", "Install mr_planner_core and meshcat for the active Python interpreter."),
    "pinocchio": ("pinocchio.envs", "Install the project's [pinocchio] extra."),
    "mujoco": ("mujoco.envs", "Install the project's [mujoco] extra."),
    "roboballet": ("mujoco.envs.roboballet.welding", "Install [mujoco-scenes] and pass the external release directory as assets."),
    "cuarms": ("mujoco.envs.cuarms.packing", "Install [mujoco-scenes] and pass the RoboBallet asset directory as assets."),
}
_BACKEND_ERRORS: Dict[str, ImportError] = {}


def _load_optional_backend(prefix, *, required):
    module, hint = _OPTIONAL_BACKENDS[prefix]
    error = _BACKEND_ERRORS.get(prefix)
    if error is None:
        registered = REGISTRY.copy()
        try:
            import_module(f"multi_robot_multi_goal_planning.problems.{module}")
            return
        except ImportError as exc:
            # Do not expose registrations from a partially imported backend.
            REGISTRY.clear()
            REGISTRY.update(registered)
            error = _BACKEND_ERRORS[prefix] = exc
            if not required:
                warnings.warn(
                    f"Backend {prefix!r} is unavailable: {exc}. {hint}",
                    RuntimeWarning, stacklevel=3,
                )
    if required:
        raise ImportError(f"Cannot load backend {prefix!r}: {error}. {hint}") from error


def _deterministic(factory, seed=0):
    """Build under a fixed seed of the global random streams and restore the caller's states afterwards.

    Builders draw from random / np.random (task assignment, KOMO restarts). Without this, an
    environment depended on the caller's RNG state, so each run seed planned a different instance.
    KOMO solves also draw from rai's own generator, so it is reseeded too, to rai's start-up state:
    otherwise an environment built after any KOMO solve in the same process got other keyframes.
    """
    @wraps(factory)
    def build(*, instance_seed: int = seed, **kwargs):
        py, npy = random.getstate(), np.random.get_state()
        random.seed(instance_seed)
        np.random.seed(instance_seed)
        if "robotic" in sys.modules:
            # rai's start-up seed for every instance_seed: a build equals today's fresh-process build
            from multi_robot_multi_goal_planning.problems.rai.rnd import reseed
            reseed(0)
        try:
            return factory(**kwargs)
        finally:
            random.setstate(py)
            np.random.set_state(npy)
    return build


def register(names):
    """
    names can be:
    - a single string (simple case)
    - a list of (name, kwargs) pairs
    """

    def decorator(factory):
        entries = [(names, {})] if isinstance(names, str) else names
        for name, defaults in entries:
            if name in REGISTRY:
                raise ValueError(f"Duplicate env name: {name}")
            REGISTRY[name] = _deterministic(partial(factory, **defaults))
        return factory

    return decorator

def get_all_environments():
    """Return registered environments, loading available optional backends."""
    for prefix in _OPTIONAL_BACKENDS:
        _load_optional_backend(prefix, required=False)
    return REGISTRY

def get_env_by_name(
    name: str | Path,
    *,
    instance_seed: int = 0,
    backend: Optional[str] = None,
    allow_scene_drift: bool = False,
    **kwargs,
) -> BaseProblem:
    """Construct a named environment or load a frozen snapshot JSON.

    Keyword arguments override preset defaults. ``instance_seed`` controls the
    isolated builder RNG stream (distinct from planner trial seeds). Passing a
    ``.json`` path loads a saved problem snapshot via ``load_snapshot``.
    """
    if isinstance(name, Path) or (isinstance(name, str) and name.endswith(".json")):
        snap_path = Path(name)
        if not snap_path.is_file():
            raise FileNotFoundError(f"Snapshot file not found: {snap_path}")
        from multi_robot_multi_goal_planning.problems.serialization import load_snapshot

        return load_snapshot(
            snap_path,
            backend=backend,
            allow_scene_drift=allow_scene_drift,
        )

    prefix = name.partition(".")[0]
    if name not in REGISTRY and prefix in _OPTIONAL_BACKENDS:
        _load_optional_backend(prefix, required=True)
    try:
        factory = REGISTRY[name]
    except KeyError:
        raise ValueError(f"Unknown environment: {name}") from None
    env = factory(instance_seed=int(instance_seed), **kwargs)
    env._registry_name = name
    env._registry_kwargs = copy.deepcopy(kwargs)
    env._instance_seed = int(instance_seed)
    if backend is not None:
        from multi_robot_multi_goal_planning.problems.serialization import convert_env_backend

        env = convert_env_backend(env, backend)
    return env


def list_envs(prefix: str = ""):
    return sorted(k for k in get_all_environments() if k.startswith(prefix))
