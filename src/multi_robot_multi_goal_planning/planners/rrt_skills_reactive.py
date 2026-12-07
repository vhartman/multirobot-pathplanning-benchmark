import time
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import itertools
import numpy as np

from multi_robot_multi_goal_planning.problems.planning_env import BaseProblem, Mode, Task

from .rrt_skills import RRTSkills, RRTSkillsConfig
from .termination_conditions import IterationTerminationCondition, RuntimeTerminationCondition

DONE = -1
_MASK_BIN_SAMPLES_CAP = 8

@dataclass
class ReactiveRoadmapConfig:
    """Configuration parameters for the roadmap and nature set construction"""
    rrg_runtime: float = 60
    rrg_iters: Optional[int] = None
    inactive_n_samples: int = 1500
    inactive_max_vertices: Optional[int] = None
    inactive_memory_fraction: float = 0.25
    inactive_sample_budget: Optional[int] = None
    inactive_n_samples_min: int = 800
    inactive_goal_bias: float = 0.1
    inactive_max_vel: float = 2.0
    rrg_kinodynamic_steps: int = 5
    rrg_inactive_transition_source: str = "uniform_random"
    inactive_k_max: int = 15
    inactive_dedup_frac: float = 1e-3
    build_shortcut: bool = True
    n_mc: int = 100
    decision_frequency: float = 10.0
    nature_state: str = "position_time"
    bin_tol: Optional[float] = None
    bin_tol_floor: float = 0.05
    joint_entry_states_per_component: int = 32
    inactive_roadmap_structure: str = "auto"
    inactive_lattice_max_dim: int = 2
    inactive_lattice_max_vertices: int = 40000
    inactive_speed: Optional[float] = None
    inactive_reach_epochs: int = 1
    inactive_connect_epochs: int = 1
    seed: int = 0
    fast_phase_a_seed: bool = False
    fast_phase_a_n_seeds: int = 4
    fast_phase_a_seed_seconds: float = 3.0
    fast_phase_a_rrg_burst: float = 2.0
    inactive_corridor_seeding: bool = True
    inactive_corridor_bypass: bool = True
    inactive_densify_cap: int = 380

def active_skill_tasks(env: BaseProblem, mode: Mode) -> List[Task]:
    """
    Returns all tasks currently running an active skill in the given mode. If the mode is terminal
    or none of the active tasks have a skill attached, returns an empty list
    """
    if env.is_terminal_mode(mode):
        return []
    return [env.tasks[t] for t in dict.fromkeys(mode.task_ids)
            if getattr(env.tasks[t], "skill", None) is not None]

def inactive_robots(env: BaseProblem, active_tasks: Sequence[Task]) -> List[str]:
    """
    Returns the names of all robots that are free to move (not executing a skill) These are the
    decision variables that will navigate the inactive roadmap
    """
    active = {r for task in active_tasks for r in task.robots}
    return [r for r in env.robots if r not in active]

def subspace_indices(env: BaseProblem, robots: Sequence[str]) -> np.ndarray:
    """
    Returns the slice of the full configuration vector q that belongs to the given robots Used to
    factorize full states q -> (active_q, inactive_q)
    """
    indices, offset = [], 0
    for robot in env.robots:
        dim = env.robot_dims[robot]
        if robot in robots:
            indices.extend(range(offset, offset + dim))
        offset += dim
    return np.asarray(indices, dtype=int)

def decision_epoch_indices(n_steps: int, dt: float, decision_frequency: float) -> List[int]:
    """Micro-step index observed at each decision epoch t_k = k / decision_frequency"""
    period = 1.0 / decision_frequency
    horizon = (n_steps - 1) * dt
    times = np.arange(0.0, horizon + 1e-12, period)
    indices = np.unique(np.clip(np.rint(times / dt).astype(int), 0, n_steps - 1)).tolist()
    if indices[-1] != n_steps - 1:
        indices.append(n_steps - 1)
    return indices

def reachable_from(adjacency, sources: Sequence[int]) -> List[int]:
    """Vertices reachable from `sources` in an undirected adjacency list, as sorted indices"""
    seen = set(int(v) for v in sources)
    queue = deque(seen)
    while queue:
        for neighbour, _ in adjacency[queue.popleft()]:
            if neighbour not in seen:
                seen.add(neighbour)
                queue.append(neighbour)
    return sorted(seen)

def component_labels(adjacency) -> Tuple[List[int], int]:
    """Connected component membership for an undirected adjacency list"""
    labels, count = [-1] * len(adjacency), 0
    for start in range(len(adjacency)):
        if labels[start] >= 0:
            continue
        for vertex in reachable_from(adjacency, [start]):
            labels[vertex] = count
        count += 1
    return labels, count

class ExitBranch(NamedTuple):
    """
    One mutually exclusive way a multi-skill mode can end, seen from one joint nature state. A joint
    transition advances EVERY component by one decision epoch, so a branch is named by which
    components hit DONE on that step; the ones that did not are still running and carry their new
    states in `remaining`
    """
    prob: float
    finished: Tuple[str, ...]
    active_config: np.ndarray
    remaining: Tuple[int, ...]

@dataclass
class NatureSet:
    """"Discrete" stochastic model (Markov Chain) of the active robot's skill"""
    keys: List[Tuple[int, ...]]
    configs: np.ndarray
    kernel: List[List[Tuple[int, float]]]
    initial: int
    exits: Dict[int, np.ndarray]
    visits: np.ndarray
    bin_tol: float
    rollout_lengths: np.ndarray
    epochs: np.ndarray
    disp: Dict[Tuple[int, int], np.ndarray] = field(default_factory=dict)
    index: Optional[Dict[Tuple[int, ...], int]] = None
    exit_branches: Optional[Dict[int, List["ExitBranch"]]] = None
    components: Optional[List[str]] = None
    samples: Optional[List[np.ndarray]] = None

    @property
    def n_states(self) -> int:
        return len(self.keys)

    @property
    def is_joint(self) -> bool:
        return self.exit_branches is not None

    @property
    def time_indexed(self) -> bool:
        return bool(np.any(self.epochs >= 0))

def compute_grid_resolution(observations, config: ReactiveRoadmapConfig) -> float:
    """Computes spatial quantization threshold (bin_tol)"""
    steps = np.concatenate(
        [np.linalg.norm(np.diff(np.stack(o), axis=0), axis=1) for o in observations if len(o) > 1]
    )
    positive = steps[steps > 1e-9]
    derived = max(1e-9, 0.5 * float(np.median(positive))) if len(positive) else 0.05
    return config.bin_tol if config.bin_tol is not None else max(derived, config.bin_tol_floor)

def quantize_to_nature_key(q: np.ndarray, bin_tol: float) -> Tuple[int, ...]:
    """Maps continuous active-robot spatial coordinates into discrete integer grid indices"""
    return tuple(np.round(q / bin_tol).astype(int).tolist())

def nature_key(q: np.ndarray, epoch: int, bin_tol: float, time_indexed: bool) -> Tuple[int, ...]:
    """Builds the full discrete nature-state key"""
    key = quantize_to_nature_key(q, bin_tol)
    return key + (int(epoch),) if time_indexed else key

def build_nature_set(env: BaseProblem, task: Task, config: ReactiveRoadmapConfig) -> NatureSet:
    """Constructs a discrete Markov transition model for a stochastic skill.

    Calls the generic optional `skill.exact_branches(q_init, task, all_joints, env)`
    hook first; discrete-outcome skills can return exact `(prob, trajectory)` pairs
    while black-box / continuous skills return None and use Monte Carlo rollouts.
    """
    q_init = np.asarray(task.initiation_goal.sample(None), dtype=np.float64)
    skill = task.skill
    exact_branches = (
        skill.exact_branches(q_init, task, env.get_joint_names(), env)
        if hasattr(skill, "exact_branches")
        else None
    )

    if exact_branches is not None:
        trajectories = [np.asarray(t, dtype=np.float64) for _, t in exact_branches]
        weights = [float(p) for p, _ in exact_branches]
    else:
        trajectories = [
            np.asarray(task.skill.rollout(q_init, task, env.get_joint_names(), env, t0=0.0).trajectory,
                       dtype=np.float64)
            for _ in range(config.n_mc)
        ]
        weights = [1.0] * len(trajectories)

    observations = [[t[i] for i in decision_epoch_indices(len(t), task.skill.dt, config.decision_frequency)]
                    for t in trajectories]
    bin_tol = compute_grid_resolution(observations, config)
    time_indexed = config.nature_state == "position_time"
    key_of = lambda q, epoch: nature_key(q, epoch, bin_tol, time_indexed)
    keys, index, epochs, visits = [], {}, [], []
    counts = defaultdict(lambda: defaultdict(float))
    exit_sums, exit_counts = {}, defaultdict(float)
    bin_index, bin_sums, bin_visits, bin_of = {}, [], [], []
    bin_obs = defaultdict(list)

    def state_of(q: np.ndarray, epoch: int, w: float = 1.0) -> int:
        """
        Maps a continuous configuration q observed at a decision epoch to a unique state index and
        accumulates stats
        """
        spatial = quantize_to_nature_key(q, bin_tol)
        if spatial not in bin_index:
            bin_index[spatial] = len(bin_sums)
            bin_sums.append(np.zeros_like(q))
            bin_visits.append(0.0)
        b = bin_index[spatial]
        bin_sums[b] += w * q
        bin_visits[b] += w
        bin_obs[b].append(q)

        key = key_of(q, epoch)
        if key not in index:
            index[key] = len(keys)
            keys.append(key)
            epochs.append(epoch if time_indexed else -1)
            visits.append(0.0)
            bin_of.append(b)
        i = index[key]
        visits[i] += w
        return i

    active_slices = inactive_robot_slices(env, task.robots)
    disp_sums = defaultdict(lambda: np.zeros(len(active_slices)))
    disp_counts = defaultdict(float)

    for rollout, w in zip(observations, weights):
        i_prev, q_prev = None, None
        for epoch, q in enumerate(rollout):
            i = state_of(q, epoch, w)
            if i_prev is not None:
                counts[i_prev][i] += w
                step = np.asarray([float(np.linalg.norm((q - q_prev)[a:b]))
                                   for a, b in active_slices])
                disp_sums[(i_prev, i)] += w * step
                disp_counts[(i_prev, i)] += w
            i_prev, q_prev = i, q
        q_exit = rollout[-1]
        counts[i_prev][DONE] += w
        exit_sums[i_prev] = exit_sums.get(i_prev, np.zeros_like(q_exit)) + w * q_exit
        exit_counts[i_prev] += w

    kernel = [
        [(j, c / sum(counts[i].values())) for j, c in sorted(counts[i].items())]
        for i in range(len(keys))
    ]
    bin_means = np.stack([bin_sums[b] / bin_visits[b] for b in range(len(bin_sums))])
    bin_repr = np.stack([
        min(bin_obs[b], key=lambda q, m=bin_means[b]: float(np.dot(q - m, q - m)))
        for b in range(len(bin_sums))
    ])
    bin_samples = []
    for b in range(len(bin_sums)):
        obs = np.asarray(bin_obs[b], dtype=np.float64)
        chosen = [int(np.argmin(np.linalg.norm(obs - bin_repr[b], axis=1)))]
        d = np.linalg.norm(obs - obs[chosen[0]], axis=1)
        while len(chosen) < min(_MASK_BIN_SAMPLES_CAP, len(obs)):
            nxt = int(np.argmax(d))
            if d[nxt] <= 0.0:
                break
            chosen.append(nxt)
            d = np.minimum(d, np.linalg.norm(obs - obs[nxt], axis=1))
        bin_samples.append(obs[chosen])
    visit_scale = config.n_mc if exact_branches is not None else 1
    return NatureSet(
        keys=keys,
        configs=bin_repr[np.asarray(bin_of, dtype=int)],
        samples=[bin_samples[b] for b in np.asarray(bin_of, dtype=int)],
        kernel=kernel,
        initial=index[key_of(observations[0][0], 0)],
        exits={i: exit_sums[i] / exit_counts[i] for i in exit_sums},
        visits=np.maximum(1, np.round(np.asarray(visits, dtype=float) * visit_scale)).astype(int),
        bin_tol=bin_tol,
        rollout_lengths=np.asarray([len(t) for t in trajectories], dtype=int),
        epochs=np.asarray(epochs, dtype=int),
        disp={k: disp_sums[k] / disp_counts[k] for k in disp_sums},
    )

def product_nature_set(natures: Sequence[NatureSet], task_names: Sequence[str],
                       entries: Sequence[Tuple[int, ...]]) -> NatureSet:
    """
    Builds the joint stochastic model of a mode that runs SEVERAL skills at the same time. The joint
    state is the tuple of component states
    """
    K = len(natures)
    if K == 1:
        return natures[0]
    widths = [n.configs.shape[1] for n in natures]
    if not all(n.time_indexed for n in natures):

        raise ValueError("product_nature_set needs nature_state='position_time' on every "
                         "component; the joint model advances all skills in lockstep")

    index: Dict[Tuple[int, ...], int] = {}
    states: List[Tuple[int, ...]] = []

    def state_id(tup: Tuple[int, ...]) -> int:
        if tup not in index:
            index[tup] = len(states)
            states.append(tup)
        return index[tup]

    queue = deque()
    for entry in dict.fromkeys(tuple(int(c) for c in e) for e in entries):
        if entry not in index:
            state_id(entry)
            queue.append(entry)
    if not states:
        raise ValueError("product_nature_set was given no entry states")

    kernel: List[List[Tuple[int, float]]] = []
    branches: Dict[int, List[ExitBranch]] = {}
    exits: Dict[int, np.ndarray] = {}

    while queue:
        tup = queue.popleft()
        j = index[tup]
        while len(kernel) <= j:
            kernel.append([])

        onward: Dict[Tuple[int, ...], float] = {}
        raw_branches: List[Tuple[float, Tuple[str, ...], np.ndarray, Tuple[int, ...]]] = []
        combos: List[Tuple[Tuple[int, ...], float]] = [((), 1.0)]
        for i in range(K):
            nxt = []
            for prefix, p in combos:
                for x, q in natures[i].kernel[tup[i]]:
                    nxt.append((prefix + (int(x),), p * q))
            combos = nxt

        for succ, p in combos:
            if p <= 0.0:
                continue
            finished = tuple(i for i in range(K) if succ[i] == DONE)
            if not finished:
                onward[succ] = onward.get(succ, 0.0) + p
                continue

            active = np.concatenate([
                natures[i].exits[tup[i]] if i in finished else natures[i].configs[succ[i]]
                for i in range(K)])
            raw_branches.append((p, tuple(task_names[i] for i in finished), active, succ))

        total_done = sum(p for p, _, _, _ in raw_branches)
        for succ, p in onward.items():
            if succ not in index:
                state_id(succ)
                queue.append(succ)
            kernel[j].append((index[succ], p))
        if total_done > 0.0:
            kernel[j].append((DONE, total_done))
            branches[j] = [ExitBranch(p / total_done, names, active, rem)
                           for p, names, active, rem in raw_branches]
            exits[j] = sum((p / total_done) * active for p, _, active, _ in raw_branches)
        kernel[j].sort()

    while len(kernel) < len(states):
        kernel.append([])

    configs = np.empty((len(states), sum(widths)), dtype=np.float64)
    keys: List[Tuple[int, ...]] = []
    epochs = np.empty(len(states), dtype=int)
    visits = np.empty(len(states), dtype=float)
    for j, tup in enumerate(states):
        configs[j] = np.concatenate([natures[i].configs[tup[i]] for i in range(K)])
        keys.append(tuple(k for i in range(K) for k in natures[i].keys[tup[i]]))

        epochs[j] = max(int(natures[i].epochs[tup[i]]) for i in range(K))
        visits[j] = float(np.prod([natures[i].visits[tup[i]] for i in range(K)]))

    fresh = tuple(n.initial for n in natures)
    initial = index.get(fresh)
    if initial is None:
        entry_ids = [index[tuple(int(c) for c in e)] for e in entries if tuple(int(c) for c in e) in index]
        initial = max(entry_ids, key=lambda j: visits[j]) if entry_ids else 0

    # Preserve multi-sample bin coverage for concurrent skill modes!
    joint_samples = None
    if all(n.samples is not None for n in natures):
        joint_samples = []
        for j, tup in enumerate(states):
            comp_s = [natures[i].samples[tup[i]] for i in range(K)]
            n_comb = min(_MASK_BIN_SAMPLES_CAP, max(len(s) for s in comp_s))
            rows = [
                np.concatenate([comp_s[i][r % len(comp_s[i])] for i in range(K)])
                for r in range(n_comb)
            ]
            joint_samples.append(np.asarray(rows, dtype=np.float64))

    return NatureSet(
        keys=keys,
        configs=configs,
        samples=joint_samples,
        kernel=kernel,
        initial=int(initial),
        exits=exits,
        visits=visits.astype(int),
        bin_tol=float(min(n.bin_tol for n in natures)),
        rollout_lengths=np.concatenate([n.rollout_lengths for n in natures]),
        epochs=epochs,
        index=index,
        exit_branches=branches,
        components=list(task_names),
    )

def sample_kernel_trajectory(nature: NatureSet, rng, max_epochs: int = 10000) -> List[int]:
    """Walks the counted kernel from `initial` until DONE, returning the nature states visited"""
    state, visited = nature.initial, [nature.initial]
    for _ in range(max_epochs):
        successors = nature.kernel[state]
        if not successors:
            break
        state = int(rng.choice([j for j, _ in successors], p=[p for _, p in successors]))
        if state == DONE:
            break
        visited.append(state)
    return visited

@dataclass
class InactiveRoadmap:
    """Roadmap graph spanning the joint subspace of inactive robots during a skill mode"""
    mode: Mode
    robots: List[str]
    indices: np.ndarray
    vertices: np.ndarray
    adjacency: List[List[Tuple[int, np.ndarray]]]
    seeds: Dict[str, List[int]] = field(default_factory=dict)
    n_sampled: int = 0
    n_stranded_seeds: int = 0
    max_vertices: Optional[int] = None
    build_stats: Dict[str, int] = field(default_factory=dict)

    @property
    def n_vertices(self) -> int:
        return len(self.vertices)

    @property
    def n_edges(self) -> int:
        return sum(len(a) for a in self.adjacency) // 2

def inactive_robot_slices(env, robots: Sequence[str]) -> List[Tuple[int, int]]:
    """Offsets of each inactive robot inside the packed inactive subspace vector"""
    slices, offset = [], 0
    for robot in robots:
        slices.append((offset, offset + env.robot_dims[robot]))
        offset += env.robot_dims[robot]
    return slices

def inactive_speed(config: "ReactiveRoadmapConfig", env) -> float:
    """How fast an inactive robot moves inside a skill window, in configuration units per second"""
    speed = config.inactive_speed
    if speed is not None:
        return float(speed)

    return float(config.inactive_max_vel)

def inactive_step_radius(config: "ReactiveRoadmapConfig", env) -> float:
    """
    How far an inactive robot travels in ONE decision epoch, and therefore the maximum length of an
    inactive-roadmap edge: one edge is one action is one epoch
    """
    return inactive_speed(config, env) / config.decision_frequency

def inactive_reach_radius(config: "ReactiveRoadmapConfig", env) -> float:
    """
    How far the roadmap BUILDER may reach in one growth/connection step -- a search radius, not a
    speed, and deliberately several epochs long
    """
    return config.inactive_reach_epochs * inactive_step_radius(config, env)

def inactive_edge_length(diff, slices) -> float:
    """
    Length of an inactive-subspace displacement in the ONLY metric that is consistent with what
    prices it and what executes it: the maximum PER-ROBOT L2 norm
    """
    return max((float(np.linalg.norm(diff[s:e])) for s, e in slices), default=0.0)

def inactive_edge_lengths(deltas, slices) -> np.ndarray:
    """Vectorised `inactive_edge_length` over a stack of displacements, shape (n, d) -> (n,)"""
    deltas = np.asarray(deltas, dtype=np.float64)
    if deltas.ndim == 1:
        deltas = deltas[None, :]
    if not slices:
        return np.zeros(len(deltas))
    return np.max(
        np.stack([np.linalg.norm(deltas[:, s:e], axis=1) for s, e in slices], axis=1), axis=1
    )

def _lattice_p_max(env, robots) -> int:
    """
    Largest per-robot DOF count in the inactive subspace. The lattice's diagonal edge spans
    `h*sqrt(d)` in the joint norm but only `h*sqrt(p_max)` in the per-robot max norm, where p_max is
    the widest single robot -- so `h = step_radius/sqrt(d)` under-steps by `sqrt(d/p_max)`, i.e
    """
    return max((env.robot_dims[r] for r in robots), default=1)

def inactive_feasibility(env, mode, robots, indices, template=None):
    """
    Returns (free, edge_free) for the inactive subspace of a skill mode.
    Uses SIMD batched partial-robot collision checks when CoMotion is active.
    """
    if template is None:
        template = np.asarray(env.get_start_pos().state(), dtype=np.float64)
    has_batch = (
        getattr(env, "_collision_checker", None) is not None
        and hasattr(env, "batch_is_collision_free")
    )

    def free(q_sub) -> bool:
        q = template.copy()
        q[indices] = q_sub
        return bool(env.is_collision_free_for_robot(robots, q, mode))

    def edge_free(a, b) -> bool:
        n = max(2, int(np.ceil(float(np.linalg.norm(b - a)) / env.collision_resolution)))
        if n <= 2:
            return True
        ts = np.linspace(0.0, 1.0, n + 1)[1:-1]
        if has_batch:
            qs = np.broadcast_to(template, (len(ts), len(template))).copy()
            qs[:, indices] = a[None, :] + ts[:, None] * (b - a)[None, :]
            return bool(np.all(env.batch_is_collision_free(qs, mode, robots=robots)))
        env.set_to_mode(mode)
        q = template.copy()
        for t in ts:
            q[indices] = a + t * (b - a)
            if not env.is_collision_free_for_robot(robots, q, mode, set_mode=False):
                return False
        return True

    return free, edge_free

def _available_memory_bytes() -> Optional[float]:
    """MemAvailable from /proc/meminfo, or None where that is not readable"""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) * 1024.0
    except Exception:
        return None
    return None

def shape_bounding_radius(shape_type: str, size: np.ndarray) -> float:
    """
    Radius of a sphere centred on the frame origin that contains the whole shape. ||getSize()||_2
    was the original, layout-agnostic answer, and it is sound for every rai type -- but it is
    roughly a factor of two too large on the two types these environments are built from, because a
    size vector holds FULL extents while the shape is centred on its frame
    """
    size = np.asarray(size, dtype=float).ravel()

    if shape_type == "ST.capsule" and size.size >= 2:
        return 0.5 * float(size[0]) + float(size[-1])
    if shape_type == "ST.cylinder" and size.size >= 2:
        return float(np.hypot(0.5 * float(size[0]), float(size[-1])))

    if shape_type in ("ST.box", "ST.ssBox") and size.size >= 3:
        corner = 0.5 * float(np.linalg.norm(size[:3]))
        return corner + (float(size[3]) if size.size > 3 else 0.0)
    if shape_type == "ST.sphere" and size.size >= 1:
        return float(size[0])
    return float(np.linalg.norm(size))

_FRAME_SPHERE_CACHE: Dict[Tuple, Tuple[List, np.ndarray]] = {}

def robot_frame_spheres(env, robots: Sequence[str], q: Optional[np.ndarray] = None):
    """Conservative per-frame bounding spheres for `robots`, as (rai frame handles, radii)"""
    cache_key = (id(env.C), tuple(robots))
    cached = _FRAME_SPHERE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    shaped = []
    for name in env.C.getFrameNames():
        frame = env.C.getFrame(name)
        try:
            shape_type = str(frame.getShapeType())
            if shape_type in ("ST.none", "ST.marker"):
                continue
            size = np.asarray(frame.getSize(), dtype=float).ravel()
        except Exception:
            continue
        if size.size == 0:
            continue
        radius = shape_bounding_radius(shape_type, size)
        if radius <= 0.0:
            continue
        shaped.append((name, frame, radius))
    if not shaped:
        return [], np.zeros(0)

    keep = np.array([env._frame_owner(name) in robots for name, _, _ in shaped])

    if q is not None:
        indices = subspace_indices(env, robots)
        if len(indices):
            handles = [f for _, f, _ in shaped]
            q = np.asarray(q, dtype=np.float64)
            env.C.setJointState(q)
            base = np.asarray([f.getPosition() for f in handles], dtype=np.float64)
            for k in indices:
                probe = q.copy()
                probe[k] += 1e-3
                env.C.setJointState(probe)
                moved = np.asarray([f.getPosition() for f in handles], dtype=np.float64)
                keep |= np.linalg.norm(moved - base, axis=1) > 1e-9
            env.C.setJointState(q)

    frames = [f for (name, f, r), k in zip(shaped, keep) if k]
    radii = np.asarray([r for (name, f, r), k in zip(shaped, keep) if k], dtype=np.float64)
    _FRAME_SPHERE_CACHE[cache_key] = (frames, radii)
    return frames, radii

def frame_positions(env, frames: Sequence, q: np.ndarray) -> np.ndarray:
    """
    World positions of `frames` (handles from robot_frame_spheres) at full configuration q, shape
    (len(frames), 3)
    """
    env.C.setJointState(q)
    return np.asarray([f.getPosition() for f in frames], dtype=np.float64)

def enclosing_sphere(positions: np.ndarray, radii: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    One sphere containing all the given frame spheres: centred on their centroid, with a radius that
    reaches the furthest frame surface. Cheap and conservative -- the first (and for a single-shape
    robot, only) level of the broad-phase
    """
    if len(positions) == 0:
        return np.zeros(3), 0.0
    centre = positions.mean(axis=0)
    return centre, float(np.max(np.linalg.norm(positions - centre, axis=1) + radii))

def sample_inactive_task_goals(env, mode, robots, indices) -> List[np.ndarray]:
    """Goal configurations for the tasks of this mode that belong ENTIRELY to inactive robots"""
    goals, inactive = [], set(robots)
    template = np.asarray(env.get_start_pos().state(), dtype=np.float64)
    for task_id in dict.fromkeys(mode.task_ids):
        task = env.tasks[task_id]
        if task.goal is None or not set(task.robots).issubset(inactive):
            continue
        sample = np.asarray(task.goal.sample(mode), dtype=np.float64)
        q, offset = template.copy(), 0
        for robot in task.robots:
            dim = env.robot_dims[robot]
            q[subspace_indices(env, [robot])] = sample[offset : offset + dim]
            offset += dim
        goals.append(q[indices])
    return goals

def _subdivide_edges(vertices, adjacency, array, slices, epoch_step, free, stats=None):
    """
    Cuts every edge longer than `epoch_step` into equal one-epoch pieces, inserting the interior
    points as new vertices on the straight segment
    """
    n0 = len(vertices)
    pairs = {(i, j) for i, nbrs in enumerate(adjacency) for j, _ in nbrs if i < j}
    keep = [[] for _ in range(n0)]
    new_pts: List[np.ndarray] = []
    new_links: List[Tuple[int, int]] = []

    def step_of(a, b):
        d = b - a
        return np.asarray([float(np.linalg.norm(d[s:e])) for s, e in slices])

    for i, j in pairs:
        a, b = array[i], array[j]
        length = inactive_edge_length(b - a, slices)
        k = int(np.ceil(length / epoch_step - 1e-9))
        if k <= 1:
            keep[i].append(j)
            continue
        interior = [a + (b - a) * (t / k) for t in range(1, k)]
        if not all(free(q) for q in interior):

            if stats is not None:
                stats["subdiv_edges_dropped"] = stats.get("subdiv_edges_dropped", 0) + 1
            continue
        if stats is not None:
            stats["subdiv_edges_split"] = stats.get("subdiv_edges_split", 0) + 1
            stats["subdiv_vertices"] = stats.get("subdiv_vertices", 0) + (k - 1)
        base = n0 + len(new_pts)
        new_pts.extend(interior)
        chain = [i] + list(range(base, base + k - 1)) + [j]
        new_links.extend(zip(chain[:-1], chain[1:]))

    vertices = list(vertices) + new_pts
    array = np.vstack([array, np.stack(new_pts)]) if new_pts else array
    adjacency = [[] for _ in range(len(vertices))]
    for i, nbrs in enumerate(keep):
        for j in nbrs:
            new_links.append((i, j))
    for i, j in new_links:
        st = step_of(array[i], array[j])
        adjacency[i].append((j, st))
        adjacency[j].append((i, st))
    return vertices, adjacency, array

def _lattice_is_affordable(env, indices, config, robots=None) -> bool:
    """Whether a regular lattice over this inactive subspace fits the configured budget"""
    d = len(indices)
    if d == 0 or d > config.inactive_lattice_max_dim:
        return False
    p_max = _lattice_p_max(env, robots) if robots else d
    h = inactive_step_radius(config, env) / np.sqrt(p_max)
    span = env.limits[1, indices] - env.limits[0, indices]
    n = float(np.prod(np.floor(span / h) + 1.0))
    return n <= config.inactive_lattice_max_vertices

def build_inactive_lattice(env, mode, active_tasks, seed_configs, config) -> InactiveRoadmap:
    """
    Regular-lattice roadmap over the inactive subspace, for the low-dimensional case. Same contract
    as build_inactive_roadmap -- one edge is one action is one decision epoch, seeds are exact, the
    result is pruned to what a mode entry can reach -- but the vertices lie on lines instead of
    being scattered, which is the only way to get a straight executed path
    """
    robots = inactive_robots(env, active_tasks)
    indices = subspace_indices(env, robots)
    slices = inactive_robot_slices(env, robots)
    step_radius = inactive_step_radius(config, env)
    d = len(indices)
    h = step_radius / np.sqrt(_lattice_p_max(env, robots))
    free, edge_free = inactive_feasibility(env, mode, robots, indices)
    lower, upper = env.limits[0, indices], env.limits[1, indices]
    axes = [np.arange(lower[k], upper[k] + 1e-9, h) for k in range(d)]
    shape = tuple(len(a) for a in axes)
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, d)
    occupied = np.array([free(q) for q in grid], dtype=bool)
    n_grid = len(grid)
    vertices = [grid[i] for i in range(n_grid)]
    adjacency: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(n_grid)]
    seeds: Dict[str, List[int]] = {"entry": [], "task_goal": []}

    def link(i: int, j: int) -> None:
        diff = vertices[j] - vertices[i]
        step = np.asarray([float(np.linalg.norm(diff[a:b])) for a, b in slices])
        adjacency[i].append((j, step))
        adjacency[j].append((i, step))

    offsets = [o for o in itertools.product((-1, 0, 1), repeat=d) if any(o)]
    strides = np.array([int(np.prod(shape[k + 1:])) for k in range(d)], dtype=np.int64)
    for flat in range(n_grid):
        if not occupied[flat]:
            continue
        idx = np.array(np.unravel_index(flat, shape), dtype=np.int64)
        for off in offsets:
            nb = idx + np.asarray(off, dtype=np.int64)
            if np.any(nb < 0) or np.any(nb >= np.asarray(shape)):
                continue
            j = int(np.dot(nb, strides))
            if j <= flat or not occupied[j]:
                continue
            if edge_free(vertices[flat], vertices[j]):
                link(flat, j)

    array = np.stack(vertices)

    def add_seed(q_sub, kind: str) -> None:
        q_sub = np.asarray(q_sub, dtype=np.float64)
        if not free(q_sub):
            return

        near = int(np.argmin(np.linalg.norm(array[:n_grid] - q_sub, axis=1)))
        if occupied[near] and float(np.linalg.norm(array[near] - q_sub)) < 1e-9:
            seeds[kind].append(near)
            return
        vertices.append(q_sub)
        adjacency.append([])
        i = len(vertices) - 1
        seeds[kind].append(i)

        distances = inactive_edge_lengths(array[:n_grid] - q_sub, slices)
        cand = np.nonzero((distances <= step_radius) & occupied)[0]
        for j in map(int, cand[np.argsort(distances[cand])]):
            if len(adjacency[i]) >= config.inactive_k_max:
                break
            if edge_free(q_sub, array[j]):
                link(i, j)

    for q_sub in seed_configs:
        add_seed(q_sub, "entry")
    for q_sub in sample_inactive_task_goals(env, mode, robots, indices):
        add_seed(q_sub, "task_goal")

    array = np.stack(vertices)
    n_sampled = int(occupied.sum()) + (len(vertices) - n_grid)
    kept = reachable_from(adjacency, seeds["entry"]) if seeds["entry"] else [
        i for i in range(len(vertices)) if adjacency[i] or i >= n_grid]
    remap = {old: new for new, old in enumerate(kept)}
    return InactiveRoadmap(
        mode=mode,
        robots=robots,
        indices=indices,
        vertices=array[kept],
        adjacency=[[(remap[j], w) for j, w in adjacency[i] if j in remap] for i in kept],
        seeds={k: [remap[i] for i in v if i in remap] for k, v in seeds.items()},
        n_sampled=n_sampled,
        n_stranded_seeds=sum(1 for i in seeds["entry"] + seeds["task_goal"] if i not in remap),
    )

def build_inactive_roadmap(env, mode, active_tasks, seed_configs, config,
                           rrg_subtree=None, seams=None) -> InactiveRoadmap:
    """
    Builds the inactive roadmap for a skill mode. - If 2D / lattice is affordable: uses
    build_inactive_lattice
    """
    robots = inactive_robots(env, active_tasks)
    indices = subspace_indices(env, robots)
    if len(indices) == 0:
        return InactiveRoadmap(
            mode, robots, indices, np.zeros((1, 0)), [[]], seeds={"entry": [], "task_goal": []}
        )

    structure = config.inactive_roadmap_structure
    if structure == "lattice" or (
            structure == "auto" and _lattice_is_affordable(env, indices, config, robots)):
        return build_inactive_lattice(env, mode, active_tasks, seed_configs, config)

    return build_inactive_roadmap_from_rrg(
        env, mode, active_tasks, seed_configs, config,
        rrg_subtree=rrg_subtree, seams=seams
    )

def _subspace_rrt_connect(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    free,
    edge_free,
    lower: np.ndarray,
    upper: np.ndarray,
    step_size: float,
    rng: np.random.Generator,
    max_iters: int = 160,
) -> Optional[List[np.ndarray]]:
    """Fast bidirectional RRT-Connect inside a skill mode's inactive-robot subspace."""
    q_start = np.asarray(q_start, dtype=np.float64)
    q_goal = np.asarray(q_goal, dtype=np.float64)
    if float(np.linalg.norm(q_goal - q_start)) < 1e-6:
        return [q_start, q_goal]
    if edge_free(q_start, q_goal):
        return [q_start, q_goal]

    tree_a: List[np.ndarray] = [q_start]
    parent_a: List[int] = [-1]
    tree_b: List[np.ndarray] = [q_goal]
    parent_b: List[int] = [-1]
    swapped = False

    def _nearest(tree: List[np.ndarray], q: np.ndarray) -> int:
        arr = np.asarray(tree, dtype=np.float64)
        return int(np.argmin(np.sum((arr - q) ** 2, axis=1)))

    def _extend(tree: List[np.ndarray], parents: List[int], q_target: np.ndarray) -> Tuple[int, int]:
        ni = _nearest(tree, q_target)
        q_near = tree[ni]
        diff = q_target - q_near
        dist = float(np.linalg.norm(diff))
        if dist <= 1e-9:
            return 2, ni  # reached
        if dist <= step_size:
            q_new = q_target
            status = 2
        else:
            q_new = q_near + diff * (step_size / dist)
            status = 1
        if not free(q_new) or not edge_free(q_near, q_new):
            return 0, -1
        tree.append(q_new)
        parents.append(ni)
        return status, len(tree) - 1

    def _connect(tree: List[np.ndarray], parents: List[int], q_target: np.ndarray) -> Tuple[int, int]:
        last_idx = -1
        for _ in range(32):
            st, idx = _extend(tree, parents, q_target)
            if st == 0:
                return 0, last_idx
            last_idx = idx
            if st == 2:
                return 2, idx
        return 1, last_idx

    def _trace(tree: List[np.ndarray], parents: List[int], idx: int) -> List[np.ndarray]:
        out = []
        while idx >= 0:
            out.append(tree[idx])
            idx = parents[idx]
        out.reverse()
        return out

    mid = 0.5 * (q_start + q_goal)
    span = np.maximum(0.5, 1.2 * np.abs(q_goal - q_start))

    for it in range(max_iters):
        if it % 5 == 0:
            q_rand = np.clip(mid + rng.normal(scale=0.6 * span), lower, upper)
        else:
            q_rand = rng.uniform(lower, upper)
        st_a, idx_a = _extend(tree_a, parent_a, q_rand)
        if st_a != 0:
            st_b, idx_b = _connect(tree_b, parent_b, tree_a[idx_a])
            if st_b == 2:
                path_a = _trace(tree_a, parent_a, idx_a)
                path_b = _trace(tree_b, parent_b, idx_b)
                path_b.reverse()
                full = path_a + path_b[1:]
                if swapped:
                    full.reverse()
                return full
        tree_a, tree_b = tree_b, tree_a
        parent_a, parent_b = parent_b, parent_a
        swapped = not swapped
    return None


def _shortcut_subspace_path(
    path: List[np.ndarray],
    edge_free,
    rng: np.random.Generator,
    n_iters: int = 24,
) -> List[np.ndarray]:
    """Fast chord shortcutting for a subspace corridor path."""
    if len(path) <= 2:
        return list(path)
    pts = [np.asarray(p, dtype=np.float64) for p in path]
    # Greedy backward-pass pruning first
    i = 0
    pruned = [pts[0]]
    while i < len(pts) - 1:
        found = i + 1
        for j in range(len(pts) - 1, i + 1, -1):
            if edge_free(pts[i], pts[j]):
                found = j
                break
        pruned.append(pts[found])
        i = found
    pts = pruned
    if len(pts) <= 2:
        return pts

    # Subdivide slightly and do random interior chord shortcuts
    for _ in range(n_iters):
        if len(pts) <= 2:
            break
        ia = int(rng.integers(0, len(pts) - 1))
        ib = int(rng.integers(ia + 1, len(pts)))
        if ib <= ia + 1:
            continue
        ta = float(rng.uniform(0.0, 1.0)) if ia > 0 else 0.0
        tb = float(rng.uniform(0.0, 1.0)) if ib < len(pts) - 1 else 1.0
        qa = pts[ia] + ta * (pts[ia + 1] - pts[ia]) if ia < len(pts) - 1 else pts[ia]
        qb = pts[ib - 1] + tb * (pts[ib] - pts[ib - 1]) if ib > 0 else pts[ib]
        old_len = (
            float(np.linalg.norm(pts[ia + 1] - qa))
            + sum(float(np.linalg.norm(pts[k + 1] - pts[k])) for k in range(ia + 1, ib - 1))
            + float(np.linalg.norm(qb - pts[ib - 1]))
        )
        new_len = float(np.linalg.norm(qb - qa))
        if new_len + 1e-4 < old_len and edge_free(qa, qb):
            mid_pts = []
            if float(np.linalg.norm(qa - pts[ia])) > 1e-5:
                mid_pts.append(qa)
            if float(np.linalg.norm(qb - pts[ib])) > 1e-5:
                mid_pts.append(qb)
            pts = pts[: ia + 1] + mid_pts + pts[ib:]
    return pts


def build_inactive_roadmap_from_rrg(
    env,
    mode: Mode,
    active_tasks: List[Task],
    seed_configs: Sequence[np.ndarray],
    config: "ReactiveRoadmapConfig",
    rrg_subtree: Optional[Any] = None,
    seams: Optional[Dict] = None,
) -> InactiveRoadmap:
    """
    Builds an inactive roadmap by extracting vertices, continuous rollout waypoints, and edges
    directly from the multi-robot RRG subtree constructed in Phase A, augmented with entry seeds,
    exit seams, and collision-free cross connections
    """
    robots = inactive_robots(env, active_tasks)
    indices = subspace_indices(env, robots)
    if len(indices) == 0:
        return InactiveRoadmap(
            mode, robots, indices, np.zeros((1, 0)), [[]], seeds={"entry": [], "task_goal": []}
        )

    slices = inactive_robot_slices(env, robots)
    epoch_step = inactive_step_radius(config, env)
    step_radius = inactive_reach_radius(config, env)
    connect_radius = max(step_radius, config.inactive_connect_epochs * epoch_step)
    free, edge_free = inactive_feasibility(env, mode, robots, indices)
    vertices: List[np.ndarray] = []
    adjacency: List[List[Tuple[int, np.ndarray]]] = []
    seeds: Dict[str, List[int]] = {"entry": [], "task_goal": []}
    build_stats: Dict[str, int] = {}

    def link(i: int, j: int) -> None:
        if i == j or i < 0 or j < 0:
            return
        if any(nb == j for nb, _ in adjacency[i]):
            return
        diff = vertices[j] - vertices[i]
        step = np.asarray([float(np.linalg.norm(diff[s:e])) for s, e in slices])
        adjacency[i].append((j, step))
        adjacency[j].append((i, step))

    def add_point(q_sub, kind: Optional[str] = None) -> int:
        q_sub = np.asarray(q_sub, dtype=np.float64)
        if not free(q_sub):
            return -1

        check_start = max(0, len(vertices) - 100)
        for existing_idx in range(check_start, len(vertices)):
            if np.linalg.norm(vertices[existing_idx] - q_sub) < 1e-4:
                if kind:
                    seeds[kind].append(existing_idx)
                return existing_idx
        idx = len(vertices)
        vertices.append(q_sub)
        adjacency.append([])
        if kind:
            seeds[kind].append(idx)
        return idx

    for q_sub in seed_configs:
        add_point(q_sub, "entry")
    for q_sub in sample_inactive_task_goals(env, mode, robots, indices):
        add_point(q_sub, "task_goal")

    # Structured RRT-Connect + elevated/retracted bypass corridors from entry seeds to
    # inactive task goals: guarantees obstacle-clearing highways (zero stranded goals even
    # in 7-DoF walled bins) plus a smooth yield/bypass corridor when the active robot blocks
    # the direct chord during retries or long skill branches.
    corridor_rng = np.random.default_rng(int(config.seed) + 7919 + hash(tuple(mode.task_ids)) % 100003)
    lower_sub = np.asarray(env.limits[0, indices], dtype=np.float64)
    upper_sub = np.asarray(env.limits[1, indices], dtype=np.float64)
    rrt_step = max(0.8, 2.5 * epoch_step)

    def _insert_corridor(pts: List[np.ndarray]) -> None:
        prev_i = -1
        for pt in pts:
            ci = add_point(pt)
            if ci >= 0 and prev_i >= 0 and ci != prev_i:
                link(prev_i, ci)
            if ci >= 0:
                prev_i = ci

    if getattr(config, "inactive_corridor_seeding", True) and seeds["entry"] and seeds["task_goal"]:
        q_home_sub = np.asarray(env.get_start_pos().state(), dtype=np.float64)[indices]
        # Representative entry seed (1 primary seed keeps corridor build fast & compact)
        rep_entries = [seeds["entry"][0]]

        n_corridors = 0
        for e_idx in rep_entries:
            q_e = vertices[e_idx]
            for g_idx in seeds["task_goal"][:2]:
                q_g = vertices[g_idx]
                if float(np.linalg.norm(q_g - q_e)) < 1e-4:
                    continue
                # 1. Direct obstacle-free shortcutted highway (zero stranded goals, minimal length!)
                direct = _subspace_rrt_connect(
                    q_e, q_g, free, edge_free, lower_sub, upper_sub, rrt_step, corridor_rng, max_iters=120
                )
                if direct is not None:
                    direct = _shortcut_subspace_path(direct, edge_free, corridor_rng, n_iters=24)
                    _insert_corridor(direct)
                    n_corridors += 1

                # 2. Gentle elevated / retracted bypass corridor (30% blend toward ready/home pose)
                #    so inactive robot can smoothly arc around an active skill without large detour excess
                if getattr(config, "inactive_corridor_bypass", True):
                    chord_mid = 0.5 * (q_e + q_g)
                    q_bp = 0.70 * chord_mid + 0.30 * q_home_sub
                    if (
                        float(np.linalg.norm(q_bp - chord_mid)) > 0.25
                        and float(np.linalg.norm(q_bp - q_e)) > 0.25
                        and float(np.linalg.norm(q_bp - q_g)) > 0.25
                        and free(q_bp)
                    ):
                        leg1 = _subspace_rrt_connect(
                            q_e, q_bp, free, edge_free, lower_sub, upper_sub, rrt_step, corridor_rng, max_iters=60
                        )
                        if leg1 is not None:
                            leg2 = _subspace_rrt_connect(
                                q_bp, q_g, free, edge_free, lower_sub, upper_sub, rrt_step, corridor_rng, max_iters=60
                            )
                            if leg2 is not None:
                                leg1 = _shortcut_subspace_path(leg1, edge_free, corridor_rng, n_iters=10)
                                leg2 = _shortcut_subspace_path(leg2, edge_free, corridor_rng, n_iters=10)
                                _insert_corridor(leg1 + leg2[1:])
                                n_corridors += 1
        build_stats["corridors_added"] = n_corridors

    node_to_vtx: Dict[int, int] = {}
    if rrg_subtree is not None and hasattr(rrg_subtree, "nodes") and rrg_subtree.size > 0:
        nodes = rrg_subtree.nodes[: rrg_subtree.size]
        for node in nodes:

            if (node.skill_edge is not None and hasattr(node.skill_edge, "waypoints")
                    and len(node.skill_edge.waypoints) > 0):
                wps = node.skill_edge.waypoints
                prev_idx = node_to_vtx.get(id(node.parent)) if node.parent is not None else None
                for k in range(len(wps)):
                    wp_sub = np.asarray(wps[k, indices], dtype=np.float64)
                    curr_idx = add_point(wp_sub)
                    if curr_idx >= 0 and prev_idx is not None and curr_idx != prev_idx:
                        link(prev_idx, curr_idx)
                    if curr_idx >= 0:
                        prev_idx = curr_idx
                if prev_idx is not None:
                    node_to_vtx[id(node)] = prev_idx
            else:
                q_sub = np.asarray(node.state.q.state()[indices], dtype=np.float64)
                curr_idx = add_point(q_sub)
                if curr_idx >= 0:
                    node_to_vtx[id(node)] = curr_idx
                    if node.parent is not None and id(node.parent) in node_to_vtx:
                        parent_idx = node_to_vtx[id(node.parent)]
                        link(parent_idx, curr_idx)

        for node in nodes:
            u = node_to_vtx.get(id(node))
            if u is None:
                continue
            for nb, _, kind in node.edges:
                v = node_to_vtx.get(id(nb))
                if v is not None and u != v:
                    link(u, v)

    if seams is not None:
        for (src, dst), qs in seams.items():
            if src == mode:
                for q_seam in qs:
                    q_sub = np.asarray(q_seam, dtype=np.float64)[indices]
                    add_point(q_sub)

    if len(vertices) > 1:
        array = np.stack(vertices)
        k_max = config.inactive_k_max
        for i in range(len(vertices)):

            dists = inactive_edge_lengths(array - array[i], slices)
            near = np.nonzero((dists <= connect_radius) & (dists > 1e-9))[0]
            for j in map(int, near[np.argsort(dists[near])]):
                if len(adjacency[i]) >= k_max:
                    break
                if any(nb == j for nb, _ in adjacency[i]):
                    continue
                if edge_free(array[i], array[j]):
                    link(i, j)

        all_seeds = seeds["entry"] + seeds["task_goal"]
        if all_seeds:
            labels, _ = component_labels(adjacency)
            sizes = np.bincount(np.asarray(labels, dtype=int))
            root = max(all_seeds, key=lambda i: sizes[labels[i]])
            main_label = labels[root]
            for s in all_seeds:
                if labels[s] != main_label:
                    main_pool = [idx for idx in range(len(vertices)) if labels[idx] == main_label]
                    if main_pool:
                        sub_dists = inactive_edge_lengths(array[main_pool] - array[s], slices)
                        order = np.argsort(sub_dists)
                        connected_s = False
                        for cand_pos in order[:min(10, len(order))]:
                            cand_idx = main_pool[cand_pos]
                            if edge_free(array[s], array[cand_idx]):
                                link(s, cand_idx)
                                labels, _ = component_labels(adjacency)
                                main_label = labels[root]
                                connected_s = True
                                break
                        if not connected_s and getattr(config, "inactive_corridor_seeding", True):
                            cand_idx = main_pool[int(order[0])]
                            bridge = _subspace_rrt_connect(
                                array[s], array[cand_idx], free, edge_free,
                                lower_sub, upper_sub, rrt_step, corridor_rng, max_iters=120,
                            )
                            if bridge is not None:
                                bridge = _shortcut_subspace_path(bridge, edge_free, corridor_rng, n_iters=16)
                                _insert_corridor(bridge)
                                array = np.stack(vertices)
                                labels, _ = component_labels(adjacency)
                                main_label = labels[root]

        vertices, adjacency, array = _subdivide_edges(
            vertices, adjacency, array, slices, epoch_step, free, stats=build_stats
        )
    else:
        array = np.stack(vertices) if vertices else np.zeros((0, len(indices)))

    n_sampled = len(vertices)
    kept = reachable_from(adjacency, seeds["entry"]) if seeds["entry"] else list(range(n_sampled))
    remap = {old: new for new, old in enumerate(kept)}
    return InactiveRoadmap(
        mode=mode,
        robots=robots,
        indices=indices,
        vertices=array[kept] if len(kept) > 0 else np.zeros((0, len(indices))),
        adjacency=[[(remap[j], w) for j, w in adjacency[i] if j in remap] for i in kept],
        seeds={k: [remap[i] for i in v if i in remap] for k, v in seeds.items()},
        n_sampled=n_sampled,
        n_stranded_seeds=sum(1 for i in seeds["entry"] + seeds["task_goal"] if i not in remap),
        build_stats=build_stats,
    )

_LEGAL_SUCCESSOR_CACHE: Dict[int, set] = {}

def is_legal_mode_successor(env, parent: Mode, child: Mode) -> bool:
    """True if `child` is a mode the environment allows to follow `parent`"""
    key = id(parent)
    allowed = _LEGAL_SUCCESSOR_CACHE.get(key)
    if allowed is None:
        try:
            allowed = {tuple(ids) for ids in env.get_valid_next_task_combinations(parent)}
        except Exception:
            allowed = set()
        _LEGAL_SUCCESSOR_CACHE[key] = allowed
    if not allowed:
        return True
    return tuple(child.task_ids) in allowed



def add_inactive_vertices(env, graph: InactiveRoadmap, points, config, k_connect: int = 10) -> int:
    """
    Adds collision-free configurations to an existing inactive roadmap and links them into it,
    returning how many were kept
    """
    if graph.n_vertices == 0 or len(graph.indices) == 0:
        return 0

    slices = inactive_robot_slices(env, graph.robots)
    step_radius = inactive_step_radius(config, env)
    free, edge_free = inactive_feasibility(env, graph.mode, graph.robots, graph.indices)
    array = graph.vertices
    adjacency = graph.adjacency
    added = 0
    cap = getattr(graph, "max_vertices", None) or getattr(config, "inactive_max_vertices", None)
    for point in points:
        if cap is not None and len(graph.vertices) >= cap:
            break
        q_sub = np.asarray(point, dtype=np.float64)
        distances = inactive_edge_lengths(array - q_sub, slices)
        if float(distances.min()) < config.inactive_dedup_frac * step_radius or not free(q_sub):
            continue

        i = len(array)
        adjacency.append([])

        near = np.nonzero(distances <= step_radius)[0]
        for j in map(int, near[np.argsort(distances[near])]):
            if len(adjacency[i]) >= k_connect:
                break
            if not edge_free(q_sub, array[j]):
                continue
            diff = array[j] - q_sub
            step = np.asarray([float(np.linalg.norm(diff[s:e])) for s, e in slices])
            adjacency[i].append((j, step))
            adjacency[j].append((i, step))

        if not adjacency[i]:
            adjacency.pop()
            continue
        array = np.vstack([array, q_sub])
        added += 1

    graph.vertices = array
    graph.n_sampled += added
    return added

def add_inactive_entry_bridges(env, graph: InactiveRoadmap, points, config) -> int:
    """Adds exact seam entries and subdivided one-epoch bridges to an inactive roadmap.

    Vectorized distance lookup and tries up to 10 nearest bridge targets (instead of
    silently dropping a seam if the single nearest straight line is blocked).
    """
    if graph.n_vertices == 0 or len(graph.indices) == 0:
        return 0

    slices = inactive_robot_slices(env, graph.robots)
    step = inactive_step_radius(config, env)
    tolerance = max(1e-8, 1e-6 * step)
    free, edge_free = inactive_feasibility(env, graph.mode, graph.robots, graph.indices)
    added = 0
    entry_set = set(graph.seeds.setdefault("entry", []))
    new_verts: List[np.ndarray] = []

    def all_verts_array() -> np.ndarray:
        if not new_verts:
            return graph.vertices
        return np.vstack([graph.vertices, np.asarray(new_verts, dtype=np.float64)])

    def append_vertex(point: np.ndarray) -> int:
        nonlocal added
        idx = len(graph.vertices) + len(new_verts)
        new_verts.append(np.asarray(point, dtype=np.float64))
        graph.adjacency.append([])
        graph.n_sampled += 1
        added += 1
        return idx

    for point in points:
        point = np.asarray(point, dtype=np.float64)
        verts_arr = all_verts_array()
        distances = inactive_edge_lengths(verts_arr - point, slices)
        exact = int(np.argmin(distances)) if len(distances) else -1
        if exact >= 0 and float(distances[exact]) <= tolerance:
            if exact not in entry_set:
                graph.seeds["entry"].append(exact)
                entry_set.add(exact)
            continue
        if not free(point):
            continue

        order = np.argsort(distances)[: min(10, len(distances))]
        bridged = False
        for target in map(int, order):
            target_point = verts_arr[target]
            n_steps = max(1, int(np.ceil(float(distances[target]) / step - 1e-9)))
            chain = [
                point + (target_point - point) * (k / n_steps)
                for k in range(n_steps)
            ]
            if not all(
                free(candidate) and edge_free(chain[k], chain[k + 1])
                for k, candidate in enumerate(chain[:-1])
            ):
                continue
            if not edge_free(chain[-1], target_point):
                continue

            previous = append_vertex(chain[0])
            graph.seeds["entry"].append(previous)
            entry_set.add(previous)
            for candidate in chain[1:]:
                current = append_vertex(candidate)
                diff = candidate - (chain[0] if previous == current - 1 else verts_arr[0])
                # Compute exact diff from stored coordinates
                prev_pt = new_verts[previous - len(graph.vertices)]
                diff = candidate - prev_pt
                weights = np.asarray([float(np.linalg.norm(diff[a:b])) for a, b in slices])
                graph.adjacency[previous].append((current, weights))
                graph.adjacency[current].append((previous, weights))
                previous = current

            prev_pt = new_verts[previous - len(graph.vertices)]
            diff = target_point - prev_pt
            weights = np.asarray([float(np.linalg.norm(diff[a:b])) for a, b in slices])
            graph.adjacency[previous].append((target, weights))
            graph.adjacency[target].append((previous, weights))
            bridged = True
            break

    if new_verts:
        graph.vertices = np.vstack([graph.vertices, np.asarray(new_verts, dtype=np.float64)])
    return added

class ReactiveRoadmap:
    """Multi-modal roadmap representation for the reactive planner"""
    def __init__(self, env: BaseProblem, config: ReactiveRoadmapConfig):
        """Documentation"""
        self.env = env
        self.config = config
        self.planner: Optional[RRTSkills] = None
        self.modes: List[Mode] = []
        self.skill_modes: List[Mode] = []
        self.seams: Dict[Tuple[Mode, Mode], List[np.ndarray]] = {}
        self.inactive_roadmaps: Dict[Mode, InactiveRoadmap] = {}
        self.nature_sets: Dict[str, NatureSet] = {}
        self.joint_nature_sets: Dict[Mode, NatureSet] = {}
        self.build_times: Dict[str, float] = {}
        self.phase_a_times: List[float] = []
        self.phase_a_costs: List[float] = []

    def _inject_seed_path(self, states, attach_parent=None) -> int:
        """Inject a validated multi-modal seed trajectory (e.g. from BiRRTSkills*)
        into self.planner's RRG tree & roadmap, subdividing long non-skill edges for
        rich deterministic connectivity."""
        from .rrt_skills import Node
        from multi_robot_multi_goal_planning.problems.planning_env import State

        if not states or len(states) < 2 or self.planner is None:
            return 0
        planner = self.planner
        env = self.env
        q_tmpl = env.get_start_pos()

        # Map equivalent modes to the canonical Mode instance already in planner.reached_modes
        canon_mode = {m: m for m in planner.reached_modes}

        def get_canon(m: Mode) -> Mode:
            if m in canon_mode:
                return canon_mode[m]
            canon_mode[m] = m
            planner.reached_modes.append(m)
            planner.tree.add_subtree(m)
            return m

        if attach_parent is None:
            parent_node = planner.tree.root
        else:
            parent_node = attach_parent

        added = 0
        for idx_s in range(1, len(states)):
            st = states[idx_s]
            m = get_canon(st.mode)
            prev_m = parent_node.state.mode
            mode_changed = (m != prev_m)
            is_skill_mode = bool(active_skill_tasks(env, m))
            is_skill = bool(getattr(st, "is_skill_waypoint", False))

            if mode_changed:
                q_copy = q_tmpl.from_flat(np.asarray(st.q.state(), dtype=np.float64).copy())
                st_copy = State(
                    q_copy, m, is_skill_waypoint=is_skill,
                    skill_steps=dict(getattr(st, "skill_steps", None) or {}),
                )
                node = Node(st_copy, parent=parent_node)
                node.cost_to_parent = 0.0
                node.cost = parent_node.cost
                parent_node.children.append(node)
                planner.tree.subtrees[m].add_node(node)
                planner._roadmap_add_node(node, m, is_skill=is_skill)
                parent_node = node
                added += 1
                continue

            q0 = np.asarray(parent_node.state.q.state(), dtype=np.float64)
            q1 = np.asarray(st.q.state(), dtype=np.float64)
            dist = float(np.linalg.norm(q1 - q0))
            if dist < 1e-8 and not is_skill:
                continue

            # Subdivide long non-skill segments so deterministic RRG has local waypoints
            n_sub = 1 if (is_skill or is_skill_mode) else max(1, min(8, int(np.ceil(dist / 0.55))))
            for s in range(1, n_sub + 1):
                alpha = s / n_sub
                q_vec = q1 if s == n_sub else (q0 + alpha * (q1 - q0))
                q_cfg = q_tmpl.from_flat(q_vec.copy())
                st_sub = State(
                    q_cfg, m, is_skill_waypoint=is_skill,
                    skill_steps=dict(getattr(st, "skill_steps", None) or {}) if s == n_sub else {},
                )
                node = Node(st_sub, parent=parent_node)
                c_step = float(env.config_cost(parent_node.state.q, q_cfg))
                node.cost_to_parent = c_step
                node.cost = parent_node.cost + c_step
                parent_node.children.append(node)
                planner.tree.subtrees[m].add_node(node)
                planner._roadmap_add_node(node, m, is_skill=is_skill)
                # Mark tree edge as already validated (BiRRTSkills validated every edge!)
                if not is_skill:
                    ek = (id(parent_node), id(node)) if id(parent_node) < id(node) else (id(node), id(parent_node))
                    planner._tree_edges_validated.add(ek)
                    planner._tree_edges_validated_nodes.add(parent_node)
                    planner._tree_edges_validated_nodes.add(node)
                    planner._add_roadmap_edge(parent_node, node, c_step, kind="geometric")
                parent_node = node
                added += 1

        if env.done(parent_node.state.q, parent_node.state.mode):
            if parent_node not in planner.terminal_nodes:
                planner.terminal_nodes.append(parent_node)
            planner._set_solution_node(parent_node)
        return added

    def _seed_phase_a_with_birrt(self, seconds: float) -> int:
        """Fast BiRRTSkills* multi-start seeding of the Phase-A RRG."""
        from .birrt_skills import BiRRTSkills, BiRRTSkillsConfig

        cfg = BiRRTSkillsConfig(
            l1_step_size=3.0,
            inactive_max_vel=self.config.inactive_max_vel,
            init_transition_seeds=6,
            shortcut_iters_initial=80,
            shortcut_iters_round=40,
            boundary_slide_passes=1,
        )
        seeder = BiRRTSkills(self.env, config=cfg)
        n_target = max(1, int(self.config.fast_phase_a_n_seeds))
        seed_budget = min(float(seconds) * 0.65, float(self.config.fast_phase_a_seed_seconds))
        deadline = time.perf_counter() + seed_budget

        n_found = 0
        for attempt in range(n_target * 3):
            if n_found >= n_target or time.perf_counter() >= deadline:
                break
            strat = "lookahead" if attempt % 2 == 0 else "diversify"
            # Seed 0 ALWAYS builds a complete single-skill fallback chain;
            # subsequent seeds enable mid-skill truncation to discover concurrent skills.
            seeder._allow_mid_skill_truncation = (n_found >= 1)
            raw = seeder._solve_one_full_path(deadline=deadline, strategy_bias=strat)
            if raw is None:
                continue
            # Light shortcutting on first 2 seeds to keep deterministic legs clean
            if n_found < 2 and time.perf_counter() < deadline:
                sc = seeder._shortcut_path_fast(raw, max_iters=60, deadline=min(deadline, time.perf_counter() + 0.35))
                raw = sc
            if self._inject_seed_path(raw) > 0:
                n_found += 1
        return n_found

    def _sync_after_injection(self, mdp=None) -> List[Mode]:
        """Synchronize modes, seams, nature sets (including newly added mid-skill entries
        into existing concurrent skill modes), inactive roadmaps, and entry bridges after
        injecting new seed/bridge paths. Returns list of modes whose joint nature set was
        newly built or expanded (so callers can invalidate MDP caches)."""
        self.modes = list(self.planner.reached_modes)
        self.skill_modes = [m for m in self.modes if active_skill_tasks(self.env, m)]
        self._extract_mode_transitions()
        self.dead_end_modes = self._find_dead_end_modes()
        dead_set = set(self.dead_end_modes)
        live_skill = [m for m in self.skill_modes if m not in dead_set] or list(self.skill_modes)

        for mode in live_skill:
            for task in active_skill_tasks(self.env, mode):
                if task.name not in self.nature_sets:
                    self.nature_sets[task.name] = build_nature_set(self.env, task, self.config)

        rebuilt_joint: List[Mode] = []
        for mode in live_skill:
            tasks = self.mode_active_tasks(mode)
            if len(tasks) < 2:
                continue
            entries = self._joint_entry_states(mode, tasks)
            existing = self.joint_nature_sets.get(mode)
            need_build = existing is None
            if existing is not None and existing.index is not None:
                if any(e not in existing.index for e in entries):
                    need_build = True
            if need_build:
                natures = [self.nature_sets[t.name] for t in tasks]
                self.joint_nature_sets[mode] = product_nature_set(
                    natures, [t.name for t in tasks], entries)
                rebuilt_joint.append(mode)
                if mdp is not None and hasattr(mdp, "_mask_cache"):
                    mdp._mask_cache.pop(mode, None)

        fresh = [m for m in live_skill if m not in self.inactive_roadmaps]
        if fresh:
            mode_config = replace(self.config, inactive_n_samples=self.config.inactive_n_samples)
            for mode in fresh:
                tasks = active_skill_tasks(self.env, mode)
                indices = subspace_indices(self.env, inactive_robots(self.env, tasks))
                self.inactive_roadmaps[mode] = build_inactive_roadmap(
                    self.env, mode, tasks,
                    [q[indices] for q in self.get_mode_entry_configs(mode)], mode_config,
                    rrg_subtree=self.planner.tree.subtrees.get(mode),
                    seams=self.seams)
            self._cap_inactive_vertices(fresh)

        for (src, dst), seam_configs in self.seams.items():
            graph = self.inactive_roadmaps.get(dst)
            if graph is None or dst not in self.skill_modes:
                continue
            add_inactive_entry_bridges(
                self.env, graph, [q[graph.indices] for q in seam_configs], self.config
            )
        return rebuilt_joint

    def bridge_missing_branches(
        self,
        mdp,
        deadline: Optional[float] = None,
        max_bridges: int = 24,
        target_modes: Optional[Sequence[Mode]] = None,
    ) -> int:
        """Demand-driven LAO* missing-branch repair: whenever a skill mode has V=inf
        because a stochastic ExitBranch leads to an undiscovered or V=inf successor mode,
        fire a targeted BiRRTSkills* bridge from (q_exit, m_missing) -> terminal and fold
        it into the roadmap."""
        from .birrt_skills import BiRRTSkills, BiRRTSkillsConfig

        if self.planner is None:
            return 0
        now_lim = time.perf_counter() + 4.5
        if deadline is not None:
            now_lim = min(now_lim, time.perf_counter() + max(0.0, deadline - time.time()))
        if time.perf_counter() >= now_lim:
            return 0

        scan_modes = list(target_modes) if target_modes is not None else list(self.skill_modes)

        # Find missing successor modes from live skill modes
        candidates = []  # list of (src_mode, missing_mode, q_exit_full)
        seen_targets = set()
        for mode in scan_modes:
            if mode not in self.inactive_roadmaps:
                continue
            graph = self.inactive_roadmaps[mode]
            tasks = self.mode_active_tasks(mode)
            nature = self.joint_nature_sets.get(mode) or self.nature_sets.get(tasks[0].name)
            if nature is None:
                continue
            active_idx = subspace_indices(self.env, [r for t in tasks for r in t.robots])
            # Pick a representative entry inactive config
            entry_vs = graph.seeds.get("entry", [0])
            v0 = int(entry_vs[0]) if entry_vs else 0
            q_base = np.asarray(self.env.get_start_pos().state(), dtype=np.float64)
            if graph.n_vertices > 0 and len(graph.indices) > 0:
                q_base[graph.indices] = graph.vertices[v0]

            if nature.is_joint and nature.exit_branches:
                for nu, branches in nature.exit_branches.items():
                    for br in branches:
                        nxt = mdp._get_successor_mode_for(mode, br.finished)
                        if nxt is not None and (
                            (nxt in mdp.V_det and np.isfinite(mdp.V_det[nxt]).any())
                            or (nxt in mdp.V_skill and np.isfinite(mdp.V_skill[nxt]).any())
                        ):
                            continue
                        # Construct exact missing successor mode via env.get_next_modes
                        q_exit = q_base.copy()
                        q_exit[active_idx] = br.active_config
                        q_cfg = self.env.get_start_pos().from_flat(q_exit)
                        fin_ids = [self.env.tasks.index(t) for t in tasks if t.name in br.finished]
                        try:
                            nxts = self.env.get_next_modes(q_cfg, mode, completed_task_ids=fin_ids)
                        except Exception:
                            continue
                        for nm in nxts:
                            key = (tuple(mode.task_ids), tuple(nm.task_ids))
                            if key not in seen_targets:
                                seen_targets.add(key)
                                candidates.append((mode, nm, q_exit))

        if not candidates:
            return 0

        seeder = BiRRTSkills(
            self.env,
            config=BiRRTSkillsConfig(
                l1_step_size=3.0,
                inactive_max_vel=self.config.inactive_max_vel,
                init_transition_seeds=5,
            ),
        )
        bridged = 0
        from multi_robot_multi_goal_planning.problems.planning_env import State
        for src_mode, missing_mode, q_exit in candidates[:max_bridges]:
            if time.perf_counter() >= now_lim:
                break
            subtree = self.planner.tree.subtrees.get(src_mode)
            if subtree is None or subtree.size == 0:
                continue
            parent_node = subtree.nodes[0]
            q_cfg = self.env.get_start_pos().from_flat(q_exit)

            # Fast-path: if missing_mode ALREADY exists with finite value in mdp, just add the seam!
            already_solved = (
                (missing_mode in mdp.V_det and np.isfinite(mdp.V_det[missing_mode]).any())
                or (missing_mode in mdp.V_skill and np.isfinite(mdp.V_skill[missing_mode]).any())
            )
            if already_solved and missing_mode in self.planner.tree.subtrees:
                seam_path = [State(q_cfg, src_mode), State(q_cfg, missing_mode)]
                if self._inject_seed_path(seam_path, attach_parent=parent_node) > 0:
                    bridged += 1
                continue

            leg_dl = min(now_lim, time.perf_counter() + 0.5)
            path = seeder._solve_one_full_path(
                deadline=leg_dl, strategy_bias="lookahead",
                start_mode=missing_mode, start_q=q_exit,
            )
            if path is None:
                continue
            seam_path = [State(q_cfg, src_mode)] + path
            if self._inject_seed_path(seam_path, attach_parent=parent_node) > 0:
                bridged += 1

        if bridged > 0:
            self._sync_after_injection(mdp=mdp)
        return bridged

    def expand_early_skill_modes(
        self,
        mdp,
        deadline: Optional[float] = None,
        max_expansions: int = 10,
    ) -> int:
        """Demand-driven LAO* early-mode expansion:
        For every on-policy skill mode where an inactive robot can finish its current
        geometric task before the active skill finishes (triggering either a continuing-skill
        mode or concurrent-skill co-entry), expand the missing early-successor mode via a
        targeted BiRRTSkills* bridge and fold it (plus any sibling concurrent exit branches)
        into the roadmap so Bellman VI no longer has to block the early goal and freeze the
        inactive robot during retries/long branches."""
        from .birrt_skills import BiRRTSkills, BiRRTSkillsConfig
        from multi_robot_multi_goal_planning.problems.planning_env import State

        if self.planner is None:
            return 0
        now_lim = time.perf_counter() + 3.0
        if deadline is not None:
            now_lim = min(now_lim, time.perf_counter() + max(0.0, deadline - time.time()))
        if time.perf_counter() >= now_lim:
            return 0

        if np.isfinite(mdp.get_start_cost_to_go()):
            envelope = set(mdp.policy_reachable_modes())
            scan_modes = [m for m in self.skill_modes if m in envelope and m in self.inactive_roadmaps]
        else:
            scan_modes = [m for m in self.skill_modes if m in self.inactive_roadmaps]

        if not scan_modes:
            return 0

        q_tmpl = np.asarray(self.env.get_start_pos().state(), dtype=np.float64)
        # Collect (priority, src_mode, early_mode, q_early) candidates
        # priority=0 for already-connected unmodelled vertices in graph, priority=1 for sampled task goals
        candidates: List[Tuple[int, Mode, Mode, np.ndarray]] = []
        seen_pairs = set()
        expanded = 0

        def _is_modelled_finite(m_cand: Mode) -> bool:
            if self.env.is_terminal_mode(m_cand):
                return True
            if m_cand in mdp.V_skill and np.isfinite(mdp.V_skill[m_cand]).any():
                return True
            if m_cand in mdp.V_det and np.isfinite(mdp.V_det[m_cand]).any():
                return True
            return False

        for mode in scan_modes:
            graph = self.inactive_roadmaps.get(mode)
            if graph is None or len(graph.indices) == 0:
                continue
            tasks, nature, active_idx = mdp._mode_nature(mode)
            if nature is None:
                continue
            inh = mdp._compute_early_goal_values(mode, graph, nature, active_idx=active_idx)
            unm = mdp._unmodelled_early_goal_vertices(mode, graph, nature, active_idx, inherited=inh)

            # Gather candidate inactive goal configurations: connected unmodelled vertices first,
            # then freshly sampled inactive task goals (covers stranded seeds before corridor repair)
            goal_vecs: List[Tuple[int, np.ndarray]] = []
            for v in unm[:4]:
                goal_vecs.append((0, graph.vertices[int(v)]))
            if not goal_vecs:
                for q_g in sample_inactive_task_goals(self.env, mode, graph.robots, graph.indices)[:3]:
                    goal_vecs.append((1, np.asarray(q_g, dtype=np.float64)))

            # Build candidate active-robot poses (prefer nature.initial so BiRRTSkills rolls out
            # skills cleanly from their nominal start, falling back to earliest collision-free epoch)
            epoch_order = np.argsort(nature.epochs, kind="stable")
            probe_nus = [int(nature.initial)] + [int(x) for x in epoch_order[:6] if int(x) != int(nature.initial)]

            for prio, q_sub in goal_vecs:
                q_early = None
                for nu_p in probe_nus:
                    q_try = q_tmpl.copy()
                    q_try[active_idx] = nature.configs[nu_p]
                    q_try[graph.indices] = q_sub
                    if self.env.is_collision_free_np(q_try, mode):
                        q_early = q_try
                        break
                if q_early is None:
                    continue
                cfg = self.env.get_start_pos().from_flat(q_early)
                try:
                    if not self.env.is_transition(cfg, mode):
                        continue
                    nxts = self.env.get_next_modes(cfg, mode)
                except ValueError:
                    continue
                for nm in nxts:
                    if _is_modelled_finite(nm):
                        # Already modelled with finite V — ensure BOTH the seam (mode, nm)
                        # AND an exact entry vertex in inactive_roadmaps[nm] exist so
                        # _compute_early_goal_values gets an exact max_gap==0 match!
                        other_g = self.inactive_roadmaps.get(nm)
                        if other_g is not None and other_g.n_vertices > 0 and len(other_g.indices) > 0:
                            q_sub_other = q_early[other_g.indices]
                            if float(np.min(np.linalg.norm(other_g.vertices - q_sub_other, axis=1))) > 1e-3:
                                add_inactive_entry_bridges(self.env, other_g, [q_sub_other], self.config)
                                expanded += 1
                        if (mode, nm) not in self.seams:
                            key = (tuple(mode.task_ids), tuple(nm.task_ids))
                            if key not in seen_pairs:
                                seen_pairs.add(key)
                                candidates.append((0, mode, nm, q_early))
                        continue
                    key = (tuple(mode.task_ids), tuple(nm.task_ids))
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        candidates.append((prio, mode, nm, q_early))

        if not candidates:
            return expanded

        candidates.sort(key=lambda item: item[0])
        seeder = BiRRTSkills(
            self.env,
            config=BiRRTSkillsConfig(
                l1_step_size=3.0,
                inactive_max_vel=self.config.inactive_max_vel,
                init_transition_seeds=5,
            ),
        )
        new_concurrent_modes: List[Mode] = []
        for _, src_mode, early_mode, q_early in candidates[:max_expansions]:
            if time.perf_counter() >= now_lim:
                break
            subtree = self.planner.tree.subtrees.get(src_mode)
            if subtree is None or subtree.size == 0:
                continue
            parent_node = subtree.nodes[0]
            q_cfg = self.env.get_start_pos().from_flat(q_early)

            # Verify q_early is collision-free in early_mode too
            if not self.env.is_collision_free_np(q_early, early_mode):
                continue

            if _is_modelled_finite(early_mode) and early_mode in self.planner.tree.subtrees:
                seam_path = [State(q_cfg, src_mode), State(q_cfg, early_mode)]
                if self._inject_seed_path(seam_path, attach_parent=parent_node) > 0:
                    expanded += 1
                    if len(self.mode_active_tasks(early_mode)) >= 2:
                        new_concurrent_modes.append(early_mode)
                continue

            leg_dl = min(now_lim, time.perf_counter() + 0.55)
            path = seeder._solve_one_full_path(
                deadline=leg_dl, strategy_bias="lookahead",
                start_mode=early_mode, start_q=q_early,
            )
            if path is None:
                continue
            # Immediately shortcut the newly discovered early-mode tail so its cost-to-go V
            # is competitive with already-shortcutted main branches (breaks LAO* chicken-and-egg!).
            if time.perf_counter() < now_lim:
                sc_dl = min(now_lim, time.perf_counter() + 0.25)
                try:
                    path = seeder._shortcut_path_fast(path, max_iters=100, deadline=sc_dl)
                except Exception:
                    pass
            seam_path = [State(q_cfg, src_mode)] + path
            if self._inject_seed_path(seam_path, attach_parent=parent_node) > 0:
                expanded += 1
                if len(self.mode_active_tasks(early_mode)) >= 2:
                    new_concurrent_modes.append(early_mode)

        if expanded > 0:
            self._sync_after_injection(mdp=mdp)
            # If any expanded early mode is a concurrent skill mode, immediately bridge any
            # missing sibling exit branches so its joint Bellman VI has finite value!
            if new_concurrent_modes and time.perf_counter() < now_lim:
                rem_dl = time.time() + max(0.0, now_lim - time.perf_counter())
                self.bridge_missing_branches(
                    mdp, deadline=rem_dl, max_bridges=12, target_modes=new_concurrent_modes
                )
        return expanded

    def expand_stalled_dag_modes(
        self,
        mdp,
        deadline: Optional[float] = None,
        min_stall_modes: int = 3,
        max_expansions: int = 4,
    ) -> int:
        """DAG schedule parallelism repair: if an on-policy mode sequence leaves some robot `r`
        holding the same ready non-skill, non-terminal task across `>= min_stall_modes`
        consecutive modes, try expanding a parallel branch where `r` completes its ready task
        immediately, shortcut it, and fold it into the roadmap so Bellman VI can pick truly
        parallel multi-robot DAG schedules."""
        from .birrt_skills import BiRRTSkills, BiRRTSkillsConfig
        from multi_robot_multi_goal_planning.problems.planning_env import State

        if self.planner is None or not np.isfinite(mdp.get_start_cost_to_go()):
            return 0
        now_lim = time.perf_counter() + 2.0
        if deadline is not None:
            now_lim = min(now_lim, time.perf_counter() + max(0.0, deadline - time.time()))
        if time.perf_counter() >= now_lim:
            return 0

        envelope = mdp.policy_reachable_modes()
        if len(envelope) < min_stall_modes:
            return 0

        # Track consecutive mode runs where robot r stays on the same non-skill, non-terminal task
        n_r = len(self.env.robots)
        stalled_cands: List[Tuple[Mode, int]] = []  # (mode_where_stall_starts, robot_idx)
        seen_keys = set()
        for r_i in range(n_r):
            run_tid = -1
            run_start_m = None
            run_len = 0
            for m in envelope:
                if self.env.is_terminal_mode(m):
                    run_len = 0
                    continue
                tid = int(m.task_ids[r_i])
                task = self.env.tasks[tid]
                is_sk = getattr(task, "skill", None) is not None
                is_term_t = task.name in ("terminal", "home") or tid == self.env.terminal_task_ids[r_i] if hasattr(self.env, "terminal_task_ids") else False
                if is_sk or is_term_t or task.goal is None:
                    run_len = 0
                    continue
                if tid == run_tid:
                    run_len += 1
                else:
                    run_tid = tid
                    run_start_m = m
                    run_len = 1
                if run_len == min_stall_modes and run_start_m is not None:
                    if run_start_m in mdp.V_det and run_start_m in self.planner.tree.subtrees:
                        key = (tuple(run_start_m.task_ids), r_i)
                        if key not in seen_keys:
                            seen_keys.add(key)
                            stalled_cands.append((run_start_m, r_i))

        if not stalled_cands:
            return 0

        seeder = BiRRTSkills(
            self.env,
            config=BiRRTSkillsConfig(
                l1_step_size=3.0,
                inactive_max_vel=self.config.inactive_max_vel,
                init_transition_seeds=5,
            ),
        )
        expanded = 0
        for m_det, r_i in stalled_cands[:max_expansions]:
            if time.perf_counter() >= now_lim:
                break
            subtree = self.planner.tree.subtrees.get(m_det)
            if subtree is None or subtree.size == 0:
                continue
            r_name = self.env.robots[r_i]
            tid = int(m_det.task_ids[r_i])
            task = self.env.tasks[tid]
            try:
                g_pt = np.asarray(task.goal.sample(m_det), dtype=np.float64)
            except Exception:
                continue
            r_sl = subspace_indices(self.env, [r_name])
            if len(g_pt) != len(r_sl):
                continue
            parent_node = subtree.nodes[0]
            q_try = np.asarray(parent_node.state.q.state(), dtype=np.float64).copy()
            q_try[r_sl] = g_pt
            if not self.env.is_collision_free_np(q_try, m_det):
                continue
            q_cfg = self.env.get_start_pos().from_flat(q_try)
            try:
                if not self.env.is_transition(q_cfg, m_det):
                    continue
                nxts = self.env.get_next_modes(q_cfg, m_det)
            except Exception:
                continue
            for nm in nxts:
                if nm in mdp.V_det or nm in mdp.V_skill:
                    continue
                if not self.env.is_collision_free_np(q_try, nm):
                    continue
                # Bridge inside m_det from parent_node -> q_try, then solve nm -> terminal
                q_p = np.asarray(parent_node.state.q.state(), dtype=np.float64)
                if not self.env.is_edge_collision_free(parent_node.state.q, q_cfg, m_det):
                    continue
                leg_dl = min(now_lim, time.perf_counter() + 0.5)
                path = seeder._solve_one_full_path(
                    deadline=leg_dl, strategy_bias="lookahead",
                    start_mode=nm, start_q=q_try,
                )
                if path is None:
                    continue
                if time.perf_counter() < now_lim:
                    try:
                        path = seeder._shortcut_path_fast(
                            path, max_iters=80, deadline=min(now_lim, time.perf_counter() + 0.25)
                        )
                    except Exception:
                        pass
                full_seed = [State(q_cfg, m_det)] + path
                if self._inject_seed_path(full_seed, attach_parent=parent_node) > 0:
                    expanded += 1
                    break

        if expanded > 0:
            self._sync_after_injection(mdp=mdp)
        return expanded

    def _build_composite_rrg(self, stop_at_first_solution: bool = False):
        """Runs composite RRG (optionally warm-started with fast BiRRTSkills* seed paths)
        to discover reachable modes and deterministic roadmaps"""
        rrt_config = RRTSkillsConfig()
        rrt_config.build_mode = "rrg"
        rrt_config.try_shortcutting = self.config.build_shortcut
        rrt_config.inactive_max_vel = self.config.inactive_max_vel
        rrt_config.kinodynamic_steps = self.config.rrg_kinodynamic_steps
        rrt_config.skill_duration_model = "sampled_per_branch"
        rrt_config.inactive_transition_source = self.config.rrg_inactive_transition_source
        self.planner = RRTSkills(self.env, rrt_config)

        t_start = time.time()
        seeded = 0
        if self.config.fast_phase_a_seed:
            self.planner._initialize_planner()
            seeded = self._seed_phase_a_with_birrt(self.config.rrg_runtime)

        if seeded > 0:
            # Short RRG widening burst so deterministic roadmaps have good connectivity
            rem = max(0.2, float(self.config.rrg_runtime) - (time.time() - t_start))
            burst = min(rem, float(self.config.fast_phase_a_rrg_burst))
            if burst > 0.15:
                _, phase_a_info = self.planner.plan(
                    RuntimeTerminationCondition(burst), optimize=True
                )
            else:
                phase_a_info = {"times": [], "costs": []}
        else:
            if self.config.rrg_iters is not None:
                termination = IterationTerminationCondition(self.config.rrg_iters)
            else:
                termination = RuntimeTerminationCondition(self.config.rrg_runtime)
            _, phase_a_info = self.planner.plan(termination, optimize=not stop_at_first_solution)

        self.phase_a_times = [float(t) for t in phase_a_info.get("times", [])]
        self.phase_a_costs = [float(c) for c in phase_a_info.get("costs", [])]
        self.modes = list(self.planner.reached_modes)
        self.skill_modes = [m for m in self.modes if active_skill_tasks(self.env, m)]

    def _extract_mode_transitions(self):
        """Extracts directed mode-transition boundary configurations from the RRG"""
        self.seams = {}
        _LEGAL_SUCCESSOR_CACHE.clear()
        for mode in self.modes:
            subtree = self.planner.tree.subtrees[mode]
            for node in subtree.nodes[: subtree.size]:
                for child in node.children:
                    if child.state.mode != node.state.mode:

                        if not is_legal_mode_successor(
                            self.env, node.state.mode, child.state.mode
                        ):
                            continue
                        key = (node.state.mode, child.state.mode)
                        q = np.asarray(child.state.q.state(), dtype=np.float64)
                        self.seams.setdefault(key, []).append(q)
    def get_mode_entry_configs(self, mode: Mode) -> List[np.ndarray]:
        """Retrieves composite configurations at which a given mode was entered"""
        entries = [q for (_, dst), qs in self.seams.items() if dst == mode for q in qs]
        if not entries and mode == self.env.get_start_mode():
            entries = [np.asarray(self.env.get_start_pos().state(), dtype=np.float64)]
        return entries

    def mode_active_tasks(self, mode: Mode) -> List[Task]:
        """The mode's active skill tasks, ordered by their robots' position in env.robots"""
        order = {r: i for i, r in enumerate(self.env.robots)}
        return sorted(active_skill_tasks(self.env, mode),
                      key=lambda t: min(order[r] for r in t.robots))

    def _joint_entry_states(self, mode: Mode, tasks: Sequence[Task]) -> List[Tuple[int, ...]]:
        """The joint nature states this mode can be ENTERED at"""
        predecessors = [src for (src, dst) in self.seams if dst == mode]
        fresh_only = [(tuple(self.nature_sets[t.name].initial for t in tasks))]
        if not predecessors:
            return fresh_only

        cap = max(1, int(self.config.joint_entry_states_per_component))
        entries: List[Tuple[int, ...]] = []
        for src in predecessors:
            running = {t.name for t in active_skill_tasks(self.env, src)}
            choices = []
            for task in tasks:
                nature = self.nature_sets[task.name]
                if task.name not in running:
                    choices.append([nature.initial])
                    continue
                free = np.argsort(nature.epochs, kind="stable")
                if len(free) > cap:
                    free = free[np.linspace(0, len(free) - 1, cap).round().astype(int)]
                choices.append([int(x) for x in free])
            combos: List[Tuple[int, ...]] = [()]
            for choice in choices:
                combos = [c + (x,) for c in combos for x in choice]
            entries.extend(combos)

        entries.extend(e for e in fresh_only if e not in entries)
        return list(dict.fromkeys(entries)) or fresh_only

    def _build_joint_nature_sets(self) -> None:
        """One product NatureSet per mode that runs more than one skill at once"""
        for mode in self.skill_modes:
            tasks = self.mode_active_tasks(mode)
            if len(tasks) < 2:
                continue
            natures = [self.nature_sets[t.name] for t in tasks]
            entries = self._joint_entry_states(mode, tasks)
            joint = product_nature_set(natures, [t.name for t in tasks], entries)
            self.joint_nature_sets[mode] = joint
    def _find_dead_end_modes(self) -> List[Mode]:
        """
        Reached modes from which the mode graph has NO route to a terminal mode. This is the single
        cause of V(start) = inf found so far, and it is a phase-A SAMPLING accident, not a modelling
        error
        """
        terminal = [m for m in self.modes if self.env.is_terminal_mode(m)]
        if not terminal:
            return []
        incoming: Dict[Mode, List[Mode]] = {}
        for a, b in self.seams:
            incoming.setdefault(b, []).append(a)
        alive, frontier = set(terminal), list(terminal)
        while frontier:
            for predecessor in incoming.get(frontier.pop(), []):
                if predecessor not in alive:
                    alive.add(predecessor)
                    frontier.append(predecessor)
        dead = [m for m in self.modes if m not in alive]
        return dead

    def build(self) -> "ReactiveRoadmap":
        """Executes the full 3-phase roadmap construction pipeline"""
        t0 = time.time()
        self._build_composite_rrg()
        self._extract_mode_transitions()
        self.dead_end_modes = self._find_dead_end_modes()
        self.build_times["phase_a"] = time.time() - t0
        t0 = time.time()
        for mode in self.skill_modes:
            for task in active_skill_tasks(self.env, mode):
                if task.name not in self.nature_sets:
                    self.nature_sets[task.name] = build_nature_set(self.env, task, self.config)
        self._build_joint_nature_sets()
        self.build_times["nature"] = time.time() - t0
        t0 = time.time()
        build_modes = list(self.skill_modes)
        n_samples = self.config.inactive_n_samples
        if self.config.inactive_sample_budget and build_modes:
            n_samples = int(np.clip(self.config.inactive_sample_budget // len(build_modes),
                                    self.config.inactive_n_samples_min,
                                    self.config.inactive_n_samples))
        mode_config = replace(self.config, inactive_n_samples=n_samples)
        for mode in build_modes:
            tasks = active_skill_tasks(self.env, mode)
            indices = subspace_indices(self.env, inactive_robots(self.env, tasks))
            self.inactive_roadmaps[mode] = build_inactive_roadmap(
                self.env, mode, tasks, [q[indices] for q in self.get_mode_entry_configs(mode)], mode_config,
                rrg_subtree=self.planner.tree.subtrees.get(mode),
                seams=self.seams
            )

        available = _available_memory_bytes()
        for mode, graph in self.inactive_roadmaps.items():
            explicit = self.config.inactive_max_vertices
            if explicit:
                graph.max_vertices = int(explicit)
                continue
            nature = self._mode_nature_set(mode)
            if nature is None or available is None:
                continue
            per_vertex = max(1, nature.n_states * 24)
            graph.max_vertices = max(
                graph.n_vertices,
                int(self.config.inactive_memory_fraction * available / per_vertex))
        self.build_times["inactive"] = time.time() - t0
        return self

    def mode_coverage_complete(self) -> bool:
        """Reports whether the roadmap has an initialized composite planner"""
        return self.planner is not None

    def grow(self, seconds: float,
             stop_at_first_solution: bool = False,
             inactive_fraction: float = 0.25) -> Dict[str, int]:
        """Extend the roadmap by ONE sampling batch, then fold whatever appeared into the model"""
        first = self.planner is None
        before_modes = 0 if first else len(self.modes)
        before_seams = sum(len(v) for v in self.seams.values())
        before_skill = 0 if first else len(self.skill_modes)
        existing_skill = set(self.inactive_roadmaps)
        inactive_fraction = float(np.clip(inactive_fraction, 0.0, 0.8))
        densifiable = bool(existing_skill) and any(
            not _lattice_is_affordable(
                self.env, self.inactive_roadmaps[mode].indices,
                self.config, self.inactive_roadmaps[mode].robots)
            for mode in existing_skill
        )
        effective_inactive_fraction = inactive_fraction if densifiable else 0.0

        if first:

            original = self.config
            self.config = replace(original, rrg_runtime=seconds)
            try:
                self._build_composite_rrg(stop_at_first_solution=stop_at_first_solution)
            finally:
                self.config = original
        else:
            planning_seconds = seconds * (1.0 - effective_inactive_fraction)
            self.planner.plan(RuntimeTerminationCondition(planning_seconds), optimize=True)
            self.modes = list(self.planner.reached_modes)
            self.skill_modes = [m for m in self.modes if active_skill_tasks(self.env, m)]

        self._extract_mode_transitions()
        self.dead_end_modes = self._find_dead_end_modes()
        dead_set = set(self.dead_end_modes)
        # Skip building nature sets & inactive roadmaps for dead-end modes that cannot reach
        # any terminal mode (saves huge Phase B/C time on high-branching Dependency envs).
        # If a future batch connects a dead-end mode to a terminal, it will be built then.
        live_skill_modes = (
            [m for m in self.skill_modes if m not in dead_set]
            if len(dead_set) < len(self.modes)
            else list(self.skill_modes)
        )

        for mode in live_skill_modes:
            for task in active_skill_tasks(self.env, mode):
                if task.name not in self.nature_sets:
                    self.nature_sets[task.name] = build_nature_set(self.env, task, self.config)

        for mode in live_skill_modes:
            tasks = self.mode_active_tasks(mode)
            if len(tasks) < 2:
                continue
            entries = self._joint_entry_states(mode, tasks)
            existing = self.joint_nature_sets.get(mode)
            need_build = existing is None
            if existing is not None and existing.index is not None:
                if any(e not in existing.index for e in entries):
                    need_build = True
            if need_build:
                natures = [self.nature_sets[t.name] for t in tasks]
                self.joint_nature_sets[mode] = product_nature_set(
                    natures, [t.name for t in tasks], entries)

        fresh = [m for m in live_skill_modes if m not in self.inactive_roadmaps]
        if fresh:
            mode_config = replace(self.config,
                                  inactive_n_samples=self.config.inactive_n_samples)
            for mode in fresh:
                tasks = active_skill_tasks(self.env, mode)
                indices = subspace_indices(self.env, inactive_robots(self.env, tasks))
                self.inactive_roadmaps[mode] = build_inactive_roadmap(
                    self.env, mode, tasks,
                    [q[indices] for q in self.get_mode_entry_configs(mode)], mode_config,
                    rrg_subtree=self.planner.tree.subtrees.get(mode),
                    seams=self.seams)
            self._cap_inactive_vertices(fresh)

        added_inactive = 0
        if not first and effective_inactive_fraction > 0.0:
            added_inactive = self.densify_inactive_roadmaps(
                seconds * effective_inactive_fraction,
                modes=[m for m in live_skill_modes if m in existing_skill],
            )

        for (src, dst), seam_configs in self.seams.items():
            graph = self.inactive_roadmaps.get(dst)
            if graph is None or dst not in self.skill_modes:
                continue
            graph_indices = graph.indices
            add_inactive_entry_bridges(
                self.env, graph,
                [q[graph_indices] for q in seam_configs],
                self.config,
            )

        return {"modes": len(self.modes) - before_modes,
                "seams": sum(len(v) for v in self.seams.values()) - before_seams,
                "skill_modes": len(self.skill_modes) - before_skill,
                "inactive": added_inactive}

    def densify_inactive_roadmaps(self, seconds: float,
                                  modes: Optional[Sequence[Mode]] = None) -> int:
        """Add collision-free one-epoch vertices to existing inactive roadmaps"""
        requested = self.skill_modes if modes is None else modes
        candidates = [m for m in requested if m in self.inactive_roadmaps]
        if not candidates or seconds <= 0.0:
            return 0

        rng = getattr(self, "_inactive_growth_rng", None)
        if rng is None:
            rng = np.random.default_rng(self.config.seed + 104729)
            self._inactive_growth_rng = rng

        deadline = time.time() + float(seconds)
        added = 0
        cursor = int(getattr(self, "_inactive_growth_cursor", 0))
        densify_cap = int(getattr(self.config, "inactive_densify_cap", 0) or 0)
        while time.time() < deadline:
            eligible = [m for m in candidates
                        if not _lattice_is_affordable(
                            self.env, self.inactive_roadmaps[m].indices,
                            self.config, self.inactive_roadmaps[m].robots)
                        and (self.inactive_roadmaps[m].n_vertices
                             < min(
                                 self.inactive_roadmaps[m].max_vertices
                                 or self.config.inactive_max_vertices
                                 or float("inf"),
                                 densify_cap if densify_cap > 0 else float("inf"),
                             ))]
            if not eligible:
                break
            mode = eligible[cursor % len(eligible)]
            cursor += 1
            graph = self.inactive_roadmaps[mode]
            if graph.n_vertices == 0 or len(graph.indices) == 0:
                continue

            points = self._sample_inactive_growth_points(graph, rng, 64)
            added += add_inactive_vertices(
                self.env, graph, points, self.config,
                k_connect=self.config.inactive_k_max,
            )
        self._inactive_growth_cursor = cursor % len(candidates)
        return added

    def _sample_inactive_growth_points(self, graph: InactiveRoadmap, rng,
                                       n_points: int) -> np.ndarray:
        """Sample local and global candidates around an existing inactive roadmap"""
        slices = inactive_robot_slices(self.env, graph.robots)
        step = inactive_step_radius(self.config, self.env)
        lower = self.env.limits[0, graph.indices]
        upper = self.env.limits[1, graph.indices]
        points = []
        for _ in range(n_points):
            if rng.random() < 0.1:
                q_sub = rng.uniform(lower, upper)
            else:
                base = graph.vertices[int(rng.integers(graph.n_vertices))]
                q_sub = np.array(base, dtype=np.float64, copy=True)
                for start, end in slices:
                    direction = rng.normal(size=end - start)
                    norm = float(np.linalg.norm(direction))
                    if norm <= 1e-12:
                        continue
                    q_sub[start:end] += direction / norm * step * np.sqrt(rng.random())
                q_sub = np.clip(q_sub, lower, upper)
            points.append(q_sub)
        return np.asarray(points, dtype=np.float64)

    def _mode_nature_set(self, mode: Mode) -> Optional["NatureSet"]:
        """
        The nature set whose size a mode's MDP tables scale with: joint if concurrent, else the single
        active skill's
        """
        joint = self.joint_nature_sets.get(mode)
        if joint is not None:
            return joint
        tasks = active_skill_tasks(self.env, mode)
        return self.nature_sets.get(tasks[0].name) if tasks else None

    def _cap_inactive_vertices(self, modes: Sequence[Mode]) -> None:
        """Per-mode ceiling on anything the shortcut loop injects later, for the given modes"""
        available = _available_memory_bytes()
        for mode in modes:
            graph = self.inactive_roadmaps.get(mode)
            if graph is None:
                continue
            explicit = self.config.inactive_max_vertices
            if explicit:
                graph.max_vertices = int(explicit)
                continue
            nature = self._mode_nature_set(mode)
            if nature is None or available is None:
                continue
            per_vertex = max(1, nature.n_states * 24)
            graph.max_vertices = max(
                graph.n_vertices,
                int(self.config.inactive_memory_fraction * available / per_vertex))
