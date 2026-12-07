import numpy as np
import time as time
import math as math
import random
from multi_robot_multi_goal_planning.problems.util import interpolate_path
from multi_robot_multi_goal_planning.planners.shortcutting import robot_mode_shortcut, remove_interpolated_nodes
from multi_robot_multi_goal_planning.planners.shortcut_allocation import ShortcutAllocator
import os
import pickle
from abc import ABC, abstractmethod
from typing import Tuple, Optional, Union, List, Dict, Callable, ClassVar
from numpy.typing import NDArray
from numba import njit
from dataclasses import dataclass, field
from collections import OrderedDict

from scipy.stats.qmc import Halton

from multi_robot_multi_goal_planning.problems.planning_env import (
    State,
    BaseProblem,
    Mode,
)
from multi_robot_multi_goal_planning.problems.core.configuration import (
    Configuration,
    batch_config_dist,
)
from multi_robot_multi_goal_planning.problems.core.goals import (
    ConditionalGoal,
    GoalSet,
    SingleGoal,
)
from .goal_set_bounds import GoalSetBounds
from .goal_set_focus import GoalSetFocusController
from .sampling_informed import InformedSampling
from .mode_validation import ModeValidation
from .baseplanner import BasePlanner
from .collision_free_sampler import make_collision_free_sampler, ConstraintSampler


@njit(cache=True)
def max_robot_l1_displacement(direction, slices):
    """Largest per-robot sum of absolute coordinate displacements."""
    maximum = 0.0
    for start, end in slices:
        total = 0.0
        for j in range(start, end):
            total += abs(direction[j])
        maximum = max(maximum, total)
    return maximum


@njit(cache=True)
def max_robot_rms_displacement(direction, slices):
    """Largest per-robot root-mean-square coordinate displacement."""
    maximum_squared = 0.0
    for start, end in slices:
        if end <= start:
            continue
        squared = 0.0
        for j in range(start, end):
            squared += direction[j] * direction[j]
        maximum_squared = max(maximum_squared, squared / (end - start))
    return np.sqrt(maximum_squared)


class Operation:
    """Represents an operation instance responsible for managing variables related to path planning and cost optimization."""

    def __init__(self):
        self.path = []
        self.path_modes = []
        self.path_nodes = None
        self.cost = np.inf
        self.cost_change = np.inf
        self.init_sol = False
        self.costs = np.empty(10000000, dtype=np.float64)
        self.paths_inter = []
        self.path_shortcutting = []
        self.path_shortcutting_interpolated = []

    def get_cost(self, idx: int) -> float:
        """
        Returns cost of node with the specified index.

        Args:
            idx (int): Index of node whose cost is to be retrieved.

        Returns:
            float: Cost associated with the specified node."""
        return self.costs[idx]


class Node:
    """Represents a node in the planning structure"""

    id_counter = 0

    def __init__(self, state: State, operation: Operation):
        self.state = state
        self.parent = None
        self.children = []
        self.transition = False
        self.cost_to_parent = None
        self.operation = operation
        self.id = Node.id_counter
        Node.id_counter += 1
        self.neighbors = {}
        self.hash = None

    @property
    def cost(self):
        return self.operation.get_cost(self.id)

    @cost.setter
    def cost(self, value) -> None:
        """Set the cost in the shared operation costs array.

        Args:
            value (float): Cost value to assign to the current node.

        Returns:
            None: This method does not return any value."""
        if isinstance(value, np.ndarray):
            value = value.item() if value.size == 1 else value
        self.operation.costs[self.id] = value

    def __repr__(self):
        return f"<N- {self.state.q.state()}, c: {self.cost}>"

    def __eq__(self, other):
        return hash(self) == hash(other)

    def __hash__(self):
        if self.hash is None:
            self.hash = hash(
                (self.state.q.state().data.tobytes(), tuple(self.state.mode.task_ids))
            )
        return self.hash


class BaseTree(ABC):
    """
    Represents base structure for different tree implementations.
    """

    def __init__(self):
        pass

    def find_node(self, state: State) -> Optional[Node]:
        """Return the cheapest exact match in the same mode, if present."""
        indices = np.flatnonzero(np.all(
            self.get_batch_subtree() == state.q.state(), axis=1
        ))
        node_ids = self.get_node_ids_subtree()
        nodes = (self.get_node(node_ids[index]) for index in indices)
        return min(
            (node for node in nodes if node.state.mode == state.mode),
            key=lambda node: node.cost,
            default=None,
        )

    def _resize_array(
        self, array: NDArray, current_capacity: int, new_capacity: int
    ) -> NDArray:
        """
        Dynamically resizes a NumPy array to a new capacity.

        Args:
            array (NDArray): Array to be resized.
            current_capacity (int): Current capacity of array.
            new_capacity (int):Target capacity for the array.

        Returns:
            NDArray: The resized array.
        """
        new_array = np.empty((new_capacity, *array.shape[1:]), dtype=array.dtype)
        new_array[:current_capacity] = array  # Copy existing data
        del array  # Free old array (Python garbage collector will handle memory)
        return new_array

    def ensure_capacity(self, array: NDArray, required_capacity: int) -> NDArray:
        """
        Ensures that a NumPy array has sufficient capacity to accommodate new elements and resizes it if necessary.

        Args:
            array (NDArray): The array to be checked and potentially resized.
            required_capacity (int): The minimum required capacity for the array.

        Returns:
            NDArray: The array with ensured capacity."""
        current_size = array.shape[0]

        if required_capacity == current_size:
            return self._resize_array(
                array, current_size, required_capacity * 2
            )  # Double the size

        return array

    @abstractmethod
    def add_node(self, n: Node, tree: str = "") -> None:
        """
        Adds a node to the specified subtree.

        Args:
            n (Node): Node to be added.
            tree (str, optional): Identifier of subtree where the node will be added.

        Returns:
            None: This method does not return any value.
        """

        pass

    @abstractmethod
    def remove_node(self, n: Node, tree: str = "") -> None:
        """
        Removes a node from the specified subtree.

        Args:
            n (Node): The node to be removed.
            tree (str, optional): Identifier of subtree from which the node will be removed.

        Returns:
            None: This method does not return any value.
        """

        pass

    @abstractmethod
    def get_batch_subtree(self, tree: str = "") -> NDArray:
        """
        Retrieves batch representation of specified subtree.

        Args:
            tree (str, optional): Identifier of subtree to be retrieved.

        Returns:
            NDArray: A NumPy array representing the batch data of the subtree.
        """

        pass

    @abstractmethod
    def get_node_ids_subtree(self, tree: str = "") -> NDArray:
        """
        Retrieves node IDs of specified subtree.

        Args:
            tree (str, optional): Identifier of subtree.

        Returns:
            NDArray: A NumPy array containing node IDs of the subtree.
        """

        pass

    @abstractmethod
    def add_transition_node_as_start_node(self, n: Node, tree: str = "") -> None:
        """
        Adds transition node as a start node in the specified subtree.

        Args:
            n (Node): The transition node to be added as the start node.
            tree (str, optional):  Identifier of subtree.

        Returns:
            None: This method does not return any value.
        """

        pass

    @abstractmethod
    def get_node(self, id: int, tree: str = "") -> Node:
        """
        Retrieves node from the specified subtree by its id.

        Args:
            id (int): The unique ID of the node to be retrieved.
            tree (str, optional):  Identifier of subtree.

        Returns:
            Node: The node with the desired id.
        """

        pass

    @abstractmethod
    def get_number_of_nodes_in_tree(self) -> int:
        """
        Returns total number of nodes in the tree.

        Args:
            None

        Returns:
            int: Number of nodes present in the tree.
        """

        pass


class SingleTree(BaseTree):
    """
    Represents single tree structure.
    """

    def __init__(self, env: BaseProblem):
        self.order = 1
        # self.informed = Informed()
        robot_dims = sum(env.robot_dims.values())
        self.subtree = {}
        self.initial_capacity = 100000
        self.batch_subtree = np.empty(
            (self.initial_capacity, robot_dims), dtype=np.float64
        )
        self.node_ids_subtree = np.empty(self.initial_capacity, dtype=np.int64)

    def add_node(self, n: Node, tree: str = "") -> None:
        self.subtree[n.id] = n
        position = len(self.subtree) - 1
        self.batch_subtree = self.ensure_capacity(self.batch_subtree, position)
        self.batch_subtree[position, :] = n.state.q.state()
        self.node_ids_subtree = self.ensure_capacity(self.node_ids_subtree, position)
        self.node_ids_subtree[position] = n.id

    def remove_node(self, n: Node, tree: str = "") -> None:
        # old: mask = self.node_ids_subtree != n.id
        # old: self.node_ids_subtree = self.node_ids_subtree[mask]
        # old: self.batch_subtree = self.batch_subtree[mask]
        # old: del self.subtree[n.id]

        size = len(self.subtree)
        idx = int(np.where(self.node_ids_subtree[:size] == n.id)[0][0])
        last = size - 1
        if idx != last:
            self.node_ids_subtree[idx] = self.node_ids_subtree[last]
            self.batch_subtree[idx] = self.batch_subtree[last]
        del self.subtree[n.id]

    def get_batch_subtree(self, tree: str = "") -> NDArray:
        return self.batch_subtree[: len(self.subtree)]

    def get_node_ids_subtree(self, tree: str = "") -> NDArray:
        return self.node_ids_subtree[: len(self.subtree)]

    def add_transition_node_as_start_node(self, n: Node, tree: str = "") -> None:
        if n.id not in self.subtree:
            self.add_node(n)

    def get_node(self, id: int, tree: str = "") -> Node:
        return self.subtree.get(id)

    def get_number_of_nodes_in_tree(self) -> int:
        return len(self.subtree)


class BidirectionalTree(BaseTree):
    """
    Represents bidirectional tree structure.
    """

    def __init__(self, env: BaseProblem):
        self.order = 1
        # self.informed = Informed()
        robot_dims = sum(env.robot_dims.values())
        self.subtree = {}
        self.initial_capacity = 100000
        self.batch_subtree = np.empty(
            (self.initial_capacity, robot_dims), dtype=np.float64
        )
        self.node_ids_subtree = np.empty(self.initial_capacity, dtype=np.int64)
        self.subtree_b = {}
        self.batch_subtree_b = np.empty(
            (self.initial_capacity, robot_dims), dtype=np.float64
        )
        self.node_ids_subtree_b = np.empty(self.initial_capacity, dtype=np.int64)
        self.connected = False

    def add_node(self, n: Node, tree: str = "") -> None:
        if tree == "A" or tree == "":
            self.subtree[n.id] = n
            position = len(self.subtree) - 1
            self.batch_subtree = self.ensure_capacity(self.batch_subtree, position)
            self.batch_subtree[position, :] = n.state.q.state()
            self.node_ids_subtree = self.ensure_capacity(
                self.node_ids_subtree, position
            )
            self.node_ids_subtree[position] = n.id
        if tree == "B":
            self.subtree_b[n.id] = n
            position = len(self.subtree_b) - 1
            self.batch_subtree_b = self.ensure_capacity(self.batch_subtree_b, position)
            self.batch_subtree_b[position, :] = n.state.q.state()
            self.node_ids_subtree_b = self.ensure_capacity(
                self.node_ids_subtree_b, position
            )
            self.node_ids_subtree_b[position] = n.id

    def remove_node(self, n: Node, tree: str = "") -> None:
        if tree == "A" or tree == "":
            # old: mask = self.node_ids_subtree != n.id
            # old: self.node_ids_subtree = self.node_ids_subtree[mask]
            # old: self.batch_subtree = self.batch_subtree[mask]
            # old: del self.subtree[n.id]

            size = len(self.subtree)
            idx = int(np.where(self.node_ids_subtree[:size] == n.id)[0][0])
            last = size - 1
            if idx != last:
                self.node_ids_subtree[idx] = self.node_ids_subtree[last]
                self.batch_subtree[idx] = self.batch_subtree[last]
            del self.subtree[n.id]

        if tree == "B":
            # old: mask = self.node_ids_subtree_b != n.id
            # old: self.node_ids_subtree_b = self.node_ids_subtree_b[mask]
            # old: self.batch_subtree_b = self.batch_subtree_b[mask]
            # old: del self.subtree_b[n.id]

            size = len(self.subtree_b)
            idx = int(np.where(self.node_ids_subtree_b[:size] == n.id)[0][0])
            last = size - 1
            if idx != last:
                self.node_ids_subtree_b[idx] = self.node_ids_subtree_b[last]
                self.batch_subtree_b[idx] = self.batch_subtree_b[last]
            del self.subtree_b[n.id]

    def get_batch_subtree(self, tree: str = "") -> NDArray:
        if tree == "A" or tree == "":
            return self.batch_subtree[: len(self.subtree)]
        if tree == "B":
            return self.batch_subtree_b[: len(self.subtree_b)]

    def get_node_ids_subtree(self, tree: str = "") -> NDArray:
        if tree == "A" or tree == "":
            return self.node_ids_subtree[: len(self.subtree)]
        if tree == "B":
            return self.node_ids_subtree_b[: len(self.subtree_b)]

    def add_transition_node_as_start_node(self, n: Node, tree: str = "") -> None:
        if self.order == 1:
            if n.id not in self.subtree:
                self.add_node(n)
        else:
            if n.id not in self.subtree_b:
                self.add_node(n, "B")

    def get_node(self, id: int, tree: str = "") -> Node:
        if tree == "A" or tree == "":
            return self.subtree.get(id)
        if tree == "B":
            return self.subtree_b.get(id)

    def swap(self, balanced=False) -> None:
        """
        Swaps the forward (primary) and reversed growing subtree representations if not already connected.

        Args:
        None

        Returns:
        None: This method does not return any value.
        """
        # if we want a balanced bidirectional tree, we do not swap s long as the
        # primary tree is smaller
        if balanced and len(self.subtree) < len(self.subtree_b):
            return

        if self.connected:
            return 
            
        self.subtree, self.subtree_b = self.subtree_b, self.subtree
        self.batch_subtree, self.batch_subtree_b = (
            self.batch_subtree_b,
            self.batch_subtree,
        )
        self.node_ids_subtree, self.node_ids_subtree_b = (
            self.node_ids_subtree_b,
            self.node_ids_subtree,
        )
        self.order *= -1

    def get_number_of_nodes_in_tree(self) -> int:
        return len(self.subtree) + len(self.subtree_b)


@njit(fastmath=True, cache=True)
def find_nearest_indices(set_dists: NDArray, r: float) -> NDArray:
    """
    Finds the indices of elements in the distance array that are less than or equal to the specified threshold r.

    Args:
        set_dists (NDArray): Array of distance values.
        r (float): Threshold value for comparison (.

    Returns:
        NDArray: Array of indices where the distance values are less than or equal to the threshold.
    """

    r += 1e-10  # a small epsilon is added to mitigate floating point issues
    return np.nonzero(set_dists <= r)[0]


def save_data(data: dict, tree: bool = False):
    # Directory Handling: Ensure directory exists
    parent_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    directory = os.path.join(parent_path, "out")
    if tree:
        dir = os.path.join(directory, "Analysis/Tree")
    else:
        dir = os.path.join(directory, "Analysis")
    os.makedirs(dir, exist_ok=True)

    # Determine Next File Number: Use generator expressions for efficiency
    next_file_number = (
        max(
            (
                int(file.split(".")[0])
                for file in os.listdir(dir)
                if file.endswith(".pkl") and file.split(".")[0].isdigit()
            ),
            default=-1,
        )
        + 1
    )

    # Save Data as Pickle File
    filename = os.path.join(dir, f"{next_file_number:04d}.pkl")
    with open(filename, "wb") as file:
        pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)


class BaseLongHorizon:
    counter: ClassVar[int] = 1

    def __init__(self, horizon_length: int = 4):
        self.reached_terminal_mode = False
        self.reached_modes = set()
        self.new_section = True
        self.reached_horizon = False
        self.horizon_length = horizon_length
        self.horizon_idx = BaseLongHorizon.counter * self.horizon_length
        self.terminal_mode = None

    def update(self, mode: Mode, init):
        if mode not in self.reached_modes:
            self.reached_modes.add(mode)

        if len(self.reached_modes) >= self.horizon_idx:
            BaseLongHorizon.counter += 1
            self.horizon_idx = BaseLongHorizon.counter * self.horizon_length
            self.reached_horizon = True
            self.terminal_mode = mode
        if init:
            self.reached_terminal_mode = True

    def reset(self):
        if not self.reached_terminal_mode:
            self.reached_horizon = False


@dataclass
class BaseRRTConfig:
    """Configuration for RRT* and bidirectional RRT*.

    Steering limits per-robot L2 (legacy), L1, or RMS displacement using one
    shared interpolation fraction. A positive ``steer_step_size`` overrides
    the policy with an L2 cap. ``max_connection_radius`` caps connections and
    neighborhoods; zero falls back to ``stepsize``. The legacy step also uses
    ``stepsize``, with zero meaning sqrt(total DoF).
    """

    informed_sampling: bool = True
    locally_informed_sampling: bool = True
    informed_batch_size: int = 300
    informed_proposal: str = "hit_and_run"  # "independent" | "hit_and_run"
    informed_walk_steps: int = 1  # chain steps per configuration proposal
    informed_proposal_batch_size: int = 10  # bounds/cost screening batch
    informed_affine_sampling: bool = True  # feasible proposals before cost rejection
    informed_cache_setup: bool = True  # reuse geometry, not walk progress
    informed_reuse_affine_geometry: bool = True
    informed_transitions: bool = True  # informed (not uniform) proposals for unconstrained transitions
    # Share of the informed samples drawn from an interval inside the sample's own mode (transitions: the two
    # modes at the switch), where the informed set's lower bound is exact up to collisions. The rest is drawn
    # from intervals over the whole path. Local samples only refine the route the path takes, the others can
    # find a different one: keep it below 1. 0: the previous behavior.
    informed_local_share: float = 0.8
    extend_informed_transitions: bool = True  # avoid 1-step steer() truncation of valid informed transition targets
    
    distance_metric: str = "max_euclidean"
    p_goal: float = 0.4
    
    shortcutting: bool = True
    shortcutting_run_choice: str = "tree_compatible"
    # How shortcutting shares the time with the tree search once a solution exists (see shortcut_allocation.py):
    #   "fixed":    one pass of 100 proposals of shortcutting_run_choice per tree improvement.
    #   "marginal": several operators in chunks; each runs while its cost reduction per second beats the tree's.
    shortcut_allocation: str = "marginal"
    shortcut_policies: str = "tree_compatible,index_tree"  # "marginal": run_choice values, coarse to fine
    shortcut_damped: bool = True  # "marginal": damped shortcuts as the last operator (unconstrained problems)
    shortcut_chunk: int = 100  # collision-checked proposals per chunk
    shortcut_damped_chunk: int = 50  # proposals per chunk of damped shortcuts
    shortcut_damped_steps: tuple = (1.0, 0.5, 0.25)  # fractions of the way to the straight line, tried in order
    shortcut_probe_chunk: int = 20  # proposals of the one-off probe of an operator that has never run; 0: none
    shortcut_probe_every: int = 5  # an operator skipped this often in a row gets one chunk
    shortcut_rate_floor: float = 1e-3  # per second, relative to the cost: a chunk below this has stopped paying
    shortcut_tree_horizon: float = 2.0  # seconds of tree time over which the tree's improvements are averaged
    shortcut_tree_prior: float = 2.0  # the tree's initial rate, as a multiple of the first chunk's rate
    edge_check_cache_size: int = 32768  # directed edges; zero disables memoization
    
    init_mode_sampling_type: str = "frontier"
    frontier_mode_sampling_probability: float = 0.98
    
    remove_redundant_nodes: bool = True
    apply_long_horizon: bool = False
    horizon_length: int = 1
    with_mode_validation: bool = True
    
    sampler: str = "auto"  # "joint" | "per_robot" | "gibbs" | "auto"
    sampler_gibbs_sweeps: int = 1  # number of full Gibbs sweeps per sample attempt
    # "auto" mode: use expected collision checks per successful sample to pick between
    # joint and gibbs per mode. Switch when gibbs becomes cheaper, switch back if not.
    # Warmup: minimum joint attempts before evaluating (avoids premature switching).
    sampler_auto_warmup: int = 20
    affine_sampler: str = "polytope"  # polytope or rejection; uniform proposals only
    affine_sample_attempts: int = 1000  # retries before resampling the mode/goal
    repair_affine_transition_seeds: bool = True  # deterministic home-plus-goal only
    
    # probability of using home pose for free robots instead of the normal sampler
    # quick experiment to gauge value of per-robot ellipsoid sampling idea
    p_home_bias: float = 0.0
    with_noise: bool = False
    with_tree_visualization: bool = False
    
    # BidirectionalRRTstar
    transition_nodes: int = 10
    lazy_init_transition_seeds: bool = True  # pre-solution: seed lazily per mode, top up as forward tree grows
    p_reseed_transition: float = 0.0
    birrtstar_version: int = 2
    stepsize: float = 0
    max_connection_radius: float = 0.0  # zero uses stepsize or sqrt(total DoF)
    steering_policy: str = "robot_l1"  # "legacy" | "robot_l1" | "robot_rms"
    steer_l1_step: float = 3.0
    steer_rms_step: float = 0.5
    steer_step_size: float = 0.0  # zero uses the selected policy

    nl_staged_edge_levels: int = 3  # nonlinear tree edges: the first k bisection levels of the constraint check, then collisions, then the full check (same verdicts); 0: constraints first
    nl_projection: str = "backtracking"  # backtracking or slsqp_bands
    nl_steer_step_size: float = 0.05  # min per-robot L2 step before projection; zero uses steering_policy
    nl_max_steer_step_size: float = 0.40  # adaptive nonlinear step ceiling (halves down to nl_steer_step_size); 0 disables
    nl_extend_steps: int = 4  # pre-connection CBiRRT2 active-tree steps per sample on nonlinear modes
    nl_connection_radius: float = 0.0  # zero keeps the general connection cap
    nonlinear_sample_attempts: int = 1000
    nonlinear_seeded_probability: float = 0.35  # fraction of projected tree-state proposals
    nonlinear_seeded_block: str = "local"  # "local", "coordinate", or "robot"
    nonlinear_local_sigma: float = 0.4  # std (rad) for local Gaussian perturbation around tree seeds

    balanced_trees: bool = False
    defer_rewiring: bool = True  # skip parent search and rewiring until first solution
    prune_rewiring: bool = True  # admissible c_best + h(q, mode) branch-and-bound pruning in find_parent/rewire
    anchor_transition_seeds: str = "auto"  # "auto" (constrained problems) | "always" | "never"
    balance_dag_branching: bool = True  # bias multi-arm DAG next_ids toward largest remaining work (with uniform floor -> PC + AO)
    goal_set_prior: str = "none"  # "none" | "cpb_soft" | "dp_soft": strictly-positive lower-bound sampling prior
    goal_set_prior_temp: float = 0.005  # softmax temperature relative to best lower bound
    goal_set_prior_min_uniform: float = 0.05  # uniform mixture floor (> 0) preserving PC and AO
    goal_set_prior_arm_weight: float = 0.25  # per-arm DP penalty weight added to CPB marginal (fixes off-critical flatness)
    goal_set_entry_conditioned: bool = False  # condition pre-solution GoalSet sampling on reached mode entry pose
    goal_set_lb_pruning: bool = False  # admissible backward-DP remaining-cost lower bound for GoalSet pruning
    goal_set_focus_prob: float = 0.0  # post-solution share (< 1) of goal-spanning focus samples for alternative IKs
    goal_set_focus_len: int = 80  # focus samples per alternative-goal episode
    goal_set_focus_sigma: float = 0.35  # Gaussian std (rad) around rerouted corridor for the active robot
    goal_set_focus_trans_prob: float = 0.25  # share of focus samples targeting the exact alternative transition
    goal_set_orphan_bridge: bool = False  # bridge newly-reached alternative-goal roots across the next-mode chasm
    goal_set_bridge_polish: int = 0  # optional local shortcut proposals when an orphan-root bridge completes (0 = off)
    goal_set_coupled_focus: bool = False  # enable coupled-chain corridor focus, orphan bridge & midpoint detours
    goal_set_pair_swap: bool = False  # also probe joint 2-consecutive-task IK swaps on the same robot
    goal_set_bottleneck_dp: bool = False  # focus IK swaps surgically on bottleneck robot(s) via exact Viterbi DP
    shortcut_dag_compact: bool = False  # elastic progress-space DAG schedule compaction inside ShortcutAllocator
    shortcut_dag_compact_budget_s: float = 0.35  # per-chunk wall-clock budget for elastic DAG compaction


class BaseRRTstar(BasePlanner):
    """RRT* planning with affine constraints and discretized nonlinear feasibility."""

    supported_path_constraints = frozenset((
        "affine_equality", "affine_inequality", "nonlinear_equality", "nonlinear_inequality",
    ))

    def __init__(
        self,
        env: BaseProblem,
        config: BaseRRTConfig = field(default_factory=BaseRRTConfig),
    ):
        super().__init__(env)
        self.config = config
        self.has_nonlinear_constraints = bool(
            self.constraint_provider.required_types() & {"nonlinear_equality", "nonlinear_inequality"})
        if config.nl_projection not in ("backtracking", "slsqp_bands"):
            raise ValueError("nl_projection must be 'backtracking' or 'slsqp_bands'")
        if (isinstance(config.nonlinear_sample_attempts, bool)
                or not isinstance(config.nonlinear_sample_attempts, int)
                or config.nonlinear_sample_attempts < 1):
            raise ValueError("nonlinear_sample_attempts must be a positive integer")
        if (isinstance(config.affine_sample_attempts, bool)
                or not isinstance(config.affine_sample_attempts, int)
                or config.affine_sample_attempts < 1):
            raise ValueError("affine_sample_attempts must be a positive integer")
        if (isinstance(config.edge_check_cache_size, bool)
                or not isinstance(config.edge_check_cache_size, int)
                or config.edge_check_cache_size < 0):
            raise ValueError("edge_check_cache_size must be a nonnegative integer")
        if config.shortcut_allocation not in ("fixed", "marginal"):
            raise ValueError("shortcut_allocation must be 'fixed' or 'marginal'")
        if config.anchor_transition_seeds not in ("auto", "always", "never"):
            raise ValueError("anchor_transition_seeds must be 'auto', 'always', or 'never'")
        if config.goal_set_prior not in ("none", "cpb_soft", "dp_soft"):
            raise ValueError("goal_set_prior must be 'none', 'cpb_soft', or 'dp_soft'")
        if not np.isfinite(config.goal_set_prior_temp) or config.goal_set_prior_temp <= 0:
            raise ValueError("goal_set_prior_temp must be finite and positive")
        if not np.isfinite(config.goal_set_prior_min_uniform) or not (
            0.0 < config.goal_set_prior_min_uniform <= 1.0
        ):
            raise ValueError("goal_set_prior_min_uniform must be in (0, 1]")
        self._edge_check_cache = OrderedDict()
        self.edge_cache_hits = 0
        self.edge_cache_misses = 0
        if config.steering_policy not in ("legacy", "robot_l1", "robot_rms"):
            raise ValueError("steering_policy must be 'legacy', 'robot_l1', or 'robot_rms'")
        for name in ("stepsize", "steer_step_size", "max_connection_radius", "nl_steer_step_size",
                     "nl_max_steer_step_size", "nl_connection_radius"):
            value = getattr(config, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if (isinstance(config.nl_extend_steps, bool)
                or not isinstance(config.nl_extend_steps, int)
                or config.nl_extend_steps < 1):
            raise ValueError("nl_extend_steps must be a positive integer")
        for name in ("steer_l1_step", "steer_rms_step"):
            value = getattr(config, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.dim = sum(self.env.robot_dims.values())

        self.eta = self.config.stepsize
        if self.eta == 0:
            self.eta = np.sqrt(self.dim)
        self.max_connection_radius = config.max_connection_radius or self.eta
            
        self.operation = Operation()
        self.modes = []
        self.trees = {}
        self.transition_node_ids = {}
        # pre-warm JIT-compiled helpers so compilation is not charged to plan()
        find_nearest_indices(np.zeros(1, dtype=np.float64), 0.0)
        if not config.steer_step_size and config.steering_policy != "legacy":
            start = self.env.get_start_pos()
            kernel = (max_robot_l1_displacement if config.steering_policy == "robot_l1"
                      else max_robot_rms_displacement)
            kernel(np.zeros_like(start.state()), start._array_slice)
        self.goal_set_bounds = (
            GoalSetBounds.from_env(
                self.env,
                prior_mode=config.goal_set_prior,
                temp=config.goal_set_prior_temp,
                min_uniform=config.goal_set_prior_min_uniform,
                arm_weight=config.goal_set_prior_arm_weight,
            )
            if (
                config.goal_set_prior != "none"
                or config.goal_set_lb_pruning
                or config.goal_set_focus_prob > 0.0
                or config.goal_set_orphan_bridge
            )
            else None
        )
        self.goal_set_focus = (
            GoalSetFocusController(self)
            if (config.goal_set_focus_prob > 0.0 or config.goal_set_orphan_bridge)
            else None
        )
        if self.goal_set_focus is not None and not self.goal_set_focus.enabled():
            self.goal_set_focus = None
        self._robot_rem_work: Dict[Tuple[int, int], float] = self._build_robot_rem_work()
        self.informed = InformedSampling(
            self.env, locally_informed_sampling=self.config.locally_informed_sampling,
            proposal=config.informed_proposal,
            walk_steps=config.informed_walk_steps,
            proposal_batch_size=config.informed_proposal_batch_size,
            affine_sampling=config.informed_affine_sampling,
            cache_setup=config.informed_cache_setup,
            reuse_affine_geometry=config.informed_reuse_affine_geometry,
            informed_transitions=config.informed_transitions,
            local_share=config.informed_local_share,
            goal_set_bounds=self.goal_set_bounds if config.goal_set_prior != "none" else None,
        )
        self.start_time = time.time()
        self._call_start_time = self.start_time
        self._elapsed_prior_s = 0.0
        self._paused_at: Optional[float] = None
        self.costs = []
        self.times = []
        self.all_paths = []
        self.long_horizon = BaseLongHorizon(self.config.horizon_length)
        self.mode_validation = ModeValidation(
            self.env,
            self.config.with_mode_validation,
            with_noise=self.config.with_noise,
            constraint_provider=self.constraint_provider if self.has_path_constraints else None,
        )
        self.check = set()
        self.blacklist_mode = set()
        self.home_pose_attempted_modes: set = set()
        self._mode_entry_q: Dict[Mode, Configuration] = {}
        self._mode_anchor_queue: Dict[Mode, List[Configuration]] = {}
        self._mode_seeded_goal_indices: Dict[Mode, set[int]] = {}
        self._stalled_backoff_threshold: Dict[Mode, int] = {}
        self.collision_free_sampler = make_collision_free_sampler(
            self.env,
            self.config,
            seed_fn=self._get_seed_for_mode,
        )
        if self.has_path_constraints:
            self.collision_free_sampler = ConstraintSampler(
                self.collision_free_sampler, self.constraint_provider, config.nl_projection,
                seed_fn=self._get_seed_for_mode,
                seeded_probability=config.nonlinear_seeded_probability,
                seeded_block=config.nonlinear_seeded_block,
                local_sigma=config.nonlinear_local_sigma)
        self._last_certified_nl_edge = None
        # timing instrumentation
        self._sampling_time: float = 0.0
        self._coll_checking_time: float = 0.0
        self._edge_check_time_success: float = 0.0
        self._edge_check_time_failure: float = 0.0
        
        # Toggle timed vs untimed edge collision checking (change one line):
        timed = False

        if timed:
            self._check_edge_cf = self._timed_edge_collision_free  # timed
            self._check_config_cf = self._timed_collision_free      # timed
            self._sample_config_fn = self._timed_sample_configuration  # timed
            self._sample_transition_config_fn = self._timed_sample_transition_configuration  # timed
            pass
        else:
            self._check_edge_cf = self._edge_collision_free      # untimed
            self._check_config_cf = self._collision_free      # untimed
            self._sample_config_fn = self.sample_configuration             # untimed
            self._sample_transition_config_fn = self.sample_transition_configuration             # untimed

        # running c_free estimate via uniform samples from _sample_uniform
        self._c_free_n_total: int = 0
        self._c_free_n_free: int = 0
        self._c_free_total_volume: float = 0.0

        # shortcutting in chunks, allocated against the tree's progress (None: one pass per tree improvement)
        self.shortcut_allocator = (ShortcutAllocator(self) if config.shortcutting
                                   and config.shortcut_allocation == "marginal"
                                   and not config.apply_long_horizon else None)

    # The edge cache turns itself off if, after this many queries, fewer than this share were hits: building the
    # key (both configurations' bytes) costs more than rare hits save (BiRRT* on constrained scenes: 1-2% hits).
    _EDGE_CACHE_PROBE = 20000
    _EDGE_CACHE_MIN_HIT_RATE = 0.05

    def _edge_collision_free(
        self, q1: "Configuration", q2: "Configuration", mode: "Mode"
    ) -> bool:
        capacity = self.config.edge_check_cache_size
        if capacity and getattr(self, "_edge_cache_off", False):
            capacity = 0
        elif capacity and self.edge_cache_hits + self.edge_cache_misses >= self._EDGE_CACHE_PROBE:
            if self.edge_cache_hits < self._EDGE_CACHE_MIN_HIT_RATE * (self.edge_cache_hits + self.edge_cache_misses):
                self._edge_cache_off = True
                self._edge_check_cache.clear()
                capacity = 0
        key = None
        if capacity:
            a, b = q1.state(), q2.state()
            key = (mode, a.dtype.str, a.shape, a.tobytes(),
                   b.dtype.str, b.shape, b.tobytes(),
                   self.env.collision_resolution, self.env.collision_tolerance)
            if key in self._edge_check_cache:
                self.edge_cache_hits += 1
                self._edge_check_cache.move_to_end(key)
                return self._edge_check_cache[key]
        edge_already_certified = (
            self._last_certified_nl_edge is not None
            and self._last_certified_nl_edge[0] is mode
            and self._last_certified_nl_edge[1] is q1
            and self._last_certified_nl_edge[2] is q2
        )
        levels = self.config.nl_staged_edge_levels
        if (levels > 0 and self.has_path_constraints and not edge_already_certified
                and self.constraint_provider.for_mode(mode).has_nonlinear):
            # the same conjunction (constraints at every point, then collisions), cheaper when the edge collides: a
            # subset of the constraint points first, collisions second, the full constraint check last
            active = self.constraint_provider.for_mode(mode)
            ok = active.edge_levels_satisfied(q1, q2, levels)
            result = ok and self.env.is_edge_collision_free(q1, q2, mode)
            if result:
                result = active.edge_satisfied(q1, q2, should_stop=self._planning_expired)
                if not result and self._planning_expired():
                    return False
            if capacity:
                self.edge_cache_misses += 1
                self._edge_check_cache[key] = result
                if len(self._edge_check_cache) > capacity:
                    self._edge_check_cache.popitem(last=False)
            return result
        if (self.has_path_constraints and not edge_already_certified
                and not self.constraint_provider.for_mode(mode).edge_satisfied(
                    q1, q2, should_stop=self._planning_expired)):
            if capacity and not self._planning_expired():
                self.edge_cache_misses += 1
                self._edge_check_cache[key] = False
                if len(self._edge_check_cache) > capacity:
                    self._edge_check_cache.popitem(last=False)
            return False
        result = self.env.is_edge_collision_free(q1, q2, mode)
        if capacity:
            self.edge_cache_misses += 1
            self._edge_check_cache[key] = result
            if len(self._edge_check_cache) > capacity:
                self._edge_check_cache.popitem(last=False)
        return result

    def clear_edge_check_cache(self):
        """Invalidate memoized queries after changing geometry or checker settings.

        Modes, geometry and checker behavior must remain fixed between clears.
        Resolution and tolerance are part of each key. Hits do not update the
        backend's displayed configuration; callers must use explicit queries.
        """
        self._edge_check_cache.clear()
        self.edge_cache_hits = self.edge_cache_misses = 0
        self._edge_cache_off = False

    def _project_configuration(self, q, mode, pinned=None, constraints=None):
        if not self.has_path_constraints:
            return q
        active = constraints if constraints is not None else self.constraint_provider.for_mode(mode)
        if not active.constraints:
            return q
        return active.project(q, self.constraint_provider.fixed_robots(pinned),
                              nonlinear_method=self.config.nl_projection)

    def _transition_constraints_for_seed(self, q, mode, next_ids, base_constraints):
        """Bind newly introduced incoming nonlinear constraints to the candidate successor mode."""
        if not self.has_nonlinear_constraints or not next_ids:
            return base_constraints
        if not self.constraint_provider.incoming_nonlinear_constraints(mode, next_ids):
            return base_constraints
        target = tuple(next_ids)
        for successor in self.env.get_next_modes(q, mode):
            if tuple(successor.task_ids) == target:
                return self.constraint_provider.for_transition(
                    mode, next_ids, successor_mode=successor
                )
        return base_constraints

    def _project_transition(self, q, mode, next_ids, task):
        pinned = {robot: q[self.env.robots.index(robot)].copy() for robot in task.robots}
        active = self.constraint_provider.for_transition(mode, next_ids)
        active = self._transition_constraints_for_seed(q, mode, next_ids, active)
        return self._project_configuration(q, mode, pinned, active)

    def _incoming_transition_valid(self, q, mode, next_ids):
        """Evaluate successor constraints and collisions after the attachment switch."""
        if not self.has_nonlinear_constraints or not next_ids:
            return True
        for successor in self.env.get_next_modes(q, mode):
            if (tuple(successor.task_ids) == tuple(next_ids)
                    and self._collision_free(q, successor)):
                return True
        return False

    def _project_transition_seed(self, q, mode, pinned, constraints, next_ids=None):
        if next_ids is not None:
            constraints = self._transition_constraints_for_seed(q, mode, next_ids, constraints)
        candidate = self._project_configuration(q, mode, pinned, constraints)
        if (candidate is not None or not self.config.repair_affine_transition_seeds
                or not pinned or constraints is None or constraints.has_nonlinear):
            return candidate
        fixed = self.constraint_provider.fixed_robots(pinned)
        system = constraints._affine_system(fixed)
        x = system.project_feasible(q.state())
        if x is None:
            return None
        candidate = q.from_flat(x)
        return candidate if constraints.satisfied(candidate, fixed) else None

    def _planning_expired(self):
        ptc = getattr(self, "_planning_ptc", None)
        call_t0 = getattr(self, "_call_start_time", self.start_time)
        return ptc is not None and ptc.should_terminate(
            getattr(self, "_planning_iteration", 1), time.time() - call_t0)

    def _timed_edge_collision_free(
        self, q1: "Configuration", q2: "Configuration", mode: "Mode"
    ) -> bool:
        t0 = time.perf_counter()
        result = self._edge_collision_free(q1, q2, mode)
        dt = time.perf_counter() - t0
        if result:
            self._edge_check_time_success += dt
        else:
            self._edge_check_time_failure += dt
        return result

    def _timed_collision_free(
        self, q: "Configuration", mode: "Mode"
    ) -> bool:
        t0 = time.perf_counter()
        result = self._collision_free(q, mode)
        dt = time.perf_counter() - t0
        self._coll_checking_time += dt
        return result

    def _collision_free(
        self, q: "Configuration", mode: "Mode"
    ) -> bool:
        if self.has_path_constraints and not self.constraint_provider.for_mode(mode).satisfied(q):
            return False
        return self.env.is_collision_free(q, mode)

        # calling once for compilation
        # find_nearest_indices(np.zeros(5), 0)

    def add_tree(
        self,
        mode: Mode,
        tree_instance: Optional[Union["SingleTree", "BidirectionalTree"]] = None,
    ) -> None:
        """
        Initializes new tree instance for the given mode.

        Args:
            mode (Mode): Current operational mode.
            tree_instance (Optional[Union["SingleTree", "BidirectionalTree"]]): Type of tree instance to initialize. Must be either SingleTree or BidirectionalTree.

        Returns:
            None: This method does not return any value.
        """

        if tree_instance is None:
            raise ValueError(
                "You must provide a tree instance type: SingleTree or BidirectionalTree."
            )

        # Check type and initialize the tree
        if tree_instance == SingleTree:
            self.trees[mode] = SingleTree(self.env)
        elif tree_instance == BidirectionalTree:
            self.trees[mode] = BidirectionalTree(self.env)
        else:
            raise TypeError("tree_instance must be SingleTree or BidirectionalTree.")

    def add_new_mode(
        self,
        q: Optional[Configuration] = None,
        mode: Optional[Mode] = None,
        tree_instance: Optional[Union["SingleTree", "BidirectionalTree"]] = None,
    ) -> None:
        """
        Initializes a new mode (including its corresponding tree instance and performs informed initialization).

        Args:
            q (Configuration): Configuration used to determine the new mode.
            mode (Mode): The current mode from which to get the next mode.
            tree_instance (Optional[Union["SingleTree", "BidirectionalTree"]]): Type of tree instance to initialize for the next mode. Must be either SingleTree or BidirectionalTree.

        Returns:
            None: This method does not return any value.
        """
        if mode is None:
            new_modes = [self.env.get_start_mode()]
        else:
            self.check.add(mode)
            new_modes = self.env.get_next_modes(q, mode)
            new_modes = self.mode_validation.get_valid_modes(mode, tuple(new_modes))
            if new_modes == []:
                self.mode_validation.propagate_invalid(mode)
                self.modes = self.mode_validation.remove_invalid_modes(self.modes)
            self.save_tree_data()

        for new_mode in new_modes:
            if q is not None and not self._collision_free(q, new_mode):
                continue
            if new_mode in self.modes:
                continue
            if new_mode in self.blacklist_mode:
                continue

            self.modes.append(new_mode)
            self._mode_entry_q[new_mode] = self.env.get_start_pos() if q is None else q
            self.add_tree(new_mode, tree_instance)

        if self.config.apply_long_horizon and mode in self.modes:
            self.long_horizon.update(mode, self.operation.init_sol)

    def mark_node_as_transition(self, mode: Mode, n: Node) -> None:
        """
        Marks node as a potential transition node for the specified mode.

        Args:
            mode (Mode): Current operational mode in which the node is marked as a transition node.
            n (Node): Node to be marked as a transition node.

        Returns:
            None: This method does not return any value.
        """

        n.transition = True
        if mode not in self.transition_node_ids:
            self.transition_node_ids[mode] = []

        if n.id not in self.transition_node_ids[mode]:
            self.transition_node_ids[mode].append(n.id)

    def convert_node_to_transition_node(
        self, mode: Mode, n: Node, *, local_rewiring: bool = False
    ) -> None:
        """
        Marks a node as potential transition node in the specified mode and adds it as a start node for each subsequent mode.

        Args:
            mode (Mode): Current operational mode in which the node is converted to a transition node.
            n (Node): Node to convert into a transition node.

        Returns:
            None: This method does not return any value.
        """
        self.mark_node_as_transition(mode, n)
        if self.env.is_terminal_mode(mode):
            return
        if mode not in self.modes:
            return
        next_modes = self.env.get_next_modes(n.state.q, mode)
        next_modes = self.mode_validation.get_valid_modes(mode, tuple(next_modes))

        if next_modes == []:
            self.mode_validation.propagate_invalid(mode)
            self.modes = self.mode_validation.remove_invalid_modes(self.modes)

        for next_mode in next_modes:
            # The configuration is on the path in both modes, so it has to be valid in the following one too.
            if not self._collision_free(n.state.q, next_mode):
                continue
            if next_mode not in self.modes:
                tree_type = type(self.trees[mode])
                if tree_type == BidirectionalTree:
                    self.trees[mode].connected = True
                self.add_new_mode(n.state.q, mode, tree_type)
            if next_mode not in self.modes:
                continue
            self.trees[next_mode].add_transition_node_as_start_node(n)
            if self.trees[next_mode].order == 1:
                tree = "A"
            else:
                tree = "B"
            index = np.flatnonzero(
                self.trees[next_mode].get_node_ids_subtree(tree) == n.id
            )[0]

            # need to rewire tree of next mode as well
            rewired_next = False
            if (
                not (self.config.defer_rewiring and not self.operation.init_sol)
                and len(self.trees[next_mode].get_node_ids_subtree(tree)) > 1
            ):
                N_near_batch, n_near_costs, node_indices = self.near(
                    next_mode, n, index, tree=tree, local_rewiring=local_rewiring
                )
                batch_cost = self.env.cost.batch_edge_cost(n.state.q, N_near_batch)
                if self.rewire(
                    next_mode, node_indices, n, batch_cost, n_near_costs, tree,
                    near_batch=N_near_batch,
                ):
                    self.update_cost(next_mode, n)
                    rewired_next = True
            if self.goal_set_focus is not None and not rewired_next:
                self.goal_set_focus.maybe_bridge_orphan_root(mode, n, next_mode)

    def get_lb_transition_node_id(
        self, modes: List[Mode]
    ) -> Tuple[Tuple[float, int], Mode]:
        """
        Retrieves the lower bound cost and corresponding transition node ID from a list of modes.

        Args:
            modes (List[Mode]): List of modes to search for the transition node with the minimum cost.

        Returns:
            Tuple:
                - float: A tuple with the lower bound cost.
                - int: Corresponding transition node id.
                - Mode: Mode from which the transition node was selected.
        """

        indices, costs = [], []
        for mode in modes:
            i = np.argmin(self.operation.costs[self.transition_node_ids[mode]], axis=0)
            indices.append(i)
            costs.append(self.operation.costs[self.transition_node_ids[mode]][i])

        idx = np.argmin(costs, axis=0)
        m = modes[idx]
        node_id = self.transition_node_ids[m][indices[idx]]
        return (costs[idx], node_id), m
        # sorted_indices = costs.argsort()
        # for idx in sorted_indices:

        #     if self.trees[mode].order == 1 and node_id in self.trees[mode].subtree:

        #     elif self.trees[mode].order == -1 and node_id in self.trees[mode].subtree_b:
        #         return (costs[idx], node_id)

    def get_transition_node(self, mode: Mode, id: int) -> Node:
        """
        Retrieves transition node from the primary subtree of the given mode by its id.

        Args:
            mode (Mode): Current operational mode from which the transition node is to be retrieved.
            id (int): The unique ID of the transition node.

        Returns:
            Node: Transition node from the primary subtree (i.e. 'subtree' if order is 1; otherwise 'subtree_b' as trees are swapped).
        """

        if self.trees[mode].order == 1:
            return self.trees[mode].subtree.get(id)
        else:
            return self.trees[mode].subtree_b.get(id)

    def get_lebesgue_measure_of_free_configuration_space(
        self, num_samples: int = 1000
    ) -> None:
        """
        Sets the free configuration space parameter by estimating its Lebesgue measure using Halton sequence sampling.

        Args:
            num_samples (int): Number of samples to generate the estimation.

        Returns:
            None: This method does not return any value.
        """

        total_volume = 1.0
        limits = []

        for robot in self.env.robots:
            r_indices = self.env.robot_idx[robot]  # Get joint indices for the robot
            lims = self.env.limits[:, r_indices]  # Extract joint limits
            limits.append(lims)
            total_volume *= np.prod(lims[1] - lims[0])  # Compute volume product

        # Generate Halton sequence samples
        try:
            halton_sampler = Halton(self.d, scramble=False)
            halton_samples = halton_sampler.random(num_samples)  # Scaled [0,1] samples
        except ImportError:
            halton_samples = np.random.rand(
                num_samples, self.d
            )  # Fallback to uniform random sampling

        # Map Halton samples to configuration space
        free_samples = 0
        q_robots = np.empty(len(self.env.robots), dtype=object)
        for i, (robot, lims) in enumerate(zip(self.env.robots, limits)):
            q_robots[i] = lims[0] + halton_samples[:, self.env.robot_idx[robot]] * (
                lims[1] - lims[0]
            )
        # idx = 0
        # q_ellipse = []
        for i in range(num_samples):
            q = [q_robot[i] for q_robot in q_robots]
            q = type(self.env.get_start_pos()).from_list(q)
            # if idx < 800:
            #     q_ellipse.append(q.state())
            #     idx+=1

            # Check if sample is collision-free
            if self.env.is_collision_free(q, self.env.start_mode):
                free_samples += 1
        # Estimate C_free measure
        self.c_free = (free_samples / num_samples) * total_volume

    def set_gamma_rrtstar(self) -> None:
        """
        Sets the constant gamma parameter used to define the search radius in RRT* and the dimension of state space.

        Args:
            None

        Returns:
            None: This method does not return any value.
        """

        self.d = sum(self.env.robot_dims.values())
        unit_ball_volume = math.pi ** (self.d / 2) / math.gamma((self.d / 2) + 1)
        self._unit_ball_volume = unit_ball_volume

        # compute total C-space volume from joint limits (no collision checking)
        total_volume = 1.0
        for robot in self.env.robots:
            lims = self.env.limits[:, self.env.robot_idx[robot]]
            total_volume *= np.prod(lims[1] - lims[0])
        self._c_free_total_volume = total_volume

        # initialise c_free optimistically with total volume; refined online by _sample_uniform
        self.c_free = total_volume
        self.gamma_rrtstar = (
            (2 * (1 + 1 / self.d)) ** (1 / self.d)
            * (self.c_free / unit_ball_volume) ** (1 / self.d)
        )# * self.eta

    _C_FREE_MIN_SAMPLES = 200   # don't update until we have this many uniform draws
    _C_FREE_UPDATE_EVERY = 500  # update every this many additional draws

    def _update_c_free_from_samples(self) -> None:
        """Recompute c_free and gamma_rrtstar from running uniform-sample counts."""
        self.c_free = (self._c_free_n_free / self._c_free_n_total) * self._c_free_total_volume
        self.gamma_rrtstar = (
            (2 * (1 + 1 / self.d)) ** (1 / self.d)
            * (self.c_free / self._unit_ball_volume) ** (1 / self.d)
        )# * self.eta

    def get_home_poses(self, mode: Mode) -> List[NDArray]:
        """
        Retrieves home poses (i.e., the most recent completed task configurations) for all agents of given mode.

        Args:
            mode (Mode): Current operational mode.

        Returns:
            List[NDArray]: Representing home poses for each agent.
        """

        # Start mode
        if mode.prev_mode is None:
            q = self.env.start_pos
            q_new = []
            for r_idx in range(len(self.env.robots)):
                q_new.append(q.robot_state(r_idx))
        # all other modes
        else:
            previous_task = self.env.get_active_task(mode.prev_mode, mode.task_ids)
            goal = previous_task.goal.sample(mode.prev_mode)
            q = self.get_home_poses(mode.prev_mode)
            q_new = []
            end_idx = 0
            for robot in self.env.robots:
                r_idx = self.env.robots.index(robot)
                if robot in previous_task.robots:
                    dim = self.env.robot_dims[robot]
                    indices = list(range(end_idx, end_idx + dim))
                    q_new.append(goal[indices])
                    end_idx += dim
                    continue
                q_new.append(q[r_idx])
        return q_new

    def get_task_goal_of_agent(self, mode: Mode, r: str) -> NDArray:
        """Returns task goal of agent in current mode"""
        """
        Retrieves task goal configuration of given mode for the specified robot.

        Args:
            mode (Mode): Current operational mode.
            r (str): The identifier of the robot whose task goal is to be retrieved.

        Returns:
            NDArray: Goal configuration for the specified robot. 
        """

        # task = self.env.get_active_task(mode, self.mode_validation.get_valid_next_ids(mode))
        # if r not in task.robots:
        r_idx = self.env.robots.index(r)
        goal = self.env.tasks[mode.task_ids[r_idx]].goal.sample(mode)
        if len(goal) == self.env.robot_dims[r]:
            return goal
        else:
            constrained_robot = self.env.get_active_task(
                mode, self.mode_validation.get_valid_next_ids(mode)
            ).robots
            end_idx = 0
            for robot in constrained_robot:
                dim = self.env.robot_dims[r]
                if robot == r:
                    indices = list(range(end_idx, end_idx + dim))
                    return goal[indices]

                end_idx += dim
        # goal = task.goal.sample(mode)
        # if len(goal) == self.env.robot_dims[r]:
        #    return goal
        # else:
        #     return goal[self.env.robot_idx[r]]

    def _build_robot_rem_work(self) -> Dict[Tuple[int, int], float]:
        """Per-(robot_idx, task_id) remaining work estimate for balanced DAG branching."""
        rem: Dict[Tuple[int, int], float] = {}
        gsb = self.goal_set_bounds
        if gsb is not None and getattr(gsb, "robot_bwd_dp", None):
            for r_idx, bwd_map in enumerate(gsb.robot_bwd_dp):
                for tid, (_, tails) in bwd_map.items():
                    if len(tails):
                        rem[(r_idx, tid)] = float(np.min(tails)) + 1.0
        # Fallback for robots/envs without GoalSetBounds DP: remaining task count in DAG
        graph = getattr(self.env, "graph", None)
        tasks = getattr(self.env, "tasks", None)
        if graph is not None and tasks and hasattr(graph, "dependencies"):
            name_to_id = {t.name: k for k, t in enumerate(tasks)}
            succs: Dict[int, List[int]] = {}
            for name, pnames in graph.dependencies.items():
                if name not in name_to_id:
                    continue
                k = name_to_id[name]
                for pn in pnames:
                    if pn in name_to_id:
                        succs.setdefault(name_to_id[pn], []).append(k)
            for r_idx, robot in enumerate(self.env.robots):
                if any(k_r == r_idx for (k_r, _) in rem):
                    continue
                r_tasks = [k for k, t in enumerate(tasks) if robot in t.robots]
                r_set = set(r_tasks)
                # Count reachable tasks for robot r_idx from each task tid
                for tid in r_tasks:
                    seen = {tid}
                    stack = [tid]
                    cnt = 0
                    while stack:
                        cur = stack.pop()
                        for nxt in succs.get(cur, ()):
                            if nxt not in seen:
                                seen.add(nxt)
                                stack.append(nxt)
                                if nxt in r_set:
                                    cnt += 1
                    rem[(r_idx, tid)] = float(cnt) + 1.0
        return rem

    def _select_valid_next_ids(self, mode: Mode) -> List[int] | None:
        """Select a valid outgoing task-ID combination for ``mode``.

        On multi-arm DAG modes with multiple valid transitions, biases toward advancing
        the robot with the largest remaining lower-bound work while preserving a strictly
        positive uniform floor (>= 0.15) over all valid combinations (PC + AO).
        """
        combos = self.mode_validation.get_valid_next_ids_list(mode)
        if not combos:
            return None
        if len(combos) == 1 or not self.config.balance_dag_branching or not self._robot_rem_work:
            return random.choice(combos)
        p_bal = 0.85 if not self.operation.init_sol else 0.50
        if random.random() >= p_bal:
            return random.choice(combos)
        best_score = -1.0
        best_combos: List[List[int]] = []
        for next_ids in combos:
            score = 0.0
            for r_idx, (a_id, b_id) in enumerate(zip(mode.task_ids, next_ids)):
                if a_id != b_id:
                    w = self._robot_rem_work.get((r_idx, a_id), 0.0)
                    if w > score:
                        score = w
            if score > best_score + 1e-9:
                best_score = score
                best_combos = [next_ids]
            elif abs(score - best_score) <= 1e-9:
                best_combos.append(next_ids)
        return random.choice(best_combos) if best_combos else random.choice(combos)

    def _get_active_task_for_sampling(self, mode: Mode):
        next_ids = self._select_valid_next_ids(mode)
        return self.env.get_active_task(mode, next_ids)

    def _get_seed_for_mode(self, mode: Mode) -> Configuration:
        """Returns a random existing node config for the given mode, or start_pos as fallback."""
        if mode in self.trees:
            node_ids = self.trees[mode].get_node_ids_subtree()
            if len(node_ids) > 0:
                node = self.trees[mode].get_node(np.random.choice(node_ids))
                return node.state.q
        return self.env.get_start_pos()

    def _sample_collision_free(
        self, mode: Mode, pinned: Dict[str, NDArray] | None = None, constraints=None
    ) -> Configuration | None:
        # TODO: caching opportunity — every is_collision_free hit inside the per-robot
        # and Gibbs samplers already produces a valid config, not just the final one.
        # A per-mode cache (Dict[Mode, deque[Configuration]]) could store these and be
        # consumed here first. On consumption, overwrite pinned slots with current goal
        # values and re-validate cheaply. Unpinned calls skip the overwrite.
        # Cost: one copy per cache push; benefit: fewer full sampling rounds, especially
        # for high robot counts. Needs care around goal resampling (GoalRegion vs point).
        pinned = pinned or {}
        if self.has_path_constraints:
            active = constraints if constraints is not None else self.constraint_provider.for_mode(mode)
            if active.constraints:
                attempts = (self.config.nonlinear_sample_attempts if active.has_nonlinear
                            else self.config.affine_sample_attempts)
                sample_attempts = getattr(self.collision_free_sampler, "sample_attempts", None)
                if sample_attempts is not None:
                    return sample_attempts(
                        mode, pinned, constraints=active, attempts=attempts,
                        should_stop=self._planning_expired,
                    )
                for _ in range(attempts):
                    if self._planning_expired():
                        return None
                    q = self.collision_free_sampler.sample(mode, pinned, constraints=active)
                    if q is not None:
                        return q
                return None
        if self.config.p_home_bias > 0 and np.random.random() < self.config.p_home_bias:
            task = self._get_active_task_for_sampling(mode)
            active_robots = set(task.robots)
            home = self.env.get_start_pos()
            q = self.env.sample_config_uniform_in_limits()
            for i, robot in enumerate(self.env.robots):
                if robot in pinned:
                    q[i] = pinned[robot]
                elif robot not in active_robots:
                    q[i] = home[i].copy()

            if self.env.is_collision_free(q, mode):
                return q

        return self.collision_free_sampler.sample(mode, pinned)

    def _ordered_goal_indices(self, task, mode: Mode, ref_q: Optional[Configuration] = None) -> List[int]:
        """Rank GoalSet indices (GSB priority or distance to ref_q) with unseeded indices first."""
        n_g = len(task.goal.goals)
        seeded = self._mode_seeded_goal_indices.get(mode, set())
        order: Optional[List[int]] = None
        if self.goal_set_bounds is not None and self.config.goal_set_prior != "none":
            entry_arr = None
            if self.config.goal_set_entry_conditioned and not self.operation.init_sol:
                eq = self._mode_entry_q.get(mode)
                if eq is not None:
                    entry_arr = eq.state()
            w = (
                self.goal_set_bounds.weights_for_task_conditioned(
                    task, entry_arr, mode_id=mode.id
                )
                if entry_arr is not None
                else self.goal_set_bounds.weights_for_task(task)
            )
            if w is not None and len(w) == n_g:
                order = [int(idx_g) for idx_g in np.argsort(-w, kind="stable")]
        if order is None:
            if ref_q is not None:
                ref_parts = np.concatenate(
                    [ref_q[self.env.robots.index(r)] for r in task.robots]
                )
                order = sorted(
                    range(n_g),
                    key=lambda idx_g: float(
                        np.linalg.norm(
                            np.asarray(task.goal.goals[idx_g], dtype=float).reshape(-1) - ref_parts
                        )
                    ),
                )
            else:
                order = list(range(n_g))
        return [i for i in order if i not in seeded] + [i for i in order if i in seeded]

    def _sample_task_goal(self, task, mode: Mode) -> NDArray:
        if self.goal_set_bounds is not None and self.config.goal_set_prior != "none":
            entry_arr = None
            if self.config.goal_set_entry_conditioned and not self.operation.init_sol:
                entry_q = self._mode_entry_q.get(mode)
                if entry_q is not None:
                    entry_arr = entry_q.state()
            return self.goal_set_bounds.sample_goal(task, mode, entry_q=entry_arr)
        return task.goal.sample(mode)

    def sample_transition_configuration(self, mode) -> Configuration | None:
        """
        Samples a collision-free transition configuration for the given mode.

        Args:
            mode (Mode): Current operational mode.

        Returns:
            Configuration: Collision-free configuration constructed by combining goal samples (active robots) with random samples (non-active robots).
        """
        failed_attempts = 0
        while True:
            if self._planning_expired():
                return None
            if failed_attempts > 10000:
                if self.has_path_constraints:
                    return None
                print(f"Failed to sample transition configuration after 10000 attempts in mode {mode}.")
                next_ids = self.mode_validation.get_valid_next_ids(mode)
                task = self.env.get_active_task(mode, next_ids)
                print("Task name:", task.name)
                
                # self.env.C.view(True)
                if self.config.with_mode_validation:
                    self.mode_validation.add_invalid_mode(mode)
                    self.mode_validation.propagate_invalid(mode.prev_mode)
                    self.modes = self.mode_validation.remove_invalid_modes(self.modes)
                # else:
                #     self.blacklist_mode.add(mode)
                #     self.modes.remove(mode)

                return

            next_ids = self._select_valid_next_ids(mode)
            if not next_ids and not self.env.is_terminal_mode(mode):
                return

            task = self.env.get_active_task(mode, next_ids)
            top_g_idx = None
            if (
                not self.operation.init_sol
                and isinstance(task.goal, GoalSet)
                and len(task.goal.goals) > 1
                and len(self._mode_seeded_goal_indices.get(mode, ())) < len(task.goal.goals)
            ):
                ordered_top = self._ordered_goal_indices(task, mode, self._mode_entry_q.get(mode))
                top_g_idx = ordered_top[failed_attempts % len(ordered_top)]
                goal = np.asarray(task.goal.goals[top_g_idx], dtype=np.float64).reshape(-1)
            else:
                goal = self._sample_task_goal(task, mode)
            pinned = {}
            end_idx = 0
            for robot in task.robots:
                dim = self.env.robot_dims[robot]
                pinned[robot] = goal[end_idx : end_idx + dim]
                end_idx += dim

            # A collision of the fixed robots with the world cannot be
            # repaired by resampling the free robots.
            if self.has_path_constraints and self.env.supports_partial_collision_checks:
                fixed_q = self.env.get_start_pos().state().copy()
                for robot, values in pinned.items():
                    fixed_q[self.env.robot_idx[robot]] = values
                try:
                    fixed_valid = self.env.is_collision_free_for_robot(task.robots, fixed_q, mode)
                except NotImplementedError:
                    fixed_valid = True
                if not fixed_valid:
                    failed_attempts += 1
                    continue

            constraints = (self.constraint_provider.for_transition(mode, next_ids)
                           if self.has_path_constraints else None)
            # Deterministic transition seeds per mode: anchor free robots to the mode's
            # entry pose (with nearest GoalSet member) and the start/home pose. In "auto"
            # mode, entry anchoring is used for constrained problems; unconstrained tasks
            # keep the retracted home pose. When at least 3 transition seeds are budgeted,
            # emit both so cluttered workspaces retain home.
            use_entry_anchor = (
                self.config.anchor_transition_seeds == "always"
                or (
                    self.config.anchor_transition_seeds == "auto"
                    and self.has_path_constraints
                )
            )
            if mode not in self.home_pose_attempted_modes:
                self.home_pose_attempted_modes.add(mode)
                home = self.env.get_start_pos()
                if use_entry_anchor:
                    entry_q = self._mode_entry_q.get(mode)
                    if entry_q is not None and not np.array_equal(entry_q.state(), home.state()):
                        # On nonlinear modes, only queue home as a separate anchor if
                        # home is already on the mode's manifold; otherwise keep home
                        # strictly as fallback if entry_q fails (projecting an off-manifold
                        # home pose can land outside confined workspaces like mazes).
                        if constraints is not None and constraints.has_nonlinear and not constraints.satisfied(home):
                            self._mode_anchor_queue[mode] = [entry_q]
                        else:
                            self._mode_anchor_queue[mode] = [entry_q, home]
                    else:
                        self._mode_anchor_queue[mode] = [home]
                else:
                    self._mode_anchor_queue[mode] = [home]

            anchor_queue = self._mode_anchor_queue.get(mode)
            if anchor_queue:
                separate_anchors = use_entry_anchor and self.config.transition_nodes >= 3
                while anchor_queue:
                    anchor = anchor_queue.pop(0)
                    is_multi_gs = isinstance(task.goal, GoalSet) and len(task.goal.goals) > 1
                    if is_multi_gs and (
                        (self.goal_set_bounds is not None and self.config.goal_set_prior != "none")
                        or use_entry_anchor
                    ):
                        ordered_idx = self._ordered_goal_indices(task, mode, anchor)
                        ordered_pairs = [
                            (idx_g, np.asarray(task.goal.goals[idx_g], dtype=float).reshape(-1))
                            for idx_g in ordered_idx
                        ]
                    else:
                        ordered_pairs = [(None, goal)]
                    for g_idx, g_vec in ordered_pairs:
                        if self._planning_expired():
                            return None
                        g_pinned = {}
                        g_off = 0
                        for robot in task.robots:
                            dim = self.env.robot_dims[robot]
                            g_pinned[robot] = g_vec[g_off : g_off + dim]
                            g_off += dim
                        q = self.env.sample_config_uniform_in_limits()
                        for i, robot in enumerate(self.env.robots):
                            q[i] = g_pinned[robot] if robot in g_pinned else anchor[i].copy()
                        mb = self.env.mode_sampling_bounds(mode)
                        if mb is not None:
                            q_flat = np.clip(q.state(), mb[0], mb[1])
                            entry_q_m = self._mode_entry_q.get(mode)
                            if entry_q_m is not None:
                                # Advance any pinned non-active robot's free progress/clock
                                # coordinate by the active move's lower-bound duration (free
                                # parallel dwell progress under max-reduction time cost).
                                entry_flat = entry_q_m.state()
                                q_act = entry_flat.copy()
                                for r_name, g_vals in g_pinned.items():
                                    q_act[self.env.robot_idx[r_name]] = g_vals
                                t_act = float(
                                    self.env.batch_config_cost(
                                        [entry_q_m], [q.from_flat(q_act)]
                                    )[0]
                                )
                                if t_act > 1e-9:
                                    for r_i, r_name in enumerate(self.env.robots):
                                        if r_name in g_pinned:
                                            continue
                                        r_idx_arr = self.env.robot_idx[r_name]
                                        if len(r_idx_arr) < 2:
                                            continue
                                        c_idx = int(r_idx_arr[-1])
                                        lo_c = float(mb[0][c_idx])
                                        hi_c = float(mb[1][c_idx])
                                        if hi_c > lo_c + 1e-12 and np.all(
                                            mb[0][r_idx_arr[:-1]] == mb[1][r_idx_arr[:-1]]
                                        ):
                                            q_flat[c_idx] = min(
                                                hi_c, max(lo_c, float(entry_flat[c_idx]) + t_act)
                                            )
                            q = q.from_flat(q_flat)
                        q = self._project_transition_seed(q, mode, g_pinned, constraints, next_ids=next_ids)
                        if (q is not None and self._collision_free(q, mode)
                                and self._incoming_transition_valid(q, mode, next_ids)):
                            if g_idx is not None:
                                self._mode_seeded_goal_indices.setdefault(mode, set()).add(g_idx)
                            if not separate_anchors:
                                anchor_queue.clear()
                            return q

            # On nonlinear modes, generate diverse transition roots certified
            # to lie in the same collision-free connected component as entry_q /
            # the explored forward tree: perturb free robots from a reachable
            # state, verify a collision-free free-robot move (rejecting jumps
            # across enclosing walls), then pin task.robots to the goal and
            # project. Falls back to global sampling if all attempts fail.
            if (
                self.has_path_constraints
                and constraints is not None
                and constraints.has_nonlinear
            ):
                tree = self.trees.get(mode)
                fwd = (
                    (tree.subtree if getattr(tree, "order", 1) == 1 else tree.subtree_b)
                    if tree is not None
                    else {}
                )
                fwd_list = tuple(fwd.values()) if fwd else ()
                entry_q = self._mode_entry_q.get(mode)
                if fwd_list or entry_q is not None:
                    mode_active = self.constraint_provider.for_mode(mode)
                    existing_qs = [
                        n.state.q.state()
                        for nid in self.transition_node_ids.get(mode, ())
                        if tree is not None
                        and (n := tree.subtree.get(nid) or tree.subtree_b.get(nid)) is not None
                    ]
                    free_robots = [r for r in self.env.robots if r not in pinned]
                    free_indices = (
                        np.asarray(
                            [j for r in free_robots for j in self.env.robot_idx[r]],
                            dtype=int,
                        )
                        if free_robots
                        else np.empty(0, dtype=int)
                    )
                    lo_free = self.env.limits[0, free_indices] if len(free_indices) else None
                    hi_free = self.env.limits[1, free_indices] if len(free_indices) else None
                    for attempt_i in range(12):
                        if self._planning_expired():
                            return None
                        anchor_q = (
                            random.choice(fwd_list).state.q
                            if fwd_list
                            else entry_q
                        )
                        if len(free_indices):
                            # Perturb free robots locally on the manifold from anchor_q
                            # and certify BOTH collision-freedom AND manifold feasibility
                            # along the edge (preventing hops over enclosing walls).
                            cand_vals = anchor_q.state().copy()
                            cand_vals[free_indices] = np.clip(
                                cand_vals[free_indices]
                                + np.random.normal(0.0, 0.35, len(free_indices)),
                                lo_free,
                                hi_free,
                            )
                            task_pinned = {
                                r: anchor_q[self.env.robots.index(r)].copy()
                                for r in task.robots
                            }
                            q_free_cfg = self._project_configuration(
                                anchor_q.from_flat(cand_vals),
                                mode,
                                task_pinned,
                                mode_active,
                            )
                            if q_free_cfg is None:
                                continue
                            if not (
                                self._collision_free(q_free_cfg, mode)
                                and self._check_edge_cf(anchor_q, q_free_cfg, mode)
                            ):
                                continue
                            base_q = q_free_cfg
                        else:
                            base_q = anchor_q

                        chosen_g_idx = None
                        if isinstance(task.goal, GoalSet) and len(task.goal.goals) > 1:
                            seeded = self._mode_seeded_goal_indices.get(mode, set())
                            if len(seeded) < len(task.goal.goals):
                                ordered_idx = self._ordered_goal_indices(task, mode, base_q)
                                chosen_g_idx = ordered_idx[attempt_i % len(ordered_idx)]
                                best_g = np.asarray(
                                    task.goal.goals[chosen_g_idx], dtype=float
                                ).reshape(-1)
                            else:
                                # All branches have been covered at least once; sample from
                                # GSB prior (or uniform) to preserve PC + AO on nonlinear modes.
                                best_g = np.asarray(
                                    self._sample_task_goal(task, mode), dtype=float
                                ).reshape(-1)
                            g_off = 0
                            g_pinned = {}
                            for robot in task.robots:
                                dim = self.env.robot_dims[robot]
                                g_pinned[robot] = best_g[g_off : g_off + dim]
                                g_off += dim
                        else:
                            g_pinned = pinned

                        q_seed = base_q.from_flat(base_q.state().copy())
                        for robot, values in g_pinned.items():
                            q_seed[self.env.robots.index(robot)] = values.copy()
                        q_proj = self._project_transition_seed(
                            q_seed, mode, g_pinned, constraints, next_ids=next_ids
                        )
                        if (
                            q_proj is not None
                            and not any(np.array_equal(q_proj.state(), eq) for eq in existing_qs)
                            and self._collision_free(q_proj, mode)
                            and self._incoming_transition_valid(q_proj, mode, next_ids)
                        ):
                            if chosen_g_idx is not None:
                                self._mode_seeded_goal_indices.setdefault(mode, set()).add(
                                    chosen_g_idx
                                )
                            return q_proj
                    # If this nonlinear mode already has reachable transition root(s),
                    # do not fall back to uncertified global box sampling (which can
                    # plant exterior Voronoi black holes outside confined workspaces).
                    if existing_qs:
                        return None

            sample_constraints = constraints
            if (
                constraints is not None
                and self.has_nonlinear_constraints
                and next_ids
                and self.constraint_provider.incoming_nonlinear_constraints(mode, next_ids)
            ):
                q_tpl = self.env.get_start_pos().from_flat(
                    self.env.get_start_pos().state().copy()
                )
                for robot, values in pinned.items():
                    q_tpl[self.env.robots.index(robot)] = values.copy()
                sample_constraints = self._transition_constraints_for_seed(
                    q_tpl, mode, next_ids, constraints
                )
            q = self._sample_collision_free(mode, pinned, sample_constraints)
            if q is not None and self._incoming_transition_valid(q, mode, next_ids):
                if top_g_idx is not None:
                    self._mode_seeded_goal_indices.setdefault(mode, set()).add(top_g_idx)
                return q

            failed_attempts += 1

    def _sample_goal(
        self,
        mode: Mode,
        transition_node_ids: Dict[Mode, List[int]],
        tree_order: int = 1,
    ) -> Configuration | None:
        # goal sampling
        while True:
            if self._planning_expired():
                return None
            if tree_order == -1:
                if mode.prev_mode is None or mode == self.env.start_mode:
                    return self.env.start_pos
                else:
                    transition_nodes_id = transition_node_ids[mode.prev_mode]
                    if transition_nodes_id == []:
                        return self.sample_transition_configuration(mode.prev_mode)

                    else:
                        node_id = np.random.choice(transition_nodes_id)
                        node = self.trees[mode.prev_mode].subtree.get(node_id)
                        if node is None:
                            node = self.trees[mode.prev_mode].subtree_b.get(node_id)
                        return node.state.q

            if self.operation.init_sol:
                if (
                    not self.env.is_terminal_mode(mode)
                ):
                    transitions = self.informed.generate_transitions(
                        self.modes,
                        1,
                        self.operation.path_shortcutting_interpolated,
                        max_attempts_per_sample=self.config.informed_proposal_batch_size,
                        requested_mode=mode,
                        max_samples=1,
                        project_transition=self._project_transition if self.has_path_constraints else None,
                        validate_successor=self._collision_free if self.has_nonlinear_constraints else None,
                        should_stop=self._planning_expired,
                    )
                    return transitions[0][0] if transitions else None

            q = self.sample_transition_configuration(mode)

            if q is None:
                tids = transition_node_ids.get(mode)
                if tids:
                    tid = np.random.choice(tids)
                    tr = self.trees[mode]
                    node = tr.subtree.get(tid) or tr.subtree_b.get(tid)
                    if node is not None:
                        return node.state.q
                return

            return q

            # if random.choice([0, 1]) == 0:
            #     return q

            # while True:
            #     q_noise = []
            #     for r in range(len(self.env.robots)):
            #         q_robot = q.robot_state(r)
            #         noise = np.random.normal(0, 0.1, q_robot.shape)
            #         q_noise.append(q_robot + noise)
            #     q = type(self.env.get_start_pos()).from_list(q_noise)
            #     if self.env.is_collision_free(q, mode):
            #         return q

    def _sample_uniform(self, mode: Mode):
        if getattr(self.env, "has_fast_batch_collision", False):
            buf_map = getattr(self, "_uniform_valid_buf", None)
            if buf_map is None:
                buf_map = self._uniform_valid_buf = {}
                limits = np.asarray(self.env.limits, dtype=np.float64)
                self._uniform_lo = limits[0]
                self._uniform_span = limits[1] - limits[0]
                self._uniform_dim = len(self._uniform_lo)
                self._uniform_batch_size = {}
                self._uniform_scalar_hits = {}
            buf = buf_map.get(mode)
            if buf:
                return self.env.start_pos.from_flat(buf.pop())
            mb = self.env.mode_sampling_bounds(mode)
            if mb is not None:
                lo = mb[0]
                span = mb[1] - lo
            else:
                lo = self._uniform_lo
                span = self._uniform_span
            dim = self._uniform_dim
            batch_n = self._uniform_batch_size.get(mode, 1)
            while True:
                if self._planning_expired():
                    return None
                if batch_n == 1:
                    q_arr = lo + np.random.random(dim) * span
                    q = self.env.start_pos.from_flat(q_arr)
                    self._c_free_n_total += 1
                    if self.env.is_collision_free(q, mode):
                        self._c_free_n_free += 1
                        if (
                            self._c_free_n_total >= self._C_FREE_MIN_SAMPLES
                            and self._c_free_n_total % self._C_FREE_UPDATE_EVERY == 0
                        ):
                            self._update_c_free_from_samples()
                        hits = self._uniform_scalar_hits.get(mode, 0) + 1
                        if hits >= 2:
                            self._uniform_batch_size[mode] = 8
                        else:
                            self._uniform_scalar_hits[mode] = hits
                        return q
                    if (
                        self._c_free_n_total >= self._C_FREE_MIN_SAMPLES
                        and self._c_free_n_total % self._C_FREE_UPDATE_EVERY == 0
                    ):
                        self._update_c_free_from_samples()
                    batch_n = 8
                    self._uniform_batch_size[mode] = batch_n
                    continue
                qs = lo + np.random.random((batch_n, dim)) * span
                valid = self.env.batch_is_collision_free(qs, mode)
                prev_bucket = self._c_free_n_total // self._C_FREE_UPDATE_EVERY
                self._c_free_n_total += batch_n
                idx = np.flatnonzero(valid)
                n_free = len(idx)
                self._c_free_n_free += n_free
                if (
                    self._c_free_n_total >= self._C_FREE_MIN_SAMPLES
                    and (self._c_free_n_total // self._C_FREE_UPDATE_EVERY) > prev_bucket
                ):
                    self._update_c_free_from_samples()
                if n_free > 0:
                    # Adapt batch size to the mode's acceptance rate (keep SIMD lanes full).
                    if n_free < 4 and batch_n < 256:
                        self._uniform_batch_size[mode] = min(256, batch_n * 2)
                    elif n_free >= 16 and batch_n > 8:
                        self._uniform_batch_size[mode] = max(8, batch_n // 2)
                    else:
                        self._uniform_batch_size[mode] = batch_n
                    rows = [qs[i] for i in idx]
                    chosen = rows.pop()
                    if rows:
                        buf_map[mode] = rows
                    return self.env.start_pos.from_flat(chosen)
                batch_n = min(256, batch_n * 2)
                self._uniform_batch_size[mode] = batch_n

        mb = self.env.mode_sampling_bounds(mode)
        while True:
            if mb is not None:
                lo, hi = mb
                q = self.env.start_pos.from_flat(lo + np.random.random(len(lo)) * (hi - lo))
            else:
                q = self.env.sample_config_uniform_in_limits()
            self._c_free_n_total += 1
            if self.env.is_collision_free(q, mode):
                self._c_free_n_free += 1
                if (
                    self._c_free_n_total >= self._C_FREE_MIN_SAMPLES
                    and self._c_free_n_total % self._C_FREE_UPDATE_EVERY == 0
                ):
                    self._update_c_free_from_samples()
                return q
            # self.env.show(False)

    def sample_informed(
        self,
        mode: Mode,
    ) -> Configuration | None:
        """
        Samples a collision-free configuration for the given mode using the specified sampling strategy.

        Args:
            mode (Mode): Current operational mode.

        Returns:
            Configuration: Collision-free configuration within specified limits for the robots based on the sampling strategy.
        """
        next_ids = self.mode_validation.get_valid_next_ids(mode)
        if not next_ids and not self.env.is_terminal_mode(mode):
            return

        path = self.operation.path_shortcutting_interpolated
        if (
            getattr(self.env, "has_fast_batch_collision", False)
            and not self.has_path_constraints
        ):
            if getattr(self, "_inf_buf_path", None) is not path:
                self._inf_buf_path = path
                self._inf_buf = {}
                self._inf_path_hits = {}
            buf = self._inf_buf.get(mode)
            if buf:
                return buf.pop()
            seen = self._inf_path_hits.get(mode, 0) + 1
            self._inf_path_hits[mode] = seen
            if seen > 2:
                # Incumbent path has stabilized: refill with a small multi-sample
                # batch so SIMD batch_valid amortizes informed collision checks.
                orig_pbs = self.informed.proposal_batch_size
                prop_batch = max(16, int(self.config.informed_proposal_batch_size))
                self.informed.proposal_batch_size = prop_batch
                try:
                    states = self.informed.generate_samples(
                        self.modes,
                        4,
                        path,
                        max_attempts_per_sample=prop_batch,
                        requested_mode=mode,
                        max_samples=8,
                        project_candidate=None,
                        should_stop=self._planning_expired,
                    )
                finally:
                    self.informed.proposal_batch_size = orig_pbs
                if not states:
                    return None
                qs = [s.q for s in states]
                chosen = qs.pop()
                if qs:
                    self._inf_buf[mode] = qs
                return chosen

        states = self.informed.generate_samples(
            self.modes,
            1,
            path,
            max_attempts_per_sample=self.config.informed_proposal_batch_size,
            requested_mode=mode,
            max_samples=1,
            project_candidate=self._project_configuration if self.has_path_constraints else None,
            should_stop=self._planning_expired,
        )
        return states[0].q if states else None

    def get_termination_modes(self) -> List[Mode]:
        """
        Retrieves a list of modes that are considered terminal based on the environment's criteria.

        Args:
            None

        Returns:
            List[Mode]:List containing all terminal modes."""

        termination_modes = []
        for mode in self.modes:
            if self.env.is_terminal_mode(mode):
                termination_modes.append(mode)
        return termination_modes

    def nearest(
        self, mode: Mode, q_rand: Configuration, tree: str = ""
    ) -> Tuple[Node, float, NDArray, int]:
        """
        Retrieves nearest node to a configuration in the specified subree for a given mode.

        Args:
            mode (Mode): Current operational mode.
            q_rand (Configuration): Random configuration for which the nearest node is sought.
            tree (str): Identifier of subtree in which the nearest node is searched for
        Returns:
            Tuple:
                - Node: Nearest node.
                - float: Distance from q_rand to nearest node.
                - NDArray: Array of distances from q_rand to all nodes in the specified subtree.
                - int: Index of the nearest node in the distance array.
        """

        set_dists = batch_config_dist(
            q_rand,
            self.trees[mode].get_batch_subtree(tree),
            self.config.distance_metric,
        )
        idx = np.argmin(set_dists)
        node_id = self.trees[mode].get_node_ids_subtree(tree)[idx]
        # print([float(set_dists[idx])])
        return self.trees[mode].get_node(node_id, tree), set_dists[idx], set_dists, idx

    def steer(
        self,
        mode: Mode,
        n_nearest: Node,
        q_rand: Configuration,
        dist: NDArray,
        i: int = 1,
    ) -> Optional[State]:
        """
        Steers from the nearest node toward the target configuration by taking an incremental step.

        Args:
            mode (Mode): Current operational mode.
            n_nearest (Node): Nearest node from which steering begins.
            q_rand (Configuration): Target random configuration for steering.
            dist (NDArray): Distance between the nearest node and q_rand.
            i (int): Step index for incremental movement.

        Returns:
            State: New obtained state by steering from n_nearest towards q_rand (i.e. q_rand, if within the allowed step size; otherwise, advances by one incremental step).
        """

        if np.equal(n_nearest.state.q.state(), q_rand.state()).all():
            return None
        q_nearest_cfg = n_nearest.state.q
        q_nearest = q_nearest_cfg.state()
        direction = q_rand.q - q_nearest
        active = self.constraint_provider.for_mode(mode) if self.has_path_constraints else None
        has_nonlinear = active is not None and active.has_nonlinear
        if has_nonlinear and i == 1 and self.config.nl_max_steer_step_size > (self.config.nl_steer_step_size or 0.0) > 0:
            d = (float(np.asarray(dist).item()) if self.config.distance_metric == "max_euclidean"
                 else float(batch_config_dist(q_nearest_cfg, [q_rand], metric="max_euclidean")[0]))
            min_step = self.config.nl_steer_step_size
            step = min(self.config.nl_max_steer_step_size, d)
            while True:
                q_try = q_rand.q if step >= d - 1e-12 else q_nearest + direction * (step / d)
                q_projected = active.project(
                    q_nearest_cfg.from_flat(q_try), nonlinear_method=self.config.nl_projection
                )
                if q_projected is not None and not np.array_equal(q_projected.state(), q_nearest):
                    if active.edge_satisfied(
                        q_nearest_cfg, q_projected,
                        should_stop=self._planning_expired, endpoints_checked=True,
                    ):
                        self._last_certified_nl_edge = (mode, q_nearest_cfg, q_projected)
                        return State(q_projected, mode)
                if step <= min_step + 1e-12 or self._planning_expired():
                    return None
                step = max(min_step, 0.5 * step)

        step_size = (self.config.nl_steer_step_size if has_nonlinear else 0) or self.config.steer_step_size
        if step_size or self.config.steering_policy == "legacy":
            if self.config.distance_metric != "max_euclidean":
                dist = batch_config_dist(
                    n_nearest.state.q, [q_rand], metric="max_euclidean"
                )
            N = float(np.asarray(dist).item()) / (step_size or self.eta)
        elif self.config.steering_policy == "robot_l1":
            N = max_robot_l1_displacement(
                direction, n_nearest.state.q._array_slice
            ) / self.config.steer_l1_step
        else:
            N = max_robot_rms_displacement(
                direction, n_nearest.state.q._array_slice
            ) / self.config.steer_rms_step

        if N <= 1 or int(N) == i - 1:  # for bidirectional or drrt
            q_new = q_rand.q
        else:
            q_new = q_nearest + (direction * (i / N))
        state_new = State(self.env.get_start_pos().from_flat(q_new), mode)
        if has_nonlinear:
            q_projected = active.project(state_new.q, nonlinear_method=self.config.nl_projection)
            if q_projected is None or np.array_equal(q_projected.state(), q_nearest):
                return None
            state_new = State(q_projected, mode)
        return state_new

    def connection_radius(self, mode: Mode) -> float:
        """Cap nonlinear neighbor searches and direct connections independently of steering."""
        radius = self.config.nl_connection_radius
        if radius and self.constraint_provider.for_mode(mode).has_nonlinear:
            return min(self.max_connection_radius, radius)
        return self.max_connection_radius

    def near(
        self,
        mode: Mode,
        n_new: Node,
        n_nearest_idx: int,
        set_dists: NDArray = None,
        tree: str = "",
        local_rewiring: bool = False,
    ) -> Tuple[NDArray, NDArray, NDArray]:
        """
        Retrieves neighbors of a node within a calculated radius for the given mode.

        Args:
            mode (Mode):  Current operational mode.
            n_new (Node): New node for which neighbors are being identified.
            n_nearest_idx (int): Index of the nearest node to n_new.
            set_dists (Optional[NDArray]): Precomputed distances from n_new to all nodes in the specified subtree.
            tree (str): Identifier of subtree in which the nearest node is searched for
            local_rewiring (bool): Use nonlinear steering scale when the radius is automatic.

        Returns:
            Tuple:
                - NDArray: Batch of neighbors near n_new.
                - NDArray: Corresponding cost values of these nodes.
                - NDArray: Corresponding IDs of these nodes.
        """

        batch_subtree = self.trees[mode].get_batch_subtree(tree)
        if set_dists is None:
            set_dists = batch_config_dist(
                n_new.state.q, batch_subtree, self.config.distance_metric
            )
        vertices = self.trees[mode].get_number_of_nodes_in_tree()
        radius_cap = self.connection_radius(mode)
        # Dense shortcut paths use the local scale also in their unconstrained modes.
        if (
            local_rewiring
            and not self.config.max_connection_radius
            and not self.config.nl_connection_radius
            and self.config.nl_steer_step_size
            and self.has_nonlinear_constraints
        ):
            radius_cap = min(radius_cap, self.config.nl_steer_step_size)
        r = np.minimum(
            self.gamma_rrtstar * (np.log(vertices) / vertices) ** (1 / self.d),
            radius_cap,
        )
        indices = find_nearest_indices(set_dists, r)  # indices of batch_subtree
        if np.size(n_nearest_idx) and n_nearest_idx not in indices:
            indices = np.insert(indices, 0, n_nearest_idx)

        node_indices = self.trees[mode].get_node_ids_subtree(tree)[indices]
        n_near_costs = self.operation.costs[node_indices]
        N_near_batch = batch_subtree[indices]
        return N_near_batch, n_near_costs, node_indices

    def _extract_robot_single_goal(self, task, robot: str) -> Optional[NDArray]:
        if not isinstance(task.goal, SingleGoal) or robot not in task.robots:
            return None
        g = np.asarray(task.goal.goal, dtype=float).reshape(-1)
        off = 0
        for r in task.robots:
            dim = self.env.robot_dims[r]
            if r == robot:
                return g[off : off + dim]
            off += dim
        return None

    def _mode_lb_spec(self, mode: Mode):
        cache = getattr(self, "_mode_lb_cache", None)
        if cache is None:
            cache = self._mode_lb_cache = {}
        key = (tuple(mode.task_ids), mode.additional_hash_info)
        if key in cache:
            return cache[key]
        geom = getattr(self.env.cost, "joint_norm_geometry", None)
        if geom is None or not hasattr(self.env, "tasks"):
            cache[key] = None
            return None
        slices = self.env.get_start_pos()._array_slice
        is_euclid = geom.metric == "euclidean"

        def _dist(a, b, sc=None):
            diff = a - b
            if sc is not None:
                diff = diff * sc
            return float(np.linalg.norm(diff)) if is_euclid else float(np.max(np.abs(diff)))

        full_scales = (
            self.env.cost.scale_vector(len(self.env.get_start_pos().state()))
            if getattr(geom, "joint_scales", None) is not None
            else None
        )
        seq = getattr(self.env, "sequence", None)
        term_ids = getattr(self.env, "_terminal_task_ids", None)
        gsb = self.goal_set_bounds if self.config.goal_set_lb_pruning else None
        specs = []
        gs_specs = []
        for r_idx, robot in enumerate(self.env.robots):
            tid = mode.task_ids[r_idx]
            s_i, e_i = slices[r_idx]
            sc_r = full_scales[s_i:e_i] if full_scales is not None else None
            if gsb is not None and tid in gsb.robot_bwd_dp[r_idx]:
                g2d, tails = gsb.robot_bwd_dp[r_idx][tid]
                task_goal = self.env.tasks[tid].goal
                if isinstance(task_goal, ConditionalGoal):
                    mj = task_goal.matched_index(mode)
                    if mj is not None and mj < g2d.shape[0]:
                        specs.append((s_i, e_i, g2d[mj], float(tails[mj]), sc_r))
                    else:
                        gs_specs.append((s_i, e_i, g2d, tails, sc_r))
                elif g2d.shape[0] == 1:
                    specs.append((s_i, e_i, g2d[0], float(tails[0]), sc_r))
                else:
                    gs_specs.append((s_i, e_i, g2d, tails, sc_r))
                continue
            g_cur = self._extract_robot_single_goal(self.env.tasks[tid], robot)
            if g_cur is None:
                continue
            tail = 0.0
            if seq is not None and seq.count(tid) == 1:
                pos = seq.index(tid)
                prev_g = g_cur
                for next_tid in seq[pos + 1 :]:
                    next_g = self._extract_robot_single_goal(self.env.tasks[next_tid], robot)
                    if next_g is not None:
                        tail += _dist(prev_g, next_g, sc_r)
                        prev_g = next_g
            elif term_ids is not None and tid != term_ids[r_idx]:
                g_term = self._extract_robot_single_goal(self.env.tasks[term_ids[r_idx]], robot)
                if g_term is not None:
                    tail = _dist(g_cur, g_term, sc_r)
            specs.append((s_i, e_i, g_cur, tail, sc_r))
        entry = (geom, tuple(specs), tuple(gs_specs)) if (specs or gs_specs) else None
        cache[key] = entry
        return entry

    def _remaining_cost_lb_batch(self, qs_2d: NDArray, mode: Mode) -> Optional[NDArray]:
        entry = self._mode_lb_spec(mode)
        if entry is None:
            return None
        geom, specs, gs_specs = entry
        m = qs_2d.shape[0]
        is_euclid = geom.metric == "euclidean"
        is_max = geom.reduction == "max"
        sum_l = np.zeros(m, dtype=float)
        max_l = np.zeros(m, dtype=float) if is_max else None
        for s_i, e_i, g_cur, tail, sc_r in specs:
            diff = qs_2d[:, s_i:e_i] - g_cur
            if sc_r is not None:
                diff = diff * sc_r
            if is_euclid:
                d = np.sqrt(np.einsum("ij,ij->i", diff, diff))
            else:
                d = np.max(np.abs(diff), axis=1)
            lr = d + tail
            sum_l += lr
            if is_max:
                np.maximum(max_l, lr, out=max_l)
        for s_i, e_i, g2d, tails, sc_r in gs_specs:
            diff = qs_2d[:, None, s_i:e_i] - g2d[None, :, :]
            if sc_r is not None:
                diff = diff * sc_r[None, None, :]
            if is_euclid:
                d_mat = np.sqrt(np.einsum("mkd,mkd->mk", diff, diff))
            else:
                d_mat = np.max(np.abs(diff), axis=2)
            lr = np.min(d_mat + tails[None, :], axis=1)
            sum_l += lr
            if is_max:
                np.maximum(max_l, lr, out=max_l)
        if is_max:
            return max_l + geom.sum_weight * sum_l
        return sum_l

    def find_parent(
        self,
        mode: Mode,
        node_indices: NDArray,
        n_new: Node,
        n_nearest: Node,
        batch_cost: NDArray,
        n_near_costs: NDArray,
        cost_bound: Optional[float] = None,
    ) -> Optional[Tuple[Node, float]]:
        """Find a parent and edge cost without modifying the tree.

        The edge from n_nearest must already be valid. An optional cost bound
        restricts the search to strictly improving connections.
        """
        c_new_tensor = n_near_costs + batch_cost
        matches = np.where(node_indices == n_nearest.id)[0]
        if len(matches) > 0:
            idx = matches[0]
            edge_nearest = batch_cost[idx]
            c_min = c_new_tensor[idx]
        else:
            edge_nearest = self.env.cost.edge_cost(n_new.state.q, n_nearest.state.q)
            c_min = n_nearest.cost + edge_nearest
        connection = (n_nearest, edge_nearest)
        if cost_bound is not None:
            if c_min >= cost_bound:
                connection = None
            c_min = min(c_min, cost_bound)
        if self.config.prune_rewiring:
            c_best = self.operation.cost
            if np.isfinite(c_best):
                h_arr = self._remaining_cost_lb_batch(n_new.state.q.state()[None, :], mode)
                h_new = float(h_arr[0]) if h_arr is not None else 0.0
                eff_bound = min(c_min, c_best - h_new)
            else:
                eff_bound = c_min
            valid_mask = c_new_tensor < (eff_bound - 1e-5)
        else:
            valid_mask = c_new_tensor < c_min
        if np.any(valid_mask):
            sorted_indices = np.where(valid_mask)[0][
                np.argsort(c_new_tensor[valid_mask])
            ]
            for idx in sorted_indices:
                if self._planning_expired():
                    break
                node = self.trees[mode].subtree.get(node_indices[idx].item())
                if self._check_edge_cf(node.state.q, n_new.state.q, mode):
                    return node, batch_cost[idx]
        return connection

    def _set_parent(self, node: Node, parent: Node, edge_cost: float) -> None:
        """Connect a node and propagate its cost to descendants."""
        if node.parent is not None:
            node.parent.children = [
                child for child in node.parent.children if child.id != node.id
            ]
        node.parent = parent
        node.cost_to_parent = edge_cost
        parent.children.append(node)
        self.operation.costs = self.trees[node.state.mode].ensure_capacity(
            self.operation.costs, node.id
        )
        node.cost = parent.cost + edge_cost
        if node.children:
            self.update_cost(node.state.mode, node)

    def rewire(
        self,
        mode: Mode,
        node_indices: NDArray,
        n_new: Node,
        batch_cost: NDArray,
        n_near_costs: NDArray,
        tree: str = "",
        near_batch: Optional[NDArray] = None,
    ) -> bool:
        """
        Rewires neighboring nodes by updating their parent connection to n_new if a lower-cost path is established.

        Args:
            mode (Mode): Current operational mode.
            node_indices (NDArray): Array of IDs representing candidate neighboring nodes.
            n_new (Node): New node as potential parent for neighboring nodes.
            batch_cost (NDArray): Costs associated from n_new to all candidate neighboring nodes.
            n_near_costs (NDArray): Cost values for all candidate neighboring nodes.

        Returns:
            bool: True if any neighbor's parent connection is updated to n_new; otherwise, False.
        """

        rewired = False
        prune = getattr(getattr(self, "config", None), "prune_rewiring", False)
        if prune:
            c_best = self.operation.cost
            if np.isfinite(c_best):
                if n_new.cost >= c_best:
                    return False
                h_new_arr = self._remaining_cost_lb_batch(n_new.state.q.state()[None, :], mode)
                if h_new_arr is not None and n_new.cost + float(h_new_arr[0]) >= c_best:
                    return False
        c_potential_tensor = n_new.cost + batch_cost

        if prune:
            improvement_mask = c_potential_tensor < (n_near_costs - 1e-4)
            c_best = self.operation.cost
            if np.isfinite(c_best) and np.any(improvement_mask):
                cand_idx = np.nonzero(improvement_mask)[0]
                if near_batch is not None:
                    cand_qs = near_batch[cand_idx]
                else:
                    cand_qs = np.vstack([
                        self.trees[mode].get_node(node_indices[k].item(), tree).state.q.state()
                        for k in cand_idx
                    ])
                h_cand = self._remaining_cost_lb_batch(cand_qs, mode)
                if h_cand is not None:
                    keep = (c_potential_tensor[cand_idx] + h_cand) < c_best
                    improvement_mask[cand_idx[~keep]] = False
                else:
                    improvement_mask &= c_potential_tensor < c_best
        else:
            improvement_mask = c_potential_tensor < n_near_costs

        if np.any(improvement_mask):
            expired = getattr(self, "_planning_expired", None)
            update_cost = getattr(self, "update_cost", None)
            improved_indices = np.nonzero(improvement_mask)[0]
            if len(improved_indices) > 1:
                improved_indices = improved_indices[
                    np.argsort(n_near_costs[improved_indices])
                ]

            for idx in improved_indices:
                if expired is not None and expired():
                    break
                n_near = self.trees[mode].get_node(node_indices[idx].item(), tree)
                if (
                    n_near is n_new.parent
                    or n_near.cost == np.inf
                    or n_near.id == n_new.id
                    or c_potential_tensor[idx] >= n_near.cost
                ):
                    continue
                if (
                    n_new.state.mode == n_near.state.mode
                    or n_new.state.mode == n_near.state.mode.prev_mode
                ):
                    # Transition nodes are shared with the successor tree but
                    # retain their incoming mode. Rewiring two such roots is
                    # motion before the switch, not after it (e.g. the object
                    # is still held). The child determines the edge's mode.
                    if self._check_edge_cf(
                        n_new.state.q, n_near.state.q, n_near.state.mode
                    ):
                        if n_near.parent is not None:
                            n_near.parent.children = [
                                child for child in n_near.parent.children if child is not n_near
                            ]
                        n_near.parent = n_new
                        n_new.children.append(n_near)

                        n_near.cost = c_potential_tensor[idx]
                        n_near.cost_to_parent = batch_cost[idx]
                        if n_near.children:
                            if update_cost is not None:
                                update_cost(mode, n_near)
                            rewired = True
        return rewired

    def update_results_tracking(self, cost: float, path: List[State]) -> None:
        """
        Updates the tracking of costs, times, and all explored paths if the path ends in a terminal mode.

        Args:
            cost (float): The cost of the path.
            path (List[State]): The path as a list of states.

        Returns:
            None: This method does not return any value.
        """
        if path == []:
            return
        if not self.env.is_terminal_mode(path[-1].mode):
            return
        t_elapsed = getattr(self, "_elapsed_prior_s", 0.0) + (
            time.time() - getattr(self, "_call_start_time", self.start_time)
        )
        self.costs.append(cost)
        self.times.append(t_elapsed)
        self.all_paths.append(path)
        if self.goal_set_focus is not None:
            self.goal_set_focus.on_new_incumbent(path)

        modes = []
        for s in path:
            if len(modes) == 0 or s.mode.task_ids != modes[-1]:
                modes.append(s.mode.task_ids)

        print(f"New cost: {cost} at time {t_elapsed}")
        print("Modes: ", modes)

    def generate_path(
        self, mode: Mode, n: Node, shortcutting_bool: bool = True
    ) -> None:
        """
        Sets path from the specified node back to the root by following parent links, with optional shortcutting.

        Args:
            mode (Mode): Current operational Mode.
            n (Node): Starting node from which the path is generated.
            shortcutting_bool (bool): If True, applies shortcutting to the generated path.

        Returns:
            None: This method does not return any value.
        """

        path_nodes, path, path_modes, path_shortcutting = [], [], [], []
        while n:
            path_nodes.append(n)
            path_modes.append(n.state.mode.task_ids)
            path.append(n.state)
            # if shortcutting_bool:
            path_shortcutting.append(n.state)
            if n.parent is not None and n.parent.state.mode != n.state.mode:
                new_state = State(n.parent.state.q, n.state.mode)
                path_shortcutting.append(new_state)
            n = n.parent
        path_in_order = path[::-1]
        self.operation.path_modes = path_modes[::-1]
        self.operation.path = path_in_order
        self.operation.path_nodes = path_nodes[::-1]
        self.operation.cost = self.operation.path_nodes[-1].cost
        self.update_results_tracking(self.operation.cost, self.operation.path)
        self.operation.path_shortcutting = path_shortcutting[
            ::-1
        ]  # includes transiiton node twice
        self.operation.path_shortcutting_interpolated = (
            interpolate_path(self.operation.path_shortcutting)
        )
        if (
            (
                self.operation.init_sol
                or self.config.apply_long_horizon
                and self.long_horizon.reached_horizon
            )
            and self.config.shortcutting
            and shortcutting_bool
        ):
            if self.shortcut_allocator is not None:
                self.shortcut_allocator.tree_improved()
                return
            # print(f"-- M", mode.task_ids, "Cost: ", self.operation.cost.item())
            shortcut_path_, result = robot_mode_shortcut(
                self.env,
                self.operation.path_shortcutting,
                100,
                run_choice=self.config.shortcutting_run_choice,
                nonlinear_projection=self.config.nl_projection,
                should_stop=self._planning_expired,
                interpolation_resolution=((self.config.nl_steer_step_size or 0.05)
                                          if self.has_nonlinear_constraints else 0.5),
                resolution=self.env.collision_resolution,
                tolerance=self.env.collision_tolerance,
            )
            if self.config.remove_redundant_nodes:
                # print(np.sum(self.env.batch_config_cost(shortcut_path[:-1], shortcut_path[1:])))
                shortcut_path = remove_interpolated_nodes(
                    shortcut_path_
                )
            else:
                shortcut_path = shortcut_path_
                # print(np.sum(self.env.batch_config_cost(shortcut_path[:-1], shortcut_path[1:])))
            # import matplotlib.pyplot as plt
            # fig, axes = plt.subplots(3, 2, figsize=(12, 15))

            # samples = [sample.q.state()[3:5] for sample in shortcut_path]
            # axes[1, 0].scatter([s[0] for s in samples], [s[1] for s in samples])
            # axes[1, 0].set_title('Agent 2')

            # samples = [sample.q.state()[:2] for sample in shortcut_path]
            # axes[0, 0].scatter([s[0] for s in samples], [s[1] for s in samples])
            # axes[0, 0].set_title('Agent 1')

            # samples = [sample.q.state()[3:5] for sample in shortcut_path_]
            # axes[1, 1].scatter([s[0] for s in samples], [s[1] for s in samples])
            # axes[1, 1].set_title('Agent 2')

            # samples = [sample.q.state()[:2] for sample in shortcut_path_]
            # axes[0, 1].scatter([s[0] for s in samples], [s[1] for s in samples])
            # axes[0, 1].set_title('Agent 1')

            # samples = [sample.q.state()[5:] for sample in shortcut_path]
            # axes[2, 1].scatter([s[0] for s in samples], [s[1] for s in samples])
            # axes[2, 1].set_title('Agent 3')

            # samples = [sample.q.state()[5:] for sample in shortcut_path_]
            # axes[2, 0].scatter([s[0] for s in samples], [s[1] for s in samples])
            # axes[2, 0].set_title('Agent 3')

            # # Adjust layout and display the plots
            # plt.tight_layout()
            # plt.show()
            # batch_cost = self.env.batch_config_cost(shortcut_path[:-1], shortcut_path[1:])
            # shortcut_path_costs = cumulative_sum(batch_cost)
            # shortcut_path_costs = np.insert(shortcut_path_costs, 0, 0.0)
            if result[0][-1] < self.operation.cost:
                self.update_results_tracking(result[0][-1], shortcut_path)
                self.tree_extension(shortcut_path)

            if (
                self.config.apply_long_horizon
                and not self.long_horizon.reached_terminal_mode
            ):
                self.long_horizon.reset()
                self.operation.cost = np.inf

    def random_mode(self) -> Mode:
        """
        Randomly selects a mode based on the current mode sampling strategy.

        Args:
            None

        Returns:
            Mode: Sampled mode based on the mode sampling strategy.
        """

        mode_sampling_type = self.config.init_mode_sampling_type
        if self.operation.init_sol:
            mode_sampling_type = "uniform_reached"

        num_modes = len(self.modes)
        if num_modes == 1:
            return random.choice(self.modes)
        # if self.operation.task_sequence == [] and self.config.mode_sampling != 0:
        # elif self.operation.init_sol and mode_sampling_type != "weighted":
        #     p = [1 / num_modes] * num_modes

        elif mode_sampling_type == "uniform_reached":# is None:
            # equally (= mode uniformly)
            return random.choice(self.modes)

        elif mode_sampling_type == "greedy": # 1:
            # greedy (only latest mode is selected until initial paths are found and then it continues with equally)
            probability = [0] * (num_modes)
            probability[-1] = 1

            p = probability

        elif mode_sampling_type == "weighted": #0:
            # Uniformly
            total_nodes = sum(
                self.trees[mode].get_number_of_nodes_in_tree() for mode in self.modes
            )
            # Calculate probabilities inversely proportional to node counts
            inverse_probabilities = [
                1 - (len(self.trees[mode].subtree) / total_nodes) for mode in self.modes
            ]
            # Normalize the probabilities to sum to 1
            total_inverse = sum(inverse_probabilities)
            p = [inv_prob / total_inverse for inv_prob in inverse_probabilities]

        elif mode_sampling_type == "frontier":
            cache_key = (Mode.graph_version, num_modes, self.modes[-1].id)
            if getattr(self, "_frontier_cache_key", None) != cache_key:
                reached_modes = set(self.modes)
                frontier_list = []
                non_frontier_list = []
                for m in self.modes:
                    if any(s in reached_modes for s in m.next_modes):
                        non_frontier_list.append(m)
                    else:
                        frontier_list.append(m)
                if len(frontier_list) > 1:
                    depths = []
                    for m in frontier_list:
                        d = 0
                        cur = m
                        while cur.prev_mode is not None:
                            d += 1
                            cur = cur.prev_mode
                        depths.append(d)
                    max_d = max(depths)
                    deepest_frontier = [
                        m for m, d in zip(frontier_list, depths) if d == max_d
                    ]
                    shallow_frontier = [
                        m for m, d in zip(frontier_list, depths) if d < max_d
                    ]
                else:
                    deepest_frontier = frontier_list
                    shallow_frontier = []
                self._frontier_cache_key = cache_key
                self._frontier_list = frontier_list
                self._deepest_frontier = deepest_frontier
                self._shallow_frontier = shallow_frontier
                self._non_frontier_list = non_frontier_list
            else:
                frontier_list = self._frontier_list
                deepest_frontier = self._deepest_frontier
                shallow_frontier = self._shallow_frontier
                non_frontier_list = self._non_frontier_list

            # Adaptive frontier back-off for multi-IK dead-end entries: if a deepest
            # frontier mode stalls (unconnected after >=120 nodes) and its parent mode
            # has an active GoalSet with untried branches, allocate 35% of samples back
            # to the parent mode and seed an untried branch so an alternate, manifold-
            # connected entry root can be discovered.
            if deepest_frontier and hasattr(self, "_add_transition_seed"):
                for mf in deepest_frontier:
                    tr_f = self.trees.get(mf)
                    pm = mf.prev_mode
                    if (
                        tr_f is None
                        or tr_f.connected
                        or pm is None
                        or pm not in self.trees
                    ):
                        continue
                    n_f = len(tr_f.subtree) if getattr(tr_f, "order", 1) == 1 else len(tr_f.subtree_b)
                    thresh = self._stalled_backoff_threshold.get(mf, 120)
                    if n_f >= 120:
                        next_c = self.env.get_valid_next_task_combinations(pm)
                        if len(next_c) == 1:
                            t_p = self.env.get_active_task(pm, next_c[0])
                            if isinstance(t_p.goal, GoalSet) and len(t_p.goal.goals) > 1:
                                if n_f >= thresh:
                                    self._stalled_backoff_threshold[mf] = n_f + 120
                                    seeded_p = self._mode_seeded_goal_indices.get(pm, set())
                                    if len(seeded_p) < len(t_p.goal.goals):
                                        self._add_transition_seed(pm)
                                if random.random() < 0.35:
                                    return pm

            p_frontier = self.config.frontier_mode_sampling_probability
            if not non_frontier_list or (frontier_list and random.random() < p_frontier):
                # Prefer the deepest frontier branch while keeping strictly positive
                # probability on shallower frontier branches (preserving PC).
                if shallow_frontier and random.random() < 0.15:
                    return random.choice(shallow_frontier)
                return random.choice(deepest_frontier)

            # Non-frontier branch (probability 1 - p_frontier): inversely weighted by subtree size
            total_nodes = sum(
                self.trees[m].get_number_of_nodes_in_tree() for m in self.modes
            )
            if total_nodes <= 0:
                return random.choice(non_frontier_list)
            weights = [
                max(0.0, 1.0 - (len(self.trees[m].subtree) / total_nodes))
                for m in non_frontier_list
            ]
            if sum(weights) <= 0.0:
                return random.choice(non_frontier_list)
            return random.choices(non_frontier_list, weights=weights, k=1)[0]

        # print(len(self.modes), sum(p))

        # return np.random.choice(self.modes, p = p)
        return random.choices(self.modes, weights=p, k=1)[0]

    def sample_state(self, mode: Mode | None = None) -> State | None:
        """Select a mode if needed, then sample a configuration in its tree."""
        if self.shortcut_allocator is not None and self.operation.init_sol:
            self.shortcut_allocator.resume()
        if mode is None and self.goal_set_focus is not None:
            focus_st = self.goal_set_focus.maybe_sample_focus_state()
            if focus_st is not None:
                return focus_st
        if mode is None:
            mode = self.random_mode()
        q = self._sample_config_fn(mode)
        return State(q, mode) if q is not None else None

    def sample_configuration(self, mode: Mode) -> Configuration | None:
        """
        Samples a node configuration from the manifold based on various probabilistic strategies.

        Args:
            mode (Mode): Current operational mode.

        Returns:
            Configuration: Configuration obtained by a sampling strategy based on preset probabilities and operational conditions.
        """
        if np.random.uniform(0, 1) < self.config.p_goal:
            return self._sample_goal(
                mode, self.transition_node_ids, self.trees[mode].order
            )

        if self.config.informed_sampling and self.operation.init_sol:
            return self.sample_informed(mode)

        if self.has_path_constraints and self.constraint_provider.for_mode(mode).constraints:
            return self._sample_collision_free(mode)
        sampler = self.collision_free_sampler.selected_sampler_name(mode)
        if sampler in ("gibbs", "per_robot"):
            return self.collision_free_sampler.sample(mode)
        return self._sample_uniform(mode)

    def _timed_sample_configuration(self, mode: Mode) -> Configuration | None:
        _t0 = time.perf_counter()
        result = self.sample_configuration(mode)
        self._sampling_time += time.perf_counter() - _t0
        return result

    def _timed_sample_transition_configuration(self, mode: Mode) -> Configuration | None:
        _t0 = time.perf_counter()
        result = self.sample_transition_configuration(mode)
        self._sampling_time += time.perf_counter() - _t0
        return result

    def find_lb_transition_node(self, shortcutting_bool: bool = True) -> None:
        """
        Searches lower-bound transition node and generates its corresponding path if a valid candidate is found.

        Args:
            shortcutting_bool (bool): Flag to either apply shortcutting or not

        Returns:
            None: This method does not return any value.
        """

        if (
            self.operation.init_sol
            or self.config.apply_long_horizon
            and self.long_horizon.reached_horizon
        ):
            modes = self.get_termination_modes()
            if (
                self.config.apply_long_horizon
                and self.long_horizon.reached_horizon
                and not self.operation.init_sol
            ):
                modes = [self.long_horizon.terminal_mode]
            result, mode = self.get_lb_transition_node_id(modes)
            if not result:
                return
            valid_mask = result[0] < self.operation.cost
            if valid_mask.any():
                lb_transition_node = self.get_transition_node(mode, result[1])
                self.generate_path(
                    mode, lb_transition_node, shortcutting_bool=shortcutting_bool
                )

    def tree_extension(self, discretized_path: List[State]) -> None:
        """
        Reinserts a path, reusing exact same-mode nodes and retaining rewiring.

        Args:
            discretized_path (List[State]):Sequence of states forming the discretized path.

        Returns:
            None: This method does not return any value.
        """
        if not discretized_path:
            return
        mode = discretized_path[0].mode
        parent = self.operation.path_nodes[0]
        for i in range(1, len(discretized_path)):
            state = discretized_path[i]

            tree = self.trees[state.mode]
            existing_node = tree.find_node(state)
            node = existing_node if existing_node is not None else Node(state, self.operation)
            if mode != state.mode:
                self.convert_node_to_transition_node(
                    parent.state.mode, parent, local_rewiring=True
                )

            edge_c = self.env.cost.edge_cost(state.q, parent.state.q)
            if existing_node is not None and parent.cost + edge_c >= existing_node.cost - 1e-12:
                parent = existing_node
                mode = existing_node.state.mode
                continue

            index = np.where(tree.get_node_ids_subtree() == parent.id)
            N_near_batch, n_near_costs, node_indices = self.near(
                state.mode, node, index, local_rewiring=True
            )
            batch_cost = self.env.cost.batch_edge_cost(state.q, N_near_batch)
            if existing_node is None and mode != state.mode:
                connection = (parent, edge_c)
            else:
                connection = self.find_parent(
                    state.mode,
                    node_indices,
                    node,
                    parent,
                    batch_cost,
                    n_near_costs,
                    cost_bound=existing_node.cost if existing_node is not None else None,
                )
            if connection is not None:
                self._set_parent(node, *connection)

            target = "" if tree.order == 1 else "B"
            if node.id not in (tree.subtree if target == "" else tree.subtree_b):
                tree.add_node(node, target)
            if self.rewire(
                state.mode, node_indices, node, batch_cost, self.operation.costs[node_indices],
                near_batch=N_near_batch,
            ):
                self.update_cost(state.mode, node)
            parent = node

            mode = node.state.mode

        self.convert_node_to_transition_node(mode, parent, local_rewiring=True)
        self.find_lb_transition_node(shortcutting_bool=False)
        # import matplotlib.pyplot as plt
        # fig, axes = plt.subplots(3, 2, figsize=(12, 15))

        # samples = [sample.q.state()[3:5] for sample in discretized_path]
        # axes[1, 0].scatter([s[0] for s in samples], [s[1] for s in samples])
        # axes[1, 0].set_title('Agent 2')

        # samples = [sample.q.state()[:2] for sample in discretized_path]
        # axes[0, 0].scatter([s[0] for s in samples], [s[1] for s in samples])
        # axes[0, 0].set_title('Agent 1')

        # # samples = [sample.q.state()[5:] for sample in discretized_path]
        # # axes[2, 0].scatter([s[0] for s in samples], [s[1] for s in samples])
        # # axes[2, 0].set_title('Agent 3')

        # samples = [sample.q.state()[3:5] for sample in self.operation.path]
        # axes[1, 1].scatter([s[0] for s in samples], [s[1] for s in samples])
        # axes[1, 1].set_title('Agent 2')

        # samples = [sample.q.state()[:2] for sample in self.operation.path]
        # axes[0, 1].scatter([s[0] for s in samples], [s[1] for s in samples])
        # axes[0, 1].set_title('Agent 1')

        # # samples = [sample.q.state()[5:] for sample in self.operation.path]
        # # axes[2, 1].scatter([s[0] for s in samples], [s[1] for s in samples])
        # # axes[2, 1].set_title('Agent 3')

        # # Adjust layout and display the plots
        # plt.tight_layout()
        # plt.show()
        print("final new cost:", self.operation.cost)

        # self.GeneratePath(active_mode, node, shortcutting_bool=False)

    @abstractmethod
    def update_cost(self, mode: Mode, n: Node) -> None:
        """
        Updates cost for a given node and all its descendants by propagating the cost change down the tree.

        Args:
            mode (Mode): The current operational mode.
            n (Node): Root node from which the cost update begins.

        Returns:
            None: This method does not return any value.
        """
        pass

    @abstractmethod
    def initialize_planner(self) -> None:
        """
        Initializes planner by setting parameters, creating the initial mode, and adding start node.

        Args:
            None

        Returns:
            None: None: This method does not return any value.
        """
        pass

    @abstractmethod
    def manage_transition(self, mode: Mode, n_new: Node) -> None:
        """
        Checks if new node qualifies as a transition or termination node.
        If it does, node is converted into transition node, mode is updated accordingly,
        and a new path is generated if node is the lower-bound transition node.

        Args:
            mode (Mode): The current operational mode.
            n_new (Node): The newly added node to evaluate for triggering a transition or termination.

        Returns:
            None: This method does not return any value.
        """
        pass

    @abstractmethod
    def save_tree_data(self) -> None:
        pass
