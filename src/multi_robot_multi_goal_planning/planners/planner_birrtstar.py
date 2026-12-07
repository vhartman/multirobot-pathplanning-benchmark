import numpy as np
import time as time
import math as math
from typing import Tuple, Optional, List, Dict, Any
from numpy.typing import NDArray

from multi_robot_multi_goal_planning.problems.planning_env import (
    State,
    BaseProblem,
    Mode,
)
from multi_robot_multi_goal_planning.problems.core.configuration import Configuration, batch_config_dist
from multi_robot_multi_goal_planning.problems.core.goals import GoalSet

from .rrtstar_base import (
    BaseRRTConfig,
    BaseRRTstar,
    Node,
    BidirectionalTree,
    save_data,
)
from .termination_conditions import (
    PlannerTerminationCondition,
)


class BidirectionalRRTstar(BaseRRTstar):
    """Represents the class for the Bidirectional RRT* based planner"""

    def __init__(self, env: BaseProblem, config: BaseRRTConfig):
        super().__init__(env=env, config=config)
        self.swap = True
        self._nl_next_seed_size: Dict[Mode, int] = {}

    def sample_state(self, mode: Mode | None = None) -> State | None:
        """Reseed the selected mode's reverse tree or sample an extension state."""
        if mode is None and self.goal_set_focus is not None:
            focus_st = self.goal_set_focus.maybe_sample_focus_state()
            if focus_st is not None:
                if self.shortcut_allocator is not None and self.operation.init_sol:
                    self.shortcut_allocator.resume()
                return focus_st
        if mode is None:
            mode = self.random_mode()
        if (self.config.p_reseed_transition > 0
                and np.random.random() < self.config.p_reseed_transition):
            self._add_transition_seed(mode)
            return None
        return super().sample_state(mode)

    def update_cost(self, mode: Mode, n: Node, connection: bool = False) -> None:
        costs_arr = self.operation.costs
        stack = [n]
        if connection:
            tree = self.trees[mode]
            while stack:
                current_node = stack.pop()
                if mode == current_node.state.mode and current_node.id in tree.subtree_b:
                    tree.add_node(current_node)
                    tree.remove_node(current_node, "B")
                children = current_node.children
                if children:
                    parent_cost = costs_arr[current_node.id]
                    for child in children:
                        costs_arr[child.id] = parent_cost + child.cost_to_parent
                    stack.extend(children)
        else:
            while stack:
                current_node = stack.pop()
                children = current_node.children
                if children:
                    parent_cost = costs_arr[current_node.id]
                    for child in children:
                        costs_arr[child.id] = parent_cost + child.cost_to_parent
                    stack.extend(children)

    def add_new_mode(
        self,
        q: Optional[Configuration] = None,
        mode: Mode = None,
        tree_instance: BidirectionalTree = None,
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
            new_modes = self.env.get_next_modes(q, mode)
            new_modes = self.mode_validation.get_valid_modes(mode, tuple(new_modes))
            if new_modes == []:
                self.mode_validation.propagate_invalid(mode)
                self.modes = self.mode_validation.remove_invalid_modes(self.modes)
        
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

            # Initialize transition nodes. Before an initial solution is found,
            # seed a compact set proportional to the mode's outgoing transitions
            # (or up to 5 on nonlinear modes) and top up remaining slots lazily
            # as the forward tree grows, avoiding wasted upfront transition
            # sampling on long-horizon mode chains while preserving PC + AO.
            is_nl = (
                self.has_path_constraints
                and self.constraint_provider.for_mode(new_mode).has_nonlinear
            )
            has_gsb_multi = False
            if (
                self.goal_set_bounds is not None
                and self.config.goal_set_prior != "none"
                and not self.operation.init_sol
            ):
                next_combos = self.env.get_valid_next_task_combinations(new_mode)
                if len(next_combos) == 1:
                    t_act = self.env.get_active_task(new_mode, next_combos[0])
                    if isinstance(t_act.goal, GoalSet) and len(t_act.goal.goals) > 1:
                        has_gsb_multi = True
            if has_gsb_multi:
                # Seed only the #1 GoalSetBounds-ranked branch first so greedy nearest-
                # neighbor connect() follows the globally optimal chain instead of hijacking
                # onto a myopically closer branch. If the mode doesn't connect within 20
                # forward nodes, lazy top-up seeds untried branches in GSB rank order.
                init_seeds = 1
            elif is_nl:
                init_seeds = min(self.config.transition_nodes, 5)
            elif self.config.lazy_init_transition_seeds and not self.operation.init_sol:
                n_next = len(self.env.get_valid_next_task_combinations(new_mode))
                init_seeds = min(self.config.transition_nodes, max(2, n_next + 1))
            else:
                init_seeds = self.config.transition_nodes
            if init_seeds < self.config.transition_nodes:
                self._nl_next_seed_size[new_mode] = 20
            added_seeds = 0
            seed_attempts = 0
            max_seed_attempts = max(init_seeds * 2, init_seeds + 4)
            while added_seeds < init_seeds and seed_attempts < max_seed_attempts:
                seed_attempts += 1
                node, was_dup = self._add_transition_seed_with_status(new_mode)
                if node is not None:
                    added_seeds += 1
                elif not was_dup:
                    if new_mode in self.modes and not self.transition_node_ids.get(new_mode):
                        self.modes.remove(new_mode)
                    break

    def _add_transition_seed(self, mode: Mode) -> Optional[Node]:
        """Sample one transition config and add it as a new seed to the goal-side subtree. Returns the node, or None on failure or duplicate."""
        node, _ = self._add_transition_seed_with_status(mode)
        return node

    def _add_transition_seed_with_status(self, mode: Mode) -> Tuple[Optional[Node], bool]:
        """Like ``_add_transition_seed``, also indicating whether rejection was due to a duplicate."""
        q = self._sample_transition_config_fn(mode)
        if q is None:
            return None, False
        # Reject if this config already exists among transition nodes
        for nid in self.transition_node_ids.get(mode, []):
            existing = self.trees[mode].subtree.get(nid) or self.trees[mode].subtree_b.get(nid)
            if existing is not None and np.equal(q.state(), existing.state.q.state()).all():
                return None, True
        node = Node(State(q, mode), self.operation)
        node.cost_to_parent = 0.0
        node.cost = np.inf
        self.mark_node_as_transition(mode, node)
        tree = self.trees[mode]
        tree.add_node(node, "B" if tree.order == 1 else "A")
        self.operation.costs = self.trees[mode].ensure_capacity(
            self.operation.costs, node.id
        )
        return node, False

    def manage_transition(self, mode: Mode, n_new: Node) -> None:
        if mode not in self.modes:
            return
        # check if transition is reached
        if self.trees[mode].order == 1:
            if n_new.id in self.trees[mode].subtree:
                if self.env.is_transition(n_new.state.q, mode):
                    self.trees[mode].connected = True
                    self.save_tree_data()
                    self.add_new_mode(n_new.state.q, mode, BidirectionalTree)
                    self.save_tree_data()
                    self.convert_node_to_transition_node(mode, n_new)
        
                # check if termination is reached
                if self.env.done(n_new.state.q, mode):
                    self.trees[mode].connected = True
                    self.convert_node_to_transition_node(mode, n_new)
                    if not self.operation.init_sol:
                        # print(time.time()-self.start_time)
                        self.operation.init_sol = True
        self.find_lb_transition_node()

    def update_tree(
        self, mode: Mode, n: Node, n_parent: Node, cost_to_parent: NDArray
    ) -> None:
        """
        Updates tree by transferring nodes from the reversed growing subtree (subtree_b) to the primary subtree, adjusting parent-child relationships and propagating cost updates.

        Args:
            mode (Mode): Current operational mode for which the tree update is performed.
            n (Node): Node whose parent and cost values are being updated.
            n_parent (Node): New parent node for n.
            cost_to_parent (NDArray): Cost of the edge connecting n_parent to n.

        Returns:
            None: This method does not return any value.
        """

        while True:
            n.cost = n_parent.cost + cost_to_parent
            # dist_cpu= dists.clone().to(dtype=torch.float16).cpu()
            # n.agent_dists = n_parent.agent_dists + dist_cpu
            self.update_cost(mode, n, True)
            n_parent_inter = n.parent
            cost_to_parent_inter = n.cost_to_parent
            # agent_dists_to_parent_inter = n.agent_dists_to_parent

            n.parent = n_parent
            n.cost_to_parent = cost_to_parent
            # n.agent_dists_to_parent = dist_cpu
            n_parent.children.append(n)  # Set child

            cost_to_parent = cost_to_parent_inter
            # dists = agent_dists_to_parent_inter
            n_parent = n
            n = n_parent_inter
            if not n:
                # need to have this transition node as the last one in the queue
                if n_parent.transition:
                    self.transition_node_ids[mode].remove(n_parent.id)
                    self.mark_node_as_transition(mode, n_parent)
                return
        
            # print(n.state.mode)
            n.children = [child for child in n.children if child is not n_parent]

    def connect(self, mode: Mode, n_new: Node) -> None:
        """
        Attempts to connect the bidirectional trees (forward and reversed growing subtrees) in the given mode by extending and linking nodes.

        Args:
            mode (Mode): Current operational mode.
            n_new (Node): Node to be connected.

        Returns:
            None: This method does not return any value.
        """

        if not self.trees[mode].subtree_b:
            return
        n_nearest_b, dist, _, _ = self.nearest(mode, n_new.state.q, "B")

        edge_checked = False
        if (
            self.config.birrtstar_version == 1
            or self.config.birrtstar_version == 2
            and self.trees[mode].connected
        ):  # Based on paper Bi-RRT* by B. Wang
            if dist > self.connection_radius(mode):
                return

            if not self._check_edge_cf(
                n_new.state.q, n_nearest_b.state.q, mode
            ):
                return
            edge_checked = True

        elif (
            self.config.birrtstar_version == 2 and not self.trees[mode].connected
        ):  # Based on paper RRT-Connect by JJ. Kuffner/ RRT*-Connect by S.Klemm
            n_nearest_b = self.extend(mode, n_nearest_b, n_new, dist)
            if not n_nearest_b:
                return

        cost = self.env.cost.batch_edge_cost([n_new.state], [n_nearest_b.state])
        if self.trees[mode].order == -1:
            # switch such that subtree is beginning from start and subtree_b from goal
            self.trees[mode].swap()
            self.swap = False
            if not edge_checked and not self._check_edge_cf(
                n_nearest_b.state.q, n_new.state.q, mode
            ):
                return

            self.update_tree(mode, n_new, n_nearest_b, cost[0])

        else:
            if not edge_checked and not self._check_edge_cf(
                n_new.state.q, n_nearest_b.state.q, mode
            ):
                return

            self.update_tree(mode, n_nearest_b, n_new, cost[0])

        transition_node = self.get_transition_node(
            mode, self.transition_node_ids[mode][-1]
        )
        if transition_node is None:
            return
        # initial solution has been found for the frist time in this mode
        if not self.trees[mode].connected:
            self.trees[mode].connected = True
            # check if terminal mode was already reached
            if not self.env.is_terminal_mode(mode):
                self.add_new_mode(transition_node.state.q, mode, BidirectionalTree)
            elif transition_node.cost != np.inf:
                self.operation.init_sol = True
                # print(time.time()-self.start_time)
        
        # need to do that after the next mode was initialized
        self.convert_node_to_transition_node(mode, transition_node)

    def extend(
        self, mode: Mode, n_nearest_b: Node, n_new: Node, dist
    ) -> Optional[Node]:
        """
        Extends subtree by incrementally steering from the nearest node toward the target configuration.

        Args:
            mode (Mode): Current operational mode for the extension.
            n_nearest_b (Node): Nearest node from which extension begins.
            n_new (Node): Target node toward which the extension proceeds.
            dist: Distance between n_nearest_b and n_new.

        Returns:
            Optional[Node]: Last valid (collision-free) node reached during extension.
        """

        q = n_new.state.q
        # RRT not RRT*
        while True:
            if self._planning_expired():
                return None
            dist = batch_config_dist(n_nearest_b.state.q, [q], metric="max_euclidean")[0]
            state_new = self.steer(mode, n_nearest_b, q, dist)
            if (
                not state_new or np.equal(state_new.q.state(), q.state()).all()
            ):  # Reached
                return n_nearest_b
            
            if self.has_path_constraints and self.constraint_provider.for_mode(mode).has_nonlinear:
                remaining = batch_config_dist(state_new.q, [q], metric="max_euclidean")[0]
                if remaining >= dist or np.isclose(remaining, dist, rtol=1e-8, atol=1e-10):
                    return None

            if self._check_config_cf(
                state_new.q, mode
            ) and self._check_edge_cf(
                n_nearest_b.state.q, state_new.q, mode
            ):
                # Add n_new to tree
                n_new = Node(state_new, self.operation)

                cost = float(self.env.cost.batch_edge_cost([n_new.state], [n_nearest_b.state])[0])
                c_min = n_nearest_b.cost + cost

                n_new.parent = n_nearest_b
                n_new.cost_to_parent = cost
                n_nearest_b.children.append(n_new)  # Set child
                self.trees[mode].add_node(n_new, "B")
                self.operation.costs = self.trees[mode].ensure_capacity(
                    self.operation.costs, n_new.id
                )
                n_new.cost = c_min
                n_nearest_b = n_new
            else:
                return

    def save_tree_data(self) -> None:
        if not self.config.with_tree_visualization:
            return
        data = {}
        data["all_nodes"] = [
            self.trees[m].subtree[id].state.q.state()
            for m in self.modes
            for id in self.trees[m].get_node_ids_subtree("A")
        ]

        try:
            data["all_transition_nodes"] = [
                self.trees[m].subtree[id].state.q.state()
                for m in self.modes
                for id in self.transition_node_ids[m]
            ]
            data["all_transition_nodes_mode"] = [
                self.trees[m].subtree[id].state.mode.task_ids
                for m in self.modes
                for id in self.transition_node_ids[m]
            ]
        except Exception:
            data["all_transition_nodes"] = []
            data["all_transition_nodes_mode"] = []
        data["all_nodes_mode"] = [
            self.trees[m].subtree[id].state.mode.task_ids
            for m in self.modes
            for id in self.trees[m].get_node_ids_subtree()
        ]

        for i, type in enumerate(["forward", "reverse"]):
            data[type] = {}
            data[type]["nodes"] = []
            data[type]["parents"] = []
            data[type]["modes"] = []
            for m in self.modes:
                if type == "forward":
                    ids = self.trees[m].get_node_ids_subtree("A")
                else:
                    ids = self.trees[m].get_node_ids_subtree("B")
                
                for id in ids:
                    if type == "forward":
                        node = self.trees[m].subtree[id]
                    else:
                        node = self.trees[m].subtree_b[id]
                    
                    data[type]["nodes"].append(node.state.q.state())
                    data[type]["modes"].append(node.state.mode.task_ids)
                    parent = node.parent
                    if parent is not None:
                        data[type]["parents"].append(parent.state.q.state())
                    else:
                        data[type]["parents"].append(None)

        data["pathnodes"] = []
        data["pathparents"] = []
        if self.operation.path_nodes is not None:
            for node in self.operation.path_nodes:
                data["pathnodes"].append(node.state.q.state())
                parent = node.parent
                if parent is not None:
                    data["pathparents"].append(parent.state.q.state())
                else:
                    data["pathparents"].append(None)

        save_data(data, True)

    def initialize_planner(self) -> None:
        # Initilaize first Mode
        self.set_gamma_rrtstar()
        self.add_new_mode(tree_instance=BidirectionalTree)
        if not self.modes:
            return
        mode = self.modes[-1]
        # Create start node
        start_state = State(self.env.start_pos, mode)
        start_node = Node(start_state, self.operation)
        self.trees[mode].add_node(start_node)
        start_node.cost = 0.0
        start_node.cost_to_parent = 0.0
        self.manage_transition(mode, start_node)

    def plan(
        self,
        ptc: PlannerTerminationCondition,
        optimize: bool = True,
        resume: bool = False,
    ) -> Tuple[List[State] | None, Dict[str, Any]]:
        i = 0
        self._planning_ptc = ptc
        self._planning_iteration = 1
        now_t = time.time()
        if resume and self.modes:
            self._call_start_time = now_t
            if self._paused_at is not None and self.shortcut_allocator is not None:
                pause_dt = max(0.0, time.perf_counter() - self._paused_at)
                self.shortcut_allocator._start += pause_dt
            self._paused_at = None
        else:
            self.start_time = now_t
            self._call_start_time = now_t
            self._elapsed_prior_s = 0.0
            self._paused_at = None
            if self.has_path_constraints and not self._collision_free(self.env.get_start_pos(), self.env.get_start_mode()):
                raise ValueError("Start configuration violates constraints, bounds, or collisions")
            self.initialize_planner()
        while True:
            self.swap = True
            i += 1
            self._planning_iteration = i
            if not self.modes or self._planning_expired():
                break
            sampled_state = self.sample_state()
            if sampled_state is None:
                continue
            active_mode, q_rand = sampled_state.mode, sampled_state.q

            n_nearest, dist, set_dists, n_nearest_idx = self.nearest(
                active_mode, q_rand
            )
            is_nl_mode = (
                self.has_path_constraints
                and self.constraint_provider.for_mode(active_mode).has_nonlinear
            )
            is_informed_trans = (
                self.config.extend_informed_transitions
                and self.operation.init_sol
                and (
                    self.env.is_transition(q_rand, active_mode)
                    or self.env.done(q_rand, active_mode)
                )
            )
            use_multi_extend = (
                self.config.nl_extend_steps > 1
                and is_nl_mode
                and (not self.trees[active_mode].connected or is_informed_trans)
            )
            max_steps = self.config.nl_extend_steps if use_multi_extend else 1
            last_added = None
            cur_nearest = n_nearest
            cur_nearest_idx = n_nearest_idx
            cur_dist = dist

            for step_idx in range(max_steps):
                if self._planning_expired():
                    break
                direct_trans_checked = False
                if (
                    is_informed_trans
                    and not is_nl_mode
                    and step_idx == 0
                    and float(np.asarray(cur_dist).item()) <= self.connection_radius(active_mode)
                    and not np.array_equal(cur_nearest.state.q.state(), q_rand.state())
                    and self._check_edge_cf(cur_nearest.state.q, q_rand, active_mode)
                ):
                    state_new = State(q_rand, active_mode)
                    direct_trans_checked = True
                else:
                    state_new = self.steer(active_mode, cur_nearest, q_rand, cur_dist)
                if not state_new:
                    break
                if step_idx > 0:
                    rem = float(batch_config_dist(state_new.q, [q_rand], metric="max_euclidean")[0])
                    if rem >= float(np.asarray(cur_dist).item()) - 1e-9:
                        break
                if not direct_trans_checked and not (
                    self._check_config_cf(state_new.q, active_mode)
                    and self._check_edge_cf(cur_nearest.state.q, state_new.q, active_mode)
                ):
                    break

                n_new = Node(state_new, self.operation)
                if self.config.defer_rewiring and not self.operation.init_sol:
                    edge_cost = self.env.cost.edge_cost(cur_nearest.state.q, n_new.state.q)
                    self._set_parent(n_new, cur_nearest, edge_cost)
                    self.trees[active_mode].add_node(n_new)
                else:
                    if step_idx == 0 and np.equal(n_new.state.q.state(), q_rand.state()).all():
                        N_near_batch, n_near_costs, node_indices = self.near(
                            active_mode, n_new, cur_nearest_idx, set_dists
                        )
                    else:
                        N_near_batch, n_near_costs, node_indices = self.near(
                            active_mode, n_new, cur_nearest_idx
                        )

                    batch_cost = self.env.cost.batch_edge_cost(n_new.state.q, N_near_batch)
                    parent, edge_cost = self.find_parent(
                        active_mode,
                        node_indices,
                        n_new,
                        cur_nearest,
                        batch_cost,
                        n_near_costs,
                    )
                    self._set_parent(n_new, parent, edge_cost)
                    self.trees[active_mode].add_node(n_new)

                    if self.rewire(
                        active_mode, node_indices, n_new, batch_cost, n_near_costs,
                        near_batch=N_near_batch,
                    ):
                        self.update_cost(active_mode, n_new)

                last_added = n_new
                if np.equal(n_new.state.q.state(), q_rand.state()).all():
                    break
                cur_nearest = n_new
                cur_nearest_idx = len(self.trees[active_mode].subtree) - 1
                cur_dist = batch_config_dist(cur_nearest.state.q, [q_rand], metric="max_euclidean")[0]

            if last_added is not None:
                self.connect(active_mode, last_added)
                self.manage_transition(active_mode, last_added)
                if (
                    active_mode in self.trees
                    and not self.trees[active_mode].connected
                    and active_mode in self._nl_next_seed_size
                    and len(self.transition_node_ids.get(active_mode, ()))
                    < self.config.transition_nodes
                ):
                    tree = self.trees[active_mode]
                    fwd_size = (
                        len(tree.subtree) if tree.order == 1 else len(tree.subtree_b)
                    )
                    if fwd_size >= self._nl_next_seed_size[active_mode]:
                        self._nl_next_seed_size[active_mode] = fwd_size + 20
                        self._add_transition_seed(active_mode)
            # else:
            #     if active_mode.task_ids == [32, 28, 32, 28]:
            #         self.env.C.view(True)
            
            if self.swap and self.trees[active_mode].subtree_b:
                self.trees[active_mode].swap(self.config.balanced_trees)

            if not optimize and self.operation.init_sol:
                self.save_tree_data()
                break

            if ptc.should_terminate(i, time.time() - self._call_start_time):
                print("Number of iterations: ", i)
                break

        self.update_results_tracking(self.operation.cost, self.operation.path)
        self._elapsed_prior_s += time.time() - self._call_start_time
        self._paused_at = time.perf_counter()
        info = {"costs": self.costs, "times": self.times, "paths": self.all_paths}

        # ensure that the mode-switch nodes are there once in every mode (without mutating internal path on resume).
        path_w_doubled_modes = []
        raw_p = self.operation.path
        for idx_p in range(len(raw_p)):
            path_w_doubled_modes.append(raw_p[idx_p])

            if idx_p + 1 < len(raw_p) and raw_p[idx_p].mode != raw_p[idx_p + 1].mode:
                if not np.array_equal(raw_p[idx_p].q.state(), raw_p[idx_p + 1].q.state()):
                    path_w_doubled_modes.append(State(raw_p[idx_p].q, raw_p[idx_p + 1].mode))

        if not resume:
            self.operation.path = path_w_doubled_modes

        return path_w_doubled_modes, info
