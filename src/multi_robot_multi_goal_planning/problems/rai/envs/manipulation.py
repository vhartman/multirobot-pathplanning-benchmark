import numpy as np
import random

from ...core.dependency_graph import DependencyGraph

import multi_robot_multi_goal_planning.problems.rai.envs.builders as rai_config

from ...planning_env import (
    BaseModeLogic,
    SequenceMixin,
    DependencyGraphMixin,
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
from ...core.goals import SingleGoal, GoalSet, GoalRegion, ConditionalGoal
from ..base import rai_env

from ...core.registry import register

# In the follwoing, we want to test planners on a variety of tings
# In particular, we first want to establish a few simple problems
# that can be used for debugging, and can be visualized easily
# and later increasingly more complex problems up until we arrive at the
# full manipulation planning problem
#
# The things that we can influence to make a problem more complex (or easier)
# are
# - complexity of the environment
# - number of agents
# - dimensionality of agents
# - manipulation of the environment/no manipulation
# - number of tasks/goals/horizon length
# - single goal state vs goal-neighbourhood vs constraint
# - kinodynamic planning vs not vs constraint on the motion
# - fully specified sequence vs per robot sequence vs dependency graph
#
# We will vary these things like so
# 2D Envs
# - environment
# -- Empty env
# -- dividing wall(s)
# -- goal enclosure
# -- repeating rectangles
# - agents
# -- xy
# -- xyphi
# -- heterogenous agents/sizes etc
# - goals
# -- rearrangement of agents
# -- agents going through hole and back
# - manip/no manip
#
# robot arm envs
# - single/dual/triple arm
# - waypoint scene
# - inspection scene
# - spot welding setting
# - pick and place setting
#
# mobile manipulation setting
# - wall stacking
# - cards?

# 2d inspection?


##############################
# 2 dimensional environments #
##############################


@register([
    ("rai.simple", {}),
    ("rai.simple_no_rot", {"agents_can_rotate": False}),
])
class rai_two_dim_env(SequenceMixin, rai_env):
    def __init__(self, agents_can_rotate=True, skip_ik: bool = False):
        self.C, keyframes = rai_config.make_2d_rai_env(
            agents_can_rotate=agents_can_rotate, skip_ik=skip_ik
        )
        # self.C.view(True)

        self.robots = ["a1", "a2"]

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.tasks = [
            # r1
            Task("a1_goal", ["a1"], SingleGoal(keyframes[0][self.robot_idx["a1"]])),
            # r2
            Task("a2_goal", ["a2"], SingleGoal(keyframes[1][self.robot_idx["a2"]])),
            # terminal mode
            Task(
                "terminal",
                ["a1", "a2"],
                SingleGoal(
                    np.concatenate(
                        [
                            keyframes[0][self.robot_idx["a1"]],
                            keyframes[2][self.robot_idx["a2"]],
                        ]
                    )
                ),
            ),
        ]

        self.sequence = self._make_sequence_from_names(
            ["a2_goal", "a1_goal", "terminal"]
        )

        self.collision_tolerance = 0.01

        BaseModeLogic.__init__(self)

        self.spec.manipulation = ManipulationType.STATIC

        self._set_default_safe_pose()


# very simple task:
# make the robots go back and forth.
# should be trivial for decoupled methods, hard for joint methods that sample partial goals
class rai_two_dim_env_no_obs_base(rai_env):
    def __init__(self, agents_can_rotate=True):
        self.C = rai_config.make_2d_rai_env_no_obs(agents_can_rotate=agents_can_rotate)
        # self.C.view(True)

        self.robots = ["a1", "a2"]

        rai_env.__init__(self)

        # r1 starts at both negative
        r1_state = self.C.getJointState()[self.robot_idx["a1"]]
        # r2 starts at both positive
        r2_state = self.C.getJointState()[self.robot_idx["a2"]]

        r1_goal = r1_state * 1.0
        r1_goal[:2] = [-0.5, 0.5]

        r2_goal_1 = r2_state * 1.0
        r2_goal_1[:2] = [0.5, -0.5]
        r2_goal_2 = r2_state * 1.0
        r2_goal_2[:2] = [0.5, 0.5]

        self.tasks = [
            # r1
            Task("a1_goal", ["a1"], SingleGoal(r1_goal)),
            # r2
            Task("a2_goal_0", ["a2"], SingleGoal(r2_goal_1)),
            Task("a2_goal_1", ["a2"], SingleGoal(r2_goal_2)),
            Task("a2_goal_2", ["a2"], SingleGoal(r2_goal_1)),
            Task("a2_goal_3", ["a2"], SingleGoal(r2_goal_2)),
            # terminal mode
            Task(
                "terminal",
                ["a1", "a2"],
                SingleGoal(self.C.getJointState()),
            ),
        ]

        self.collision_tolerance = 0.001

        self.spec.manipulation = ManipulationType.STATIC

        self._set_default_safe_pose()


# Optimal cost is be: 5.1 (no matter if rotationis enabled or not)
@register([
    ("rai.one_agent_many_goals", {}),
    ("rai.one_agent_many_goals_no_rot", {"agents_can_rotate": False}),
])
class rai_two_dim_env_no_obs(SequenceMixin, rai_two_dim_env_no_obs_base):
    def __init__(self, agents_can_rotate=True):
        rai_two_dim_env_no_obs_base.__init__(self, agents_can_rotate)

        self.sequence = self._make_sequence_from_names(
            ["a2_goal_0", "a2_goal_1", "a2_goal_2", "a2_goal_3", "a1_goal", "terminal"]
        )

        BaseModeLogic.__init__(self)

# for the case of the dependency graph, the optimal solution should be 4.1
@register([
    ("rai.dep_two_agents_many_goals", {}),
    ("rai.dep_two_agents_many_goals_no_rot", {"agents_can_rotate": False}),
])
class rai_two_dim_env_no_obs_dep_graph(DependencyGraphMixin, rai_two_dim_env_no_obs_base):
    def __init__(self, agents_can_rotate=True):
        rai_two_dim_env_no_obs_base.__init__(self, agents_can_rotate)

        self.graph = DependencyGraph()
        self.graph.add_dependency("a2_goal_1", "a2_goal_0")
        self.graph.add_dependency("a2_goal_2", "a2_goal_1")
        self.graph.add_dependency("a2_goal_3", "a2_goal_2")

        self.graph.add_dependency("terminal", "a1_goal")
        self.graph.add_dependency("terminal", "a2_goal_3")

        # print(self.graph)

        BaseModeLogic.__init__(self)

        self.spec.dependency = DependencyType.UNORDERED


# trivial environment for planing
# challenging to get the optimal solution dpeending on the approach
# optimal solution is 5.15 (independent of rotation or not)
@register([
    ("rai.three_agent_many_goals", {}),
    ("rai.three_agent_many_goals_no_rot", {"agents_can_rotate": False}),
])
class rai_two_dim_env_no_obs_three_agents(SequenceMixin, rai_env):
    def __init__(self, agents_can_rotate=True):
        self.C = rai_config.make_2d_rai_env_no_obs_three_agents(
            agents_can_rotate=agents_can_rotate
        )
        # self.C.view(True)

        self.robots = ["a1", "a2", "a3"]

        rai_env.__init__(self)

        # r1 starts at both negative
        r1_state = self.C.getJointState()[self.robot_idx["a1"]]

        # r2 starts at both positive
        r2_state = self.C.getJointState()[self.robot_idx["a2"]]

        r3_state = self.C.getJointState()[self.robot_idx["a3"]]

        r1_goal = r1_state * 1.0
        r1_goal[:2] = [-0.5, 0.5]

        r2_goal_1 = r2_state * 1.0
        r2_goal_1[:2] = [0.5, -0.5]
        r2_goal_2 = r2_state * 1.0
        r2_goal_2[:2] = [0.5, 0.5]

        r3_goal = r3_state * 1.0
        r3_goal[:2] = [0.0, -0.5]

        self.tasks = [
            # r1
            Task("a1_goal", ["a1"], SingleGoal(r1_goal)),
            # r2
            Task("a2_goal_0", ["a2"], SingleGoal(r2_goal_1)),
            Task("a2_goal_1", ["a2"], SingleGoal(r2_goal_2)),
            Task("a2_goal_2", ["a2"], SingleGoal(r2_goal_1)),
            Task("a2_goal_3", ["a2"], SingleGoal(r2_goal_2)),
            # r3
            Task("a3_goal", ["a3"], SingleGoal(r3_goal)),
            # terminal mode
            Task(
                "terminal",
                ["a1", "a2", "a3"],
                SingleGoal(self.C.getJointState()),
            ),
        ]

        self.sequence = self._make_sequence_from_names(
            [
                "a2_goal_0",
                "a2_goal_1",
                "a2_goal_2",
                "a2_goal_3",
                "a1_goal",
                "a3_goal",
                "terminal",
            ]
        )

        self.collision_tolerance = 0.01
        BaseModeLogic.__init__(self)

        self.spec.manipulation = ManipulationType.STATIC

        self.spec.home_pose = SafePoseType.HAS_SAFE_HOME_POSE

        if agents_can_rotate:
            self.safe_pose = {
                "a1": np.array([0.2, 0, 0]),
                "a2": np.array([0, 0.2, 0]),
                "a3": np.array([-0.2, 0, 0]),
            }
        else:
            self.safe_pose = {
                "a1": np.array([0.2, 0]),
                "a2": np.array([0, 0.2]),
                "a3": np.array([-0.2, 0]),
            }


@register("rai.single_agent_mover")
class rai_two_dim_single_agent_neighbourhood(SequenceMixin, rai_env):
    def __init__(self, skip_ik: bool = False):
        self.C, keyframes = rai_config.make_single_agent_mover_env(
            num_goals=50, view=False, skip_ik=skip_ik
        )
        # self.C.view(True)

        self.robots = ["a1"]

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.manipulating_env = True

        pick_task = Task(
            "a1_pick",
            ["a1"],
            GoalSet([k[0] for k in keyframes]),
            type="pick",
            frames=["a1", "obj1"],
        )

        place_task = Task(
            "a1_place",
            ["a1"],
            ConditionalGoal([k[0] for k in keyframes], [k[1] for k in keyframes]),
            type="place",
            frames=["table", "obj1"],
        )

        terminal_task = Task(
            "terminal",
            ["a1"],
            SingleGoal(
                keyframes[0][2],
            ),
        )

        self.tasks = [pick_task, place_task, terminal_task]

        self.sequence = self._make_sequence_from_names(
            ["a1_pick", "a1_place", "terminal"]
        )

        self.collision_tolerance = 0.01

        BaseModeLogic.__init__(self)

        self.prev_mode = self.start_mode
        self.spec.manipulation = ManipulationType.STATIC

        self._set_default_safe_pose()


class rai_two_dim_simple_manip_base(rai_env):
    def __init__(self, skip_ik: bool = False):
        self.C, keyframes = rai_config.make_piano_mover_env(skip_ik=skip_ik)
        # self.C.view(True)

        self.robots = ["a1", "a2"]

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.manipulating_env = True

        self.tasks = [
            # a1
            Task(
                "a1_pick",
                ["a1"],
                SingleGoal(keyframes[0][self.robot_idx["a1"]]),
                type="pick",
                frames=["a1", "obj1"],
            ),
            Task(
                "a1_place",
                ["a1"],
                SingleGoal(keyframes[1][self.robot_idx["a1"]]),
                type="place",
                frames=["table", "obj1"],
            ),
            # a2
            Task(
                "a2_pick",
                ["a2"],
                SingleGoal(keyframes[0][self.robot_idx["a2"]]),
                type="pick",
                frames=["a2", "obj2"],
            ),
            Task(
                "a2_place",
                ["a2"],
                SingleGoal(keyframes[1][self.robot_idx["a2"]]),
                type="place",
                frames=["table", "obj2"],
            ),
            # terminal
            Task(
                "terminal",
                ["a1", "a2"],
                SingleGoal(
                    np.concatenate(
                        [
                            keyframes[2][self.robot_idx["a1"]],
                            keyframes[2][self.robot_idx["a2"]],
                        ]
                    )
                ),
            ),
        ]

        self.collision_tolerance = 0.01

        self.spec.home_pose = SafePoseType.HAS_SAFE_HOME_POSE

        self.safe_pose = {
            "a1": np.array(keyframes[0][self.robot_idx["a1"]]),
            "a2": np.array(keyframes[1][self.robot_idx["a2"]])
        }

# best max-cost sol: 3.41
# best sum-cost sol: 5.922
@register("rai.piano")
class rai_two_dim_simple_manip(SequenceMixin, rai_two_dim_simple_manip_base):
    def __init__(self, skip_ik: bool = False):
        rai_two_dim_simple_manip_base.__init__(self, skip_ik=skip_ik)
        if skip_ik:
            return

        self.sequence = self._make_sequence_from_names(
            ["a2_pick", "a1_pick", "a2_place", "a1_place", "terminal"]
        )
        # self.sequence = [2, 0, 3, 1, 4]

        BaseModeLogic.__init__(self)

        self.prev_mode = self.start_mode

@register("rai.dep_piano")
class rai_two_dim_simple_manip_dependency_graph(DependencyGraphMixin, rai_two_dim_simple_manip_base):
    def __init__(self, skip_ik: bool = False):
        rai_two_dim_simple_manip_base.__init__(self, skip_ik=skip_ik)
        if skip_ik:
            return

        self.graph = DependencyGraph()
        self.graph.add_dependency("a1_place", "a1_pick")
        self.graph.add_dependency("a2_place", "a2_pick")

        self.graph.add_dependency("terminal", "a1_place")
        self.graph.add_dependency("terminal", "a2_place")

        BaseModeLogic.__init__(self)

        self.prev_mode = self.start_mode

        self.spec.dependency = DependencyType.UNORDERED


class rai_two_dim_handover_base(rai_env):
    def __init__(self, make_goal_set=False, skip_ik: bool = False):
        self.C, keyframes = rai_config.make_two_dim_handover(skip_ik=skip_ik)
        # self.C.view(True)

        self.robots = ["a1", "a2"]

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.manipulating_env = True

        translated_handover_poses = []

        if make_goal_set:
            for _ in range(100):
                new_pose = keyframes[1] * 1.0
                translation = np.random.rand(2) * 1 - 0.5
                new_pose[0:2] += translation
                new_pose[3:5] += translation

                translated_handover_poses.append(new_pose)

        translated_handover_poses.append(keyframes[1])

        # generate set of random translations of the original keyframe
        rotated_terminal_poses = []

        if make_goal_set:
            for _ in range(100):
                new_pose = keyframes[3] * 1.0
                rot = np.random.rand(2) * 6 - 3
                new_pose[2] = rot[0]
                new_pose[5] = rot[1]

                rotated_terminal_poses.append(new_pose)

        rotated_terminal_poses.append(keyframes[3])

        # self.import_tasks("2d_handover_tasks.txt")

        self.tasks = [
            # a1
            Task(
                "a1_pick_obj1",
                ["a1"],
                SingleGoal(keyframes[0][self.robot_idx["a1"]]),
                type="pick",
                frames=["a1", "obj1"],
            ),
            Task(
                "handover",
                ["a1", "a2"],
                GoalSet(translated_handover_poses),
                # SingleGoal(keyframes[1]),
                type="hanover",
                frames=["a2", "obj1"],
            ),
            Task(
                "a2_place",
                ["a2"],
                SingleGoal(keyframes[2][self.robot_idx["a2"]]),
                type="place",
                frames=["table", "obj1"],
            ),
            Task(
                "a1_pick_obj2",
                ["a1"],
                SingleGoal(keyframes[4][self.robot_idx["a1"]]),
                type="pick",
                frames=["a1", "obj2"],
            ),
            Task(
                "a1_place_obj2",
                ["a1"],
                SingleGoal(keyframes[5][self.robot_idx["a1"]]),
                type="place",
                frames=["table", "obj2"],
            ),
            # terminal
            # Task(["a1", "a2"], SingleGoal(keyframes[3])),
            Task("terminal", ["a1", "a2"], GoalSet(rotated_terminal_poses)),
        ]

        self.collision_tolerance = 0.01
        self.collision_resolution = 0.01

        self._set_default_safe_pose()


# best cost found for max-cost is 17.64
# best cost found for sum-cost is 25.28
@register("rai.2d_handover")
class rai_two_dim_handover(SequenceMixin, rai_two_dim_handover_base):
    def __init__(self, skip_ik: bool = False):
        rai_two_dim_handover_base.__init__(self, skip_ik=skip_ik)
        if skip_ik:
            return

        # self.export_tasks("2d_handover_tasks.txt")

        self.sequence = self._make_sequence_from_names(
            [
                "a1_pick_obj1",
                "handover",
                "a1_pick_obj2",
                "a1_place_obj2",
                "a2_place",
                "terminal",
            ]
        )

        BaseModeLogic.__init__(self)

        self.prev_mode = self.start_mode


@register("rai.dep_2d_handover")
class rai_two_dim_handover_dependency_graph(DependencyGraphMixin, rai_two_dim_handover_base):
    def __init__(self, skip_ik: bool = False):
        rai_two_dim_handover_base.__init__(self, skip_ik=skip_ik)
        if skip_ik:
            return

        self.graph = DependencyGraph()
        self.graph.add_dependency("handover", "a1_pick_obj1")
        self.graph.add_dependency("a1_pick_obj2", "handover")
        self.graph.add_dependency("a1_place_obj2", "a1_pick_obj2")
        self.graph.add_dependency("terminal", "a1_place_obj2")
        self.graph.add_dependency("a2_place", "handover")
        self.graph.add_dependency("terminal", "a2_place")

        # self.graph.visualize()

        BaseModeLogic.__init__(self)

        self.prev_mode = self.start_mode

        self.spec.dependency = DependencyType.UNORDERED


# best solution found with sum-cost: 49.48
# best solution found with max-cost: xx
@register([
    ("rai.random_2d", {}),
    ("rai.random_2d_three_goals", {"num_goals": 3}),
    ("rai.random_2d_two_goals", {"num_goals": 2}),
    ("rai.random_2d_one_goals", {"num_goals": 1}),
    ("rai.random_2d_no_rot", {"agents_can_rotate": False}),
])
class rai_random_two_dim(SequenceMixin, rai_env):
    def __init__(
        self,
        num_robots=3,
        num_goals=4,
        num_obstacles=10,
        agents_can_rotate=True,
        layout=None,
        skip_ik: bool = False,
    ):
        self.C, keyframes, self._scene_layout = rai_config.make_random_two_dim(
            num_agents=num_robots,
            num_goals=num_goals,
            num_obstacles=num_obstacles,
            agents_can_rotate=agents_can_rotate,
            layout=layout,
            skip_ik=skip_ik,
            return_layout=True,
        )
        # self.C.view(True)

        self.robots = [f"a{i}" for i in range(num_robots)]

        rai_env.__init__(self)
        if skip_ik and layout is not None:
            self.tasks = []
            self.constraints = []
            return

        self.tasks = []
        self.sequence = []

        cnt = 0
        for r in self.robots:
            for i in range(num_goals):
                self.tasks.append(Task(f"goal_{r}_{i}", [r], SingleGoal(keyframes[cnt])))
                self.sequence.append(cnt)

                cnt += 1

        q_home = self.C.getJointState()
        # self.tasks.append(Task(self.robots, GoalRegion(self.limits)))
        self.tasks.append(Task("terminal", self.robots, SingleGoal(q_home)))

        random.shuffle(self.sequence)
        self.sequence.append(len(self.tasks) - 1)

        BaseModeLogic.__init__(self)

        self.collision_tolerance = 0.01

        self.prev_mode = self.start_mode

        self.spec.manipulation = ManipulationType.STATIC

class rai_alternative_hallway_two_dim_base(rai_env):
    def __init__(self, agents_can_rotate=True):
        self.C, keyframes = rai_config.make_two_dim_short_tunnel_env(
            agents_can_rotate=agents_can_rotate
        )
        # self.C.view(True)

        self.robots = ["a1", "a2"]

        rai_env.__init__(self)

        self.tasks = []
        self.sequence = []

        self.tasks = [
            Task("a1_goal_1", ["a1"], SingleGoal(keyframes[0])),
            Task("a2_goal_1", ["a2"], SingleGoal(keyframes[1])),
            Task("terminal", ["a1", "a2"], SingleGoal(keyframes[2])),
        ]

        self.collision_tolerance = 0.01
        self.collision_resolution = 0.02

        self.spec.home_pose = SafePoseType.HAS_SAFE_HOME_POSE
        self.spec.manipulation = ManipulationType.STATIC

        self.safe_pose = {
            "a1": np.array(keyframes[0]),
            "a2": np.array(keyframes[1])
        }

# best solution found with sum-cost: xx (independent of rotation)
# best solution found with max-cost: xx (independent of rotation)
@register([
    ("rai.other_hallway", {}),
    ("rai.other_hallway_no_rot", {"agents_can_rotate": False}),
])
class rai_alternative_hallway_two_dim(SequenceMixin, rai_alternative_hallway_two_dim_base):
    def __init__(self, agents_can_rotate=True):
        rai_alternative_hallway_two_dim_base.__init__(self, agents_can_rotate)

        self.sequence = [0, 1, 2]

        BaseModeLogic.__init__(self)


@register("rai.dep_other_hallway")
class rai_alternative_hallway_two_dim_dependency_graph(DependencyGraphMixin, rai_alternative_hallway_two_dim_base):
    def __init__(self, agents_can_rotate=True):
        rai_alternative_hallway_two_dim_base.__init__(self, agents_can_rotate)

        self.graph = DependencyGraph()
        self.graph.add_dependency("terminal", "a1_goal_1")
        self.graph.add_dependency("terminal", "a2_goal_1")

        BaseModeLogic.__init__(self)

        self.spec.dependency = DependencyType.UNORDERED


class rai_two_dim_three_agent_env_base(rai_env):
    def __init__(self, skip_ik: bool = False):
        self.C, keyframes = rai_config.make_2d_rai_env_3_agents(skip_ik=skip_ik)
        # self.C.view(True)

        self.robots = ["a1", "a2", "a3"]

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.tasks = [
            # a1
            Task("a1_goal_1", ["a1"], SingleGoal(keyframes[0][self.robot_idx["a1"]])),
            Task("a1_goal_2", ["a1"], SingleGoal(keyframes[4][self.robot_idx["a1"]])),
            # a2
            Task("a2_goal_1", ["a2"], SingleGoal(keyframes[1][self.robot_idx["a2"]])),
            Task("a2_goal_2", ["a2"], SingleGoal(keyframes[3][self.robot_idx["a2"]])),
            # a3
            Task("a3_goal_1", ["a3"], SingleGoal(keyframes[2][self.robot_idx["a3"]])),
            # terminal
            Task(
                "terminal",
                ["a1", "a2", "a3"],
                SingleGoal(
                    np.concatenate(
                        [
                            keyframes[5][self.robot_idx["a1"]],
                            keyframes[5][self.robot_idx["a2"]],
                            keyframes[5][self.robot_idx["a3"]],
                        ]
                    )
                ),
            ),
        ]

        self.collision_tolerance = 0.01

        self.spec.dependency = DependencyType.UNORDERED
        self.spec.manipulation = ManipulationType.STATIC

        self._set_default_safe_pose()


# best sum-cost: 12.9
# best max-cost: 6.56
@register("rai.three_agents")
class rai_two_dim_three_agent_env(SequenceMixin, rai_two_dim_three_agent_env_base):
    def __init__(self, skip_ik: bool = False):
        rai_two_dim_three_agent_env_base.__init__(self, skip_ik=skip_ik)
        if skip_ik:
            return

        self.sequence = self._make_sequence_from_names(
            [
                "a1_goal_1",
                "a1_goal_2",
                "a2_goal_1",
                "a2_goal_2",
                "a3_goal_1",
                "terminal",
            ]
        )

        BaseModeLogic.__init__(self)

@register("rai.dep_three_agent_many_goals")
class rai_two_dim_three_agent_env_dependency_graph(DependencyGraphMixin, rai_two_dim_three_agent_env_base):
    def __init__(self, skip_ik: bool = False):
        rai_two_dim_three_agent_env_base.__init__(self, skip_ik=skip_ik)
        if skip_ik:
            return

        self.graph = DependencyGraph()
        self.graph.add_dependency("a1_goal_2", "a1_goal_1")
        self.graph.add_dependency("terminal", "a1_goal_2")
        self.graph.add_dependency("a2_goal_2", "a2_goal_1")
        self.graph.add_dependency("terminal", "a2_goal_2")
        self.graph.add_dependency("terminal", "a3_goal_1")

        BaseModeLogic.__init__(self)


##############################
# 3 dimensional environments #
##############################


# TODO: this is messy (currrently pick/place without actual manip)
class rai_dual_ur10_arm_env(SequenceMixin, rai_env):
    def __init__(self, skip_ik: bool = False):
        self.C, self.keyframes = rai_config.make_box_sorting_env(skip_ik=skip_ik)

        self.robots = ["a1", "a2"]

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.tasks = [
            # a1
            Task("a1_goal_1", ["a1"], SingleGoal(self.keyframes[0][self.robot_idx["a1"]])),
            Task("a1_goal_2", ["a1"], SingleGoal(self.keyframes[1][self.robot_idx["a1"]])),
            # a2
            Task("a2_goal_1", ["a2"], SingleGoal(self.keyframes[3][self.robot_idx["a2"]])),
            Task("a2_goal_2", ["a2"], SingleGoal(self.keyframes[4][self.robot_idx["a2"]])),
            # terminal
            Task(
                "terminal",
                ["a1", "a2"],
                SingleGoal(
                    np.concatenate(
                        [
                            self.keyframes[2][self.robot_idx["a1"]],
                            self.keyframes[5][self.robot_idx["a2"]],
                        ]
                    )
                ),
            ),
        ]

        self.sequence = self._make_sequence_from_names(
            ["a1_goal_1", "a2_goal_1", "a1_goal_2", "a2_goal_2", "terminal"]
        )

        BaseModeLogic.__init__(self)

        self.collision_tolerance = 0.01

        self.spec.manipulation = ManipulationType.STATIC


@register("rai.triple_waypoints")
class rai_multi_panda_arm_waypoint_env(SequenceMixin, rai_env):
    def __init__(
        self,
        num_robots: int = 3,
        num_waypoints: int = 6,
        shuffle_goals: bool = False,
        skip_ik: bool = False,
    ):
        self.C, keyframes = rai_config.make_panda_waypoint_env(
            num_robots=num_robots, num_waypoints=num_waypoints, skip_ik=skip_ik
        )

        self.robots = ["a0", "a1", "a2"]
        self.robots = self.robots[:num_robots]

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.tasks = []

        cnt = 0
        for r in self.robots:
            self.tasks.extend(
                [
                    Task("", [r], SingleGoal(keyframes[cnt + i][self.robot_idx[r]]))
                    for i in range(num_waypoints)
                ]
            )
            cnt += num_waypoints + 1

        q_home = self.C.getJointState()
        self.tasks.append(Task("terminal", ["a0", "a1", "a2"], SingleGoal(q_home)))

        self.sequence = []

        for i in range(num_waypoints):
            for j in range(num_robots):
                self.sequence.append(i + j * num_waypoints)

        # permute goals, but only the ones that ware waypoints, not the final configuration
        if shuffle_goals:
            random.shuffle(self.sequence)

        # append terminal task
        self.sequence.append(len(self.tasks) - 1)

        BaseModeLogic.__init__(self)

        self.collision_tolerance = 0.01

        self.spec.manipulation = ManipulationType.STATIC
        self._set_default_safe_pose()


# goals are poses
@register([
    ("rai.welding", {}),
    ("rai.simplified_welding", {"num_robots": 2, "num_pts": 2}),
])
class rai_quadruple_ur10_arm_spot_welding_env(SequenceMixin, rai_env):
    def __init__(
        self,
        num_robots=4,
        num_pts: int = 6,
        shuffle_goals: bool = False,
        skip_ik: bool = False,
    ):
        self.C, keyframes = rai_config.make_welding_env(
            num_robots=num_robots, view=False, num_pts=num_pts, skip_ik=skip_ik
        )

        self.robots = ["a1", "a2", "a3", "a4"][:num_robots]

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.tasks = []

        cnt = 0
        for r in self.robots:
            for _ in range(num_pts):
                self.tasks.append(
                    Task("", [r], SingleGoal(keyframes[cnt][self.robot_idx[r]]))
                )
                # self.robot_goals[-1].name =
                cnt += 1
            cnt += 1

        q_home = self.C.getJointState()
        self.tasks.append(Task("", self.robots, SingleGoal(q_home)))

        self.sequence = []
        for i in range(num_pts):
            for j, r in enumerate(self.robots):
                self.sequence.append(i + j * num_pts)

        # permute goals, but only the ones that ware waypoints, not the final configuration
        if shuffle_goals:
            random.shuffle(self.sequence)

        self.sequence.append(len(self.tasks) - 1)

        BaseModeLogic.__init__(self)

        self.collision_tolerance = 0.01

        self.spec.manipulation = ManipulationType.STATIC

        self._set_default_safe_pose()

# goals are poses
@register([
    ("rai.multi_welding", {}),
])
class rai_ur10_arm_multi_spot_welding_env(SequenceMixin, rai_env):
    def __init__(self, num_pts: int = 3, skip_ik: bool = False):
        self.C, keyframes = rai_config.make_multi_welding_env(
            view=False, num_pts_per_robot=num_pts, skip_ik=skip_ik
        )

        self.robots = ["a1", "a2", "a3"]

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return
        self.manipulating_env = True

        self.tasks = []
        self.sequence = []
        
        for i, (robots, pose) in enumerate(keyframes):
            if i == 0:
                self.tasks.append(
                    Task("pick", robots, SingleGoal(pose), 
                    type="pick",
                    frames=[robots[0] + "_ur_vacuum", "obj"])
                )
            elif i == len(keyframes) - 1:
                self.tasks.append(
                    Task("place", robots, SingleGoal(pose),
                    type="place",
                    frames=["table", "obj"])
                )
            else:
                self.tasks.append(
                    Task("", robots, SingleGoal(pose))
                )

            self.sequence.append(i)

        q_home = self.C.getJointState()
        self.tasks.append(Task("terminal", self.robots, SingleGoal(q_home)))

        self.sequence.append(len(self.tasks) - 1)

        BaseModeLogic.__init__(self)

        self.collision_tolerance = 0.01

        self._set_default_safe_pose()

@register([
    ("rai.flex_assembly", {}),
    ("rai.flex_assembly_bottom", {"bottom": True}),
    ("rai.flex_assembly_float", {"floating_ee": True}),
    ("rai.flex_assembly_bottom_float", {"floating_ee": True, "bottom": True}),
])
class rai_ur10_arm_flex_assembly_env(SequenceMixin, rai_env):
    def __init__(self, floating_ee=False, bottom=False, skip_ik: bool = False):
        self.C, keyframes = rai_config.make_flex_assembly(
            floating_ee=floating_ee, bottom_cubes=bottom, view=False, skip_ik=skip_ik
        )

        self.robots = ["a1", "a2", "a3"]

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return
        self.manipulating_env = True

        self.tasks = []
        self.sequence = []

        for i, (task, obj, robots, pose) in enumerate(keyframes):
            if i == 0:
                self.tasks.append(
                    Task("pick", robots, SingleGoal(pose), 
                    type="pick",
                    frames=[robots[0] + "_ur_vacuum", "obj_1"])
                )
            elif i == len(keyframes) - 1:
                self.tasks.append(
                    Task("place", robots, SingleGoal(pose),
                    type="place",
                    frames=["table", "obj_1"])
                )
            else:
                if task == "pick":
                    self.tasks.append(
                        Task("", [robots[0]], SingleGoal(pose[:6]),
                        type="pick",
                        frames=[robots[0] + "_ur_vacuum", obj])
                    )
                else:
                    self.tasks.append(
                        Task("", robots, SingleGoal(pose),
                        type="place",
                        frames=["obj_1", obj])
                    )

            self.sequence.append(i)

        q_home = self.C.getJointState()
        self.tasks.append(Task("terminal", self.robots, SingleGoal(q_home)))

        self.sequence.append(len(self.tasks) - 1)

        BaseModeLogic.__init__(self)

        self.collision_tolerance = 0.01

        self._set_default_safe_pose()

@register([
    ("rai.dep_flex_assembly", {}),
])
class rai_ur10_arm_flex_assembly_env(DependencyGraphMixin, rai_env):
    def __init__(self, num_pts: int = 3, skip_ik: bool = False):
        self.C, keyframes = rai_config.make_flex_assembly(
            view=False, skip_ik=skip_ik
        )

        self.robots = ["a1", "a2", "a3"]

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return
        self.manipulating_env = True

        self.tasks = []
        
        self.graph = DependencyGraph()

        for i, (task, obj, robots, pose) in enumerate(keyframes):
            if i == 0:
                self.tasks.append(
                    Task(f"pick_{i}", robots, SingleGoal(pose), 
                    type="pick",
                    frames=[robots[0] + "_ur_vacuum", "obj_1"])
                )
            elif i == len(keyframes) - 1:
                self.tasks.append(
                    Task(f"place_{i}", robots, SingleGoal(pose),
                    type="place",
                    frames=["table", "obj_1"])
                )
                self.graph.add_dependency(f"place_{i}", self.tasks[-2].name)
            else:
                if task == "pick":
                    self.tasks.append(
                        Task(f"pick_{i}", [robots[0]], SingleGoal(pose[:6]),
                        type="pick",
                        frames=[robots[0] + "_ur_vacuum", obj])
                    )
                else:
                    self.tasks.append(
                        Task(f"place_{i}", robots, SingleGoal(pose),
                        type="place",
                        frames=["obj_1", obj])
                    )
                    self.graph.add_dependency(f"place_{i}", f"pick_{i-1}")

                    if i == 2:
                        self.graph.add_dependency(f"place_{i}", f"pick_{0}")

                    if i > 3:
                        self.graph.add_dependency(f"place_{i}", f"place_{i-2}")


        q_home = self.C.getJointState()
        self.tasks.append(Task("terminal", self.robots, SingleGoal(q_home)))
        self.graph.add_dependency("terminal", self.tasks[-2].name)

        BaseModeLogic.__init__(self)

        self.collision_tolerance = 0.01

        # self.graph.visualize()

        self._set_default_safe_pose()

@register([
    ("rai.eggcartons", {}),
    ("rai.eggcartons_five", {"num_boxes": 5}),
])
class rai_ur10_arm_egg_carton_env(SequenceMixin, rai_env):
    def __init__(self, num_boxes: int = 9, skip_ik: bool = False):
        self.C, keyframes = rai_config.make_egg_carton_env(num_boxes, skip_ik=skip_ik)

        self.robots = ["a1_", "a2_"]

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.manipulating_env = True

        self.tasks = []

        obj_tasks = []

        for robot_name, v in keyframes.items():
            for t in v:
                for i, task_name in enumerate(["pick", "place"]):
                    sideeffect = None
                    if task_name == "place":
                        frames = ["table", t[0]]
                        sideeffect = "remove"
                    else:
                        frames = [robot_name + "ur_vacuum", t[0]]

                    self.tasks.append(
                        Task(
                            robot_name + "_" + task_name + t[0],
                            [robot_name],
                            SingleGoal(t[1][i][self.robot_idx[robot_name]]),
                            type=task_name,
                            frames=frames,
                            side_effect=sideeffect,
                        )
                    )

                obj_tasks.append((self.tasks[-2].name, self.tasks[-1].name))

        self.tasks.append(
            Task(
                "terminal",
                ["a1_", "a2_"],
                SingleGoal(self.C.getJointState()),
            ),
        )

        named_sequence = []
        random.shuffle(obj_tasks)

        for t1, t2 in obj_tasks:
            named_sequence.append(t1)
            named_sequence.append(t2)

        named_sequence.append("terminal")

        self.sequence = self._make_sequence_from_names(named_sequence)

        BaseModeLogic.__init__(self)

        self.prev_mode = self.start_mode

        self.collision_tolerance = 0.01

        self._set_default_safe_pose()

@register("rai.box_sorting")
class rai_ur10_arm_pick_and_place_env(rai_dual_ur10_arm_env):
    def __init__(self, skip_ik: bool = False):
        super().__init__(skip_ik=skip_ik)
        if skip_ik:
            return

        self.manipulating_env = True

        self.tasks = [
            Task(
                "a1_goal_1",
                ["a1"],
                SingleGoal(self.keyframes[0][self.robot_idx["a1"]]),
                type="pick",
                frames=["a1_ur_vacuum", "obj100"],
            ),
            Task(
                "a1_goal_2",
                ["a1"],
                SingleGoal(self.keyframes[1][self.robot_idx["a1"]]),
                type="place",
                frames=["table", "obj100"],
                side_effect="remove",
            ),
            Task(
                "a2_goal_1",
                ["a2"],
                SingleGoal(self.keyframes[3][self.robot_idx["a2"]]),
                type="pick",
                frames=["a2_ur_vacuum", "obj101"],
            ),
            Task(
                "a2_goal_2",
                ["a2"],
                SingleGoal(self.keyframes[4][self.robot_idx["a2"]]),
                type="place",
                frames=["table", "obj101"],
                side_effect="remove",
            ),
            Task(
                "terminal",
                ["a1", "a2"],
                SingleGoal(
                    np.concatenate(
                        [
                            self.keyframes[2][self.robot_idx["a1"]],
                            self.keyframes[5][self.robot_idx["a2"]],
                        ]
                    )
                ),
            ),
        ]

        self.sequence = self._make_sequence_from_names(
            ["a1_goal_1", "a2_goal_1", "a1_goal_2", "a2_goal_2", "terminal"]
        )

        BaseModeLogic.__init__(self)

        # buffer for faster collision checking
        self.prev_mode = self.start_mode

        self._set_default_safe_pose()


# best max cost: 9.24
@register("rai.handover")
class rai_ur10_handover_env(SequenceMixin, rai_env):
    def __init__(self, skip_ik: bool = False):
        self.C, keyframes = rai_config.make_handover_env(skip_ik=skip_ik)

        self.robots = ["a1", "a2"]

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.manipulating_env = True

        self.tasks = [
            Task(
                "a1_pick",
                ["a1"],
                SingleGoal(keyframes[0][self.robot_idx["a1"]]),
                type="pick",
                frames=["a1_ur_vacuum", "obj1"],
            ),
            Task(
                "handover",
                ["a1", "a2"],
                SingleGoal(keyframes[1]),
                type="handover",
                frames=["a2_ur_vacuum", "obj1"],
            ),
            Task(
                "a2_place",
                ["a2"],
                SingleGoal(keyframes[2][self.robot_idx["a2"]]),
                type="place",
                frames=["table", "obj1"],
            ),
            Task("terminal", ["a1", "a2"], SingleGoal(keyframes[3])),
        ]

        self.sequence = self._make_sequence_from_names(
            ["a1_pick", "handover", "a2_place", "terminal"]
        )

        BaseModeLogic.__init__(self)

        # buffer for faster collision checking
        self.prev_mode = self.start_mode

        self.collision_tolerance = 0.01
        self.collision_resolution = 0.05

        self._set_default_safe_pose()

class rai_ur10_arm_bottle_env_base(rai_env):
    def __init__(self, num_bottles=2, skip_ik: bool = False):
        assert num_bottles in [1,2]

        self.C, keyframes = rai_config.make_bottle_insertion(skip_ik=skip_ik)

        self.robots = ["a0", "a1"]

        rai_env.__init__(self)

        self.manipulating_env = True
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.tasks = [
            Task(
                "a1_pick_b1",
                ["a0"],
                SingleGoal(keyframes[0][self.robot_idx["a0"]]),
                type="pick",
                frames=["a0_ur_vacuum", "bottle_1"],
            ),
            Task(
                "a1_place_b1",
                ["a0"],
                SingleGoal(keyframes[1][self.robot_idx["a0"]]),
                type="place",
                frames=["table", "bottle_1"],
            ),
            # SingleGoal(keyframes[2][self.robot_idx["a1"]]),
            Task(
                "a1_pick_b2",
                ["a0"],
                SingleGoal(keyframes[3][self.robot_idx["a0"]]),
                type="pick",
                frames=["a0_ur_vacuum", "bottle_12"],
            ),
            Task(
                "a1_place_b2",
                ["a0"],
                SingleGoal(keyframes[4][self.robot_idx["a0"]]),
                type="place",
                frames=["table", "bottle_12"],
            ),
            Task(
                "a2_pick_b1",
                ["a1"],
                SingleGoal(keyframes[6][self.robot_idx["a1"]]),
                type="pick",
                frames=["a1_ur_vacuum", "bottle_3"],
            ),
            Task(
                "a2_place_b1",
                ["a1"],
                SingleGoal(keyframes[7][self.robot_idx["a1"]]),
                type="place",
                frames=["table", "bottle_3"],
            ),
            # SingleGoal(keyframes[8][self.robot_idx["a1"]]),
            Task(
                "a2_pick_b2",
                ["a1"],
                SingleGoal(keyframes[9][self.robot_idx["a1"]]),
                type="pick",
                frames=["a1_ur_vacuum", "bottle_5"],
            ),
            Task(
                "a2_place_b2",
                ["a1"],
                SingleGoal(keyframes[10][self.robot_idx["a1"]]),
                type="place",
                frames=["table", "bottle_5"],
            ),
            Task(
                "terminal",
                ["a0", "a1"],
                SingleGoal(
                    np.concatenate(
                        [
                            keyframes[5][self.robot_idx["a0"]],
                            keyframes[11][self.robot_idx["a1"]],
                        ]
                    )
                ),
            ),
        ]

        self.collision_tolerance = 0.0000
        self.collision_resolution = 0.001

        self._set_default_safe_pose()

@register([
    ("rai.bottles", {}),
    ("rai.bottles_single", {"num_bottles": 1}),
])
class rai_ur10_arm_bottle_env(SequenceMixin, rai_ur10_arm_bottle_env_base):
    def __init__(self, num_bottles=2, skip_ik: bool = False):
        rai_ur10_arm_bottle_env_base.__init__(self, num_bottles, skip_ik=skip_ik)
        if skip_ik:
            return

        if num_bottles == 2:
            self.sequence = self._make_sequence_from_names(
                [
                    "a1_pick_b1",
                    "a2_pick_b1",
                    "a1_place_b1",
                    "a2_place_b1",
                    "a1_pick_b2",
                    "a2_pick_b2",
                    "a1_place_b2",
                    "a2_place_b2",
                    "terminal",
                ]
            )
        else:
            self.sequence = self._make_sequence_from_names(
                [
                    "a1_pick_b1",
                    "a2_pick_b1",
                    "a1_place_b1",
                    "a2_place_b1",
                    "terminal",
                ]
            )

        BaseModeLogic.__init__(self)

        # buffer for faster collision checking
        self.prev_mode = self.start_mode

@register([
    ("rai.dep_bottles", {}),
    ("rai.dep_bottles_single", {"num_bottles": 1}),
])
class rai_ur10_arm_bottle_dep_env(DependencyGraphMixin, rai_ur10_arm_bottle_env_base):
    def __init__(self, num_bottles=2, skip_ik: bool = False):
        rai_ur10_arm_bottle_env_base.__init__(self, num_bottles, skip_ik=skip_ik)
        if skip_ik:
            return

        
        if num_bottles == 2:
            self.graph = DependencyGraph()
            self.graph.add_dependency("a1_place_b1", "a1_pick_b1")
            self.graph.add_dependency("a1_pick_b2", "a1_place_b1")
            self.graph.add_dependency("a1_place_b2", "a1_pick_b2")

            self.graph.add_dependency("a2_place_b1", "a2_pick_b1")
            self.graph.add_dependency("a2_pick_b2", "a2_place_b1")
            self.graph.add_dependency("a2_place_b2", "a2_pick_b2")

            self.graph.add_dependency("terminal", "a2_place_b2")
            self.graph.add_dependency("terminal", "a1_place_b2")
        else:
            self.graph = DependencyGraph()
            self.graph.add_dependency("a1_place_b1", "a1_pick_b1")

            self.graph.add_dependency("a2_place_b1", "a2_pick_b1")

            self.graph.add_dependency("terminal", "a2_place_b1")
            self.graph.add_dependency("terminal", "a1_place_b1")

        BaseModeLogic.__init__(self)

        # buffer for faster collision checking
        self.prev_mode = self.start_mode
        

@register([
    ("rai.box_rearrangement", {}),
    ("rai.box_rearrangement_five_boxes", {"num_boxes": 5}),
    ("rai.box_rearrangement_four_robots", {"num_robots": 4}),
    ("rai.box_rearrangement_one_robot", {"num_robots": 1, "num_boxes": 2}),
    ("rai.crl_four_robots", {"num_robots": 4, "logo": True}),
    ("rai.crl_two_robots", {"num_robots": 2, "logo": True}),
])
class rai_ur10_arm_box_rearrangement_env(SequenceMixin, rai_env):
    def __init__(self, num_robots=2, num_boxes=9, logo: bool = False, skip_ik: bool = False):
        if not logo:
            self.C, actions, self.robots = rai_config.make_box_rearrangement_env(
                num_boxes=num_boxes, num_robots=num_robots, skip_ik=skip_ik
            )
        else:
            self.C, actions, self.robots = rai_config.make_crl_logo_rearrangement_env(
                num_robots=num_robots, skip_ik=skip_ik
            )

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.manipulating_env = True

        self.tasks = []

        direct_place_actions = ["pick", "place"]
        indirect_place_actions = ["pick", "place", "pick", "place"]

        action_names = {}

        obj_goal = {}

        for a in actions:
            robot = a[0]
            obj = a[1]
            keyframes = a[2]
            obj_goal[obj] = a[3]

            task_names = None
            if len(keyframes) == 2:
                task_names = direct_place_actions
            else:
                task_names = indirect_place_actions

            cnt = 0
            for t, k in zip(task_names, keyframes):
                if t == "pick":
                    ee_name = robot + "ur_vacuum"
                    self.tasks.append(
                        Task(robot + t + "_" + obj + "_" + str(cnt), [robot], SingleGoal(k), t, frames=[ee_name, obj])
                    )
                else:
                    self.tasks.append(
                        Task(robot + t + "_" + obj + "_" + str(cnt), [robot], SingleGoal(k), t, frames=["table", obj])
                    )

                cnt += 1

                if obj in action_names:
                    action_names[obj].append(self.tasks[-1].name)
                else:
                    action_names[obj] = [self.tasks[-1].name]

        self.tasks.append(Task("terminal", self.robots, SingleGoal(self.C.getJointState())))

        # initialize the sequence with picking the first object
        named_sequence = [self.tasks[0].name]
        # remove the first task from the first action sequence
        action_names[actions[0][1]].pop(0)

        # initialize the available action sequences with the first two objects
        available_action_sequences = [actions[0][1], actions[1][1]]

        robot_gripper_free = {}
        for r in self.robots:
            robot_gripper_free[r] = True

        assert self.tasks[0].name is not None
        robot_gripper_free[self.tasks[0].name[:3]] = False
        location_is_free = {}

        for k, v in obj_goal.items():
            location_is_free[k[-2:]] = False

        location_is_free[available_action_sequences[0][-2:]] = True

        while True:
            # choose an action thingy from the available action sequences at random
            obj = random.choice(available_action_sequences)

            if len(action_names[obj]) == 0:
                continue

            potential_next_task = action_names[obj][0]
            r = potential_next_task[:3]

            if len(action_names[obj]) == 2 and not location_is_free[obj_goal[obj][-2:]]:
                continue

            if "pick" in potential_next_task and not robot_gripper_free[r]:
                continue

            if "place" in potential_next_task:
                robot_gripper_free[r] = True

            if "pick" in potential_next_task:
                robot_gripper_free[r] = False

            next_task = action_names[obj].pop(0)

            if next_task[-1] == "0":
                location_is_free[obj[-2:]] = True
                if len(available_action_sequences) < len(actions):
                    available_action_sequences.append(
                        actions[len(available_action_sequences)][1]
                    )

            named_sequence.append(next_task)

            no_more_actions_available = True

            for obj, a in action_names.items():
                if len(a) > 0:
                    no_more_actions_available = False
                    break

            if no_more_actions_available:
                break

        named_sequence.append("terminal")

        self.sequence = self._make_sequence_from_names(named_sequence)

        BaseModeLogic.__init__(self)

        # buffer for faster collision checking
        self.prev_mode = self.start_mode

        self.collision_tolerance = 0.01

        self._set_default_safe_pose()

@register([
    ("rai.box_reorientation", {}),
    ("rai.box_reorientation_multi_handover", {"make_many_handover_poses": True}),
])
class rai_ur10_box_pile_cleanup_env(SequenceMixin, rai_env):
    def __init__(
        self,
        num_boxes=9,
        make_many_handover_poses: bool = False,
        skip_ik: bool = False,
    ):
        if not make_many_handover_poses:
            self.C, keyframes = rai_config.make_box_pile_env(
                num_boxes=num_boxes, sequential=True, skip_ik=skip_ik
            )
        else:
            self.C, keyframes = rai_config.make_box_pile_env(
                num_boxes=num_boxes, compute_multiple_keyframes=make_many_handover_poses,
                sequential=True, skip_ik=skip_ik,
            )

        self.robots = ["a1_", "a2_"]

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.manipulating_env = True

        self.tasks = []
        pick_task_names = ["pick", "place"]
        handover_task_names = ["pick", "handover", "place"]

        cnt = 0
        for primitive_type, robots, box_index, qs in keyframes:
            box_name = "obj" + str(box_index)
            if primitive_type == "pick":
                for t, k in zip(pick_task_names, qs[0]):
                    if t == "pick":
                        ee_name = robots[0] + "ur_vacuum"
                        self.tasks.append(
                            Task(robots[0] + t + "_" + box_name + "_" + str(cnt), robots, SingleGoal(k), t, frames=[ee_name, box_name])
                        )
                    else:
                        self.tasks.append(
                            Task(robots[0] + t + "_" + box_name + "_" + str(cnt), robots, SingleGoal(k), t, frames=["tray", box_name])
                        )

                    cnt += 1
            else:
                for t, k in zip(handover_task_names, qs[0]):
                    if t == "pick":
                        ee_name = robots[0] + "ur_vacuum"
                        self.tasks.append(
                            Task(
                                robots[0] + t + "_" + box_name + "_" + str(cnt),
                                [robots[0]],
                                SingleGoal(k[self.robot_idx[robots[0]]]),
                                t,
                                frames=[ee_name, box_name],
                            )
                        )
                    elif t == "handover":
                        ee_name = robots[1] + "ur_vacuum"
                        self.tasks.append(
                            # Task(
                            #     self.robots,
                            #     SingleGoal(k),
                            #     t,
                            #     frames=[ee_name, box_name],
                            # )
                            Task(
                                robots[0] + t + "_" + box_name + "_" + str(cnt),
                                self.robots,
                                GoalSet([q[1] for q in qs]),
                                t,
                                frames=[ee_name, box_name],
                            )
                        )
                    else:
                        self.tasks.append(
                            Task(
                                robots[0] + t + "_" + box_name + "_" + str(cnt),
                                [robots[1]],
                                SingleGoal(k[self.robot_idx[robots[1]]]),
                                t,
                                frames=["tray", box_name],
                            )
                        )

                    cnt += 1

        self.tasks.append(Task("terminal", self.robots, SingleGoal(self.C.getJointState())))

        # for t in self.tasks:
        #     arr = t.goal.sample(None)
        #     print(t.robots)
        #     print(np.array2string(np.array(arr), separator=", "))

        # self.export_tasks("tmp.txt")

        # print([t.name for t in self.tasks])

        self.sequence = self._make_sequence_from_names([t.name for t in self.tasks])

        BaseModeLogic.__init__(self)

        # buffer for faster collision checking
        self.prev_mode = self.start_mode

        self.collision_tolerance = 0.01
        self.collision_resolution = 0.02

        self._set_default_safe_pose()


@register([
    ("rai.dep_box_reorientation", {}),
    ("rai.dep_box_reorientation_handover_set", {"make_many_handover_poses": True}),
])
class rai_ur10_box_pile_cleanup_env_dep(DependencyGraphMixin, rai_env):
    def __init__(
        self,
        num_boxes=9,
        make_many_handover_poses: bool = False,
        skip_ik: bool = False,
    ):
        if not make_many_handover_poses:
            self.C, keyframes = rai_config.make_box_pile_env(
                num_boxes=num_boxes, skip_ik=skip_ik
            )
        else:
            self.C, keyframes = rai_config.make_box_pile_env(
                num_boxes=num_boxes,
                compute_multiple_keyframes=make_many_handover_poses,
                skip_ik=skip_ik,
            )

        self.robots = ["a1_", "a2_"]

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.manipulating_env = True

        self.tasks = []
        pick_task_names = ["pick", "place"]
        handover_task_names = ["pick", "handover", "place"]

        self.graph = DependencyGraph()

        last_robot_task = {}
        for r in self.robots:
            last_robot_task[r] = None

        cnt = 0
        for primitive_type, robots, box_index, qs in keyframes:
            box_name = "obj" + str(box_index)
            prev_task = None

            if primitive_type == "pick":
                for t, k in zip(pick_task_names, qs[0]):
                    task_name = robots[0] + t + "_" + box_name + "_" + str(cnt)

                    if (
                        last_robot_task[robots[0]] is not None
                        and task_name != last_robot_task[robots[0]]
                    ):
                        self.graph.add_dependency(task_name, last_robot_task[robots[0]])

                    if t == "pick":
                        ee_name = robots[0] + "ur_vacuum"
                        self.tasks.append(
                            Task(task_name, robots, SingleGoal(k), t, frames=[ee_name, box_name])
                        )
                        last_robot_task[robots[0]] = task_name
                    else:
                        self.tasks.append(
                            Task(task_name, robots, SingleGoal(k), t, frames=["tray", box_name])
                        )
                        last_robot_task[robots[0]] = task_name

                    if prev_task is not None:
                        self.graph.add_dependency(task_name, prev_task)

                    prev_task = task_name

                    cnt += 1
            else:
                for t, k in zip(handover_task_names, qs[0]):
                    task_name = robots[0] + t + "_" + box_name + "_" + str(cnt)

                    if t == "pick":
                        ee_name = robots[0] + "ur_vacuum"
                        self.tasks.append(
                            Task(
                                task_name,
                                [robots[0]],
                                SingleGoal(k[self.robot_idx[robots[0]]]),
                                t,
                                frames=[ee_name, box_name],
                            )
                        )

                        if (
                            last_robot_task[robots[0]] != task_name
                            and last_robot_task[robots[0]] is not None
                        ):
                            self.graph.add_dependency(
                                task_name, last_robot_task[robots[0]]
                            )

                        last_robot_task[robots[0]] = task_name

                    elif t == "handover":
                        ee_name = robots[1] + "ur_vacuum"
                        self.tasks.append(
                            # Task(
                            #     robots,
                            #     SingleGoal(k),
                            #     t,
                            #     frames=[ee_name, box_name],
                            # )
                            Task(
                                task_name,
                                self.robots,
                                GoalSet([q[1] for q in qs]),
                                t,
                                frames=[ee_name, box_name],
                            )
                        )

                        if (
                            last_robot_task[robots[1]] != task_name
                            and last_robot_task[robots[1]] is not None
                        ):
                            self.graph.add_dependency(
                                task_name, last_robot_task[robots[1]]
                            )

                        last_robot_task[robots[0]] = task_name
                        last_robot_task[robots[1]] = task_name

                    else:
                        task_name = robots[1] + t + "_" + box_name + "_" + str(cnt)

                        self.tasks.append(
                            Task(
                                task_name,
                                [robots[1]],
                                SingleGoal(k[self.robot_idx[robots[1]]]),
                                t,
                                frames=["tray", box_name],
                            )
                        )

                        if (
                            last_robot_task[robots[1]] != task_name
                            and last_robot_task[robots[1]] is not None
                        ):
                            self.graph.add_dependency(
                                task_name, last_robot_task[robots[1]]
                            )

                        last_robot_task[robots[1]] = task_name

                    self.tasks[-1].name = task_name

                    if prev_task is not None:
                        self.graph.add_dependency(task_name, prev_task)

                    prev_task = task_name

                    cnt += 1

        self.tasks.append(Task("terminal", self.robots, SingleGoal(self.C.getJointState())))

        for r in self.robots:
            self.graph.add_dependency("terminal", last_robot_task[r])

        BaseModeLogic.__init__(self)

        # buffer for faster collision checking
        self.prev_mode = self.start_mode

        self.collision_tolerance = 0.01
        # self.collision_resolution = 0.1

        self.spec.dependency = DependencyType.UNORDERED
        self._set_default_safe_pose()


@register("rai.pyramid")
class rai_ur10_arm_box_pyramid_appearing_parts(SequenceMixin, rai_env):
    def __init__(self, num_robots=4, num_boxes: int = 6, skip_ik: bool = False):
        self.C, keyframes, self.robots = rai_config.make_pyramid_env(
            num_robots, num_boxes, view=False, skip_ik=skip_ik
        )

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.manipulating_env = True

        self.tasks = []
        task_names = ["pick", "place"]
        for r, b, qs, g in keyframes:
            cnt = 0
            for t, k in zip(task_names, qs):
                if t == "pick":
                    ee_name = r + "gripper_center"
                    appearance_pose = np.array([0, 0, 0.6, 1, 0, 0, 0])
                    task = Task(r + t + "_" + b + "_" + str(cnt), [r], SingleGoal(k), t, frames=[ee_name, b], side_effect="make_appear", side_effect_data=appearance_pose)
                    self.tasks.append(task)
                else:
                    self.tasks.append(Task(r + t + "_" + b + "_" + str(cnt), [r], SingleGoal(k), t, frames=["table", b]))

                cnt += 1

                # if b in action_names:
                #     action_names[b].append(self.tasks[-1].name)
                # else:
                #     action_names[b] = [self.tasks[-1].name]

        self.tasks.append(Task("terminal", self.robots, SingleGoal(self.C.getJointState())))

        self.sequence = self._make_sequence_from_names([t.name for t in self.tasks])

        BaseModeLogic.__init__(self)

        # buffer for faster collision checking
        self.prev_mode = self.start_mode

        self.collision_tolerance = 0.005
        # self.collision_resolution = 0.005
        self.collision_resolution = 0.01

        self._set_default_safe_pose()


# best cost found (max): 21.45
@register([
    ("rai.box_stacking", {}),
    ("rai.ur5_box_stacking", {"robot_type": "ur5"}),
    ("rai.box_stacking_two_robots", {"num_robots": 2}),
    ("rai.box_stacking_two_robots_four_obj", {"num_robots": 2, "num_boxes": 4}),
    ("rai.box_stacking_three_robots", {"num_robots": 3}),
    ("rai.box_stacking_one_robot", {"num_robots": 1, "num_boxes": 2}),
])
class rai_ur10_arm_box_stack_env(SequenceMixin, rai_env):
    def __init__(self, num_robots=4, num_boxes: int = 8, robot_type="ur10", skip_ik: bool = False):
        self.C, keyframes, self.robots = rai_config.make_box_stacking_env(
            num_robots, num_boxes, robot_types=robot_type, skip_ik=skip_ik
        )

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.manipulating_env = True

        self.tasks = []
        task_names = ["pick", "place"]
        for r, b, qs, g in keyframes:
            cnt = 0
            for t, k in zip(task_names, qs):
                task_name = r + t + "_" + b + "_" + str(cnt)
                if t == "pick":
                    ee_name = r + "gripper_center"
                    self.tasks.append(Task(task_name, [r], SingleGoal(k), t, frames=[ee_name, b]))
                else:
                    self.tasks.append(Task(task_name, [r], SingleGoal(k), t, frames=["table", b]))

                cnt += 1

                # if b in action_names:
                #     action_names[b].append(self.tasks[-1].name)
                # else:
                #     action_names[b] = [self.tasks[-1].name]

        self.tasks.append(Task("terminal", self.robots, SingleGoal(self.C.getJointState())))

        self.sequence = self._make_sequence_from_names([t.name for t in self.tasks])

        BaseModeLogic.__init__(self)

        # buffer for faster collision checking
        self.prev_mode = self.start_mode

        self.collision_tolerance = 0.00
        # self.collision_resolution = 0.005
        self.collision_resolution = 0.01

        self._set_default_safe_pose()

# best cost found (max): 21.45
@register([
    ("rai.isolated_box_stacking", {}),
    ("rai.isolated_ur5_box_stacking", {"robot_type": "ur5"}),
    ("rai.isolated_box_stacking_two_robots", {"num_robots": 2}),
    ("rai.isolated_box_stacking_two_robots_four_obj", {"num_robots": 2, "num_boxes": 4}),
    ("rai.isolated_box_stacking_three_robots", {"num_robots": 3}),
    ("rai.isolated_box_stacking_one_robot", {"num_robots": 1, "num_boxes": 2}),
])
class rai_isolated_arm_box_stack_env(SequenceMixin, rai_env):
    def __init__(
        self,
        num_robots=8,
        num_boxes: int = 4,
        robot_type="ur10",
        skip_ik: bool = False,
    ):
        self.C, keyframes, self.robots, _ = rai_config.make_isolated_box_stacking_env(
            num_robots, num_boxes, robot_types=robot_type, skip_ik=skip_ik
        )
        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.manipulating_env = True

        self.tasks = []
        task_names = ["pick", "place"]
        for r, b, qs, g in keyframes:
            cnt = 0
            for t, k in zip(task_names, qs):
                task_name = r + t + "_" + b + "_" + str(cnt)
                if t == "pick":
                    ee_name = r + "gripper_center"
                    prefix = r[:9] # TODO: fix
                    self.tasks.append(Task(task_name, [r], SingleGoal(k), t, frames=[ee_name, b]))
                else:
                    self.tasks.append(Task(task_name, [r], SingleGoal(k), t, frames=[prefix + "table", b]))

                cnt += 1

                # if b in action_names:
                #     action_names[b].append(self.tasks[-1].name)
                # else:
                #     action_names[b] = [self.tasks[-1].name]

        self.tasks.append(Task("terminal", self.robots, SingleGoal(self.C.getJointState())))

        self.sequence = self._make_sequence_from_names([t.name for t in self.tasks])

        BaseModeLogic.__init__(self)

        # buffer for faster collision checking
        self.prev_mode = self.start_mode

        self.collision_tolerance = 0.00
        # self.collision_resolution = 0.005
        self.collision_resolution = 0.01

        self._set_default_safe_pose()


@register([
    ("rai.dep_box_stacking", {}),
    ("rai.dep_box_stacking_two_robots", {"num_robots": 2}),
    ("rai.dep_box_stacking_three_robots", {"num_robots": 3}),
])
class rai_ur10_arm_box_stack_env_dep(DependencyGraphMixin, rai_env):
    def __init__(self, num_robots=4, num_boxes: int = 8, skip_ik: bool = False):
        np.random.seed(1)
        random.seed(2)

        self.C, keyframes, self.robots = rai_config.make_box_stacking_env(
            num_robots, num_boxes, skip_ik=skip_ik
        )

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.manipulating_env = True

        self.graph = DependencyGraph()

        prev_task_names = {}
        for robot in self.robots:
            prev_task_names[robot] = None

        prev_place = None

        self.tasks = []
        task_names = ["pick", "place"]
        for r, b, qs, g in keyframes:
            cnt = 0
            for t, k in zip(task_names, qs):
                task_name = r + t + "_" + b + "_" + str(cnt)

                if t == "pick":
                    ee_name = r + "gripper_center"
                    self.tasks.append(Task(task_name, [r], SingleGoal(k), t, frames=[ee_name, b]))
                else:
                    self.tasks.append(Task(task_name, [r], SingleGoal(k), t, frames=["table", b]))

                cnt += 1

                if prev_task_names[r] is not None:
                    self.graph.add_dependency(task_name, prev_task_names[r])

                if t == "place" and prev_place is not None:
                    self.graph.add_dependency(task_name, prev_place)

                if t == "place":
                    prev_place = task_name

                prev_task_names[r] = task_name

        self.tasks.append(Task("terminal", self.robots, SingleGoal(self.C.getJointState())))

        for r in self.robots:
            self.graph.add_dependency("terminal", prev_task_names[r])

        BaseModeLogic.__init__(self)

        # self.graph.visualize()

        # buffer for faster collision checking
        self.prev_mode = self.start_mode

        self.collision_tolerance = 0.005
        self.collision_resolution = 0.01

        self.spec.dependency = DependencyType.UNORDERED
        self._set_default_safe_pose()

@register("rai.static_fr3_simple_sorting")
class rai_static_fr3_env(SequenceMixin, rai_env):
    def __init__(self, skip_ik: bool = False):
        self.C, a1_keyframes, a2_keyframes = rai_config.make_static_fr3_duo_config(
            skip_ik=skip_ik
        )

        self.robots = ["a1_right", "a2_left"]

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return
        self.manipulating_env = True

        home_pose = self.C.getJointState()

        # self.C.view(True)

        self.tasks = []

        for robot_name, [pre_pick, pre_place], obj_name, goal_name in zip(self.robots, [a1_keyframes, a2_keyframes], ["obj1", "obj2"], ["goal1", "goal2"]):
            self.tasks.extend([
                Task(
                    robot_name + "_pick",
                    [robot_name],
                    SingleGoal(pre_pick),
                    frames=[robot_name + "_fr3v2_link8", obj_name],
                    type="pick",
                ),
                Task(
                    robot_name + "_place",
                    [robot_name],
                    SingleGoal(pre_place),
                    type="place",
                    frames=["table", obj_name]
                )
            ])

        self.tasks.append(
            Task(
                "terminal",
                self.robots,
                SingleGoal(home_pose),
            ),
        )

        self.sequence = self._make_sequence_from_names(
            ["a1_right_pick", "a2_left_pick", "a1_right_place", "a2_left_place", "terminal"]
        )

        self.collision_tolerance = 0.01
        self.collision_resolution = 0.005

        BaseModeLogic.__init__(self)

        self._set_default_safe_pose()


# mobile manip
@register([
    ("rai.mobile_wall_four", {"num_robots": 4}),
    ("rai.mobile_wall_three", {"num_robots": 3}),
    ("rai.mobile_wall_two", {"num_robots": 2}),
])
class rai_mobile_manip_wall(SequenceMixin, rai_env):
    def __init__(self, num_robots=4, skip_ik: bool = False):
        self.C, keyframes = rai_config.make_mobile_manip_env(
            num_robots, skip_ik=skip_ik
        )

        self.robots = [k for k in keyframes]

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.manipulating_env = True

        self.tasks = []
        task_names = ["pick", "place"]
        for robot_prefix, robot_tasks in keyframes.items():
            for box, poses in robot_tasks:
                cnt = 0
                for t, k in zip(task_names, poses):
                    task_name = robot_prefix + t + "_" + box + "_" + str(cnt)
                    if t == "pick":
                        ee_name = robot_prefix + "gripper"
                        self.tasks.append(
                            Task(
                                task_name,
                                [robot_prefix], SingleGoal(k), t, frames=[ee_name, box]
                            )
                        )
                    else:
                        self.tasks.append(
                            Task(
                                task_name,
                                [robot_prefix], SingleGoal(k), t, frames=["table", box]
                            )
                        )

                    cnt += 1

                    # if b in action_names:
                    #     action_names[b].append(self.tasks[-1].name)
                    # else:
                    #     action_names[b] = [self.tasks[-1].name]

        self.tasks.append(Task("terminal", self.robots, SingleGoal(self.C.getJointState())))

        self.sequence = self._make_sequence_from_names([t.name for t in self.tasks])

        BaseModeLogic.__init__(self)

        # buffer for faster collision checking
        self.prev_mode = self.start_mode

        self.collision_tolerance = 0.005
        self.collision_resolution = 0.02

        self._set_default_safe_pose()

@register([
    ("rai.dep_mobile_wall_five", {"num_robots": 5}),
    ("rai.dep_mobile_wall_four", {"num_robots": 4}),
    ("rai.dep_mobile_wall_three", {"num_robots": 3}),
    ("rai.dep_mobile_wall_two", {"num_robots": 2}),
    ("rai.dep_mobile_wall_single", {"num_robots": 1}),
])
class rai_mobile_manip_wall_dep(DependencyGraphMixin, rai_env):
    def __init__(self, num_robots=3, skip_ik: bool = False):
        self.C, keyframes = rai_config.make_mobile_manip_env(
            num_robots, skip_ik=skip_ik
        )

        self.robots = [k for k in keyframes]

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.manipulating_env = True

        self.graph = DependencyGraph()

        self.tasks = []
        task_names = ["pick", "place"]
        cnt = 0
        for robot_prefix, robot_tasks in keyframes.items():
            prev_task_name = None
            for box, poses in robot_tasks:
                for t, k in zip(task_names, poses):
                    task_name = robot_prefix + t + "_" + box + "_" + str(cnt)

                    if t == "pick":
                        ee_name = robot_prefix + "gripper"
                        self.tasks.append(
                            Task(
                                task_name,
                                [robot_prefix], SingleGoal(k), t, frames=[ee_name, box]
                            )
                        )
                    else:
                        self.tasks.append(
                            Task(
                                task_name,
                                [robot_prefix], SingleGoal(k), t, frames=["table", box]
                            )
                        )

                    if prev_task_name is not None:
                        self.graph.add_dependency(task_name, prev_task_name)

                    prev_task_name = task_name
                    cnt += 1

            self.graph.add_dependency("terminal", prev_task_name)

        self.tasks.append(Task("terminal", self.robots, SingleGoal(self.C.getJointState())))

        # random.shuffle(self.tasks)

        # self.graph.visualize()

        # for t in self.tasks:
        #     print(t.name)

        BaseModeLogic.__init__(self)

        # buffer for faster collision checking
        self.prev_mode = self.start_mode

        self.collision_tolerance = 0.005
        self.collision_resolution = 0.02

        self.spec.dependency = DependencyType.UNORDERED
        self._set_default_safe_pose()



# mobile manip
@register([
    ("rai.mobile_wall_small", {"num_robots": 6}),
])
class rai_mobile_manip_wall(SequenceMixin, rai_env):
    def __init__(self, num_robots=4, wall_x=4, wall_z=3, skip_ik: bool = False):
        self.C, keyframes, sequenced_keyframes = (
            rai_config.make_mobile_manip_with_small_stones_env(
                num_robots, wall_x, wall_z, skip_ik=skip_ik
            )
        )

        self.robots = [k for k in keyframes]

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.manipulating_env = True
        
        self.tasks = []
        task_names = ["pick", "place"]
        for robot_prefix, box, poses in sequenced_keyframes:
            cnt = 0
            for t, k in zip(task_names, poses):
                task_name = robot_prefix + t + "_" + box + "_" + str(cnt)
                if t == "pick":
                    ee_name = robot_prefix + "gripper"
                    self.tasks.append(
                        Task(
                            task_name,
                            [robot_prefix], SingleGoal(k), t, frames=[ee_name, box]
                        )
                    )
                else:
                    self.tasks.append(
                        Task(
                            task_name,
                            [robot_prefix], SingleGoal(k), t, frames=["table", box]
                        )
                    )

                cnt += 1

                # if b in action_names:
                #     action_names[b].append(self.tasks[-1].name)
                # else:
                #     action_names[b] = [self.tasks[-1].name]

        self.tasks.append(Task("terminal", self.robots, SingleGoal(self.C.getJointState())))

        self.sequence = self._make_sequence_from_names([t.name for t in self.tasks])

        BaseModeLogic.__init__(self)

        # buffer for faster collision checking
        self.prev_mode = self.start_mode

        self.collision_tolerance = 0.005
        self.collision_resolution = 0.02

        self._set_default_safe_pose()


@register("rai.mobile_strut")
class rai_mobile_strut_assembly_env(SequenceMixin, rai_env):
    def __init__(self, skip_ik: bool = False):
        self.C, self.robots, keyframes = rai_config.make_strut_assembly_problem(
            skip_ik=skip_ik
        )

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.manipulating_env = True

        self.tasks = []
        task_names = ["pick", "place"]
        for r, ee_name, b, qs, appearance_pose in keyframes:
            cnt = 0
            for t, k in zip(task_names, qs):
                task_name = r + t + "_" + b + "_" + str(cnt)
                if t == "pick":
                    task = Task(task_name, [r], SingleGoal(k), t, frames=[ee_name, b], side_effect="make_appear", side_effect_data=appearance_pose)
                    self.tasks.append(task)
                else:
                    self.tasks.append(Task(task_name, [r], SingleGoal(k), t, frames=["table", b]))

                cnt += 1

                # if b in action_names:
                #     action_names[b].append(self.tasks[-1].name)
                # else:
                #     action_names[b] = [self.tasks[-1].name]

        self.tasks.append(Task("terminal", self.robots, SingleGoal(self.C.getJointState())))

        self.sequence = self._make_sequence_from_names([t.name for t in self.tasks])

        BaseModeLogic.__init__(self)

        # buffer for faster collision checking
        self.prev_mode = self.start_mode

        self.collision_tolerance = 0.005
        self.collision_resolution = 0.005

        self._set_default_safe_pose()


@register("rai.strut_assembly")
class rai_abb_arm_strut_assembly_env(SequenceMixin, rai_env):
    def __init__(self, skip_ik: bool = False):
        self.C, self.robots, keyframes = rai_config.make_strut_nccr_env(skip_ik=skip_ik)

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.manipulating_env = True

        self.tasks = []
        task_names = ["pick", "place"]
        for r, ee_name, b, qs, appearance_pose in keyframes:
            cnt = 0
            for t, k in zip(task_names, qs):
                task_name = r + t + "_" + b + "_" + str(cnt)
                if t == "pick":
                    task = Task(task_name, [r], SingleGoal(k), t, frames=[ee_name, b], side_effect="make_appear", side_effect_data=appearance_pose)
                    self.tasks.append(task)
                else:
                    self.tasks.append(Task(task_name, [r], SingleGoal(k), t, frames=["table", b]))

                cnt += 1

                # if b in action_names:
                #     action_names[b].append(self.tasks[-1].name)
                # else:
                #     action_names[b] = [self.tasks[-1].name]

        self.tasks.append(Task("terminal", self.robots, SingleGoal(self.C.getJointState())))

        self.sequence = self._make_sequence_from_names([t.name for t in self.tasks])

        BaseModeLogic.__init__(self)

        # buffer for faster collision checking
        self.prev_mode = self.start_mode

        self.collision_tolerance = 0.005
        self.collision_resolution = 0.005

        self._set_default_safe_pose()

@register([
    ("rai.three_robot_truss", {"assembly_name": "three_robot_truss"}),
    ("rai.spiral_tower", {"assembly_name": "spiral_tower"}),
    ("rai.spiral_tower_two", {"assembly_name": "spiral_tower_two"}),
    ("rai.cube_four", {"assembly_name": "cube_four"}),
    ("rai.extreme_beam_test", {"assembly_name": "extreme_beam_test"}),
])
class rai_coop_tamp_architecture(SequenceMixin, rai_env):
    def __init__(self, assembly_name, skip_ik: bool = False):
        self.C, self.robots, keyframes = rai_config.coop_tamp_architecture_env(
            assembly_name=assembly_name, skip_ik=skip_ik
        )

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        self.manipulating_env = True

        self.tasks = []
        task_names = ["pick", "place"]
        for r, ee_name, b, qs, appearance_pose in keyframes:
            cnt = 0
            for t, k in zip(task_names, qs):
                task_name = r + t + "_" + b + "_" + str(cnt)
                if t == "pick":
                    task = Task(task_name, [r], SingleGoal(k), t, frames=[ee_name, b], side_effect="make_appear", side_effect_data=appearance_pose)
                    self.tasks.append(task)
                else:
                    self.tasks.append(Task(task_name, [r], SingleGoal(k), t, frames=["table", b]))

                cnt += 1

                # if b in action_names:
                #     action_names[b].append(self.tasks[-1].name)
                # else:
                #     action_names[b] = [self.tasks[-1].name]

        self.tasks.append(Task("terminal", self.robots, SingleGoal(self.C.getJointState())))

        self.sequence = self._make_sequence_from_names([t.name for t in self.tasks])

        BaseModeLogic.__init__(self)

        # buffer for faster collision checking
        self.prev_mode = self.start_mode

        self.collision_tolerance = 0.005
        self.collision_resolution = 0.005

        self._set_default_safe_pose()

@register("rai.dual_ur5")
class rai_dual_ur5(SequenceMixin, rai_env):
    def __init__(self, num_repetitions: int = 2, skip_ik: bool = False):
        self.C, [r1_pose, r2_pose] = rai_config.make_rai_dual_ur5_env(skip_ik=skip_ik)

        self.robots = ["a1", "a2"]
        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        home_pose = self.C.getJointState()

        p1 = r1_pose[0]
        p2 = r2_pose[0]

        goal_tasks = []
        sequence_names = []
        for rep in range(num_repetitions):
            suffix = f"_{rep + 1}" if num_repetitions > 1 else ""
            a1_name = f"a1_goal{suffix}"
            a2_name = f"a2_goal{suffix}"
            goal_tasks.append(Task(a1_name, ["a1"], SingleGoal(np.array(p1))))
            goal_tasks.append(Task(a2_name, ["a2"], SingleGoal(np.array(p2))))
            sequence_names += [a1_name, a2_name]

        self.tasks = goal_tasks + [
            Task("terminal", self.robots, SingleGoal(home_pose)),
        ]

        self.sequence = self._make_sequence_from_names(sequence_names + ["terminal"])


        self.collision_tolerance = 0.01
        self.collision_resolution = 0.01

        BaseModeLogic.__init__(self)

        self._set_default_safe_pose()


@register("rai.quad_ur5")
class rai_quad_ur5(SequenceMixin, rai_env):
    def __init__(self, num_repetitions: int = 2, skip_ik: bool = False):
        self.C, [r1_pose, r2_pose, r3_pose, r4_pose] = rai_config.make_rai_quad_ur5_env(
            skip_ik=skip_ik
        )

        self.robots = ["a1", "a2", "a3", "a4"]
        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        home_pose = self.C.getJointState()

        p1 = r1_pose[0]
        p2 = r2_pose[0]
        p3 = r3_pose[0]
        p4 = r4_pose[0]

        goal_tasks = []
        sequence_names = []
        for rep in range(num_repetitions):
            suffix = f"_{rep + 1}" if num_repetitions > 1 else ""
            a1_name = f"a1_goal{suffix}"
            a2_name = f"a2_goal{suffix}"
            a3_name = f"a3_goal{suffix}"
            a4_name = f"a4_goal{suffix}"
            goal_tasks.append(Task(a1_name, ["a1"], SingleGoal(np.array(p1))))
            goal_tasks.append(Task(a2_name, ["a2"], SingleGoal(np.array(p2))))
            goal_tasks.append(Task(a3_name, ["a3"], SingleGoal(np.array(p3))))
            goal_tasks.append(Task(a4_name, ["a4"], SingleGoal(np.array(p4))))
            sequence_names += [a1_name, a2_name, a3_name, a4_name] 

        self.tasks = goal_tasks + [
            Task("terminal", self.robots, SingleGoal(home_pose)),
        ]

        self.sequence = self._make_sequence_from_names(sequence_names + ["terminal"])


        self.collision_tolerance = 0.01
        self.collision_resolution = 0.01

        BaseModeLogic.__init__(self)

        self._set_default_safe_pose()


# @register()
class rai_tower_of_hanoi(SequenceMixin, rai_env):
    def __init__(num_robots: int = 4):
        self.C = rai_config.make_tower_of_hanoi_env()

        rai_env.__init__(self)

        self.manipulating_env = True

        self.tasks = []
        
        self.tasks.append(Task("terminal", self.robots, SingleGoal(self.C.getJointState())))

        self.sequence = self._make_sequence_from_names([t.name for t in self.tasks])

        BaseModeLogic.__init__(self)

        # buffer for faster collision checking
        self.prev_mode = self.start_mode

        self.collision_tolerance = 0.005
        self.collision_resolution = 0.005

        self._set_default_safe_pose()




def export_env(env: rai_env):
    # export scene
    rai_env.C.writeURDF()

    # export dependency graph/sequence
    ## export computed exact keyframes
    pass


def load_env_from_file(filepath):
    pass
