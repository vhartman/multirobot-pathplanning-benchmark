import robotic as ry
import numpy as np
import random

from typing import List, Dict, Optional
from numpy.typing import NDArray

from multi_robot_multi_goal_planning.problems.core.dependency_graph import DependencyGraph

from . import builders as rai_config
from ...core.configuration import config_dist

# from multi_robot_multi_goal_planning.problems.rai_config import *
from ...planning_env import (
    BaseModeLogic,
    SequenceMixin,
    DependencyGraphMixin,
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
from ...core.goals import SingleGoal, GoalSet, GoalRegion, ConditionalGoal
from ..base import rai_env
from ...core.constraints import (
    AffineConfigurationSpaceInequalityConstraint,
    RelativeAffineTaskSpaceEqualityConstraint,
    AffineTaskSpaceEqualityConstraint,
    AffineTaskSpaceInequalityConstraint,
    AffineConfigurationSpaceEqualityConstraint,
    AffineFrameOrientationConstraint,
    AffineRelativeFrameOrientationConstraint,
    FrameAxisConeConstraint,
    relative_pose,
)

from ...core.registry import register

@register([
    ('rai.ur5_shared_rail', {'kind':'rail','num_robots':3}),
    ('rai.ur5_shared_rail_2', {'kind':'rail','num_robots':2}),
    ('rai.ur5_mobile_corridor', {'kind':'corridor','corridor_width':.24}),
    ('rai.ur5_mobile_corridor_wide', {'kind':'corridor','corridor_width':.6}),
    ('rai.ur5_mobile_tapered', {'kind':'corridor','corridor_shape':'tapered'}),
    ('rai.ur5_shared_rail_fixed_3', {'kind':'rail','num_robots':3,'rail_length':3.6,'compact':True}),
    ('rai.ur5_shared_rail_fixed_4', {'kind':'rail','num_robots':4,'rail_length':3.6,'compact':True}),
    ('rai.ur5_shared_rail_fixed_5', {'kind':'rail','num_robots':5,'rail_length':3.6,'compact':True}),
    ('rai.ur5_shared_rail_linked_4', {'kind':'rail','num_robots':4,'rail_length':3.6,'compact':True,'maximum_spacing':.78}),
])
class AffinePickPlace(SequenceMixin, rai_env):
    """Linear operating envelopes with ordinary collision-checked manipulation."""
    def __init__(self, kind='rail', num_robots=3, corridor_width=.24, objects_per_robot=4,
                 rail_length=None, compact=False, corridor_shape='rectangle',maximum_spacing=None,
                 skip_ik: bool = False):
        self.C,self.robots,keyframes,self.affine_scene = rai_config.make_affine_pick_place_env(
            kind,num_robots,corridor_width,objects_per_robot,rail_length,compact,corridor_shape,
            skip_ik=skip_ik)
        self.affine_scene['maximum_spacing']=maximum_spacing
        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return
        self.manipulating_env=True
        n=len(self.start_pos.state())
        G=[];h=[]
        if kind=='rail':
            for left,right in zip(self.robots,self.robots[1:]):
                row=np.zeros(n);row[self.robot_idx[left][0]]=1;row[self.robot_idx[right][0]]=-1
                G.append(row);h.append(-self.affine_scene['minimum_spacing'])
                if maximum_spacing is not None:
                    # A finite inter-carriage cable span, in addition to the
                    # minimum safety clearance; still a convex linear region.
                    G.append(-row);h.append(maximum_spacing)
            self.constraints=[AffineConfigurationSpaceInequalityConstraint(np.asarray(G).reshape(-1,n),np.array(h))]
        else:
            angle=self.affine_scene['angle']
            along=np.array([np.cos(angle),np.sin(angle)])
            across=np.array([-np.sin(angle),np.cos(angle)])
            taper=self.affine_scene['taper']
            for direction,bound in ((along,1.35),(-along,1.35),(across+taper*along,corridor_width/2),(-across+taper*along,corridor_width/2)):
                row=np.zeros(n);row[:2]=direction;G.append(row);h.append(bound)
            row=np.zeros((1,n));row[0,2]=1
            self.constraints=[AffineConfigurationSpaceInequalityConstraint(np.asarray(G).reshape(-1,n),np.array(h)),
                              AffineConfigurationSpaceEqualityConstraint(row,np.array([angle]))]
        self.tasks=[]
        # Alternate robots between transfers, so they repeatedly have to make
        # room rather than finishing one robot's entire workload at a time.
        for robot,obj,(pick,place) in sorted(keyframes,key=lambda item:(int(item[1].split('_')[-1]),item[0])):
            self.tasks.extend([
                Task(f'pick_{obj}',[robot],SingleGoal(pick),'pick',frames=[robot+'ur_gripper',obj]),
                Task(f'place_{obj}',[robot],SingleGoal(place),'place',frames=['table',obj])])
        self.tasks.append(Task('terminal',self.robots,SingleGoal(self.start_pos.state().copy())))
        self.sequence=self._make_sequence_from_names([task.name for task in self.tasks])
        self.collision_tolerance=.001
        self.collision_resolution=.005
        BaseModeLogic.__init__(self)
        self._set_default_safe_pose()
        self.spec.constraints=ConstraintType.CONSTRAINED
        if kind=='corridor':self.spec.agent_type=AgentType.SINGLE_AGENT


@register("rai.constrained_pose")
class rai_two_dim_env_pose_constraint(SequenceMixin, rai_env):
    def __init__(self):
        self.C = rai_config.make_2d_rai_env_no_obs(agents_can_rotate=True)
        # self.C.view(True)

        self.robots = ["a1", "a2"]

        rai_env.__init__(self)

        home_pose = self.C.getJointState()

        self.tasks = [
            Task(
                "joint_pick",
                ["a1"],
                SingleGoal(np.array([-0.5, -0.5, 0])), constraints=[AffineConfigurationSpaceEqualityConstraint(np.array([[0, 0, 1, 0, 0, 0]]), np.array([0]), 0) ]
            ),
            Task(
                "joint_place",
                ["a2"],
                SingleGoal(np.array([0.5, 0.5, 0])),
            ),
            # terminal mode
            Task(
                "terminal",
                ["a1", "a2"],
                SingleGoal(home_pose),
            ),
        ]

        self.sequence = self._make_sequence_from_names(
            ["joint_pick", "joint_place", "terminal"]
        )

        self.collision_tolerance = 0.001
        self.collision_resolution = 0.005

        BaseModeLogic.__init__(self)

        self.spec.manipulation = ManipulationType.STATIC
        self._set_default_safe_pose()


@register([
    ("rai.constrained_relative_pose", {}),
    ("rai.constrained_relative_pose_with_obstacle", {'obstacle': True}),
])
class rai_two_dim_env_relative_pose_constraint(SequenceMixin, rai_env):
    def __init__(self, obstacle=False):
        self.C = rai_config.make_2d_rai_env_no_obs(agents_can_rotate=True)
        # self.C.view(True)

        if obstacle:
            self.C.addFrame("obs").setParent(self.C.getFrame("table")).setPosition(
                self.C.getFrame("table").getPosition() + [0, 0, 0.07]
            ).setShape(ry.ST.box, size=[0.2, 0.5 - 0.001, 0.06]).setContact(
                1
            ).setColor([0, 0, 0]).setJoint(ry.JT.rigid)

        # self.C.view(True)

        self.robots = ["a1", "a2"]

        rai_env.__init__(self)

        joint_goal = np.array([-0.5, -0.25, 0, -0.5, 0.25, 0])
        rel_movement_end = np.array([0.5, 0.25, np.pi, 0.5, -0.25, np.pi])

        home_pose = self.C.getJointState()

        self.C.setJointState(joint_goal)
        a1_pose = self.C.getFrame("a1").getPose()
        a2_pose = self.C.getFrame("a2").getPose()
        rel_pose = relative_pose(a1_pose, a2_pose)[:, None]

        self.C.setJointState(home_pose)

        pose_projection_matrix = np.zeros((3, 7))
        pose_projection_matrix[0, 0] = 1
        pose_projection_matrix[1, 1] = 1
        pose_projection_matrix[2, 2] = 1

        self.tasks = [
            # joint
            Task(
                "joint_pick",
                ["a1", "a2"],
                SingleGoal(joint_goal),
            ),
            Task(
                "joint_place",
                ["a1", "a2"],
                SingleGoal(rel_movement_end), constraints=[
                    RelativeAffineTaskSpaceEqualityConstraint(["a1", "a2"], pose_projection_matrix, rel_pose, 1e-2),
                    AffineRelativeFrameOrientationConstraint(["a1", "a2"], "y", np.array([0, 1, 0]), 5e-2)
                    # AffineRelativeFrameOrientationConstraint(["a1", "a2"], "y", np.array([0, 0, 0]), 1e-3)
                ]
            ),            
            # terminal mode
            Task(
                "terminal",
                ["a1", "a2"],
                SingleGoal(home_pose),
            ),
        ]

        self.sequence = self._make_sequence_from_names(
            ["joint_pick", "joint_place", "terminal"]
        )

        self.collision_tolerance = 0.001
        self.collision_resolution = 0.005

        BaseModeLogic.__init__(self)

        self.spec.manipulation = ManipulationType.STATIC
        self._set_default_safe_pose()


@register([
    ("rai.grasping", {}),
    ("rai.grasping_with_obstacle", {'obstacle': True}),
])
class rai_two_arm_grasping(SequenceMixin, rai_env):
    def __init__(self, obstacle=False, skip_ik: bool = False):
        self.C, self.robots, keyframes = rai_config.make_bimanual_grasping_env(
            obstacle, skip_ik=skip_ik
        )
        # self.C.view(True)

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        pick_pose = keyframes[0]
        place_pose = keyframes[-1]

        home_pose = self.C.getJointState()

        self.C.setJointState(pick_pose)
        a1_pose = self.C.getFrame("a1_ur_ee_marker").getPose()
        a2_pose = self.C.getFrame("a2_ur_ee_marker").getPose()
        rel_pose = relative_pose(a1_pose, a2_pose)[:, None]

        self.C.setJointState(home_pose)

        pose_projection_matrix = np.zeros((3, 7))
        pose_projection_matrix[0, 0] = 1
        pose_projection_matrix[1, 1] = 1
        pose_projection_matrix[2, 2] = 1

        self.manipulating_env = True

        self.tasks = [
            # joint
            Task(
                "joint_pick",
                self.robots,
                SingleGoal(pick_pose),
                type="pick", 
                frames=["a1_ur_ee_marker", "obj1"],
            ),
            Task(
                "joint_place",
                self.robots,
                SingleGoal(place_pose),
                type="place", 
                frames=["table", "obj1"],
                constraints=[
                    RelativeAffineTaskSpaceEqualityConstraint(["a1_ur_ee_marker", "a2_ur_ee_marker"], pose_projection_matrix,  rel_pose, 2e-2),
                    AffineRelativeFrameOrientationConstraint(["a1_ur_ee_marker", "a2_ur_ee_marker"], "y", np.array([0, 0, 1]), 5e-2),
                    AffineRelativeFrameOrientationConstraint(["a1_ur_ee_marker", "a2_ur_ee_marker"], "z", np.array([0, -1, 0]), 5e-2)
                    # AffineRelativeFrameOrientationConstraint(["a1_ur_ee_marker", "a2_ur_ee_marker"], "y", np.array([1, -1, 0]), 5e-2),
                    # AffineRelativeFrameOrientationConstraint(["a1_ur_ee_marker", "a2_ur_ee_marker"], "z", np.array([-1, -1, 0]), 5e-2)
                ]
            ),            
            # terminal mode
            Task(
                "terminal",
                self.robots,
                SingleGoal(home_pose),
            ),
        ]

        self.sequence = self._make_sequence_from_names(
            ["joint_pick", "joint_place", "terminal"]
        )

        self.collision_tolerance = 0.001
        self.collision_resolution = 0.005

        BaseModeLogic.__init__(self)

        self.spec.manipulation = ManipulationType.STATIC
        self._set_default_safe_pose()


        # for _ in range(1000):
        #     q = self.sample_config_uniform_in_limits()

        #     for constraint in self.tasks[1].constraints:
        #         if constraint.is_fulfilled(q, )
        #         self.show_config(q)


@register("rai.four_arm_stacking")
class rai_four_arm_stacking(SequenceMixin, rai_env):
    def __init__(self, skip_ik: bool = False):
        self.C, self.robots, sequence, keyframes = rai_config.make_four_arm_stacking(
            skip_ik=skip_ik
        )
        # self.C.view(True)

        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        home_pose = self.C.getJointState()
        self.manipulating_env = True

        self.tasks = []
        named_sequence = []

        for obj in sequence:
            r = keyframes[obj][0]
            poses = keyframes[obj][1]
            
            if len(r) == 1:
                pick_task = Task(
                    f"single_pick_{obj}",
                    r,
                    SingleGoal(poses[0]),
                    type="pick",
                    frames=[f"{r[0]}ur_ee_marker", obj]
                )
                place_task = Task(
                    f"single_place_{obj}",
                    r,
                    SingleGoal(poses[1]),
                    type="place",
                    frames=["table", obj]
                )
                self.tasks.append(pick_task)
                self.tasks.append(place_task)

                named_sequence.append(f"single_pick_{obj}")
                named_sequence.append(f"single_place_{obj}")
            else:
                pose_projection_matrix = np.zeros((3, 7))
                pose_projection_matrix[0, 0] = 1
                pose_projection_matrix[1, 1] = 1
                pose_projection_matrix[2, 2] = 1

                self.C.setJointState(poses[0][:6], self.robot_joints[r[0]])
                self.C.setJointState(poses[0][6:], self.robot_joints[r[1]])
                # self.C.view(True)
                a1_pose = self.C.getFrame(f"{r[0]}ur_ee_marker").getPose()
                a2_pose = self.C.getFrame(f"{r[1]}ur_ee_marker").getPose()
                rel_pose = relative_pose(a1_pose, a2_pose)[:, None]
                self.C.setJointState(home_pose)

                pick_task = Task(
                    f"joint_pick_{obj}",
                    r,
                    SingleGoal(poses[0]),
                    type="pick",
                    frames=[f"{r[0]}ur_ee_marker", obj]
                )
                place_task = Task(
                    f"joint_place_{obj}",
                    r,
                    SingleGoal(poses[1]),
                    type="place",
                    frames=["table", obj],
                    constraints=[
                        RelativeAffineTaskSpaceEqualityConstraint([f"{r[0]}ur_ee_marker", f"{r[1]}ur_ee_marker"], pose_projection_matrix,  rel_pose, 1e-2),
                        AffineRelativeFrameOrientationConstraint([f"{r[0]}ur_ee_marker", f"{r[1]}ur_ee_marker"], "x", np.array([1, 0, 0]), 5e-2),
                        # AffineRelativeFrameOrientationConstraint([f"{r[0]}ur_ee_marker", f"{r[1]}ur_ee_marker"], "z", np.array([0, -1, 0]), 5e-1)
                        # AffineRelativeFrameOrientationConstraint(["a1_ur_ee_marker", "a2_ur_ee_marker"], "y", np.array([1, -1, 0]), 5e-2),
                        # AffineRelativeFrameOrientationConstraint(["a1_ur_ee_marker", "a2_ur_ee_marker"], "z", np.array([-1, -1, 0]), 5e-2)
                    ]
                )
                self.tasks.append(pick_task)
                self.tasks.append(place_task)
                
                named_sequence.append(f"joint_pick_{obj}")
                named_sequence.append(f"joint_place_{obj}")
            
        self.tasks.append(
            Task(
                "terminal",
                self.robots,
                SingleGoal(home_pose),
            )
        )
        named_sequence.append("terminal")

        self.sequence = self._make_sequence_from_names(
            named_sequence
        )

        self.collision_tolerance = 0.01
        self.collision_resolution = 0.01

        BaseModeLogic.__init__(self)

        self.spec.manipulation = ManipulationType.STATIC
        self._set_default_safe_pose()


# best cost found (max): 21.45
@register([
    ("rai.constrained_box_stacking", {}),
    ("rai.constrained_box_stacking_two_robots", {"num_robots": 2}),
    ("rai.constrained_box_stacking_two_robots_four_obj", {"num_robots": 2, "num_boxes": 4}),
    ("rai.constrained_box_stacking_three_robots", {"num_robots": 3}),
    ("rai.constrained_box_stacking_three_robots_four_obj", {"num_robots": 3, "num_boxes": 4}),
    ("rai.constrained_box_stacking_one_robot", {"num_robots": 1, "num_boxes": 2}),
])
class rai_ur10_arm_box_stack_constrained_env(SequenceMixin, rai_env):
    def __init__(self, num_robots=4, num_boxes: int = 8, skip_ik: bool = False):
        self.C, keyframes, self.robots = rai_config.make_box_stacking_env(
            num_robots, num_boxes, skip_ik=skip_ik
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
                    self.tasks.append(Task(task_name, [r], SingleGoal(k), t, frames=["table", b], constraints=[AffineFrameOrientationConstraint(b, "z", np.array([0, 0, 1]), np.array([1e-2]))]))

                cnt += 1

        self.tasks.append(Task("terminal", self.robots, SingleGoal(self.C.getJointState())))

        self.sequence = self._make_sequence_from_names([t.name for t in self.tasks])

        BaseModeLogic.__init__(self)

        self.prev_mode = self.start_mode

        self.collision_tolerance = 0.00
        self.collision_resolution = 0.01

        self._set_default_safe_pose()


@register("rai.husky_reach")
class rai_husky_reach(SequenceMixin, rai_env):
    def __init__(self, skip_ik: bool = False):
        self.C, kl, kr = rai_config.make_goto_husky_env(skip_ik=skip_ik)

        self.robots = ["a1", "a2"]
        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return
        self.manipulating_env = True

        home_pose = self.C.getJointState()

        lhs_constraint = np.zeros((3, 2*9), dtype=int)
        lhs_constraint[0, [0, 9]] = [1, -1]
        lhs_constraint[1, [1, 10]] = [1, -1]
        lhs_constraint[2, [2, 11]] = [1, -1]

        rhs_constraint = np.zeros((3, 1))

        self.constraints = [AffineConfigurationSpaceEqualityConstraint(lhs_constraint, rhs_constraint)]

        self.tasks = [
            # joint
            Task(
                "r1_reach",
                ["a1"],
                GoalSet(kl),
            ),
            Task(
                "r2_reach",
                ["a2"],
                GoalSet(kr),
            ),
            # terminal mode
            Task(
                "terminal",
                self.robots,
                SingleGoal(home_pose),
            ),
        ]
        
        self.sequence = self._make_sequence_from_names(
            ["r1_reach", "r2_reach", "terminal"]
        )

        self.collision_tolerance = 0.01
        self.collision_resolution = 0.005

        BaseModeLogic.__init__(self)

        self._set_default_safe_pose()

        # for _ in range(100):
        #     q = self.sample_config_uniform_in_limits()
        #     q[1][0] = q[0][0]
        #     q[1][1] = q[0][1]
        #     q[1][2] = q[0][2]
        #     print(q.state())
        #     print(len(q.state()))
        #     self.show_config(q)

@register("rai.husky_single_arm_stacking")
class rai_single_arm_husky_stacking(SequenceMixin, rai_env):
    def __init__(self, skip_ik: bool = False):
        self.C, [k1, k2, k3, k4] = rai_config.make_husky_single_arm_box_stacking_env(
            skip_ik=skip_ik
        )

        self.robots = ["a1", "a2"]
        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return
        self.manipulating_env = True

        home_pose = self.C.getJointState()

        lhs_constraint = np.zeros((3, 2*9), dtype=int)
        lhs_constraint[0, [0, 9]] = [1, -1]
        lhs_constraint[1, [1, 10]] = [1, -1]
        lhs_constraint[2, [2, 11]] = [1, -1]

        rhs_constraint = np.zeros((3, 1))

        self.constraints = [AffineConfigurationSpaceEqualityConstraint(lhs_constraint, rhs_constraint)]

        self.tasks = [
            # joint
            Task(
                "r1_pick_0",
                ["a1"],
                SingleGoal(k1[0]),
                "pick",
                frames=["a1_ur_vacuum", "obj0"],
            ),
            Task(
                "r1_place_0",
                ["a1"],
                SingleGoal(k1[1]),
                "place",
                frames=["table", "obj0"],
            ),
            Task(
                "r2_pick_0",
                ["a2"],
                SingleGoal(k2[0]),
                "pick",
                frames=["a2_ur_vacuum", "obj1"],
            ),
            Task(
                "r2_place_0",
                ["a2"],
                SingleGoal(k2[1]),
                "place",
                frames=["table", "obj1"],
            ),
            Task(
                "r1_pick_1",
                ["a1"],
                SingleGoal(k3[0]),
                "pick",
                frames=["a1_ur_vacuum", "obj2"],
            ),
            Task(
                "r1_place_1",
                ["a1"],
                SingleGoal(k3[1]),
                "place",
                frames=["table", "obj2"],
                constraints=[]
            ),
            Task(
                "r2_pick_1",
                ["a2"],
                SingleGoal(k4[0]),
                "pick",
                frames=["a2_ur_vacuum", "obj3"],
            ),
            Task(
                "r2_place_1",
                ["a2"],
                SingleGoal(k4[1]),
                "place",
                frames=["table", "obj3"],
                constraints=[]
            ),
            # terminal mode
            Task(
                "terminal",
                self.robots,
                SingleGoal(home_pose),
            ),
        ]
        
        self.sequence = self._make_sequence_from_names(
            ["r1_pick_0", "r1_place_0", "r2_pick_0", "r1_pick_1", "r2_place_0", "r1_place_1", "r2_pick_1", "r2_place_1", "terminal"]
        )

        self.collision_tolerance = 0.01
        self.collision_resolution = 0.005

        BaseModeLogic.__init__(self)

        self._set_default_safe_pose()


@register(
    [
        ("rai.husky_bimanual_stacking", {}),
        ("rai.husky_bimanual_stacking_multi_ik", {"num_ik": 8}),
    ]
)
class rai_bimanual_husky_stacking(SequenceMixin, rai_env):
    def __init__(self, skip_ik: bool = False, num_ik: int = 1):
        self.C, keyframes_all = rai_config.make_husky_bimanual_box_stacking_env(
            skip_ik=skip_ik, num_ik=num_ik
        )
        [k1, k2, k3, k4] = keyframes_all

        self.robots = ["a1", "a2"]
        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return
        self.manipulating_env = True

        home_pose = self.C.getJointState()

        lhs_constraint = np.zeros((3, 2*9), dtype=int)
        lhs_constraint[0, [0, 9]] = [1, -1]
        lhs_constraint[1, [1, 10]] = [1, -1]
        lhs_constraint[2, [2, 11]] = [1, -1]

        rhs_constraint = np.zeros((3, 1))

        self.constraints = [AffineConfigurationSpaceEqualityConstraint(lhs_constraint, rhs_constraint)]

        def get_picking_constraints(keyframe):
            self.C.setJointState(keyframe)
            a1_pose = self.C.getFrame("a1_ur_ee_marker").getPose()
            a2_pose = self.C.getFrame("a2_ur_ee_marker").getPose()
            rel_pose = relative_pose(a1_pose, a2_pose)[:, None]
            # rel_pos = self.C.getFrame("a2_ur_ee_marker").getPose() - self.C.getFrame("a1_ur_ee_marker").getPose()

            pose_projection_matrix = np.zeros((3, 7))
            pose_projection_matrix[0, 0] = 1
            pose_projection_matrix[1, 1] = 1
            pose_projection_matrix[2, 2] = 1
            position_constraint = RelativeAffineTaskSpaceEqualityConstraint(["a1_ur_ee_marker", "a2_ur_ee_marker"], pose_projection_matrix,  rel_pose, 1e-2)

            orientation_constraint_1 = AffineRelativeFrameOrientationConstraint(["a1_ur_ee_marker", "a2_ur_ee_marker"], "x", np.array([-1, 0, 0]), 1e-1)
            # orientation_constraint_2 = AffineRelativeFrameOrientationConstraint(["a1_ur_ee_marker", "a2_ur_ee_marker"], "z", np.array([0, -1, 0]), 5e-1)

            constraints = [position_constraint, orientation_constraint_1]

            return constraints

        def _wrap_husky_goal(entry):
            if isinstance(entry, list):
                return SingleGoal(entry[0]) if len(entry) == 1 else GoalSet(list(entry))
            return SingleGoal(entry)

        def _witness(entry):
            return entry[0] if isinstance(entry, list) else entry

        self.tasks = [
            # joint
            Task(
                "pick_0",
                self.robots,
                _wrap_husky_goal(k1[0]),
                "pick",
                frames=["a2_ur_vacuum", "obj0"],
            ),
            Task(
                "place_0",
                self.robots,
                _wrap_husky_goal(k1[1]),
                "place",
                frames=["table", "obj0"],
                constraints = get_picking_constraints(_witness(k1[1]))
            ),
            Task(
                "pick_1",
                self.robots,
                _wrap_husky_goal(k2[0]),
                "pick",
                frames=["a2_ur_vacuum", "obj1"],
            ),
            Task(
                "place_1",
                self.robots,
                _wrap_husky_goal(k2[1]),
                "place",
                frames=["table", "obj1"],
                constraints = get_picking_constraints(_witness(k2[1]))
            ),
            Task(
                "pick_2",
                self.robots,
                _wrap_husky_goal(k3[0]),
                "pick",
                frames=["a2_ur_vacuum", "obj2"],
            ),
            Task(
                "place_2",
                self.robots,
                _wrap_husky_goal(k3[1]),
                "place",
                frames=["table", "obj2"],
                constraints = get_picking_constraints(_witness(k3[1]))
            ),
            Task(
                "pick_3",
                self.robots,
                _wrap_husky_goal(k4[0]),
                "pick",
                frames=["a2_ur_vacuum", "obj3"],
            ),
            Task(
                "place_3",
                self.robots,
                _wrap_husky_goal(k4[1]),
                "place",
                frames=["table", "obj3"],
                constraints = get_picking_constraints(_witness(k4[1]))
            ),
            # terminal mode
            Task(
                "terminal",
                self.robots,
                SingleGoal(home_pose),
            ),
        ]

        self.C.setJointState(home_pose)
        
        self.sequence = self._make_sequence_from_names(
            ["pick_0", "place_0", "pick_1", "place_1", "pick_2", "place_2", "pick_3", "place_3", "terminal"]
        )

        self.collision_tolerance = 0.01
        self.collision_resolution = 0.005

        BaseModeLogic.__init__(self)

        self._set_default_safe_pose()


@register("rai.constrained_2d_puzzle")
class rai_linked_2d_puzzle(SequenceMixin, rai_env):
    def __init__(self):
        self.C = rai_config.make_linked_puzzle_env(agents_can_rotate=True)
        # self.C.view(True)

        self.robots = ["a1", "a2"]
        rai_env.__init__(self)

        home_pose = self.C.getJointState()

        r1_goal = np.array([-0.5, -0.5, 0])
        r2_goal = np.array([-0.5, 0.5, 0])
        
        self.constraints=[AffineConfigurationSpaceEqualityConstraint(np.array([[1, 0, 0, -1, 0, 0]]), np.array([0]))]

        self.tasks = [
            # joint
            Task(
                "r1_goal",
                ["a1"],
                SingleGoal(r1_goal),
            ),
            Task(
                "r2_goal",
                ["a2"],
                SingleGoal(r2_goal),
            ),            
            # terminal mode
            Task(
                "terminal",
                self.robots,
                SingleGoal(home_pose),
            ),
        ]

        self.sequence = self._make_sequence_from_names(
            ["r1_goal", "r2_goal", "terminal"]
        )

        self.collision_tolerance = 0.00
        self.collision_resolution = 0.005

        BaseModeLogic.__init__(self)

        self.spec.manipulation = ManipulationType.STATIC
        self._set_default_safe_pose()

@register("rai.half_rfl")
class rai_rfl_two_only(SequenceMixin, rai_env):
    def __init__(self, skip_ik: bool = False):
        self.C, [k1, k2, k3, k4] = rai_config.make_two_arms_on_a_gantry(skip_ik=skip_ik)
        
        self.robots = ["a1", "a2"]
        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return
        self.manipulating_env = True

        home_pose = self.C.getJointState()

        self.constraints = [AffineConfigurationSpaceEqualityConstraint(np.array([[1, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0]]), np.array([0]))]

        # we dont want the arms to cross each other
        ineq_A= np.zeros((2, 2*9), dtype=int)
        ineq_A[0, [1]] = [1] # y1 < 0
        ineq_A[1, [10]] = [-1] # y2 < 0
        ineq_B = np.zeros((2, 1))
        self.constraints += [AffineConfigurationSpaceInequalityConstraint(ineq_A, ineq_B)]

        self.tasks = [
            # joint
            Task(
                "r1_pick_0",
                ["a1"],
                SingleGoal(k1[0]),
                "pick",
                frames=["a1_ur_vacuum", "obj0"],
            ),
            Task(
                "r1_place_0",
                ["a1"],
                SingleGoal(k1[1]),
                "place",
                frames=["table", "obj0"],
            ),
            Task(
                "r1_pick_1",
                ["a1"],
                SingleGoal(k2[0]),
                "pick",
                frames=["a1_ur_vacuum", "obj1"],
            ),
            Task(
                "r1_place_1",
                ["a1"],
                SingleGoal(k2[1]),
                "place",
                frames=["table", "obj1"],
            ),
            Task(
                "r2_pick_0",
                ["a2"],
                SingleGoal(k3[0]),
                "pick",
                frames=["a2_ur_vacuum", "obj2"],
            ),
            Task(
                "r2_place_0",
                ["a2"],
                SingleGoal(k3[1]),
                "place",
                frames=["table", "obj2"],
                constraints=[]
            ),
            Task(
                "r2_pick_1",
                ["a2"],
                SingleGoal(k4[0]),
                "pick",
                frames=["a2_ur_vacuum", "obj3"],
            ),
            Task(
                "r2_place_1",
                ["a2"],
                SingleGoal(k4[1]),
                "place",
                frames=["table", "obj3"],
                constraints=[]
            ),
            # terminal mode
            Task(
                "terminal",
                self.robots,
                SingleGoal(home_pose),
            ),
        ]
        
        self.sequence = self._make_sequence_from_names(
            ["r1_pick_0", "r1_place_0", "r1_pick_1", "r2_pick_0", "r1_place_1", "r2_place_0", "r2_pick_1", "r2_place_1", "terminal"]
        )

        self.collision_tolerance = 0.01
        self.collision_resolution = 0.005

        BaseModeLogic.__init__(self)

        self._set_default_safe_pose()

@register([
    ("rai.rfl", {}),
    ("rai.rfl_upright", {"orientation_constraint": True}),
    ("rai.rfl_upright_two_obj", {"orientation_constraint": True, "num_objs": 2}),
    ("rai.rfl_upright_four_obj", {"orientation_constraint": True, "num_objs": 4, "interleave": False}),
    ("rai.rfl_upright_eight_obj", {"orientation_constraint": True, "num_objs": 8}),
])
class rai_rfl(SequenceMixin, rai_env):
    def __init__(
        self,
        orientation_constraint=False,
        num_objs=4,
        interleave=True,
        sharp_boxes=False,
        skip_ik: bool = False,
    ):
        if num_objs not in (1, 2, 3, 4, 8):
            raise ValueError("num_objs must be 1, 2, 3, 4, or 8")
        self.C, keyframes = rai_config.make_four_arms_on_a_gantry(
            sharp_boxes=sharp_boxes,
            num_boxes=8 if num_objs == 8 else 4,
            skip_ik=skip_ik,
        )
        self.robots = ["a1", "a2", "a3", "a4"]
        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return
        k1, k2, k3, k4 = keyframes[:4]
        self.manipulating_env = True

        home_pose = self.C.getJointState()

        lhs_constraint = np.zeros((2, 4*9), dtype=int)
        lhs_constraint[0, [0, 9]] = [1, -1]
        lhs_constraint[1, [18, 27]] = [1, -1]

        rhs_constraint = np.zeros((2, 1))

        self.constraints = [AffineConfigurationSpaceEqualityConstraint(lhs_constraint, rhs_constraint)]

        # we dont want the arms to cross each other
        ineq_A1 = np.zeros((2, 4*9), dtype=int)
        ineq_A1[0, [1, 10]] = [1, -1] # y1 - y2 < 0
        ineq_A1[1, [19, 28]] = [1, -1] # y3 - y4 < 0
        ineq_B1 = np.zeros((2, 1))
        self.constraints += [AffineConfigurationSpaceInequalityConstraint(ineq_A1, ineq_B1)]

        # we dont want the gantries to cross each other
        ineq_A2 = np.zeros((1, 4*9), dtype=int)
        ineq_A2[0, [0, 18]] = [1, -1] # x1 - x3 < -2
        ineq_B2 = np.zeros((1, 1))
        ineq_B2[0] = 2.0 # coordinates of gantries are in different reference frames, that have a distance of 2.0 m
        self.constraints += [AffineConfigurationSpaceInequalityConstraint(ineq_A2, ineq_B2)]


        def get_additional_constraints(obj_name):
            if orientation_constraint:
                return [AffineFrameOrientationConstraint(obj_name, "z", np.array([0, 0, 1]), np.array([1e-2]))]
            else:
                return []

        self.tasks = [
            Task(
                "r1_pick_0",
                ["a1"],
                SingleGoal(k1[0]),
                "pick",
                frames=["a1_ur_vacuum", "obj0"],
            ),
            Task(
                "r1_place_0",
                ["a1"],
                SingleGoal(k1[1]),
                "place",
                frames=["table", "obj0"],
                constraints = get_additional_constraints("obj0")
            ),
        ]

        if num_objs > 1:
            self.tasks.extend([
                Task(
                    "r1_pick_1",
                    ["a2"],
                    SingleGoal(k2[0]),
                    "pick",
                    frames=["a2_ur_vacuum", "obj1"],
                ),
                Task(
                    "r1_place_1",
                    ["a2"],
                    SingleGoal(k2[1]),
                    "place",
                    frames=["table", "obj1"],
                    constraints = get_additional_constraints("obj1")
                ),
            ])

        if num_objs > 2:
            self.tasks.extend([
                Task(
                    "r2_pick_0",
                    ["a3"],
                    SingleGoal(k3[0]),
                    "pick",
                    frames=["a3_ur_vacuum", "obj2"],
                ),
                Task(
                    "r2_place_0",
                    ["a3"],
                    SingleGoal(k3[1]),
                    "place",
                    frames=["table", "obj2"],
                    constraints = get_additional_constraints("obj2")
                ),
            ])

        if num_objs > 3:
            self.tasks.extend([
                Task(
                    "r2_pick_1",
                    ["a4"],
                    SingleGoal(k4[0]),
                    "pick",
                    frames=["a4_ur_vacuum", "obj3"],
                ),
                Task(
                    "r2_place_1",
                    ["a4"],
                    SingleGoal(k4[1]),
                    "place",
                    frames=["table", "obj3"],
                    constraints = get_additional_constraints("obj3")
                ),
            ])

        if num_objs == 8:
            k5, k6, k7, k8 = keyframes[4:8]
            for robot, idx, kf, obj in [
                ("a1", "r1", k5, "obj4"),
                ("a2", "r1", k6, "obj5"),
                ("a3", "r2", k7, "obj6"),
                ("a4", "r2", k8, "obj7"),
            ]:
                tag = f"{idx}_pick_{int(obj[3:])}"
                ptag = f"{idx}_place_{int(obj[3:])}"
                self.tasks.extend([
                    Task(tag, [robot], SingleGoal(kf[0]), "pick", frames=[f"{robot}_ur_vacuum", obj]),
                    Task(ptag, [robot], SingleGoal(kf[1]), "place", frames=["table", obj], constraints=get_additional_constraints(obj)),
                ])

        self.tasks.append(
            Task(
                "terminal",
                self.robots,
                SingleGoal(home_pose),
            )
        )

        if not interleave:
            self.sequence = self._make_sequence_from_names([task.name for task in self.tasks])
        elif num_objs == 1:
            self.sequence = self._make_sequence_from_names(
                ["r1_pick_0", "r1_place_0", "terminal"]
            )
        elif num_objs == 2:
            self.sequence = self._make_sequence_from_names(
                ["r1_pick_0", "r1_place_0", "r1_pick_1", "r1_place_1", "terminal"]
            )
        elif num_objs == 3:
            self.sequence = self._make_sequence_from_names(
                ["r1_pick_0", "r1_place_0", "r1_pick_1", "r2_pick_0", "r1_place_1", "r2_place_0", "terminal"]
            )
        elif num_objs == 4:
            self.sequence = self._make_sequence_from_names(
                ["r1_pick_0", "r1_place_0", "r1_pick_1", "r2_pick_0", "r1_place_1", "r2_place_0", "r2_pick_1", "r2_place_1", "terminal"]
            )
        elif num_objs == 8:
            self.sequence = self._make_sequence_from_names([
                "r1_pick_0", "r1_place_0", "r1_pick_1", "r2_pick_0", "r1_place_1", "r2_place_0", "r2_pick_1", "r2_place_1",
                "r1_pick_4", "r1_place_4", "r1_pick_5", "r2_pick_6", "r1_place_5", "r2_place_6", "r2_pick_7", "r2_place_7",
                "terminal",
            ])

        self.collision_tolerance = 0.01
        self.collision_resolution = 0.005

        BaseModeLogic.__init__(self)

        self.spec.constraints = ConstraintType.CONSTRAINED
        self.spec.manipulation = ManipulationType.MANIPULATION
        self._set_default_safe_pose()

        # for _ in range(1000):
        #     q = self.sample_config_uniform_in_limits()

        #     if self.is_collision_free(q):
        #         self.show_config(q)


@register("rai.arm_ee_pose")
class rai_hold_glass_upright(SequenceMixin, rai_env):
    def __init__(self, skip_ik: bool = False):
        self.C, [r1_keyframes, r2_keyframes] = rai_config.make_ur10_arm_orientation_env(
            skip_ik=skip_ik
        )
        # self.C.view(True)

        self.robots = ["a1", "a2"]
        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return
        self.manipulating_env = True

        home_pose = self.C.getJointState()

        self.tasks = [
            # joint
            Task(
                "r1_pick",
                ["a1"],
                SingleGoal(r1_keyframes[0]),
                "pick",
                frames=["a1_ur_vacuum", "obj_1"],
            ),
            Task(
                "r1_place",
                ["a1"],
                SingleGoal(r1_keyframes[1]),
                "place",
                frames=["table", "obj_1"],
                constraints=[AffineFrameOrientationConstraint("obj_1", "z", np.array([0, 0, 1]), np.array([1e-2]))]
            ),
            Task(
                "r2_pick",
                ["a2"],
                SingleGoal(r2_keyframes[0]),
                "pick",
                frames=["a2_ur_vacuum", "obj_2"],
            ),
            Task(
                "r2_place",
                ["a2"],
                SingleGoal(r2_keyframes[1]),
                "place",
                frames=["table", "obj_2"],
                constraints=[AffineFrameOrientationConstraint("obj_2", "z", np.array([0, 0, 1]), np.array([1e-2]))]
            ),
            # terminal mode
            Task(
                "terminal",
                self.robots,
                SingleGoal(home_pose),
            ),
        ]
        
        self.sequence = self._make_sequence_from_names(
            ["r1_pick", "r2_pick", "r1_place", "r2_place", "terminal"]
        )

        self.collision_tolerance = 0.01
        self.collision_resolution = 0.005

        BaseModeLogic.__init__(self)

        self._set_default_safe_pose()


@register([
    ("rai.single_stick_upright", {}),
    ("rai.single_stick_upright_clutter", {"clutter": True}),
    ("rai.single_stick", {"stick_upright": False}),
])
class rai_keep_single_stick_on_ground(SequenceMixin, rai_env):
    def __init__(
        self,
        stick_upright=True,
        ineq_orientation_constraint=False,
        clutter=False,
        skip_ik: bool = False,
    ):
        self.C, keyframes = rai_config.make_single_arm_stick_env(
            clutter=clutter, skip_ik=skip_ik
        )

        self.robots = ["a1"]
        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        home_pose = self.C.getJointState()

        h = 0.26

        constraints = [AffineTaskSpaceEqualityConstraint("a1_stick_ee", np.array([[0, 0, 1, 0, 0, 0, 0]]), np.array([h]), 1e-2)]
        if stick_upright:
            constraints.append(
                AffineFrameOrientationConstraint("a1_stick_ee", "z", np.array([0, 0, -1]), np.array([1e-2]))
            )
        
        if ineq_orientation_constraint:
            raise NotImplementedError("inequality orientation constraints are not implemented")

        self.tasks = [
            # joint
            Task(
                "r1_1",
                ["a1"],
                SingleGoal(keyframes[0]),
            ),
            Task(
                "r1_2",
                ["a1"],
                SingleGoal(keyframes[1]),
                constraints=constraints
            ),
            # terminal mode
            Task(
                "terminal",
                self.robots,
                SingleGoal(home_pose),
            ),
        ]
        
        self.sequence = self._make_sequence_from_names(
            ["r1_1", "r1_2", "terminal"]
        )

        self.collision_tolerance = 0.01
        self.collision_resolution = 0.005

        BaseModeLogic.__init__(self)

        self._set_default_safe_pose()

@register([
    ("rai.dual_stick_upright", {}),
    ("rai.dual_stick", {"stick_upright": False}),
    ("rai.dual_stick_clutter", {"clutter": True}),
    ("rai.dual_stick_clutter_long", {"clutter": True, "num_waypoints": 6, "clutter_seed": 42}),
    ("rai.dual_stick_maze", {"maze": True, "num_waypoints": 2}),
    ("rai.dual_stick_maze_long", {"maze": True, "num_waypoints": 4}),
])
class rai_keep_dual_stick_on_ground(SequenceMixin, rai_env):
    def __init__(
        self,
        stick_upright=True,
        ineq_orientation_constraint=False,
        clutter=False,
        num_waypoints=2,
        clutter_seed=None,
        maze=False,
        skip_ik: bool = False,
    ):
        if maze:
            self.C, r1_keyframes, r2_keyframes = rai_config.make_dual_arm_stick_maze_env(
                num_waypoints=num_waypoints, skip_ik=skip_ik
            )
        else:
            self.C, r1_keyframes, r2_keyframes = rai_config.make_dual_arm_stick_env(
                clutter=clutter,
                num_waypoints=num_waypoints,
                clutter_seed=clutter_seed,
                skip_ik=skip_ik,
            )
        # self.C.view(True)

        self.robots = ["a1", "a2"]
        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return

        home_pose = self.C.getJointState()

        h = 0.26

        r1_constraints = [AffineTaskSpaceEqualityConstraint("a1_stick_ee", np.array([[0, 0, 1, 0, 0, 0, 0]]), np.array([h]), 1e-2)]
        r2_constraints = [AffineTaskSpaceEqualityConstraint("a2_stick_ee", np.array([[0, 0, 1, 0, 0, 0, 0]]), np.array([h]), 1e-2)]

        if stick_upright:
            r1_constraints.append(
                AffineFrameOrientationConstraint("a1_stick_ee", "z", np.array([0, 0, -1]), np.array([1e-2]))
            )

            r2_constraints.append(
                AffineFrameOrientationConstraint("a2_stick_ee", "z", np.array([0, 0, -1]), np.array([1e-2]))            
            )

        if ineq_orientation_constraint:
            raise NotImplementedError("inequality orientation constraints are not implemented")

        tasks = []
        seq_names = []
        for idx, (kf1, kf2) in enumerate(zip(r1_keyframes, r2_keyframes), start=1):
            c1 = r1_constraints if idx > 1 else []
            c2 = r2_constraints if idx > 1 else []
            tasks.append(Task(f"r1_{idx}", ["a1"], SingleGoal(kf1), constraints=c1))
            tasks.append(Task(f"r2_{idx}", ["a2"], SingleGoal(kf2), constraints=c2))
            seq_names.extend([f"r1_{idx}", f"r2_{idx}"])
        tasks.append(Task("terminal", self.robots, SingleGoal(home_pose)))
        seq_names.append("terminal")
        self.tasks = tasks
        self.sequence = self._make_sequence_from_names(seq_names)

        self.collision_tolerance = 0.01
        self.collision_resolution = 0.005

        BaseModeLogic.__init__(self)

        self._set_default_safe_pose()

# assembly with predetermined assembly 'insertion directions'
# effectively an orientation constraint
class rai_assembly_with_insertions():
    pass

# environment with end effector path following for 'printing'
class rai_bimanual_printing(SequenceMixin, rai_env):
    pass

# TODO: also add orientation constraints
@register("rai.stacking_with_holding")
class rai_stacking_with_holding(SequenceMixin, rai_env):
    def __init__(self, skip_ik: bool = False):
        self.C, [r1_keyframes, r2_keyframes] = rai_config.make_stacking_with_holding_env(
            skip_ik=skip_ik
        )

        self.robots = ["a1", "a2"]
        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return
        self.manipulating_env = True

        home_pose = self.C.getJointState()

        r1_mat = np.zeros((6, 12))
        r1_mat[:, :6] = np.eye(6)
        
        r2_mat = np.zeros((6, 12))
        r2_mat[:, 6:] = np.eye(6)
        
        self.tasks = [
            # joint
            Task(
                "r1_pick",
                ["a1"],
                SingleGoal(r1_keyframes[0]),
                "pick",
                frames=["a1_ur_vacuum", "obj_1"],
            ),
            Task(
                "r1_place",
                ["a1"],
                SingleGoal(r1_keyframes[1]),
                "place",
                frames=["table", "obj_1"],
                constraints=[]
            ),
            Task(
                "r1_hold",
                ["a1"],
                SingleGoal(r1_keyframes[1]),
                constraints=[AffineConfigurationSpaceEqualityConstraint(r1_mat, r1_keyframes[1][:, None])]
            ),
            Task(
                "r2_pick",
                ["a2"],
                SingleGoal(r2_keyframes[0]),
                "pick",
                frames=["a2_ur_vacuum", "obj_2"],
            ),
            Task(
                "r2_place",
                ["a2"],
                SingleGoal(r2_keyframes[1]),
                "place",
                frames=["table", "obj_2"],
            ),
            Task(
                "r2_hold",
                ["a2"],
                SingleGoal(r2_keyframes[1]),
                constraints=[AffineConfigurationSpaceEqualityConstraint(r2_mat, r2_keyframes[1][:, None])]
            ),
            # terminal mode
            Task(
                "terminal",
                self.robots,
                SingleGoal(home_pose),
            ),
        ]
        
        self.sequence = self._make_sequence_from_names(
            ["r1_pick", "r2_pick", "r1_place", "r2_place", "r1_hold", "terminal"]
        )

        self.collision_tolerance = 0.01
        self.collision_resolution = 0.005

        BaseModeLogic.__init__(self)

        self._set_default_safe_pose()


# @register("rai.assembly_with_insertion")
class rai_assembly_with_insertion(SequenceMixin, rai_env):
    def __init__(self):
        self.C, [r1_keyframes, r2_keyframes] = rai_config.make_assembly_with_insertion()

        self.robots = ["a1", "a2"]
        rai_env.__init__(self)
        self.manipulating_env = True

        home_pose = self.C.getJointState()


CARRIER_OPENARM_VARIANTS = dict([
           ('rai.carrier_openarm_sorting', {'layout':'around'}),
           ('rai.carrier_openarm_sorting_front', {'layout':'front'}),
           ('rai.carrier_openarm_clearing_eight', {'layout':'clutter'}),
           ('rai.carrier_openarm_scattered_eight', {'layout':'scattered', 'num_keyframes':4}),
           ('rai.carrier_openarm_two_stacks', {'layout':'stacks', 'num_keyframes':4}),
           ('rai.carrier_openarm_sorting_front_upright', {'layout':'front', 'carry_constraint':'upright'}),
           ('rai.carrier_openarm_sorting_front_tilt', {'layout':'front', 'carry_constraint':'tilt'}),
           ('rai.carrier_openarm_two_stacks_upright', {'layout':'stacks', 'boxes_per_stack':2, 'num_keyframes':4, 'carry_constraint':'upright'}),
           ('rai.carrier_openarm_two_stacks_tilt', {'layout':'stacks', 'boxes_per_stack':2, 'num_keyframes':4, 'carry_constraint':'tilt'}),
           ('rai.carrier_openarm_two_stacks_four_high_upright', {'layout':'stacks', 'boxes_per_stack':4, 'num_keyframes':4, 'carry_constraint':'upright'}),
           ('rai.carrier_openarm_two_stacks_four_high_tilt', {'layout':'stacks', 'boxes_per_stack':4, 'num_keyframes':4, 'carry_constraint':'tilt'}),
           ('rai.two_carriers_openarm_sorting', {'layout':'around', 'num_carriers':2}),
           ('rai.two_carriers_openarm_sorting_front', {'layout':'front', 'num_carriers':2}),
           ('rai.two_carriers_openarm_clearing_sixteen', {'layout':'clutter', 'num_carriers':2}),
           ('rai.two_carriers_openarm_scattered_sixteen', {'layout':'scattered', 'num_carriers':2, 'num_keyframes':4}),
           ('rai.two_carriers_openarm_four_stacks', {'layout':'stacks', 'num_carriers':2, 'num_keyframes':4})])


@register(list(CARRIER_OPENARM_VARIANTS.items()))
class CarrierOpenArmSorting(SequenceMixin, rai_env):
    """One or two UR10 carriers, each supporting two OpenArms.

    Pick/place GoalSets fix only the working 13-coordinate chain. Affine
    equalities tie its duplicated carrier joints to the other arm's chain;
    the idle arm remains free. All goals share one fixed grasp transform.
    Two carriers face each other across a table with interleaved transfers.
    Optional carrying constraints hold an object's vertical axis upright or
    within a tilt cone. They apply during transfer; the approach stays free.
    This is a kinematic prototype, not a calibrated hardware model.

    OpenArm models are bundled; openarm_dir optionally selects another model directory.
    """
    @classmethod
    def from_goal_snapshot(cls, name, goals, *, sharp_boxes=False):
        """Restore a registered carrier scene without recomputing its IK sets."""
        if name not in CARRIER_OPENARM_VARIANTS:
            raise ValueError(f'Unknown carrier scene: {name}')
        return cls(**CARRIER_OPENARM_VARIANTS[name], goal_snapshot=goals, sharp_boxes=sharp_boxes)

    def __init__(self, openarm_dir=None, layout='around', num_keyframes=8, keyframe_seed=31,
                 boxes_per_stack=4, scatter_seed=7, goal_snapshot=None,
                 num_carriers=1, carrier_spacing=1.8, carry_constraint=None,
                 max_tilt_degrees=20., sharp_boxes=False, skip_ik=False):
        if carry_constraint not in (None, 'upright', 'tilt'):
            raise ValueError('carry_constraint must be None, upright, or tilt')
        if not np.isfinite(max_tilt_degrees) or not 0 < max_tilt_degrees < 180:
            raise ValueError('max_tilt_degrees must lie strictly between 0 and 180')
        self.carry_constraint = carry_constraint
        self.max_tilt_degrees = max_tilt_degrees
        self.num_carriers = num_carriers
        self.carrier_spacing = carrier_spacing
        self.C = rai_config.make_carrier_openarm_scene(openarm_dir,
            num_carriers=num_carriers, carrier_spacing=carrier_spacing, sharp_boxes=sharp_boxes)
        assignments = rai_config.add_carrier_sorting_objects(self.C, layout,
            boxes_per_stack=boxes_per_stack, scatter_seed=scatter_seed,
            num_carriers=num_carriers, carrier_spacing=carrier_spacing, sharp_boxes=sharp_boxes)
        self.layout = layout
        self.num_keyframes = num_keyframes
        self.keyframe_seed = keyframe_seed
        # Object and gripper origins coincide, with a fixed 180-degree X
        # rotation: gripper +Z points down, and yaw cannot vary between picks.
        self.grasp_transform = np.array([0., 0., 0., 0., 1., 0., 0.])
        self.robots = [f'a{i+1}' for i in range(2*num_carriers)]
        if skip_ik:
            rai_env.__init__(self)
            self.tasks = []
            self.constraints = []
            return
        home = self.C.getJointState().copy()
        original_poses = [self.C.getFrame(f'obj{i}').getPose().copy() for i in range(len(assignments))]
        if goal_snapshot is not None and len(goal_snapshot) != 2*len(assignments)+1:
            raise ValueError('Saved goal count does not match carrier scene')
        frames, previous = [], [home.copy()]
        for i, arm in enumerate(assignments):
            gripper, obj = f'a{arm+1}_gripper_center', f'obj{i}'
            destination = 'destination_table'+('' if arm < 2 else '_2')
            if goal_snapshot is not None:
                # Restore partial goals without rerunning stochastic IK.
                pair = []
                for index, name in ((2*i, f'pick_{i}'), (2*i+1, f'place_{i}')):
                    record = goal_snapshot[index]
                    if record['task'] != name or record['type'] != 'GoalSet':
                        raise ValueError('Saved carrier goal identity mismatch')
                    candidates = []
                    for values in record['data']:
                        values = np.asarray(values, dtype=float)
                        if values.shape != (13,) or not np.all(np.isfinite(values)):
                            raise ValueError('Invalid saved active-chain goal')
                        q = home.copy()
                        q[13*arm:13*(arm+1)] = values
                        carrier_start = 26*(arm//2)
                        q[carrier_start:carrier_start+6] = values[:6]
                        q[carrier_start+13:carrier_start+19] = values[:6]
                        candidates.append(q)
                    if not candidates:
                        raise ValueError('Empty saved carrier goal set')
                    pair.append(candidates)
                frames.append((gripper, obj, *pair))
                continue
            pick = rai_config.solve_carrier_sorting_keyframes(
                self.C, gripper, self.C.getFrame(obj).getPosition(), previous[0],
                count=num_keyframes, quaternion=self.grasp_transform[3:],
                seed=keyframe_seed+2*i, other_initials=[home, *previous[1:]])
            # Use a representative only to build the common held-object scene;
            # all candidates have this same gripper pose, to numerical precision.
            self.C.getFrame(obj).unLink()
            self.C.getFrame(obj).setParent(self.C.getFrame(gripper), True)
            self.C.getFrame(obj).setRelativePosition(self.grasp_transform[:3])
            self.C.getFrame(obj).setRelativeQuaternion(self.grasp_transform[3:])
            target = self.C.getFrame(f'goal{i}').getPosition()+[0,0,.029]
            place = rai_config.solve_carrier_sorting_keyframes(
                self.C, gripper, target, pick[0], count=num_keyframes,
                quaternion=self.grasp_transform[3:], seed=keyframe_seed+2*i+1,
                other_initials=[home, *pick[1:]])
            self.C.getFrame(obj).unLink()
            self.C.getFrame(obj).setParent(self.C.getFrame(destination), True)
            self.C.getFrame(obj).setPosition(target).setQuaternion([1,0,0,0])
            frames.append((gripper,obj,pick,place))
            previous = place
        for i, pose in enumerate(original_poses):
            self.C.getFrame(f'obj{i}').unLink()
            source = 'source_table'+('' if assignments[i] < 2 else '_2')
            self.C.getFrame(f'obj{i}').setParent(self.C.getFrame(source))
            self.C.getFrame(f'obj{i}').setPosition(pose[:3]).setQuaternion(pose[3:])
            self.C.getFrame(f'obj{i}').setJoint(ry.JT.rigid)
        self.C.setJointState(home)
        rai_env.__init__(self)
        self.manipulating_env = True
        self.constraints = [AffineConfigurationSpaceEqualityConstraint(
            rai_config.shared_carrier_matrix(num_carriers), np.zeros(6*num_carriers), eps=1e-8)]
        self.tasks = []
        for i, (gripper, obj, pick, place) in enumerate(frames):
            robot = self.robots[assignments[i]]
            destination = 'destination_table'+('' if assignments[i] < 2 else '_2')
            indices = np.asarray(self.robot_idx[robot], dtype=int)
            # Full IK states only witness feasibility during scene generation.
            # Do not turn the incidental idle-arm pose into a task requirement.
            pick_goals = [q[indices].copy() for q in pick]
            place_goals = [q[indices].copy() for q in place]
            constraints = []
            if carry_constraint == 'upright':
                constraints = [AffineFrameOrientationConstraint(obj, 'z', np.array([0., 0., 1.]), 1e-3)]
            elif carry_constraint == 'tilt':
                constraints = [FrameAxisConeConstraint(obj, 'z', [0., 0., 1.], np.deg2rad(max_tilt_degrees))]
            self.tasks.extend((Task(f'pick_{i}',[robot],GoalSet(pick_goals),'pick',frames=[gripper,obj]),
                               Task(f'place_{i}',[robot],GoalSet(place_goals),'place',frames=[destination,obj], constraints=constraints)))
        self.tasks.append(Task('terminal', self.robots, SingleGoal(home)))
        self.sequence = self._make_sequence_from_names([t.name for t in self.tasks])
        self.collision_tolerance = .001
        self.collision_resolution = .005
        BaseModeLogic.__init__(self)
        self.spec.constraints = ConstraintType.CONSTRAINED
        self.spec.manipulation = ManipulationType.MANIPULATION


@register([
    ('rai.ur5_mixed_assembly', {'num_layers': 2}),
    ('rai.ur5_mixed_assembly_multi_ik', {'num_layers': 2, 'num_ik': 6}),
    ('rai.ur5_mixed_assembly_one', {'num_layers': 1}),
    ('rai.ur5_mixed_assembly_obstacles', {'num_layers': 2, 'obstacles': True}),
    ('rai.ur5_mixed_assembly_obstacles_multi_ik', {'num_layers': 2, 'obstacles': True, 'num_ik': 6}),
    ('rai.ur5_mixed_assembly_one_obstacles', {'num_layers': 1, 'obstacles': True}),
])
class UR5MixedAssembly(SequenceMixin, rai_env):
    """Individual support placement alternates with rigid bimanual beam transport.

    Single-arm goals constrain only the working arm. Relative gripper pose
    constraints are active only while carrying a beam, not while approaching it.
    """
    def __init__(self, num_layers=2, keyframe_seed=31, obstacles=False, num_ik: int = 1, skip_ik: bool = False):
        self.C, operations = rai_config.make_ur5_mixed_assembly_env(
            num_layers, keyframe_seed, obstacles, skip_ik=skip_ik, num_ik=num_ik
        )
        self.robots = ['a1', 'a2']
        rai_env.__init__(self)
        if skip_ik:
            self.tasks = []
            self.constraints = []
            return
        self.manipulating_env = True
        home = self.C.getJointState().copy()
        grippers = ['a1_ur_gripper_center', 'a2_ur_gripper_center']
        self.tasks = []
        for op in operations:
            robots = [f'a{arm}' for arm in op['arms']]
            indices = [i for i, name in enumerate(self.C.getJointNames()) if any(name.startswith(robot+'_') for robot in robots)]
            constraints = []
            if len(robots) == 2:
                self.C.setJointState(op['pick'])
                pose = relative_pose(*(self.C.getFrame(name).getPose() for name in grippers))
                constraints.append(RelativeAffineTaskSpaceEqualityConstraint(grippers, np.eye(3, 7), pose, 1e-3))
                for axis, feature in (('x', ry.FS.vectorXRel), ('y', ry.FS.vectorYRel)):
                    direction, _ = self.C.eval(feature, grippers)
                    constraints.append(AffineRelativeFrameOrientationConstraint(grippers, axis, direction.copy(), 1e-3))
            obj = op['object']
            pick_cands = [q[indices].copy() for q in op.get('pick_set', [op['pick']])]
            place_cands = [q[indices].copy() for q in op.get('place_set', [op['place']])]
            pick_goal = SingleGoal(pick_cands[0]) if len(pick_cands) == 1 else GoalSet(pick_cands)
            place_goal = SingleGoal(place_cands[0]) if len(place_cands) == 1 else GoalSet(place_cands)
            self.tasks.extend((
                Task(f'pick_{obj}', robots, pick_goal, 'pick', frames=[grippers[op['arms'][0]-1], obj]),
                Task(f'place_{obj}', robots, place_goal, 'place', frames=['table', obj], constraints=constraints),
            ))
        self.C.setJointState(home)
        self.tasks.append(Task('terminal', self.robots, SingleGoal(home)))
        self.sequence = self._make_sequence_from_names([task.name for task in self.tasks])
        self.collision_tolerance = .001
        self.collision_resolution = .005
        BaseModeLogic.__init__(self)
        self.spec.constraints = ConstraintType.CONSTRAINED
        self.spec.manipulation = ManipulationType.MANIPULATION
