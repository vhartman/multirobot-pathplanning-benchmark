import robotic as ry
import numpy as np
import argparse

from typing import List

import os.path
import random
import json

# make everything predictable
# np.random.seed(2)
# random.seed(2)


def get_robot_joints(C: ry.Config, prefix: str) -> List[str]:
    links = []

    for name in C.getJointNames():
        if prefix in name:
            name = name.split(":")[0]

            if name not in links:
                links.append(name)

    return links


def solve_komo_problem(komo, max_attempts, C, view, mult=3, offset=-1.5, damping=None, wolfe=None):
    for num_attempt in range(max_attempts):
        # komo.initRandom()
        if num_attempt > 0:
            dim = len(C.getJointState())
            x_init = np.random.rand(dim) * mult + offset
            komo.initWithConstant(x_init)
            # komo.initWithPath(np.random.rand(3, 12) * 5 - 2.5)

        solver = ry.NLP_Solver(komo.nlp(), verbose=4)
        # options.nonStrictSteps = 50;

        # solver.setOptions(damping=0.01, wolfe=0.001)
        if damping is not None:
            solver.setOptions(damping=damping)
        if wolfe is not None:
            solver.setOptions(wolfe=wolfe)

        retval = solver.solve()
        retval = retval.dict()

        # print(retval)

        if view:
            print(retval)
            komo.view(True, "IK solution")

        # komo.view(True, "IK solution")

        if retval["ineq"] < 1 and retval["eq"] < 1 and retval["feasible"]:
            # komo.view(True, "IK solution")
            keyframes = komo.getPath()
            return keyframes

    return None


def make_table_with_walls(width=2, length=2):
    C = ry.Config()

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 1.0])
        .setShape(ry.ST.box, size=[width, length, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    C.addFrame("wall1").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0, width / 2 + 0.1, 0.07]
    ).setShape(ry.ST.box, size=[width - 0.001, 0.2, 0.06, 0.005]).setContact(
        1
    ).setColor([0, 0, 0]).setJoint(ry.JT.rigid)

    C.addFrame("wall2").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0, -width / 2 - 0.1, 0.07]
    ).setShape(ry.ST.box, size=[width - 0.001, 0.2, 0.06, 0.005]).setContact(
        1
    ).setColor([0, 0, 0]).setJoint(ry.JT.rigid)

    C.addFrame("wall3").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [length / 2 + 0.1, 0, 0.07]
    ).setShape(ry.ST.box, size=[0.2, length + 0.2 * 2 - 0.001, 0.06, 0.005]).setContact(
        1
    ).setColor([0, 0, 0]).setJoint(ry.JT.rigid)

    C.addFrame("wall4").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [-length / 2 - 0.1, 0, 0.07]
    ).setShape(ry.ST.box, size=[0.2, length + 0.2 * 2 - 0.001, 0.06, 0.005]).setContact(
        1
    ).setColor([0, 0, 0]).setJoint(ry.JT.rigid)

    return C


def make_2d_rai_env_no_obs(view: bool = False, agents_can_rotate=True):
    if not isinstance(agents_can_rotate, list):
        agents_can_rotate = [agents_can_rotate] * 2
    else:
        assert len(agents_can_rotate) == 2

    C = make_table_with_walls(2, 2)
    table = C.getFrame("table")

    pre_agent_1_frame = (
        C.addFrame("pre_agent_1_frame")
        .setParent(table)
        # .setPosition(table.getPosition() + [0.0, -0.5, 0.07])
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    if agents_can_rotate[0]:
        C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
            ry.ST.cylinder, size=[0.1, 0.2, 0.06, 0.15]
        ).setColor([1, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXYPhi, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
        ).setJointState([-0.5, -0.5, 0])
    else:
        C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
            ry.ST.cylinder, size=[0.1, 0.2, 0.06, 0.15]
        ).setColor([1, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXY, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
        ).setJointState([-0.5, -0.5])

    pre_agent_2_frame = (
        C.addFrame("pre_agent_2_frame")
        .setParent(table)
        # .setPosition(table.getPosition() + [0, 0.5, 0.07])
        .setPosition(table.getPosition() + [0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    if agents_can_rotate[1]:
        C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
            ry.ST.box,
            size=[0.1, 0.2, 0.06, 0.005],
            # ry.ST.cylinder, size=[4, 0.1, 0.06, 0.075]
        ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXYPhi, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
        ).setJointState([0.5, 0.5, 0])
    else:
        C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
            ry.ST.box,
            size=[0.1, 0.2, 0.06, 0.005],
            # ry.ST.cylinder, size=[4, 0.1, 0.06, 0.075]
        ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXY, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
        ).setJointState([0.5, 0.5])

    return C


def make_2d_rai_env_no_obs_three_agents(view: bool = False, agents_can_rotate=True):
    if not isinstance(agents_can_rotate, list):
        agents_can_rotate = [agents_can_rotate] * 3
    else:
        assert len(agents_can_rotate) == 3

    C = make_table_with_walls(2, 2)
    table = C.getFrame("table")

    pre_agent_1_frame = (
        C.addFrame("pre_agent_1_frame")
        .setParent(table)
        # .setPosition(table.getPosition() + [0.0, -0.5, 0.07])
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    if agents_can_rotate[0]:
        C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
            ry.ST.cylinder, size=[0.1, 0.2, 0.06, 0.15]
        ).setColor([1, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXYPhi, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
        ).setJointState([-0.5, -0.5, 0])
    else:
        C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
            ry.ST.cylinder, size=[0.1, 0.2, 0.06, 0.15]
        ).setColor([1, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXY, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
        ).setJointState([-0.5, -0.5])

    pre_agent_2_frame = (
        C.addFrame("pre_agent_2_frame")
        .setParent(table)
        # .setPosition(table.getPosition() + [0, 0.5, 0.07])
        .setPosition(table.getPosition() + [0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    if agents_can_rotate[1]:
        C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
            ry.ST.box,
            size=[0.1, 0.2, 0.06, 0.005],
            # ry.ST.cylinder, size=[4, 0.1, 0.06, 0.075]
        ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXYPhi, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
        ).setJointState([0.5, 0.5, 0])
    else:
        C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
            ry.ST.box,
            size=[0.1, 0.2, 0.06, 0.005],
            # ry.ST.cylinder, size=[4, 0.1, 0.06, 0.075]
        ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXY, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
        ).setJointState([0.5, 0.5])

    pre_agent_3_frame = (
        C.addFrame("pre_agent_3_frame")
        .setParent(table)
        # .setPosition(table.getPosition() + [0, 0.5, 0.07])
        .setPosition(table.getPosition() + [0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    if agents_can_rotate[2]:
        C.addFrame("a3").setParent(pre_agent_3_frame).setShape(
            ry.ST.box,
            size=[0.1, 0.2, 0.06, 0.005],
            # ry.ST.cylinder, size=[4, 0.1, 0.06, 0.075]
        ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXYPhi, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
        ).setJointState([0.0, 0.5, 0])
    else:
        C.addFrame("a3").setParent(pre_agent_3_frame).setShape(
            ry.ST.box,
            size=[0.1, 0.2, 0.06, 0.005],
            # ry.ST.cylinder, size=[4, 0.1, 0.06, 0.075]
        ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXY, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
        ).setJointState([0.0, 0.5])

    return C


def make_2d_rai_env(view: bool = False, agents_can_rotate=True):
    if not isinstance(agents_can_rotate, list):
        agents_can_rotate = [agents_can_rotate] * 2
    else:
        assert len(agents_can_rotate) == 2

    C = make_table_with_walls(2, 2)
    table = C.getFrame("table")

    pre_agent_1_frame = (
        C.addFrame("pre_agent_1_frame")
        .setParent(table)
        # .setPosition(table.getPosition() + [0.0, -0.5, 0.07])
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    if agents_can_rotate[0]:
        C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
            ry.ST.cylinder, size=[0.1, 0.2, 0.06, 0.15]
        ).setColor([1, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXYPhi, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
        ).setJointState([0, -0.5, 0])
    else:
        C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
            ry.ST.cylinder, size=[0.1, 0.2, 0.06, 0.15]
        ).setColor([1, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXY, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
        ).setJointState([0, -0.5])

    pre_agent_2_frame = (
        C.addFrame("pre_agent_2_frame")
        .setParent(table)
        # .setPosition(table.getPosition() + [0, 0.5, 0.07])
        .setPosition(table.getPosition() + [0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    if agents_can_rotate[1]:
        C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
            ry.ST.box,
            size=[0.1, 0.2, 0.06, 0.005],
            # ry.ST.cylinder, size=[4, 0.1, 0.06, 0.075]
        ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXYPhi, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
        ).setJointState([0, 0.5, 0])
    else:
        C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
            ry.ST.box,
            size=[0.1, 0.2, 0.06, 0.005],
            # ry.ST.cylinder, size=[4, 0.1, 0.06, 0.075]
        ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXY, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
        ).setJointState([0, 0.5])

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.box, size=[0.2, 0.2, 0.06, 0.005]
    ).setColor([1, 0.5, 0, 0.3]).setContact(0).setRelativePosition([+0.5, +0.5, 0.07])

    C.addFrame("goal2").setParent(table).setShape(
        ry.ST.box, size=[0.2, 0.2, 0.06, 0.005]
    ).setColor([0.5, 0.5, 0, 0.2]).setContact(0).setRelativePosition([-0.5, -0.5, 0.07])

    C.addFrame("obs1").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0.75, 0, 0.07]
    ).setShape(ry.ST.box, size=[0.5, 0.2, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obs2").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [-0.75, 0, 0.07]
    ).setShape(ry.ST.box, size=[0.5, 0.2, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obs3").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0.1, 0, 0.07]
    ).setShape(ry.ST.box, size=[0.3, 0.2, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    # pairs = C.getCollidablePairs()

    # for i in range(0, len(pairs), 2):
    #     print(pairs[i], pairs[i + 1])

    if view:
        C.view(True)

    komo = ry.KOMO(C, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True)
    komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq, [1e1])
    komo.addControlObjective([], 0, 1e-1)
    # komo.addControlObjective([], 1, 1e0)
    # komo.addControlObjective([], 2, 1e0)

    komo.addObjective([1, -1], ry.FS.poseDiff, ["a1", "goal1"], ry.OT.eq, [1e1])
    komo.addObjective([2], ry.FS.poseDiff, ["a2", "goal2"], ry.OT.eq, [1e1])

    # komo.addObjective([3, -1], ry.FS.poseDiff, ['a1', 'goal2'], ry.OT.eq, [1e1])
    komo.addObjective(
        [3, -1],
        ry.FS.positionDiff,
        ["a2", "pre_agent_2_frame"],
        ry.OT.eq,
        [1e1],
        [0, 0.5, 0],
    )

    keyframes = solve_komo_problem(komo, 5, C, view)

    return C, keyframes


def make_linked_puzzle_env(view: bool = False, agents_can_rotate=True):
    if not isinstance(agents_can_rotate, list):
        agents_can_rotate = [agents_can_rotate] * 2
    else:
        assert len(agents_can_rotate) == 2

    C = make_table_with_walls(2, 2)
    table = C.getFrame("table")

    pre_agent_1_frame = (
        C.addFrame("pre_agent_1_frame")
        .setParent(table)
        # .setPosition(table.getPosition() + [0.0, -0.5, 0.07])
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    if agents_can_rotate[0]:
        C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
            ry.ST.cylinder, size=[0.1, 0.2, 0.06, 0.15]
        ).setColor([1, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXYPhi, limits=np.array([-1, 1, -1, 0, -3.14, 3.14])
        ).setJointState([0.75, -0.5, 0])
    else:
        C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
            ry.ST.cylinder, size=[0.1, 0.2, 0.06, 0.15]
        ).setColor([1, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXY, limits=np.array([-1, 1, -1, 0, -3.14, 3.14])
        ).setJointState([0.75, -0.5])

    pre_agent_2_frame = (
        C.addFrame("pre_agent_2_frame")
        .setParent(table)
        # .setPosition(table.getPosition() + [0, 0.5, 0.07])
        .setPosition(table.getPosition() + [0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    if agents_can_rotate[1]:
        x = C.addFrame("a2_x").setParent(pre_agent_2_frame).setJoint(
            ry.JT.transX, limits=np.array([-1, 1])
        ).setJointState([0.75])
        y = C.addFrame("a2_y").setParent(x).setJoint(
            ry.JT.transY, limits=np.array([0, 1])
        ).setJointState([0.5])
        C.addFrame("a2_phi").setParent(y).setShape(
            ry.ST.box,
            size=[0.1, 0.2, 0.06, 0.005],
            # ry.ST.cylinder, size=[4, 0.1, 0.06, 0.075]
        ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
            ry.JT.hingeZ, limits=np.array([-3.14, 3.14])
        ).setJointState([0])
    else:
        C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
            ry.ST.box,
            size=[0.1, 0.2, 0.06, 0.005],
            # ry.ST.cylinder, size=[4, 0.1, 0.06, 0.075]
        ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXY, limits=np.array([-1, 1, 0, 1, -3.14, 3.14])
        ).setJointState([0.75, 0.5])

    C.addFrame("linkage").setParent(C.getFrame("a2_x")).setShape(
        ry.ST.box,
        size=[0.05, 2, 0.06, 0.005],
        # ry.ST.cylinder, size=[4, 0.1, 0.06, 0.075]
    ).setColor([0.1, 0.1, 0.1]).setRelativePosition([0, 0, 0.1])

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.box, size=[0.2, 0.2, 0.06, 0.005]
    ).setColor([1, 0.5, 0, 0.3]).setContact(0).setRelativePosition([-0.5, -0.5, 0.07])

    C.addFrame("goal2").setParent(table).setShape(
        ry.ST.box, size=[0.2, 0.2, 0.06, 0.005]
    ).setColor([0.5, 0.5, 0, 0.2]).setContact(0).setRelativePosition([-0.5, 0.5, 0.07])

    C.addFrame("obs1").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0.0, 0, 0.07]
    ).setShape(ry.ST.box, size=[1.9, 0.2, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obs2").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0.3, 0.4, 0.07]
    ).setShape(ry.ST.box, size=[0.1, 0.5, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obs3").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [-0.3, 0.65, 0.07]
    ).setShape(ry.ST.box, size=[0.1, 0.5, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    if view:
        C.view(True)

    return C


def make_random_two_dim(
    num_agents: int = 3,
    num_obstacles: int = 5,
    num_goals: int = 3,
    agents_can_rotate=True,
    view: bool = False,
):
    if not isinstance(agents_can_rotate, list):
        agents_can_rotate = [agents_can_rotate] * num_agents
    else:
        assert len(agents_can_rotate) == num_agents

    C = make_table_with_walls(4, 4)

    added_agents = 0
    agent_names = []

    colors = []

    while added_agents < num_agents:
        c_coll_tmp = ry.Config()
        c_coll_tmp.addConfigurationCopy(C)

        pos = np.random.rand(2) * 4 - 2
        rot = np.random.rand() * 6 - 3
        size = np.random.rand(2) * 0.2 + 0.3
        color = np.random.rand(3)

        pre_agent_1_frame = (
            c_coll_tmp.addFrame(f"pre_agent_{added_agents}_frame")
            .setParent(c_coll_tmp.getFrame("table"))
            .setPosition(c_coll_tmp.getFrame("table").getPosition() + [0, 0, 0.07])
            .setShape(ry.ST.marker, size=[0.05])
            .setContact(0)
            .setJoint(ry.JT.rigid)
        )

        if agents_can_rotate[added_agents]:
            c_coll_tmp.addFrame(f"a{added_agents}").setParent(
                pre_agent_1_frame
            ).setShape(
                # ry.ST.box, size=[size[0], size[1], 0.06, 0.2]
                ry.ST.cylinder,
                size=[4, 0.1, 0.06, 0.2],
            ).setColor(color).setContact(1).setJoint(
                ry.JT.transXYPhi, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
            ).setJointState([pos[0], pos[1], rot])
        else:
            c_coll_tmp.addFrame(f"a{added_agents}").setParent(
                pre_agent_1_frame
            ).setShape(
                # ry.ST.box, size=[size[0], size[1], 0.06, 0.2]
                ry.ST.cylinder,
                size=[4, 0.1, 0.06, 0.2],
            ).setColor(color).setContact(1).setJoint(
                ry.JT.transXY, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
            ).setJointState([pos[0], pos[1]])

        binary_collision_free = c_coll_tmp.getCollisionFree()
        if binary_collision_free:
            agent_names.append(f"a{added_agents}")
            added_agents += 1

            C.clear()
            C.addConfigurationCopy(c_coll_tmp)

            colors.append(color)
        else:
            colls = c_coll_tmp.getCollisions()
            for c in colls:
                if c[2] < 0:
                    print(c)

    added_obstacles = 0

    while added_obstacles < num_obstacles:
        c_coll_tmp = ry.Config()
        c_coll_tmp.addConfigurationCopy(C)

        pos = np.random.rand(2) * 4 - 2
        size = np.random.rand(2) * 0.5 + 0.2

        c_coll_tmp.addFrame(f"obs{added_obstacles}").setParent(
            c_coll_tmp.getFrame("table")
        ).setPosition(
            c_coll_tmp.getFrame("table").getPosition() + [pos[0], pos[1], 0.07]
        ).setShape(ry.ST.box, size=[size[0], size[1], 0.06, 0.005]).setContact(
            -2
        ).setColor([0, 0, 0]).setJoint(ry.JT.rigid)

        binary_collision_free = c_coll_tmp.getCollisionFree()
        if binary_collision_free:
            added_obstacles += 1

            C.clear()
            C.addConfigurationCopy(c_coll_tmp)
        # else:
        #     colls = c_coll_tmp.getCollisions()
        #     for c in colls:
        #         if c[2] < 0:
        #             print(c)

        #     c_coll_tmp.view(True)

    keyframes = []

    for i, agent in enumerate(agent_names):
        added_goals = 0
        while added_goals < num_goals:
            pos = np.random.rand(2) * 4 - 2
            rot = np.random.rand() * 6 - 3

            c_coll_tmp = ry.Config()
            c_coll_tmp.addConfigurationCopy(C)

            if agents_can_rotate[i]:
                q = np.array([pos[0], pos[1], rot])
            else:
                q = np.array([pos[0], pos[1]])

            c_coll_tmp.setJointState(q, get_robot_joints(c_coll_tmp, agent))

            binary_collision_free = c_coll_tmp.getCollisionFree()
            # c_coll_tmp.view(True)

            if binary_collision_free:
                color = colors[i]
                C.addFrame(f"goal_{agent}_{added_goals}").setParent(
                    C.getFrame("table")
                ).setShape(ry.ST.box, size=[0.1, 0.1, 0.06, 0.005]).setColor(
                    [color[0], color[1], color[2], 0.3]
                ).setContact(0).setRelativePosition([pos[0], pos[1], 0.07])

                keyframes.append(q)
                added_goals += 1

    if view:
        C.view(True)

    return C, keyframes


def make_random_two_dim_single_goal(
    num_agents: int = 3,
    num_obstacles: int = 5,
    agents_can_rotate=True,
    view: bool = False,
):
    if not isinstance(agents_can_rotate, list):
        agents_can_rotate = [agents_can_rotate] * num_agents
    else:
        assert len(agents_can_rotate) == num_agents

    C = make_table_with_walls(4, 4)

    added_agents = 0
    agent_names = []

    colors = []

    while added_agents < num_agents:
        c_coll_tmp = ry.Config()
        c_coll_tmp.addConfigurationCopy(C)

        pos = np.random.rand(2) * 4 - 2
        rot = np.random.rand() * 6 - 3
        size = np.random.rand(2) * 0.2 + 0.3
        color = np.random.rand(3)

        pre_agent_1_frame = (
            c_coll_tmp.addFrame(f"pre_agent_{added_agents}_frame")
            .setParent(c_coll_tmp.getFrame("table"))
            .setPosition(c_coll_tmp.getFrame("table").getPosition() + [0, 0, 0.07])
            .setShape(ry.ST.marker, size=[0.05])
            .setContact(0)
            .setJoint(ry.JT.rigid)
        )

        if agents_can_rotate[added_agents]:
            c_coll_tmp.addFrame(f"a{added_agents}").setParent(
                pre_agent_1_frame
            ).setShape(
                # ry.ST.box, size=[size[0], size[1], 0.06, 0.2]
                ry.ST.cylinder,
                size=[4, 0.1, 0.06, 0.2],
            ).setColor(color).setContact(1).setJoint(
                ry.JT.transXYPhi, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
            ).setJointState([pos[0], pos[1], rot])
        else:
            c_coll_tmp.addFrame(f"a{added_agents}").setParent(
                pre_agent_1_frame
            ).setShape(
                # ry.ST.box, size=[size[0], size[1], 0.06, 0.2]
                ry.ST.cylinder,
                size=[4, 0.1, 0.06, 0.2],
            ).setColor(color).setContact(1).setJoint(
                ry.JT.transXY, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
            ).setJointState([pos[0], pos[1]])

        binary_collision_free = c_coll_tmp.getCollisionFree()
        if binary_collision_free:
            agent_names.append(f"a{added_agents}")
            added_agents += 1

            C.clear()
            C.addConfigurationCopy(c_coll_tmp)

            colors.append(color)
        else:
            colls = c_coll_tmp.getCollisions()
            for c in colls:
                if c[2] < 0:
                    print(c)

    added_obstacles = 0

    while added_obstacles < num_obstacles:
        c_coll_tmp = ry.Config()
        c_coll_tmp.addConfigurationCopy(C)

        pos = np.random.rand(2) * 4 - 2
        size = np.random.rand(2) * 0.5 + 0.2

        c_coll_tmp.addFrame(f"obs{added_obstacles}").setParent(
            c_coll_tmp.getFrame("table")
        ).setPosition(
            c_coll_tmp.getFrame("table").getPosition() + [pos[0], pos[1], 0.07]
        ).setShape(ry.ST.box, size=[size[0], size[1], 0.06, 0.005]).setContact(
            -2
        ).setColor([0, 0, 0]).setJoint(ry.JT.rigid)

        binary_collision_free = c_coll_tmp.getCollisionFree()
        if binary_collision_free:
            added_obstacles += 1

            C.clear()
            C.addConfigurationCopy(c_coll_tmp)

    keyframes = []

    while True:
        c_coll_tmp = ry.Config()
        c_coll_tmp.addConfigurationCopy(C)

        for i, agent in enumerate(agent_names):
            pos = np.random.rand(2) * 4 - 2
            rot = np.random.rand() * 6 - 3

            if agents_can_rotate[i]:
                q = np.array([pos[0], pos[1], rot])
            else:
                q = np.array([pos[0], pos[1]])

            c_coll_tmp.setJointState(q, get_robot_joints(c_coll_tmp, agent))

        binary_collision_free = c_coll_tmp.getCollisionFree()
        # c_coll_tmp.view(True)

        if binary_collision_free:
            keyframes.append(c_coll_tmp.getJointState())
            break

    if view:
        C.view(True)

    return C, keyframes


def make_two_dim_handover(view: bool = False):
    C = make_table_with_walls(4, 4)
    table = C.getFrame("table")

    pre_agent_1_frame = (
        C.addFrame("pre_agent_1_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0, 0.0, 0.07])
        # .setPosition(table.getPosition() + [-0.5, 0.8, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
        ry.ST.cylinder, size=[0.04, 0.15]
    ).setContact(1).setJoint(
        ry.JT.transXYPhi, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
    ).setJointState([-0.5, 0.8, 0])

    C.addFrame("a1_dir").setParent(C.getFrame("a1")).setShape(
        ry.ST.box, size=[0.04, 0.15, 0.05]
    ).setColor([0, 0, 0]).setContact(0).setRelativePosition([0, 0, 0.0])

    pre_agent_2_frame = (
        C.addFrame("pre_agent_2_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        # .setPosition(table.getPosition() + [0.0, -0.5, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
        ry.ST.cylinder, size=[0.04, 0.2]
    ).setColor([0.7, 0.7, 0.7]).setContact(1).setJoint(
        ry.JT.transXYPhi, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
    ).setJointState([0.0, -0.5, 0])

    C.addFrame("a2_dir").setParent(C.getFrame("a2")).setShape(
        ry.ST.box, size=[0.04, 0.2, 0.05]
    ).setColor([0, 0, 0]).setContact(0).setRelativePosition([0, 0, 0.0])

    C.addFrame("obj1").setParent(table).setShape(
        ry.ST.box, size=[0.4, 0.4, 0.06, 0.005]
    ).setColor([1, 0.5, 0, 1]).setContact(1).setRelativePosition(
        [0, 0.4, 0.07]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obj2").setParent(table).setShape(
        ry.ST.box, size=[0.3, 0.4, 0.06, 0.005]
    ).setColor([0.5, 0.5, 0, 1]).setContact(1).setRelativePosition(
        [0.5, -1.5, 0.07]
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.box, size=[0.4, 0.4, 0.06, 0.005]
    ).setColor([1, 0.5, 0, 0.3]).setContact(0).setRelativePosition([0.8, 0.4, 0.07])

    C.addFrame("goal2").setParent(table).setShape(
        ry.ST.box, size=[0.3, 0.4, 0.06, 0.005]
    ).setColor([0.5, 0.5, 0, 0.2]).setContact(0).setRelativePosition([0.8, 1.2, 0.07])

    C.addFrame("obs1").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0.0, 0, 0.07]
    ).setShape(ry.ST.box, size=[2.3, 0.2, 0.06, 0.005]).setContact(-2).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obs2").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0.4, 1.05, 0.07]
    ).setShape(ry.ST.box, size=[0.2, 1.8, 0.06, 0.005]).setContact(-2).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obs3").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [-0.4, -0.6, 0.07]
    ).setShape(ry.ST.box, size=[0.2, 0.9, 0.06, 0.005]).setContact(-2).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obs4").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0.8, 0.8, 0.07]
    ).setShape(ry.ST.box, size=[0.6, 0.2, 0.06, 0.005]).setContact(-2).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    if view:
        C.view(True)

    def compute_handover():
        box = "obj1"

        q_home = C.getJointState()

        komo = ry.KOMO(C, phases=4, slicesPerPhase=1, kOrder=1, enableCollisions=True)
        komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq, [1e1], [-0.0])

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, ["a1", box])
        komo.addObjective([1, 2], ry.FS.distance, ["a1", box], ry.OT.sos, [1e1], [-0.0])
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            ["a1", box],
            ry.OT.sos,
            [1e0, 1e0, 1e0],
        )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.positionDiff,
        #     ["a1_" + "ur_ee_marker", box],
        #     ry.OT.sos,
        #     [1e0],
        # )

        # komo.addObjective(
        #     [2], ry.FS.position, ["a2"], ry.OT.sos, [1e0, 1e1, 0], [1., -0.5, 0]
        # )

        komo.addObjective(
            [2], ry.FS.position, [box], ry.OT.sos, [1e0, 1e0, 0], [1, -1, 0]
        )

        komo.addModeSwitch([2, 3], ry.SY.stable, ["a2", box])
        komo.addObjective([2, 3], ry.FS.distance, ["a2", box], ry.OT.sos, [1e1], [-0.0])
        komo.addObjective(
            [2, 3],
            ry.FS.positionDiff,
            ["a2", box],
            ry.OT.sos,
            [1e0, 1e0, 0e0],
        )
        # komo.addObjective(
        #     [2, 3],
        #     ry.FS.positionDiff,
        #     ["a2_" + "ur_ee_marker", box],
        #     ry.OT.sos,
        #     [1e0],
        # )

        komo.addModeSwitch([3, -1], ry.SY.stable, ["table", box])
        komo.addObjective([3, -1], ry.FS.poseDiff, ["goal1", box], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[4],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 100, C, view, 2, 0)
        return keyframes

    def compute_place():
        box = "obj2"

        q_home = C.getJointState()

        komo = ry.KOMO(C, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True)
        komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq, [1e1], [-0.0])

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, ["a1", box])
        komo.addObjective([1, 2], ry.FS.distance, ["a1", box], ry.OT.sos, [1e1], [-0.0])
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            ["a1", box],
            ry.OT.sos,
            [1e0, 1e0, 1e0],
        )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.positionDiff,
        #     ["a1_" + "ur_ee_marker", box],
        #     ry.OT.sos,
        #     [1e0],
        # )

        # komo.addObjective(
        #     [2], ry.FS.position, ["a2"], ry.OT.sos, [1e0, 1e1, 0], [1., -0.5, 0]
        # )

        # komo.addObjective(
        #     [2], ry.FS.position, [box], ry.OT.sos, [1e0, 1e0, 0], [0.8, -0.8, 0]
        # )

        komo.addModeSwitch([2, -1], ry.SY.stable, ["table", box])
        komo.addObjective([2, -1], ry.FS.poseDiff, ["goal2", box], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[3],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 2000, C, view, 2, 0)
        return keyframes

    handover_keyframes = compute_handover()
    place_keyframes = compute_place()

    return C, np.concatenate([handover_keyframes, place_keyframes])


def make_single_agent_mover_env(num_goals=30, view: bool = False):
    C = make_table_with_walls(2, 2)
    table = C.getFrame("table")

    pre_agent_1_frame = (
        C.addFrame("pre_agent_1_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
        ry.ST.cylinder, size=[0.1, 0.2, 0.06, 0.075]
    ).setColor([1, 0.5, 0]).setContact(1).setJoint(
        ry.JT.transXYPhi, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
    ).setJointState([0.0, -0.5, 0.0])

    C.addFrame("obj1").setParent(table).setShape(
        ry.ST.box, size=[0.4, 0.4, 0.06, 0.005]
    ).setColor([1, 0.5, 0, 1]).setContact(1).setRelativePosition(
        [+0.5, +0.5, 0.07]
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.box, size=[0.2, 0.2, 0.06, 0.005]
    ).setColor([1, 0.5, 0, 0.3]).setContact(0).setRelativePosition([-0.5, -0.5, 0.07])

    C.addFrame("obs1").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0.7, 0, 0.07]
    ).setShape(ry.ST.box, size=[0.6, 0.2, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obs2").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [-0.7, 0, 0.07]
    ).setShape(ry.ST.box, size=[0.6, 0.2, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    if view:
        C.view(True)

    qHome = C.getJointState()

    komo = ry.KOMO(C, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True)
    komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [0.1])
    komo.addControlObjective([], 0, 1e-1)
    # komo.addControlObjective([], 1, 1e0)
    # komo.addControlObjective([], 2, 1e0)

    komo.addModeSwitch([1, 2], ry.SY.stable, ["a1", "obj1"])
    komo.addObjective([1, 2], ry.FS.distance, ["a1", "obj1"], ry.OT.eq, [1e1])
    komo.addModeSwitch([2, -1], ry.SY.stable, ["table", "obj1"])

    komo.addObjective([2, -1], ry.FS.positionDiff, ["obj1", "goal1"], ry.OT.eq, [1e1])

    komo.addObjective(
        times=[3],
        feature=ry.FS.jointState,
        frames=[],
        type=ry.OT.eq,
        scale=[1e0],
        target=qHome,
    )

    # komo.addObjective([2], ry.FS.poseDiff, ["a2", "goal2"], ry.OT.eq, [1e1])

    # komo.addObjective([3, -1], ry.FS.poseDiff, ['a1', 'goal2'], ry.OT.eq, [1e1])
    # komo.addObjective(
    #     [3, -1], ry.FS.poseDiff, ["a2", "pre_agent_2_frame"], ry.OT.eq, [1e1]
    # )

    # we try to produce a couple different solutions
    sols = []
    for _ in range(num_goals):
        keyframes = solve_komo_problem(komo, 100, C, view, 2, -1)
        if keyframes is not None:
            sols.append(keyframes)

    # # print(keyframes)

    return C, sols


def make_piano_mover_env(view: bool = False):
    C = make_table_with_walls(2, 2)
    table = C.getFrame("table")

    pre_agent_1_frame = (
        C.addFrame("pre_agent_1_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
        ry.ST.cylinder, size=[0.1, 0.2, 0.06, 0.075]
    ).setColor([1, 0.5, 0]).setContact(1).setJoint(
        ry.JT.transXYPhi, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
    ).setJointState([0.0, -0.5, 0.0])

    pre_agent_2_frame = (
        C.addFrame("pre_agent_2_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
        ry.ST.cylinder, size=[4, 0.1, 0.06, 0.075]
    ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
        ry.JT.transXYPhi, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
    ).setJointState([0, 0.5, 0.0])

    C.addFrame("obj1").setParent(table).setShape(
        ry.ST.box, size=[0.4, 0.4, 0.06, 0.005]
    ).setColor([1, 0.5, 0, 1]).setContact(1).setRelativePosition(
        [+0.5, +0.5, 0.07]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obj2").setParent(table).setShape(
        ry.ST.box, size=[0.3, 0.4, 0.06, 0.005]
    ).setColor([0.5, 0.5, 0, 1]).setContact(1).setRelativePosition(
        [0.5, -0.5, 0.07]
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.box, size=[0.2, 0.2, 0.06, 0.005]
    ).setColor([1, 0.5, 0, 0.3]).setContact(0).setRelativePosition([-0.5, -0.5, 0.07])

    C.addFrame("goal2").setParent(table).setShape(
        ry.ST.box, size=[0.2, 0.2, 0.06, 0.005]
    ).setColor([0.5, 0.5, 0, 0.2]).setContact(0).setRelativePosition([-0.5, 0.5, 0.07])

    C.addFrame("obs1").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0.7, 0, 0.07]
    ).setShape(ry.ST.box, size=[0.6, 0.2, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obs2").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [-0.7, 0, 0.07]
    ).setShape(ry.ST.box, size=[0.6, 0.2, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    if view:
        C.view(True)

    qHome = C.getJointState()

    komo = ry.KOMO(C, phases=4, slicesPerPhase=1, kOrder=1, enableCollisions=True)
    komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [0.1])
    komo.addControlObjective([], 0, 1e-1)
    # komo.addControlObjective([], 1, 1e0)
    # komo.addControlObjective([], 2, 1e0)

    komo.addModeSwitch([1, 2], ry.SY.stable, ["a1", "obj1"])
    komo.addObjective([1, 2], ry.FS.distance, ["a1", "obj1"], ry.OT.eq, [1e1])

    komo.addObjective([2, -1], ry.FS.poseDiff, ["obj1", "goal1"], ry.OT.eq, [1e1])

    komo.addModeSwitch([1, 2], ry.SY.stable, ["a2", "obj2"])
    komo.addObjective([1, 2], ry.FS.distance, ["a2", "obj2"], ry.OT.eq, [1e1])
    komo.addModeSwitch([2, -1], ry.SY.stable, ["table", "obj2"])
    komo.addModeSwitch([2, -1], ry.SY.stable, ["table", "obj1"])

    komo.addObjective([2, -1], ry.FS.poseDiff, ["obj2", "goal2"], ry.OT.eq, [1e1])

    komo.addObjective(
        times=[3],
        feature=ry.FS.jointState,
        frames=[],
        type=ry.OT.eq,
        scale=[1e0],
        target=qHome,
    )

    # komo.addObjective([2], ry.FS.poseDiff, ["a2", "goal2"], ry.OT.eq, [1e1])

    # komo.addObjective([3, -1], ry.FS.poseDiff, ['a1', 'goal2'], ry.OT.eq, [1e1])
    # komo.addObjective(
    #     [3, -1], ry.FS.poseDiff, ["a2", "pre_agent_2_frame"], ry.OT.eq, [1e1]
    # )

    solver = ry.NLP_Solver(komo.nlp(), verbose=4)
    # options.nonStrictSteps = 50;

    solver.setOptions(damping=0.01, wolfe=0.001)
    solver.solve()

    if view:
        komo.view(True, "IK solution")

    keyframes = komo.getPath()
    # print(keyframes)

    # keyframes = solve_komo_problem(komo, 100, C, view, 3, -1.5, 0.01, 0.001)

    return C, keyframes

# environment to test informed sampling
def make_two_dim_tunnel_env(view: bool = False, agents_can_rotate=True):
    if not isinstance(agents_can_rotate, list):
        agents_can_rotate = [agents_can_rotate] * 2
    else:
        assert len(agents_can_rotate) == 2

    C = make_table_with_walls(4, 4)
    table = C.getFrame("table")

    pre_agent_1_frame = (
        C.addFrame("pre_agent_1_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    if agents_can_rotate[0]:
        C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
            ry.ST.cylinder, size=[0.06, 0.15]
        ).setColor([1, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXYPhi, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
        ).setJointState([1.5, -0.0, 0])
    else:
        C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
            ry.ST.cylinder, size=[0.06, 0.15]
        ).setColor([1, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXY, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
        ).setJointState([1.5, -0.0])

    pre_agent_2_frame = (
        C.addFrame("pre_agent_2_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    if agents_can_rotate[1]:
        C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
            ry.ST.cylinder, size=[0.06, 0.15]
        ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXYPhi, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
        ).setJointState([-1.5, -0.0, 0])
    else:
        C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
            ry.ST.cylinder, size=[0.06, 0.15]
        ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXY, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
        ).setJointState([-1.5, -0.0])

    if agents_can_rotate[0]:
        g1_state = np.array([-1.5, 0.5, 0])
        # g1_state = np.array([-1.5, -0.5, 0])
    else:
        g1_state = np.array([-1.5, 0.5])
        # g1_state = np.array([-1.5, -0.5, 0])

    if agents_can_rotate[1]:
        g2_state = np.array([0.5, +0.8, 0])
    else:
        g2_state = np.array([0.5, +0.8])

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.box, size=[0.2, 0.2, 0.06, 0.005]
    ).setColor([1, 0.5, 0, 0.3]).setContact(0).setRelativePosition(
        [g1_state[0], g1_state[1], 0.07]
    )

    C.addFrame("goal2").setParent(table).setShape(
        ry.ST.box, size=[0.2, 0.2, 0.06, 0.005]
    ).setColor([0.5, 0.5, 0, 0.3]).setContact(0).setRelativePosition(
        [g2_state[0], g2_state[1], 0.07]
    )

    C.addFrame("obs1").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0.0, 0.3, 0.07]
    ).setShape(ry.ST.box, size=[2, 0.2, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obs2").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0.0, -0.3, 0.07]
    ).setShape(ry.ST.box, size=[2, 0.2, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obs3").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0.0, -0.86, 0.07]
    ).setShape(ry.ST.box, size=[0.2, 0.9, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obs4").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0.0, 1.2, 0.07]
    ).setShape(ry.ST.box, size=[0.2, 1.55, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    if view:
        C.view(True)

    keyframes = [g1_state, g2_state, C.getJointState()]

    print(keyframes)
    print(agents_can_rotate)

    # print(C.getJointLimits())

    # komo = ry.KOMO(C, phases=1, slicesPerPhase=1, kOrder=1, enableCollisions=True)
    # print(komo.nlp().getBounds())

    return C, keyframes

# environment to test informed sampling
def make_two_dim_short_tunnel_env(view: bool = False, agents_can_rotate=True):
    if not isinstance(agents_can_rotate, list):
        agents_can_rotate = [agents_can_rotate] * 2
    else:
        assert len(agents_can_rotate) == 2

    C = make_table_with_walls(4, 4)
    table = C.getFrame("table")

    pre_agent_1_frame = (
        C.addFrame("pre_agent_1_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    if agents_can_rotate[0]:
        C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
            ry.ST.box, size=[0.1, 0.5, 0.06, 0.005]
        ).setColor([1, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXYPhi, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
        ).setJointState([1.5, -0.0, 0])
    else:
        C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
            ry.ST.box, size=[0.1, 0.5, 0.06, 0.005]
        ).setColor([1, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXY, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
        ).setJointState([1.5, -0.0])

    pre_agent_2_frame = (
        C.addFrame("pre_agent_2_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    if agents_can_rotate[1]:
        C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
            ry.ST.cylinder, size=[0.06, 0.15]
        ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXYPhi, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
        ).setJointState([-1.5, -0.0, 0])
    else:
        C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
            ry.ST.cylinder, size=[0.06, 0.15]
        ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
            ry.JT.transXY, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
        ).setJointState([-1.5, -0.0])

    if agents_can_rotate[0]:
        g1_state = np.array([-1.5, 1, np.pi / 2])
        # g1_state = np.array([-1.5, -0.5, 0])
    else:
        g1_state = np.array([-1.5, 1])
        # g1_state = np.array([-1.5, -0.5, 0])

    if agents_can_rotate[1]:
        g2_state = np.array([1.5, +1, 0])
    else:
        g2_state = np.array([1.5, +1])

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.box, size=[0.5, 0.1, 0.06, 0.005]
    ).setColor([1, 0.5, 0, 0.3]).setContact(0).setRelativePosition(
        [g1_state[0], g1_state[1], 0.07]
    )

    C.addFrame("goal2").setParent(table).setShape(
        ry.ST.box, size=[0.2, 0.2, 0.06, 0.005]
    ).setColor([0.5, 0.5, 0, 0.3]).setContact(0).setRelativePosition(
        [g2_state[0], g2_state[1], 0.07]
    )

    # C.addFrame("obs1").setParent(table).setPosition(
    #     C.getFrame("table").getPosition() + [0.0, 0.3, 0.07]
    # ).setShape(ry.ST.box, size=[2, 0.2, 0.06, 0.005]).setContact(1).setColor(
    #     [0, 0, 0]
    # ).setJoint(ry.JT.rigid)

    # C.addFrame("obs2").setParent(table).setPosition(
    #     C.getFrame("table").getPosition() + [0.0, -0.3, 0.07]
    # ).setShape(ry.ST.box, size=[2, 0.2, 0.06, 0.005]).setContact(1).setColor(
    #     [0, 0, 0]
    # ).setJoint(ry.JT.rigid)

    C.addFrame("obs3").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0.0, -0.5, 0.07]
    ).setShape(ry.ST.box, size=[1.4, 1.2, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obs4").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0.0, 1.2, 0.07]
    ).setShape(ry.ST.box, size=[1.4, 1.5, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    if view:
        C.view(True)

    keyframes = [g1_state, g2_state, C.getJointState()]

    print(keyframes)
    print(agents_can_rotate)

    # print(C.getJointLimits())

    # komo = ry.KOMO(C, phases=1, slicesPerPhase=1, kOrder=1, enableCollisions=True)
    # print(komo.nlp().getBounds())

    return C, keyframes


def make_only_short_tunnel(view: bool = False):
    C = make_table_with_walls(4, 4)
    table = C.getFrame("table")

    agent_radius = 0.35

    pre_agent_1_frame = (
        C.addFrame("pre_agent_1_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
        ry.ST.cylinder, size=[0.06, agent_radius]
    ).setColor([1, 0.5, 0]).setContact(1).setJoint(
        ry.JT.transXY, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
    ).setJointState([1.5, -1.0])

    pre_agent_2_frame = (
        C.addFrame("pre_agent_2_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
        ry.ST.cylinder, size=[0.06, agent_radius]
    ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
        ry.JT.transXY, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
    ).setJointState([-1.5, -1.0])

    g1_state = np.array([-1.5, 1])
    g2_state = np.array([1.5, +1])

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.box, size=[0.5, 0.1, 0.06, 0.005]
    ).setColor([1, 0.5, 0, 0.3]).setContact(0).setRelativePosition(
        [g1_state[0], g1_state[1], 0.07]
    )

    C.addFrame("goal2").setParent(table).setShape(
        ry.ST.box, size=[0.2, 0.2, 0.06, 0.005]
    ).setColor([0.5, 0.5, 0, 0.3]).setContact(0).setRelativePosition(
        [g2_state[0], g2_state[1], 0.07]
    )

    C.addFrame("obs3").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0.0, -1.2, 0.07]
    ).setShape(ry.ST.box, size=[1.8, 1.5, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obs4").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0.0, 1.2, 0.07]
    ).setShape(ry.ST.box, size=[1.8, 1.5, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    if view:
        C.view(True)

    keyframes = [g1_state, g2_state, C.getJointState()]

    return C, keyframes


def make_2d_rai_env_3_agents(view: bool = False):
    C = make_table_with_walls(2, 2)
    table = C.getFrame("table")

    pre_agent_1_frame = (
        C.addFrame("pre_agent_1_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
        ry.ST.cylinder, size=[0.1, 0.2, 0.06, 0.15]
    ).setColor([1, 0.5, 0]).setContact(1).setJoint(
        ry.JT.transXYPhi, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
    ).setJointState([0.0, -0.5, 0.0])

    pre_agent_2_frame = (
        C.addFrame("pre_agent_2_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
        ry.ST.box,
        size=[0.1, 0.2, 0.06, 0.005],
        # ry.ST.cylinder, size=[4, 0.1, 0.06, 0.075]
    ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
        ry.JT.transXYPhi, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
    ).setJointState([0, 0.4, 0.0])

    pre_agent_3_frame = (
        C.addFrame("pre_agent_3_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a3").setParent(pre_agent_3_frame).setShape(
        ry.ST.box,
        size=[0.3, 0.2, 0.06, 0.005],
        # ry.ST.cylinder, size=[4, 0.1, 0.06, 0.075]
    ).setColor([0.5, 0.5, 1]).setContact(1).setJoint(
        ry.JT.transXYPhi, limits=np.array([-1, 1, -1, 1, -3.14, 3.14])
    ).setJointState([0.5, -0.7, 0.0])

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.box, size=[0.2, 0.2, 0.06, 0.005]
    ).setColor([1, 0.5, 0, 0.3]).setContact(0).setRelativePosition([+0.5, +0.5, 0.07])

    C.addFrame("goal2").setParent(table).setShape(
        ry.ST.box, size=[0.2, 0.2, 0.06, 0.005]
    ).setColor([0.5, 0.5, 0, 0.2]).setContact(0).setRelativePosition([-0.5, -0.5, 0.07])

    C.addFrame("goal3").setParent(table).setShape(
        ry.ST.box, size=[0.2, 0.2, 0.06, 0.005]
    ).setColor([0.5, 0.5, 1, 0.2]).setContact(0).setRelativePosition([-0.6, 0.7, 0.07])

    C.addFrame("obs1").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0.75, 0, 0.07]
    ).setShape(ry.ST.box, size=[0.499, 0.2, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obs2").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [-0.75, 0, 0.07]
    ).setShape(ry.ST.box, size=[0.499, 0.2, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obs3").setParent(table).setPosition(
        C.getFrame("table").getPosition() + [0.1, 0, 0.07]
    ).setShape(ry.ST.box, size=[0.3, 0.2, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    if view:
        C.view(True)

    q_home = C.getJointState()

    komo = ry.KOMO(C, phases=6, slicesPerPhase=1, kOrder=1, enableCollisions=True)
    komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq, [1e1])
    komo.addControlObjective([], 0, 1e-1)
    # komo.addControlObjective([], 1, 1e0)
    # komo.addControlObjective([], 2, 1e0)

    komo.addObjective([1], ry.FS.poseDiff, ["a1", "goal1"], ry.OT.eq, [1e1])
    komo.addObjective([2], ry.FS.poseDiff, ["a2", "goal2"], ry.OT.eq, [1e1])
    komo.addObjective([3], ry.FS.positionDiff, ["a3", "goal3"], ry.OT.eq, [1e1])
    komo.addObjective([4], ry.FS.positionDiff, ["a2", "goal3"], ry.OT.eq, [1e1])
    komo.addObjective([5], ry.FS.positionDiff, ["a1", "goal3"], ry.OT.eq, [1e1])

    komo.addObjective(
        times=[6],
        feature=ry.FS.jointState,
        frames=[],
        type=ry.OT.eq,
        scale=[1e0],
        target=q_home,
    )

    # komo.addObjective([3, -1], ry.FS.poseDiff, ['a1', 'goal2'], ry.OT.eq, [1e1])
    # komo.addObjective(
    #     [3, -1], ry.FS.poseDiff, ["a2", "pre_agent_2_frame"], ry.OT.eq, [1e1]
    # )

    solver = ry.NLP_Solver(komo.nlp(), verbose=4)
    # options.nonStrictSteps = 50;

    solver.setOptions(damping=0.01, wolfe=0.001)
    solver.solve()

    if view:
        komo.view(True, "IK solution")

    keyframes = komo.getPath()
    # print(keyframes)

    return C, keyframes


def small_angle_quaternion(axis, delta_theta):
    axis = np.asarray(axis) / np.linalg.norm(axis)

    # Compute quaternion components
    half_theta = delta_theta / 2
    q_w = 1.0  # cos(half_theta) approximated to 1 for small angles
    q_xyz = axis * half_theta  # sin(half_theta) ≈ half_theta

    return np.array([q_w, *q_xyz])


def make_box_sorting_env(view: bool = False):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    # C.addFile(ry.raiPath('panda/panda.g'), namePrefix='a1_') \
    #         .setParent(C.getFrame('table')) \
    #         .setRelativePosition([-0.3, 0.5, 0]) \
    #         .setRelativeQuaternion([0.7071, 0, 0, -0.7071]) \
    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0.5, 0.5, 0.0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    # C.getFrame('a1_ur_coll0').setContact(-2)

    C.addFile(robot_path, namePrefix="a2_").setParent(
        C.getFrame("table")
    ).setRelativePosition([+0.5, 0.5, 0.0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    # C.getFrame('a2_ur_coll0').setContact(-2)

    w = 2
    d = 2
    h = 2
    size = np.array([0.3, 0.2, 0.1])

    for k in range(d):
        for i in range(h):
            for j in range(w):
                axis = np.random.randn(3)
                axis /= np.linalg.norm(axis)
                delta_theta = np.random.rand() * 0 + 0.3
                perturbation_quaternion = small_angle_quaternion(axis, delta_theta * 0)

                pos = np.array(
                    [
                        j * size[0] * 1.3 - w / 2 * size[0] + size[0] / 2,
                        k * size[1] * 1.3 - 0.2,
                        i * size[2] * 1.3 + 0.05 + 0.4,
                    ]
                )
                C.addFrame("obj" + str(i) + str(j) + str(k)).setParent(table).setShape(
                    ry.ST.box, [size[0], size[1], size[2], 0.005]
                ).setPosition([pos[0], pos[1], pos[2]]).setMass(0.1).setColor(
                    np.random.rand(3)
                ).setContact(1).setQuaternion(perturbation_quaternion).setJoint(
                    ry.JT.rigid
                )

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.marker, [0.3, 0.2, 0.1, 0.005]
    ).setPosition([0, 1, 0.3]).setColor([0.1, 0.1, 0.1, 0.2]).setContact(0).setJoint(
        ry.JT.rigid
    )

    C.addFrame("goal2").setParent(table).setShape(
        ry.ST.marker, [0.3, 0.2, 0.1, 0.005]
    ).setPosition([0, 1, 0.3]).setColor([0.1, 0.1, 0.1, 0.2]).setContact(0)

    # sim = ry.Simulation(C, ry.SimulationEngine.physx, verbose=0) #try verbose=2

    # tau=.01

    # # C.view(True)

    # for t in range(int(3./tau)):
    #     # time.sleep(tau)

    #     sim.step([], tau, ry.ControlMode.spline)

    #     [X, q, V, qDot] = sim.getState()
    #     C.setFrameState(X)

    #     # C.view()
    #     # C.view_savePng('./z.vid/')

    #     #if (t%10)==0:
    #     #    C.view(False, f'Note: the sim operates *directly* on the given config\nt:{t:4d} = {tau*t:5.2f}sec')

    q_init = C.getJointState()
    q_init[0] += 1
    q_init[6] -= 1
    C.setJointState(q_init)

    if view:
        C.view(True)

    qHome = C.getJointState()

    komo = ry.KOMO(C, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True)
    komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq, [1e1], [-0.1])

    komo.addControlObjective([], 0, 1e-1)
    # komo.addControlObjective([], 1, 1e-1)
    # komo.addControlObjective([], 2, 1e-1)

    box = "obj100"
    robot_prefix = "a1_"

    komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "ur_vacuum", box])
    komo.addObjective(
        [1, 2],
        ry.FS.distance,
        [robot_prefix + "ur_vacuum", box],
        ry.OT.sos,
        [1e1],
    )
    komo.addObjective(
        [1, 2],
        ry.FS.positionDiff,
        [robot_prefix + "ur_ee_marker", box],
        ry.OT.sos,
        [1e1],
    )
    komo.addObjective(
        [1, 2],
        ry.FS.scalarProductYZ,
        [robot_prefix + "ur_ee_marker", box],
        ry.OT.sos,
        [1e1],
    )
    komo.addObjective(
        [1, 2],
        ry.FS.scalarProductZZ,
        [robot_prefix + "ur_ee_marker", box],
        ry.OT.sos,
        [1e1],
    )

    komo.addModeSwitch([2, -1], ry.SY.stable, ["table", box])
    komo.addObjective([2, -1], ry.FS.poseDiff, ["goal1", box], ry.OT.eq, [1e1])

    komo.addObjective(
        times=[3],
        feature=ry.FS.jointState,
        frames=[],
        type=ry.OT.eq,
        scale=[1e0],
        target=qHome,
    )

    solver = ry.NLP_Solver(komo.nlp(), verbose=4)
    solver.setOptions(damping=0.1, wolfe=0.001)
    solver.solve()

    if view:
        komo.view(True, "IK solution")

    keyframes_a1 = komo.getPath()

    komo = ry.KOMO(C, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True)
    komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq, [1e1], [-0.1])

    komo.addControlObjective([], 0, 1e-1)
    # komo.addControlObjective([], 1, 1e-1)
    # komo.addControlObjective([], 2, 1e-1)

    box = "obj101"
    robot_prefix = "a2_"

    komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "ur_vacuum", box])
    komo.addObjective(
        [1, 2], ry.FS.distance, [robot_prefix + "ur_vacuum", box], ry.OT.sos, [1e1]
    )
    komo.addObjective(
        [1, 2],
        ry.FS.positionDiff,
        [robot_prefix + "ur_ee_marker", box],
        ry.OT.sos,
        [1e1],
    )
    komo.addObjective(
        [1, 2],
        ry.FS.scalarProductYZ,
        [robot_prefix + "ur_ee_marker", box],
        ry.OT.sos,
        [1e1],
    )
    komo.addObjective(
        [1, 2],
        ry.FS.scalarProductZZ,
        [robot_prefix + "ur_ee_marker", box],
        ry.OT.sos,
        [1e1],
    )

    komo.addModeSwitch([2, -1], ry.SY.stable, ["table", box])
    komo.addObjective([2, -1], ry.FS.poseDiff, ["goal1", box], ry.OT.eq, [1e1])

    komo.addObjective(
        times=[3],
        feature=ry.FS.jointState,
        frames=[],
        type=ry.OT.eq,
        scale=[1e0],
        target=qHome,
    )

    solver = ry.NLP_Solver(komo.nlp(), verbose=4)
    solver.setOptions(damping=0.1, wolfe=0.001)
    solver.solve()

    if view:
        komo.view(True, "IK solution")

    keyframes_a2 = komo.getPath()

    keyframes = np.concatenate([keyframes_a1, keyframes_a2])
    # print(keyframes)
    return C, keyframes


def make_ur10_arm_orientation_env(num_robots=2):
    assert num_robots <= 2
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    # C.addFile(ry.raiPath('panda/panda.g'), namePrefix='a1_') \
    #         .setParent(C.getFrame('table')) \
    #         .setRelativePosition([-0.3, 0.5, 0]) \
    #         .setRelativeQuaternion([0.7071, 0, 0, -0.7071]) \
    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0.5, 0.5, 0.0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    # C.getFrame('a1_ur_coll0').setContact(-2)

    if num_robots == 2:
        C.addFile(robot_path, namePrefix="a2_").setParent(
            C.getFrame("table")
        ).setRelativePosition([+0.5, 0.5, 0.0]).setRelativeQuaternion(
            [0.7071, 0, 0, -0.7071]
        ).setJoint(ry.JT.rigid)

    C.addFrame("obj_1").setParent(C.getFrame("table")).setRelativePosition(np.array([0.3, 0, 0.15])).setShape(
        ry.ST.cylinder, size=[0.2, 0.05]
    ).setColor([1, 0.3, 0.3, 1]).setContact(1).setQuaternion([1, 0, 0, 0]).setJoint(ry.JT.rigid)

    C.addFrame("obj_2").setParent(C.getFrame("table")).setRelativePosition(np.array([-0.3, 0, 0.15])).setShape(
        ry.ST.cylinder, size=[0.2, 0.05]
    ).setColor([0.3, 1, 0.3, 1]).setContact(1).setQuaternion([1, 0, 0, 0]).setJoint(ry.JT.rigid)

    C.addFrame("goal_1").setParent(C.getFrame("table")).setRelativePosition(np.array([-0.1, 0, 0.15])).setShape(
        ry.ST.cylinder, size=[0.2, 0.05]
    ).setColor([1, 0.3, 0.3, 0.1]).setContact(0).setQuaternion([1, 0, 0, 0]).setJoint(ry.JT.rigid)

    C.addFrame("goal_2").setParent(C.getFrame("table")).setRelativePosition(np.array([0.1, 0, 0.15])).setShape(
        ry.ST.cylinder, size=[0.2, 0.05]
    ).setColor([0.3, 1, 0.3, 0.1]).setContact(0).setQuaternion([1, 0, 0, 0]).setJoint(ry.JT.rigid)

    def compute_keyframes_for_obj(robot_prefix, box, goal="goal1"):
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "ur_base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(c_tmp, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True)
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [0.00]
        )

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "ur_vacuum", box])
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.distance,
        #     [robot_prefix + "ur_vacuum", box],
        #     ry.OT.ineq,
        #     [-1e0],
        #     [0.02],
        # )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + "ur_vacuum", box],
            ry.OT.sos,
            [1e1, 1e1, 1e1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXZ,
            [robot_prefix + "ur_ee_marker", box],
            ry.OT.sos,
            [1e1],
        )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.scalarProductZZ,
        #     [robot_prefix + "ur_ee_marker", box],
        #     ry.OT.eq,
        #     [1e1],
        #     [0]
        # )

        komo.addModeSwitch([2, -1], ry.SY.stable, ["table", box])
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [5e1])

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 20, c_tmp, False, 3, -1.5)
        return keyframes


    k1 = compute_keyframes_for_obj("a1_", "obj_1", "goal_1")
    k2 = compute_keyframes_for_obj("a2_", "obj_2", "goal_2")

    return C, [k1, k2]


def make_stacking_with_holding_env(num_robots=2):
    assert num_robots <= 2
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    # C.addFile(ry.raiPath('panda/panda.g'), namePrefix='a1_') \
    #         .setParent(C.getFrame('table')) \
    #         .setRelativePosition([-0.3, 0.5, 0]) \
    #         .setRelativeQuaternion([0.7071, 0, 0, -0.7071]) \
    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0.5, 0.5, 0.0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    # C.getFrame('a1_ur_coll0').setContact(-2)

    if num_robots == 2:
        C.addFile(robot_path, namePrefix="a2_").setParent(
            C.getFrame("table")
        ).setRelativePosition([+0.5, 0.5, 0.0]).setRelativeQuaternion(
            [0.7071, 0, 0, -0.7071]
        ).setJoint(ry.JT.rigid)

    C.addFrame("obj_1").setParent(C.getFrame("table")).setRelativePosition(np.array([0.3, 0, 0.15])).setShape(
        ry.ST.cylinder, size=[0.2, 0.05]
    ).setColor([1, 0.3, 0.3, 1]).setContact(1).setQuaternion([1, 0, 0, 0]).setJoint(ry.JT.rigid)

    C.addFrame("obj_2").setParent(C.getFrame("table")).setRelativePosition(np.array([-0.3, 0, 0.15])).setShape(
        ry.ST.cylinder, size=[0.2, 0.05]
    ).setColor([0.3, 1, 0.3, 1]).setContact(1).setQuaternion([1, 0, 0, 0]).setJoint(ry.JT.rigid)

    C.addFrame("goal_1").setParent(C.getFrame("table")).setRelativePosition(np.array([0.0, 0, 0.15])).setShape(
        ry.ST.cylinder, size=[0.2, 0.05]
    ).setColor([1, 0.3, 0.3, 0.1]).setContact(0).setQuaternion([1, 0, 0, 0]).setJoint(ry.JT.rigid)

    C.addFrame("goal_2").setParent(C.getFrame("table")).setRelativePosition(np.array([0.0, 0, 0.351])).setShape(
        ry.ST.cylinder, size=[0.2, 0.05]
    ).setColor([0.3, 1, 0.3, 0.1]).setContact(0).setQuaternion([1, 0, 0, 0]).setJoint(ry.JT.rigid)

    # C.view(True)

    def compute_keyframes_for_obj(robot_prefix, box, goal="goal1"):
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "ur_base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(c_tmp, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True)
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [0.00]
        )

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "ur_vacuum", box])
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.distance,
        #     [robot_prefix + "ur_vacuum", box],
        #     ry.OT.ineq,
        #     [-1e0],
        #     [0.02],
        # )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + "ur_vacuum", box],
            ry.OT.sos,
            [1e1, 1e1, 1e1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXZ,
            [robot_prefix + "ur_ee_marker", box],
            ry.OT.sos,
            [1e1],
        )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.scalarProductZZ,
        #     [robot_prefix + "ur_ee_marker", box],
        #     ry.OT.eq,
        #     [1e1],
        #     [0]
        # )

        komo.addModeSwitch([2, -1], ry.SY.stable, ["table", box])
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [5e1])

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 20, c_tmp, False, 3, -1.5)
        return keyframes

    k1 = compute_keyframes_for_obj("a1_", "obj_1", "goal_1")
    k2 = compute_keyframes_for_obj("a2_", "obj_2", "goal_2")

    return C, [k1, k2]


def make_single_arm_stick_env(clutter = False):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0.5, 0.5, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    C.addFrame("a1_stick").setParent(C.getFrame("a1_ur_vacuum")).setShape(
        ry.ST.cylinder, size=[0.3, 0.02]
    ).setColor([0.1, 0.1, 0.1]).setRelativeQuaternion([0.707, 0, 0.707, 0]).setRelativePosition([0.2, 0, 0.]).setContact(-1)

    C.addFrame("a1_stick_ee").setParent(C.getFrame("a1_stick")).setShape(
        ry.ST.sphere, size=[0.02]
    ).setColor([1, 0, 0, 0.5]).setRelativePosition([0, 0, 0.15]).setContact(-1)

    C.addFrame("obs").setParent(
        C.getFrame("table")
    ).setPosition(
        C.getFrame("table").getPosition() + [0, 0, 0.07]
    ).setShape(ry.ST.box, size=[0.2, 0.2, 0.06, 0.005]).setContact(
        -2
    ).setColor([0, 0, 0])

    xy_start_pos = [0.3, 0.3]
    xy_goal_pos = [-0.3, -0.3]

    C.addFrame("start_pt").setParent(table
    ).setPosition(
        table.getPosition() + [xy_start_pos[0], xy_start_pos[1], 0.07]
    ).setShape(ry.ST.box, size=[0.05, 0.05, 0.06, 0.005]).setContact(
        0
    ).setColor([0, 1, 0, 0.2])

    C.addFrame("goal_pt").setParent(table
    ).setPosition(
        table.getPosition() + [xy_goal_pos[0], xy_goal_pos[1], 0.07]
    ).setShape(ry.ST.box, size=[0.05, 0.05, 0.06, 0.005]).setContact(
        0
    ).setColor([1, 0, 0, 0.2])

    if clutter:
        for i in range(5):
            pos = np.random.uniform(-0.5, 1, 2)
            pos[1] -= 0.7
            size = np.random.uniform(0.1, 0.3, 2)

            # avoid occluding start/goal: resample pos until neither start nor goal lies inside the obstacle footprint
            margin = 0.1
            # the obs shape uses size[1] for both x and y extents (see below), so use that
            hx = size[0] / 2.0
            hy = size[1] / 2.0

            def _point_in_rect(pt, center, hx, hy, margin):
                return (abs(pt[0] - center[0]) <= hx + margin) and (abs(pt[1] - center[1]) <= hy + margin)

            # resample until both start and goal are outside the obstacle rectangle (with margin)
            max_tries = 100
            tries = 0
            while (_point_in_rect(xy_start_pos, pos, hx, hy, margin) or _point_in_rect(xy_goal_pos, pos, hx, hy, margin)) and tries < max_tries:
                pos = np.random.uniform(-0.5, 1, 2)
                pos[1] -= 0.7
                tries += 1
            
            print(tries)

            C.addFrame(f"obs_{i}").setParent(
                C.getFrame("table")
            ).setPosition(
                C.getFrame("table").getPosition() + [pos[0], pos[1], 0.07]
            ).setShape(ry.ST.box, size=[size[1], size[1], 0.06, 0.005]).setContact(
                -3
            ).setColor([0, 0, 0])

    # C.view(True)

    def compute_pose_from_pos(robot_prefix, pos):
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "ur_base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=2, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addObjective(
            [1],
            ry.FS.position,
            [robot_prefix + "stick_ee"],
            ry.OT.eq,
            [1, 1, 0],
            [pos[0], pos[1], 0],
        )
        komo.addObjective(
            [1],
            ry.FS.vectorZ,
            [robot_prefix + "stick_ee"],
            ry.OT.eq,
            [1],
            [0, 0, -1],
        )
        komo.addObjective(
            [1],
            ry.FS.position,
            [robot_prefix + "stick_ee"],
            ry.OT.eq,
            [0, 0, 1],
            [0, 0, 0.26],
        )

        komo.addObjective(
            times=[2, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 20, c_tmp, False, 3, -1.5)
        return keyframes[0, :]

    start_pose = compute_pose_from_pos("a1_", xy_start_pos)
    goal_pose = compute_pose_from_pos("a1_", xy_goal_pos)

    return C, [start_pose, goal_pose]


def make_dual_arm_stick_env(clutter=False):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    def add_robot(prefix, base_pos):
        C.addFile(robot_path, namePrefix=prefix).setParent(
            C.getFrame("table")
        ).setRelativePosition([base_pos[0], base_pos[1], 0]).setRelativeQuaternion(
            [0.7071, 0, 0, -0.7071]
        ).setJoint(ry.JT.rigid)

        C.addFrame(f"{prefix}stick").setParent(C.getFrame(f"{prefix}ur_vacuum")).setShape(
            ry.ST.cylinder, size=[0.3, 0.02]
        ).setColor([0.1, 0.1, 0.1]).setRelativeQuaternion([0.707, 0, 0.707, 0]).setRelativePosition([0.2, 0, 0.]).setContact(-1)

        C.addFrame(f"{prefix}stick_ee").setParent(C.getFrame(f"{prefix}stick")).setShape(
            ry.ST.sphere, size=[0.02]
        ).setColor([1, 0, 0, 0.5]).setRelativePosition([0, 0, 0.15]).setContact(-1)

    add_robot("a1_", [-0.5, 0.5])
    add_robot("a2_", [0.5, 0.5])

    C.addFrame("obs").setParent(
        C.getFrame("table")
    ).setPosition(
        C.getFrame("table").getPosition() + [0, 0, 0.07]
    ).setShape(ry.ST.box, size=[0.2, 0.2, 0.06, 0.005]).setContact(
        -2
    ).setColor([0, 0, 0])

    r1_xy_start_pos = [0.3, 0.3]
    r1_xy_goal_pos = [-0.3, -0.3]
    
    r2_xy_start_pos = [-0.3, 0.3]
    r2_xy_goal_pos = [0.3, -0.3]

    C.addFrame("start_pt").setParent(table
    ).setPosition(
        table.getPosition() + [r1_xy_start_pos[0], r1_xy_start_pos[1], 0.07]
    ).setShape(ry.ST.box, size=[0.05, 0.05, 0.06, 0.005]).setContact(
        0
    ).setColor([0, 1, 0, 0.2])

    C.addFrame("goal_pt").setParent(table
    ).setPosition(
        table.getPosition() + [r1_xy_goal_pos[0], r1_xy_goal_pos[1], 0.07]
    ).setShape(ry.ST.box, size=[0.05, 0.05, 0.06, 0.005]).setContact(
        0
    ).setColor([1, 0, 0, 0.2])


    C.addFrame("r2_start_pt").setParent(table
    ).setPosition(
        table.getPosition() + [r2_xy_start_pos[0], r2_xy_start_pos[1], 0.07]
    ).setShape(ry.ST.box, size=[0.05, 0.05, 0.06, 0.005]).setContact(
        0
    ).setColor([0, 1, 0, 0.2])

    C.addFrame("r2_goal_pt").setParent(table
    ).setPosition(
        table.getPosition() + [r2_xy_goal_pos[0], r2_xy_goal_pos[1], 0.07]
    ).setShape(ry.ST.box, size=[0.05, 0.05, 0.06, 0.005]).setContact(
        0
    ).setColor([1, 0, 0, 0.2])

    if clutter:
        for i in range(10):
            pos = np.random.uniform(-0.5, 1, 2)
            pos[1] -= 0.7
            size = np.random.uniform(0.1, 0.3, 2)

            # avoid occluding start/goal: resample pos until neither start nor goal lies inside the obstacle footprint
            margin = 0.1
            # the obs shape uses size[1] for both x and y extents (see below), so use that
            hx = size[0] / 2.0
            hy = size[1] / 2.0

            def _point_in_rect(pt, center, hx, hy, margin):
                return (abs(pt[0] - center[0]) <= hx + margin) and (abs(pt[1] - center[1]) <= hy + margin)

            # resample until both start and goal are outside the obstacle rectangle (with margin)
            max_tries = 100
            tries = 0
            while (
                _point_in_rect(r1_xy_start_pos, pos, hx, hy, margin)
                or _point_in_rect(r1_xy_goal_pos, pos, hx, hy, margin)
                or _point_in_rect(r2_xy_start_pos, pos, hx, hy, margin)
                or _point_in_rect(r2_xy_goal_pos, pos, hx, hy, margin)
            ) and tries < max_tries:
                pos = np.random.uniform(-0.5, 1, 2)
                pos[1] -= 0.7
                tries += 1
            
            print(tries)

            C.addFrame(f"obs_{i}").setParent(
                C.getFrame("table")
            ).setPosition(
                C.getFrame("table").getPosition() + [pos[0], pos[1], 0.07]
            ).setShape(ry.ST.box, size=[size[1], size[1], 0.06, 0.005]).setContact(
                -3
            ).setColor([0, 0, 0])

    # C.view(True)

    def compute_pose_from_pos(robot_prefix, pos):
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "ur_base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=2, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addObjective(
            [1],
            ry.FS.position,
            [robot_prefix + "stick_ee"],
            ry.OT.eq,
            [1, 1, 0],
            [pos[0], pos[1], 0],
        )
        komo.addObjective(
            [1],
            ry.FS.vectorZ,
            [robot_prefix + "stick_ee"],
            ry.OT.eq,
            [1],
            [0, 0, -1],
        )
        komo.addObjective(
            [1],
            ry.FS.position,
            [robot_prefix + "stick_ee"],
            ry.OT.eq,
            [0, 0, 1],
            [0, 0, 0.26],
        )

        komo.addObjective(
            times=[2, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 20, c_tmp, False, 3, -1.5)
        return keyframes[0]

    r1_start_pose = compute_pose_from_pos("a1_", r1_xy_start_pos)
    r1_goal_pose = compute_pose_from_pos("a1_", r1_xy_goal_pos)
    
    r2_start_pose = compute_pose_from_pos("a2_", r2_xy_start_pos)
    r2_goal_pose = compute_pose_from_pos("a2_", r2_xy_goal_pos)

    return C, [r1_start_pose, r1_goal_pose], [r2_start_pose, r2_goal_pose]


def make_egg_carton_env(num_boxes=9, view: bool = False):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0.5, 0.5, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    # C.getFrame('a1_ur_coll0').setContact(-5)

    C.addFile(robot_path, namePrefix="a2_").setParent(
        C.getFrame("table")
    ).setRelativePosition([+0.5, 0.5, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    # C.getFrame('a2_ur_coll0').setContact(-5)

    w = 3
    d = 3
    h = 1
    size = np.array([0.3, 0.1, 0.07])

    all_boxes = []

    for k in range(d):
        for i in range(h):
            for j in range(w):
                axis = np.random.randn(3)
                axis /= np.linalg.norm(axis)
                delta_theta = np.random.rand() * 0.1 + 0.3
                perturbation_quaternion = small_angle_quaternion(axis, 0 * delta_theta)

                pos = np.array(
                    [
                        j * size[0] * 1.3 - w / 2 * size[0] + size[0] / 2,
                        k * size[1] * 1.3 - 0.4,
                        i * size[2] * 1.3 + 0.05 + 0.1,
                    ]
                )
                box_name = "obj" + str(i) + str(j) + str(k)
                all_boxes.append(box_name)
                C.addFrame(box_name).setParent(table).setShape(
                    ry.ST.box, [size[0], size[1], size[2], 0.005]
                ).setRelativePosition([pos[0], pos[1], pos[2]]).setMass(0.1).setColor(
                    np.random.rand(3)
                ).setContact(1).setQuaternion(perturbation_quaternion).setJoint(
                    ry.JT.rigid
                )

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.marker, [0.3, 0.2, 0.1, 0.005]
    ).setPosition([0, 1, 0.3]).setColor([0.1, 0.1, 0.1, 0.2]).setContact(0).setJoint(
        ry.JT.rigid
    )

    C.addFrame("goal2").setParent(table).setShape(
        ry.ST.marker, [0.3, 0.2, 0.1, 0.005]
    ).setPosition([0, 1, 0.3]).setColor([0.1, 0.1, 0.1, 0.2]).setContact(0)

    # pairs = C.getCollidablePairs()

    # for i in range(0, len(pairs), 2):
    #     print(pairs[i], pairs[i + 1])

    # sim = ry.Simulation(C, ry.SimulationEngine.physx, verbose=0)  # try verbose=2

    # tau = 0.01

    # # C.view(True)

    # for t in range(int(3.0 / tau)):
    #     # time.sleep(tau)

    #     sim.step([], tau, ry.ControlMode.spline)

    #     [X, q, V, qDot] = sim.getState()
    #     C.setFrameState(X)

    #     # C.view()
    #     # C.view_savePng('./z.vid/')

    #     # if (t%10)==0:
    #     #    C.view(False, f'Note: the sim operates *directly* on the given config\nt:{t:4d} = {tau*t:5.2f}sec')

    q_init = C.getJointState()
    q_init[0] += 1
    q_init[6] -= 1
    C.setJointState(q_init)

    if view:
        C.view(True)

    qHome = C.getJointState()

    def compute_keyframes_for_obj(robot_prefix, box, goal="goal1"):
        komo = ry.KOMO(C, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True)
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.1]
        )

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "ur_vacuum", box])
        komo.addObjective(
            [1, 2],
            ry.FS.distance,
            [robot_prefix + "ur_vacuum", box],
            ry.OT.sos,
            [1e0],
            [0.05],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + "ur_vacuum", box],
            ry.OT.sos,
            [1e1, 1e1, 0],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + "ur_ee_marker", box],
            ry.OT.sos,
            [1e1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductYZ,
            [robot_prefix + "ur_ee_marker", box],
            ry.OT.sos,
            [1e1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductZZ,
            [robot_prefix + "ur_ee_marker", box],
            ry.OT.sos,
            [1e1],
        )

        komo.addModeSwitch([2, -1], ry.SY.stable, ["table", box])
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[3],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=qHome,
        )

        solver = ry.NLP_Solver(komo.nlp(), verbose=4)
        solver.setOptions(damping=0.1, wolfe=0.001)
        solver.solve()

        if view:
            komo.view(True, "IK solution")

        return komo.getPath()

    keyframes = {"a1_": [], "a2_": []}
    all_robots = ["a1_", "a2_"]

    for b in all_boxes[:num_boxes]:
        r = random.choice(all_robots)
        res = compute_keyframes_for_obj(r, b)
        keyframes[r].append((b, res))

    return C, keyframes


def make_crl_logo_rearrangement_env(num_robots=4, view: bool = False):
    assert num_robots <= 4, "Only a maximum of 4 robots are supported"

    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0.5, 0.5, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    # C.getFrame('a1_ur_coll0').setContact(-5)

    if num_robots >= 2:
        C.addFile(robot_path, namePrefix="a2_").setParent(
            C.getFrame("table")
        ).setRelativePosition([+0.5, 0.5, 0]).setRelativeQuaternion(
            [0.7071, 0, 0, -0.7071]
        ).setJoint(ry.JT.rigid)

    if num_robots >= 3:
        C.addFile(robot_path, namePrefix="a3_").setParent(
            C.getFrame("table")
        ).setRelativePosition([+0.5, -0.6, 0]).setRelativeQuaternion(
            [0.7071, 0, 0, 0.7071]
        ).setJoint(ry.JT.rigid)

    if num_robots >= 4:
        C.addFile(robot_path, namePrefix="a4_").setParent(
            C.getFrame("table")
        ).setRelativePosition([-0.5, -0.6, 0]).setRelativeQuaternion(
            [0.7071, 0, 0, 0.7071]
        ).setJoint(ry.JT.rigid)

    # C.getFrame('a2_ur_coll0').setContact(-5)

    w = 10
    d = 3
    size = np.array([0.1, 0.1, 0.1])

    boxes = []
    goals = []

    crl_logo = np.array(
        [
            [0, 1, 1, 0, 1, 1, 0, 0, 1, 0],
            [1, 0, 0, 0, 1, 1, 0, 0, 1, 0],
            [0, 1, 1, 0, 1, 0, 1, 0, 1, 1],
        ]
    )

    def get_pos(j, k):
        stretch = 1.2
        pos = np.array(
            [
                j * size[0] * stretch
                - (w - 1) * stretch / 2 * size[0]
                + size[0] / 2
                - 0.1,
                k * size[1] * stretch - 0.2,
                0.085,
            ]
        )

        # if j > 2:
        #     pos[0] += 0.12
        # if j > 5:
        #     pos[0] += 0.12

        return pos

    def get_intermediate_pos(j, k):
        stretch = 1.2
        pos = np.array(
            [
                j * size[0] * stretch
                - (w - 1) * stretch / 2 * size[0]
                + size[0] / 2
                - 0.1,
                k * size[1] * stretch - 0.2,
                0.085,
            ]
        )

        return pos

    indices = []
    for k in range(d):
        for j in range(w):
            if j == 3 or j == 7:
                continue
            indices.append([k, j])

    sequence = [i for i, _ in enumerate(indices)]
    shuffled_sequence = sequence.copy()
    random.shuffle(shuffled_sequence)

    used_positions = []

    for i, s in enumerate(shuffled_sequence):
        k, j = indices[i]
        k_rnd, j_rnd = indices[s]

        pos = get_pos(j, k)
        rnd_pos = get_pos(j_rnd, k_rnd)

        used_positions.append(tuple(list(pos.tobytes())))

        color = [69 / 255, 144 / 255, 195 / 255, 1]
        # color = [46/255, 108/255, 164/255, 1]
        # color = [84/255, 188/255, 232/255, 1]
        if crl_logo[2 - k, j] == 0:
            color = [1, 1, 1, 1]

        C.addFrame("obj" + str(j_rnd) + str(k_rnd)).setParent(table).setShape(
            ry.ST.box, [size[0], size[1], size[2], 0.5]
        ).setRelativePosition([rnd_pos[0], rnd_pos[1], rnd_pos[2]]).setMass(
            0.1
        ).setColor(np.array(color)).setContact(1).setJoint(ry.JT.rigid)

        C.addFrame("goal" + str(j) + str(k)).setParent(table).setShape(
            ry.ST.marker, [size[0], size[1], size[2], 0.005]
        ).setRelativePosition([pos[0], pos[1], pos[2]]).setColor(color).setContact(
            0
        ).setJoint(ry.JT.rigid)

        boxes.append("obj" + str(j_rnd) + str(k_rnd))
        goals.append("goal" + str(j) + str(k))

    intermediate_goals = []

    for k in range(-1, d + 1):
        for j in range(-1, w + 1):
            pos = get_intermediate_pos(j, k)

            if tuple(list(pos.tobytes())) in used_positions:
                continue

            C.addFrame("intermediate_goal" + str(j) + str(k)).setParent(table).setShape(
                ry.ST.box, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition([pos[0], pos[1], pos[2]]).setColor(
                [0, 0, 0.1, 0.1]
            ).setContact(0).setJoint(ry.JT.rigid)

            intermediate_goals.append("intermediate_goal" + str(j) + str(k))

    random.shuffle(intermediate_goals)

    if view:
        C.view(True)

    def compute_rearrangment(
        robot_prefix, box, intermediate_goal, goal, directly_place=False
    ):
        # set everything but the crrent box to non-contact
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "ur_base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        for frame_name in boxes:
            if frame_name != box:
                c_tmp.getFrame(frame_name).setContact(0)

        komo = ry.KOMO(
            c_tmp, phases=5, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "ur_vacuum", box])
        komo.addObjective(
            [1, 2],
            ry.FS.distance,
            [robot_prefix + "ur_vacuum", box],
            ry.OT.ineq,
            [-1e0],
            [0.02],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + "ur_vacuum", box],
            ry.OT.sos,
            [1e1, 1e1, 0],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductYZ,
            [robot_prefix + "ur_ee_marker", box],
            ry.OT.sos,
            [1e1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductZZ,
            [robot_prefix + "ur_ee_marker", box],
            ry.OT.sos,
            [1e1],
        )

        # for pick and place directly
        if directly_place:
            komo.addModeSwitch([2, -1], ry.SY.stable, ["table", box])
            komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

            komo.addObjective(
                times=[3, -1],
                feature=ry.FS.jointState,
                frames=[],
                type=ry.OT.eq,
                scale=[1e0],
                target=q_home,
            )

        else:
            komo.addModeSwitch([2, 3], ry.SY.stable, ["table", box])
            komo.addObjective(
                [2, 3], ry.FS.poseDiff, [intermediate_goal, box], ry.OT.eq, [1e1]
            )

            komo.addModeSwitch([3, 4], ry.SY.stable, [robot_prefix + "ur_vacuum", box])
            komo.addObjective(
                [3, 4],
                ry.FS.distance,
                [robot_prefix + "ur_vacuum", box],
                ry.OT.ineq,
                [-1e0],
                [0.02],
            )
            komo.addObjective(
                [3, 4],
                ry.FS.positionDiff,
                [robot_prefix + "ur_vacuum", box],
                ry.OT.sos,
                [1e1, 1e1, 0],
            )
            komo.addObjective(
                [3, 4],
                ry.FS.scalarProductYZ,
                [robot_prefix + "ur_ee_marker", box],
                ry.OT.sos,
                [1e1],
            )
            komo.addObjective(
                [3, 4],
                ry.FS.scalarProductZZ,
                [robot_prefix + "ur_ee_marker", box],
                ry.OT.sos,
                [1e1],
            )

            komo.addModeSwitch([4, -1], ry.SY.stable, ["table", box])
            komo.addObjective([4, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

            komo.addObjective(
                times=[5],
                feature=ry.FS.jointState,
                frames=[],
                type=ry.OT.eq,
                scale=[1e0],
                target=q_home,
            )

        keyframes = solve_komo_problem(komo, 5, c_tmp, False, 3, -1.5)
        return keyframes


    # all_robots = ["a1_", "a2_"]
    all_robots = ["a1_", "a2_", "a3_", "a4_"]

    all_robots = all_robots[:num_robots]

    # direct_pick_place_keyframes = {"a1_": {}, "a2_": {}}
    # indirect_pick_place_keyframes = {"a1_": {}, "a2_": {}}

    direct_pick_place_keyframes = {}
    indirect_pick_place_keyframes = {}

    for r in all_robots:
        direct_pick_place_keyframes[r] = {}
        indirect_pick_place_keyframes[r] = {}

    for r in all_robots:
        for box, intermediate_goal, goal in zip(boxes, intermediate_goals, goals):
            r1 = compute_rearrangment(
                r, box, intermediate_goal, goal, directly_place=True
            )
            if r1 is not None:
                direct_pick_place_keyframes[r][box] = r1[:2]

            r2 = compute_rearrangment(r, box, intermediate_goal, goal)
            if r2 is not None:
                indirect_pick_place_keyframes[r][box] = r2[:4]

    all_objs = boxes.copy()
    random.shuffle(all_objs)

    box_goal = {}
    for b, g in zip(boxes, goals):
        box_goal[b] = g

    keyframes = []

    for i in range(len(all_objs)):
        obj_to_move = all_objs[i]
        goal = box_goal[obj_to_move]

        goal_location_is_free = False
        for prev_moved_obj in all_objs[:i]:
            # check if the 'coordinates' of a boxes goal location appear in the
            # objects that were already moved. If yes,
            # we already moved the object that previoulsy occupied
            # this location.
            if goal[-2:] == prev_moved_obj[-2:]:
                goal_location_is_free = True
                break

        place_directly = False
        if goal_location_is_free:
            place_directly = True

        while True:
            robot = random.choice(all_robots)

            if (
                (place_directly and obj_to_move in direct_pick_place_keyframes[robot])
                or obj_to_move in indirect_pick_place_keyframes[robot]
            ):
                break

            print("choosing robot")

        if place_directly:
            keyframes.append(
                (
                    robot,
                    obj_to_move,
                    direct_pick_place_keyframes[robot][obj_to_move],
                    goal,
                )
            )
        else:
            keyframes.append(
                (
                    robot,
                    obj_to_move,
                    indirect_pick_place_keyframes[robot][obj_to_move],
                    goal,
                )
            )

    return C, keyframes, all_robots


def make_box_rearrangement_env(num_robots=2, num_boxes=9, view: bool = False):
    assert num_boxes <= 9, "A maximum of 9 boxes are supported"
    assert num_robots <= 4, "A maximum of 4 robots are supported"

    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0.5, 0.5, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    # C.getFrame('a1_ur_coll0').setContact(-5)

    if num_robots >= 2:
        C.addFile(robot_path, namePrefix="a2_").setParent(
            C.getFrame("table")
        ).setRelativePosition([+0.5, 0.5, 0]).setRelativeQuaternion(
            [0.7071, 0, 0, -0.7071]
        ).setJoint(ry.JT.rigid)

    if num_robots >= 3:
        C.addFile(robot_path, namePrefix="a3_").setParent(
            C.getFrame("table")
        ).setRelativePosition([+0.5, -0.6, 0]).setRelativeQuaternion(
            [0.7071, 0, 0, 0.7071]
        ).setJoint(ry.JT.rigid)

    if num_robots >= 4:
        C.addFile(robot_path, namePrefix="a4_").setParent(
            C.getFrame("table")
        ).setRelativePosition([-0.5, -0.6, 0]).setRelativeQuaternion(
            [0.7071, 0, 0, 0.7071]
        ).setJoint(ry.JT.rigid)

    # C.getFrame('a2_ur_coll0').setContact(-5)

    w = 3
    d = 3
    size = np.array([0.1, 0.1, 0.1])

    boxes = []
    goals = []

    cnt = 0
    for k in range(d):
        for j in range(w):
            axis = np.random.randn(3)
            axis /= np.linalg.norm(axis)
            delta_theta = np.random.rand() * 0.1 + 0.3
            perturbation_quaternion = small_angle_quaternion(axis, 0 * delta_theta)

            pos = np.array(
                [
                    j * size[0] * 1.5 - w / 2 * size[0] + size[0] / 2,
                    k * size[1] * 1.5 - 0.2,
                    0.085,
                ]
            )
            C.addFrame("obj" + str(j) + str(k)).setParent(table).setShape(
                ry.ST.ssBox, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition([pos[0], pos[1], pos[2]]).setMass(0.1).setColor(
                np.random.rand(3)
            ).setContact(1).setQuaternion(perturbation_quaternion).setJoint(ry.JT.rigid)

            C.addFrame("goal" + str(j) + str(k)).setParent(table).setShape(
                ry.ST.marker, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition([pos[0], pos[1], pos[2]]).setColor(
                [0, 0, 0.1, 0.5]
            ).setContact(0).setQuaternion(perturbation_quaternion).setJoint(ry.JT.rigid)

            boxes.append("obj" + str(j) + str(k))
            goals.append("goal" + str(j) + str(k))

            cnt += 1

            if cnt == num_boxes:
                break

        if cnt == num_boxes:
            break

    intermediate_goals = []

    for k in range(d + 2):
        for j in range(w + 2):
            if k == 0 or k == d + 1 or j == 0 or j == w + 1:
                pos = np.array(
                    [
                        j * size[0] * 1.5 - (w + 2) / 2 * size[0],
                        k * size[1] * 1.5 - 0.35,
                        0.085,
                    ]
                )

                C.addFrame("intermediate_goal" + str(j) + str(k)).setParent(
                    table
                ).setShape(
                    ry.ST.marker, [size[0], size[1], size[2], 0.005]
                ).setRelativePosition([pos[0], pos[1], pos[2]]).setColor(
                    [0, 0, 0.1, 0.1]
                ).setContact(0).setJoint(ry.JT.rigid)

                intermediate_goals.append("intermediate_goal" + str(j) + str(k))

    if view:
        C.view(True)

    # figure out what should go where
    # random.shuffle(boxes)
    random.shuffle(goals)

    while True:
        print()
        obj_in_same_place = False
        for i, obj in enumerate(boxes):
            print(obj)
            print(goals[i])
            if obj[-2:] == goals[i][-2:]:
                print(obj)
                obj_in_same_place = True

        if not obj_in_same_place:
            break

        random.shuffle(goals)

    random.shuffle(intermediate_goals)

    def compute_rearrangment(
        robot_prefix, box, intermediate_goal, goal, directly_place=False
    ):
        # set everything but the crrent box to non-contact
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "ur_base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        for frame_name in boxes:
            if frame_name != box:
                c_tmp.getFrame(frame_name).setContact(0)

        komo = ry.KOMO(
            c_tmp, phases=5, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "ur_vacuum", box])
        komo.addObjective(
            [1, 2],
            ry.FS.distance,
            [robot_prefix + "ur_vacuum", box],
            ry.OT.sos,
            [1e0],
            [0.05],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + "ur_vacuum", box],
            ry.OT.sos,
            [1e1, 1e1, 1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductYZ,
            [robot_prefix + "ur_ee_marker", box],
            ry.OT.sos,
            [1e1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductZZ,
            [robot_prefix + "ur_ee_marker", box],
            ry.OT.sos,
            [1e1],
        )

        # for pick and place directly
        if directly_place:
            komo.addModeSwitch([2, -1], ry.SY.stable, ["table", box])
            komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

            komo.addObjective(
                times=[3, -1],
                feature=ry.FS.jointState,
                frames=[],
                type=ry.OT.eq,
                scale=[1e0],
                target=q_home,
            )

        else:
            komo.addModeSwitch([2, 3], ry.SY.stable, ["table", box])
            komo.addObjective(
                [2, 3], ry.FS.poseDiff, [intermediate_goal, box], ry.OT.eq, [1e1]
            )

            komo.addModeSwitch([3, 4], ry.SY.stable, [robot_prefix + "ur_vacuum", box])
            komo.addObjective(
                [3, 4],
                ry.FS.distance,
                [robot_prefix + "ur_vacuum", box],
                ry.OT.sos,
                [1e0],
                [0.05],
            )
            komo.addObjective(
                [3, 4],
                ry.FS.positionDiff,
                [robot_prefix + "ur_vacuum", box],
                ry.OT.sos,
                [1e1, 1e1, 1],
            )
            komo.addObjective(
                [3, 4],
                ry.FS.scalarProductYZ,
                [robot_prefix + "ur_ee_marker", box],
                ry.OT.sos,
                [1e1],
            )
            komo.addObjective(
                [3, 4],
                ry.FS.scalarProductZZ,
                [robot_prefix + "ur_ee_marker", box],
                ry.OT.sos,
                [1e1],
            )

            komo.addModeSwitch([4, -1], ry.SY.stable, ["table", box])
            komo.addObjective([4, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

            komo.addObjective(
                times=[5],
                feature=ry.FS.jointState,
                frames=[],
                type=ry.OT.eq,
                scale=[1e0],
                target=q_home,
            )

        keyframes = solve_komo_problem(komo, 5, c_tmp, view, 3, -1.5)
        return keyframes

    # all_robots = ["a1_", "a2_"]
    all_robots = ["a1_", "a2_", "a3_", "a4_"]

    all_robots = all_robots[:num_robots]

    # direct_pick_place_keyframes = {"a1_": {}, "a2_": {}}
    # indirect_pick_place_keyframes = {"a1_": {}, "a2_": {}}

    direct_pick_place_keyframes = {}
    indirect_pick_place_keyframes = {}

    for r in all_robots:
        direct_pick_place_keyframes[r] = {}
        indirect_pick_place_keyframes[r] = {}

    for r in all_robots:
        for box, intermediate_goal, goal in zip(boxes, intermediate_goals, goals):
            r1 = compute_rearrangment(
                r, box, intermediate_goal, goal, directly_place=True
            )
            direct_pick_place_keyframes[r][box] = r1[:2]

            r2 = compute_rearrangment(r, box, intermediate_goal, goal)
            indirect_pick_place_keyframes[r][box] = r2[:4]

            # r3 = compute_rearrangment(
            #     "a2_", box, intermediate_goal, goal, directly_place=True
            # )
            # direct_pick_place_keyframes["a2_"][box] = r3[:2]

            # r4 = compute_rearrangment("a2_", box, intermediate_goal, goal)
            # indirect_pick_place_keyframes["a2_"][box] = r4[:4]

    all_objs = boxes.copy()
    random.shuffle(all_objs)

    robot_to_use = []

    while True:
        robot_to_use = []

        for _ in range(len(all_objs)):
            r = random.choice(all_robots)
            robot_to_use.append(r)

            print(r)

        robot_unused = False
        for r in all_robots:
            if robot_to_use.count(r) == 0:
                robot_unused = True

        if not robot_unused:
            break

        print(robot_to_use)

    box_goal = {}
    for b, g in zip(boxes, goals):
        box_goal[b] = g

    keyframes = []

    for i in range(len(all_objs)):
        obj_to_move = all_objs[i]
        goal = box_goal[obj_to_move]

        goal_location_is_free = False
        for prev_moved_obj in all_objs[:i]:
            # check if the 'coordinates' of a boxes goal location appear in the
            # objects that were already moved. If yes,
            # we already moved the object that previoulsy occupied
            # this location.
            if goal[-2:] == prev_moved_obj[-2:]:
                goal_location_is_free = True
                break

        place_directly = False
        if goal_location_is_free:
            place_directly = True

        robot = robot_to_use[i]

        if place_directly:
            keyframes.append(
                (
                    robot,
                    obj_to_move,
                    direct_pick_place_keyframes[robot][obj_to_move],
                    goal,
                )
            )
        else:
            keyframes.append(
                (
                    robot,
                    obj_to_move,
                    indirect_pick_place_keyframes[robot][obj_to_move],
                    goal,
                )
            )

    return C, keyframes, all_robots


def make_box_stacking_env(
    num_robots=2, num_boxes=9, robot_types = "ur10", view: bool = False, make_and_return_all_keyframes: bool = False, skill_starts: bool = False,
    round_robin_assignment: bool = False, num_stacks: int = 1, spread_picks: bool = False, spread_pick_fraction: float = 0.45,
):
    assert num_boxes <= 9, "A maximum of 9 boxes are supported"
    assert num_robots <= 6, "A maximum of 6 robots are supported"

    if isinstance(robot_types, str):
        robot_types = [robot_types] * num_robots

    assert num_robots <= len(robot_types)

    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2-0.06/2])
        .setShape(ry.ST.box, size=[3, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    ur10_path = os.path.join(
        os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_two_finger.g"
    )

    ur5_path = os.path.join(
        # os.path.dirname(__file__), "../../assets/models/rai/ur5/ur5.g"
        os.path.dirname(__file__), "../../assets/models/rai/ur5_vamp/ur5_vamp.g"
    )

    kuka_path = os.path.join(
        os.path.dirname(__file__), "../../assets/models/rai/kuka_drake/kuka_two_finger.g"
    )

    def get_robot_and_type_prefix(idx: int):
        if robot_types[idx] == "ur5":
            return ur5_path, "ur_"
        elif robot_types[idx] == "ur10":
            return ur10_path, "ur_"
        else:
            return kuka_path, "kuka_"

    all_robots = []

    rotations = [
        [0.7071, 0, 0, -0.7071],
        [0.7071, 0, 0, -0.7071],
        [0.7071, 0, 0, 0.7071],
        [0.7071, 0, 0, 0.7071],
    ]
    ur5_rotations = [
        [0.7071, 0, 0, -0.7071],
        [0.7071, 0, 0, -0.7071],
        [0.7071, 0, 0, 0.7071],
        [0.7071, 0, 0, 0.7071],
    ]

    positions = [
        [-0.5, 0.5, 0.03],
        [+0.5, 0.5, 0.03],
        [+0.5, -0.6, 0.03],
        [-0.5, -0.6, 0.03]
    ]

    ur5_positions = [
        [-0.3, 0.3, 0.03],
        [+0.5, 0.3, 0.03],
        [+0.5, -0.4, 0.03],
        [-0.3, -0.4, 0.03]
    ]

    if num_robots > 4:
        rotations = [
            [0.7071, 0, 0, -0.7071],
            [0.7071, 0, 0, -0.7071],
            [0.7071, 0, 0, 0.7071],
            [0.7071, 0, 0, 0.7071],
            [1, 0, 0, 0.],
            [0, 0, 0, 1],
        ]
        ur5_rotations = [
            [0.7071, 0, 0, -0.7071],
            [0.7071, 0, 0, -0.7071],
            [0.7071, 0, 0, 0.7071],
            [0.7071, 0, 0, 0.7071],
        
            [0, 0, 0, 1],
            [1, 0, 0, 0],
        ]

        positions = [
            [-0.4, 0.5, 0.03],
            [+0.4, 0.5, 0.03],
            [+0.4, -0.6, 0.03],
            [-0.4, -0.6, 0.03],
            [-0.7, -0., 0.03],
            [+0.7, -0., 0.03]
        ]

        ur5_positions = [
            [-0.1, 0.3, 0.03],
            [+0.3, 0.3, 0.03],
            [+0.3, -0.4, 0.03],
            [-0.1, -0.4, 0.03],
            [+0.6, -0.1, 0.03],
            [-0.4, -0.1, 0.03]
        ]


    def get_rotation(robot, i):
        if robot == "ur5":
            return ur5_rotations[i]
        else:
            return rotations[i]

    def get_position(robot, i):
        if robot == "ur5":
            return ur5_positions[i]
        else:
            return positions[i]


    for i in range(num_robots):
        idx = i+1

        robot_path, robot_type_prefix = get_robot_and_type_prefix(i)
        all_robots.append(f"a{idx}_{robot_type_prefix}")
        C.addFile(robot_path, namePrefix=f"a{idx}_").setParent(
            C.getFrame("table")
        ).setRelativePosition(get_position(robot_types[i], i)).setRelativeQuaternion(
            get_rotation(robot_types[i], i)
        ).setJoint(ry.JT.rigid)


    w = 3
    d = 3
    size = np.array([0.05, 0.05, 0.05])

    boxes = []
    goals = []

    height = 0.065

    def get_pos(j, k):
        pos = np.array(
            [
                j * size[0] * 3 - w / 2 * size[0] + size[0] / 2,
                k * size[1] * 3 - 0.2,
                height,
            ]
        )
        return pos

    if spread_picks:
        stack_xy = np.array([0.0, -0.05])
        for cnt in range(num_boxes):
            r_idx = cnt % num_robots
            slot = cnt // num_robots
            n_slots = (num_boxes - 1 - r_idx) // num_robots + 1

            base = np.array(get_position(robot_types[r_idx], r_idx)[:2], dtype=float)
            to_stack = stack_xy - base
            anchor = base + spread_pick_fraction * to_stack
            reach = to_stack / np.linalg.norm(to_stack)
            perp = np.array([-reach[1], reach[0]])
            xy = anchor + (slot - (n_slots - 1) / 2.0) * 3 * size[0] * perp

            axis = np.random.randn(3)
            axis /= np.linalg.norm(axis)
            perturbation_quaternion = small_angle_quaternion(axis, 0.0)

            name = f"{r_idx}{slot}"
            C.addFrame("obj" + name).setParent(table).setShape(
                ry.ST.ssBox, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition([xy[0], xy[1], height]).setMass(0.1).setColor(
                np.random.rand(3)
            ).setContact(1).setQuaternion(perturbation_quaternion).setJoint(ry.JT.rigid)

            C.addFrame("goal" + name).setParent(table).setShape(
                ry.ST.box, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition(
                [stack_xy[0], stack_xy[1], cnt * size[2] * 1.1 + height]
            ).setColor([0, 0, 0.1, 0.5]).setContact(0).setQuaternion(
                perturbation_quaternion
            ).setJoint(ry.JT.rigid)

            boxes.append("obj" + name)
            goals.append("goal" + name)

    cnt = 0
    for k in range(d):
        if spread_picks:
            break
        for j in range(w):
            if k == 1 and j == 1:
                continue

            axis = np.random.randn(3)
            axis /= np.linalg.norm(axis)
            delta_theta = np.random.rand() * 0.1 + 0.3
            perturbation_quaternion = small_angle_quaternion(axis, 0 * delta_theta)

            pos = get_pos(j, k)

            C.addFrame("obj" + str(j) + str(k)).setParent(table).setShape(
                # ry.ST.sphere, [0.05, 0.025]
                ry.ST.ssBox, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition([pos[0], pos[1], pos[2]]).setMass(0.1).setColor(
                np.random.rand(3)
            ).setContact(1).setQuaternion(perturbation_quaternion).setJoint(ry.JT.rigid)

            if num_stacks == 1:
                goal_pos = [get_pos(1, 1)[0], get_pos(1, 1)[1], cnt * size[2] * 1.1 + height]
            else:
                # Place goals at +/- 0.3 on X, centered on Y
                stack_idx = cnt % 2
                stack_height = (cnt // 2) * size[2] * 1.1 + height
                if stack_idx == 0:
                    goal_pos = [-0.3, -0.05, stack_height]
                else:
                    goal_pos = [0.3, -0.05, stack_height]
                    
            C.addFrame("goal" + str(j) + str(k)).setParent(table).setShape(
                ry.ST.box, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition(
                goal_pos
            ).setColor([0, 0, 0.1, 0.5]).setContact(0).setQuaternion(
                perturbation_quaternion
            ).setJoint(ry.JT.rigid)

            boxes.append("obj" + str(j) + str(k))
            goals.append("goal" + str(j) + str(k))

            cnt += 1

            if cnt == num_boxes:
                break

        if cnt == num_boxes:
            break

    # print("goal position")
    # print(C.getFrame("goal21").getPosition())

    if view:
        C.view(True)

    # figure out what should go where
    if not spread_picks:
        random.shuffle(boxes)

    def compute_rearrangment(c_tmp, robot_prefix, box, goal):
        # set everything but the current box to non-contact
        robot_base = robot_prefix + "base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=2, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "gripper", box])
        
        grasp_offset = np.array([0., 0., 0.])
        if skill_starts:
            grasp_offset[2] = 0.2

        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + "gripper_center", box],
            ry.OT.sos,
            [1e1, 1e1, 1],
            target=grasp_offset
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductZZ,
            [robot_prefix + "gripper_center", box],
            ry.OT.sos,
            [1e1],
            [-1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXX,
            [robot_prefix + "gripper_center", box],
            ry.OT.sos,
            [1e1],
            [1],
        )

        target_offset = np.array([0, 0, 0, 0, 0, 0, 0])
        if skill_starts:
            target_offset[2] = 0.2

        # for pick and place directly
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1], target=target_offset)

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 5, c_tmp, view, 3, -1.5)
        return keyframes

    # all_robots = ["a1_", "a2_", "a3_", "a4_"]
    # all_robots = all_robots[:num_robots]

    if make_and_return_all_keyframes:
        direct_pick_place_keyframes = {}
        
        for r in all_robots:
            direct_pick_place_keyframes[r] = {}

        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        for box, goal in zip(boxes, goals):
            for r in all_robots:
                c_tmp_2 = ry.Config()
                c_tmp_2.addConfigurationCopy(c_tmp)
                # c_tmp_2.computeCollisions()

                r1 = compute_rearrangment(c_tmp_2, r, box, goal)

                if r1 is not None:
                    direct_pick_place_keyframes[r][box] = r1[:2]

            c_tmp.getFrame(box).setRelativePosition(
                c_tmp.getFrame(goal).getRelativePosition()
            )

        keyframes = []

        # for r, b, g in zip(robot_to_use, boxes, goals):
        for b in boxes:
            for r in all_robots:
                if b in direct_pick_place_keyframes[r]:
                    keyframes.append(
                        (
                            r,
                            b,
                            direct_pick_place_keyframes[r][b],
                        )
                    )
                    
        return C, keyframes, all_robots
    else:
        direct_pick_place_keyframes = {}

        for r in all_robots:
            direct_pick_place_keyframes[r] = {}

        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_to_use = []

        for box_index, (box, goal) in enumerate(zip(boxes, goals)):
            c_tmp_2 = ry.Config()
            c_tmp_2.addConfigurationCopy(c_tmp)
            # c_tmp_2.computeCollisions()

            if round_robin_assignment:
                n = len(all_robots)
                r, r1 = None, None
                for k in range(n):
                    r = all_robots[(box_index + k) % n]
                    c_try = ry.Config()
                    c_try.addConfigurationCopy(c_tmp)
                    r1 = compute_rearrangment(c_try, r, box, goal)
                    if r1 is not None:
                        break
                if r1 is None:
                    raise RuntimeError(f"no robot can pick {box} and place it at {goal}")
            else:
                # OLD: random branch (retry until it finds robots that can reach box/goal)
                while True:
                    r = random.choice(all_robots)
                    r1 = compute_rearrangment(c_tmp_2, r, box, goal)

                    if r1 is not None:
                        break

            direct_pick_place_keyframes[r][box] = r1[:2]
            robot_to_use.append(r)

            c_tmp.getFrame(box).setRelativePosition(
                c_tmp.getFrame(goal).getRelativePosition()
            )

        box_goal = {}
        for b, g in zip(boxes, goals):
            box_goal[b] = g

        keyframes = []

        for r, b, g in zip(robot_to_use, boxes, goals):
            keyframes.append(
                (
                    r,
                    b,
                    direct_pick_place_keyframes[r][b],
                    g,
                )
            )

        return C, keyframes, all_robots
    

def make_isolated_box_stacking_env(num_robots=2, num_boxes_per_robot=9, robot_types = "ur10", view: bool = False, make_and_return_all_keyframes: bool = False):
    C = ry.Config()

    C_individual, keyframes, robot = make_box_stacking_env(1, num_boxes_per_robot, robot_types)
    
    grid_spacing = 3.5
    grid_cols = 3

    all_keyframes = {}
    all_robots = []

    for i in range(num_robots):
        prefix = f"prefix_{i}_"
        C.addConfigurationCopy(C_individual, prefix)

        col = i % grid_cols
        row = i // grid_cols
        offset = np.array([
            (col - 1) * grid_spacing,
            (row - 1) * grid_spacing,
            0,
        ])

        for f in C.getFrames():
            if prefix in f.name:
                pos = C_individual.getFrame(f.name[len(prefix):]).getPosition()
                f.setPosition(pos + offset)

        per_robot_keyframes = []
        for robot, box, poses, goal in keyframes:
            per_robot_keyframes.append((prefix + robot, prefix + box, poses, prefix + goal))

        all_keyframes[prefix + robot] = per_robot_keyframes

        all_robots.append(prefix + robot)

    # randomize keyframe ordering: merge per-robot sequences preserving relative order within each robot
    sequenced_keyframes = []

    randomized = False
    if randomized:
        indices = {r: 0 for r in all_keyframes}
        robots_remaining = list(all_keyframes.keys())
        while robots_remaining:
            r = random.choice(robots_remaining)
            sequenced_keyframes.append(all_keyframes[r][indices[r]])
            indices[r] += 1
            if indices[r] >= len(all_keyframes[r]):
                robots_remaining.remove(r)

    else:
        for i in range(len(per_robot_keyframes)):
            for r in all_robots:
                sequenced_keyframes.append(all_keyframes[r][i])

    return C, sequenced_keyframes, all_robots, all_keyframes


def make_pyramid_env(
    num_robots=2, num_boxes=6, mixed_robots: bool = False, view: bool = False
):
    assert num_boxes <= 9, "A maximum of 6 boxes are supported"
    assert num_robots <= 4, "A maximum of 4 robots are supported"

    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    ur10_path = os.path.join(
        os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_two_finger.g"
    )

    kuka_path = os.path.join(
        os.path.dirname(__file__), "../../assets/models/rai/kuka_drake/kuka_two_finger.g"
    )

    def get_robot_and_type_prefix(idx: int):
        if not mixed_robots:
            return ur10_path, "ur_"
        else:
            if idx in [0, 2]:
                return ur10_path, "ur_"
            else:
                return kuka_path, "kuka_"

    # robot_path = ur10_path

    all_robots = []

    robot_path, robot_type_prefix = get_robot_and_type_prefix(0)
    all_robots.append(f"a1_{robot_type_prefix}")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0.5, 0.5, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    # C.getFrame('a1_ur_coll0').setContact(-5)

    if num_robots >= 2:
        robot_path, robot_type_prefix = get_robot_and_type_prefix(1)
        all_robots.append(f"a2_{robot_type_prefix}")

        C.addFile(robot_path, namePrefix="a2_").setParent(
            C.getFrame("table")
        ).setRelativePosition([+0.5, 0.5, 0]).setRelativeQuaternion(
            [0.7071, 0, 0, -0.7071]
        ).setJoint(ry.JT.rigid)

    if num_robots >= 3:
        robot_path, robot_type_prefix = get_robot_and_type_prefix(2)
        all_robots.append(f"a3_{robot_type_prefix}")

        C.addFile(robot_path, namePrefix="a3_").setParent(
            C.getFrame("table")
        ).setRelativePosition([+0.5, -0.6, 0]).setRelativeQuaternion(
            [0.7071, 0, 0, 0.7071]
        ).setJoint(ry.JT.rigid)

    if num_robots >= 4:
        robot_path, robot_type_prefix = get_robot_and_type_prefix(3)
        all_robots.append(f"a4_{robot_type_prefix}")

        C.addFile(robot_path, namePrefix="a4_").setParent(
            C.getFrame("table")
        ).setRelativePosition([-0.5, -0.6, 0]).setRelativeQuaternion(
            [0.7071, 0, 0, 0.7071]
        ).setJoint(ry.JT.rigid)

    # C.getFrame('a2_ur_coll0').setContact(-5)
    height = 0.065

    size = np.array([0.05, 0.05, 0.05])

    poses = [
        np.array([size[0] * 1.1, 0, height]),
        np.array([0, 0, height]),
        np.array([-size[0] * 1.1, 0, height]),

        np.array([size[0] / 2  * 1.1, 0, height + size[2] * 1.1]),
        np.array([-size[0] / 2  * 1.1, 0, height + size[2] * 1.1]),

        np.array([0, 0, height + 2 * size[2] * 1.1]),
    ]

    boxes = []
    goals = []

    for i in range(num_boxes):
        pose = poses[i]

        goal_name = "goal" + str(i)
        C.addFrame(goal_name).setParent(table).setShape(
            ry.ST.box, [size[0], size[1], size[2], 0.005]
        ).setRelativePosition(
            [pose[0], pose[1], pose[2]]
        ).setColor([0, 0, 0.1, 0.5]).setContact(0).setJoint(ry.JT.rigid)

        goals.append(goal_name)

        obj_name = "obj" + str(i)
        C.addFrame(obj_name).setParent(table).setShape(
            ry.ST.ssBox, [size[0], size[1], size[2], 0.005]
        ).setRelativePosition([0, 0, -1]).setMass(0.1).setColor(
            np.random.rand(3)
        ).setContact(0).setJoint(ry.JT.rigid)

        boxes.append(obj_name)

    if view:
        C.view(True)

    def compute_rearrangment(c_tmp, robot_prefix, box, goal):
        # set everything but the current box to non-contact
        robot_base = robot_prefix + "base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=2, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "gripper", box])
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.distance,
        #     [robot_prefix + "ur_gripper_center", box],
        #     ry.OT.sos,
        #     [1e0],
        #     # [0.05],
        # )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + "gripper_center", box],
            ry.OT.sos,
            [1e1, 1e1, 1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductZZ,
            [robot_prefix + "gripper_center", box],
            ry.OT.sos,
            [1e1],
            [-1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXX,
            [robot_prefix + "gripper_center", box],
            ry.OT.sos,
            [1e1],
            [1],
        )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.scalarProductZZ,
        #     [robot_prefix + "ur_gripper", box],
        #     ry.OT.sos,
        #     [1e1],
        # )

        # komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "ur_vacuum", box])
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.distance,
        #     [robot_prefix + "ur_vacuum", box],
        #     ry.OT.sos,
        #     [1e0],
        #     [0.05],
        # )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.positionDiff,
        #     [robot_prefix + "ur_vacuum", box],
        #     ry.OT.sos,
        #     [1e1, 1e1, 1],
        # )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.scalarProductYZ,
        #     [robot_prefix + "ur_ee_marker", box],
        #     ry.OT.sos,
        #     [1e1],
        # )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.scalarProductZZ,
        #     [robot_prefix + "ur_ee_marker", box],
        #     ry.OT.sos,
        #     [1e1],
        # )

        # for pick and place directly
        # komo.addModeSwitch([2, -1], ry.SY.stable, ["table", box])
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 5, c_tmp, view, 3, -1.5)
        return keyframes

    # all_robots = ["a1_", "a2_", "a3_", "a4_"]
    # all_robots = all_robots[:num_robots]

    direct_pick_place_keyframes = {}

    for r in all_robots:
        direct_pick_place_keyframes[r] = {}

    c_tmp = ry.Config()
    c_tmp.addConfigurationCopy(C)

    robot_to_use = []

    for box, goal in zip(boxes, goals):
        c_tmp_2 = ry.Config()
        c_tmp_2.addConfigurationCopy(c_tmp)
        # c_tmp_2.computeCollisions()

        c_tmp_2.getFrame(box).setRelativePosition([0, 0, 0.6])
        c_tmp_2.getFrame(box).setContact(1)

        while True:
            r = random.choice(all_robots)
            r1 = compute_rearrangment(c_tmp_2, r, box, goal)

            if r1 is not None:
                break

        direct_pick_place_keyframes[r][box] = r1[:2]
        robot_to_use.append(r)

        c_tmp.getFrame(box).setRelativePosition(
            c_tmp.getFrame(goal).getRelativePosition()
        )

    box_goal = {}
    for b, g in zip(boxes, goals):
        box_goal[b] = g

    keyframes = []

    for r, b, g in zip(robot_to_use, boxes, goals):
        keyframes.append(
            (
                r,
                b,
                direct_pick_place_keyframes[r][b],
                goal,
            )
        )

    return C, keyframes, all_robots


def make_handover_env(skill:bool = False, view: bool = False):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    # C.addFile(ry.raiPath('panda/panda.g'), namePrefix='a1_') \
    #         .setParent(C.getFrame('table')) \
    #         .setRelativePosition([-0.3, 0.5, 0]) \
    #         .setRelativeQuaternion([0.7071, 0, 0, -0.7071]) \
    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    print(robot_path)

    C.addFile(robot_path, namePrefix="a1_").setParent(table).setRelativePosition(
        [-0.5, -0.5, 0.0]
    ).setRelativeQuaternion([0.7071, 0, 0, 0.7071]).setJoint(ry.JT.rigid)

    # C.getFrame('a1_ur_coll0').setContact(-2)

    C.addFile(robot_path, namePrefix="a2_").setParent(table).setRelativePosition(
        [+0.5, 0.5, 0.0]
    ).setRelativeQuaternion([0.7071, 0, 0, -0.7071]).setJoint(ry.JT.rigid)

    C.addFrame("obj1").setParent(table).setShape(
        ry.ST.box, size=[0.4, 0.4, 0.2, 0.005]
    ).setColor([1, 0.5, 0, 1]).setContact(1).setRelativePosition(
        [+0.5, -1.0, 0.15]
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.box, size=[0.4, 0.4, 0.2, 0.005]
    ).setColor([1, 0.5, 0, 0.2]).setContact(0).setRelativePosition(
        [-0.5, 1.0, 0.15]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obs1").setParent(table).setRelativePosition([-0.5, 1, 0.7]).setShape(
        ry.ST.box, size=[1, 1, 0.1, 0.005]
    ).setColor([0.3, 0.3, 0.3]).setContact(1)

    C.addFrame("obs2").setParent(table).setRelativePosition([0.5, -1, 0.7]).setShape(
        ry.ST.box, size=[1, 1, 0.1, 0.005]
    ).setColor([0.3, 0.3, 0.3]).setContact(1)

    if view:
        C.view(True)

    qHome = C.getJointState()
    qHome[0] = -1
    qHome[6] = -1
    C.setJointState(qHome)

    qHome = C.getJointState()
    box = "obj1"

    if skill:
        komo = ry.KOMO(C, phases=5, slicesPerPhase=1, kOrder=1, enableCollisions=True)
        # komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [0])
        komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0])

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 3], ry.SY.stable, ["a1_" + "ur_vacuum", box])
        komo.addObjective(
            [1, 3], ry.FS.distance, ["a1_" + "ur_vacuum", box], ry.OT.sos, [1e1], [0.01]
        )
        komo.addObjective(
            [1, 3],
            ry.FS.distance,
            ["a1_" + "ur_vacuum", box],
            ry.OT.ineq,
            [-1e0],
            [0.00],
        )
        komo.addObjective(
            [1, 3],
            ry.FS.positionDiff,
            ["a1_" + "ur_vacuum", box],
            ry.OT.sos,
            [1e1, 1e1, 0],
            [-0.05, 0.05, 0]
        )
        komo.addObjective(
            [1, 3],
            ry.FS.scalarProductXZ,
            ["a1_" + "ur_ee_marker", "table"],
            ry.OT.sos,
            [2e1],
            [-1],
        )

        komo.addObjective(
            [2], ry.FS.distance, ["a2_" + "ur_vacuum", box], ry.OT.sos, [1e1], [-0.05]
        )

        komo.addModeSwitch([3, 4], ry.SY.stable, ["a2_" + "ur_vacuum", box])
        komo.addObjective(
            [3, 4], ry.FS.distance, ["a2_" + "ur_vacuum", box], ry.OT.sos, [1e1], [-0.0]
        )

        komo.addObjective(
            [3,4],
            ry.FS.distance,
            ["a2_" + "ur_vacuum", box],
            ry.OT.ineq,
            [-1e0],
            [0.00],
        )
        komo.addObjective(
            [3,4],
            ry.FS.positionDiff,
            ["a2_" + "ur_vacuum", box],
            ry.OT.sos,
            [1e1, 1e1, 0],
            [0.05, -0.05, 0]
        )
        komo.addObjective(
            [3,4],
            ry.FS.scalarProductXZ,
            ["a2_" + "ur_ee_marker", "table"],
            ry.OT.sos,
            [2e1],
            [-1],
        )

        komo.addModeSwitch([4, -1], ry.SY.stable, ["table", box])
        komo.addObjective([4, -1], ry.FS.poseDiff, ["goal1", box], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[5],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=qHome,
        )

        komo.addObjective(
            times=[0, 5],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.sos,
            scale=[1e0],
            target=qHome,
        )
    else:
        komo = ry.KOMO(C, phases=4, slicesPerPhase=1, kOrder=1, enableCollisions=True)
        # komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [0])
        komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0])

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, ["a1_" + "ur_vacuum", box])
        komo.addObjective(
            [1, 2], ry.FS.distance, ["a1_" + "ur_vacuum", box], ry.OT.sos, [1e1], [0.01]
        )
        komo.addObjective(
            [1, 2],
            ry.FS.distance,
            ["a1_" + "ur_vacuum", box],
            ry.OT.ineq,
            [-1e0],
            [0.00],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            ["a1_" + "ur_vacuum", box],
            ry.OT.sos,
            [1e1, 1e1, 0],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXZ,
            ["a1_" + "ur_ee_marker", "table"],
            ry.OT.sos,
            [2e1],
            [-1],
        )

        komo.addModeSwitch([2, 3], ry.SY.stable, ["a2_" + "ur_vacuum", box])
        komo.addObjective(
            [2, 3], ry.FS.distance, ["a2_" + "ur_vacuum", box], ry.OT.sos, [1e1], [-0.0]
        )

        komo.addObjective(
            [2,3],
            ry.FS.distance,
            ["a2_" + "ur_vacuum", box],
            ry.OT.ineq,
            [-1e0],
            [0.00],
        )
        komo.addObjective(
            [2,3],
            ry.FS.positionDiff,
            ["a2_" + "ur_vacuum", box],
            ry.OT.sos,
            [1e1, 1e1, 0],
        )
        komo.addObjective(
            [2,3],
            ry.FS.scalarProductXZ,
            ["a2_" + "ur_ee_marker", "table"],
            ry.OT.sos,
            [2e1],
            [-1],
        )

        komo.addModeSwitch([3, -1], ry.SY.stable, ["table", box])
        komo.addObjective([3, -1], ry.FS.poseDiff, ["goal1", box], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[4],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=qHome,
        )

        komo.addObjective(
            times=[0, 4],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.sos,
            scale=[1e0],
            target=qHome,
        )

    keyframes = solve_komo_problem(komo, 100, C, view, 3, -1.5)

    return C, keyframes


def make_bimanual_grasping_env(obstacle, rotate=True, view: bool = False):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    # C.addFile(ry.raiPath('panda/panda.g'), namePrefix='a1_') \
    #         .setParent(C.getFrame('table')) \
    #         .setRelativePosition([-0.3, 0.5, 0]) \
    #         .setRelativeQuaternion([0.7071, 0, 0, -0.7071]) \
    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    print(robot_path)

    C.addFile(robot_path, namePrefix="a1_").setParent(table).setRelativePosition(
        [-0.75, 0, 0.0]
    ).setRelativeQuaternion([1, 0, 0, 0]).setJoint(ry.JT.rigid)

    # C.getFrame('a1_ur_coll0').setContact(-2)

    C.addFile(robot_path, namePrefix="a2_").setParent(table).setRelativePosition(
        [+0.75, 0, 0.0]
    ).setRelativeQuaternion([0, 0, 0, 1]).setJoint(ry.JT.rigid)

    C.addFrame("obj1").setParent(table).setShape(
        ry.ST.box, size=[0.2, 0.4, 0.2, 0.005]
    ).setColor([1, 0.5, 0, 1]).setContact(1).setRelativePosition(
        [0, -0.75, 0.15]
    ).setJoint(ry.JT.rigid)

    if obstacle:
        C.addFrame("obs1").setParent(table).setShape(
            ry.ST.box, size=[0.4, 0.1, 0.4, 0.005]
        ).setContact(1).setRelativePosition(
            [0, -0.4, 0.25]
        ).setJoint(ry.JT.rigid)

    if rotate:
        C.addFrame("goal1").setParent(table).setShape(
            ry.ST.box, size=[0.2, 0.4, 0.2, 0.005]
        ).setColor([1, 0.5, 0, 0.2]).setContact(0).setRelativePosition(
            [-0., 0., 0.15]
        ).setJoint(ry.JT.rigid).setRelativeQuaternion([0.7071, 0, 0, -0.7071])
    else:
        C.addFrame("goal1").setParent(table).setShape(
            ry.ST.box, size=[0.2, 0.4, 0.2, 0.005]
        ).setColor([1, 0.5, 0, 0.2]).setContact(0).setRelativePosition(
            [-0., 0., 0.15]
        ).setJoint(ry.JT.rigid)

    # # Hide markers loaded from the robot .g file
    # for r in ["a1_", "a2_"]:
    #     if C.getFrame(f"{r}ur_ee_marker"):
    #         C.getFrame(f"{r}ur_ee_marker").setShape(ry.ST.marker, [0.0])

    # C.addFrame("obj_marker").setParent(
    #     C.getFrame("obj1")
    # ).setShape(
    #     ry.ST.marker, [0.2]
    # ).setRelativePosition([0, 0, 0]).setColor(
    #     [0, 0, 0.1, 0.1]
    # ).setContact(0).setJoint(ry.JT.rigid)
    # 
    # C.addFrame("goal_marker").setParent(
    #     C.getFrame("goal1")
    # ).setShape(
    #     ry.ST.marker, [0.2]
    # ).setRelativePosition([0, 0, 0]).setColor(
    #     [0, 0, 0.1, 0.1]
    # ).setContact(0).setJoint(ry.JT.rigid)
    # 
    # C.addFrame("ee_marker").setParent(
    #     C.getFrame("a1_ur_ee_marker")
    # ).setShape(
    #     ry.ST.marker, [0.2]
    # ).setRelativePosition([0, 0, 0]).setColor(
    #     [0, 0, 0.1, 0.1]
    # ).setContact(0).setJoint(ry.JT.rigid)


    # C.addFrame("obs1").setParent(table).setRelativePosition([-0.5, 1, 0.7]).setShape(
    #     ry.ST.box, size=[1, 1, 0.1, 0.005]
    # ).setColor([0.3, 0.3, 0.3]).setContact(1)

    # C.addFrame("obs2").setParent(table).setRelativePosition([0.5, -1, 0.7]).setShape(
    #     ry.ST.box, size=[1, 1, 0.1, 0.005]
    # ).setColor([0.3, 0.3, 0.3]).setContact(1)

    robots = ["a1_", "a2_"]

    if view:
        C.view(True)

    qHome = C.getJointState()
    box = "obj1"

    komo = ry.KOMO(C, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True)
    komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0])

    komo.addControlObjective([], 0, 1e-1)
    # komo.addControlObjective([], 1, 1e-1)
    # komo.addControlObjective([], 2, 1e-1)

    komo.addModeSwitch([1, 2], ry.SY.stable, ["a1_" + "ur_vacuum", box])
    # komo.addObjective(
    #     [1, 2], ry.FS.distance, ["a1_" + "ur_vacuum", box], ry.OT.sos, [1e1], [-0.0]
    # )
    komo.addObjective(
        [1, 2],
        ry.FS.positionRel,
        ["a1_" + "ur_vacuum", box],
        ry.OT.eq,
        [1e1, 1e1, 1e1],
        [-0.1, 0, 0]
    )
    komo.addObjective(
        [1, 2],
        ry.FS.positionRel,
        ["a2_" + "ur_vacuum", box],
        ry.OT.eq,
        [1e1, 1e1, 1e1],
        [0.1, 0, 0]
    )

    # komo.addObjective(
    #     [1, 2],
    #     ry.FS.positionDiff,
    #     ["a1_" + "ur_ee_marker", box],
    #     ry.OT.sos,
    #     [1e0],
    # )
    komo.addObjective(
        [1, 2],
        ry.FS.scalarProductXX,
        ["a1_" + "ur_ee_marker", box],
        ry.OT.eq,
        [1e1],
        [1]
    )
    komo.addObjective(
        [1, 2],
        ry.FS.scalarProductZZ,
        ["a1_" + "ur_ee_marker", box],
        ry.OT.eq,
        [1e1],
        [1]
    )

    komo.addObjective(
        [1, 2],
        ry.FS.scalarProductXX,
        ["a2_" + "ur_ee_marker", box],
        ry.OT.eq,
        [1e1],
        [-1]
    )
    komo.addObjective(
        [1, 2],
        ry.FS.scalarProductZZ,
        ["a2_" + "ur_ee_marker", box],
        ry.OT.eq,
        [1e1],
        [1]
    )

    # komo.addObjective(
    #     [1, 2],
    #     ry.FS.scalarProductZZ,
    #     ["a1_" + "ur_ee_marker", box],
    #     ry.OT.sos,
    #     [1e0],
    # )

    komo.addModeSwitch([2, -1], ry.SY.stable, ["table", box])
    komo.addObjective([2, -1], ry.FS.poseDiff, ["goal1", box], ry.OT.eq, [1e1])

    komo.addObjective(
        times=[3],
        feature=ry.FS.jointState,
        frames=[],
        type=ry.OT.sos,
        scale=[1e0],
        target=qHome,
    )

    # NOTE: Adding small sum of squares constraint to lightly pull the joints towards their initial starting
    # position during grasping phase, so it naturally guides the solver into "elbows out" variant. Otherwise,
    # "half of the time" the random init will lead to "elbows inward" and this leads to collision  
    komo.addObjective([1, 2], ry.FS.jointState, [], ry.OT.sos, [1e-2], qHome)

    keyframes = solve_komo_problem(komo, 100, C, view, 3, -1.5)
    keyframes = keyframes[:-1, :]

    return C, robots, keyframes


def compute_bimanual_pre_pick_pose(
    C,
    pick_pose,
    box: str = "obj1",
    ee_a1: str = "a1_ur_ee_marker",
    ee_a2: str = "a2_ur_ee_marker",
    z_offset: float = 0.15,
    x_widen: float = 0.15,
):
    """
    Pre-grasp config: both EEs z_offset above the grasp position and x_widen further apart. 
    Added as intermediate between home_pose and the bimanual grasp pose. Without, 
    rrt_skills fails to plan from home -> pick_1. 

    # TODO debug env and find root cause
    """
    C.setJointState(pick_pose)

    komo = ry.KOMO(C, phases=1, slicesPerPhase=1, kOrder=1, enableCollisions=True)
    komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0])
    komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq, [1e1], [-0.0])
    komo.addControlObjective([], 0, 1e-1)

    komo.addObjective(
        [1], ry.FS.positionRel, [ee_a1, box],
        ry.OT.eq, [1e1, 1e1, 1e1], [-(0.1 + x_widen), 0, z_offset],
    )
    komo.addObjective(
        [1], ry.FS.positionRel, [ee_a2, box],
        ry.OT.eq, [1e1, 1e1, 1e1], [+(0.1 + x_widen), 0, z_offset],
    )
    komo.addObjective([1], ry.FS.scalarProductXX, [ee_a1, box], ry.OT.eq, [1e1], [1])
    komo.addObjective([1], ry.FS.scalarProductZZ, [ee_a1, box], ry.OT.eq, [1e1], [1])
    komo.addObjective([1], ry.FS.scalarProductXX, [ee_a2, box], ry.OT.eq, [1e1], [-1])
    komo.addObjective([1], ry.FS.scalarProductZZ, [ee_a2, box], ry.OT.eq, [1e1], [1])

    keyframes = solve_komo_problem(komo, 50, C, False, 1, 1.5)
    if keyframes is None:
        raise RuntimeError(
            "compute_bimanual_pre_pick_pose: KOMO failed "
            f"(z_offset={z_offset}, x_widen={x_widen}). "
            "Try smaller offsets."
        )
    return np.asarray(keyframes[0])


def make_panda_waypoint_env(
    num_robots: int = 3,
    num_waypoints: int = 6,
    mixed_robots: bool = True,
    view: bool = False,
):
    if num_robots > 3:
        raise NotImplementedError("More than three robot arms are not supported.")

    if num_waypoints > 6:
        raise NotImplementedError("More than six waypoints are not supported.")

    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    C.addFrame("table").setPosition([0, 0, 0.5]).setShape(
        ry.ST.box, size=[2, 2, 0.06, 0.005]
    ).setColor([0.6, 0.6, 0.6]).setContact(1)

    panda_path = ry.raiPath("panda/panda.g")
    ur10_path = os.path.join(
        os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_two_finger.g"
    )
    kuka_path = os.path.join(
        os.path.dirname(__file__), "../../assets/models/rai/kuka_drake/kuka_two_finger.g"
    )

    C.addFile(panda_path, namePrefix="a0_").setParent(
        C.getFrame("table")
    ).setRelativePosition([0.0, -0.5, 0]).setRelativeQuaternion([0.7071, 0, 0, 0.7071])

    ees = ["a0_gripper"]

    # this could likely be done nicer
    if num_robots > 1:
        path = panda_path
        ee = "a1_gripper"

        if mixed_robots:
            path = ur10_path
            ee = "a1_ur_gripper_center"
        ees.append(ee)

        C.addFile(path, namePrefix="a1_").setParent(
            C.getFrame("table")
        ).setRelativePosition([-0.4, 0.5, 0]).setRelativeQuaternion(
            [0.7071, 0, 0, -0.7071]
        )
    if num_robots > 2:
        path = panda_path
        ee = "a2_gripper"

        if mixed_robots:
            path = kuka_path
            ee = "a2_kuka_gripper_center"

        ees.append(ee)

        C.addFile(path, namePrefix="a2_").setParent(
            C.getFrame("table")
        ).setRelativePosition([+0.4, 0.5, 0]).setRelativeQuaternion(
            [0.7071, 0, 0, -0.7071]
        )

    C.addFrame("way1").setShape(ry.ST.marker, [0.1]).setPosition([0.3, 0.0, 1.0])
    C.addFrame("way2").setShape(ry.ST.marker, [0.1]).setPosition([0.3, 0.0, 1.4])
    C.addFrame("way3").setShape(ry.ST.marker, [0.1]).setPosition([-0.3, 0.0, 1.0])
    C.addFrame("way4").setShape(ry.ST.marker, [0.1]).setPosition([-0.3, 0.0, 1.4])
    C.addFrame("way5").setShape(ry.ST.marker, [0.1]).setPosition([-0.3, 0.0, 0.6])
    C.addFrame("way6").setShape(ry.ST.marker, [0.1]).setPosition([0.3, 0.0, 0.6])

    q_init = C.getJointState()
    q_init[1] -= 0.5

    if num_robots > 1 and not mixed_robots:
        q_init[8] -= 0.5
    if num_robots > 2:
        if not mixed_robots:
            q_init[15] -= 0.5

    C.setJointState(q_init)

    if view:
        C.view(True)

    qHome = C.getJointState()

    def compute_pose_for_robot(robot_ee):
        komo = ry.KOMO(
            C,
            phases=num_waypoints + 1,
            slicesPerPhase=1,
            kOrder=1,
            enableCollisions=True,
        )
        komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq, [1e1])

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        for i in range(num_waypoints):
            komo.addObjective(
                [i + 1],
                ry.FS.positionDiff,
                [robot_ee, "way" + str(i + 1)],
                ry.OT.eq,
                [1e1],
            )

        # for i in range(7):
        #     komo.addObjective([i], ry.FS.jointState, [], ry.OT.eq, [1e1], [], order=1)

        komo.addObjective(
            times=[num_waypoints + 1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=qHome,
        )

        ret = ry.NLP_Solver(komo.nlp(), verbose=0).solve()
        # print(ret)
        q = komo.getPath()
        # print(q)

        if view:
            komo.view(True, "IK solution")

        return q

    keyframes = compute_pose_for_robot("a0_gripper")

    if num_robots > 1:
        keyframes_a1 = compute_pose_for_robot(ees[1])
        keyframes = np.concatenate([keyframes, keyframes_a1])
    if num_robots > 2:
        keyframes_a2 = compute_pose_for_robot(ees[2])
        keyframes = np.concatenate([keyframes, keyframes_a2])

    return C, keyframes


def make_panda_single_joint_goal_env(
    num_robots: int = 3, num_waypoints: int = 6, view: bool = False
):
    if num_robots > 3:
        raise NotImplementedError("More than three robot arms are not supported.")

    if num_waypoints > 6:
        raise NotImplementedError("More than six waypoints are not supported.")

    C = ry.Config()
    # C.addFile(ry.raiPath('scenarios/pandaSingle.g'))

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    C.addFrame("table").setPosition([0, 0, 0.5]).setShape(
        ry.ST.box, size=[2, 2, 0.06, 0.005]
    ).setColor([0.6, 0.6, 0.6]).setContact(1)

    robot_path = ry.raiPath("panda/panda.g")
    # robot_path = "ur10/ur10_vacuum.g"

    C.addFile(robot_path, namePrefix="a0_").setParent(
        C.getFrame("table")
    ).setRelativePosition([0.0, -0.5, 0]).setRelativeQuaternion([0.7071, 0, 0, 0.7071])

    # this could likely be done nicer
    if num_robots > 1:
        C.addFile(robot_path, namePrefix="a1_").setParent(
            C.getFrame("table")
        ).setRelativePosition([-0.3, 0.5, 0]).setRelativeQuaternion(
            [0.7071, 0, 0, -0.7071]
        )
    if num_robots > 2:
        C.addFile(robot_path, namePrefix="a2_").setParent(
            C.getFrame("table")
        ).setRelativePosition([+0.3, 0.5, 0]).setRelativeQuaternion(
            [0.7071, 0, 0, -0.7071]
        )

    C.addFrame("way1").setShape(ry.ST.marker, [0.1]).setPosition([0.3, 0.0, 1.0])
    C.addFrame("way2").setShape(ry.ST.marker, [0.1]).setPosition([0.3, 0.0, 1.4])
    C.addFrame("way3").setShape(ry.ST.marker, [0.1]).setPosition([-0.3, 0.0, 1.0])
    C.addFrame("way4").setShape(ry.ST.marker, [0.1]).setPosition([-0.3, 0.0, 1.4])
    C.addFrame("way5").setShape(ry.ST.marker, [0.1]).setPosition([-0.3, 0.0, 0.6])
    C.addFrame("way6").setShape(ry.ST.marker, [0.1]).setPosition([0.3, 0.0, 0.6])

    waypoints = [f"way{i}" for i in range(1, 7)]

    q_init = C.getJointState()
    q_init[1] -= 0.5

    if num_robots > 1:
        q_init[8] -= 0.5
    if num_robots > 2:
        q_init[15] -= 0.5

    C.setJointState(q_init)

    if view:
        C.view(True)

    qHome = C.getJointState()

    def compute_pose_for_robot(ees, goals):
        komo = ry.KOMO(
            C,
            phases=num_waypoints + 1,
            slicesPerPhase=1,
            kOrder=1,
            enableCollisions=True,
        )
        komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq, [1e1])

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        for robot_ee, goal in zip(ees, goals):
            komo.addObjective(
                [1],
                ry.FS.positionDiff,
                [robot_ee, goal],
                ry.OT.eq,
                [1e1],
            )

        ret = ry.NLP_Solver(komo.nlp(), verbose=0).solve()
        print(ret)
        q = komo.getPath()
        # print(q)

        if view:
            komo.view(True, "IK solution")

        return q

    ees = ["a0_gripper"]

    if num_robots > 1:
        ees.append("a1_gripper")
    if num_robots > 2:
        ees.append("a2_gripper")

    goals = ["way3", "way1", "way5"]
    goals = goals[: len(ees)]

    print(goals)

    keyframes = compute_pose_for_robot(ees, goals)

    return C, keyframes


def quaternion_from_z_rotation(angle):
    half_angle = angle / 2
    w = np.cos(half_angle)
    x = 0
    y = 0
    z = np.sin(half_angle)
    return np.array([w, x, y, z])


def make_welding_env(num_robots=4, num_pts=4, view: bool = False):
    assert num_robots <= 4, "Number of robots should be less than or equal to 4"

    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur_welding.g")

    C.addFrame("table").setPosition([0, 0, 0.5]).setShape(
        ry.ST.box, size=[2, 2, 0.06, 0.005]
    ).setColor([0.6, 0.6, 0.6]).setContact(1)

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0.7, 0.7, 0]).setJoint(ry.JT.rigid).setRelativeQuaternion(
        quaternion_from_z_rotation(-45 / 180 * np.pi)
    )
    if num_robots > 1:
        C.addFile(robot_path, namePrefix="a2_").setParent(
            C.getFrame("table")
        ).setRelativePosition([+0.7, 0.7, 0]).setJoint(
            ry.JT.rigid
        ).setRelativeQuaternion(quaternion_from_z_rotation(225 / 180 * np.pi))

    if num_robots > 2:
        C.addFile(robot_path, namePrefix="a3_").setParent(
            C.getFrame("table")
        ).setRelativePosition([-0.7, -0.7, 0]).setJoint(
            ry.JT.rigid
        ).setRelativeQuaternion(quaternion_from_z_rotation(45 / 180 * np.pi))

    if num_robots > 3:
        C.addFile(robot_path, namePrefix="a4_").setParent(
            C.getFrame("table")
        ).setRelativePosition([+0.7, -0.7, 0]).setJoint(
            ry.JT.rigid
        ).setRelativeQuaternion(quaternion_from_z_rotation(135 / 180 * np.pi))

    C.addFrame("obs1").setParent(C.getFrame("table")).setRelativePosition(
        [-0.2, -0.2, 0.3]
    ).setShape(ry.ST.box, size=[0.1, 0.1, 0.3, 0.005]).setColor(
        [0.3, 0.3, 0.3]
    ).setContact(1)

    C.addFrame("obs2").setParent(C.getFrame("table")).setRelativePosition(
        [-0.2, 0.2, 0.3]
    ).setShape(ry.ST.box, size=[0.1, 0.1, 0.3, 0.005]).setColor(
        [0.3, 0.3, 0.3]
    ).setContact(1)

    C.addFrame("obs3").setParent(C.getFrame("table")).setRelativePosition(
        [0.2, 0.2, 0.3]
    ).setShape(ry.ST.box, size=[0.1, 0.1, 0.3, 0.005]).setColor(
        [0.3, 0.3, 0.3]
    ).setContact(1)

    C.addFrame("obs4").setParent(C.getFrame("table")).setRelativePosition(
        [0.2, -0.2, 0.3]
    ).setShape(ry.ST.box, size=[0.1, 0.1, 0.3, 0.005]).setColor(
        [0.3, 0.3, 0.3]
    ).setContact(1)

    C.addFrame("obs5").setParent(C.getFrame("table")).setRelativePosition(
        [0.0, -0.2, 0.4]
    ).setShape(ry.ST.box, size=[0.3, 0.1, 0.1, 0.005]).setColor(
        [0.3, 0.3, 0.3]
    ).setContact(1)

    C.addFrame("obs6").setParent(C.getFrame("table")).setRelativePosition(
        [0.0, 0.2, 0.4]
    ).setShape(ry.ST.box, size=[0.3, 0.1, 0.1, 0.005]).setColor(
        [0.3, 0.3, 0.3]
    ).setContact(1)

    C.addFrame("obs7").setParent(C.getFrame("table")).setRelativePosition(
        [-0.2, 0, 0.4]
    ).setShape(ry.ST.box, size=[0.1, 0.3, 0.1, 0.005]).setColor(
        [0.3, 0.3, 0.3]
    ).setContact(1)

    C.addFrame("obs8").setParent(C.getFrame("table")).setRelativePosition(
        [0.2, 0, 0.4]
    ).setShape(ry.ST.box, size=[0.1, 0.3, 0.1, 0.005]).setColor(
        [0.3, 0.3, 0.3]
    ).setContact(1)

    if view:
        C.view(True)

    qHome = C.getJointState()

    def compute_pose_for_robot(robot_ee):
        komo = ry.KOMO(
            C,
            phases=num_pts + 1,
            slicesPerPhase=1,
            kOrder=1,
            enableCollisions=True,
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [5e1], [0.01]
        )

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        for i in range(num_pts):
            komo.addObjective(
                [i + 1],
                ry.FS.distance,
                [robot_ee, "obs" + str(i + 1)],
                ry.OT.sos,
                [1e1],
                [-0.05],
            )

            komo.addObjective(
                [i + 1],
                ry.FS.positionDiff,
                [robot_ee, "obs" + str(i + 1)],
                ry.OT.sos,
                [1e-1],
            )

            komo.addObjective(
                [i + 1],
                ry.FS.scalarProductYZ,
                [robot_ee, "obs" + str(i + 1)],
                ry.OT.sos,
                [1e-1],
            )

        # for i in range(7):
        #     komo.addObjective([i], ry.FS.jointState, [], ry.OT.eq, [1e1], [], order=1)

        komo.addObjective(
            times=[],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.sos,
            scale=[1e-1],
            target=qHome,
        )

        komo.addObjective(
            times=[num_pts + 1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=qHome,
        )

        keyframes = solve_komo_problem(komo, 100, C, view, 3, -1.5)
        return keyframes

    robots = ["a1", "a2", "a3", "a4"]

    keyframes = np.zeros((0, len(C.getJointState())))
    for r in robots[:num_robots]:
        k = compute_pose_for_robot(r + "_ur_vacuum")
        keyframes = np.concatenate([keyframes, k])

    return C, keyframes

def make_flex_assembly(floating_ee = False, bottom_cubes = False, placement_offset = 0.0, view=False):
    # When `placement_offset` is nonzero, each weld marker gets a child
    # "pre-placement" marker offset by `placement_offset` along the marker's
    # local z-axis. The planner then optimizes the welded object onto the
    # pre-placement pose instead of the final weld pose, leaving the final
    # seating to a downstream skill.
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    if floating_ee:
        robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum_floating.g")
    else:
        robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        table
    ).setRelativePosition([-0.5, 0.5, 0.05]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    # C.getFrame('a1_ur_coll0').setContact(-5)

    C.addFile(robot_path, namePrefix="a2_").setParent(
        table
    ).setRelativePosition([+0.5, 0.5, 0.05]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    C.addFile(robot_path, namePrefix="a3_").setParent(
        table
    ).setRelativePosition([+0.0, -0.6, 0.05]).setRelativeQuaternion(
        [0.7071, 0, 0, 0.7071]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obj_1").setParent(table).setShape(
        ry.ST.box, [0.6, 0.1, 0.1]
    ).setPosition([0.0, 0, 0.3]).setQuaternion([1, 0, 0, 1]).setMass(0.1).setColor((1, 0.1, 0.2, 1)).setContact(
        1
    ).setJoint(ry.JT.rigid)

    C.addFrame("obj_2").setParent(table).setShape(
        ry.ST.box, [0.1, 0.1, 0.1]
    ).setPosition([0.2, 0.3, 0.3]).setQuaternion([1, 0, 0, 1]).setMass(0.1).setColor((1, 0.1, 0.2, 1)).setContact(
        1
    ).setJoint(ry.JT.rigid)

    C.addFrame("obj_3").setParent(table).setShape(
        ry.ST.box, [0.1, 0.1, 0.1]
    ).setPosition([0.2, -0.2, 0.3]).setQuaternion([1, 0, 0, 1]).setMass(0.1).setColor((1, 0.1, 0.2, 1)).setContact(
        1
    ).setJoint(ry.JT.rigid)

    C.addFrame("obj_4").setParent(table).setShape(
        ry.ST.box, [0.1, 0.1, 0.1]
    ).setPosition([-0.4, 0.2, 0.3]).setQuaternion([1, 0, 0, 1]).setMass(0.1).setColor((1, 0.1, 0.2, 1)).setContact(
        1
    ).setJoint(ry.JT.rigid)

    C.addFrame("obj_5").setParent(table).setShape(
        ry.ST.box, [0.1, 0.1, 0.1]
    ).setPosition([-0.6, -0.2, 0.3]).setQuaternion([1, 0, 0, 1]).setMass(0.1).setColor((1, 0.1, 0.2, 1)).setContact(
        1
    ).setJoint(ry.JT.rigid)

    C.addFrame("weld_pose_1").setParent(C.getFrame("obj_1")).setShape(
        ry.ST.marker, [0.1]
    ).setRelativePosition([0.2, -0.1, 0.0]).setQuaternion([1, 0, 0, 0])

    C.addFrame("weld_pose_2").setParent(C.getFrame("obj_1")).setShape(
        ry.ST.marker, [0.1]
    ).setRelativePosition([0.2, 0.1, 0.0]).setQuaternion([0, 0, 0, 1])

    C.addFrame("weld_pose_3").setParent(C.getFrame("obj_1")).setShape(
        ry.ST.marker, [0.1]
    ).setRelativePosition([-0.2, -0.1, 0.0]).setQuaternion([1, 0, 0, 0])

    C.addFrame("weld_pose_4").setParent(C.getFrame("obj_1")).setShape(
        ry.ST.marker, [0.1]
    ).setRelativePosition([-0.2, 0.1, 0.0]).setQuaternion([0, 0, 0, 1])

    if bottom_cubes:
        C.addFrame("obj_6").setParent(table).setShape(
            ry.ST.box, [0.1, 0.1, 0.1]
        ).setPosition([-0.7, 0, 0.3]).setQuaternion([1, 0, 0, 1]).setMass(0.1).setColor((1, 0.1, 0.2, 1)).setContact(
            1
        ).setJoint(ry.JT.rigid)

        C.addFrame("obj_7").setParent(table).setShape(
            ry.ST.box, [0.1, 0.1, 0.1]
        ).setPosition([0.7, 0., 0.3]).setQuaternion([1, 0, 0, 1]).setMass(0.1).setColor((1, 0.1, 0.2, 1)).setContact(
            1
        ).setJoint(ry.JT.rigid)

        # Bottom welds: markers face downward (180° flip about obj_1's local x → z-axis points world -z),
        # so the cubes attach under the bar and rest on the table once obj_1 is placed at the goal.
        C.addFrame("weld_pose_5").setParent(C.getFrame("obj_1")).setShape(
            ry.ST.marker, [0.1]
        ).setRelativePosition([0.2, 0.0, -0.1]).setQuaternion([0, 1, 0, 0])

        C.addFrame("weld_pose_6").setParent(C.getFrame("obj_1")).setShape(
            ry.ST.marker, [0.1]
        ).setRelativePosition([-0.2, 0.0, -0.1]).setQuaternion([0, 1, 0, 0])

    weld_marker_names = ["weld_pose_1", "weld_pose_2", "weld_pose_3", "weld_pose_4"]
    if bottom_cubes:
        weld_marker_names += ["weld_pose_5", "weld_pose_6"]

    # Pre-placement markers: same pose as the weld marker but shifted along the
    # marker's local z-axis, so optimizing to them leaves a standoff gap.
    if placement_offset != 0.0:
        for name in weld_marker_names:
            C.addFrame(name + "_pre").setParent(C.getFrame(name)).setShape(
                ry.ST.marker, [0.1]
            ).setRelativePosition([0.0, 0.0, placement_offset]).setQuaternion([1, 0, 0, 0])

    # Raise the goal so the under-bar cubes (height 0.1) rest on the table top (z = 0.23).
    goal_z = 0.38 if bottom_cubes else 0.3

    C.addFrame("goal").setParent(table).setShape(
        ry.ST.box, [0.6, 0.1, 0.1]
    ).setPosition([0.0, 0, goal_z]).setQuaternion([1, 0, 0, 1]).setMass(0.1).setColor((1, 0.1, 0.2, 0.1)).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C_org = ry.Config()
    C_org.addConfigurationCopy(C)

    def compute_grasp_and_place(robot_prefix="a3_"):
        goal = "goal"
        obj = "obj_1"
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "ur_base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e0)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "ur_vacuum", obj])
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.distance,
        #     [robot_prefix + "ur_vacuum", obj],
        #     ry.OT.ineq,
        #     [-1e0],
        #     [0.02],
        # )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + "ur_vacuum", obj],
            ry.OT.eq,
            [1e1, 1e1, 1e1],
            [0, 0, 0.05]
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductYZ,
            [robot_prefix + "ur_ee_marker", obj],
            ry.OT.sos,
            [1e1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXZ,
            [robot_prefix + "ur_ee_marker", obj],
            ry.OT.eq,
            [1e1],
            [-1]
        )

        # for pick and place directly
        komo.addModeSwitch([2, -1], ry.SY.stable, ["table", obj])
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, obj], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 50, c_tmp, False, 3, -1.5)
        return keyframes

    def compute_pick_and_place(r, obj, marker):
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        c_tmp.selectJoints(robot_joint_names[r] + robot_joint_names["a3_"])

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp,
            phases=2,
            slicesPerPhase=1,
            kOrder=1,
            enableCollisions=True,
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [5e1], [0.01]
        )

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        robot_ee = r + "ur_vacuum"

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_ee, obj])

        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [r + "ur_vacuum", obj],
            ry.OT.eq,
            [1e1, 1e1, 1e1],
            [0, 0, 0.05]
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductYZ,
            [r + "ur_ee_marker", obj],
            ry.OT.sos,
            [1e1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXZ,
            [r + "ur_ee_marker", obj],
            ry.OT.eq,
            [1e1],
            [-1]
        )

        komo.addObjective(
            [2],
            ry.FS.poseDiff,
            [obj, marker],
            ry.OT.eq,
            [1e1],
        )

        komo.addObjective(
            times=[],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.sos,
            scale=[1e-1],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 100, c_tmp, False, 3, -1.5)
        return keyframes

    keyframes = []

    grasp_and_place = compute_grasp_and_place()
    keyframes.append(("pick", "obj_1", ["a3"], grasp_and_place[0]))

    # set C to obj being grasped
    C.selectJointsBySubtree(C.getFrame("a3_ur_base"))
    C.setJointState(grasp_and_place[0])
    C.attach("a3_ur_vacuum", "obj_1")

    C.selectJointsBySubtree(C.getFrame("table"))

    joint_names = C.getJointNames()

    robot_joint_names = {}
    for r in ["a1_", "a2_", "a3_"]:
        robot_joint_names[r] = []
        for name in joint_names:
            if r in name:
                robot_joint_names[r].append(name)

    weld_assignments = [("a1_", "obj_2"), ("a2_", "obj_3"), ("a2_", "obj_4"), ("a1_", "obj_5")]
    if bottom_cubes:
        weld_assignments += [("a1_", "obj_6"), ("a2_", "obj_7")]

    cnt = 0
    for r, obj in weld_assignments:
        marker_name = f"weld_pose_{cnt+1}"
        target_marker = marker_name + "_pre" if placement_offset != 0.0 else marker_name
        pose = compute_pick_and_place(r, obj, target_marker)
        keyframes.append(("pick", obj, [r[:2], "a3"], pose[0]))
        keyframes.append(("place", obj, [r[:2], "a3"], pose[1]))

        cnt += 1

    keyframes.append(("place", "obj_1", ["a3"], grasp_and_place[1]))

    return C_org, keyframes

def make_multi_welding_env(view=False, num_pts_per_robot=4):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        table
    ).setRelativePosition([-0.5, 0.5, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    # C.getFrame('a1_ur_coll0').setContact(-5)

    C.addFile(robot_path, namePrefix="a2_").setParent(
        table
    ).setRelativePosition([+0.5, 0.5, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    C.addFile(robot_path, namePrefix="a3_").setParent(
        table
    ).setRelativePosition([+0.0, -0.6, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, 0.7071]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obj").setParent(table).setShape(
        ry.ST.box, [0.6, 0.1, 0.1]
    ).setPosition([0.0, 0, 0.3]).setQuaternion([1, 0, 0, 1]).setMass(0.1).setColor((1, 0.1, 0.2, 1)).setContact(
        1
    ).setJoint(ry.JT.rigid)

    C.addFrame("weld_pose_1").setParent(C.getFrame("obj")).setShape(
        ry.ST.marker, [0.1]
    ).setRelativePosition([0.2, -0.1, 0.0]).setQuaternion([1, 0, 0, 0])

    C.addFrame("weld_pose_2").setParent(C.getFrame("obj")).setShape(
        ry.ST.marker, [0.1]
    ).setRelativePosition([0.2, 0.1, 0.0]).setQuaternion([0, 0, 0, 1])

    C.addFrame("weld_pose_3").setParent(C.getFrame("obj")).setShape(
        ry.ST.marker, [0.1]
    ).setRelativePosition([-0.2, -0.1, 0.0]).setQuaternion([1, 0, 0, 0])

    C.addFrame("weld_pose_4").setParent(C.getFrame("obj")).setShape(
        ry.ST.marker, [0.1]
    ).setRelativePosition([-0.2, 0.1, 0.0]).setQuaternion([0, 0, 0, 1])

    C.addFrame("goal").setParent(table).setShape(
        ry.ST.box, [0.6, 0.1, 0.1]
    ).setPosition([0.0, 0, 0.3]).setQuaternion([1, 0, 0, 1]).setMass(0.1).setColor((1, 0.1, 0.2, 0.1)).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C_org = ry.Config()
    C_org.addConfigurationCopy(C)

    def compute_grasp_and_place(robot_prefix="a3_"):
        goal = "goal"
        obj = "obj"
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "ur_base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e0)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "ur_vacuum", obj])
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.distance,
        #     [robot_prefix + "ur_vacuum", obj],
        #     ry.OT.ineq,
        #     [-1e0],
        #     [0.02],
        # )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + "ur_vacuum", obj],
            ry.OT.eq,
            [1e1, 1e1, 1e1],
            [0, 0, 0.05]
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductYZ,
            [robot_prefix + "ur_ee_marker", obj],
            ry.OT.sos,
            [1e1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXZ,
            [robot_prefix + "ur_ee_marker", obj],
            ry.OT.eq,
            [1e1],
            [-1]
        )

        # for pick and place directly
        komo.addModeSwitch([2, -1], ry.SY.stable, ["table", obj])
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, obj], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 50, c_tmp, False, 3, -1.5)
        return keyframes

    def compute_welding_pose_for_robot(robot_prefix, marker_name):
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        c_tmp.selectJoints(robot_joint_names[robot_prefix] + robot_joint_names["a3_"])

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp,
            phases=1,
            slicesPerPhase=1,
            kOrder=1,
            enableCollisions=True,
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [5e1], [0.01]
        )

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        robot_ee = robot_prefix + "ur_vacuum"

        komo.addObjective(
            [1],
            ry.FS.positionDiff,
            [robot_ee, marker_name],
            ry.OT.eq,
            [1e1],
        )

        komo.addObjective(
            [1],
            ry.FS.scalarProductXX,
            [robot_prefix + "ur_ee_marker", marker_name],
            ry.OT.sos,
            [1e1],
            [-1]
        )

        komo.addObjective(
            times=[],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.sos,
            scale=[1e-1],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 100, c_tmp, False, 3, -1.5)
        return keyframes

    keyframes = []

    grasp_and_place = compute_grasp_and_place()
    keyframes.append((["a3"], grasp_and_place[0]))

    # set C to obj being grasped
    C.selectJointsBySubtree(C.getFrame("a3_ur_base"))
    C.setJointState(grasp_and_place[0])
    C.attach("a3_ur_vacuum", "obj")

    C.selectJointsBySubtree(C.getFrame("table"))

    joint_names = C.getJointNames()

    robot_joint_names = {}
    for r in ["a1_", "a2_", "a3_"]:
        robot_joint_names[r] = []
        for name in joint_names:
            if r in name:
                robot_joint_names[r].append(name)

    cnt = 0
    for r in ["a1_", "a2_"]:
        for _ in range(2):
            marker_name = f"weld_pose_{cnt+1}"
            pose = compute_welding_pose_for_robot(r, marker_name)
            keyframes.append(([r[:2], "a3"], pose[0]))

            cnt += 1


    keyframes.append((["a3"], grasp_and_place[1]))

    return C_org, keyframes


def make_shelf_env(view: bool = False):
    pass


def make_bottle_insertion(remove_non_moved_bottles: bool = False, view: bool = False):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/bottle.g")
    C.addFile(path).setPosition([1, 0, 0.2])

    if remove_non_moved_bottles:
        moved_bottle_indices = [1, 12, 3, 5]
        for i in range(1, 15):
            if i not in moved_bottle_indices:
                print(f"removing bottle {i}")
                C.delFrame("bottle_" + str(i) + "_goal")

    if view:
        C.view(True)

    qHome = C.getJointState()

    def compute_insertion_poses(ee, bottle):
        komo = ry.KOMO(C, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True)
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [0.00]
        )
        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e0)
        # komo.addControlObjective([], 2, 1e0)

        komo.addModeSwitch([1, 2], ry.SY.stable, [ee, bottle])
        komo.addObjective(
            [1, 2], ry.FS.distance, [ee, bottle], ry.OT.eq, [1e1], [-0.01]
        )

        komo.addObjective([1, 2], ry.FS.vectorYDiff, [ee, bottle], ry.OT.sos, [1e2])

        komo.addObjective(
            [2, -1], ry.FS.poseDiff, [bottle, bottle + "_goal"], ry.OT.eq, [1e1]
        )

        # komo.addModeSwitch([1, 2], ry.SY.stable, ["a2", "obj2"])
        # komo.addObjective([1, 2], ry.FS.distance, ["a2", "obj2"], ry.OT.eq, [1e1])
        # komo.addModeSwitch([2, -1], ry.SY.stable, ["table", "obj2"])
        komo.addModeSwitch([2, -1], ry.SY.stable, ["table", bottle])

        # komo.addObjective([2, -1], ry.FS.poseDiff, ["obj2", "goal2"], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.sos,
            scale=[1e-1],
            target=qHome,
        )

        komo.addObjective(
            times=[3],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=qHome,
        )

        # komo.addObjective([2], ry.FS.poseDiff, ["a2", "goal2"], ry.OT.eq, [1e1])

        # komo.addObjective([3, -1], ry.FS.poseDiff, ['a1', 'goal2'], ry.OT.eq, [1e1])
        # komo.addObjective(
        #     [3, -1], ry.FS.poseDiff, ["a2", "pre_agent_2_frame"], ry.OT.eq, [1e1]
        # )

        keyframes = solve_komo_problem(komo, 50, C, view, 3, -1.5)
        return keyframes

    a0_b1_keyframes = compute_insertion_poses("a0_ur_vacuum", "bottle_1")
    a0_b2_keyframes = compute_insertion_poses("a0_ur_vacuum", "bottle_12")

    a1_b3_keyframes = compute_insertion_poses("a1_ur_vacuum", "bottle_3")
    a1_b5_keyframes = compute_insertion_poses("a1_ur_vacuum", "bottle_5")

    return C, np.concatenate(
        [a0_b1_keyframes, a0_b2_keyframes, a1_b3_keyframes, a1_b5_keyframes]
    )


def generate_rnd_axis_quaternion(dont_rotate_z=False):
    def align_x_with_target(target_vector):
        # Default vector to align from (1, 0, 0)
        source_vector = np.array([0.0, 0.0, 1.0])

        # Compute the cross product and dot product
        v = np.cross(source_vector, target_vector)
        c = np.dot(source_vector, target_vector)

        # Handle the edge case where the vectors are opposite
        if np.isclose(c, -1.0, atol=1e-6):
            # Rotate 180 degrees around any perpendicular axis (e.g., Y-axis)
            return (0.0, 0.0, 1.0, 0.0)  # 180° rotation about Y-axis

        # Compute the quaternion
        s = np.sqrt((1 + c) * 2)
        q = (s * 0.5, v[0] / s, v[1] / s, v[2] / s)

        return q

    def quaternion_multiply(q1, q2):
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2

        w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

        return np.array([w, x, y, z])

    def axis_to_quaternion(axis, angle):
        axis = np.array(axis, dtype=float)
        norm = np.linalg.norm(axis)
        if norm == 0:
            raise ValueError("Axis vector must not be zero.")

        axis = axis / norm  # Normalize the axis
        half_angle = angle / 2
        w = np.cos(half_angle)
        x, y, z = axis * np.sin(half_angle)

        return np.array([w, x, y, z])

    # Randomly select one of the major axes (±X, ±Y, ±Z)
    axes = [
        (1, 0, 0),  # +X
        (-1, 0, 0),  # -X
        (0, 1, 0),  # +Y
        (0, -1, 0),  # -Y
        (0, 0, 1),  # +Z
        (0, 0, -1),  # -Z
    ]

    # Choose one axis randomly
    if not dont_rotate_z:
        chosen_axis = random.choice(axes)
    else:
        chosen_axis = axes[np.random.randint(4, 5)]

    # Compute the quaternion to align the X-axis with the selected axis
    quat = align_x_with_target(chosen_axis)

    angle = np.random.random() * np.pi * 2 - np.pi
    rotate_around_axis_quat = axis_to_quaternion(chosen_axis, angle)

    result = quaternion_multiply(quat, rotate_around_axis_quat)

    return result


def is_z_axis_up(quaternion):
    w, x, y, z = quaternion

    # Rotation matrix from quaternion
    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x**2 + y**2)

    # The Z-axis vector in the rotated frame
    z_axis = np.array([r20, r21, r22])

    # Check if Z-axis points up (dot product with (0, 0, 1) is close to 1)
    return np.isclose(np.dot(z_axis, np.array([0, 0, 1])), 1.0, atol=1e-6)


def make_two_arms_on_a_gantry():
    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum_upside_down.g")

    C = ry.Config()

    floor = C.addFrame("table").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(1)

    pre_agent_1_frame = (
        C.addFrame("pre_agent_1_frame")
        .setParent(floor)
        # .setPosition(table.getPosition() + [0.0, -0.5, 0.07])
        .setPosition(floor.getPosition() + [0.0, 0.0, 2])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    a1_x = C.addFrame("a1_x").setParent(pre_agent_1_frame).setJoint(
        ry.JT.transX, limits=np.array([-1, 1])
    ).setJointState([0])

    C.addFrame("linkage").setParent(a1_x).setShape(
        ry.ST.box,
        size=[0.2, 2, 0.2, 0.005],
        # ry.ST.cylinder, size=[4, 0.1, 0.06, 0.075]
    ).setColor([0.1, 0.1, 0.1, 0.1]).setRelativePosition([0, 0, 0.15]).setContact(0)

    a1_y = C.addFrame("a1_y").setParent(a1_x).setJoint(
        ry.JT.transY, limits=np.array([-1, 1])
    ).setJointState([-0.5])

    a1_z = C.addFrame("a1_z").setParent(a1_y).setJoint(
        ry.JT.transZ, limits=np.array([-0.5, 0])
    ).setJointState([0])

    C.addFrame("z_a1_linkage").setParent(a1_z).setShape(
        ry.ST.cylinder, size=[0.9, 0.075]
    ).setColor([0.1, 0.1, 0.1]).setRelativePosition([0, 0, 0.5]).setContact(-1)

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("a1_z")
    ).setRelativePosition([-0, 0., 0.]).setRelativeQuaternion(
        [0., 0, 1, 0]
    ).setJoint(ry.JT.rigid)

    pre_agent_1_frame = (
        C.addFrame("pre_agent_2_frame")
        .setParent(floor)
        # .setPosition(table.getPosition() + [0.0, -0.5, 0.07])
        .setPosition(floor.getPosition() + [0.0, 0.0, 2])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    a2_x = C.addFrame("a2_x").setParent(pre_agent_1_frame).setJoint(
        ry.JT.transX, limits=np.array([-1, 1])
    ).setJointState([0])

    a2_y = C.addFrame("a2_y").setParent(a2_x).setJoint(
        ry.JT.transY, limits=np.array([-1, 1])
    ).setJointState([0.5])

    a2_z = C.addFrame("a2_z").setParent(a2_y).setJoint(
        ry.JT.transZ, limits=np.array([-0.5, 0])
    ).setJointState([0])

    C.addFrame("z_a2_coll").setParent(a2_z).setShape(
        ry.ST.cylinder, size=[0.1, 0.075]
    ).setColor([1, 0.1, 0.1, 0.3]).setRelativePosition([0, 0, 0.9]).setContact(1)

    C.addFrame("z_a2_linkage").setParent(a2_z).setShape(
        ry.ST.cylinder, size=[0.9, 0.075]
    ).setColor([0.1, 0.1, 0.1, 1]).setRelativePosition([0, 0, 0.5]).setContact(1)

    C.addFile(robot_path, namePrefix="a2_").setParent(
        C.getFrame("a2_z")
    ).setRelativePosition([-0, 0., 0.]).setRelativeQuaternion(
        [0., 0, 1, 0]
    ).setJoint(ry.JT.rigid)

    # C.view(True)

    # add a bunch of boxes
    w = 2
    d = 3
    size = np.array([0.2, 0.2, 0.2])

    boxes = []
    goals = []

    height = 0.12

    def get_pos(j, k):
        pos = np.array(
            [
                j * size[0] * 3 - w / 2 * size[0] + size[0] / 2,
                (k - 1) * size[1] * 3,
                height,
            ]
        )
        return pos

    num_boxes = 4
    cnt = 0
    for k in range(d):
        for j in range(w):
            if k == 1 and j == 1:
                continue

            axis = np.random.randn(3)
            axis /= np.linalg.norm(axis)

            pos = get_pos(j, k)

            C.addFrame("obj" + str(cnt)).setParent(floor).setShape(
                ry.ST.ssBox, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition([pos[0], pos[1], pos[2]]).setMass(0.1).setColor(
                np.random.rand(3)
            ).setContact(1).setJoint(ry.JT.rigid)

            C.addFrame("goal" + str(cnt)).setParent(floor).setShape(
                ry.ST.box, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition(
                [get_pos(1, 1)[0], get_pos(1, 1)[1], cnt * size[2] * 1.1 + height]
            ).setColor([0, 0, 0.1, 0.5]).setContact(0).setJoint(ry.JT.rigid)

            boxes.append("obj" + str(cnt))
            goals.append("goal" + str(cnt))

            cnt += 1

            if cnt == num_boxes:
                break

        if cnt == num_boxes:
            break

    # C.view(True)

    def compute_rearrangment(
        robot_prefix, box, goal
    ):
        # set everything but the crrent box to non-contact
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "x"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        for frame_name in boxes:
            if frame_name != box:
                c_tmp.getFrame(frame_name).setContact(0)

        komo = ry.KOMO(
            c_tmp, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e0)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "ur_vacuum", box])
        komo.addObjective(
            [1, 2],
            ry.FS.distance,
            [robot_prefix + "ur_vacuum", box],
            ry.OT.ineq,
            [-1e0],
            [0.02],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + "ur_vacuum", box],
            ry.OT.sos,
            [1e1, 1e1, 0],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductYZ,
            [robot_prefix + "ur_ee_marker", box],
            ry.OT.sos,
            [1e1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXZ,
            [robot_prefix + "ur_ee_marker", box],
            ry.OT.eq,
            [1e1],
            [-1]
        )

        # for pick and place directly
        komo.addModeSwitch([2, -1], ry.SY.stable, ["table", box])
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 50, c_tmp, False, 3, -1.5)
        return keyframes

    k1 = compute_rearrangment("a1_", "obj0", "goal0")
    k2 = compute_rearrangment("a1_", "obj1", "goal1")
    k3 = compute_rearrangment("a2_", "obj2", "goal2")
    k4 = compute_rearrangment("a2_", "obj3", "goal3")

    return C, [k1, k2, k3, k4]


def make_four_arms_on_a_gantry():
    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum_upside_down.g")

    C = ry.Config()

    floor = C.addFrame("table").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(1)

    def add_agent(prefix, add_linkage=False, start_pose = [0.0, 0.0, 2], start_y_config=-0.5):
        pre_agent_frame = (
            C.addFrame(f"{prefix}pre_agent_frame")
            .setParent(floor)
            # .setPosition(table.getPosition() + [0.0, -0.5, 0.07])
            .setPosition(floor.getPosition() + start_pose)
            .setShape(ry.ST.marker, size=[0.05])
            .setColor([1, 0.5, 0])
            .setContact(0)
            .setJoint(ry.JT.rigid)
        )

        a_x = C.addFrame(f"{prefix}x").setParent(pre_agent_frame).setJoint(
            ry.JT.transX, limits=np.array([-1, 1])
        ).setJointState([0])

        if add_linkage:
            C.addFrame(f"{prefix[1:]}linkage").setParent(a_x).setShape(
                ry.ST.box,
                size=[0.2, 2, 0.2, 0.005],
                # ry.ST.cylinder, size=[4, 0.1, 0.06, 0.075]
            ).setColor([0.1, 0.1, 0.1]).setRelativePosition([0, 0, 0.15]).setContact(0)

            C.addFrame(f"{prefix[1:]}linkage_coll").setParent(a_x).setShape(
                ry.ST.box,
                size=[0.2, 0.2, 0.2, 0.005],
                # ry.ST.cylinder, size=[4, 0.1, 0.06, 0.075]
            ).setColor([0.1, 0.1, 0.1]).setRelativePosition([0, 1.5, 0.15]).setContact(1)

        a_y = C.addFrame(f"{prefix}y").setParent(a_x).setJoint(
            ry.JT.transY, limits=np.array([-1, 1])
        ).setJointState([start_y_config])

        a_z = C.addFrame(f"{prefix}z").setParent(a_y).setJoint(
            ry.JT.transZ, limits=np.array([-0.5, 0])
        ).setJointState([0])

        C.addFrame(f"z_{prefix}_linkage").setParent(a_z).setShape(
            ry.ST.cylinder, size=[0.9, 0.075]
        ).setColor([0.1, 0.1, 0.1]).setRelativePosition([0, 0, 0.5]).setContact(-1)

        C.addFile(robot_path, namePrefix=prefix).setParent(a_z).setRelativePosition([-0, 0., 0.]).setRelativeQuaternion(
            [0., 0, 1, 0]
        ).setJoint(ry.JT.rigid)

    add_agent("a1_", True, [-1, 0., 2], -0.5)
    add_agent("a2_", False, [-1, 0., 2], 0.5)

    add_agent("a3_", True, [1., 0., 2], -0.5)
    add_agent("a4_", False, [1., 0., 2], 0.5)

    # C.view(True)

    # add a bunch of boxes
    w = 2
    d = 3
    size = np.array([0.2, 0.2, 0.2])

    boxes = []
    goals = []

    height = 0.12

    def get_pos(j, k):
        pos = np.array(
            [
                j * size[0] * 3 - w / 2 * size[0] + size[0] / 2,
                (k - 1) * size[1] * 3,
                height,
            ]
        )
        return pos

    num_boxes = 4
    cnt = 0
    for k in range(d):
        for j in range(w):
            if k == 1 and j == 1:
                continue

            axis = np.random.randn(3)
            axis /= np.linalg.norm(axis)

            pos = get_pos(j, k)

            C.addFrame("obj" + str(cnt)).setParent(floor).setShape(
                ry.ST.ssBox, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition([pos[0], pos[1], pos[2]]).setMass(0.1).setColor(
                np.random.rand(3)
            ).setContact(1).setJoint(ry.JT.rigid)

            C.addFrame("goal" + str(cnt)).setParent(floor).setShape(
                ry.ST.box, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition(
                [get_pos(1, 1)[0], get_pos(1, 1)[1], cnt * size[2] * 1.1 + height]
            ).setColor([0, 0, 0.1, 0.5]).setContact(0).setJoint(ry.JT.rigid)

            boxes.append("obj" + str(cnt))
            goals.append("goal" + str(cnt))

            cnt += 1

            if cnt == num_boxes:
                break

        if cnt == num_boxes:
            break

    # C.view(True)

    def compute_rearrangment(
        robot_prefix, box, goal
    ):
        # set everything but the crrent box to non-contact
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "x"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        for frame_name in boxes:
            if frame_name != box:
                c_tmp.getFrame(frame_name).setContact(0)

        komo = ry.KOMO(
            c_tmp, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e0)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "ur_vacuum", box])
        komo.addObjective(
            [1, 2],
            ry.FS.distance,
            [robot_prefix + "ur_vacuum", box],
            ry.OT.ineq,
            [-1e0],
            [0.02],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + "ur_vacuum", box],
            ry.OT.sos,
            [1e1, 1e1, 0],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductYZ,
            [robot_prefix + "ur_ee_marker", box],
            ry.OT.sos,
            [1e1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXZ,
            [robot_prefix + "ur_ee_marker", box],
            ry.OT.eq,
            [1e1],
            [-1]
        )

        # for pick and place directly
        komo.addModeSwitch([2, -1], ry.SY.stable, ["table", box])
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 50, c_tmp, False, 3, -1.5)
        return keyframes

    k1 = compute_rearrangment("a1_", "obj0", "goal0")
    k2 = compute_rearrangment("a2_", "obj1", "goal1")
    k3 = compute_rearrangment("a3_", "obj2", "goal2")
    k4 = compute_rearrangment("a4_", "obj3", "goal3")

    return C, [k1, k2, k3, k4]


def make_husky_base_config():
    C = ry.Config()

    table = C.addFrame("table").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(1)

    husky_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/husky/husky.g")

    pre_husky_frame = (
        C.addFrame("pre_husky_frame")
        .setParent(table)
        # .setPosition(table.getPosition() + [0.0, -0.5, 0.07])
        .setPosition(table.getPosition() + [0.0, 0.0, 0.0])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a1_base_joint").setParent(pre_husky_frame).setJoint(
        ry.JT.transXYPhi, limits=np.array([-3, 3, -3, 3, -3.14, 3.14])
    ).setJointState([0., 0, 0])

    C.addFile(husky_path, namePrefix="husky_coll_").setParent(
        C.getFrame("a1_base_joint")
    ).setRelativePosition([0, 0.0, 0.16])

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    relative_pos = C.getFrame("husky_coll_right_arm_bulkhead_joint").getPosition()
    relative_quat = C.getFrame("husky_coll_right_arm_bulkhead_joint").getQuaternion()

    # relative_pos[2] -= 0.16

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("a1_base_joint")
    ).setRelativePosition(relative_pos).setRelativeQuaternion(
        relative_quat
    )

    pre_husky_frame = (
        C.addFrame("pre_husky_frame_2")
        .setParent(table)
        # .setPosition(table.getPosition() + [0.0, -0.5, 0.07])
        .setPosition(table.getPosition() + [0.0, 0.0, 0.0])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a2_base_joint").setParent(pre_husky_frame).setJoint(
        ry.JT.transXYPhi, limits=np.array([-3, 3, -3, 3, -3.14, 3.14])
    ).setJointState([0., 0, 0])

    relative_pos = C.getFrame("husky_coll_left_arm_bulkhead_joint").getPosition()
    relative_quat = C.getFrame("husky_coll_left_arm_bulkhead_joint").getQuaternion()

    # relative_pos[2] -= 0.16
    C.addFile(robot_path, namePrefix="a2_").setParent(
        C.getFrame("a2_base_joint")
    ).setRelativePosition(relative_pos).setRelativeQuaternion(
        relative_quat
    )

    C.getFrame("a1_ur_coll0").setContact(0)
    C.getFrame("a2_ur_coll0").setContact(0)

    return C


def make_static_fr3_duo_config():
    C = ry.Config()

    table = C.addFrame("table").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(1)

    fr3_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/fr3/static_mobile_fr3_base.g")
    
    fr3_left_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/fr3/left_fr3.g")
    fr3_right_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/fr3/right_fr3.g")

    C.addFile(fr3_path, namePrefix="fr3_")

    right = C.addFile(fr3_right_path, namePrefix="a1_").setParent(C.getFrame("fr3_right_base_joint_origin"))
    left = C.addFile(fr3_left_path, namePrefix="a2_").setParent(C.getFrame("fr3_left_base_joint_origin"))

    right_ee = (
        C.addFrame("right_ee")
        .setParent(C.getFrame("a1_right_fr3v2_link8"))
        .setShape(ry.ST.marker, size=[0.5])
        .setColor([1, 0.5, 0])
        .setContact(0)
    )
    
    right_ee = (
        C.addFrame("left_ee")
        .setParent(C.getFrame("a2_left_fr3v2_link8"))
        .setShape(ry.ST.marker, size=[0.5])
        .setColor([1, 0.5, 0])
        .setContact(0)
    )
    
    height = 0.5

    C.addFrame("obj1").setParent(table).setShape(
        ry.ST.box, [0.05, 0.05, 0.05]
    ).setRelativePosition([0.9, -0.3, height]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.sphere, [0.1, 0.005]
    ).setRelativePosition([0.9, 0.2, height]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("obj2").setParent(table).setShape(
        ry.ST.box, [0.05, 0.05, 0.05]
    ).setRelativePosition([0.9, 0.3, height]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("goal2").setParent(table).setShape(
        ry.ST.sphere, [0.1, 0.005]
    ).setRelativePosition([0.9, -0.2, height]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    # C.view(True)

    def compute_poses(C, robot_prefix, box, goal):
        # set everything but the current box to non-contact
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "_base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=2, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )
        komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq, [1e1], [-0.0])

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        pre_grasp_offset = 0.2

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "_fr3v2_link8", box])
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + "_fr3v2_link8", box],
            ry.OT.sos,
            [1e1, 1e1, 1e1],
            target=[0, 0, pre_grasp_offset]
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductZZ,
            [robot_prefix + "_fr3v2_link8", box],
            ry.OT.sos,
            [5e1],
            [-1],
        )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.scalarProductXX,
        #     [robot_prefix + "_fr3v2_link8", box],
        #     ry.OT.sos,
        #     [1e1],
        #     [1],
        # )

        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

        # komo.addObjective(
        #     times=[0, -1],
        #     feature=ry.FS.jointState,
        #     frames=[],
        #     type=ry.OT.sos,
        #     scale=[5e-1],
        #     target=q_home,
        # )

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 10, c_tmp, False, 2, 1.5)
        return keyframes
    
    pre_pick_pose_a1, pre_place_pose_a1 = compute_poses(C, "a1_right", "obj1", "goal1")
    pre_pick_pose_a2, pre_place_pose_a2 = compute_poses(C, "a2_left", "obj2", "goal2")

    return C, [pre_pick_pose_a1, pre_place_pose_a1], [pre_pick_pose_a2, pre_place_pose_a2]


def make_four_arm_stacking():
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        table
    ).setRelativePosition([-0.5, 0.5, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    # C.getFrame('a1_ur_coll0').setContact(-5)

    C.addFile(robot_path, namePrefix="a2_").setParent(
        table
    ).setRelativePosition([+0.5, 0.5, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    C.addFile(robot_path, namePrefix="a3_").setParent(
        table
    ).setRelativePosition([+0.5, -0.6, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, 0.7071]
    ).setJoint(ry.JT.rigid)

    C.addFile(robot_path, namePrefix="a4_").setParent(
        table
    ).setRelativePosition([-0.5, -0.6, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, 0.7071]
    ).setJoint(ry.JT.rigid)


    C.addFrame("obj_1").setParent(table).setShape(
        ry.ST.box, [0.1, 0.1, 0.1]
    ).setPosition([0.1, -0.3, 0.3]).setMass(0.1).setColor((1, 0.1, 0.2, 1)).setContact(
        1
    ).setJoint(ry.JT.rigid)

    C.addFrame("obj_2").setParent(table).setShape(
        ry.ST.box, [0.1, 0.1, 0.1]
    ).setPosition([-0.1, 0.2, 0.3]).setMass(0.1).setColor((1, 0.1, 0.2, 1)).setContact(
        1
    ).setJoint(ry.JT.rigid)

    C.addFrame("obj_3").setParent(table).setShape(
        ry.ST.box, [0.6, 0.1, 0.1]
    ).setPosition([0.8, 0, 0.3]).setQuaternion([1, 0, 0, 1]).setMass(0.1).setColor((1, 0.1, 0.2, 1)).setContact(
        1
    ).setJoint(ry.JT.rigid)


    C.addFrame("obj_4").setParent(table).setShape(
        ry.ST.box, [0.1, 0.1, 0.1]
    ).setPosition([0.4, -0.2, 0.3]).setMass(0.1).setColor((1, 0.1, 0.2, 1)).setContact(
        1
    ).setJoint(ry.JT.rigid)

    C.addFrame("obj_5").setParent(table).setShape(
        ry.ST.box, [0.1, 0.1, 0.1]
    ).setPosition([-0.4, 0.2, 0.3]).setMass(0.1).setColor((1, 0.1, 0.2, 1)).setContact(
        1
    ).setJoint(ry.JT.rigid)

    C.addFrame("obj_6").setParent(table).setShape(
        ry.ST.box, [0.4, 0.1, 0.1]
    ).setPosition([-0.6, 0, 0.3]).setQuaternion([1, 0, 0, 1]).setMass(0.1).setColor((1, 0.1, 0.2, 1)).setContact(
        1
    ).setJoint(ry.JT.rigid)


    C.addFrame("obj_7").setParent(table).setShape(
        ry.ST.box, [0.1, 0.1, 0.1]
    ).setPosition([0.0, 0.4, 0.3]).setMass(0.1).setColor((1, 0.1, 0.2, 1)).setContact(
        1
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal_obj_1").setParent(table).setShape(
        ry.ST.box, [0.1, 0.1, 0.1]
    ).setPosition([0.3, 0, 0.3]).setMass(0.1).setColor((1, 0.1, 0.2, 0.1)).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal_obj_2").setParent(table).setShape(
        ry.ST.box, [0.1, 0.1, 0.1]
    ).setPosition([-0.3, 0, 0.3]).setMass(0.1).setColor((1, 0.1, 0.2, 0.1)).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal_obj_3").setParent(table).setShape(
        ry.ST.box, [0.6, 0.1, 0.1]
    ).setPosition([0, 0, 0.41]).setMass(0.1).setColor((1, 0.1, 0.2, 0.1)).setContact(
        0
    ).setJoint(ry.JT.rigid)


    C.addFrame("goal_obj_4").setParent(table).setShape(
        ry.ST.box, [0.1, 0.1, 0.1]
    ).setPosition([0.2, 0, 0.52]).setMass(0.1).setColor((1, 0.1, 0.2, 0.1)).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal_obj_5").setParent(table).setShape(
        ry.ST.box, [0.1, 0.1, 0.1]
    ).setPosition([-0.2, 0, 0.52]).setMass(0.1).setColor((1, 0.1, 0.2, 0.1)).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal_obj_6").setParent(table).setShape(
        ry.ST.box, [0.4, 0.1, 0.1]
    ).setPosition([0, 0, 0.63]).setMass(0.1).setColor((1, 0.1, 0.2, 0.1)).setContact(
        0
    ).setJoint(ry.JT.rigid)


    C.addFrame("goal_obj_7").setParent(table).setShape(
        ry.ST.box, [0.1, 0.1, 0.1]
    ).setPosition([-0.0, 0, 0.74]).setMass(0.1).setColor((1, 0.1, 0.2, 0.1)).setContact(
        0
    ).setJoint(ry.JT.rigid)

    # C.view(True)

    robots = ["a1_", "a2_", "a3_", "a4_"]

    single_arm_objects = ["obj_1", "obj_2", "obj_4", "obj_5", "obj_7"]
    dual_arm_objects = ["obj_3", "obj_6"]

    def compute_robot_single_grasping(robot_prefix, obj):
        goal = "goal_" + obj
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "ur_base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e0)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "ur_vacuum", obj])
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.distance,
        #     [robot_prefix + "ur_vacuum", obj],
        #     ry.OT.ineq,
        #     [-1e0],
        #     [0.02],
        # )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + "ur_vacuum", obj],
            ry.OT.eq,
            [1e1, 1e1, 1e1],
            [0, 0, 0.05]
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductYZ,
            [robot_prefix + "ur_ee_marker", obj],
            ry.OT.sos,
            [1e1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXZ,
            [robot_prefix + "ur_ee_marker", obj],
            ry.OT.eq,
            [1e1],
            [-1]
        )

        # for pick and place directly
        komo.addModeSwitch([2, -1], ry.SY.stable, ["table", obj])
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, obj], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 50, c_tmp, False, 3, -1.5)
        return keyframes
    
    def compute_robot_joint_grasping(robots, obj):
        goal = "goal_" + obj
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        r1_prefix = robots[0]
        r2_prefix = robots[1]

        joints = get_robot_joints(c_tmp, r1_prefix)
        joints.extend(get_robot_joints(c_tmp, r2_prefix))

        c_tmp.selectJoints(joints)

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e0)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [r1_prefix + "ur_vacuum", obj])
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.distance,
        #     [r1_prefix + "ur_vacuum", obj],
        #     ry.OT.ineq,
        #     [-1e0],
        #     [0.02],
        # )
        komo.addObjective(
            [1, 2],
            ry.FS.positionRel,
            [r1_prefix + "ur_vacuum", obj],
            ry.OT.eq,
            [1e1, 1e1, 1e1],
            [0.15, 0, 0.05],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductYZ,
            [r1_prefix + "ur_ee_marker", obj],
            ry.OT.sos,
            [1e1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXZ,
            [r1_prefix + "ur_ee_marker", obj],
            ry.OT.eq,
            [1e1],
            [-1]
        )

        # r2 stuff
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.distance,
        #     [r2_prefix + "ur_vacuum", obj],
        #     ry.OT.ineq,
        #     [-1e0],
        #     [0.02],
        # )

        komo.addObjective(
            [1, 2],
            ry.FS.positionRel,
            [r2_prefix + "ur_vacuum", obj],
            ry.OT.eq,
            [1e1, 1e1, 1e1],
            [-0.15, 0.0, 0.05]
        )

        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductYZ,
            [r2_prefix + "ur_ee_marker", obj],
            ry.OT.sos,
            [1e1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXZ,
            [r2_prefix + "ur_ee_marker", obj],
            ry.OT.eq,
            [1e1],
            [-1]
        )

        # for pick and place directly
        komo.addModeSwitch([2, -1], ry.SY.stable, ["table", obj])
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, obj], ry.OT.eq, [1e1])
        
        komo.addObjective([2], ry.FS.poseRel, [r2_prefix + "ur_ee_marker", obj], ry.OT.eq, [1e1], target=0, order=1)

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 50, c_tmp, False, 3, -1.5)
        return keyframes

    keyframes = {}

    r_idx = 0 
    for obj in single_arm_objects:
        while True:
            robot = robots[r_idx % len(robots)]
            poses = compute_robot_single_grasping(robot, obj)

            r_idx += 1

            if poses is not None:
                keyframes[obj] = (
                    ([robot], poses)
                )
                break

    robot_assignments = {
        "obj_3": ["a2_", "a3_"],
        "obj_6": ["a1_", "a4_"],
    }
    for obj in dual_arm_objects:
        while True:
            chosen_robots = robot_assignments[obj]
            poses = compute_robot_joint_grasping(chosen_robots, obj)

            if poses is not None:
                keyframes[obj] = (
                    (chosen_robots, poses)
                )
                break

    sequence = [f"obj_{i+1}" for i in range(7)]

    return C, robots, sequence, keyframes


def make_goto_husky_env():
    C = make_husky_base_config()
    table = C.getFrame("table")

    g1 = (
        C.addFrame("goal_1")
        .setParent(table)
        .setPosition(table.getPosition() + [1, 0.1, 1])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
    )

    g1 = (
        C.addFrame("goal_2")
        .setParent(table)
        .setPosition(table.getPosition() + [-1, 0.1, 1])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
    )

    def compute_reach_poses(prefix, goal):
        komo = ry.KOMO(
            C,
            phases=1,
            slicesPerPhase=1,
            kOrder=1,
            enableCollisions=True,
        )
        komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq, [1e1])

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)
        
        x_constraint = np.zeros((1, 18))
        x_constraint[0, 0] = 1e1
        x_constraint[0, 9] = -1e1

        komo.addObjective(
            [1],
            ry.FS.qItself,
            [],
            ry.OT.eq,
            x_constraint,
        )

        y_constraint = np.zeros((1, 18))
        y_constraint[0, 1] = 1e1
        y_constraint[0, 10] = -1e1

        komo.addObjective(
            [1],
            ry.FS.qItself,
            [],
            ry.OT.eq,
            y_constraint,
        )

        phi_constraint = np.zeros((1, 18))
        phi_constraint[0, 2] = 1e1
        phi_constraint[0, 11] = -1e1

        komo.addObjective(
            [1],
            ry.FS.qItself,
            [],
            ry.OT.eq,
            phi_constraint,
        )

        komo.addObjective(
            [1],
            ry.FS.positionDiff,
            [prefix + "ur_vacuum", goal],
            ry.OT.eq,
            [1e1],
        )

        all_keyframes = []
        max_attempts = 20
        for i in range(max_attempts):
            keyframes = solve_komo_problem(komo, 50, C, False, 8, -4)
            if keyframes is not None:
                if prefix == "a1_":
                    all_keyframes.append(keyframes[0, :9])
                else:
                    all_keyframes.append(keyframes[0, 9:])

        return all_keyframes

    set_of_keyframes_left = compute_reach_poses("a1_", "goal_1")
    set_of_keyframes_right = compute_reach_poses("a2_", "goal_2")

    return C, set_of_keyframes_left, set_of_keyframes_right


def make_husky_single_arm_box_stacking_env():
    C = make_husky_base_config()
    floor = C.getFrame("table")

     # add a bunch of boxes
    w = 2
    d = 3
    size = np.array([0.2, 0.2, 0.2])

    boxes = []
    goals = []

    height = 0.12

    def get_pos(j, k):
        pos = np.array(
            [
                1 + j * size[0] * 3 - w / 2 * size[0] + size[0] / 2,
                (k - 1) * size[1] * 3,
                height,
            ]
        )
        return pos

    num_boxes = 4
    cnt = 0
    for k in range(d):
        for j in range(w):
            if k == 1 and j == 1:
                continue

            axis = np.random.randn(3)
            axis /= np.linalg.norm(axis)

            pos = get_pos(j, k)

            C.addFrame("obj" + str(cnt)).setParent(floor).setShape(
                ry.ST.ssBox, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition([pos[0], pos[1], pos[2]]).setMass(0.1).setColor(
                np.random.rand(3)
            ).setContact(1).setJoint(ry.JT.rigid)

            C.addFrame("goal" + str(cnt)).setParent(floor).setShape(
                ry.ST.box, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition(
                [get_pos(1, 1)[0], get_pos(1, 1)[1], cnt * size[2] * 1.1 + height]
            ).setColor([0, 0, 0.1, 0.5]).setContact(0).setJoint(ry.JT.rigid)

            boxes.append("obj" + str(cnt))
            goals.append("goal" + str(cnt))

            cnt += 1

            if cnt == num_boxes:
                break

        if cnt == num_boxes:
            break

    # C.view(True)

    def compute_rearrangment(
        robot_prefix, box, goal
    ):
        c_org = ry.Config()
        c_org.addConfigurationCopy(C)

        while True:
            # set everything but the crrent box to non-contact
            c_tmp = ry.Config()
            c_tmp.addConfigurationCopy(C)

            robot_base = robot_prefix + "base_joint"
            c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

            q_home = c_tmp.getJointState()

            for frame_name in boxes:
                if frame_name == box:
                    break

                pos = c_tmp.getFrame("goal" + frame_name[3:]).getPosition()
                c_tmp.getFrame(frame_name).setPosition(pos)

            komo = ry.KOMO(
                c_tmp, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True
            )
            komo.addObjective(
                [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
            )

            komo.addControlObjective([], 0, 1e-1)
            komo.addControlObjective([], 1, 1e0)
            # komo.addControlObjective([], 2, 1e-1)

            komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "ur_vacuum", box])
            # komo.addObjective(
            #     [1, 2],
            #     ry.FS.distance,
            #     [robot_prefix + "ur_vacuum", box],
            #     ry.OT.ineq,
            #     [-1e0],
            #     [0.02],
            # )
            komo.addObjective(
                [1, 2],
                ry.FS.positionDiff,
                [robot_prefix + "ur_vacuum", box],
                ry.OT.eq,
                [1e1, 1e1, 1e1],
                [0., 0, 0.1]
            )
            komo.addObjective(
                [1, 2],
                ry.FS.scalarProductYZ,
                [robot_prefix + "ur_ee_marker", box],
                ry.OT.sos,
                [1e1],
            )
            komo.addObjective(
                [1, 2],
                ry.FS.scalarProductXZ,
                [robot_prefix + "ur_ee_marker", box],
                ry.OT.eq,
                [1e1],
                [-1]
            )

            # for pick and place directly
            komo.addModeSwitch([2, -1], ry.SY.stable, ["table", box])
            komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

            komo.addObjective(
                times=[3, -1],
                feature=ry.FS.jointState,
                frames=[],
                type=ry.OT.eq,
                scale=[1e0],
                target=q_home,
            )

            keyframes = solve_komo_problem(komo, 50, c_tmp, False, 3, -1.5)
            
            def check_coll(phase):
                q = c_org.getJointState()
                if robot_prefix == "a1_":
                    q[0:9] = keyframes[phase]
                    q[9:12] = keyframes[phase][0:3]
                else:
                    q[9:] = keyframes[phase]
                    q[0:3] = keyframes[phase][0:3]

                c_org.setJointState(q)
                pen = c_org.getCollisionsTotalPenetration()

                # c_org.view(True)
                return pen

            pen_0 = check_coll(0)
            pen_1 = check_coll(1)

            # print(pen_0, pen_1)
            
            if pen_0 > -0.001 and pen_1 > -0.001:
                return keyframes

    k1 = compute_rearrangment("a1_", "obj0", "goal0")
    k2 = compute_rearrangment("a2_", "obj1", "goal1")
    k3 = compute_rearrangment("a1_", "obj2", "goal2")
    k4 = compute_rearrangment("a2_", "obj3", "goal3")

    return C, [k1, k2, k3, k4]


def make_husky_bimanual_box_stacking_env():
    C = make_husky_base_config()
    floor = C.getFrame("table")

     # add a bunch of boxes
    w = 2
    d = 2
    size = np.array([0.2, 0.2, 0.2])

    boxes = []
    goals = []

    height = 0.12

    def get_pos(j, k):
        pos = np.array(
            [
                1 + j * size[0] * 3 - w / 2 * size[0] + size[0] / 2,
                (k - 1) * size[1] * 3,
                height,
            ]
        )
        return pos

    goal_pos = np.array([1, 1, 0])

    num_boxes = 4
    cnt = 0
    for k in range(d):
        for j in range(w):
            # if k == 1 and j == 1:
            #     continue

            axis = np.random.randn(3)
            axis /= np.linalg.norm(axis)

            pos = get_pos(j, k)

            C.addFrame("obj" + str(cnt)).setParent(floor).setShape(
                ry.ST.ssBox, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition([pos[0], pos[1], pos[2]]).setMass(0.1).setColor(
                np.random.rand(3)
            ).setContact(1).setJoint(ry.JT.rigid)

            C.addFrame("goal" + str(cnt)).setParent(floor).setShape(
                ry.ST.box, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition(
                [goal_pos[0], goal_pos[1], cnt * size[2] * 1.1 + height]
            ).setColor([0, 0, 0.1, 0.5]).setContact(0).setJoint(ry.JT.rigid)

            boxes.append("obj" + str(cnt))
            goals.append("goal" + str(cnt))

            cnt += 1

            if cnt == num_boxes:
                break

        if cnt == num_boxes:
            break

    # C.view(True)

    def compute_rearrangment(
        box, goal
    ):
        r1 = "a1_"
        r0 = "a2_"

        # set everything but the crrent box to non-contact
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        q_home = c_tmp.getJointState()

        for frame_name in boxes:
            if frame_name == box:
                break

            pos = c_tmp.getFrame("goal" + frame_name[3:]).getPosition()
            c_tmp.getFrame(frame_name).setPosition(pos)

        komo = ry.KOMO(
            c_tmp, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [r0 + "ur_vacuum", box])
        mat = np.zeros((3, 2*9), dtype=int)
        w = 10
        mat[0, [0, 9]] = [w, -w]
        mat[1, [1, 10]] = [w, -w]
        mat[2, [2, 11]] = [w, -w]
        komo.addObjective(
            [1],
            ry.FS.qItself,
            [],
            ry.OT.eq,
            mat,
        )
        komo.addObjective(
            [2],
            ry.FS.qItself,
            [],
            ry.OT.eq,
            mat,
        )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.distance,
        #     [r0 + "ur_vacuum", box],
        #     ry.OT.ineq,
        #     [-1e0],
        #     [0.02],
        # )
        komo.addObjective(
            [1, 2],
            ry.FS.positionRel,
            [r0 + "ur_vacuum", box],
            ry.OT.sos,
            [1e1, 1e1, 1e1],
            [0, 0.1, 0]
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXY,
            [r0 + "ur_ee_marker", box],
            ry.OT.eq,
            [1e1],
            [-1]
        )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.scalarProductXY,
        #     [r0 + "ur_ee_marker", box],
        #     ry.OT.eq,
        #     [1e1],
        #     [-1]
        # )

        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.distance,
        #     [r1 + "ur_vacuum", box],
        #     ry.OT.ineq,
        #     [-1e0],
        #     [0.02],
        # )
        komo.addObjective(
            [1, 2],
            ry.FS.positionRel,
            [r1 + "ur_vacuum", box],
            ry.OT.eq,
            [1e1, 1e1, 1e1],
            [0, -0.1, 0.]
        )

        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXY,
            [r1 + "ur_ee_marker", box],
            ry.OT.eq,
            [1e1],
            [1]
        )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.scalarProductXY,
        #     [r1 + "ur_ee_marker", box],
        #     ry.OT.eq,
        #     [1e1],
        #     [1]
        # )

        # for pick and place directly
        komo.addModeSwitch([2, -1], ry.SY.stable, ["table", box])
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])
        # komo.addObjective([2, -1], ry.FS.positionDiff, [goal, box], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.sos,
            scale=[1e-1],
            target=q_home,
        )

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )


        keyframes = solve_komo_problem(komo, 100, c_tmp, False, 3, -1.5)
        print(box)

        return keyframes

    k1 = compute_rearrangment("obj0", "goal0")
    k2 = compute_rearrangment("obj1", "goal1")
    k3 = compute_rearrangment("obj2", "goal2")
    k4 = compute_rearrangment("obj3", "goal3")

    return C, [k1, k2, k3, k4]


def make_box_pile_env(
    num_boxes=6,
    compute_multiple_keyframes: bool = False,
    random_orientation: bool = True,
    compute_all_keyframes = False,
    view: bool = False,
):
    assert num_boxes <= 9

    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0.5, 0.5, 0.0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    # C.getFrame('a1_ur_coll0').setContact(-2)

    C.addFile(robot_path, namePrefix="a2_").setParent(
        C.getFrame("table")
    ).setRelativePosition([+0.5, 0.5, 0.0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    C.addFrame("tray").setParent(C.getFrame("table")).setShape(
        ry.ST.box, [0.5, 0.5, 0.025, 0.005]
    ).setPosition([0, 0, 0.25]).setMass(0.1).setColor((1, 0.1, 0.2, 1)).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("back_wall").setParent(C.getFrame("table")).setShape(
        ry.ST.box, [2, 0.1, 1, 0.005]
    ).setPosition([0, 1.5, 0.8]).setMass(0.1).setColor((0, 0, 0, 0.01)).setContact(
        1
    ).setJoint(ry.JT.rigid)

    C.addFrame("side_wall_r").setParent(C.getFrame("table")).setShape(
        ry.ST.box, [0.1, 2.8, 1, 0.005]
    ).setPosition([-1, 0, 0.8]).setMass(0.1).setColor((0, 0, 0, 0.01)).setContact(
        1
    ).setJoint(ry.JT.rigid)

    C.addFrame("side_wall_l").setParent(C.getFrame("table")).setShape(
        ry.ST.box, [0.1, 2.8, 1, 0.005]
    ).setPosition([1, 0, 0.8]).setMass(0.1).setColor((0, 0, 0, 0.01)).setContact(
        1
    ).setJoint(ry.JT.rigid)

    size = np.array([0.1, 0.1, 0.1])

    added_boxes = 0
    while added_boxes < num_boxes:
        c_coll_tmp = ry.Config()
        c_coll_tmp.addConfigurationCopy(C)

        pos = np.array(
            [
                (random.random() - 0.5) * 1.2,
                (random.random() - 0.7) * 0.6,
                0.285,
            ]
        )

        # goal position
        if pos[0] > -0.3 and pos[0] < 0.3 and pos[1] < 0.3 and pos[1] > -0.3:
            continue

        if random_orientation:
            keep_z_aligned = np.random.rand() > 0.8
        else:
            keep_z_aligned = True
            
        quat = generate_rnd_axis_quaternion(keep_z_aligned)

        color = np.random.rand(3)

        box = (
            c_coll_tmp.addFrame("obj" + str(added_boxes))
            .setParent(c_coll_tmp.getFrame("table"))
            .setShape(ry.ST.ssBox, [size[0], size[1], size[2], 0.005])
            .setPosition([pos[0], pos[1], pos[2]])
            .setMass(0.1)
            .setColor(color)
            .setContact(1)
            .setQuaternion(quat)
            .setJoint(ry.JT.rigid)
        )

        c_coll_tmp.addFrame("marker_obj" + str(added_boxes)).setParent(box).setShape(
            ry.ST.marker, [0.1]
        ).setContact(0).setJoint(ry.JT.rigid)

        binary_collision_free = c_coll_tmp.getCollisionFree()
        if binary_collision_free:
            added_boxes += 1

            C.clear()
            C.addConfigurationCopy(c_coll_tmp)

    # with open("box_poses.json", "w") as f:
    #     box_data = []
    #     for frame in C.getFrames():
    #         if "box" == frame.name[:3]:
    #             rel_pos = frame.getRelativePosition()
    #             rel_quat = frame.getRelativeQuaternion()
    #             box_data.append({"position": rel_pos.tolist(), "quaternion": rel_quat.tolist(), "name": frame.name})
    #     # write all data as a single JSON array
    #     json.dump(box_data, f)

    # C.view(True)

    # add goal positions
    for i in range(num_boxes):
        x_ind = i % 3
        y_ind = int(i / 3)
        pos = np.array(
            [
                x_ind * 0.15 - 0.15,
                y_ind * 0.15 - 0.15,
                0.07,
            ]
        )

        box = (
            C.addFrame("goal" + str(i))
            .setParent(c_coll_tmp.getFrame("tray"))
            .setShape(ry.ST.box, [size[0] * 0.9, size[1] * 0.9, size[2] * 0.9, 0.005])
            .setRelativePosition([pos[0], pos[1], pos[2]])
            .setMass(0.1)
            .setColor((0.1, 0.1, 0.1, 0.3))
            .setContact(0)
            .setJoint(ry.JT.rigid)
        )

    if view:
        C.view(True)

    keyframes = []

    def handover(
        r1, r2, box_num, num_keyframes=1, relative_pose_at_handover=None, ref_pose=None
    ):
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        box = "obj" + str(box_num)
        goal = "goal" + str(box_num)

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=4, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [r1 + "ur_vacuum", box])
        komo.addObjective(
            [1, 2],
            ry.FS.distance,
            [r1 + "ur_vacuum", box],
            ry.OT.ineq,
            [-1e0],
            [0.00],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [r1 + "ur_vacuum", box],
            ry.OT.sos,
            [1e1, 1e1, 0],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXZ,
            [r1 + "ur_ee_marker", "table"],
            ry.OT.sos,
            [2e1],
            [-1],
        )

        komo.addModeSwitch([2, 3], ry.SY.stable, [r2 + "ur_vacuum", box])
        komo.addObjective(
            [2, 3],
            ry.FS.distance,
            [r2 + "ur_vacuum", box],
            ry.OT.eq,
            [-1e0],
            [0.00],
        )
        komo.addObjective(
            [2, 3],
            ry.FS.positionDiff,
            [r2 + "ur_vacuum", box],
            ry.OT.sos,
            [1e1, 1e1, 0],
        )
        komo.addObjective(
            [2, 3],
            ry.FS.scalarProductXZ,
            [r2 + "ur_ee_marker", box],
            ry.OT.sos,
            [2e1],
            [-1],
        )

        if relative_pose_at_handover is not None:
            assert ref_pose is not None
            komo.addObjective([1, 1], ry.FS.qItself, [], ry.OT.eq, [1e1], ref_pose[0])
            komo.addObjective(
                [2, 2],
                ry.FS.poseDiff,
                [r2 + "ur_ee_marker", r1 + "ur_ee_marker"],
                ry.OT.eq,
                [1e1],
                relative_pose_at_handover,
            )

        komo.addModeSwitch([3, -1], ry.SY.stable, ["table", box])
        komo.addObjective([3, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[4, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        all_keyframes = []
        for _ in range(num_keyframes):
            max_attempts = 20
            for i in range(max_attempts):
                if i > 0 or relative_pose_at_handover is not None:
                    # komo.initRandom()
                    dim = len(C.getJointState())
                    x_init = np.random.rand(dim) * 4 - 2
                    komo.initWithConstant(x_init)
                    
                    # komo.initWithConstant(np.random.rand(len(q_home)) * 4)
                    # x_init = q_home + np.random.randn(len(q_home)) * 0.1
                    # komo.initWithConstant(x_init)

                if relative_pose_at_handover is not None:
                    p = komo.getPath()
                    p += np.random.randn(p.shape[0], p.shape[1]) * 0.1
                    komo.initWithPath(p)

                solver = ry.NLP_Solver(komo.nlp(), verbose=4)
                # options.nonStrictSteps = 50;

                # solver.setOptions(damping=0.01, wolfe=0.001)
                # solver.setOptions(damping=0.001)
                retval = solver.solve()
                retval = retval.dict()

                print(retval)

                if view:
                    komo.view(True, "IK solution")
                # komo.view(True, "IK solution")

                keyframes = komo.getPath()

                # print(retval)

                if retval["ineq"] < 1 and retval["eq"] < 1 and retval["feasible"]:
                    # komo.view(True, "IK solution")

                    all_keyframes.append(keyframes[:-1, :])
                    break
                    # return keyframes[:-1, :]

        return all_keyframes

    def pick_and_place(robot_prefix, box_num):
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        box = "obj" + str(box_num)
        goal = "goal" + str(box_num)

        robot_base = robot_prefix + "ur_base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "ur_vacuum", box])
        komo.addObjective(
            [1, 2],
            ry.FS.distance,
            [robot_prefix + "ur_vacuum", box],
            ry.OT.eq,
            [-1e0],
            [0.00],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + "ur_vacuum", box],
            ry.OT.sos,
            [1e1, 1e1, 0],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXZ,
            [robot_prefix + "ur_ee_marker", box],
            ry.OT.sos,
            [2e1],
            [-1],
        )

        # for pick and place directly
        komo.addModeSwitch([2, -1], ry.SY.stable, ["table", box])
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        solver = ry.NLP_Solver(komo.nlp(), verbose=10)
        solver.setOptions(damping=0.1, wolfe=0.001)
        retval = solver.solve()

        print(retval.dict())

        if view:
            komo.view(True, "IK solution")

        sol = komo.getPath()[:-1, :]

        return sol

    selected_robots = set()
    for i in range(num_boxes):
        # check how the object is oriented, and if we can grasp and place it directly
        quat = C.getFrame("obj" + str(i)).getQuaternion()
        z_up = is_z_axis_up(quat)
        robots = ["a1_", "a2_"]
        if i == num_boxes - 1 and len(selected_robots) != len(robots):
            if "a2_" not in selected_robots:
                robots = ["a2_", "a1_"]
        else:
            random.shuffle(robots)

        if z_up:
            for r in robots:
                selected_robots.add(r)
                keyframe = pick_and_place(r, i)
                print(keyframe)
                if keyframe is None:
                    continue
                keyframes.append(("pick", [r], i, [keyframe]))

                if not compute_all_keyframes:
                    break
        else:
            # otherwise a handover/regrasp is required
            found_sol = False
            for r1 in robots:
                for r2 in robots:
                    if r1 == r2:
                        continue

                    poses = handover(r1, r2, i)

                    if len(poses) == 0:
                        continue

                    if compute_multiple_keyframes:
                        home = C.getJointState()
                        C.setJointState(poses[0][1])
                        ee_r1_pose = C.getFrame(r1 + "ur_ee_marker").getPose()
                        # ee_r1_pose = C.getFrame("box" + str(i)).getPose()
                        ee_r2_pose = C.getFrame(r2 + "ur_ee_marker").getPose()
                        relative_pose = ee_r2_pose - ee_r1_pose

                        C.setJointState(home)

                        print(relative_pose)

                        keyframes_with_same_relative_pose = handover(
                            r1,
                            r2,
                            i,
                            num_keyframes=10,
                            relative_pose_at_handover=relative_pose,
                            ref_pose=poses[0],
                        )

                        poses = poses + keyframes_with_same_relative_pose

                    print(poses)

                    keyframes.append(("handover", [r1, r2], i, poses))
                    found_sol = True
                if found_sol and not compute_all_keyframes:
                    break

    return C, keyframes


def make_mobile_manip_with_small_stones_env(num_robots, wall_x=5, wall_z=5):
    C = ry.Config()

    table = (
        C.addFrame("table")
        .setPosition([0, 0, -0.02])
        .setShape(ry.ST.box, size=[20, 20, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    mobile_robot_path = os.path.join(
        os.path.dirname(__file__), "../../assets/models/rai/mobile-manipulator.g"
    )

    robots = []
    for i in range(num_robots):
        prefix = f"a{i}_"
        C.addFile(mobile_robot_path, namePrefix=prefix).setPosition([0, 0, 0.25])
        C.getFrame(prefix + "base").setColor(np.random.rand(3))
        robots.append(prefix)

    q = C.getJointState()

    angles = [2 * np.pi * i / num_robots for i in range(num_robots)]
    r = 3.
    base_pos = np.array(
        [[r * np.cos(a), r * np.sin(a), a + np.pi] for a in angles]
    )

    for i in range(num_robots):
        q[6 * i] = base_pos[i, 0]
        q[6 * i + 1] = base_pos[i, 1]
        q[6 * i + 2] = base_pos[i, 2]

    C.setJointState(q)

    C.addFrame("coll").setParent(table).setShape(
        ry.ST.box, [1.5, 0.5, 0.03, 0.005]
    ).setPosition([0, -0.5, 0.05]).setMass(0.1).setColor(
        [1,1,1]
    ).setContact(1)

    w = wall_x
    h = wall_z
    size = np.array([0.2, 0.1, 0.1])

    all_boxes = []

    for i in range(h):
        for j in range(w):
            pos = np.array(
                [
                    j * size[0] * 1.5 - w / 2 * size[0] + size[0] / 2,
                    1 + i * size[2] * 1.5 + 0.05 + 0.1,
                    0.2,
                ]
            )

            color = np.random.rand(3)
            box_name = "obj_" + str(i) + str(j)
            all_boxes.append(box_name)
            C.addFrame(box_name).setParent(table).setShape(
                ry.ST.box, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition([pos[0], pos[1], pos[2]]).setMass(0.1).setColor(
                color
            ).setContact(1).setJoint(ry.JT.rigid)

            goal_pos = np.array(
                [
                    j * size[0] * 1.2 - w / 2 * size[0] + size[0] / 2,
                    -0.5,
                    (h-i-1) * size[2] * 1.1 + 0.05 + 0.1,
                ]
            )
            goal_name = "obj_goal_" + str(i) + str(j)
            C.addFrame(goal_name).setParent(table).setShape(
                ry.ST.box, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition(goal_pos).setMass(0.1).setColor(
                [color[0], color[1], color[2], 0.5]
            ).setContact(0).setJoint(ry.JT.rigid)

    def compute_pick_and_place(c_tmp, box, goal, robot_prefix):
        ee = "gripper"

        robot_base = robot_prefix + "base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq, [1e1], [-0.0])

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + ee, box])
        komo.addObjective(
            [1, 2], ry.FS.distance, [robot_prefix + ee, box], ry.OT.sos, [1e1], [-0.0]
        )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + ee, box],
            ry.OT.sos,
            [2e1, 2e1, 1e0],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductZZ,
            [robot_prefix + ee, box],
            ry.OT.sos,
            [1e1],
            [1],
        )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.positionDiff,
        #     ["a1_" + "ur_ee_marker", box],
        #     ry.OT.sos,
        #     [1e0],
        # )

        # komo.addObjective(
        #     [2], ry.FS.position, ["a2"], ry.OT.sos, [1e0, 1e1, 0], [1., -0.5, 0]
        # )

        # komo.addObjective(
        #     [2], ry.FS.position, [box], ry.OT.sos, [1e0, 1e0, 0], [1, -1, 0]
        # )

        komo.addModeSwitch([2, -1], ry.SY.stable, ["table", box])
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[3],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.sos,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 100, c_tmp, False, 5, -2.5)
        return keyframes

    keyframes = {}
    c_tmp = ry.Config()
    c_tmp.addConfigurationCopy(C)

    for r in range(num_robots):
        robot_prefix = f"a{r}_"
        keyframes[robot_prefix] = {}

        for i in range(wall_x):
            for j in range(wall_z):
                c_tmp_2 = ry.Config()
                c_tmp_2.addConfigurationCopy(c_tmp)
                # c_tmp_2.computeCollisions()

                box = f"obj_{j}{i}"
                box_goal = f"obj_goal_{j}{i}"

                res = compute_pick_and_place(c_tmp_2, box, box_goal, robot_prefix)

                if res is not None:
                    keyframes[robot_prefix][(i,j)] = res

    # make sequence from all computed keyframes
    sequenced_keyframes = []

    height = [0] * wall_x

    sequential_robot_choice = True
    prev_robot = 0

    while True:
        x = random.randint(0, wall_x-1)

        if height[x] >= wall_z:
            continue

        z = wall_z - height[x] - 1

        if sequential_robot_choice:
            r = prev_robot
            prev_robot += 1
            prev_robot = prev_robot % num_robots
        else:
            r = random.randint(0, num_robots-1)

        if (x, z) in keyframes[f"a{r}_"]:
            sequenced_keyframes.append((f"a{r}_", f"obj_{z}{x}", keyframes[f"a{r}_"][(x,z)]))

            height[x] += 1

        if all([h == wall_z for h in height]):
            break

        print(height)

    return C, keyframes, sequenced_keyframes


def make_mobile_manip_env(num_robots=5, view: bool = False):
    C = ry.Config()

    table = (
        C.addFrame("table")
        .setPosition([0, 0, -0.02])
        .setShape(ry.ST.box, size=[20, 20, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    mobile_robot_path = os.path.join(
        os.path.dirname(__file__), "../../assets/models/rai/mobile-manipulator-restricted.g"
    )

    robots = []
    for i in range(num_robots):
        prefix = f"a{i}_"
        C.addFile(mobile_robot_path, namePrefix=prefix).setPosition([0, 0, 0.25])
        C.getFrame(prefix + "base").setColor(np.random.rand(3))
        robots.append(prefix)

    q = C.getJointState()

    base_pos = np.array(
        [[2.5, -(num_robots - 1) / 2 + i, -np.pi / 2] for i in range(num_robots)]
    )

    for i in range(num_robots):
        q[6 * i] = base_pos[i, 0]
        q[6 * i + 1] = base_pos[i, 1]
        q[6 * i + 2] = base_pos[i, 2]

        print(base_pos[i, 0])

    C.setJointState(q)

    # build a wall in the middle

    w = num_robots
    h = 2
    size = np.array([0.5, 0.25, 0.15])

    all_boxes = []

    bottom_goal_names = []

    for i in range(h):
        for j in range(w):
            pos = np.array(
                [
                    j * size[0] * 1.075 - w / 2 * size[0] + size[0] / 2,
                    -1,
                    i * size[2] * 1.05 + 0.05 + 0.1,
                ]
            )

            color = np.random.rand(3)
            box_name = "obj_" + str(i) + str(j)
            all_boxes.append(box_name)
            C.addFrame(box_name).setParent(table).setShape(
                ry.ST.box, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition([pos[0], pos[1], pos[2]]).setMass(0.1).setColor(
                color
            ).setContact(1).setJoint(ry.JT.rigid)

            goal_pos = np.array(
                [
                    j * size[0] * 1.075 - w / 2 * size[0] + size[0] / 2,
                    1,
                    (1 - i) * size[2] * 1.01 + 0.05 + 0.1,
                ]
            )
            goal_name = "obj_goal_" + str(i) + str(j)
            C.addFrame(goal_name).setParent(table).setShape(
                ry.ST.box, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition(goal_pos).setMass(0.1).setColor(
                [color[0], color[1], color[2], 0.5]
            ).setContact(0).setJoint(ry.JT.rigid)

            if i == 1:
                bottom_goal_names.append(goal_name)

    if view:
        C.view(True)

    def compute_pick_and_place(c_tmp, box, goal, robot_prefix):
        ee = "gripper"

        robot_base = robot_prefix + "base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq, [1e1], [-0.0])

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + ee, box])
        komo.addObjective(
            [1, 2], ry.FS.distance, [robot_prefix + ee, box], ry.OT.sos, [1e1], [-0.0]
        )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + ee, box],
            ry.OT.sos,
            [1e1, 1e1, 1e0],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductZZ,
            [robot_prefix + ee, box],
            ry.OT.sos,
            [1e1],
            [1],
        )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.positionDiff,
        #     ["a1_" + "ur_ee_marker", box],
        #     ry.OT.sos,
        #     [1e0],
        # )

        # komo.addObjective(
        #     [2], ry.FS.position, ["a2"], ry.OT.sos, [1e0, 1e1, 0], [1., -0.5, 0]
        # )

        # komo.addObjective(
        #     [2], ry.FS.position, [box], ry.OT.sos, [1e0, 1e0, 0], [1, -1, 0]
        # )

        komo.addModeSwitch([2, -1], ry.SY.stable, ["table", box])
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[3],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.sos,
            scale=[1e0],
            target=q_home,
        )

        for _ in range(100):
            # komo.initRandom()
            # komo.initWithConstant(np.random.rand(6) * 2)

            solver = ry.NLP_Solver(komo.nlp(), verbose=4)
            # options.nonStrictSteps = 50;

            # solver.setOptions(damping=0.01, wolfe=0.001)
            # solver.setOptions(damping=0.001)
            retval = solver.solve()
            retval = retval.dict()

            print(retval)
            if view:
                komo.view(True, "IK solution")

            if retval["ineq"] < 1 and retval["eq"] < 1 and retval["feasible"]:
                keyframes = komo.getPath()
                return keyframes

    c_tmp = ry.Config()
    c_tmp.addConfigurationCopy(C)

    keyframes = {}

    for i in range(num_robots):
        robot_prefix = f"a{i}_"
        keyframes[robot_prefix] = []

        for j in [1, 0]:
            c_tmp_2 = ry.Config()
            c_tmp_2.addConfigurationCopy(c_tmp)
            # c_tmp_2.computeCollisions()

            box = f"obj_{j}{i}"
            box_goal = f"obj_goal_{j}{i}"

            for g in bottom_goal_names:
                if g != box_goal:
                    c_tmp_2.getFrame(g).setContact(1)

            res = compute_pick_and_place(c_tmp_2, box, box_goal, robot_prefix)

            keyframes[robot_prefix].append((box, res[:-1]))

            c_tmp.getFrame(box).setRelativePosition(
                c_tmp.getFrame(box_goal).getRelativePosition()
            ).setContact(0)

    return C, keyframes


def make_depalletizing_env():
    C = ry.Config()

    path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/rollcage.g")
    C.addFile(path).setPosition([0, 0, 0.0])

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    C.addFrame("robot_1_base").setPosition([0.4, 0.8, 0.1]).setShape(
        ry.ST.box, size=[0.2, 0.2, 0.2, 0.005]
    ).setColor([0.3, 0.3, 0.3]).setContact(1)  # .setQuaternion([ 0.924, 0, -0.383, 0])

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("robot_1_base")
    ).setRelativePosition([-0.0, 0.0, 0.1]).setRelativeQuaternion(
        [0, 0, 0, 1]
    ).setJoint(ry.JT.rigid)

    C.addFrame("robot_2_base").setPosition([-0.4, 0.8, 0.1]).setShape(
        ry.ST.box, size=[0.2, 0.2, 0.2, 0.005]
    ).setColor([0.3, 0.3, 0.3]).setContact(1)  # .setQuaternion([ 0.924, 0, 0.383, 0])

    C.addFile(robot_path, namePrefix="a2_").setParent(
        C.getFrame("robot_2_base")
    ).setRelativePosition([0.0, 0.0, 0.1]).setJoint(ry.JT.rigid)

    C.addFrame("conveyor").setPosition([0.0, 2.0, 0.4]).setShape(
        ry.ST.box, size=[0.4, 1.6, 0.01, 0.005]
    ).setColor([0.3, 0.3, 0.3]).setContact(1)  # .setQuaternion([ 0.924, 0, 0.383, 0])

    size = np.array([0.2, 0.1, 0.1])

    C.addFrame("obj").setParent(C.getFrame("floor")).setShape(
        ry.ST.box, [size[0], size[1], size[2], 0.005]
    ).setRelativePosition([0, 0, 0.1]).setMass(0.1).setColor(
        np.random.rand(3)
    ).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("goal").setParent(C.getFrame("conveyor")).setShape(
        ry.ST.box, [size[0], size[1], size[2], 0.005]
    ).setRelativePosition([0.0, -0.5, 0.1]).setMass(0.1).setColor(
        np.random.rand(3)
    ).setContact(0).setJoint(ry.JT.rigid)

    # C.view(True)

    def compute_pick_and_place(box, goal, robot_prefix):
        ee = "ur_vacuum"

        q_home = C.getJointState()

        komo = ry.KOMO(C, phases=4, slicesPerPhase=1, kOrder=1, enableCollisions=True)
        komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq, [1e1], [-0.0])

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + ee, box])
        komo.addObjective(
            [1, 2], ry.FS.distance, [robot_prefix + ee, box], ry.OT.sos, [1e1], [-0.0]
        )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + ee, box],
            ry.OT.sos,
            [1e0, 1e0, 1e0],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXZ,
            [robot_prefix + ee, box],
            ry.OT.sos,
            [1e1],
            [-1],
        )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.positionDiff,
        #     ["a1_" + "ur_ee_marker", box],
        #     ry.OT.sos,
        #     [1e0],
        # )

        # komo.addObjective(
        #     [2], ry.FS.position, ["a2"], ry.OT.sos, [1e0, 1e1, 0], [1., -0.5, 0]
        # )

        komo.addObjective(
            [2], ry.FS.position, [box], ry.OT.sos, [1e0, 1e0, 0], [1, -1, 0]
        )

        komo.addModeSwitch([2, -1], ry.SY.stable, ["conveyor", box])
        komo.addObjective([3, -1], ry.FS.poseDiff, ["goal", box], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[4],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        for _ in range(100):
            # komo.initRandom()
            # komo.initWithConstant(np.random.rand(6) * 2)

            solver = ry.NLP_Solver(komo.nlp(), verbose=4)
            # options.nonStrictSteps = 50;

            # solver.setOptions(damping=0.01, wolfe=0.001)
            # solver.setOptions(damping=0.001)
            retval = solver.solve()
            retval = retval.dict()

            print(retval)
            # komo.view(True, "IK solution")

            if retval["ineq"] < 1 and retval["eq"] < 1 and retval["feasible"]:
                keyframes = komo.getPath()
                return keyframes

    box = "obj"
    robot_prefix = "a1_"
    compute_pick_and_place(box, "goal", robot_prefix)

    robot_prefix = "a2_"
    compute_pick_and_place(box, "goal", robot_prefix)

    return C


def quaternion_from_z_to_target(target_z):
    # Ensure the target vector is normalized
    target_z = target_z / np.linalg.norm(target_z)

    # The source vector is the unit z vector
    source_z = np.array([0, 0, 1])

    # Compute the axis of rotation (cross product)
    axis = np.cross(source_z, target_z)

    # Compute the angle of rotation using dot product
    cos_theta = np.dot(source_z, target_z)
    angle = np.arccos(np.clip(cos_theta, -1.0, 1.0))

    # Handle the case where source and target are identical (no rotation needed)
    if np.isclose(angle, 0):
        return np.array([1, 0, 0, 0])  # Quaternion for no rotation

    # Handle the case where source and target are opposite (180-degree rotation)
    if np.isclose(angle, np.pi):
        # Choose an arbitrary orthogonal vector for the axis
        axis = np.cross(source_z, np.array([1, 0, 0]))
        if np.linalg.norm(axis) < 1e-6:  # If the axis is still zero, try another vector
            axis = np.cross(source_z, np.array([0, 1, 0]))
        axis = axis / np.linalg.norm(axis)

    # Normalize the rotation axis
    axis = axis / np.linalg.norm(axis)

    # Compute the quaternion components
    qw = np.cos(angle / 2)
    qx = axis[0] * np.sin(angle / 2)
    qy = axis[1] * np.sin(angle / 2)
    qz = axis[2] * np.sin(angle / 2)

    return np.array([qw, qx, qy, qz])


def make_strut_assembly_problem():
    C = ry.Config()

    C.addFrame("table").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    mobile_robot_path = os.path.join(
        os.path.dirname(__file__), "../../assets/models/rai/mobile_manipulator_additional_gripper_rot.g"
    )

    C.addFile(mobile_robot_path, namePrefix="a0_").setPosition([1, 2, 0.2])
    C.addFile(mobile_robot_path, namePrefix="a1_").setPosition([-1, 2, 0.2])

    C.addFrame("strut_table").setParent(C.getFrame("table")).setRelativePosition([0, 2.5, 0.15]).setShape(
        ry.ST.box, size=[0.3, 1, 0.27, 0.005]
    ).setColor([0.3, 0.3, 0.3, 1]).setContact(1)

    robots = ["a0_", "a1_"]

    # assembly_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/strut_assemblies/yijiang_strut.json")
    assembly_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/strut_assemblies/florian_strut.json")
    # assembly_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/strut_assemblies/z_shape.json")
    # assembly_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/strut_assemblies/tower.json")
    # assembly_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/strut_assemblies/bridge.json")
    # assembly_path = os.path.join(
    #     os.path.dirname(__file__), "../../assets/models/rai/strut_assemblies/roboarch.json"
    # )

    objects = []
    goals = []

    with open(assembly_path) as f:
        d = json.load(f)

        sequence = d["elements"]
        nodes = d["nodes"]

        num_parts = len(sequence)

        print(num_parts)

        if "assembly_sequence" in d and len(d["assembly_sequence"]) > 0:
            assembly_sequence = []
            for seq in d["assembly_sequence"]:
                assembly_sequence.extend(seq["installPartIDs"])
        else:
            assembly_sequence = np.arange(0, num_parts)

        for i in assembly_sequence:
            s = sequence[i]
            i1, i2 = s["end_node_inds"]
            print(i1, i2)

            p1 = np.array(nodes[i1]["point"])
            p2 = np.array(nodes[i2]["point"])

            z_vec = p2 - p1
            origin = p1 + (p2 - p1) / 2
            origin[2] += 0.05
            length = np.linalg.norm(p2 - p1) * 0.92

            quat = quaternion_from_z_to_target(z_vec)

            goal_name = "goal_" + str(i)
            obj_name = "obj_" + str(i)

            C.addFrame(goal_name).setParent(C.getFrame("table")).setRelativePosition(origin).setShape(
                ry.ST.box, size=[0.01, 0.01, length, 0.005]
            ).setColor([0.3, 0.3, 0.3, 0.5]).setContact(0).setQuaternion(quat)

            C.addFrame(obj_name).setParent(C.getFrame("table")).setPosition(np.array([0, 2.5, 0.3])).setShape(
                ry.ST.cylinder, size=[length, 0.007]
            ).setColor([1, 0.3, 0.3, 1]).setContact(0).setQuaternion([1, 1, 0, 0]).setJoint(ry.JT.rigid)

            # C.addFrame(f"marker_{i}").setParent(C.getFrame(obj_name)).setRelativePosition(np.array([0, 0, 0])).setShape(
            #     ry.ST.marker, size=[0.1]
            # ).setColor([1, 0.3, 0.3, 1])

            # C.view(True)

            objects.append(obj_name)
            goals.append(goal_name)

        # C.view(True)

    def compute_pick_and_place(c_tmp, robot_prefix, box, goal):
        ee = "gripper"

        robot_base = robot_prefix + "base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=2, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e2], [-0.0])

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + ee, box])
        # komo.addObjective(
        #     [1, 2], ry.FS.distance, [robot_prefix + ee, box], ry.OT.sos, [1e1], [-0.01]
        # )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + "gripper_marker", box],
            ry.OT.eq,
            [1e0, 1e0, 1e1],
            [0, 0, 0.]
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductZZ,
            [robot_prefix + ee, box],
            ry.OT.sos,
            [1e0],
            [0],
        )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.positionDiff,
        #     ["a1_" + "ur_ee_marker", box],
        #     ry.OT.sos,
        #     [1e0],
        # )

        # komo.addObjective(
        #     [2], ry.FS.position, ["a2"], ry.OT.sos, [1e0, 1e1, 0], [1., -0.5, 0]
        # )

        # komo.addObjective(
        #     [2], ry.FS.position, [box], ry.OT.sos, [1e0, 1e0, 0], [1, -1, 0]
        # )

        komo.addModeSwitch([2, -1], ry.SY.stable, [goal, box])
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[3],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.sos,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 100, c_tmp, False, 5, -2.5)
        return keyframes

    keyframes = []
    assigned_robots = []

    c_tmp = ry.Config()
    c_tmp.addConfigurationCopy(C)

    for i, obj in enumerate(objects):
        c_tmp_2 = ry.Config()
        c_tmp_2.addConfigurationCopy(c_tmp)

        c_tmp_2.getFrame(obj).setContact(1)
        c_tmp_2.computeCollisions()

        obj_name = objects[i]
        goal_name = goals[i]

        while True:
            r = random.choice(robots)
            r1 = compute_pick_and_place(c_tmp_2, r, obj, goal_name)

            if r1 is not None:
                break

        ee_name = r + "gripper"
        assigned_robots.append(r)
        start_pose = np.concatenate([c_tmp.getFrame(obj).getRelativePosition(), c_tmp.getFrame(obj).getRelativeQuaternion()])

        keyframes.append(
            (
                r, ee_name, obj_name, r1[:2], start_pose
            )
        )

        c_tmp.getFrame(obj).setRelativePosition(
            c_tmp.getFrame(goal_name).getRelativePosition()
        )
        c_tmp.getFrame(obj).setRelativeQuaternion(
            c_tmp.getFrame(goal_name).getRelativeQuaternion()
        )

        c_tmp.getFrame(obj).setContact(1)
        # c_tmp.view(False)

    # c_tmp.view(True)

    for i, obj in enumerate(objects):
        C.getFrame(obj).setPosition([0, 0, -2])

    return C, robots, keyframes


def make_strut_nccr_env():
    from scipy.spatial.transform import Rotation as R

    def compute_quaternion_world_to_goal(x_g, y_g):
        # Normalize input vectors
        x_g = x_g / np.linalg.norm(x_g)
        y_g = y_g / np.linalg.norm(y_g)

        # Compute the z-axis of the goal frame
        z_g = np.cross(x_g, y_g)
        z_g /= np.linalg.norm(z_g)

        # Re-orthogonalize y_g in case of numerical errors
        y_g = np.cross(z_g, x_g)

        # Construct the rotation matrix (columns are the goal frame's axes in the world frame)
        R_goal = np.column_stack((x_g, y_g, z_g))

        # Convert the rotation matrix to a quaternion
        quaternion = R.from_matrix(R_goal).as_quat()  # Returns [x, y, z, w]
        quaternion = np.array([quaternion[-1], quaternion[0], quaternion[1], quaternion[2]])
        return quaternion
    
    C = ry.Config()
    robot_path = os.path.join(
        os.path.dirname(__file__), "../../assets/models/rai/abb_robot/dual_cell.g"
    )

    C.addFile(robot_path)

    assembly_path = "/home/valentin/git/postdoc/robotic-venv/nccr/exported_boxes.json"
        
    robots = ["a0_", "a1_"]
    
    objects = []
    goals = []

    asssigned_robots = []
    start_poses = {}

    with open(assembly_path) as f:
        d = json.load(f)

        # for i in range(len(d)):
        for i in range(10):
            obj = d[i]
            goal_name = "goal_" + str(obj["index"])
            obj_name = "obj_" + str(obj["index"])

            print(goal_name)

            shape_dict = obj["dimensions"]
            shape = np.array([shape_dict[key] for key in ["x", "y", "z"]])
            shape[0] = shape[0] * 0.7
            shape[2] = shape[2] * 0.7

            x_axis = obj["x_axis"]
            y_axis = obj["y_axis"]

            goal_pose = obj["origin"]
            goal_pose[2] += 0.025
            goal_quat = compute_quaternion_world_to_goal(x_axis, y_axis)

            goal_frame = (
                C.addFrame(goal_name)
                .setParent(C.getFrame("table"))
                .setRelativePosition(goal_pose)
                .setShape(ry.ST.box, size=shape)
                .setColor([1, 0.3, 0.3, 0.5])
                .setContact(0)
                .setRelativeQuaternion(goal_quat)
            )

            # C.addFrame(f"goal_marker_{str(obj['index'])}").setParent(goal_frame).setShape(
            #     ry.ST.marker, size=[0.1]
            # )

            if obj["robot_id"] == "A":
                start_pos = np.array([-0.4, 0.0, 0.15])
            else:
                start_pos = np.array([1.6, 0.0, 0.15])
            start_quat = compute_quaternion_world_to_goal(
                np.array([1, 0, 0]), np.array([0, 1, 0])
            )

            start_frame = (
                C.addFrame(obj_name)
                .setParent(C.getFrame("table"))
                .setRelativePosition(start_pos)
                .setShape(ry.ST.box, size=shape)
                .setColor([0.3, 1, 0.3])
                .setContact(0)
                .setRelativeQuaternion(start_quat)
                .setJoint(ry.JT.rigid)
            )
            # C.addFrame(f"start_marker_{str(obj['index'])}").setParent(start_frame).setShape(
            #     ry.ST.marker, size=[0.1]
            # )

            start_poses[obj_name] = {
                "position": start_pos,
                "orientation": start_quat
            }

            objects.append(obj_name)
            goals.append(goal_name)

            asssigned_robots.append("a0_" if obj["robot_id"] == "A" else "a1_")

    # C.view(True)

    def compute_rearrangement(c_tmp, robot_prefix, box, goal, gripper_type="vacuum"):
        # set everything but the current box to non-contact
        robot_base = robot_prefix + "base_link"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=2, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e2], [-0.0]
        )

        komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq, [1e1], [-0.0])

        ee_name = robot_prefix + "ee_marker"

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [ee_name, box])
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.distance,
        #     [robot_prefix + "ur_gripper_center", box],
        #     ry.OT.sos,
        #     [1e0],
        #     # [0.05],
        # )
        
        komo.addObjective(
            [1, 2],
            ry.FS.distance,
            [ee_name, box],
            ry.OT.sos,
            [1e1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [ee_name, box],
            ry.OT.sos,
            [1e0],
        )

        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [ee_name, box],
            ry.OT.ineq,
            [0, 1e1, 0],
            [10, shape[1]/2 * 0.8, 10]
        )

        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [ee_name, box],
            ry.OT.ineq,
            [0, -1e1, 0],
            [10, -shape[1]/2 * 0.8, 10]
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXY,
            [ee_name, box],
            ry.OT.sos,
            [1e1],
        )

        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.positionDiff,
        #     [ee_name, box],
        #     ry.OT.sos,
        #     [1e1, 1e1, 1],
        # )
        
        # if gripper_type == "two_finger":
        #     komo.addObjective(
        #         [1, 2],
        #         ry.FS.scalarProductXZ,
        #         [ee_name, box],
        #         ry.OT.eq,
        #         [1e1],
        #         [1],
        #     )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [ee_name, box],
            ry.OT.eq,
            [1e0],
            [0, 0, 0]
        )
        # else:
        #     komo.addObjective(
        #         [1, 2],
        #         ry.FS.scalarProductXY,
        #         [ee_name, box],
        #         ry.OT.sos,
        #         [1e1],
        #         [0],
        #     )
        #     komo.addObjective(
        #         [1, 2],
        #         ry.FS.positionDiff,
        #         [ee_name, box],
        #         ry.OT.eq,
        #         [1e0],
        #         [0.0, 0, 0],
        #     )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.scalarProductZZ,
        #     [robot_prefix + "ur_gripper", box],
        #     ry.OT.sos,
        #     [1e1],
        # )

        # komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "ur_vacuum", box])
        
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.positionDiff,
        #     [robot_prefix + "ur_vacuum", box],
        #     ry.OT.sos,
        #     [1e1, 1e1, 1],
        # )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.scalarProductYZ,
        #     [robot_prefix + "ur_ee_marker", box],
        #     ry.OT.sos,
        #     [1e1],
        # )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.scalarProductZZ,
        #     [robot_prefix + "ur_ee_marker", box],
        #     ry.OT.sos,
        #     [1e1],
        # )

        # for pick and place directly
        # komo.addModeSwitch([2, -1], ry.SY.stable, ["table", box])
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[0, 3],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.sos,
            scale=[1e-1],
            target=q_home,
        )

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 200, c_tmp, False, 3, -1.5)
        return keyframes

    keyframes = []

    c_tmp = ry.Config()
    c_tmp.addConfigurationCopy(C)

    for i, obj in enumerate(objects):
        c_tmp_2 = ry.Config()
        c_tmp_2.addConfigurationCopy(c_tmp)

        c_tmp_2.getFrame(obj).setContact(1)

        obj_name = objects[i]
        goal_name = goals[i]
        robot = asssigned_robots[i]

        c_tmp_2.computeCollisions()

        keyframe = compute_rearrangement(c_tmp_2, robot, obj_name, goal_name)

        if keyframe is None:
            raise ValueError

        ee_name = robot + "ee_marker"

        start_pose = np.concatenate([start_poses[obj]["position"], start_poses[obj]["orientation"]])

        keyframes.append(
            (
                robot, ee_name, obj_name, keyframe[:2], start_pose
            )
        )

        c_tmp.getFrame(obj).setRelativePosition(
            c_tmp.getFrame(goal_name).getRelativePosition()
        )
        c_tmp.getFrame(obj).setRelativeQuaternion(
            c_tmp.getFrame(goal_name).getRelativeQuaternion()
        )

        c_tmp.getFrame(obj).setContact(1)

    for i, obj in enumerate(objects):
        C.getFrame(obj).setPosition([0, 0, -2])

    return C, robots, keyframes


def coop_tamp_architecture_env(assembly_name, robot_type="ur10", gripper_type="two_finger"):
    C = ry.Config()
    
    C.addFrame("table").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(1)

    if assembly_name == "three_robot_truss":
        assembly_filename = "three_robot_truss"
    elif assembly_name == "spiral_tower":
        assembly_filename = "spiral_tower_four"
    elif assembly_name == "spiral_tower_two":
        assembly_filename = "spiral_tower_two"
    elif assembly_name == "cube_four":
        assembly_filename = "cube_four"
    elif assembly_name == "extreme_beam_test":
        assembly_filename = "extreme_beam_test"
    else:
        raise ValueError("Assembly name not existent.")
    
    path = os.path.join(
        os.path.dirname(__file__), f"../../assets/desc/{assembly_filename}.json"
    )

    if gripper_type == "vacuum":
        robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")
    else:
        robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_two_finger.g")

    start_poses = {}
    goal_poses = {}
    objects = []
    robots = []

    with open(path) as f:
        d = json.load(f)

        agents = d["agents"]
        for i, agent in enumerate(agents):
            relative_base_pos = np.array(agent["base_link_position"])
            relative_base_quat = np.array(agent["base_link_orientation"])
            relative_base_quat = np.array([relative_base_quat[3], relative_base_quat[0], relative_base_quat[1], relative_base_quat[2]])

            C.addFile(robot_path, namePrefix=f"a{i}_").setParent(
                C.getFrame("table")
            ).setRelativePosition(relative_base_pos).setRelativeQuaternion(
                relative_base_quat
            ).setJoint(ry.JT.rigid)

            robots.append(f"a{i}_ur_")

        components = d["components"]
        for i, component in enumerate(components):
            start_position = np.array(component["start_position"])
            start_orientation = np.array(component["start_orientation"])
            start_orientation = np.array([start_orientation[3], start_orientation[0], start_orientation[1], start_orientation[2]])

            goal_position = np.array(component["goal_position"])
            goal_orientation = np.array(component["goal_orientation"])
            goal_orientation = np.array([goal_orientation[3], goal_orientation[0], goal_orientation[1], goal_orientation[2]])

            p1 = np.array(component["geometry_data"]["axis_points"][0])
            p2 = np.array(component["geometry_data"]["axis_points"][1])

            shrink = component["geometry_data"]["shrink"]

            length = np.linalg.norm(p2 - p1)
            shrinked_length = np.linalg.norm(p2 - p1) - 2  * shrink

            obj_name = "start_" + str(i)
            start_poses[obj_name] = {
                "position": start_position,
                "orientation": start_orientation
            }

            goal_poses[obj_name] = {
                "position": goal_position,
                "orientation": goal_orientation
            }

            r = component["geometry_data"]["radius"]

            C.addFrame(obj_name).setParent(
                C.getFrame("table")
            ).setPosition(start_position).setShape(
                ry.ST.cylinder, size=[r, shrinked_length, 0.005]
            ).setColor([1, 0.3, 0.3, 1]).setContact(0).setQuaternion(start_orientation).setJoint(ry.JT.rigid)

            C.addFrame("goal_" + str(i)).setParent(
                C.getFrame("table")
            ).setPosition(goal_position).setShape(
                ry.ST.cylinder, size=[r, length, 0.005]
            ).setColor([0.3, 0.3, 0.3, 0.2]).setContact(0).setQuaternion(goal_orientation)

            objects.append(obj_name)

            # C.view(True)
    
    def compute_rearrangment(c_tmp, robot_prefix, box, goal, gripper_type="vacuum"):
        # set everything but the current box to non-contact
        robot_base = robot_prefix + "base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=2, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        if gripper_type == "vacuum":
            ee_name = robot_prefix + "vacuum"
        else:
            ee_name = robot_prefix + "gripper_center"

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [ee_name, box])
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.distance,
        #     [robot_prefix + "ur_gripper_center", box],
        #     ry.OT.sos,
        #     [1e0],
        #     # [0.05],
        # )
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [ee_name, box],
            ry.OT.sos,
            [1e1, 1e1, 1],
        )
        
        if gripper_type == "two_finger":
            komo.addObjective(
                [1, 2],
                ry.FS.scalarProductXZ,
                [ee_name, box],
                ry.OT.eq,
                [1e1],
                [1],
            )
            komo.addObjective(
                [1, 2],
                ry.FS.positionDiff,
                [ee_name, box],
                ry.OT.eq,
                [1e0],
                [0, 0, 0]
            )
        else:
            komo.addObjective(
                [1, 2],
                ry.FS.scalarProductXZ,
                [ee_name, box],
                ry.OT.sos,
                [1e1],
                [0],
            )
            komo.addObjective(
                [1, 2],
                ry.FS.distance,
                [ee_name, box],
                ry.OT.eq,
                [1e0],
                [0.05],
            )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.scalarProductZZ,
        #     [robot_prefix + "ur_gripper", box],
        #     ry.OT.sos,
        #     [1e1],
        # )

        # komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "ur_vacuum", box])
        
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.positionDiff,
        #     [robot_prefix + "ur_vacuum", box],
        #     ry.OT.sos,
        #     [1e1, 1e1, 1],
        # )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.scalarProductYZ,
        #     [robot_prefix + "ur_ee_marker", box],
        #     ry.OT.sos,
        #     [1e1],
        # )
        # komo.addObjective(
        #     [1, 2],
        #     ry.FS.scalarProductZZ,
        #     [robot_prefix + "ur_ee_marker", box],
        #     ry.OT.sos,
        #     [1e1],
        # )

        # for pick and place directly
        # komo.addModeSwitch([2, -1], ry.SY.stable, ["table", box])
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[0, 3],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.sos,
            scale=[1e0],
            target=q_home,
        )

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 50, c_tmp, False, 3, -1.5)
        return keyframes

    # C.view(True)
    
    # sort objects by z component of their goal position
    sorted_objects = sorted(objects, key=lambda obj: goal_poses[obj]["position"][2]) 
    objects = sorted_objects

    direct_pick_place_keyframes = {}

    for r in robots:
        direct_pick_place_keyframes[r] = {}

    c_tmp = ry.Config()
    c_tmp.addConfigurationCopy(C)

    robot_to_use = []

    for obj in objects:
        c_tmp_2 = ry.Config()
        c_tmp_2.addConfigurationCopy(c_tmp)

        c_tmp_2.getFrame(obj).setContact(1)

        # c_tmp_2.computeCollisions()

        goal = "goal" + obj[5:]

        while True:
            r = random.choice(robots)
            r1 = compute_rearrangment(c_tmp_2, r, obj, goal, gripper_type=gripper_type)

            if r1 is not None:
                break

        direct_pick_place_keyframes[r][obj] = r1[:2]
        robot_to_use.append(r)

        c_tmp.getFrame(obj).setRelativePosition(
            c_tmp.getFrame(goal).getRelativePosition()
        )
        c_tmp.getFrame(obj).setRelativeQuaternion(
            c_tmp.getFrame(goal).getRelativeQuaternion()
        )

        c_tmp.getFrame(obj).setContact(1)

    # set poses to somewhere hidden and collect couple of info things
    keyframes = []

    for i, obj in enumerate(objects):
        C.getFrame(obj).setPosition([0, 0, -2])
        start_pose = np.concatenate([start_poses[obj]["position"], start_poses[obj]["orientation"]])

        ee_name = robot_to_use[i] + "gripper_center"
        if gripper_type == "vacuum":
            ee_name = robot_to_use[i] + "vacuum"

        keyframes.append(
            (
                robot_to_use[i], ee_name, obj, direct_pick_place_keyframes[robot_to_use[i]][obj], start_pose
            )
        )

    return C, robots, keyframes


def make_ur10_screwing_env(view: bool = False):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    ur10_path = os.path.join(
        os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_two_finger.g"
    )

    def get_robot_and_type_prefix(idx: int):
        return ur10_path, "ur_"

    all_robots = []

    robot_path, robot_type_prefix = get_robot_and_type_prefix(0)
    all_robots.append(f"a1_{robot_type_prefix}")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0.5, 0.5, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obj1").setParent(table).setShape(
        ry.ST.box, [0.05, 0.05, 0.025, 0.5]
    ).setRelativePosition([0., 0., 0.1]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.marker, [0.1, 0.005]
    ).setRelativePosition([0.5, 0., 0.1]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    # TODO (Liam) static obstacle between pick (x=0) and screw goal (x=0.5)
    C.addFrame("block").setParent(table).setShape(
        ry.ST.box, [0.06, 0.6, 0.3, 0.005]
    ).setRelativePosition([0.25, 0., 0.22]).setColor(
        [0.2, 0.2, 0.8]
    ).setContact(1).setJoint(ry.JT.rigid)

    keyframes = []

    # compute keyframe for pick
    def compute_poses(c_tmp, robot_prefix, box, goal):
        # set everything but the current box to non-contact
        robot_base = robot_prefix + "base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=2, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "gripper", box])
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + "gripper_center", box],
            ry.OT.sos,
            [1e1, 1e1, 1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductZZ,
            [robot_prefix + "gripper_center", box],
            ry.OT.sos,
            [5e1],
            [-1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXX,
            [robot_prefix + "gripper_center", box],
            ry.OT.sos,
            [1e1],
            [1],
        )

        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 5, c_tmp, False, 3, -1.5)
        return keyframes

    # C.view(True)

    pick_pose, pre_screw_pose = compute_poses(C, "a1_ur_", "obj1", "goal1")

    return C, all_robots, [pick_pose, pre_screw_pose]


def make_single_agent_drawing(target_positions, view: bool = False):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = ( # Top surface 0.23
        C.addFrame("table")
        .setPosition([0, 0, 0.2]) # Table center 0.2
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005]) # Half-thickness 0.03
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0.5, 0.5, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    C.addFrame("a1_stick").setParent(C.getFrame("a1_ur_vacuum")).setShape(
        ry.ST.cylinder, size=[0.3, 0.02]
    ).setColor([0.1, 0.1, 0.1]).setRelativeQuaternion([0.707, 0, 0.707, 0]).setRelativePosition([0.14, 0, 0.]).setContact(-1)

    C.addFrame("a1_stick_ee").setParent(C.getFrame("a1_stick")).setShape(
        ry.ST.sphere, size=[0.02]
    ).setColor([1, 0, 0, 0.5]).setRelativePosition([0, 0, 0.15]).setContact(-1)

    # C.view(True)

    # keyframes:
    # draw start location (ee-goal)
    def compute_ik(robot_prefix, pos):
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "ur_base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=2, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addObjective(
            [1],
            ry.FS.position,
            [robot_prefix + "stick_ee"],
            ry.OT.eq,
            [1, 1, 0],
            [pos[0], pos[1], 0],
        )
        komo.addObjective(
            [1],
            ry.FS.vectorZ,
            [robot_prefix + "stick_ee"],
            ry.OT.eq,
            [1],
            [0, 0, -1],
        )
        komo.addObjective(
            [1],
            ry.FS.position,
            [robot_prefix + "stick_ee"],
            ry.OT.eq,
            [0, 0, 1],
            [0, 0, 0.26],
        )

        komo.addObjective(
            times=[2, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 20, c_tmp, False, 3, -1.5)
        return keyframes[0, :]

    joint_keyframes = []
    current_q = None

    for pos in target_positions:
        current_q = compute_ik("a1_", pos)
        joint_keyframes.append(current_q)

    # drawing_start_pos = compute_ik("a1_", [-0.5, 0, 0.1])
    # drawing_end_pos = compute_ik("a1_", [0.5, 0, 0.1])

    return C, joint_keyframes #[drawing_start_pos, drawing_end_pos]


def make_single_agent_pick_and_place(view: bool = False):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_two_finger.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0.5, 0.5, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    # add obj

    C.addFrame("obj1").setParent(table).setShape(
        ry.ST.box, [0.05, 0.05, 0.025, 0.5]
    ).setRelativePosition([-0.5, 0., 0.1]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.marker, [0.1, 0.005]
    ).setRelativePosition([0.5, 0., 0.1]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("obs1").setParent(table).setShape(
        ry.ST.box, size=[0.1, 0.4, 0.2, 0.005]
    ).setContact(1).setRelativePosition(
        [0, -0.0, 0.15]
    ).setJoint(ry.JT.rigid)

    # C.view(True)

    # keyframes:
    # draw start location (ee-goal)
    def compute_poses(c_tmp, robot_prefix, box, goal):
        # set everything but the current box to non-contact
        robot_base = robot_prefix + "base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=2, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        pre_grasp_offset = 0.05

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "gripper", box])
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + "gripper_center", box],
            ry.OT.sos,
            [1e1, 1e1, 1],
            target=[0, 0, pre_grasp_offset]
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductZZ,
            [robot_prefix + "gripper_center", box],
            ry.OT.sos,
            [5e1],
            [-1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXX,
            [robot_prefix + "gripper_center", box],
            ry.OT.sos,
            [1e1],
            [1],
        )

        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 5, c_tmp, False, 3, -1.5)
        return keyframes

    pre_pick_pose, pre_place_pose = compute_poses(C, "a1_ur_", "obj1", "goal1")

    return C, [pre_pick_pose, pre_place_pose]


def make_bimanual_sorting(view: bool = False):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    ur10_path = os.path.join(
        os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_two_finger.g"
    )

    def get_robot_and_type_prefix(idx: int):
        return ur10_path, "ur_"

    robot_path, robot_type_prefix = get_robot_and_type_prefix(0)

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0.3, 0.5, 1.1]).setRelativeQuaternion(
        [0, -1, 0, 0.3]
    ).setJoint(ry.JT.rigid)

    C.addFile(robot_path, namePrefix="a2_").setParent(
        C.getFrame("table")
    ).setRelativePosition([0.3, 0.5, 1.1]).setRelativeQuaternion(
        [0.3, 0, 1, 0.]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obs").setParent(table).setShape(
        ry.ST.box, size=[0.1, 0.2, 0.2, 0.005]
    ).setContact(1).setRelativePosition(
        [0., 0., 0.2]
    ).setJoint(ry.JT.rigid)

    C.addFrame("body").setParent(table).setShape(
        ry.ST.box, size=[0.2, 0.2, 0.9, 0.005]
    ).setContact(1).setRelativePosition(
        [0, 0.5, 0.5]
    ).setJoint(ry.JT.rigid)

    C.addFrame("body_2").setParent(table).setShape(
        ry.ST.box, size=[0.4, 0.2, 0.2, 0.005]
    ).setContact(1).setRelativePosition(
        [0, 0.5, 1.1]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obj1").setParent(table).setShape(
        ry.ST.box, [0.05, 0.05, 0.05]
    ).setRelativePosition([-0.2, 0., 0.1]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.sphere, [0.1, 0.005]
    ).setRelativePosition([0.3, 0., 0.1]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("obj2").setParent(table).setShape(
        ry.ST.box, [0.05, 0.05, 0.05]
    ).setRelativePosition([0.2, 0., 0.1]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("goal2").setParent(table).setShape(
        ry.ST.sphere, [0.1, 0.005]
    ).setRelativePosition([-0.3, 0., 0.1]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    q = np.array([
        1.571, -2.5, 1.7,    0,    2,  0.,
        1.571, -0.5, -1.7,    -3.1, -2,  0. ])
    print(q)

    C.setJointState(q)

    # C.view(True)

    # keyframes:
    # draw start location (ee-goal)
    def compute_poses(C, robot_prefix, box, goal):
        # set everything but the current box to non-contact
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=2, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )
        komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq, [1e1], [-0.0])

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        pre_grasp_offset = 0.1

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "gripper_center", box])
        komo.addObjective(
            [1, 2],
            ry.FS.positionDiff,
            [robot_prefix + "gripper_center", box],
            ry.OT.sos,
            [1e1, 1e1, 1],
            target=[0, 0, pre_grasp_offset]
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductZZ,
            [robot_prefix + "gripper_center", box],
            ry.OT.sos,
            [5e1],
            [-1],
        )
        komo.addObjective(
            [1, 2],
            ry.FS.scalarProductXX,
            [robot_prefix + "gripper_center", box],
            ry.OT.sos,
            [1e1],
            [1],
        )

        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

        # komo.addObjective(
        #     times=[0, -1],
        #     feature=ry.FS.jointState,
        #     frames=[],
        #     type=ry.OT.sos,
        #     scale=[5e-1],
        #     target=q_home,
        # )

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 10, c_tmp, False, 3, 1.5)
        if keyframes is None:
            keyframes = solve_komo_problem(komo, 60, c_tmp, False, 3, 1.5)
        return keyframes
    
    pre_pick_pose_a1, pre_place_pose_a1 = compute_poses(C, "a1_ur_", "obj1", "goal1")
    pre_pick_pose_a2, pre_place_pose_a2 = compute_poses(C, "a2_ur_", "obj2", "goal2")

    return C, [pre_pick_pose_a1, pre_place_pose_a1], [pre_pick_pose_a2, pre_place_pose_a2]

# TODO: merge with the thing below
def make_single_agent_bin_picking_env(view: bool = False):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_two_finger.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0., 0.6, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    # add obj

    C.addFrame("obj1").setParent(table).setShape(
        ry.ST.box, [0.05, 0.05, 0.025, 0.5]
    ).setRelativePosition([-0., -0.05, 0.1]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("obj2").setParent(table).setShape(
        ry.ST.box, [0.05, 0.05, 0.025, 0.5]
    ).setRelativePosition([-0., 0.05, 0.1]).setMass(
        0.1
    ).setColor([0, 1, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("obj3").setParent(table).setShape(
        ry.ST.box, [0.05, 0.05, 0.025, 0.5]
    ).setRelativePosition([-0.1, 0.05, 0.1]).setMass(
        0.1
    ).setColor([0, 1, 1]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("obj4").setParent(table).setShape(
        ry.ST.box, [0.05, 0.05, 0.025, 0.5]
    ).setRelativePosition([0.1, -0.05, 0.1]).setMass(
        0.1
    ).setColor([1, 1, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.marker, [0.1, 0.005]
    ).setRelativePosition([0.5, 0., 0.1]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal2").setParent(table).setShape(
        ry.ST.marker, [0.1, 0.005]
    ).setRelativePosition([-0.5, 0.1, 0.1]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal3").setParent(table).setShape(
        ry.ST.marker, [0.1, 0.005]
    ).setRelativePosition([0.5, 0.1, 0.1]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal4").setParent(table).setShape(
        ry.ST.marker, [0.1, 0.005]
    ).setRelativePosition([-0.5, 0., 0.1]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("bin_floor").setParent(table).setShape(
        ry.ST.box, size=[0.4, 0.4, 0.03]
    ).setContact(1).setRelativePosition(
        [0.0, -0.0, 0.05]
    ).setJoint(ry.JT.rigid)

    C.addFrame("bin_wall_l").setParent(C.getFrame("bin_floor")).setShape(
        ry.ST.box, size=[0.03, 0.4, 0.2, 0.005]
    ).setContact(1).setRelativePosition(
        [-0.2, 0., 0.12]
    ).setJoint(ry.JT.rigid)

    C.addFrame("bin_wall_r").setParent(C.getFrame("bin_floor")).setShape(
        ry.ST.box, size=[0.03, 0.4, 0.2, 0.005]
    ).setContact(1).setRelativePosition(
        [0.2, 0., 0.12]
    ).setJoint(ry.JT.rigid)

    C.addFrame("bin_wall_t").setParent(C.getFrame("bin_floor")).setShape(
        ry.ST.box, size=[0.37, 0.03, 0.2, 0.005]
    ).setContact(1).setRelativePosition(
        [0.0, 0.2, 0.12]
    ).setJoint(ry.JT.rigid)

    C.addFrame("bin_wall_b").setParent(C.getFrame("bin_floor")).setShape(
        ry.ST.box, size=[0.37, 0.03, 0.2, 0.005]
    ).setContact(1).setRelativePosition(
        [0.0, -0.2, 0.12]
    ).setJoint(ry.JT.rigid)

    # C.view(True)

    def compute_poses(C, robot_prefix, box, goal):
        # set everything but the current box to non-contact
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=2, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )
        komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq, [1e1], [-0.0])

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        pre_grasp_offset = 0.3

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "gripper_center", box])
        komo.addObjective(
            [1],
            ry.FS.positionDiff,
            [robot_prefix + "gripper_center", "bin_floor"],
            ry.OT.sos,
            [1e1, 1e1, 1],
            target=[0, 0, pre_grasp_offset]
        )
        komo.addObjective(
            [1],
            ry.FS.positionDiff,
            [robot_prefix + "gripper_center", "bin_floor"],
            ry.OT.eq,
            [0, 0, 1],
            target=[0, 0, pre_grasp_offset]
        )
        komo.addObjective(
            [1],
            ry.FS.scalarProductZZ,
            [robot_prefix + "gripper_center", "bin_floor"],
            ry.OT.sos,
            [5e1],
            [-1],
        )
        komo.addObjective(
            [1],
            ry.FS.scalarProductXX,
            [robot_prefix + "gripper_center", "bin_floor"],
            ry.OT.sos,
            [1e1],
            [1],
        )

        target_offset = np.array([0, 0, 0, 0, 0, 0, 0], dtype=float)
        target_offset[2] = -0.15
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1], target=target_offset)

        # komo.addObjective(
        #     times=[0, -1],
        #     feature=ry.FS.jointState,
        #     frames=[],
        #     type=ry.OT.sos,
        #     scale=[5e-1],
        #     target=q_home,
        # )

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 10, c_tmp, False, 3, 1.5)
        if keyframes is None:
            keyframes = solve_komo_problem(komo, 60, c_tmp, False, 3, 1.5)
        return keyframes
    
    pre_pick, pre_place_pose_obj1 = compute_poses(C, "a1_ur_", "obj1", "goal1")
    _, pre_place_pose_obj2 = compute_poses(C, "a1_ur_", "obj2", "goal2")
    _, pre_place_pose_obj3 = compute_poses(C, "a1_ur_", "obj3", "goal3")
    _, pre_place_pose_obj4 = compute_poses(C, "a1_ur_", "obj4", "goal4")

    return C, [pre_pick, pre_place_pose_obj1, pre_place_pose_obj2, pre_place_pose_obj3, pre_place_pose_obj4]


def make_multi_agent_bin_picking(num_objs=4):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])

        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_two_finger.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0., 0.6, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    C.addFile(robot_path, namePrefix="a2_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0., -0.6, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, 0.7071]
    ).setJoint(ry.JT.rigid)

    # add objs
    positions = np.array([
        [-0., -0.05, 0.1],
        [-0., 0.05, 0.1],
        [-0.1, 0.05, 0.1],
        [0.1, -0.05, 0.1],
        [0., -0.15, 0.1],
        [0.1, -0.15, 0.1],
        [0.1, 0.05, 0.1],
        [-0.1, -0.05, 0.1],
        [-0.1, -0.15, 0.1],
    ])
    goals = np.array([
        [0.5, 0.0, 0.1],
        [-0.5, 0.1, 0.1],
        [0.5, 0.1, 0.1],
        [-0.5, 0.0, 0.1],
        [0.5, -0.1, 0.1],
        [0.5, -0.2, 0.1],
        [-0.5, -0.1, 0.1],
        [-0.6, -0.1, 0.1],
        [-0.5, -0.2, 0.1],
    ])
    colors = np.array([
        [1, 0, 0],
        [0, 1, 0],
        [0, 1, 1],
        [1, 1, 0],
        [1, 1, 1],
        [0, 1, 0.1],
        [1, 0.2, 0],
        [0.3, 1, 1],
        [1, 0.5, 1],
    ])

    for i in range(num_objs):
        pos = positions[i] #+ np.array([0, 0.05, 0]) # TODO test?
        col = colors[i]

        C.addFrame(f"obj{i+1}").setParent(table).setShape(
            ry.ST.box, [0.05, 0.05, 0.025, 0.5]
        ).setRelativePosition(pos).setMass(
            0.1
        ).setColor(col).setContact(1).setJoint(ry.JT.rigid)

        goal_pos = goals[i]
        C.addFrame(f"goal{i+1}").setParent(table).setShape(
            ry.ST.marker, [0.1, 0.005]
        ).setRelativePosition(goal_pos).setContact(
            0
        ).setJoint(ry.JT.rigid)

    wall_height = 0.2
    C.addFrame("bin_floor").setParent(table).setShape(
        ry.ST.box, size=[0.4, 0.4, 0.03]
    ).setContact(1).setRelativePosition(
        [0.0, -0.0, 0.05]
    ).setJoint(ry.JT.rigid)

    C.addFrame("bin_wall_l").setParent(C.getFrame("bin_floor")).setShape(
        ry.ST.box, size=[0.03, 0.4, wall_height, 0.005]
    ).setContact(1).setRelativePosition(
        [-0.2, 0., wall_height/2+0.02]
    ).setJoint(ry.JT.rigid)

    C.addFrame("bin_wall_r").setParent(C.getFrame("bin_floor")).setShape(
        ry.ST.box, size=[0.03, 0.4, wall_height, 0.005]
    ).setContact(1).setRelativePosition(
        [0.2, 0., wall_height/2+0.02]
    ).setJoint(ry.JT.rigid)

    C.addFrame("bin_wall_t").setParent(C.getFrame("bin_floor")).setShape(
        ry.ST.box, size=[0.37, 0.03, wall_height, 0.005]
    ).setContact(1).setRelativePosition(
        [0.0, 0.2, wall_height/2+0.02]
    ).setJoint(ry.JT.rigid)

    C.addFrame("bin_wall_b").setParent(C.getFrame("bin_floor")).setShape(
        ry.ST.box, size=[0.37, 0.03, wall_height, 0.005]
    ).setContact(1).setRelativePosition(
        [0.0, -0.2, wall_height/2+0.02]
    ).setJoint(ry.JT.rigid)

    # C.view(True)

    def compute_poses(C, robot_prefix, box, goal):
        # set everything but the current box to non-contact
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=2, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )
        komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq, [1e1], [-0.0])

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        pre_grasp_offset = 0.3

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + "gripper_center", box])
        komo.addObjective(
            [1],
            ry.FS.positionDiff,
            [robot_prefix + "gripper_center", "bin_floor"],
            ry.OT.sos,
            [1e1, 1e1, 1],
            target=[0, 0, pre_grasp_offset]
        )
        komo.addObjective(
            [1],
            ry.FS.positionDiff,
            [robot_prefix + "gripper_center", "bin_floor"],
            ry.OT.eq,
            [0, 0, 1],
            target=[0, 0, pre_grasp_offset]
        )
        komo.addObjective(
            [1],
            ry.FS.scalarProductZZ,
            [robot_prefix + "gripper_center", "bin_floor"],
            ry.OT.sos,
            [5e1],
            [-1],
        )
        komo.addObjective(
            [1],
            ry.FS.scalarProductXX,
            [robot_prefix + "gripper_center", "bin_floor"],
            ry.OT.sos,
            [1e1],
            [1],
        )

        target_offset = np.array([0, 0, 0, 0, 0, 0, 0], dtype=float)
        target_offset[2] = -0.15
        komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1], target=target_offset)

        # komo.addObjective(
        #     times=[0, -1],
        #     feature=ry.FS.jointState,
        #     frames=[],
        #     type=ry.OT.sos,
        #     scale=[5e-1],
        #     target=q_home,
        # )

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 10, c_tmp, False, 3, 1.5)
        if keyframes is None:
            keyframes = solve_komo_problem(komo, 60, c_tmp, False, 3, 1.5)
        return keyframes
    
    a1_pre_pick, a1_pre_place_pose_left = compute_poses(C, "a1_ur_", "obj1", "goal1")
    _, a1_pre_place_pose_right = compute_poses(C, "a1_ur_", "obj2", "goal2")
    
    a2_pre_pick, a2_pre_place_pose_left = compute_poses(C, "a2_ur_", "obj1", "goal1")
    _, a2_pre_place_pose_right = compute_poses(C, "a2_ur_", "obj2", "goal2")
    
    left_objs = [i for i in range(num_objs) if goals[i][0] > 0]
    right_objs = [i for i in range(num_objs) if goals[i][0] < 0]

    return C, [a1_pre_pick, a1_pre_place_pose_left, a1_pre_place_pose_right], [a2_pre_pick, a2_pre_place_pose_left, a2_pre_place_pose_right], left_objs, right_objs


def make_single_agent_bin_packing_env(compute_multiple_pre_place: bool = False, view: bool = False):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0., 0.6, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    # add obj

    bin_floor = C.addFrame("bin_floor").setParent(table).setShape(
        ry.ST.box, size=[0.4, 0.4, 0.03]
    ).setContact(1).setRelativePosition(
        [0.0, -0.0, 0.05]
    ).setJoint(ry.JT.rigid)

    C.addFrame("bin_wall_l").setParent(C.getFrame("bin_floor")).setShape(
        ry.ST.box, size=[0.03, 0.4, 0.2, 0.005]
    ).setContact(1).setRelativePosition(
        [-0.23, 0., 0.12]
    ).setJoint(ry.JT.rigid)

    C.addFrame("bin_wall_r").setParent(C.getFrame("bin_floor")).setShape(
        ry.ST.box, size=[0.03, 0.4, 0.2, 0.005]
    ).setContact(1).setRelativePosition(
        [0.23, 0., 0.12]
    ).setJoint(ry.JT.rigid)

    C.addFrame("bin_wall_t").setParent(C.getFrame("bin_floor")).setShape(
        ry.ST.box, size=[0.37, 0.03, 0.2, 0.005]
    ).setContact(1).setRelativePosition(
        [0.0, 0.23, 0.12]
    ).setJoint(ry.JT.rigid)

    C.addFrame("bin_wall_b").setParent(C.getFrame("bin_floor")).setShape(
        ry.ST.box, size=[0.37, 0.03, 0.2, 0.005]
    ).setContact(1).setRelativePosition(
        [0.0, -0.23, 0.12]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obj1").setParent(table).setShape(
        ry.ST.box, [0.27, 0.1, 0.1, 0.5]
    ).setRelativePosition([-0.5, -0.05, 0.1]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("obj2").setParent(table).setShape(
        ry.ST.box, [0.1, 0.2, 0.18, 0.5]
    ).setRelativePosition([-0.5, 0.2, 0.15]).setMass(
        0.1
    ).setColor([0, 1, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("obj3").setParent(table).setShape(
        ry.ST.box, [0.27, 0.27, 0.15, 0.5]
    ).setRelativePosition([0.5, 0.2, 0.15]).setMass(
        0.1
    ).setColor([0, 1, 1]).setContact(1).setJoint(ry.JT.rigid)

    # C.addFrame("obj4").setParent(table).setShape(
    #     ry.ST.box, [0.05, 0.05, 0.025, 0.5]
    # ).setRelativePosition([0.1, -0.05, 0.1]).setMass(
    #     0.1
    # ).setColor([1, 1, 0]).setContact(1).setJoint(ry.JT.rigid)

    clearance = 0.01

    C.addFrame("goal1").setParent(bin_floor).setShape(
        ry.ST.marker, [0.1, 0.005]
    ).setRelativePosition([0.2-0.27/2, 0.2-0.1/2, 
                           0.015 + C.getFrame("obj1").getSize()[2]/2 + clearance]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal2").setParent(bin_floor).setShape(
        ry.ST.marker, [0.1, 0.005]
    ).setRelativePosition([-0.2+0.1/2., 0.2-0.2/2,
                           0.015 + C.getFrame("obj2").getSize()[2]/2 + clearance]).setContact( # my change 0.07 -> 0.12
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal3").setParent(bin_floor).setShape(
        ry.ST.marker, [0.1, 0.005]
    ).setRelativePosition([0.2-0.27/2, -0.2+0.27/2,
                           0.015 + C.getFrame("obj3").getSize()[2]/2 + clearance]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    # C.addFrame("goal4").setParent(table).setShape(
    #     ry.ST.marker, [0.1, 0.005]
    # ).setRelativePosition([-0.5, 0., 0.1]).setContact(
    #     0
    # ).setJoint(ry.JT.rigid)

    # C.view(True)

    def compute_poses(C, robot_prefix, box, goal, xy_offset = [0, 0]):
        # set everything but the current box to non-contact
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=2, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )
        komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq, [1e1], [-0.0])

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        pre_grasp_offset = 0.5

        ee_name = "ee_marker"

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + ee_name, box])
        komo.addObjective(
            [1],
            ry.FS.positionDiff,
            [robot_prefix + ee_name, box],
            ry.OT.sos,
            [1e1, 1e1, 1],
            target=[0, 0, pre_grasp_offset]
        )
        komo.addObjective(
            [1],
            ry.FS.scalarProductYZ,
            [robot_prefix + ee_name, box],
            ry.OT.sos,
            [5e1],
        )
        komo.addObjective(
            [1],
            ry.FS.scalarProductZZ,
            [robot_prefix + ee_name, box],
            ry.OT.sos,
            [1e1],
        )

        komo.addObjective(
            [2],
            ry.FS.positionDiff,
            [robot_prefix + ee_name, "bin_floor"],
            ry.OT.sos,
            [1e1, 1e1, 1],
            target=[xy_offset[0], xy_offset[1], pre_grasp_offset]
        )
        komo.addObjective(
            [2],
            ry.FS.positionDiff,
            [robot_prefix + ee_name, "bin_floor"],
            ry.OT.eq,
            [0, 0, 1],
            target=[0, 0, pre_grasp_offset]
        )
        komo.addObjective(
            [2],
            ry.FS.scalarProductYZ,
            [robot_prefix + ee_name, "bin_floor"],
            ry.OT.sos,
            [5e1],
        )
        komo.addObjective(
            [2],
            ry.FS.scalarProductZZ,
            [robot_prefix + ee_name, "bin_floor"],
            ry.OT.sos,
            [1e1],
        )

        # komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

        # komo.addObjective(
        #     times=[0, -1],
        #     feature=ry.FS.jointState,
        #     frames=[],
        #     type=ry.OT.sos,
        #     scale=[5e-1],
        #     target=q_home,
        # )

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 10, c_tmp, False, 3, 1.5)
        if keyframes is None:
            keyframes = solve_komo_problem(komo, 60, c_tmp, False, 3, 1.5)
        return keyframes
    
    pre_pick_type_1, pre_place = compute_poses(C, "a1_ur_", "obj1", "goal1")
    # _, _ = compute_poses(C, "a1_ur_", "obj2", "goal2")
    pre_pick_type_2, _ = compute_poses(C, "a1_ur_", "obj3", "goal3")
    # _, _ = compute_poses(C, "a1_ur_", "obj4", "goal4")

    if compute_multiple_pre_place:
        pre_place = [pre_place]

        for _ in range(10):
            _, additional_pre_place = compute_poses(C, "a1_ur_", "obj1", "goal1", np.random.randn(2) * 0.05)
            pre_place.append(additional_pre_place)

    return C, [pre_pick_type_1, pre_pick_type_2, pre_place]


def make_multi_agent_bin_packing_env(num_objs=3, view: bool = False):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0., 0.6, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)


    C.addFile(robot_path, namePrefix="a2_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0., -0.6, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, 0.7071]
    ).setJoint(ry.JT.rigid)

    # add obj

    bin_floor = C.addFrame("bin_floor").setParent(table).setShape(
        ry.ST.box, size=[0.4, 0.4, 0.03]
    ).setContact(1).setRelativePosition(
        [0.0, -0.0, 0.05]
    ).setJoint(ry.JT.rigid)

    C.addFrame("bin_wall_l").setParent(C.getFrame("bin_floor")).setShape(
        ry.ST.box, size=[0.03, 0.4, 0.2, 0.005]
    ).setContact(1).setRelativePosition(
        [-0.22, 0., 0.12]
    ).setJoint(ry.JT.rigid)

    C.addFrame("bin_wall_r").setParent(C.getFrame("bin_floor")).setShape(
        ry.ST.box, size=[0.03, 0.4, 0.2, 0.005]
    ).setContact(1).setRelativePosition(
        [0.22, 0., 0.12]
    ).setJoint(ry.JT.rigid)

    C.addFrame("bin_wall_t").setParent(C.getFrame("bin_floor")).setShape(
        ry.ST.box, size=[0.37, 0.03, 0.2, 0.005]
    ).setContact(1).setRelativePosition(
        [0.0, 0.22, 0.12]
    ).setJoint(ry.JT.rigid)

    C.addFrame("bin_wall_b").setParent(C.getFrame("bin_floor")).setShape(
        ry.ST.box, size=[0.37, 0.03, 0.2, 0.005]
    ).setContact(1).setRelativePosition(
        [0.0, -0.22, 0.12]
    ).setJoint(ry.JT.rigid)

    C.addFrame("obj1").setParent(table).setShape(
        ry.ST.box, [0.27, 0.1, 0.1, 0.5]
    ).setRelativePosition([-0.5, -0.05, 0.1]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("obj2").setParent(table).setShape(
        ry.ST.box, [0.1, 0.2, 0.18, 0.5]
    ).setRelativePosition([-0.5, 0.2, 0.15]).setMass(
        0.1
    ).setColor([0, 1, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("obj3").setParent(table).setShape(
        ry.ST.box, [0.27, 0.27, 0.15, 0.5]
    ).setRelativePosition([0.5, 0.2, 0.15]).setMass(
        0.1
    ).setColor([0, 1, 1]).setContact(1).setJoint(ry.JT.rigid)

    # C.addFrame("obj4").setParent(table).setShape(
    #     ry.ST.box, [0.05, 0.05, 0.025, 0.5]
    # ).setRelativePosition([0.1, -0.05, 0.1]).setMass(
    #     0.1
    # ).setColor([1, 1, 0]).setContact(1).setJoint(ry.JT.rigid)

    clearance = 0.01

    C.addFrame("goal1").setParent(bin_floor).setShape(
        ry.ST.marker, [0.1, 0.005]
    ).setRelativePosition([0.2-0.27/2, 0.2-0.1/2, 
                           0.015 + C.getFrame("obj1").getSize()[2]/2 + clearance]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal2").setParent(bin_floor).setShape(
        ry.ST.marker, [0.1, 0.005]
    ).setRelativePosition([-0.2+0.1/2., 0.2-0.2/2,
                           0.015 + C.getFrame("obj2").getSize()[2]/2 + clearance]).setContact( # my change 0.07 -> 0.12
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal3").setParent(bin_floor).setShape(
        ry.ST.marker, [0.1, 0.005]
    ).setRelativePosition([0.2-0.27/2, -0.2+0.27/2,
                           0.015 + C.getFrame("obj3").getSize()[2]/2 + clearance]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    # C.addFrame("goal4").setParent(table).setShape(
    #     ry.ST.marker, [0.1, 0.005]
    # ).setRelativePosition([-0.5, 0., 0.1]).setContact(
    #     0
    # ).setJoint(ry.JT.rigid)

    # C.view(True)

    def compute_poses(C, robot_prefix, box, goal):
        # set everything but the current box to non-contact
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=2, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )
        komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq, [1e1], [-0.0])

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        pre_grasp_offset = 0.5

        ee_name = "ee_marker"

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + ee_name, box])
        komo.addObjective(
            [1],
            ry.FS.positionDiff,
            [robot_prefix + ee_name, box],
            ry.OT.sos,
            [1e1, 1e1, 1],
            target=[0, 0, pre_grasp_offset]
        )
        komo.addObjective(
            [1],
            ry.FS.scalarProductYZ,
            [robot_prefix + ee_name, box],
            ry.OT.sos,
            [5e1],
        )
        komo.addObjective(
            [1],
            ry.FS.scalarProductZZ,
            [robot_prefix + ee_name, box],
            ry.OT.sos,
            [1e1],
        )

        komo.addObjective(
            [2],
            ry.FS.positionDiff,
            [robot_prefix + ee_name, "bin_floor"],
            ry.OT.sos,
            [1e1, 1e1, 1],
            target=[0, 0, pre_grasp_offset]
        )
        komo.addObjective(
            [2],
            ry.FS.positionDiff,
            [robot_prefix + ee_name, "bin_floor"],
            ry.OT.eq,
            [0, 0, 1],
            target=[0, 0, pre_grasp_offset]
        )
        komo.addObjective(
            [2],
            ry.FS.scalarProductYZ,
            [robot_prefix + ee_name, "bin_floor"],
            ry.OT.sos,
            [5e1],
        )
        komo.addObjective(
            [2],
            ry.FS.scalarProductZZ,
            [robot_prefix + ee_name, "bin_floor"],
            ry.OT.sos,
            [1e1],
        )

        # komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

        # komo.addObjective(
        #     times=[0, -1],
        #     feature=ry.FS.jointState,
        #     frames=[],
        #     type=ry.OT.sos,
        #     scale=[5e-1],
        #     target=q_home,
        # )

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 10, c_tmp, False, 3, 1.5)
        if keyframes is None:
            keyframes = solve_komo_problem(komo, 60, c_tmp, False, 3, 1.5)
        return keyframes
    
    a1_pre_pick_type_1, a1_pre_place = compute_poses(C, "a1_ur_", "obj1", "goal1")
    # _, _ = compute_poses(C, "a1_ur_", "obj2", "goal2")
    a1_pre_pick_type_2, _ = compute_poses(C, "a1_ur_", "obj3", "goal3")

    a2_pre_pick_type_1, a2_pre_place = compute_poses(C, "a2_ur_", "obj1", "goal1")
    _, _ = compute_poses(C, "a2_ur_", "obj2", "goal2")
    a2_pre_pick_type_2, _ = compute_poses(C, "a2_ur_", "obj3", "goal3")

    # _, _ = compute_poses(C, "a1_ur_", "obj4", "goal4")

    return C, [a1_pre_pick_type_1, a1_pre_pick_type_2, a1_pre_place], [a2_pre_pick_type_1, a2_pre_pick_type_2, a2_pre_place]


def make_single_robot_insert(view: bool = False):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0., 0.6, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)


    # C.addFile(robot_path, namePrefix="a2_").setParent(
    #     C.getFrame("table")
    # ).setRelativePosition([-0., -0.6, 0]).setRelativeQuaternion(
    #     [0.7071, 0, 0, 0.7071]
    # ).setJoint(ry.JT.rigid)

    # add obj

    base = C.addFrame("base_1").setParent(table).setShape(
        ry.ST.box, [0.03, 0.1, 0.03, 0.5]
    ).setRelativePosition([0., -0.0, 0.1]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("base_2").setParent(base).setShape(
        ry.ST.box, [0.03, 0.1, 0.03, 0.5]
    ).setRelativePosition([0., 0.13, 0.]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("base_3").setParent(base).setShape(
        ry.ST.box, [0.03, 0.1, 0.03, 0.5]
    ).setRelativePosition([0., -0.13, 0.]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("base_4").setParent(base).setShape(
        ry.ST.box, [0.03, 0.2, 0.03, 0.5]
    ).setRelativePosition([-0.03, -0.0, 0.]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("base_5").setParent(base).setShape(
        ry.ST.box, [0.03, 0.2, 0.03, 0.5]
    ).setRelativePosition([0.03, -0.0, 0.]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    top = C.addFrame("obj3").setParent(table).setShape(
        ry.ST.box, [0.03, 0.1, 0.03, 0.5]
    ).setRelativePosition([0.5, -0.0, 0.1]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("top_2").setParent(top).setShape(
        ry.ST.box, [0.03, 0.1, 0.03, 0.5]
    ).setRelativePosition([0., 0.13, 0.]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("top_3").setParent(top).setShape(
        ry.ST.box, [0.03, 0.1, 0.03, 0.5]
    ).setRelativePosition([0., -0.13, 0.]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("top_4").setParent(top).setShape(
        ry.ST.box, [0.03, 0.2, 0.03, 0.5]
    ).setRelativePosition([-0.03, -0.0, 0.]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("top_5").setParent(top).setShape(
        ry.ST.box, [0.03, 0.2, 0.03, 0.5]
    ).setRelativePosition([0.03, -0.0, 0.]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)


    C.addFrame("obj1").setParent(table).setShape(
        ry.ST.box, [0.02, 0.02, 0.1, 0.5]
    ).setRelativePosition([-0.5, -0.05, 0.1]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("obj2").setParent(table).setShape(
        ry.ST.box, [0.02, 0.02, 0.1, 0.5]
    ).setRelativePosition([-0.5, 0.2, 0.1]).setMass(
        0.1
    ).setColor([0, 1, 0]).setContact(1).setJoint(ry.JT.rigid)
    
    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.marker, [0.1, 0.05]
    ).setRelativePosition([0., 0.05+0.015, 0.15]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal2").setParent(table).setShape(
        ry.ST.marker, [0.1, 0.05]
    ).setRelativePosition([0., -0.05-0.015, 0.15]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal3").setParent(table).setShape(
        ry.ST.marker, [0.1, 0.05]
    ).setRelativePosition([0., -0.0, 0.17]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    # C.view(True)

    def compute_poses(C, robot_prefix, box, goal):
        # set everything but the current box to non-contact
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=2, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )
        komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq, [1e1], [-0.0])

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        pre_grasp_offset = 0.1

        ee_name = "ee_marker"

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + ee_name, box])
        komo.addObjective(
            [1],
            ry.FS.positionDiff,
            [robot_prefix + ee_name, box],
            ry.OT.sos,
            [1e1, 1e1, 1],
            target=[0, 0, pre_grasp_offset]
        )
        komo.addObjective(
            [1],
            ry.FS.scalarProductYZ,
            [robot_prefix + ee_name, box],
            ry.OT.sos,
            [5e1],
        )
        komo.addObjective(
            [1],
            ry.FS.scalarProductZZ,
            [robot_prefix + ee_name, box],
            ry.OT.sos,
            [1e1],
        )

        komo.addObjective(
            [2],
            ry.FS.positionDiff,
            [box, goal],
            ry.OT.sos,
            [1e1, 1e1, 1],
            target=[0, 0, pre_grasp_offset]
        )
        komo.addObjective(
            [2],
            ry.FS.positionDiff,
            [box, goal],
            ry.OT.eq,
            [0, 0, 1],
            target=[0, 0, pre_grasp_offset]
        )
        komo.addObjective(
            [2],
            ry.FS.scalarProductYZ,
            [robot_prefix + ee_name, goal],
            ry.OT.sos,
            [5e1],
        )
        komo.addObjective(
            [2],
            ry.FS.scalarProductZZ,
            [robot_prefix + ee_name, goal],
            ry.OT.sos,
            [1e1],
        )

        # komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

        # komo.addObjective(
        #     times=[0, -1],
        #     feature=ry.FS.jointState,
        #     frames=[],
        #     type=ry.OT.sos,
        #     scale=[5e-1],
        #     target=q_home,
        # )

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 10, c_tmp, False, 3, 1.5)
        if keyframes is None:
            keyframes = solve_komo_problem(komo, 60, c_tmp, False, 3, 1.5)
        return keyframes
    
    pre_pick_obj_1, pre_place_obj_1 = compute_poses(C, "a1_ur_", "obj1", "goal1")
    pre_pick_obj_2, pre_place_obj_2 = compute_poses(C, "a1_ur_", "obj2", "goal2")
    pre_pick_obj_3, pre_place_obj_3 = compute_poses(C, "a1_ur_", "obj3", "goal3")

    keyframes = (
        (pre_pick_obj_1, pre_place_obj_1),
        (pre_pick_obj_2, pre_place_obj_2),
        (pre_pick_obj_3, pre_place_obj_3)
    )

    return C, keyframes


def make_multi_robot_insert(view: bool = False):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0., 0.6, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, -0.7071]
    ).setJoint(ry.JT.rigid)

    C.addFile(robot_path, namePrefix="a2_").setParent(
        C.getFrame("table")
    ).setRelativePosition([-0., -0.6, 0]).setRelativeQuaternion(
        [0.7071, 0, 0, 0.7071]
    ).setJoint(ry.JT.rigid)

    # add obj

    base = C.addFrame("base_1").setParent(table).setShape(
        ry.ST.box, [0.03, 0.1, 0.03, 0.5]
    ).setRelativePosition([0., -0.0, 0.1]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("base_2").setParent(base).setShape(
        ry.ST.box, [0.03, 0.1, 0.03, 0.5]
    ).setRelativePosition([0., 0.13, 0.]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("base_3").setParent(base).setShape(
        ry.ST.box, [0.03, 0.1, 0.03, 0.5]
    ).setRelativePosition([0., -0.13, 0.]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("base_4").setParent(base).setShape(
        ry.ST.box, [0.03, 0.2, 0.03, 0.5]
    ).setRelativePosition([-0.03, -0.0, 0.]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("base_5").setParent(base).setShape(
        ry.ST.box, [0.03, 0.2, 0.03, 0.5]
    ).setRelativePosition([0.03, -0.0, 0.]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    top = C.addFrame("obj3").setParent(table).setShape(
        ry.ST.box, [0.03, 0.1, 0.03, 0.5]
    ).setRelativePosition([0.5, -0.0, 0.1]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("top_2").setParent(top).setShape(
        ry.ST.box, [0.03, 0.1, 0.03, 0.5]
    ).setRelativePosition([0., 0.13, 0.]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("top_3").setParent(top).setShape(
        ry.ST.box, [0.03, 0.1, 0.03, 0.5]
    ).setRelativePosition([0., -0.13, 0.]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("top_4").setParent(top).setShape(
        ry.ST.box, [0.03, 0.2, 0.03, 0.5]
    ).setRelativePosition([-0.03, -0.0, 0.]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("top_5").setParent(top).setShape(
        ry.ST.box, [0.03, 0.2, 0.03, 0.5]
    ).setRelativePosition([0.03, -0.0, 0.]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)


    C.addFrame("obj1").setParent(table).setShape(
        ry.ST.box, [0.02, 0.02, 0.1, 0.5]
    ).setRelativePosition([-0.5, -0.05, 0.1]).setMass(
        0.1
    ).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    C.addFrame("obj2").setParent(table).setShape(
        ry.ST.box, [0.02, 0.02, 0.1, 0.5]
    ).setRelativePosition([-0.5, 0.2, 0.1]).setMass(
        0.1
    ).setColor([0, 1, 0]).setContact(1).setJoint(ry.JT.rigid)
    
    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.marker, [0.1, 0.05]
    ).setRelativePosition([0., 0.05+0.015, 0.15]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal2").setParent(table).setShape(
        ry.ST.marker, [0.1, 0.05]
    ).setRelativePosition([0., -0.05-0.015, 0.15]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal3").setParent(table).setShape(
        ry.ST.marker, [0.1, 0.05]
    ).setRelativePosition([0., -0.0, 0.17]).setContact(
        0
    ).setJoint(ry.JT.rigid)

    # C.view(True)

    def compute_poses(C, robot_prefix, box, goal):
        # set everything but the current box to non-contact
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        robot_base = robot_prefix + "base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=2, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )
        komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq, [1e1], [-0.0])

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        pre_grasp_offset = 0.1

        ee_name = "ee_marker"

        komo.addModeSwitch([1, 2], ry.SY.stable, [robot_prefix + ee_name, box])
        komo.addObjective(
            [1],
            ry.FS.positionDiff,
            [robot_prefix + ee_name, box],
            ry.OT.sos,
            [1e1, 1e1, 1],
            target=[0, 0, pre_grasp_offset]
        )
        komo.addObjective(
            [1],
            ry.FS.scalarProductYZ,
            [robot_prefix + ee_name, box],
            ry.OT.sos,
            [5e1],
        )
        komo.addObjective(
            [1],
            ry.FS.scalarProductZZ,
            [robot_prefix + ee_name, box],
            ry.OT.sos,
            [1e1],
        )

        komo.addObjective(
            [2],
            ry.FS.positionDiff,
            [box, goal],
            ry.OT.sos,
            [1e1, 1e1, 1],
            target=[0, 0, pre_grasp_offset]
        )
        komo.addObjective(
            [2],
            ry.FS.positionDiff,
            [box, goal],
            ry.OT.eq,
            [0, 0, 1],
            target=[0, 0, pre_grasp_offset]
        )
        komo.addObjective(
            [2],
            ry.FS.scalarProductYZ,
            [robot_prefix + ee_name, goal],
            ry.OT.sos,
            [5e1],
        )
        komo.addObjective(
            [2],
            ry.FS.scalarProductZZ,
            [robot_prefix + ee_name, goal],
            ry.OT.sos,
            [1e1],
        )

        # komo.addObjective([2, -1], ry.FS.poseDiff, [goal, box], ry.OT.eq, [1e1])

        # komo.addObjective(
        #     times=[0, -1],
        #     feature=ry.FS.jointState,
        #     frames=[],
        #     type=ry.OT.sos,
        #     scale=[5e-1],
        #     target=q_home,
        # )

        komo.addObjective(
            times=[3, -1],
            feature=ry.FS.jointState,
            frames=[],
            type=ry.OT.eq,
            scale=[1e0],
            target=q_home,
        )

        keyframes = solve_komo_problem(komo, 10, c_tmp, False, 3, 1.5)
        if keyframes is None:
            keyframes = solve_komo_problem(komo, 60, c_tmp, False, 3, 1.5)
        return keyframes
    
    pre_pick_obj_1, pre_place_obj_1 = compute_poses(C, "a1_ur_", "obj1", "goal1")
    pre_pick_obj_2, pre_place_obj_2 = compute_poses(C, "a2_ur_", "obj2", "goal2")
    pre_pick_obj_3, pre_place_obj_3 = compute_poses(C, "a1_ur_", "obj3", "goal3")

    keyframes = (
        ("a1", pre_pick_obj_1, pre_place_obj_1),
        ("a2", pre_pick_obj_2, pre_place_obj_2),
        ("a1", pre_pick_obj_3, pre_place_obj_3)
    )

    return C, keyframes


def make_multi_agent_pick_and_place(view: bool = False):
    pass


def make_multi_agent_skill_welding_env(num_robots=4, num_pts=4, view: bool = False):
    pass


def make_rai_dual_ur5_env():
    C = ry.Config()

    world = C.addFrame("world")

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)


    C.addFrame("goal1").setShape(
        ry.ST.marker, [0.3, 0.2, 0.1, 0.005]
    ).setPosition([0.4, 0, 0.3]).setColor([0.1, 0.1, 0.1, 0.2]).setContact(0)

    robot_path = os.path.join(
        os.path.dirname(__file__), "../../assets/models/rai/ur5/ur5.g"
        # os.path.dirname(__file__), "../../assets/models/rai/ur5/ur5_spherized.g"
    )

    # Robot 1 at world origin
    C.addFile(robot_path, namePrefix="a1_").setParent(world).setRelativePosition(
        [0, 0, 0]
    ).setRelativeQuaternion([0, 0, 0, 1]).setJoint(ry.JT.rigid)

    # Robot 2 offset by ~88cm in X, rotated 180° around Z to face robot 1
    C.addFile(robot_path, namePrefix="a2_").setParent(world).setRelativePosition(
        [0.881, 0, 0]
    ).setRelativeQuaternion([1, 0, 0, 0]).setJoint(ry.JT.rigid)

    start_config_rai = np.array([0, -.5, 1, .5, -1.57, 0])
    C.setJointState(np.concatenate([start_config_rai, start_config_rai]))

    def compute_go_to_pose(robot_prefix,):
        robot_base = robot_prefix + "base"
        
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=1, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addObjective(
            [1, 1],
            ry.FS.positionDiff,
            [robot_prefix + "ee_marker", "goal1"],
            ry.OT.sos,
            [1e1, 1e1, 1],
        )

        keyframes = solve_komo_problem(komo, 50, c_tmp, False, 3, -1.5)
        return keyframes

    r1_pose = compute_go_to_pose("a1_ur_")
    r2_pose = compute_go_to_pose("a2_ur_")

    # print(r1_pose)
    # print(r2_pose)

    return C, [r1_pose, r2_pose]


def make_rai_quad_ur5_env():
    C = ry.Config()

    world = C.addFrame("world")

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)


    C.addFrame("goal1").setShape(
        ry.ST.marker, [0.05]
    ).setPosition([0., 0, 0.3]).setColor([0.1, 0.1, 0.1, 0.2]).setContact(0)

    robot_path = os.path.join(
        os.path.dirname(__file__), "../../assets/models/rai/ur5/ur5.g"
        # os.path.dirname(__file__), "../../assets/models/rai/ur5/ur5_spherized.g"
    )

    # Robot 1 at world origin
    C.addFile(robot_path, namePrefix="a1_").setParent(world).setRelativePosition(
        [0.36, -0.36, 0]
    ).setRelativeQuaternion([1, 0, 0, 0]).setJoint(ry.JT.rigid)

    # Robot 2 offset by ~88cm in X, rotated 180° around Z to face robot 1
    C.addFile(robot_path, namePrefix="a2_").setParent(world).setRelativePosition(
        [-0.36, -0.36, 0]
    ).setRelativeQuaternion([0, 0, 0, 1]).setJoint(ry.JT.rigid)

    C.addFile(robot_path, namePrefix="a3_").setParent(world).setRelativePosition(
        [0.36, 0.36, 0]
    ).setRelativeQuaternion([1, 0, 0, 0]).setJoint(ry.JT.rigid)

    # Robot 2 offset by ~88cm in X, rotated 180° around Z to face robot 1
    C.addFile(robot_path, namePrefix="a4_").setParent(world).setRelativePosition(
        [-0.36, 0.36, 0]
    ).setRelativeQuaternion([0, 0, 0, 1]).setJoint(ry.JT.rigid)

    start_config_rai = np.array([0, -.5, 1, .5, -1.57, 0])
    C.setJointState(np.concatenate([start_config_rai, start_config_rai, start_config_rai, start_config_rai]))

    def compute_go_to_pose(robot_prefix,):
        robot_base = robot_prefix + "base"
        
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)

        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))

        q_home = c_tmp.getJointState()

        komo = ry.KOMO(
            c_tmp, phases=1, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )

        komo.addControlObjective([], 0, 1e-1)
        # komo.addControlObjective([], 1, 1e-1)
        # komo.addControlObjective([], 2, 1e-1)

        komo.addObjective(
            [1, 1],
            ry.FS.positionDiff,
            [robot_prefix + "ee_marker", "goal1"],
            ry.OT.sos,
            [1e1, 1e1, 1],
        )

        keyframes = solve_komo_problem(komo, 50, c_tmp, False, 3, -1.5)
        print(repr(keyframes))
        return keyframes

    r1_pose = compute_go_to_pose("a1_ur_")
    r2_pose = compute_go_to_pose("a2_ur_")
    r3_pose = compute_go_to_pose("a3_ur_")
    r4_pose = compute_go_to_pose("a4_ur_")

    # print(r1_pose)
    # print(r2_pose)

    return C, [r1_pose, r2_pose, r3_pose, r4_pose]


def make_stochastic_switch_env(agents_can_rotate=None, view=False):
    C = make_table_with_walls(4, 4)
    table = C.getFrame("table")

    pre_agent_1_frame = (
        C.addFrame("pre_agent_1_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
        ry.ST.cylinder, size=[0.06, 0.15]
    ).setColor([1, 0.5, 0]).setContact(1).setJoint(
        ry.JT.transXY, limits=np.array([-2, 2, -2, 2])
    ).setJointState([-1.0, 0.0])

    pre_agent_2_frame = (
        C.addFrame("pre_agent_2_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
        ry.ST.cylinder, size=[0.06, 0.15]
    ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
        ry.JT.transXY, limits=np.array([-2, 2, -2, 2])
    ).setJointState([1.0, 0.0])
    # ).setJointState([0.0, 1.0]) # TODO (made inactive robot distance shorter..)

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.cylinder, size=[0.06, 0.16]
    ).setColor([1, 0.5, 0, 0.3]).setContact(0).setRelativePosition([1.0, 0.0, 0.07])

    C.addFrame("goal2").setParent(table).setShape(
        ry.ST.cylinder, size=[0.06, 0.16]
    ).setColor([0.5, 0.5, 0, 0.2]).setContact(0).setRelativePosition([-1.0, 0.0, 0.07])

    return C


def make_shared_point_env(view: bool = False):
    C = make_table_with_walls(4, 4)
    table = C.getFrame("table")

    pre_agent_1_frame = (
        C.addFrame("pre_agent_1_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
        ry.ST.cylinder, size=[0.06, 0.15]
    ).setColor([1, 0.5, 0]).setContact(1).setJoint(
        ry.JT.transXY, limits=np.array([-2, 2, -2, 2])
    ).setJointState([-1.0, 0.0])

    pre_agent_2_frame = (
        C.addFrame("pre_agent_2_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([0.5, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
        ry.ST.cylinder, size=[0.06, 0.15]
    ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
        ry.JT.transXY, limits=np.array([-2, 2, -2, 2])
    ).setJointState([1.0, 0.0])

    # The single shared point both robots must visit (table center).
    C.addFrame("shared_point").setParent(table).setShape(
        ry.ST.cylinder, size=[0.06, 0.16]
    ).setColor([0.2, 0.6, 1.0, 0.3]).setContact(0).setRelativePosition([0.0, 0.0, 0.07])

    # Transparent cylinders to mark the initial positions
    C.addFrame("a1_start").setParent(table).setShape(
        ry.ST.cylinder, size=[0.06, 0.16]
    ).setColor([1, 0.5, 0, 0.3]).setContact(0).setRelativePosition([-1.0, 0.0, 0.07])

    C.addFrame("a2_start").setParent(table).setShape(
        ry.ST.cylinder, size=[0.06, 0.16]
    ).setColor([0.5, 0.5, 0, 0.2]).setContact(0).setRelativePosition([1.0, 0.0, 0.07])

    if view:
        C.view(True)

    return C


def make_stochastic_switch_pick_place_env(view: bool = False):
    C = make_table_with_walls(4, 4)
    table = C.getFrame("table")

    pre_agent_1_frame = (
        C.addFrame("pre_agent_1_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
        ry.ST.cylinder, size=[0.06, 0.15]
    ).setColor([1, 0.5, 0]).setContact(1).setJoint(
        ry.JT.transXYPhi, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
    ).setJointState([-1.0, 0.0, 0.0])

    pre_agent_2_frame = (
        C.addFrame("pre_agent_2_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
        ry.ST.cylinder, size=[0.06, 0.15]
    ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
        ry.JT.transXYPhi, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
    ).setJointState([1.0, 1.0, 0.0])

    C.addFrame("obj1").setParent(table).setShape(
        ry.ST.box, size=[0.1, 0.1, 0.06, 0.005]
    ).setColor([0.2, 0.8, 0.2, 1]).setContact(1).setRelativePosition(
        [-1.0, -1.0, 0.07]
    ).setJoint(ry.JT.rigid)

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.cylinder, size=[0.06, 0.16]
    ).setColor([1, 0.5, 0, 0.3]).setContact(0).setRelativePosition([1.0, 0.0, 0.07])

    C.addFrame("goal1_return").setParent(table).setShape(
        ry.ST.cylinder, size=[0.06, 0.16]
    ).setColor([1, 0.5, 0, 0.15]).setContact(0).setRelativePosition([-1.0, 0.0, 0.07])

    C.addFrame("goal_obj1").setParent(table).setShape(
        ry.ST.box, size=[0.1, 0.1, 0.06, 0.005]
    ).setColor([0.2, 0.8, 0.2, 0.3]).setContact(0).setRelativePosition([1.0, 1.0, 0.07])

    if view:
        C.view(True)

    komo = ry.KOMO(C, phases=4, slicesPerPhase=1, kOrder=1, enableCollisions=True)
    komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [0.1])
    komo.addControlObjective([], 0, 1e-1)

    # Phase 1: a2 picks obj1
    komo.addModeSwitch([1, 2], ry.SY.stable, ["a2", "obj1"])
    komo.addObjective([1, 2], ry.FS.distance, ["a2", "obj1"], ry.OT.eq, [1e1])

    # Phase 2: a2 places obj1 at goal_obj1
    komo.addModeSwitch([2, -1], ry.SY.stable, ["table", "obj1"])
    komo.addObjective([2, -1], ry.FS.poseDiff, ["obj1", "goal_obj1"], ry.OT.eq, [1e1])

    # Phase 3: a1 is at goal1
    komo.addObjective([3], ry.FS.positionDiff, ["a1", "goal1"], ry.OT.eq, [1e1])

    # Phase 4: a1 returns to goal1_return
    komo.addObjective([4], ry.FS.positionDiff, ["a1", "goal1_return"], ry.OT.eq, [1e1])
    
    keyframes = solve_komo_problem(komo, 100, C, view, 4, -2.0, 0.01, 0.001)

    if view:
        komo.view(True, "IK solution")

    return C, keyframes


def make_dep_deterministic_skill_mid_switch_env(view: bool = False):
    C = make_table_with_walls(4, 4)
    table = C.getFrame("table")

    agent_names = ["a1", "a2", "a3"]
    colors = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    starts = [
        [-1.5, 0.0], # a1 (skill corridor y=0)
        [0.0, 1.5], # a2 (skill corridor x=0)
        [1.5, 1.5], # a3 (geometric dodger)
    ]

    for i, name in enumerate(agent_names):
        pre_frame = (
            C.addFrame(f"pre_{name}_frame")
            .setParent(table)
            .setPosition(table.getPosition() + [0, 0, 0.07])
            .setShape(ry.ST.marker, size=[0.05])
            .setContact(0)
            .setJoint(ry.JT.rigid)
        )
        C.addFrame(name).setParent(pre_frame).setShape(
            ry.ST.cylinder, size=[0.06, 0.15]
        ).setColor(colors[i]).setContact(1).setJoint(
            ry.JT.transXY, limits=np.array([-2, 2, -2, 2])
        ).setJointState(starts[i])

    goals = {
        "goal_a1": [1.5, 0.0], # a1 skill end
        "goal_a2_pre": [0.0, 0.8], # a2 approach / skill initiation
        "goal_a2": [0.0, -1.2], # a2 skill end
        "goal_a3": [1.0, -0.2], # a3 geometric goal
    }
    goal_colors = {
        "goal_a1": [1, 0, 0, 0.3],
        "goal_a2_pre": [0, 1, 0, 0.15],
        "goal_a2": [0, 1, 0, 0.3],
        "goal_a3": [0, 0, 1, 0.3],
    }
    for name, pos in goals.items():
        C.addFrame(name).setParent(table).setShape(
            ry.ST.cylinder, size=[0.06, 0.16]
        ).setColor(goal_colors[name]).setContact(0).setRelativePosition(
            [pos[0], pos[1], 0.07]
        )

    # Static obstacle on a3's diagonal, >0.5 clearance to both skill corridors
    C.addFrame("obs1").setParent(table).setPosition(
        table.getPosition() + [-0.9, 0.9, 0.07]
    ).setShape(ry.ST.box, size=[0.4, 0.4, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    if view:
        C.view(True)

    return C


def make_stochastic_bimodal_switch_env(view: bool = False, is_reconverging: bool = False):
    C = make_table_with_walls(4, 4)
    table = C.getFrame("table")

    pre_agent_1_frame = (
        C.addFrame("pre_agent_1_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
        ry.ST.cylinder, size=[0.06, 0.15]
    ).setColor([1, 0.5, 0]).setContact(1).setJoint(
        ry.JT.transXY, limits=np.array([-2, 2, -2, 2])
    ).setJointState([-1.0, 0.0])

    pre_agent_2_frame = (
        C.addFrame("pre_agent_2_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
        ry.ST.cylinder, size=[0.06, 0.15]
    ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
        ry.JT.transXY, limits=np.array([-2, 2, -2, 2])
    ).setJointState([1.0, 0.0])

    if is_reconverging:
        C.addFrame("goal1").setParent(table).setShape(
            ry.ST.cylinder, size=[0.06, 0.16]
        ).setColor([1, 0.5, 0, 0.3]).setContact(0).setRelativePosition([1.0, 0.0, 0.07])
    else:
        C.addFrame("goal1_up").setParent(table).setShape(
            ry.ST.cylinder, size=[0.06, 0.16]
        ).setColor([1, 0.5, 0, 0.3]).setContact(0).setRelativePosition([1.0, 0.5, 0.07])

        C.addFrame("goal1_down").setParent(table).setShape(
            ry.ST.cylinder, size=[0.06, 0.16]
        ).setColor([1, 0.5, 0, 0.3]).setContact(0).setRelativePosition([1.0, -0.5, 0.07])

    C.addFrame("goal2").setParent(table).setShape(
        ry.ST.cylinder, size=[0.06, 0.16]
    ).setColor([0.5, 0.5, 0, 0.2]).setContact(0).setRelativePosition([-1.0, 0.0, 0.07])


    if view:
        C.view(True)

    return C


def make_square_island_env(corridor_width: float = 0.8, view: bool = False):
    C = make_table_with_walls(4, 4)
    table = C.getFrame("table")

    # Make passage width adjustable
    table_half_width = 2.0
    obstacle_half_width = table_half_width - corridor_width
    obstacle_size = 2.0 * obstacle_half_width
    corridor_center = table_half_width - corridor_width / 2.0
    

    # Central massive square obstacle
    C.addFrame("island").setParent(table).setPosition(
        table.getPosition() + [0.0, 0.0, 0.07]
    ).setShape(ry.ST.box, size=[obstacle_size, obstacle_size, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    pre_agent_1_frame = (
        C.addFrame("pre_agent_1_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    # a1 starts on the Right (X = corridor_center)
    C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
        ry.ST.cylinder, size=[0.06, 0.15]
    ).setColor([1, 0.5, 0]).setContact(1).setJoint(
        ry.JT.transXY, limits=np.array([-2, 2, -2, 2])
    ).setJointState([corridor_center, 0.0])

    pre_agent_2_frame = (
        C.addFrame("pre_agent_2_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    # a2 starts on the Left (X = -corridor_center)
    C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
        ry.ST.cylinder, size=[0.06, 0.15]
    ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
        ry.JT.transXY, limits=np.array([-2, 2, -2, 2])
    ).setJointState([-corridor_center, 0.0])

    # Goals
    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.cylinder, size=[0.06, 0.16]
    ).setColor([1, 0.5, 0, 0.3]).setContact(0).setRelativePosition([-corridor_center, 0.0, 0.07])

    C.addFrame("goal2").setParent(table).setShape(
        ry.ST.cylinder, size=[0.06, 0.16]
    ).setColor([0.5, 0.5, 0, 0.2]).setContact(0).setRelativePosition([corridor_center, 0.0, 0.07])

    if view:
        C.view(True)

    return C


def make_rectangle_island_env(view: bool = False):
    C = make_table_with_walls(4, 4)
    table = C.getFrame("table")

    # Central massive rectangular obstacle
    C.addFrame("island").setParent(table).setPosition(
        table.getPosition() + [0.0, 0.3, 0.07]
    ).setShape(ry.ST.box, size=[2.4, 1.8, 0.06, 0.005]).setContact(1).setColor(
        [0, 0, 0]
    ).setJoint(ry.JT.rigid)

    pre_agent_1_frame = (
        C.addFrame("pre_agent_1_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    # a1 starts on the Right (X = 1.5)
    C.addFrame("a1").setParent(pre_agent_1_frame).setShape(
        ry.ST.cylinder, size=[0.06, 0.15]
    ).setColor([1, 0.5, 0]).setContact(1).setJoint(
        ry.JT.transXY, limits=np.array([-2, 2, -2, 2])
    ).setJointState([1.6, 0.0])

    pre_agent_2_frame = (
        C.addFrame("pre_agent_2_frame")
        .setParent(table)
        .setPosition(table.getPosition() + [0.0, 0.0, 0.07])
        .setShape(ry.ST.marker, size=[0.05])
        .setColor([1, 0.5, 0])
        .setContact(0)
        .setJoint(ry.JT.rigid)
    )

    # a2 starts on the Left (X = -1.5)
    C.addFrame("a2").setParent(pre_agent_2_frame).setShape(
        ry.ST.cylinder, size=[0.06, 0.15]
    ).setColor([0.5, 0.5, 0]).setContact(1).setJoint(
        ry.JT.transXY, limits=np.array([-2, 2, -2, 2])
    ).setJointState([-1.6, 0.0])

    # Goals
    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.cylinder, size=[0.06, 0.16]
    ).setColor([1, 0.5, 0, 0.3]).setContact(0).setRelativePosition([-1.6, 0.0, 0.07])

    C.addFrame("goal2").setParent(table).setShape(
        ry.ST.cylinder, size=[0.06, 0.16]
    ).setColor([0.5, 0.5, 0, 0.2]).setContact(0).setRelativePosition([1.6, 0.0, 0.07])

    # Start poses for the return trips
    C.addFrame("goal1_return").setParent(table).setShape(
        ry.ST.cylinder, size=[0.06, 0.16]
    ).setColor([1, 0.5, 0, 0.15]).setContact(0).setRelativePosition([1.6, 0.0, 0.07])

    C.addFrame("goal2_return").setParent(table).setShape(
        ry.ST.cylinder, size=[0.06, 0.16]
    ).setColor([0.5, 0.5, 0, 0.1]).setContact(0).setRelativePosition([-1.6, 0.0, 0.07])

    if view:
        C.view(True)

    return C


def make_stochastic_horizontal_transport_env(view: bool = False):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2, 3, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    robot_path = os.path.join(
        os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_vacuum.g"
    )

    C.addFile(robot_path, namePrefix="a1_").setParent(table).setRelativePosition(
        [-0.75, 0, 0.03]
    ).setRelativeQuaternion([1, 0, 0, 0]).setJoint(ry.JT.rigid)

    C.addFile(robot_path, namePrefix="a2_").setParent(table).setRelativePosition(
        [+0.75, 0, 0.03]
    ).setRelativeQuaternion([0, 0, 0, 1]).setJoint(ry.JT.rigid)

    # Attach parcel to a1's EE
    C.addFrame("parcel").setParent(C.getFrame("a1_ur_vacuum")).setShape(
        ry.ST.box, size=[0.2, 0.4, 0.2, 0.005]
    ).setColor([1, 0.5, 0, 1]).setContact(1).setRelativePosition(
        [0.1, 0.0, 0.0]
    ).setJoint(ry.JT.rigid)

    C.addFrame("r1_start").setPosition([-0.4, -0.6, 0.6]).setShape(ry.ST.marker, [0.1]).setColor([1,0,0]).setContact(0)
    C.addFrame("r1_target").setPosition([-0.4, 0.6, 0.6]).setShape(ry.ST.marker, [0.1]).setColor([1,0,0]).setContact(0)
    
    C.addFrame("r2_start").setPosition([0.4, 0.6, 0.4]).setShape(ry.ST.marker, [0.1]).setColor([0,1,0]).setContact(0)
    C.addFrame("r2_target").setPosition([0.4, -0.6, 0.4]).setShape(ry.ST.marker, [0.1]).setColor([0,1,0]).setContact(0)

    def compute_ik(robot_prefix, target_frame):
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)
        robot_base = robot_prefix + "ur_base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))
        
        komo = ry.KOMO(c_tmp, phases=1, slicesPerPhase=1, kOrder=0, enableCollisions=False)
        komo.addObjective([], ry.FS.positionDiff, [robot_prefix + "ur_vacuum", target_frame], ry.OT.eq, [1e1])
        komo.addObjective([], ry.FS.vectorX, [robot_prefix + "ur_vacuum"], ry.OT.eq, [1e1], [0, 0, -1])
        
        nlp = ry.NLP_Solver(komo.nlp(), 0)
        nlp.solve()
        return komo.getPath()[0]

    try:
        r1_q = compute_ik("a1_", "r1_start")
        r2_q = compute_ik("a2_", "r2_start")
        C.setJointState(np.concatenate([r1_q, r2_q]))

        r1_t = compute_ik("a1_", "r1_target")
        r2_t = compute_ik("a2_", "r2_target")
    except Exception as e:
        print(f"IK failed: {e}")
        r1_t, r2_t = None, None

    if view:
        C.view(True)

    return C, r1_t, r2_t


def make_stochastic_grasping_env(view: bool = False):
    from scipy.spatial.transform import Rotation as R

    def get_quat(z_vec, x_vec):
        z_vec = np.array(z_vec)
        x_vec = np.array(x_vec)
        y_vec = np.cross(z_vec, x_vec)
        rot_mat = np.column_stack((x_vec, y_vec, z_vec))
        quat = R.from_matrix(rot_mat).as_quat()
        return [quat[3], quat[0], quat[1], quat[2]]

    C = ry.Config()
    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0.0, 0.2])
        .setShape(ry.ST.box, size=[3.0, 3.0, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    robot_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/ur10/ur10_two_finger.g")

    C.addFile(robot_path, namePrefix="a1_").setParent(table).setRelativePosition(
        [0.0, 0.6, 0.05]
    ).setRelativeQuaternion([0.7071, 0, 0, -0.7071]).setJoint(ry.JT.rigid)

    # Object
    C.addFrame("obj1").setParent(table).setRelativePosition(
        [-0.2, -0.1, 0.4]
    ).setShape(ry.ST.box, size=[0.05, 0.05, 0.05, 0.01]).setColor([1, 0, 0]).setContact(1).setJoint(ry.JT.rigid)

    # Bin
    bin_floor = C.addFrame("bin_floor").setParent(table).setShape(
        ry.ST.box, size=[0.4, 0.4, 0.03]
    ).setContact(1).setRelativePosition(
        [0.6, 0.6, 0.05]
    ).setJoint(ry.JT.rigid)
    for name, size, rel_pos in [
        ("bin_wall_l", [0.03, 0.4, 0.2, 0.005], [-0.2, 0.0, 0.12]),
        ("bin_wall_r", [0.03, 0.4, 0.2, 0.005], [0.2, 0.0, 0.12]),
        ("bin_wall_t", [0.37, 0.03, 0.2, 0.005], [0.0, 0.2, 0.12]),
        ("bin_wall_b", [0.37, 0.03, 0.2, 0.005], [0.0, -0.2, 0.12]),
    ]:
        C.addFrame(name).setParent(bin_floor).setShape(
            ry.ST.box, size=size
        ).setContact(1).setRelativePosition(rel_pos).setJoint(ry.JT.rigid)

    C.addFrame("goal_preplace").setParent(bin_floor).setRelativePosition(
        [0.0, 0.0, 0.4]
    ).setShape(ry.ST.marker, size=[0.1]).setColor([0, 1, 0, 0.5]).setContact(0)
    C.addFrame("goal_place").setParent(bin_floor).setRelativePosition(
        [0.0, 0.0, 0.05]
    ).setShape(ry.ST.marker, size=[0.1]).setColor([0, 0, 1, 0.5]).setContact(0)

    # Markers on obj1
    C.addFrame("prepick_target").setParent(C.getFrame("obj1")).setRelativePosition(
        [0, 0, 0.25]
    ).setRelativeQuaternion(get_quat([0, 0, -1], [1, 0, 0])).setShape(
        ry.ST.marker, size=[0.1]
    ).setContact(0)
    C.addFrame("grasp_target").setParent(C.getFrame("obj1")).setShape(
        ry.ST.marker, size=[0.1]
    ).setContact(0)

    def compute_pick_and_place(C, rel_pos, rel_quat):
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)
        c_tmp.getFrame("grasp_target").setRelativePosition(rel_pos)
        c_tmp.getFrame("grasp_target").setRelativeQuaternion(rel_quat)
        # the obj1-gripper contact IS the grasp: exclude obj1 from the collision objective
        c_tmp.getFrame("obj1").setContact(0)

        komo = ry.KOMO(
            c_tmp, phases=3, slicesPerPhase=1, kOrder=1, enableCollisions=True
        )
        komo.addObjective(
            [], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0]
        )
        komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq, [1e1], [-0.0])
        komo.addControlObjective([], 0, 1e-1)

        # Phase 1: shared top-down pre-pick hover above the object
        komo.addObjective(
            [1], ry.FS.poseDiff, ["a1_ur_gripper_center", "prepick_target"], ry.OT.eq, [1e1]
        )
        # Phase 2: gripper at the grasp pose; obj1 then moves with the gripper
        komo.addModeSwitch([2, 3], ry.SY.stable, ["a1_ur_gripper_center", "obj1"])
        komo.addObjective(
            [2], ry.FS.poseDiff, ["a1_ur_gripper_center", "grasp_target"], ry.OT.eq, [1e1]
        )
        # Phase 3: fixed pre-place EE pose above the bin, identical for every
        # grasp outcome: gripper pointing down and aligned with the bin
        komo.addObjective(
            [3, -1], ry.FS.positionDiff, ["a1_ur_gripper_center", "goal_preplace"], ry.OT.eq, [1e1]
        )
        komo.addObjective(
            [3, -1], ry.FS.scalarProductZZ, ["a1_ur_gripper_center", "goal_preplace"], ry.OT.eq, [1e1], [-1]
        )
        komo.addObjective(
            [3, -1], ry.FS.scalarProductXX, ["a1_ur_gripper_center", "goal_preplace"], ry.OT.eq, [1e1], [1]
        )

        # 30 attempts
        return solve_komo_problem(komo, 30, c_tmp, False)

    # Idea: a learned pick policy could snap the object into any of these grasp poses
    grasp_poses = [
        ([0, 0, 0.05], get_quat([0, 0, -1], [1, 0, 0])),  # top
        ([0, 0, 0.05], get_quat([0, 0, -1], [0, 1, 0])),  # top, wrist +90deg
        ([-0.05, 0, 0], get_quat([1, 0, 0], [0, 0, 1])),  # side -x
        ([0.05, 0, 0], get_quat([-1, 0, 0], [0, 0, 1])),  # side +x
        ([0, -0.05, 0], get_quat([0, 1, 0], [0, 0, 1])),  # side -y
        ([0, 0.05, 0], get_quat([0, -1, 0], [0, 0, 1])),  # side +y
    ]

    outcomes = [compute_pick_and_place(C, pos, quat) for pos, quat in grasp_poses]
    valid = [k for k in outcomes if k is not None]

    if len(valid) == 0:
        raise RuntimeError("make_stochastic_grasping_env: keyframe KOMO failed")
    if len(valid) < len(grasp_poses):
        print(
            f"[make_stochastic_grasping_env] only {len(valid)}/{len(grasp_poses)} grasp outcomes feasible"
        )

    if view:
        C.view(True)

    gt = C.getFrame("grasp_target")
    grasp_pose_outcomes = []
    standoff_pose_outcomes = []
    for (rel_pos, rel_quat), k in zip(grasp_poses, outcomes):
        if k is None:
            continue
        gt.setRelativePosition(rel_pos)
        gt.setRelativeQuaternion(rel_quat)
        pose = np.array(gt.getPose())  # (7,) world [x y z, qw qx qy qz]
        z_axis = R.from_quat([pose[4], pose[5], pose[6], pose[3]]).as_matrix()[:, 2]
        standoff = pose.copy()
        standoff[:3] -= 0.05 * z_axis
        grasp_pose_outcomes.append(pose)
        standoff_pose_outcomes.append(standoff)

    keyframes = {
        "prepick": valid[0][0],
        "carry_outcomes": [k[1] for k in valid],
        "grasp_pose_outcomes": grasp_pose_outcomes,
        "standoff_pose_outcomes": standoff_pose_outcomes,
        "preplace": valid[0][2],
    }

    return C, keyframes
