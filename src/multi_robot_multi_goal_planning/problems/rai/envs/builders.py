from multi_robot_multi_goal_planning.assets import ASSET_ROOT
from multi_robot_multi_goal_planning.problems.rai.config import get_robot_joints, solve_komo_problem
import robotic as ry
import numpy as np
import argparse

from typing import Dict, List, Optional

import os.path
from pathlib import Path
import random
import json

# make everything predictable
# np.random.seed(2)
# random.seed(2)


def make_affine_pick_place_env(kind="rail", num_robots=3, corridor_width=.24, objects_per_robot=4,
                              rail_length=None, compact=False, corridor_shape='rectangle',
                              skip_ik: bool = False):
    """UR5 pick/place: shared floor rail or a marked mobile-base operating lane.

    The lane is an operational restriction, not a wall: the arm may reach over
    its markings. Coordinates are world XY, so the oblique lane is genuinely
    coupled. Rail clearance is independent of arm/object collision checking.
    Deterministic IK does not consume the planner/scene global random stream.
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    if kind not in ("rail", "corridor") or num_robots < 1 or objects_per_robot not in (1,2,3,4):
        raise ValueError("Expected rail/corridor and positive robot count")
    if kind == "corridor":
        num_robots = 1
    C = ry.Config()
    C.addFrame('world')
    angle = .45 if kind == "corridor" else 0.
    rotation = Rotation.from_euler('z', angle)
    quat = np.roll(rotation.as_quat(), 1)
    def point(x, y, z):
        return rotation.apply([x, y, z])
    centers = (np.arange(num_robots)-(num_robots-1)/2)*(.64 if compact else .9)
    length = (num_robots-1)*.9+1.8 if kind == 'rail' else 3.2
    if rail_length is not None:
        if kind!='rail':raise ValueError('rail_length requires rail')
        length=float(rail_length)
    if corridor_shape not in ('rectangle','tapered'):raise ValueError(corridor_shape)
    taper=.07 if corridor_shape=='tapered' else 0.
    C.addFrame('floor').setShape(ry.ST.box, [12,12,.04]).setPosition([0,0,-.02]).setColor([.88,.88,.86]).setContact(1)
    table = C.addFrame('table').setShape(ry.ST.box,[length+.7,.75,.08]).setPosition(point(0,.85,.42)).setQuaternion(quat).setColor([.60,.48,.33]).setContact(1)
    for x in (-length/2, length/2):
        for y in (.57,1.1):
            C.addFrame(f'bench_leg_{x}_{y}').setShape(ry.ST.box,[.07,.07,.38]).setPosition(point(x,y,.19)).setQuaternion(quat).setColor([.3,.3,.32]).setContact(1)
    if kind == 'rail':
        for y in (-.13,.13):
            C.addFrame(f'rail_{y}').setShape(ry.ST.box,[length,.045,.06]).setPosition([0,y,.03]).setColor([.35,.37,.4]).setContact(0)
    else:
        # These markings delimit the permissible base CENTER, not its footprint.
        for name,extra,thickness,color in [('center',0.,.018,[.95,.68,.05]),('footprint',.28,.025,[.95,.85,.3])]:
            for sign in (-1,1):
                y=sign*(corridor_width/2+extra)
                line_rotation=rotation*Rotation.from_euler('z',np.arctan(-sign*taper))
                C.addFrame(f'lane_{name}_boundary_{y}').setShape(ry.ST.box,[length*np.sqrt(1+taper*taper),thickness,.004]).setPosition(point(0,y,.003)).setQuaternion(np.roll(line_rotation.as_quat(),1)).setColor(color).setContact(0)
    model = ASSET_ROOT / 'models/rai/ur5_vamp/ur5_vamp.g'
    robots=[]
    for i, center in enumerate(centers):
        robot=f'a{i+1}_';robots.append(robot)
        base=C.addFrame(robot+'carriage','world')
        if kind=='rail':
            base.setJoint(ry.JT.transX, limits=[-length/2+.25,length/2-.25]).setJointState([center])
        else:
            base.setJoint(ry.JT.transXYPhi,limits=[-2.,2.,-2.,2.,-np.pi,np.pi]).setJointState([*point(-.95,0,0)[:2],angle])
        C.addFrame(robot+'deck',base.name).setShape(ry.ST.box,[.48,.42,.16]).setRelativePosition([0,0,.1]).setColor([.22,.25,.3]).setContact(1)
        if kind=='corridor':
            for x in (-.16,.16):
                for y in (-.23,.23):
                    C.addFrame(f'{robot}wheel_{x}_{y}',base.name).setShape(ry.ST.cylinder,[.055,.09]).setRelativePosition([x,y,.09]).setRelativeQuaternion([.70710678,.70710678,0,0]).setColor([.12,.12,.13]).setContact(0)
        C.addFile(str(model),namePrefix=robot).setParent(base).setRelativePosition([0,0,.19]).setJoint(ry.JT.rigid)
    home=C.getJointState().copy()
    keyframes=[]
    rng=np.random.default_rng(421)
    # All manipulation goals use a fixed vertical grasp; place therefore has
    # the same grasp transform and is independent of the preceding IK draw.
    for i, robot in enumerate(robots):
        names=get_robot_joints(C,robot)
        for j in range(objects_per_robot):
            x0=centers[i]-.42+.14*(j//2)
            x1=centers[i]+.28+.12*(j//2)
            if compact:
                x0=centers[i]-.24+.11*(j//2)
                x1=centers[i]+.12+.11*(j//2)
            if kind=='corridor':x0,x1=(-1.05+.14*(j//2),.95+.14*(j//2))
            y=.55+.10*(j%2)
            obj=f'obj{i}_{j}';goal=f'goal{i}_{j}'
            C.addFrame(obj,'table').setShape(ry.ST.box,[.055,.055,.06]).setPosition(point(x0,y,.49)).setQuaternion(quat).setColor([[.85,.3,.2],[.2,.65,.8]][j%2]).setContact(1).setMass(.1).setJoint(ry.JT.rigid)
            C.addFrame(goal).setShape(ry.ST.box,[.065,.065,.004]).setPosition(point(x1,y,.462)).setQuaternion(quat).setColor([.25,.65,.3,.5]).setContact(0)
            if skip_ik:
                continue
            qs=[]
            for endpoint,x in enumerate((x0,x1)):
                C.setJointState(home)
                base_x=centers[i]+(-.22 if endpoint==0 else .22) if compact else x
                base_q=[base_x] if kind=='rail' else [*point(base_x,0,0)[:2],angle]
                C.setJointState(base_q,[robot+'carriage'])
                arm_names=[n for n in names if n != robot+'carriage']
                target_pos=point(x,y,.51)
                target_rot=rotation*Rotation.from_euler('x',np.pi)
                target=C.addFrame(f'ik_target_{i}_{j}_{len(qs)}').setPosition(target_pos).setQuaternion(np.roll(target_rot.as_quat(),1))
                arm_indices=[k for k,n in enumerate(C.getJointNames()) if n in arm_names]
                bounds=C.getJointLimits()[:,arm_indices]
                def residual(q):
                    C.setJointState(q,arm_names)
                    return C.eval(ry.FS.poseDiff,[robot+'ur_gripper_center',target.name])[0]
                def jacobian(q):
                    C.setJointState(q,arm_names)
                    return C.eval(ry.FS.poseDiff,[robot+'ur_gripper_center',target.name])[1][:,arm_indices]
                solution=None
                for attempt in range(24):
                    q0=C.getJointState()[arm_indices] if attempt==0 else rng.uniform(bounds[0],bounds[1])
                    fit=least_squares(residual,np.clip(q0,bounds[0]+1e-7,bounds[1]-1e-7),jac=jacobian,bounds=bounds,max_nfev=180,gtol=1e-10,ftol=1e-10,xtol=1e-10)
                    if np.linalg.norm(fit.fun)<1e-5:
                        C.setJointState(fit.x,arm_names)
                        C.computeCollisions()
                        # Other carriages may move during planning. Reject
                        # self/static/object collisions, not their home poses.
                        bad=[]
                        for a,b,distance in C.getCollisions():
                            if distance>=-.0001 or not (a.startswith(robot) or b.startswith(robot)):continue
                            other=b if a.startswith(robot) else a
                            if any(other.startswith(r) for r in robots if r!=robot):continue
                            bad.append((a,b,distance))
                        if not bad:
                            solution=fit.x;break
                if solution is None:raise RuntimeError(f'IK failed for {kind}/{robot}/{obj}/{x}')
                C.setJointState(solution,arm_names)
                qs.append(C.getJointState()[[k for k,n in enumerate(C.getJointNames()) if n.startswith(robot)]].copy())
                C.delFrame(target.name)
            keyframes.append((robot,obj,qs))
    C.setJointState(home)
    return C,robots,keyframes,dict(kind=kind,length=length,angle=angle,corridor_width=corridor_width,
        corridor_shape=corridor_shape,taper=taper,compact=compact,minimum_spacing=.60,objects_per_robot=objects_per_robot)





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
            ry.JT.transXYPhi, limits=np.array([-1, 1, -1, 1, -np.pi, np.pi])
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
            ry.JT.transXYPhi, limits=np.array([-1, 1, -1, 1, -np.pi, np.pi])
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


def make_2d_rai_env(
    view: bool = False, agents_can_rotate=True, skip_ik: bool = False
):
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

    if skip_ik:
        return C, []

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
    layout=None,
    skip_ik: bool = False,
    return_layout: bool = False,
):
    if not isinstance(agents_can_rotate, list):
        agents_can_rotate = [agents_can_rotate] * num_agents
    else:
        assert len(agents_can_rotate) == num_agents

    C = make_table_with_walls(4, 4)

    if layout is not None:
        table = C.getFrame("table")
        for idx, ag in enumerate(layout["agents"]):
            pre = (
                C.addFrame(f"pre_agent_{idx}_frame")
                .setParent(table)
                .setPosition(table.getPosition() + [0, 0, 0.07])
                .setShape(ry.ST.marker, size=[0.05])
                .setContact(0)
                .setJoint(ry.JT.rigid)
            )
            f = (
                C.addFrame(f"a{idx}")
                .setParent(pre)
                .setShape(ry.ST.cylinder, size=[4, 0.1, 0.06, 0.2])
                .setColor(ag["color"])
                .setContact(1)
            )
            if agents_can_rotate[idx]:
                f.setJoint(
                    ry.JT.transXYPhi, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
                ).setJointState([ag["pos"][0], ag["pos"][1], ag["rot"]])
            else:
                f.setJoint(
                    ry.JT.transXY, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
                ).setJointState([ag["pos"][0], ag["pos"][1]])
        for idx, obs in enumerate(layout["obstacles"]):
            C.addFrame(f"obs{idx}").setParent(table).setPosition(
                table.getPosition() + [obs["pos"][0], obs["pos"][1], 0.07]
            ).setShape(
                ry.ST.box, size=[obs["size"][0], obs["size"][1], 0.06, 0.005]
            ).setContact(-2).setColor([0, 0, 0]).setJoint(ry.JT.rigid)
        for gm in layout.get("goal_markers", []):
            C.addFrame(gm["name"]).setParent(table).setShape(
                ry.ST.box, size=[0.1, 0.1, 0.06, 0.005]
            ).setColor(gm["color"]).setContact(0).setRelativePosition(
                [gm["pos"][0], gm["pos"][1], 0.07]
            )
        if return_layout:
            return C, [], layout
        return C, []

    added_agents = 0
    agent_names = []

    colors = []
    recorded_agents = []
    recorded_obstacles = []
    recorded_goal_markers = []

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
            recorded_agents.append(
                {"pos": [float(pos[0]), float(pos[1])], "rot": float(rot), "color": color.tolist()}
            )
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
            recorded_obstacles.append(
                {"pos": [float(pos[0]), float(pos[1])], "size": [float(size[0]), float(size[1])]}
            )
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
                g_name = f"goal_{agent}_{added_goals}"
                g_color = [float(color[0]), float(color[1]), float(color[2]), 0.3]
                C.addFrame(g_name).setParent(
                    C.getFrame("table")
                ).setShape(ry.ST.box, size=[0.1, 0.1, 0.06, 0.005]).setColor(
                    g_color
                ).setContact(0).setRelativePosition([pos[0], pos[1], 0.07])
                recorded_goal_markers.append(
                    {"name": g_name, "pos": [float(pos[0]), float(pos[1])], "color": g_color}
                )

                keyframes.append(q)
                added_goals += 1

    if view:
        C.view(True)

    if return_layout:
        return C, keyframes, {
            "agents": recorded_agents,
            "obstacles": recorded_obstacles,
            "goal_markers": recorded_goal_markers,
        }
    return C, keyframes


def make_random_two_dim_single_goal(
    num_agents: int = 3,
    num_obstacles: int = 5,
    agents_can_rotate=True,
    view: bool = False,
    layout: Optional[Dict] = None,
    skip_ik: bool = False,
    return_layout: bool = False,
):
    if not isinstance(agents_can_rotate, list):
        agents_can_rotate = [agents_can_rotate] * num_agents
    else:
        assert len(agents_can_rotate) == num_agents

    C = make_table_with_walls(4, 4)

    agent_names = []
    colors = []

    if layout is not None:
        recorded_layout = layout
        for idx, agent_spec in enumerate(layout["agents"]):
            pos = agent_spec["pos"]
            rot = agent_spec["rot"]
            color = agent_spec["color"]
            pre_agent_1_frame = (
                C.addFrame(f"pre_agent_{idx}_frame")
                .setParent(C.getFrame("table"))
                .setPosition(C.getFrame("table").getPosition() + [0, 0, 0.07])
                .setShape(ry.ST.marker, size=[0.05])
                .setContact(0)
                .setJoint(ry.JT.rigid)
            )
            if agents_can_rotate[idx]:
                C.addFrame(f"a{idx}").setParent(pre_agent_1_frame).setShape(
                    ry.ST.cylinder,
                    size=[4, 0.1, 0.06, 0.2],
                ).setColor(color).setContact(1).setJoint(
                    ry.JT.transXYPhi, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
                ).setJointState([pos[0], pos[1], rot])
            else:
                C.addFrame(f"a{idx}").setParent(pre_agent_1_frame).setShape(
                    ry.ST.cylinder,
                    size=[4, 0.1, 0.06, 0.2],
                ).setColor(color).setContact(1).setJoint(
                    ry.JT.transXY, limits=np.array([-2, 2, -2, 2, -3.14, 3.14])
                ).setJointState([pos[0], pos[1]])
            agent_names.append(f"a{idx}")
            colors.append(color)

        for idx, obs_spec in enumerate(layout["obstacles"]):
            pos = obs_spec["pos"]
            size = obs_spec["size"]
            C.addFrame(f"obs{idx}").setParent(
                C.getFrame("table")
            ).setPosition(
                C.getFrame("table").getPosition() + [pos[0], pos[1], 0.07]
            ).setShape(ry.ST.box, size=[size[0], size[1], 0.06, 0.005]).setContact(
                -2
            ).setColor([0, 0, 0]).setJoint(ry.JT.rigid)

        if skip_ik:
            if return_layout:
                return C, [], recorded_layout
            return C, []
    else:
        recorded_layout = {"agents": [], "obstacles": []}
        added_agents = 0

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
                recorded_layout["agents"].append(
                    {
                        "pos": [float(pos[0]), float(pos[1])],
                        "rot": float(rot),
                        "color": [float(c) for c in color],
                    }
                )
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
                recorded_layout["obstacles"].append(
                    {
                        "pos": [float(pos[0]), float(pos[1])],
                        "size": [float(size[0]), float(size[1])],
                    }
                )
                added_obstacles += 1

                C.clear()
                C.addConfigurationCopy(c_coll_tmp)

    keyframes = []

    if not skip_ik:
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

    if return_layout:
        return C, keyframes, recorded_layout
    return C, keyframes


def make_two_dim_handover(view: bool = False, skip_ik: bool = False):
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

    if skip_ik:
        return C, []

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


def make_single_agent_mover_env(
    num_goals=30, view: bool = False, skip_ik: bool = False
):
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

    if skip_ik:
        return C, []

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


def make_piano_mover_env(view: bool = False, skip_ik: bool = False):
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

    if skip_ik:
        return C, []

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


def make_2d_rai_env_3_agents(view: bool = False, skip_ik: bool = False):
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

    if skip_ik:
        return C, []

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


def make_box_sorting_env(view: bool = False, skip_ik: bool = False):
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
    robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum.g")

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

    if skip_ik:
        return C, []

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


def make_ur10_arm_orientation_env(num_robots=2, skip_ik: bool = False):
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
    robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum.g")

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

    if skip_ik:
        return C, [[], []]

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


def make_stacking_with_holding_env(num_robots=2, skip_ik: bool = False):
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
    robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum.g")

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

    if skip_ik:
        return C, [[], []]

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


def make_single_arm_stick_env(clutter=False, skip_ik: bool = False):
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

    robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum.g")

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

    if skip_ik:
        return C, []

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

def make_dual_arm_stick_env(
    clutter=False, num_waypoints=2, clutter_seed=None, skip_ik: bool = False
):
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

    robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum.g")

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

    r1_xy_list = [
        [0.3, 0.3],
        [-0.3, -0.3],
        [0.25, -0.30],
        [-0.25, 0.30],
        [0.30, 0.05],
        [-0.30, -0.05],
    ][:num_waypoints]
    r2_xy_list = [
        [-0.3, 0.3],
        [0.3, -0.3],
        [-0.25, -0.30],
        [0.25, 0.30],
        [-0.30, 0.05],
        [0.30, -0.05],
    ][:num_waypoints]
    all_xy = r1_xy_list + r2_xy_list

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
        rng = np.random.default_rng(clutter_seed) if clutter_seed is not None else None
        def _uni(lo, hi, n):
            return rng.uniform(lo, hi, n) if rng is not None else np.random.uniform(lo, hi, n)

        for i in range(10):
            pos = _uni(-0.5, 1, 2)
            pos[1] -= 0.7
            size = _uni(0.1, 0.3, 2)

            # avoid occluding any waypoint: resample pos until all waypoints lie outside the obstacle footprint
            margin = 0.1
            hx = size[1] / 2.0
            hy = size[1] / 2.0

            def _point_in_rect(pt, center, hx, hy, margin):
                return (abs(pt[0] - center[0]) <= hx + margin) and (abs(pt[1] - center[1]) <= hy + margin)

            max_tries = 100
            tries = 0
            while any(_point_in_rect(pt, pos, hx, hy, margin) for pt in all_xy) and tries < max_tries:
                pos = _uni(-0.5, 1, 2)
                pos[1] -= 0.7
                tries += 1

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

    if skip_ik:
        return C, [], []

    r1_poses = [compute_pose_from_pos("a1_", pt) for pt in r1_xy_list]
    r2_poses = [compute_pose_from_pos("a2_", pt) for pt in r2_xy_list]

    return C, r1_poses, r2_poses


def make_dual_arm_stick_maze_env(num_waypoints=2, skip_ik: bool = False):
    """Dual UR10 arms sliding upright sticks through a structured tabletop S-maze."""
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    table = (
        C.addFrame("table")
        .setPosition([0, 0, 0.2])
        .setShape(ry.ST.box, size=[2.0, 2.2, 0.06])
        .setColor([0.78, 0.74, 0.68])
        .setContact(1)
    )

    robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum.g")

    def add_robot(prefix, base_pos):
        C.addFile(robot_path, namePrefix=prefix).setParent(
            table
        ).setRelativePosition([base_pos[0], base_pos[1], 0]).setRelativeQuaternion(
            [0.7071, 0, 0, -0.7071]
        ).setJoint(ry.JT.rigid)

        C.addFrame(f"{prefix}stick").setParent(C.getFrame(f"{prefix}ur_vacuum")).setShape(
            ry.ST.cylinder, size=[0.3, 0.02]
        ).setColor([0.12, 0.12, 0.14]).setRelativeQuaternion([0.707, 0, 0.707, 0]).setRelativePosition([0.2, 0, 0.0]).setContact(-1)

        C.addFrame(f"{prefix}stick_ee").setParent(C.getFrame(f"{prefix}stick")).setShape(
            ry.ST.sphere, size=[0.02]
        ).setColor([0.85, 0.22, 0.16, 0.85] if prefix == "a1_" else [0.18, 0.45, 0.82, 0.85]).setRelativePosition([0, 0, 0.15]).setContact(-1)

    add_robot("a1_", [-0.5, 0.5])
    add_robot("a2_", [0.5, 0.5])

    # Structured tabletop S-maze right in the active workspace x in [-0.43, 0.43], y in [-0.40, 0.36].
    # Table top is z=0.23; stick_ee slides at z=0.26 (stick extends up to z=0.56);
    # walls rise to z=0.34 (height 0.11), blocking the upright sticks while staying well below the wrists.
    wall_h = 0.11
    rail_h = 0.09
    wall_color = [0.22, 0.26, 0.32]
    rail_color = [0.35, 0.38, 0.42]

    def add_wall(name, cx, cy, sx, sy, color=wall_color, h=wall_h):
        C.addFrame(name).setParent(table).setRelativePosition(
            [cx, cy, 0.03 + h / 2.0]
        ).setShape(ry.ST.box, size=[sx, sy, h]).setColor(color).setContact(-2)

    # Fully enclosed perimeter walls (no gaps: sticks stay strictly inside the maze arena)
    add_wall("maze_wall_left", -0.425, -0.02, 0.03, 0.76, rail_color, rail_h)
    add_wall("maze_wall_right", 0.425, -0.02, 0.03, 0.76, rail_color, rail_h)
    add_wall("maze_wall_top", 0.0, 0.345, 0.88, 0.03, rail_color, rail_h)
    add_wall("maze_wall_bot", 0.0, -0.385, 0.88, 0.03, rail_color, rail_h)

    # Two staggered horizontal S-baffles: 3 corridors (~21-22cm wide) and ~25cm doorways
    add_wall("maze_baffle_upper", -0.125, 0.10, 0.57, 0.03)   # x in [-0.41, +0.16], doorway right
    add_wall("maze_baffle_lower", 0.125, -0.14, 0.57, 0.03)   # x in [-0.16, +0.41], doorway left

    # Two short interior chicane fins attached to top/bottom center rails (leaving ~15cm passage)
    add_wall("maze_fin_top", 0.0, 0.30, 0.03, 0.06)
    add_wall("maze_fin_bot", 0.0, -0.34, 0.03, 0.06)

    # Opposing S-maze waypoint schedules centered in the 3 corridors (y = +0.22, -0.02, -0.26)
    r1_xy_list = [
        [-0.27, 0.22],   # Lane 0 left (top-left)
        [-0.27, -0.26],  # Lane 2 left (bottom-left: full S-traversal!)
        [0.27, 0.22],    # Lane 0 right (top-right: S-traversal back up!)
        [-0.27, -0.02],  # Lane 1 left (middle corridor left)
    ][:num_waypoints]
    r2_xy_list = [
        [0.27, -0.26],   # Lane 2 right (bottom-right)
        [0.27, 0.22],    # Lane 0 right (top-right: opposing full S-traversal!)
        [-0.27, -0.26],  # Lane 2 left (bottom-left: opposing S-traversal back down!)
        [0.27, -0.02],   # Lane 1 right (middle corridor right)
    ][:num_waypoints]

    # Subtle visual waypoint pads on the table surface (contact=0)
    for idx, pt in enumerate(r1_xy_list):
        C.addFrame(f"r1_wp_{idx}").setParent(table).setRelativePosition(
            [pt[0], pt[1], 0.031]
        ).setShape(ry.ST.cylinder, size=[0.004, 0.035]).setColor([0.85, 0.28, 0.20, 0.55]).setContact(0)
    for idx, pt in enumerate(r2_xy_list):
        C.addFrame(f"r2_wp_{idx}").setParent(table).setRelativePosition(
            [pt[0], pt[1], 0.031]
        ).setShape(ry.ST.cylinder, size=[0.004, 0.035]).setColor([0.20, 0.48, 0.85, 0.55]).setContact(0)

    def compute_pose_from_pos(robot_prefix, pos):
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)
        robot_base = robot_prefix + "ur_base"
        c_tmp.selectJointsBySubtree(c_tmp.getFrame(robot_base))
        q_home = c_tmp.getJointState()

        komo = ry.KOMO(c_tmp, phases=2, slicesPerPhase=1, kOrder=1, enableCollisions=True)
        komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [1e1], [-0.0])
        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e-1)
        komo.addObjective(
            [1], ry.FS.position, [robot_prefix + "stick_ee"], ry.OT.eq, [1, 1, 0], [pos[0], pos[1], 0]
        )
        komo.addObjective(
            [1], ry.FS.vectorZ, [robot_prefix + "stick_ee"], ry.OT.eq, [1], [0, 0, -1]
        )
        komo.addObjective(
            [1], ry.FS.position, [robot_prefix + "stick_ee"], ry.OT.eq, [0, 0, 1], [0, 0, 0.26]
        )
        komo.addObjective(
            times=[2, -1], feature=ry.FS.jointState, frames=[], type=ry.OT.eq, scale=[1e0], target=q_home
        )
        keyframes = solve_komo_problem(komo, 25, c_tmp, False, 3, -1.5)
        return keyframes[0]

    if skip_ik:
        return C, [], []

    r1_poses = [compute_pose_from_pos("a1_", pt) for pt in r1_xy_list]
    r2_poses = [compute_pose_from_pos("a2_", pt) for pt in r2_xy_list]

    return C, r1_poses, r2_poses

def make_egg_carton_env(num_boxes=9, view: bool = False, skip_ik: bool = False):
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

    robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum.g")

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

    if skip_ik:
        return C, {"a1_": [], "a2_": []}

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


def make_crl_logo_rearrangement_env(
    num_robots=4, view: bool = False, skip_ik: bool = False
):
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

    robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum.g")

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

    if skip_ik:
        return C, [], ["a1_", "a2_", "a3_", "a4_"][:num_robots]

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


def make_box_rearrangement_env(
    num_robots=2, num_boxes=9, view: bool = False, skip_ik: bool = False
):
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

    robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum.g")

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

    if skip_ik:
        return C, [], ["a1_", "a2_", "a3_", "a4_"][:num_robots]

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
    num_robots=2,
    num_boxes=9,
    robot_types="ur10",
    view: bool = False,
    make_and_return_all_keyframes: bool = False,
    skip_ik: bool = False,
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

    ur10_path = str(ASSET_ROOT / "models/rai/ur10/ur10_two_finger.g")

    ur5_path = str(ASSET_ROOT / "models/rai/ur5_vamp/ur5_vamp.g")

    kuka_path = str(ASSET_ROOT / "models/rai/kuka_drake/kuka_two_finger.g")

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

    cnt = 0
    for k in range(d):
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

            C.addFrame("goal" + str(j) + str(k)).setParent(table).setShape(
                ry.ST.box, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition(
                [get_pos(1, 1)[0], get_pos(1, 1)[1], cnt * size[2] * 1.1 + height]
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

    if skip_ik:
        return C, [], all_robots

    # figure out what should go where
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

        for box, goal in zip(boxes, goals):
            c_tmp_2 = ry.Config()
            c_tmp_2.addConfigurationCopy(c_tmp)
            # c_tmp_2.computeCollisions()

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
    
def make_isolated_box_stacking_env(
    num_robots=2,
    num_boxes_per_robot=9,
    robot_types="ur10",
    view: bool = False,
    make_and_return_all_keyframes: bool = False,
    skip_ik: bool = False,
):
    C = ry.Config()

    C_individual, keyframes, single_robots = make_box_stacking_env(
        1, num_boxes_per_robot, robot_types, skip_ik=skip_ik
    )
    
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

        if skip_ik:
            all_robots.append(prefix + single_robots[0])
            continue

        per_robot_keyframes = []
        for robot, box, poses, goal in keyframes:
            per_robot_keyframes.append((prefix + robot, prefix + box, poses, prefix + goal))

        all_keyframes[prefix + robot] = per_robot_keyframes

        all_robots.append(prefix + robot)

    if skip_ik:
        return C, [], all_robots, {}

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
    num_robots=2,
    num_boxes=6,
    mixed_robots: bool = False,
    view: bool = False,
    skip_ik: bool = False,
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

    ur10_path = str(ASSET_ROOT / "models/rai/ur10/ur10_two_finger.g")

    kuka_path = str(ASSET_ROOT / "models/rai/kuka_drake/kuka_two_finger.g")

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

    if skip_ik:
        return C, [], all_robots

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


def make_handover_env(view: bool = False, skip_ik: bool = False):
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
    robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum.g")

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

    if skip_ik:
        return C, []

    qHome = C.getJointState()
    box = "obj1"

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


def make_bimanual_grasping_env(obstacle, view: bool = False, skip_ik: bool = False):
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
    robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum.g")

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

    C.addFrame("goal1").setParent(table).setShape(
        ry.ST.box, size=[0.2, 0.4, 0.2, 0.005]
    ).setColor([1, 0.5, 0, 0.2]).setContact(0).setRelativePosition(
        [-0., 0., 0.15]
    ).setJoint(ry.JT.rigid).setRelativeQuaternion([0.7071, 0, 0, -0.7071])

    C.addFrame("obj_marker").setParent(
        C.getFrame("obj1")
    ).setShape(
        ry.ST.marker, [0.2]
    ).setRelativePosition([0, 0, 0]).setColor(
        [0, 0, 0.1, 0.1]
    ).setContact(0).setJoint(ry.JT.rigid)

    C.addFrame("goal_marker").setParent(
        C.getFrame("goal1")
    ).setShape(
        ry.ST.marker, [0.2]
    ).setRelativePosition([0, 0, 0]).setColor(
        [0, 0, 0.1, 0.1]
    ).setContact(0).setJoint(ry.JT.rigid)

    C.addFrame("ee_marker").setParent(
        C.getFrame("a1_ur_ee_marker")
    ).setShape(
        ry.ST.marker, [0.2]
    ).setRelativePosition([0, 0, 0]).setColor(
        [0, 0, 0.1, 0.1]
    ).setContact(0).setJoint(ry.JT.rigid)


    # C.addFrame("obs1").setParent(table).setRelativePosition([-0.5, 1, 0.7]).setShape(
    #     ry.ST.box, size=[1, 1, 0.1, 0.005]
    # ).setColor([0.3, 0.3, 0.3]).setContact(1)

    # C.addFrame("obs2").setParent(table).setRelativePosition([0.5, -1, 0.7]).setShape(
    #     ry.ST.box, size=[1, 1, 0.1, 0.005]
    # ).setColor([0.3, 0.3, 0.3]).setContact(1)

    robots = ["a1_", "a2_"]

    if skip_ik:
        return C, robots, []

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
        [-0.2, 0, 0]
    )
    komo.addObjective(
        [1, 2],
        ry.FS.positionRel,
        ["a2_" + "ur_vacuum", box],
        ry.OT.eq,
        [1e1, 1e1, 1e1],
        [0.2, 0, 0]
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
        ry.FS.scalarProductXZ,
        ["a1_" + "ur_ee_marker", box],
        ry.OT.eq,
        [1e1],
        [-1]
    )
    komo.addObjective(
        [1, 2],
        ry.FS.scalarProductXZ,
        ["a2_" + "ur_ee_marker", box],
        ry.OT.eq,
        [1e1],
        [-1]
    )

    komo.addObjective(
        [1, 2],
        ry.FS.scalarProductXZ,
        [box, "a1_" + "ur_ee_marker"],
        ry.OT.eq,
        [1e1],
        [1]
    )
    komo.addObjective(
        [1, 2],
        ry.FS.scalarProductYX,
        ["a2_" + "ur_ee_marker", box],
        ry.OT.eq,
        [1e1],
        [-1]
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

    keyframes = solve_komo_problem(komo, 100, C, view, 3, -1.5)
    keyframes = keyframes[:-1, :]

    return C, robots, keyframes


def make_panda_waypoint_env(
    num_robots: int = 3,
    num_waypoints: int = 6,
    mixed_robots: bool = True,
    view: bool = False,
    skip_ik: bool = False,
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
    ur10_path = str(ASSET_ROOT / "models/rai/ur10/ur10_two_finger.g")
    kuka_path = str(ASSET_ROOT / "models/rai/kuka_drake/kuka_two_finger.g")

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

    if skip_ik:
        return C, np.zeros((0, len(qHome)))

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
    num_robots: int = 3,
    num_waypoints: int = 6,
    view: bool = False,
    skip_ik: bool = False,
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

    if skip_ik:
        return C, []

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


def make_welding_env(
    num_robots=4, num_pts=4, view: bool = False, skip_ik: bool = False
):
    assert num_robots <= 4, "Number of robots should be less than or equal to 4"

    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    robot_path = str(ASSET_ROOT / "models/rai/ur10/ur_welding.g")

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

    if skip_ik:
        return C, np.zeros((0, len(qHome)))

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

def make_flex_assembly(
    floating_ee=False,
    bottom_cubes=False,
    placement_offset=0.0,
    view=False,
    skip_ik: bool = False,
):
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
        robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum_floating.g")
    else:
        robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum.g")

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

    if skip_ik:
        return C_org, []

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

def make_multi_welding_env(
    view=False, num_pts_per_robot=4, skip_ik: bool = False
):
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

    robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum.g")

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

    if skip_ik:
        return C_org, []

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


def make_bottle_insertion(
    remove_non_moved_bottles: bool = False, view: bool = False, skip_ik: bool = False
):
    C = ry.Config()

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    path = str(ASSET_ROOT / "models/rai/bottle.g")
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

    if skip_ik:
        return C, []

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


def make_two_arms_on_a_gantry(skip_ik: bool = False):
    robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum_upside_down.g")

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

    if skip_ik:
        return C, [[], [], [], []]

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


def make_four_arms_on_a_gantry(*, sharp_boxes=False, num_boxes=4, skip_ik: bool = False):
    robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum_upside_down.g")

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

    if num_boxes == 4:
        cnt = 0
        for k in range(d):
            for j in range(w):
                if k == 1 and j == 1:
                    continue

                axis = np.random.randn(3)
                axis /= np.linalg.norm(axis)

                pos = get_pos(j, k)

                C.addFrame("obj" + str(cnt)).setParent(floor).setShape(
                    (ry.ST.box if sharp_boxes else ry.ST.ssBox),
                    [size[0], size[1], size[2], 0.005],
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
    elif num_boxes == 8:
        pickup_xy = [
            (-0.55, -0.65),
            (-0.55, 0.25),
            (0.75, -0.65),
            (0.75, 0.25),
            (-0.55, -0.25),
            (-0.55, 0.65),
            (0.75, -0.25),
            (0.75, 0.65),
        ]
        palette = [
            [0.32, 0.60, 0.82],
            [0.88, 0.52, 0.26],
            [0.36, 0.72, 0.48],
            [0.74, 0.46, 0.78],
            [0.92, 0.74, 0.26],
            [0.30, 0.74, 0.76],
            [0.86, 0.38, 0.44],
            [0.58, 0.64, 0.34],
        ]
        stack_xy = [(-0.08, -0.22), (0.28, 0.22)]
        for cnt in range(8):
            px, py = pickup_xy[cnt]
            sx, sy = stack_xy[cnt // 4]
            layer = cnt % 4
            C.addFrame("obj" + str(cnt)).setParent(floor).setShape(
                (ry.ST.box if sharp_boxes else ry.ST.ssBox),
                [size[0], size[1], size[2], 0.005],
            ).setRelativePosition([px, py, height]).setMass(0.1).setColor(
                palette[cnt]
            ).setContact(1).setJoint(ry.JT.rigid)

            C.addFrame("goal" + str(cnt)).setParent(floor).setShape(
                ry.ST.box, [size[0], size[1], size[2], 0.005]
            ).setRelativePosition(
                [sx, sy, layer * size[2] * 1.1 + height]
            ).setColor([0, 0, 0.1, 0.5]).setContact(0).setJoint(ry.JT.rigid)

            boxes.append("obj" + str(cnt))
            goals.append("goal" + str(cnt))
    else:
        raise ValueError(f"Unsupported num_boxes={num_boxes}")

    # C.view(True)

    if skip_ik:
        return C, []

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

    agent_prefixes = ["a1_", "a2_", "a3_", "a4_"]
    keyframes = [
        compute_rearrangment(agent_prefixes[i % 4], f"obj{i}", f"goal{i}")
        for i in range(num_boxes)
    ]

    return C, keyframes

def make_husky_base_config():
    C = ry.Config()

    table = C.addFrame("table").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(1)

    husky_path = str(ASSET_ROOT / "models/rai/husky/husky.g")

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

    robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum.g")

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

def make_static_fr3_duo_config(skip_ik: bool = False):
    C = ry.Config()

    table = C.addFrame("table").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(1)

    fr3_path = str(ASSET_ROOT / "models/rai/fr3/static_mobile_fr3_base.g")
    
    fr3_left_path = str(ASSET_ROOT / "models/rai/fr3/left_fr3.g")
    fr3_right_path = str(ASSET_ROOT / "models/rai/fr3/right_fr3.g")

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

    if skip_ik:
        C.setJointState([0.5, 0.5], ["a1_right_fr3v2_joint6", "a2_left_fr3v2_joint6"])
        return C, [], []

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

    # Joint 6 has a positive lower limit on both FR3 arms.
    C.setJointState([0.5, 0.5], ["a1_right_fr3v2_joint6", "a2_left_fr3v2_joint6"])

    return C, [pre_pick_pose_a1, pre_place_pose_a1], [pre_pick_pose_a2, pre_place_pose_a2]


def make_four_arm_stacking(skip_ik: bool = False):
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

    robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum.g")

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

    if skip_ik:
        return C, robots, [], {}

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

def make_goto_husky_env(skip_ik: bool = False):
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

    if skip_ik:
        return C, [], []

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


def make_husky_single_arm_box_stacking_env(skip_ik: bool = False):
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

    if skip_ik:
        return C, [[], [], [], []]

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
            
            # getCollisionsTotalPenetration is >= 0: accept only keyframes without penetration in the scene where
            # the base joints of both arms coincide (the husky body hangs on a1's base joint)
            if pen_0 < 0.001 and pen_1 < 0.001:
                return keyframes

    k1 = compute_rearrangment("a1_", "obj0", "goal0")
    k2 = compute_rearrangment("a2_", "obj1", "goal1")
    k3 = compute_rearrangment("a1_", "obj2", "goal2")
    k4 = compute_rearrangment("a2_", "obj3", "goal3")

    return C, [k1, k2, k3, k4]

def make_husky_bimanual_box_stacking_env(skip_ik: bool = False, num_ik: int = 1):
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

    if skip_ik:
        return C, [[], [], [], []]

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
        # Both arms' base joints carry the same base pose (the env's equality constraint); KOMO leaves them equal only
        # up to its tolerance (~1e-7), which the planner's affine check (1e-8) rejects for fully pinned goals.
        keyframes = [np.concatenate([k[:9], k[:3], k[12:]]) for k in keyframes]
        print(box)

        return keyframes

    k1 = compute_rearrangment("obj0", "goal0")
    k2 = compute_rearrangment("obj1", "goal1")
    k3 = compute_rearrangment("obj2", "goal2")
    k4 = compute_rearrangment("obj3", "goal3")

    if num_ik <= 1:
        return C, [k1, k2, k3, k4]

    from scipy.optimize import least_squares

    # Canonical elbow-up, non-flipped arm seeds (matching clean pick_1/place_1 posture)
    canonical_a1_seeds = [
        np.array([0.60, -0.75, 1.75, -0.35, 0.25, 1.00]),
        np.array([0.75, -0.65, 1.25, -1.45, -1.15, 1.00]),
    ]
    canonical_a2_seeds = [
        np.array([1.35, -0.05, 1.15, -1.45, -2.05, 0.90]),
        np.array([1.35, 0.05, 1.10, -1.55, -2.10, 1.00]),
    ]

    def expand_bimanual_ik_set(box_idx: int, is_place: bool, witness_q: np.ndarray):
        """Generate up to ``num_ik`` collision-free (base, a1, a2) goals with identical EE poses."""
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(C)
        for bi, frame_name in enumerate(boxes):
            if bi < box_idx or (bi == box_idx and is_place):
                pos = c_tmp.getFrame("goal" + frame_name[3:]).getPosition()
                c_tmp.getFrame(frame_name).setPosition(pos)
        c_tmp.setJointState(witness_q)
        lo, hi = c_tmp.getJointLimits()
        p1_target = c_tmp.getFrame("a1_ur_ee_marker").getPose().copy()
        p2_target = c_tmp.getFrame("a2_ur_ee_marker").getPose().copy()
        box_pos = c_tmp.getFrame(boxes[box_idx]).getPosition().copy()

        t1 = c_tmp.addFrame("_ik_t1")
        t1.setPosition(p1_target[:3]).setQuaternion(p1_target[3:])
        t2 = c_tmp.addFrame("_ik_t2")
        t2.setPosition(p2_target[:3]).setQuaternion(p2_target[3:])

        a1_idx = np.arange(3, 9)
        a2_idx = np.arange(12, 18)

        def solve_arm(q_base_full, arm_idx, ee_name, tgt_name, seeds):
            lo_a, hi_a = lo[arm_idx], hi[arm_idx]

            def eval_arm(x, jac=False):
                q = q_base_full.copy()
                q[arm_idx] = x
                c_tmp.setJointState(q)
                y, J = c_tmp.eval(ry.FS.poseDiff, [ee_name, tgt_name])
                return J[:, arm_idx] if jac else y

            for s in seeds:
                x0 = np.clip(s, lo_a + 1e-6, hi_a - 1e-6)
                fit = least_squares(
                    eval_arm,
                    x0,
                    jac=lambda x: eval_arm(x, True),
                    bounds=(lo_a, hi_a),
                    max_nfev=90,
                    gtol=1e-8,
                    ftol=1e-8,
                    xtol=1e-8,
                )
                if np.max(np.abs(fit.fun)) < 1e-5:
                    return fit.x.copy()
            return None

        # Candidate base poses standing around the box at natural Husky reach (~0.95-1.15m)
        # approaching from headings that face the box from the -X/-Y/+Y sides cleanly.
        cand_bases = []
        for theta in (0.0, 0.55, 1.05, -0.45, 1.50, -0.95, 0.25, 0.80, -0.20, 1.25):
            for dist in (1.02, 0.88, 1.15):
                bx = float(box_pos[0] - dist * np.cos(theta))
                by = float(box_pos[1] - dist * np.sin(theta))
                if -2.8 <= bx <= 2.8 and -2.8 <= by <= 2.8:
                    cand_bases.append(np.array([bx, by, theta], dtype=float))

        # Also include witness base pose with canonical (non-flipped) arm posture!
        cand_bases.insert(0, witness_q[:3].copy())

        sols = [witness_q.copy()]
        for bpose in cand_bases:
            if len(sols) >= num_ik:
                break
            q_try = witness_q.copy()
            q_try[:3] = bpose
            q_try[9:12] = bpose
            x1 = solve_arm(
                q_try, a1_idx, "a1_ur_ee_marker", "_ik_t1", canonical_a1_seeds + [witness_q[3:9]]
            )
            if x1 is None:
                continue
            q_try[a1_idx] = x1
            x2 = solve_arm(
                q_try, a2_idx, "a2_ur_ee_marker", "_ik_t2", canonical_a2_seeds + [witness_q[12:18]]
            )
            if x2 is None:
                continue
            q_try[a2_idx] = x2
            if any(float(np.linalg.norm(q_try - s)) < 0.45 for s in sols):
                continue
            c_tmp.setJointState(q_try)
            c_tmp.computeCollisions()
            if any(d < -0.008 for _, _, d in c_tmp.getCollisions()):
                continue
            sols.append(q_try.copy())
        return sols

    expanded = []
    for bi, ki in enumerate((k1, k2, k3, k4)):
        pick_set = expand_bimanual_ik_set(bi, False, ki[0])
        place_set = expand_bimanual_ik_set(bi, True, ki[1])
        expanded.append((pick_set, place_set))

    return C, expanded

def make_box_pile_env(
    num_boxes=6,
    compute_multiple_keyframes: bool = False,
    random_orientation: bool = True,
    compute_all_keyframes = False,
    view: bool = False,
    sequential: bool = False,
    collision_tolerance: float = 0.01,
    skip_ik: bool = False,
):
    if sequential and compute_all_keyframes:
        raise ValueError("Sequential keyframes require one robot assignment per box")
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

    robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum.g")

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

    if skip_ik:
        return C, []

    keyframes = []
    ik_scene = ry.Config()
    ik_scene.addConfigurationCopy(C)

    def handover(
        r1, r2, box_num, num_keyframes=1, relative_pose_at_handover=None, ref_pose=None,
        initial_path=None
    ):
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(ik_scene)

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

        if initial_path is not None:
            komo.initWithPath(np.vstack([initial_path, q_home]))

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

    def pick_and_place(robot_prefix, box_num, initial_path=None):
        c_tmp = ry.Config()
        c_tmp.addConfigurationCopy(ik_scene)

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

        if initial_path is not None:
            komo.initWithPath(np.vstack([initial_path, q_home]))

        solver = ry.NLP_Solver(komo.nlp(), verbose=10)
        solver.setOptions(damping=0.1, wolfe=0.001)
        retval = solver.solve()

        print(retval.dict())

        if view:
            komo.view(True, "IK solution")

        if not retval.dict()["feasible"]:
            return None

        sol = komo.getPath()[:-1, :]

        return sol

    selected_robots = set()
    for i in range(num_boxes):
        first_keyframe = len(keyframes)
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
                keyframe = pick_and_place(r, i)
                print(keyframe)
                if keyframe is None:
                    continue
                selected_robots.add(r)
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

        if len(keyframes) == first_keyframe:
            raise RuntimeError(f"No feasible pick/place keyframes for obj{i}")

    def keyframes_are_collision_free(kind, robots, box_num, path):
        scene = ry.Config()
        scene.addConfigurationCopy(ik_scene)
        if kind == "pick":
            scene.selectJointsBySubtree(scene.getFrame(robots[0] + "ur_base"))
        parents = [robot + "ur_vacuum" for robot in robots] + ["tray"]
        for q, parent in zip(path, parents):
            scene.setJointState(q)
            if not scene.getCollisionFree() and scene.getCollisionsTotalPenetration() > collision_tolerance:
                return False
            scene.attach(parent, f"obj{box_num}")
            scene.getFrame(f"obj{box_num}").setContact(-1)
            if not scene.getCollisionFree() and scene.getCollisionsTotalPenetration() > collision_tolerance:
                return False
        return True

    if sequential:
        # Keep feasible keyframes; repair against the scene after earlier placements.
        ik_scene.clear()
        ik_scene.addConfigurationCopy(C)
        updated = []
        for kind, robots, box_num, paths in keyframes:
            if not all(keyframes_are_collision_free(kind, robots, box_num, p) for p in paths):
                if kind == "handover":
                    paths = handover(*robots, box_num, initial_path=paths[0])
                else:
                    path = pick_and_place(robots[0], box_num, initial_path=paths[0])
                    paths = [] if path is None else [path]
            if not paths or not all(
                keyframes_are_collision_free(kind, robots, box_num, p) for p in paths
            ):
                raise RuntimeError(f"No sequentially feasible keyframes for obj{box_num}")
            updated.append((kind, robots, box_num, paths))
            goal = C.getFrame(f"goal{box_num}")
            ik_scene.getFrame(f"obj{box_num}").setPosition(
                goal.getPosition()).setQuaternion(goal.getQuaternion())
        keyframes = updated

    return C, keyframes

def make_mobile_manip_with_small_stones_env(
    num_robots, wall_x=5, wall_z=5, skip_ik: bool = False
):
    C = ry.Config()

    table = (
        C.addFrame("table")
        .setPosition([0, 0, -0.02])
        .setShape(ry.ST.box, size=[20, 20, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    mobile_robot_path = str(ASSET_ROOT / "models/rai/mobile-manipulator.g")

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

    if skip_ik:
        return C, {r: {} for r in robots}, []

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

def make_mobile_manip_env(
    num_robots=5, view: bool = False, skip_ik: bool = False
):
    C = ry.Config()

    table = (
        C.addFrame("table")
        .setPosition([0, 0, -0.02])
        .setShape(ry.ST.box, size=[20, 20, 0.06, 0.005])
        .setColor([0.6, 0.6, 0.6])
        .setContact(1)
    )

    mobile_robot_path = str(ASSET_ROOT / "models/rai/mobile-manipulator-restricted.g")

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

    if skip_ik:
        return C, {r: [] for r in robots}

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

    path = str(ASSET_ROOT / "models/rai/rollcage.g")
    C.addFile(path).setPosition([0, 0, 0.0])

    robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum.g")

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


def make_strut_assembly_problem(skip_ik: bool = False):
    C = ry.Config()

    C.addFrame("table").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)

    mobile_robot_path = str(ASSET_ROOT / "models/rai/mobile_manipulator_additional_gripper_rot.g")

    C.addFile(mobile_robot_path, namePrefix="a0_").setPosition([1, 2, 0.2])
    C.addFile(mobile_robot_path, namePrefix="a1_").setPosition([-1, 2, 0.2])

    C.addFrame("strut_table").setParent(C.getFrame("table")).setRelativePosition([0, 2.5, 0.15]).setShape(
        ry.ST.box, size=[0.3, 1, 0.27, 0.005]
    ).setColor([0.3, 0.3, 0.3, 1]).setContact(1)

    robots = ["a0_", "a1_"]

    # assembly_path = os.path.join(os.path.dirname(__file__), "../../assets/models/rai/strut_assemblies/yijiang_strut.json")
    assembly_path = str(ASSET_ROOT / "models/rai/strut_assemblies/florian_strut.json")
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

    if skip_ik:
        for obj in objects:
            C.getFrame(obj).setPosition([0, 0, -2])
        return C, robots, []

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

def make_strut_nccr_env(skip_ik: bool = False):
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
    robot_path = str(ASSET_ROOT / "models/rai/abb_robot/dual_cell.g")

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

    if skip_ik:
        for obj in objects:
            C.getFrame(obj).setPosition([0, 0, -2])
        return C, robots, []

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


def coop_tamp_architecture_env(
    assembly_name, robot_type="ur10", gripper_type="two_finger", skip_ik: bool = False
):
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
    
    path = str(ASSET_ROOT / f"desc/{assembly_filename}.json")

    if gripper_type == "vacuum":
        robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_vacuum.g")
    else:
        robot_path = str(ASSET_ROOT / "models/rai/ur10/ur10_two_finger.g")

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
                # rai sizes are [length, radius]; [r, length, 0.005] gave 5 mm rods. Capsules, because rai reports
                # zero penetration for overlapping cylinders: same radius and total length as intended.
                ry.ST.capsule, size=[max(shrinked_length - 2 * r, 0.0), r]
            ).setColor([1, 0.3, 0.3, 1]).setContact(0).setQuaternion(start_orientation).setJoint(ry.JT.rigid)

            C.addFrame("goal_" + str(i)).setParent(
                C.getFrame("table")
            ).setPosition(goal_position).setShape(
                ry.ST.cylinder, size=[length, r]
            ).setColor([0.3, 0.3, 0.3, 0.2]).setContact(0).setQuaternion(goal_orientation)

            objects.append(obj_name)

            # C.view(True)

    if skip_ik:
        for obj in objects:
            C.getFrame(obj).setPosition([0, 0, -2])
        return C, robots, []
    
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


def make_rai_dual_ur5_env(skip_ik: bool = False):
    C = ry.Config()

    world = C.addFrame("world")

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)


    C.addFrame("goal1").setShape(
        ry.ST.marker, [0.3, 0.2, 0.1, 0.005]
    ).setPosition([0.4, 0, 0.3]).setColor([0.1, 0.1, 0.1, 0.2]).setContact(0)

    robot_path = str(ASSET_ROOT / "models/rai/ur5/ur5.g")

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

    if skip_ik:
        return C, [[], []]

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

def make_rai_quad_ur5_env(skip_ik: bool = False):
    C = ry.Config()

    world = C.addFrame("world")

    C.addFrame("floor").setPosition([0, 0, 0.0]).setShape(
        ry.ST.box, size=[20, 20, 0.02, 0.005]
    ).setColor([0.9, 0.9, 0.9]).setContact(0)


    C.addFrame("goal1").setShape(
        ry.ST.marker, [0.05]
    ).setPosition([0., 0, 0.3]).setColor([0.1, 0.1, 0.1, 0.2]).setContact(0)

    robot_path = str(ASSET_ROOT / "models/rai/ur5/ur5.g")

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

    if skip_ik:
        return C, [[], [], [], []]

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


# Shared-carrier dual OpenArm sorter. Geometry dimensions are in metres.
# Torso +X faces forward, +Y spans the shoulders, +Z is up at home.
# Flange +Z enters the middle of the torso's back, not its underside.
CARRIER_HOME = [-1.1451773138710069, -1.8544746963623269, .5126729758583086,
                -.22899460588507078, -1.5707963272310999, -1.1451773136886936]
TORSO_EE_QUATERNION = [np.sqrt(.5), 0., -np.sqrt(.5), 0.]
TORSO_SIZE = [.18, .28, .30]  # depth, width, height
CARRIER_BACK_STANDOFF = .08
# Body origin is at the bottom centre; attachment is at mid-back height.
TORSO_EE_OFFSET = [TORSO_SIZE[2]/2, 0., CARRIER_BACK_STANDOFF+TORSO_SIZE[0]/2]
SHOULDER_HALF_SPACING = .16
SHOULDER_HEIGHT = .25


def carrier_openarm_model_paths(openarm_dir=None):
    package = ASSET_ROOT.parent
    carrier = package/'assets/models/rai/ur10/ur10.g'
    model_dir = openarm_dir if openarm_dir is not None else package/'assets/models/rai/openarm'
    arms = Path(model_dir).expanduser().resolve()
    for path in (carrier, arms/'left_openarm.g', arms/'right_openarm.g'):
        if not path.is_file():
            raise FileNotFoundError(f'Missing OpenArm carrier model: {path}')
    return carrier, arms


def make_carrier_openarm_scene(openarm_dir=None, *, num_carriers=1, carrier_spacing=1.8, sharp_boxes=False):
    if num_carriers not in (1, 2):
        raise ValueError('num_carriers must be 1 or 2')
    if not np.isfinite(carrier_spacing) or carrier_spacing <= 0:
        raise ValueError('carrier_spacing must be positive and finite')
    carrier, arms = carrier_openarm_model_paths(openarm_dir)
    box_shape = ry.ST.box if sharp_boxes else ry.ST.ssBox
    C = ry.Config()
    C.addFrame('floor').setShape(ry.ST.box, [4+(num_carriers-1)*carrier_spacing,4,.08]).setPosition([(num_carriers-1)*carrier_spacing/2,0,-.06]).setColor([.85,.85,.85]).setContact(1)
    for index in range(num_carriers):
        x = index*carrier_spacing
        rotation = [1,0,0,0] if index == 0 else [0,0,0,1]
        suffix = '' if index == 0 else f'_{index+1}'
        C.addFrame('pedestal'+suffix).setShape(box_shape, [.38,.38,.4,.02]).setPosition([x,0,.2]).setColor([.22,.25,.28]).setContact(1)
        for side_index, side in enumerate(('left', 'right')):
            prefix = f'a{2*index+side_index+1}_'
            C.addFile(str(carrier), namePrefix=prefix).setPosition([x,0,.5]).setQuaternion(rotation)
            carrier_joints = [name for name in C.getJointNames() if name.startswith(prefix+'ur_')]
            C.setJointState(CARRIER_HOME, carrier_joints)
            if side_index == 1:
                for name in C.getFrameNames():
                    if name.startswith(prefix):
                        C.getFrame(name).setContact(0)
                        C.getFrame(name).setAttribute('visual', False)
            ee = C.getFrame(prefix+'ur_ee_link')
            body = C.addFrame(prefix+'body', ee.name)
            body.setRelativePosition(TORSO_EE_OFFSET).setRelativeQuaternion(TORSO_EE_QUATERNION)
            mount = C.addFrame(prefix+'mount', body.name)
            mount.setRelativePosition([0, SHOULDER_HALF_SPACING if side == 'left' else -SHOULDER_HALF_SPACING, SHOULDER_HEIGHT])
            C.addFile(str(arms/f'{side}_openarm.g'), namePrefix=prefix).setParent(mount)
        body_name = f'a{2*index+1}_body'
        C.addFrame('torso'+suffix, body_name).setShape(box_shape,TORSO_SIZE+[.025]).setRelativePosition([0,0,TORSO_SIZE[2]/2]).setColor([.25,.28,.32]).setContact(1)
        C.addFrame('chest_panel'+suffix, body_name).setShape(box_shape,[.012,.20,.19,.005]).setRelativePosition([TORSO_SIZE[0]/2+.006,0,.16]).setColor([.42,.46,.50]).setContact(1)
        C.addFrame('carrier_adapter'+suffix, body_name).setShape(ry.ST.capsule,[CARRIER_BACK_STANDOFF-.06,.03]).setRelativePosition([-TORSO_SIZE[0]/2-CARRIER_BACK_STANDOFF/2,0,TORSO_SIZE[2]/2]).setRelativeQuaternion([np.sqrt(.5),0,np.sqrt(.5),0]).setColor([.32,.35,.38]).setContact(-3)
    return C


def shared_carrier_matrix(num_carriers=1):
    if num_carriers not in (1, 2):
        raise ValueError('num_carriers must be 1 or 2')
    matrix = np.zeros((6*num_carriers, 26*num_carriers))
    for index in range(num_carriers):
        rows = slice(6*index, 6*(index+1))
        start = 26*index
        matrix[rows, start:start+6] = np.eye(6)
        matrix[rows, start+13:start+19] = -np.eye(6)
    return matrix


def add_carrier_sorting_objects(C, layout='around', *, boxes_per_stack=4, scatter_seed=7,
                                num_carriers=1, carrier_spacing=1.8, sharp_boxes=False):
    """Build the sorting scene and return the arm assignment for each object."""
    if num_carriers not in (1, 2):
        raise ValueError('num_carriers must be 1 or 2')
    box_shape = ry.ST.box if sharp_boxes else ry.ST.ssBox
    # Separate the two copies of the objects laterally, on one shared table.
    # The carriers themselves face each other, without a separating wall.
    lane_offset = .36 if num_carriers == 2 else 0.
    if num_carriers == 2:
        if layout not in ('around', 'front', 'clutter', 'scattered', 'stacks'):
            raise ValueError(f'Unknown sorting layout: {layout}')
        width = (1.5 if layout == 'around' else 1.25)+2*lane_offset
        C.addFrame('front_table').setShape(box_shape,[.90,width,.08,.01]).setPosition([carrier_spacing/2,0,1.1]).setColor([.65,.61,.54]).setContact(1)
        for index in range(2):
            suffix = '' if index == 0 else '_2'
            sign = 1 if index == 0 else -1
            rotation = [1,0,0,0] if index == 0 else [0,0,0,1]
            source_x = .85 if layout == 'around' else (.70 if layout == 'front' else .90)
            C.addFrame('source_table'+suffix, 'front_table').setPosition([index*carrier_spacing+sign*source_x,0,1.1]).setQuaternion(rotation)
            if layout == 'around':
                C.addFrame('destination_table'+suffix).setShape(box_shape,[.65,1.5,.08,.01]).setPosition([index*carrier_spacing-sign*.85,sign*lane_offset,1.1]).setQuaternion(rotation).setColor([.65,.61,.54]).setContact(1)
            else:
                target_x = 1.05 if layout == 'front' else .90
                C.addFrame('destination_table'+suffix, 'front_table').setPosition([index*carrier_spacing+sign*target_x,0,1.1]).setQuaternion(rotation)
        lane = .42 if layout == 'around' else .26
    elif layout == 'around':
        for name, x in (('source_table', .85), ('destination_table', -.85)):
            C.addFrame(name).setShape(box_shape,[.65,1.5,.08,.01]).setPosition([x,0,1.1]).setColor([.65,.61,.54]).setContact(1)
        lane = .42
    elif layout in ('front', 'clutter', 'scattered', 'stacks'):
        C.addFrame('front_table').setShape(box_shape,[.90,1.25,.08,.01]).setPosition([.90,0,1.1]).setColor([.65,.61,.54]).setContact(1)
        # Stable named anchors preserve the same manipulation task machinery.
        C.addFrame('source_table', 'front_table').setRelativePosition([-.20 if layout == 'front' else 0,0,0])
        C.addFrame('destination_table', 'front_table').setRelativePosition([.15 if layout == 'front' else 0,0,0])
        lane = .26
    else:
        raise ValueError(f'Unknown sorting layout: {layout}')
    if layout in ('scattered', 'stacks'):
        if not isinstance(boxes_per_stack, (int, np.integer)) or boxes_per_stack < 1:
            raise ValueError('boxes_per_stack must be a positive integer')
        per_arm = boxes_per_stack if layout == 'stacks' else 4
        rng = np.random.default_rng(scatter_seed)
        points = []
        for _ in range(10000):
            xy = rng.uniform([-.23, -.22], [.23, .22])
            if all(np.linalg.norm(xy-other) >= .125 for other in points):
                points.append(xy)
                if len(points) == 2*per_arm:
                    break
        if len(points) != 2*per_arm:
            raise ValueError('Requested cubes do not fit the central scatter region')
        # Balance the two arms spatially, then clear front to back. Positions
        # themselves are rejection-sampled, not a jittered grid or two rows.
        points.sort(key=lambda xy: xy[1])
        groups = [sorted(points[per_arm:], key=lambda xy: xy[0]),
                  sorted(points[:per_arm], key=lambda xy: xy[0])]
        objects = []
        for level in range(per_arm):
            for arm, side in ((0, 1), (1, -1)):
                color = [.85, .2+.04*level, .15] if arm == 0 else [.15, .4+.04*level, .85]
                source = [*groups[arm][level], .071]
                target = ([.02, side*.46, .042+.06*level] if layout == 'stacks'
                          else [float(np.linspace(-.23, .23, per_arm)[level]), side*.46, .042])
                objects.append((arm, source, target, color))
    elif layout == 'clutter':
        # Eight separated but closely grouped blocks in an irregular centre
        # cluster. Clear front to back, alternating arms, into two side lanes.
        objects = []
        for row, x in enumerate((-.24, -.09, .06, .21)):
            for arm, side in ((0, 1), (1, -1)):
                color = [.85, .2+.06*row, .15] if arm == 0 else [.15, .4+.05*row, .85]
                source = [x + (.012 if arm else -.012), side*(.095+.012*(row % 2)), .071]
                target = [x, side*.46, .042]
                objects.append((arm, source, target, color))
    else:
        objects = [(i, [0,y,.071], [0,y,.042], color)
                   for i, (y,color) in enumerate(((lane,[.85,.2,.15]), (-lane,[.15,.4,.85])))]
    # Interleave carriers rather than finishing one carrier's whole task first.
    # All robots and objects remain in one collision scene, without partitions.
    objects = [(2*index+arm,
                np.asarray(source)+[0,lane_offset,0],
                np.asarray(target)+[0,0 if layout == 'around' else lane_offset,0], color)
               for arm, source, target, color in objects for index in range(num_carriers)]
    for i, (arm, source, target, color) in enumerate(objects):
        suffix = '' if arm < 2 else '_2'
        C.addFrame(f'obj{i}', 'source_table'+suffix).setShape(ry.ST.box,[.06,.06,.06]).setRelativePosition(source).setQuaternion([1,0,0,0]).setMass(.05).setColor(color).setContact(1).setJoint(ry.JT.rigid)
        C.addFrame(f'goal{i}', 'destination_table'+suffix).setShape(ry.ST.box,[.07,.07,.004]).setRelativePosition(target).setColor(color+[.5]).setContact(0)
        if layout == 'stacks':
            # Goal markers above the table would otherwise look like floating
            # shelves between the cubes; keep their task poses, hide the mesh.
            C.getFrame(f'goal{i}').setAttribute('visual', False)
    return [arm for arm, _, _, _ in objects]


def solve_carrier_sorting_keyframes(C, gripper, target, initial, *, count=8,
                                   quaternion=(0., 1., 0., 0.), seed=31,
                                   other_initials=(), attempts=None):
    """Diverse collision-free whole-body IK solutions for one fixed EE pose.

    The full orientation fixes grasp yaw as well as approach direction. Every
    candidate therefore induces the same rigid attachment, to IK precision.
    Only the carrier and active arm determine candidate distinctness; moving
    the unused arm alone does not count as another useful keyframe.
    """
    if not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError('Keyframe count must be a positive integer')
    quaternion = np.asarray(quaternion, dtype=float)
    quaternion = quaternion / np.linalg.norm(quaternion)
    # Solve on physical joints (20 per carrier), then lift to the planner's
    # duplicated chains (26 per carrier). Keep all inter-carrier collisions.
    physical = ry.Config()
    physical.addConfigurationCopy(C)
    names = list(C.getJointNames())
    num_carriers = len(names)//26
    if len(names) != 26*num_carriers or num_carriers not in (1, 2):
        raise ValueError('Unexpected shared-carrier joint layout')
    duplicates = {}
    for index in range(num_carriers):
        first, second = f'a{2*index+1}_', f'a{2*index+2}_'
        physical.getFrame(second+'mount').unLink()
        physical.getFrame(second+'mount').setParent(physical.getFrame(first+'body'), True)
        for name in names:
            if name.startswith(second+'ur_'):
                duplicates[name] = first+name[len(second):]
    physical.selectJoints([n for n in names if n not in duplicates])
    physical_names = list(physical.getJointNames())
    reduced_indices = [names.index(n) for n in physical_names]
    lifted_indices = [physical_names.index(duplicates.get(n, n)) for n in names]
    initials = [np.asarray(q)[reduced_indices].copy() for q in (initial, *other_initials)]
    physical.getJointState()
    physical_lower, physical_upper = physical.getJointLimits()
    physical_bounded = physical_lower < physical_upper
    rng = np.random.default_rng(seed)
    solutions = []
    active_prefix = gripper.split('_', 1)[0]+'_'
    active = np.array([i for i, name in enumerate(names) if name.startswith(active_prefix)])
    for attempt in range(attempts if attempts is not None else max(48, count*24)):
        proposal = initials[attempt % len(initials)].copy()
        if attempt >= len(initials):
            proposal += rng.normal(0, .35 if attempt % 3 else .75, len(proposal))
        proposal[physical_bounded] = np.clip(proposal[physical_bounded],
            physical_lower[physical_bounded], physical_upper[physical_bounded])
        physical.setJointState(proposal)
        komo = ry.KOMO(physical, phases=1, slicesPerPhase=1, kOrder=1, enableCollisions=True)
        komo.addControlObjective([], 0, .01)
        komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq, [10])
        komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.ineq, [100], [0])
        komo.addObjective([], ry.FS.position, [gripper], ry.OT.eq, [100], target)
        komo.addObjective([], ry.FS.quaternion, [gripper], ry.OT.eq, [100], quaternion)
        komo.initWithConstant(proposal)
        solver = ry.NLP_Solver(komo.nlp(), verbose=0)
        solver.setOptions(verbose=0, stopTolerance=1e-8)
        solver.solve()
        p = komo.getPath()[0].copy()
        q = p[lifted_indices]
        C.setJointState(q)
        C.computeCollisions()
        lower, upper = C.getJointLimits()
        bounded = lower < upper
        collision = any(d < -1e-5 for _, _, d in C.getCollisions())
        error = np.linalg.norm(C.getFrame(gripper).getPosition()-target)
        orientation = C.getFrame(gripper).getQuaternion()
        orientation_error = min(np.linalg.norm(orientation-quaternion),
                                np.linalg.norm(orientation+quaternion))
        if (not collision and error < 1e-7 and orientation_error < 1e-7
                and np.all(q[bounded] >= lower[bounded]-1e-8)
                and np.all(q[bounded] <= upper[bounded]+1e-8)):
            if all(np.linalg.norm(q[active]-old[active]) > .25 for old in solutions):
                solutions.append(q.copy())
                if len(solutions) == count:
                    C.setJointState(solutions[0])
                    return solutions
    raise RuntimeError(f'Only {len(solutions)}/{count} distinct collision-free fixed-pose '
                       f'keyframes for {gripper} at {target}')


def make_ur5_mixed_assembly_env(
    num_layers=2, seed=31, obstacles=False, skip_ik: bool = False, num_ik: int = 1
):
    """Two table-mounted UR5s assemble supports individually and beams together."""
    from scipy.optimize import least_squares
    if num_layers not in (1, 2):
        raise ValueError('num_layers must be 1 or 2')
    C = ry.Config()
    C.addFrame('floor').setShape(ry.ST.box, [4, 4, .04]).setPosition([0, 0, -.02]).setColor([.86, .87, .88]).setContact(1)
    C.addFrame('table').setShape(ry.ST.box, [1.7, 1.1, .08]).setPosition([0, 0, .66]).setColor([.65, .58, .46]).setContact(1)
    for x in (-.73, .73):
        for y in (-.43, .43):
            C.addFrame(f'leg_{x}_{y}').setShape(ry.ST.box, [.07, .07, .62]).setPosition([x, y, .31]).setColor([.25, .28, .3]).setContact(1)
    if obstacles:
        # Fixture rails separate the supply areas from the assembly bay.
        for side in (-1, 1):
            C.addFrame(f'fixture_rail_{side}', 'table').setShape(ry.ST.box, [.76, .035, .16]).setPosition([0, side*.16, .78]).setColor([.38, .42, .46]).setContact(1)
    model = ASSET_ROOT / 'models/rai/ur5_vamp/ur5_vamp.g'
    for arm, x in enumerate((-.70, .70), 1):
        C.addFrame(f'mount_{arm}', 'table').setShape(ry.ST.box, [.18, .18, .06]).setPosition([x, 0, .73]).setColor([.3, .33, .36]).setContact(0)
        C.addFile(str(model), namePrefix=f'a{arm}_').setPosition([x, 0, .76]).setQuaternion([1, 0, 0, 0] if arm == 1 else [0, 0, 0, 1])
    home = C.getJointState().copy()
    # Small clearance avoids ambiguous coplanar support contacts.
    clearance = .0002
    operations = []
    for layer in range(num_layers):
        support_z = .70 + .04 + clearance + layer*(.08+.06+2*clearance)
        for arm, x in enumerate((-.23, .23), 1):
            obj = f'obj_support_{layer}_{arm}'
            source = [(-.42 if arm == 1 else .42), -.30+.60*layer, .74+clearance]
            target = [x, 0, support_z]
            C.addFrame(obj, 'table').setShape(ry.ST.box, [.065, .065, .08]).setPosition(source).setColor([.18, .52, .72]).setContact(1).setJoint(ry.JT.rigid)
            operations.append(dict(object=obj, arms=[arm], target=target, offsets=[[0, 0, .025]]))
        obj = f'obj_beam_{layer}'
        source = [0, -.32 if layer == 0 else .32, .73+clearance]
        target = [0, 0, support_z+.04+.03+clearance]
        C.addFrame(obj, 'table').setShape(ry.ST.box, [.68, .10, .06]).setPosition(source).setColor([.88, .48+.12*layer, .16]).setContact(1).setJoint(ry.JT.rigid)
        # Narrow handles allow the parallel grippers to grasp a wide beam.
        for arm, x in enumerate((-.30, .30), 1):
            C.addFrame(f'handle_{layer}_{arm}', obj).setShape(ry.ST.box, [.035, .025, .035]).setRelativePosition([x, 0, .0475]).setColor([.25, .27, .29]).setContact(1)
        operations.append(dict(object=obj, arms=[1, 2], target=target, offsets=[[-.30, 0, .06], [.30, 0, .06]]))
    originals = {op['object']: C.getFrame(op['object']).getPose().copy() for op in operations}
    C.setJointState(home)
    if skip_ik:
        scene = ry.Config()
        scene.addConfigurationCopy(C)
        return scene, []
    C.getJointState()
    lower, upper = C.getJointLimits()
    rng = np.random.default_rng(seed)
    targets = [C.addFrame(f'assembly_ik_target_{arm}') for arm in (1, 2)]

    # TODO: Replace this local IK implementation with the shared keyframe solver.
    def solve(center, op, initial):
        C.setJointState(initial)
        names = [name for name in C.getJointNames() if any(name.startswith(f'a{arm}_') for arm in op['arms'])]
        indices = [i for i, name in enumerate(C.getJointNames()) if name in names]
        for arm, offset in zip(op['arms'], op['offsets']):
            targets[arm-1].setPosition(np.asarray(center)+offset).setQuaternion([0, 1, 0, 0])
        def residual(q):
            C.setJointState(q, names)
            return np.concatenate([C.eval(ry.FS.poseDiff, [f'a{arm}_ur_gripper_center', targets[arm-1].name])[0] for arm in op['arms']])
        def jacobian(q):
            C.setJointState(q, names)
            return np.vstack([C.eval(ry.FS.poseDiff, [f'a{arm}_ur_gripper_center', targets[arm-1].name])[1][:, indices] for arm in op['arms']])
        bounds = (lower[indices], upper[indices])
        bad = []
        for attempt in range(40):
            q0 = initial[indices] if attempt == 0 else rng.uniform(*bounds)
            fit = least_squares(residual, np.clip(q0, bounds[0]+1e-8, bounds[1]-1e-8), jac=jacobian, bounds=bounds, max_nfev=160, gtol=1e-10, ftol=1e-10, xtol=1e-10)
            if np.linalg.norm(fit.fun) > 1e-6:
                continue
            C.setJointState(fit.x, names)
            C.computeCollisions()
            bad = [(a, b, d) for a, b, d in C.getCollisions() if d < -1e-4]
            if not bad:
                return C.getJointState().copy()
        raise RuntimeError(f'No IK for {op["object"]} at {center}; residual {np.linalg.norm(fit.fun)}; collisions {bad}')

    def solve_set(center, op, initial):
        q0 = solve(center, op, initial)
        if num_ik <= 1:
            return [q0]
        import itertools

        ik_rng = np.random.default_rng(int(np.sum(np.abs(q0) * 1e6)) % (2**31 - 1) + 17)
        k_arm = min(4, num_ik) if len(op['arms']) > 1 else num_ik
        arm_sets = []
        arm_indices = []
        for arm, offset in zip(op['arms'], op['offsets']):
            a_names = [name for name in C.getJointNames() if name.startswith(f'a{arm}_')]
            a_idx = [i for i, name in enumerate(C.getJointNames()) if name in a_names]
            arm_indices.append(a_idx)
            targets[arm - 1].setPosition(np.asarray(center) + offset).setQuaternion([0, 1, 0, 0])
            a_bounds = (lower[a_idx], upper[a_idx])

            def a_res(q, _arm=arm, _names=a_names):
                C.setJointState(q, _names)
                return C.eval(ry.FS.poseDiff, [f'a{_arm}_ur_gripper_center', targets[_arm - 1].name])[0]

            def a_jac(q, _arm=arm, _names=a_names, _idx=a_idx):
                C.setJointState(q, _names)
                return C.eval(ry.FS.poseDiff, [f'a{_arm}_ur_gripper_center', targets[_arm - 1].name])[1][:, _idx]

            C.setJointState(q0)
            x0 = q0[a_idx].copy()
            sols_a = [x0]
            flips = []
            if len(a_idx) == 6:
                for mask in (
                    (0.0, 0.0, -2.0 * x0[2], 0.0, 0.0, 0.0),
                    (np.pi, -np.pi - 2.0 * x0[1], -2.0 * x0[2], 0.0, 0.0, 0.0),
                    (0.0, 0.0, 0.0, np.pi, -2.0 * x0[4], np.pi),
                    (0.0, 0.0, -2.0 * x0[2], np.pi, -2.0 * x0[4], np.pi),
                ):
                    cand = (x0 + np.asarray(mask) + np.pi) % (2.0 * np.pi) - np.pi
                    flips.append(np.clip(cand, a_bounds[0] + 1e-8, a_bounds[1] - 1e-8))
            for att in range(max(36, 10 * k_arm)):
                if len(sols_a) >= k_arm:
                    break
                C.setJointState(q0)
                q_try = flips[att] if att < len(flips) else ik_rng.uniform(*a_bounds)
                fit = least_squares(
                    a_res,
                    np.clip(q_try, a_bounds[0] + 1e-8, a_bounds[1] - 1e-8),
                    jac=a_jac,
                    bounds=a_bounds,
                    max_nfev=140,
                    gtol=1e-9,
                    ftol=1e-9,
                    xtol=1e-9,
                )
                if np.linalg.norm(fit.fun) > 1e-6:
                    continue
                if any(float(np.max(np.abs(fit.x - s))) < 0.35 for s in sols_a):
                    continue
                C.setJointState(fit.x, a_names)
                C.computeCollisions()
                if not any(d < -1e-4 for _, _, d in C.getCollisions()):
                    sols_a.append(fit.x.copy())
            arm_sets.append(sols_a)

        out = [q0.copy()]
        combos = list(itertools.product(*(range(len(s)) for s in arm_sets)))
        combos.sort(key=lambda t: (sum(t), t))
        for idxs in combos:
            if all(k == 0 for k in idxs):
                continue
            if len(out) >= num_ik:
                break
            q = q0.copy()
            for a_idx, k, s_list in zip(arm_indices, idxs, arm_sets):
                q[a_idx] = s_list[k]
            C.setJointState(q)
            C.computeCollisions()
            if not any(d < -1e-4 for _, _, d in C.getCollisions()):
                out.append(q)
        C.setJointState(q0)
        return out

    previous = home.copy()
    for op in operations:
        obj = C.getFrame(op['object'])
        pick_set = solve_set(obj.getPosition(), op, previous)
        pick = pick_set[0]
        obj.unLink()
        obj.setParent(C.getFrame(f'a{op["arms"][0]}_ur_gripper_center'), True).setJoint(ry.JT.rigid)
        place_set = solve_set(op['target'], op, pick)
        place = place_set[0]
        obj.unLink()
        obj.setParent(C.getFrame('table'), True).setPosition(op['target']).setQuaternion([1, 0, 0, 0]).setJoint(ry.JT.rigid)
        op['pick'], op['place'] = pick, place
        op['pick_set'], op['place_set'] = pick_set, place_set
        previous = place
    for name, pose in originals.items():
        C.getFrame(name).setPosition(pose[:3]).setQuaternion(pose[3:]).setJoint(ry.JT.rigid)
    C.setJointState(home)
    C.computeCollisions()
    if any(d < -1e-4 for _, _, d in C.getCollisions()):
        raise RuntimeError('Assembly home configuration is in collision')
    for target in targets:
        C.delFrame(target.name)
    scene = ry.Config()
    scene.addConfigurationCopy(C)
    return scene, operations
