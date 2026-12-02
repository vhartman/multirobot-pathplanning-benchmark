"""Manipulation tasks with simultaneous nonlinear constraints on shared joints."""

import numpy as np
import robotic as ry
from scipy.optimize import least_squares

from multi_robot_multi_goal_planning.assets import ASSET_ROOT
from ...core.registry import register
from ...core.goals import SingleGoal
from ...core.constraints import (
    AffineConfigurationSpaceEqualityConstraint,
    RelativeAffineTaskSpaceEqualityConstraint,
    RelativeAffineTaskSpaceInequalityConstraint,
    AffineRelativeFrameOrientationConstraint,
    AffineFrameOrientationConstraint,
    FrameAxisConeConstraint,
    relative_pose,
)
from ...planning_env import (
    BaseModeLogic,
    SequenceMixin,
    Task,
    ConstraintType,
    AgentType,
)
from ..base import rai_env


def _box(C, name, size, position, color, parent=""):
    return (
        C.addFrame(name, parent)
        .setShape(ry.ST.box, size)
        .setPosition(position)
        .setColor(color)
        .setContact(1)
    )


def _arm(C, number, position, quaternion=(1.0, 0.0, 0.0, 0.0)):
    C.addFile(
        str(ASSET_ROOT / "models/rai/ur5_vamp/ur5_vamp.g"), namePrefix=f"a{number}_"
    ).setPosition(position).setQuaternion(quaternion)
    return f"a{number}_ur_gripper_center"


def _collisions(C, exclusions=()):
    C.computeCollisions()
    return [
        (a, b, d)
        for a, b, d in C.getCollisions()
        if d < -1e-4 and frozenset((a, b)) not in exclusions
    ]


def _solve_pose(C, targets, initial, rng, indices=None, attempts=40, exclusions=()):
    """Solve fixed frame poses, preserving unselected coordinates and checking collisions."""
    initial = np.asarray(initial).copy()
    indices = np.arange(len(initial)) if indices is None else np.asarray(indices)
    work = ry.Config()
    work.addConfigurationCopy(C)
    work.getJointState()
    lo, hi = work.getJointLimits()[:, indices]
    target_names = []
    for i, (frame, pose) in enumerate(targets):
        name = f"keyframe_target_{i}"
        target = work.getFrame(name, False)
        if target is None:
            target = work.addFrame(name)
        target.setPosition(pose[:3]).setQuaternion(pose[3:])
        target_names.append((frame, name))

    def evaluate(x, jac=False):
        q = initial.copy()
        q[indices] = x
        work.setJointState(q)
        values = [work.eval(ry.FS.poseDiff, pair) for pair in target_names]
        if jac:
            return np.vstack([J[:, indices] for _, J in values])
        return np.concatenate([y for y, _ in values])

    bad = []
    error = np.inf
    for attempt in range(attempts):
        x = initial[indices] if attempt == 0 else rng.uniform(lo, hi)
        fit = least_squares(
            evaluate,
            np.clip(x, lo + 1e-9, hi - 1e-9),
            jac=lambda x: evaluate(x, True),
            bounds=(lo, hi),
            max_nfev=180,
            gtol=1e-10,
            ftol=1e-10,
            xtol=1e-10,
        )
        error = np.max(np.abs(fit.fun))
        if error > 1e-6:
            continue
        evaluate(fit.x)
        bad = _collisions(work, exclusions)
        if not bad:
            q_sol = work.getJointState().copy()
            C.setJointState(q_sol)
            return q_sol
    raise RuntimeError(
        f"No collision-free keyframe for {[f for f, _ in targets]}: residual={error:.3g}, collisions={bad}"
    )


def _relative_grasp(C, first, second, epsilon=1e-3):
    """Fix position and two frame axes; the remaining axis follows by orthogonality."""
    frames = [first, second]
    pose = relative_pose(*(C.getFrame(f).getPose() for f in frames))
    constraints = [
        RelativeAffineTaskSpaceEqualityConstraint(frames, np.eye(3, 7), pose, epsilon)
    ]
    for axis, feature in (("x", ry.FS.vectorXRel), ("y", ry.FS.vectorYRel)):
        value, _ = C.eval(feature, frames)
        constraints.append(
            AffineRelativeFrameOrientationConstraint(
                frames, axis, value.copy(), epsilon
            )
        )
    return constraints


def _finish(env):
    env.sequence = env._make_sequence_from_names([t.name for t in env.tasks])
    env.collision_tolerance = 0.001
    env.collision_resolution = 0.005
    BaseModeLogic.__init__(env)
    env.spec.constraints = ConstraintType.CONSTRAINED
    if not env.is_collision_free(env.start_pos, env.start_mode):
        raise RuntimeError("Initial configuration collides")


def _copy_scene(C):
    result = ry.Config()
    result.addConfigurationCopy(C)
    return result


def _reparent(C, obj, parent):
    C.getFrame(obj).unLink()
    C.getFrame(obj).setParent(C.getFrame(parent), True).setJoint(ry.JT.rigid)
    return _copy_scene(C)


def _down_pose(position):
    return np.r_[position, [0.0, 1.0, 0.0, 0.0]]


def _panel_standoffs(C, obj):
    """Rigid corner spacers support the 95 mm stack pitch above a 40 mm panel."""
    for i, (x, y) in enumerate(
        ((-0.18, -0.08), (-0.18, 0.08), (0.18, -0.08), (0.18, 0.08))
    ):
        C.addFrame(f"{obj}_standoff_{i}", obj).setShape(
            ry.ST.box, [0.025, 0.025, 0.0548]
        ).setRelativePosition([x, y, 0.0474]).setColor([0.38, 0.40, 0.43]).setContact(1)


def _single_transfer(C, operation, previous, robots, grippers, indices, rng):
    """An ordinary single-arm task; other arms are not fixed by its goal."""
    obj, arm, destination, grasp_height = operation
    offset = np.array([0.0, 0.0, grasp_height])
    pick = _solve_pose(
        C,
        [(grippers[arm], _down_pose(C.getFrame(obj).getPosition() + offset))],
        previous,
        rng,
        indices[arm],
    )
    tasks = [
        Task(
            "pick_" + obj,
            [robots[arm]],
            SingleGoal(pick[indices[arm]].copy()),
            "pick",
            frames=[grippers[arm], obj],
        )
    ]
    C = _reparent(C, obj, grippers[arm])
    place = _solve_pose(
        C, [(grippers[arm], _down_pose(destination + offset))], pick, rng, indices[arm]
    )
    tasks.append(
        Task(
            "place_" + obj,
            [robots[arm]],
            SingleGoal(place[indices[arm]].copy()),
            "place",
            frames=["table", obj],
        )
    )
    return _reparent(C, obj, "table"), tasks, place.copy()


def _build_cabinet_scene(opening_degrees=65.0, keyframe_seed=31, skip_ik=False):
    """Construct the cabinet, arm a1, passive hinge, and continuous open/close keyframes."""
    if not 5.0 <= opening_degrees <= 85.0:
        raise ValueError("opening_degrees must lie between 5 and 85")
    C = ry.Config()
    _box(C, "floor", [3.0, 3.0, 0.04], [0, 0, -0.02], [0.86, 0.87, 0.88])
    _box(C, "pedestal", [0.25, 0.25, 0.7], [0, -0.5, 0.35], [0.32, 0.35, 0.38])
    gripper = _arm(C, 1, [0, -0.5, 0.74])
    exclusions = {frozenset(("handle", f"a1_ur_finger{i}")) for i in (1, 2)}
    C.addFrame("cabinet")
    _box(
        C,
        "cabinet_back",
        [0.54, 0.035, 0.56],
        [0, 0.58, 1.02],
        [0.65, 0.68, 0.71],
        "cabinet",
    )
    for side in (-1, 1):
        _box(
            C,
            f"cabinet_side_{side}",
            [0.025, 0.30, 0.56],
            [side * 0.27, 0.43, 1.02],
            [0.65, 0.68, 0.71],
            "cabinet",
        )
        _box(
            C,
            f"cabinet_shelf_{side}",
            [0.54, 0.30, 0.025],
            [0, 0.43, 1.02 + side * 0.28],
            [0.65, 0.68, 0.71],
            "cabinet",
        )
    for side in (-1, 1):
        _box(
            C,
            f"cabinet_leg_{side}",
            [0.045, 0.045, 0.725],
            [side * 0.24, 0.52, 0.3625],
            [0.35, 0.38, 0.42],
            "cabinet",
        )
    C.addFrame("hinge_mount", "cabinet").setPosition([-0.25, 0.26, 1.02])
    C.addFrame("a1_door_hinge", "hinge_mount").setJoint(
        ry.JT.hingeZ, limits=[-np.deg2rad(opening_degrees), 0.0]
    )
    C.addFrame("door", "a1_door_hinge").setShape(
        ry.ST.box, [0.50, 0.025, 0.50]
    ).setRelativePosition([0.25, 0, 0]).setColor([0.35, 0.55, 0.70]).setContact(1)
    C.addFrame("handle", "door").setShape(
        ry.ST.capsule, [0.10, 0.009]
    ).setRelativePosition([0.18, -0.07, 0]).setColor([0.2, 0.22, 0.24]).setContact(1)
    C.addFrame("handle_grasp", "handle").setRelativeQuaternion(
        [np.sqrt(0.5), -np.sqrt(0.5), 0, 0]
    )
    home = C.getJointState().copy()
    names = C.getJointNames()
    hinge = names.index("a1_door_hinge")
    if skip_ik:
        return C, home, hinge, None, None, None, exclusions
    arm_indices = [i for i in range(len(home)) if i != hinge]
    rng = np.random.default_rng(keyframe_seed)
    lower, upper = C.getJointLimits()
    for branch in range(16):
        initial = home.copy()
        if branch:
            initial[arm_indices] = rng.uniform(lower[arm_indices], upper[arm_indices])
        C.setJointState(initial)
        try:
            pick = _solve_pose(
                C,
                [(gripper, C.getFrame("handle_grasp").getPose())],
                initial,
                rng,
                arm_indices,
                exclusions=exclusions,
            )
            closure = _relative_grasp(C, "handle_grasp", gripper)
            opened = pick.copy()
            for angle in np.linspace(0.0, -np.deg2rad(opening_degrees), 27)[1:]:
                opened[hinge] = angle
                C.setJointState(opened)
                candidate = _solve_pose(
                    C,
                    [(gripper, C.getFrame("handle_grasp").getPose())],
                    opened,
                    rng,
                    arm_indices,
                    attempts=1,
                    exclusions=exclusions,
                )
                if np.linalg.norm(candidate - opened) > 0.5:
                    raise RuntimeError("Discontinuous cabinet IK branch")
                opened = candidate
            break
        except RuntimeError:
            if branch == 15:
                raise RuntimeError("No continuous collision-free cabinet grasp branch")
    C.setJointState(home)
    return C, home, hinge, pick, opened, closure, exclusions


@register("rai.ur5_cabinet")
class UR5Cabinet(SequenceMixin, rai_env):
    """Approach a hinged door, open it while grasping its handle, then retreat.

    The arm's configuration includes the passive hinge coordinate. It is fixed
    during approach/retreat and coupled to the gripper by a relative-pose
    constraint during opening. The door is never reparented to the gripper.
    """

    def __init__(self, opening_degrees=65.0, keyframe_seed=31, skip_ik=False):
        C, home, hinge, pick, opened, closure, exclusions = _build_cabinet_scene(
            opening_degrees, keyframe_seed, skip_ik=skip_ik
        )
        if skip_ik:
            self.C, self.robots = C, ["a1"]
            self.collision_exclusions = exclusions
            rai_env.__init__(self)
            self.tasks = []
            self.constraints = []
            return
        terminal = home.copy()
        terminal[hinge] = opened[hinge]
        C.setJointState(terminal)
        if _collisions(C, exclusions):
            raise RuntimeError("Cabinet retreat goal collides")
        C.setJointState(home)
        if _collisions(C, exclusions):
            raise RuntimeError("Cabinet initial configuration collides")
        self.C, self.robots = C, ["a1"]
        self.collision_exclusions = exclusions
        rai_env.__init__(self)
        self.spec.agent_type = AgentType.SINGLE_AGENT
        row = np.zeros((1, len(home)))
        row[0, hinge] = 1.0
        self.tasks = [
            Task(
                "grasp_handle",
                self.robots,
                SingleGoal(pick),
                constraints=[
                    AffineConfigurationSpaceEqualityConstraint(
                        row, np.array([0.0]), 1e-8
                    )
                ],
            ),
            Task("open_door", self.robots, SingleGoal(opened), constraints=closure),
            Task(
                "terminal",
                self.robots,
                SingleGoal(terminal),
                constraints=[
                    AffineConfigurationSpaceEqualityConstraint(
                        row, np.array([opened[hinge]]), 1e-8
                    )
                ],
            ),
        ]
        _finish(self)


@register("rai.ur5_cabinet_stocking")
class UR5CabinetStocking(SequenceMixin, rai_env):
    """Open a cabinet, store objects on its shelf, and close the door again.

    Arm a1 operates the door and arm a2 stocks the shelf. Every non-terminal
    task constrains only the involved arm, leaving the other arm free. Handle
    closure is active only during opening/closing; otherwise the passive hinge
    is held fixed by an affine equality.
    """

    def __init__(self, num_objects=2, opening_degrees=65.0, keyframe_seed=31, skip_ik=False):
        if num_objects not in (1, 2):
            raise ValueError("num_objects must be 1 or 2")
        C, home_a1, hinge, handle_closed_a1, opened_a1, closure, exclusions = (
            _build_cabinet_scene(opening_degrees, keyframe_seed, skip_ik=skip_ik)
        )
        gripper = _arm(C, 2, [0.68, -0.20, 0.90], [0, 0, 0, 1])
        _box(
            C,
            "stocking_pedestal",
            [0.20, 0.20, 0.86],
            [0.68, -0.20, 0.43],
            [0.32, 0.35, 0.38],
        )
        home = C.getJointState().copy()
        names = list(C.getJointNames())
        a1_indices = np.array([i for i, n in enumerate(names) if n.startswith("a1_")])
        a2_indices = np.array([i for i, n in enumerate(names) if n.startswith("a2_")])
        hinge = names.index("a1_door_hinge")
        _box(
            C,
            "supply_table",
            [0.48, 0.35, 0.06],
            [0.52, -0.48, 0.79],
            [0.64, 0.56, 0.44],
        )
        _box(
            C,
            "storage_shelf",
            [0.50, 0.26, 0.025],
            [0, 0.43, 0.86],
            [0.65, 0.68, 0.71],
            "cabinet",
        )
        orientation = np.array([0.5, -0.5, -0.5, -0.5])
        for i in range(num_objects):
            obj = f"obj_shelf_{i}"
            _box(
                C,
                obj,
                [0.07, 0.07, 0.08],
                [0.43 + 0.14 * i, -0.48, 0.8602],
                [0.85, 0.35 + 0.18 * i, 0.18],
                "supply_table",
            ).setJoint(ry.JT.rigid)
            C.addFrame(obj + "_handle", obj).setShape(
                ry.ST.capsule, [0.04, 0.008]
            ).setRelativePosition([0, -0.065, 0]).setRelativeQuaternion(
                [np.sqrt(0.5), 0, np.sqrt(0.5), 0]
            ).setColor(
                [0.25, 0.28, 0.3]
            ).setContact(
                1
            )
            exclusions.update(
                frozenset((obj + "_handle", f"a2_ur_finger{j}")) for j in (1, 2)
            )
        initial = _copy_scene(C)
        if skip_ik:
            self.C, self.robots = initial, ["a1", "a2"]
            self.collision_exclusions = exclusions
            rai_env.__init__(self)
            self.tasks = []
            self.constraints = []
            return
        opened = home.copy()
        opened[a1_indices] = opened_a1
        handle_closed = home.copy()
        handle_closed[a1_indices] = handle_closed_a1
        row = np.zeros((1, len(home)))
        row[0, hinge] = 1.0
        keep_open = AffineConfigurationSpaceEqualityConstraint(
            row, np.array([opened[hinge]]), 1e-8
        )
        keep_closed = AffineConfigurationSpaceEqualityConstraint(
            row, np.array([0.0]), 1e-8
        )
        rng = np.random.default_rng(keyframe_seed)
        robots = ["a1", "a2"]
        tasks = [
            Task(
                "grasp_handle",
                ["a1"],
                SingleGoal(handle_closed_a1.copy()),
                constraints=[keep_closed],
            ),
            Task(
                "open_door",
                ["a1"],
                SingleGoal(opened_a1.copy()),
                constraints=closure,
            ),
        ]
        # Witness keyframe state with door open and a1 parked clear of the shelf.
        retreat = home.copy()
        retreat[hinge] = opened[hinge]
        previous = retreat.copy()
        shelf_pose = None
        for i in range(num_objects):
            obj = f"obj_shelf_{i}"
            C.setJointState(previous)
            pick = _solve_pose(
                C,
                [
                    (
                        gripper,
                        np.r_[C.getFrame(obj + "_handle").getPosition(), orientation],
                    )
                ],
                previous,
                rng,
                a2_indices,
                exclusions=exclusions,
            )
            tasks.append(
                Task(
                    f"pick_{obj}",
                    ["a2"],
                    SingleGoal(pick[a2_indices].copy()),
                    "pick",
                    frames=[gripper, obj],
                )
            )
            C = _reparent(C, obj, gripper)
            target = np.array([0.06 + 0.11 * i, 0.405, 0.9127])
            # Choose a shelf goal on a branch that can withdraw through the opening.
            place = _solve_pose(
                C,
                [(gripper, np.r_[target + [0, -0.28, 0], orientation])],
                retreat if shelf_pose is None else shelf_pose,
                rng,
                a2_indices,
                exclusions=exclusions,
            )
            for offset in np.linspace(-0.28, -0.065, 6)[1:]:
                place = _solve_pose(
                    C,
                    [(gripper, np.r_[target + [0, offset, 0], orientation])],
                    place,
                    rng,
                    a2_indices,
                    exclusions=exclusions,
                )
            tasks.append(
                Task(
                    f"store_{obj}",
                    ["a2"],
                    SingleGoal(place[a2_indices].copy()),
                    "place",
                    frames=["storage_shelf", obj],
                )
            )
            shelf_pose = place.copy()
            C = _reparent(C, obj, "storage_shelf")
            previous = place.copy()
        for q in (opened, handle_closed, home):
            C.setJointState(q)
            if _collisions(C, exclusions):
                raise RuntimeError(
                    f"Stocked cabinet blocks handle or home goal: {_collisions(C, exclusions)}"
                )
        tasks.extend(
            [
                Task(
                    "regrasp_handle",
                    ["a1"],
                    SingleGoal(opened_a1.copy()),
                    constraints=[keep_open],
                ),
                Task(
                    "close_door",
                    ["a1"],
                    SingleGoal(handle_closed_a1.copy()),
                    constraints=closure,
                ),
                Task("terminal", robots, SingleGoal(home), constraints=[keep_closed]),
            ]
        )
        self.C, self.robots = initial, robots
        self.collision_exclusions = exclusions
        rai_env.__init__(self)
        self.manipulating_env = True
        self.spec.agent_type = AgentType.MULTI_AGENT
        self.tasks = tasks
        _finish(self)


@register(
    [
        ("rai.ur5_three_arm_panel", {}),
        ("rai.ur5_three_arm_assembly", {"num_panels": 3, "mixed_tasks": True}),
        ("rai.ur5_three_arm_carry", {"num_panels": 3, "three_arm_place": True}),
        (
            "rai.ur5_three_arm_assembly_carry",
            {"num_panels": 3, "mixed_tasks": True, "three_arm_place": True},
        ),
    ]
)
class UR5ThreeArmPanel(SequenceMixin, rai_env):
    """Two arms lift a panel, a third joins, and either a pair or all three place it.

    Single-arm and two-arm tasks constrain only the involved arms, leaving idle
    arms free. Only the synchronized three-arm handover/carry tasks and terminal
    constrain all three arms. The three-grasp phase uses A-B and B-C closure,
    without a redundant A-C equation.
    """

    def __init__(
        self,
        num_panels=2,
        max_tilt_degrees=20.0,
        keyframe_seed=31,
        mixed_tasks=False,
        three_arm_place=False,
        skip_ik=False,
    ):
        if num_panels not in (1, 2, 3):
            raise ValueError("num_panels must be 1, 2 or 3")
        if not 0 < max_tilt_degrees < 90:
            raise ValueError("max_tilt_degrees must lie between 0 and 90")
        C = ry.Config()
        _box(C, "floor", [4, 4, 0.04], [0, 0, -0.02], [0.86, 0.87, 0.88])
        _box(C, "table", [1.8, 1.8, 0.08], [0, 0, 0.66], [0.64, 0.56, 0.44])
        positions = [(-0.70, 0, 0.76), (0.70, 0, 0.76), (0, 0.70, 0.76)]
        quaternions = [(1, 0, 0, 0), (0, 0, 0, 1), (np.sqrt(0.5), 0, 0, -np.sqrt(0.5))]
        grippers = [
            _arm(C, i + 1, p, q) for i, (p, q) in enumerate(zip(positions, quaternions))
        ]
        offsets = [
            np.array([-0.22, 0, 0.065]),
            np.array([0.22, 0, 0.065]),
            np.array([0, 0.085, 0.065]),
        ]
        for i in range(num_panels):
            obj = f"obj_panel_{i}"
            _box(
                C,
                obj,
                [0.52, 0.22, 0.04],
                [0, -0.34, 0.7202 + 0.095 * (num_panels - 1 - i)],
                [0.86, 0.49 + 0.12 * i, 0.18],
                "table",
            ).setJoint(ry.JT.rigid)
            if mixed_tasks:
                _panel_standoffs(C, obj)
            for arm, offset in enumerate(offsets):
                C.addFrame(f"{obj}_handle_{arm}", obj).setShape(
                    ry.ST.box, [0.025, 0.025, 0.035]
                ).setRelativePosition(offset - [0, 0, 0.0125]).setColor(
                    [0.25, 0.28, 0.30]
                ).setContact(
                    1
                )
        preparation, finishing = [], []
        if mixed_tasks:
            support_targets = [
                (-0.22, 0, 0.7402),
                (0.22, 0, 0.7402),
                (0, 0.085, 0.7402),
            ]
            support_sources = [
                (-0.45, -0.32, 0.7402),
                (0.45, -0.32, 0.7402),
                (0, 0.40, 0.7402),
            ]
            cap_sources = [
                (-0.45, 0.28, 0.7202),
                (0.45, 0.28, 0.7202),
                (0.18, 0.40, 0.7202),
            ]
            top = 0.8004 + 0.095 * (num_panels - 1) + 0.02
            cap_targets = [
                (-0.12, -0.04, top + 0.0202),
                (0.12, -0.04, top + 0.0202),
                (0, -0.05, top + 0.0202),
            ]
            for arm in range(3):
                obj = f"obj_support_{arm}"
                _box(
                    C,
                    obj,
                    [0.055, 0.055, 0.08],
                    support_sources[arm],
                    [0.2, 0.48, 0.7],
                    "table",
                ).setJoint(ry.JT.rigid)
                preparation.append((obj, arm, np.array(support_targets[arm]), 0.025))
                obj = f"obj_cap_{arm}"
                _box(
                    C,
                    obj,
                    [0.045, 0.045, 0.04],
                    cap_sources[arm],
                    [0.3, 0.65, 0.45],
                    "table",
                ).setJoint(ry.JT.rigid)
                finishing.append((obj, arm, np.array(cap_targets[arm]), 0.015))
        initial = _copy_scene(C)
        home = C.getJointState().copy()
        previous = home.copy()
        robots = ["a1", "a2", "a3"]
        if skip_ik:
            self.C, self.robots = initial, robots
            rai_env.__init__(self)
            self.tasks = []
            self.constraints = []
            return
        names = C.getJointNames()
        indices = [
            np.array([j for j, n in enumerate(names) if n.startswith(r + "_")])
            for r in robots
        ]
        ab_idx = np.concatenate([indices[0], indices[1]])
        bc_idx = np.concatenate([indices[1], indices[2]])
        rng = np.random.default_rng(keyframe_seed)
        tasks = []

        def targets(center, arms):
            return [
                (grippers[a], _down_pose(np.asarray(center) + offsets[a])) for a in arms
            ]

        def solve(center, arms, q):
            return _solve_pose(
                C,
                targets(center, arms),
                q,
                rng,
                np.concatenate([indices[a] for a in arms]),
            )

        for op in preparation:
            C, new_tasks, previous = _single_transfer(
                C, op, previous, robots, grippers, indices, rng
            )
            tasks.extend(new_tasks)
        station_lift = station_join = None
        for i in range(num_panels):
            obj = f"obj_panel_{i}"
            previous = previous.copy() if station_lift is None else station_lift.copy()
            previous[indices[2]] = home[indices[2]]
            pick = solve(C.getFrame(obj).getPosition(), [0, 1], previous)
            tasks.append(
                Task(
                    f"pick_{obj}",
                    ["a1", "a2"],
                    SingleGoal(pick[ab_idx].copy()),
                    "pick",
                    frames=[grippers[0], obj],
                )
            )
            C = _reparent(C, obj, grippers[0])
            ab = _relative_grasp(C, grippers[0], grippers[1])
            tilt = FrameAxisConeConstraint(
                obj, "z", [0, 0, 1], np.deg2rad(max_tilt_degrees)
            )
            lifted = (
                solve([0, 0, 1.02], [0, 1], pick)
                if station_lift is None
                else station_lift.copy()
            )
            C.setJointState(lifted)
            if _collisions(C):
                raise RuntimeError("Panel lift station collides")
            station_lift = lifted.copy()
            joined = (
                solve([0, 0, 1.02], [2], lifted)
                if station_join is None
                else station_join.copy()
            )
            C.setJointState(joined)
            if _collisions(C):
                raise RuntimeError("Panel join station collides")
            station_join = joined.copy()
            tasks.append(
                Task(f"join_{obj}", robots, SingleGoal(joined), constraints=[*ab, tilt])
            )
            bc = _relative_grasp(C, grippers[1], grippers[2])
            if three_arm_place:
                place = solve(
                    [0, 0, 0.7204 + (0.08 if mixed_tasks else 0.0) + i * 0.095],
                    [0, 1, 2],
                    joined,
                )
                tasks.append(
                    Task(
                        f"place_{obj}",
                        robots,
                        SingleGoal(place),
                        "place",
                        frames=["table", obj],
                        constraints=[*ab, *bc, tilt],
                    )
                )
            else:
                carried = solve([0, 0.08, 1.08], [0, 1, 2], joined)
                tasks.append(
                    Task(
                        f"carry_three_{obj}",
                        robots,
                        SingleGoal(carried),
                        "pick",
                        frames=[grippers[1], obj],
                        constraints=[*ab, *bc, tilt],
                    )
                )
                C = _reparent(C, obj, grippers[1])
                standby = carried.copy()
                standby[indices[0]] = home[indices[0]]
                place = solve(
                    [0, 0, 0.7204 + (0.08 if mixed_tasks else 0.0) + i * 0.095],
                    [1, 2],
                    standby,
                )
                tasks.append(
                    Task(
                        f"place_{obj}",
                        ["a2", "a3"],
                        SingleGoal(place[bc_idx].copy()),
                        "place",
                        frames=["table", obj],
                        constraints=[*bc, tilt],
                    )
                )
            C = _reparent(C, obj, "table")
            previous = place
        for op in finishing:
            C, new_tasks, previous = _single_transfer(
                C, op, previous, robots, grippers, indices, rng
            )
            tasks.extend(new_tasks)
        C.setJointState(home)
        if _collisions(C):
            raise RuntimeError("Panel terminal configuration collides")
        self.C, self.robots = initial, robots
        rai_env.__init__(self)
        self.manipulating_env = True
        self.tasks = tasks + [Task("terminal", robots, SingleGoal(home))]
        _finish(self)


def _sorting_tray(C, name, center, size, rim_height, color):
    """A rigid tray with a 20 mm base and collision-active rims."""
    _box(C, name, [*size, 0.02], center, color, "table")
    for axis in range(2):
        for side in (-1, 1):
            dims = [*size, rim_height]
            dims[axis] = 0.015
            offset = [0.0, 0.0, 0.01 + rim_height / 2]
            offset[axis] = side * (size[axis] / 2 - 0.0075)
            C.addFrame(f"{name}_rim_{axis}_{side}", name).setShape(
                ry.ST.box, dims
            ).setRelativePosition(offset).setColor(color).setContact(1)


@register(
    [
        ("rai.carrier_two_objects_upright", {"upright": True}),
        ("rai.carrier_two_objects_tilt", {"upright": False}),
        ("rai.carrier_two_objects_upright_long", {"upright": True, "num_pairs": 4}),
        ("rai.carrier_two_objects_tilt_long", {"upright": False, "num_pairs": 4}),
        (
            "rai.carrier_sorting_upright",
            {"upright": True, "num_pairs": 4, "sorting": True},
        ),
        (
            "rai.carrier_sorting_tilt",
            {"upright": False, "num_pairs": 4, "sorting": True},
        ),
    ]
)
class CarrierTwoObjects(SequenceMixin, rai_env):
    """Carry two containers at once; both constraints share the carrier joints.

    Each round picks left (a1), picks right (a2) while a1 holds its container
    upright/tilted, then places left (a1) while both constraints are active,
    then places right (a2). Every pick/place goal constrains only the working
    13-coordinate arm+carrier chain; the idle arm stays free subject to the
    shared-carrier affine equality and any active carrying constraint.
    """

    def __init__(
        self,
        num_pairs=2,
        upright=True,
        max_tilt_degrees=20.0,
        obstacles=False,
        keyframe_seed=31,
        sorting=False,
        sharp_boxes=False,
        skip_ik=False,
    ):
        from .builders import make_carrier_openarm_scene, shared_carrier_matrix

        if num_pairs not in (1, 2, 3, 4):
            raise ValueError("num_pairs must be between 1 and 4")
        if not 0 < max_tilt_degrees < 90:
            raise ValueError("max_tilt_degrees must lie between 0 and 90")
        C = make_carrier_openarm_scene(sharp_boxes=sharp_boxes)
        _box(C, "table", [0.90, 1.25, 0.08], [0.90, 0, 1.10], [0.65, 0.58, 0.47])
        if obstacles:
            _box(
                C,
                "divider",
                [0.035, 0.70, 0.12],
                [0.90, 0, 1.20],
                [0.35, 0.40, 0.45],
                "table",
            )
        if sorting:
            # Mixed source colours inside a central walled tray; each round sorts one of each colour.
            source_xy = [
                ((0.76, -0.095), (1.14, 0.09)),
                ((1.02, 0.115), (0.88, -0.115)),
                ((0.88, 0.095), (1.02, -0.09)),
                ((1.14, -0.11), (0.76, 0.11)),
            ]
            _sorting_tray(
                C,
                "source_tray",
                [0.92, 0, 1.15],
                [0.60, 0.40],
                0.12,
                [0.52, 0.55, 0.58],
            )
            _sorting_tray(
                C,
                "orange_tray",
                [0.92, 0.48, 1.15],
                [0.64, 0.20],
                0.045,
                [0.80, 0.48, 0.31],
            )
            _sorting_tray(
                C,
                "blue_tray",
                [0.92, -0.48, 1.15],
                [0.64, 0.20],
                0.045,
                [0.31, 0.53, 0.74],
            )
        for pair in range(num_pairs):
            for arm, side in enumerate((1, -1)):
                obj = f"obj_container_{pair}_{arm}"
                _box(
                    C,
                    obj,
                    [0.045, 0.045, 0.14],
                    (
                        [*source_xy[pair][arm], 1.2302]
                        if sorting
                        else [
                            (
                                0.70 + 0.12 * pair
                                if num_pairs <= 2
                                else 0.66 + 0.11 * pair
                            ),
                            side * 0.29,
                            1.2102,
                        ]
                    ),
                    ([0.85, 0.36, 0.18] if arm == 0 else [0.2, 0.48, 0.8]),
                    "source_tray" if sorting else "table",
                ).setJoint(ry.JT.rigid)
        initial = _copy_scene(C)
        home = C.getJointState().copy()
        previous = home.copy()
        robots = ["a1", "a2"]
        if skip_ik:
            self.C, self.robots = initial, robots
            rai_env.__init__(self)
            self.tasks = []
            self.constraints = []
            return
        grippers = [r + "_gripper_center" for r in robots]
        names = list(C.getJointNames())
        indices = [
            np.array([j for j, n in enumerate(names) if n.startswith(r + "_")])
            for r in robots
        ]
        rng = np.random.default_rng(keyframe_seed)
        tasks = []
        sequence_names = []

        def solve(positions, q):
            # Solve deterministically on the 20 physical joints, then lift to 26.
            physical = _copy_scene(C)
            physical.getFrame("a2_mount").unLink()
            physical.getFrame("a2_mount").setParent(physical.getFrame("a1_body"), True)
            duplicates = {n: "a1_" + n[3:] for n in names if n.startswith("a2_ur_")}
            physical.selectJoints([n for n in names if n not in duplicates])
            reduced = list(physical.getJointNames())
            selected = [names.index(n) for n in reduced]
            lifted = [reduced.index(duplicates.get(n, n)) for n in names]
            physical.getJointState()
            lo, hi = physical.getJointLimits()
            target_frames = []
            for i, (gripper, pos) in enumerate(zip(grippers, positions)):
                tname = f"carrier_target_{i}"
                tf = physical.addFrame(tname)
                tf.setPosition(pos).setQuaternion([0.0, 1.0, 0.0, 0.0])
                target_frames.append((gripper, tname))

            def evaluate(x, jac=False):
                physical.setJointState(x)
                vals = [physical.eval(ry.FS.poseDiff, pair) for pair in target_frames]
                if jac:
                    return np.vstack([J for _, J in vals])
                return np.concatenate([y for y, _ in vals])

            for attempt in range(40):
                proposal = q[selected].copy()
                if attempt:
                    proposal += rng.normal(
                        0.0, 0.2 if attempt < 20 else 0.5, len(proposal)
                    )
                proposal = np.clip(proposal, lo + 1e-9, hi - 1e-9)
                fit = least_squares(
                    evaluate,
                    proposal,
                    jac=lambda x: evaluate(x, True),
                    bounds=(lo, hi),
                    max_nfev=200,
                    gtol=1e-10,
                    ftol=1e-10,
                    xtol=1e-10,
                )
                if np.max(np.abs(fit.fun)) > 1e-6:
                    continue
                result = fit.x[lifted].copy()
                C.setJointState(result)
                if not _collisions(C):
                    return result
            raise RuntimeError("No collision-free two-object carrier keyframe")

        def continue_ik(positions, q):
            """Follow nearby Cartesian targets to keep the chosen grasp branch."""
            C.setJointState(q)
            start = [C.getFrame(g).getPosition().copy() for g in grippers]
            steps = max(
                1,
                int(
                    np.ceil(
                        max(np.linalg.norm(p - s) for p, s in zip(positions, start))
                        / 0.05
                    )
                ),
            )
            for u in np.linspace(0.0, 1.0, steps + 1)[1:]:
                q = solve([(1 - u) * s + u * p for s, p in zip(start, positions)], q)
            return q

        def constraint(obj):
            if upright:
                return AffineFrameOrientationConstraint(
                    obj, "z", np.array([0.0, 0.0, 1.0]), 1e-3
                )
            return FrameAxisConeConstraint(
                obj, "z", [0, 0, 1], np.deg2rad(max_tilt_degrees)
            )

        for pair in range(num_pairs):
            objects = [f"obj_container_{pair}_{arm}" for arm in (0, 1)]
            grasp = [C.getFrame(obj).getPosition() + [0, 0, 0.085] for obj in objects]
            ready = [np.array([0.72, 0.29, 1.48]), np.array([0.72, -0.29, 1.48])]
            destinations = [
                np.array(
                    [
                        (1.08 + 0.12 * pair if num_pairs <= 2 else 0.72 + 0.11 * pair),
                        side * (0.38 if num_pairs <= 2 else 0.48),
                        1.3152 if sorting else 1.2952,
                    ]
                )
                for side in (1, -1)
            ]
            raised = [p + [0, 0, 0.20] for p in destinations]

            # Solve witness full states (keeping any held object upright), then
            # pin only the working arm+carrier chain in each task goal.
            pick_left = solve([grasp[0], ready[1]], previous)
            C = _reparent(C, objects[0], grippers[0])
            left = constraint(objects[0])

            pick_right = solve([ready[0], grasp[1]], pick_left)
            C = _reparent(C, objects[1], grippers[1])
            right = constraint(objects[1])

            if sorting:
                C.setJointState(pick_right)
                clearance = [C.getFrame(g).getPosition().copy() for g in grippers]
                for p in clearance:
                    p[2] = max(p[2], 1.56)
                # Witness continuation keeps compatible grasp branches without adding waypoints.
                lifted = continue_ik(clearance, pick_right)
                carried = continue_ik(raised, lifted)
            else:
                carried = pick_right

            place_left = (continue_ik if sorting else solve)(
                [destinations[0], raised[1]], carried
            )
            C = _reparent(C, objects[0], "orange_tray" if sorting else "table")

            place_right = (continue_ik if sorting else solve)(
                [raised[0], destinations[1]], place_left
            )
            C = _reparent(C, objects[1], "blue_tray" if sorting else "table")
            previous = place_right

            tasks.extend(
                [
                    Task(
                        f"pick_{objects[0]}",
                        ["a1"],
                        SingleGoal(pick_left[indices[0]].copy()),
                        "pick",
                        frames=[grippers[0], objects[0]],
                    ),
                    Task(
                        f"pick_{objects[1]}",
                        ["a2"],
                        SingleGoal(pick_right[indices[1]].copy()),
                        "pick",
                        frames=[grippers[1], objects[1]],
                    ),
                    Task(
                        f"place_{objects[0]}",
                        ["a1"],
                        SingleGoal(place_left[indices[0]].copy()),
                        "place",
                        frames=["orange_tray" if sorting else "table", objects[0]],
                        constraints=[left],
                    ),
                    Task(
                        f"place_{objects[1]}",
                        ["a2"],
                        SingleGoal(place_right[indices[1]].copy()),
                        "place",
                        frames=["blue_tray" if sorting else "table", objects[1]],
                        constraints=[right],
                    ),
                ]
            )
            sequence_names.extend(
                [
                    f"pick_{objects[0]}",
                    f"pick_{objects[1]}",
                    f"place_{objects[0]}",
                    f"place_{objects[1]}",
                ]
            )
        C.setJointState(home)
        if _collisions(C):
            raise RuntimeError("Carrier terminal configuration collides")
        self.C, self.robots = initial, robots
        rai_env.__init__(self)
        self.manipulating_env = True
        self.constraints = [
            AffineConfigurationSpaceEqualityConstraint(
                shared_carrier_matrix(), np.zeros(6), 1e-8
            )
        ]
        self.tasks = tasks + [Task("terminal", robots, SingleGoal(home))]
        self.sequence = self._make_sequence_from_names(sequence_names + ["terminal"])
        # Match _collisions()'s 0.1 mm keyframe tolerance on sharp-walled trays so
        # shortcuts cannot dig ~1 mm into rims where libccd MPR and exact SAT differ.
        self.collision_tolerance = 0.0001 if sorting else 0.001
        self.collision_resolution = 0.005
        BaseModeLogic.__init__(self)
        self.spec.constraints = ConstraintType.CONSTRAINED
        if not self.is_collision_free(self.start_pos, self.start_mode):
            raise RuntimeError("Initial configuration collides")


@register(
    [
        ("rai.ur5_panel_processing", {}),
        ("rai.ur5_panel_processing_batch", {"num_panels": 4, "batch": True}),
    ]
)
class UR5PanelProcessing(SequenceMixin, rai_env):
    """One arm carries a panel while another scans a seam relative to it.

    Pick and place tasks constrain only the carrying arm (a1), leaving the
    scanner arm (a2) free. The synchronized seam approach and scanning phases
    constrain both arms. During processing, the tool tip stays on an offset
    line in panel coordinates with its axis normal to the panel, while the
    panel obeys a tilt limit.
    """

    def __init__(
        self,
        num_panels=2,
        max_tilt_degrees=20.0,
        keyframe_seed=31,
        batch=False,
        grasp_yaw=None,
        skip_ik=False,
    ):
        if num_panels not in (1, 2, 3, 4):
            raise ValueError("num_panels must be between 1 and 4")
        if not 0 < max_tilt_degrees < 90:
            raise ValueError("max_tilt_degrees must lie between 0 and 90")
        yaw = (np.pi / 2 if batch else 0.0) if grasp_yaw is None else grasp_yaw

        def tool_pose(position):
            return np.r_[position, [0.0, np.cos(yaw / 2), np.sin(yaw / 2), 0.0]]

        C = ry.Config()
        _box(C, "floor", [4, 4, 0.04], [0, 0, -0.02], [0.86, 0.87, 0.88])
        _box(C, "table", [1.7, 1.2, 0.08], [0, 0, 0.66], [0.64, 0.56, 0.44])
        grippers = [
            _arm(C, 1, [-0.70, 0, 0.76]),
            _arm(C, 2, [0.50, 0, 0.80], [0, 0, 0, 1]),
        ]
        C.addFrame("scanner_rod", grippers[1]).setShape(
            ry.ST.capsule, [0.12, 0.006]
        ).setRelativePosition([0, 0, 0.07]).setColor([0.25, 0.28, 0.32]).setContact(1)
        C.addFrame("scanner_tip", grippers[1]).setShape(
            ry.ST.sphere, [0.008]
        ).setRelativePosition([0, 0, 0.14]).setColor([0.85, 0.18, 0.12]).setContact(1)
        grip_offset = np.array([-0.23, 0, 0.065])
        for i in range(num_panels):
            obj = f"obj_workpiece_{i}"
            _box(
                C,
                obj,
                [0.56, 0.22, 0.04],
                (
                    [0, -0.32, 0.7202 + 0.095 * (num_panels - 1 - i)]
                    if batch
                    else [0, (-0.32 if i == 0 else 0.32), 0.7202]
                ),
                [0.32, 0.58, 0.70],
                "table",
            ).setJoint(ry.JT.rigid)
            if batch:
                _panel_standoffs(C, obj)
            C.addFrame(f"{obj}_handle", obj).setShape(
                ry.ST.box, [0.025, 0.025, 0.035]
            ).setRelativePosition(grip_offset - [0, 0, 0.0125]).setColor(
                [0.25, 0.28, 0.30]
            ).setContact(
                1
            )
            C.addFrame(f"{obj}_seam", obj).setShape(
                ry.ST.box, [0.26, 0.008, 0.002]
            ).setRelativePosition([0.05, 0, 0.021]).setColor(
                [0.95, 0.65, 0.18]
            ).setContact(
                0
            )
        initial = _copy_scene(C)
        home = C.getJointState().copy()
        previous = home.copy()
        robots = ["a1", "a2"]
        if skip_ik:
            self.C, self.robots = initial, robots
            rai_env.__init__(self)
            self.tasks = []
            self.constraints = []
            return
        names = C.getJointNames()
        indices = [
            np.array([j for j, n in enumerate(names) if n.startswith(r + "_")])
            for r in robots
        ]
        rng = np.random.default_rng(keyframe_seed)
        tasks = []
        station_lifted = station_start = station_end = None
        center = np.array([0, 0, 1.02])

        for i in range(num_panels):
            obj = f"obj_workpiece_{i}"
            source = C.getFrame(obj).getPosition().copy()
            pick_seed = previous.copy() if station_lifted is None else station_lifted.copy()
            pick_seed[indices[1]] = home[indices[1]]
            if station_lifted is not None:
                # Approach above the source first so IK stays in the same wrist
                # branch (q4 = -pi/2) as the tilted carry/seam keyframes.
                above = np.array([source[0], source[1], center[2]])
                pick_seed = _solve_pose(
                    C,
                    [(grippers[0], tool_pose(above + grip_offset))],
                    pick_seed,
                    rng,
                    indices[0],
                )
            pick = _solve_pose(
                C,
                [(grippers[0], tool_pose(source + grip_offset))],
                pick_seed,
                rng,
                indices[0],
            )
            tasks.append(
                Task(
                    f"pick_{obj}",
                    ["a1"],
                    SingleGoal(pick[indices[0]].copy()),
                    "pick",
                    frames=[grippers[0], obj],
                )
            )
            C = _reparent(C, obj, grippers[0])
            tilt = FrameAxisConeConstraint(
                obj, "z", [0, 0, 1], np.deg2rad(max_tilt_degrees)
            )
            lifted = _solve_pose(
                C,
                [(grippers[0], tool_pose(center + grip_offset))],
                pick if station_lifted is None else station_lifted,
                rng,
                indices[0],
            )
            station_lifted = lifted.copy()
            start = _solve_pose(
                C,
                [("scanner_tip", tool_pose(center + [0.18, 0, 0.045]))],
                lifted if station_start is None else station_start,
                rng,
                indices[1],
            )
            station_start = start.copy()
            tasks.append(
                Task(
                    f"approach_seam_{i}", robots, SingleGoal(start), constraints=[tilt]
                )
            )
            position = RelativeAffineTaskSpaceEqualityConstraint(
                [obj, "scanner_tip"],
                np.eye(7)[[1, 2]],
                np.array([0, 0, 0.045, 1, 0, 0, 0]),
                1e-3,
            )
            normal = AffineRelativeFrameOrientationConstraint(
                ["scanner_tip", obj], "z", np.array([0.0, 0.0, -1.0]), 1e-3
            )
            bounds = np.zeros((2, 7))
            bounds[0, 0] = 1.0
            bounds[1, 0] = -1.0
            segment = RelativeAffineTaskSpaceInequalityConstraint(
                [obj, "scanner_tip"], bounds, np.array([0.181, 0.081])
            )
            end = _solve_pose(
                C,
                [("scanner_tip", tool_pose(center + [-0.08, 0, 0.045]))],
                start if station_end is None else station_end,
                rng,
                indices[1],
            )
            station_end = end.copy()
            tasks.append(
                Task(
                    f"process_seam_{i}",
                    robots,
                    SingleGoal(end),
                    constraints=[tilt, position, normal, segment],
                )
            )
            place_seed = end.copy() if batch else pick.copy()
            place_seed[indices[1]] = home[indices[1]]
            destination = np.array([0, 0.32, 0.7202 + 0.095 * i]) if batch else source
            place = _solve_pose(
                C,
                [(grippers[0], tool_pose(destination + grip_offset))],
                place_seed,
                rng,
                indices[0],
            )
            tasks.append(
                Task(
                    f"place_{obj}",
                    ["a1"],
                    SingleGoal(place[indices[0]].copy()),
                    "place",
                    frames=["table", obj],
                    constraints=[tilt],
                )
            )
            C = _reparent(C, obj, "table")
            previous = place
        C.setJointState(home)
        if _collisions(C):
            raise RuntimeError("Processing terminal configuration collides")
        self.C, self.robots = initial, robots
        rai_env.__init__(self)
        self.manipulating_env = True
        self.tasks = tasks + [Task("terminal", robots, SingleGoal(home))]
        _finish(self)
