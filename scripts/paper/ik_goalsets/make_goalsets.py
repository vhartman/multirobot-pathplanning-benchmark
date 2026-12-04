"""make_goalsets.py SCENE OUT_DIR [--starts N] [--min-dist D]: a frozen paper bundle (benchmarks/paper/inputs/SCENE)
with every pick/place goal turned into a GoalSet of all IK solutions for the SAME gripper pose (same gripper-to-strut
transform, so the object placements do not change). Goal 0 of each set is the original goal.

Per task: the gripper frame's world pose at the original goal is the IK target; KOMO (position, then pose equality; joint limits;
damping 1e-2; only the task robot's joints free) from N random starts in the joint limits; a solution is kept if
  - FK reproduces the target pose (position < 1e-6 m, rotation angle < 1e-6 rad) and it is inside the joint limits,
  - after mapping every joint to the 2*pi-equivalent angle closest to the original goal (within limits), it differs
    from all kept solutions by more than D rad in some joint (default 0.05),
  - the robot (with what it holds) is collision-free against the world in the task's mode and the next mode
    (is_collision_free_for_robot: other robots ignored), other robots at the start pose.
Writes OUT_DIR/SCENE_multi_ik/{scene.g, problem.json, manifest.json} (FrozenRai format) and goalsets.json (per task
the solutions, their KOMO counts, distance to the original goal). Analysis tool; MRMG source via PYTHONPATH (with
scripts/paper for frozen_inputs)."""
import argparse, copy, hashlib, json, shutil, sys, time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("scene")
ap.add_argument("out", type=Path)
ap.add_argument("--inputs", type=Path, default=REPO_ROOT / "benchmarks/paper/inputs")
ap.add_argument("--starts", type=int, default=200)
ap.add_argument("--min-dist", type=float, default=0.05)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--ee-suffix", default=None, help="end-effector frame = robot name + this (for tasks without frames)")
ap.add_argument("--any-task", action="store_true", help="all single-robot tasks, not only pick/place (e.g. welding)")
ap.add_argument("--max-solutions", type=int, default=0,
                help="keep at most K per task (redundant robots): the original, then greedily the farthest (max-norm) "
                     "from the kept ones")
a = ap.parse_args()

import robotic as ry  # noqa: E402
from frozen_inputs import build_env  # noqa: E402

ry.params_add({"disableGui": True})
rng = np.random.default_rng(a.seed)
env, manifest = build_env(a.inputs, a.scene)
src = a.inputs / a.scene
meta = json.loads((src / "problem.json").read_text())
TWO_PI = 2 * np.pi


EE_SUFFIXES = ("gripper_center", "ur_vacuum", "vacuum", "gripper")


def ee_frame_of(r, frames):
    for suf in EE_SUFFIXES:
        names = [f for f in frames if f.startswith(r) and f.endswith(suf)]
        if names:
            return names[0]
    return None


# end effector per robot: from its tasks' frames (place tasks may list only object and target)
EE = {}
for t in env.tasks:
    for r in t.robots:
        f = ee_frame_of(r, t.frames or [])
        if f and r not in EE:
            EE[r] = f


def gripper_frame(task):
    r = task.robots[0]
    if a.ee_suffix:
        return r + a.ee_suffix
    return ee_frame_of(r, task.frames or []) or EE.get(r) or f"{r}gripper_center"


def fk_pose(C, joints_q, frame):
    C.setJointState(joints_q)
    return np.asarray(C.getFrame(frame).getPose(), dtype=float)


def rot_err(qa, qb):
    d = abs(float(np.dot(qa / np.linalg.norm(qa), qb / np.linalg.norm(qb))))
    return 2 * np.arccos(min(1.0, d))


def canonical(q, ref, lo, hi):
    """Each joint: the 2*pi-equivalent angle within [lo, hi] closest to ref (None if none in limits)."""
    out = q.copy()
    for j in range(len(q)):
        cands = [q[j] + k * TWO_PI for k in range(-3, 4) if lo[j] - 1e-9 <= q[j] + k * TWO_PI <= hi[j] + 1e-9]
        if not cands:
            return None
        out[j] = min(cands, key=lambda v: abs(v - ref[j]))
    return out


# modes along the original sequence: mode in which each task is active, and the one after
q_full = env.start_pos.state().copy()
mode = env.start_mode
task_modes = {}
for k in env.sequence:
    task = env.tasks[k]
    idx = np.concatenate([env.robot_idx[r] for r in task.robots])
    q_full = q_full.copy()
    q_full[idx] = task.goal.goal
    q_cfg = env.start_pos.from_flat(q_full)
    if not env.is_transition(q_cfg, mode):
        if env.is_terminal_mode(mode):
            break
        raise RuntimeError(f"original goal of task {k} is no transition")
    nxt = env.get_next_modes(q_cfg, mode)
    task_modes[k] = (mode, nxt[0] if nxt else None)
    if not nxt:
        break
    mode = nxt[0]

C = ry.Config()
C.addConfigurationCopy(env.C)
start = env.start_pos.state()
report, t0 = [], time.perf_counter()
for k, task in enumerate(env.tasks):
    if (task.type not in ("pick", "place") and not a.any_task) or len(task.robots) != 1:
        report.append({"task": k, "name": task.name, "skipped": "not a single-robot pick/place"}); continue
    r = task.robots[0]
    idx = env.robot_idx[r]
    lo, hi = env.limits[0, idx], env.limits[1, idx]
    g0 = np.asarray(task.goal.goal, dtype=float)
    frame = gripper_frame(task)
    qq = start.copy(); qq[idx] = g0
    target = fk_pose(C, qq, frame)
    joint_names = list(env.robot_joints[r])
    sols, counts, tried, converged = [g0.copy()], [0], 0, 0
    for s in range(a.starts):
        tried += 1
        Ck = ry.Config()
        Ck.addConfigurationCopy(C)
        tgt = Ck.addFrame("ik_target")
        tgt.setPosition(target[:3]); tgt.setQuaternion(target[3:])
        q0 = start.copy(); q0[idx] = rng.uniform(lo, hi)
        Ck.setJointState(q0)
        Ck.selectJoints(joint_names)
        # two stages (position, then full pose), damped Gauss-Newton: undamped runs from random starts stall
        for fs in (ry.FS.positionDiff, ry.FS.poseDiff):
            komo = ry.KOMO(Ck, 1.0, 1, 0, False)
            komo.addObjective([], fs, [frame, "ik_target"], ry.OT.eq, [1e1])
            komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq, [1e1])
            solver = ry.NLP_Solver(komo.nlp(), verbose=0)
            solver.setOptions(damping=1e-2, stopTolerance=1e-8)
            solver.solve()
            Ck.setJointState(komo.getPath()[0])
        qs = np.asarray(komo.getPath()[0], dtype=float)
        qf = start.copy(); qf[idx] = qs
        p = fk_pose(C, qf, frame)
        if np.linalg.norm(p[:3] - target[:3]) > 1e-6 or rot_err(p[3:], target[3:]) > 1e-6:
            continue
        if np.any(qs < lo - 1e-9) or np.any(qs > hi + 1e-9):
            continue
        converged += 1
        qc = canonical(qs, g0, lo, hi)
        if qc is None:
            continue
        d = [float(np.max(np.abs(qc - x))) for x in sols]
        if min(d) <= a.min_dist:
            counts[int(np.argmin(d))] += 1
            continue
        qcf = start.copy(); qcf[idx] = qc
        cfg = qcf  # is_collision_free_for_robot takes the flat array
        m_in, m_next = task_modes[k]
        ok = env.is_collision_free_for_robot(r, cfg, m_in) and (m_next is None or env.is_collision_free_for_robot(r, cfg, m_next))
        if not ok:
            continue
        sols.append(qc); counts.append(1)
    if a.max_solutions and len(sols) > a.max_solutions:
        keep = [0]
        while len(keep) < a.max_solutions:
            far = max((i for i in range(len(sols)) if i not in keep),
                      key=lambda i: min(float(np.max(np.abs(sols[i] - sols[j]))) for j in keep))
            keep.append(far)
        n_found = len(sols)
        sols = [sols[i] for i in keep]; counts = [counts[i] for i in keep]
        print(f"   kept {len(keep)} of {n_found} solutions", flush=True)
    # the original goal must pass the same check
    qcf = start.copy(); qcf[idx] = g0
    m_in, m_next = task_modes[k]
    g0_ok = env.is_collision_free_for_robot(r, qcf, m_in) and (m_next is None or env.is_collision_free_for_robot(r, qcf, m_next))
    report.append({"task": k, "name": task.name, "robot": r, "frame": frame, "n_solutions": len(sols),
                   "komo_converged": converged, "starts": tried, "hits_per_solution": counts, "original_ok": bool(g0_ok),
                   "dist_to_original": [float(np.max(np.abs(x - g0))) for x in sols],
                   "solutions": [x.tolist() for x in sols]})
    print(f"{k:2d} {task.name:28s} {len(sols)} solutions ({converged}/{tried} KOMO runs converged) "
          f"hits {counts} original ok {g0_ok}", flush=True)

out = a.out / f"{a.scene}_multi_ik"
out.mkdir(parents=True, exist_ok=True)
shutil.copy(src / "scene.g", out / "scene.g")
new = copy.deepcopy(meta)
for rec in report:
    if "solutions" in rec:
        new["tasks"][rec["task"]]["goal_type"] = "GoalSet"
        new["tasks"][rec["task"]]["goal"] = rec["solutions"]
(out / "problem.json").write_text(json.dumps(new))
man = json.loads((src / "manifest.json").read_text())
man["files"] = {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in ("problem.json", "scene.g")}
man["multi_ik"] = {"source_bundle": str(src), "source_manifest_sha256": hashlib.sha256((src / "manifest.json").read_bytes()).hexdigest(),
                   "starts": a.starts, "min_dist": a.min_dist, "seed": a.seed,
                   "solutions_per_task": {rec["name"]: rec.get("n_solutions") for rec in report}}
(out / "manifest.json").write_text(json.dumps(man, indent=1))
(a.out / f"{a.scene}_goalsets.json").write_text(json.dumps(report))
print(f"wrote {out} ({time.perf_counter() - t0:.0f} s)")
