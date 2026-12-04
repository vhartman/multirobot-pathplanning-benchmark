"""verify_bundles.py BUNDLES_DIR GOALSETS_DIR: check every goal-set bundle as it lies in the handover folder.

Per bundle: the manifest's sha256 of problem.json and scene.g match, the bundle builds with scripts/paper's
frozen_inputs.build_env (which also checks scene.g against problem.json), and for the CoMotion scenes the conversion
works. For *_multi_ik, per GoalSet: goal 0 is the paper bundle's goal, every goal is inside the joint limits, gives
the same end-effector pose as goal 0 (position < 1e-6 m, rotation < 1e-6 rad; frame from goalsets/<scene>_goalsets.json),
and the robot (with what it holds, other robots ignored) is collision-free in the task's mode on rai and, where the
scene runs on CoMotion, after conversion. For *_cpbbest_ik / *_best_ik: every goal equals the multi_ik goal the
manifest's assignment names. Needs PYTHONPATH=<MRMG>/src:<MRMG>/scripts/paper.
"""
import hashlib, json, sys
from pathlib import Path

import numpy as np
import robotic as ry
from frozen_inputs import build_env, convert_env

ry.params_add({"disableGui": True})
B, GS = Path(sys.argv[1]), Path(sys.argv[2])
PAPER = Path(sys.argv[3]) if len(sys.argv) > 3 else None
RAI_ONLY = {"rai.mobile_strut", "rai.mobile_wall_four"}  # rounded boxes: no CoMotion conversion
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def rot_err(qa, qb):
    return 2 * np.arccos(min(1.0, abs(float(np.dot(qa / np.linalg.norm(qa), qb / np.linalg.norm(qb))))))


def task_modes(env):
    q = env.start_pos.state().copy(); mode = env.start_mode; modes = {}
    for k in env.sequence:
        t = env.tasks[k]; idx = np.concatenate([env.robot_idx[r] for r in t.robots])
        q = q.copy(); q[idx] = t.goal.goals[0] if hasattr(t.goal, "goals") else t.goal.goal
        modes[k] = mode
        if env.is_terminal_mode(mode):
            break
        nxt = env.get_next_modes(env.start_pos.from_flat(q), mode)
        if not nxt:
            break
        mode = nxt[0]
    return modes


failed = 0
for d in sorted(p for p in B.iterdir() if p.is_dir()):
    name = d.name; scene = name.rsplit("_", 2)[0] if name.endswith("_ik") else name
    for suf in ("_multi_ik", "_cpbbest_ik", "_best_ik"):
        if name.endswith(suf):
            scene, kind = name[: -len(suf)], suf.strip("_")
    man = json.loads((d / "manifest.json").read_text())
    problems = [f"hash {f}" for f, h in man["files"].items() if sha(d / f) != h]
    env, _ = build_env(B, name)
    cm = None
    if scene not in RAI_ONLY:
        cm = convert_env(env, "comotion", man)
    if kind == "multi_ik":
        rep = {r["task"]: r for r in json.loads((GS / f"{scene}_goalsets.json").read_text())}
        modes = task_modes(env)
        C = ry.Config(); C.addConfigurationCopy(env.C)
        n = 0
        paper = json.loads((PAPER / scene / "problem.json").read_text()) if PAPER else None
        for k, t in enumerate(env.tasks):
            if not hasattr(t.goal, "goals"):
                continue
            r = t.robots[0]; idx = env.robot_idx[r]; fr = rep[k]["frame"]
            if paper is not None and np.max(np.abs(np.asarray(t.goal.goals[0]) - np.asarray(paper["tasks"][k]["goal"]))) > 1e-12:
                problems.append(f"task {k}: goal 0 is not the paper goal")
            ref = None
            for j, g in enumerate(t.goal.goals):
                n += 1
                g = np.asarray(g, dtype=float)
                qq = env.start_pos.state().copy(); qq[idx] = g
                C.setJointState(qq); p = np.asarray(C.getFrame(fr).getPose(), dtype=float)
                ref = p if ref is None else ref
                if np.any(g < env.limits[0, idx] - 1e-9) or np.any(g > env.limits[1, idx] + 1e-9):
                    problems.append(f"task {k} goal {j}: outside limits")
                if np.linalg.norm(p[:3] - ref[:3]) > 1e-6 or rot_err(p[3:], ref[3:]) > 1e-6:
                    problems.append(f"task {k} goal {j}: pose differs from goal 0")
                if k in modes and not env.is_collision_free_for_robot(r, qq, modes[k]):
                    problems.append(f"task {k} goal {j}: collides on rai")
                if cm is not None and k in modes and not cm.is_collision_free_for_robot(r, qq, modes[k]):
                    problems.append(f"task {k} goal {j}: collides on CoMotion")
        info = f"{n} goals in {sum(hasattr(t.goal, 'goals') for t in env.tasks)} sets"
    else:
        multi = json.loads((B / f"{scene}_multi_ik" / "problem.json").read_text())
        asg = man[kind]["assignment"]
        for k, t in enumerate(env.tasks):
            if multi["tasks"][k]["goal_type"] != "GoalSet":
                continue
            want = np.asarray(multi["tasks"][k]["goal"][int(asg.get(str(k), 0))], dtype=float)
            if np.max(np.abs(np.asarray(t.goal.goal, dtype=float) - want)) > 1e-12:
                problems.append(f"task {k}: goal is not multi_ik goal {asg.get(str(k), 0)}")
        info = f"{sum(1 for v in asg.values() if v)} tasks off the original goal"
    failed += bool(problems)
    print(f"{name:40s} {'ok' if not problems else 'FAIL'}  {info}; backend {'rai' if cm is None else 'rai + CoMotion'}"
          + "".join(f"\n    {x}" for x in problems[:10]), flush=True)
print("all ok" if not failed else f"{failed} bundles failing")
sys.exit(1 if failed else 0)
