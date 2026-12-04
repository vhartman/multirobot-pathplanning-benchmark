"""filter_goalsets.py BUNDLES SCENE_DIR: drop GoalSet goals that fail check_goalsets' checks on the CoMotion
conversion (robot-only collision in the task's mode); goal 0 (the original) must pass. Rewrites problem.json and the
manifest hashes in place, records the dropped goals in the manifest."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import robotic as ry
from frozen_inputs import build_env, convert_env

ry.params_add({"disableGui": True})
root, scene = Path(sys.argv[1]), sys.argv[2]
d = root / scene
env, man = build_env(root, scene)
cm = convert_env(env, "comotion", man)
q = env.start_pos.state().copy(); mode = env.start_mode; modes = {}
for k in env.sequence:
    t = env.tasks[k]; idx = np.concatenate([env.robot_idx[r] for r in t.robots])
    q = q.copy(); q[idx] = t.goal.goals[0] if hasattr(t.goal, "goals") else t.goal.goal
    modes[k] = mode
    if env.is_terminal_mode(mode): break
    nxt = env.get_next_modes(env.start_pos.from_flat(q), mode)
    if not nxt: break
    mode = nxt[0]
meta = json.loads((d / "problem.json").read_text())
dropped = []
for k, t in enumerate(env.tasks):
    if not hasattr(t.goal, "goals"):
        continue
    r = t.robots[0]; idx = env.robot_idx[r]
    keep = []
    for j, g in enumerate(t.goal.goals):
        qq = env.start_pos.state().copy(); qq[idx] = g
        ok = cm.is_collision_free_for_robot(r, qq, modes[k])
        if j == 0 and not ok:
            raise SystemExit(f"original goal of task {k} fails on CoMotion")
        (keep.append(np.asarray(g).tolist()) if ok else dropped.append((k, j)))
    meta["tasks"][k]["goal"] = keep
    if len(keep) == 1:
        meta["tasks"][k]["goal_type"] = "SingleGoal"; meta["tasks"][k]["goal"] = keep[0]
(d / "problem.json").write_text(json.dumps(meta))
m = json.loads((d / "manifest.json").read_text())
m["files"] = {n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in ("problem.json", "scene.g")}
m.setdefault("multi_ik", {})["dropped_on_comotion"] = dropped
(d / "manifest.json").write_text(json.dumps(m, indent=1))
print(f"{scene}: dropped {dropped}")
