"""check_goalsets.py BUNDLE_DIR SCENE_DIR_NAME: load the multi-IK bundle (FrozenRai), and for every GoalSet goal
check: within limits, gripper pose = that of goal 0 (FK on rai), robot collision-free (with what it holds) in the task's
mode on rai and after conversion to CoMotion (other robots at start, ignored by the robot-only check)."""
import sys
import numpy as np
import robotic as ry
from frozen_inputs import build_env, convert_env

ry.params_add({"disableGui": True})
env, man = build_env(sys.argv[1], sys.argv[2])
cm = convert_env(env, "comotion", man)
q = env.start_pos.state().copy(); mode = env.start_mode; modes = {}
for k in env.sequence:
    t = env.tasks[k]; idx = np.concatenate([env.robot_idx[r] for r in t.robots])
    q = q.copy(); g = t.goal.goals[0] if hasattr(t.goal, "goals") else t.goal.goal; q[idx] = g
    modes[k] = mode
    if env.is_terminal_mode(mode): break
    nxt = env.get_next_modes(env.start_pos.from_flat(q), mode)
    if not nxt: break
    mode = nxt[0]
C = ry.Config(); C.addConfigurationCopy(env.C)
bad, n = [], 0
for k, t in enumerate(env.tasks):
    if not hasattr(t.goal, "goals"): continue
    r = t.robots[0]; idx = env.robot_idx[r]; fr = next((f for f in t.frames if f.endswith("gripper_center")), f"{r}gripper_center")
    poses = []
    for j, g in enumerate(t.goal.goals):
        n += 1
        qq = env.start_pos.state().copy(); qq[idx] = g; C.setJointState(qq); poses.append(np.asarray(C.getFrame(fr).getPose()))
        lim = np.all(g >= env.limits[0, idx] - 1e-9) and np.all(g <= env.limits[1, idx] + 1e-9)
        pe = np.linalg.norm(poses[-1][:3] - poses[0][:3]); qe = 1 - abs(np.dot(poses[-1][3:], poses[0][3:]))
        rai_ok = env.is_collision_free_for_robot(r, qq, modes[k])
        cm_ok = cm.is_collision_free_for_robot(r, qq, modes[k]) if hasattr(cm, "is_collision_free_for_robot") else None
        if not (lim and pe < 1e-6 and qe < 1e-12 and rai_ok and cm_ok is not False):
            bad.append((k, j, bool(lim), float(pe), float(qe), bool(rai_ok), cm_ok))
print(f"{n} goals checked, {len(bad)} failing")
for b in bad: print("  task %d goal %d limits %s pos err %.1e rot err %.1e rai free %s comotion free %s" % b)
