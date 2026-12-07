"""Render synchronized side-by-side Conservative vs. Reactive-10x MuJoCo-EGL MP4 videos.

Both planners are evaluated on pure ground-truth RAI against the SAME stochastic
realization timing, retimed at true physical velocity (`inactive_max_vel = 2.0 rad/s`
and exact skill `dt`), so any speedup / concurrent motion vs freezing is 100% honest
and directly comparable frame-by-frame.
"""
from __future__ import annotations

import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

EXPLORE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPLORE_ROOT / "src"))
sys.path.insert(0, str(EXPLORE_ROOT / "scripts"))
sys.path.insert(0, "/tmp/comotion-spiral-gjk-bounds-20261123")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from multi_robot_multi_goal_planning.problems import get_env_by_name
from multi_robot_multi_goal_planning.planners.rrt_skills_conservative import (
    RRTSkillsConservative,
    RRTSkillsConservativeConfig,
)
from multi_robot_multi_goal_planning.planners.termination_conditions import (
    RuntimeTerminationCondition,
)
from multi_robot_multi_goal_planning.planners.rrt_skills_reactive import (
    ReactiveRoadmap,
    active_skill_tasks,
)
from multi_robot_multi_goal_planning.planners.reactive_batched import batched_reactive_plan
from multi_robot_multi_goal_planning.planners.reactive_policy import ReactiveExecutor
from run_stochastic_experiments import build_reactive_configs

# Reuse clean MuJoCo mirror builder from render_stress_videos.py
from render_stress_videos import (
    ROBOT_COLORS,
    SKILL_HIGHLIGHT_RGBA,
    _build_mujoco_mirror,
    _load_font,
    _sync_mujoco_from_rai,
)

VIDEO_DIR = EXPLORE_ROOT / "videos"
ART_DIR = Path("/home/valentin/.gemini/antigravity/brain/7217502c-7ca6-40be-a584-827ea28f8ed2")

V_MAX = 2.0  # matches ReactiveRoadmapConfig.inactive_max_vel = 2.0 rad/s

COMPARE_SPECS = [
    dict(
        env_id="rai.stress_crossing_2r",
        slug="compare_crossing_2r",
        title="3D Bimodal Crossing Corridor (2R, 12 DoF)",
        budget=25.0,
        seed=0,
        cam=dict(lookat=[0.0, 0.22, 0.58], distance=2.25, azimuth=125.0, elevation=-27.0),
        playback_speed=1.2,
    ),
    dict(
        env_id="rai.stress_retry_grasp_2r",
        slug="compare_retry_grasp_2r",
        title="Stochastic Retry-Grasp 2R (12 DoF, p_fail=0.40)",
        budget=25.0,
        seed=0,
        cam=dict(lookat=[0.0, 0.22, 0.58], distance=2.25, azimuth=125.0, elevation=-27.0),
        playback_speed=1.8,
    ),
    dict(
        env_id="rai.stress_dep_multistack_6r_9b",
        slug="compare_multistack_6r_9b",
        title="6-Robot 9-Box 3-Tower DAG Stacking (36 DoF)",
        budget=35.0,
        seed=0,
        cam=dict(lookat=[0.0, -0.04, 0.56], distance=3.25, azimuth=132.0, elevation=-33.0),
        playback_speed=3.0,
    ),
]


def _retime_physical(env, path) -> Tuple[np.ndarray, np.ndarray]:
    """Compute true physical timestamps along a path at V_MAX = 2.0 rad/s & exact skill dt."""
    qs = np.asarray([s.q.state() for s in path], dtype=np.float64)
    times = [0.0]
    for k in range(len(path) - 1):
        m = path[k].mode
        dq = qs[k + 1] - qs[k]
        if path[k + 1].mode.task_ids != m.task_ids and np.linalg.norm(dq) < 1e-9:
            times.append(times[-1])
            continue
        max_d = 0.0
        off = 0
        for r in env.robots:
            d = env.robot_dims[r]
            nrm = float(np.linalg.norm(dq[off : off + d]))
            if nrm > max_d:
                max_d = nrm
            off += d
        sk_tasks = active_skill_tasks(env, m)
        dt_skill = float(sk_tasks[0].skill.dt) if sk_tasks else 0.0
        dt_geom = max_d / V_MAX
        times.append(times[-1] + max(dt_geom, dt_skill))
    return np.asarray(times, dtype=np.float64), qs


def _plan_conservative(env_id: str, budget_s: float, seed: int):
    random.seed(0)
    np.random.seed(0)
    env = get_env_by_name(env_id)
    env.cost_metric = "euclidean"
    env.cost_reduction = "max"
    env.cost_model = "time"
    env.set_collision_backend("comotion", sharp_boxes=True)

    random.seed(seed)
    np.random.seed(seed)
    pl = RRTSkillsConservative(env, config=RRTSkillsConservativeConfig())
    path, _ = pl.plan(ptc=RuntimeTerminationCondition(budget_s), optimize=True)
    env._collision_checker = None
    if path is None or len(path) < 2:
        return env, None
    return env, path


def _plan_reactive_10x(env_id: str, budget_s: float, seed: int):
    random.seed(0)
    np.random.seed(0)
    env = get_env_by_name(env_id)
    env.cost_metric = "euclidean"
    env.cost_reduction = "max"
    env.cost_model = "time"
    env.set_collision_backend("comotion", sharp_boxes=True)

    random.seed(seed)
    np.random.seed(seed)
    first_batch = min(8.0, max(2.5, 0.12 * budget_s))
    opts = {
        "inactive_k_max": 10,
        "inactive_max_vel": V_MAX,
        "n_mc": 500,
        "decision_frequency": 10,
        "nature_state": "position_time",
        "rrg_inactive_transition_source": "random_tree",
        "bin_tol_floor": 0.1,
        "vi_max_iters": 100,
        "rrg_runtime": min(500.0, max(30.0, 0.5 * budget_s)),
        "first_batch_seconds": first_batch,
        "batch_seconds": 0.75 * first_batch,
        "absorb_seconds": min(90.0, max(15.0, 0.15 * budget_s)),
        "shortcut_modes_per_round": 8,
        "inactive_n_samples": 300,
        "growth_shortcutting": True,
        "skill_epoch_distance_weight": 0.01,
    }
    rc, mc, sc, bc = build_reactive_configs(opts, budget_s, "time", env)
    rc.fast_phase_a_seed = True
    rc.fast_phase_a_n_seeds = 4
    rc.fast_phase_a_seed_seconds = min(4.0, 0.5 * first_batch)
    rc.fast_phase_a_rrg_burst = min(1.5, 0.25 * first_batch)
    mc.use_numba_vi = True
    mc.lazy_swept_edge_check = True

    rm = ReactiveRoadmap(env, rc)
    mdp, _ = batched_reactive_plan(rm, mc, sc, bc, deadline=time.time() + budget_s)
    env._collision_checker = None
    ex = ReactiveExecutor(mdp, shortcut_iters=0)
    good = []
    for trial in range(18):
        random.seed(2000 + trial)
        np.random.seed(2000 + trial)
        res = ex.run()
        if res.reached_goal and res.failure is None:
            good.append(res)
    assert good, f"No pure-RAI rollout succeeded on {env_id}!"
    good.sort(key=lambda r: r.cost)
    return env, good[len(good) // 2].path


def _sample_state(path, times, qs, ts: float):
    if ts >= times[-1]:
        return qs[-1], path[-1].mode, True
    idx = int(np.searchsorted(times, ts, side="right")) - 1
    idx = max(0, min(len(path) - 2, idx))
    dt_seg = times[idx + 1] - times[idx]
    if path[idx].mode.task_ids == path[idx + 1].mode.task_ids and dt_seg > 1e-9:
        u = np.clip((ts - times[idx]) / dt_seg, 0.0, 1.0)
        q_now = (1.0 - u) * qs[idx] + u * qs[idx + 1]
    else:
        q_now = qs[idx]
    return q_now, path[idx].mode, False


def render_pair(spec: dict):
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    eid = spec["env_id"]
    print(f"\n=== Side-by-Side: {eid} ===", flush=True)
    env_c, path_c = _plan_conservative(eid, spec["budget"], spec["seed"])
    env_r, path_r = _plan_reactive_10x(eid, spec["budget"], spec["seed"])

    times_r, qs_r = _retime_physical(env_r, path_r)
    t_r = float(times_r[-1])
    if path_c is not None:
        times_c, qs_c = _retime_physical(env_c, path_c)
        t_c = float(times_c[-1])
    else:
        times_c, qs_c, t_c = None, None, 0.0

    t_max = max(t_r, t_c)
    print(f"  Physical duration: Conservative={'FAIL' if path_c is None else f'{t_c:.2f}s'} vs Reactive-10x={t_r:.2f}s", flush=True)

    W_half, H = 760, 520
    W_full = 2 * W_half
    m_c, d_c, tr_c = _build_mujoco_mirror(env_c)
    m_r, d_r, tr_r = _build_mujoco_mirror(env_r)
    rend_c = mujoco.Renderer(m_c, height=H, width=W_half)
    rend_r = mujoco.Renderer(m_r, height=H, width=W_half)

    cam = mujoco.MjvCamera()
    cam.lookat[:] = spec["cam"]["lookat"]
    cam.distance = spec["cam"]["distance"]
    cam.azimuth = spec["cam"]["azimuth"]
    cam.elevation = spec["cam"]["elevation"]

    fps = 30
    video_dur = np.clip(t_max / spec["playback_speed"], 6.0, 16.0)
    n_frames = int(round(video_dur * fps))
    sample_ts = np.linspace(0.0, t_max, n_frames)

    mp4_path = VIDEO_DIR / f"{spec['slug']}.mp4"
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W_full}x{H}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "20", "-preset", "fast", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    r_to_i = {r: i for i, r in enumerate(env_r.robots)}
    f_title = _load_font(18, bold=True)
    f_sub = _load_font(14, bold=True)
    f_sm = _load_font(12, bold=False)

    key_fracs = [0.12, 0.38, 0.68, 0.92]
    key_idx = [int(round(f * (n_frames - 1))) for f in key_fracs]
    keyframes = []

    for fi, ts in enumerate(sample_ts):
        # Right: Reactive-10x
        qr, mr, done_r = _sample_state(path_r, times_r, qs_r, ts)
        sk_r = active_skill_tasks(env_r, mr) if not done_r else []
        act_r = {r_to_i[r] for t in sk_r for r in t.robots if r in r_to_i}
        _sync_mujoco_from_rai(env_r, m_r, d_r, tr_r, qr, mr, act_r)
        rend_r.update_scene(d_r, camera=cam)
        rgb_r = rend_r.render()

        # Left: Conservative
        if path_c is not None:
            qc, mc, done_c = _sample_state(path_c, times_c, qs_c, ts)
            sk_c = active_skill_tasks(env_c, mc) if not done_c else []
            act_c = {r_to_i[r] for t in sk_c for r in t.robots if r in r_to_i}
            _sync_mujoco_from_rai(env_c, m_c, d_c, tr_c, qc, mc, act_c)
            rend_c.update_scene(d_c, camera=cam)
            rgb_c = rend_c.render()
        else:
            q0 = env_c.get_start_pos().state()
            _sync_mujoco_from_rai(env_c, m_c, d_c, tr_c, q0, env_c.get_start_mode(), set())
            rend_c.update_scene(d_c, camera=cam)
            rgb_c = (rend_c.render().astype(np.float32) * 0.45).astype(np.uint8)
            done_c, sk_c = False, []

        combo = np.concatenate([rgb_c, rgb_r], axis=1)
        img = Image.fromarray(combo)
        draw = ImageDraw.Draw(img, "RGBA")

        # Divider line
        draw.line([(W_half, 0), (W_half, H)], fill=(30, 35, 45, 255), width=3)
        # Top shared header bar
        draw.rectangle([0, 0, W_full, 58], fill=(18, 22, 30, 225))
        draw.text((16, 7), f"CONSERVATIVE (Open-Loop)  —  {spec['title']}", fill=(248, 178, 112, 255), font=f_title)
        draw.text((W_half + 16, 7), f"REACTIVE-10x (Closed-Loop MDP)  —  {spec['title']}", fill=(110, 232, 185, 255), font=f_title)

        # Left status
        if path_c is None:
            l_txt = "FAILED TO SOLVE (conservative swept volume infeasible)"
            l_col = (235, 85, 75, 255)
        elif done_c:
            l_txt = f"DONE in {t_c:.2f}s"
            l_col = (120, 220, 150, 255)
        else:
            l_txt = f"t = {min(ts, t_c):5.2f}s / {t_c:5.2f}s   |   {'SKILL ACTIVE (bystanders constrained)' if sk_c else 'Geometric transit'}"
            l_col = (230, 235, 240, 255)
        draw.text((16, 33), l_txt, fill=l_col, font=f_sm)

        # Right status
        if done_r:
            r_txt = f"DONE in {t_r:.2f}s" + (f"  ({t_c / t_r:.2f}x faster!)" if (path_c is not None and t_c > t_r) else "")
            r_col = (110, 245, 185, 255)
        else:
            r_txt = f"t = {min(ts, t_r):5.2f}s / {t_r:5.2f}s   |   {'SKILL ACTIVE (bystanders react at 2 rad/s)' if sk_r else 'Geometric transit'}"
            r_col = (230, 235, 240, 255)
        draw.text((W_half + 16, 33), r_txt, fill=r_col, font=f_sm)

        if done_r and (path_c is None or not done_c):
            draw.rounded_rectangle([W_full - 185, 72, W_full - 18, 108], radius=6, fill=(24, 158, 114, 230))
            draw.text((W_full - 170, 81), f"FINISHED {t_r:.1f}s ✓", fill=(255, 255, 255, 255), font=f_sub)
        if path_c is None:
            draw.rounded_rectangle([W_half // 2 - 140, H // 2 - 22, W_half // 2 + 140, H // 2 + 22], radius=8, fill=(190, 42, 36, 230))
            draw.text((W_half // 2 - 122, H // 2 - 10), "CONSERVATIVE: INFEASIBLE", fill=(255, 255, 255, 255), font=f_sub)

        frame = np.asarray(img)
        proc.stdin.write(frame.tobytes())
        if fi in key_idx:
            keyframes.append(frame.copy())

    proc.stdin.close()
    proc.wait()
    rend_c.close()
    rend_r.close()

    # Save 4-row keyframe comparison PNG in artifact dir
    sw, sh = 1280, 439
    strip = Image.new("RGB", (sw, 4 * sh), (18, 22, 30))
    for i, kf in enumerate(keyframes[:4]):
        strip.paste(Image.fromarray(kf).resize((sw, sh), Image.Resampling.LANCZOS), (0, i * sh))
    png_path = ART_DIR / f"{spec['slug']}_keyframes.png"
    strip.save(png_path)
    print(f"  Saved {mp4_path} ({mp4_path.stat().st_size // 1024} KB) + {png_path.name}", flush=True)


if __name__ == "__main__":
    for sp in COMPARE_SPECS:
        render_pair(sp)
