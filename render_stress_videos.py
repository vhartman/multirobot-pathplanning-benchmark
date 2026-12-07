"""Plan and render MuJoCo-EGL MP4 videos & keyframe storyboards for all 5 new stress-test environments.

Each video replays a genuine closed-loop Reactive-10x rollout validated on pure RAI
(env._collision_checker = None), with active stochastic skill arms highlighted in amber/gold
and a clean HUD banner.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

EXPLORE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPLORE_ROOT / "src"))
sys.path.insert(0, str(EXPLORE_ROOT / "scripts"))
sys.path.insert(0, "/tmp/comotion-spiral-gjk-bounds-20261123")

import random
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from multi_robot_multi_goal_planning.problems import get_env_by_name
from multi_robot_multi_goal_planning.planners.rrt_skills_reactive import (
    ReactiveRoadmap,
    active_skill_tasks,
)
from multi_robot_multi_goal_planning.planners.reactive_batched import (
    batched_reactive_plan,
)
from multi_robot_multi_goal_planning.planners.reactive_policy import ReactiveExecutor
from run_stochastic_experiments import build_reactive_configs

VIDEO_DIR = EXPLORE_ROOT / "videos"
ART_DIR = Path("/home/valentin/.gemini/antigravity/brain/7217502c-7ca6-40be-a584-827ea28f8ed2")

# Distinct, colorblind-friendly robot link colors (RGBA)
ROBOT_COLORS = [
    (0.18, 0.44, 0.72, 1.0),  # a1: deep steel blue
    (0.12, 0.62, 0.47, 1.0),  # a2: emerald teal
    (0.84, 0.40, 0.14, 1.0),  # a3: burnt orange
    (0.55, 0.34, 0.70, 1.0),  # a4: amethyst purple
    (0.45, 0.65, 0.18, 1.0),  # a5: olive green
    (0.82, 0.24, 0.38, 1.0),  # a6: crimson rose
]
SKILL_HIGHLIGHT_RGBA = (0.96, 0.72, 0.10, 1.0)  # bright gold when running a stochastic skill

OBJ_PALETTE = [
    (0.86, 0.28, 0.22, 1.0),
    (0.20, 0.56, 0.86, 1.0),
    (0.24, 0.72, 0.38, 1.0),
    (0.92, 0.66, 0.18, 1.0),
    (0.68, 0.34, 0.78, 1.0),
    (0.16, 0.72, 0.74, 1.0),
    (0.90, 0.44, 0.20, 1.0),
    (0.52, 0.74, 0.26, 1.0),
    (0.82, 0.32, 0.58, 1.0),
]

ENV_SPECS = [
    dict(
        env_id="rai.stress_retry_grasp_2r",
        slug="stress_retry_grasp_2r",
        title="Stress 1: Retry-Grasp 2R (12 DoF)",
        subtitle="StochasticRetryGraspSkill (p_fail=0.40, up to 3 retract+retry loops)",
        budget=25.0,
        seed=0,
        pick_mode="longest",  # pick rollout with multiple grasp retries!
        cam=dict(lookat=[0.0, 0.22, 0.58], distance=2.25, azimuth=125.0, elevation=-27.0),
        playback_speed=2.0,
    ),
    dict(
        env_id="rai.stress_continuous_jitter_2r",
        slug="stress_continuous_jitter_2r",
        title="Stress 2: Continuous 3D Jitter 2R (12 DoF)",
        subtitle="ContinuousJitterEESkill (lognormal dur [1,4s] + 3D sin² joint wobble)",
        budget=30.0,
        seed=0,
        pick_mode="median",
        cam=dict(lookat=[0.0, 0.22, 0.58], distance=2.25, azimuth=125.0, elevation=-27.0),
        playback_speed=2.0,
    ),
    dict(
        env_id="rai.stress_coupled_3r_bystander",
        slug="stress_coupled_3r_bystander",
        title="Stress 3: Coupled 2-Arm Skill + Bystander 3R (18 DoF)",
        subtitle="StochasticCoupledDualArmSkill (12-DoF bimodal high/low arc + reactive a3)",
        budget=32.0,
        seed=0,
        pick_mode="longest",
        cam=dict(lookat=[0.0, -0.02, 0.62], distance=2.75, azimuth=135.0, elevation=-28.0),
        playback_speed=1.3,
    ),
    dict(
        env_id="rai.stress_seq_stacking_6r_9b",
        slug="stress_seq_stacking_6r_9b",
        title="Stress 4: 6-Robot 9-Box Sequence Stacking (36 DoF)",
        subtitle="6 UR10 arms, 34 sequential tasks, bimodal duration stochastic skills",
        budget=28.0,
        seed=2,
        pick_mode="median",
        cam=dict(lookat=[0.0, -0.04, 0.56], distance=3.25, azimuth=132.0, elevation=-33.0),
        playback_speed=3.5,
    ),
    dict(
        env_id="rai.stress_dep_stacking_6r_9b",
        slug="stress_dep_stacking_6r_9b",
        title="Stress 5: 6-Robot 9-Box DAG Stacking (36 DoF)",
        subtitle="6 UR10 arms, DependencyGraph concurrent stochastic skills (up to 90 modes)",
        budget=35.0,
        seed=2,
        pick_mode="median",
        cam=dict(lookat=[0.0, -0.04, 0.56], distance=3.25, azimuth=132.0, elevation=-33.0),
        playback_speed=3.5,
    ),
]


def _load_font(size: int, bold: bool = False):
    cands = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
        if bold
        else ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for p in cands:
        if os.path.isfile(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _build_mujoco_mirror(env) -> Tuple[mujoco.MjModel, mujoco.MjData, List[dict]]:
    """Build a MuJoCo visual mirror with one mocap body per visible RAI frame."""
    C = env.C
    robots = list(env.robots)
    tracked: List[dict] = []
    body_xmls: List[str] = []

    obj_names = sorted(
        f.name
        for f in C.getFrames()
        if f.name.startswith("obj") and f.info().get("shape") not in (None, "none", "marker")
    )
    obj_color_map = {
        nm: OBJ_PALETTE[i % len(OBJ_PALETTE)] for i, nm in enumerate(obj_names)
    }

    for f in C.getFrames():
        sh = f.info().get("shape")
        if sh not in ("box", "ssBox", "capsule", "cylinder", "sphere"):
            continue
        if f.name == "floor":
            continue
        size = np.asarray(f.getSize(), dtype=np.float64)
        # Skip invisible/tiny markers
        if len(size) == 0 or np.max(size) < 1e-4:
            continue

        # Determine semantic group & clean styling
        robot_idx = None
        for r_i, r_pref in enumerate(robots):
            if f.name.startswith(r_pref):
                robot_idx = r_i
                break

        is_goal = f.name.startswith("goal")
        is_table = f.name == "table"
        is_obj = f.name in obj_color_map

        if is_table:
            rgba = (0.86, 0.87, 0.89, 1.0)
            spec, shin = 0.12, 0.15
        elif is_goal:
            rgba = (0.30, 0.72, 0.92, 0.16)
            spec, shin = 0.05, 0.1
        elif is_obj:
            rgba = obj_color_map[f.name]
            spec, shin = 0.25, 0.35
        elif robot_idx is not None:
            base_c = ROBOT_COLORS[robot_idx % len(ROBOT_COLORS)]
            if "finger" in f.name or "palm" in f.name:
                # Darker charcoal end-effector / gripper
                rgba = (0.22, 0.24, 0.28, 1.0)
            elif f.name.endswith("coll0") or f.name.endswith("coll2") or f.name.endswith("coll4") or f.name.endswith("coll6"):
                # Joint housing darker metallic accent
                rgba = (base_c[0] * 0.72, base_c[1] * 0.72, base_c[2] * 0.72, 1.0)
            else:
                rgba = base_c
            spec, shin = 0.45, 0.55
        else:
            c_raw = f.info().get("color")
            if c_raw is not None and len(c_raw) >= 3:
                rgba = (float(c_raw[0]), float(c_raw[1]), float(c_raw[2]), 1.0)
            else:
                rgba = (0.65, 0.65, 0.68, 1.0)
            spec, shin = 0.2, 0.3

        # Map RAI primitive geometry to MuJoCo geom attributes
        if sh in ("box", "ssBox"):
            hx, hy, hz = max(1e-3, size[0] / 2.0), max(1e-3, size[1] / 2.0), max(1e-3, size[2] / 2.0)
            geom_tag = f'type="box" size="{hx:.5f} {hy:.5f} {hz:.5f}"'
        elif sh == "capsule":
            # RAI capsule size = [length, radius]
            length, rad = float(size[0]), float(size[1])
            geom_tag = f'type="capsule" size="{max(1e-3, rad):.5f} {max(1e-3, length / 2.0):.5f}"'
        elif sh == "cylinder":
            length, rad = float(size[0]), float(size[1])
            geom_tag = f'type="cylinder" size="{max(1e-3, rad):.5f} {max(1e-3, length / 2.0):.5f}"'
        elif sh == "sphere":
            rad = float(size[-1])
            geom_tag = f'type="sphere" size="{max(1e-3, rad):.5f}"'
        else:
            continue

        mocap_idx = len(tracked)
        bname = f"m_{mocap_idx}"
        gname = f"g_{mocap_idx}"
        rgba_str = f"{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.3f}"
        body_xmls.append(
            f'<body name="{bname}" mocap="true" pos="0 0 0">'
            f'<geom name="{gname}" {geom_tag} rgba="{rgba_str}" '
            f'contype="0" conaffinity="0"/>'
            f"</body>"
        )
        tracked.append(
            dict(
                frame_name=f.name,
                mocap_idx=mocap_idx,
                robot_idx=robot_idx,
                is_gripper=("finger" in f.name or "palm" in f.name),
                base_rgba=np.array(rgba, dtype=np.float32),
                geom_name=gname,
            )
        )

    xml = f"""
<mujoco model="rai_stress_mirror">
  <option gravity="0 0 0"/>
  <visual>
    <global offwidth="960" offheight="640"/>
    <headlight diffuse="0.55 0.55 0.58" ambient="0.32 0.32 0.35" specular="0.30 0.30 0.32"/>
    <rgba haze="0.95 0.96 0.98 1"/>
    <quality shadowsize="2048" offsamples="4"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.96 0.97 0.99" rgb2="0.88 0.90 0.94" width="64" height="64"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.93 0.94 0.96" rgb2="0.88 0.90 0.93" width="256" height="256"/>
    <material name="mat_floor" texture="grid" texrepeat="16 16" reflectance="0.06"/>
  </asset>
  <worldbody>
    <light pos="1.8 -2.2 3.8" dir="-0.4 0.5 -1.0" diffuse="0.72 0.72 0.70" specular="0.35 0.35 0.35" castshadow="true"/>
    <light pos="-2.4 1.8 3.2" dir="0.6 -0.4 -0.9" diffuse="0.38 0.40 0.44" specular="0.15 0.15 0.15" castshadow="false"/>
    <geom name="studio_floor" type="plane" pos="0 0 0.0" size="10 10 0.05" material="mat_floor"/>
    {"".join(body_xmls)}
  </worldbody>
</mujoco>
"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    for item in tracked:
        item["geom_id"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, item["geom_name"])
    return model, data, tracked


def _sync_mujoco_from_rai(
    env,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    tracked: List[dict],
    q_flat: np.ndarray,
    mode,
    active_robot_indices: set,
):
    env.set_to_mode(mode)
    env.C.setJointState(q_flat)
    for item in tracked:
        f = env.C.getFrame(item["frame_name"])
        if f is None:
            continue
        mi = item["mocap_idx"]
        data.mocap_pos[mi] = f.getPosition()
        data.mocap_quat[mi] = f.getQuaternion()  # RAI uses [w, x, y, z] = MuJoCo convention!
        # Highlight arms currently executing a stochastic skill in bright gold
        r_i = item["robot_idx"]
        gid = item["geom_id"]
        if r_i is not None and not item["is_gripper"]:
            if r_i in active_robot_indices:
                model.geom_rgba[gid] = SKILL_HIGHLIGHT_RGBA
            else:
                model.geom_rgba[gid] = item["base_rgba"]
    mujoco.mj_forward(model, data)


def _draw_hud(
    rgb: np.ndarray,
    title: str,
    subtitle: str,
    t_sim: float,
    t_total: float,
    skill_text: str,
    active_skill: bool,
    robots: List[str],
    active_robot_indices: set,
) -> np.ndarray:
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img, "RGBA")
    W, H = img.size

    # Clean top translucent banner
    draw.rectangle([0, 0, W, 62], fill=(18, 22, 30, 215))
    f_title = _load_font(19, bold=True)
    f_sub = _load_font(13, bold=False)
    f_badge = _load_font(14, bold=True)

    draw.text((16, 8), title, fill=(248, 250, 252, 255), font=f_title)
    draw.text((16, 35), subtitle, fill=(195, 205, 220, 255), font=f_sub)

    # Right side: time + skill status badge
    t_str = f"t = {t_sim:5.2f}s / {t_total:5.2f}s"
    draw.text((W - 210, 10), t_str, fill=(240, 244, 248, 255), font=f_badge)

    if active_skill:
        badge_bg = (232, 168, 16, 235)
        badge_fg = (18, 22, 30, 255)
    else:
        badge_bg = (52, 65, 84, 220)
        badge_fg = (225, 232, 240, 255)
    draw.rounded_rectangle([W - 295, 33, W - 14, 56], radius=5, fill=badge_bg)
    draw.text((W - 285, 37), skill_text[:34], fill=badge_fg, font=f_sub)

    # Bottom progress bar + compact robot legend
    draw.rectangle([0, H - 30, W, H], fill=(18, 22, 30, 195))
    x0 = 16
    for r_i, r_name in enumerate(robots):
        c = SKILL_HIGHLIGHT_RGBA if r_i in active_robot_indices else ROBOT_COLORS[r_i % len(ROBOT_COLORS)]
        col = (int(c[0] * 255), int(c[1] * 255), int(c[2] * 255), 255)
        draw.ellipse([x0, H - 22, x0 + 12, H - 10], fill=col)
        lbl = f"a{r_i + 1}" + (" (SKILL)" if r_i in active_robot_indices else "")
        draw.text((x0 + 16, H - 23), lbl, fill=(235, 240, 245, 255), font=f_sub)
        x0 += 84 if r_i in active_robot_indices else 46

    # Progress bar on bottom right
    bx0, bx1 = W - 220, W - 16
    frac = min(1.0, max(0.0, t_sim / max(t_total, 1e-6)))
    draw.rounded_rectangle([bx0, H - 19, bx1, H - 11], radius=3, fill=(65, 75, 92, 220))
    if frac > 0.01:
        draw.rounded_rectangle([bx0, H - 19, int(bx0 + frac * (bx1 - bx0)), H - 11], radius=3, fill=(36, 178, 134, 240))

    return np.asarray(img)


def _plan_and_rollout(spec: dict):
    eid = spec["env_id"]
    budget_s = float(spec["budget"])
    print(f"\n=== Planning {eid} (Reactive-10x, CoMotion, {budget_s}s) ===", flush=True)
    random.seed(0)
    np.random.seed(0)
    env = get_env_by_name(eid)
    env.cost_metric = "euclidean"
    env.cost_reduction = "max"
    env.cost_model = "time"
    env.set_collision_backend("comotion", sharp_boxes=True)

    random.seed(spec["seed"])
    np.random.seed(spec["seed"])
    first_batch = min(8.0, max(2.5, 0.12 * budget_s))
    opts = {
        "inactive_k_max": 10,
        "inactive_max_vel": 2.0,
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
    roadmap_cfg, mdp_cfg, shortcut_cfg, batched_cfg = build_reactive_configs(
        opts, budget_s, "time", env
    )
    roadmap_cfg.fast_phase_a_seed = True
    roadmap_cfg.fast_phase_a_n_seeds = 4
    roadmap_cfg.fast_phase_a_seed_seconds = min(4.0, 0.5 * first_batch)
    roadmap_cfg.fast_phase_a_rrg_burst = min(1.5, 0.25 * first_batch)
    mdp_cfg.use_numba_vi = True
    mdp_cfg.lazy_swept_edge_check = True

    t0 = time.perf_counter()
    deadline = time.time() + budget_s
    roadmap = ReactiveRoadmap(env, roadmap_cfg)
    mdp, _ = batched_reactive_plan(
        roadmap, mdp_cfg, shortcut_cfg, batched_cfg, deadline=deadline
    )
    dt_plan = time.perf_counter() - t0
    v_start = float(mdp.get_start_cost_to_go())
    print(f"  Planned in {dt_plan:.2f}s | V={v_start:.2f} | modes={len(roadmap.modes)}", flush=True)

    # Pure-RAI closed-loop rollouts
    env._collision_checker = None
    executor = ReactiveExecutor(mdp, shortcut_iters=0)
    good = []
    for trial in range(18):
        random.seed(1000 + trial)
        np.random.seed(1000 + trial)
        res = executor.run()
        if res.reached_goal and res.failure is None:
            good.append(res)
    print(f"  Pure-RAI rollouts: {len(good)}/18 succeeded", flush=True)
    assert good, f"No successful pure-RAI rollout on {eid}!"

    # Select illustrative rollout (e.g. longest = multi-retry grasp or high-arc)
    good.sort(key=lambda r: len(r.path))
    if spec["pick_mode"] == "longest":
        chosen = good[-1]
    else:
        chosen = good[len(good) // 2]
    print(f"  Selected rollout: {len(chosen.path)} states (min={len(good[0].path)}, max={len(good[-1].path)})", flush=True)
    return env, chosen.path


def _retime_path(env, path) -> Tuple[np.ndarray, List]:
    """Compute smooth physical timestamps along a pure-RAI execution path."""
    qs = np.asarray([s.q.state() for s in path], dtype=np.float64)
    times = [0.0]
    for k in range(len(path) - 1):
        m = path[k].mode
        dq = qs[k + 1] - qs[k]
        if path[k + 1].mode.task_ids != m.task_ids and np.linalg.norm(dq) < 1e-9:
            times.append(times[-1])
            continue
        # Max per-robot L2 displacement at 1.0 rad/s (matches paper unit-speed makespan)
        max_d = 0.0
        off = 0
        for r in env.robots:
            d = env.robot_dims[r]
            nrm = float(np.linalg.norm(dq[off : off + d]))
            if nrm > max_d:
                max_d = nrm
            off += d
        sk_tasks = active_skill_tasks(env, m)
        dt_min = float(sk_tasks[0].skill.dt) if sk_tasks else 0.02
        times.append(times[-1] + max(max_d, dt_min if max_d > 1e-6 else 0.02))
    return np.asarray(times, dtype=np.float64), qs


def render_env(spec: dict) -> Tuple[Path, List[np.ndarray]]:
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    env, path = _plan_and_rollout(spec)
    times, qs = _retime_path(env, path)
    total_t = float(times[-1])

    model, data, tracked = _build_mujoco_mirror(env)
    W, H = 960, 640
    renderer = mujoco.Renderer(model, height=H, width=W)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = spec["cam"]["lookat"]
    cam.distance = spec["cam"]["distance"]
    cam.azimuth = spec["cam"]["azimuth"]
    cam.elevation = spec["cam"]["elevation"]

    fps = 30
    video_dur = np.clip(total_t / spec["playback_speed"], 7.0, 16.0)
    n_frames = int(round(video_dur * fps))
    sample_ts = np.linspace(0.0, total_t, n_frames)

    mp4_path = VIDEO_DIR / f"{spec['slug']}.mp4"
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{W}x{H}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "20",
        "-preset", "fast",
        "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    key_fracs = [0.08, 0.34, 0.64, 0.92]
    key_indices = [int(round(f * (n_frames - 1))) for f in key_fracs]
    keyframes: List[np.ndarray] = []

    robot_name_to_idx = {r: i for i, r in enumerate(env.robots)}

    for fi, ts in enumerate(sample_ts):
        idx = int(np.searchsorted(times, ts, side="right")) - 1
        idx = max(0, min(len(path) - 2, idx))
        dt_seg = times[idx + 1] - times[idx]
        if path[idx].mode.task_ids == path[idx + 1].mode.task_ids and dt_seg > 1e-9:
            u = np.clip((ts - times[idx]) / dt_seg, 0.0, 1.0)
            q_now = (1.0 - u) * qs[idx] + u * qs[idx + 1]
        else:
            q_now = qs[idx]
        mode_now = path[idx].mode

        sk_tasks = active_skill_tasks(env, mode_now)
        act_r_idx = {robot_name_to_idx[r] for t in sk_tasks for r in t.robots if r in robot_name_to_idx}
        if sk_tasks:
            sk_names = ", ".join(type(t.skill).__name__.replace("Skill", "") for t in sk_tasks[:2])
            sk_txt = f"SKILL: {sk_names}"
        else:
            sk_txt = "Geometric transit / approach"

        _sync_mujoco_from_rai(env, model, data, tracked, q_now, mode_now, act_r_idx)
        renderer.update_scene(data, camera=cam)
        rgb = renderer.render()
        frame = _draw_hud(
            rgb,
            spec["title"],
            spec["subtitle"],
            ts,
            total_t,
            sk_txt,
            bool(sk_tasks),
            env.robots,
            act_r_idx,
        )
        proc.stdin.write(frame.tobytes())
        if fi in key_indices:
            keyframes.append(frame.copy())

    proc.stdin.close()
    proc.wait()
    renderer.close()

    # Save individual 2x2 storyboard PNG
    sb_path = VIDEO_DIR / f"{spec['slug']}_storyboard.png"
    tw, th = 480, 320
    canvas = Image.new("RGB", (2 * tw, 2 * th), (18, 22, 30))
    for ki, kf in enumerate(keyframes[:4]):
        im = Image.fromarray(kf).resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, ((ki % 2) * tw, (ki // 2) * th))
    canvas.save(sb_path)
    print(f"  Saved {mp4_path} ({mp4_path.stat().st_size // 1024} KB) + {sb_path.name}", flush=True)
    return mp4_path, keyframes


def main():
    ART_DIR.mkdir(parents=True, exist_ok=True)
    all_keyframes: List[Tuple[dict, List[np.ndarray]]] = []
    for spec in ENV_SPECS:
        _, kfs = render_env(spec)
        all_keyframes.append((spec, kfs))

    # Build 5-row x 4-column master storyboard PNG in artifact dir
    tw, th = 440, 293
    master = Image.new("RGB", (4 * tw, 5 * th), (18, 22, 30))
    for row, (spec, kfs) in enumerate(all_keyframes):
        for col, kf in enumerate(kfs[:4]):
            im = Image.fromarray(kf).resize((tw, th), Image.Resampling.LANCZOS)
            master.paste(im, (col * tw, row * th))
    master_path = ART_DIR / "stress_envs_storyboards.png"
    master.save(master_path)
    print(f"\nSaved master 5x4 storyboard: {master_path}", flush=True)

    # Also build a crisp 5-panel mid-action hero overview (top row 3, bottom row 2 centered)
    hw, hh = 560, 373
    hero = Image.new("RGB", (3 * hw, 2 * hh), (242, 244, 248))
    positions = [
        (0, 0),
        (hw, 0),
        (2 * hw, 0),
        (hw // 2, hh),
        (hw // 2 + hw, hh),
    ]
    for (spec, kfs), (px, py) in zip(all_keyframes, positions):
        # Pick frame 2 (mid-skill / active action)
        im = Image.fromarray(kfs[1]).resize((hw, hh), Image.Resampling.LANCZOS)
        hero.paste(im, (px, py))
    hero_path = ART_DIR / "stress_envs_overview.png"
    hero.save(hero_path)
    print(f"Saved 5-env hero overview: {hero_path}", flush=True)


if __name__ == "__main__":
    main()
