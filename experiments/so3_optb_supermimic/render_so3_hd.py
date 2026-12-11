"""Render crisp single-world, single-cube 40 fps HD videos of Option B SO(3) policies on GPU 5."""

from __future__ import annotations

import argparse
import copy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

os.environ.setdefault("MUJOCO_GL", "egl")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
YAW_V9 = ROOT / "experiments/yaw_active_v9"
YAW_V10 = ROOT / "experiments/yaw_upstream_v10"

for path in (str(HERE), str(YAW_V9), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCENE_GEOM_GROUPS = (1, 1, 1, 0, 0, 1)


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _make_camera(azimuth: float, elevation: float, distance: float, lookat: tuple[float, float, float]) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = float(distance)
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    return cam


def _make_option() -> mujoco.MjvOption:
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = SCENE_GEOM_GROUPS
    opt.sitegroup[:] = 0
    return opt


def _render_panel(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    cam: mujoco.MjvCamera,
    opt: mujoco.MjvOption,
) -> np.ndarray:
    renderer.update_scene(data, camera=cam, scene_option=opt)
    return renderer.render().copy()


def _draw_goal_inset(
    img: Image.Image,
    goal_arr: np.ndarray,
    *,
    x0: int,
    y0: int,
    view_short: str,
    row: dict,
    hold_target_s: float,
    font_sm,
) -> None:
    draw = ImageDraw.Draw(img)
    sz = goal_arr.shape[0]
    hold_s = float(row.get("hold_s", 0.0))
    holding = hold_s >= 0.10
    border_col = (57, 229, 140) if holding else (245, 184, 61)
    title_col = (140, 255, 190) if holding else (255, 224, 138)
    border_w = 3 if holding else 2
    if holding:
        label = f"HOLDING {min(hold_s, hold_target_s):3.1f}/{hold_target_s:3.1f}s"
    else:
        label = f"Target #{row['goal_idx']} ({view_short})"
    bar_extra = 6 if holding else 0
    draw.rectangle(
        (x0 - 3, y0 - 24, x0 + sz + 2, y0 + sz + 2 + bar_extra),
        fill=(15, 20, 28),
        outline=border_col,
        width=border_w,
    )
    draw.text((x0 + 4, y0 - 21), label, fill=title_col, font=font_sm)
    img.paste(Image.fromarray(goal_arr), (x0, y0))
    if holding:
        frac = min(1.0, max(0.0, hold_s / max(1e-6, hold_target_s)))
        draw.rectangle((x0, y0 + sz + 1, x0 + sz, y0 + sz + 5), fill=(30, 42, 38))
        fill_w = max(2, int(round(sz * frac)))
        draw.rectangle((x0, y0 + sz + 1, x0 + fill_w, y0 + sz + 5), fill=(57, 229, 140))


def _draw_hud(
    img: Image.Image,
    row: dict,
    title: str,
    hold_target_s: float,
    font_lg,
    font_sm,
    *,
    goal_insets: list[tuple[np.ndarray, int, str]] | None = None,
) -> Image.Image:
    draw = ImageDraw.Draw(img)
    w, _ = img.size
    bar_h = 40
    draw.rectangle((0, 0, w, bar_h), fill=(12, 16, 24))
    hold_s = float(row.get("hold_s", 0.0))
    status = f"HOLD {hold_s:.1f}/{hold_target_s:.1f}s" if hold_s >= 0.10 else f"Target #{row['goal_idx']}"
    hud = (
        f"{title} | t={row['t_s']:4.1f}s | Goals:{row['goals_reached']} | "
        f"{status} | Err:{row['goal_err_deg']:4.1f}deg | w3d:{row['w3d_inst_rad_s']:4.2f}rad/s | "
        f"PeakTau:{row['steady_peak']:4.2f} | Drops:{row['drops']}"
    )
    font_use = font_sm if draw.textlength(hud, font=font_lg) > (w - 28) else font_lg
    draw.text((14, 11), hud, fill=(238, 243, 250), font=font_use)
    if goal_insets:
        y0 = bar_h + 34
        for goal_arr, pane_right_x, view_short in goal_insets:
            x0 = pane_right_x - goal_arr.shape[1] - 14
            _draw_goal_inset(
                img,
                goal_arr,
                x0=x0,
                y0=y0,
                view_short=view_short,
                row=row,
                hold_target_s=hold_target_s,
                font_sm=font_sm,
            )
    return img


def _build_goal_cube_model(cube_side_mm: float) -> mujoco.MjModel:
    from upstream_env import cube_spec

    spec = cube_spec(0.5 * cube_side_mm * 1e-3)
    spec.worldbody.add_light(pos=(0.35, 0.35, 0.8), dir=(-0.35, -0.35, -0.8), diffuse=(0.75, 0.75, 0.75))
    spec.worldbody.add_light(pos=(-0.35, -0.25, -0.4), dir=(0.35, 0.25, 0.4), diffuse=(0.45, 0.45, 0.45))
    m = spec.compile()
    m.vis.headlight.ambient[:] = (0.38, 0.38, 0.38)
    m.vis.headlight.diffuse[:] = (0.65, 0.65, 0.65)
    m.vis.headlight.specular[:] = (0.25, 0.25, 0.25)
    return m


def encode_mp4_stream(out_path: Path, width: int, height: int, fps: int, frames_iter) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", str(fps), "-i", "pipe:0",
        "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "4",
        str(out_path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        for frame in frames_iter:
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret} for {out_path}")


def run_seed_rollout(checkpoint_path: Path, args, seed: int) -> dict:
    import torch
    import warp as wp
    from upstream_env import (
        JOINTS,
        apply_calibration_jitter_margin,
        apply_pure_yaw_dr,
        configure_calibrated_zero_bias,
        configure_encoder_frame_lead,
        configure_fixed_cube_mass,
        load_hardware_calibration,
        make_config,
        validate_hardware_calibration,
    )
    from graph_runtime import factory
    from in_hand_rotation_mjlab.world_model import record as R
    from in_hand_rotation_mjlab.world_model.policy import Actor
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.recorder_manager import RecorderTermCfg
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.utils.lab_api.math import quat_apply, quat_mul
    from mjlab.viewer.model_sync import (
        VIEWER_MODEL_FIELDS,
        disable_model_sameframe_shortcuts,
        sync_model_fields,
    )
    from pose_observation import CubePoseCamera, PoseHistory
    from pure_yaw_dr import PURE_YAW_DR_DEFAULTS, pure_yaw_dr_options
    from so3_task import geodesic_error, goal_obs_from_pose_packet, sample_so3_goals

    sys.path.insert(0, str(YAW_V10))
    from operating_safety_monitor import OperatingSafetyMonitor
    sys.path.pop(0)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("recipe") != "revo3_so3_optb_supermimic":
        raise ValueError(f"Expected revo3_so3_optb_supermimic checkpoint, got {checkpoint.get('recipe')!r}")
    if tuple(checkpoint.get("joint_names", ())) != tuple(JOINTS):
        raise ValueError("Checkpoint joint order mismatch")

    dr_options = pure_yaw_dr_options(args)
    if not dr_options:
        dr_options = checkpoint.get("pure_yaw_dr") or dict(PURE_YAW_DR_DEFAULTS)

    margin_deg = args.calibration_bias_margin_deg
    if args.hardware_calibration is not None:
        hardware_calibration = load_hardware_calibration(
            args.hardware_calibration, jitter_margin_deg=0.5 if margin_deg is None else margin_deg
        )
    else:
        hardware_calibration = validate_hardware_calibration(checkpoint["hardware_calibration_profile"])
        if margin_deg is not None:
            hardware_calibration = apply_calibration_jitter_margin(hardware_calibration, margin_deg)

    num_envs = int(args.batch_worlds)
    goal_tol_rad = float(checkpoint.get("goal_tol_rad", 0.25) if args.goal_tol_rad is None else args.goal_tol_rad)
    hold_maintain_rad = goal_tol_rad + 0.035
    delta_max_rad = float(checkpoint["delta_max_rad"])

    torch.manual_seed(seed)
    with TemporaryDirectory(prefix="so3-hd-seed-") as tmpdir:
        tmp_path = Path(tmpdir)
        with torch.cuda.stream(wp.stream_to_torch(wp.get_stream("cuda:0"))):
            env_cfg = make_config(
                num_envs,
                seed,
                tmp_path,
                joint_limit_mode=checkpoint.get("joint_limit_mode", "j4-corrected"),
                joint_limit_reserve_deg=checkpoint.get("joint_limit_reserve_deg", 7.8),
                joint_command_inset_deg=checkpoint.get("joint_command_inset_deg", 6.55),
                actuator_torque_scale=args.actuator_torque_scale,
                thumb_mcp_command_max_deg=checkpoint.get("thumb_mcp_command_max_deg", 39.0),
                j4_command_min_deg=checkpoint.get("j4_command_min_deg", -11.0),
                middle_mpr_command_max_deg=checkpoint.get("middle_mpr_command_max_deg", 14.5),
                randomize_cube_size=False,
                fixed_cube_side_mm=args.cube_side_mm,
                pace_validation_plant=checkpoint.get("pace_validation_plant"),
                pure_yaw_dr=dr_options,
                hardware_calibration=hardware_calibration,
            )
            configure_fixed_cube_mass(env_cfg, args.cube_mass_g)
            configure_encoder_frame_lead(env_cfg)
            env_cfg.actions["joint_pos"].delta_min = -delta_max_rad
            env_cfg.actions["joint_pos"].delta_max = delta_max_rad
            configure_calibrated_zero_bias(env_cfg, hardware_calibration, ramp_offset_mean=False)
            apply_pure_yaw_dr(env_cfg, dr_options, cube_mass_g=args.cube_mass_g, cube_side_mm=args.cube_side_mm)
            env_cfg.episode_length_s = args.seconds + 2.0
            if "cube_pose_deviation" in env_cfg.terminations:
                env_cfg.terminations["cube_pose_deviation"].params["max_tilt_error"] = 1e9
                env_cfg.terminations["cube_pose_deviation"].params["max_position_error"] = 0.08
            env_cfg.recorders = {"wm_terminal": RecorderTermCfg(func=R.TerminalRecorder)}

            _orig_spec_fn = env_cfg.scene.spec_fn

            def _patched_spec_fn(spec):
                if _orig_spec_fn is not None:
                    _orig_spec_fn(spec)
                fallback_dir = Path("/home/shuyang/_archive/cad_and_docs")
                for mesh in spec.meshes:
                    if mesh.file and not Path(mesh.file).is_file():
                        alt = fallback_dir / Path(mesh.file).name
                        if alt.is_file():
                            mesh.file = str(alt)

            env_cfg.scene.spec_fn = _patched_spec_fn

            with factory(True):
                env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
            try:
                env._joint_zero_bias_scale = float(not args.zero_bias_off)
                env._thumb_zero_bias_scale = float(not args.zero_bias_off)
                wrapper = RslRlVecEnvWrapper(env, clip_actions=1.0)
                L = R.layout(env)
                rec = env.recorder_manager.get_term("wm_terminal")
                rec.L = L
                robot = env.scene["robot"]
                actor = Actor.from_checkpoint(checkpoint).to("cuda:0").eval()

                hold_steps = (
                    max(1, round(args.hold_seconds / env.step_dt))
                    if args.hold_steps is None
                    else max(1, int(args.hold_steps))
                )
                hold_target_s = hold_steps * env.step_dt
                timeout_enabled = float(args.goal_timeout_s) > 0.0
                goal_timeout_steps = max(1, round(args.goal_timeout_s / env.step_dt)) if timeout_enabled else 10**9

                camera_settings = checkpoint["cube_pose_camera"]
                camera_frames = int(checkpoint["cube_pose_history_frames"])
                camera = CubePoseCamera(env, L, camera_settings, seed + 931, disabled=args.disable_cube_pose)
                camera_history = PoseHistory(robot.data.joint_pos, camera_frames)
                camera_history.push(camera.observe())

                obs = wrapper.get_observations()
                obs = obs[0] if isinstance(obs, tuple) else obs
                s = R.read_state(env, L)
                q_quat_slice = slice(3 * L.nj + 3, 3 * L.nj + 7)
                goal_rng = torch.Generator(device="cuda:0").manual_seed(seed + 7777)
                min_goal_rad = math.radians(args.goal_min_angle_deg)
                cur_goal = sample_so3_goals(
                    s[:, q_quat_slice], math.pi, min_goal_rad, device="cuda:0", full_so3_prob=1.0, generator=goal_rng
                )
                cur_hold = torch.zeros(num_envs, device="cuda:0")
                cur_goal_age = torch.zeros(num_envs, dtype=torch.long, device="cuda:0")
                goal_idx = torch.ones(num_envs, dtype=torch.long, device="cuda:0")
                goals_reached_vec = torch.zeros(num_envs, dtype=torch.long, device="cuda:0")
                goal_trials_vec = torch.zeros(num_envs, dtype=torch.long, device="cuda:0")
                timeout_switches_vec = torch.zeros(num_envs, dtype=torch.long, device="cuda:0")
                drops_vec = torch.zeros(num_envs, dtype=torch.long, device="cuda:0")

                monitor = OperatingSafetyMonitor(env)
                flags = wp.to_torch(monitor.step_flags)
                actuator_ids = robot.actuators[0].global_ctrl_ids.long()
                nominal_caps = s.new_tensor(env.sim.mj_model.actuator_forcerange[actuator_ids.cpu().numpy(), 1]).abs()
                steady_peak_nominal = torch.zeros((num_envs, L.nj), device="cuda:0")
                omega_3d_angle = torch.zeros(num_envs, device="cuda:0")
                omega_axis_abs_angle = torch.zeros((num_envs, 3), device="cuda:0")
                tick_w3d_angle = torch.zeros(num_envs, device="cuda:0")

                hold_err_sum = torch.zeros(num_envs, device="cuda:0")
                hold_w3d_sum = torch.zeros(num_envs, device="cuda:0")
                hold_tick_count = torch.zeros(num_envs, dtype=torch.long, device="cuda:0")

                steps = round(args.seconds / env.step_dt)
                decimation = int(env_cfg.decimation)
                substep_stride = max(1, decimation // 2)  # 2 frames per 50 ms step -> 40 Hz
                native = env.sim.data
                upstream_substep = env.metrics_manager.compute_substep

                qpos_frames: list[np.ndarray] = [native.qpos.detach().cpu().numpy().astype(np.float32)]
                tick_indices: list[int] = [0]
                err_deg_hist = np.zeros((steps, num_envs), dtype=np.float32)
                w3d_inst_hist = np.zeros((steps, num_envs), dtype=np.float32)
                hold_s_hist = np.zeros((steps, num_envs), dtype=np.float32)
                goals_reached_hist = np.zeros((steps, num_envs), dtype=np.int32)
                goal_idx_hist = np.zeros((steps, num_envs), dtype=np.int32)
                q_goal_world_hist = np.zeros((steps, num_envs, 4), dtype=np.float32)
                reached_mask_hist = np.zeros((steps, num_envs), dtype=bool)
                steady_peak_hist = np.zeros((steps, num_envs), dtype=np.float32)
                drops_hist = np.zeros((steps, num_envs), dtype=np.int32)

                sample = 0
                current_tick = 0
                substep_in_tick = 0

                def capture_physics_step():
                    nonlocal sample, substep_in_tick
                    upstream_substep()
                    flags.zero_()
                    monitor.launch()
                    frac_now = native.actuator_force[:, actuator_ids].abs() / nominal_caps
                    if sample >= 4:
                        torch.maximum(steady_peak_nominal, frac_now, out=steady_peak_nominal)
                    q = native.qpos[:, L.oq[3:]]
                    angular_world = quat_apply(q, native.qvel[:, L.ov[3:]])
                    d_ang = angular_world.norm(dim=-1) * env.physics_dt
                    omega_3d_angle.add_(d_ang)
                    tick_w3d_angle.add_(d_ang)
                    omega_axis_abs_angle.add_(angular_world.abs() * env.physics_dt)
                    if (substep_in_tick + 1) % substep_stride == 0:
                        qpos_frames.append(native.qpos.detach().cpu().numpy().astype(np.float32))
                        tick_indices.append(current_tick)
                    sample += 1
                    substep_in_tick += 1

                env.metrics_manager.compute_substep = capture_physics_step

                with torch.inference_mode():
                    for step in range(steps):
                        current_tick = step
                        substep_in_tick = 0
                        tick_w3d_angle.zero_()
                        ob = torch.cat(
                            (
                                obs["actor"],
                                camera_history.observation(),
                                goal_obs_from_pose_packet(camera_history.history[:, -1, :], cur_goal),
                            ),
                            dim=-1,
                        )
                        action = actor(ob).clamp(-1.0, 1.0)
                        rec.clear()
                        obs_next, _, done, _ = wrapper.step(action)
                        done = done.bool()
                        camera_history.push(camera.observe(done), done)

                        post_reset = R.read_state(env, L)
                        terminal = post_reset.clone()
                        if done.any():
                            terminal[rec.ids] = rec.rows

                        err_after = geodesic_error(terminal[:, q_quat_slice], cur_goal)
                        enter_hold = err_after <= goal_tol_rad
                        keep_hold = err_after <= hold_maintain_rad
                        in_hold = torch.where(cur_hold > 0.0, keep_hold, enter_hold) & ~done
                        cur_hold = torch.where(in_hold, cur_hold + 1.0, 0.0)
                        cur_goal_age = cur_goal_age + 1

                        w3d_inst = tick_w3d_angle / env.step_dt
                        hold_err_sum += torch.where(in_hold, torch.rad2deg(err_after), 0.0)
                        hold_w3d_sum += torch.where(in_hold, w3d_inst, 0.0)
                        hold_tick_count += in_hold.long()

                        reached = (cur_hold >= hold_steps) & ~done
                        goals_reached_vec += reached.long()

                        timed_out_goal = (
                            (cur_goal_age >= goal_timeout_steps) & ~done & ~reached
                            if timeout_enabled
                            else torch.zeros_like(done)
                        )
                        timeout_switches_vec += timed_out_goal.long()
                        finished_trial = reached | timed_out_goal | done
                        goal_trials_vec += finished_trial.long()

                        dropped = env.termination_manager.get_term("cube_fell").bool()
                        drops_vec += dropped.long()

                        q_goal_world_all = quat_mul(L.base_q, cur_goal)
                        err_deg_hist[step] = torch.rad2deg(err_after).detach().cpu().numpy()
                        w3d_inst_hist[step] = w3d_inst.detach().cpu().numpy()
                        hold_s_hist[step] = (cur_hold * env.step_dt).detach().cpu().numpy()
                        goals_reached_hist[step] = goals_reached_vec.detach().cpu().numpy()
                        goal_idx_hist[step] = goal_idx.detach().cpu().numpy()
                        q_goal_world_hist[step] = q_goal_world_all.detach().cpu().numpy()
                        reached_mask_hist[step] = reached.detach().cpu().numpy()
                        steady_peak_hist[step] = steady_peak_nominal.amax(dim=-1).detach().cpu().numpy()
                        drops_hist[step] = drops_vec.detach().cpu().numpy()

                        if finished_trial.any():
                            ids_r = finished_trial.nonzero().squeeze(-1)
                            cur_goal[ids_r] = sample_so3_goals(
                                post_reset[ids_r, q_quat_slice],
                                math.pi,
                                min_goal_rad,
                                device="cuda:0",
                                full_so3_prob=1.0,
                                generator=goal_rng,
                            )
                            cur_hold[ids_r] = 0.0
                            cur_goal_age[ids_r] = 0
                            goal_idx[ids_r] += 1

                        s = post_reset
                        obs = obs_next

                if len(qpos_frames) > 1 and tick_indices[-1] >= steps:
                    qpos_frames = qpos_frames[:-1]
                    tick_indices = tick_indices[:-1]

                elapsed_s = steps * env.step_dt
                fps = round(1.0 / (env.step_dt / max(1, decimation // substep_stride)))
                masks = wp.to_torch(monitor.history_flags)
                sc_vec = ((masks & 1) != 0).cpu().numpy()
                drops_np = drops_vec.cpu().numpy()
                goals_np = goals_reached_vec.cpu().numpy()
                timeouts_np = timeout_switches_vec.cpu().numpy()
                trials_np = goal_trials_vec.cpu().numpy()
                steady_peak_np = steady_peak_nominal.amax(dim=-1).cpu().numpy()
                hold_cnt_np = hold_tick_count.cpu().numpy()
                mean_hold_err_np = np.where(hold_cnt_np > 0, hold_err_sum.cpu().numpy() / np.maximum(1, hold_cnt_np), 999.0)
                mean_hold_w3d_np = np.where(hold_cnt_np > 0, hold_w3d_sum.cpu().numpy() / np.maximum(1, hold_cnt_np), 999.0)
                end_hold_np = hold_s_hist[-1]

                candidates_ranked = []
                for w in range(num_envs):
                    key = (
                        int(drops_np[w] == 0 and not sc_vec[w] and timeouts_np[w] == 0),
                        int(goals_np[w] >= args.min_goals),
                        int(goals_np[w]),
                        int(steady_peak_np[w] < 0.85),
                        int(end_hold_np[w] < 0.2),  # Prefer cleanly finished cycles over mid-hold cutoff at t=end
                        -float(mean_hold_w3d_np[w] + 0.04 * mean_hold_err_np[w]),
                    )
                    candidates_ranked.append((key, w))
                candidates_ranked.sort(key=lambda x: x[0], reverse=True)
                w_best = candidates_ranked[0][1]

                # Build hold_events for the chosen world
                hold_events = []
                r_ticks = np.flatnonzero(reached_mask_hist[:, w_best])
                for r_t in r_ticks:
                    s_t = max(0, int(r_t) - hold_steps + 1)
                    hold_events.append(
                        {
                            "goal_index": int(goal_idx_hist[r_t, w_best]),
                            "start_s": round(s_t * env.step_dt, 2),
                            "end_s": round((int(r_t) + 1) * env.step_dt, 2),
                            "duration_s": round((int(r_t) - s_t + 1) * env.step_dt, 2),
                            "mean_err_deg": round(float(err_deg_hist[s_t : int(r_t) + 1, w_best].mean()), 2),
                            "mean_w3d_rad_s": round(float(w3d_inst_hist[s_t : int(r_t) + 1, w_best].mean()), 3),
                        }
                    )

                hud_rows = [
                    {
                        "tick": t,
                        "t_s": t * env.step_dt,
                        "goals_reached": int(goals_reached_hist[t, w_best]),
                        "goal_idx": int(goal_idx_hist[t, w_best]),
                        "hold_s": float(hold_s_hist[t, w_best]),
                        "goal_err_deg": float(err_deg_hist[t, w_best]),
                        "w3d_inst_rad_s": float(w3d_inst_hist[t, w_best]),
                        "steady_peak": float(steady_peak_hist[t, w_best]),
                        "drops": int(drops_hist[t, w_best]),
                        "q_goal_world": q_goal_world_hist[t, w_best].astype(np.float64),
                    }
                    for t in range(steps)
                ]

                render_model = copy.copy(env.sim.mj_model)
                disable_model_sameframe_shortcuts(render_model)
                if env.sim.expanded_fields:
                    sync_model_fields(
                        render_model,
                        env.sim.model,
                        env.sim.expanded_fields & VIEWER_MODEL_FIELDS,
                        w_best,
                    )
                env_origin = env.scene.env_origins[w_best].detach().cpu().numpy().astype(np.float64).copy()
                qpos_best = [qp[w_best].astype(np.float64) for qp in qpos_frames]

                steady_joint_max = steady_peak_nominal[w_best]
                top_val, top_idx = torch.topk(steady_joint_max, k=1)

                summary = {
                    "checkpoint": str(checkpoint_path),
                    "checkpoint_sha256": sha256(checkpoint_path.read_bytes()).hexdigest(),
                    "update": checkpoint.get("update"),
                    "seed": seed,
                    "batch_worlds": num_envs,
                    "selected_world": int(w_best),
                    "env_origin": env_origin.tolist(),
                    "seconds": elapsed_s,
                    "fps": fps,
                    "frames": len(qpos_best),
                    "hold_seconds_required": hold_target_s,
                    "hold_steps_required": hold_steps,
                    "goal_tol_deg": round(math.degrees(goal_tol_rad), 2),
                    "goal_timeout_enabled": timeout_enabled,
                    "goals_reached": int(goals_np[w_best]),
                    "goal_trials": int(trials_np[w_best]),
                    "premature_timeout_switches": int(timeouts_np[w_best]),
                    "hold_events": hold_events,
                    "mean_hold_err_deg": round(float(mean_hold_err_np[w_best]), 2),
                    "mean_hold_w3d_rad_s": round(float(mean_hold_w3d_np[w_best]), 3),
                    "clean_worlds": int(((drops_np == 0) & (~sc_vec)).sum()),
                    "max_goals_across_batch": int(goals_np[(drops_np == 0) & (~sc_vec)].max()) if ((drops_np == 0) & (~sc_vec)).any() else 0,
                    "omega_3d_rad_s": float(omega_3d_angle[w_best] / elapsed_s),
                    "omega_axis_abs_rad_s": {
                        "wx": float(omega_axis_abs_angle[w_best, 0] / elapsed_s),
                        "wy": float(omega_axis_abs_angle[w_best, 1] / elapsed_s),
                        "wz": float(omega_axis_abs_angle[w_best, 2] / elapsed_s),
                    },
                    "drops": int(drops_np[w_best]),
                    "self_contact": int(bool(sc_vec[w_best])),
                    "steady_peak_fraction_of_nominal_cap": float(steady_peak_np[w_best]),
                    "steady_top1_joint": [JOINTS[int(top_idx[0])], float(top_val[0])],
                }
                return {
                    "mj_model": render_model,
                    "env_origin": env_origin,
                    "hold_target_s": hold_target_s,
                    "qpos_frames": qpos_best,
                    "tick_indices": tick_indices,
                    "hud_rows": hud_rows,
                    "summary": summary,
                }
            finally:
                env.close()


def render_videos(
    rollout: dict,
    *,
    title: str,
    cube_side_mm: float,
    upward_cam_cfg: tuple[float, float, float],
    top_cam_cfg: tuple[float, float, float],
    lookat: tuple[float, float, float],
    out_upward: Path | None,
    out_dual: Path | None,
) -> None:
    mj_model: mujoco.MjModel = rollout["mj_model"]
    env_origin = np.asarray(rollout.get("env_origin", (0.0, 0.0, 0.0)), dtype=np.float64)
    lookat_world = tuple(float(a + b) for a, b in zip(lookat, env_origin, strict=True))
    hold_target_s = float(rollout["hold_target_s"])
    qpos_frames = rollout["qpos_frames"]
    tick_indices = rollout["tick_indices"]
    hud_rows = rollout["hud_rows"]
    fps = int(rollout["summary"]["fps"])

    up_cam = _make_camera(*upward_cam_cfg, lookat_world)
    top_cam = _make_camera(*top_cam_cfg, lookat_world)
    goal_up_cam = _make_camera(upward_cam_cfg[0], upward_cam_cfg[1], 0.135, (0.0, 0.0, 0.0))
    goal_top_cam = _make_camera(top_cam_cfg[0], top_cam_cfg[1], 0.135, (0.0, 0.0, 0.0))
    opt = _make_option()
    font_lg = _load_font(17)
    font_sm = _load_font(14)
    data = mujoco.MjData(mj_model)

    goal_model = _build_goal_cube_model(cube_side_mm)
    goal_data = mujoco.MjData(goal_model)
    goal_opt = _make_option()
    goal_sz = 200
    goal_model.vis.global_.offwidth = max(goal_model.vis.global_.offwidth, goal_sz)
    goal_model.vis.global_.offheight = max(goal_model.vis.global_.offheight, goal_sz)

    if out_upward is not None:
        w, h = 1280, 960
        mj_model.vis.global_.offwidth = max(mj_model.vis.global_.offwidth, w)
        mj_model.vis.global_.offheight = max(mj_model.vis.global_.offheight, h)
        with mujoco.Renderer(mj_model, height=h, width=w) as renderer, mujoco.Renderer(
            goal_model, height=goal_sz, width=goal_sz
        ) as goal_renderer:
            def gen_upward():
                for qpos, tidx in zip(qpos_frames, tick_indices, strict=True):
                    data.qpos[:] = qpos
                    mujoco.mj_forward(mj_model, data)
                    arr = _render_panel(renderer, data, up_cam, opt)
                    row = hud_rows[min(tidx, len(hud_rows) - 1)]
                    goal_data.qpos[:3] = 0.0
                    goal_data.qpos[3:7] = row["q_goal_world"]
                    mujoco.mj_forward(goal_model, goal_data)
                    g_up = _render_panel(goal_renderer, goal_data, goal_up_cam, goal_opt)
                    img = _draw_hud(
                        Image.fromarray(arr),
                        row,
                        f"{title} [Upward View]",
                        hold_target_s,
                        font_lg,
                        font_sm,
                        goal_insets=[(g_up, w, "Upward")],
                    )
                    yield np.asarray(img, dtype=np.uint8)

            encode_mp4_stream(out_upward, w, h, fps, gen_upward())
            print(f"Wrote upward HD video: {out_upward}", flush=True)

    if out_dual is not None:
        pw, ph = 960, 960
        mj_model.vis.global_.offwidth = max(mj_model.vis.global_.offwidth, pw)
        mj_model.vis.global_.offheight = max(mj_model.vis.global_.offheight, ph)
        with mujoco.Renderer(mj_model, height=ph, width=pw) as renderer, mujoco.Renderer(
            goal_model, height=goal_sz, width=goal_sz
        ) as goal_renderer:
            def gen_dual():
                for qpos, tidx in zip(qpos_frames, tick_indices, strict=True):
                    data.qpos[:] = qpos
                    mujoco.mj_forward(mj_model, data)
                    left = _render_panel(renderer, data, up_cam, opt)
                    right = _render_panel(renderer, data, top_cam, opt)
                    combo = np.concatenate((left, right), axis=1)
                    row = hud_rows[min(tidx, len(hud_rows) - 1)]
                    goal_data.qpos[:3] = 0.0
                    goal_data.qpos[3:7] = row["q_goal_world"]
                    mujoco.mj_forward(goal_model, goal_data)
                    g_up = _render_panel(goal_renderer, goal_data, goal_up_cam, goal_opt)
                    g_top = _render_panel(goal_renderer, goal_data, goal_top_cam, goal_opt)
                    img = _draw_hud(
                        Image.fromarray(combo),
                        row,
                        f"{title} [L: Upward | R: Overhead Palm]",
                        hold_target_s,
                        font_lg,
                        font_sm,
                        goal_insets=[
                            (g_up, pw, "Upward"),
                            (g_top, pw * 2, "Palm"),
                        ],
                    )
                    yield np.asarray(img, dtype=np.uint8)

            encode_mp4_stream(out_dual, pw * 2, ph, fps, gen_dual())
            print(f"Wrote dual-view HD video: {out_dual}", flush=True)


def main():
    from monitoring.evaluate_yaw_checkpoint import admit
    from portable import select_gpu
    from pure_yaw_dr import add_pure_yaw_dr_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--title", default="Revo3 Left SO(3) OptB")
    parser.add_argument("--gpu", type=int, choices=tuple(range(8)), default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026])
    parser.add_argument("--batch-worlds", type=int, default=64)
    parser.add_argument("--min-goals", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=36.0)
    parser.add_argument("--cube-side-mm", type=float, default=56.7)
    parser.add_argument("--cube-mass-g", type=float, default=104.31)
    parser.add_argument("--actuator-torque-scale", type=float, default=1.0)
    parser.add_argument("--goal-tol-rad", type=float, default=None)
    parser.add_argument("--hold-seconds", type=float, default=2.0)
    parser.add_argument("--hold-steps", type=int, default=None)
    parser.add_argument("--goal-timeout-s", type=float, default=0.0)
    parser.add_argument("--goal-min-angle-deg", type=float, default=60.0)
    parser.add_argument("--disable-cube-pose", action="store_true")
    parser.add_argument("--zero-bias-off", action="store_true")
    parser.add_argument("--hardware-calibration", type=Path, default=None)
    parser.add_argument("--calibration-bias-margin-deg", type=float, default=None)
    parser.add_argument("--out-upward", type=Path, default=None)
    parser.add_argument("--out-dual", type=Path, default=None)
    parser.add_argument("--out-metrics", type=Path, default=None)
    parser.add_argument("--upward-az", type=float, default=42.0)
    parser.add_argument("--upward-el", type=float, default=16.0)
    parser.add_argument("--upward-dist", type=float, default=0.25)
    parser.add_argument("--top-az", type=float, default=60.0)
    parser.add_argument("--top-el", type=float, default=-40.0)
    parser.add_argument("--top-dist", type=float, default=0.26)
    parser.add_argument("--lookat", type=float, nargs=3, default=(0.175, 0.065, 0.238))
    add_pure_yaw_dr_args(parser)
    args = parser.parse_args()

    checkpoint_path = args.checkpoint.resolve()
    if not checkpoint_path.is_file():
        parser.error(f"checkpoint does not exist: {checkpoint_path}")

    t0 = time.monotonic()
    uuid = select_gpu(args.gpu)
    os.environ["WARP_CACHE_PATH"] = str(ROOT / "dexterity/cache/warp_left_upstream_v8")

    import torch
    import warp as wp

    wp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
    torch.backends.cuda.matmul.allow_tf32 = True

    with TemporaryDirectory(prefix="so3-hd-admit-") as admit_dir:
        with admit(args.gpu, uuid, Path(admit_dir), ROOT):
            wp.set_device("cuda:0")
            best_rollout = None
            candidate_summaries = []
            for seed in args.seeds:
                rollout = run_seed_rollout(checkpoint_path, args, seed)
                s = rollout["summary"]
                candidate_summaries.append(s)
                print(
                    f"[so3-hd] seed={seed} w={s['selected_world']}/{s['batch_worlds']}: "
                    f"goals={s['goals_reached']}/{s['goal_trials']} timeouts={s['premature_timeout_switches']} "
                    f"hold_err={s['mean_hold_err_deg']}deg hold_w3d={s['mean_hold_w3d_rad_s']} "
                    f"drops={s['drops']} peak={s['steady_peak_fraction_of_nominal_cap']:.3f} sc={s['self_contact']}",
                    flush=True,
                )
                if best_rollout is None:
                    best_rollout = rollout
                else:
                    bs = best_rollout["summary"]
                    if (s["drops"] == 0 and bs["drops"] > 0) or (
                        s["drops"] == bs["drops"] and s["goals_reached"] > bs["goals_reached"]
                    ):
                        best_rollout = rollout
                if s["drops"] == 0 and s["goals_reached"] >= args.min_goals and s["self_contact"] == 0:
                    print(f"[so3-hd] Selected clean seed {seed} (world {s['selected_world']}).", flush=True)
                    break

            assert best_rollout is not None
            lookat = tuple(float(v) for v in args.lookat)
            render_videos(
                best_rollout,
                title=args.title,
                cube_side_mm=args.cube_side_mm,
                upward_cam_cfg=(args.upward_az, args.upward_el, args.upward_dist),
                top_cam_cfg=(args.top_az, args.top_el, args.top_dist),
                lookat=lookat,
                out_upward=args.out_upward,
                out_dual=args.out_dual,
            )

            if args.out_metrics is not None:
                args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "selected": best_rollout["summary"],
                    "candidates": candidate_summaries,
                    "camera": {
                        "lookat": list(lookat),
                        "upward": {"azimuth": args.upward_az, "elevation": args.upward_el, "distance": args.upward_dist},
                        "top": {"azimuth": args.top_az, "elevation": args.top_el, "distance": args.top_dist},
                    },
                    "wall_s": time.monotonic() - t0,
                }
                args.out_metrics.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
                print(f"Wrote metrics: {args.out_metrics}", flush=True)


if __name__ == "__main__":
    main()
