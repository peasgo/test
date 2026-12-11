"""Evaluate a Revo3 Left Option B SO(3) SuperMimic actor on full uniform SO(3) goals and safety gates."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
YAW_V9 = ROOT / "experiments/yaw_active_v9"
YAW_V10 = ROOT / "experiments/yaw_upstream_v10"

for path in (str(HERE), str(YAW_V9), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)


def main():
    import copy
    import numpy as _np
    import imageio.v2 as imageio
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer
    from mjlab.viewer.viewer_config import ViewerConfig
    from portable import select_gpu
    from pure_yaw_dr import PURE_YAW_DR_DEFAULTS, add_pure_yaw_dr_args, pure_yaw_dr_options

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--gpu", type=int, choices=tuple(range(8)), default=5)
    parser.add_argument("--worlds", type=int, default=2)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--views", default="side,top")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=31415)
    parser.add_argument("--cube-side-mm", type=float, default=56.7)
    parser.add_argument("--cube-mass-g", type=float, default=104.31)
    parser.add_argument("--actuator-torque-scale", type=float, default=1.0)
    parser.add_argument("--goal-tol-rad", type=float, default=None)
    parser.add_argument("--hold-steps", type=int, default=None)
    parser.add_argument("--goal-timeout-s", type=float, default=8.0)
    parser.add_argument("--goal-min-angle-deg", type=float, default=45.0)
    parser.add_argument("--disable-cube-pose", action="store_true")
    parser.add_argument("--zero-bias-off", action="store_true")
    parser.add_argument("--hardware-calibration", type=Path, default=None)
    parser.add_argument("--calibration-bias-margin-deg", type=float, default=None)
    add_pure_yaw_dr_args(parser)
    args = parser.parse_args()

    checkpoint_path = args.checkpoint.resolve()
    if not checkpoint_path.is_file():
        parser.error(f"checkpoint does not exist: {checkpoint_path}")

    import numpy as np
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
    from in_hand_rotation_mjlab.world_model.model import quat_log
    from in_hand_rotation_mjlab.world_model.policy import Actor
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.recorder_manager import RecorderTermCfg
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.utils.lab_api.math import quat_apply
    from monitoring.evaluate_yaw_checkpoint import admit
    from pose_observation import CubePoseCamera, PoseHistory
    from so3_task import geodesic_error, goal_obs_from_pose_packet, relative_quat, sample_so3_goals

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

    goal_tol_rad = float(checkpoint.get("goal_tol_rad", 0.25) if args.goal_tol_rad is None else args.goal_tol_rad)
    hold_steps = int(checkpoint.get("hold_steps", 2) if args.hold_steps is None else args.hold_steps)
    delta_max_rad = float(checkpoint["delta_max_rad"])

    uuid = select_gpu(args.gpu)
    if args.out is None:
        args.out = checkpoint_path.parent.parent / f"eval_so3_{time.strftime('%Y%m%d_%H%M%S')}"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    os.environ["WARP_CACHE_PATH"] = str(ROOT / "dexterity/cache/warp_left_upstream_v8")
    wp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    with admit(args.gpu, uuid, out, ROOT):
        wp.set_device("cuda:0")
        with torch.cuda.stream(wp.stream_to_torch(wp.get_stream("cuda:0"))):
            env_cfg = make_config(
                args.worlds,
                args.seed,
                out,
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
            env_cfg.episode_length_s = args.seconds + 1.0
            if "cube_pose_deviation" in env_cfg.terminations:
                env_cfg.terminations["cube_pose_deviation"].params["max_tilt_error"] = 1e9
                env_cfg.terminations["cube_pose_deviation"].params["max_position_error"] = 0.08
            env_cfg.recorders = {"wm_terminal": RecorderTermCfg(func=R.TerminalRecorder)}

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
                VIEWS = {"side": dict(elevation=8.0, azimuth=0.0, distance=0.42), "top": dict(elevation=85.0, azimuth=90.0, distance=0.42), "under": dict(elevation=-52.0, azimuth=0.0, distance=0.42)}
                cams = {}
                for vn in args.views.split(","):
                    vc = copy.deepcopy(env.cfg.viewer)
                    vc.origin_type = ViewerConfig.OriginType.ASSET_BODY
                    vc.entity_name = "robot"
                    vc.body_name = "left_hand_base_link"
                    vc.width, vc.height = 640, 480
                    for k, v in VIEWS[vn].items():
                        setattr(vc, k, v)
                    r_ = OffscreenRenderer(model=env.sim.mj_model, cfg=vc, scene=env.scene, sim_model=env.sim.model, expanded_fields=env.sim.expanded_fields)
                    r_.initialize()
                    cams[vn] = r_
                frames = []
                every = max(1, int(round(1.0 / env.step_dt / args.fps)))

                camera_settings = checkpoint["cube_pose_camera"]
                camera_frames = int(checkpoint["cube_pose_history_frames"])
                camera = CubePoseCamera(env, L, camera_settings, args.seed + 931, disabled=args.disable_cube_pose)
                camera_history = PoseHistory(robot.data.joint_pos, camera_frames)
                camera_history.push(camera.observe())

                obs = wrapper.get_observations()
                obs = obs[0] if isinstance(obs, tuple) else obs
                s = R.read_state(env, L)
                q_quat_slice = slice(3 * L.nj + 3, 3 * L.nj + 7)
                goal_rng = torch.Generator(device="cuda:0").manual_seed(args.seed + 7777)
                min_goal_rad = math.radians(args.goal_min_angle_deg)
                cur_goal = sample_so3_goals(
                    s[:, q_quat_slice], math.pi, min_goal_rad, device="cuda:0", full_so3_prob=1.0, generator=goal_rng
                )
                cur_hold = torch.zeros(args.worlds, device="cuda:0")
                cur_goal_age = torch.zeros(args.worlds, dtype=torch.long, device="cuda:0")
                goal_timeout_steps = max(1, round(args.goal_timeout_s / env.step_dt))
                passed_040 = torch.zeros(args.worlds, dtype=torch.bool, device="cuda:0")

                monitor = OperatingSafetyMonitor(env)
                flags = wp.to_torch(monitor.step_flags)
                actuator_ids = robot.actuators[0].global_ctrl_ids.long()
                nominal_caps = s.new_tensor(env.sim.mj_model.actuator_forcerange[actuator_ids.cpu().numpy(), 1]).abs()
                pre_peak_nominal = torch.zeros((args.worlds, L.nj), device="cuda:0")
                steady_peak_nominal = torch.zeros((args.worlds, L.nj), device="cuda:0")

                steps = round(args.seconds / env.step_dt)
                substeps = steps * env_cfg.decimation
                native = env.sim.data
                start_pos = native.qpos[:, L.oq[:2]].clone()
                max_drift_m = torch.zeros(args.worlds, device="cuda:0")
                omega_3d_angle = torch.zeros(args.worlds, device="cuda:0")
                omega_axis_abs_angle = torch.zeros((args.worlds, 3), device="cuda:0")
                sample = 0
                upstream_substep = env.metrics_manager.compute_substep

                def capture_physics_step():
                    nonlocal sample
                    upstream_substep()
                    flags.zero_()
                    monitor.launch()
                    frac_now = native.actuator_force[:, actuator_ids].abs() / nominal_caps
                    if sample < 4:
                        torch.maximum(pre_peak_nominal, frac_now, out=pre_peak_nominal)
                    else:
                        torch.maximum(steady_peak_nominal, frac_now, out=steady_peak_nominal)
                    q = native.qpos[:, L.oq[3:]]
                    angular_world = quat_apply(q, native.qvel[:, L.ov[3:]])
                    omega_3d_angle.add_(angular_world.norm(dim=-1) * env.physics_dt)
                    omega_axis_abs_angle.add_(angular_world.abs() * env.physics_dt)
                    pos_xy = native.qpos[:, L.oq[:2]]
                    torch.maximum(max_drift_m, (pos_xy - start_pos).norm(dim=-1), out=max_drift_m)
                    sample += 1

                env.metrics_manager.compute_substep = capture_physics_step

                goals_reached_by_world = torch.zeros(args.worlds, dtype=torch.long, device="cuda:0")
                pass_040_total = 0
                goal_trials_total = 0
                time_to_goal_list = []
                directed_progress_sum = torch.zeros(args.worlds, device="cuda:0")
                geodesic_err_sum = torch.zeros(args.worlds, device="cuda:0")
                termination_counts = {name: 0 for name in env.termination_manager.active_terms}
                drop_count = 0
                termination_count = 0
                drops_by_world = torch.zeros(args.worlds, dtype=torch.bool, device="cuda:0")
                begin = time.monotonic()

                with torch.inference_mode():
                    for step in range(steps):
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

                        err_before = geodesic_error(s[:, q_quat_slice], cur_goal)
                        err_after = geodesic_error(terminal[:, q_quat_slice], cur_goal)
                        directed_progress_sum.add_(err_before - err_after)
                        geodesic_err_sum.add_(err_after)

                        within = (err_after <= goal_tol_rad) & ~done
                        cur_hold = torch.where(within, cur_hold + 1.0, 0.0)
                        cur_goal_age = cur_goal_age + 1
                        passed_040.logical_or_((err_after <= 0.40) & ~done)

                        reached = (cur_hold >= hold_steps) & ~done
                        if reached.any():
                            goals_reached_by_world[reached] += 1
                            time_to_goal_list.extend((cur_goal_age[reached].float() * env.step_dt).tolist())

                        timed_out_goal = (cur_goal_age >= goal_timeout_steps) & ~done & ~reached
                        finished_trial = reached | timed_out_goal | done
                        if finished_trial.any():
                            pass_040_total += int((passed_040 & finished_trial).sum())
                            goal_trials_total += int(finished_trial.sum())

                        terms_now = env.termination_manager.get_term
                        for name in termination_counts:
                            termination_counts[name] += int(terms_now(name).sum())
                        terminated = env.termination_manager.terminated.bool()
                        termination_count += int(terminated.sum())
                        dropped = terms_now("cube_fell").bool()
                        drop_count += int(dropped.sum())
                        drops_by_world.logical_or_(dropped)

                        if done.any():
                            start_pos[done] = native.qpos[:, L.oq[:2]][done]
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
                            passed_040[ids_r] = False

                        s = post_reset
                        obs = obs_next
                        if step % every == 0:
                            panes = []
                            for vn, c_ in cams.items():
                                c_.update(env.sim.data)
                                f = _np.asarray(c_.render())
                                panes.append(f[0] if f.ndim == 4 else f)
                            frames.append(_np.concatenate(panes, axis=1))

                if sample != substeps:
                    raise AssertionError(f"Expected {substeps} physics samples, captured {sample}")

                elapsed_s = steps * env.step_dt
                w3d_rates = omega_3d_angle / elapsed_s
                axis_rates = omega_axis_abs_angle / elapsed_s
                dir_rates = directed_progress_sum / elapsed_s
                goals_per_min = goals_reached_by_world.float() / (elapsed_s / 60.0)
                masks = wp.to_torch(monitor.history_flags)
                self_contact_worlds = int(((masks & 1) != 0).sum())

                steady_joint_max = steady_peak_nominal.amax(dim=0)
                top5_vals, top5_idx = torch.topk(steady_joint_max, k=5)

                result = {
                    "checkpoint": str(checkpoint_path),
                    "checkpoint_sha256": sha256(checkpoint_path.read_bytes()).hexdigest(),
                    "update": checkpoint.get("update"),
                    "worlds": args.worlds,
                    "seconds": elapsed_s,
                    "seed": args.seed,
                    "delta_max_rad": delta_max_rad,
                    "goal_tol_rad": goal_tol_rad,
                    "hold_steps": hold_steps,
                    "goals_reached_total": int(goals_reached_by_world.sum()),
                    "goals_per_env_min": {
                        "mean": float(goals_per_min.mean()),
                        "median": float(torch.quantile(goals_per_min, 0.5)),
                        "p95": float(torch.quantile(goals_per_min, 0.95)),
                    },
                    "pass_040_rad_fraction": pass_040_total / max(1, goal_trials_total),
                    "goal_trials_total": goal_trials_total,
                    "median_time_to_goal_s": float(np.median(time_to_goal_list)) if time_to_goal_list else None,
                    "mean_geodesic_error_deg": float(torch.rad2deg(geodesic_err_sum.mean() / steps)),
                    "omega_3d_rad_s": {
                        "mean": float(w3d_rates.mean()),
                        "median": float(torch.quantile(w3d_rates, 0.5)),
                        "p95": float(torch.quantile(w3d_rates, 0.95)),
                    },
                    "omega_3d_deg_s_mean": float(torch.rad2deg(w3d_rates.mean())),
                    "omega_axis_abs_rad_s_mean": {
                        "wx": float(axis_rates[:, 0].mean()),
                        "wy": float(axis_rates[:, 1].mean()),
                        "wz": float(axis_rates[:, 2].mean()),
                    },
                    "directed_progress_rad_s": {
                        "mean": float(dir_rates.mean()),
                        "median": float(torch.quantile(dir_rates, 0.5)),
                        "p95": float(torch.quantile(dir_rates, 0.95)),
                    },
                    "directed_progress_deg_s_mean": float(torch.rad2deg(dir_rates.mean())),
                    "drops": drop_count,
                    "worlds_dropped": int(drops_by_world.sum()),
                    "terminations": termination_count,
                    "termination_counts": termination_counts,
                    "pre_action_t_lt_0p02s_peak_fraction_of_nominal_cap": float(pre_peak_nominal.max()),
                    "steady_t_ge_0p02s_peak_fraction_of_nominal_cap": float(steady_peak_nominal.max()),
                    "steady_top5_joints": [
                        [JOINTS[int(idx)], float(val)] for val, idx in zip(top5_vals.tolist(), top5_idx.tolist())
                    ],
                    "peak_torque_fraction_of_nominal_model_cap": float(
                        (wp.to_torch(monitor.joint_torques) / nominal_caps).max()
                    ),
                    "self_contact_worlds": self_contact_worlds,
                    "self_contact_world_fraction": self_contact_worlds / args.worlds,
                    "cube_horizontal_drift_mm": {
                        "median_world_max": float(torch.quantile(max_drift_m, 0.5) * 1000.0),
                        "p95_world_max": float(torch.quantile(max_drift_m, 0.95) * 1000.0),
                        "max_world_max": float(max_drift_m.max() * 1000.0),
                    },
                    "wall_s": time.monotonic() - begin,
                }
                imageio.mimsave(out / "so3_render.mp4", frames, fps=args.fps, codec="libx264", quality=7)
                (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
                print(json.dumps(result, indent=2, allow_nan=False), flush=True)
            finally:
                env.close()


if __name__ == "__main__":
    main()
