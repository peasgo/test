"""Stage 2: Live 4-Channel [RGB, DeltaD] GoalDex Online DAgger.

Distills the Stage 1 Multi-Object full-180deg SO(3) teacher into the strictly
zero-privileged `ImageGoalMultiObjActor` using live D405 4ch [RGB, DeltaD(d_palm)]
camera observations and open-palm `I_goal` renders, saving 100% drop-in checkpoints
for `eval_multiobj_supermimic.py`.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ROOT = HERE.parents[2]
YAW_V9 = ROOT / "experiments" / "yaw_active_v9"
YAW_V10 = ROOT / "experiments" / "yaw_upstream_v10"
UPSTREAM_SRC = YAW_V10 / "upstream_src"
SO3_OPTB = ROOT / "experiments" / "so3_optb_supermimic"

for _p in (str(HERE), str(PARENT), str(SO3_OPTB), str(YAW_V9), str(UPSTREAM_SRC), str(ROOT / "dexterity"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pure_yaw_dr import PURE_YAW_DR_DEFAULTS, add_pure_yaw_dr_args
from train_so3_rgb_supermimic import pick_idle_gpu
from multiobj.train_multiobj_supermimic import _save_multiobj_deploy_ckpt, proprio_3x

DEFAULT_TEACHER_CKPT = (
    PARENT / "runs" / "so3_multiobj_teacher_ppo_s42" / "ckpt" / "teacher_multiobj_best.pt"
)
DEFAULT_VIS_ENCODER_CKPT = (
    PARENT / "runs" / "multiobj_pretrain_v5_s42" / "multiobj_encoder_pretrained.pt"
)


def build_arg_parser() -> argparse.ArgumentParser:
    from so3_rgb_task import (
        D405_FOVY_DEG,
        DEFAULT_CALIBRATION,
        DEFAULT_CALIBRATION_MULTIBOOT,
        DEFAULT_PLANT_ARCHIVE,
        DEFAULT_PLANT_PARAM_DIR,
    )
    from multiobj.multiobj_env import DEFAULT_MULTIOBJ_HW

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=PARENT / "runs" / "so3_multiobj_dagger_v1_s42")
    ap.add_argument("--teacher-ckpt", type=Path, default=DEFAULT_TEACHER_CKPT)
    ap.add_argument("--vis-encoder-ckpt", type=Path, default=DEFAULT_VIS_ENCODER_CKPT)
    ap.add_argument("--gpu", default="auto")
    ap.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-admit-wait", action="store_true")

    ap.add_argument("--envs", type=int, default=96)
    ap.add_argument("--rounds", type=int, default=24)
    ap.add_argument("--steps-per-round", type=int, default=160)
    ap.add_argument("--episode-seconds", type=float, default=25.0)
    ap.add_argument("--buffer-cap", type=int, default=200000)
    ap.add_argument("--grad-steps-per-round", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)

    ap.add_argument("--d-z", type=int, choices=(128, 192), default=128)
    ap.add_argument("--obs-window", type=int, default=4)
    ap.add_argument("--obs-noise", type=float, default=0.01)
    ap.add_argument("--img-height", type=int, default=DEFAULT_MULTIOBJ_HW[0])
    ap.add_argument("--img-width", type=int, default=DEFAULT_MULTIOBJ_HW[1])
    ap.add_argument("--d405-fovy", type=float, default=D405_FOVY_DEG)
    ap.add_argument("--depth-mask-max-m", type=float, default=0.25)
    ap.add_argument("--depth-noise-std-m", type=float, default=0.0015)
    ap.add_argument("--photometric-aug", action=argparse.BooleanOptionalAction, default=True)

    ap.add_argument("--delta-max-rad", type=float, default=0.07)
    ap.add_argument("--zero-bias-start-scale", type=float, default=1.0)
    ap.add_argument("--goal-tol-rad", type=float, default=0.25)
    ap.add_argument("--hold-steps", type=int, default=2)
    ap.add_argument("--goal-timeout-s", type=float, default=8.0)

    ap.add_argument("--plant-archive", type=Path, default=DEFAULT_PLANT_ARCHIVE)
    ap.add_argument("--plant-parameter-dir", type=Path, default=DEFAULT_PLANT_PARAM_DIR)
    ap.add_argument("--hardware-calibration", type=Path, default=DEFAULT_CALIBRATION)
    ap.add_argument("--hardware-calibration-multiboot", type=Path, default=DEFAULT_CALIBRATION_MULTIBOOT)
    ap.add_argument("--calibration-bias-margin-deg", type=float, default=0.5)
    ap.add_argument("--calibration-ramp-mean", action="store_true")
    ap.add_argument("--joint-limit-mode", default="j4-corrected")
    ap.add_argument("--joint-limit-reserve-deg", type=float, default=7.8)
    ap.add_argument("--joint-command-inset-deg", type=float, default=6.55)
    ap.add_argument("--thumb-mcp-command-max-deg", type=float, default=39.0)
    ap.add_argument("--j4-command-min-deg", type=float, default=-11.0)
    ap.add_argument("--middle-mpr-command-max-deg", type=float, default=14.5)
    ap.add_argument("--actuator-torque-scale", type=float, default=1.0)

    ap.add_argument("--smoke", action="store_true")
    add_pure_yaw_dr_args(ap)
    ap.set_defaults(**PURE_YAW_DR_DEFAULTS)
    return ap


def _beta_for_round(rnd: int, total_rounds: int) -> float:
    if total_rounds <= 3:
        if rnd == 1:
            return 1.0
        if rnd < total_rounds:
            return 0.5
        return 0.0
    if rnd <= 4:
        return 1.0
    if rnd <= 8:
        return 0.6
    if rnd <= 12:
        return 0.3
    if rnd <= 16:
        return 0.1
    return 0.0


def run_dagger(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    import warp as wp

    from dexterity.numerics import require_finite_model_state
    from in_hand_rotation_mjlab.world_model import record as R
    from in_hand_rotation_mjlab.world_model.model import CommandMap, quat_log
    from in_hand_rotation_mjlab.world_model.policy import Actor
    from pose_observation import CubePoseCamera, PoseHistory
    import so3_task
    from so3_rgb_task import (
        D405PhotometricAugmenter,
        RollingObsWindow,
        geodesic_error_matrix,
        quat_to_matrix,
        rot6d_to_matrix,
    )
    from multiobj.multiobj_env import (
        DELTA_D_SCALE_M,
        NOMINAL_D_PALM_M,
        OpenPalmGoalEnv,
        build_multiobj_rgb_env,
        read_d405_rgbd_4ch,
    )
    from multiobj.multiobj_networks import ImageGoalMultiObjActor, VisualEncoder4Ch, unit_vec

    if args.smoke:
        args.envs = min(args.envs, 24)
        args.rounds = min(args.rounds, 3)
        args.steps_per_round = min(args.steps_per_round, 16)
        args.grad_steps_per_round = min(args.grad_steps_per_round, 5)
        args.batch_size = min(args.batch_size, 128)
        args.buffer_cap = min(args.buffer_cap, 4096)

    out = Path(args.out).resolve()
    ckpt_dir = out / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    dev = args.device
    wp.config.kernel_cache_dir = os.environ.get("WARP_CACHE_PATH", "/tmp/warp_cache")
    wp.set_device(dev)

    img_hw = (int(args.img_height), int(args.img_width))

    with ExitStack() as stack:
        if dev.startswith("cuda") and not args.skip_admit_wait:
            from monitoring.evaluate_yaw_checkpoint import admit
            from portable import select_gpu

            gpu_idx = int(os.environ.get("YAW_GPU", pick_idle_gpu(args.gpu)))
            uuid = os.environ.get("YAW_GPU_UUID") or select_gpu(gpu_idx)
            stack.enter_context(admit(gpu_idx, uuid, out, ROOT))

        if torch.cuda.is_available() and dev.startswith("cuda"):
            torch.cuda.init()
            torch.cuda.set_device(dev)
            torch.cuda.reset_peak_memory_stats(dev)

        env, wenv, L, rec, _hw_cal, _dig, _ext, mobj_rand, cam_id = build_multiobj_rgb_env(
            args,
            out,
            stack,
            device=dev,
            split="train",
            enable_self_contact=False,
            grouped_per_env=True,
            enable_camera=True,
        )
        goal_env = OpenPalmGoalEnv(args, out, stack, batch_worlds=min(48, int(args.envs)), device=dev)

        nj, N, dt = L.nj, int(args.envs), env.step_dt
        robot = env.scene["robot"]
        q_default = robot.data.default_joint_pos[0, L.term.target_ids].clone().to(dev)
        base_task = so3_task.SO3Task(nj, q_default, L.base_p[0].clone(), L.base_q[0].clone(), dt)

        lower, upper = L.term._joint_limits(slice(None))
        limits = torch.stack((lower[0], upper[0]), dim=-1)
        meta = dict(
            delta_min=L.term._delta_min.tolist(),
            delta_max=L.term._delta_max.tolist(),
            max_lead=None if L.term._max_lead is None else L.term._max_lead.tolist(),
            soft_limits=limits.tolist(),
            clip_to_joint_limits=bool(L.term.cfg.clip_to_joint_limits),
            step_dt=dt,
            nj=nj,
        )
        cmap = CommandMap(meta).to(dev)

        # Frozen Stage 1 Multi-Object Teacher
        ck_t = torch.load(Path(args.teacher_ckpt), map_location="cpu", weights_only=True)
        teacher = Actor.from_checkpoint(ck_t).to(dev).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        cam_cfg_t = dict(ck_t["cube_pose_camera"])
        cam_frames_t = int(ck_t["cube_pose_history_frames"])
        camera = CubePoseCamera(env, L, cam_cfg_t, args.seed + 931, disabled=False)
        camera_history = PoseHistory(robot.data.joint_pos, cam_frames_t)
        camera_history.push(camera.observe())

        # Frozen 4ch E_vis + RelRotProbe + ShapeProbe + trainable zero-privileged Student
        vis_encoder = VisualEncoder4Ch(d_z=args.d_z, img_hw=img_hw).to(dev)
        payload = vis_encoder.load_full_encoder(args.vis_encoder_ckpt)
        vis_encoder.set_freeze_mode(freeze_backbone=True, freeze_proj_head=True)
        pre_rel_sd = payload["rel_rot_probe"]
        pre_shape_sd = payload["shape_probe"]
        pre_rel_hidden = int(payload.get("rel_hidden", 384))
        pre_alpha = float(payload.get("alpha", 1.0))

        d_prop = 3 * nj
        prop_dim = int(args.obs_window) * d_prop
        actor_obs_dim = int(args.obs_window) * (d_prop + int(args.d_z)) + int(args.d_z)
        actor = ImageGoalMultiObjActor(
            actor_obs_dim,
            nj,
            obs_window=int(args.obs_window),
            d_z=int(args.d_z),
            use_vis_readout=True,
            rel_hidden=pre_rel_hidden,
        ).to(dev)
        actor.load_vis_readouts(
            {k: v.to(dev) for k, v in pre_rel_sd.items()},
            {k: v.to(dev) for k, v in pre_shape_sd.items()},
        )

        opt = torch.optim.AdamW(
            actor.trainable_parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, int(args.rounds)), eta_min=5e-5
        )

        photo_aug = D405PhotometricAugmenter(
            enabled=bool(args.photometric_aug),
            num_envs=N,
            bg_clutter_prob=0.0,
            blur_prob=0.25,
            glare_prob=0.25,
            shadow_prob=0.40,
            hole_prob=0.20,
            noise_std=0.008,
        )
        photo_aug.reset_envs(None, device=dev)

        # GPU DAgger Replay Buffer
        cap = int(args.buffer_cap)
        buf_prop = torch.empty((cap, prop_dim), device=dev, dtype=torch.float32)
        buf_geo = torch.empty((cap, 24), device=dev, dtype=torch.float32)
        buf_act = torch.empty((cap, nj), device=dev, dtype=torch.float32)
        buf_ptr = 0
        buf_len = 0

        def _render_goals(ids: torch.Tensor, gq: torch.Tensor) -> torch.Tensor:
            cam_p = env.sim.model.cam_pos[ids, cam_id]
            cam_q = env.sim.model.cam_quat[ids, cam_id]
            rgbd_g = goal_env.render_goal_rgbd(
                mobj_rand.obj_idx[ids],
                mobj_rand.mat_idx[ids],
                gq,
                cam_p,
                cam_q,
                training=False,
                out_hw=img_hw,
            )
            return unit_vec(vis_encoder(rgbd_g))

        # Initial observations matching eval_multiobj_supermimic.py 1:1
        obs_raw = wenv.get_observations()
        obs_dict = obs_raw[0] if isinstance(obs_raw, tuple) else obs_raw
        s_raw = R.read_state(env, L)

        goal_rng = torch.Generator(device=dev).manual_seed(args.seed + 4242)
        cur_goal_q = so3_task.sample_so3_goals(
            s_raw[:, base_task.S["quat"]],
            math.radians(90.0),
            math.radians(30.0),
            device=dev,
            full_so3_prob=0.35,
            generator=goal_rng,
        )
        all_ids = torch.arange(N, device=dev, dtype=torch.long)
        z_goal_u = _render_goals(all_ids, cur_goal_q)

        obs_win = RollingObsWindow(N, int(args.obs_window), d_prop, int(args.d_z), dev)
        prev_act = torch.zeros(N, nj, device=dev)
        cur_cmd = s_raw[:, 2 * nj : 3 * nj].clone()
        wb0 = robot.data.encoder_bias[:, L.term.target_ids] if hasattr(robot.data, "encoder_bias") else torch.zeros(N, nj, device=dev)
        rgbd0 = read_d405_rgbd_4ch(
            env,
            L,
            cam_id,
            out_hw=img_hw,
            photometric_aug=photo_aug,
            training=bool(args.photometric_aug),
            depth_noise_std_m=float(args.depth_noise_std_m),
        )
        z_u0 = unit_vec(vis_encoder(rgbd0))
        o_prop0 = proprio_3x(s_raw[:, :nj] + wb0, cur_cmd, prev_act, q_default, noise_std=float(args.obs_noise))
        obs_win.reset_all(o_prop0, z_u0)

        hold = torch.zeros(N, device=dev)
        goal_age = torch.zeros(N, dtype=torch.long, device=dev)
        timeout_steps = max(1, round(float(args.goal_timeout_s) / dt))
        eye3 = torch.eye(3, device=dev, dtype=torch.float32).unsqueeze(0)

        log_f = stack.enter_context((out / "log.jsonl").open("w"))
        best_score = -1e9
        best_saved = False
        last_log: dict[str, Any] = {}
        t0 = time.time()

        print(
            f"[dagger] start N={N} rounds={args.rounds} steps/rnd={args.steps_per_round} "
            f"obs_win={args.obs_window} prop_dim={prop_dim} actor_obs={actor_obs_dim} on {dev}",
            flush=True,
        )

        for rnd in range(1, int(args.rounds) + 1):
            r_t0 = time.perf_counter()
            beta = _beta_for_round(rnd, int(args.rounds))
            if rnd <= 6 and int(args.rounds) > 3:
                g_max_rad, g_min_rad, g_full_p = math.radians(90.0), math.radians(30.0), 0.35
            else:
                g_max_rad, g_min_rad, g_full_p = math.pi, math.radians(45.0), 1.0

            use_teacher = torch.rand(N, device=dev) < beta
            actor.eval()
            vis_encoder.eval()

            alive_steps = 0
            w3d_sum = dir_sum = err_sum = act_mae_sum = 0.0
            hits = drops = 0
            near_err_sum = 0.0
            near_cnt = 0
            dots_all: list[torch.Tensor] = []
            sims_all: list[torch.Tensor] = []

            with torch.no_grad():
                for _step in range(int(args.steps_per_round)):
                    wb = (
                        robot.data.encoder_bias[:, L.term.target_ids]
                        if hasattr(robot.data, "encoder_bias")
                        else torch.zeros(N, nj, device=dev)
                    )
                    q_meas = s_raw[:, :nj] + wb
                    rgbd = read_d405_rgbd_4ch(
                        env,
                        L,
                        cam_id,
                        out_hw=img_hw,
                        photometric_aug=photo_aug,
                        training=bool(args.photometric_aug),
                        depth_noise_std_m=float(args.depth_noise_std_m),
                    )
                    z_u = unit_vec(vis_encoder(rgbd))
                    o_prop = proprio_3x(q_meas, cur_cmd, prev_act, q_default, noise_std=float(args.obs_noise))
                    obs_win.push(o_prop, z_u)

                    student_obs = obs_win.actor_obs(z_goal_u)
                    prop_flat = actor.extract_prop_flat(student_obs)
                    geo_t = actor.compute_geo_feat(student_obs)
                    if rnd <= 10:
                        actor.prop_norm.update(prop_flat)

                    teacher_ob = torch.cat(
                        (
                            obs_dict["actor"],
                            camera_history.observation(),
                            so3_task.goal_obs_from_pose_packet(camera_history.history[:, -1, :], cur_goal_q),
                        ),
                        dim=-1,
                    )
                    a_teacher = teacher(teacher_ob).clamp(-1.0, 1.0)
                    a_student = actor.forward_from_geo(prop_flat, geo_t, noise=0.0).clamp(-1.0, 1.0)
                    act_mae_sum += float((a_student - a_teacher).abs().mean().item())

                    # Store into ring buffer
                    end = buf_ptr + N
                    if end <= cap:
                        buf_prop[buf_ptr:end] = prop_flat
                        buf_geo[buf_ptr:end] = geo_t
                        buf_act[buf_ptr:end] = a_teacher
                    else:
                        first = cap - buf_ptr
                        rem = N - first
                        buf_prop[buf_ptr:] = prop_flat[:first]
                        buf_geo[buf_ptr:] = geo_t[:first]
                        buf_act[buf_ptr:] = a_teacher[:first]
                        buf_prop[:rem] = prop_flat[first:]
                        buf_geo[:rem] = geo_t[first:]
                        buf_act[:rem] = a_teacher[first:]
                    buf_ptr = (buf_ptr + N) % cap
                    buf_len = min(cap, buf_len + N)

                    # Live 4ch vision diagnostics against privileged R_cur, R_goal
                    R_cur = quat_to_matrix(s_raw[:, base_task.S["quat"]])
                    R_goal = quat_to_matrix(cur_goal_q)
                    R_rel_gt = R_goal @ R_cur.transpose(-2, -1)
                    d_theta = geodesic_error_matrix(R_rel_gt, eye3.expand_as(R_rel_gt))
                    rel_err_deg = geodesic_error_matrix(rot6d_to_matrix(geo_t[:, :6]), R_rel_gt) * (180.0 / math.pi)
                    near = d_theta <= math.radians(65.0)
                    if bool(near.any().item()):
                        near_err_sum += float(rel_err_deg[near].sum().item())
                        near_cnt += int(near.sum().item())
                    dots_all.append(geo_t[:, 16].detach())
                    sims_all.append(torch.exp(-pre_alpha * d_theta).detach())

                    a_exec = torch.where(use_teacher[:, None], a_teacher, a_student)
                    next_cmd_live = cmap(cur_cmd, a_exec, q_meas)

                    rec.clear()
                    obs_next, _rw, dones, _ex = wenv.step(a_exec)
                    d = dones.bool()
                    obs_dict = obs_next[0] if isinstance(obs_next, tuple) else obs_next
                    camera_history.push(camera.observe(d), d)

                    s_post_raw = R.read_state(env, L)
                    s_true_raw = s_post_raw.clone()
                    if d.any() and rec.ids is not None and len(rec.ids):
                        s_true_raw[rec.ids] = rec.rows

                    eb = so3_task.geodesic_error(s_raw[:, base_task.S["quat"]], cur_goal_q)
                    ea = so3_task.geodesic_error(s_true_raw[:, base_task.S["quat"]], cur_goal_q)
                    dq = so3_task.relative_quat(s_raw[:, base_task.S["quat"]], s_true_raw[:, base_task.S["quat"]])
                    w3d = quat_log(dq).norm(dim=-1) / dt

                    al = ~d
                    if al.any():
                        alive_steps += int(al.sum().item())
                        w3d_sum += float(w3d[al].sum().item())
                        dir_sum += float(((eb[al] - ea[al]) / dt).sum().item())
                        err_sum += float(ea[al].sum().item())

                    is_drop = d & ~env.reset_time_outs.bool()
                    drops += int(is_drop.sum().item())
                    hold = torch.where((ea <= float(args.goal_tol_rad)) & al, hold + 1.0, 0.0)
                    reached = (hold >= float(args.hold_steps)) & al
                    hits += int(reached.sum().item())
                    goal_age = torch.where(al, goal_age + 1, 0)
                    timed_out = (goal_age >= timeout_steps) & al & ~reached

                    cur_cmd = torch.where(d[:, None], s_post_raw[:, 2 * nj : 3 * nj], next_cmd_live)
                    prev_act = torch.where(d[:, None], 0.0, a_exec)

                    resample = d | reached | timed_out
                    if resample.any():
                        ids_r = resample.nonzero(as_tuple=False).squeeze(-1)
                        new_q = so3_task.sample_so3_goals(
                            s_post_raw[ids_r, base_task.S["quat"]],
                            g_max_rad,
                            g_min_rad,
                            device=dev,
                            full_so3_prob=g_full_p,
                            generator=goal_rng,
                        )
                        cur_goal_q[ids_r] = new_q
                        hold[ids_r] = 0.0
                        goal_age[ids_r] = 0
                        z_goal_u[ids_r] = _render_goals(ids_r, new_q)

                    if d.any():
                        ids_d = d.nonzero(as_tuple=False).squeeze(-1)
                        photo_aug.reset_envs(ids_d, device=dev)
                        rgbd_post = read_d405_rgbd_4ch(
                            env,
                            L,
                            cam_id,
                            out_hw=img_hw,
                            photometric_aug=photo_aug,
                            training=bool(args.photometric_aug),
                            depth_noise_std_m=float(args.depth_noise_std_m),
                        )
                        z_post_u = unit_vec(vis_encoder(rgbd_post))
                        wb_post = (
                            robot.data.encoder_bias[:, L.term.target_ids]
                            if hasattr(robot.data, "encoder_bias")
                            else torch.zeros(N, nj, device=dev)
                        )
                        o_prop_post = proprio_3x(
                            s_post_raw[:, :nj] + wb_post, cur_cmd, prev_act, q_default, noise_std=float(args.obs_noise)
                        )
                        obs_win.reset_envs(ids_d, o_prop_post[ids_d], z_post_u[ids_d])

                    s_raw = s_post_raw

            # Supervised DAgger update (prop_norm frozen after round 10)
            actor.train()
            actor.prop_norm.eval()
            n_grad = int(args.grad_steps_per_round) * (2 if rnd == 1 else 1)
            bs = min(int(args.batch_size), buf_len)
            loss_sum = 0.0
            for _ in range(n_grad):
                idx = torch.randint(0, buf_len, (bs,), device=dev)
                pred = actor.forward_from_geo(buf_prop[idx], buf_geo[idx], noise=0.0)
                targ = buf_act[idx]
                loss = F.mse_loss(pred, targ) + 0.25 * F.smooth_l1_loss(pred, targ, beta=0.1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.trainable_parameters(), 1.0)
                opt.step()
                loss_sum += float(loss.item())
            sched.step()
            require_finite_model_state({"actor": actor, "vis_encoder": vis_encoder})

            dt_rnd = max(time.perf_counter() - r_t0, 1e-6)
            env_min = N * int(args.steps_per_round) * dt / 60.0
            w3d_now = w3d_sum / max(1, alive_steps)
            dir_now = dir_sum / max(1, alive_steps)
            err_deg_now = (err_sum / max(1, alive_steps)) * (180.0 / math.pi)
            gpm_now = hits / max(env_min, 1e-9)
            drops_now = drops / max(env_min, 1e-9)
            act_mae = act_mae_sum / max(1, int(args.steps_per_round))
            live_rel_near_deg = near_err_sum / max(1, near_cnt)

            dots_cat = torch.cat(dots_all, dim=0)
            sims_cat = torch.cat(sims_all, dim=0)
            dc = dots_cat - dots_cat.mean()
            tc = sims_cat - sims_cat.mean()
            live_dot_corr = float(((dc * tc).sum() / (dc.norm() * tc.norm()).clamp_min(1e-8)).item())
            vram_gb = (torch.cuda.max_memory_allocated(dev) / (1024 ** 3)) if dev.startswith("cuda") else 0.0

            st = dict(
                round=rnd,
                beta=beta,
                max_goal_deg=round(math.degrees(g_max_rad)),
                buffer_len=buf_len,
                loss=loss_sum / max(1, n_grad),
                act_mae=act_mae,
                live_rel_near_deg=live_rel_near_deg,
                live_dot_corr=live_dot_corr,
                w3d=w3d_now,
                dir_now=dir_now,
                gpm_now=gpm_now,
                drops_now=drops_now,
                mean_err_deg=err_deg_now,
                fps=(N * int(args.steps_per_round)) / dt_rnd,
                s_per_round=dt_rnd,
                lr=float(opt.param_groups[0]["lr"]),
                vram_peak_gb=vram_gb,
            )
            log_f.write(json.dumps(st) + "\n")
            log_f.flush()
            last_log = st

            print(
                f"[dagger] rnd {rnd:2d}/{args.rounds} beta={beta:.1f} gmax={st['max_goal_deg']:3d}d "
                f"fps={st['fps']:6.0f} ({dt_rnd:.1f}s) vram={vram_gb:.2f}GB | "
                f"loss={st['loss']:.4f} mae={act_mae:.3f} rel65={live_rel_near_deg:.1f}d corr={live_dot_corr:.3f} | "
                f"w3d={w3d_now:.3f} dir={dir_now:+.3f} gpm={gpm_now:.2f} drp={drops_now:.2f} err={err_deg_now:.1f}d",
                flush=True,
            )

            if beta == 0.0 and drops_now <= 2.5:
                cand_score = float(dir_now) - 0.08 * float(drops_now)
                if cand_score > best_score:
                    best_score = cand_score
                    best_saved = True
                    _save_multiobj_deploy_ckpt(
                        ckpt_dir / "actor_multiobj_best.pt",
                        actor, vis_encoder, q_default, args, img_hw, rnd, meta, NOMINAL_D_PALM_M, DELTA_D_SCALE_M,
                    )

        final_ckpt = ckpt_dir / "actor_multiobj_final.pt"
        _save_multiobj_deploy_ckpt(
            final_ckpt, actor, vis_encoder, q_default, args, img_hw, int(args.rounds), meta, NOMINAL_D_PALM_M, DELTA_D_SCALE_M
        )
        if not best_saved:
            _save_multiobj_deploy_ckpt(
                ckpt_dir / "actor_multiobj_best.pt",
                actor, vis_encoder, q_default, args, img_hw, int(args.rounds), meta, NOMINAL_D_PALM_M, DELTA_D_SCALE_M,
            )
        summary = dict(
            out=str(out),
            best_ckpt=str(ckpt_dir / "actor_multiobj_best.pt"),
            final_ckpt=str(final_ckpt),
            wall_s=time.time() - t0,
            **last_log,
        )
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.device.startswith("cuda"):
        from portable import select_gpu

        gpu_idx = pick_idle_gpu(args.gpu)
        select_gpu(gpu_idx)
        args.gpu = gpu_idx
    summary = run_dagger(args)
    print(f"[dagger] completed -> {summary['best_ckpt']} (wall={summary['wall_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
