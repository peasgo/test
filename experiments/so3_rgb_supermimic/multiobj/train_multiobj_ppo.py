"""Train Cross-Object Image-Goal SO(3) dexterous rotation via Real-Physics Asymmetric PPO
(zero-privileged ImageGoalMultiObjActor + privileged 12D xi_obj Critic at 2,400 GPU envs),
producing 100% drop-in checkpoints compatible with `eval_multiobj_supermimic.py`.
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

from pure_yaw_dr import add_pure_yaw_dr_args
from train_so3_rgb_supermimic import pick_idle_gpu
from multiobj.train_multiobj_supermimic import _save_multiobj_deploy_ckpt, proprio_3x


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
    ap.add_argument("command", nargs="?", choices=("train",), default="train")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--gpu", default="auto")
    ap.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-admit-wait", action="store_true")

    ap.add_argument("--envs", type=int, default=2400)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--episode-seconds", type=float, default=20.0)
    ap.add_argument("--warmup-steps", type=int, default=16)
    ap.add_argument("--warmup-noise", type=float, default=0.18)

    # Vision & readout curriculum (metadata + ImaginedVisualReadout calibration)
    ap.add_argument("--vis-encoder-ckpt", type=Path, default=None)
    ap.add_argument("--d-z", type=int, choices=(128, 192), default=128)
    ap.add_argument("--obs-window", type=int, default=4)
    ap.add_argument("--obs-noise", type=float, default=0.01)
    ap.add_argument("--vis-noise-ramp-iters", type=int, default=250)
    ap.add_argument("--img-height", type=int, default=DEFAULT_MULTIOBJ_HW[0])
    ap.add_argument("--img-width", type=int, default=DEFAULT_MULTIOBJ_HW[1])
    ap.add_argument("--d405-fovy", type=float, default=D405_FOVY_DEG)
    ap.add_argument("--depth-mask-max-m", type=float, default=0.25)
    ap.add_argument("--untextured-prob", type=float, default=0.0)

    # PPO hyperparameters
    ap.add_argument("--init-std", type=float, default=0.25)
    ap.add_argument("--min-std", type=float, default=0.04)
    ap.add_argument("--max-std", type=float, default=0.45)
    ap.add_argument("--ppo-epochs", type=int, default=5)
    ap.add_argument("--num-minibatches", type=int, default=4)
    ap.add_argument("--clip-param", type=float, default=0.2)
    ap.add_argument("--desired-kl", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--critic-lr", type=float, default=1e-3)
    ap.add_argument("--entropy-coef", type=float, default=0.0)
    ap.add_argument("--value-loss-coef", type=float, default=1.0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--drop-penalty", type=float, default=5.0)

    # Ramps & logging
    ap.add_argument("--zero-bias-start-scale", type=float, default=0.25)
    ap.add_argument("--zero-bias-ramp-iters", type=int, default=350)
    ap.add_argument("--safety-start-scale", type=float, default=0.10)
    ap.add_argument("--safety-ramp-iters", type=int, default=300)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--tb", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--smoke", action="store_true")

    # Hardware plant & calibration
    ap.add_argument("--plant-archive", type=Path, default=DEFAULT_PLANT_ARCHIVE)
    ap.add_argument("--plant-parameter-dir", type=Path, default=DEFAULT_PLANT_PARAM_DIR)
    ap.add_argument("--hardware-calibration", type=Path, default=DEFAULT_CALIBRATION)
    ap.add_argument("--hardware-calibration-multiboot", type=Path, default=DEFAULT_CALIBRATION_MULTIBOOT)
    ap.add_argument("--calibration-bias-margin-deg", type=float, default=0.5)
    ap.add_argument("--calibration-ramp-mean", action="store_true")
    ap.add_argument("--delta-max-rad", type=float, default=0.07)
    ap.add_argument("--joint-limit-mode", default="j4-corrected")
    ap.add_argument("--joint-limit-reserve-deg", type=float, default=7.8)
    ap.add_argument("--joint-command-inset-deg", type=float, default=6.55)
    ap.add_argument("--thumb-mcp-command-max-deg", type=float, default=39.0)
    ap.add_argument("--j4-command-min-deg", type=float, default=-11.0)
    ap.add_argument("--middle-mpr-command-max-deg", type=float, default=14.5)
    ap.add_argument("--actuator-torque-scale", type=float, default=1.0)

    # SO(3) task & safety weights
    ap.add_argument("--goal-tol-rad", type=float, default=0.25)
    ap.add_argument("--hold-steps", type=int, default=2)
    ap.add_argument("--goal-timeout-s", type=float, default=8.0)
    ap.add_argument("--goal-min-angle-deg", type=float, default=45.0)
    ap.add_argument("--goal-curr-levels", type=str, default="45,75,110,150,180")
    ap.add_argument("--goal-curr-min-iters", type=int, default=25)
    ap.add_argument("--goal-curr-dir-thresh", type=float, default=0.20)
    ap.add_argument("--goal-curr-gpm-thresh", type=float, default=2.5)
    ap.add_argument("--goal-curr-max-drops", type=float, default=1.2)
    ap.add_argument("--full-so3-prob", type=float, default=0.15)

    ap.add_argument("--w-prog", type=float, default=15.0)
    ap.add_argument("--omega-clip", type=float, default=2.5)
    ap.add_argument("--w-alive", type=float, default=0.25)
    ap.add_argument("--w-align", type=float, default=0.0)
    ap.add_argument("--w-prec", type=float, default=1.5)
    ap.add_argument("--prec-scale", type=float, default=0.35)
    ap.add_argument("--w-reach", type=float, default=2.0)
    ap.add_argument("--w-complete", type=float, default=5.0)
    ap.add_argument("--w-ortho", type=float, default=0.0)
    ap.add_argument("--w-rot-dist", type=float, default=-0.25)
    ap.add_argument("--w-pos-drift", type=float, default=100.0)
    ap.add_argument("--pos-free-m", type=float, default=0.015)
    ap.add_argument("--w-linvel", type=float, default=-0.20)
    ap.add_argument("--w-pose", type=float, default=0.0)
    ap.add_argument("--pose-tol", type=float, default=0.35)
    ap.add_argument("--w-fall", type=float, default=-15.0)
    ap.add_argument("--w-act-rate", type=float, default=-0.01)

    ap.add_argument("--effort-weight", type=float, default=0.20)
    ap.add_argument("--effort-budget", type=float, default=0.65)
    ap.add_argument("--effort-peak-weight", type=float, default=3.0)
    ap.add_argument("--effort-peak-budget", type=float, default=0.68)
    ap.add_argument("--joint-margin-deg", type=float, default=2.2)
    ap.add_argument("--joint-margin-weight", type=float, default=0.06)
    ap.add_argument("--thumb-clearance-weight", type=float, default=0.15)
    ap.add_argument("--thumb-clearance-mm", type=float, default=1.5)
    ap.add_argument("--self-contact-weight", type=float, default=2.5)

    add_pure_yaw_dr_args(ap)
    return ap


def run_ppo_training(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import warp as wp

    from dexterity.numerics import require_finite_model_state
    from finetune_safety import ThumbPalmClearance, clearance_cost, effort_cost, effort_peak_cost
    from in_hand_rotation_mjlab.world_model import record as R
    from in_hand_rotation_mjlab.world_model.model import CommandMap, quat_log
    from in_hand_rotation_mjlab.world_model.policy import Critic

    if args.self_contact_weight > 0:
        sys.path.insert(0, str(YAW_V10))
        try:
            from operating_safety_monitor import OperatingSafetyMonitor
        finally:
            sys.path.pop(0)
    else:
        OperatingSafetyMonitor = None

    import so3_task
    from upstream_env import JOINTS, context_full, read_plant
    from so3_rgb_task import (
        REW_NAMES,
        SO3RGBTask,
        quat_to_matrix,
        state_quat_to_rot6d,
        state_slices_rot6d,
    )
    from multiobj.multiobj_env import (
        DELTA_D_SCALE_M,
        NOMINAL_D_PALM_M,
        build_multiobj_rgb_env,
    )
    from multiobj.multiobj_networks import (
        ImageGoalMultiObjActor,
        ImaginedVisualReadout,
        VisualEncoder4Ch,
    )
    from multiobj.object_pool import OBJ_XI_DIM

    if args.smoke:
        args.envs = min(args.envs, 32)
        args.rollout_steps = min(args.rollout_steps, 8)
        args.iters = min(args.iters, 5)
        args.warmup_steps = min(args.warmup_steps, 4)
        args.log_every = 1
        args.ckpt_every = 5

    out = Path(args.out or (PARENT / "runs" / time.strftime("so3_multiobj_ppo_%Y%m%d_%H%M%S"))).resolve()
    ckpt_dir = out / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    dev = args.device
    wp.config.kernel_cache_dir = os.environ.get("WARP_CACHE_PATH", "/tmp/warp_cache")
    wp.set_device(dev)

    curr_levels = [float(v) for v in args.goal_curr_levels.split(",") if v.strip()]
    curr_level = 0
    level_start_iter = 0
    vis_ramp_start_iter: int | None = None
    min_goal_rad_cfg = math.radians(args.goal_min_angle_deg)

    def curr_max_angle_rad() -> float:
        return math.radians(curr_levels[curr_level])

    def curr_min_angle_rad() -> float:
        return math.radians(25.0) if curr_levels[curr_level] <= 60.0 else min_goal_rad_cfg

    def curr_full_so3_prob() -> float:
        return 0.0 if curr_level == 0 else float(args.full_so3_prob)

    with ExitStack() as stack:
        if args.device.startswith("cuda") and not args.skip_admit_wait:
            from monitoring.evaluate_yaw_checkpoint import admit
            from portable import select_gpu

            gpu_idx = int(os.environ.get("YAW_GPU", pick_idle_gpu(args.gpu)))
            uuid = os.environ.get("YAW_GPU_UUID") or select_gpu(gpu_idx)
            stack.enter_context(admit(gpu_idx, uuid, out, ROOT))

        if args.self_contact_weight > 0 and dev.startswith("cuda"):
            stack.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream(dev))))

        if torch.cuda.is_available() and dev.startswith("cuda"):
            torch.cuda.init()
            torch.cuda.set_device(dev)
            torch.cuda.reset_peak_memory_stats(dev)

        env, wenv, L, rec, hw_cal, _dig, _ext, mobj_rand, _cam_id = build_multiobj_rgb_env(
            args,
            out,
            stack,
            device=dev,
            split="train",
            enable_self_contact=(args.self_contact_weight > 0),
            untextured_prob=float(args.untextured_prob),
            enable_camera=False,
        )

        nj, N, dt = L.nj, int(args.envs), env.step_dt
        sl = state_slices_rot6d(nj)
        robot = env.scene["robot"]
        q_default = robot.data.default_joint_pos[0, L.term.target_ids].clone().to(dev)

        base_task = so3_task.SO3Task(
            nj,
            q_default,
            L.base_p[0].clone(),
            L.base_q[0].clone(),
            dt,
            goal_tol_rad=args.goal_tol_rad,
            hold_steps=args.hold_steps,
            w_prog=args.w_prog,
            omega_clip=args.omega_clip,
            w_alive=args.w_alive,
            w_align=args.w_align,
            w_prec=args.w_prec,
            prec_scale=args.prec_scale,
            w_reach=args.w_reach,
            w_complete=args.w_complete,
            w_ortho=args.w_ortho,
            w_pos_drift=args.w_pos_drift,
            pos_free_m=args.pos_free_m,
            w_linvel=args.w_linvel,
            w_pose=args.w_pose,
            pose_tol=args.pose_tol,
            w_fall=args.w_fall,
            w_act_rate=args.w_act_rate,
        )
        task = SO3RGBTask(base_task)

        full_ctx, cnames_all = context_full(env)
        cidx, cnames = R.varying_columns(full_ctx, cnames_all)
        bias_name_to_joint = {
            f"encoder_bias[{int(jid)}]": jn for jid, jn in zip(L.term.target_ids.tolist(), JOINTS, strict=True)
        }
        extra_bias = [n for n in bias_name_to_joint if n not in cnames]
        if extra_bias:
            cnames.extend(extra_bias)
            cidx = torch.tensor([cnames_all.index(n) for n in cnames], dtype=torch.long, device=dev)
        if len(cidx) == 0:
            cidx = torch.tensor([0], dtype=torch.long, device=dev)
            cnames = [cnames_all[0]]
        dc_env = len(cidx)
        dc = dc_env + OBJ_XI_DIM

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

        img_hw = (int(args.img_height), int(args.img_width))
        vis_encoder = VisualEncoder4Ch(d_z=args.d_z, img_hw=img_hw).to(dev)
        pre_rel_sd = pre_shape_sd = None
        pre_rel_hidden = 384
        pre_alpha = 1.0
        if args.vis_encoder_ckpt is not None:
            payload = vis_encoder.load_full_encoder(args.vis_encoder_ckpt)
            pre_rel_sd = payload.get("rel_rot_probe")
            pre_shape_sd = payload.get("shape_probe")
            pre_rel_hidden = int(payload.get("rel_hidden", 384))
            pre_alpha = float(payload.get("alpha", 1.0))
            print(
                f"[multiobj-ppo] loaded frozen 4ch E_vis from {args.vis_encoder_ckpt} "
                f"(ood_near_rot={payload.get('ood_rel_rot_near_deg', payload.get('ood_rel_rot_deg', 'n/a'))}, "
                f"dot_corr={payload.get('ood_dot_corr', 'n/a')}, rel_hidden={pre_rel_hidden}, alpha={pre_alpha})",
                flush=True,
            )
        vis_encoder.set_freeze_mode(freeze_backbone=True, freeze_proj_head=True)

        use_readout = pre_rel_sd is not None and pre_shape_sd is not None
        if not use_readout:
            raise ValueError("--vis-encoder-ckpt must contain pretrained rel_rot_probe and shape_probe weights")

        d_prop = 3 * nj
        actor_obs_dim = args.obs_window * (d_prop + args.d_z) + args.d_z
        actor = ImageGoalMultiObjActor(
            actor_obs_dim,
            nj,
            obs_window=args.obs_window,
            d_z=args.d_z,
            use_vis_readout=True,
            rel_hidden=pre_rel_hidden,
        ).to(dev)
        actor.load_vis_readouts(
            {k: v.to(dev) for k, v in pre_rel_sd.items()},
            {k: v.to(dev) for k, v in pre_shape_sd.items()},
        )
        log_std = nn.Parameter(torch.full((nj,), math.log(float(args.init_std)), device=dev))
        critic = Critic(task.critic_dim(dc), hidden=(512, 512, 256)).to(dev)

        pi_params = actor.trainable_parameters() + [log_std]
        cur_pi_lr = float(args.lr)
        opt_pi = torch.optim.Adam(pi_params, lr=cur_pi_lr, eps=1e-5)
        opt_v = torch.optim.Adam(critic.parameters(), lr=float(args.critic_lr), eps=1e-5)

        clearance = ThumbPalmClearance(env.sim.mj_model, JOINTS, dev) if args.thumb_clearance_weight > 0 else None
        contact_samples = None
        if args.self_contact_weight > 0:
            monitor = OperatingSafetyMonitor(env)
            flags = wp.to_torch(monitor.step_flags)
            contact_samples = torch.zeros(N, device=dev)
            upstream_substep = env.metrics_manager.compute_substep

            def capture_self_contact():
                upstream_substep()
                flags.zero_()
                monitor.launch()
                contact_samples.add_((flags & 1) != 0)

            env.metrics_manager.compute_substep = capture_self_contact

        c_mu = torch.zeros(dc, device=dev)
        c_sd = torch.ones(dc, device=dev)
        norm_c = lambda c: (c - c_mu) / c_sd  # noqa: E731
        bias_cols = [(cnames.index(name), j) for j, name in enumerate(bias_name_to_joint) if name in cnames]
        bias_ctx_indices = [col for col, _ in bias_cols]
        bias_joint_indices = [j for _, j in bias_cols]

        def encoder_bias_from_norm_ctx(c_norm: torch.Tensor) -> torch.Tensor:
            if not bias_cols:
                return c_norm.new_zeros(c_norm.shape[0], nj)
            bias = c_norm.new_zeros(c_norm.shape[0], nj)
            bias[:, bias_joint_indices] = (
                c_norm[:, bias_ctx_indices] * c_sd[bias_ctx_indices] + c_mu[bias_ctx_indices]
            )
            return bias

        cur_s_raw = R.read_state(env, L)
        cur_s = state_quat_to_rot6d(cur_s_raw, nj=nj)
        cur_ctx = torch.cat((full_ctx[:, cidx], mobj_rand.obj_xi), dim=-1).clone()
        cur_plant = read_plant(env)
        cur_prev_a = torch.zeros(N, nj, device=dev)

        goal_rng = torch.Generator(device=dev).manual_seed(args.seed + 4242)
        goal_timeout_steps = max(1, round(args.goal_timeout_s / dt))
        cur_goal_q = so3_task.sample_so3_goals(
            cur_s_raw[:, base_task.S["quat"]],
            curr_max_angle_rad(),
            curr_min_angle_rad(),
            device=dev,
            full_so3_prob=curr_full_so3_prob(),
            generator=goal_rng,
        )
        cur_g_r6 = task.goal_rot6d(cur_goal_q)
        cur_hold = torch.zeros(N, device=dev)
        cur_goal_age = torch.zeros(N, dtype=torch.long, device=dev)
        cur_info = task.anchor(cur_s, cur_goal_q, cur_hold)

        wbias0 = (
            robot.data.encoder_bias[:, L.term.target_ids]
            if hasattr(robot.data, "encoder_bias")
            else torch.zeros(N, nj, device=dev)
        )
        cur_o_prop = proprio_3x(cur_s[:, sl.jq] + wbias0, cur_s[:, sl.cmd], cur_prev_a, q_default, noise_std=args.obs_noise)
        collect_prop_hist = cur_o_prop.unsqueeze(1).repeat(1, args.obs_window, 1)
        collect_vis = ImaginedVisualReadout(
            cur_s,
            cur_goal_q,
            mobj_rand.obj_xi[:, :3],
            nj=nj,
            alpha=pre_alpha,
            near_bias_deg=5.0,
            step_noise_deg=2.0,
            temp_noise_deg=1.5,
            dot_offset=-0.05,
            dot_bias_std=0.06,
            dot_step_noise=0.015,
            pos_bias_m=0.0025,
            bbox_bias_m=0.004,
            pos_step_noise_m=0.001,
        )

        # Short warmup to initialize ctx stats (c_mu, c_sd) + RunningNorms
        warm_ctx_list: list[torch.Tensor] = []
        with torch.no_grad():
            for _ in range(args.warmup_steps):
                warm_ctx_list.append(cur_ctx.clone())
                prop_flat = collect_prop_hist.reshape(N, -1)
                actor.prop_norm.update(prop_flat)
                _ = collect_vis.step(cur_s, quat_to_matrix(cur_goal_q), closed_loop=False)
                a_w = (torch.rand((N, nj), device=dev) * 2.0 - 1.0) * float(args.warmup_noise)
                rec.clear()
                if contact_samples is not None:
                    contact_samples.zero_()
                _o2, _rw, dones, _ex = wenv.step(a_w)
                d = dones.bool()
                s_post_raw = R.read_state(env, L)
                s_post = state_quat_to_rot6d(s_post_raw, nj=nj)
                if d.any():
                    ids_d = d.nonzero(as_tuple=False).squeeze(-1)
                    f2, _ = context_full(env)
                    cur_ctx[ids_d] = torch.cat((f2[ids_d][:, cidx], mobj_rand.obj_xi[ids_d]), dim=-1)
                    cur_plant = read_plant(env)
                    new_q = so3_task.sample_so3_goals(
                        s_post_raw[ids_d, base_task.S["quat"]],
                        curr_max_angle_rad(),
                        curr_min_angle_rad(),
                        device=dev,
                        full_so3_prob=curr_full_so3_prob(),
                        generator=goal_rng,
                    )
                    cur_goal_q[ids_d] = new_q
                    cur_g_r6[ids_d] = task.goal_rot6d(new_q)
                    cur_hold[ids_d] = 0.0
                    cur_goal_age[ids_d] = 0
                    cur_info[ids_d] = task.anchor(s_post[ids_d], cur_goal_q[ids_d], cur_hold[ids_d])
                cur_info[:, nj + 3 : nj + 7] = cur_goal_q
                cur_info[:, nj + 7] = cur_hold
                cur_prev_a = torch.where(d[:, None], 0.0, a_w)
                wb_p = (
                    robot.data.encoder_bias[:, L.term.target_ids]
                    if hasattr(robot.data, "encoder_bias")
                    else torch.zeros(N, nj, device=dev)
                )
                o_prop_next = proprio_3x(
                    s_post[:, sl.jq] + wb_p, s_post[:, sl.cmd], cur_prev_a, q_default, noise_std=args.obs_noise
                )
                collect_prop_hist = torch.cat((collect_prop_hist[:, 1:], o_prop_next.unsqueeze(1)), dim=1)
                if d.any():
                    ids_d = d.nonzero(as_tuple=False).squeeze(-1)
                    collect_prop_hist[ids_d] = o_prop_next[ids_d].unsqueeze(1).repeat(1, args.obs_window, 1)
                    collect_vis.reset_envs(d, s_post, quat_to_matrix(cur_goal_q), mobj_rand.obj_xi[:, :3])
                cur_s = s_post
                cur_s_raw = s_post_raw

            ctx_cat = torch.cat(warm_ctx_list, dim=0)
            c_mu.copy_(ctx_cat.mean(dim=0))
            c_sd.copy_(ctx_cat.std(dim=0).clamp_min(1e-6))
            if hw_cal is not None and isinstance(hw_cal, dict) and "joints" in hw_cal:
                for i, name in enumerate(cnames):
                    if name in bias_name_to_joint:
                        jcfg = hw_cal["joints"][bias_name_to_joint[name]]
                        c_sd[i] = max(float(c_sd[i]), math.radians(jcfg["jitter_deg"]) / math.sqrt(3.0), 1e-6)
            critic.norm.update(task.critic_features(cur_s, cur_info, cur_g_r6, cur_hold, norm_c(cur_ctx)))

        T = int(args.rollout_steps)
        prop_dim = args.obs_window * d_prop
        cdim = task.critic_dim(dc)
        buf_prop = torch.zeros((T, N, prop_dim), device=dev)
        buf_geo = torch.zeros((T, N, 24), device=dev)
        buf_cfeat = torch.zeros((T, N, cdim), device=dev)
        buf_act = torch.zeros((T, N, nj), device=dev)
        buf_logp = torch.zeros((T, N), device=dev)
        buf_mu = torch.zeros((T, N, nj), device=dev)
        buf_std = torch.zeros((T, N, nj), device=dev)
        buf_val = torch.zeros((T, N), device=dev)
        buf_rew = torch.zeros((T, N), device=dev)
        buf_done = torch.zeros((T, N), device=dev)

        log_f = stack.enter_context((out / "log.jsonl").open("w"))
        tb_writer = None
        if bool(args.tb):
            from torch.utils.tensorboard import SummaryWriter

            tb_writer = SummaryWriter(log_dir=str(out / "tb"))
            stack.callback(tb_writer.close)

        t0 = time.time()
        total_env_steps = 0
        collect_time_s = 0.0
        ema_w3d = 0.0
        ema_dir = 0.0
        ema_gpm = 0.0
        ema_drops = 0.0
        best_score = (-1, -1e9)
        last_log: dict[str, Any] = {}
        it_done = 0

        print(
            f"[multiobj-ppo] start N={N} T={T} iters={args.iters} dc={dc} cdim={cdim} on {dev}",
            flush=True,
        )

        for it in range(1, int(args.iters) + 1):
            if time.time() - t0 >= float(args.hours) * 3600.0:
                break
            it_start = time.perf_counter()

            zb_frac = min(1.0, max(0.0, it / max(1, int(args.zero_bias_ramp_iters))))
            zb_scale = float(args.zero_bias_start_scale) + (1.0 - float(args.zero_bias_start_scale)) * zb_frac
            env._joint_zero_bias_scale = zb_scale
            env._thumb_zero_bias_scale = zb_scale

            saf_frac = min(1.0, max(0.0, it / max(1, int(args.safety_ramp_iters))))
            safety_scale = float(args.safety_start_scale) + (1.0 - float(args.safety_start_scale)) * saf_frac

            if curr_level >= 2 and vis_ramp_start_iter is None:
                vis_ramp_start_iter = it
            if vis_ramp_start_iter is not None:
                vis_frac = min(1.0, max(0.0, (it - vis_ramp_start_iter) / max(1, int(args.vis_noise_ramp_iters))))
                vis_noise_scale = 1.0 + 1.0 * vis_frac
            else:
                vis_noise_scale = 1.0

            collect_vis.near_bias_deg = 5.0 * vis_noise_scale
            collect_vis.step_noise_deg = 2.0 * vis_noise_scale
            collect_vis.temp_noise_deg = 1.5 * vis_noise_scale
            collect_vis.dot_bias_std = 0.06 * vis_noise_scale
            collect_vis.dot_step_noise = 0.015 * vis_noise_scale
            collect_vis.pos_bias_m = 0.0025 * (0.6 + 0.4 * vis_noise_scale)
            collect_vis.bbox_bias_m = 0.004 * (0.5 + 0.5 * vis_noise_scale)

            # 1) Collect T-step GPU rollout under torch.no_grad()
            actor.eval()
            critic.eval()
            roll_t0 = time.perf_counter()
            it_alive_steps = 0
            it_w3d_sum = 0.0
            it_dir_sum = 0.0
            it_hits = 0
            it_drops = 0
            it_rew_sum = 0.0
            it_r_prog_sum = 0.0
            it_r_reach_sum = 0.0
            it_mu_abs_sum = 0.0

            with torch.no_grad():
                std_cur = log_std.exp().clamp(float(args.min_std), float(args.max_std))
                for t in range(T):
                    prop_flat = collect_prop_hist.reshape(N, prop_dim)
                    actor.prop_norm.update(prop_flat)
                    geo_t = collect_vis.step(cur_s, quat_to_matrix(cur_goal_q), closed_loop=False)
                    c_norm = norm_c(cur_ctx)
                    cfeat_t = task.critic_features(cur_s, cur_info, cur_g_r6, cur_hold, c_norm)
                    critic.norm.update(cfeat_t)

                    mu_t = actor.forward_from_geo(prop_flat, geo_t, noise=0.0)
                    it_mu_abs_sum += float(mu_t.abs().mean().item())
                    std_b = std_cur.unsqueeze(0).expand_as(mu_t)
                    dist_t = torch.distributions.Normal(mu_t, std_b)
                    a_raw = dist_t.sample()
                    logp_t = dist_t.log_prob(a_raw).sum(dim=-1)
                    val_t = critic(cfeat_t)
                    a_exec = a_raw.clamp(-1.0, 1.0)

                    rec.clear()
                    if contact_samples is not None:
                        contact_samples.zero_()
                    _o2, _rw, dones, _ex = wenv.step(a_exec)
                    d = dones.bool()
                    s_post_raw = R.read_state(env, L)
                    s_true_raw = s_post_raw.clone()
                    if d.any() and rec.ids is not None and len(rec.ids):
                        s_true_raw[rec.ids] = rec.rows

                    s_true = state_quat_to_rot6d(s_true_raw, nj=nj)
                    s_post = state_quat_to_rot6d(s_post_raw, nj=nj)
                    wbias = encoder_bias_from_norm_ctx(c_norm)
                    r_vec, next_hold, completed_hard, err_next = task.step_reward_terms(
                        cur_s,
                        s_true,
                        cur_info,
                        cur_g_r6,
                        cur_hold,
                        cur_plant,
                        act_cur=a_exec,
                        act_prev=cur_prev_a,
                        encoder_bias=wbias,
                    )

                    q_cur, next_q = cur_s[:, sl.jq], s_true[:, sl.jq]
                    qd_cur, next_qd = cur_s[:, sl.jv], s_true[:, sl.jv]
                    cmd_phys = s_true[:, sl.cmd] - wbias
                    extra_pen = torch.zeros(N, device=dev)
                    if args.effort_weight > 0:
                        extra_pen = extra_pen - float(args.effort_weight) * safety_scale * torch.maximum(
                            effort_cost(q_cur, qd_cur, cmd_phys, cur_plant, float(args.effort_budget)),
                            effort_cost(next_q, next_qd, cmd_phys, cur_plant, float(args.effort_budget)),
                        )
                    if args.effort_peak_weight > 0:
                        extra_pen = extra_pen - float(args.effort_peak_weight) * safety_scale * torch.maximum(
                            effort_peak_cost(q_cur, qd_cur, cmd_phys, cur_plant, float(args.effort_peak_budget)),
                            effort_peak_cost(next_q, next_qd, cmd_phys, cur_plant, float(args.effort_peak_budget)),
                        )
                    if clearance is not None:
                        extra_pen = extra_pen - float(args.thumb_clearance_weight) * safety_scale * clearance_cost(
                            clearance, q_cur, next_q, float(args.thumb_clearance_mm) * 1e-3
                        )
                    if args.joint_margin_weight > 0:
                        margin = math.radians(float(args.joint_margin_deg))
                        q_lim = next_q + wbias
                        dist_lim = torch.minimum(q_lim - cmap.lo, cmap.hi - q_lim)
                        extra_pen = (
                            extra_pen
                            - float(args.joint_margin_weight)
                            * safety_scale
                            * ((margin - dist_lim) / margin).clamp_min(0.0).square().sum(-1)
                        )
                    if contact_samples is not None:
                        sc_frac = contact_samples / env.cfg.decimation
                        extra_pen = extra_pen - float(args.self_contact_weight) * safety_scale * sc_frac
                    if args.w_rot_dist != 0.0:
                        extra_pen = extra_pen + float(args.w_rot_dist) * err_next

                    timeout = d & env.reset_time_outs.bool()
                    is_drop = d & ~timeout
                    r_step = (r_vec.sum(dim=-1) + extra_pen) * dt - torch.where(
                        is_drop, float(args.drop_penalty), 0.0
                    )
                    if timeout.any():
                        cfeat_to = task.critic_features(
                            s_true[timeout],
                            cur_info[timeout],
                            cur_g_r6[timeout],
                            next_hold[timeout],
                            norm_c(cur_ctx[timeout]),
                        )
                        r_step[timeout] = r_step[timeout] + float(args.gamma) * critic(cfeat_to)

                    buf_prop[t] = prop_flat
                    buf_geo[t] = geo_t
                    buf_cfeat[t] = cfeat_t
                    buf_act[t] = a_raw
                    buf_logp[t] = logp_t
                    buf_mu[t] = mu_t
                    buf_std[t] = std_b
                    buf_val[t] = val_t
                    buf_rew[t] = r_step
                    buf_done[t] = d.float()

                    dq_cube = so3_task.relative_quat(cur_s_raw[:, base_task.S["quat"]], s_true_raw[:, base_task.S["quat"]])
                    w3d_t = quat_log(dq_cube).norm(dim=-1) / dt
                    eb_t = so3_task.geodesic_error(cur_s_raw[:, base_task.S["quat"]], cur_goal_q)
                    ea_t = so3_task.geodesic_error(s_true_raw[:, base_task.S["quat"]], cur_goal_q)
                    dir_t = (eb_t - ea_t) / dt

                    al = ~d
                    if al.any():
                        it_alive_steps += int(al.sum().item())
                        it_w3d_sum += float(w3d_t[al].sum().item())
                        it_dir_sum += float(dir_t[al].sum().item())

                    reached = completed_hard & ~d
                    timed_out = (cur_goal_age >= goal_timeout_steps) & ~d & ~reached
                    it_hits += int(reached.sum().item())
                    it_drops += int(is_drop.sum().item())
                    it_rew_sum += float(r_step.mean().item())
                    it_r_prog_sum += float((r_vec[:, 0] * dt).mean().item())
                    it_r_reach_sum += float((r_vec[:, 3] * dt).mean().item())

                    cur_hold = torch.where(d, 0.0, next_hold)
                    cur_goal_age = torch.where(d, 0, cur_goal_age + 1)

                    if d.any():
                        ids_d = d.nonzero(as_tuple=False).squeeze(-1)
                        f2, _ = context_full(env)
                        cur_ctx[ids_d] = torch.cat((f2[ids_d][:, cidx], mobj_rand.obj_xi[ids_d]), dim=-1)
                        cur_plant = read_plant(env)

                    resample = d | reached | timed_out
                    if resample.any():
                        ids_r = resample.nonzero(as_tuple=False).squeeze(-1)
                        new_q = so3_task.sample_so3_goals(
                            s_post_raw[ids_r, base_task.S["quat"]],
                            curr_max_angle_rad(),
                            curr_min_angle_rad(),
                            device=dev,
                            full_so3_prob=curr_full_so3_prob(),
                            generator=goal_rng,
                        )
                        cur_goal_q[ids_r] = new_q
                        cur_g_r6[ids_r] = task.goal_rot6d(new_q)
                        cur_hold[ids_r] = 0.0
                        cur_goal_age[ids_r] = 0
                        if d.any():
                            ids_d = d.nonzero(as_tuple=False).squeeze(-1)
                            cur_info[ids_d] = task.anchor(s_post[ids_d], cur_goal_q[ids_d], cur_hold[ids_d])
                        sw_only = (reached | timed_out) & ~d
                        if sw_only.any():
                            collect_vis.on_goal_switch(sw_only, s_post, quat_to_matrix(cur_goal_q))
                    cur_info[:, nj + 3 : nj + 7] = cur_goal_q
                    cur_info[:, nj + 7] = cur_hold

                    cur_prev_a = torch.where(d[:, None], 0.0, a_exec)
                    wb_p = (
                        robot.data.encoder_bias[:, L.term.target_ids]
                        if hasattr(robot.data, "encoder_bias")
                        else torch.zeros(N, nj, device=dev)
                    )
                    o_prop_next = proprio_3x(
                        s_post[:, sl.jq] + wb_p, s_post[:, sl.cmd], cur_prev_a, q_default, noise_std=args.obs_noise
                    )
                    collect_prop_hist = torch.cat((collect_prop_hist[:, 1:], o_prop_next.unsqueeze(1)), dim=1)
                    if d.any():
                        ids_d = d.nonzero(as_tuple=False).squeeze(-1)
                        collect_prop_hist[ids_d] = o_prop_next[ids_d].unsqueeze(1).repeat(1, args.obs_window, 1)
                        collect_vis.reset_envs(d, s_post, quat_to_matrix(cur_goal_q), mobj_rand.obj_xi[:, :3])

                    cur_s = s_post
                    cur_s_raw = s_post_raw

                total_env_steps += T * N
                collect_time_s += max(time.perf_counter() - roll_t0, 1e-9)

                # 2) GAE computation
                cfeat_last = task.critic_features(cur_s, cur_info, cur_g_r6, cur_hold, norm_c(cur_ctx))
                last_val = critic(cfeat_last)
                buf_adv = torch.zeros_like(buf_rew)
                gae = torch.zeros(N, device=dev)
                for t in reversed(range(T)):
                    next_v = last_val if t == T - 1 else buf_val[t + 1]
                    not_done = 1.0 - buf_done[t]
                    delta = buf_rew[t] + float(args.gamma) * not_done * next_v - buf_val[t]
                    gae = delta + float(args.gamma) * float(args.lam) * not_done * gae
                    buf_adv[t] = gae
                buf_ret = buf_adv + buf_val
                buf_adv_norm = (buf_adv - buf_adv.mean()) / buf_adv.std().clamp_min(1e-8)

            # 3) PPO minibatch epochs (norms frozen!)
            actor.train()
            critic.train()
            B_tot = T * N
            flat_prop = buf_prop.reshape(B_tot, prop_dim)
            flat_geo = buf_geo.reshape(B_tot, 24)
            flat_cfeat = buf_cfeat.reshape(B_tot, cdim)
            flat_act = buf_act.reshape(B_tot, nj)
            flat_logp = buf_logp.reshape(B_tot)
            flat_mu = buf_mu.reshape(B_tot, nj)
            flat_std = buf_std.reshape(B_tot, nj)
            flat_val = buf_val.reshape(B_tot)
            flat_ret = buf_ret.reshape(B_tot)
            flat_adv = buf_adv_norm.reshape(B_tot)

            pi_loss_sum = v_loss_sum = kl_sum = ent_sum = 0.0
            n_mb = 0
            for _ep in range(int(args.ppo_epochs)):
                perm = torch.randperm(B_tot, device=dev)
                ep_kl_sum = 0.0
                ep_mb = 0
                for mb in perm.chunk(int(args.num_minibatches)):
                    mu_new = actor.forward_from_geo(flat_prop[mb], flat_geo[mb], noise=0.0)
                    std_new = log_std.exp().clamp(float(args.min_std), float(args.max_std)).unsqueeze(0).expand_as(mu_new)
                    dist_new = torch.distributions.Normal(mu_new, std_new)
                    logp_new = dist_new.log_prob(flat_act[mb]).sum(dim=-1)
                    ent_b = dist_new.entropy().sum(dim=-1)

                    mu_old = flat_mu[mb]
                    std_old = flat_std[mb]
                    with torch.no_grad():
                        kl_b = torch.sum(
                            torch.log(std_new / std_old + 1e-8)
                            + (std_old.square() + (mu_old - mu_new).square()) / (2.0 * std_new.square())
                            - 0.5,
                            dim=-1,
                        ).mean()
                        kl_val = float(kl_b.item())

                    ratio = torch.exp((logp_new - flat_logp[mb]).clamp(-20.0, 20.0))
                    adv_b = flat_adv[mb]
                    surr1 = ratio * adv_b
                    surr2 = ratio.clamp(1.0 - float(args.clip_param), 1.0 + float(args.clip_param)) * adv_b
                    pi_loss = -torch.minimum(surr1, surr2).mean() - float(args.entropy_coef) * ent_b.mean()

                    opt_pi.zero_grad(set_to_none=True)
                    pi_loss.backward()
                    torch.nn.utils.clip_grad_norm_(pi_params, float(args.max_grad_norm))
                    opt_pi.step()
                    with torch.no_grad():
                        log_std.data.clamp_(math.log(float(args.min_std)), math.log(float(args.max_std)))

                    v_pred = critic(flat_cfeat[mb])
                    v_old = flat_val[mb]
                    v_clip = v_old + (v_pred - v_old).clamp(-float(args.clip_param), float(args.clip_param))
                    v_loss = 0.5 * float(args.value_loss_coef) * torch.maximum(
                        (v_pred - flat_ret[mb]).square(),
                        (v_clip - flat_ret[mb]).square(),
                    ).mean()
                    opt_v.zero_grad(set_to_none=True)
                    v_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), float(args.max_grad_norm))
                    opt_v.step()

                    pi_loss_sum += float(pi_loss.item())
                    v_loss_sum += float(v_loss.item())
                    kl_sum += kl_val
                    ep_kl_sum += kl_val
                    ent_sum += float(ent_b.mean().item())
                    n_mb += 1
                    ep_mb += 1

                ep_kl = ep_kl_sum / max(1, ep_mb)
                if ep_kl > 2.0 * float(args.desired_kl):
                    cur_pi_lr = max(5e-5, cur_pi_lr / 1.25)
                    for pg in opt_pi.param_groups:
                        pg["lr"] = cur_pi_lr
                elif 0.0 < ep_kl < 0.5 * float(args.desired_kl) and _ep >= 1:
                    cur_pi_lr = min(1e-3, cur_pi_lr * 1.25)
                    for pg in opt_pi.param_groups:
                        pg["lr"] = cur_pi_lr

            require_finite_model_state({"actor": actor, "critic": critic, "vis_encoder": vis_encoder})

            env_min_span = max(1e-9, N * T * dt / 60.0)
            w3d_now = it_w3d_sum / max(1, it_alive_steps)
            dir_now = it_dir_sum / max(1, it_alive_steps)
            gpm_now = it_hits / env_min_span
            drops_now = it_drops / env_min_span

            if it == 1:
                ema_w3d, ema_dir, ema_gpm, ema_drops = w3d_now, dir_now, gpm_now, drops_now
            else:
                ema_w3d = 0.85 * ema_w3d + 0.15 * w3d_now
                ema_dir = 0.85 * ema_dir + 0.15 * dir_now
                ema_gpm = 0.85 * ema_gpm + 0.15 * gpm_now
                ema_drops = 0.85 * ema_drops + 0.15 * drops_now

            if (
                curr_level + 1 < len(curr_levels)
                and it - level_start_iter >= int(args.goal_curr_min_iters)
                and ema_drops <= float(args.goal_curr_max_drops)
                and (ema_dir >= float(args.goal_curr_dir_thresh) or ema_gpm >= float(args.goal_curr_gpm_thresh))
            ):
                curr_level += 1
                level_start_iter = it
                print(
                    f"[multiobj-ppo] curriculum -> {curr_levels[curr_level]:.0f} deg at iter {it} "
                    f"(ema_dir={ema_dir:.3f}, ema_gpm={ema_gpm:.2f}, ema_drops={ema_drops:.2f}/m)",
                    flush=True,
                )

            s_per_iter = time.perf_counter() - it_start
            fps = total_env_steps / max(collect_time_s, 1e-6)
            vram_gb = (torch.cuda.max_memory_allocated(dev) / (1024 ** 3)) if dev.startswith("cuda") else 0.0
            std_mean = float(log_std.exp().clamp(float(args.min_std), float(args.max_std)).mean().item())
            it_done = it

            st = dict(
                iter=it,
                env_steps=total_env_steps,
                fps=fps,
                s_per_iter=s_per_iter,
                curr_max_angle_deg=float(curr_levels[curr_level]),
                w3d=w3d_now,
                ema_w3d=ema_w3d,
                dir_now=dir_now,
                ema_dir=ema_dir,
                gpm_now=gpm_now,
                ema_gpm=ema_gpm,
                drops_now=drops_now,
                ema_drops=ema_drops,
                mean_rew=it_rew_sum / max(1, T),
                r_prog=it_r_prog_sum / max(1, T),
                r_reach=it_r_reach_sum / max(1, T),
                mu_abs=it_mu_abs_sum / max(1, T),
                v_loss=v_loss_sum / max(1, n_mb),
                pi_loss=pi_loss_sum / max(1, n_mb),
                kl=kl_sum / max(1, n_mb),
                entropy=ent_sum / max(1, n_mb),
                std_mean=std_mean,
                lr=cur_pi_lr,
                zb_scale=zb_scale,
                safety_scale=safety_scale,
                vis_noise_scale=vis_noise_scale,
                vram_peak_gb=vram_gb,
            )
            log_f.write(json.dumps(st) + "\n")
            log_f.flush()
            last_log = st

            if tb_writer is not None:
                for k_tb in (
                    "curr_max_angle_deg", "w3d", "ema_w3d", "dir_now", "ema_dir",
                    "gpm_now", "ema_gpm", "drops_now", "ema_drops", "mean_rew",
                    "r_prog", "r_reach", "mu_abs",
                    "v_loss", "pi_loss", "kl", "std_mean", "lr", "fps",
                ):
                    tb_writer.add_scalar(f"multiobj_ppo/{k_tb}", float(st[k_tb]), it)
                if it % int(args.log_every) == 0 or it == int(args.iters):
                    tb_writer.flush()

            if it % int(args.log_every) == 0 or it == int(args.iters):
                print(
                    f"[multiobj-ppo] it {it:4d} ({curr_levels[curr_level]:.0f}deg) steps {total_env_steps / 1e6:5.2f}M "
                    f"fps {fps:7.0f} {s_per_iter:.2f}s/it vram {vram_gb:.2f}GB | "
                    f"w3d {ema_w3d:.2f} dir {ema_dir:+.3f} (now {dir_now:+.3f}) gpm {ema_gpm:.2f} drops/m {ema_drops:.2f} | "
                    f"rew {st['mean_rew']:+.3f} rp {st['r_prog']:+.4f} mu {st['mu_abs']:.3f} "
                    f"vl {st['v_loss']:.3f} kl {st['kl']:.4f} std {std_mean:.3f} lr {cur_pi_lr:.1e} "
                    f"zb {zb_scale:.2f} saf {safety_scale:.2f} vn {vis_noise_scale:.2f}",
                    flush=True,
                )

            if it >= 15 and ema_drops <= 1.5:
                cand_score = (curr_level, float(ema_dir))
                if cand_score > best_score:
                    best_score = cand_score
                    _save_multiobj_deploy_ckpt(
                        ckpt_dir / "actor_multiobj_best.pt",
                        actor, vis_encoder, q_default, args, img_hw, it, meta, NOMINAL_D_PALM_M, DELTA_D_SCALE_M,
                    )

            if it % int(args.ckpt_every) == 0:
                _save_multiobj_deploy_ckpt(
                    ckpt_dir / f"actor_multiobj_{it:06d}.pt",
                    actor, vis_encoder, q_default, args, img_hw, it, meta, NOMINAL_D_PALM_M, DELTA_D_SCALE_M,
                )
                torch.save(
                    dict(
                        iter=int(it),
                        actor=actor.state_dict(),
                        critic=critic.state_dict(),
                        log_std=log_std.detach().cpu(),
                        c_mu=c_mu.detach().cpu(),
                        c_sd=c_sd.detach().cpu(),
                        cnames=cnames,
                        meta=meta,
                    ),
                    out / "models_multiobj_latest.pt",
                )

        final_ckpt = ckpt_dir / "actor_multiobj_final.pt"
        _save_multiobj_deploy_ckpt(
            final_ckpt,
            actor, vis_encoder, q_default, args, img_hw, it_done, meta, NOMINAL_D_PALM_M, DELTA_D_SCALE_M,
        )
        torch.save(
            dict(
                iter=int(it_done),
                actor=actor.state_dict(),
                critic=critic.state_dict(),
                log_std=log_std.detach().cpu(),
                c_mu=c_mu.detach().cpu(),
                c_sd=c_sd.detach().cpu(),
                cnames=cnames,
                meta=meta,
            ),
            out / "models_multiobj_latest.pt",
        )
        return {"out": str(out), "actor_ckpt": str(final_ckpt), "iters": it_done, **last_log}


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.device.startswith("cuda"):
        from portable import select_gpu

        gpu_idx = pick_idle_gpu(args.gpu)
        select_gpu(gpu_idx)
        args.gpu = gpu_idx
    summary = run_ppo_training(args)
    print(f"[multiobj-ppo] completed iters={summary['iters']} -> {summary['actor_ckpt']}", flush=True)


if __name__ == "__main__":
    main()
