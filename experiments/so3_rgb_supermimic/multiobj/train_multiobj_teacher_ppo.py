"""Stage 1: Multi-Object Teacher Asymmetric PPO Polish.

Warm-starts from verified single-cube full-SO(3) teacher `so3_optb_fast_s1_v2` (with
`actor.norm` 100% frozen), warms up the privileged 12D `xi_obj` Critic for `--critic-warmup-iters`
steps, then polishes with gentle Asymmetric PPO across all 24 train objects at full 180 deg SO(3).
Produces `ckpt/teacher_multiobj_best.pt` & `ckpt/teacher_multiobj_final.pt` for Stage 2 DAgger.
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

DEFAULT_INIT_TEACHER_CKPT = (
    SO3_OPTB / "runs" / "so3_optb_fast_s1_v2_20261129" / "train_01" / "ckpt" / "actor_final.pt"
)


def build_arg_parser() -> argparse.ArgumentParser:
    from so3_rgb_task import (
        DEFAULT_CALIBRATION,
        DEFAULT_CALIBRATION_MULTIBOOT,
        DEFAULT_PLANT_ARCHIVE,
        DEFAULT_PLANT_PARAM_DIR,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--init-teacher-ckpt", type=Path, default=DEFAULT_INIT_TEACHER_CKPT)
    ap.add_argument("--gpu", default="auto")
    ap.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-admit-wait", action="store_true")

    ap.add_argument("--envs", type=int, default=2400)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--critic-warmup-iters", type=int, default=15)
    ap.add_argument("--hours", type=float, default=0.5)
    ap.add_argument("--episode-seconds", type=float, default=25.0)
    ap.add_argument("--warmup-ctx-steps", type=int, default=8)

    # PPO hyperparameters
    ap.add_argument("--init-std", type=float, default=0.12)
    ap.add_argument("--critic-warmup-std", type=float, default=0.08)
    ap.add_argument("--min-std", type=float, default=0.04)
    ap.add_argument("--max-std", type=float, default=0.22)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--num-minibatches", type=int, default=4)
    ap.add_argument("--clip-param", type=float, default=0.15)
    ap.add_argument("--desired-kl", type=float, default=0.008)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--critic-lr", type=float, default=1e-3)
    ap.add_argument("--entropy-coef", type=float, default=0.0)
    ap.add_argument("--value-loss-coef", type=float, default=1.0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--drop-penalty", type=float, default=8.0)

    # Ramps & logging
    ap.add_argument("--zero-bias-start-scale", type=float, default=1.0)
    ap.add_argument("--safety-start-scale", type=float, default=0.10)
    ap.add_argument("--safety-end-scale", type=float, default=0.50)
    ap.add_argument("--safety-ramp-iters", type=int, default=150)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--eval-seconds", type=float, default=20.0)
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
    ap.add_argument("--full-so3-prob", type=float, default=1.0)

    ap.add_argument("--w-prog", type=float, default=15.0)
    ap.add_argument("--omega-clip", type=float, default=2.5)
    ap.add_argument("--w-alive", type=float, default=0.35)
    ap.add_argument("--w-align", type=float, default=0.0)
    ap.add_argument("--w-prec", type=float, default=1.5)
    ap.add_argument("--prec-scale", type=float, default=0.35)
    ap.add_argument("--w-reach", type=float, default=2.0)
    ap.add_argument("--w-complete", type=float, default=5.0)
    ap.add_argument("--w-ortho", type=float, default=0.0)
    ap.add_argument("--w-rot-dist", type=float, default=-0.15)
    ap.add_argument("--w-pos-drift", type=float, default=100.0)
    ap.add_argument("--pos-free-m", type=float, default=0.015)
    ap.add_argument("--w-linvel", type=float, default=-0.25)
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
    ap.set_defaults(**PURE_YAW_DR_DEFAULTS)
    return ap


def _make_gentle_cam_cfg(base_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    from pose_observation import FEATURES

    cfg = dict(base_cfg or {})
    cfg.update(
        version=1,
        features=list(FEATURES),
        position_std_m=0.001,
        rotation_std_deg=1.0,
        position_bias_mm=1.5,
        rotation_bias_deg=1.5,
        loss_probability=0.02,
        recovery_probability=0.60,
        minimum_delay_steps=0,
        maximum_delay_steps=1,
        expiry_s=0.25,
    )
    return cfg


def _eval_per_object(
    actor: Any,
    env: Any,
    wenv: Any,
    L: Any,
    rec: Any,
    mobj_rand: Any,
    cam_cfg: dict[str, Any],
    cam_frames: int,
    *,
    seconds: float,
    goal_tol_rad: float,
    hold_steps: int,
    goal_timeout_s: float,
    min_goal_rad: float,
    seed: int,
    dev: str,
) -> dict[str, Any]:
    import torch
    from in_hand_rotation_mjlab.world_model import record as R
    from in_hand_rotation_mjlab.world_model.model import quat_log
    from pose_observation import CubePoseCamera, PoseHistory
    import so3_task

    actor.eval()
    actor.norm.eval()
    torch.manual_seed(seed)
    raw_obs = wenv.reset()
    rec.clear()
    obs_dict = raw_obs[0] if isinstance(raw_obs, tuple) else raw_obs

    robot = env.scene["robot"]
    camera = CubePoseCamera(env, L, cam_cfg, seed + 931, disabled=False)
    camera_history = PoseHistory(robot.data.joint_pos, cam_frames)
    camera_history.push(camera.observe())

    s = R.read_state(env, L)
    q_quat_slice = slice(3 * L.nj + 3, 3 * L.nj + 7)
    N = env.num_envs
    dt = env.step_dt
    steps = max(1, round(float(seconds) / dt))
    goal_rng = torch.Generator(device=dev).manual_seed(seed + 7777)
    cur_goal = so3_task.sample_so3_goals(
        s[:, q_quat_slice], math.pi, min_goal_rad, device=dev, full_so3_prob=1.0, generator=goal_rng
    )
    cur_hold = torch.zeros(N, device=dev)
    cur_goal_age = torch.zeros(N, dtype=torch.long, device=dev)
    timeout_steps = max(1, round(goal_timeout_s / dt))

    obj_ids_env = mobj_rand.obj_idx.clone()
    w3d_sum = torch.zeros(N, device=dev)
    dir_sum = torch.zeros(N, device=dev)
    err_sum = torch.zeros(N, device=dev)
    alive_steps = torch.zeros(N, device=dev)
    hits_env = torch.zeros(N, device=dev)
    drops_env = torch.zeros(N, device=dev)

    with torch.no_grad():
        for _ in range(steps):
            ob = torch.cat(
                (
                    obs_dict["actor"],
                    camera_history.observation(),
                    so3_task.goal_obs_from_pose_packet(camera_history.history[:, -1, :], cur_goal),
                ),
                dim=-1,
            )
            action = actor(ob).clamp(-1.0, 1.0)
            rec.clear()
            obs_next, _, done, _ = wenv.step(action)
            done = done.bool()
            obs_dict = obs_next[0] if isinstance(obs_next, tuple) else obs_next
            camera_history.push(camera.observe(done), done)

            post_reset = R.read_state(env, L)
            terminal = post_reset.clone()
            if done.any() and rec.ids is not None and len(rec.ids):
                terminal[rec.ids] = rec.rows

            eb = so3_task.geodesic_error(s[:, q_quat_slice], cur_goal)
            ea = so3_task.geodesic_error(terminal[:, q_quat_slice], cur_goal)
            dq = so3_task.relative_quat(s[:, q_quat_slice], terminal[:, q_quat_slice])
            w3d = quat_log(dq).norm(dim=-1) / dt

            al = ~done
            alive_steps += al.float()
            w3d_sum += torch.where(al, w3d, 0.0)
            dir_sum += torch.where(al, (eb - ea) / dt, 0.0)
            err_sum += torch.where(al, ea, 0.0)

            within = (ea <= goal_tol_rad) & al
            cur_hold = torch.where(within, cur_hold + 1.0, 0.0)
            cur_goal_age = torch.where(al, cur_goal_age + 1, 0)
            reached = (cur_hold >= hold_steps) & al
            hits_env += reached.float()
            drops_env += (done & ~env.reset_time_outs.bool()).float()

            timed_out = (cur_goal_age >= timeout_steps) & al & ~reached
            resample = reached | timed_out | done
            if resample.any():
                ids_r = resample.nonzero(as_tuple=False).squeeze(-1)
                cur_goal[ids_r] = so3_task.sample_so3_goals(
                    post_reset[ids_r, q_quat_slice],
                    math.pi,
                    min_goal_rad,
                    device=dev,
                    full_so3_prob=1.0,
                    generator=goal_rng,
                )
                cur_hold[ids_r] = 0.0
                cur_goal_age[ids_r] = 0
            s = post_reset

    env_min = steps * dt / 60.0
    tot_al = alive_steps.sum().clamp_min(1.0)
    per_object: list[dict[str, Any]] = []
    pos_dir_cnt = 0
    for idx in mobj_rand.active_indices:
        m = obj_ids_env == idx
        if not bool(m.any().item()):
            continue
        al_o = alive_steps[m].sum().clamp_min(1.0)
        n_o = int(m.sum().item())
        dir_o = float((dir_sum[m].sum() / al_o).item())
        if dir_o > 0.10:
            pos_dir_cnt += 1
        per_object.append(
            dict(
                idx=int(idx),
                name=mobj_rand.pool[idx].name,
                w3d_rad_s=float((w3d_sum[m].sum() / al_o).item()),
                dir_rad_s=dir_o,
                gpm=float(hits_env[m].sum().item() / max(1e-6, n_o * env_min)),
                drops_per_min=float(drops_env[m].sum().item() / max(1e-6, n_o * env_min)),
                mean_err_deg=float((err_sum[m].sum() / al_o).item() * 180.0 / math.pi),
            )
        )

    return dict(
        seconds=float(seconds),
        worlds=int(N),
        w3d_rad_s=float((w3d_sum.sum() / tot_al).item()),
        dir_rad_s=float((dir_sum.sum() / tot_al).item()),
        gpm=float(hits_env.sum().item() / (N * env_min)),
        drops_per_min=float(drops_env.sum().item() / (N * env_min)),
        mean_err_deg=float((err_sum.sum() / tot_al).item() * 180.0 / math.pi),
        count_dir_gt_010=int(pos_dir_cnt),
        num_objects=len(per_object),
        per_object=per_object,
    )


def run_teacher_ppo(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import warp as wp

    from dexterity.numerics import require_finite_model_state
    from finetune_safety import ThumbPalmClearance, clearance_cost, effort_cost, effort_peak_cost
    from in_hand_rotation_mjlab.world_model import record as R
    from in_hand_rotation_mjlab.world_model.model import CommandMap, quat_log
    from in_hand_rotation_mjlab.world_model.policy import Actor, Critic
    from pose_observation import CubePoseCamera, PoseHistory
    import so3_task
    from so3_rgb_task import SO3RGBTask, state_quat_to_rot6d, state_slices_rot6d
    from upstream_env import JOINTS, context_full, read_plant
    from multiobj.multiobj_env import build_multiobj_rgb_env
    from multiobj.object_pool import OBJ_XI_DIM

    if args.self_contact_weight > 0:
        sys.path.insert(0, str(YAW_V10))
        try:
            from operating_safety_monitor import OperatingSafetyMonitor
        finally:
            sys.path.pop(0)
    else:
        OperatingSafetyMonitor = None

    if args.smoke:
        args.envs = min(args.envs, 48)
        args.rollout_steps = min(args.rollout_steps, 8)
        args.iters = min(args.iters, 4)
        args.critic_warmup_iters = min(args.critic_warmup_iters, 2)
        args.warmup_ctx_steps = min(args.warmup_ctx_steps, 3)
        args.eval_seconds = min(args.eval_seconds, 2.0)
        args.log_every = 1
        args.ckpt_every = 4

    out = Path(args.out or (PARENT / "runs" / time.strftime("so3_multiobj_teacher_ppo_%Y%m%d_%H%M%S"))).resolve()
    ckpt_dir = out / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    dev = args.device
    wp.config.kernel_cache_dir = os.environ.get("WARP_CACHE_PATH", "/tmp/warp_cache")
    wp.set_device(dev)

    ck_init = torch.load(Path(args.init_teacher_ckpt), map_location="cpu", weights_only=True)
    actor = Actor.from_checkpoint(ck_init).to(dev)
    # CRITICAL: Keep warm-started teacher actor.norm 100% frozen!
    for p in actor.norm.parameters():
        p.requires_grad_(False)
    actor.norm.eval()
    cam_frames = int(ck_init.get("cube_pose_history_frames", 3))
    cam_cfg = _make_gentle_cam_cfg(ck_init.get("cube_pose_camera"))
    obs_dim = int(actor.obs_dim)

    with ExitStack() as stack:
        if dev.startswith("cuda") and not args.skip_admit_wait:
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
            grouped_per_env=True,
            enable_camera=False,
        )

        nj, N, dt = L.nj, int(args.envs), env.step_dt
        assert nj == int(actor.act_dim), f"Teacher act_dim={actor.act_dim} != nj={nj}"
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

        log_std = nn.Parameter(torch.full((nj,), math.log(float(args.init_std)), device=dev))
        critic = Critic(task.critic_dim(dc), hidden=(512, 512, 256)).to(dev)
        pi_params = list(actor.net.parameters()) + [log_std]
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

        obs_raw = wenv.get_observations()
        obs_dict = obs_raw[0] if isinstance(obs_raw, tuple) else obs_raw
        camera = CubePoseCamera(env, L, cam_cfg, args.seed + 931, disabled=False)
        camera_history = PoseHistory(robot.data.joint_pos, cam_frames)
        camera_history.push(camera.observe())

        cur_s_raw = R.read_state(env, L)
        cur_s = state_quat_to_rot6d(cur_s_raw, nj=nj)
        cur_ctx = torch.cat((full_ctx[:, cidx], mobj_rand.obj_xi), dim=-1).clone()
        cur_plant = read_plant(env)
        cur_prev_a = torch.zeros(N, nj, device=dev)

        goal_rng = torch.Generator(device=dev).manual_seed(args.seed + 4242)
        goal_timeout_steps = max(1, round(args.goal_timeout_s / dt))
        min_goal_rad = math.radians(float(args.goal_min_angle_deg))
        cur_goal_q = so3_task.sample_so3_goals(
            cur_s_raw[:, base_task.S["quat"]],
            math.pi,
            min_goal_rad,
            device=dev,
            full_so3_prob=float(args.full_so3_prob),
            generator=goal_rng,
        )
        cur_g_r6 = task.goal_rot6d(cur_goal_q)
        cur_hold = torch.zeros(N, device=dev)
        cur_goal_age = torch.zeros(N, dtype=torch.long, device=dev)
        cur_info = task.anchor(cur_s, cur_goal_q, cur_hold)

        # Short rollout under warm-started teacher to initialize c_mu, c_sd & critic.norm (NEVER actor.norm!)
        warm_ctx_list: list[torch.Tensor] = []
        with torch.no_grad():
            actor.eval()
            actor.norm.eval()
            for _ in range(int(args.warmup_ctx_steps)):
                warm_ctx_list.append(cur_ctx.clone())
                ob_w = torch.cat(
                    (
                        obs_dict["actor"],
                        camera_history.observation(),
                        so3_task.goal_obs_from_pose_packet(camera_history.history[:, -1, :], cur_goal_q),
                    ),
                    dim=-1,
                )
                assert ob_w.shape[-1] == obs_dim, f"Expected obs_dim={obs_dim}, got {ob_w.shape[-1]}"
                a_w = actor(ob_w).clamp(-1.0, 1.0)
                rec.clear()
                if contact_samples is not None:
                    contact_samples.zero_()
                obs_next, _rw, dones, _ex = wenv.step(a_w)
                d = dones.bool()
                obs_dict = obs_next[0] if isinstance(obs_next, tuple) else obs_next
                camera_history.push(camera.observe(d), d)

                s_post_raw = R.read_state(env, L)
                s_post = state_quat_to_rot6d(s_post_raw, nj=nj)
                if d.any():
                    ids_d = d.nonzero(as_tuple=False).squeeze(-1)
                    f2, _ = context_full(env)
                    cur_ctx[ids_d] = torch.cat((f2[ids_d][:, cidx], mobj_rand.obj_xi[ids_d]), dim=-1)
                    cur_plant = read_plant(env)
                    new_q = so3_task.sample_so3_goals(
                        s_post_raw[ids_d, base_task.S["quat"]],
                        math.pi,
                        min_goal_rad,
                        device=dev,
                        full_so3_prob=float(args.full_so3_prob),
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
        cdim = task.critic_dim(dc)
        buf_obs = torch.zeros((T, N, obs_dim), device=dev)
        buf_cfeat = torch.zeros((T, N, cdim), device=dev)
        buf_act = torch.zeros((T, N, nj), device=dev)
        buf_logp = torch.zeros((T, N), device=dev)
        buf_mu = torch.zeros((T, N, nj), device=dev)
        buf_std = torch.zeros((T, N, nj), device=dev)
        buf_val = torch.zeros((T, N), device=dev)
        buf_rew = torch.zeros((T, N), device=dev)
        buf_done = torch.zeros((T, N), device=dev)

        def _save_teacher_ckpt(path: Path, update_it: int) -> None:
            ck = actor.checkpoint(
                recipe="revo3_so3_multiobj_teacher",
                update=int(update_it),
                joint_names=list(JOINTS),
                delta_max_rad=float(args.delta_max_rad),
                goal_tol_rad=float(args.goal_tol_rad),
                hold_steps=int(args.hold_steps),
                cube_pose_camera=cam_cfg,
                cube_pose_history_frames=cam_frames,
            )
            torch.save(ck, path)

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
        best_score = -1e9
        best_iter = 0
        last_log: dict[str, Any] = {}
        it_done = 0

        print(
            f"[teacher-ppo] start N={N} T={T} iters={args.iters} warmup={args.critic_warmup_iters} "
            f"obs_dim={obs_dim} dc={dc} cdim={cdim} init={args.init_teacher_ckpt.name} on {dev}",
            flush=True,
        )

        for it in range(1, int(args.iters) + 1):
            if time.time() - t0 >= float(args.hours) * 3600.0:
                break
            it_start = time.perf_counter()
            is_warmup = it <= int(args.critic_warmup_iters)

            saf_frac = min(1.0, max(0.0, it / max(1, int(args.safety_ramp_iters))))
            safety_scale = float(args.safety_start_scale) + (
                float(args.safety_end_scale) - float(args.safety_start_scale)
            ) * saf_frac

            actor.eval()
            actor.norm.eval()
            critic.eval()
            roll_t0 = time.perf_counter()
            it_alive_steps = 0
            it_w3d_sum = 0.0
            it_dir_sum = 0.0
            it_hits = 0
            it_drops = 0
            it_rew_sum = 0.0
            it_r_prog_sum = 0.0

            with torch.no_grad():
                if is_warmup:
                    std_cur = torch.full((nj,), float(args.critic_warmup_std), device=dev)
                else:
                    std_cur = log_std.exp().clamp(float(args.min_std), float(args.max_std))
                for t in range(T):
                    ob_t = torch.cat(
                        (
                            obs_dict["actor"],
                            camera_history.observation(),
                            so3_task.goal_obs_from_pose_packet(camera_history.history[:, -1, :], cur_goal_q),
                        ),
                        dim=-1,
                    )
                    c_norm = norm_c(cur_ctx)
                    cfeat_t = task.critic_features(cur_s, cur_info, cur_g_r6, cur_hold, c_norm)
                    critic.norm.update(cfeat_t)

                    mu_t = actor(ob_t)
                    std_b = std_cur.unsqueeze(0).expand_as(mu_t)
                    dist_t = torch.distributions.Normal(mu_t, std_b)
                    a_raw = dist_t.sample()
                    logp_t = dist_t.log_prob(a_raw).sum(dim=-1)
                    val_t = critic(cfeat_t)
                    a_exec = a_raw.clamp(-1.0, 1.0)

                    rec.clear()
                    if contact_samples is not None:
                        contact_samples.zero_()
                    obs_next, _rw, dones, _ex = wenv.step(a_exec)
                    d = dones.bool()
                    obs_dict = obs_next[0] if isinstance(obs_next, tuple) else obs_next
                    camera_history.push(camera.observe(d), d)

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

                    buf_obs[t] = ob_t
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
                            math.pi,
                            min_goal_rad,
                            device=dev,
                            full_so3_prob=float(args.full_so3_prob),
                            generator=goal_rng,
                        )
                        cur_goal_q[ids_r] = new_q
                        cur_g_r6[ids_r] = task.goal_rot6d(new_q)
                        cur_hold[ids_r] = 0.0
                        cur_goal_age[ids_r] = 0
                        if d.any():
                            ids_d = d.nonzero(as_tuple=False).squeeze(-1)
                            cur_info[ids_d] = task.anchor(s_post[ids_d], cur_goal_q[ids_d], cur_hold[ids_d])
                    cur_info[:, nj + 3 : nj + 7] = cur_goal_q
                    cur_info[:, nj + 7] = cur_hold
                    cur_prev_a = torch.where(d[:, None], 0.0, a_exec)
                    cur_s = s_post
                    cur_s_raw = s_post_raw

                total_env_steps += T * N
                collect_time_s += max(time.perf_counter() - roll_t0, 1e-9)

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

            # PPO / Critic update (norms always frozen)
            actor.train()
            actor.norm.eval()
            critic.train()
            critic.norm.eval()
            B_tot = T * N
            flat_obs = buf_obs.reshape(B_tot, obs_dim)
            flat_cfeat = buf_cfeat.reshape(B_tot, cdim)
            flat_act = buf_act.reshape(B_tot, nj)
            flat_logp = buf_logp.reshape(B_tot)
            flat_mu = buf_mu.reshape(B_tot, nj)
            flat_std = buf_std.reshape(B_tot, nj)
            flat_val = buf_val.reshape(B_tot)
            flat_ret = buf_ret.reshape(B_tot)
            flat_adv = buf_adv_norm.reshape(B_tot)

            pi_loss_sum = v_loss_sum = kl_sum = 0.0
            n_mb = 0
            for _ep in range(int(args.ppo_epochs)):
                perm = torch.randperm(B_tot, device=dev)
                ep_kl_sum = 0.0
                ep_mb = 0
                for mb in perm.chunk(int(args.num_minibatches)):
                    if not is_warmup:
                        mu_new = actor(flat_obs[mb])
                        std_new = (
                            log_std.exp()
                            .clamp(float(args.min_std), float(args.max_std))
                            .unsqueeze(0)
                            .expand_as(mu_new)
                        )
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

                        kl_sum += kl_val
                        ep_kl_sum += kl_val
                        ep_mb += 1

                        if kl_val <= 4.0 * float(args.desired_kl):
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
                            pi_loss_sum += float(pi_loss.item())
                        else:
                            cur_pi_lr = max(3e-6, cur_pi_lr / 1.5)
                            for pg in opt_pi.param_groups:
                                pg["lr"] = cur_pi_lr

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
                    v_loss_sum += float(v_loss.item())
                    n_mb += 1

                if not is_warmup and ep_mb > 0:
                    ep_kl = ep_kl_sum / ep_mb
                    if ep_kl > 2.0 * float(args.desired_kl):
                        cur_pi_lr = max(3e-6, cur_pi_lr / 1.25)
                        for pg in opt_pi.param_groups:
                            pg["lr"] = cur_pi_lr
                    elif 0.0 < ep_kl < 0.5 * float(args.desired_kl) and _ep >= 1:
                        cur_pi_lr = min(6e-5, cur_pi_lr * 1.25)
                        for pg in opt_pi.param_groups:
                            pg["lr"] = cur_pi_lr

            require_finite_model_state({"actor": actor, "critic": critic})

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

            s_per_iter = time.perf_counter() - it_start
            fps = total_env_steps / max(collect_time_s, 1e-6)
            vram_gb = (torch.cuda.max_memory_allocated(dev) / (1024 ** 3)) if dev.startswith("cuda") else 0.0
            std_mean = (
                float(args.critic_warmup_std)
                if is_warmup
                else float(log_std.exp().clamp(float(args.min_std), float(args.max_std)).mean().item())
            )
            it_done = it

            st = dict(
                iter=it,
                phase=("warmup" if is_warmup else "ppo"),
                env_steps=total_env_steps,
                fps=fps,
                s_per_iter=s_per_iter,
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
                v_loss=v_loss_sum / max(1, n_mb),
                pi_loss=(0.0 if is_warmup else pi_loss_sum / max(1, n_mb)),
                kl=(0.0 if is_warmup else kl_sum / max(1, n_mb)),
                std_mean=std_mean,
                lr=cur_pi_lr,
                safety_scale=safety_scale,
                vram_peak_gb=vram_gb,
            )
            log_f.write(json.dumps(st) + "\n")
            log_f.flush()
            last_log = st

            if tb_writer is not None:
                for k_tb in (
                    "w3d", "ema_w3d", "dir_now", "ema_dir", "gpm_now", "ema_gpm",
                    "drops_now", "ema_drops", "mean_rew", "r_prog", "v_loss", "kl", "std_mean", "lr",
                ):
                    tb_writer.add_scalar(f"teacher_ppo/{k_tb}", float(st[k_tb]), it)
                if it % int(args.log_every) == 0 or it in (1, int(args.critic_warmup_iters), int(args.iters)):
                    tb_writer.flush()

            if it % int(args.log_every) == 0 or it in (1, int(args.critic_warmup_iters), int(args.iters)):
                print(
                    f"[teacher-ppo] it {it:3d} ({st['phase']:6s}) steps {total_env_steps / 1e6:5.2f}M "
                    f"fps {fps:7.0f} {s_per_iter:.2f}s/it | "
                    f"w3d {ema_w3d:.2f} dir {ema_dir:+.3f} (now {dir_now:+.3f}) gpm {ema_gpm:.2f} drops/m {ema_drops:.2f} | "
                    f"rew {st['mean_rew']:+.3f} rp {st['r_prog']:+.4f} vl {st['v_loss']:.3f} kl {st['kl']:.4f} "
                    f"std {std_mean:.3f} lr {cur_pi_lr:.1e} saf {safety_scale:.2f}",
                    flush=True,
                )

            if it > int(args.critic_warmup_iters) and ema_drops <= 1.6:
                cand_score = float(ema_dir) - 0.08 * float(ema_drops)
                if cand_score > best_score:
                    best_score = cand_score
                    best_iter = it
                    _save_teacher_ckpt(ckpt_dir / "teacher_multiobj_best.pt", it)

            if it % int(args.ckpt_every) == 0:
                _save_teacher_ckpt(ckpt_dir / f"teacher_multiobj_{it:06d}.pt", it)

        final_ckpt = ckpt_dir / "teacher_multiobj_final.pt"
        _save_teacher_ckpt(final_ckpt, it_done)

        eval_ckpt = (ckpt_dir / "teacher_multiobj_best.pt") if (ckpt_dir / "teacher_multiobj_best.pt").exists() else final_ckpt
        ck_best = torch.load(eval_ckpt, map_location="cpu", weights_only=True)
        eval_actor = Actor.from_checkpoint(ck_best).to(dev).eval()
        eval_res = _eval_per_object(
            eval_actor,
            env,
            wenv,
            L,
            rec,
            mobj_rand,
            cam_cfg,
            cam_frames,
            seconds=float(args.eval_seconds),
            goal_tol_rad=float(args.goal_tol_rad),
            hold_steps=int(args.hold_steps),
            goal_timeout_s=float(args.goal_timeout_s),
            min_goal_rad=min_goal_rad,
            seed=int(args.seed) + 1000,
            dev=dev,
        )
        eval_res["eval_ckpt"] = str(eval_ckpt)
        eval_res["best_iter"] = int(best_iter)
        (out / "per_object_eval.json").write_text(json.dumps(eval_res, indent=2))
        print(
            f"\n[teacher-ppo] deterministic eval ({eval_ckpt.name}, iter={best_iter or it_done}): "
            f"w3d={eval_res['w3d_rad_s']:.3f} dir={eval_res['dir_rad_s']:+.3f} gpm={eval_res['gpm']:.2f} "
            f"drops/m={eval_res['drops_per_min']:.2f} err={eval_res['mean_err_deg']:.1f}deg "
            f"({eval_res['count_dir_gt_010']}/{eval_res['num_objects']} > +0.10)",
            flush=True,
        )
        for row in eval_res["per_object"]:
            print(
                f"  [{row['idx']:2d}] {row['name']:<20s} w3d={row['w3d_rad_s']:.3f} dir={row['dir_rad_s']:+.3f} "
                f"gpm={row['gpm']:4.2f} drp={row['drops_per_min']:4.2f} err={row['mean_err_deg']:5.1f}d",
                flush=True,
            )

        return {
            "out": str(out),
            "teacher_ckpt": str(eval_ckpt),
            "final_ckpt": str(final_ckpt),
            "best_iter": int(best_iter),
            "iters": int(it_done),
            "eval": eval_res,
            **last_log,
        }


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.device.startswith("cuda"):
        from portable import select_gpu

        gpu_idx = pick_idle_gpu(args.gpu)
        select_gpu(gpu_idx)
        args.gpu = gpu_idx
    summary = run_teacher_ppo(args)
    print(f"[teacher-ppo] completed iters={summary['iters']} best_ckpt={summary['teacher_ckpt']}", flush=True)


if __name__ == "__main__":
    main()
