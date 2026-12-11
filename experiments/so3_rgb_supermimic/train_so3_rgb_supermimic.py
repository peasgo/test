"""Train single-stage SO(3) + D405 RGB SuperMimic on Revo3 U21 Left (Contract A-E)."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
YAW_V9 = ROOT / "experiments" / "yaw_active_v9"
YAW_V10 = ROOT / "experiments" / "yaw_upstream_v10"
UPSTREAM_SRC = YAW_V10 / "upstream_src"
SO3_OPTB = ROOT / "experiments" / "so3_optb_supermimic"

for _p in (str(HERE), str(SO3_OPTB), str(YAW_V9), str(UPSTREAM_SRC), str(ROOT / "dexterity"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pure_yaw_dr import add_pure_yaw_dr_args


def pick_idle_gpu(requested: str | int = "auto") -> int:
    """Resolve GPU index; if 'auto', select an idle GPU via nvidia-smi."""
    if str(requested).lower() != "auto":
        return int(requested)
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    candidates = []
    for line in out.strip().splitlines():
        idx_s, util_s, mem_s = [x.strip() for x in line.split(",")]
        candidates.append((int(util_s), int(mem_s), int(idx_s)))
    candidates.sort()
    return candidates[0][2]


def build_arg_parser() -> argparse.ArgumentParser:
    from so3_rgb_task import (
        D405_DEFAULT_HEIGHT,
        D405_DEFAULT_WIDTH,
        D405_FOVY_DEG,
        DEFAULT_CALIBRATION,
        DEFAULT_CALIBRATION_MULTIBOOT,
        DEFAULT_PLANT_ARCHIVE,
        DEFAULT_PLANT_PARAM_DIR,
        DEFAULT_VIS_BACKBONE_CKPT,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", nargs="?", choices=("train",), default="train")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--run-name", type=str, default=None)
    ap.add_argument("--gpu", default="auto", help="Physical GPU index 0..7 or 'auto'")
    ap.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume-from", type=Path, default=None, help="Warm-start actor, wm, delta_g, critic, and context norm from a completed Stage 1 run dir")
    ap.add_argument("--skip-admit-wait", action="store_true", help="Skip 20s idle polling in monitoring.admit")

    # Data collection & world model / BPTT horizons (Contract A + GoalDex/LEAP alignment)
    ap.add_argument("--envs", "--num-envs", type=int, default=512)
    ap.add_argument("--updates", "--iterations", type=int, default=None)
    ap.add_argument("--hours", type=float, default=2.5)
    ap.add_argument("--episode-seconds", type=float, default=20.0)
    ap.add_argument("--replay", type=int, default=600)
    ap.add_argument("--replay-device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--wm-k", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--starts", type=int, default=1024)
    ap.add_argument("--wm-steps", type=int, default=8)
    ap.add_argument("--wm-batch", type=int, default=512)
    ap.add_argument("--wm-hidden", type=str, default="1024,1024,1024")
    ap.add_argument("--wm-only", type=int, default=150)
    ap.add_argument("--critic-warmup", type=int, default=40)
    ap.add_argument("--utd", type=float, default=1.5)
    ap.add_argument("--warmup", type=int, default=48)
    ap.add_argument("--warmup-noise", type=float, default=0.18)
    ap.add_argument("--noise", type=float, default=0.09)
    ap.add_argument("--obs-noise", type=float, default=0.01)
    ap.add_argument("--imag-noise", type=float, default=0.04)
    ap.add_argument("--imag-noise-final", type=float, default=0.015)
    ap.add_argument("--imag-noise-updates", type=int, default=3000)

    # RGB & Vision Contracts B, D, E
    ap.add_argument("--d-z", type=int, choices=(128, 192), default=128)
    ap.add_argument("--obs-window", type=int, default=4, help="Actor sliding window length L (default 4; e.g. 4 or 8)")
    ap.add_argument("--vis-backbone-type", choices=("conv_res", "conv4"), default=None, help="Auto-detected from --vis-encoder-ckpt, else conv4")
    ap.add_argument("--vis-proj-type", choices=("spatial_softmax", "cross_attn"), default="spatial_softmax")
    ap.add_argument("--tb", action=argparse.BooleanOptionalAction, default=True, help="Write TensorBoard events under <out>/tb")
    ap.add_argument(
        "--freeze-vis-encoder",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Freeze 4-layer Conv+GN backbone while keeping proj_head trainable via L_probe unless --vis-encoder-ckpt is frozen",
    )
    ap.add_argument(
        "--freeze-proj-head",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Freeze proj_head (auto True when --vis-encoder-ckpt is passed; False otherwise)",
    )
    ap.add_argument("--backbone-lr-scale", type=float, default=0.1, help="LR scale for backbone when --no-freeze-vis-encoder")
    ap.add_argument("--vis-chunk-size", type=int, default=256, help="Chunk size for Stage 1 RGB aug + E_vis encoding")
    ap.add_argument("--vis-backbone-ckpt", type=Path, default=DEFAULT_VIS_BACKBONE_CKPT)
    ap.add_argument("--vis-encoder-ckpt", type=Path, default=None, help="Full pretrained E_vis ckpt (backbone+proj_head) from pretrain_d405_vis_encoder.py")
    ap.add_argument("--actor-arch", choices=("goal_bilinear", "mlp"), default="goal_bilinear")
    ap.add_argument(
        "--use-vis-readout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use frozen pretrained PoseProbe readout inside GoalConditionedRGBActor (zero privileged inputs)",
    )
    ap.add_argument("--w-dg-pose", type=float, default=0.25, help="Pose-manifold alignment weight on delta_g using frozen vis_readout")
    ap.add_argument("--vis-grad-mode", choices=("detached", "closed_loop"), default="detached")
    ap.add_argument("--closed-loop-warmup-updates", type=int, default=0, help="Keep detached gradients for this many updates after critic warmup before enabling closed_loop")
    ap.add_argument("--w-vis", type=float, default=1.0)
    ap.add_argument("--w-term", type=float, default=1.0)
    ap.add_argument("--probe-lr", type=float, default=3e-4)
    ap.add_argument("--probe-steps", type=int, default=2)
    ap.add_argument("--probe-batch", type=int, default=128)
    ap.add_argument("--probe-max-vram-gb", type=float, default=2.0)

    # D405 hardware & GoalDex/ViserDex rendering specs
    ap.add_argument("--img-height", type=int, default=D405_DEFAULT_HEIGHT)
    ap.add_argument("--img-width", type=int, default=D405_DEFAULT_WIDTH)
    ap.add_argument("--d405-fovy", type=float, default=D405_FOVY_DEG)
    ap.add_argument("--d405-pos-jitter-mm", type=float, default=3.0)
    ap.add_argument("--d405-rot-jitter-deg", type=float, default=2.0)
    ap.add_argument("--depth-mask-max-m", type=float, default=0.25, help="Zero out background pixels beyond depth_mask_max_m (<=0 disables)")
    ap.add_argument("--photometric-aug", action=argparse.BooleanOptionalAction, default=True)

    # Optimization & RL
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--actor-lr", type=float, default=1.5e-4)
    ap.add_argument("--critic-lr", type=float, default=2e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--ckpt-every", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")

    # Hardware plant, SO(3) task & safety
    ap.add_argument("--plant-archive", type=Path, default=DEFAULT_PLANT_ARCHIVE)
    ap.add_argument("--plant-parameter-dir", type=Path, default=DEFAULT_PLANT_PARAM_DIR)
    ap.add_argument("--hardware-calibration", type=Path, default=DEFAULT_CALIBRATION)
    ap.add_argument("--hardware-calibration-multiboot", type=Path, default=DEFAULT_CALIBRATION_MULTIBOOT)
    ap.add_argument("--calibration-bias-margin-deg", type=float, default=0.5)
    ap.add_argument("--calibration-ramp-mean", action="store_true")
    ap.add_argument("--zero-bias-start-scale", type=float, default=0.35)
    ap.add_argument("--zero-bias-hold-updates", type=int, default=0)
    ap.add_argument("--zero-bias-ramp-updates", type=int, default=1500)
    ap.add_argument("--cube-side-mm", type=float, default=56.7)
    ap.add_argument("--cube-mass-g", type=float, default=104.31)
    ap.add_argument("--delta-max-rad", type=float, default=0.07)
    ap.add_argument("--joint-limit-mode", default="j4-corrected")
    ap.add_argument("--joint-limit-reserve-deg", type=float, default=7.8)
    ap.add_argument("--joint-command-inset-deg", type=float, default=6.55)
    ap.add_argument("--thumb-mcp-command-max-deg", type=float, default=39.0)
    ap.add_argument("--j4-command-min-deg", type=float, default=-11.0)
    ap.add_argument("--middle-mpr-command-max-deg", type=float, default=14.5)
    ap.add_argument("--actuator-torque-scale", type=float, default=1.0)

    # SO(3) task weights & safety penalties
    ap.add_argument("--goal-tol-rad", type=float, default=0.25)
    ap.add_argument("--hold-steps", type=int, default=2)
    ap.add_argument("--goal-timeout-s", type=float, default=8.0)
    ap.add_argument("--goal-min-angle-deg", type=float, default=45.0)
    ap.add_argument("--goal-curr-levels", type=str, default="60,105,150,180")
    ap.add_argument("--goal-curr-min-actor-updates", type=int, default=250)
    ap.add_argument("--goal-curr-dir-thresh", type=float, default=0.30)
    ap.add_argument("--goal-curr-gpm-thresh", type=float, default=4.0)
    ap.add_argument("--goal-curr-max-drops", type=float, default=1.0)
    ap.add_argument("--full-so3-prob", type=float, default=0.15)
    ap.add_argument("--w-prog", type=float, default=8.0)
    ap.add_argument("--omega-clip", type=float, default=2.5)
    ap.add_argument("--w-alive", type=float, default=0.6)
    ap.add_argument("--w-align", type=float, default=0.5)
    ap.add_argument("--w-prec", type=float, default=2.0)
    ap.add_argument("--prec-scale", type=float, default=0.35)
    ap.add_argument("--w-reach", type=float, default=2.0)
    ap.add_argument("--w-complete", type=float, default=3.0)
    ap.add_argument("--w-ortho", type=float, default=-0.35)
    ap.add_argument("--w-pos-drift", type=float, default=120.0)
    ap.add_argument("--pos-free-m", type=float, default=0.015)
    ap.add_argument("--w-linvel", type=float, default=-0.3)
    ap.add_argument("--w-pose", type=float, default=-0.15)
    ap.add_argument("--pose-tol", type=float, default=0.35)
    ap.add_argument("--w-fall", type=float, default=-15.0)
    ap.add_argument("--w-act-rate", type=float, default=-0.01)

    ap.add_argument("--effort-weight", type=float, default=0.20)
    ap.add_argument("--effort-budget", type=float, default=0.65)
    ap.add_argument("--effort-peak-weight", type=float, default=3.0)
    ap.add_argument("--effort-peak-budget", type=float, default=0.68)
    ap.add_argument("--torque-ceil-weight", type=float, default=0.0)
    ap.add_argument("--torque-ceil-budget", type=float, default=0.90)
    ap.add_argument("--joint-margin-deg", type=float, default=2.2)
    ap.add_argument("--joint-margin-weight", type=float, default=0.06)
    ap.add_argument("--thumb-clearance-weight", type=float, default=0.15)
    ap.add_argument("--thumb-clearance-mm", type=float, default=1.5)
    ap.add_argument("--self-contact-weight", type=float, default=0.0)
    ap.add_argument("--term-drop-penalty", type=float, default=80.0)
    ap.add_argument("--safety-start-scale", type=float, default=0.15)
    ap.add_argument("--safety-ramp-updates", type=int, default=1000)

    add_pure_yaw_dr_args(ap)
    return ap


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    import warp as wp

    from dexterity.numerics import NumericalProgress, require_finite_model_state
    from finetune_safety import ThumbPalmClearance, clearance_cost, effort_cost, effort_peak_cost
    from in_hand_rotation_mjlab.world_model import record as R
    from in_hand_rotation_mjlab.world_model.model import CommandMap, quat_log
    from in_hand_rotation_mjlab.world_model.policy import Actor, Critic
    if args.self_contact_weight > 0:
        sys.path.insert(0, str(YAW_V10))
        try:
            from operating_safety_monitor import OperatingSafetyMonitor
        finally:
            sys.path.pop(0)
    else:
        OperatingSafetyMonitor = None
    import so3_task
    from upstream_env import JOINTS, MODEL_TORQUE_CAPS_NM, context_full, read_plant

    from so3_rgb_task import (
        D405PhotometricAugmenter,
        ProbeFeatureRing,
        REW_NAMES,
        RGBReplayBuffer,
        RollingObsWindow,
        SO3RGBTask,
        SO3StateError,
        SO3WorldModel,
        build_so3_rgb_env,
        proprio_from_raw,
        proprio_from_state,
        read_d405_rgb_float,
        rot6d_to_matrix,
        state_quat_to_rot6d,
        state_rot6d_to_quat,
        state_slices_rot6d,
    )
    from vis_networks import (
        DeltaVisHead,
        GoalConditionedRGBActor,
        PoseProbe,
        TrajectoryGradTracker,
        VisualEncoder,
        compute_full_probe_loss,
        compute_pose_probe_loss,
        compute_wm_and_vis_loss,
    )

    if args.smoke:
        if args.updates is None:
            args.updates = 60
        args.envs = min(args.envs, 32)
        args.starts = min(args.starts, 64)
        args.wm_batch = min(args.wm_batch, 64)
        args.wm_steps = min(args.wm_steps, 4)
        args.wm_only = min(args.wm_only, 10)
        args.critic_warmup = min(args.critic_warmup, 5)
        args.warmup = max(args.warmup, args.wm_k + args.obs_window + 2)
        args.replay = min(args.replay, 256)
        args.log_every = min(args.log_every, 10)

    if args.updates is None:
        args.updates = 100000

    out = Path(args.out or (HERE / "runs" / (args.run_name or time.strftime("so3_rgb_%Y%m%d_%H%M%S")))).resolve()
    ckpt_dir = out / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    dev = args.device
    wp.config.kernel_cache_dir = os.environ.get("WARP_CACHE_PATH", "/tmp/warp_cache")
    wp.set_device(dev)

    curr_levels = [float(v) for v in args.goal_curr_levels.split(",") if v.strip()]
    curr_level = 0
    level_start_actor_up = 0
    ema_dir = 0.0
    ema_omega_3d = 0.0
    ema_gpm = 0.0
    ema_drops = 0.0
    min_goal_rad_cfg = math.radians(args.goal_min_angle_deg)

    def curr_max_angle_rad() -> float:
        return math.radians(curr_levels[curr_level])

    def curr_min_angle_rad() -> float:
        return math.radians(25.0) if curr_levels[curr_level] <= 60.0 else min_goal_rad_cfg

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

        env, wenv, L, rec, hw_cal, plant_digest, _ext_rand = build_so3_rgb_env(
            args, out, stack, device=dev, enable_self_contact=(args.self_contact_weight > 0)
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
        resume_dir: Path | None = None
        resume_models: dict[str, Any] | None = None
        resume_actor_ckpt: dict[str, Any] | None = None
        if args.resume_from is not None:
            raw_res = Path(args.resume_from).resolve()
            resume_dir = raw_res.parent if raw_res.is_file() else raw_res
            m_path = resume_dir / "models_rgb_final.pt"
            a_path = resume_dir / "ckpt" / "actor_rgb_final.pt"
            if not m_path.exists() or not a_path.exists():
                raise FileNotFoundError(f"--resume-from missing models_rgb_final.pt or ckpt/actor_rgb_final.pt under {resume_dir}")
            resume_models = torch.load(m_path, map_location="cpu", weights_only=False)
            resume_actor_ckpt = torch.load(a_path, map_location="cpu", weights_only=False)
            cnames = list(resume_models["cnames"])
            missing_c = [n for n in cnames if n not in cnames_all]
            if missing_c:
                raise ValueError(f"--resume-from context missing features in current env: {missing_c}")
            cidx = torch.tensor([cnames_all.index(n) for n in cnames], dtype=torch.long, device=dev)
        else:
            cidx, cnames = R.varying_columns(full_ctx, cnames_all)
            bias_name_to_joint = {
                f"encoder_bias[{int(joint_id)}]": joint_name
                for joint_id, joint_name in zip(L.term.target_ids.tolist(), JOINTS, strict=True)
            }
            extra_bias = [n for n in bias_name_to_joint if n not in cnames]
            if extra_bias:
                cnames.extend(extra_bias)
                cidx = torch.tensor([cnames_all.index(n) for n in cnames], dtype=torch.long, device=dev)
            if len(cidx) == 0:
                cidx = torch.tensor([0], dtype=torch.long, device=dev)
                cnames = [cnames_all[0]]
        bias_name_to_joint = {
            f"encoder_bias[{int(joint_id)}]": joint_name
            for joint_id, joint_name in zip(L.term.target_ids.tolist(), JOINTS, strict=True)
        }
        dc = len(cidx)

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
        nominal_caps = (
            torch.tensor([MODEL_TORQUE_CAPS_NM[name] for name in JOINTS], device=dev, dtype=torch.float32)
            * float(args.actuator_torque_scale)
        )

        # Vision modules (Contract A, B)
        img_hw = (int(args.img_height), int(args.img_width))
        vis_bb_type = args.vis_backbone_type
        if args.vis_encoder_ckpt is not None:
            if not Path(args.vis_encoder_ckpt).exists():
                raise FileNotFoundError(f"--vis-encoder-ckpt not found: {args.vis_encoder_ckpt}")
            _probe_meta = torch.load(Path(args.vis_encoder_ckpt), map_location="cpu", weights_only=False)
            if vis_bb_type is None:
                vis_bb_type = str(_probe_meta.get("backbone_type", "conv4"))
        elif resume_actor_ckpt is not None and vis_bb_type is None:
            vis_bb_type = str(resume_actor_ckpt.get("backbone_type", "conv_res"))
        if vis_bb_type is None:
            vis_bb_type = "conv4"
        args.vis_backbone_type = vis_bb_type

        vis_encoder = VisualEncoder(
            d_z=args.d_z, proj_type=args.vis_proj_type, img_hw=img_hw, backbone_type=vis_bb_type
        ).to(dev)
        if args.freeze_proj_head is None:
            args.freeze_proj_head = bool(args.vis_encoder_ckpt is not None or resume_actor_ckpt is not None)
        pre_pose_probe_sd = None
        if args.vis_encoder_ckpt is not None:
            meta_vis = vis_encoder.load_full_encoder(args.vis_encoder_ckpt)
            if isinstance(meta_vis, dict):
                pre_pose_probe_sd = meta_vis.get("pose_probe")
            print(
                f"[vis] loaded FULL pretrained E_vis ({vis_bb_type}) from {args.vis_encoder_ckpt} "
                f"(val_rot_deg={meta_vis.get('val_rot_deg', 'n/a')}, freeze_proj={args.freeze_proj_head}, "
                f"pose_probe={'yes' if pre_pose_probe_sd is not None else 'no'})",
                flush=True,
            )
        elif resume_actor_ckpt is not None:
            vis_encoder.load_state_dict(resume_actor_ckpt["vis_encoder"], strict=True)
            print(
                f"[vis] loaded E_vis ({vis_bb_type}) from resume checkpoint {resume_dir} "
                f"(freeze_proj={args.freeze_proj_head})",
                flush=True,
            )
        elif vis_bb_type == "conv4" and args.vis_backbone_ckpt is not None and Path(args.vis_backbone_ckpt).exists():
            loaded_backbone_keys = vis_encoder.load_pretrained_backbone(args.vis_backbone_ckpt)
            print(f"[vis] loaded {len(loaded_backbone_keys)} backbone tensors from {args.vis_backbone_ckpt}", flush=True)
        vis_encoder.set_freeze_mode(
            freeze_backbone=bool(args.freeze_vis_encoder),
            freeze_proj_head=bool(args.freeze_proj_head),
        )
        photometric_aug = D405PhotometricAugmenter(enabled=bool(args.photometric_aug), num_envs=N).to(dev)
        photometric_aug.reset_envs(device=dev)

        probe_ring: ProbeFeatureRing | None = None
        pose_probe: PoseProbe | None = None
        opt_probe = None
        last_probe_rgb: torch.Tensor | None = None
        last_probe_gt: torch.Tensor | None = None
        if not args.freeze_proj_head:
            f_shape = vis_encoder.feature_map_shape(img_hw)
            probe_ring = ProbeFeatureRing(
                f_shape, gt_dim=9, max_capacity=4096, max_vram_gb=min(float(args.probe_max_vram_gb), 4.0), device=dev
            )
            pose_probe = PoseProbe(d_z=args.d_z, out_dim=9).to(dev)
            param_groups = [
                {"params": list(vis_encoder.proj_head.parameters()) + list(pose_probe.parameters()), "lr": args.probe_lr},
            ]
            if not args.freeze_vis_encoder:
                param_groups.append(
                    {"params": list(vis_encoder.backbone.parameters()), "lr": args.probe_lr * args.backbone_lr_scale}
                )
            opt_probe = torch.optim.Adam(param_groups)
            mode_desc = "backbone frozen + proj_head trainable" if args.freeze_vis_encoder else f"backbone {args.backbone_lr_scale:.2f}x + proj_head trainable"
            print(
                f"[vis] L_probe enabled ({mode_desc}, ProbeFeatureRing VRAM={probe_ring.vram_bytes/1e6:.1f} MB)",
                flush=True,
            )

        # World model (78D rot6d), delta_g (zero-init last layer), Actor (L-step window + 6D goal), Critic
        wm_hidden = tuple(int(h) for h in args.wm_hidden.split(","))
        wm = SO3WorldModel(nj=nj, dc=dc, hidden=wm_hidden, dt=dt).to(dev)
        state_err = SO3StateError(nj=nj).to(dev)
        delta_g = DeltaVisHead(d_state=sl.dim, d_z=args.d_z, width=512, nj=nj).to(dev)

        d_prop = 2 * nj
        actor_obs_dim = args.obs_window * (d_prop + args.d_z) + 6
        if str(getattr(args, "actor_arch", "goal_bilinear")) == "goal_bilinear":
            use_vis_readout = bool(getattr(args, "use_vis_readout", True)) and pre_pose_probe_sd is not None
            actor = GoalConditionedRGBActor(
                actor_obs_dim, nj, obs_window=args.obs_window, d_z=args.d_z, use_vis_readout=use_vis_readout
            ).to(dev)
            if use_vis_readout:
                actor.load_vis_readout({k: v.to(dev) for k, v in pre_pose_probe_sd.items()})
                print("[vis] enabled frozen zero-privileged vis_readout inside GoalConditionedRGBActor", flush=True)
        else:
            actor = Actor(actor_obs_dim, nj).to(dev)
        ema_actor = copy.deepcopy(actor) if args.ema > 0 else None

        clearance = ThumbPalmClearance(env.sim.mj_model, JOINTS, dev) if args.thumb_clearance_weight > 0 else None
        contact_samples = None
        self_contact_net = None
        if args.self_contact_weight > 0:
            from in_hand_rotation_mjlab.world_model.model import mlp as _wm_mlp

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
            self_contact_net = _wm_mlp(4 * nj, (256, 256), 1, layer_norm=True).to(dev)

        cur_s_raw = R.read_state(env, L)
        cur_s = state_quat_to_rot6d(cur_s_raw, nj=nj)
        cur_ctx = full_ctx[:, cidx].clone()
        cur_plant = read_plant(env)
        cur_prev_a = torch.zeros(N, nj, device=dev)

        goal_rng = torch.Generator(device=dev).manual_seed(args.seed + 4242)
        goal_timeout_steps = max(1, round(args.goal_timeout_s / dt))
        cur_goal_q = so3_task.sample_so3_goals(
            cur_s_raw[:, base_task.S["quat"]], curr_max_angle_rad(), curr_min_angle_rad(),
            device=dev, full_so3_prob=args.full_so3_prob, generator=goal_rng,
        )
        cur_g = task.goal_rot6d(cur_goal_q)
        cur_hold = torch.zeros(N, device=dev)
        cur_goal_age = torch.zeros(N, dtype=torch.long, device=dev)
        cur_info = task.anchor(cur_s, cur_goal_q, cur_hold)

        critic_in = task.critic_dim(dc)
        critic = Critic(critic_in, hidden=(512, 256)).to(dev)

        c_mu = torch.zeros(dc, device=dev)
        c_sd = torch.ones(dc, device=dev)
        if resume_models is not None:
            assert resume_actor_ckpt is not None
            wm.load_state_dict(resume_models["wm"], strict=True)
            delta_g.load_state_dict(resume_models["delta_g"], strict=True)
            critic.load_state_dict(resume_models["critic"], strict=True)
            if resume_models.get("state_err") is not None:
                state_err.load_state_dict(resume_models["state_err"], strict=True)
            if self_contact_net is not None and resume_models.get("self_contact_net") is not None:
                self_contact_net.load_state_dict(resume_models["self_contact_net"], strict=True)
            ack = resume_actor_ckpt["actor"]
            actor = (
                GoalConditionedRGBActor.from_checkpoint(ack)
                if ack.get("kind") == "goal_rgb_actor"
                else Actor.from_checkpoint(ack)
            ).to(dev)
            if actor.obs_dim != actor_obs_dim or actor.act_dim != nj:
                raise ValueError(
                    f"--resume-from actor dims ({actor.obs_dim}->{actor.act_dim}) != current ({actor_obs_dim}->{nj})"
                )
            ema_actor = copy.deepcopy(actor) if args.ema > 0 else None
            c_mu.copy_(resume_models["c_mu"].to(dev))
            c_sd.copy_(resume_models["c_sd"].to(dev))
            print(f"[resume] warm-started actor, wm, delta_g, critic, and context norm from {resume_dir}", flush=True)
        vis_readout = getattr(actor, "vis_readout", None)
        actor_trainable = actor.trainable_parameters() if hasattr(actor, "trainable_parameters") else list(actor.parameters())
        norm_c = lambda c: (c - c_mu) / c_sd  # noqa: E731
        bias_cols = [(cnames.index(name), j) for j, name in enumerate(bias_name_to_joint) if name in cnames]
        bias_ctx_indices = [col for col, _ in bias_cols]
        bias_joint_indices = [j for _, j in bias_cols]

        def encoder_bias_from_norm_ctx(c_norm: torch.Tensor) -> torch.Tensor:
            if not bias_cols:
                return c_norm.new_zeros(c_norm.shape[0], nj)
            bias = c_norm.new_zeros(c_norm.shape[0], nj)
            bias[:, bias_joint_indices] = c_norm[:, bias_ctx_indices] * c_sd[bias_ctx_indices] + c_mu[bias_ctx_indices]
            return bias

        storage = "cpu" if args.replay_device == "cpu" else dev
        replay = RGBReplayBuffer(
            capacity=args.replay,
            n_envs=N,
            d_state=sl.dim,
            d_prop=d_prop,
            d_z=args.d_z,
            d_g=6,
            d_act=nj,
            d_xi=dc,
            d_info=task.info_dim,
            n_rew=task.n_rew,
            device=storage,
            d_plant=cur_plant.shape[-1],
            record_self_contact=(contact_samples is not None),
        )

        @torch.no_grad()
        def encode_d405_chunked(s_state: torch.Tensor | None = None) -> torch.Tensor:
            """Render/read D405 RGB, apply photometric DR and E_vis in chunks (VRAM-bounded).
            Never stores raw RGB images in Replay Buffer.
            """
            nonlocal last_probe_rgb, last_probe_gt
            chunk_sz = max(1, int(args.vis_chunk_size))
            was_b_train = vis_encoder.backbone.training
            was_p_train = vis_encoder.proj_head.training
            vis_encoder.eval()

            z_chunks = []
            first_aug_chunk = None
            probe_sub_fmap = []
            probe_sub_idx = []
            want_probe_sample = probe_ring is not None
            probe_cap_per_step = min(N, 128)
            for start in range(0, N, chunk_sz):
                end = min(start + chunk_sz, N)
                img = read_d405_rgb_float(
                    env,
                    out_hw=img_hw,
                    depth_mask_max_m=float(args.depth_mask_max_m),
                    slice_bounds=(start, end),
                )
                img = photometric_aug(img, training=True, env_slice=(start, end))
                if first_aug_chunk is None and not args.freeze_vis_encoder and s_state is not None:
                    first_aug_chunk = img[: min(end - start, int(args.probe_batch))].detach()
                if want_probe_sample and s_state is not None and start < probe_cap_per_step:
                    z_c, f_c = vis_encoder(img, return_fmap=True)
                    take = min(end - start, probe_cap_per_step - start)
                    probe_sub_fmap.append(f_c[:take])
                    probe_sub_idx.append((start, start + take))
                else:
                    z_c = vis_encoder(img)
                z_chunks.append(z_c)

            if probe_ring is not None and probe_sub_fmap and s_state is not None:
                f_cat = torch.cat(probe_sub_fmap, dim=0)
                s_slice = torch.cat([s_state[a0:a1] for a0, a1 in probe_sub_idx], dim=0)
                gt_pose = torch.cat((s_slice[:, sl.or6], s_slice[:, sl.oq]), dim=-1)
                probe_ring.add_batch(f_cat, gt_pose)

            if first_aug_chunk is not None and s_state is not None:
                k_pb = first_aug_chunk.shape[0]
                last_probe_rgb = first_aug_chunk
                last_probe_gt = torch.cat((s_state[:k_pb, sl.or6], s_state[:k_pb, sl.oq]), dim=-1).detach()

            if was_b_train and not args.freeze_vis_encoder:
                vis_encoder.backbone.train()
            if was_p_train and not args.freeze_proj_head:
                vis_encoder.proj_head.train()
            return torch.cat(z_chunks, dim=0)

        # Initialize collector rolling observation window from D405 RGB frame 0
        with torch.no_grad():
            z0 = encode_d405_chunked(cur_s)
            wbias0 = robot.data.encoder_bias[:, L.term.target_ids] if hasattr(robot.data, "encoder_bias") else torch.zeros(N, nj, device=dev)
            o_prop0 = proprio_from_raw(cur_s[:, sl.jq] + wbias0, cur_s[:, sl.cmd], q_default, noise_std=args.obs_noise)
        collect_win = RollingObsWindow(N, args.obs_window, d_prop, args.d_z, dev)
        collect_win.reset_all(o_prop0, z0)
        cur_o_prop = o_prop0
        cur_z = z0

        wm_params = list(wm.parameters())
        if self_contact_net is not None:
            wm_params += list(self_contact_net.parameters())
        opt_wm = torch.optim.Adam(wm_params, lr=args.lr)
        opt_dg = torch.optim.Adam(delta_g.parameters(), lr=args.lr)
        opt_pi = torch.optim.Adam(actor_trainable, lr=args.actor_lr, betas=(0.9, 0.95))
        opt_v = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)
        progress_guard = NumericalProgress(max_consecutive_actor_skips=50)

        collect_steps = 0
        collect_time_s = 0.0
        alive_steps_total = 0
        ep_drops = 0
        goal_hits_total = 0
        ang_speed_sum = torch.zeros(2, device=dev)
        last_alive_steps = 0
        last_collect_steps = 0
        last_hits = 0
        last_drops = 0
        last_ang_sum = torch.zeros(2, device=dev)

        @torch.no_grad()
        def collect_env_step(explore_noise: float) -> None:
            nonlocal cur_s, cur_s_raw, cur_ctx, cur_plant, cur_prev_a, cur_goal_q, cur_g, cur_hold, cur_goal_age, cur_info
            nonlocal cur_o_prop, cur_z, collect_steps, collect_time_s, alive_steps_total, ep_drops, goal_hits_total

            t_start = time.perf_counter()
            rec.clear()
            if contact_samples is not None:
                contact_samples.zero_()
            obs_actor = collect_win.actor_obs(cur_g)
            actor.norm.update(obs_actor)
            a = actor(obs_actor, noise=0.0)
            if explore_noise > 0.0:
                a = (a + explore_noise * torch.randn_like(a)).clamp(-1.0, 1.0)
            else:
                a = a.clamp(-1.0, 1.0)

            _obs2, _rew, dones, _extras = wenv.step(a)
            d = dones.bool()
            s_post_raw = R.read_state(env, L)
            s_true_raw = s_post_raw.clone()
            if d.any() and rec.ids is not None and len(rec.ids):
                s_true_raw[rec.ids] = rec.rows

            s_true = state_quat_to_rot6d(s_true_raw, nj=nj)
            s_post = state_quat_to_rot6d(s_post_raw, nj=nj)
            c_norm = norm_c(cur_ctx)
            wbias = encoder_bias_from_norm_ctx(c_norm)
            r_vec, next_hold, completed_hard, _ = task.step_reward_terms(
                cur_s, s_true, cur_info, cur_g, cur_hold, cur_plant,
                act_cur=a, act_prev=cur_prev_a, encoder_bias=wbias,
            )

            dq_cube = so3_task.relative_quat(cur_s_raw[:, base_task.S["quat"]], s_true_raw[:, base_task.S["quat"]])
            omega_3d = quat_log(dq_cube).norm(dim=-1) / dt
            err_before = so3_task.geodesic_error(cur_s_raw[:, base_task.S["quat"]], cur_goal_q)
            err_after = so3_task.geodesic_error(s_true_raw[:, base_task.S["quat"]], cur_goal_q)
            directed_rate = (err_before - err_after) / dt
            alive_mask = ~d
            if alive_mask.any():
                alive_steps_total += int(alive_mask.sum().item())
                ang_speed_sum.add_(torch.stack((omega_3d[alive_mask].sum(), directed_rate[alive_mask].sum())))

            is_drop = d & ~env.reset_time_outs.bool()
            ep_drops += int(is_drop.sum().item())

            replay.add_step(
                s=cur_s.to(storage),
                o_prop=cur_o_prop.to(storage),
                z=cur_z.to(storage),
                g=cur_g.to(storage),
                a=a.to(storage),
                r=r_vec.to(storage),
                done=d.to(storage),
                xi=cur_ctx.to(storage),
                info=cur_info.to(storage),
                s_next=s_true.to(storage),
                drop=is_drop.to(storage),
                plant=cur_plant.to(storage),
                self_contact=(contact_samples / env.cfg.decimation).to(storage) if contact_samples is not None else None,
            )

            # Update goals & handle resets cleanly
            cur_hold = torch.where(d, 0.0, next_hold)
            cur_goal_age = torch.where(d, 0, cur_goal_age + 1)
            reached = completed_hard & ~d
            timed_out = (cur_goal_age >= goal_timeout_steps) & ~d & ~reached
            goal_hits_total += int(reached.sum().item())

            resample = d | reached | timed_out
            if resample.any():
                ids_r = resample.nonzero(as_tuple=False).squeeze(-1)
                new_q = so3_task.sample_so3_goals(
                    s_post_raw[ids_r, base_task.S["quat"]], curr_max_angle_rad(), curr_min_angle_rad(),
                    device=dev, full_so3_prob=args.full_so3_prob, generator=goal_rng,
                )
                cur_goal_q[ids_r] = new_q
                cur_g[ids_r] = task.goal_rot6d(new_q)
                cur_hold[ids_r] = 0.0
                cur_goal_age[ids_r] = 0

            if d.any():
                ids_d = d.nonzero(as_tuple=False).squeeze(-1)
                f2, _ = context_full(env)
                cur_ctx[ids_d] = f2[ids_d][:, cidx]
                cur_plant = read_plant(env)
                cur_info[ids_d] = task.anchor(s_post[ids_d], cur_goal_q[ids_d], cur_hold[ids_d])
                photometric_aug.reset_envs(ids_d, device=dev)
            cur_info[:, nj + 3 : nj + 7] = cur_goal_q
            cur_info[:, nj + 7] = cur_hold

            # Render D405 RGB ONLY inside Stage 1 (Collect data) + apply photometric/glare DR + E_vis in chunks
            z_next = encode_d405_chunked(s_post)

            cur_prev_a = torch.where(d[:, None], 0.0, a)
            wbias_post = robot.data.encoder_bias[:, L.term.target_ids] if hasattr(robot.data, "encoder_bias") else torch.zeros(N, nj, device=dev)
            o_prop_next = proprio_from_raw(s_post[:, sl.jq] + wbias_post, s_post[:, sl.cmd], q_default, noise_std=args.obs_noise)
            collect_win.push(o_prop_next, z_next)
            if d.any():
                ids_d = d.nonzero(as_tuple=False).squeeze(-1)
                collect_win.reset_envs(ids_d, o_prop_next[ids_d], z_next[ids_d])

            cur_s = s_post
            cur_s_raw = s_post_raw
            cur_o_prop = o_prop_next
            cur_z = z_next
            collect_steps += N
            collect_time_s += max(time.perf_counter() - t_start, 1e-9)

        # Warmup collection + fit normalization stats
        print(f"[so3_rgb] warmup {args.warmup} steps in {N} Revo3+D405 envs on {dev}", flush=True)
        for _ in range(args.warmup):
            collect_env_step(args.warmup_noise)

        with torch.no_grad():
            ctx_buf = replay.xi[: replay.size].to(dev).reshape(-1, dc)
            if resume_models is None:
                c_mu.copy_(ctx_buf.mean(dim=0))
                c_sd.copy_(ctx_buf.std(dim=0).clamp_min(1e-6))
                if hw_cal is not None and isinstance(hw_cal, dict) and "joints" in hw_cal:
                    for i, name in enumerate(cnames):
                        if name in bias_name_to_joint:
                            jcfg = hw_cal["joints"][bias_name_to_joint[name]]
                            if args.calibration_ramp_mean:
                                c_mu[i] = 0.0
                                c_sd[i] = max(math.radians(abs(jcfg["offset_deg"]) + jcfg["jitter_deg"]), 1e-6)
                            else:
                                c_sd[i] = max(float(c_sd[i]), math.radians(jcfg["jitter_deg"]) / math.sqrt(3.0), 1e-6)
            if replay.can_sample(1, 1):
                wb_fit = replay.sample_windows(min(32768, max(2048, args.warmup * N // 2)), horizon=1, history_len=1)
                s0_fit = wb_fit["s_seq"][:, 0].to(dev)
                s1_fit = wb_fit["s_seq"][:, 1].to(dev)
                xi_fit = norm_c(wb_fit["xi"].to(dev))
                if resume_models is None:
                    wm.fit_stats(s0_fit, s1_fit[:, sl.cmd], xi_fit, s1_fit)
                    if replay.can_sample(args.wm_k, 1):
                        wb_dg = replay.sample_windows(min(16384, max(1024, args.warmup * N // 4)), horizon=args.wm_k, history_len=1)
                        delta_g.fit_stats(wb_dg["s_seq"].to(dev))
                    else:
                        delta_g.fit_stats(wb_fit["s_seq"].to(dev))
                if resume_models is None or resume_models.get("state_err") is None:
                    state_err.fit(s0_fit, s1_fit)

        log_path = out / "log.jsonl"
        log_f = stack.enter_context(log_path.open("w"))
        tb_writer = None
        if bool(getattr(args, "tb", True)):
            from torch.utils.tensorboard import SummaryWriter

            tb_writer = SummaryWriter(log_dir=str(out / "tb"))
            stack.callback(tb_writer.close)
        t0 = time.time()
        last_up_wall = time.perf_counter()
        s_per_up_list: list[float] = []
        acc = 0.0
        n_up = 0
        actor_updates = 0
        last_log: dict[str, Any] = {}
        r_max = task.base.max_step_reward()

        while time.time() - t0 < args.hours * 3600.0 and n_up < args.updates:
            collect_env_step(args.noise)
            acc += args.utd
            while acc >= 1.0 and n_up < args.updates:
                if not replay.can_sample(args.wm_k, args.obs_window):
                    break
                acc -= 1.0
                n_up += 1

                # Ramp encoder zero-bias scale if calibration present
                zb_frac = min(1.0, max(0.0, n_up - args.zero_bias_hold_updates) / max(1, args.zero_bias_ramp_updates))
                zb_scale = args.zero_bias_start_scale + (1.0 - args.zero_bias_start_scale) * zb_frac
                env._joint_zero_bias_scale = zb_scale
                env._thumb_zero_bias_scale = zb_scale

                # ===================================================================
                # Stage 2: Fit World Model f_omega + delta_g (decoupled optimizers, 25% drop pool)
                # ===================================================================
                wm_metrics: dict[str, float] = {}
                for _ in range(args.wm_steps):
                    wb = replay.sample_windows(args.wm_batch, args.wm_k, history_len=1)
                    wb = {k: v.to(dev) for k, v in wb.items()}
                    wb["xi"] = norm_c(wb["xi"])
                    res = compute_wm_and_vis_loss(
                        wm, state_err, delta_g, cmap, wb,
                        w_vis=args.w_vis, w_term=0.0, bias_from_ctx=encoder_bias_from_norm_ctx,
                        vis_readout=vis_readout,
                        w_dg_pose=(float(args.w_dg_pose) if vis_readout is not None else 0.0),
                    )

                    # 25% termination/drop oversampling (and optional self_contact head supervision)
                    tb = replay.sample_transition_batch(args.wm_batch, term_frac=0.25)
                    s_tb = tb["s"].to(dev)
                    a_tb = tb["a"].to(dev)
                    sn_tb = tb["s_next"].to(dev)
                    xi_tb = norm_c(tb["xi"].to(dev))
                    drop_tb = tb["drop"].to(dev)
                    bias_tb = encoder_bias_from_norm_ctx(xi_tb)
                    with torch.no_grad():
                        sn_hat_tb, _ = wm.step(s_tb, a_tb, xi_tb, cmap, bias=bias_tb)
                    term_logit_tb = wm.term_logit(sn_hat_tb)
                    l_term_bal = F.binary_cross_entropy_with_logits(term_logit_tb, drop_tb)
                    loss_wm_step = res["l_wm"] + float(args.w_term) * l_term_bal
                    if self_contact_net is not None and "self_contact" in tb:
                        sc_in = torch.cat((s_tb[..., sl.jq], sn_tb[..., sl.jq], sn_tb[..., sl.jv], sn_hat_tb[..., sl.cmd]), dim=-1)
                        sc_pred = self_contact_net(sc_in).squeeze(-1)
                        loss_wm_step = loss_wm_step + F.binary_cross_entropy_with_logits(sc_pred, tb["self_contact"].to(dev))

                    loss_dg_step = res["l_dg_total"]
                    if not (torch.isfinite(loss_wm_step) and torch.isfinite(loss_dg_step)):
                        raise RuntimeError("Non-finite WM/vis loss")

                    opt_wm.zero_grad(set_to_none=True)
                    loss_wm_step.backward()
                    torch.nn.utils.clip_grad_norm_(wm_params, 1.0)
                    opt_wm.step()

                    opt_dg.zero_grad(set_to_none=True)
                    loss_dg_step.backward()
                    torch.nn.utils.clip_grad_norm_(delta_g.parameters(), 1.0)
                    opt_dg.step()

                    wm_metrics = {
                        "l_wm": float(res["l_state"].item()),
                        "l_term": float(l_term_bal.item()),
                        "wm_rot_deg": float(res["wm_rot_deg"]),
                        "wm_pos_mm": float(res["wm_pos_mm"]),
                        "dg_rot_deg": float(res["dg_rot_deg"]),
                        "vis_mse_loss": float(res["vis_mse_loss"]),
                        "vis_skill_score": float(res["vis_skill_score"]),
                        "z_std": float(res["z_std"]),
                    }

                probe_loss_val = 0.0
                if probe_ring is not None and probe_ring.size >= args.probe_batch and opt_probe is not None:
                    vis_encoder.proj_head.train()
                    if not args.freeze_vis_encoder:
                        vis_encoder.backbone.train()
                    for p_step in range(args.probe_steps):
                        if not args.freeze_vis_encoder and last_probe_rgb is not None and p_step == 0:
                            l_probe, z_probe_std = compute_full_probe_loss(
                                vis_encoder, pose_probe, last_probe_rgb, last_probe_gt
                            )
                        else:
                            f_mb, g_mb = probe_ring.sample(args.probe_batch)
                            l_probe, z_probe_std = compute_pose_probe_loss(vis_encoder.proj_head, pose_probe, f_mb, g_mb)
                        opt_probe.zero_grad(set_to_none=True)
                        l_probe.backward()
                        torch.nn.utils.clip_grad_norm_(
                            list(vis_encoder.parameters()) + list(pose_probe.parameters()), 1.0
                        )
                        opt_probe.step()
                        probe_loss_val = float(l_probe.item())
                        wm_metrics["z_std"] = z_probe_std

                st: dict[str, Any] = dict(update=n_up, **wm_metrics, probe_loss=probe_loss_val)

                if n_up <= args.wm_only:
                    now_wall = time.perf_counter()
                    up_dt = now_wall - last_up_wall
                    last_up_wall = now_wall
                    s_per_up_list.append(up_dt)
                    st["s_per_update"] = up_dt
                    st["collect_fps"] = collect_steps / max(collect_time_s, 1e-6)
                    st["vram_peak_gb"] = (torch.cuda.max_memory_allocated(dev) / (1024 ** 3)) if dev.startswith("cuda") else 0.0
                    log_f.write(json.dumps(st) + "\n")
                    log_f.flush()
                    if tb_writer is not None:
                        for k_tb in (
                            "l_wm", "l_term", "wm_rot_deg", "wm_pos_mm", "dg_rot_deg",
                            "vis_mse_loss", "vis_skill_score", "probe_loss", "z_std",
                            "collect_fps", "s_per_update", "vram_peak_gb",
                        ):
                            if k_tb in st:
                                tb_writer.add_scalar(f"train/{k_tb}", float(st[k_tb]), n_up)
                        if n_up % args.log_every == 0:
                            tb_writer.flush()
                    last_log = st
                    if n_up % args.log_every == 0:
                        print(
                            f"[so3_rgb wm-only] up {n_up} | fps {st['collect_fps']:.1f} {up_dt:.2f}s/up vram {st['vram_peak_gb']:.2f}GB | "
                            f"L_wm {st['l_wm']:.4f} (rot@k {st['wm_rot_deg']:.2f}deg pos@k {st['wm_pos_mm']:.2f}mm) "
                            f"term {st['l_term']:.3f} dg {st['dg_rot_deg']:.2f}deg L_vis {st['vis_mse_loss']:.5f} "
                            f"skill {st['vis_skill_score']:.3f} probe {st['probe_loss']:.4f} z_std {st['z_std']:.3f}",
                            flush=True,
                        )
                    continue

                # ===================================================================
                # Stage 3: Improve Policy (H=32 BPTT, 0 rendering, 0 E_vis calls)
                # ===================================================================
                vis_calls_before_imag = vis_encoder.forward_calls
                for m in (wm, delta_g):
                    for p in m.parameters():
                        p.requires_grad_(False)
                actor_enabled = n_up > args.wm_only + args.critic_warmup
                for p in actor_trainable:
                    p.requires_grad_(actor_enabled)

                starts_b = replay.sample_windows(args.starts, horizon=1, history_len=args.obs_window)
                s = starts_b["s_seq"][:, 0].to(dev)
                s0_anchor = s.detach()
                z0_anchor = starts_b["z_seq"][:, 0].to(dev).detach()
                ctx = norm_c(starts_b["xi"].to(dev))
                plant = starts_b["plant"].to(dev)
                info = starts_b["info_seq"][:, 0].to(dev)
                imag_g = starts_b["g_seq"][:, 0].to(dev)
                imag_hold = info[:, nj + 7]
                prev_a = starts_b["prev_a"].to(dev)
                enc_bias = encoder_bias_from_norm_ctx(ctx)

                imag_win = RollingObsWindow(args.starts, args.obs_window, d_prop, args.d_z, dev)
                imag_win.reset_from_history(starts_b["o_prop_hist"].to(dev), starts_b["z_hist"].to(dev))

                imag_frac = min(1.0, max(0, n_up - args.wm_only) / max(1, args.imag_noise_updates))
                imag_sigma = args.imag_noise + (args.imag_noise_final - args.imag_noise) * imag_frac
                safety_scale = min(1.0, args.safety_start_scale + (1.0 - args.safety_start_scale) * max(0, n_up - args.wm_only) / max(1, args.safety_ramp_updates))

                J = torch.zeros(args.starts, device=dev)
                surv = torch.ones(args.starts, device=dev)
                disc = 1.0
                feats, rews, conts = [], [], []
                goal_switches = 0

                use_closed_loop = (
                    args.vis_grad_mode == "closed_loop"
                    and n_up > args.wm_only + args.critic_warmup + int(getattr(args, "closed_loop_warmup_updates", 0))
                )
                tracker_cm = TrajectoryGradTracker(actor.net, multiplier=10.0) if (use_closed_loop and actor_enabled) else ExitStack()

                with tracker_cm as grad_tracker:
                    for _h in range(args.horizon):
                        obs_in = imag_win.actor_obs(imag_g)
                        feats.append(task.critic_features(s, info, imag_g, imag_hold, ctx).detach())
                        a = actor(obs_in, noise=imag_sigma)
                        s2, term_logit = wm.step(s, a, ctx, cmap, bias=enc_bias)
                        z_hat = delta_g(s2, s0_anchor, z0_anchor)

                        r_vec, next_hold, completed_hard, _ = task.step_reward_terms(
                            s, s2, info, imag_g, imag_hold, plant,
                            act_cur=a, act_prev=prev_a, encoder_bias=enc_bias, penalty_scale=1.0,
                        )
                        extra_pen = torch.zeros(args.starts, device=dev)
                        q, next_q = s[..., sl.jq], s2[..., sl.jq]
                        cmd_phys = s2[..., sl.cmd] - enc_bias
                        qd, next_qd = s[..., sl.jv], s2[..., sl.jv]
                        if args.effort_weight > 0:
                            eff = torch.maximum(effort_cost(q, qd, cmd_phys, plant, args.effort_budget),
                                                effort_cost(next_q, next_qd, cmd_phys, plant, args.effort_budget))
                            extra_pen = extra_pen - args.effort_weight * safety_scale * eff
                        if args.effort_peak_weight > 0:
                            pk = torch.maximum(effort_peak_cost(q, qd, cmd_phys, plant, args.effort_peak_budget),
                                               effort_peak_cost(next_q, next_qd, cmd_phys, plant, args.effort_peak_budget))
                            extra_pen = extra_pen - args.effort_peak_weight * safety_scale * pk
                        if clearance is not None:
                            gap = clearance_cost(clearance, q, next_q, args.thumb_clearance_mm * 1e-3)
                            extra_pen = extra_pen - args.thumb_clearance_weight * safety_scale * gap
                        if args.joint_margin_weight > 0:
                            margin = math.radians(args.joint_margin_deg)
                            q_lim = next_q + enc_bias
                            dist_lim = torch.minimum(q_lim - cmap.lo, cmap.hi - q_lim)
                            extra_pen = extra_pen - args.joint_margin_weight * safety_scale * ((margin - dist_lim) / margin).clamp_min(0.0).square().sum(-1)

                        if self_contact_net is not None:
                            sc_in_im = torch.cat((q, next_q, next_qd, s2[..., sl.cmd]), dim=-1)
                            extra_pen = extra_pen - args.self_contact_weight * safety_scale * self_contact_net(sc_in_im).squeeze(-1).sigmoid()

                        p_term = torch.sigmoid(term_logit)
                        if args.term_drop_penalty > 0:
                            extra_pen = extra_pen - args.term_drop_penalty * p_term

                        r_step = (r_vec.sum(dim=-1) + extra_pen) * dt
                        J = J + disc * surv * r_step
                        rews.append(r_step.detach())
                        conts.append((1.0 - p_term).detach())
                        surv = surv * (1.0 - p_term)
                        disc *= args.gamma

                        if completed_hard.any():
                            goal_switches += int(completed_hard.sum().item())
                            with torch.no_grad():
                                s2_76 = state_rot6d_to_quat(s2[completed_hard], nj=nj)
                                new_gq = so3_task.sample_so3_goals(
                                    s2_76[:, base_task.S["quat"]], curr_max_angle_rad(), curr_min_angle_rad(),
                                    device=dev, full_so3_prob=args.full_so3_prob,
                                )
                                new_gr6 = task.goal_rot6d(new_gq)
                            imag_g = imag_g.clone()
                            imag_g[completed_hard] = new_gr6
                            next_hold = torch.where(completed_hard, 0.0, next_hold)

                        # 1-step encoder lag randomization matching real servo/encoder timing DR
                        lag = torch.rand(args.starts, device=dev) < 0.5
                        q_obs_imag = torch.where(lag[:, None], q, next_q) + enc_bias
                        o_prop_imag = proprio_from_raw(q_obs_imag, s2[..., sl.cmd], q_default, noise_std=args.obs_noise)
                        z_for_actor = z_hat if use_closed_loop else z_hat.detach()
                        imag_win.push(o_prop_imag, z_for_actor)
                        s = s2
                        prev_a = a
                        imag_hold = next_hold

                    fH = task.critic_features(s, info, imag_g, imag_hold, ctx)
                    J = J + disc * surv * critic(fH)
                    loss_per_traj = -J

                    grad_stats = {"g_median": 0.0, "g_max": 0.0, "clipped_frac": 0.0, "min_scale": 1.0}
                    if actor_enabled:
                        opt_pi.zero_grad(set_to_none=True)
                        if use_closed_loop:
                            grad_stats = grad_tracker.backward_with_median_cap(
                                loss_per_traj, actor_trainable, max_global_grad_norm=1.0
                            )
                        else:
                            loss_per_traj.mean().backward()
                            torch.nn.utils.clip_grad_norm_(actor_trainable, 1.0)
                        torch.nn.utils.clip_grad_value_(actor_trainable, 0.1)
                        finite_ok = all(torch.isfinite(p.grad).all() for p in actor_trainable if p.grad is not None)
                        progress_guard.record("actor", bool(finite_ok))
                        if finite_ok:
                            opt_pi.step()
                            actor_updates += 1
                            if ema_actor is not None:
                                with torch.no_grad():
                                    for pe, pa in zip(ema_actor.parameters(), actor.parameters(), strict=True):
                                        pe.lerp_(pa, 1.0 - args.ema)
                                    for be, ba in zip(ema_actor.buffers(), actor.buffers(), strict=True):
                                        be.copy_(ba)

                assert vis_encoder.forward_calls == vis_calls_before_imag, (
                    f"Contract A violation: vis_encoder called {vis_encoder.forward_calls - vis_calls_before_imag} times in Stage 3!"
                )

                for m in (wm, delta_g):
                    for p in m.parameters():
                        p.requires_grad_(True)
                for p in actor_trainable:
                    p.requires_grad_(True)

                # Critic TD(lambda) update
                with torch.no_grad():
                    feats.append(fH.detach())
                    X = torch.stack(feats)
                    critic.norm.update(X)
                    V = critic(X)
                    Rt = V[-1]
                    tgt = []
                    for h in reversed(range(args.horizon)):
                        Rt = rews[h] + args.gamma * conts[h] * ((1.0 - args.lam) * V[h + 1] + args.lam * Rt)
                        tgt.append(Rt)
                    T = torch.stack(tgt[::-1]).clamp(-r_max / (1.0 - args.gamma), r_max / (1.0 - args.gamma))
                Xf, Tf = X[:-1].reshape(-1, X.shape[-1]), T.reshape(-1)
                lv_val = 0.0
                for _ in range(4):
                    perm = torch.randperm(len(Xf), device=dev)
                    for mb in perm.chunk(4):
                        lv = (critic(Xf[mb]) - Tf[mb]).pow(2).mean()
                        opt_v.zero_grad(set_to_none=True)
                        lv.backward()
                        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                        opt_v.step()
                        lv_val = float(lv.item())

                require_finite_model_state({"actor": actor, "critic": critic, "wm": wm, "delta_g": delta_g, "vis_encoder": vis_encoder})

                now_wall = time.perf_counter()
                up_dt = now_wall - last_up_wall
                last_up_wall = now_wall
                s_per_up_list.append(up_dt)

                # Dynamic SO(3) curriculum update (POISE / Option B parity, only when env collected new steps)
                if collect_steps > last_collect_steps:
                    step_span = max(1, (collect_steps - last_collect_steps) // max(1, N))
                    alive_span = max(1, alive_steps_total - last_alive_steps)
                    d_ang = (ang_speed_sum - last_ang_sum) / alive_span
                    omega_now = float(d_ang[0])
                    dir_now = float(d_ang[1])
                    env_min_span = max(1e-9, N * step_span * dt / 60.0)
                    gpm_now = (goal_hits_total - last_hits) / env_min_span
                    drops_now = (ep_drops - last_drops) / env_min_span
                    if actor_updates > 0:
                        ema_omega_3d = omega_now if ema_omega_3d == 0.0 else (0.95 * ema_omega_3d + 0.05 * omega_now)
                        ema_dir = 0.95 * ema_dir + 0.05 * dir_now
                        ema_gpm = 0.95 * ema_gpm + 0.05 * gpm_now
                        ema_drops = drops_now if actor_updates == 1 else (0.90 * ema_drops + 0.10 * drops_now)
                        if (
                            curr_level + 1 < len(curr_levels)
                            and actor_updates - level_start_actor_up >= args.goal_curr_min_actor_updates
                            and ema_drops <= args.goal_curr_max_drops
                            and (ema_dir >= args.goal_curr_dir_thresh or ema_gpm >= args.goal_curr_gpm_thresh)
                        ):
                            curr_level += 1
                            level_start_actor_up = actor_updates
                            print(
                                f"[so3_rgb] curriculum -> {curr_levels[curr_level]:.0f} deg at up {n_up} "
                                f"(pi {actor_updates}, dir={ema_dir:.3f}, gpm={ema_gpm:.2f}, drops={ema_drops:.2f}/m)",
                                flush=True,
                            )
                    last_collect_steps = collect_steps
                    last_alive_steps = alive_steps_total
                    last_hits = goal_hits_total
                    last_drops = ep_drops
                    last_ang_sum = ang_speed_sum.clone()

                fps = collect_steps / max(collect_time_s, 1e-6)
                vram_gb = (torch.cuda.max_memory_allocated(dev) / (1024 ** 3)) if dev.startswith("cuda") else 0.0
                imag_r = float(torch.stack(rews).mean().item() / dt) if rews else 0.0
                st.update(
                    J=float(J.detach().mean().item()),
                    imag_r=imag_r,
                    surv=float(surv.detach().mean().item()),
                    v_loss=lv_val,
                    goal_switches=goal_switches,
                    collect_fps=fps,
                    s_per_update=up_dt,
                    vram_peak_gb=vram_gb,
                    vis_grad_mode=args.vis_grad_mode,
                    active_grad_mode=("closed_loop" if use_closed_loop else "detached"),
                    actor_updates=actor_updates,
                    curr_max_angle_deg=float(curr_levels[curr_level]),
                    omega_3d_rad_s=ema_omega_3d,
                    ema_dir_rad_s=ema_dir,
                    ema_goals_per_env_min=ema_gpm,
                    ema_drops_per_env_min=ema_drops,
                    **grad_stats,
                )
                log_f.write(json.dumps(st) + "\n")
                log_f.flush()
                if tb_writer is not None:
                    for k_tb in (
                        "l_wm", "l_term", "wm_rot_deg", "wm_pos_mm", "dg_rot_deg",
                        "vis_mse_loss", "vis_skill_score", "probe_loss", "z_std",
                        "J", "imag_r", "surv", "v_loss", "curr_max_angle_deg", "omega_3d_rad_s", "ema_dir_rad_s",
                        "ema_goals_per_env_min", "ema_drops_per_env_min", "collect_fps",
                        "s_per_update", "vram_peak_gb",
                    ):
                        if k_tb in st:
                            tb_writer.add_scalar(f"train/{k_tb}", float(st[k_tb]), n_up)
                    if n_up % args.log_every == 0 or n_up == args.updates:
                        tb_writer.flush()
                last_log = st
                if n_up % args.log_every == 0 or n_up == args.updates:
                    print(
                        f"[so3_rgb {st['active_grad_mode']}] up {n_up} (pi {actor_updates}, {curr_levels[curr_level]:.0f}deg) | "
                        f"fps {fps:.1f} {up_dt:.2f}s/up vram {vram_gb:.2f}GB | L_wm {st['l_wm']:.2f} "
                        f"(rot@k {st.get('wm_rot_deg', 0):.2f}deg pos@k {st.get('wm_pos_mm', 0):.2f}mm) "
                        f"dg {st.get('dg_rot_deg', 0):.2f}deg L_vis {st['vis_mse_loss']:.5f} skill {st['vis_skill_score']:.3f} | "
                        f"J {st['J']:.2f} imag {imag_r:.2f} surv {st['surv']:.3f} w3d {ema_omega_3d:.2f} dir {ema_dir:.3f} "
                        f"gpm {ema_gpm:.2f} drops/m {ema_drops:.2f} g_med {grad_stats['g_median']:.3f}",
                        flush=True,
                    )

                if n_up % args.ckpt_every == 0:
                    _save_deploy_ckpt(
                        ckpt_dir / f"actor_rgb_{n_up:06d}.pt",
                        ema_actor or actor, vis_encoder, q_default, args, img_hw, n_up, meta,
                    )
                    torch.save(
                        {
                            "recipe": "revo3_so3_rgb_supermimic",
                            "update": n_up,
                            "wm": wm.state_dict(),
                            "delta_g": delta_g.state_dict(),
                            "critic": critic.state_dict(),
                            "state_err": state_err.state_dict(),
                            "self_contact_net": (self_contact_net.state_dict() if self_contact_net is not None else None),
                            "c_mu": c_mu.cpu(),
                            "c_sd": c_sd.cpu(),
                            "cnames": cnames,
                            "meta": meta,
                        },
                        out / "models_rgb_latest.pt",
                    )

        final_actor_ckpt = ckpt_dir / "actor_rgb_final.pt"
        _save_deploy_ckpt(final_actor_ckpt, ema_actor or actor, vis_encoder, q_default, args, img_hw, n_up, meta)
        models_ckpt = out / "models_rgb_final.pt"
        torch.save(
            {
                "recipe": "revo3_so3_rgb_supermimic",
                "update": n_up,
                "wm": wm.state_dict(),
                "delta_g": delta_g.state_dict(),
                "critic": critic.state_dict(),
                "state_err": state_err.state_dict(),
                "self_contact_net": (self_contact_net.state_dict() if self_contact_net is not None else None),
                "c_mu": c_mu.cpu(),
                "c_sd": c_sd.cpu(),
                "cnames": cnames,
                "meta": meta,
            },
            models_ckpt,
        )
        return {
            "out": str(out),
            "actor_ckpt": str(final_actor_ckpt),
            "models_ckpt": str(models_ckpt),
            "updates": n_up,
            "actor_updates": actor_updates,
            "alive_steps_total": alive_steps_total,
            "ep_drops": ep_drops,
            "goal_hits_total": goal_hits_total,
            "mean_s_per_update": float(sum(s_per_up_list) / max(len(s_per_up_list), 1)),
            **last_log,
        }


def _save_deploy_ckpt(
    path: Path,
    actor: Any,
    vis_encoder: Any,
    q_default: Any,
    args: Any,
    img_hw: tuple[int, int],
    update: int,
    cmap_meta: dict[str, Any] | None = None,
) -> None:
    import torch
    from upstream_env import JOINTS

    payload = {
        "recipe": "revo3_so3_rgb_supermimic",
        "update": int(update),
        "actor": actor.checkpoint(),
        "vis_encoder": {k: v.detach().cpu() for k, v in vis_encoder.state_dict().items()},
        "d_z": int(args.d_z),
        "backbone_type": str(getattr(vis_encoder, "backbone_type", getattr(args, "vis_backbone_type", "conv4"))),
        "proj_type": str(args.vis_proj_type),
        "img_hw": tuple(int(v) for v in img_hw),
        "obs_window": int(args.obs_window),
        "d405_fovy": float(args.d405_fovy),
        "depth_mask_max_m": float(getattr(args, "depth_mask_max_m", 0.25)),
        "q_default": q_default.detach().cpu(),
        "joint_names": tuple(JOINTS),
        "delta_max_rad": float(args.delta_max_rad),
        "cmap_meta": cmap_meta,
    }
    torch.save(payload, path)


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.device.startswith("cuda"):
        from portable import select_gpu

        gpu_idx = pick_idle_gpu(args.gpu)
        select_gpu(gpu_idx)
        args.gpu = gpu_idx
    summary = run_training(args)
    print(f"[so3_rgb] completed updates={summary['updates']} -> {summary['actor_ckpt']}", flush=True)


if __name__ == "__main__":
    main()
