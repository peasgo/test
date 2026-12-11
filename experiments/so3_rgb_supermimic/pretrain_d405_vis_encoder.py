"""Offline D405 Visual Encoder Pretraining (with Occlusion + 6D Pose + Pos + AngVel)
and Real-D405 Offline Diagnostic + 3D Pose Overlay MP4 (`check-real`).

GoalDex/ViserDex alignment:
- Pretrains 4-layer Conv backbone + SpatialSoftmaxProjHead on occluded D405 sequences supervising
  continuous cube rot6d(6) / SO(3), pos(3), and pair-frame angular velocity ang_vel(3).
  * `VisualEncoder` (`E_vis`) strictly receives single-frame 3-channel RGB `(B, 3, H, W)`.
  * `VelocityProbe` strictly receives two consecutive latent frames `[z_{t-1}, z_t]`.
- Exports `vis_encoder_pretrained.pt`, which `train_so3_rgb_supermimic.py --vis-encoder-ckpt`
  loads completely frozen so Replay Buffer z_t coordinates remain 100% stationary.
- Provides `check-real` subcommand with 5x5 morphological closing depth masking and `--out-video`
  side-by-side 3D coordinate axes + virtual 6-color cube MP4 export.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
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

from pure_yaw_dr import PURE_YAW_DR_DEFAULTS
from train_so3_rgb_supermimic import pick_idle_gpu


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
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train", help="Offline pretrain E_vis on occluded simulated D405 RGB sequences")
    p_tr.add_argument("--out", type=Path, default=HERE / "runs" / "vis_pretrain")
    p_tr.add_argument("--gpu", default="auto")
    p_tr.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--envs", type=int, default=256)
    p_tr.add_argument("--steps", type=int, default=260, help="Collection roll steps (total pairs ~ steps * envs)")
    p_tr.add_argument("--epochs", type=int, default=50)
    p_tr.add_argument("--batch-size", type=int, default=256)
    p_tr.add_argument("--lr", type=float, default=8e-4)
    p_tr.add_argument("--backbone-lr-scale", type=float, default=1.0)
    p_tr.add_argument("--d-z", type=int, choices=(128, 192), default=128)
    p_tr.add_argument("--vis-backbone-type", choices=("conv_res", "conv4"), default="conv_res")
    p_tr.add_argument("--vis-proj-type", choices=("spatial_softmax", "cross_attn"), default="spatial_softmax")
    p_tr.add_argument("--vis-backbone-ckpt", type=Path, default=DEFAULT_VIS_BACKBONE_CKPT)
    p_tr.add_argument("--img-height", type=int, default=D405_DEFAULT_HEIGHT)
    p_tr.add_argument("--img-width", type=int, default=D405_DEFAULT_WIDTH)
    p_tr.add_argument("--d405-fovy", type=float, default=D405_FOVY_DEG)
    p_tr.add_argument("--d405-pos-jitter-mm", type=float, default=35.0)
    p_tr.add_argument("--d405-rot-jitter-deg", type=float, default=8.0)
    p_tr.add_argument("--depth-mask-max-m", type=float, default=0.25)
    p_tr.add_argument("--tb", action=argparse.BooleanOptionalAction, default=True, help="Write TensorBoard logs to <out>/tb")
    p_tr.add_argument("--smoke", action="store_true")
    p_tr.add_argument("--plant-archive", type=Path, default=DEFAULT_PLANT_ARCHIVE)
    p_tr.add_argument("--plant-parameter-dir", type=Path, default=DEFAULT_PLANT_PARAM_DIR)
    p_tr.add_argument("--hardware-calibration", type=Path, default=DEFAULT_CALIBRATION)
    p_tr.add_argument("--hardware-calibration-multiboot", type=Path, default=DEFAULT_CALIBRATION_MULTIBOOT)

    p_chk = sub.add_parser("check-real", help="Evaluate pretrained E_vis + PoseProbe & render overlay MP4 on real D405 frames")
    p_chk.add_argument("--ckpt", type=Path, required=True)
    p_chk.add_argument("--input", type=Path, required=True, help="Directory of RGB PNG/JPG frames or .mp4 video")
    p_chk.add_argument("--depth-dir", type=Path, default=None, help="Optional aligned 16-bit depth PNG dir (mm)")
    p_chk.add_argument("--fp-pose-dir", type=Path, default=None, help="Optional FoundationPose ob_in_cam/*.txt dir for zero-shot GT eval")
    p_chk.add_argument("--cube-side-mm", type=float, default=56.7)
    p_chk.add_argument("--depth-mask-min-m", type=float, default=0.04)
    p_chk.add_argument("--depth-mask-max-m", type=float, default=0.25)
    p_chk.add_argument("--depth-close-kernel", type=int, default=5)
    p_chk.add_argument("--out-video", type=Path, default=None, help="Optional side-by-side 3D pose + virtual cube MP4 output path")
    p_chk.add_argument("--fps", type=int, default=20)
    p_chk.add_argument("--gpu", default="auto")
    p_chk.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    p_chk.add_argument("--max-frames", type=int, default=1200)
    p_chk.add_argument("--out-json", type=Path, default=None)
    return ap


def run_pretrain(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    import warp as wp

    from in_hand_rotation_mjlab.world_model import record as R
    from so3_rgb_task import (
        D405_NOMINAL_MJ_QUAT_WXYZ,
        D405_NOMINAL_POS,
        D405PhotometricAugmenter,
        build_so3_rgb_env,
        geodesic_error_rot6d,
        matrix_to_rot6d,
        quat_to_matrix,
        read_d405_rgb_float,
        rot6d_to_matrix,
        state_quat_to_rot6d,
        state_slices_rot6d,
    )
    from vis_networks import PoseProbe, VelocityProbe, VisualEncoder

    if args.smoke:
        args.envs = min(args.envs, 16)
        args.steps = min(args.steps, 12)
        args.epochs = min(args.epochs, 4)
        args.batch_size = min(args.batch_size, 32)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tmp_env = Path(tempfile.mkdtemp(prefix="vis_pretrain_env_"))
    dev = args.device
    torch.manual_seed(args.seed)
    wp.config.kernel_cache_dir = os.environ.get("WARP_CACHE_PATH", "/tmp/warp_cache")
    wp.set_device(dev)

    img_hw = (int(args.img_height), int(args.img_width))
    H, W = img_hw
    N = int(args.envs)
    T = int(args.steps)

    # 1. Collect occluded paired D405 RGB trajectories across uniform full SO(3) cube poses
    try:
        env_args = argparse.Namespace(
            envs=N,
            seed=int(args.seed),
            img_height=H,
            img_width=W,
            d405_fovy=float(args.d405_fovy),
            depth_mask_max_m=float(args.depth_mask_max_m),
            d405_pos_jitter_mm=float(getattr(args, "d405_pos_jitter_mm", 35.0)),
            d405_rot_jitter_deg=float(getattr(args, "d405_rot_jitter_deg", 8.0)),
            cube_side_mm=56.7,
            cube_mass_g=104.31,
            delta_max_rad=0.07,
            episode_seconds=20.0,
            plant_archive=args.plant_archive,
            plant_parameter_dir=args.plant_parameter_dir,
            hardware_calibration=args.hardware_calibration,
            hardware_calibration_multiboot=args.hardware_calibration_multiboot,
            calibration_bias_margin_deg=0.5,
            calibration_ramp_mean=False,
            zero_bias_start_scale=1.0,
            **{k: v for k, v in PURE_YAW_DR_DEFAULTS.items()},
        )

        frames_u8 = torch.zeros((T, N, 3, H, W), dtype=torch.uint8, device="cpu")
        poses_f32 = torch.zeros((T, N, 9), dtype=torch.float32, device="cpu")   # rot6d(6) + pos(3)
        angvels_f32 = torch.zeros((T, N, 3), dtype=torch.float32, device="cpu") # cube_ang_vel(3)
        in_hand_mask = torch.zeros((T, N), dtype=torch.bool, device="cpu")
        valid_pair = torch.zeros((T - 1, N), dtype=torch.bool, device="cpu")

        with ExitStack() as stack:
            if torch.cuda.is_available() and dev.startswith("cuda"):
                torch.cuda.init()
                torch.cuda.set_device(dev)
            env, wenv, L, _rec, _hw, _dig, _ext = build_so3_rgb_env(env_args, tmp_env, stack, device=dev)
            sl = state_slices_rot6d(L.nj)
            cube = env.scene["cube"]
            cid = _ext._resolve(env)
            R_hand_mjcam_nom = quat_to_matrix(torch.tensor(D405_NOMINAL_MJ_QUAT_WXYZ, device=dev, dtype=torch.float32)).unsqueeze(0)
            t_hand_mjcam_nom = torch.tensor(D405_NOMINAL_POS, device=dev, dtype=torch.float32).unsqueeze(0)
            anchor_pos = cube.data.root_link_pos_w.clone()
            open_palm_env = (torch.arange(N, device=dev) < (N // 4)).unsqueeze(-1)

            print(
                f"[pretrain] collecting {T}x{N} = {T*N} D405 RGB frames ({H}x{W}, backbone={args.vis_backbone_type}, "
                f"ext_dr=±{env_args.d405_pos_jitter_mm:.0f}mm/±{env_args.d405_rot_jitter_deg:.0f}deg)...",
                flush=True,
            )
            phase_offsets = torch.rand((N, L.nj), device=dev) * (2.0 * math.pi)
            freq_scale = torch.linspace(0.7, 1.5, L.nj, device=dev).unsqueeze(0)

            for t in range(T):
                teleported = False
                if t > 0 and t % 32 == 0:
                    wenv.reset()
                    anchor_pos = cube.data.root_link_pos_w.clone()
                    teleported = True
                if t > 0 and t % 8 == 0:
                    jitter_xyz = torch.stack(
                        (
                            (torch.rand(N, device=dev) * 2.0 - 1.0) * 0.032,
                            (torch.rand(N, device=dev) * 2.0 - 1.0) * 0.032,
                            -0.022 + torch.rand(N, device=dev) * 0.050,
                        ),
                        dim=-1,
                    )
                    rand_q = F.normalize(torch.randn(N, 4, device=dev), dim=-1)
                    cube.write_root_link_pose_to_sim(torch.cat((anchor_pos + jitter_xyz, rand_q), dim=-1))
                    rand_v = torch.cat((torch.zeros(N, 3, device=dev), torch.randn(N, 3, device=dev) * 1.5), dim=-1)
                    cube.write_root_link_velocity_to_sim(rand_v)
                    teleported = True

                # 25% calm open-palm views + 75% dynamic finger sweeping across cube faces
                sweep_act = 0.65 * torch.sin(0.28 * t * freq_scale + phase_offsets) + 0.35 * torch.randn(N, L.nj, device=dev)
                calm_act = 0.12 * torch.randn(N, L.nj, device=dev)
                act = torch.where(open_palm_env, calm_act, sweep_act)
                _obs, _rew, dones, _ex = wenv.step(act.clamp(-1.0, 1.0))

                s_r6 = state_quat_to_rot6d(R.read_state(env, L), nj=L.nj)
                # Express cube 6D pose as T_nominal_hand_from_cam @ T_actual_cam_from_cube
                # so wide camera extrinsics DR leaves PoseProbe pixel->pose mapping 100% deterministic.
                p_wc = env.sim.data.cam_xpos[:, cid].to(torch.float32)
                R_wc = env.sim.data.cam_xmat[:, cid].reshape(N, 3, 3).to(torch.float32)
                p_wo = cube.data.root_link_pos_w.to(torch.float32)
                R_wo = quat_to_matrix(cube.data.root_link_quat_w.to(torch.float32))
                R_mc_o = R_wc.transpose(-2, -1) @ R_wo
                p_mc_o = (R_wc.transpose(-2, -1) @ (p_wo - p_wc).unsqueeze(-1)).squeeze(-1)
                R_nom = R_hand_mjcam_nom @ R_mc_o
                p_nom = t_hand_mjcam_nom + (R_hand_mjcam_nom @ p_mc_o.unsqueeze(-1)).squeeze(-1)
                r6_nom = matrix_to_rot6d(R_nom)

                rgb_chunks = []
                for s0 in range(0, N, 256):
                    s1 = min(s0 + 256, N)
                    rgb_chunks.append(
                        read_d405_rgb_float(
                            env, out_hw=img_hw, depth_mask_max_m=float(args.depth_mask_max_m), slice_bounds=(s0, s1)
                        )
                    )
                rgb_t = torch.cat(rgb_chunks, dim=0)
                frames_u8[t] = (rgb_t * 255.0).round().to(torch.uint8).cpu()
                poses_f32[t] = torch.cat((r6_nom, p_nom), dim=-1).cpu()
                angvels_f32[t] = s_r6[:, sl.ow].cpu()
                in_hand_cur = ((cube.data.root_link_pos_w - anchor_pos).norm(dim=-1) < 0.085).cpu()
                in_hand_mask[t] = in_hand_cur
                if t > 0 and not teleported:
                    valid_pair[t - 1] = (~dones.bool().cpu()) & in_hand_mask[t - 1] & in_hand_cur
    finally:
        shutil.rmtree(tmp_env, ignore_errors=True)

    # Split strictly by env ID so validation evaluates unseen camera extrinsics & motions
    n_val_envs = max(1, N // 10)
    train_mask = torch.zeros((T - 1, N), dtype=torch.bool)
    train_mask[:, : N - n_val_envs] = valid_pair[:, : N - n_val_envs]
    val_mask = torch.zeros((T - 1, N), dtype=torch.bool)
    val_mask[:, N - n_val_envs :] = valid_pair[:, N - n_val_envs :]

    train_idx = train_mask.nonzero(as_tuple=False)
    val_idx = val_mask.nonzero(as_tuple=False)
    if len(val_idx) == 0:
        val_idx = train_idx[-max(1, len(train_idx) // 10) :]
    print(f"[pretrain] dataset ready: train_pairs={len(train_idx)}, val_pairs={len(val_idx)}", flush=True)

    # 2. Initialize E_vis (single-frame 3-ch) + PoseProbe + VelocityProbe (2-frame [z_{t-1}, z_t])
    bb_type = str(getattr(args, "vis_backbone_type", "conv_res"))
    vis_encoder = VisualEncoder(
        d_z=args.d_z, proj_type=args.vis_proj_type, img_hw=img_hw, backbone_type=bb_type
    ).to(dev)
    if bb_type == "conv4" and args.vis_backbone_ckpt is not None and Path(args.vis_backbone_ckpt).exists():
        loaded = vis_encoder.load_pretrained_backbone(args.vis_backbone_ckpt)
        print(f"[pretrain] warm-started {len(loaded)} conv4 backbone tensors from {args.vis_backbone_ckpt}", flush=True)
    vis_encoder.set_freeze_mode(freeze_backbone=False, freeze_proj_head=False)

    pose_probe = PoseProbe(d_z=args.d_z, out_dim=9).to(dev)
    vel_probe = VelocityProbe(d_z=args.d_z, out_dim=3).to(dev)
    aug = D405PhotometricAugmenter(enabled=True, hole_prob=0.45).to(dev)

    opt = torch.optim.AdamW(
        [
            {"params": list(vis_encoder.backbone.parameters()), "lr": args.lr * args.backbone_lr_scale},
            {"params": list(vis_encoder.proj_head.parameters()) + list(pose_probe.parameters()) + list(vel_probe.parameters()), "lr": args.lr},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(args.epochs)), eta_min=2e-5)

    best_rot_deg = float("inf")
    best_ckpt_path = out / "vis_encoder_pretrained.pt"
    log_path = out / "pretrain_log.jsonl"
    last_metrics: dict[str, Any] = {}
    tb_writer = None
    if bool(getattr(args, "tb", True)):
        from torch.utils.tensorboard import SummaryWriter

        tb_writer = SummaryWriter(log_dir=str(out / "tb"))

    try:
      with log_path.open("w") as log_f:
        for epoch in range(1, int(args.epochs) + 1):
            vis_encoder.train()
            pose_probe.train()
            vel_probe.train()
            # Ramp background clutter over first 4 epochs so SpatialSoftmax locks onto cube before full desk clutter
            aug.bg_clutter_prob = min(0.80, 0.20 * max(0, epoch - 1))
            aug.hole_prob = 0.15 if epoch <= 2 else 0.45
            perm = train_idx[torch.randperm(len(train_idx))]
            tr_losses = []

            for i0 in range(0, len(perm), args.batch_size):
                mb = perm[i0 : i0 + args.batch_size]
                ts, es = mb[:, 0], mb[:, 1]
                im_prev = frames_u8[ts, es].to(dev).float().div_(255.0)
                im_cur = frames_u8[ts + 1, es].to(dev).float().div_(255.0)

                # Share episode lighting parameters across consecutive frame pair (t-1, t)
                b_len = im_prev.shape[0]
                aug._ep = aug._sample_params(b_len, dev, torch.float32)
                aug.num_envs = b_len
                im_prev_a = aug(im_prev, training=True)
                im_cur_a = aug(im_cur, training=True)
                aug.num_envs = None
                aug._ep = None

                pose_gt = poses_f32[ts + 1, es].to(dev)
                vel_gt = angvels_f32[ts + 1, es].to(dev)

                # E_vis strictly takes single-frame 3-ch RGB; VelocityProbe takes [z_{t-1}, z_t].
                z_prev = vis_encoder(im_prev_a)
                z_cur = vis_encoder(im_cur_a)
                pose_hat = pose_probe(z_cur)
                vel_hat = vel_probe(z_prev, z_cur)

                R_hat = rot6d_to_matrix(pose_hat[:, :6])
                R_gt = rot6d_to_matrix(pose_gt[:, :6])
                l_rot = F.mse_loss(pose_hat[:, :6], pose_gt[:, :6]) + 1.5 * (R_hat - R_gt).pow(2).sum(dim=(-2, -1)).mean()
                l_pos = 100.0 * F.mse_loss(pose_hat[:, 6:9], pose_gt[:, 6:9])
                l_vel = 0.05 * F.mse_loss(vel_hat, vel_gt)
                loss = l_rot + l_pos + l_vel

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(vis_encoder.parameters()) + list(pose_probe.parameters()) + list(vel_probe.parameters()), 1.0
                )
                opt.step()
                tr_losses.append(float(loss.item()))

            sched.step()

            # Validation (clean depth-masked D405 RGB on held-out envs)
            vis_encoder.eval()
            pose_probe.eval()
            vel_probe.eval()
            val_rots, val_poss, val_vels, z_collect = [], [], [], []
            with torch.no_grad():
                for i0 in range(0, len(val_idx), args.batch_size):
                    mb = val_idx[i0 : i0 + args.batch_size]
                    ts, es = mb[:, 0], mb[:, 1]
                    im_prev = frames_u8[ts, es].to(dev).float().div_(255.0)
                    im_cur = frames_u8[ts + 1, es].to(dev).float().div_(255.0)
                    pose_gt = poses_f32[ts + 1, es].to(dev)
                    vel_gt = angvels_f32[ts + 1, es].to(dev)

                    z_prev = vis_encoder(im_prev)
                    z_cur = vis_encoder(im_cur)
                    pose_hat = pose_probe(z_cur)
                    vel_hat = vel_probe(z_prev, z_cur)

                    rot_err = geodesic_error_rot6d(pose_hat[:, :6], pose_gt[:, :6]) * (180.0 / math.pi)
                    pos_err = (pose_hat[:, 6:9] - pose_gt[:, 6:9]).norm(dim=-1) * 1000.0
                    vel_err = (vel_hat - vel_gt).norm(dim=-1)
                    val_rots.append(rot_err)
                    val_poss.append(pos_err)
                    val_vels.append(vel_err)
                    z_collect.append(z_cur)

            rot_cat = torch.cat(val_rots)
            rot_deg = float(rot_cat.mean().item())
            rot_med_deg = float(rot_cat.median().item())
            rot_p90_deg = float(torch.quantile(rot_cat.float(), 0.90).item())
            pos_mm = float(torch.cat(val_poss).mean().item())
            vel_err_v = float(torch.cat(val_vels).mean().item())
            z_std = float(torch.cat(z_collect, dim=0).std(dim=0).mean().item())
            train_loss = float(sum(tr_losses) / max(len(tr_losses), 1))
            lr_now = float(opt.param_groups[1]["lr"])

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_rot_deg": rot_deg,
                "val_rot_median_deg": rot_med_deg,
                "val_rot_p90_deg": rot_p90_deg,
                "val_pos_mm": pos_mm,
                "val_w_err": vel_err_v,
                "z_std": z_std,
                "lr": lr_now,
            }
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()
            last_metrics = row
            if tb_writer is not None:
                tb_writer.add_scalar("pretrain/train_loss", train_loss, epoch)
                tb_writer.add_scalar("pretrain/val_rot_deg", rot_deg, epoch)
                tb_writer.add_scalar("pretrain/val_rot_median_deg", rot_med_deg, epoch)
                tb_writer.add_scalar("pretrain/val_rot_p90_deg", rot_p90_deg, epoch)
                tb_writer.add_scalar("pretrain/val_pos_mm", pos_mm, epoch)
                tb_writer.add_scalar("pretrain/val_w_err", vel_err_v, epoch)
                tb_writer.add_scalar("pretrain/z_std", z_std, epoch)
                tb_writer.flush()
            print(
                f"[pretrain] ep {epoch:02d}/{args.epochs} | loss {train_loss:.4f} | "
                f"val_rot {rot_deg:.2f} deg (med {rot_med_deg:.2f}, p90 {rot_p90_deg:.2f}) | val_pos {pos_mm:.2f} mm | "
                f"val_w {vel_err_v:.3f} | z_std {z_std:.3f} | lr {lr_now:.1e}",
                flush=True,
            )

            if rot_deg < best_rot_deg:
                best_rot_deg = rot_deg
                torch.save(
                    {
                        "recipe": "revo3_d405_vis_encoder_pretrained",
                        "epoch": epoch,
                        "vis_encoder": {k: v.detach().cpu() for k, v in vis_encoder.state_dict().items()},
                        "pose_probe": {k: v.detach().cpu() for k, v in pose_probe.state_dict().items()},
                        "vel_probe": {k: v.detach().cpu() for k, v in vel_probe.state_dict().items()},
                        "d_z": int(args.d_z),
                        "backbone_type": bb_type,
                        "proj_type": str(args.vis_proj_type),
                        "img_hw": tuple(int(v) for v in img_hw),
                        "depth_mask_max_m": float(args.depth_mask_max_m),
                        "val_rot_deg": rot_deg,
                        "val_rot_median_deg": rot_med_deg,
                        "val_rot_p90_deg": rot_p90_deg,
                        "val_pos_mm": pos_mm,
                        "z_std": z_std,
                    },
                    best_ckpt_path,
                )
    finally:
        if tb_writer is not None:
            tb_writer.close()

    return {"ckpt": str(best_ckpt_path), "best_rot_deg": best_rot_deg, **last_metrics}


def _render_pose_overlay_frame(
    rgb_u8: Any,
    R_cube_hand: Any,
    pos_hand: Any,
    *,
    R_cam_hand: Any,
    t_cam_hand: Any,
    fovy_deg: float,
    hud_lines: list[str],
    tile_w: int = 320,
    tile_h: int = 240,
) -> Any:
    """Render side-by-side 640x240 frame:
    Left: depth-masked D405 RGB with projected 3D pose axes (+X red, +Y green, +Z blue).
    Right: solid Z-sorted 6-color virtual cube rotated by predicted SO(3) + HUD text.
    """
    import numpy as np
    from PIL import Image, ImageDraw

    left = Image.fromarray(rgb_u8).resize((tile_w, tile_h), resample=Image.Resampling.BILINEAR)
    draw_l = ImageDraw.Draw(left)

    right = Image.new("RGB", (tile_w, tile_h), (20, 22, 28))
    draw_r = ImageDraw.Draw(right)

    f = 0.5 * tile_h / math.tan(math.radians(fovy_deg) * 0.5)
    cx, cy = tile_w * 0.5, tile_h * 0.5

    # Transform predicted pose from left_hand_base_link -> D405 OpenCV optical frame (+Z forward, +Y down)
    R_cam_to_hand_T = R_cam_hand.T
    R_cube_cam = R_cam_to_hand_T @ R_cube_hand
    p_cam = R_cam_to_hand_T @ (pos_hand - t_cam_hand)
    if p_cam[2] < 0.06 or p_cam[2] > 0.60 or not np.isfinite(p_cam).all():
        p_cam_draw = np.array([0.0, 0.0, 0.19], dtype=np.float32)
    else:
        p_cam_draw = p_cam

    def _proj(pts_cam: np.ndarray) -> np.ndarray:
        z = np.clip(pts_cam[:, 2:3], 0.03, 10.0)
        u = f * (pts_cam[:, 0:1] / z) + cx
        v = f * (pts_cam[:, 1:2] / z) + cy
        return np.concatenate((u, v), axis=1)

    # Left panel: 3D RGB coordinate axes anchored at predicted cube position
    axis_len = 0.042
    pts_axes_l = np.vstack([p_cam_draw[None, :], p_cam_draw[None, :] + axis_len * R_cube_cam.T])
    uv_l = _proj(pts_axes_l)
    axis_colors = ((255, 70, 70), (70, 235, 90), (80, 150, 255))
    o_l = (float(uv_l[0, 0]), float(uv_l[0, 1]))
    for k, col in enumerate(axis_colors, start=1):
        draw_l.line([o_l, (float(uv_l[k, 0]), float(uv_l[k, 1]))], fill=col, width=3)

    # Right panel: painter's-algorithm Z-sorted 6-face colored cube (+X/-X/+Y/-Y/+Z/-Z matching arucocube)
    hs = 0.02835  # 56.7 mm / 2
    p_virt = np.array([0.0, 0.012, 0.175], dtype=np.float32)
    corners_obj = np.array(
        [
            [-hs, -hs, -hs], [+hs, -hs, -hs], [+hs, +hs, -hs], [-hs, +hs, -hs],
            [-hs, -hs, +hs], [+hs, -hs, +hs], [+hs, +hs, +hs], [-hs, +hs, +hs],
        ],
        dtype=np.float32,
    )
    corners_cam = (corners_obj @ R_cube_cam.T) + p_virt[None, :]
    uv_r = _proj(corners_cam)
    faces = [
        ((1, 2, 6, 5), (170, 70, 220)),   # +X purple
        ((0, 4, 7, 3), (50, 110, 240)),   # -X blue
        ((2, 3, 7, 6), (230, 65, 65)),    # +Y red
        ((0, 1, 5, 4), (60, 210, 225)),   # -Y cyan
        ((4, 5, 6, 7), (65, 200, 95)),    # +Z green
        ((0, 3, 2, 1), (75, 75, 85)),     # -Z dark slate
    ]
    face_depths = [(float(corners_cam[list(idx), 2].mean()), idx, col) for idx, col in faces]
    face_depths.sort(key=lambda item: item[0], reverse=True)
    for _depth, idx, col in face_depths:
        poly = [(float(uv_r[v, 0]), float(uv_r[v, 1])) for v in idx]
        draw_r.polygon(poly, fill=col, outline=(240, 240, 240))

    # Draw axes also in virtual view + HUD telemetry
    pts_axes_r = np.vstack([p_virt[None, :], p_virt[None, :] + axis_len * R_cube_cam.T])
    uv_ar = _proj(pts_axes_r)
    o_r = (float(uv_ar[0, 0]), float(uv_ar[0, 1]))
    for k, col in enumerate(axis_colors, start=1):
        draw_r.line([o_r, (float(uv_ar[k, 0]), float(uv_ar[k, 1]))], fill=col, width=3)

    draw_l.text((6, 6), "D405 Masked + 3D Pose", fill=(235, 240, 245))
    for i, line in enumerate(hud_lines):
        draw_r.text((8, 6 + i * 14), line, fill=(225, 235, 245))

    canvas = Image.new("RGB", (tile_w * 2, tile_h))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (tile_w, 0))
    return np.asarray(canvas, dtype=np.uint8)


def run_check_real(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate pretrained E_vis + PoseProbe temporal stability, 5x5 depth hole closing,
    and optional side-by-side 3D pose MP4 overlay on real D405 frames.
    """
    import imageio.v2 as iio
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F

    from so3_rgb_task import (
        D405_FOVY_DEG,
        D405_NOMINAL_OPT_QUAT_WXYZ,
        D405_NOMINAL_POS,
        apply_depth_foreground_mask,
        geodesic_error_rot6d,
        quat_to_matrix,
        rot6d_to_matrix,
    )
    from vis_networks import PoseProbe, VisualEncoder

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    img_hw = tuple(int(v) for v in ckpt["img_hw"])
    dev = args.device

    vis_enc = VisualEncoder(
        d_z=int(ckpt["d_z"]),
        proj_type=str(ckpt["proj_type"]),
        img_hw=img_hw,
        backbone_type=str(ckpt.get("backbone_type", "conv4")),
    ).to(dev).eval()
    vis_enc.load_full_encoder(args.ckpt)
    pose_probe = PoseProbe(d_z=int(ckpt["d_z"]), out_dim=9).to(dev).eval()
    pose_probe.load_state_dict(ckpt["pose_probe"], strict=True)

    inp = Path(args.input)
    frames_np: list[np.ndarray] = []
    frame_stems: list[str] = []
    if inp.is_dir():
        files = sorted([p for p in inp.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")])[: args.max_frames]
        depth_files = None
        if args.depth_dir is not None:
            depth_files = sorted([p for p in Path(args.depth_dir).iterdir() if p.suffix.lower() == ".png"])[: len(files)]
        for idx, fp in enumerate(files):
            arr = np.asarray(Image.open(fp).convert("RGB"), dtype=np.float32) / 255.0
            if depth_files is not None and idx < len(depth_files):
                d_mm = np.asarray(Image.open(depth_files[idx]), dtype=np.float32)
                d_t = torch.from_numpy(d_mm / 1000.0).unsqueeze(0).unsqueeze(0)
                fg = apply_depth_foreground_mask(
                    d_t,
                    min_m=float(getattr(args, "depth_mask_min_m", 0.04)),
                    max_m=float(args.depth_mask_max_m),
                    close_kernel=int(getattr(args, "depth_close_kernel", 5)),
                )
                arr = arr * fg.squeeze(0).squeeze(0).numpy()[..., None]
            frames_np.append(arr)
            frame_stems.append(fp.stem)
    elif inp.is_file():
        reader = iio.get_reader(str(inp))
        try:
            for idx, frame in enumerate(reader):
                if idx >= args.max_frames:
                    break
                frames_np.append(np.asarray(frame, dtype=np.float32)[..., :3] / 255.0)
                frame_stems.append(f"{idx:06d}")
        finally:
            reader.close()
    else:
        raise FileNotFoundError(f"Input path not found: {inp}")

    if len(frames_np) < 2:
        raise RuntimeError(f"Need at least 2 frames in {inp}, got {len(frames_np)}")

    zs, r6s, poss = [], [], []
    with torch.no_grad():
        for i0 in range(0, len(frames_np), 64):
            batch = torch.from_numpy(np.stack(frames_np[i0 : i0 + 64])).permute(0, 3, 1, 2).to(dev)
            if (batch.shape[-2], batch.shape[-1]) != img_hw:
                batch = F.interpolate(batch, size=img_hw, mode="bilinear", align_corners=False)
            z = vis_enc(batch)
            p = pose_probe(z)
            zs.append(z.cpu())
            r6s.append(p[:, :6].cpu())
            poss.append(p[:, 6:9].cpu())

    z_all = torch.cat(zs, dim=0)
    r6_all = torch.cat(r6s, dim=0)
    pos_all = torch.cat(poss, dim=0)

    c0, c1 = r6_all[:, :3], r6_all[:, 3:6]
    ortho_gap = float((c0 * c1).sum(dim=-1).abs().mean().item())
    step_jit = geodesic_error_rot6d(r6_all[:-1], r6_all[1:]) * (180.0 / math.pi)
    jitter_deg = float(step_jit.mean().item())
    pos_jitter_mm = float(((pos_all[1:] - pos_all[:-1]).norm(dim=-1) * 1000.0).mean().item())
    z_std = float(z_all.std(dim=0).mean().item())

    R_cam_hand = quat_to_matrix(torch.tensor(D405_NOMINAL_OPT_QUAT_WXYZ, dtype=torch.float32)).numpy()
    t_cam_hand = np.asarray(D405_NOMINAL_POS, dtype=np.float32)

    gt_rot_errs: list[float] = []
    gt_pos_errs_mm: list[float] = []
    fp_pose_dir = getattr(args, "fp_pose_dir", None)
    if fp_pose_dir is not None:
        from so3_rgb_task import matrix_to_rot6d

        fp_dir = Path(fp_pose_dir)
        half_m = float(getattr(args, "cube_side_mm", 56.7)) * 0.5e-3
        corner_to_center = np.array([half_m, half_m, half_m], dtype=np.float32)
        gt_R_list, gt_pos_list, valid_gt = [], [], []
        for stem in frame_stems:
            fp_txt = fp_dir / f"{stem}.txt"
            if not fp_txt.exists():
                continue
            T_co = np.loadtxt(fp_txt, dtype=np.float32)
            R_co = T_co[:3, :3]
            t_co_center = T_co[:3, 3] + R_co @ corner_to_center
            gt_R_list.append(R_cam_hand @ R_co)
            gt_pos_list.append(t_cam_hand + R_cam_hand @ t_co_center)
            valid_gt.append(frame_stems.index(stem))
        if gt_R_list:
            gt_R_t = torch.from_numpy(np.stack(gt_R_list))
            gt_p_t = torch.from_numpy(np.stack(gt_pos_list))
            idx_t = torch.tensor(valid_gt, dtype=torch.long)
            per_rot = (geodesic_error_rot6d(r6_all[idx_t], matrix_to_rot6d(gt_R_t)) * (180.0 / math.pi)).tolist()
            per_pos = ((pos_all[idx_t] - gt_p_t).norm(dim=-1) * 1000.0).tolist()
            rot_map = dict(zip(valid_gt, per_rot))
            pos_map = dict(zip(valid_gt, per_pos))
            gt_rot_errs = [rot_map.get(i, float("nan")) for i in range(len(frames_np))]
            gt_pos_errs_mm = [pos_map.get(i, float("nan")) for i in range(len(frames_np))]

    out_video = getattr(args, "out_video", None)
    if out_video is not None:
        out_vid_path = Path(out_video)
        out_vid_path.parent.mkdir(parents=True, exist_ok=True)
        R_all_np = rot6d_to_matrix(r6_all).numpy()
        pos_np = pos_all.numpy()

        writer = iio.get_writer(str(out_vid_path), fps=int(getattr(args, "fps", 20)), codec="libx264")
        try:
            for idx, arr in enumerate(frames_np):
                jit_i = 0.0 if idx == 0 else float(step_jit[idx - 1].item())
                rgb_u8 = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
                p_mm = pos_np[idx] * 1000.0
                hud = [
                    f"frame {idx:04d}/{len(frames_np):04d} | z_std {z_std:.3f}",
                    f"step_jit {jit_i:.2f} deg (mean {jitter_deg:.2f})",
                    f"pos_hat ({p_mm[0]:.1f}, {p_mm[1]:.1f}, {p_mm[2]:.1f}) mm",
                ]
                if gt_rot_errs and not math.isnan(gt_rot_errs[idx]):
                    hud.append(f"FP GT err: rot {gt_rot_errs[idx]:.2f} deg | pos {gt_pos_errs_mm[idx]:.1f} mm")
                ov = _render_pose_overlay_frame(
                    rgb_u8,
                    R_all_np[idx],
                    pos_np[idx],
                    R_cam_hand=R_cam_hand,
                    t_cam_hand=t_cam_hand,
                    fovy_deg=D405_FOVY_DEG,
                    hud_lines=hud,
                )
                writer.append_data(ov)
        finally:
            writer.close()

    summary: dict[str, Any] = {
        "n_frames": int(len(frames_np)),
        "z_std": z_std,
        "frame_rot_jitter_deg": jitter_deg,
        "frame_pos_jitter_mm": pos_jitter_mm,
        "rot6d_ortho_gap": ortho_gap,
        "out_video": str(out_video) if out_video is not None else None,
    }
    valid_rots = [v for v in gt_rot_errs if not math.isnan(v)]
    valid_poss = [v for v in gt_pos_errs_mm if not math.isnan(v)]
    if valid_rots:
        arr_r = np.asarray(valid_rots, dtype=np.float64)
        arr_p = np.asarray(valid_poss, dtype=np.float64)
        summary["gt_rot_err_deg"] = float(arr_r.mean())
        summary["gt_rot_median_deg"] = float(np.median(arr_r))
        summary["gt_rot_p90_deg"] = float(np.percentile(arr_r, 90))
        summary["gt_rot_max_deg"] = float(arr_r.max())
        summary["gt_pos_err_mm"] = float(arr_p.mean())
        summary["gt_pos_median_mm"] = float(np.median(arr_p))
        if fp_pose_dir is not None and len(gt_R_list) >= 2:
            R_pred_seq = rot6d_to_matrix(r6_all[idx_t])
            R_gt_seq = gt_R_t
            rel_pred = R_pred_seq[0:1].transpose(-2, -1) @ R_pred_seq
            rel_gt = R_gt_seq[0:1].transpose(-2, -1) @ R_gt_seq
            rel_err = geodesic_error_rot6d(matrix_to_rot6d(rel_pred), matrix_to_rot6d(rel_gt)) * (180.0 / math.pi)
            summary["rel_rot_tracking_err_deg"] = float(rel_err.mean().item())
            summary["rel_rot_tracking_max_deg"] = float(rel_err.max().item())
    print(f"[check-real] {json.dumps(summary)}", flush=True)
    if args.out_json is not None:
        Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    ap = build_arg_parser()
    args = ap.parse_args()
    if str(args.device).startswith("cuda"):
        from portable import select_gpu

        g = pick_idle_gpu(args.gpu)
        select_gpu(g)
        args.gpu = g
    if args.cmd == "train":
        res = run_pretrain(args)
        print(f"[pretrain] done -> {res}", flush=True)
    else:
        run_check_real(args)


if __name__ == "__main__":
    main()
