"""Offline 4-Channel [RGB, DeltaD] Multi-Object Visual Encoder Pretraining
(GoalDex Continuous Contrastive Alignment + Directed Palm-Frame RelRotProbe + ShapeProbe + VelProbe)
and Zero-Shot Real-D405 Relative Rotation Diagnostic (`check-real`).

All objects use fixed palm-center reference depth `d_palm` (never foreground median `d_med`)
and in-domain open-palm goal images `I_goal` rendered via `OpenPalmGoalEnv`.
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

import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ROOT = HERE.parents[2]
for _p in (
    str(HERE),
    str(PARENT),
    str(ROOT / "experiments" / "so3_optb_supermimic"),
    str(ROOT / "experiments" / "yaw_active_v9"),
    str(ROOT / "experiments" / "yaw_upstream_v10" / "upstream_src"),
    str(ROOT / "dexterity"),
    str(ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pure_yaw_dr import PURE_YAW_DR_DEFAULTS
from train_so3_rgb_supermimic import pick_idle_gpu


def build_arg_parser() -> argparse.ArgumentParser:
    from so3_rgb_task import (
        D405_FOVY_DEG,
        DEFAULT_CALIBRATION,
        DEFAULT_CALIBRATION_MULTIBOOT,
        DEFAULT_PLANT_ARCHIVE,
        DEFAULT_PLANT_PARAM_DIR,
    )
    from multiobj.multiobj_env import DEFAULT_MULTIOBJ_HW, NOMINAL_D_PALM_M

    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train", help="Offline pretrain 4ch E_vis across 24 train + 6 OOD objects")
    p_tr.add_argument("--out", type=Path, default=PARENT / "runs" / "multiobj_pretrain")
    p_tr.add_argument("--gpu", default="auto")
    p_tr.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--envs", type=int, default=256)
    p_tr.add_argument("--steps", type=int, default=280)
    p_tr.add_argument("--ood-envs", type=int, default=48)
    p_tr.add_argument("--ood-steps", type=int, default=64)
    p_tr.add_argument("--epochs", type=int, default=50)
    p_tr.add_argument("--batch-size", type=int, default=512)
    p_tr.add_argument("--lr", type=float, default=1.0e-3)
    p_tr.add_argument("--d-z", type=int, choices=(128, 192), default=128)
    p_tr.add_argument("--rel-hidden", type=int, default=384)
    p_tr.add_argument("--img-height", type=int, default=DEFAULT_MULTIOBJ_HW[0])
    p_tr.add_argument("--img-width", type=int, default=DEFAULT_MULTIOBJ_HW[1])
    p_tr.add_argument("--d405-fovy", type=float, default=D405_FOVY_DEG)
    p_tr.add_argument("--d405-pos-jitter-mm", type=float, default=8.0)
    p_tr.add_argument("--d405-rot-jitter-deg", type=float, default=3.5)
    p_tr.add_argument("--depth-mask-max-m", type=float, default=0.25)
    p_tr.add_argument("--untextured-prob", type=float, default=0.0)
    p_tr.add_argument("--alpha", type=float, default=1.0)
    p_tr.add_argument("--w-cont", type=float, default=4.0)
    p_tr.add_argument("--tb", action=argparse.BooleanOptionalAction, default=True)
    p_tr.add_argument("--smoke", action="store_true")
    p_tr.add_argument("--plant-archive", type=Path, default=DEFAULT_PLANT_ARCHIVE)
    p_tr.add_argument("--plant-parameter-dir", type=Path, default=DEFAULT_PLANT_PARAM_DIR)
    p_tr.add_argument("--hardware-calibration", type=Path, default=DEFAULT_CALIBRATION)
    p_tr.add_argument("--hardware-calibration-multiboot", type=Path, default=DEFAULT_CALIBRATION_MULTIBOOT)

    p_chk = sub.add_parser("check-real", help="Zero-shot RelRotProbe check on real D405 RGB-D dataset")
    p_chk.add_argument("--ckpt", type=Path, required=True)
    p_chk.add_argument("--input", type=Path, required=True, help="Directory of RGB PNGs")
    p_chk.add_argument("--depth-dir", type=Path, required=True, help="Directory of 16-bit depth PNGs (mm)")
    p_chk.add_argument("--fp-pose-dir", type=Path, default=None, help="Optional FoundationPose ob_in_cam/*.txt dir")
    p_chk.add_argument("--d-palm-m", type=float, default=NOMINAL_D_PALM_M)
    p_chk.add_argument("--max-frames", type=int, default=800)
    p_chk.add_argument("--gpu", default="auto")
    p_chk.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    p_chk.add_argument("--out-json", type=Path, default=None)
    return ap


def _collect_split_dataset(
    env_args_template: argparse.Namespace,
    *,
    split: str,
    N: int,
    T: int,
    img_hw: tuple[int, int],
    dev: str,
    seed: int,
    untextured_prob: float,
) -> dict[str, torch.Tensor]:
    import torch
    import torch.nn.functional as F
    from in_hand_rotation_mjlab.world_model import record as R
    from so3_rgb_task import quat_mul, quat_to_matrix, state_quat_to_rot6d, state_slices_rot6d
    from multiobj.multiobj_env import OpenPalmGoalEnv, build_multiobj_rgb_env, read_d405_rgbd_4ch
    from multiobj.object_pool import OBJ_XI_DIM

    H, W = img_hw
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"mobj_pretrain_{split}_"))
    try:
        ns = argparse.Namespace(**vars(env_args_template))
        ns.envs = N
        ns.seed = seed

        obs_rgb_u8 = torch.zeros((T, N, 3, H, W), dtype=torch.uint8, device="cpu")
        obs_dd_i8 = torch.zeros((T, N, 1, H, W), dtype=torch.int8, device="cpu")
        goal_rgb_u8 = torch.zeros((T, N, 3, H, W), dtype=torch.uint8, device="cpu")
        goal_dd_i8 = torch.zeros((T, N, 1, H, W), dtype=torch.int8, device="cpu")
        r_cur_all = torch.zeros((T, N, 3, 3), dtype=torch.float32, device="cpu")
        r_goal_all = torch.zeros((T, N, 3, 3), dtype=torch.float32, device="cpu")
        p_palm_all = torch.zeros((T, N, 3), dtype=torch.float32, device="cpu")
        vel_vw_all = torch.zeros((T, N, 6), dtype=torch.float32, device="cpu")
        bbox_all = torch.zeros((T, N, 3), dtype=torch.float32, device="cpu")
        sym_all = torch.zeros((T, N), dtype=torch.long, device="cpu")
        obj_id_all = torch.zeros((T, N), dtype=torch.long, device="cpu")
        valid_pair = torch.zeros((T - 1, N), dtype=torch.bool, device="cpu")
        in_hand_mask = torch.zeros((T, N), dtype=torch.bool, device="cpu")

        with ExitStack() as stack:
            env, wenv, L, rec, _hw, _dig, _ext, mobj_rand, cam_id = build_multiobj_rgb_env(
                ns,
                tmp_dir,
                stack,
                device=dev,
                split=split,
                grouped_per_env=True,
                untextured_prob=untextured_prob,
            )
            goal_env = OpenPalmGoalEnv(ns, tmp_dir, stack, batch_worlds=min(64, N), device=dev)
            sl = state_slices_rot6d(L.nj)
            cube = env.scene["cube"]
            anchor_pos = cube.data.root_link_pos_w.clone()
            open_palm_env = (torch.arange(N, device=dev) < max(1, N // 5)).unsqueeze(-1)
            phase_offsets = torch.rand((N, L.nj), device=dev) * (2.0 * math.pi)
            freq_scale = torch.linspace(0.7, 1.5, L.nj, device=dev).unsqueeze(0)

            print(
                f"[multiobj_pretrain] collecting split={split!r}: {T}x{N}={T*N} frames ({H}x{W})",
                flush=True,
            )
            for t in range(T):
                teleported = False
                if t > 0 and t % 32 == 0:
                    wenv.reset()
                    rec.clear()
                    anchor_pos = cube.data.root_link_pos_w.clone()
                    teleported = True
                if t > 0 and t % 8 == 0:
                    jitter_xyz = torch.stack(
                        (
                            (torch.rand(N, device=dev) * 2.0 - 1.0) * 0.026,
                            (torch.rand(N, device=dev) * 2.0 - 1.0) * 0.026,
                            -0.018 + torch.rand(N, device=dev) * 0.042,
                        ),
                        dim=-1,
                    )
                    rand_q = F.normalize(torch.randn(N, 4, device=dev), dim=-1)
                    cube.write_root_link_pose_to_sim(torch.cat((anchor_pos + jitter_xyz, rand_q), dim=-1))
                    cube.write_root_link_velocity_to_sim(
                        torch.cat((torch.zeros(N, 3, device=dev), torch.randn(N, 3, device=dev) * 1.4), dim=-1)
                    )
                    teleported = True

                sweep_act = 0.65 * torch.sin(0.28 * t * freq_scale + phase_offsets) + 0.35 * torch.randn(N, L.nj, device=dev)
                calm_act = 0.12 * torch.randn(N, L.nj, device=dev)
                act = torch.where(open_palm_env, calm_act, sweep_act).clamp(-1.0, 1.0)
                _obs, _rew, dones, _ex = wenv.step(act)

                s_raw = R.read_state(env, L)
                s_r6 = state_quat_to_rot6d(s_raw, nj=L.nj)
                q_cur_hand = F.normalize(s_raw[:, 3 * L.nj + 3 : 3 * L.nj + 7], dim=-1)
                # Read live palm-frame object pose
                from multiobj.object_pool import align_with_symmetry  # noqa: F401
                from so3_rgb_task import rot6d_to_matrix

                R_cur_hand = rot6d_to_matrix(s_r6[:, sl.or6])
                p_cur_hand = s_r6[:, sl.oq]
                vw_hand = torch.cat((s_r6[:, sl.ov], s_r6[:, sl.ow]), dim=-1)

                # Read 4ch observation frame
                rgbd_chunks = []
                for s0 in range(0, N, 256):
                    s1 = min(s0 + 256, N)
                    rgbd_chunks.append(
                        read_d405_rgbd_4ch(
                            env, L, cam_id, out_hw=img_hw, depth_mask_max_m=float(ns.depth_mask_max_m), slice_bounds=(s0, s1)
                        )
                    )
                rgbd_t = torch.cat(rgbd_chunks, dim=0)

                # Sample in-domain open-palm goal orientation: 50% Haar SO(3) + 50% near-goal [0..60 deg] (with 15% near-zero [0..10 deg])
                q_unif = F.normalize(torch.randn(N, 4, device=dev), dim=-1)
                axis = F.normalize(torch.randn(N, 3, device=dev), dim=-1, eps=1e-8)
                u_ang = torch.rand(N, device=dev)
                angle = torch.where(u_ang < 0.15, (u_ang / 0.15) * math.radians(10.0), ((u_ang - 0.15) / 0.85) * math.radians(60.0))
                half = 0.5 * angle
                dq = torch.cat((torch.cos(half).unsqueeze(-1), axis * torch.sin(half).unsqueeze(-1)), dim=-1)
                q_near = F.normalize(quat_mul(dq, q_cur_hand), dim=-1)
                use_near = (torch.rand(N, device=dev) < 0.5).unsqueeze(-1)
                q_goal_hand = torch.where(use_near, q_near, q_unif)
                cam_pos_b = env.sim.model.cam_pos[:, cam_id].clone()
                cam_quat_b = env.sim.model.cam_quat[:, cam_id].clone()
                rgbd_goal_t = goal_env.render_goal_rgbd(
                    mobj_rand.obj_idx,
                    mobj_rand.mat_idx,
                    q_goal_hand,
                    cam_pos_b,
                    cam_quat_b,
                    training=False,
                    out_hw=img_hw,
                )
                R_goal_hand = quat_to_matrix(q_goal_hand)

                obs_rgb_u8[t] = (rgbd_t[:, :3].clamp(0, 1) * 255.0).round().to(torch.uint8).cpu()
                obs_dd_i8[t] = (rgbd_t[:, 3:4].clamp(-1, 1) * 127.0).round().to(torch.int8).cpu()
                goal_rgb_u8[t] = (rgbd_goal_t[:, :3].clamp(0, 1) * 255.0).round().to(torch.uint8).cpu()
                goal_dd_i8[t] = (rgbd_goal_t[:, 3:4].clamp(-1, 1) * 127.0).round().to(torch.int8).cpu()

                r_cur_all[t] = R_cur_hand.cpu()
                r_goal_all[t] = R_goal_hand.cpu()
                p_palm_all[t] = p_cur_hand.cpu()
                vel_vw_all[t] = vw_hand.cpu()
                bbox_all[t] = mobj_rand.obj_xi[:, :3].cpu()
                sym_all[t] = mobj_rand.sym_id.cpu()
                obj_id_all[t] = mobj_rand.obj_idx.cpu()

                in_hand_cur = ((cube.data.root_link_pos_w - anchor_pos).norm(dim=-1) < 0.09).cpu()
                in_hand_mask[t] = in_hand_cur
                if t > 0 and not teleported:
                    same_obj = (obj_id_all[t] == obj_id_all[t - 1])
                    valid_pair[t - 1] = (~dones.bool().cpu()) & in_hand_mask[t - 1] & in_hand_cur & same_obj
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "obs_rgb_u8": obs_rgb_u8,
        "obs_dd_i8": obs_dd_i8,
        "goal_rgb_u8": goal_rgb_u8,
        "goal_dd_i8": goal_dd_i8,
        "r_cur": r_cur_all,
        "r_goal": r_goal_all,
        "p_palm": p_palm_all,
        "vel_vw": vel_vw_all,
        "bbox": bbox_all,
        "sym_id": sym_all,
        "valid_pair": valid_pair,
    }


def _decode_4ch(rgb_u8: torch.Tensor, dd_i8: torch.Tensor, dev: str) -> torch.Tensor:
    target_dev = torch.device(dev)
    rgb_src = rgb_u8 if rgb_u8.device == target_dev else rgb_u8.to(target_dev, non_blocking=True)
    dd_src = dd_i8 if dd_i8.device == target_dev else dd_i8.to(target_dev, non_blocking=True)
    rgb = rgb_src.float().div_(255.0)
    dd = dd_src.float().div_(127.0)
    return torch.cat((rgb, dd), dim=1)


def _augment_4ch_triplet(
    aug: Any,
    im_prev: torch.Tensor,
    im_cur: torch.Tensor,
    im_goal: torch.Tensor,
    *,
    dd_noise_std: float = 0.025,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = im_cur.shape[0]
    dev = im_cur.device
    aug._ep = aug._sample_params(B, dev, torch.float32)
    aug.num_envs = B
    try:
        rgb_p = aug(im_prev[:, :3], training=True)
        rgb_c = aug(im_cur[:, :3], training=True)
        rgb_g = aug(im_goal[:, :3], training=True)
    finally:
        aug.num_envs = None
        aug._ep = None

    def _noisy_dd(dd: torch.Tensor) -> torch.Tensor:
        fg = dd.abs() > 1e-4
        if dd_noise_std > 0.0:
            dd = (dd + torch.randn_like(dd) * dd_noise_std) * fg.to(dd.dtype)
        return dd.clamp(-1.0, 1.0)

    return (
        torch.cat((rgb_p, _noisy_dd(im_prev[:, 3:4])), dim=1),
        torch.cat((rgb_c, _noisy_dd(im_cur[:, 3:4])), dim=1),
        torch.cat((rgb_g, _noisy_dd(im_goal[:, 3:4])), dim=1),
    )


def run_pretrain(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import warp as wp
    from so3_rgb_task import D405PhotometricAugmenter
    from multiobj.multiobj_env import DELTA_D_SCALE_M, NOMINAL_D_PALM_M
    from multiobj.multiobj_networks import (
        RelRotProbe,
        ShapeProbe,
        VelProbe,
        VisualEncoder4Ch,
        compute_multiobj_pretrain_loss,
    )

    if args.smoke:
        args.envs = min(args.envs, 16)
        args.steps = min(args.steps, 12)
        args.ood_envs = min(args.ood_envs, 12)
        args.ood_steps = min(args.ood_steps, 10)
        args.epochs = min(args.epochs, 4)
        args.batch_size = min(args.batch_size, 32)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dev = args.device
    torch.manual_seed(args.seed)
    wp.config.kernel_cache_dir = os.environ.get("WARP_CACHE_PATH", "/tmp/warp_cache")
    wp.set_device(dev)

    img_hw = (int(args.img_height), int(args.img_width))
    env_template = argparse.Namespace(
        envs=int(args.envs),
        seed=int(args.seed),
        img_height=img_hw[0],
        img_width=img_hw[1],
        d405_fovy=float(args.d405_fovy),
        depth_mask_max_m=float(args.depth_mask_max_m),
        d405_pos_jitter_mm=float(args.d405_pos_jitter_mm),
        d405_rot_jitter_deg=float(args.d405_rot_jitter_deg),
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

    tr_data = _collect_split_dataset(
        env_template,
        split="train",
        N=int(args.envs),
        T=int(args.steps),
        img_hw=img_hw,
        dev=dev,
        seed=int(args.seed),
        untextured_prob=float(args.untextured_prob),
    )
    ood_data = _collect_split_dataset(
        env_template,
        split="ood",
        N=int(args.ood_envs),
        T=int(args.ood_steps),
        img_hw=img_hw,
        dev=dev,
        seed=int(args.seed) + 999,
        untextured_prob=0.0,
    )

    tr_idx = tr_data["valid_pair"].nonzero(as_tuple=False)
    ood_idx = ood_data["valid_pair"].nonzero(as_tuple=False)
    print(f"[multiobj_pretrain] train_pairs={len(tr_idx)}, ood_pairs={len(ood_idx)}", flush=True)

    if str(dev).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            for d_split in (tr_data, ood_data):
                for key, val in list(d_split.items()):
                    if isinstance(val, torch.Tensor):
                        d_split[key] = val.to(dev)
            tr_idx = tr_idx.to(dev)
            ood_idx = ood_idx.to(dev)
            print("[multiobj_pretrain] cached uint8/int8 datasets resident on GPU", flush=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            for d_split in (tr_data, ood_data):
                for key, val in list(d_split.items()):
                    if isinstance(val, torch.Tensor):
                        d_split[key] = val.cpu()
            tr_idx = tr_idx.cpu()
            ood_idx = ood_idx.cpu()
            print("[multiobj_pretrain] GPU dataset cache OOM, falling back to CPU streaming", flush=True)

    vis_encoder = VisualEncoder4Ch(d_z=int(args.d_z), img_hw=img_hw).to(dev)
    rel_probe = RelRotProbe(d_z=int(args.d_z), hidden=int(args.rel_hidden)).to(dev)
    shape_probe = ShapeProbe(d_z=int(args.d_z), hidden=256).to(dev)
    vel_probe = VelProbe(d_z=int(args.d_z), hidden=192).to(dev)
    aug = D405PhotometricAugmenter(enabled=True, hole_prob=0.40).to(dev)

    params = (
        list(vis_encoder.parameters())
        + list(rel_probe.parameters())
        + list(shape_probe.parameters())
        + list(vel_probe.parameters())
    )
    opt = torch.optim.AdamW(params, lr=float(args.lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(args.epochs)), eta_min=2e-5)

    best_score = float("inf")
    best_ood_rot = float("inf")
    ckpt_path = out / "multiobj_encoder_pretrained.pt"
    log_path = out / "pretrain_log.jsonl"
    tb_writer = None
    if bool(getattr(args, "tb", True)):
        from torch.utils.tensorboard import SummaryWriter

        tb_writer = SummaryWriter(log_dir=str(out / "tb"))

    use_bf16 = str(dev).startswith("cuda")
    last_metrics: dict[str, Any] = {}
    try:
      with log_path.open("w") as log_f:
        for epoch in range(1, int(args.epochs) + 1):
            vis_encoder.train()
            rel_probe.train()
            shape_probe.train()
            vel_probe.train()
            aug.bg_clutter_prob = min(0.80, 0.10 * max(0, epoch - 3))
            aug.hole_prob = 0.05 if epoch <= 3 else 0.35

            perm = tr_idx[torch.randperm(len(tr_idx), device=tr_idx.device)]
            tr_losses, tr_dot_corrs, tr_near_rots = [], [], []
            for i0 in range(0, len(perm), args.batch_size):
                mb = perm[i0 : i0 + args.batch_size]
                ts, es = mb[:, 0], mb[:, 1]
                im_p = _decode_4ch(tr_data["obs_rgb_u8"][ts, es], tr_data["obs_dd_i8"][ts, es], dev)
                im_c = _decode_4ch(tr_data["obs_rgb_u8"][ts + 1, es], tr_data["obs_dd_i8"][ts + 1, es], dev)
                im_g = _decode_4ch(tr_data["goal_rgb_u8"][ts + 1, es], tr_data["goal_dd_i8"][ts + 1, es], dev)
                im_p, im_c, im_g = _augment_4ch_triplet(aug, im_p, im_c, im_g)

                R_prev = tr_data["r_cur"][ts, es].to(dev)
                R_cur = tr_data["r_cur"][ts + 1, es].to(dev)
                R_goal = tr_data["r_goal"][ts + 1, es].to(dev)
                p_gt = tr_data["p_palm"][ts + 1, es].to(dev)
                bbox_gt = tr_data["bbox"][ts + 1, es].to(dev)
                vw = tr_data["vel_vw"][ts + 1, es].to(dev)
                sym_ids = tr_data["sym_id"][ts + 1, es].to(dev)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    loss, m_tr = compute_multiobj_pretrain_loss(
                        vis_encoder, rel_probe, shape_probe, vel_probe,
                        im_p, im_c, im_g,
                        R_cur, R_goal, p_gt, bbox_gt, vw[:, :3], vw[:, 3:6],
                        R_prev=R_prev, sym_ids=sym_ids, alpha=float(args.alpha), w_cont=float(args.w_cont),
                    )
                opt.zero_grad(set_to_none=True)
                loss.float().backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                tr_losses.append(float(loss.item()))
                tr_dot_corrs.append(m_tr["dot_corr"])
                tr_near_rots.append(m_tr["rel_rot_near_deg"])

            sched.step()

            # Held-out OOD Validation across 6 unseen objects
            vis_encoder.eval()
            rel_probe.eval()
            shape_probe.eval()
            vel_probe.eval()
            ood_m: dict[str, list[float]] = {
                "dot_corr": [], "rel_rot_near_deg": [], "temp_rot_deg": [], "rel_rot_deg": [],
                "pos_mm": [], "bbox_mm": [], "z_std": [], "l_tot": [],
            }
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                for i0 in range(0, len(ood_idx), args.batch_size):
                    mb = ood_idx[i0 : i0 + args.batch_size]
                    ts, es = mb[:, 0], mb[:, 1]
                    im_p = _decode_4ch(ood_data["obs_rgb_u8"][ts, es], ood_data["obs_dd_i8"][ts, es], dev)
                    im_c = _decode_4ch(ood_data["obs_rgb_u8"][ts + 1, es], ood_data["obs_dd_i8"][ts + 1, es], dev)
                    im_g = _decode_4ch(ood_data["goal_rgb_u8"][ts + 1, es], ood_data["goal_dd_i8"][ts + 1, es], dev)
                    R_prev = ood_data["r_cur"][ts, es].to(dev)
                    R_cur = ood_data["r_cur"][ts + 1, es].to(dev)
                    R_goal = ood_data["r_goal"][ts + 1, es].to(dev)
                    p_gt = ood_data["p_palm"][ts + 1, es].to(dev)
                    bbox_gt = ood_data["bbox"][ts + 1, es].to(dev)
                    vw = ood_data["vel_vw"][ts + 1, es].to(dev)
                    sym_ids = ood_data["sym_id"][ts + 1, es].to(dev)
                    _l, m = compute_multiobj_pretrain_loss(
                        vis_encoder, rel_probe, shape_probe, vel_probe,
                        im_p, im_c, im_g,
                        R_cur, R_goal, p_gt, bbox_gt, vw[:, :3], vw[:, 3:6],
                        R_prev=R_prev, sym_ids=sym_ids, alpha=float(args.alpha), w_cont=float(args.w_cont),
                    )
                    for k in ood_m:
                        ood_m[k].append(m[k])

            row = {
                "epoch": epoch,
                "train_loss": float(sum(tr_losses) / max(len(tr_losses), 1)),
                "tr_dot_corr": float(sum(tr_dot_corrs) / max(len(tr_dot_corrs), 1)),
                "tr_near_rot": float(sum(tr_near_rots) / max(len(tr_near_rots), 1)),
                "ood_dot_corr": float(sum(ood_m["dot_corr"]) / max(len(ood_m["dot_corr"]), 1)),
                "ood_rel_rot_near_deg": float(sum(ood_m["rel_rot_near_deg"]) / max(len(ood_m["rel_rot_near_deg"]), 1)),
                "ood_temp_rot_deg": float(sum(ood_m["temp_rot_deg"]) / max(len(ood_m["temp_rot_deg"]), 1)),
                "ood_rel_rot_deg": float(sum(ood_m["rel_rot_deg"]) / max(len(ood_m["rel_rot_deg"]), 1)),
                "ood_pos_mm": float(sum(ood_m["pos_mm"]) / max(len(ood_m["pos_mm"]), 1)),
                "ood_bbox_mm": float(sum(ood_m["bbox_mm"]) / max(len(ood_m["bbox_mm"]), 1)),
                "z_std": float(sum(ood_m["z_std"]) / max(len(ood_m["z_std"]), 1)),
                "lr": float(opt.param_groups[0]["lr"]),
            }
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()
            last_metrics = row
            if tb_writer is not None:
                for k_tb in ("train_loss", "tr_dot_corr", "tr_near_rot", "ood_dot_corr", "ood_rel_rot_near_deg", "ood_temp_rot_deg", "ood_rel_rot_deg", "ood_pos_mm", "ood_bbox_mm", "z_std"):
                    tb_writer.add_scalar(f"multiobj_pretrain/{k_tb}", row[k_tb], epoch)
                tb_writer.flush()
            print(
                f"[multiobj_pretrain] ep {epoch:02d}/{args.epochs} | loss {row['train_loss']:.3f} | "
                f"TR dot {row['tr_dot_corr']:.3f} near {row['tr_near_rot']:.1f}deg | "
                f"OOD dot {row['ood_dot_corr']:.3f} near {row['ood_rel_rot_near_deg']:.1f}deg "
                f"temp {row['ood_temp_rot_deg']:.1f}deg all {row['ood_rel_rot_deg']:.1f}deg "
                f"pos {row['ood_pos_mm']:.1f}mm bbox {row['ood_bbox_mm']:.1f}mm z_std {row['z_std']:.3f}",
                flush=True,
            )

            score = row["ood_rel_rot_near_deg"] - 25.0 * row["ood_dot_corr"]
            if row["ood_rel_rot_near_deg"] < best_ood_rot:
                best_ood_rot = row["ood_rel_rot_near_deg"]
            if score < best_score:
                best_score = score
                torch.save(
                    {
                        "recipe": "revo3_d405_multiobj_4ch_pretrained",
                        "epoch": epoch,
                        "vis_encoder": {k: v.detach().cpu() for k, v in vis_encoder.state_dict().items()},
                        "rel_rot_probe": {k: v.detach().cpu() for k, v in rel_probe.state_dict().items()},
                        "shape_probe": {k: v.detach().cpu() for k, v in shape_probe.state_dict().items()},
                        "vel_probe": {k: v.detach().cpu() for k, v in vel_probe.state_dict().items()},
                        "d_z": int(args.d_z),
                        "rel_hidden": int(args.rel_hidden),
                        "alpha": float(args.alpha),
                        "img_hw": tuple(int(v) for v in img_hw),
                        "d_palm_nominal_m": float(NOMINAL_D_PALM_M),
                        "delta_d_scale_m": float(DELTA_D_SCALE_M),
                        "depth_mask_max_m": float(args.depth_mask_max_m),
                        "ood_rel_rot_deg": row["ood_rel_rot_deg"],
                        "ood_rel_rot_near_deg": row["ood_rel_rot_near_deg"],
                        "ood_temp_rot_deg": row["ood_temp_rot_deg"],
                        "ood_dot_corr": row["ood_dot_corr"],
                        "ood_pos_mm": row["ood_pos_mm"],
                        "ood_bbox_mm": row["ood_bbox_mm"],
                        "z_std": row["z_std"],
                    },
                    ckpt_path,
                )
    finally:
        if tb_writer is not None:
            tb_writer.close()

    return {"ckpt": str(ckpt_path), "best_ood_rel_rot_deg": best_ood_rot, **last_metrics}


def run_check_real(args: argparse.Namespace) -> dict[str, Any]:
    """Zero-shot check on real D405 RGB-D dataset using frame 0 as goal image I_goal."""
    import numpy as np
    from PIL import Image
    import torch
    from so3_rgb_task import D405_NOMINAL_OPT_QUAT_WXYZ, geodesic_error_matrix, quat_to_matrix, rot6d_to_matrix
    from multiobj.multiobj_env import DELTA_D_SCALE_M, build_rgbd_4ch
    from multiobj.multiobj_networks import RelRotProbe, VisualEncoder4Ch, unit_vec

    dev = args.device
    payload = torch.load(Path(args.ckpt), map_location="cpu", weights_only=False)
    img_hw = tuple(int(v) for v in payload["img_hw"])
    d_z = int(payload["d_z"])
    vis_enc = VisualEncoder4Ch(d_z=d_z, img_hw=img_hw).to(dev).eval()
    vis_enc.load_state_dict(payload["vis_encoder"], strict=True)
    rel_probe = RelRotProbe(d_z=d_z, hidden=int(payload.get("rel_hidden", 256))).to(dev).eval()
    rel_probe.load_state_dict(payload["rel_rot_probe"], strict=True)

    rgb_files = sorted([p for p in Path(args.input).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
    dep_files = sorted([p for p in Path(args.depth_dir).iterdir() if p.suffix.lower() == ".png"])
    n = min(len(rgb_files), len(dep_files), int(args.max_frames))
    rgb_files, dep_files = rgb_files[:n], dep_files[:n]
    d_palm = float(args.d_palm_m)

    rgbd_list = []
    for rf, df in zip(rgb_files, dep_files, strict=True):
        with Image.open(rf) as ir:
            rgb_arr = np.asarray(ir.convert("RGB"), dtype=np.float32) / 255.0
        with Image.open(df) as idp:
            dep_m = np.asarray(idp, dtype=np.float32) * 1e-3
        rgb_t = torch.from_numpy(rgb_arr).permute(2, 0, 1).unsqueeze(0).to(dev)
        dep_t = torch.from_numpy(dep_m).unsqueeze(0).unsqueeze(0).to(dev)
        rgbd_list.append(
            build_rgbd_4ch(rgb_t, dep_t, d_palm, out_hw=img_hw, delta_d_scale_m=float(payload.get("delta_d_scale_m", DELTA_D_SCALE_M)), training=False)
        )
    rgbd = torch.cat(rgbd_list, dim=0)

    with torch.no_grad():
        z_u = torch.cat([unit_vec(vis_enc(rgbd[i : i + 128])) for i in range(0, n, 128)], dim=0)
        z_goal_u = z_u[0:1].expand(n, -1)
        pred_rel_r6 = rel_probe(z_u, z_goal_u)
        R_pred_rel = rot6d_to_matrix(pred_rel_r6)

    out: dict[str, Any] = {"num_frames": n}
    if args.fp_pose_dir is not None and Path(args.fp_pose_dir).exists():
        R_fp_list = []
        valid_idx = []
        for idx, rf in enumerate(rgb_files):
            fp_txt = Path(args.fp_pose_dir) / f"{rf.stem}.txt"
            if not fp_txt.exists():
                continue
            mat = np.loadtxt(fp_txt, dtype=np.float32).reshape(4, 4)
            R_fp_list.append(torch.from_numpy(mat[:3, :3]))
            valid_idx.append(idx)
        if len(valid_idx) >= 2:
            R_fp = torch.stack(R_fp_list, dim=0).to(dev)
            R_ho = quat_to_matrix(torch.tensor(D405_NOMINAL_OPT_QUAT_WXYZ, device=dev, dtype=torch.float32))
            R_hand_fp = torch.einsum("ij,bjk->bik", R_ho, R_fp)
            R_gt_rel = R_hand_fp[0:1] @ R_hand_fp.transpose(-2, -1)
            err_deg = geodesic_error_matrix(R_pred_rel[valid_idx], R_gt_rel) * (180.0 / math.pi)
            out["gt_rel_rot_err_deg"] = float(err_deg.mean().item())
            out["gt_rel_rot_median_deg"] = float(err_deg.median().item())
            out["gt_rel_rot_p90_deg"] = float(torch.quantile(err_deg, 0.90).item())
            print(
                f"[multiobj check-real] N={len(valid_idx)} frames vs FoundationPose (ref=frame0): "
                f"mean={out['gt_rel_rot_err_deg']:.2f} deg, med={out['gt_rel_rot_median_deg']:.2f} deg, "
                f"p90={out['gt_rel_rot_p90_deg']:.2f} deg",
                flush=True,
            )
    if args.out_json is not None:
        Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n")
    return out


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.device.startswith("cuda"):
        from portable import select_gpu

        gpu_idx = pick_idle_gpu(args.gpu)
        select_gpu(gpu_idx)
        args.gpu = gpu_idx
    if args.cmd == "train":
        res = run_pretrain(args)
    else:
        res = run_check_real(args)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
