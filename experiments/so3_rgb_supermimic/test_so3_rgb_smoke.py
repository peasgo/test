"""Mandatory 4 automated acceptance tests for SO(3) + D405 RGB SuperMimic:
1. test_01_zero_init_identity: t=0 delta_g prediction matches z_0 strictly (0.0 error).
2. test_02_zero_privileged_leakage: tampering privileged cube pose leaves eval action identical.
3. test_03_anti_collapse_grad_isolation: L_WM + L_vis backward() yields zero grad on E_vis/proj_head;
   L_probe updates proj_head independently.
4. test_04_gpu_smoke_closed_loop: 10x median per-traj clipping math check + real GPU simulation
   smoke training run (60 updates, H=32 BPTT, closed_loop & detached check) + eval check.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
YAW_V9 = ROOT / "experiments" / "yaw_active_v9"
YAW_V10 = ROOT / "experiments" / "yaw_upstream_v10"
UPSTREAM_SRC = YAW_V10 / "upstream_src"
SO3_OPTB = ROOT / "experiments" / "so3_optb_supermimic"

for _p in (str(HERE), str(SO3_OPTB), str(YAW_V9), str(UPSTREAM_SRC), str(ROOT / "dexterity"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Select an idle physical GPU BEFORE importing torch/cuda so CUDA_VISIBLE_DEVICES sticks.
from train_so3_rgb_supermimic import build_arg_parser, pick_idle_gpu, run_training

if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(pick_idle_gpu("auto"))

import torch
import torch.nn as nn
import torch.nn.functional as F

from in_hand_rotation_mjlab.world_model import record as R
from in_hand_rotation_mjlab.world_model.model import CommandMap
from in_hand_rotation_mjlab.world_model.policy import Actor
from pure_yaw_dr import PURE_YAW_DR_DEFAULTS

from eval_so3_rgb_supermimic import RGBPolicyInference, evaluate_checkpoint
from so3_rgb_task import (
    D405_DEFAULT_HEIGHT,
    D405_DEFAULT_WIDTH,
    D405_FOVY_DEG,
    D405PhotometricAugmenter,
    DEFAULT_CALIBRATION,
    DEFAULT_CALIBRATION_MULTIBOOT,
    DEFAULT_PLANT_ARCHIVE,
    DEFAULT_PLANT_PARAM_DIR,
    REW_NAMES,
    RollingObsWindow,
    SO3StateError,
    SO3WorldModel,
    build_so3_rgb_env,
    matrix_to_rot6d,
    quat_to_matrix,
    read_d405_rgb_float,
    state_quat_to_rot6d,
)
from vis_networks import (
    DeltaVisHead,
    PoseProbe,
    TrajectoryGradTracker,
    VisualEncoder,
    assert_no_global_avg_pool,
    compute_pose_probe_loss,
    compute_wm_and_vis_loss,
)


class TestSO3RGBSuperMimic(unittest.TestCase):
    def test_01_zero_init_identity(self):
        """Test 1: At t=0 right after initialization, z_hat_0 == z_0 strictly with 0.0 error."""
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        for d_z in (128, 192):
            delta_g = DeltaVisHead(d_state=78, d_z=d_z, width=512, nj=21).to(dev)
            self.assertEqual(float(delta_g.fc_out.weight.abs().max().item()), 0.0)
            self.assertEqual(float(delta_g.fc_out.bias.abs().max().item()), 0.0)

            s_0 = torch.randn(16, 78, device=dev)
            # Make rot6d slice valid SO(3)
            s_0[:, 66:72] = matrix_to_rot6d(quat_to_matrix(F.normalize(torch.randn(16, 4, device=dev), dim=-1)))
            z_0 = torch.randn(16, d_z, device=dev)
            with torch.no_grad():
                z_hat_0 = delta_g(s_0, s_0, z_0)
            max_err = float((z_hat_0 - z_0).abs().max().item())
            self.assertEqual(max_err, 0.0, f"Expected exact zero identity error at t=0, got {max_err}")
        print("[PASS] test_01_zero_init_identity: max_err == 0.0", flush=True)

    def test_02_zero_privileged_leakage(self):
        """Test 2: Overwriting privileged cube pose in simulator leaves eval Actor output identical."""
        self.assertTrue(torch.cuda.is_available(), "CUDA required for MuJoCo/mjlab leakage test")
        dev = "cuda:0"
        tmp_dir = Path(tempfile.mkdtemp(prefix="so3_rgb_leak_"))
        try:
            env_args = argparse.Namespace(
                envs=4,
                seed=123,
                img_height=D405_DEFAULT_HEIGHT,
                img_width=D405_DEFAULT_WIDTH,
                d405_fovy=D405_FOVY_DEG,
                d405_pos_jitter_mm=3.0,
                d405_rot_jitter_deg=2.0,
                cube_side_mm=56.7,
                cube_mass_g=104.31,
                delta_max_rad=0.25,
                episode_seconds=20.0,
                plant_archive=DEFAULT_PLANT_ARCHIVE,
                plant_parameter_dir=DEFAULT_PLANT_PARAM_DIR,
                hardware_calibration=DEFAULT_CALIBRATION,
                hardware_calibration_multiboot=DEFAULT_CALIBRATION_MULTIBOOT,
                calibration_bias_margin_deg=0.5,
                calibration_ramp_mean=False,
                zero_bias_start_scale=0.35,
                **{k: v for k, v in PURE_YAW_DR_DEFAULTS.items()},
            )
            with ExitStack() as stack:
                env, _wenv, L, _rec, _hw, _dig, _ext = build_so3_rgb_env(env_args, tmp_dir, stack, device=dev)
                robot = env.scene["robot"]
                cube = env.scene["cube"]
                q_default = robot.data.default_joint_pos[0, L.term.target_ids].clone()

                d_z = 128
                obs_win = 4
                vis_enc = VisualEncoder(d_z=d_z, proj_type="spatial_softmax", img_hw=(120, 160)).to(dev)
                actor = Actor(obs_win * (2 * L.nj + d_z) + 6, L.nj).to(dev)
                policy = RGBPolicyInference(actor, vis_enc, q_default, obs_window=obs_win, num_envs=4, device=dev)

                # Ensure inference wrapper exposes zero privileged components.
                for forbidden in ("env", "wm", "critic", "pose_probe", "delta_g"):
                    self.assertFalse(hasattr(policy, forbidden), f"RGBPolicyInference must not hold {forbidden}")

                fixed_rgb = read_d405_rgb_float(env, out_hw=(120, 160)).clone()
                fixed_q = robot.data.joint_pos[:, L.term.target_ids].clone()
                fixed_goal = matrix_to_rot6d(quat_to_matrix(F.normalize(torch.randn(4, 4, device=dev), dim=-1)))

                policy.reset_state(fixed_rgb, fixed_q)
                a_ref = policy.act(fixed_rgb, fixed_q, fixed_goal).clone()
                s_priv_before = R.read_state(env, L).clone()

                # Tamper with the underlying simulator's privileged cube pose & velocity across 5 trials
                # while keeping (fixed_rgb, fixed_q, fixed_goal) locked.
                for trial in range(5):
                    rand_pos = cube.data.root_link_pos_w.clone() + (torch.rand(4, 3, device=dev) - 0.5) * 0.08
                    rand_quat = F.normalize(torch.randn(4, 4, device=dev), dim=-1)
                    rand_pose = torch.cat((rand_pos, rand_quat), dim=-1)
                    cube.write_root_link_pose_to_sim(rand_pose)
                    cube.write_root_link_velocity_to_sim(torch.randn(4, 6, device=dev) * 2.0)
                    env.sim.forward()

                    s_priv_after = R.read_state(env, L)
                    cube_pos_shift = float((s_priv_after[:, 3 * L.nj : 3 * L.nj + 3] - s_priv_before[:, 3 * L.nj : 3 * L.nj + 3]).abs().max().item())
                    self.assertGreater(cube_pos_shift, 1e-3, f"Trial {trial}: expected privileged state tamper to take effect")

                    policy.reset_state(fixed_rgb, fixed_q)
                    a_pert = policy.act(fixed_rgb, fixed_q, fixed_goal)
                    diff = float((a_pert - a_ref).abs().max().item())
                    self.assertEqual(diff, 0.0, f"Privileged leakage detected at trial {trial}: max diff={diff}")

            print("[PASS] test_02_zero_privileged_leakage: action diff == 0.0 across 5 adversarial cube tampers", flush=True)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_03_anti_collapse_grad_isolation(self):
        """Test 3: L_WM + L_vis backward() MUST leave zero/None gradients on E_vis & proj_head,
        under BOTH default (--freeze-vis-encoder: backbone frozen, proj_head trainable) and
        (--no-freeze-vis-encoder: both trainable); L_probe MUST update proj_head cleanly.
        """
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        B, k, nj, dc, d_z = 8, 8, 21, 10, 128
        for proj_type in ("spatial_softmax", "cross_attn"):
            for freeze_backbone in (True, False):
                vis_enc = VisualEncoder(d_z=d_z, proj_type=proj_type, img_hw=(120, 160)).to(dev)
                assert_no_global_avg_pool(vis_enc.proj_head, proj_type)
                vis_enc.set_freeze_mode(freeze_backbone=freeze_backbone, freeze_proj_head=False)

                # Assert proj_head parameters ALWAYS require grad when freeze_proj_head=False!
                self.assertTrue(any(p.requires_grad for p in vis_enc.proj_head.parameters()))
                self.assertEqual(any(p.requires_grad for p in vis_enc.backbone.parameters()), not freeze_backbone)

                wm = SO3WorldModel(nj=nj, dc=dc, hidden=(256, 256), term_hidden=(128, 128), dt=0.05).to(dev)
                state_err = SO3StateError(nj=nj).to(dev)
                delta_g = DeltaVisHead(d_state=78, d_z=d_z, width=512, nj=nj).to(dev)
                pose_probe = PoseProbe(d_z=d_z, out_dim=9).to(dev)

                meta = dict(
                    delta_min=[-0.25] * nj,
                    delta_max=[0.25] * nj,
                    max_lead=[0.5] * nj,
                    soft_limits=[[-1.5, 1.5]] * nj,
                    clip_to_joint_limits=True,
                )
                cmap = CommandMap(meta).to(dev)

                imgs = torch.rand(B * (k + 1), 3, 120, 160, device=dev)
                z_live, f_map = vis_enc(imgs, return_fmap=True)
                z_seq_live = z_live.view(B, k + 1, d_z)
                self.assertTrue(z_seq_live.requires_grad)

                s_seq = torch.randn(B, k + 1, 78, device=dev) * 0.2
                q_rand = F.normalize(torch.randn(B * (k + 1), 4, device=dev), dim=-1)
                s_seq[:, :, 66:72] = matrix_to_rot6d(quat_to_matrix(q_rand)).view(B, k + 1, 6)
                batch = {
                    "s_seq": s_seq,
                    "z_seq": z_seq_live,
                    "a_seq": torch.randn(B, k, nj, device=dev).clamp(-1, 1),
                    "done_seq": torch.zeros(B, k + 1, device=dev, dtype=torch.bool),
                    "xi": torch.randn(B, dc, device=dev),
                }

                vis_enc.zero_grad(set_to_none=True)
                wm.zero_grad(set_to_none=True)
                delta_g.zero_grad(set_to_none=True)
                out = compute_wm_and_vis_loss(wm, state_err, delta_g, cmap, batch)
                out["total_loss"].backward()

                # Assert ZERO grad leaked into E_vis (neither backbone nor proj_head)!
                for name, p in vis_enc.named_parameters():
                    if p.grad is not None:
                        self.assertEqual(
                            float(p.grad.abs().max().item()), 0.0,
                            f"[{proj_type}/fb={freeze_backbone}] Non-zero grad leaked to vis_encoder.{name} from L_WM+L_vis!",
                        )
                wm_grad_norm = sum(float(p.grad.abs().sum().item()) for p in wm.parameters() if p.grad is not None)
                dg_bias_grad = float(delta_g.fc_out.bias.grad.abs().max().item()) if delta_g.fc_out.bias.grad is not None else 0.0
                self.assertGreater(wm_grad_norm, 0.0)
                self.assertGreater(dg_bias_grad, 0.0)

                # Verify L_probe updates proj_head + pose_probe cleanly while respecting backbone freeze!
                vis_enc.zero_grad(set_to_none=True)
                pose_probe.zero_grad(set_to_none=True)
                gt_pose = torch.cat((s_seq[:, :, 66:72].reshape(-1, 6), s_seq[:, :, 63:66].reshape(-1, 3)), dim=-1)
                l_probe, _ = compute_pose_probe_loss(vis_enc.proj_head, pose_probe, f_map, gt_pose)
                l_probe.backward()
                proj_grad = sum(float(p.grad.abs().sum().item()) for p in vis_enc.proj_head.parameters() if p.grad is not None)
                probe_grad = sum(float(p.grad.abs().sum().item()) for p in pose_probe.parameters() if p.grad is not None)
                backbone_grad = sum(float(p.grad.abs().sum().item()) for p in vis_enc.backbone.parameters() if p.grad is not None)
                self.assertGreater(proj_grad, 0.0)
                self.assertGreater(probe_grad, 0.0)
                if freeze_backbone:
                    self.assertEqual(backbone_grad, 0.0)
                else:
                    self.assertGreater(backbone_grad, 0.0)

        print("[PASS] test_03_anti_collapse_grad_isolation: E_vis/proj_head isolated from L_WM+L_vis, updated by L_probe", flush=True)

    def test_04_gpu_smoke_closed_loop(self):
        """Test 4: Verify 10x median trajectory grad clipping math + run real GPU smoke training & eval."""
        self.assertTrue(torch.cuda.is_available(), "CUDA required for GPU smoke test")
        dev = "cuda:0"

        # Part A: Exact 10x median adaptive trajectory gradient clipping verification
        torch.manual_seed(7)
        B, H_steps, obs_d, act_d = 8, 4, 32, 8
        actor = Actor(obs_d, act_d, hidden=(64, 64)).to(dev)
        with TrajectoryGradTracker(actor.net, multiplier=10.0) as tracker:
            weights = torch.ones(B, device=dev)
            weights[0] = 1000.0  # Inject massive contact/occlusion spike in trajectory 0
            traj_loss = torch.zeros(B, device=dev)
            x = torch.randn(B, obs_d, device=dev)
            for _ in range(H_steps):
                a = actor(x, noise=0.0)
                traj_loss = traj_loss + weights * a.pow(2).sum(dim=-1)
                x = x + 0.05 * F.pad(a, (0, obs_d - act_d))
            stats = tracker.backward_with_median_cap(traj_loss, list(actor.parameters()), max_global_grad_norm=None)
        self.assertGreater(stats["g_max"], 10.0 * stats["g_median"])
        self.assertGreater(stats["clipped_frac"], 0.0)
        self.assertLess(stats["min_scale"], 0.25)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None))
        print(
            f"[PASS] test_04a_grad_clip: g_med={stats['g_median']:.3f} g_max={stats['g_max']:.1f} "
            f"clip%={stats['clipped_frac']*100:.1f} min_scale={stats['min_scale']:.4f}",
            flush=True,
        )

        # Part B: Full GPU smoke test (D405 RGB, k=8 WM, H=32 BPTT, closed_loop + unfrozen proj_head L_probe, + eval)
        tmp_run = Path(tempfile.mkdtemp(prefix="so3_rgb_smoke_"))
        try:
            ap = build_arg_parser()
            args = ap.parse_args(
                [
                    "train",
                    "--out", str(tmp_run / "closed_loop"),
                    "--gpu", os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0],
                    "--device", "cuda:0",
                    "--smoke",
                    "--skip-admit-wait",
                    "--envs", "16",
                    "--updates", "60",
                    "--wm-k", "8",
                    "--horizon", "32",
                    "--starts", "32",
                    "--wm-batch", "32",
                    "--wm-steps", "4",
                    "--wm-only", "10",
                    "--critic-warmup", "5",
                    "--obs-window", "4",
                    "--d-z", "128",
                    "--vis-proj-type", "spatial_softmax",
                    "--no-freeze-vis-encoder",
                    "--vis-grad-mode", "closed_loop",
                    "--warmup", "16",
                    "--log-every", "15",
                    "--ckpt-every", "100",
                    "--self-contact-weight", "0.0",
                ]
            )
            summary = run_training(args)
            print(f"[SMOKE closed_loop summary] {summary}", flush=True)
            self.assertEqual(summary["updates"], 60)
            self.assertGreater(summary["actor_updates"], 0)
            self.assertLess(summary["vram_peak_gb"], 12.0)
            for key in ("l_wm", "vis_mse_loss", "vis_skill_score", "z_std", "J", "surv", "collect_fps"):
                self.assertTrue(torch.isfinite(torch.tensor(float(summary[key]))), f"Non-finite {key}")

            # Verify evaluation runs cleanly on saved actor_rgb_final.pt checkpoint
            eval_summary = evaluate_checkpoint(
                summary["actor_ckpt"],
                worlds=4,
                seconds=1.0,
                device="cuda:0",
                out_dir=tmp_run / "eval_out",
                skip_admit=True,
            )
            print(f"[SMOKE eval summary] {eval_summary}", flush=True)
            self.assertTrue(torch.isfinite(torch.tensor(eval_summary["mean_geodesic_err_deg"])))

            # Also verify --vis-grad-mode detached works end-to-end on GPU (25 updates, L=8)
            args_det = ap.parse_args(
                [
                    "train",
                    "--out", str(tmp_run / "detached"),
                    "--gpu", os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0],
                    "--device", "cuda:0",
                    "--smoke",
                    "--skip-admit-wait",
                    "--envs", "16",
                    "--updates", "25",
                    "--wm-k", "8",
                    "--horizon", "32",
                    "--starts", "32",
                    "--wm-batch", "32",
                    "--wm-steps", "4",
                    "--wm-only", "5",
                    "--critic-warmup", "2",
                    "--obs-window", "8",
                    "--d-z", "192",
                    "--vis-proj-type", "cross_attn",
                    "--freeze-vis-encoder",
                    "--vis-grad-mode", "detached",
                    "--warmup", "18",
                    "--log-every", "25",
                    "--self-contact-weight", "0.0",
                ]
            )
            det_summary = run_training(args_det)
            print(f"[SMOKE detached L=8 d_z=192 summary] {det_summary}", flush=True)
            self.assertEqual(det_summary["updates"], 25)
            self.assertGreater(det_summary["actor_updates"], 0)
            self.assertGreater(det_summary["probe_loss"], 0.0, "Default --freeze-vis-encoder must keep proj_head trainable via L_probe")
            self.assertTrue(torch.isfinite(torch.tensor(float(det_summary["J"]))))
        finally:
            shutil.rmtree(tmp_run, ignore_errors=True)
        print("[PASS] test_04_gpu_smoke_closed_loop", flush=True)

    def test_05_episode_aug_drop_pool_and_pretrain_frozen_load(self):
        """Test 5: Verify 5x5 closing depth hole defense, episode-consistent lighting + black depth mask
        preservation, random foreground hole dropout, VelocityProbe 2-frame vs E_vis 3-ch 1-frame,
        25% drop_ring oversampling, offline pretrain -> full-frozen load, and check-real MP4 export.
        """
        import numpy as np
        from PIL import Image
        from pretrain_d405_vis_encoder import build_arg_parser as pretrain_ap, run_check_real, run_pretrain
        from so3_rgb_task import RGBReplayBuffer, apply_depth_foreground_mask
        from vis_networks import VelocityProbe

        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        # A0. 5x5 morphological closing fills interior 3x3 depth==0 holes, keeps distant 0 & <0.04m masked out
        d = torch.zeros(1, 1, 32, 32, device=dev)
        d[:, :, 8:24, 8:24] = 0.18       # Valid palm/cube region
        d[:, :, 14:17, 14:17] = 0.0      # 3x3 stereo failure hole inside foreground
        d[:, :, 0:4, 0:4] = 0.02         # Too-close invalid <= 0.04m
        d[:, :, 26:30, 26:30] = 0.40     # Far background > 0.25m
        mask_closed = apply_depth_foreground_mask(d, min_m=0.04, max_m=0.25, close_kernel=5)
        self.assertTrue(bool(mask_closed[0, 0, 15, 15].item()), "Interior 3x3 depth==0 hole must be filled by 5x5 closing")
        self.assertFalse(bool(mask_closed[0, 0, 1, 1].item()), "Close <0.04m pixels must be rejected")
        self.assertFalse(bool(mask_closed[0, 0, 28, 28].item()), "Far >0.25m pixels must be rejected")
        self.assertFalse(bool(mask_closed[0, 0, 0, 20].item()), "Outer depth==0 background must remain False")

        # A1. Episode-consistent lighting & zero background preservation (with deterministic clutter/blur/hole=0)
        aug = D405PhotometricAugmenter(
            enabled=True, num_envs=4, gamma_range=(1.0, 1.0), black_lift_max=0.0,
            white_scale_range=(1.0, 1.0), blur_prob=0.0, bg_clutter_prob=0.0,
            glare_prob=0.0, shadow_prob=0.0, hole_prob=0.0, noise_std=0.0,
        ).to(dev)
        aug.reset_envs(device=dev)
        img = torch.zeros(4, 3, 16, 16, device=dev)
        img[:, :, 4:12, 4:12] = 0.5
        out1 = aug(img, training=True)
        out2 = aug(img, training=True)
        torch.testing.assert_close(out1, out2)
        self.assertEqual(float(out1[:, :, :4, :4].abs().max().item()), 0.0)
        aug.reset_envs(torch.tensor([0, 2], device=dev), device=dev)
        out3 = aug(img, training=True)
        torch.testing.assert_close(out3[1], out1[1])
        self.assertGreater(float((out3[0] - out1[0]).abs().max().item()), 1e-4)

        # A1b. Background clutter injection populates ~fg_mask while preserving foreground under identity params
        aug_bg = D405PhotometricAugmenter(
            enabled=True, brightness_range=(1.0, 1.0), brightness_bias=0.0, contrast_range=(1.0, 1.0),
            color_temp_jitter=0.0, gamma_range=(1.0, 1.0), black_lift_max=0.0, white_scale_range=(1.0, 1.0),
            blur_prob=0.0, bg_clutter_prob=1.0, glare_prob=0.0, shadow_prob=0.0, hole_prob=0.0, noise_std=0.0,
        ).to(dev)
        torch.manual_seed(7)
        out_bg = aug_bg(img, training=True)
        torch.testing.assert_close(out_bg[:, :, 4:12, 4:12], img[:, :, 4:12, 4:12])
        self.assertGreater(float(out_bg[:, :, :4, :4].abs().max().item()), 0.01)

        # A2. Foreground random mask-hole dropout augmentation creates black patches inside uniform foreground
        aug_hole = D405PhotometricAugmenter(
            enabled=True, brightness_range=(1.0, 1.0), brightness_bias=0.0, contrast_range=(1.0, 1.0),
            color_temp_jitter=0.0, gamma_range=(1.0, 1.0), black_lift_max=0.0, white_scale_range=(1.0, 1.0),
            blur_prob=0.0, bg_clutter_prob=0.0, glare_prob=0.0, shadow_prob=0.0,
            hole_prob=3.0, max_holes=3, hole_radius=(0.15, 0.25), noise_std=0.0,
        ).to(dev)
        solid_fg = torch.full((4, 3, 32, 32), 0.6, device=dev)
        out_hole = aug_hole(solid_fg, training=True)
        self.assertTrue(bool((out_hole.amax(dim=1) == 0.0).any().item()), "Expected random foreground mask holes")

        # A3. Verify E_vis is single-frame 3-ch while VelocityProbe consumes consecutive pair [z_{t-1}, z_t]
        vis_single = VisualEncoder(d_z=128, proj_type="spatial_softmax", img_hw=(96, 128))
        vel_p = VelocityProbe(d_z=128, out_dim=3)
        self.assertEqual(vis_single.backbone[0].in_channels, 3)
        self.assertEqual(vel_p.net[0].in_features, 256)

        # B. Compact drop_ring 25% oversampling
        rb = RGBReplayBuffer(capacity=16, n_envs=2, d_state=78, d_prop=42, d_z=128, d_g=6, d_act=21, d_xi=4, d_info=29, n_rew=11, device=dev)
        for t in range(8):
            done = torch.tensor([t == 5, t == 6], device=dev)
            drop = torch.tensor([t == 5, t == 6], device=dev)
            rb.add_step(
                s=torch.randn(2, 78, device=dev), o_prop=torch.randn(2, 42, device=dev),
                z=torch.randn(2, 128, device=dev), g=torch.randn(2, 6, device=dev),
                a=torch.randn(2, 21, device=dev), r=torch.randn(2, 11, device=dev),
                done=done, xi=torch.randn(2, 4, device=dev), info=torch.randn(2, 29, device=dev),
                s_next=torch.randn(2, 78, device=dev), drop=drop,
            )
        self.assertEqual(rb.drop_size, 2)
        tb = rb.sample_transition_batch(8, term_frac=0.25)
        self.assertGreaterEqual(int(tb["drop"].sum().item()), 2)  # >= 25% of 8 guaranteed from drop_ring

        # C. Offline pretrain smoke -> load full frozen E_vis into SuperMimic + check-real MP4 overlay
        tmp_pt = Path(tempfile.mkdtemp(prefix="so3_rgb_pretrain_smoke_"))
        try:
            p_ap = pretrain_ap()
            p_args = p_ap.parse_args(["train", "--out", str(tmp_pt / "pt"), "--smoke", "--device", "cuda:0"])
            pt_res = run_pretrain(p_args)
            ckpt_pt = Path(pt_res["ckpt"])
            self.assertTrue(ckpt_pt.is_file())
            self.assertTrue((tmp_pt / "pt" / "tb").is_dir())

            # Synthetic real-D405 directory (RGB + 16-bit depth PNG with zero holes) -> MP4 overlay export
            rgb_dir = tmp_pt / "real_rgb"
            dep_dir = tmp_pt / "real_depth"
            rgb_dir.mkdir()
            dep_dir.mkdir()
            for fi in range(6):
                arr_rgb = np.random.randint(40, 200, (120, 160, 3), dtype=np.uint8)
                arr_dep = np.full((120, 160), 180, dtype=np.uint16)  # 180 mm foreground
                arr_dep[40:43, 60:63] = 0                            # 3x3 hole inside foreground
                arr_dep[:10, :] = 0                                  # distant 0 background
                Image.fromarray(arr_rgb).save(rgb_dir / f"{fi:04d}.png")
                Image.fromarray(arr_dep).save(dep_dir / f"{fi:04d}.png")
            ov_mp4 = tmp_pt / "overlay.mp4"
            chk_args = p_ap.parse_args(
                [
                    "check-real",
                    "--ckpt", str(ckpt_pt),
                    "--input", str(rgb_dir),
                    "--depth-dir", str(dep_dir),
                    "--out-video", str(ov_mp4),
                    "--device", "cuda:0",
                ]
            )
            chk_res = run_check_real(chk_args)
            self.assertTrue(ov_mp4.is_file() and ov_mp4.stat().st_size > 1000, "Expected non-empty check-real MP4")
            self.assertTrue(torch.isfinite(torch.tensor(chk_res["frame_rot_jitter_deg"])))

            ap = build_arg_parser()
            tr_args = ap.parse_args(
                [
                    "train",
                    "--out", str(tmp_pt / "rl"),
                    "--gpu", os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0],
                    "--device", "cuda:0",
                    "--smoke",
                    "--skip-admit-wait",
                    "--envs", "16",
                    "--updates", "15",
                    "--wm-k", "8",
                    "--horizon", "16",
                    "--starts", "32",
                    "--wm-batch", "32",
                    "--wm-steps", "4",
                    "--wm-only", "4",
                    "--critic-warmup", "2",
                    "--obs-window", "4",
                    "--d-z", "128",
                    "--img-height", "120",
                    "--img-width", "160",
                    "--depth-mask-max-m", "0.25",
                    "--vis-encoder-ckpt", str(ckpt_pt),
                    "--vis-grad-mode", "detached",
                    "--warmup", "14",
                    "--log-every", "15",
                    "--self-contact-weight", "0.0",
                ]
            )
            tr_res = run_training(tr_args)
            self.assertEqual(tr_res["probe_loss"], 0.0, "Full pretrained E_vis should freeze both backbone and proj_head cleanly")
            self.assertTrue(torch.isfinite(torch.tensor(float(tr_res["vis_skill_score"]))))
            self.assertTrue((tmp_pt / "rl" / "tb").is_dir())
        finally:
            shutil.rmtree(tmp_pt, ignore_errors=True)
        print("[PASS] test_05_episode_aug_drop_pool_and_pretrain_frozen_load", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
