"""5-test verification suite for Cross-Object Image-Goal Visual SuperMimic:
- CPU tests (0 GPU):
  1. test_01_d_palm_invariance_and_4ch: proves finger depth perturbation does NOT shift object DeltaD under fixed d_palm.
  2. test_02_symmetry_disambiguation_and_spherical_delta_g: exact group symmetry 0-deg alignment + zero-init + unit-sphere norm.
  3. test_03_anti_collapse_and_grad_isolation: zero grad leak to E_vis, decoupled WM/delta_g, frozen RelRotProbe+ShapeProbe BPTT + TrajectoryGradTracker + checkpoint roundtrip.
- GPU tests (run on 1 idle GPU):
  4. test_04_multiobj_zero_privileged_leakage: adversarial pose, vel, mass, and mesh swap leave eval action identical (0.0 diff).
  5. test_05_multiobj_end2end_gpu_smoke: distinct per-world meshes, OpenPalmGoalEnv, mini 4ch pretrain -> frozen load -> mini RL closed_loop -> OOD eval + MP4.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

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

import torch
import torch.nn.functional as F

from in_hand_rotation_mjlab.world_model.model import CommandMap
from pure_yaw_dr import PURE_YAW_DR_DEFAULTS
from so3_rgb_task import (
    D405_FOVY_DEG,
    DEFAULT_CALIBRATION,
    DEFAULT_CALIBRATION_MULTIBOOT,
    DEFAULT_PLANT_ARCHIVE,
    DEFAULT_PLANT_PARAM_DIR,
    SO3StateError,
    SO3WorldModel,
    matrix_to_rot6d,
    quat_to_matrix,
    so3_exp,
)
from vis_networks import TrajectoryGradTracker
from multiobj.multiobj_env import (
    NOMINAL_D_PALM_M,
    OpenPalmGoalEnv,
    build_multiobj_rgb_env,
    build_rgbd_4ch,
    read_d405_rgbd_4ch,
)
from multiobj.multiobj_networks import (
    ImageGoalMultiObjActor,
    ImaginedVisualReadout,
    MultiObjDeltaVisHead,
    RelRotProbe,
    VisualEncoder4Ch,
    compute_multiobj_wm_and_vis_loss,
    unit_vec,
)
from multiobj.object_pool import (
    SYM_C4_Z,
    SYM_CUBE_24,
    SYM_D2,
    SYM_SO2_Z,
    align_with_symmetry,
    build_object_pool,
)


class TestMultiObjCPU(unittest.TestCase):
    def test_01_d_palm_invariance_and_4ch(self):
        """Object pixel DeltaD remains invariant when finger depth shifts wildly under fixed d_palm."""
        rgb = torch.full((2, 3, 96, 128), 0.5)
        depth = torch.zeros(2, 1, 96, 128)
        depth[:, :, 30:60, 40:80] = 0.145  # Object surface
        # Finger pixels: env 0 has fingers near 0.19m, env 1 has fingers extended to 0.08m
        depth[0, :, 65:90, 20:100] = 0.190
        depth[1, :, 65:90, 20:100] = 0.080
        # Distant background (> 0.25m) and invalid close (<= 0.04m)
        depth[:, :, :10, :] = 0.45
        depth[:, :, 90:, :20] = 0.02

        c4 = build_rgbd_4ch(rgb, depth, NOMINAL_D_PALM_M, out_hw=(96, 128), training=False)
        self.assertEqual(tuple(c4.shape), (2, 4, 96, 128))
        # Background pixels must have exact 0.0 in DeltaD
        self.assertEqual(float(c4[:, 3, :8, :].abs().max().item()), 0.0)
        self.assertEqual(float(c4[:, 3, 92:, :18].abs().max().item()), 0.0)
        # Object surface DeltaD must be bit-identical despite 110mm finger depth difference!
        obj_diff = float((c4[0, 3, 32:58, 42:78] - c4[1, 3, 32:58, 42:78]).abs().max().item())
        self.assertEqual(obj_diff, 0.0, f"Finger motion leaked into object DeltaD: diff={obj_diff}")
        print("[PASS] test_01_d_palm_invariance_and_4ch", flush=True)

    def test_02_symmetry_disambiguation_and_spherical_delta_g(self):
        """Verify symmetry alignment gives 0 deg on valid group ops, zero-init identity, and unit norm."""
        R_goal = so3_exp(torch.tensor([[0.4, -0.3, 0.7]]))
        cases = [
            (SYM_CUBE_24, torch.tensor([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])),  # 90 deg Z
            (SYM_C4_Z, torch.tensor([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])),    # 180 deg Z
            (SYM_D2, torch.tensor([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])),      # 180 deg X
            (SYM_SO2_Z, so3_exp(torch.tensor([[0.0, 0.0, math.radians(130.0)]]))[0]),           # 130 deg Z
        ]
        R_cur = torch.stack([R_goal[0] @ op.T for _, op in cases], dim=0)
        R_g = R_goal.expand(len(cases), -1, -1)
        sym_ids = torch.tensor([sid for sid, _ in cases], dtype=torch.long)
        d_theta, R_rel = align_with_symmetry(R_cur, R_g, sym_ids=sym_ids)
        self.assertLess(float(d_theta.max().item() * 180.0 / math.pi), 0.1)
        self.assertLess(float((R_rel - torch.eye(3)).abs().max().item()), 1e-4)

        dg = MultiObjDeltaVisHead(d_state=78, d_z=128, d_xi=16, width=512, nj=21)
        s_seq = torch.randn(16, 17, 78) * 0.1
        s_seq[:, :, 66:72] = matrix_to_rot6d(quat_to_matrix(F.normalize(torch.randn(16 * 17, 4), dim=-1))).view(16, 17, 6)
        dg.fit_stats(s_seq)
        z0 = torch.randn(16, 128)
        xi = torch.randn(16, 16)
        self.assertEqual(float((dg(s_seq[:, 0], s_seq[:, 0], z0, xi) - z0).abs().max().item()), 0.0)
        z_u = unit_vec(dg(s_seq[:, 16], s_seq[:, 0], z0, xi))
        self.assertLess(float((z_u.norm(dim=-1) - 1.0).abs().max().item()), 1e-5)
        print("[PASS] test_02_symmetry_disambiguation_and_spherical_delta_g", flush=True)

    def test_03_anti_collapse_and_grad_isolation(self):
        """Verify 0 grad leak to VisualEncoder4Ch, decoupled WM/delta_g, frozen readouts in BPTT, and checkpoint parity."""
        B, k, nj, dc, d_z, L_win = 8, 8, 21, 16, 128, 4
        vis = VisualEncoder4Ch(d_z=d_z, img_hw=(96, 128))
        wm = SO3WorldModel(nj=nj, dc=dc, hidden=(128, 128), term_hidden=(64, 64), dt=0.05)
        se = SO3StateError(nj=nj)
        dg = MultiObjDeltaVisHead(d_state=78, d_z=d_z, d_xi=dc, width=256, nj=nj)
        rel_p = RelRotProbe(d_z=d_z, hidden=128)
        cmap = CommandMap({"delta_min": [-0.07]*nj, "delta_max": [0.07]*nj, "max_lead": [0.2]*nj, "soft_limits": [[-1.5, 1.5]]*nj, "clip_to_joint_limits": True})

        imgs = torch.randn(B * (k + 1), 4, 96, 128)
        z_live = vis(imgs).view(B, k + 1, d_z)
        self.assertTrue(z_live.requires_grad)

        s_seq = torch.randn(B, k + 1, 78) * 0.1
        s_seq[:, :, 66:72] = matrix_to_rot6d(quat_to_matrix(F.normalize(torch.randn(B * (k + 1), 4), dim=-1))).view(B, k + 1, 6)
        batch = {
            "s_seq": s_seq,
            "z_seq": z_live,
            "g_seq": torch.randn(B, 1, d_z),
            "goal_r6": s_seq[:, 0, 66:72],
            "a_seq": torch.randn(B, k, nj).clamp(-1, 1),
            "xi": torch.randn(B, dc),
        }
        vis.zero_grad(set_to_none=True); wm.zero_grad(set_to_none=True); dg.zero_grad(set_to_none=True)
        out = compute_multiobj_wm_and_vis_loss(wm, se, dg, cmap, batch, w_vis=1.0, w_term=0.0, rel_readout=rel_p, w_dg_rel=0.25)
        out["l_wm"].backward()
        out["l_dg_total"].backward()

        for n, p in vis.named_parameters():
            self.assertTrue(p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"Grad leaked to {n}")
        self.assertGreater(sum(float(p.grad.abs().sum().item()) for p in wm.parameters() if p.grad is not None), 0.0)
        self.assertGreater(float(dg.fc_out.bias.grad.abs().max().item()), 0.0)

        # Actor BPTT + TrajectoryGradTracker + frozen readout + checkpoint parity
        obs_dim = L_win * (3 * nj + d_z) + d_z
        actor = ImageGoalMultiObjActor(obs_dim, nj, obs_window=L_win, d_z=d_z, use_vis_readout=True)
        actor.train()
        self.assertFalse(actor.rel_readout.training)
        self.assertFalse(actor.shape_readout.training)
        obs = torch.randn(B, obs_dim, requires_grad=True)
        with TrajectoryGradTracker(actor.net, multiplier=10.0) as trk:
            loss_t = torch.zeros(B)
            for _ in range(4):
                loss_t = loss_t + actor(obs).pow(2).sum(dim=-1)
            trk.backward_with_median_cap(loss_t, actor.trainable_parameters())
        self.assertTrue(all(p.grad is None for p in actor.rel_readout.parameters()))
        self.assertTrue(all(p.grad is None for p in actor.shape_readout.parameters()))
        self.assertGreater(float(obs.grad.abs().max().item()), 0.0)

        ck = actor.checkpoint()
        actor2 = ImageGoalMultiObjActor.from_checkpoint(ck)
        actor.eval(); actor2.eval()
        with torch.no_grad():
            self.assertEqual(float((actor(obs.detach()) - actor2(obs.detach())).abs().max().item()), 0.0)
            prop_flat = actor.extract_prop_flat(obs.detach())
            geo_live = actor.compute_geo_feat(obs.detach())
            self.assertEqual(float((actor(obs.detach()) - actor.forward_from_geo(prop_flat, geo_live)).abs().max().item()), 0.0)

        # ImaginedVisualReadout SE(3) step, closed-loop gradient flow, and on_goal_switch
        step_dim = 3 * nj + d_z
        obs_steps = obs.detach()[:, : L_win * step_dim].view(B, L_win, step_dim)
        prop_hist_t = obs_steps[..., : 3 * nj]
        goal_q_0 = F.normalize(torch.randn(B, 4), dim=-1)
        R_goal1 = quat_to_matrix(goal_q_0)
        imag_vis = ImaginedVisualReadout(
            s_seq[:, 0].detach(), goal_q_0, torch.full((B, 3), 0.055), nj=nj
        )
        geo0 = imag_vis.step(s_seq[:, 0].detach(), R_goal1, closed_loop=False)
        self.assertEqual(tuple(geo0.shape), (B, 24))
        self.assertTrue(torch.isfinite(geo0).all())

        s_next = s_seq[:, 1].detach().clone().requires_grad_(True)
        geo1 = imag_vis.step(s_next, R_goal1, closed_loop=True)
        self.assertEqual(tuple(geo1.shape), (B, 24))
        self.assertTrue(torch.isfinite(geo1).all())

        goal_q_2 = F.normalize(torch.randn(B, 4), dim=-1)
        R_goal2 = quat_to_matrix(goal_q_2)
        sw_mask = torch.arange(B) % 2 == 0
        imag_vis.on_goal_switch(sw_mask, s_next, R_goal2)

        s_next2 = (s_next + 0.01 * torch.randn_like(s_next.detach()))
        geo2 = imag_vis.step(s_next2, R_goal2, closed_loop=True)
        self.assertEqual(tuple(geo2.shape), (B, 24))
        self.assertTrue(torch.isfinite(geo2).all())
        actor.forward_from_geo(prop_hist_t, geo2).pow(2).sum().backward()
        self.assertIsNotNone(s_next.grad)
        self.assertGreater(float(s_next.grad.abs().max().item()), 0.0)
        self.assertTrue(torch.isfinite(s_next.grad).all())

        # ImaginedVisualReadout.reset_envs leaves unmasked rows identical and updates masked rows cleanly
        iv_rst = ImaginedVisualReadout(s_seq[:, 0].detach(), goal_q_0, torch.full((B, 3), 0.055), nj=nj)
        _ = iv_rst.step(s_seq[:, 0].detach(), R_goal1, closed_loop=False)
        r_bias_before = iv_rst.R_bias.clone()
        e_p_before = iv_rst.e_p.clone()
        prev_rv_before = iv_rst.prev_rel_rv.clone()
        rst_mask = torch.arange(B) % 2 == 1
        s_rst = s_seq[:, 1].detach().clone().requires_grad_(True)
        iv_rst.reset_envs(rst_mask, s_rst, R_goal2, torch.full((B, 3), 0.062))
        self.assertEqual(float((iv_rst.R_bias[~rst_mask] - r_bias_before[~rst_mask]).abs().max().item()), 0.0)
        self.assertEqual(float((iv_rst.e_p[~rst_mask] - e_p_before[~rst_mask]).abs().max().item()), 0.0)
        self.assertEqual(float((iv_rst.prev_rel_rv[~rst_mask] - prev_rv_before[~rst_mask]).abs().max().item()), 0.0)
        self.assertGreater(float((iv_rst.R_bias[rst_mask] - r_bias_before[rst_mask]).abs().max().item()), 0.0)
        geo_rst = iv_rst.step(s_rst, R_goal2, closed_loop=True)
        self.assertTrue(torch.isfinite(geo_rst).all())
        geo_rst.pow(2).sum().backward()
        self.assertIsNotNone(s_rst.grad)
        self.assertTrue(torch.isfinite(s_rst.grad).all())

        # SO3WorldModel.fit_stats & SO3StateError.fit outlier filtering & scale clamping
        M = 512
        s_in = torch.zeros(M, 78)
        s_in[:, :nj] = torch.randn(M, nj) * 0.05
        s_in[:, 2 * nj : 3 * nj] = s_in[:, :nj]
        R_in = quat_to_matrix(F.normalize(torch.randn(M, 4), dim=-1))
        s_in[:, 66:72] = matrix_to_rot6d(R_in)
        sn_in = s_in.clone()
        sn_in[:, 66:72] = matrix_to_rot6d(so3_exp(torch.randn(M, 3) * 0.02) @ R_in)
        sn_in[:, 75:78] = torch.randn(M, 3) * 0.2
        sn_in[:, 63:66] += torch.randn(M, 3) * 0.0005
        # Inject 5% catastrophic reset-interpenetration outliers (pi rad, 50mm jump, 20 rad/s!)
        bad = torch.zeros(M, dtype=torch.bool)
        bad[:26] = True
        sn_in[bad, 66:72] = matrix_to_rot6d(so3_exp(torch.tensor([[math.pi * 0.9, 0.0, 0.0]]).expand(26, -1)) @ R_in[bad])
        sn_in[bad, 63:66] += 0.05
        sn_in[bad, 75:78] = 20.0
        wm_cap = SO3WorldModel(nj=nj, dc=dc, hidden=(64, 64), term_hidden=(32, 32), dt=0.05)
        se_cap = SO3StateError(nj=nj)
        wm_cap.fit_stats(s_in, sn_in[:, 2 * nj : 3 * nj], torch.zeros(M, dc), sn_in)
        se_cap.fit(s_in, sn_in)
        self.assertLessEqual(float(se_cap.sp.item()), 0.0018 + 1e-7)
        self.assertLessEqual(float(se_cap.sv.item()), 0.030 + 1e-7)
        self.assertLessEqual(float(se_cap.sw.item()), 0.65 + 1e-7)
        self.assertLessEqual(float(se_cap.sr.item()), 0.025 + 1e-7)
        self.assertLessEqual(float(wm_cap.o_sd[2 * nj : 2 * nj + 3].max().item()), 0.030 + 1e-7)
        self.assertLessEqual(float(wm_cap.o_sd[2 * nj + 3 : 2 * nj + 6].max().item()), 0.0012 + 1e-7)
        self.assertLessEqual(float(wm_cap.o_sd[2 * nj + 6 : 2 * nj + 9].max().item()), 0.65 + 1e-7)
        self.assertLessEqual(float(wm_cap.o_sd[2 * nj + 9 : 2 * nj + 12].max().item()), 0.022 + 1e-7)
        print("[PASS] test_03_anti_collapse_and_grad_isolation", flush=True)


class TestMultiObjGPU(unittest.TestCase):
    @staticmethod
    def _ensure_gpu():
        if not os.environ.get("CUDA_VISIBLE_DEVICES"):
            from multiobj.train_multiobj_supermimic import pick_idle_gpu

            os.environ["CUDA_VISIBLE_DEVICES"] = str(pick_idle_gpu("auto"))
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required for GPU multi-object tests")
        return "cuda:0"

    def test_04_multiobj_zero_privileged_leakage(self):
        """Adversarial pose, vel, mass, and mesh swaps leave MultiObjImageGoalInference output identical."""
        from multiobj.eval_multiobj_supermimic import MultiObjImageGoalInference
        from in_hand_rotation_mjlab.world_model import record as R

        dev = self._ensure_gpu()
        tmp = Path(tempfile.mkdtemp(prefix="mobj_leak_"))
        try:
            args = argparse.Namespace(
                envs=4, seed=42, img_height=96, img_width=128, d405_fovy=D405_FOVY_DEG,
                d405_pos_jitter_mm=3.0, d405_rot_jitter_deg=2.0, delta_max_rad=0.07, episode_seconds=20.0,
                plant_archive=DEFAULT_PLANT_ARCHIVE, plant_parameter_dir=DEFAULT_PLANT_PARAM_DIR,
                hardware_calibration=DEFAULT_CALIBRATION, hardware_calibration_multiboot=DEFAULT_CALIBRATION_MULTIBOOT,
                calibration_bias_margin_deg=0.5, calibration_ramp_mean=False, zero_bias_start_scale=0.35,
                **{k: v for k, v in PURE_YAW_DR_DEFAULTS.items()},
            )
            with ExitStack() as stack:
                env, _wenv, L, _rec, _hw, _dig, _ext, mobj_rand, cam_id = build_multiobj_rgb_env(
                    args, tmp, stack, device=dev, split="train"
                )
                robot, cube = env.scene["robot"], env.scene["cube"]
                q_def = robot.data.default_joint_pos[0, L.term.target_ids].clone()
                vis = VisualEncoder4Ch(d_z=128, img_hw=(96, 128)).to(dev)
                actor = ImageGoalMultiObjActor(4 * (3 * L.nj + 128) + 128, L.nj, obs_window=4, d_z=128, use_vis_readout=True).to(dev)
                policy = MultiObjImageGoalInference(actor, vis, q_def, obs_window=4, num_envs=4, device=dev)
                for forbidden in ("env", "wm", "critic", "pose_probe", "rel_rot_probe", "delta_g", "xi_obj"):
                    self.assertFalse(hasattr(policy, forbidden))

                fixed_rgbd = read_d405_rgbd_4ch(env, L, cam_id, out_hw=(96, 128), training=False).clone()
                fixed_q = robot.data.joint_pos[:, L.term.target_ids].clone()
                fixed_zg = torch.randn(4, 128, device=dev)

                policy.reset_state(fixed_rgbd, fixed_q)
                a_ref = policy.act(fixed_rgbd, fixed_q, fixed_zg).clone()

                for trial in range(4):
                    rand_pos = cube.data.root_link_pos_w.clone() + (torch.rand(4, 3, device=dev) - 0.5) * 0.06
                    rand_quat = F.normalize(torch.randn(4, 4, device=dev), dim=-1)
                    cube.write_root_link_pose_to_sim(torch.cat((rand_pos, rand_quat), dim=-1))
                    cube.write_root_link_velocity_to_sim(torch.randn(4, 6, device=dev) * 2.0)
                    # Also swap underlying simulation mesh & mass!
                    mobj_rand.randomize_event(env, torch.arange(4, device=dev))
                    env.sim.forward()
                    policy.reset_state(fixed_rgbd, fixed_q)
                    a_pert = policy.act(fixed_rgbd, fixed_q, fixed_zg)
                    self.assertEqual(float((a_pert - a_ref).abs().max().item()), 0.0, f"Leak on trial {trial}")
            print("[PASS] test_04_multiobj_zero_privileged_leakage", flush=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_05_multiobj_end2end_gpu_smoke(self):
        """End-to-end GPU verification: distinct per-world meshes visually rendered, OpenPalmGoalEnv,
        mini pretrain -> frozen load -> mini RL closed_loop -> OOD eval + MP4 export.
        """
        from multiobj.eval_multiobj_supermimic import evaluate_checkpoint
        from multiobj.pretrain_multiobj_encoder import build_arg_parser as pre_ap, run_pretrain
        from multiobj.train_multiobj_supermimic import build_arg_parser as tr_ap, run_training

        dev = self._ensure_gpu()
        tmp = Path(tempfile.mkdtemp(prefix="mobj_e2e_"))
        try:
            # 1. Verify per-world distinct meshes produce distinct rendered RGBD frames across envs
            env_args = argparse.Namespace(
                envs=4, seed=42, img_height=96, img_width=128, d405_fovy=D405_FOVY_DEG,
                d405_pos_jitter_mm=0.0, d405_rot_jitter_deg=0.0, delta_max_rad=0.07, episode_seconds=20.0,
                plant_archive=DEFAULT_PLANT_ARCHIVE, plant_parameter_dir=DEFAULT_PLANT_PARAM_DIR,
                hardware_calibration=DEFAULT_CALIBRATION, hardware_calibration_multiboot=DEFAULT_CALIBRATION_MULTIBOOT,
                calibration_bias_margin_deg=0.5, calibration_ramp_mean=False, zero_bias_start_scale=0.35,
                **{k: v for k, v in PURE_YAW_DR_DEFAULTS.items()},
            )
            with ExitStack() as stack:
                env, _wenv, L, _rec, _hw, _dig, _ext, mobj_rand, cam_id = build_multiobj_rgb_env(
                    env_args, tmp / "vis_check", stack, device=dev, split="train"
                )
                g_env = OpenPalmGoalEnv(env_args, tmp / "vis_check", stack, batch_worlds=4, device=dev)
                # Ensure envs 0..3 got 4 distinct objects
                self.assertEqual(len(set(mobj_rand.obj_idx.cpu().tolist())), 4)
                q1 = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).expand(4, -1)
                q2 = F.normalize(torch.tensor([[0.7, 0.5, -0.3, 0.4]], device=dev), dim=-1).expand(4, -1)
                g1 = g_env.render_goal_rgbd(mobj_rand.obj_idx, mobj_rand.mat_idx, q1, training=False)
                g2 = g_env.render_goal_rgbd(mobj_rand.obj_idx, mobj_rand.mat_idx, q2, training=False)
                self.assertGreater(float((g1 - g2).abs().mean().item()), 1e-3, "OpenPalmGoalEnv sensor did not update!")
                self.assertGreater(float((g1[0] - g1[1]).abs().mean().item()), 1e-3, "Different per-world meshes look identical!")

            # 2. Mini 4ch pretrain
            p_args = pre_ap().parse_args(["train", "--out", str(tmp / "pt"), "--smoke", "--device", "cuda:0"])
            p_res = run_pretrain(p_args)
            self.assertTrue(Path(p_res["ckpt"]).is_file())

            # 3. Mini RL closed_loop with frozen 4ch encoder + readout
            t_args = tr_ap().parse_args([
                "train", "--out", str(tmp / "rl"), "--smoke", "--skip-admit-wait", "--device", "cuda:0",
                "--vis-encoder-ckpt", str(p_res["ckpt"]), "--self-contact-weight", "0.0",
            ])
            t_res = run_training(t_args)
            self.assertEqual(t_res["updates"], 20)
            self.assertTrue(Path(t_res["actor_ckpt"]).is_file())

            # 4. Zero-privileged OOD eval + MP4 export
            mp4_out = tmp / "ood_eval.mp4"
            e_res = evaluate_checkpoint(
                t_res["actor_ckpt"], split="ood", worlds=6, seconds=1.0, max_goal_deg=180.0,
                device="cuda:0", out_dir=tmp / "eval", out_video=mp4_out, skip_admit=True,
            )
            self.assertTrue(mp4_out.is_file() and mp4_out.stat().st_size > 1000)
            self.assertTrue(torch.isfinite(torch.tensor(e_res["mean_geodesic_err_deg"])))
            print(f"[PASS] test_05_multiobj_end2end_gpu_smoke OOD_err={e_res['mean_geodesic_err_deg']:.1f}deg", flush=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

