"""On-policy fine-tuning for 4-channel [RGB, DeltaD(d_palm)] E_vis + RelRotProbe + ShapeProbe.

Closes the offline-to-online tripod finger-occlusion gap and expands RelRotProbe
trust region from ~75 deg to ~85+ deg (with wide soft gate 0.20 + 0.80 * sigmoid):
  1. Rolls out the Stage 1 Multi-Object full-180deg Teacher (`teacher_multiobj_best.pt`)
     across 24 seen train objects (and read-only 6 held-out OOD objects for validation).
  2. Warm-starts `VisualEncoder4Ch`, `RelRotProbe`, `ShapeProbe`, `VelProbe` from
     `multiobj_pretrain_v5_s42/multiobj_encoder_pretrained.pt` and evaluates Epoch 0 OOD.
  3. Fine-tunes for 20 epochs with 50% clean triplets + 50% matched photometric-augmented
     triplets (D405PhotometricAugmenter + sensor depth noise), `w_cont=6.0`, and wider
     `vis_gate`, saving the best checkpoint to `runs/multiobj_pretrain_v6_onpolicy/`.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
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

DEFAULT_INIT_CKPT = PARENT / "runs" / "multiobj_pretrain_v5_s42" / "multiobj_encoder_pretrained.pt"
DEFAULT_TEACHER_CKPT = PARENT / "runs" / "so3_multiobj_teacher_ppo_s42" / "ckpt" / "teacher_multiobj_best.pt"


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
    ap.add_argument("--init-ckpt", type=Path, default=DEFAULT_INIT_CKPT)
    ap.add_argument("--teacher-ckpt", type=Path, default=DEFAULT_TEACHER_CKPT)
    ap.add_argument("--out", type=Path, default=PARENT / "runs" / "multiobj_pretrain_v6_onpolicy")
    ap.add_argument("--gpu", default="auto")
    ap.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--envs", type=int, default=96)
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--ood-envs", type=int, default=24)
    ap.add_argument("--ood-steps", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--eta-min", type=float, default=2.0e-5)
    ap.add_argument("--img-height", type=int, default=DEFAULT_MULTIOBJ_HW[0])
    ap.add_argument("--img-width", type=int, default=DEFAULT_MULTIOBJ_HW[1])
    ap.add_argument("--d405-fovy", type=float, default=D405_FOVY_DEG)
    ap.add_argument("--d405-pos-jitter-mm", type=float, default=8.0)
    ap.add_argument("--d405-rot-jitter-deg", type=float, default=3.5)
    ap.add_argument("--depth-mask-max-m", type=float, default=0.25)
    ap.add_argument("--untextured-prob", type=float, default=0.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--w-cont", type=float, default=6.0)
    ap.add_argument("--tb", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--plant-archive", type=Path, default=DEFAULT_PLANT_ARCHIVE)
    ap.add_argument("--plant-parameter-dir", type=Path, default=DEFAULT_PLANT_PARAM_DIR)
    ap.add_argument("--hardware-calibration", type=Path, default=DEFAULT_CALIBRATION)
    ap.add_argument("--hardware-calibration-multiboot", type=Path, default=DEFAULT_CALIBRATION_MULTIBOOT)
    add_pure_yaw_dr_args(ap)
    return ap


def _collect_onpolicy_split_dataset(
    env_args_template: argparse.Namespace,
    teacher_ckpt: Path,
    *,
    split: str,
    N: int,
    T: int,
    img_hw: tuple[int, int],
    dev: str,
    seed: int,
    untextured_prob: float,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from in_hand_rotation_mjlab.world_model import record as R
    from in_hand_rotation_mjlab.world_model.policy import Actor
    from pose_observation import CubePoseCamera, PoseHistory
    import so3_task
    from so3_rgb_task import quat_mul, quat_to_matrix, rot6d_to_matrix, state_quat_to_rot6d, state_slices_rot6d
    from multiobj.multiobj_env import OpenPalmGoalEnv, build_multiobj_rgb_env, read_d405_rgbd_4ch

    H, W = img_hw
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"mobj_onpolicy_{split}_"))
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

        ck_t = torch.load(teacher_ckpt, map_location="cpu", weights_only=False)
        teacher = Actor.from_checkpoint(ck_t).to(dev).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

        with ExitStack() as stack:
            env, wenv, L, _rec, _hw, _dig, _ext, mobj_rand, cam_id = build_multiobj_rgb_env(
                ns,
                tmp_dir,
                stack,
                device=dev,
                split=split,
                grouped_per_env=True,
                untextured_prob=untextured_prob,
                enable_camera=True,
            )
            goal_env = OpenPalmGoalEnv(ns, tmp_dir, stack, batch_worlds=min(48, N), device=dev)
            sl = state_slices_rot6d(L.nj)
            robot = env.scene["robot"]
            q_default = robot.data.default_joint_pos[0, L.term.target_ids].clone().to(dev)
            base_task = so3_task.SO3Task(L.nj, q_default, L.base_p[0].clone(), L.base_q[0].clone(), env.step_dt)

            cam_cfg_t = dict(ck_t["cube_pose_camera"])
            cam_frames_t = int(ck_t["cube_pose_history_frames"])
            camera = CubePoseCamera(env, L, cam_cfg_t, seed + 931, disabled=False)
            camera_history = PoseHistory(robot.data.joint_pos, cam_frames_t)
            camera_history.push(camera.observe())

            obs_raw = wenv.get_observations()
            obs_dict = obs_raw[0] if isinstance(obs_raw, tuple) else obs_raw
            s_raw = R.read_state(env, L)

            goal_rng = torch.Generator(device=dev).manual_seed(seed + 4242)
            cur_goal_q = so3_task.sample_so3_goals(
                s_raw[:, base_task.S["quat"]],
                math.radians(150.0),
                math.radians(35.0),
                device=dev,
                full_so3_prob=0.55,
                generator=goal_rng,
            )

            cube = env.scene["cube"]
            anchor_pos = cube.data.root_link_pos_w.clone()
            open_palm_env = (torch.arange(N, device=dev) % 24 == 0).unsqueeze(-1)
            steps_since_goal = torch.zeros(N, dtype=torch.long, device=dev)

            print(
                f"[multiobj_onpolicy] collecting split={split!r}: {T}x{N}={T*N} frames ({H}x{W})",
                flush=True,
            )
            with torch.no_grad():
                for t in range(T):
                    teacher_ob = torch.cat(
                        (
                            obs_dict["actor"],
                            camera_history.observation(),
                            so3_task.goal_obs_from_pose_packet(camera_history.history[:, -1, :], cur_goal_q),
                        ),
                        dim=-1,
                    )
                    act_t = teacher(teacher_ob).clamp(-1.0, 1.0)
                    act_calm = (0.08 * torch.randn_like(act_t)).clamp(-1.0, 1.0)
                    act = torch.where(open_palm_env, act_calm, act_t)

                    obs_next, _rew, dones, _ex = wenv.step(act)
                    d = dones.bool()
                    obs_dict = obs_next[0] if isinstance(obs_next, tuple) else obs_next
                    camera_history.push(camera.observe(d), d)

                    s_raw = R.read_state(env, L)
                    s_r6 = state_quat_to_rot6d(s_raw, nj=L.nj)
                    q_cur_hand = F.normalize(s_raw[:, 3 * L.nj + 3 : 3 * L.nj + 7], dim=-1)
                    steps_since_goal += 1

                    # Rotate teacher target cleanly upon reset, completion (< 22 deg), or 80 steps
                    err_teacher = so3_task.geodesic_error(q_cur_hand, cur_goal_q)
                    need_goal = d | (err_teacher < math.radians(22.0)) | (steps_since_goal >= 80)
                    if need_goal.any():
                        ids_g = need_goal.nonzero(as_tuple=False).squeeze(-1)
                        cur_goal_q[ids_g] = so3_task.sample_so3_goals(
                            q_cur_hand[ids_g],
                            math.radians(150.0),
                            math.radians(35.0),
                            device=dev,
                            full_so3_prob=0.55,
                            generator=goal_rng,
                        )
                        steps_since_goal[ids_g] = 0

                    R_cur_hand = rot6d_to_matrix(s_r6[:, sl.or6])
                    p_cur_hand = s_r6[:, sl.oq]
                    vw_hand = torch.cat((s_r6[:, sl.ov], s_r6[:, sl.ow]), dim=-1)

                    rgbd_chunks = []
                    for s0 in range(0, N, 256):
                        s1 = min(s0 + 256, N)
                        rgbd_chunks.append(
                            read_d405_rgbd_4ch(
                                env,
                                L,
                                cam_id,
                                out_hw=img_hw,
                                depth_mask_max_m=float(ns.depth_mask_max_m),
                                slice_bounds=(s0, s1),
                            )
                        )
                    rgbd_t = torch.cat(rgbd_chunks, dim=0)

                    # Sample diverse open-palm goal views:
                    # 45% Haar SO(3) (global contrastive), 40% within 0..85 deg (wide probe), 15% teacher target
                    q_unif = F.normalize(torch.randn(N, 4, device=dev), dim=-1)
                    axis = F.normalize(torch.randn(N, 3, device=dev), dim=-1, eps=1e-8)
                    u_ang = torch.rand(N, device=dev)
                    angle = torch.where(
                        u_ang < 0.15,
                        (u_ang / 0.15) * math.radians(12.0),
                        ((u_ang - 0.15) / 0.85) * math.radians(85.0),
                    )
                    half = 0.5 * angle
                    dq = torch.cat((torch.cos(half).unsqueeze(-1), axis * torch.sin(half).unsqueeze(-1)), dim=-1)
                    q_near = F.normalize(quat_mul(dq, q_cur_hand), dim=-1)

                    u_mix = torch.rand(N, device=dev).unsqueeze(-1)
                    q_goal_hand = torch.where(
                        u_mix < 0.45,
                        q_unif,
                        torch.where(u_mix < 0.85, q_near, cur_goal_q),
                    )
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
                    if t > 0:
                        same_obj = obj_id_all[t] == obj_id_all[t - 1]
                        valid_pair[t - 1] = (~d.cpu()) & in_hand_mask[t - 1] & in_hand_cur & same_obj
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


def _compute_onpolicy_loss(
    vis_encoder: Any,
    rel_probe: Any,
    shape_probe: Any,
    vel_probe: Any,
    rgbd_prev: Any,
    rgbd_cur: Any,
    rgbd_goal: Any,
    R_cur: Any,
    R_goal: Any,
    p_gt: Any,
    bbox_gt: Any,
    v_gt: Any,
    w_gt: Any,
    *,
    R_prev: Any = None,
    sym_ids: Any = None,
    alpha: float = 1.0,
    w_cont: float = 6.0,
    w_dir_rel: float = 1.5,
    w_temp_rel: float = 1.5,
    w_neg: float = 4.0,
    w_var: float = 1.0,
) -> tuple[Any, dict[str, float]]:
    import torch
    import torch.nn.functional as F
    from so3_rgb_task import geodesic_error_matrix, matrix_to_rot6d, rot6d_to_matrix
    from multiobj.multiobj_networks import unit_vec
    from multiobj.object_pool import align_with_symmetry

    B = rgbd_cur.shape[0]
    z_raw_all = vis_encoder(torch.cat((rgbd_prev, rgbd_cur, rgbd_goal), dim=0))
    z_raw_prev, z_raw_cur, z_raw_goal = z_raw_all.split(B, dim=0)

    z_u_prev = unit_vec(z_raw_prev.float())
    z_u_cur = unit_vec(z_raw_cur.float())
    z_u_goal = unit_vec(z_raw_goal.float())

    Rc_f = R_cur.float()
    Rg_f = R_goal.float()
    d_theta, R_rel_star = align_with_symmetry(Rc_f, Rg_f, sym_ids=sym_ids)
    target_sim = torch.exp(-float(alpha) * d_theta)
    dot = (z_u_cur * z_u_goal).sum(dim=-1)
    l_cont = float(w_cont) * F.mse_loss(dot, target_sim)

    if B >= 4 and float(w_neg) > 0.0:
        sim_mat = z_u_cur @ z_u_goal.transpose(-2, -1)
        off = ~torch.eye(B, device=z_u_cur.device, dtype=torch.bool)
        l_neg = float(w_neg) * F.relu(sim_mat[off] - 0.10).pow(2).mean()
    else:
        l_neg = l_cont.new_zeros(())

    pred_rel_r6 = rel_probe(z_u_cur, z_u_goal).float()
    gt_rel_r6 = matrix_to_rot6d(R_rel_star)
    R_rel_hat = rot6d_to_matrix(pred_rel_r6)
    vis_gate = 0.20 + 0.80 * torch.sigmoid((math.radians(85.0) - d_theta) / math.radians(15.0))
    per_rel = (pred_rel_r6 - gt_rel_r6).pow(2).mean(dim=-1) + 1.5 * (R_rel_hat - R_rel_star).pow(2).sum(dim=(-2, -1))
    l_dir_rel = float(w_dir_rel) * (per_rel * vis_gate).sum() / vis_gate.sum().clamp_min(1.0)

    if R_prev is not None:
        Rp_f = R_prev.float()
        _d_step, R_step_gt = align_with_symmetry(Rp_f, Rc_f, sym_ids=sym_ids)
        pred_step_r6 = rel_probe(z_u_prev, z_u_cur).float()
        gt_step_r6 = matrix_to_rot6d(R_step_gt)
        R_step_hat = rot6d_to_matrix(pred_step_r6)
        l_temp_rel = float(w_temp_rel) * (
            F.mse_loss(pred_step_r6, gt_step_r6) + 1.5 * (R_step_hat - R_step_gt).pow(2).sum(dim=(-2, -1)).mean()
        )
    else:
        l_temp_rel = l_dir_rel.new_zeros(())

    pred_shape = shape_probe(z_u_cur).float()
    pred_vel = vel_probe(z_u_prev, z_u_cur).float()
    l_pos = 100.0 * F.mse_loss(pred_shape[:, :3], p_gt.float())
    l_bbox = 50.0 * F.mse_loss(pred_shape[:, 3:6], bbox_gt.float())
    l_vel = 0.05 * (F.mse_loss(pred_vel[:, :3], v_gt.float()) + F.mse_loss(pred_vel[:, 3:6], w_gt.float()))
    l_phys = l_pos + l_bbox + l_vel

    z_cat_f = torch.cat((z_raw_cur.float(), z_raw_goal.float()), dim=0)
    std_vec = torch.sqrt(z_cat_f.var(dim=0, unbiased=False) + 1e-4)
    l_var = float(w_var) * F.relu(0.75 - std_vec).mean()
    total_loss = l_cont + l_neg + l_dir_rel + l_temp_rel + l_phys + l_var

    with torch.no_grad():
        err_all_deg = geodesic_error_matrix(R_rel_hat, R_rel_star) * (180.0 / math.pi)
        rel_rot_deg = float(err_all_deg.mean().item())
        near_mask = d_theta <= math.radians(65.0)
        rel_rot_near_deg = float(err_all_deg[near_mask].mean().item()) if bool(near_mask.any().item()) else rel_rot_deg
        mask_85 = d_theta <= math.radians(85.0)
        rel_rot_85_deg = float(err_all_deg[mask_85].mean().item()) if bool(mask_85.any().item()) else rel_rot_deg
        temp_rot_deg = (
            float((geodesic_error_matrix(R_step_hat, R_step_gt).mean() * 180.0 / math.pi).item())
            if R_prev is not None
            else 0.0
        )
        pos_mm = float(((pred_shape[:, :3] - p_gt.float()).norm(dim=-1).mean() * 1e3).item())
        bbox_mm = float(((pred_shape[:, 3:6] - bbox_gt.float()).abs().mean() * 1e3).item())
        d_c = dot - dot.mean()
        t_c = target_sim - target_sim.mean()
        dot_corr = float(((d_c * t_c).sum() / (d_c.norm() * t_c.norm()).clamp_min(1e-8)).item())
        z_std = float(z_raw_cur.float().std(dim=0).mean().item())

    return total_loss, {
        "l_tot": float(total_loss.detach().item()),
        "dot_corr": dot_corr,
        "rel_rot_deg": rel_rot_deg,
        "rel_rot_near_deg": rel_rot_near_deg,
        "rel_rot_85_deg": rel_rot_85_deg,
        "temp_rot_deg": temp_rot_deg,
        "pos_mm": pos_mm,
        "bbox_mm": bbox_mm,
        "z_std": z_std,
    }


def _eval_ood(
    vis_encoder: Any,
    rel_probe: Any,
    shape_probe: Any,
    vel_probe: Any,
    ood_data: dict[str, Any],
    ood_idx: Any,
    *,
    batch_size: int,
    dev: str,
    alpha: float,
    w_cont: float,
    use_bf16: bool,
) -> dict[str, float]:
    import torch
    from multiobj.pretrain_multiobj_encoder import _decode_4ch

    vis_encoder.eval()
    rel_probe.eval()
    shape_probe.eval()
    vel_probe.eval()
    acc: dict[str, list[float]] = {
        "dot_corr": [],
        "rel_rot_near_deg": [],
        "rel_rot_85_deg": [],
        "temp_rot_deg": [],
        "rel_rot_deg": [],
        "pos_mm": [],
        "bbox_mm": [],
        "z_std": [],
        "l_tot": [],
    }
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        for i0 in range(0, len(ood_idx), batch_size):
            mb = ood_idx[i0 : i0 + batch_size]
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
            _l, m = _compute_onpolicy_loss(
                vis_encoder,
                rel_probe,
                shape_probe,
                vel_probe,
                im_p,
                im_c,
                im_g,
                R_cur,
                R_goal,
                p_gt,
                bbox_gt,
                vw[:, :3],
                vw[:, 3:6],
                R_prev=R_prev,
                sym_ids=sym_ids,
                alpha=alpha,
                w_cont=w_cont,
            )
            for k in acc:
                acc[k].append(m[k])
    return {k: float(sum(v) / max(len(v), 1)) for k, v in acc.items()}


def run_finetune(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from so3_rgb_task import D405PhotometricAugmenter
    from multiobj.multiobj_env import DELTA_D_SCALE_M, NOMINAL_D_PALM_M
    from multiobj.multiobj_networks import RelRotProbe, ShapeProbe, VelProbe, VisualEncoder4Ch
    from multiobj.pretrain_multiobj_encoder import _augment_4ch_triplet, _decode_4ch

    if args.smoke:
        args.envs = 24
        args.steps = 20
        args.ood_envs = 6
        args.ood_steps = 16
        args.epochs = 2
        args.batch_size = 64
        args.tb = False

    dev = args.device
    torch.manual_seed(int(args.seed))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    img_hw = (int(args.img_height), int(args.img_width))

    env_template = argparse.Namespace(
        envs=int(args.envs),
        seed=int(args.seed),
        img_height=int(args.img_height),
        img_width=int(args.img_width),
        d405_fovy=float(args.d405_fovy),
        d405_pos_jitter_mm=float(args.d405_pos_jitter_mm),
        d405_rot_jitter_deg=float(args.d405_rot_jitter_deg),
        depth_mask_max_m=float(args.depth_mask_max_m),
        plant_archive=args.plant_archive,
        plant_parameter_dir=args.plant_parameter_dir,
        hardware_calibration=args.hardware_calibration,
        hardware_calibration_multiboot=args.hardware_calibration_multiboot,
        calibration_bias_margin_deg=0.5,
        calibration_ramp_mean=False,
        zero_bias_start_scale=1.0,
        **{k: v for k, v in PURE_YAW_DR_DEFAULTS.items()},
    )

    tr_data = _collect_onpolicy_split_dataset(
        env_template,
        args.teacher_ckpt,
        split="train",
        N=int(args.envs),
        T=int(args.steps),
        img_hw=img_hw,
        dev=dev,
        seed=int(args.seed),
        untextured_prob=float(args.untextured_prob),
    )
    ood_data = _collect_onpolicy_split_dataset(
        env_template,
        args.teacher_ckpt,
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
    print(f"[multiobj_onpolicy] train_pairs={len(tr_idx)}, ood_pairs={len(ood_idx)}", flush=True)

    if str(dev).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            for d_split in (tr_data, ood_data):
                for key, val in list(d_split.items()):
                    if isinstance(val, torch.Tensor):
                        d_split[key] = val.to(dev)
            tr_idx = tr_idx.to(dev)
            ood_idx = ood_idx.to(dev)
            print("[multiobj_onpolicy] cached uint8/int8 datasets on GPU", flush=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            for d_split in (tr_data, ood_data):
                for key, val in list(d_split.items()):
                    if isinstance(val, torch.Tensor):
                        d_split[key] = val.cpu()
            tr_idx = tr_idx.cpu()
            ood_idx = ood_idx.cpu()
            print("[multiobj_onpolicy] GPU cache OOM, using CPU streaming", flush=True)

    payload = torch.load(Path(args.init_ckpt), map_location="cpu", weights_only=False)
    d_z = int(payload.get("d_z", 128))
    rel_hidden = int(payload.get("rel_hidden", 384))
    vis_encoder = VisualEncoder4Ch(d_z=d_z, img_hw=img_hw).to(dev)
    vis_encoder.load_state_dict(payload["vis_encoder"], strict=True)
    rel_probe = RelRotProbe(d_z=d_z, hidden=rel_hidden).to(dev)
    rel_probe.load_state_dict(payload["rel_rot_probe"], strict=True)
    shape_probe = ShapeProbe(d_z=d_z, hidden=256).to(dev)
    shape_probe.load_state_dict(payload["shape_probe"], strict=True)
    vel_probe = VelProbe(d_z=d_z, hidden=192).to(dev)
    vel_probe.load_state_dict(payload["vel_probe"], strict=True)

    aug = D405PhotometricAugmenter(enabled=True, hole_prob=0.30).to(dev)
    aug.bg_clutter_prob = 0.35

    params = (
        list(vis_encoder.parameters())
        + list(rel_probe.parameters())
        + list(shape_probe.parameters())
        + list(vel_probe.parameters())
    )
    opt = torch.optim.AdamW(params, lr=float(args.lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, int(args.epochs)), eta_min=float(args.eta_min)
    )

    use_bf16 = str(dev).startswith("cuda")
    ep0 = _eval_ood(
        vis_encoder,
        rel_probe,
        shape_probe,
        vel_probe,
        ood_data,
        ood_idx,
        batch_size=int(args.batch_size),
        dev=dev,
        alpha=float(args.alpha),
        w_cont=float(args.w_cont),
        use_bf16=use_bf16,
    )
    print(
        f"[multiobj_onpolicy] ep 00 (init v5 on-policy OOD) | "
        f"dot {ep0['dot_corr']:.3f} near65 {ep0['rel_rot_near_deg']:.1f}deg "
        f"near85 {ep0['rel_rot_85_deg']:.1f}deg all {ep0['rel_rot_deg']:.1f}deg "
        f"temp {ep0['temp_rot_deg']:.1f}deg pos {ep0['pos_mm']:.1f}mm bbox {ep0['bbox_mm']:.1f}mm z_std {ep0['z_std']:.3f}",
        flush=True,
    )

    best_score = float("inf")
    best_metrics: dict[str, Any] = {}
    ckpt_path = out / "multiobj_encoder_pretrained.pt"
    log_path = out / "finetune_log.jsonl"
    tb_writer = None
    if bool(getattr(args, "tb", True)):
        from torch.utils.tensorboard import SummaryWriter

        tb_writer = SummaryWriter(log_dir=str(out / "tb"))

    try:
        with log_path.open("w") as log_f:
            log_f.write(json.dumps({"epoch": 0, **{f"ood_{k}": v for k, v in ep0.items()}}) + "\n")
            log_f.flush()
            for epoch in range(1, int(args.epochs) + 1):
                vis_encoder.train()
                rel_probe.train()
                shape_probe.train()
                vel_probe.train()

                perm = tr_idx[torch.randperm(len(tr_idx), device=tr_idx.device)]
                tr_losses, tr_dot_corrs, tr_near_rots, tr_85_rots = [], [], [], []
                for i0 in range(0, len(perm), int(args.batch_size)):
                    mb = perm[i0 : i0 + int(args.batch_size)]
                    ts, es = mb[:, 0], mb[:, 1]
                    im_p = _decode_4ch(tr_data["obs_rgb_u8"][ts, es], tr_data["obs_dd_i8"][ts, es], dev)
                    im_c = _decode_4ch(tr_data["obs_rgb_u8"][ts + 1, es], tr_data["obs_dd_i8"][ts + 1, es], dev)
                    im_g = _decode_4ch(tr_data["goal_rgb_u8"][ts + 1, es], tr_data["goal_dd_i8"][ts + 1, es], dev)

                    # 50% clean triplets + 50% matched triplet photometric augmentation
                    half = im_c.shape[0] // 2
                    if half < im_c.shape[0]:
                        ap_p, ap_c, ap_g = _augment_4ch_triplet(aug, im_p[half:], im_c[half:], im_g[half:])
                        im_p = torch.cat((im_p[:half], ap_p), dim=0)
                        im_c = torch.cat((im_c[:half], ap_c), dim=0)
                        im_g = torch.cat((im_g[:half], ap_g), dim=0)

                    R_prev = tr_data["r_cur"][ts, es].to(dev)
                    R_cur = tr_data["r_cur"][ts + 1, es].to(dev)
                    R_goal = tr_data["r_goal"][ts + 1, es].to(dev)
                    p_gt = tr_data["p_palm"][ts + 1, es].to(dev)
                    bbox_gt = tr_data["bbox"][ts + 1, es].to(dev)
                    vw = tr_data["vel_vw"][ts + 1, es].to(dev)
                    sym_ids = tr_data["sym_id"][ts + 1, es].to(dev)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        loss, m_tr = _compute_onpolicy_loss(
                            vis_encoder,
                            rel_probe,
                            shape_probe,
                            vel_probe,
                            im_p,
                            im_c,
                            im_g,
                            R_cur,
                            R_goal,
                            p_gt,
                            bbox_gt,
                            vw[:, :3],
                            vw[:, 3:6],
                            R_prev=R_prev,
                            sym_ids=sym_ids,
                            alpha=float(args.alpha),
                            w_cont=float(args.w_cont),
                        )
                    opt.zero_grad(set_to_none=True)
                    loss.float().backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    tr_losses.append(float(loss.item()))
                    tr_dot_corrs.append(m_tr["dot_corr"])
                    tr_near_rots.append(m_tr["rel_rot_near_deg"])
                    tr_85_rots.append(m_tr["rel_rot_85_deg"])

                sched.step()
                ood_m = _eval_ood(
                    vis_encoder,
                    rel_probe,
                    shape_probe,
                    vel_probe,
                    ood_data,
                    ood_idx,
                    batch_size=int(args.batch_size),
                    dev=dev,
                    alpha=float(args.alpha),
                    w_cont=float(args.w_cont),
                    use_bf16=use_bf16,
                )

                row = {
                    "epoch": epoch,
                    "train_loss": float(sum(tr_losses) / max(len(tr_losses), 1)),
                    "tr_dot_corr": float(sum(tr_dot_corrs) / max(len(tr_dot_corrs), 1)),
                    "tr_near_rot": float(sum(tr_near_rots) / max(len(tr_near_rots), 1)),
                    "tr_85_rot": float(sum(tr_85_rots) / max(len(tr_85_rots), 1)),
                    "ood_dot_corr": ood_m["dot_corr"],
                    "ood_rel_rot_near_deg": ood_m["rel_rot_near_deg"],
                    "ood_rel_rot_85_deg": ood_m["rel_rot_85_deg"],
                    "ood_temp_rot_deg": ood_m["temp_rot_deg"],
                    "ood_rel_rot_deg": ood_m["rel_rot_deg"],
                    "ood_pos_mm": ood_m["pos_mm"],
                    "ood_bbox_mm": ood_m["bbox_mm"],
                    "z_std": ood_m["z_std"],
                    "lr": float(opt.param_groups[0]["lr"]),
                }
                log_f.write(json.dumps(row) + "\n")
                log_f.flush()
                if tb_writer is not None:
                    for k_tb in (
                        "train_loss",
                        "tr_dot_corr",
                        "tr_near_rot",
                        "tr_85_rot",
                        "ood_dot_corr",
                        "ood_rel_rot_near_deg",
                        "ood_rel_rot_85_deg",
                        "ood_temp_rot_deg",
                        "ood_rel_rot_deg",
                        "ood_pos_mm",
                        "ood_bbox_mm",
                        "z_std",
                    ):
                        tb_writer.add_scalar(f"multiobj_onpolicy/{k_tb}", row[k_tb], epoch)
                    tb_writer.flush()

                print(
                    f"[multiobj_onpolicy] ep {epoch:02d}/{args.epochs} | loss {row['train_loss']:.3f} | "
                    f"TR dot {row['tr_dot_corr']:.3f} n65 {row['tr_near_rot']:.1f} n85 {row['tr_85_rot']:.1f} | "
                    f"OOD dot {row['ood_dot_corr']:.3f} n65 {row['ood_rel_rot_near_deg']:.1f}deg "
                    f"n85 {row['ood_rel_rot_85_deg']:.1f}deg all {row['ood_rel_rot_deg']:.1f}deg "
                    f"temp {row['ood_temp_rot_deg']:.1f}deg pos {row['ood_pos_mm']:.1f}mm "
                    f"bbox {row['ood_bbox_mm']:.1f}mm z_std {row['z_std']:.3f}",
                    flush=True,
                )

                score = row["ood_rel_rot_near_deg"] + 0.35 * row["ood_rel_rot_85_deg"] - 25.0 * row["ood_dot_corr"]
                if score < best_score:
                    best_score = score
                    best_metrics = dict(row)
                    torch.save(
                        {
                            "recipe": "revo3_d405_multiobj_4ch_pretrained_onpolicy",
                            "epoch": epoch,
                            "vis_encoder": {k: v.detach().cpu() for k, v in vis_encoder.state_dict().items()},
                            "rel_rot_probe": {k: v.detach().cpu() for k, v in rel_probe.state_dict().items()},
                            "shape_probe": {k: v.detach().cpu() for k, v in shape_probe.state_dict().items()},
                            "vel_probe": {k: v.detach().cpu() for k, v in vel_probe.state_dict().items()},
                            "d_z": d_z,
                            "rel_hidden": rel_hidden,
                            "alpha": float(args.alpha),
                            "img_hw": tuple(int(v) for v in img_hw),
                            "d_palm_nominal_m": float(NOMINAL_D_PALM_M),
                            "delta_d_scale_m": float(DELTA_D_SCALE_M),
                            "depth_mask_max_m": float(args.depth_mask_max_m),
                            "ood_rel_rot_deg": row["ood_rel_rot_deg"],
                            "ood_rel_rot_near_deg": row["ood_rel_rot_near_deg"],
                            "ood_rel_rot_85_deg": row["ood_rel_rot_85_deg"],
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

    return {
        "ckpt": str(ckpt_path),
        "ep0_ood": ep0,
        "best_ood": best_metrics,
        "ood_near65_delta_deg": float(best_metrics["ood_rel_rot_near_deg"] - ep0["rel_rot_near_deg"]),
        "ood_near85_delta_deg": float(best_metrics["ood_rel_rot_85_deg"] - ep0["rel_rot_85_deg"]),
        "ood_dot_corr_delta": float(best_metrics["ood_dot_corr"] - ep0["dot_corr"]),
    }


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.device.startswith("cuda"):
        from portable import select_gpu

        gpu_idx = pick_idle_gpu(args.gpu)
        select_gpu(gpu_idx)
        args.gpu = gpu_idx
    res = run_finetune(args)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
