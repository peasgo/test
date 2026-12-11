"""High-Resolution Dual-Branch 4ch [RGB, DeltaD] Pretraining (`v7_dual_roi`).

Addresses the visual bottleneck identified in v5/v6:
  1. Palm-ROI crop (0:80, 16:112) + near-palm depth isolation (DeltaD < 0.45) strips
     table/wrist/cradle distractors so the object fills ~35%+ of pixels.
  2. Stride-4 backbone (`VisualEncoder4Ch arch_version=2`) keeps ~9x9 feature cells
     across the object instead of 3.5x3.5.
  3. GoalDex dual branches f_theta(I_t) and f_phi(I_goal) absorb hand-occlusion vs
     open-palm domain gap separately while enforcing hard 180-deg separation (L_far_sep).
  4. Collects physical hand rollouts using either the legacy controller or smooth
     random actions, training on 24 shapes and validating on 6 separate shapes.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import gc
import json
import math
import os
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
    from multiobj.object_pool import DEFAULT_ATLAS_SEED

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher-ckpt", type=Path, default=DEFAULT_TEACHER_CKPT)
    ap.add_argument("--collect-policy", choices=("teacher", "exploration"), default="teacher")
    ap.add_argument("--train-atlas-seed", type=int, default=DEFAULT_ATLAS_SEED)
    ap.add_argument("--train-atlas-count", type=int, default=None,
                    help="Exploration uses 32 by default. Legacy collection uses 8.")
    ap.add_argument("--val-atlas-seed", type=int, default=None,
                    help="Exploration uses 831127 by default. Legacy collection uses 1234.")
    ap.add_argument("--val-atlas-count", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--gpu", default="auto")
    ap.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--envs", type=int, default=168)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--ood-envs", type=int, default=24)
    ap.add_argument("--ood-steps", type=int, default=160)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=384)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--eta-min", type=float, default=2.0e-5)
    ap.add_argument("--d-z", type=int, choices=(128, 192), default=192)
    ap.add_argument("--rel-hidden", type=int, default=384)
    ap.add_argument("--img-height", type=int, default=DEFAULT_MULTIOBJ_HW[0])
    ap.add_argument("--img-width", type=int, default=DEFAULT_MULTIOBJ_HW[1])
    ap.add_argument("--d405-fovy", type=float, default=D405_FOVY_DEG)
    ap.add_argument("--d405-pos-jitter-mm", type=float, default=8.0)
    ap.add_argument("--d405-rot-jitter-deg", type=float, default=3.5)
    ap.add_argument("--depth-mask-max-m", type=float, default=0.25)
    ap.add_argument("--untextured-prob", type=float, default=0.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--w-cont", type=float, default=6.0)
    ap.add_argument("--w-far-sep", type=float, default=4.0)
    ap.add_argument("--init-ckpt", type=str, default="")
    ap.add_argument("--rel-gate-deg", type=float, default=90.0)
    ap.add_argument("--rel-gate-floor", type=float, default=0.0)
    ap.add_argument("--tb", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--plant-archive", type=Path, default=DEFAULT_PLANT_ARCHIVE)
    ap.add_argument("--plant-parameter-dir", type=Path, default=DEFAULT_PLANT_PARAM_DIR)
    ap.add_argument("--hardware-calibration", type=Path, default=DEFAULT_CALIBRATION)
    ap.add_argument("--hardware-calibration-multiboot", type=Path, default=DEFAULT_CALIBRATION_MULTIBOOT)
    add_pure_yaw_dr_args(ap)
    return ap


def _sample_hard_goal_mix(q_cur_hand: Any, dev: str) -> Any:
    """Sample positive-rich diverse goal orientations per frame:
      - 15% [0..12 deg] strong dot->1.0 anchor
      - 30% [12..70 deg] dense RelRotProbe supervision
      - 20% [70..110 deg] wide transition boundary
      - 25% uniform Haar SO(3)
      - 10% hard principal-axis 155..180 deg flips (X/Y/Z)
    """
    import torch
    import torch.nn.functional as F
    from so3_rgb_task import quat_mul

    N = q_cur_hand.shape[0]
    u = torch.rand(N, device=dev)

    ax_rand = F.normalize(torch.randn(N, 3, device=dev), dim=-1, eps=1e-8)
    ax_idx = torch.randint(0, 3, (N,), device=dev)
    signs = torch.where(torch.rand(N, device=dev) < 0.5, -1.0, 1.0)
    ax_prin = F.one_hot(ax_idx, num_classes=3).to(torch.float32) * signs.unsqueeze(-1)

    ang_ultra = torch.rand(N, device=dev) * math.radians(12.0)
    ang_near = math.radians(12.0) + torch.rand(N, device=dev) * math.radians(58.0)
    ang_mid = math.radians(70.0) + torch.rand(N, device=dev) * math.radians(40.0)
    ang_flip = math.radians(155.0) + torch.rand(N, device=dev) * math.radians(25.0)

    def _rot_q(ax: Any, ang: Any) -> Any:
        half = 0.5 * ang
        dq = torch.cat((torch.cos(half).unsqueeze(-1), ax * torch.sin(half).unsqueeze(-1)), dim=-1)
        return F.normalize(quat_mul(dq, q_cur_hand), dim=-1)

    q_ultra = _rot_q(ax_rand, ang_ultra)
    q_near = _rot_q(ax_rand, ang_near)
    q_mid = _rot_q(ax_rand, ang_mid)
    q_flip = _rot_q(ax_prin, ang_flip)
    q_unif = F.normalize(torch.randn(N, 4, device=dev), dim=-1)

    q_out = torch.where((u < 0.15).unsqueeze(-1), q_ultra, q_near)
    q_out = torch.where(((u >= 0.45) & (u < 0.65)).unsqueeze(-1), q_mid, q_out)
    q_out = torch.where(((u >= 0.65) & (u < 0.90)).unsqueeze(-1), q_unif, q_out)
    q_out = torch.where((u >= 0.90).unsqueeze(-1), q_flip, q_out)
    return q_out


class _ExplorationActions:
    """Independent bounded, low-pass-filtered random joint commands in each world."""

    def __init__(self, env_count: int, action_dim: int, device: str, seed: int):
        import torch
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.action = torch.zeros(env_count, action_dim, device=device)
        self.target = torch.zeros_like(self.action)
        self.remaining = torch.zeros(env_count, dtype=torch.long, device=device)

    def sample(self, calm_worlds: Any) -> Any:
        import torch
        refresh = self.remaining <= 0
        count = int(refresh.sum().item())
        if count:
            target = self.target.new_empty(count, self.target.shape[1])
            self.target[refresh] = target.uniform_(-0.60, 0.60, generator=self.rng)
            self.remaining[refresh] = torch.randint(4, 13, (count,), device=self.action.device, generator=self.rng)
        self.remaining -= 1
        self.action.lerp_(self.target, 0.24)
        return torch.where(calm_worlds, self.action * 0.15, self.action)

    def reset_done(self, done: Any) -> None:
        self.action[done] = 0.0
        self.remaining[done] = 0


class _LegacyRollout:
    def __init__(self, env: Any, wenv: Any, layout: Any, ckpt: Path, device: str, seed: int):
        import torch
        from in_hand_rotation_mjlab.world_model import record as R
        from in_hand_rotation_mjlab.world_model.policy import Actor
        from pose_observation import CubePoseCamera, PoseHistory
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.actor = Actor.from_checkpoint(blob).to(device).eval().requires_grad_(False)
        self.camera = CubePoseCamera(env, layout, dict(blob["cube_pose_camera"]), seed + 931, disabled=False)
        self.history = PoseHistory(env.scene["robot"].data.joint_pos, int(blob["cube_pose_history_frames"]))
        self.history.push(self.camera.observe())
        obs = wenv.get_observations()
        self.obs = obs[0] if isinstance(obs, tuple) else obs
        self.rng = torch.Generator(device=device).manual_seed(seed + 4242)
        self.device = device
        q = R.read_state(env, layout)[:, 3 * layout.nj + 3 : 3 * layout.nj + 7]
        self.goal = self._sample_goals(q)
        self.age = torch.zeros(len(q), dtype=torch.long, device=device)

    def _sample_goals(self, q: Any) -> Any:
        import so3_task
        return so3_task.sample_so3_goals(q, math.radians(170.0), math.radians(35.0),
                                         device=self.device, full_so3_prob=0.60, generator=self.rng)

    def sample(self, calm_worlds: Any) -> Any:
        import torch
        import so3_task
        packet_goal = so3_task.goal_obs_from_pose_packet(self.history.history[:, -1, :], self.goal)
        action = self.actor(torch.cat((self.obs["actor"], self.history.observation(), packet_goal), dim=-1)).clamp(-1, 1)
        return torch.where(calm_worlds, (0.08 * torch.randn_like(action)).clamp(-1, 1), action)

    def update(self, obs: Any, done: Any, q: Any) -> None:
        import so3_task
        self.obs = obs[0] if isinstance(obs, tuple) else obs
        self.history.push(self.camera.observe(done), done)
        self.age += 1
        replace = done | (so3_task.geodesic_error(q, self.goal) < math.radians(22.0)) | (self.age >= 75)
        if replace.any():
            self.goal[replace] = self._sample_goals(q[replace])
            self.age[replace] = 0


def _material_hashes(model: Any, slot_ids: Any) -> list[str]:
    from multiobj.object_pool import material_hashes
    return material_hashes(model, slot_ids.tolist())


def _collect_dual_split_dataset(
    env_args_template: argparse.Namespace,
    teacher_ckpt: Path | None,
    *,
    split: str,
    N: int,
    T: int,
    img_hw: tuple[int, int],
    dev: str,
    seed: int,
    untextured_prob: float,
    include_open_palm_envs: bool,
    collect_policy: str,
    atlas_seed: int,
    atlas_count: int,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from in_hand_rotation_mjlab.world_model import record as R
    from so3_rgb_task import quat_to_matrix, rot6d_to_matrix, state_quat_to_rot6d, state_slices_rot6d
    from multiobj.multiobj_env import OpenPalmGoalEnv, build_multiobj_rgb_env, read_d405_rgbd_4ch

    H, W = img_hw
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"mobj_v7_{split}_"))
    try:
        ns = argparse.Namespace(**vars(env_args_template))
        ns.envs = N
        ns.seed = seed
        ns.atlas_seed = atlas_seed
        ns.atlas_count = atlas_count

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
        slot_all = torch.zeros_like(obj_id_all)
        valid_pair = torch.zeros((T - 1, N), dtype=torch.bool, device="cpu")
        in_hand_mask = torch.zeros((T, N), dtype=torch.bool, device="cpu")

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
            goal_env = OpenPalmGoalEnv(ns, tmp_dir, stack, batch_worlds=min(64, N), device=dev, split=split)
            hashes = _material_hashes(env.sim.mj_model, mobj_rand.slot_to_mat_id)
            if hashes != _material_hashes(goal_env.env.sim.mj_model, goal_env.slot_to_mat_id):
                raise ValueError(f"Live and goal material slots refer to different textures in {split}")
            if len(mobj_rand.mat_ids_t) != atlas_count:
                raise ValueError(f"Expected {atlas_count} procedural materials in {split}")
            sl = state_slices_rot6d(L.nj)
            if collect_policy == "exploration":
                actions = _ExplorationActions(N, wenv.num_actions, dev, seed + 931)
            else:
                actions = _LegacyRollout(env, wenv, L, teacher_ckpt, dev, seed)

            cube = env.scene["cube"]
            anchor_pos = cube.data.root_link_pos_w.clone()
            open_palm_env = (
                ((torch.arange(N, device=dev) % 7 == 0).unsqueeze(-1))
                if include_open_palm_envs
                else torch.zeros((N, 1), dtype=torch.bool, device=dev)
            )
            print(
                f"[multiobj_v7] collecting {collect_policy} split={split!r}: {T}x{N}={T*N} frames "
                f"({H}x{W}), atlas_seed={atlas_seed}, count={atlas_count}",
                flush=True,
            )
            with torch.no_grad():
                for t in range(T):
                    teleported = False
                    if include_open_palm_envs and t > 0 and (t % 40 == 0) and bool(open_palm_env.any().item()):
                        # Refresh calm open-palm environments across full SO(3)
                        op_ids = open_palm_env.squeeze(-1).nonzero(as_tuple=False).squeeze(-1)
                        jitter_xyz = torch.stack(
                            (
                                (torch.rand(len(op_ids), device=dev) - 0.5) * 0.020,
                                (torch.rand(len(op_ids), device=dev) - 0.5) * 0.020,
                                -0.014 + torch.rand(len(op_ids), device=dev) * 0.036,
                            ),
                            dim=-1,
                        )
                        rand_q = F.normalize(torch.randn(len(op_ids), 4, device=dev), dim=-1)
                        cube.write_root_link_pose_to_sim(
                            torch.cat((anchor_pos[op_ids] + jitter_xyz, rand_q), dim=-1),
                            env_ids=op_ids,
                        )
                        cube.write_root_link_velocity_to_sim(torch.zeros(len(op_ids), 6, device=dev), env_ids=op_ids)
                        teleported = True

                    obs_next, _rew, dones, _ex = wenv.step(actions.sample(open_palm_env))
                    d = dones.bool()

                    s_raw = R.read_state(env, L)
                    s_r6 = state_quat_to_rot6d(s_raw, nj=L.nj)
                    q_cur_hand = F.normalize(s_raw[:, 3 * L.nj + 3 : 3 * L.nj + 7], dim=-1)
                    if collect_policy == "exploration":
                        actions.reset_done(d)
                    else:
                        actions.update(obs_next, d, q_cur_hand)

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

                    q_goal_hand = _sample_hard_goal_mix(q_cur_hand, dev)
                    cam_pos_b = env.sim.model.cam_pos[:, cam_id].clone()
                    cam_quat_b = env.sim.model.cam_quat[:, cam_id].clone()
                    rgbd_goal_t = goal_env.render_goal_rgbd(
                        mobj_rand.obj_idx,
                        mobj_rand.mat_idx,
                        q_goal_hand,
                        cam_pos_b,
                        cam_quat_b,
                        object_rgba=env.sim.model.geom_rgba[:, mobj_rand.vis_gid] if untextured_prob else None,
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
                    slot_all[t] = mobj_rand.mat_idx.cpu()

                    in_hand_cur = ((cube.data.root_link_pos_w - anchor_pos).norm(dim=-1) < 0.09).cpu()
                    in_hand_mask[t] = in_hand_cur
                    if t > 0:
                        same_obj = obj_id_all[t] == obj_id_all[t - 1]
                        no_tel = (~torch.from_numpy(open_palm_env.squeeze(-1).cpu().numpy())) if teleported else True
                        pair_ok = (~d.cpu()) & in_hand_mask[t - 1] & in_hand_cur & same_obj
                        if teleported:
                            pair_ok = pair_ok & no_tel
                        valid_pair[t - 1] = pair_ok
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    used_objects, obj_counts = obj_id_all[1:][valid_pair].unique(return_counts=True)
    used_slots, slot_counts = slot_all[1:][valid_pair].unique(return_counts=True)
    collection = {
        "split": split, "seed": seed, "worlds": N, "steps": T,
        "valid_pairs": int(valid_pair.sum()), "atlas_seed": atlas_seed, "atlas_count": atlas_count,
        "material_sha256_by_slot": hashes, "real_cube_slot": int(mobj_rand.real_cube_slot),
        "shape_pool": {obj.obj_id: obj.name for obj in mobj_rand.pool if obj.split == split},
        "valid_pairs_by_shape_id": dict(zip(used_objects.tolist(), obj_counts.tolist())),
        "valid_pairs_by_material_slot": dict(zip(used_slots.tolist(), slot_counts.tolist())),
        "untextured_probability": untextured_prob, "periodic_repositioning": include_open_palm_envs,
    }
    return {
        "collection": collection,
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


def _compute_dual_loss(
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
    w_far_sep: float = 4.0,
    rel_gate_deg: float = 90.0,
    rel_gate_floor: float = 0.0,
    w_dir_rel: float = 2.0,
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
    z_raw_prev, z_raw_cur, z_raw_goal_base = z_raw_all.split(B, dim=0)
    if getattr(vis_encoder, "goal_adapter", None) is not None:
        z_raw_goal = z_raw_goal_base + vis_encoder.goal_adapter(z_raw_goal_base)
    else:
        z_raw_goal = z_raw_goal_base

    z_u_prev = unit_vec(z_raw_prev.float())
    z_u_cur = unit_vec(z_raw_cur.float())
    z_u_goal = unit_vec(z_raw_goal.float())

    Rc_f = R_cur.float()
    Rg_f = R_goal.float()
    d_theta, R_rel_star = align_with_symmetry(Rc_f, Rg_f, sym_ids=sym_ids)
    target_sim = torch.exp(-float(alpha) * d_theta)
    dot = (z_u_cur * z_u_goal).sum(dim=-1)
    l_cont = float(w_cont) * F.mse_loss(dot, target_sim)

    # Anti-180-deg pseudo-symmetry penalty on >105 deg pairs
    far_mask = d_theta > math.radians(105.0)
    if float(w_far_sep) > 0.0 and bool(far_mask.any().item()):
        l_far_sep = float(w_far_sep) * F.relu(dot[far_mask] - target_sim[far_mask] - 0.04).pow(2).mean()
    else:
        l_far_sep = l_cont.new_zeros(())

    if B >= 4 and float(w_neg) > 0.0:
        sim_mat = z_u_cur @ z_u_goal.transpose(-2, -1)
        off = ~torch.eye(B, device=z_u_cur.device, dtype=torch.bool)
        l_neg = float(w_neg) * F.relu(sim_mat[off] - 0.08).pow(2).mean()
    else:
        l_neg = l_cont.new_zeros(())

    pred_rel_r6 = rel_probe(z_u_cur, z_u_goal).float()
    gt_rel_r6 = matrix_to_rot6d(R_rel_star)
    R_rel_hat = rot6d_to_matrix(pred_rel_r6)
    gate_width_deg = 14.0 if (float(rel_gate_floor) <= 0.0 and abs(float(rel_gate_deg) - 90.0) < 1e-6) else 16.0
    gate_floor = max(0.0, min(1.0, float(rel_gate_floor)))
    vis_gate = gate_floor + (1.0 - gate_floor) * torch.sigmoid(
        (math.radians(float(rel_gate_deg)) - d_theta) / math.radians(gate_width_deg)
    )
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

    std_cur = torch.sqrt(z_raw_cur.float().var(dim=0, unbiased=False) + 1e-4)
    std_goal = torch.sqrt(z_raw_goal.float().var(dim=0, unbiased=False) + 1e-4)
    l_var = float(w_var) * 0.5 * (F.relu(0.75 - std_cur).mean() + F.relu(0.75 - std_goal).mean())
    total_loss = l_cont + l_far_sep + l_neg + l_dir_rel + l_temp_rel + l_phys + l_var

    with torch.no_grad():
        err_all_deg = geodesic_error_matrix(R_rel_hat, R_rel_star) * (180.0 / math.pi)
        rel_rot_deg = float(err_all_deg.mean().item())
        near_mask = d_theta <= math.radians(65.0)
        rel_rot_near_deg = float(err_all_deg[near_mask].mean().item()) if bool(near_mask.any().item()) else rel_rot_deg
        mask_90 = d_theta <= math.radians(90.0)
        rel_rot_90_deg = float(err_all_deg[mask_90].mean().item()) if bool(mask_90.any().item()) else rel_rot_deg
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
        m_0_30 = d_theta <= math.radians(30.0)
        m_150_180 = d_theta >= math.radians(150.0)
        dot_0_30 = float(dot[m_0_30].mean().item()) if bool(m_0_30.any().item()) else float("nan")
        dot_150_180 = float(dot[m_150_180].mean().item()) if bool(m_150_180.any().item()) else float("nan")
        z_std = float(z_raw_cur.float().std(dim=0, unbiased=B > 1).mean().item())

    return total_loss, {
        "l_tot": float(total_loss.detach().item()),
        "dot_corr": dot_corr,
        "dot_0_30": dot_0_30,
        "dot_150_180": dot_150_180,
        "rel_rot_deg": rel_rot_deg,
        "rel_rot_near_deg": rel_rot_near_deg,
        "rel_rot_90_deg": rel_rot_90_deg,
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
    w_far_sep: float,
    rel_gate_deg: float,
    rel_gate_floor: float,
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
        "dot_0_30": [],
        "dot_150_180": [],
        "rel_rot_near_deg": [],
        "rel_rot_90_deg": [],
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
            _l, m = _compute_dual_loss(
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
                w_far_sep=w_far_sep,
                rel_gate_deg=rel_gate_deg,
                rel_gate_floor=rel_gate_floor,
            )
            for k in acc:
                if not math.isnan(m[k]):
                    acc[k].append(m[k])
    return {k: float(sum(v) / max(len(v), 1)) for k, v in acc.items()}


def run_pretrain_v2(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import warp as wp
    from so3_rgb_task import D405PhotometricAugmenter
    from multiobj.multiobj_env import DELTA_D_SCALE_M, NOMINAL_D_PALM_M
    from multiobj.multiobj_networks import RelRotProbe, ShapeProbe, VelProbe, VisualEncoder4Ch
    from multiobj.pretrain_multiobj_encoder import _augment_4ch_triplet, _decode_4ch
    from multiobj.object_pool import DEFAULT_ATLAS_SEED, UNSEEN_ATLAS_SEED

    if args.smoke:
        args.envs = 24
        args.steps = 20
        args.ood_envs = 6
        args.ood_steps = 16
        args.epochs = 2
        args.batch_size = 64
        args.tb = False

    exploration = args.collect_policy == "exploration"
    train_count = args.train_atlas_count if args.train_atlas_count is not None else (32 if exploration else 8)
    val_seed = args.val_atlas_seed if args.val_atlas_seed is not None else (831127 if exploration else DEFAULT_ATLAS_SEED)
    if UNSEEN_ATLAS_SEED in (args.train_atlas_seed, val_seed):
        raise ValueError("The sealed evaluation atlas seed cannot be used for pretraining or validation")
    if min(args.envs, args.ood_envs, args.epochs, args.batch_size, train_count, args.val_atlas_count) < 1:
        raise ValueError("World, epoch, batch, and atlas counts must be positive")
    if min(args.steps, args.ood_steps) < 2:
        raise ValueError("Each collection split requires at least two frames")

    dev = args.device
    if os.environ.get("WARP_CACHE_PATH"):
        wp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
    wp.set_device(dev)
    torch.manual_seed(int(args.seed))
    default_run = "multiobj_pretrain_exploration" if exploration else "multiobj_pretrain_v7_dual_roi"
    out = Path(args.out) if args.out is not None else PARENT / "runs" / default_run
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
        **PURE_YAW_DR_DEFAULTS,
    )

    tr_data = _collect_dual_split_dataset(
        env_template,
        None if exploration else args.teacher_ckpt,
        split="train",
        N=int(args.envs),
        T=int(args.steps),
        img_hw=img_hw,
        dev=dev,
        seed=int(args.seed),
        untextured_prob=float(args.untextured_prob),
        include_open_palm_envs=True,
        collect_policy=args.collect_policy, atlas_seed=args.train_atlas_seed, atlas_count=train_count,
    )
    ood_data = _collect_dual_split_dataset(
        env_template,
        None if exploration else args.teacher_ckpt,
        split="ood",
        N=int(args.ood_envs),
        T=int(args.ood_steps),
        img_hw=img_hw,
        dev=dev,
        seed=int(args.seed) + 999,
        untextured_prob=0.0,
        include_open_palm_envs=False,
        collect_policy=args.collect_policy, atlas_seed=val_seed, atlas_count=args.val_atlas_count,
    )

    tr_idx = tr_data["valid_pair"].nonzero(as_tuple=False)
    ood_idx = ood_data["valid_pair"].nonzero(as_tuple=False)
    print(f"[multiobj_v7] train_pairs={len(tr_idx)}, ood_pairs={len(ood_idx)}", flush=True)
    if not len(tr_idx) or not len(ood_idx):
        raise RuntimeError("No valid in-hand motion pairs in training or validation")
    provenance = {
        "collect_policy": args.collect_policy,
        "behavior_checkpoint": None if exploration else str(args.teacher_ckpt),
        "initialization": str(args.init_ckpt).strip() or "random",
        "seed": int(args.seed),
        "labels": "simulator hand-frame geometry and velocity; goal hand-frame pose used by goal renderer",
        "train": tr_data["collection"], "validation": ood_data["collection"],
    }

    gc.collect()
    if str(dev).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            for d_split in (tr_data, ood_data):
                for key, val in list(d_split.items()):
                    if isinstance(val, torch.Tensor):
                        d_split[key] = val.to(dev)
            tr_idx = tr_idx.to(dev)
            ood_idx = ood_idx.to(dev)
            print("[multiobj_v7] cached uint8/int8 datasets resident on GPU", flush=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            for d_split in (tr_data, ood_data):
                for key, val in list(d_split.items()):
                    if isinstance(val, torch.Tensor):
                        d_split[key] = val.cpu()
            tr_idx = tr_idx.cpu()
            ood_idx = ood_idx.cpu()
            print("[multiobj_v7] GPU cache OOM, falling back to CPU streaming", flush=True)

    if exploration:
        torch.manual_seed(int(args.seed))
    d_z = int(args.d_z)
    rel_hidden = int(args.rel_hidden)
    vis_encoder = VisualEncoder4Ch(
        d_z=d_z,
        img_hw=img_hw,
        arch_version=2,
        roi_box=(0, 80, 16, 112),
        near_dd_max=0.45,
        dual_branch=True,
    ).to(dev)
    rel_probe = RelRotProbe(d_z=d_z, hidden=rel_hidden).to(dev)
    shape_probe = ShapeProbe(d_z=d_z, hidden=256).to(dev)
    vel_probe = VelProbe(d_z=d_z, hidden=192).to(dev)

    if str(getattr(args, "init_ckpt", "")).strip():
        init_path = Path(str(args.init_ckpt)).expanduser()
        init_blob = torch.load(str(init_path), map_location=dev, weights_only=False)
        vis_encoder.load_state_dict(init_blob["vis_encoder"], strict=True)
        rel_probe.load_state_dict(init_blob["rel_rot_probe"], strict=True)
        shape_probe.load_state_dict(init_blob["shape_probe"], strict=True)
        vel_probe.load_state_dict(init_blob["vel_probe"], strict=True)
        print(f"[pretrain_v2] warm-started from {init_path} (epoch={init_blob.get('epoch', '?')})", flush=True)

    aug = D405PhotometricAugmenter(enabled=True, hole_prob=0.25).to(dev)
    aug.bg_clutter_prob = 0.25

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
    best_score = float("inf")
    best_metrics: dict[str, Any] = {}
    ckpt_path = out / "multiobj_encoder_pretrained.pt"
    log_path = out / "pretrain_log.jsonl"
    tb_writer = None
    if bool(getattr(args, "tb", True)):
        from torch.utils.tensorboard import SummaryWriter

        tb_writer = SummaryWriter(log_dir=str(out / "tb"))

    try:
        with log_path.open("w") as log_f:
            for epoch in range(1, int(args.epochs) + 1):
                vis_encoder.train()
                rel_probe.train()
                shape_probe.train()
                vel_probe.train()

                frac = min(1.0, max(0.0, (epoch - 1) / 4.0))
                w_neg_ep = 0.5 + 3.5 * frac
                w_far_sep_ep = float(args.w_far_sep) * frac
                aug.bg_clutter_prob = min(0.25, max(0.0, (epoch - 3) / 7.0) * 0.25)
                aug.hole_prob = 0.05 if epoch <= 3 else 0.25

                perm = tr_idx[torch.randperm(len(tr_idx), device=tr_idx.device)]
                tr_losses, tr_dot_corrs, tr_near_rots, tr_90_rots = [], [], [], []
                for i0 in range(0, len(perm), int(args.batch_size)):
                    mb = perm[i0 : i0 + int(args.batch_size)]
                    ts, es = mb[:, 0], mb[:, 1]
                    im_p = _decode_4ch(tr_data["obs_rgb_u8"][ts, es], tr_data["obs_dd_i8"][ts, es], dev)
                    im_c = _decode_4ch(tr_data["obs_rgb_u8"][ts + 1, es], tr_data["obs_dd_i8"][ts + 1, es], dev)
                    im_g = _decode_4ch(tr_data["goal_rgb_u8"][ts + 1, es], tr_data["goal_dd_i8"][ts + 1, es], dev)

                    half = im_c.shape[0] // 2
                    if half < im_c.shape[0]:
                        ap_p, ap_c, ap_g = _augment_4ch_triplet(
                            aug, im_p[half:], im_c[half:], im_g[half:], dd_noise_std=0.02
                        )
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
                        loss, m_tr = _compute_dual_loss(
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
                            w_far_sep=w_far_sep_ep,
                            rel_gate_deg=float(args.rel_gate_deg),
                            rel_gate_floor=float(args.rel_gate_floor),
                            w_neg=w_neg_ep,
                        )
                    opt.zero_grad(set_to_none=True)
                    loss.float().backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    tr_losses.append(float(loss.item()))
                    tr_dot_corrs.append(m_tr["dot_corr"])
                    tr_near_rots.append(m_tr["rel_rot_near_deg"])
                    tr_90_rots.append(m_tr["rel_rot_90_deg"])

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
                    w_far_sep=float(args.w_far_sep),
                    rel_gate_deg=float(args.rel_gate_deg),
                    rel_gate_floor=float(args.rel_gate_floor),
                    use_bf16=use_bf16,
                )

                row = {
                    "epoch": epoch,
                    "train_loss": float(sum(tr_losses) / max(len(tr_losses), 1)),
                    "tr_dot_corr": float(sum(tr_dot_corrs) / max(len(tr_dot_corrs), 1)),
                    "tr_near_rot": float(sum(tr_near_rots) / max(len(tr_near_rots), 1)),
                    "tr_90_rot": float(sum(tr_90_rots) / max(len(tr_90_rots), 1)),
                    "ood_dot_corr": ood_m["dot_corr"],
                    "ood_dot_0_30": ood_m["dot_0_30"],
                    "ood_dot_150_180": ood_m["dot_150_180"],
                    "ood_rel_rot_near_deg": ood_m["rel_rot_near_deg"],
                    "ood_rel_rot_90_deg": ood_m["rel_rot_90_deg"],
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
                        "tr_90_rot",
                        "ood_dot_corr",
                        "ood_dot_0_30",
                        "ood_dot_150_180",
                        "ood_rel_rot_near_deg",
                        "ood_rel_rot_90_deg",
                        "ood_temp_rot_deg",
                        "ood_rel_rot_deg",
                        "ood_pos_mm",
                        "ood_bbox_mm",
                        "z_std",
                    ):
                        tb_writer.add_scalar(f"multiobj_v7/{k_tb}", row[k_tb], epoch)
                    tb_writer.flush()

                print(
                    f"[multiobj_v7] ep {epoch:02d}/{args.epochs} | loss {row['train_loss']:.3f} | "
                    f"TR dot {row['tr_dot_corr']:.3f} n65 {row['tr_near_rot']:.1f} n90 {row['tr_90_rot']:.1f} | "
                    f"OOD dot {row['ood_dot_corr']:.3f} (0-30:{row['ood_dot_0_30']:.3f} 150-180:{row['ood_dot_150_180']:.3f}) "
                    f"n65 {row['ood_rel_rot_near_deg']:.1f}d n90 {row['ood_rel_rot_90_deg']:.1f}d "
                    f"all {row['ood_rel_rot_deg']:.1f}d temp {row['ood_temp_rot_deg']:.1f}d "
                    f"pos {row['ood_pos_mm']:.1f}mm bbox {row['ood_bbox_mm']:.1f}mm z_std {row['z_std']:.3f}",
                    flush=True,
                )

                if float(args.rel_gate_deg) > 120.0:
                    score = 0.50 * row["ood_rel_rot_near_deg"] + 0.50 * row["ood_rel_rot_deg"] - 25.0 * row["ood_dot_corr"]
                else:
                    score = row["ood_rel_rot_near_deg"] + 0.35 * row["ood_rel_rot_90_deg"] - 30.0 * row["ood_dot_corr"]
                if score < best_score:
                    best_score = score
                    best_metrics = dict(row)
                    torch.save(
                        {
                            "recipe": "revo3_d405_multiobj_4ch_pretrained_v7_dual_roi",
                            "pretraining": provenance,
                            "epoch": epoch,
                            "vis_encoder": {k: v.detach().cpu() for k, v in vis_encoder.state_dict().items()},
                            **vis_encoder.config_dict(),
                            "rel_rot_probe": {k: v.detach().cpu() for k, v in rel_probe.state_dict().items()},
                            "shape_probe": {k: v.detach().cpu() for k, v in shape_probe.state_dict().items()},
                            "vel_probe": {k: v.detach().cpu() for k, v in vel_probe.state_dict().items()},
                            "rel_hidden": rel_hidden,
                            "alpha": float(args.alpha),
                            "d_palm_nominal_m": float(NOMINAL_D_PALM_M),
                            "delta_d_scale_m": float(DELTA_D_SCALE_M),
                            "depth_mask_max_m": float(args.depth_mask_max_m),
                            "ood_rel_rot_deg": row["ood_rel_rot_deg"],
                            "ood_rel_rot_near_deg": row["ood_rel_rot_near_deg"],
                            "ood_rel_rot_90_deg": row["ood_rel_rot_90_deg"],
                            "ood_temp_rot_deg": row["ood_temp_rot_deg"],
                            "ood_dot_corr": row["ood_dot_corr"],
                            "ood_dot_0_30": row["ood_dot_0_30"],
                            "ood_dot_150_180": row["ood_dot_150_180"],
                            "ood_pos_mm": row["ood_pos_mm"],
                            "ood_bbox_mm": row["ood_bbox_mm"],
                            "z_std": row["z_std"],
                        },
                        ckpt_path,
                    )
    finally:
        if tb_writer is not None:
            tb_writer.close()

    return {"ckpt": str(ckpt_path), "best_ood": best_metrics}


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.device.startswith("cuda"):
        from portable import select_gpu

        gpu_idx = pick_idle_gpu(args.gpu)
        select_gpu(gpu_idx)
        args.gpu = gpu_idx
    res = run_pretrain_v2(args)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
