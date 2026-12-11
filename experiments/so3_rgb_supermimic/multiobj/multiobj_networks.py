"""4-channel [RGB, DeltaD] Visual Encoder (`E_vis` returning unnormalized z_raw),
coordinate-free multi-object offline probes (`RelRotProbe`, `ShapeProbe`, `VelProbe`, `L_cont`),
spherical-compatible `MultiObjDeltaVisHead`, and zero-privileged `ImageGoalMultiObjActor`.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

from so3_rgb_task import (
    compute_delta_s,
    geodesic_error_matrix,
    geodesic_error_rot6d,
    matrix_to_quat,
    matrix_to_rot6d,
    quat_to_matrix,
    rot6d_to_matrix,
    so3_exp,
    state_slices_rot6d,
)
from vis_networks import ResBlockGN, SpatialSoftmaxProjHead, assert_no_global_avg_pool
from multiobj.object_pool import align_with_symmetry


def unit_vec(z_raw: torch.Tensor) -> torch.Tensor:
    """Parameter-free projection onto unit hypersphere S^(d_z - 1) (Constraint 2)."""
    return F.normalize(z_raw, p=2, dim=-1, eps=1e-8)


def _rotmat_to_rotvec(R: torch.Tensor) -> torch.Tensor:
    """Smooth SO(3) log map via canonical Shepperd quaternion with finite gradient everywhere."""
    q = matrix_to_quat(R)
    q = torch.where(q[..., :1] < 0.0, -q, q)
    w = q[..., :1]
    v = q[..., 1:4]
    v_norm = torch.sqrt((v * v).sum(dim=-1, keepdim=True) + 1e-12)
    ang = 2.0 * torch.atan2(v_norm, w.clamp_min(1e-7))
    return v * (ang / v_norm)


# ---------------------------------------------------------------------------
# 4-Channel [RGB, DeltaD] Visual Encoder (outputs unnormalized z_raw)
# ---------------------------------------------------------------------------

class _ConvResBackbone4Ch(nn.Module):
    """4-channel [RGB, DeltaD] residual GroupNorm-SiLU CNN (96x128 -> 128x12x16)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            ResBlockGN(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            ResBlockGN(64),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            ResBlockGN(128),
            ResBlockGN(128),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _ConvResBackbone4ChV2(nn.Module):
    """High-resolution Stride-4 residual GroupNorm-SiLU CNN for palm-ROI crops (80x96 -> 128x20x24)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            ResBlockGN(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            ResBlockGN(64),
            ResBlockGN(64),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            ResBlockGN(128),
            ResBlockGN(128),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VisualEncoder4Ch(nn.Module):
    """Frozen-for-RL 4ch [RGB, DeltaD] encoder: (B, 4, H, W) -> unnormalized z_raw (B, d_z).
    Strictly preserves SpatialSoftmaxProjHead (no GAP) and tracks `forward_calls`.
    Supports arch_version=1 (legacy 96x128 stride-8 single-branch) and arch_version=2
    (ROI-cropped, near-palm depth-filtered, stride-4 high-res shared backbone + zero-init goal_adapter).
    """

    def __init__(
        self,
        d_z: int = 128,
        img_hw: tuple[int, int] = (96, 128),
        *,
        arch_version: int = 1,
        roi_box: tuple[int, int, int, int] | None = None,
        near_dd_max: float | None = None,
        dual_branch: bool | None = None,
    ):
        super().__init__()
        self.d_z = int(d_z)
        self.img_hw = tuple(int(v) for v in img_hw)
        self.arch_version = int(arch_version)
        if self.arch_version == 1:
            self.roi_box = tuple(int(v) for v in roi_box) if roi_box is not None else None
            self.near_dd_max = float(near_dd_max) if near_dd_max is not None else None
            self.dual_branch = bool(dual_branch) if dual_branch is not None else False
            self.backbone: nn.Module = _ConvResBackbone4Ch()
        elif self.arch_version == 2:
            self.roi_box = tuple(int(v) for v in roi_box) if roi_box is not None else (0, 80, 16, 112)
            self.near_dd_max = float(near_dd_max) if near_dd_max is not None else 0.45
            self.dual_branch = True if dual_branch is None else bool(dual_branch)
            self.backbone = _ConvResBackbone4ChV2()
        else:
            raise ValueError(f"Unsupported VisualEncoder4Ch arch_version={arch_version}")

        self.proj_head = SpatialSoftmaxProjHead(in_channels=128, d_z=self.d_z)
        assert_no_global_avg_pool(self.proj_head, "SpatialSoftmaxProjHead")
        if self.dual_branch:
            # Zero-init output linear so at epoch 0, encode_goal(x) === forward(x) bit-identically!
            out_lin = nn.Linear(self.d_z, self.d_z)
            nn.init.zeros_(out_lin.weight)
            nn.init.zeros_(out_lin.bias)
            self.goal_adapter: nn.Module | None = nn.Sequential(
                nn.Linear(self.d_z, self.d_z),
                nn.LayerNorm(self.d_z),
                nn.SiLU(),
                out_lin,
            )
        else:
            self.goal_adapter = None
        self.forward_calls = 0

    def _preprocess(self, rgbd_bchw: torch.Tensor) -> torch.Tensor:
        x = rgbd_bchw
        if self.near_dd_max is not None:
            dd = x[:, 3:4]
            # Background outside depth_mask is already 0 in both RGB and DeltaD; keep < near_dd_max preserves dd==0 on object/palm.
            keep = (dd < float(self.near_dd_max)).to(x.dtype)
            x = x * keep
        if self.roi_box is not None:
            y0, y1, x0, x1 = self.roi_box
            H, W = x.shape[-2], x.shape[-1]
            bh, bw = self.img_hw
            sy0 = max(0, min(H, round(y0 * H / max(bh, 1))))
            sy1 = max(sy0 + 1, min(H, round(y1 * H / max(bh, 1))))
            sx0 = max(0, min(W, round(x0 * W / max(bw, 1))))
            sx1 = max(sx0 + 1, min(W, round(x1 * W / max(bw, 1))))
            x = x[:, :, sy0:sy1, sx0:sx1]
        return torch.cat((x[:, :3] * 2.0 - 1.0, x[:, 3:4]), dim=1)

    def extract_feature_map(self, rgbd_bchw: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        return self.backbone(self._preprocess(rgbd_bchw))

    def project_feature_map(self, f_map: torch.Tensor) -> torch.Tensor:
        return self.proj_head(f_map)

    def forward(
        self,
        rgbd_bchw: torch.Tensor,
        *,
        return_fmap: bool = False,
        normalize: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        f_map = self.extract_feature_map(rgbd_bchw)
        z_raw = self.project_feature_map(f_map)
        z_out = unit_vec(z_raw) if normalize else z_raw
        if return_fmap:
            return z_out, f_map
        return z_out

    def encode_goal(self, rgbd_bchw: torch.Tensor, *, normalize: bool = False) -> torch.Tensor:
        """Encode open-palm target view `I_goal` via shared backbone + zero-init residual `goal_adapter`."""
        out = self.forward(rgbd_bchw, normalize=False)
        z_raw = out[0] if isinstance(out, tuple) else out
        if self.goal_adapter is not None:
            z_raw = z_raw + self.goal_adapter(z_raw)
        return unit_vec(z_raw) if normalize else z_raw

    def set_freeze_mode(self, *, freeze_backbone: bool, freeze_proj_head: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(not freeze_backbone)
        self.backbone.eval() if freeze_backbone else self.backbone.train()
        for p in self.proj_head.parameters():
            p.requires_grad_(not freeze_proj_head)
        self.proj_head.eval() if freeze_proj_head else self.proj_head.train()
        if self.goal_adapter is not None:
            for p in self.goal_adapter.parameters():
                p.requires_grad_(not freeze_proj_head)
            self.goal_adapter.eval() if freeze_proj_head else self.goal_adapter.train()

    def config_dict(self) -> dict[str, Any]:
        return {
            "d_z": int(self.d_z),
            "img_hw": tuple(int(v) for v in self.img_hw),
            "vis_arch_version": int(self.arch_version),
            "roi_box": tuple(int(v) for v in self.roi_box) if self.roi_box is not None else None,
            "near_dd_max": float(self.near_dd_max) if self.near_dd_max is not None else None,
            "dual_branch": bool(self.dual_branch),
        }

    @classmethod
    def from_checkpoint_payload(cls, payload: dict[str, Any]) -> "VisualEncoder4Ch":
        raw_roi = payload.get("roi_box")
        enc = cls(
            d_z=int(payload.get("d_z", 128)),
            img_hw=tuple(int(v) for v in payload.get("img_hw", (96, 128))),
            arch_version=int(payload.get("vis_arch_version", 1)),
            roi_box=tuple(int(v) for v in raw_roi) if raw_roi is not None else None,
            near_dd_max=float(payload["near_dd_max"]) if payload.get("near_dd_max") is not None else None,
            dual_branch=bool(payload.get("dual_branch", False)),
        )
        sd = payload.get("vis_encoder", payload)
        enc.load_state_dict(sd, strict=True)
        return enc

    def load_full_encoder(self, ckpt_path: str | Path) -> dict[str, Any]:
        payload = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
        sd = payload.get("vis_encoder", payload)
        if "d_z" in payload and int(payload["d_z"]) != self.d_z:
            raise ValueError(f"Checkpoint d_z={payload['d_z']} mismatches {self.d_z}")
        if int(payload.get("vis_arch_version", 1)) != self.arch_version:
            raise ValueError(
                f"Checkpoint vis_arch_version={payload.get('vis_arch_version', 1)} mismatches {self.arch_version}"
            )
        self.load_state_dict(sd, strict=True)
        return payload


# ---------------------------------------------------------------------------
# Coordinate-Free 3-in-1 Offline Pretraining Probes & Losses
# ---------------------------------------------------------------------------

class RelRotProbe(nn.Module):
    """Coordinate-free palm-frame relative rotation predictor:
    [z_u_t, z_u_g, z_u_t - z_u_g, z_u_t * z_u_g] -> rot6d(R_goal @ R_t^T).
    Cancels arbitrary per-object local frame choices completely.
    """

    def __init__(self, d_z: int = 128, hidden: int = 384):
        super().__init__()
        self.d_z = int(d_z)
        self.hidden = int(hidden)
        self.net = nn.Sequential(
            nn.Linear(4 * self.d_z, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, 6),
        )

    def forward(self, z_u_t: torch.Tensor, z_u_g: torch.Tensor) -> torch.Tensor:
        pair = torch.cat((z_u_t, z_u_g, z_u_t - z_u_g, z_u_t * z_u_g), dim=-1)
        return self.net(pair)


class ShapeProbe(nn.Module):
    """Single-frame privileged geometric reconstruction probe: z_u_t -> [p_palm(3), bbox_lwh(3)]."""

    def __init__(self, d_z: int = 128, hidden: int = 256):
        super().__init__()
        self.d_z = int(d_z)
        self.hidden = int(hidden)
        self.net = nn.Sequential(
            nn.Linear(self.d_z, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, 6),
        )

    def forward(self, z_u_t: torch.Tensor) -> torch.Tensor:
        return self.net(z_u_t)


class VelProbe(nn.Module):
    """Two-frame dynamic velocity probe: [z_u_{t-1}, z_u_t, z_u_t - z_u_{t-1}] -> [v_palm(3), w_palm(3)]."""

    def __init__(self, d_z: int = 128, hidden: int = 192):
        super().__init__()
        self.d_z = int(d_z)
        self.hidden = int(hidden)
        self.net = nn.Sequential(
            nn.Linear(3 * self.d_z, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, 6),
        )

    def forward(self, z_u_prev: torch.Tensor, z_u_t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((z_u_prev, z_u_t, z_u_t - z_u_prev), dim=-1))


def compute_multiobj_pretrain_loss(
    vis_encoder: VisualEncoder4Ch,
    rel_probe: RelRotProbe,
    shape_probe: ShapeProbe,
    vel_probe: VelProbe,
    rgbd_prev: torch.Tensor,
    rgbd_cur: torch.Tensor,
    rgbd_goal: torch.Tensor,
    R_cur: torch.Tensor,
    R_goal: torch.Tensor,
    p_gt: torch.Tensor,
    bbox_gt: torch.Tensor,
    v_gt: torch.Tensor,
    w_gt: torch.Tensor,
    *,
    R_prev: torch.Tensor | None = None,
    sym_ids: torch.Tensor | None = None,
    alpha: float = 1.0,
    w_cont: float = 4.0,
    w_dir_rel: float = 1.5,
    w_temp_rel: float = 1.5,
    w_neg: float = 4.0,
    w_var: float = 1.0,
    w_cov: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute 3-in-1 coordinate-free multi-object representation loss:
      1) L_cont + L_neg + VICReg: GoalDex similarity exp(-alpha * d_theta*) + in-batch negative repulsion + var/cov
      2) L_dir_rel + L_temp_rel: visibility-gated goal relative SO(3) + frame-to-frame temporal correspondence
      3) L_phys: palm-frame object centroid + 3D bbox size + 2-frame linear/angular velocity
    """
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
    vis_gate = torch.sigmoid((math.radians(75.0) - d_theta) / math.radians(12.0))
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
    if float(w_cov) > 0.0:
        z_centered = z_cat_f - z_cat_f.mean(dim=0, keepdim=True)
        cov = (z_centered.T @ z_centered) / max(z_cat_f.shape[0] - 1, 1)
        off_c = ~torch.eye(cov.shape[0], device=cov.device, dtype=torch.bool)
        l_cov = float(w_cov) * cov[off_c].pow(2).mean()
    else:
        l_cov = l_var.new_zeros(())
    l_collapse = l_var + l_cov
    z_std_vec = z_raw_cur.float().std(dim=0)
    total_loss = l_cont + l_neg + l_dir_rel + l_temp_rel + l_phys + l_collapse

    with torch.no_grad():
        err_all_deg = geodesic_error_matrix(R_rel_hat, R_rel_star) * (180.0 / math.pi)
        rel_rot_deg = float(err_all_deg.mean().item())
        near_mask = d_theta <= math.radians(65.0)
        rel_rot_near_deg = float(err_all_deg[near_mask].mean().item()) if bool(near_mask.any().item()) else rel_rot_deg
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
        z_std = float(z_std_vec.mean().item())

    metrics = {
        "l_tot": float(total_loss.detach().item()),
        "l_cont": float(l_cont.detach().item()),
        "l_neg": float(l_neg.detach().item()),
        "l_dir_rel": float(l_dir_rel.detach().item()),
        "l_temp_rel": float(l_temp_rel.detach().item()),
        "l_phys": float(l_phys.detach().item()),
        "dot_corr": dot_corr,
        "rel_rot_deg": rel_rot_deg,
        "rel_rot_near_deg": rel_rot_near_deg,
        "temp_rot_deg": temp_rot_deg,
        "pos_mm": pos_mm,
        "bbox_mm": bbox_mm,
        "z_std": z_std,
    }
    return total_loss, metrics


# ---------------------------------------------------------------------------
# Spherical-Compatible MultiObjDeltaVisHead & Loss
# ---------------------------------------------------------------------------

class MultiObjDeltaVisHead(nn.Module):
    """Linear-space residual predictor conditioning on privileged object context xi_norm:
    `z_hat_raw = z_0_raw.detach() + delta_g(delta_s_norm, palm_rot_delta_6d, s_norm, unit_vec(z_0_raw), xi_norm)`.
    Downstream consumers apply parameter-free `unit_vec(z_hat_raw)`.
    """

    def __init__(self, d_state: int = 78, d_z: int = 128, d_xi: int = 16, width: int = 768, nj: int = 21):
        super().__init__()
        self.d_state = int(d_state)
        self.d_z = int(d_z)
        self.d_xi = int(d_xi)
        self.nj = int(nj)
        self.sl = state_slices_rot6d(self.nj)
        # [delta_s(78), palm_rot_delta_6d(6), s_norm(78), z0_unit_scaled(d_z), xi_norm(d_xi)]
        in_dim = 2 * self.d_state + 6 + self.d_z + self.d_xi
        self.register_buffer("s_mu", torch.zeros(self.d_state))
        self.register_buffer("s_sd", torch.ones(self.d_state))
        self.register_buffer("ds_sd", torch.ones(self.d_state))
        self.fc1 = nn.Linear(in_dim, width)
        self.ln1 = nn.LayerNorm(width)
        self.fc2 = nn.Linear(width, width)
        self.ln2 = nn.LayerNorm(width)
        self.fc3 = nn.Linear(width, width)
        self.ln3 = nn.LayerNorm(width)
        self.fc_out = nn.Linear(width, self.d_z)
        self.reset_zero_output_layer()

    def reset_zero_output_layer(self) -> None:
        nn.init.zeros_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)

    @torch.no_grad()
    def fit_stats(self, s_seq: torch.Tensor) -> None:
        if s_seq.ndim != 3 or s_seq.shape[1] < 2:
            raise ValueError(f"MultiObjDeltaVisHead.fit_stats expects (B, T>=2, d_state), got {tuple(s_seq.shape)}")
        sl = self.sl
        s_flat = s_seq.reshape(-1, self.d_state)
        self.s_mu.copy_(s_flat.mean(0))
        # Physical floor scales prevent 1/ds_sd[oq] = 1000x Jacobian explosion in closed_loop BPTT
        min_s = torch.full((self.d_state,), 0.05, device=s_seq.device, dtype=s_seq.dtype)
        min_s[sl.jq] = 0.10
        min_s[sl.jv] = 0.50
        min_s[sl.cmd] = 0.10
        min_s[sl.oq] = 0.015
        min_s[sl.or6] = 0.15
        min_s[sl.ov] = 0.05
        min_s[sl.ow] = 0.50
        self.s_sd.copy_(torch.maximum(s_flat.std(0), min_s))
        ds = compute_delta_s(s_seq[:, -1], s_seq[:, 0], nj=self.nj)
        self.ds_sd.copy_(torch.maximum(ds.pow(2).mean(0).sqrt(), min_s))

    def forward(self, s_hat_j: torch.Tensor, s_0: torch.Tensor, z_0_raw: torch.Tensor, xi_norm: torch.Tensor) -> torch.Tensor:
        z_anchor = z_0_raw.detach()
        z_anchor_in = unit_vec(z_anchor) * math.sqrt(float(self.d_z))
        delta_s = compute_delta_s(s_hat_j, s_0, nj=self.nj) / self.ds_sd
        # Camera/palm-frame relative rotation R_j @ R_0^T directly matches the visual rotation seen by D405
        R_0 = rot6d_to_matrix(s_0[..., self.sl.or6])
        R_j = rot6d_to_matrix(s_hat_j[..., self.sl.or6])
        palm_r6 = matrix_to_rot6d(R_j @ R_0.transpose(-2, -1))
        s_norm = (s_hat_j - self.s_mu) / self.s_sd
        h = torch.cat((delta_s, palm_r6, s_norm, z_anchor_in, xi_norm), dim=-1)
        h = F.silu(self.ln1(self.fc1(h)))
        h = F.silu(self.ln2(self.fc2(h)))
        h = h + F.silu(self.ln3(self.fc3(h)))
        return z_anchor + self.fc_out(h)


def _state_err_per_sample(state_err: Any, s_hat: torch.Tensor, s_gt: torch.Tensor) -> torch.Tensor:
    sl = state_err.sl
    e = ((s_hat[..., sl.jq] - s_gt[..., sl.jq]) / state_err.sq).pow(2).sum(-1)
    e = e + ((s_hat[..., sl.jv] - s_gt[..., sl.jv]) / state_err.sqd).pow(2).sum(-1)
    e = e + ((s_hat[..., sl.oq] - s_gt[..., sl.oq]) / state_err.sp).pow(2).sum(-1)
    e = e + ((s_hat[..., sl.ov] - s_gt[..., sl.ov]) / state_err.sv).pow(2).sum(-1)
    e = e + ((s_hat[..., sl.ow] - s_gt[..., sl.ow]) / state_err.sw).pow(2).sum(-1)
    R_hat = rot6d_to_matrix(s_hat[..., sl.or6])
    R_gt = rot6d_to_matrix(s_gt[..., sl.or6])
    e_rot = 0.5 * (R_hat - R_gt).pow(2).sum(dim=(-2, -1)) / (state_err.sr * state_err.sr)
    return e + e_rot


def compute_multiobj_wm_and_vis_loss(
    wm: Any,
    state_err: Any,
    delta_g: MultiObjDeltaVisHead,
    cmap: Any,
    batch: dict[str, torch.Tensor],
    *,
    w_vis: float = 1.0,
    w_raw: float = 0.02,
    w_term: float = 1.0,
    bias_from_ctx: Any = None,
    rel_readout: RelRotProbe | None = None,
    shape_readout: ShapeProbe | None = None,
    w_dg_rel: float = 0.03,
    w_dg_shape: float = 0.0,
    w_dg_temp: float = 0.0,
    alpha: float = 1.0,
    w_dg_cont: float = 0.0,
    wm_k: int | None = None,
    dyn_weight_scale: float = 0.0,
    dyn_weight_ref_deg: float = 15.0,
) -> dict[str, Any]:
    """Fit SO3WorldModel (`f_omega`) and spherical-compatible `MultiObjDeltaVisHead` (`delta_g`)
    with strict target detachment on `z_seq` and strict physics/vision gradient decoupling (`s_hat.detach()`).
    Vectorizes `delta_g`, `rel_readout`, and `shape_readout` into fused batched GPU calls across all
    selected horizon steps (3x faster Stage 2) while covering the full imagination horizon H=16.
    """
    s_seq = batch["s_seq"]               # (B, T+1, 78)
    z_raw_seq = batch["z_seq"].detach()  # (B, T+1, d_z) unnormalized
    a_seq = batch["a_seq"]               # (B, T, 21)
    xi = batch["xi"]                     # (B, d_xi) normalized
    z_g_u = unit_vec(batch["g_seq"][:, 0].detach()) if "g_seq" in batch else None
    goal_r6 = batch.get("goal_r6")       # (B, 6) privileged goal orientation for Stage 2 rel-rot supervision

    bias = bias_from_ctx(xi) if bias_from_ctx is not None else None
    B, tp1, _ = s_seq.shape
    t_total = tp1 - 1
    k = t_total if wm_k is None else max(1, min(int(wm_k), t_total))
    sl = getattr(wm, "sl", state_slices_rot6d(delta_g.nj))

    s0 = s_seq[:, 0]
    z0_raw = z_raw_seq[:, 0].detach()
    z0_u = unit_vec(z0_raw)
    s_hat = s0

    with torch.no_grad():
        R0_gt = rot6d_to_matrix(s0[..., sl.or6])
        Rk_gt = rot6d_to_matrix(s_seq[:, k, sl.or6])
        dtheta_k = geodesic_error_matrix(Rk_gt, R0_gt)  # (B,) rad
        if float(dyn_weight_scale) > 0.0:
            ref_rad = math.radians(max(float(dyn_weight_ref_deg), 1e-3))
            w_dyn = 1.0 + float(dyn_weight_scale) * (dtheta_k / ref_rad).clamp(0.0, 1.0)
            w_dyn = w_dyn / w_dyn.mean().clamp_min(1e-6)
        else:
            w_dyn = torch.ones_like(dtheta_k)

    wm_losses = []
    term_losses = []
    s_hat_list = []
    for j in range(1, k + 1):
        s_hat, _ = wm.step(s_hat, a_seq[:, j - 1], xi, cmap, bias=bias)
        if float(dyn_weight_scale) > 0.0:
            wm_losses.append((_state_err_per_sample(state_err, s_hat, s_seq[:, j]) * w_dyn).mean())
        else:
            wm_losses.append(state_err(s_hat, s_seq[:, j]))
        s_hat_list.append(s_hat.detach())
        if w_term > 0.0:
            t_logit = wm.term_logit(s_hat.detach(), xi) if hasattr(wm, "term_logit") else wm.step(s_hat.detach(), a_seq[:, j - 1], xi, cmap, bias=bias)[1]
            term_losses.append(F.binary_cross_entropy_with_logits(t_logit, torch.zeros_like(t_logit)))
    s_hat_wm_last = s_hat

    # Build full detached state sequence for delta_g: WM-rolled steps 1..k + true replay steps k+1..t_total
    if t_total > k:
        s_dg_all = torch.cat((torch.stack(s_hat_list, dim=1), s_seq[:, k + 1 :].detach()), dim=1)  # (B, t_total, 78)
    else:
        s_dg_all = torch.stack(s_hat_list, dim=1)  # (B, k, 78)

    # Subsample up to 8 representative steps spanning short (1..4) and long (up to t_total) horizons for fused GPU speed
    if t_total <= 8:
        sel_steps = list(range(1, t_total + 1))
    else:
        sel_steps = sorted({1, 2, 3, 4, k // 2 + 1, k, (k + t_total) // 2, t_total})
    idx_0 = [j - 1 for j in sel_steps]  # 0-based into s_dg_all
    M = len(sel_steps)

    s_dg_sel = s_dg_all[:, idx_0, :].reshape(B * M, -1)
    s0_rep = s0.detach().unsqueeze(1).expand(-1, M, -1).reshape(B * M, -1)
    z0_rep = z0_raw.unsqueeze(1).expand(-1, M, -1).reshape(B * M, -1)
    xi_rep = xi.unsqueeze(1).expand(-1, M, -1).reshape(B * M, -1)

    z_hat_raw_flat = delta_g(s_dg_sel, s0_rep, z0_rep, xi_rep)
    z_hat_raw_seq = z_hat_raw_flat.view(B, M, -1)
    z_hat_u_flat = unit_vec(z_hat_raw_flat)
    z_hat_u_seq = z_hat_u_flat.view(B, M, -1)

    z_gt_raw_seq = z_raw_seq[:, sel_steps, :].detach()
    z_gt_raw_flat = z_gt_raw_seq.reshape(B * M, -1)
    z_gt_u_flat = unit_vec(z_gt_raw_flat)
    z_gt_u_seq = z_gt_u_flat.view(B, M, -1)
    z0_u_rep = z0_u.unsqueeze(1).expand(-1, M, -1).reshape(B * M, -1)

    w_dyn_m = w_dyn.unsqueeze(1).expand(-1, M).reshape(B * M)
    l_vis_sphere = ((z_hat_u_flat - z_gt_u_flat).pow(2).sum(dim=-1) * w_dyn_m).mean()
    l_vis_u = F.mse_loss(z_hat_u_flat, z_gt_u_flat)
    l_vis_raw = ((z_hat_raw_flat - z_gt_raw_flat).pow(2).mean(dim=-1) * w_dyn_m).mean()
    base_mse = F.mse_loss(z0_u_rep, z_gt_u_flat)

    # Fused ShapeProbe consistency across all M steps
    if shape_readout is not None and float(w_dg_shape) > 0.0:
        with torch.no_grad():
            gt_shape = shape_readout(z_gt_u_flat).detach()
        l_dg_shape = ((shape_readout(z_hat_u_flat) - gt_shape).pow(2).mean(dim=-1) * w_dyn_m).mean() * 100.0
    else:
        l_dg_shape = l_vis_u.new_zeros(())

    # Fused temporal 1-step consistency on consecutive pairs (0->1, 1->2, 2->3, ...)
    if rel_readout is not None and float(w_dg_temp) > 0.0:
        consec_prev_h = [z0_u]
        consec_cur_h = [z_hat_u_seq[:, 0]]
        consec_prev_g = [z0_u]
        consec_cur_g = [z_gt_u_seq[:, 0]]
        for ci in range(1, M):
            if sel_steps[ci] == sel_steps[ci - 1] + 1:
                consec_prev_h.append(z_hat_u_seq[:, ci - 1])
                consec_cur_h.append(z_hat_u_seq[:, ci])
                consec_prev_g.append(z_gt_u_seq[:, ci - 1])
                consec_cur_g.append(z_gt_u_seq[:, ci])
        ph = torch.cat(consec_prev_h, dim=0)
        ch = torch.cat(consec_cur_h, dim=0)
        pg = torch.cat(consec_prev_g, dim=0)
        cg = torch.cat(consec_cur_g, dim=0)
        with torch.no_grad():
            gt_step_r6 = rel_readout(pg, cg).detach()
        l_dg_temp = F.mse_loss(rel_readout(ph, ch), gt_step_r6)
    else:
        l_dg_temp = l_vis_u.new_zeros(())

    # Fused GoalDex dot + RelRotProbe consistency across all M steps
    l_dg_cont = l_vis_u.new_zeros(())
    l_dg_rel = l_vis_u.new_zeros(())
    d_theta_last = None
    R_rel_gt_last = None
    if z_g_u is not None and goal_r6 is not None:
        R_goal = rot6d_to_matrix(goal_r6)
        R_goal_rep = R_goal.unsqueeze(1).expand(-1, M, -1, -1).reshape(B * M, 3, 3)
        R_gt_flat = rot6d_to_matrix(s_seq[:, sel_steps, sl.or6].reshape(B * M, 6))
        R_rel_gt_flat = R_goal_rep @ R_gt_flat.transpose(-2, -1)
        tr_flat = R_rel_gt_flat.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        d_theta_flat = torch.acos(((tr_flat - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6))
        d_theta_last = d_theta_flat.view(B, M)[:, -1]
        R_rel_gt_last = R_rel_gt_flat.view(B, M, 3, 3)[:, -1]
        z_g_rep = z_g_u.unsqueeze(1).expand(-1, M, -1).reshape(B * M, -1)

        if float(w_dg_cont) > 0.0:
            dot_hat = (z_hat_u_flat * z_g_rep).sum(dim=-1)
            dot_gt = (z_gt_u_flat * z_g_rep).sum(dim=-1).detach()
            l_dg_cont = ((dot_hat - dot_gt).pow(2) * w_dyn_m).mean()
        if rel_readout is not None and float(w_dg_rel) > 0.0:
            pred_rel = rel_readout(z_hat_u_flat, z_g_rep)
            with torch.no_grad():
                live_rel = rel_readout(z_gt_u_flat, z_g_rep).detach()
            gt_rel = matrix_to_rot6d(R_rel_gt_flat)
            vis_w = torch.sigmoid((math.radians(130.0) - d_theta_flat) / math.radians(18.0))
            l_live_rel = ((pred_rel - live_rel).pow(2).mean(dim=-1) * w_dyn_m).mean()
            per_r = (pred_rel - gt_rel).pow(2).mean(dim=-1)
            l_gt_rel = (per_r * vis_w * w_dyn_m).sum() / (vis_w * w_dyn_m).sum().clamp_min(1.0)
            l_dg_rel = 0.75 * l_live_rel + 0.25 * l_gt_rel

    with torch.no_grad():
        wm_rot_deg = float((geodesic_error_rot6d(s_hat_wm_last[..., sl.or6], s_seq[:, k, sl.or6]).mean() * 180.0 / math.pi).item())
        wm_pos_mm = float(((s_hat_wm_last[..., sl.oq] - s_seq[:, k, sl.oq]).norm(dim=-1).mean() * 1e3).item())
        Rk_hat = rot6d_to_matrix(s_hat_wm_last[..., sl.or6])
        R_rel_gt = Rk_gt @ R0_gt.transpose(-2, -1)
        R_rel_hat = Rk_hat @ R0_gt.transpose(-2, -1)
        v_gt = torch.stack(
            (
                R_rel_gt[:, 2, 1] - R_rel_gt[:, 1, 2],
                R_rel_gt[:, 0, 2] - R_rel_gt[:, 2, 0],
                R_rel_gt[:, 1, 0] - R_rel_gt[:, 0, 1],
            ),
            dim=-1,
        )
        v_hat = torch.stack(
            (
                R_rel_hat[:, 2, 1] - R_rel_hat[:, 1, 2],
                R_rel_hat[:, 0, 2] - R_rel_hat[:, 2, 0],
                R_rel_hat[:, 1, 0] - R_rel_hat[:, 0, 1],
            ),
            dim=-1,
        )
        cos_all = F.cosine_similarity(v_hat, v_gt, dim=-1, eps=1e-8)
        dyn_eval_mask = dtheta_k >= math.radians(8.0)
        if not bool(dyn_eval_mask.any().item()):
            dyn_eval_mask = dtheta_k >= math.radians(2.0)
        wm_axis_cos = (
            float(cos_all[dyn_eval_mask].mean().item())
            if bool(dyn_eval_mask.any().item())
            else float(cos_all.mean().item())
        )
        batch_rot_k_deg = float((dtheta_k.mean() * 180.0 / math.pi).item())
        dg_cos_sim = float((z_hat_u_flat * z_gt_u_flat).sum(dim=-1).mean().item())
        if rel_readout is not None and z_g_u is not None and R_rel_gt_last is not None and d_theta_last is not None:
            obs_mask = d_theta_last <= math.radians(110.0)
            pred_rel_last = rel_readout(z_hat_u_seq[:, -1], z_g_u)
            err_last = geodesic_error_matrix(rot6d_to_matrix(pred_rel_last), R_rel_gt_last) * (180.0 / math.pi)
            dg_rel_rot_deg = float(err_last[obs_mask].mean().item()) if bool(obs_mask.any().item()) else float(err_last.mean().item())
            pred_gt_last = rel_readout(z_gt_u_seq[:, -1], z_g_u)
            err_gt_last = geodesic_error_matrix(rot6d_to_matrix(pred_gt_last), R_rel_gt_last) * (180.0 / math.pi)
            gt_rel_rot_deg = float(err_gt_last[obs_mask].mean().item()) if bool(obs_mask.any().item()) else float(err_gt_last.mean().item())
        else:
            dg_rel_rot_deg = 0.0
            gt_rel_rot_deg = 0.0

    l_state = torch.stack(wm_losses).mean()
    l_term = torch.stack(term_losses).mean() if term_losses else l_state.new_zeros(())
    l_wm = l_state + float(w_term) * l_term

    l_dg_total = (
        l_vis_sphere
        + float(w_raw) * l_vis_raw
        + float(w_dg_cont) * l_dg_cont
        + float(w_dg_rel) * l_dg_rel
        + float(w_dg_temp) * l_dg_temp
        + float(w_dg_shape) * l_dg_shape
    )
    total_loss = l_wm + float(w_vis) * l_dg_total

    vis_mse_val = float(l_vis_u.detach().item())
    base_mse_val = float(base_mse.detach().item())
    vis_skill_score = 1.0 - vis_mse_val / (base_mse_val + 1e-8)
    z_std = float(z_raw_seq.reshape(-1, z_raw_seq.shape[-1]).std(dim=0).mean().item())

    return {
        "total_loss": total_loss,
        "l_wm": l_wm,
        "l_state": l_state,
        "l_term": l_term,
        "l_vis": l_vis_u,
        "l_vis_raw": l_vis_raw,
        "l_dg_rel": l_dg_rel,
        "l_dg_total": l_dg_total,
        "wm_rot_deg": wm_rot_deg,
        "wm_pos_mm": wm_pos_mm,
        "wm_axis_cos": wm_axis_cos,
        "batch_rot_k_deg": batch_rot_k_deg,
        "dg_rel_rot_deg": dg_rel_rot_deg,
        "gt_rel_rot_deg": gt_rel_rot_deg,
        "dg_cos_sim": dg_cos_sim,
        "vis_mse_loss": vis_mse_val,
        "vis_baseline_mse": base_mse_val,
        "vis_skill_score": vis_skill_score,
        "z_std": z_std,
    }


# ---------------------------------------------------------------------------
# Zero-Privileged Image-Goal Multi-Object Actor
# ---------------------------------------------------------------------------

class _ImageGoalMLP(nn.Module):
    """Balanced SO(3)-aligned multi-object policy trunk (plain Linear+ELU without LayerNorm):
    - When geo_dim > 0: [prop_hist_norm (obs_window * d_prop), geo_embed (128)] -> trunk
    - Fallback (geo_dim == 0): [prop_hist_norm (obs_window * d_prop), vis_res (d_vis)] -> trunk
    Every parameterized layer is an nn.Linear executed once per forward step for TrajectoryGradTracker.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        *,
        obs_window: int = 6,
        d_z: int = 128,
        d_vis: int = 32,
        d_geo_emb: int = 128,
        geo_dim: int = 0,
        hidden: tuple[int, ...] = (512, 512, 256),
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.obs_window = int(obs_window)
        self.d_z = int(d_z)
        self.step_dim = (self.obs_dim - self.d_z) // self.obs_window
        self.d_prop = self.step_dim - self.d_z
        assert self.obs_window * (self.d_prop + self.d_z) + self.d_z == self.obs_dim
        self.geo_dim = int(geo_dim)
        self.d_vis = 0 if self.geo_dim > 0 else int(d_vis)
        self.d_geo_emb = int(d_geo_emb)
        self.hidden = tuple(int(h) for h in hidden)

        if self.geo_dim > 0:
            self.vis_res: nn.Module | None = None
            self.geo_embed: nn.Module | None = nn.Sequential(
                nn.Linear(self.geo_dim, self.d_geo_emb),
                nn.ELU(),
            )
            in_feat_dim = self.obs_window * self.d_prop + self.d_geo_emb
        else:
            vis_out = nn.Linear(64, self.d_vis)
            nn.init.uniform_(vis_out.weight, -1e-3, 1e-3)
            nn.init.zeros_(vis_out.bias)
            self.vis_res = nn.Sequential(
                nn.Linear(2 * self.d_z, 64),
                nn.SiLU(),
                vis_out,
            )
            self.geo_embed = None
            in_feat_dim = self.obs_window * self.d_prop + self.d_vis

        layers: list[nn.Module] = []
        d = in_feat_dim
        for h in self.hidden:
            layers += [nn.Linear(d, h), nn.ELU()]
            d = h
        out_layer = nn.Linear(d, self.act_dim)
        nn.init.uniform_(out_layer.weight, -1e-3, 1e-3)
        nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)
        self.trunk = nn.Sequential(*layers)

    def forward(
        self,
        prop_hist_norm: torch.Tensor,
        geo_feat: torch.Tensor | None = None,
        z_u_cur: torch.Tensor | None = None,
        z_u_goal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.geo_embed is not None:
            if geo_feat is None:
                raise ValueError("geo_feat is required when geo_dim > 0")
            fused = torch.cat((prop_hist_norm, self.geo_embed(geo_feat)), dim=-1)
        else:
            if self.vis_res is None or z_u_cur is None or z_u_goal is None:
                raise ValueError("z_u_cur and z_u_goal are required when geo_dim == 0")
            vis_res = self.vis_res(torch.cat((z_u_cur - z_u_goal, z_u_cur * z_u_goal), dim=-1))
            fused = torch.cat((prop_hist_norm, vis_res), dim=-1)
        return self.trunk(fused)


class _ImageGoalGRU(nn.Module):
    """Recurrent GRU Actor trunk over proprioception history + geometry readout."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        *,
        obs_window: int = 4,
        d_z: int = 192,
        d_geo_emb: int = 128,
        geo_dim: int = 24,
        gru_hidden: int = 256,
        head_hidden: int = 256,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.obs_window = int(obs_window)
        self.d_z = int(d_z)
        self.step_dim = (self.obs_dim - self.d_z) // self.obs_window
        self.d_prop = self.step_dim - self.d_z
        self.geo_dim = int(geo_dim)
        self.d_geo_emb = int(d_geo_emb)
        self.gru_hidden = int(gru_hidden)

        self.geo_embed = nn.Sequential(
            nn.Linear(self.geo_dim, self.d_geo_emb),
            nn.ELU(),
        )
        in_feat_dim = self.obs_window * self.d_prop + self.d_geo_emb
        self.gru = nn.GRU(in_feat_dim, self.gru_hidden, batch_first=True)
        out_layer = nn.Linear(int(head_hidden), self.act_dim)
        nn.init.uniform_(out_layer.weight, -1e-3, 1e-3)
        nn.init.zeros_(out_layer.bias)
        self.head = nn.Sequential(
            nn.Linear(self.gru_hidden, int(head_hidden)),
            nn.ELU(),
            out_layer,
        )

    def step(
        self,
        prop_hist_norm: torch.Tensor,
        geo_feat: torch.Tensor,
        h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fused = torch.cat((prop_hist_norm, self.geo_embed(geo_feat)), dim=-1)
        out, h_next = self.gru(fused.unsqueeze(1), h)
        return self.head(out.squeeze(1)), h_next

    def seq(
        self,
        prop_seq_norm: torch.Tensor,
        geo_seq: torch.Tensor,
        reset_mask_seq: torch.Tensor | None = None,
        h0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = prop_seq_norm.shape
        fused = torch.cat((prop_seq_norm, self.geo_embed(geo_seq)), dim=-1)
        if reset_mask_seq is None or not bool(reset_mask_seq.any().item()):
            out, _ = self.gru(fused, h0)
            return self.head(out)
        h = (
            torch.zeros(1, B, self.gru_hidden, device=fused.device, dtype=fused.dtype)
            if h0 is None
            else h0
        )
        outs = []
        keep_mask = (~reset_mask_seq).to(fused.dtype)
        for t in range(T):
            h = h * keep_mask[:, t].view(1, B, 1)
            y_t, h = self.gru(fused[:, t : t + 1], h)
            outs.append(y_t)
        return self.head(torch.cat(outs, dim=1))


def fixed24_geo_features(
    rotations: torch.Tensor, goal_rotation: torch.Tensor, multi_frame_vis: bool = False
) -> torch.Tensor:
    """Actor features from a time-ordered wrist rotation history and the goal image rotation."""
    # Only use the frames consumed by the policy. Short histories repeat their earliest frame.
    n = rotations.shape[-3]
    lookbacks = (0, 1, 2, 3) if multi_frame_vis else (0, 1)
    current, previous, *older = [rotations[..., max(0, n - 1 - k), :, :] for k in lookbacks]
    rel = goal_rotation @ current.mT
    rel_prev = goal_rotation @ previous.mT
    rv = _rotmat_to_rotvec(rel)
    rv_prev = _rotmat_to_rotvec(rel_prev)

    def cosine(R: torch.Tensor) -> torch.Tensor:
        return ((R.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True) - 1) * 0.5).clamp(-1, 1)

    similarity = cosine(rel)
    sim_prev = cosine(rel_prev)
    features = [
        matrix_to_rot6d(rel), rv, torch.linalg.vector_norm(rv, dim=-1, keepdim=True),
        ((rv - rv_prev) * 1.5).clamp(-3, 3),
        (_rotmat_to_rotvec(current @ previous.mT) * 1.5).clamp(-3, 3),
        similarity, ((similarity - sim_prev) * 2).clamp(-2, 2), matrix_to_rot6d(current),
    ]
    if multi_frame_vis:
        two_back, three_back = older
        rel_two = goal_rotation @ two_back.mT
        features.extend((
            0.5 * rv + 0.3 * rv_prev + 0.2 * _rotmat_to_rotvec(rel_two),
            (_rotmat_to_rotvec(current @ three_back.mT) * 0.75).clamp(-3, 3),
            0.5 * (sim_prev + cosine(rel_two)), similarity - cosine(goal_rotation @ three_back.mT),
        ))
    return torch.cat(features, dim=-1)


class Fixed24ImaginedReadout:
    """Advance a real wrist observation by the WM's predicted relative rotation."""

    def __init__(
        self, s_0: torch.Tensor, z_hist: torch.Tensor, *, nj: int = 21, multi_frame_vis: bool = False,
    ):
        from multiobj.fixed24_readout import aligned_rotation

        self.or6 = state_slices_rot6d(nj).or6
        self.multi_frame_vis = multi_frame_vis
        with torch.no_grad():
            rotations = aligned_rotation(z_hist)
            self.past = rotations[..., :-1, :, :]
            # Both estimates are in the hand frame. SO3WorldModel.step composes
            # increments on the left: R_obs(t) = R_wm(t) R_wm(0)^T R_obs(0).
            self.start_offset = rot6d_to_matrix(s_0[..., self.or6]).mT @ rotations[..., -1, :, :]

    def step(self, s_hat: torch.Tensor, R_goal: torch.Tensor, *, closed_loop: bool = False) -> torch.Tensor:
        s_in = s_hat if closed_loop else s_hat.detach()
        current = rot6d_to_matrix(s_in[..., self.or6]) @ self.start_offset
        history = torch.cat((self.past, current.unsqueeze(-3)), dim=-3)
        self.past = history[..., 1:, :, :]
        return fixed24_geo_features(history, R_goal.detach(), self.multi_frame_vis)


class Fixed24CalibratedReadout:
    """High-throughput calibrated readout producing exact fixed24_geo_features parity without live rendering."""

    def __init__(
        self,
        s_0: torch.Tensor,
        goal_q_0: torch.Tensor,
        *,
        nj: int = 21,
        multi_frame_vis: bool = False,
        bias_deg: float = 1.0,
        step_noise_deg: float = 0.8,
        goal_bias_deg: float = 1.0,
        miss_prob: float = 0.015,
    ):
        self.or6 = state_slices_rot6d(nj).or6
        self.multi_frame_vis = bool(multi_frame_vis)
        self.bias_deg = float(bias_deg)
        self.step_noise_deg = float(step_noise_deg)
        self.goal_bias_deg = float(goal_bias_deg)
        self.miss_prob = float(miss_prob)
        B, dev, dtype = s_0.shape[0], s_0.device, s_0.dtype
        with torch.no_grad():
            self.R_bias = self._sample_rot(B, self.bias_deg, device=dev, dtype=dtype)
            self.R_goal_bias = self._sample_rot(B, self.goal_bias_deg, device=dev, dtype=dtype)
            R0 = rot6d_to_matrix(s_0.detach()[..., self.or6]) @ self.R_bias
            self.past = R0.unsqueeze(-3).repeat(1, 3, 1, 1)

    @staticmethod
    def _sample_rot(batch_size: int, deg: float, *, clamp_mult: float = 2.5, device, dtype) -> torch.Tensor:
        if deg <= 0.0:
            return torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(batch_size, 3, 3).clone()
        ax = F.normalize(torch.randn(batch_size, 3, device=device, dtype=dtype), dim=-1)
        ang = torch.randn(batch_size, 1, device=device, dtype=dtype).abs().clamp(max=clamp_mult) * math.radians(deg)
        return so3_exp(ax * ang)

    def step(self, s_hat: torch.Tensor, R_goal: torch.Tensor, *, closed_loop: bool = False) -> torch.Tensor:
        s_in = s_hat if closed_loop else s_hat.detach()
        R_cur = rot6d_to_matrix(s_in[..., self.or6])
        B, dev, dtype = R_cur.shape[0], R_cur.device, R_cur.dtype
        with torch.no_grad():
            if self.step_noise_deg > 0.0:
                R_step = so3_exp(torch.randn(B, 3, device=dev, dtype=dtype) * math.radians(self.step_noise_deg))
            else:
                R_step = torch.eye(3, device=dev, dtype=dtype).unsqueeze(0).expand(B, 3, 3)
            R_goal_obs = self.R_goal_bias @ R_goal.detach()
        current = R_step @ R_cur @ self.R_bias
        if (not closed_loop) and self.miss_prob > 0.0:
            miss = torch.rand(B, device=dev) < self.miss_prob
            if miss.any():
                current = torch.where(miss[:, None, None], self.past[:, -1], current)
        history = torch.cat((self.past, current.unsqueeze(-3)), dim=-3)
        self.past = history[..., 1:, :, :]
        return fixed24_geo_features(history, R_goal_obs, self.multi_frame_vis)

    @torch.no_grad()
    def on_goal_switch(self, mask: torch.Tensor, s_cur: torch.Tensor, R_new_goal: torch.Tensor) -> None:
        if mask.any():
            n = int(mask.sum().item())
            self.R_goal_bias[mask] = self._sample_rot(
                n, self.goal_bias_deg, device=self.R_goal_bias.device, dtype=self.R_goal_bias.dtype
            )

    @torch.no_grad()
    def reset_envs(
        self, mask: torch.Tensor, s_cur: torch.Tensor, R_new_goal: torch.Tensor, bbox_gt: torch.Tensor | None = None
    ) -> None:
        if mask.any():
            n = int(mask.sum().item())
            dev, dtype = self.R_bias.device, self.R_bias.dtype
            self.R_bias[mask] = self._sample_rot(n, self.bias_deg, device=dev, dtype=dtype)
            self.R_goal_bias[mask] = self._sample_rot(n, self.goal_bias_deg, device=dev, dtype=dtype)
            R_obs = rot6d_to_matrix(s_cur[mask, self.or6]) @ self.R_bias[mask]
            self.past[mask] = R_obs.unsqueeze(-3).repeat(1, 3, 1, 1)


class ImageGoalMultiObjActor(nn.Module):
    """Cross-object image-goal Actor consuming `[hist_t (o_prop(63) + z(d_z)), z_goal(d_z)]`.
    Strictly ZERO privileged numeric pose/goal inputs and ZERO privileged object descriptors.
    Applies parameter-free `unit_vec(...)` before computing 24D SO(3) relative/temporal/shape readouts.
    Supports stateless MLP (`use_gru=False`, arch_version=4) and recurrent GRU (`use_gru=True`, arch_version=5).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        *,
        obs_window: int = 6,
        d_z: int = 128,
        d_vis: int = 32,
        use_vis_readout: bool = True,
        rel_hidden: int = 384,
        shape_hidden: int = 256,
        hidden: tuple[int, ...] = (512, 512, 256),
        use_gru: bool = False,
        gru_hidden: int = 256,
        multi_frame_vis: bool = False,
        fixed24_readout: bool = False,
    ):
        super().__init__()
        from in_hand_rotation_mjlab.world_model.policy import RunningNorm

        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.obs_window = int(obs_window)
        self.d_z = int(d_z)
        self.step_dim = (self.obs_dim - self.d_z) // self.obs_window
        self.d_prop = self.step_dim - self.d_z
        self.prop_dim = self.obs_window * self.d_prop
        assert self.obs_window * self.step_dim + self.d_z == self.obs_dim
        self.use_vis_readout = bool(use_vis_readout)
        self.fixed24_readout = bool(fixed24_readout)
        if self.fixed24_readout and (not self.use_vis_readout or self.d_z != 192):
            raise ValueError("fixed24_readout requires use_vis_readout=True and d_z=192")
        self.d_vis = 0 if self.use_vis_readout else int(d_vis)
        self.rel_hidden = int(rel_hidden)
        self.shape_hidden = int(shape_hidden)
        self.hidden = tuple(int(h) for h in hidden)
        self.use_gru = bool(use_gru)
        self.gru_hidden = int(gru_hidden)
        self.multi_frame_vis = bool(multi_frame_vis)

        self.register_buffer("_p_nom", torch.tensor([0.042, 0.007, 0.102], dtype=torch.float32), persistent=False)
        self.prop_norm = RunningNorm(self.prop_dim)
        # 24D base: [rel_r6(6), rel_rv(3), rel_err(1), rel_vel(3), step_rv(3), dot_cg(1), d_dot(1), shape_centered(6)]
        # +8D when multi_frame_vis=True: [rel_rv_smooth(3), step_rv_350(3), dot_mid(1), d_dot_350(1)]
        geo_dim = (32 if self.multi_frame_vis else 24) if self.use_vis_readout else 0
        if self.use_gru:
            if not self.use_vis_readout:
                raise ValueError("use_gru=True requires use_vis_readout=True")
            self.net: nn.Module = _ImageGoalGRU(
                self.obs_dim,
                self.act_dim,
                obs_window=self.obs_window,
                d_z=self.d_z,
                geo_dim=geo_dim,
                gru_hidden=self.gru_hidden,
            )
        else:
            self.net = _ImageGoalMLP(
                self.obs_dim,
                self.act_dim,
                obs_window=self.obs_window,
                d_z=self.d_z,
                d_vis=self.d_vis,
                geo_dim=geo_dim,
                hidden=self.hidden,
            )

        if self.use_vis_readout and not self.fixed24_readout:
            self.rel_readout: RelRotProbe | None = RelRotProbe(d_z=self.d_z, hidden=self.rel_hidden)
            self.shape_readout: ShapeProbe | None = ShapeProbe(d_z=self.d_z, hidden=self.shape_hidden)
            for mod in (self.rel_readout, self.shape_readout):
                for p in mod.parameters():
                    p.requires_grad_(False)
                mod.eval()
        else:
            self.rel_readout = None
            self.shape_readout = None

    def load_vis_readouts(
        self,
        rel_sd: dict[str, torch.Tensor],
        shape_sd: dict[str, torch.Tensor],
    ) -> None:
        if self.rel_readout is None or self.shape_readout is None:
            raise RuntimeError("This actor does not use learned relative-rotation and shape probes")
        self.rel_readout.load_state_dict(rel_sd, strict=True)
        self.shape_readout.load_state_dict(shape_sd, strict=True)
        for mod in (self.rel_readout, self.shape_readout):
            for p in mod.parameters():
                p.requires_grad_(False)
            mod.eval()

    def trainable_parameters(self) -> list[nn.Parameter]:
        return list(self.net.parameters())

    def train(self, mode: bool = True) -> "ImageGoalMultiObjActor":
        super().train(mode)
        if self.rel_readout is not None:
            self.rel_readout.eval()
        if self.shape_readout is not None:
            self.shape_readout.eval()
        return self

    def extract_prop_flat(self, obs: torch.Tensor) -> torch.Tensor:
        x_steps = obs[..., : self.obs_window * self.step_dim].view(
            *obs.shape[:-1], self.obs_window, self.step_dim
        )
        return x_steps[..., : self.d_prop].reshape(*obs.shape[:-1], self.prop_dim)

    @torch.no_grad()
    def update_norm(self, obs: torch.Tensor) -> None:
        self.prop_norm.update(self.extract_prop_flat(obs))

    def _split_unit_visuals(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_goal_u = unit_vec(obs[..., -self.d_z :])
        z_cur_u = unit_vec(obs[..., -2 * self.d_z : -self.d_z])
        if self.obs_window >= 2:
            z_prev_u = unit_vec(obs[..., -(self.d_z + self.step_dim + self.d_z) : -(self.d_z + self.step_dim)])
        else:
            z_prev_u = z_cur_u
        return z_cur_u, z_prev_u, z_goal_u

    def _split_unit_visual_frames(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_goal_u = unit_vec(obs[..., -self.d_z :])
        x_steps = obs[..., : self.obs_window * self.step_dim].view(
            *obs.shape[:-1], self.obs_window, self.step_dim
        )
        i0 = self.obs_window - 1
        i1 = max(0, self.obs_window - 2)
        i2 = max(0, self.obs_window - 3)
        i3 = max(0, self.obs_window - 4)
        z_cur_u = unit_vec(x_steps[..., i0, self.d_prop :])
        z_prev_u = unit_vec(x_steps[..., i1, self.d_prop :])
        z_m2_u = unit_vec(x_steps[..., i2, self.d_prop :])
        z_m3_u = unit_vec(x_steps[..., i3, self.d_prop :])
        return z_cur_u, z_prev_u, z_m2_u, z_m3_u, z_goal_u

    def compute_geo_feat(self, obs: torch.Tensor) -> torch.Tensor:
        if self.fixed24_readout:
            from multiobj.fixed24_readout import aligned_rotation

            steps = obs[..., : self.obs_window * self.step_dim].reshape(
                *obs.shape[:-1], self.obs_window, self.step_dim
            )
            return fixed24_geo_features(
                aligned_rotation(steps[..., self.d_prop :]), aligned_rotation(obs[..., -self.d_z :]),
                self.multi_frame_vis,
            )
        if self.rel_readout is None or self.shape_readout is None:
            raise RuntimeError("compute_geo_feat requires use_vis_readout=True")
        if self.multi_frame_vis:
            z_cur_u, z_prev_u, z_m2_u, z_m3_u, z_goal_u = self._split_unit_visual_frames(obs)
        else:
            z_cur_u, z_prev_u, z_goal_u = self._split_unit_visuals(obs)
        # Weights are frozen, so autograd flows cleanly through z_cur_u without modifying readout weights.
        R_rel_cur = rot6d_to_matrix(self.rel_readout(z_cur_u, z_goal_u))
        rel_r6 = matrix_to_rot6d(R_rel_cur)
        rel_rv = _rotmat_to_rotvec(R_rel_cur)
        rel_err = torch.sqrt((rel_rv * rel_rv).sum(dim=-1, keepdim=True) + 1e-8)
        rel_rv_prev = _rotmat_to_rotvec(rot6d_to_matrix(self.rel_readout(z_prev_u, z_goal_u)))
        rel_vel = ((rel_rv - rel_rv_prev) * 1.5).clamp(-3.0, 3.0)
        step_rv = (_rotmat_to_rotvec(rot6d_to_matrix(self.rel_readout(z_prev_u, z_cur_u))) * 1.5).clamp(-3.0, 3.0)
        dot_cg = (z_cur_u * z_goal_u).sum(dim=-1, keepdim=True)
        dot_prev = (z_prev_u * z_goal_u).sum(dim=-1, keepdim=True)
        d_dot = ((dot_cg - dot_prev) * 2.0).clamp(-2.0, 2.0)
        shape_raw = self.shape_readout(z_cur_u)
        shape_centered = torch.cat(
            ((shape_raw[..., :3] - self._p_nom) * 15.0, (shape_raw[..., 3:6] - 0.055) * 15.0),
            dim=-1,
        )
        base_24 = torch.cat((rel_r6, rel_rv, rel_err, rel_vel, step_rv, dot_cg, d_dot, shape_centered), dim=-1)
        if not self.multi_frame_vis:
            return base_24
        rel_rv_m2 = _rotmat_to_rotvec(rot6d_to_matrix(self.rel_readout(z_m2_u, z_goal_u)))
        rel_rv_smooth = 0.50 * rel_rv + 0.30 * rel_rv_prev + 0.20 * rel_rv_m2
        step_rv_350 = (_rotmat_to_rotvec(rot6d_to_matrix(self.rel_readout(z_m3_u, z_cur_u))) * 0.75).clamp(-3.0, 3.0)
        dot_m2 = (z_m2_u * z_goal_u).sum(dim=-1, keepdim=True)
        dot_m3 = (z_m3_u * z_goal_u).sum(dim=-1, keepdim=True)
        dot_mid = 0.50 * (dot_prev + dot_m2)
        d_dot_350 = ((dot_cg - dot_m3) * 1.0).clamp(-2.0, 2.0)
        return torch.cat((base_24, rel_rv_smooth, step_rv_350, dot_mid, d_dot_350), dim=-1)

    def init_hidden(self, batch_size: int, device: torch.device | str | None = None) -> torch.Tensor:
        dev = self._p_nom.device if device is None else torch.device(device)
        dim = self.gru_hidden if self.use_gru else 0
        return torch.zeros(1, int(batch_size), dim, device=dev, dtype=torch.float32)

    def _flatten_prop(self, prop_hist: torch.Tensor) -> torch.Tensor:
        if prop_hist.ndim >= 3 and prop_hist.shape[-2:] == (self.obs_window, self.d_prop):
            return prop_hist.reshape(*prop_hist.shape[:-2], self.prop_dim)
        return prop_hist

    def forward_from_geo(
        self,
        prop_hist: torch.Tensor,
        geo_feat: torch.Tensor,
        noise: float = 0.0,
        return_pre_tanh: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        prop_flat = self._flatten_prop(prop_hist)
        if self.use_gru:
            pre, _ = self.net.step(self.prop_norm(prop_flat), geo_feat, h=None)
        else:
            pre = self.net(self.prop_norm(prop_flat), geo_feat=geo_feat)
        if noise > 0.0:
            pre = pre + noise * torch.randn_like(pre)
        act = torch.tanh(pre)
        return (act, pre) if return_pre_tanh else act

    def forward_from_geo_step(
        self,
        prop_hist: torch.Tensor,
        geo_feat: torch.Tensor,
        h: torch.Tensor | None = None,
        noise: float = 0.0,
        return_pre_tanh: bool = False,
    ) -> tuple[torch.Tensor | tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        prop_flat = self._flatten_prop(prop_hist)
        if self.use_gru:
            pre, h_next = self.net.step(self.prop_norm(prop_flat), geo_feat, h=h)
        else:
            pre = self.net(self.prop_norm(prop_flat), geo_feat=geo_feat)
            h_next = self.init_hidden(prop_flat.shape[0], prop_flat.device) if h is None else h
        if noise > 0.0:
            pre = pre + noise * torch.randn_like(pre)
        act = torch.tanh(pre)
        return ((act, pre) if return_pre_tanh else act), h_next

    def forward_from_geo_seq(
        self,
        prop_seq: torch.Tensor,
        geo_seq: torch.Tensor,
        reset_mask_seq: torch.Tensor | None = None,
        h0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T = prop_seq.shape[:2]
        prop_flat = prop_seq.reshape(B, T, self.prop_dim)
        prop_normed = self.prop_norm(prop_flat.reshape(B * T, self.prop_dim)).view(B, T, self.prop_dim)
        if self.use_gru:
            pre = self.net.seq(prop_normed, geo_seq, reset_mask_seq=reset_mask_seq, h0=h0)
        else:
            pre = self.net(
                prop_normed.reshape(B * T, self.prop_dim),
                geo_feat=geo_seq.reshape(B * T, -1),
            ).view(B, T, self.act_dim)
        return torch.tanh(pre)

    def step_recurrent(
        self,
        obs: torch.Tensor,
        h: torch.Tensor | None = None,
        noise: float = 0.0,
        return_pre_tanh: bool = False,
    ) -> tuple[torch.Tensor | tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        prop_flat = self.extract_prop_flat(obs)
        if self.use_vis_readout:
            return self.forward_from_geo_step(
                prop_flat, self.compute_geo_feat(obs), h=h, noise=noise, return_pre_tanh=return_pre_tanh
            )
        return self.forward(obs, noise=noise, return_pre_tanh=return_pre_tanh), (
            self.init_hidden(obs.shape[0], obs.device) if h is None else h
        )

    def forward(
        self,
        obs: torch.Tensor,
        noise: float = 0.0,
        return_pre_tanh: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        prop_flat = self.extract_prop_flat(obs)
        if self.use_vis_readout:
            return self.forward_from_geo(
                prop_flat, self.compute_geo_feat(obs), noise=noise, return_pre_tanh=return_pre_tanh
            )
        z_cur_u, _z_prev_u, z_goal_u = self._split_unit_visuals(obs)
        pre = self.net(self.prop_norm(prop_flat), geo_feat=None, z_u_cur=z_cur_u, z_u_goal=z_goal_u)
        if noise > 0.0:
            pre = pre + noise * torch.randn_like(pre)
        act = torch.tanh(pre)
        return (act, pre) if return_pre_tanh else act

    def checkpoint(self, **extra) -> dict[str, Any]:
        return dict(
            kind="image_goal_multiobj_actor",
            arch_version=5 if self.use_gru else 4,
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            obs_window=self.obs_window,
            d_z=self.d_z,
            d_vis=self.d_vis,
            use_vis_readout=self.use_vis_readout,
            fixed24_readout=self.fixed24_readout,
            rel_hidden=self.rel_hidden,
            shape_hidden=self.shape_hidden,
            hidden=self.hidden,
            use_gru=self.use_gru,
            gru_hidden=self.gru_hidden,
            multi_frame_vis=self.multi_frame_vis,
            state_dict={k: v.detach().cpu() for k, v in self.state_dict().items()},
            **extra,
        )

    @classmethod
    def from_checkpoint(cls, ck: dict[str, Any]) -> "ImageGoalMultiObjActor":
        a = cls(
            ck["obs_dim"],
            ck["act_dim"],
            obs_window=int(ck.get("obs_window", 6)),
            d_z=int(ck.get("d_z", 128)),
            d_vis=int(ck.get("d_vis", 32)),
            use_vis_readout=bool(ck.get("use_vis_readout", True)),
            fixed24_readout=bool(ck.get("fixed24_readout", False)),
            rel_hidden=int(ck.get("rel_hidden", 256)),
            shape_hidden=int(ck.get("shape_hidden", 256)),
            hidden=tuple(ck.get("hidden", (512, 512, 256))),
            use_gru=bool(ck.get("use_gru", False)),
            gru_hidden=int(ck.get("gru_hidden", 256)),
            multi_frame_vis=bool(ck.get("multi_frame_vis", False)),
        )
        a.load_state_dict(ck["state_dict"])
        for mod in (a.rel_readout, a.shape_readout):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(False)
                mod.eval()
        return a


class ImaginedVisualReadout:
    """SE(3)-equivariant Stage-3 visual readout calibrated to live 4ch E_vis + RelRotProbe + ShapeProbe.
    Uses clean sampled per-trajectory visual biases/noise (exact analogue of so3_optb's ImaginedPoseCamera)
    instead of E_0-derived bias, avoiding occlusion/bias death spirals, with balanced O(1) geo_feat scales.
    """

    def __init__(
        self,
        s_0: torch.Tensor,
        goal_q_0: torch.Tensor,
        bbox_gt: torch.Tensor,
        *,
        nj: int = 21,
        alpha: float = 1.0,
        p_nom: tuple[float, float, float] = (0.042, 0.007, 0.102),
        near_bias_deg: float = 10.0,
        step_noise_deg: float = 3.5,
        temp_noise_deg: float = 3.5,
        dot_offset: float = -0.03,
        dot_bias_std: float = 0.06,
        dot_step_noise: float = 0.02,
        pos_bias_m: float = 0.003,
        bbox_bias_m: float = 0.006,
        pos_step_noise_m: float = 0.0015,
        multi_frame_vis: bool = False,
    ):
        self.sl = state_slices_rot6d(nj)
        self.alpha = float(alpha)
        self.near_bias_deg = float(near_bias_deg)
        self.step_noise_deg = float(step_noise_deg)
        self.temp_noise_deg = float(temp_noise_deg)
        self.dot_offset = float(dot_offset)
        self.dot_bias_std = float(dot_bias_std)
        self.dot_step_noise = float(dot_step_noise)
        self.pos_bias_m = float(pos_bias_m)
        self.bbox_bias_m = float(bbox_bias_m)
        self.pos_step_noise_m = float(pos_step_noise_m)
        self.multi_frame_vis = bool(multi_frame_vis)

        B = s_0.shape[0]
        dev = s_0.device
        dtype = s_0.dtype
        self._p_nom = torch.tensor(p_nom, device=dev, dtype=dtype)

        with torch.no_grad():
            self.R_bias = self._sample_bias(B, dev, dtype)
            self.rv_far = self._sample_far_rv(B, dev, dtype)
            self.e_dot = (torch.randn(B, 1, device=dev, dtype=dtype) * self.dot_bias_std).clamp(-0.25, 0.25)
            self.e_p = (torch.randn(B, 3, device=dev, dtype=dtype) * self.pos_bias_m).clamp(-0.012, 0.012)
            self.bbox_obs = (
                bbox_gt.detach().to(device=dev, dtype=dtype)
                + (torch.randn(B, 3, device=dev, dtype=dtype) * self.bbox_bias_m).clamp(-0.015, 0.015)
            ).clamp(0.02, 0.12)
            self.prev_rel_rv: torch.Tensor | None = None
            self.prev_rel_rv_2: torch.Tensor | None = None
            self.prev_R = rot6d_to_matrix(s_0.detach()[:, self.sl.or6])
            self.prev_R_2 = self.prev_R
            self.prev_R_3 = self.prev_R
            self.prev_dot: torch.Tensor | None = None
            self.prev_dot_2: torch.Tensor | None = None
            self.prev_dot_3: torch.Tensor | None = None

    def _sample_bias(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        bias_ax = F.normalize(torch.randn(batch_size, 3, device=device, dtype=dtype), dim=-1)
        bias_ang = torch.randn(batch_size, 1, device=device, dtype=dtype).abs().clamp(max=1.8) * math.radians(
            self.near_bias_deg
        )
        return so3_exp(bias_ax * bias_ang)

    @staticmethod
    def _sample_far_rv(batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return F.normalize(torch.randn(batch_size, 3, device=device, dtype=dtype), dim=-1) * (
            0.55 + 0.90 * torch.rand(batch_size, 1, device=device, dtype=dtype)
        )

    def step(self, s_hat: torch.Tensor, R_goal: torch.Tensor, *, closed_loop: bool = False) -> torch.Tensor:
        s_in = s_hat if closed_loop else s_hat.detach()
        R_cur = rot6d_to_matrix(s_in[:, self.sl.or6])
        p_cur = s_in[:, self.sl.oq]
        B = s_in.shape[0]
        dev = s_in.device
        dtype = s_in.dtype

        R_rel_true = R_goal.detach() @ R_cur.transpose(-2, -1)
        rv_true = _rotmat_to_rotvec(R_rel_true)
        err_true = torch.sqrt((rv_true * rv_true).sum(dim=-1, keepdim=True) + 1e-8)
        vis_w = torch.sigmoid((math.radians(130.0) - err_true) / math.radians(18.0))

        with torch.no_grad():
            R_step_n = so3_exp(torch.randn(B, 3, device=dev, dtype=dtype) * math.radians(self.step_noise_deg))
            R_temp_n = so3_exp(torch.randn(B, 3, device=dev, dtype=dtype) * math.radians(self.temp_noise_deg))
            n_dot = torch.randn(B, 1, device=dev, dtype=dtype) * self.dot_step_noise
            n_p = torch.randn(B, 3, device=dev, dtype=dtype) * self.pos_step_noise_m
            n_b = torch.randn(B, 3, device=dev, dtype=dtype) * self.pos_step_noise_m

        rv_obs = _rotmat_to_rotvec(R_step_n @ self.R_bias @ R_rel_true)
        rel_rv = vis_w * rv_obs + (1.0 - vis_w) * self.rv_far
        rel_r6 = matrix_to_rot6d(so3_exp(rel_rv))
        rel_err = torch.sqrt((rel_rv * rel_rv).sum(dim=-1, keepdim=True) + 1e-8)
        rel_vel = (
            torch.zeros_like(rel_rv)
            if self.prev_rel_rv is None
            else ((rel_rv - self.prev_rel_rv) * 1.5).clamp(-3.0, 3.0)
        )
        step_rv = (_rotmat_to_rotvec(R_temp_n @ (R_cur @ self.prev_R.transpose(-2, -1))) * 1.5).clamp(-3.0, 3.0)

        dot_cg = (torch.exp(-self.alpha * err_true) + self.dot_offset + self.e_dot + n_dot).clamp(-1.0, 1.0)
        d_dot = (
            torch.zeros_like(dot_cg)
            if self.prev_dot is None
            else ((dot_cg - self.prev_dot) * 2.0).clamp(-2.0, 2.0)
        )

        p_obs = p_cur + self.e_p + n_p
        bbox_obs = self.bbox_obs + n_b
        shape_centered = torch.cat(
            ((p_obs - self._p_nom) * 15.0, (bbox_obs - 0.055) * 15.0),
            dim=-1,
        )

        rel_rv_m1 = rel_rv if self.prev_rel_rv is None else self.prev_rel_rv
        rel_rv_m2 = rel_rv_m1 if self.prev_rel_rv_2 is None else self.prev_rel_rv_2
        dot_m1 = dot_cg if self.prev_dot is None else self.prev_dot
        dot_m2 = dot_m1 if self.prev_dot_2 is None else self.prev_dot_2
        dot_m3 = dot_m2 if self.prev_dot_3 is None else self.prev_dot_3

        self.prev_rel_rv_2 = self.prev_rel_rv
        self.prev_rel_rv = rel_rv
        prev_R_3 = self.prev_R_3
        self.prev_R_3 = self.prev_R_2
        self.prev_R_2 = self.prev_R
        self.prev_R = R_cur
        self.prev_dot_3 = self.prev_dot_2
        self.prev_dot_2 = self.prev_dot
        self.prev_dot = dot_cg

        base_24 = torch.cat((rel_r6, rel_rv, rel_err, rel_vel, step_rv, dot_cg, d_dot, shape_centered), dim=-1)
        if not self.multi_frame_vis:
            return base_24
        with torch.no_grad():
            R_temp_n3 = so3_exp(torch.randn(B, 3, device=dev, dtype=dtype) * math.radians(self.temp_noise_deg))
        rel_rv_smooth = 0.50 * rel_rv + 0.30 * rel_rv_m1 + 0.20 * rel_rv_m2
        step_rv_350 = (_rotmat_to_rotvec(R_temp_n3 @ (R_cur @ prev_R_3.transpose(-2, -1))) * 0.75).clamp(-3.0, 3.0)
        dot_mid = 0.50 * (dot_m1 + dot_m2)
        d_dot_350 = ((dot_cg - dot_m3) * 1.0).clamp(-2.0, 2.0)
        return torch.cat((base_24, rel_rv_smooth, step_rv_350, dot_mid, d_dot_350), dim=-1)

    @torch.no_grad()
    def on_goal_switch(self, mask: torch.Tensor, s_cur: torch.Tensor, R_new_goal: torch.Tensor) -> None:
        if not bool(mask.any().item()):
            return
        B = s_cur.shape[0]
        dev = s_cur.device
        dtype = s_cur.dtype
        new_R_bias = self._sample_bias(B, dev, dtype)
        new_rv_far = self._sample_far_rv(B, dev, dtype)
        new_e_dot = (torch.randn(B, 1, device=dev, dtype=dtype) * self.dot_bias_std).clamp(-0.25, 0.25)

        m1 = mask[:, None]
        m2 = mask[:, None, None]
        self.R_bias = torch.where(m2, new_R_bias, self.R_bias)
        self.rv_far = torch.where(m1, new_rv_far, self.rv_far)
        self.e_dot = torch.where(m1, new_e_dot, self.e_dot)

        R_cur = rot6d_to_matrix(s_cur.detach()[:, self.sl.or6])
        R_rel_new = R_new_goal.detach() @ R_cur.transpose(-2, -1)
        rv_true = _rotmat_to_rotvec(R_rel_new)
        err_new = torch.sqrt((rv_true * rv_true).sum(dim=-1, keepdim=True) + 1e-8)
        vis_w = torch.sigmoid((math.radians(130.0) - err_new) / math.radians(18.0))
        R_step_n = so3_exp(torch.randn(B, 3, device=dev, dtype=dtype) * math.radians(self.step_noise_deg))
        rv_obs = _rotmat_to_rotvec(R_step_n @ self.R_bias @ R_rel_new)
        new_prev_rv = vis_w * rv_obs + (1.0 - vis_w) * self.rv_far
        n_dot = torch.randn(B, 1, device=dev, dtype=dtype) * self.dot_step_noise
        new_prev_dot = (torch.exp(-self.alpha * err_new) + self.dot_offset + self.e_dot + n_dot).clamp(-1.0, 1.0)

        if self.prev_rel_rv is not None:
            self.prev_rel_rv = torch.where(m1, new_prev_rv, self.prev_rel_rv)
        if self.prev_rel_rv_2 is not None:
            self.prev_rel_rv_2 = torch.where(m1, new_prev_rv, self.prev_rel_rv_2)
        if self.prev_dot is not None:
            self.prev_dot = torch.where(m1, new_prev_dot, self.prev_dot)
        if self.prev_dot_2 is not None:
            self.prev_dot_2 = torch.where(m1, new_prev_dot, self.prev_dot_2)
        if self.prev_dot_3 is not None:
            self.prev_dot_3 = torch.where(m1, new_prev_dot, self.prev_dot_3)

    @torch.no_grad()
    def reset_envs(
        self,
        mask: torch.Tensor,
        s_cur: torch.Tensor,
        R_new_goal: torch.Tensor,
        bbox_gt: torch.Tensor,
    ) -> None:
        if not bool(mask.any().item()):
            return
        B = s_cur.shape[0]
        dev = s_cur.device
        dtype = s_cur.dtype
        new_R_bias = self._sample_bias(B, dev, dtype)
        new_rv_far = self._sample_far_rv(B, dev, dtype)
        new_e_dot = (torch.randn(B, 1, device=dev, dtype=dtype) * self.dot_bias_std).clamp(-0.25, 0.25)
        new_e_p = (torch.randn(B, 3, device=dev, dtype=dtype) * self.pos_bias_m).clamp(-0.012, 0.012)
        new_bbox_obs = (
            bbox_gt.detach().to(device=dev, dtype=dtype)
            + (torch.randn(B, 3, device=dev, dtype=dtype) * self.bbox_bias_m).clamp(-0.015, 0.015)
        ).clamp(0.02, 0.12)

        m1 = mask[:, None]
        m2 = mask[:, None, None]
        self.R_bias = torch.where(m2, new_R_bias, self.R_bias)
        self.rv_far = torch.where(m1, new_rv_far, self.rv_far)
        self.e_dot = torch.where(m1, new_e_dot, self.e_dot)
        self.e_p = torch.where(m1, new_e_p, self.e_p)
        self.bbox_obs = torch.where(m1, new_bbox_obs, self.bbox_obs)

        R_cur = rot6d_to_matrix(s_cur.detach()[:, self.sl.or6])
        self.prev_R = torch.where(m2, R_cur, self.prev_R)
        self.prev_R_2 = torch.where(m2, R_cur, self.prev_R_2)
        self.prev_R_3 = torch.where(m2, R_cur, self.prev_R_3)

        R_rel_new = R_new_goal.detach() @ R_cur.transpose(-2, -1)
        rv_true = _rotmat_to_rotvec(R_rel_new)
        err_new = torch.sqrt((rv_true * rv_true).sum(dim=-1, keepdim=True) + 1e-8)
        vis_w = torch.sigmoid((math.radians(130.0) - err_new) / math.radians(18.0))
        R_step_n = so3_exp(torch.randn(B, 3, device=dev, dtype=dtype) * math.radians(self.step_noise_deg))
        rv_obs = _rotmat_to_rotvec(R_step_n @ self.R_bias @ R_rel_new)
        new_prev_rv = vis_w * rv_obs + (1.0 - vis_w) * self.rv_far
        n_dot = torch.randn(B, 1, device=dev, dtype=dtype) * self.dot_step_noise
        new_prev_dot = (torch.exp(-self.alpha * err_new) + self.dot_offset + self.e_dot + n_dot).clamp(-1.0, 1.0)

        if self.prev_rel_rv is not None:
            self.prev_rel_rv = torch.where(m1, new_prev_rv, self.prev_rel_rv)
        if self.prev_rel_rv_2 is not None:
            self.prev_rel_rv_2 = torch.where(m1, new_prev_rv, self.prev_rel_rv_2)
        if self.prev_dot is not None:
            self.prev_dot = torch.where(m1, new_prev_dot, self.prev_dot)
        if self.prev_dot_2 is not None:
            self.prev_dot_2 = torch.where(m1, new_prev_dot, self.prev_dot_2)
        if self.prev_dot_3 is not None:
            self.prev_dot_3 = torch.where(m1, new_prev_dot, self.prev_dot_3)
