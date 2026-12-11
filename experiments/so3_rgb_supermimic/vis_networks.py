"""Visual networks for SO(3) + RGB SuperMimic:
- VisualEncoder (`E_vis`) with SpatialSoftmax / 2D Positional Cross-Attention proj_head
  (strictly forbidding Global Average Pooling).
- Auxiliary PoseProbe + `L_probe` for anti-collapse training of `proj_head`.
- Zero-initialized 3-layer SiLU+LayerNorm MLP `DeltaVisHead` (`delta_g`).
- Detached `L_vis` loss with `vis_skill_score` & `z_std` diagnostics.
- Per-trajectory 10x median adaptive BPTT gradient clipper (`Contract E`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from so3_rgb_task import compute_delta_s, geodesic_error_rot6d, matrix_to_rot6d, rot6d_to_matrix, state_slices_rot6d


# ---------------------------------------------------------------------------
# Anti-GAP Assertion & Spatial Projection Heads (Contract B)
# ---------------------------------------------------------------------------

def assert_no_global_avg_pool(module: nn.Module, name: str = "proj_head") -> None:
    """Enforce Contract B: proj_head MUST preserve spatial layout (no AvgPool/GAP)."""
    forbidden = (nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool1d, nn.AvgPool2d, nn.AvgPool1d, nn.AvgPool3d)
    for mod_name, sub in module.named_modules():
        if isinstance(sub, forbidden):
            raise AssertionError(
                f"Forbidden Global/Average Pooling module {type(sub).__name__} found at {name}.{mod_name}"
            )


class SpatialSoftmaxProjHead(nn.Module):
    """Translation-invariant Spatial Softmax + spatial-attention local pooling -> d_z latent (Contract B).

    Splits expected keypoint coordinates into:
    - global centroid (u_mean, v_mean) [2D] capturing object screen translation
    - centered relative keypoints (u_c - u_mean, v_c - v_mean) [2*K] translation-invariant SO(3) layout
    - spatial spread (su_c, sv_c) [2*K]
    - attention-weighted per-channel + 4-region local appearance features (no GAP/AvgPool).
    """

    def __init__(
        self,
        in_channels: int = 128,
        d_z: int = 128,
        num_kp: int | None = None,
        temperature: float = 0.35,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.d_z = int(d_z)
        self.num_kp = int(self.in_channels if num_kp is None else num_kp)
        self.log_temp = nn.Parameter(torch.tensor(math.log(float(temperature)), dtype=torch.float32))
        self.kp_conv = nn.Conv2d(self.in_channels, self.num_kp, kernel_size=1)
        self.region_attn_conv = nn.Conv2d(self.in_channels, 4, kernel_size=1)
        self.region_val_conv = nn.Conv2d(self.in_channels, 64, kernel_size=1)
        self.ln_kp = nn.LayerNorm(self.in_channels)
        self.ln_reg = nn.LayerNorm(4 * 64)
        feat_dim = 2 + 4 * self.num_kp + self.in_channels + 4 * 64
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, self.d_z),
            nn.LayerNorm(self.d_z),
        )
        self._coord_cache: dict[tuple[int, int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
        assert_no_global_avg_pool(self, "SpatialSoftmaxProjHead")

    def _coords(self, H: int, W: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (H, W, str(device), dtype)
        if key not in self._coord_cache:
            ys = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype)
            xs = torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            self._coord_cache[key] = (gx.reshape(1, 1, H * W), gy.reshape(1, 1, H * W))
        return self._coord_cache[key]

    def forward(self, f_map: torch.Tensor) -> torch.Tensor:
        """Project (B, C, Hf, Wf) -> (B, d_z) keeping centered 2D SO(3) structure + centroid."""
        heat = self.kp_conv(f_map)  # (B, K, Hf, Wf)
        B, K, Hf, Wf = heat.shape
        C = f_map.shape[1]
        temp = self.log_temp.exp().clamp(0.1, 10.0)
        weights = F.softmax(heat.view(B, K, Hf * Wf) / temp, dim=-1)
        cx, cy = self._coords(Hf, Wf, heat.device, heat.dtype)
        u_c = (weights * cx).sum(dim=-1)
        v_c = (weights * cy).sum(dim=-1)
        u_mean = u_c.mean(dim=-1, keepdim=True)
        v_mean = v_c.mean(dim=-1, keepdim=True)
        centroid = torch.cat((u_mean, v_mean), dim=-1)  # (B, 2)
        du_c = u_c - u_mean
        dv_c = v_c - v_mean
        su_c = torch.sqrt((weights * (cx - u_c.unsqueeze(-1)).pow(2)).sum(dim=-1) + 1e-6)
        sv_c = torch.sqrt((weights * (cy - v_c.unsqueeze(-1)).pow(2)).sum(dim=-1) + 1e-6)

        f_flat = f_map.view(B, C, Hf * Wf)
        if K == C:
            f_kp = self.ln_kp((weights * f_flat).sum(dim=-1))  # (B, C)
        else:
            f_kp = self.ln_kp(torch.bmm(weights, f_flat.transpose(1, 2)).mean(dim=1))  # (B, C)

        rw = F.softmax(self.region_attn_conv(f_map).view(B, 4, Hf * Wf) / temp, dim=-1)
        rv = self.region_val_conv(f_map).view(B, 64, Hf * Wf)
        f_reg = self.ln_reg(torch.bmm(rw, rv.transpose(1, 2)).reshape(B, 256))

        feat = torch.cat((centroid, du_c, dv_c, su_c, sv_c, f_kp, f_reg), dim=-1)
        return self.mlp(feat)


class PositionalCrossAttentionProjHead(nn.Module):
    """2D Sinusoidal Positional Encoding + Learned Multi-Query Cross-Attention -> d_z."""

    def __init__(
        self,
        in_channels: int = 128,
        d_z: int = 128,
        num_queries: int = 16,
        d_attn: int = 128,
        num_heads: int = 4,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.d_z = int(d_z)
        self.num_queries = int(num_queries)
        self.d_attn = int(d_attn)
        self.kv_proj = nn.Conv2d(self.in_channels, self.d_attn, kernel_size=1)
        self.queries = nn.Parameter(torch.randn(1, self.num_queries, self.d_attn) * 0.02)
        self.attn = nn.MultiheadAttention(self.d_attn, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(self.d_attn)
        self.mlp = nn.Sequential(
            nn.Linear(self.num_queries * self.d_attn, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, self.d_z),
            nn.LayerNorm(self.d_z),
        )
        self._pe_cache: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}
        assert_no_global_avg_pool(self, "PositionalCrossAttentionProjHead")

    def _sin_pe_2d(self, H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (H, W, str(device), dtype)
        if key not in self._pe_cache:
            half = self.d_attn // 2
            quarter = half // 2
            freqs = torch.exp(
                torch.arange(quarter, device=device, dtype=dtype) * (-math.log(10000.0) / max(quarter, 1))
            )
            ys = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype)
            xs = torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            ay = gy.reshape(H * W, 1) * freqs.unsqueeze(0)
            ax = gx.reshape(H * W, 1) * freqs.unsqueeze(0)
            pe = torch.cat((torch.sin(ay), torch.cos(ay), torch.sin(ax), torch.cos(ax)), dim=-1)
            if pe.shape[-1] < self.d_attn:
                pe = F.pad(pe, (0, self.d_attn - pe.shape[-1]))
            self._pe_cache[key] = pe[:, : self.d_attn].unsqueeze(0)
        return self._pe_cache[key]

    def forward(self, f_map: torch.Tensor) -> torch.Tensor:
        tokens = self.kv_proj(f_map)
        B, C, Hf, Wf = tokens.shape
        kv = tokens.flatten(2).transpose(1, 2) + self._sin_pe_2d(Hf, Wf, tokens.device, tokens.dtype)
        q = self.queries.expand(B, -1, -1)
        out, _ = self.attn(q, kv, kv, need_weights=False)
        out = self.norm1(q + out)
        return self.mlp(out.reshape(B, self.num_queries * self.d_attn))


# ---------------------------------------------------------------------------
# Visual Encoder E_vis (conv4 or ResBlock-GN Conv Trunk + Spatial Proj)
# ---------------------------------------------------------------------------

class ResBlockGN(nn.Module):
    """3x3 residual block with GroupNorm(8) + SiLU preserving fine local ArUco bit patterns."""

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, channels),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class VisualEncoder(nn.Module):
    """Compact visual encoder E_vis: I_t (B, 3, H, W) -> f_map -> z_t (B, d_z)."""

    def __init__(
        self,
        d_z: int = 128,
        proj_type: str = "spatial_softmax",
        img_hw: tuple[int, int] = (120, 160),
        backbone_type: str = "conv4",
    ):
        super().__init__()
        assert d_z in (128, 192) or d_z > 0
        self.d_z = int(d_z)
        self.proj_type = str(proj_type)
        self.img_hw = tuple(int(v) for v in img_hw)
        self.backbone_type = str(backbone_type)
        self.forward_calls = 0

        if self.backbone_type == "conv4":
            # Exact layer indices (0,1, 3,4, 6,7, 9,10) match goaldex_so3 visual_encoder trunk.
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),   # 0
                nn.GroupNorm(8, 32),                                     # 1
                nn.ELU(),                                                # 2
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 3
                nn.GroupNorm(8, 64),                                     # 4
                nn.ELU(),                                                # 5
                nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),  # 6
                nn.GroupNorm(8, 96),                                     # 7
                nn.ELU(),                                                # 8
                nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1), # 9
                nn.GroupNorm(8, 128),                                    # 10
                nn.ELU(),                                                # 11
            )
            feat_channels = 128
        elif self.backbone_type == "conv_res":
            # Higher-capacity GroupNorm residual CNN for 6x6 monochrome ArUco bit decoding.
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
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
                nn.Conv2d(128, 192, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 192),
                nn.SiLU(),
                ResBlockGN(192),
            )
            feat_channels = 192
        else:
            raise ValueError(f"Unknown backbone_type {self.backbone_type!r}; choose 'conv4' or 'conv_res'")

        if self.proj_type == "spatial_softmax":
            self.proj_head: nn.Module = SpatialSoftmaxProjHead(in_channels=feat_channels, d_z=self.d_z)
        elif self.proj_type == "cross_attn":
            self.proj_head = PositionalCrossAttentionProjHead(in_channels=feat_channels, d_z=self.d_z)
        else:
            raise ValueError(f"Unknown proj_type {self.proj_type!r}; choose 'spatial_softmax' or 'cross_attn'")
        assert_no_global_avg_pool(self.proj_head, "VisualEncoder.proj_head")

    def feature_map_shape(self, img_hw: tuple[int, int] | None = None) -> tuple[int, int, int]:
        h, w = img_hw or self.img_hw
        with torch.no_grad():
            dev = next(self.backbone.parameters()).device
            dummy = torch.zeros(1, 3, h, w, device=dev)
            feat = self.backbone(dummy)
        return (int(feat.shape[1]), int(feat.shape[2]), int(feat.shape[3]))

    def extract_feature_map(self, img_bchw: torch.Tensor) -> torch.Tensor:
        x = img_bchw * 2.0 - 1.0  # [0, 1] -> [-1, 1]
        return self.backbone(x)

    def project_feature_map(self, f_map: torch.Tensor) -> torch.Tensor:
        return self.proj_head(f_map)

    def forward(self, img_bchw: torch.Tensor, *, return_fmap: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        self.forward_calls += 1
        f_map = self.extract_feature_map(img_bchw)
        z = self.project_feature_map(f_map)
        if return_fmap:
            return z, f_map
        return z

    def set_freeze_mode(
        self,
        *,
        freeze_backbone: bool = True,
        freeze_proj_head: bool = False,
        freeze_all: bool | None = None,
    ) -> None:
        if freeze_all is not None:
            freeze_backbone = bool(freeze_all) or bool(freeze_backbone)
            freeze_proj_head = bool(freeze_all)
        for p in self.backbone.parameters():
            p.requires_grad_(not freeze_backbone)
        self.backbone.eval() if freeze_backbone else self.backbone.train()

        for p in self.proj_head.parameters():
            p.requires_grad_(not freeze_proj_head)
        self.proj_head.eval() if freeze_proj_head else self.proj_head.train()

    def load_pretrained_backbone(self, ckpt_path: str | Path) -> list[str]:
        """Load pretrained Conv+GN trunk weights (layers 0..10), skipping any GAP/FC heads."""
        path = Path(ckpt_path)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        sd = payload.get("encoder", payload.get("visual_encoder", payload.get("model", payload)))
        own = self.backbone.state_dict()
        loaded = []
        filtered = {}
        for k, v in sd.items():
            clean_k = k.removeprefix("backbone.")
            if clean_k in own and own[clean_k].shape == v.shape:
                filtered[clean_k] = v
                loaded.append(clean_k)
        if not filtered:
            raise RuntimeError(f"No matching backbone weights found in {path}")
        self.backbone.load_state_dict(filtered, strict=False)
        return loaded

    def load_full_encoder(self, ckpt_path: str | Path) -> dict[str, Any]:
        """Load complete pretrained E_vis (backbone + proj_head) from pretrain_d405_vis_encoder.py."""
        path = Path(ckpt_path)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        sd = payload.get("vis_encoder", payload.get("encoder", payload))
        if "d_z" in payload and int(payload["d_z"]) != self.d_z:
            raise ValueError(f"Checkpoint d_z={payload['d_z']} mismatches VisualEncoder d_z={self.d_z}")
        if "proj_type" in payload and str(payload["proj_type"]) != self.proj_type:
            raise ValueError(f"Checkpoint proj_type={payload['proj_type']!r} mismatches {self.proj_type!r}")
        ckpt_bb = str(payload.get("backbone_type", "conv4"))
        if ckpt_bb != self.backbone_type:
            raise ValueError(f"Checkpoint backbone_type={ckpt_bb!r} mismatches {self.backbone_type!r}")
        self.load_state_dict(sd, strict=True)
        return payload


# ---------------------------------------------------------------------------
# Auxiliary Pose & Velocity Probes (Contract B + GoalDex Temporal Supervision)
# ---------------------------------------------------------------------------

class _GoalBilinearMLP(nn.Module):
    """First-layer bilinear interaction between (z_t, z_t - z_{t-1}) and 6D goal g_t,
    optionally fused with zero-privileged purely visual pose & relative goal features.
    Every parameterized layer is an nn.Linear executed once per forward step for TrajectoryGradTracker.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        *,
        obs_window: int = 4,
        d_z: int = 128,
        d_g: int = 6,
        d_bi: int = 128,
        geo_dim: int = 0,
        hidden: tuple[int, ...] = (512, 512, 256),
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.obs_window = int(obs_window)
        self.d_z = int(d_z)
        self.d_g = int(d_g)
        self.d_bi = int(d_bi)
        self.geo_dim = int(geo_dim)
        self.hidden = tuple(int(h) for h in hidden)

        self.z_proj = nn.Sequential(
            nn.Linear(2 * self.d_z, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, self.d_bi),
        )
        self.g_proj = nn.Sequential(
            nn.Linear(self.d_g, self.d_bi),
            nn.LayerNorm(self.d_bi),
        )
        self.bi_ln = nn.LayerNorm(self.d_bi)

        layers: list[nn.Module] = []
        d = self.obs_dim + self.d_bi + self.geo_dim
        for h in self.hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.ELU()]
            d = h
        out_layer = nn.Linear(d, self.act_dim)
        nn.init.uniform_(out_layer.weight, -1e-3, 1e-3)
        nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)
        self.trunk = nn.Sequential(*layers)

    def forward(self, x_norm: torch.Tensor, geo_feat: torch.Tensor | None = None) -> torch.Tensor:
        g = x_norm[..., -self.d_g :]
        z_cur = x_norm[..., -(self.d_g + self.d_z) : -self.d_g]
        if self.obs_window >= 2:
            step_dim = (x_norm.shape[-1] - self.d_g) // self.obs_window
            z_prev = x_norm[..., -(self.d_g + step_dim + self.d_z) : -(self.d_g + step_dim)]
            z_pair = torch.cat((z_cur, z_cur - z_prev), dim=-1)
        else:
            z_pair = torch.cat((z_cur, torch.zeros_like(z_cur)), dim=-1)
        bi = self.bi_ln(self.z_proj(z_pair) * self.g_proj(g))
        parts = (x_norm, bi, geo_feat) if geo_feat is not None else (x_norm, bi)
        return self.trunk(torch.cat(parts, dim=-1))


class GoalConditionedRGBActor(nn.Module):
    """SO(3) RGB Actor with explicit bilinear z_t * g_t interaction, RunningNorm,
    and optional frozen purely-visual readout head decoding z_t -> relative SO(3) goal error.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        *,
        obs_window: int = 4,
        d_z: int = 128,
        d_g: int = 6,
        d_bi: int = 128,
        use_vis_readout: bool = False,
        vis_readout_hidden: int = 256,
        hidden: tuple[int, ...] = (512, 512, 256),
    ):
        super().__init__()
        from in_hand_rotation_mjlab.world_model.policy import RunningNorm

        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.obs_window = int(obs_window)
        self.d_z = int(d_z)
        self.d_g = int(d_g)
        self.d_bi = int(d_bi)
        self.use_vis_readout = bool(use_vis_readout)
        self.vis_readout_hidden = int(vis_readout_hidden)
        self.hidden = tuple(int(h) for h in hidden)

        self.norm = RunningNorm(self.obs_dim)
        geo_dim = 21 if self.use_vis_readout else 0
        self.net = _GoalBilinearMLP(
            self.obs_dim,
            self.act_dim,
            obs_window=self.obs_window,
            d_z=self.d_z,
            d_g=self.d_g,
            d_bi=self.d_bi,
            geo_dim=geo_dim,
            hidden=self.hidden,
        )
        if self.use_vis_readout:
            self.vis_readout: PoseProbe | None = PoseProbe(
                d_z=self.d_z, out_dim=9, hidden=self.vis_readout_hidden
            )
            for p in self.vis_readout.parameters():
                p.requires_grad_(False)
            self.vis_readout.eval()
        else:
            self.vis_readout = None

    def load_vis_readout(self, state_dict: dict[str, torch.Tensor]) -> None:
        if self.vis_readout is None:
            raise RuntimeError("Cannot load vis_readout when use_vis_readout=False")
        self.vis_readout.load_state_dict(state_dict, strict=True)
        for p in self.vis_readout.parameters():
            p.requires_grad_(False)
        self.vis_readout.eval()

    def trainable_parameters(self) -> list[nn.Parameter]:
        return list(self.net.parameters())

    def train(self, mode: bool = True) -> "GoalConditionedRGBActor":
        super().train(mode)
        if self.vis_readout is not None:
            self.vis_readout.eval()
        return self

    def forward(self, obs: torch.Tensor, noise: float = 0.0) -> torch.Tensor:
        x_norm = self.norm(obs)
        if self.vis_readout is not None:
            g_raw = obs[..., -self.d_g :]
            z_cur = obs[..., -(self.d_g + self.d_z) : -self.d_g]
            pose_hat = self.vis_readout(z_cur)
            r6_hat = pose_hat[..., :6]
            p_hat = pose_hat[..., 6:9]
            R_hat = rot6d_to_matrix(r6_hat)
            R_goal = rot6d_to_matrix(g_raw)
            rel_r6_hat = matrix_to_rot6d(R_goal @ R_hat.transpose(-2, -1))
            geo_feat = torch.cat((r6_hat, p_hat * 20.0, rel_r6_hat, g_raw), dim=-1)
        else:
            geo_feat = None
        pre = self.net(x_norm, geo_feat=geo_feat)
        if noise > 0.0:
            pre = pre + noise * torch.randn_like(pre)
        return torch.tanh(pre)

    def checkpoint(self, **extra) -> dict[str, Any]:
        return dict(
            kind="goal_rgb_actor",
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            obs_window=self.obs_window,
            d_z=self.d_z,
            d_g=self.d_g,
            d_bi=self.d_bi,
            use_vis_readout=self.use_vis_readout,
            vis_readout_hidden=self.vis_readout_hidden,
            hidden=self.hidden,
            state_dict={k: v.detach().cpu() for k, v in self.state_dict().items()},
            **extra,
        )

    @classmethod
    def from_checkpoint(cls, ck: dict[str, Any]) -> "GoalConditionedRGBActor":
        a = cls(
            ck["obs_dim"],
            ck["act_dim"],
            obs_window=int(ck.get("obs_window", 4)),
            d_z=int(ck.get("d_z", 128)),
            d_g=int(ck.get("d_g", 6)),
            d_bi=int(ck.get("d_bi", 128)),
            use_vis_readout=bool(ck.get("use_vis_readout", False)),
            vis_readout_hidden=int(ck.get("vis_readout_hidden", 256)),
            hidden=tuple(ck.get("hidden", (512, 512, 256))),
        )
        a.load_state_dict(ck["state_dict"])
        if a.vis_readout is not None:
            for p in a.vis_readout.parameters():
                p.requires_grad_(False)
            a.vis_readout.eval()
        return a


class PoseProbe(nn.Module):
    """Training-only auxiliary linear/MLP probe: z_t -> [cube_rot6d(6), cube_pos(3)].
    Evaluated ONLY against Replay/ProbeFeatureRing to train proj_head without WM collapse.
    """

    def __init__(self, d_z: int = 128, out_dim: int = 9, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(d_z), hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class VelocityProbe(nn.Module):
    """GoalDex-aligned offline auxiliary probe: [z_{t-1}, z_t] -> cube_ang_vel(3).
    Forces spatial features to capture fine fingertip/cube dynamic motion cues.
    """

    def __init__(self, d_z: int = 128, out_dim: int = 3, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * int(d_z), hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, z_prev: torch.Tensor, z_cur: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((z_prev, z_cur), dim=-1))


def compute_pose_probe_loss(
    proj_head: nn.Module,
    pose_probe: PoseProbe,
    f_map: torch.Tensor,
    gt_cube_rot6d_and_pos: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Compute L_probe = MSE(pose_probe(proj_head(f_map)), gt_cube_rot6d_and_pos)."""
    z = proj_head(f_map)
    pred = pose_probe(z)
    loss = F.mse_loss(pred, gt_cube_rot6d_and_pos)
    z_std = float(z.detach().std(dim=0).mean().item())
    return loss, z_std


def compute_full_probe_loss(
    vis_encoder: VisualEncoder,
    pose_probe: PoseProbe,
    rgb_bchw: torch.Tensor,
    gt_cube_rot6d_and_pos: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Optional L_probe loss over (backbone + proj_head) when backbone is fine-tuned at 0.1x LR."""
    f_map = vis_encoder.extract_feature_map(rgb_bchw)
    z = vis_encoder.project_feature_map(f_map)
    pred = pose_probe(z)
    loss = F.mse_loss(pred, gt_cube_rot6d_and_pos)
    z_std = float(z.detach().std(dim=0).mean().item())
    return loss, z_std


# ---------------------------------------------------------------------------
# Zero-Initialized 3-Layer DeltaVisHead (delta_g) & WM+Vis Loss (Contract A, B, C, D)
# ---------------------------------------------------------------------------

class DeltaVisHead(nn.Module):
    """Incremental visual feature head delta_g:
    3-layer MLP (width 512, LayerNorm + SiLU), LAST Linear weight & bias ZERO-initialized.
    Normalizes s_hat_j and delta_s_j to O(1) unit scale across 1000x physical scale range.
    z_hat_j = z_0 + delta_g(concat([delta_s_j / ds_sd, (s_hat_j - s_mu) / s_sd, z_0.detach()])).
    """

    def __init__(self, d_state: int = 78, d_z: int = 128, width: int = 512, nj: int = 21):
        super().__init__()
        self.d_state = int(d_state)
        self.d_z = int(d_z)
        self.nj = int(nj)
        in_dim = self.d_state + self.d_state + self.d_z  # delta_s_j(78) + s_hat_j(78) + z_0(d_z)
        self.register_buffer("s_mu", torch.zeros(self.d_state))
        self.register_buffer("s_sd", torch.ones(self.d_state))
        self.register_buffer("ds_sd", torch.ones(self.d_state))
        self.fc1 = nn.Linear(in_dim, width)
        self.ln1 = nn.LayerNorm(width)
        self.fc2 = nn.Linear(width, width)
        self.ln2 = nn.LayerNorm(width)
        self.fc_out = nn.Linear(width, self.d_z)
        self.reset_zero_output_layer()

    def reset_zero_output_layer(self) -> None:
        nn.init.zeros_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)

    @torch.no_grad()
    def fit_stats(self, s_seq: torch.Tensor) -> None:
        if s_seq.ndim != 3 or s_seq.shape[1] < 2:
            raise ValueError(f"DeltaVisHead.fit_stats expects (B, T>=2, d_state), got {tuple(s_seq.shape)}")
        s_flat = s_seq.reshape(-1, self.d_state)
        self.s_mu.copy_(s_flat.mean(0))
        self.s_sd.copy_(s_flat.std(0).clamp_min(1e-3))
        ds = compute_delta_s(s_seq[:, -1], s_seq[:, 0], nj=self.nj)
        self.ds_sd.copy_(ds.pow(2).mean(0).sqrt().clamp_min(1e-3))

    def forward(self, s_hat_j: torch.Tensor, s_0: torch.Tensor, z_0: torch.Tensor) -> torch.Tensor:
        z_anchor = z_0.detach()
        delta_s = compute_delta_s(s_hat_j, s_0, nj=self.nj) / self.ds_sd
        s_norm = (s_hat_j - self.s_mu) / self.s_sd
        h = torch.cat((delta_s, s_norm, z_anchor), dim=-1)
        h = F.silu(self.ln1(self.fc1(h)))
        h = F.silu(self.ln2(self.fc2(h)))
        return z_anchor + self.fc_out(h)


def compute_wm_and_vis_loss(
    wm: Any,
    state_err: Any,
    delta_g: DeltaVisHead,
    cmap: Any,
    batch: dict[str, torch.Tensor],
    *,
    w_vis: float = 1.0,
    w_term: float = 1.0,
    bias_from_ctx: Any = None,
    vis_readout: PoseProbe | None = None,
    w_dg_pose: float = 0.0,
) -> dict[str, Any]:
    """Fit physics backbone f_omega + delta_g over k-step horizon.
    Strictly detaches z_seq targets (Contract A & B) and detaches s_hat entering delta_g so visual
    residuals never corrupt physics world model learning.
    """
    s_seq = batch["s_seq"]           # (B, k+1, 78)
    z_seq = batch["z_seq"].detach()  # (B, k+1, d_z) STRICT DETACH (Contract A & B)
    a_seq = batch["a_seq"]           # (B, k, 21)
    xi = batch["xi"]                 # (B, dc)

    bias = bias_from_ctx(xi) if bias_from_ctx is not None else None
    B, kp1, _ = s_seq.shape
    k = kp1 - 1
    sl = getattr(wm, "sl", state_slices_rot6d(delta_g.nj))

    s0 = s_seq[:, 0]
    z0 = z_seq[:, 0].detach()
    s_hat = s0

    wm_losses = []
    vis_losses = []
    dg_pose_losses = []
    term_losses = []
    baseline_losses = []

    for j in range(1, k + 1):
        s_hat, _ = wm.step(s_hat, a_seq[:, j - 1], xi, cmap, bias=bias)
        z_hat = delta_g(s_hat.detach(), s0, z0)
        z_gt = z_seq[:, j].detach()

        wm_losses.append(state_err(s_hat, s_seq[:, j]))
        vis_losses.append(F.mse_loss(z_hat, z_gt))
        baseline_losses.append(F.mse_loss(z0, z_gt))
        if w_term > 0.0:
            t_logit = wm.term_logit(s_hat.detach()) if hasattr(wm, "term_logit") else wm.step(s_hat.detach(), a_seq[:, j - 1], xi, cmap, bias=bias)[1]
            term_losses.append(F.binary_cross_entropy_with_logits(t_logit, torch.zeros_like(t_logit)))
        if vis_readout is not None and w_dg_pose > 0.0:
            pred_p = vis_readout(z_hat)
            gt_r6 = s_seq[:, j, sl.or6]
            gt_pos = s_seq[:, j, sl.oq]
            dg_pose_losses.append(F.mse_loss(pred_p[..., :6], gt_r6) + 25.0 * F.mse_loss(pred_p[..., 6:9], gt_pos))

    with torch.no_grad():
        wm_rot_deg = float((geodesic_error_rot6d(s_hat[..., sl.or6], s_seq[:, -1, sl.or6]).mean() * 180.0 / math.pi).item())
        wm_pos_mm = float(((s_hat[..., sl.oq] - s_seq[:, -1, sl.oq]).norm(dim=-1).mean() * 1e3).item())
        dg_rot_deg = (
            float((geodesic_error_rot6d(vis_readout(z_hat)[..., :6], s_seq[:, -1, sl.or6]).mean() * 180.0 / math.pi).item())
            if vis_readout is not None
            else 0.0
        )

    l_state = torch.stack(wm_losses).mean()
    l_term = torch.stack(term_losses).mean() if term_losses else l_state.new_zeros(())
    l_wm = l_state + float(w_term) * l_term
    l_vis = torch.stack(vis_losses).mean()
    l_dg_pose = torch.stack(dg_pose_losses).mean() if dg_pose_losses else l_vis.new_zeros(())
    l_dg_total = l_vis + float(w_dg_pose) * l_dg_pose
    l_base = torch.stack(baseline_losses).mean()
    total_loss = l_wm + float(w_vis) * l_dg_total

    vis_mse_val = float(l_vis.detach().item())
    base_mse_val = float(l_base.detach().item())
    vis_skill_score = 1.0 - vis_mse_val / (base_mse_val + 1e-8)
    z_std = float(z_seq.reshape(-1, z_seq.shape[-1]).std(dim=0).mean().item())

    return {
        "total_loss": total_loss,
        "l_wm": l_wm,
        "l_state": l_state,
        "l_term": l_term,
        "l_vis": l_vis,
        "l_dg_pose": l_dg_pose,
        "l_dg_total": l_dg_total,
        "wm_rot_deg": wm_rot_deg,
        "wm_pos_mm": wm_pos_mm,
        "dg_rot_deg": dg_rot_deg,
        "vis_mse_loss": vis_mse_val,
        "vis_baseline_mse": base_mse_val,
        "vis_skill_score": vis_skill_score,
        "z_std": z_std,
    }


# ---------------------------------------------------------------------------
# Per-Trajectory 10x Median Adaptive BPTT Gradient Clipper (Contract E)
# ---------------------------------------------------------------------------

class TrajectoryGradTracker:
    """Context manager + backward helper for exact 10x median per-trajectory BPTT clipping (Contract E).
    Uses explicit step-indexed tensor hooks on each Linear output so reversed/skipped step grads
    never misalign across BPTT unrolls.
    """

    def __init__(self, actor_net: nn.Module, multiplier: float = 10.0):
        self.actor_net = actor_net
        self.multiplier = float(multiplier)
        self.linear_layers: list[nn.Linear] = [m for m in actor_net.modules() if isinstance(m, nn.Linear)]
        self.fwd_acts: dict[int, list[torch.Tensor]] = {}
        self.bwd_grads: dict[int, list[torch.Tensor | None]] = {}
        self._handles: list[Any] = []
        self._recording = False

    def __enter__(self) -> "TrajectoryGradTracker":
        self.fwd_acts = {i: [] for i in range(len(self.linear_layers))}
        self.bwd_grads = {i: [] for i in range(len(self.linear_layers))}
        self._handles = []
        self._recording = True
        for idx, layer in enumerate(self.linear_layers):
            def _make_fwd(i: int):
                def _fh(_mod, inp, out):
                    if not self._recording:
                        return
                    step_k = len(self.fwd_acts[i])
                    self.fwd_acts[i].append(inp[0].detach())
                    self.bwd_grads[i].append(None)
                    if out.requires_grad:
                        def _th(grad, k=step_k, layer_idx=i):
                            if self._recording:
                                self.bwd_grads[layer_idx][k] = grad.detach()
                        out.register_hook(_th)
                return _fh

            self._handles.append(layer.register_forward_hook(_make_fwd(idx)))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._recording = False
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _compute_per_traj_norms(self, B: int, device: torch.device) -> torch.Tensor:
        norm2 = torch.zeros(B, device=device, dtype=torch.float32)
        for i, layer in enumerate(self.linear_layers):
            xs = self.fwd_acts.get(i, [])
            gs = self.bwd_grads.get(i, [])
            if not xs or len(xs) != len(gs):
                continue
            gs_filled = [
                g if g is not None else torch.zeros((B, layer.out_features), device=device, dtype=xs[0].dtype)
                for g in gs
            ]
            # Both lists are indexed in exact forward order t = 0..H-1.
            H_act = torch.stack(xs, dim=1).float()         # (B, H, in_f)
            G_act = torch.stack(gs_filled, dim=1).float() * B  # (B, H, out_f), undo 1/B factor
            HH = torch.bmm(H_act, H_act.transpose(1, 2))   # (B, H, H)
            GG = torch.bmm(G_act, G_act.transpose(1, 2))   # (B, H, H)
            norm2 = norm2 + (GG * HH).sum(dim=(1, 2)).clamp_min(0.0)
            sum_g = G_act.sum(dim=1)
            norm2 = norm2 + (sum_g * sum_g).sum(dim=1)
        return torch.sqrt(norm2 + 1e-12)

    def backward_with_median_cap(
        self,
        loss_per_traj: torch.Tensor,
        actor_params: list[torch.nn.Parameter],
        *,
        max_global_grad_norm: float | None = 1.0,
    ) -> dict[str, float]:
        """Run BPTT backward, measure G_b, apply scale_b = clamp(10 * median(G) / (G_b + 1e-8), max=1.0),
        and re-accumulate weighted backward ONLY if any trajectory exceeds 10x median.
        """
        B = loss_per_traj.shape[0]
        loss_mean = loss_per_traj.mean()
        has_steps = bool(self.linear_layers and self.fwd_acts.get(0))
        loss_mean.backward(retain_graph=has_steps)

        if not has_steps:
            self._recording = False
            if max_global_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(actor_params, max_global_grad_norm)
            return {"g_median": 0.0, "g_max": 0.0, "clipped_frac": 0.0, "min_scale": 1.0}

        G_b = self._compute_per_traj_norms(B, loss_per_traj.device)
        med = torch.median(G_b)
        scales = torch.clamp((self.multiplier * med) / (G_b + 1e-8), max=1.0)
        needs_clip = bool((scales < 0.9999).any().item())
        self._recording = False

        if needs_clip:
            for p in actor_params:
                if p.grad is not None:
                    p.grad.zero_()
            (scales.detach() * loss_per_traj).mean().backward()

        self.fwd_acts.clear()
        self.bwd_grads.clear()

        if max_global_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(actor_params, max_global_grad_norm)

        return {
            "g_median": float(med.item()),
            "g_max": float(G_b.max().item()),
            "clipped_frac": float((scales < 0.9999).float().mean().item()),
            "min_scale": float(scales.min().item()),
        }
