"""4-channel [RGB, DeltaD] D405 preprocessing (using fixed palm-center nominal depth d_palm,
never foreground median), per-world MuJoCo Warp multi-object randomization, and in-domain
open-palm goal renderer (`OpenPalmGoalEnv`).
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ROOT = HERE.parents[2]
for _p in (
    str(PARENT),
    str(ROOT / "experiments" / "so3_optb_supermimic"),
    str(ROOT / "experiments" / "yaw_active_v9"),
    str(ROOT / "experiments" / "yaw_upstream_v10" / "upstream_src"),
    str(ROOT / "dexterity"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from so3_rgb_task import (
    D405_CAMERA_NAME,
    D405_FOVY_DEG,
    D405_PARENT_BODY,
    D405ExtrinsicsRandomizer,
    D405PhotometricAugmenter,
    D405SceneAppearanceRandomizer,
    DEFAULT_CALIBRATION,
    DEFAULT_CALIBRATION_MULTIBOOT,
    DEFAULT_PLANT_ARCHIVE,
    DEFAULT_PLANT_PARAM_DIR,
    apply_depth_foreground_mask,
    dr_d405_extrinsics_event,
    dr_d405_scene_appearance_event,
    install_d405_rgb_camera,
    quat_mul,
    quat_to_matrix,
    validated_plant,
)
from multiobj.object_pool import (
    DEFAULT_ATLAS_SEED,
    OBJ_XI_DIM,
    SYM_NAME_TO_ID,
    UNSEEN_ATLAS_SEED,
    ObjectSpec,
    build_object_pool,
    install_multiobj_assets_on_spec,
    material_hashes,
)

# Verified palm-center point in left_hand_base_link frame and D405 optical nominal depth
PALM_CENTER_IN_HAND = (0.04229286, 0.00677129, 0.10169871)
NOMINAL_D_PALM_M = 0.1631448
DELTA_D_SCALE_M = 0.06
DEFAULT_MULTIOBJ_HW = (96, 128)


# ---------------------------------------------------------------------------
# 4-Channel [RGB, DeltaD] Builder & Reader (Constraint 1: fixed palm depth d_palm)
# ---------------------------------------------------------------------------

def compute_env_d_palm(
    env: Any,
    L: Any,
    cam_id: int,
    *,
    palm_local: tuple[float, float, float] = PALM_CENTER_IN_HAND,
    slice_bounds: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Compute live per-env optical-frame palm depth `d_palm` synchronized with extrinsics DR.

    MuJoCo camera looks down `-Z`, so optical `+Z` = `-(R_wc^T @ (p_palm_w - p_wc))[..., 2]`.
    """
    dev = L.base_p.device
    p_hand = torch.tensor(palm_local, device=dev, dtype=torch.float32)
    base_p = L.base_p[slice_bounds[0] : slice_bounds[1]] if slice_bounds is not None else L.base_p
    base_q = L.base_q[slice_bounds[0] : slice_bounds[1]] if slice_bounds is not None else L.base_q
    R_wh = quat_to_matrix(base_q.float())
    p_palm_w = base_p.float() + torch.einsum("bij,j->bi", R_wh, p_hand)

    cam_xpos = env.sim.data.cam_xpos[:, cam_id].float()
    cam_xmat = env.sim.data.cam_xmat[:, cam_id].reshape(-1, 3, 3).float()
    if slice_bounds is not None:
        cam_xpos = cam_xpos[slice_bounds[0] : slice_bounds[1]]
        cam_xmat = cam_xmat[slice_bounds[0] : slice_bounds[1]]

    delta_w = p_palm_w - cam_xpos
    p_mj_cam = torch.einsum("bji,bj->bi", cam_xmat, delta_w)
    return (-p_mj_cam[:, 2]).clamp(0.05, 0.35)


def build_rgbd_4ch(
    rgb_bchw: torch.Tensor,
    depth_m_b1hw: torch.Tensor,
    d_palm_m: torch.Tensor | float = NOMINAL_D_PALM_M,
    *,
    out_hw: tuple[int, int] = DEFAULT_MULTIOBJ_HW,
    depth_mask_min_m: float = 0.04,
    depth_mask_max_m: float = 0.25,
    depth_close_kernel: int = 5,
    delta_d_scale_m: float = DELTA_D_SCALE_M,
    photometric_aug: D405PhotometricAugmenter | None = None,
    training: bool = False,
    env_slice: tuple[int, int] | None = None,
    depth_noise_std_m: float = 0.0,
) -> torch.Tensor:
    """Build synchronized (B, 4, H, W) [Masked RGB (+ optional clutter aug), DeltaD] tensor.

    Strictly normalizes DeltaD relative to palm-center reference depth `d_palm_m`, NEVER foreground median.
    Background pixels outside `[depth_mask_min_m, depth_mask_max_m]` have `DeltaD == 0.0`.
    """
    B, _, H, W = rgb_bchw.shape
    dev = rgb_bchw.device
    dtype = rgb_bchw.dtype
    rgb = rgb_bchw.clamp(0.0, 1.0)
    depth_m = depth_m_b1hw.to(device=dev, dtype=dtype)

    fg_mask = apply_depth_foreground_mask(
        depth_m,
        min_m=float(depth_mask_min_m),
        max_m=float(depth_mask_max_m),
        close_kernel=int(depth_close_kernel),
    )
    fg_f = fg_mask.to(dtype)

    if torch.is_tensor(d_palm_m):
        dp = d_palm_m.to(device=dev, dtype=dtype).view(B, 1, 1, 1)
    else:
        dp = torch.full((B, 1, 1, 1), float(d_palm_m), device=dev, dtype=dtype)

    d_meas = depth_m
    if training and depth_noise_std_m > 0.0:
        d_meas = d_meas + torch.randn_like(d_meas) * float(depth_noise_std_m)
    delta_d = ((d_meas - dp) / float(delta_d_scale_m)).clamp(-1.0, 1.0) * fg_f

    rgb_fg = rgb * fg_f
    if photometric_aug is not None and training:
        rgb_fg = photometric_aug(rgb_fg, training=True, env_slice=env_slice)

    rgbd = torch.cat((rgb_fg, delta_d), dim=1)
    if (H, W) != tuple(out_hw):
        rgbd = F.interpolate(rgbd, size=out_hw, mode="bilinear", align_corners=False)
        fg_rs = F.interpolate(fg_f, size=out_hw, mode="nearest") > 0.5
        rgb_out = rgbd[:, :3].clamp(0.0, 1.0)
        dd_out = (rgbd[:, 3:4] * fg_rs.to(dtype)).clamp(-1.0, 1.0)
        return torch.cat((rgb_out, dd_out), dim=1)

    return torch.cat((rgbd[:, :3].clamp(0.0, 1.0), rgbd[:, 3:4].clamp(-1.0, 1.0)), dim=1)


def read_d405_rgbd_4ch(
    env: Any,
    L: Any,
    cam_id: int,
    cam_name: str = D405_CAMERA_NAME,
    *,
    out_hw: tuple[int, int] = DEFAULT_MULTIOBJ_HW,
    depth_mask_min_m: float = 0.04,
    depth_mask_max_m: float = 0.25,
    depth_close_kernel: int = 5,
    photometric_aug: D405PhotometricAugmenter | None = None,
    training: bool = False,
    slice_bounds: tuple[int, int] | None = None,
    depth_noise_std_m: float = 0.0,
) -> torch.Tensor:
    """Read raw MuJoCo D405 RGB + Depth and build (B, 4, H, W) [RGB, DeltaD] using live `d_palm`."""
    sensor_data = env.scene[cam_name].data
    raw_rgb = sensor_data.rgb
    raw_dep = sensor_data.depth
    if raw_dep is None:
        raise RuntimeError(f"Camera {cam_name!r} does not have depth enabled!")
    if slice_bounds is not None:
        s0, s1 = slice_bounds
        raw_rgb = raw_rgb[s0:s1]
        raw_dep = raw_dep[s0:s1]

    if raw_rgb.dtype == torch.uint8:
        rgb_bchw = raw_rgb.permute(0, 3, 1, 2).float().div_(255.0)
    else:
        rgb_bchw = raw_rgb.permute(0, 3, 1, 2).float()
        if rgb_bchw.max() > 1.5:
            rgb_bchw = rgb_bchw.div(255.0)
    dep_b1hw = raw_dep.permute(0, 3, 1, 2).float()

    d_palm = compute_env_d_palm(env, L, cam_id, slice_bounds=slice_bounds)
    return build_rgbd_4ch(
        rgb_bchw,
        dep_b1hw,
        d_palm,
        out_hw=out_hw,
        depth_mask_min_m=depth_mask_min_m,
        depth_mask_max_m=depth_mask_max_m,
        depth_close_kernel=depth_close_kernel,
        photometric_aug=photometric_aug,
        training=training,
        env_slice=slice_bounds,
        depth_noise_std_m=depth_noise_std_m,
    )


# ---------------------------------------------------------------------------
# Per-World Multi-Object Mesh, Material & Physics Randomizer
# ---------------------------------------------------------------------------

def _resolve_mj_id(mjm: mujoco.MjModel, obj_type: mujoco.mjtObj, name: str, prefixes: tuple[str, ...] = ("", "cube/")) -> int:
    for p in prefixes:
        idx = mujoco.mj_name2id(mjm, int(obj_type), f"{p}{name}")
        if idx >= 0:
            return int(idx)
    raise KeyError(f"Could not find MuJoCo object {name!r} (type={obj_type}) with prefixes {prefixes}")


class MultiObjRandomizer:
    """Assigns diverse meshes, asymmetric textures, masses, and inertias per environment on reset
    using MuJoCo Warp per-world expanded model fields (0 extra inactive geoms).
    """

    def __init__(
        self,
        pool: list[ObjectSpec],
        split: str = "train",
        *,
        grouped_per_env: bool = True,
        mass_jitter_frac: float = 0.15,
        untextured_prob: float = 0.0,
        fixed24_appearance: bool = False,
        fixed24_mix_compiled_obb: bool = False,
        seed: int = 42,
        object_name: str | None = None,
    ):
        self.pool = pool
        if split in ("train", "ood", "unseen"):
            self.active_indices = [o.obj_id for o in pool if o.split == split]
        else:
            self.active_indices = [o.obj_id for o in pool]
        if object_name is not None:
            self.active_indices = [o.obj_id for o in pool
                                   if o.obj_id in self.active_indices and o.name == object_name]
        if not self.active_indices:
            raise ValueError(f"No objects in split={split!r} for object_name={object_name!r}")
        self.fixed24_appearance = fixed24_appearance
        if fixed24_mix_compiled_obb and not (fixed24_appearance and grouped_per_env):
            raise ValueError("The collision-bound mixture needs the grouped fixed24 environment.")
        self.fixed24_mix_compiled_obb = fixed24_mix_compiled_obb
        self.compiled_obb_active = None
        if fixed24_appearance and (split != "train" or self.active_indices != list(range(24))):
            raise ValueError("The fixed24 readout requires the original 24-object train library.")
        self.split = split
        self.grouped_per_env = bool(grouped_per_env)
        self.mass_jitter_frac = float(mass_jitter_frac)
        self.untextured_prob = float(untextured_prob)
        self._rng_seed = int(seed)

        # Bound during bind(env)
        self.bound = False
        self.coll_gid = -1
        self.vis_gid = -1
        self.body_id = -1
        self.mesh_ids_t: torch.Tensor | None = None
        self.mat_ids_t: torch.Tensor | None = None
        self.real_cube_mat_id: int = -1
        self.obj_rbound: torch.Tensor | None = None
        self.obj_aabb: torch.Tensor | None = None
        self.obj_mass: torch.Tensor | None = None
        self.obj_inertia: torch.Tensor | None = None
        self.obj_bbox: torch.Tensor | None = None
        self.obj_sfeats: torch.Tensor | None = None
        self.obj_geom_sym: torch.Tensor | None = None

        # Per-env live state tensors
        self.obj_idx: torch.Tensor | None = None
        self.mat_idx: torch.Tensor | None = None
        self.sym_id: torch.Tensor | None = None
        self.obj_xi: torch.Tensor | None = None
        self.cache_nom_pose: torch.Tensor | None = None
        self.reset_pose_range: dict[str, tuple[float, float]] = {}

    def bind(
        self,
        env: Any,
        asset_meta: dict[str, Any],
        *,
        cache_file: str | Path | None = None,
        pose_range: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        mjm = env.sim.mj_model
        dev = env.device
        N = env.num_envs
        self.coll_gid = _resolve_mj_id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
        self.vis_gid = _resolve_mj_id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "cube_visual")
        self.body_id = _resolve_mj_id(mjm, mujoco.mjtObj.mjOBJ_BODY, "cube")

        mesh_ids = [_resolve_mj_id(mjm, mujoco.mjtObj.mjOBJ_MESH, n) for n in asset_meta["mesh_names"]]
        mat_ids = [_resolve_mj_id(mjm, mujoco.mjtObj.mjOBJ_MATERIAL, n) for n in asset_meta["mat_names"]]
        self.mesh_ids_t = torch.tensor(mesh_ids, device=dev, dtype=torch.int32)
        if self.fixed24_appearance:
            _verify_fixed24_atlases(mjm, mat_ids)
        self.mat_ids_t = torch.tensor(mat_ids, device=dev, dtype=torch.int32)
        if asset_meta.get("real_cube_mat_name"):
            self.real_cube_mat_id = _resolve_mj_id(mjm, mujoco.mjtObj.mjOBJ_MATERIAL, asset_meta["real_cube_mat_name"])
        else:
            self.real_cube_mat_id = -1
        slot_mats = list(mat_ids) + ([self.real_cube_mat_id] if self.real_cube_mat_id >= 0 else [])
        self.slot_to_mat_id = torch.tensor(slot_mats, device=dev, dtype=torch.int32)
        self.num_mat_slots = int(self.slot_to_mat_id.numel())
        self.real_cube_slot = len(mat_ids) if self.real_cube_mat_id >= 0 else -1

        self.obj_rbound = torch.tensor([o.rbound for o in self.pool], device=dev, dtype=torch.float32)
        self.obj_aabb = torch.tensor(
            [[o.aabb_center, o.aabb_half] for o in self.pool], device=dev, dtype=torch.float32
        )  # (K, 2, 3)
        if self.fixed24_mix_compiled_obb:
            boxes = []
            for mesh_id in mesh_ids:
                first = mjm.mesh_vertadr[mesh_id]
                vertices = mjm.mesh_vert[first:first + mjm.mesh_vertnum[mesh_id]]
                low, high = vertices.min(axis=0), vertices.max(axis=0)
                boxes.append(np.stack(((high + low) / 2, (high - low) / 2)))
            self.compiled_aabb = torch.as_tensor(np.stack(boxes), device=dev, dtype=torch.float32)
            slots = torch.arange(N, device=dev)
            pool_size = len(self.active_indices)
            replica = slots // pool_size
            # Complementary pairs stay balanced even if only one world resets.
            # An odd final replica alternates on each of its own resets.
            self._unpaired_obb = (slots + pool_size >= N) & (replica % 2 == 0)
            self.compiled_obb_active = ((replica + slots % pool_size) % 2 == 1) ^ self._unpaired_obb
        # Padded local-frame mesh vertices (K, V_max, 3) for exact orientation-aware z_min geometry (zero per-ID height hardcoding)
        max_v = max(len(o.verts) for o in self.pool)
        verts_pad = torch.zeros((len(self.pool), max_v, 3), device=dev, dtype=torch.float32)
        for o in self.pool:
            v = torch.as_tensor(o.verts, device=dev, dtype=torch.float32)
            verts_pad[o.obj_id, : len(v)] = v
            if len(v) < max_v:
                verts_pad[o.obj_id, len(v) :] = v[0:1]
        self.obj_verts_pad = verts_pad
        self.obj_mass = torch.tensor([o.mass_kg for o in self.pool], device=dev, dtype=torch.float32)
        self.obj_inertia = torch.tensor([o.inertia_diag for o in self.pool], device=dev, dtype=torch.float32)
        self.obj_bbox = torch.tensor([o.bbox_lwh for o in self.pool], device=dev, dtype=torch.float32)
        self.obj_sfeats = torch.tensor([o.shape_feats for o in self.pool], device=dev, dtype=torch.float32)
        self.obj_geom_sym = torch.tensor(
            [SYM_NAME_TO_ID.get(o.sym_group, 0) for o in self.pool], device=dev, dtype=torch.long
        )
        self.active_t = torch.tensor(self.active_indices, device=dev, dtype=torch.long)

        self.obj_idx = torch.zeros(N, device=dev, dtype=torch.long)
        self.mat_idx = torch.zeros(N, device=dev, dtype=torch.int32)
        self.sym_id = torch.zeros(N, device=dev, dtype=torch.long)
        self.obj_xi = torch.zeros((N, OBJ_XI_DIM), device=dev, dtype=torch.float32)
        self.reset_pose_range = dict(pose_range or {})
        self.cache_nom_pose = None
        if cache_file is not None and Path(cache_file).exists():
            with np.load(Path(cache_file), allow_pickle=False) as c:
                sizes = c["cube_size"]
                idx_nom = int(np.argmin(np.abs(sizes - 0.02835)))
                self.cache_nom_pose = torch.tensor(c["cube_pose_rel"][idx_nom], device=dev, dtype=torch.float32)
        self.bound = True

    def assign_fixed24_slots(self, object_ids: torch.Tensor, update: int) -> None:
        """Assign each grouped world a training shape for its next full or partial reset."""
        if not (self.fixed24_appearance and self.grouped_per_env and object_ids.shape == self.obj_idx.shape):
            raise ValueError("Expected one training object per grouped fixed24 world")
        self.active_t = object_ids
        if self.fixed24_mix_compiled_obb:
            # Pair actual replicas of each shape even when their counts differ.
            count = torch.bincount(object_ids, minlength=24)
            order = object_ids.argsort(stable=True)
            rank = torch.empty_like(order)
            rank[order] = torch.arange(len(order), device=order.device) - (count.cumsum(0) - count)[object_ids[order]]
            self._unpaired_obb = (rank + 1 == count[object_ids]) & (rank % 2 == 0)
            initial = (rank + object_ids) % 2 == 1
            self.compiled_obb_active = initial ^ (self._unpaired_obb & (update % 2 == 1))

    def randomize_event(self, env: Any, env_ids: torch.Tensor | None, randomizer: Any = None) -> None:
        if not self.bound:
            return
        from mjlab.managers.event_manager import RecomputeLevel

        dev = env.device
        if env_ids is None:
            ids = torch.arange(env.num_envs, device=dev, dtype=torch.long)
        else:
            ids = env_ids.to(device=dev, dtype=torch.long)
        if ids.numel() == 0:
            return

        K_act = len(self.active_t)
        if self.grouped_per_env:
            chosen = self.active_t[ids % K_act]
        else:
            pick = torch.randint(0, K_act, (ids.numel(),), device=dev)
            chosen = self.active_t[pick]

        mesh_ids = self.mesh_ids_t[chosen]
        model = env.sim.model
        model.geom_dataid[ids, self.coll_gid] = mesh_ids
        model.geom_dataid[ids, self.vis_gid] = mesh_ids
        model.geom_rbound[ids, self.coll_gid] = self.obj_rbound[chosen]
        model.geom_rbound[ids, self.vis_gid] = self.obj_rbound[chosen]
        model.geom_aabb[ids, self.coll_gid] = self.obj_aabb[chosen]
        model.geom_aabb[ids, self.vis_gid] = self.obj_aabb[chosen]
        if self.fixed24_mix_compiled_obb:
            active = self.compiled_obb_active[ids] ^ self._unpaired_obb[ids]
            self.compiled_obb_active[ids] = active
            model.geom_aabb[ids, self.coll_gid] = torch.where(
                active[:, None, None], self.compiled_aabb[chosen], self.obj_aabb[chosen]
            )

        # Material assignment: canonical slot indices (0..n_mats-1, optional real_cube_slot, or -1 untextured)
        n_mats = len(self.mat_ids_t)
        mat_slots = torch.randint(0, n_mats, (ids.numel(),), device=dev, dtype=torch.int32)
        if self.real_cube_slot >= 0:
            is_real_cube = (chosen == 0) & (torch.rand(ids.numel(), device=dev) < 0.60)
            mat_slots = torch.where(is_real_cube, torch.full_like(mat_slots, self.real_cube_slot), mat_slots)

        # Optional untextured color mode (keeps geometry symmetry tag active!)
        rgba = torch.tensor([0.5, 0.5, 0.5, 1.0], device=dev, dtype=torch.float32).unsqueeze(0).expand(ids.numel(), -1).clone()
        if self.untextured_prob > 0.0:
            untex = torch.rand(ids.numel(), device=dev) < self.untextured_prob
            mat_slots = torch.where(untex, torch.full_like(mat_slots, -1), mat_slots)
            rand_col = torch.rand((ids.numel(), 3), device=dev) * 0.72 + 0.16
            rgba[untex, :3] = rand_col[untex]
            sym_vals = torch.where(untex, self.obj_geom_sym[chosen], torch.zeros_like(chosen))
        else:
            sym_vals = torch.zeros_like(chosen)  # asymmetric UV atlas eliminates rotational ambiguity

        if self.fixed24_appearance:
            mat_slots = (chosen % 8).to(torch.int32)
            rgba[:, :3] = 0.5
            sym_vals = torch.zeros_like(chosen)

        mats = torch.where(
            mat_slots >= 0,
            self.slot_to_mat_id[mat_slots.clamp(0, max(0, self.num_mat_slots - 1))],
            torch.full_like(mat_slots, -1),
        )
        model.geom_matid[ids, self.vis_gid] = mats
        model.geom_rgba[ids, self.vis_gid] = rgba

        # Mass & inertia randomization proportional to exact object solid properties
        m_scale = 1.0 + (torch.rand(ids.numel(), device=dev) * 2.0 - 1.0) * self.mass_jitter_frac
        masses = self.obj_mass[chosen] * m_scale
        inertias = self.obj_inertia[chosen] * m_scale.unsqueeze(-1)
        model.body_mass[ids, self.body_id] = masses
        model.body_inertia[ids, self.body_id] = inertias

        # Recompute derived simulation mass/inertia constants after per-world shape swap
        env.sim.recompute_constants(RecomputeLevel.set_const)

        # General orientation-aware geometric placement (zero per-ID hardcoding; works for any train/OOD/new mesh):
        # 1. Sample random upright/flat face orientation (0/90 deg roll/pitch) + yaw DR so cuboids/cylinders cover
        #    both standing and lying initial poses cleanly without tilted-corner bounce.
        # 2. Compute exact rotated collision-mesh lowest point z_min(R_w) and place it 2.5 mm above the palm floor.
        # 3. Run vectorized live contact-clearance refinement against the curved palm/finger bowl until penetration == 0.
        if self.cache_nom_pose is not None:
            from mjlab.utils.lab_api.math import quat_from_euler_xyz

            n_ids = ids.numel()
            pose_w = self.cache_nom_pose.unsqueeze(0).expand(n_ids, -1).clone()
            pose_w[:, :3] += env.scene.env_origins[ids]
            pr = self.reset_pose_range
            if pr:
                def _sample_pr(ax: str, cap: float | None = None) -> torch.Tensor:
                    lo, hi = pr.get(ax, (0.0, 0.0))
                    if cap is not None:
                        lo, hi = max(float(lo), -cap), min(float(hi), cap)
                    return float(lo) + (float(hi) - float(lo)) * torch.rand(n_ids, device=dev, dtype=pose_w.dtype)

                # Keep XY jitter within safe palm-cup interior (+/-2.5mm) so wide objects clear curved side walls
                pose_w[:, 0] += _sample_pr("x", cap=0.0025)
                pose_w[:, 1] += _sample_pr("y", cap=0.0025)
                yaw_d = _sample_pr("yaw")
            else:
                yaw_d = torch.zeros(n_ids, device=dev, dtype=pose_w.dtype)

            # Random level upright / flat orientation (0 or 90 deg roll/pitch) + full yaw DR
            r90 = torch.randint(0, 2, (n_ids,), device=dev, dtype=torch.long).to(pose_w.dtype) * (0.5 * math.pi)
            p90 = torch.randint(0, 2, (n_ids,), device=dev, dtype=torch.long).to(pose_w.dtype) * (0.5 * math.pi)
            pose_w[:, 3:7] = quat_from_euler_xyz(r90, p90, yaw_d)

            R_w = quat_to_matrix(pose_w[:, 3:7])
            # Exact lowest vertex z_min in world frame for THIS mesh in THIS orientation
            v_rot = torch.einsum("nij,nvj->nvi", R_w, self.obj_verts_pad[chosen])
            z_min = v_rot[:, :, 2].amin(dim=-1)  # (n_ids,) <= 0
            # Palm hollow floor is 0.1975 m above env origin; start with +2.5 mm geometric clearance
            z_floor = 0.1975
            pose_w[:, 2] = (z_floor - z_min + 0.0025) + env.scene.env_origins[ids, 2]

            cube_ent = env.scene["cube"]
            cube_ent.write_root_link_pose_to_sim(pose_w, env_ids=ids)
            cube_ent.write_root_link_velocity_to_sim(torch.zeros((n_ids, 6), device=dev), env_ids=ids)

            # Vectorized contact-clearance refinement along exact contact normals (no per-ID hardcoding):
            # Resolves both palm-floor and side-finger/thumb-overhang contacts without vertical runaway.
            n_envs_tot = env.num_envs
            xy_center = self.cache_nom_pose[:2].unsqueeze(0) + env.scene.env_origins[ids, :2]
            for _ in range(12):
                env.sim.forward()
                ncon = int(env.sim.data.nacon[0].item())
                if ncon <= 0:
                    break
                gpair = env.sim.data.contact.geom[:ncon]
                dist = env.sim.data.contact.dist[:ncon]
                wid = env.sim.data.contact.worldid[:ncon].long()
                cframe = env.sim.data.contact.frame[:ncon]  # (ncon, 3, 3); row 0 is normal geom0 -> geom1
                is_g0 = gpair[:, 0] == self.coll_gid
                is_g1 = gpair[:, 1] == self.coll_gid
                is_c = is_g0 | is_g1
                depth = (-dist).clamp_min(0.0) * is_c.float()
                if not bool((depth > 1e-4).any().item()):
                    break
                pen_all = torch.zeros(n_envs_tot, device=dev, dtype=torch.float32)
                pen_all.scatter_reduce_(0, wid, depth, reduce="amax", include_self=True)
                pen_ids = pen_all[ids]
                if not bool((pen_ids > 1e-4).any().item()):
                    break
                # Outward normal pointing into the object: +row0 if cube is geom1, -row0 if cube is geom0
                n_out = cframe[:, 0, :] * torch.where(is_g1, 1.0, -1.0).unsqueeze(-1)
                push_vec = n_out * ((depth + 0.0012) * (depth > 1e-4).float()).unsqueeze(-1)
                push_sum = torch.zeros((n_envs_tot, 3), device=dev, dtype=torch.float32)
                cnt_sum = torch.zeros((n_envs_tot, 1), device=dev, dtype=torch.float32)
                push_sum.index_add_(0, wid, push_vec)
                cnt_sum.index_add_(0, wid, (depth > 1e-4).float().unsqueeze(-1))
                delta_p = push_sum[ids] / cnt_sum[ids].clamp_min(1.0)
                active_m = pen_ids > 1e-4
                # Keep gentle upward bias so objects lift cleanly out of the bowl and never dip downward
                delta_p[:, 2] = torch.where(active_m, delta_p[:, 2].clamp_min(0.0015), torch.zeros_like(pen_ids))
                delta_p[:, :2] = torch.where(active_m.unsqueeze(-1), delta_p[:, :2].clamp(-0.004, 0.004), torch.zeros_like(delta_p[:, :2]))
                pose_w[:, :3] += delta_p
                # Keep XY within safe palm interior (+/- 8mm of nominal palm center)
                pose_w[:, :2] = xy_center + (pose_w[:, :2] - xy_center).clamp(-0.008, 0.008)
                cube_ent.write_root_link_pose_to_sim(pose_w, env_ids=ids)

            # Mild safe upward z perturbation (+[0, 1.0mm]) preserving strictly zero initial penetration
            pose_w[:, 2] += torch.rand(n_ids, device=dev, dtype=pose_w.dtype) * 0.0010
            cube_ent.write_root_link_pose_to_sim(pose_w, env_ids=ids)
            cube_ent.write_root_link_velocity_to_sim(torch.zeros((n_ids, 6), device=dev), env_ids=ids)

        # Update cached live object state & 12D privileged descriptor xi_obj
        self.obj_idx[ids] = chosen
        self.mat_idx[ids] = mat_slots
        self.sym_id[ids] = sym_vals
        frics = model.geom_friction[ids, self.coll_gid, 0]
        self.obj_xi[ids] = torch.cat(
            (
                self.obj_bbox[chosen],
                masses.unsqueeze(-1),
                inertias * 1e4,
                frics.unsqueeze(-1),
                self.obj_sfeats[chosen],
            ),
            dim=-1,
        )


# ---------------------------------------------------------------------------
# Multi-Object Training / Eval Environment Builder
# ---------------------------------------------------------------------------

def dr_multiobj_shape_event(env: Any, env_ids: torch.Tensor | None, randomizer: MultiObjRandomizer) -> None:
    """Module-level reset event delegating to the bound MultiObjRandomizer instance."""
    randomizer.randomize_event(env, env_ids)


def _multiobj_reset_from_grasp_cache_no_recompute(
    env: Any,
    env_ids: torch.Tensor | slice | None,
    cache_file: str,
    scale_list: Any,
    scale_jitter: float,
    cube_cfg: Any,
    pose_range: dict[str, tuple[float, float]] | None,
) -> None:
    """Call upstream grasp-cache reset WITHOUT calling primitive-only `_recompute_geom_bounds`."""
    from in_hand_rotation_mjlab.tasks.hand_cube import mdp as upstream_mdp

    upstream_mdp.reset_from_grasp_cache(
        env, env_ids, cache_file, pose_range, scale_list=(1.0,), scale_jitter=0.0, cube_cfg=cube_cfg
    )


def _verify_fixed24_atlases(model, mat_ids):
    # Raw MuJoCo texture bytes from the fixed-object release validation manifest.
    expected = [
        "f27558374e9d1317db43fef2765381714da8503b2c1335807b1236dc2a697e1f",
        "35fd0c61622f68e3dab9f60f86ce789949ea32243271d1ff4fd1755e0620c36a",
        "cf552401921c8db0d361ca335212c18d15fee98b9b60316c075e1d778af0dfd6",
        "b02a5e53ebedcd9b28eaffbf7b304655dcdcd7b140fd03aaebacba0f5ee87fb8",
        "9c5c0e10acd653157da9cabd0c254eb44abfd6f150c502e4c57b2293dc2995cb",
        "6752f281af1d125fc422edb04e6709886ba7536ae062b0c071a30b0b24f0e856",
        "ceb67d6af88eb517a505eba47721d38de0926eec340388a46143c8bdc25d7fdc",
        "c405d98eec2f6c6b8823379c1551a7acbede594f9b3cf97c98cf066838c9a7cc",
    ]
    if material_hashes(model, mat_ids[:8]) != expected:
        raise ValueError("Compiled RGB-D scene textures disagree with the frozen fixed24 release.")


def _atlas_options(args: Any, split: str) -> dict[str, int]:
    if getattr(args, "fixed24_appearance", False):
        if split != "train":
            raise ValueError("Fixed24 release uses the 24-object train split.")
        return {"atlas_seed": 1234, "n_atlases": 8}
    seed = getattr(args, "atlas_seed", None)
    count = getattr(args, "atlas_count", None)
    return {
        "atlas_seed": (UNSEEN_ATLAS_SEED if split == "unseen" else DEFAULT_ATLAS_SEED) if seed is None else int(seed),
        "n_atlases": 8 if count is None else int(count),
    }


def build_multiobj_rgb_env(
    args: Any,
    out_dir: Path,
    stack: Any,
    *,
    device: str = "cuda:0",
    split: str = "train",
    enable_self_contact: bool = False,
    grouped_per_env: bool = True,
    untextured_prob: float = 0.0,
    enable_camera: bool = True,
) -> tuple[Any, Any, Any, Any, Any, Any, D405ExtrinsicsRandomizer | None, MultiObjRandomizer, int]:
    """Instantiate Multi-Object Revo3 Left + D405 RGB-D simulation with per-world mesh/texture swapping."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    from graph_runtime import factory
    from in_hand_rotation_mjlab.world_model import record as R
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.recorder_manager import RecorderTermCfg
    from mjlab.rl import RslRlVecEnvWrapper
    from upstream_env import (
        JOINTS,
        apply_pure_yaw_dr,
        configure_calibrated_zero_bias,
        configure_encoder_frame_lead,
        configure_fixed_cube_mass,
        load_hardware_calibration,
        make_config,
        pure_yaw_dr_options,
    )

    pool = build_object_pool(include_unseen=split == "unseen")
    atlas_options = _atlas_options(args, split)
    pace_plant = None
    plant_digest = None
    if getattr(args, "plant_archive", None) is not None and Path(args.plant_archive).exists():
        pace_plant, plant_digest = validated_plant(Path(args.plant_archive), Path(args.plant_parameter_dir), JOINTS)

    hw_cal = None
    if getattr(args, "hardware_calibration", None) is not None and Path(args.hardware_calibration).exists():
        hw_cal = load_hardware_calibration(
            Path(args.hardware_calibration),
            jitter_margin_deg=float(getattr(args, "calibration_bias_margin_deg", 0.5)),
            multiboot_path=getattr(args, "hardware_calibration_multiboot", None),
        )

    # Disable primitive cube size/mass DR here so apply_pure_yaw_dr never invokes dr.geom_size on MESH
    raw_dr = pure_yaw_dr_options(args)
    dr_options = dict(raw_dr)
    dr_options.pop("dr_cube_size_mm", None)
    dr_options.pop("dr_cube_mass_fraction", None)

    env_cfg = make_config(
        int(args.envs),
        int(args.seed),
        out_dir,
        joint_limit_mode=getattr(args, "joint_limit_mode", "j4-corrected"),
        joint_limit_reserve_deg=float(getattr(args, "joint_limit_reserve_deg", 7.8)),
        joint_command_inset_deg=float(getattr(args, "joint_command_inset_deg", 6.55)),
        actuator_torque_scale=float(getattr(args, "actuator_torque_scale", 1.0)),
        thumb_mcp_command_max_deg=getattr(args, "thumb_mcp_command_max_deg", 39.0),
        j4_command_min_deg=getattr(args, "j4_command_min_deg", -11.0),
        middle_mpr_command_max_deg=getattr(args, "middle_mpr_command_max_deg", 14.5),
        randomize_cube_size=False,
        fixed_cube_side_mm=56.7,
        pace_validation_plant=pace_plant,
        pure_yaw_dr=dr_options,
        hardware_calibration=hw_cal,
    )
    configure_fixed_cube_mass(env_cfg, 104.31)
    configure_encoder_frame_lead(env_cfg)
    delta_max_rad = float(getattr(args, "delta_max_rad", 0.07))
    env_cfg.actions["joint_pos"].delta_min = -delta_max_rad
    env_cfg.actions["joint_pos"].delta_max = delta_max_rad
    if hw_cal is not None:
        configure_calibrated_zero_bias(
            env_cfg, hw_cal, ramp_offset_mean=bool(getattr(args, "calibration_ramp_mean", False))
        )
    apply_pure_yaw_dr(env_cfg, dr_options, cube_mass_g=104.31, cube_side_mm=56.7)
    if getattr(args, "nominal_dynamics", False):
        env_cfg.events["dr_reflected_inertia"].params["ranges"] = (1., 1.)
    env_cfg.episode_length_s = float(getattr(args, "episode_seconds", 20.0))

    # Extract nominal grasp cache & DR pose_range, then remove upstream reset_from_grasp_cache
    # so dr_multiobj_shape owns the per-object contact-safe pose reset (avoids MESH geom_size=0).
    grasp_cache_file = None
    grasp_pose_range: dict[str, tuple[float, float]] = {}
    if "reset_from_grasp_cache" in env_cfg.events:
        rcfg_params = env_cfg.events["reset_from_grasp_cache"].params
        grasp_cache_file = rcfg_params.get("cache_file")
        grasp_pose_range = dict(rcfg_params.get("pose_range", {}))
        env_cfg.events.pop("reset_from_grasp_cache", None)
    env_cfg.events.pop("dr_measured_cube_edge", None)
    # Remove single-cube fixed mass event because MultiObjRandomizer owns per-object mass + inertia
    env_cfg.events.pop("dr_cube_mass", None)

    if "cube_pose_deviation" in env_cfg.terminations:
        env_cfg.terminations["cube_pose_deviation"].params["max_tilt_error"] = 1e9
        env_cfg.terminations["cube_pose_deviation"].params["max_position_error"] = 0.095

    img_w = int(getattr(args, "img_width", DEFAULT_MULTIOBJ_HW[1]))
    img_h = int(getattr(args, "img_height", DEFAULT_MULTIOBJ_HW[0]))
    ext_rand: D405ExtrinsicsRandomizer | None = None
    if enable_camera:
        install_d405_rgb_camera(
            env_cfg,
            width=img_w,
            height=img_h,
            fovy=float(getattr(args, "d405_fovy", D405_FOVY_DEG)),
            enable_depth=True,
        )
        ext_rand = D405ExtrinsicsRandomizer(
            pos_jitter_m=float(getattr(args, "d405_pos_jitter_mm", 3.0)) * 1e-3,
            rot_jitter_deg=float(getattr(args, "d405_rot_jitter_deg", 2.0)),
        )
        env_cfg.events["dr_d405_extrinsics"] = EventTermCfg(
            func=dr_d405_extrinsics_event, mode="reset", params={"randomizer": ext_rand}
        )
        if bool(getattr(args, "d405_scene_appearance_dr", True)):
            scene_rand = D405SceneAppearanceRandomizer()
            env_cfg.events["dr_d405_scene_appearance"] = EventTermCfg(
                func=dr_d405_scene_appearance_event, mode="reset", params={"randomizer": scene_rand}
            )
    env_cfg.recorders = {"wm_terminal": RecorderTermCfg(func=R.TerminalRecorder)}

    # Install the split's convex meshes and asymmetric materials on the cube spec.
    asset_meta: dict[str, Any] = {}
    cube_entity = env_cfg.scene.entities["cube"]
    _orig_cube_spec_fn = cube_entity.spec_fn

    def _multiobj_cube_spec_fn(orig=_orig_cube_spec_fn, p=pool, holder=asset_meta) -> Any:
        cspec = orig()
        meta = install_multiobj_assets_on_spec(cspec, p, **atlas_options)
        holder.update(meta)
        return cspec

    cube_entity.spec_fn = _multiobj_cube_spec_fn

    # Keep white cradle + subtle wrist visual + fill light identical to v2/v4
    _orig_spec_fn = env_cfg.scene.spec_fn
    if _orig_spec_fn is not None:
        def _patched_spec_fn(spec: Any) -> None:
            _orig_spec_fn(spec)
            for mesh in spec.meshes:
                if getattr(mesh, "file", None) and not Path(mesh.file).exists():
                    alt = Path("/home/shuyang/_archive/cad_and_docs") / Path(mesh.file).name
                    if alt.exists():
                        mesh.file = str(alt)
            for g in spec.geoms:
                if "cradle_visual" in str(g.name):
                    g.group = 2
                    g.rgba = [0.90, 0.89, 0.86, 1.0]
            try:
                hand_body = spec.body(D405_PARENT_BODY)
                hand_body.add_geom(
                    name="wrist_arm_visual",
                    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    pos=[-0.065, -0.015, -0.015],
                    size=[0.032, 0.060, 0.0],
                    rgba=[0.84, 0.86, 0.89, 1.0],
                    contype=0,
                    conaffinity=0,
                    density=0.0,
                    group=1,
                )
                hand_body.add_light(
                    pos=[0.20, 0.02, 0.04],
                    dir=[-1.0, 0.0, -0.2],
                    diffuse=[0.38, 0.38, 0.38],
                    specular=[0.25, 0.25, 0.25],
                )
            except Exception:
                pass
        env_cfg.scene.spec_fn = _patched_spec_fn

    mass_jitter = float(raw_dr.get("dr_cube_mass_fraction", 0.15))
    mobj_rand = MultiObjRandomizer(
        pool,
        split=split,
        grouped_per_env=grouped_per_env,
        mass_jitter_frac=mass_jitter,
        untextured_prob=untextured_prob,
        fixed24_appearance=bool(getattr(args, "fixed24_appearance", False)),
        fixed24_mix_compiled_obb=bool(getattr(args, "fixed24_mix_compiled_obb", False)),
        seed=int(args.seed),
        object_name=getattr(args, "object_name", None),
    )
    # Register after reset_from_grasp_cache so per-world mesh/mass/inertia take effect on every reset
    env_cfg.events["dr_multiobj_shape"] = EventTermCfg(
        func=dr_multiobj_shape_event, mode="reset", params={"randomizer": mobj_rand}
    )

    with factory(device.startswith("cuda")):
        env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    stack.callback(env.close)

    # Expand per-world fields BEFORE any reset/step so mujoco_warp swaps meshes/materials per env cleanly
    expand_fields = [
        "geom_dataid",
        "geom_matid",
        "geom_rbound",
        "geom_aabb",
        "geom_rgba",
        "geom_friction",
        "body_mass",
        "body_inertia",
    ]
    if enable_camera:
        expand_fields.extend(["cam_pos", "cam_quat"])
    env.sim.expand_model_fields(tuple(expand_fields))
    # Rebind live EventManager params because ManagerBasedRlEnv deep-copies env_cfg on init
    env.event_manager.get_term_cfg("dr_multiobj_shape").params["randomizer"] = mobj_rand
    if enable_camera and ext_rand is not None:
        try:
            env.event_manager.get_term_cfg("dr_d405_extrinsics").params["randomizer"] = ext_rand
        except Exception:
            pass
    mobj_rand.bind(env, asset_meta, cache_file=grasp_cache_file, pose_range=grasp_pose_range)

    wenv = RslRlVecEnvWrapper(env, clip_actions=1.0)
    L = R.layout(env)
    rec = env.recorder_manager.get_term("wm_terminal")
    rec.L = L
    cam_id = ext_rand._resolve(env) if (enable_camera and ext_rand is not None) else -1
    zero_bias_scale = float(getattr(args, "zero_bias_start_scale", 0.35 if hw_cal is not None else 1.0))
    env._joint_zero_bias_scale = zero_bias_scale
    env._thumb_zero_bias_scale = zero_bias_scale
    wenv.reset()
    rec.clear()
    if int(args.envs) >= 8 and hasattr(env, "episode_length_buf") and hasattr(env, "max_episode_length"):
        env.episode_length_buf[:] = torch.randint(
            0, max(1, int(env.max_episode_length)), (int(args.envs),), device=device
        )
    return env, wenv, L, rec, hw_cal, plant_digest, ext_rand, mobj_rand, cam_id


# ---------------------------------------------------------------------------
# In-Domain Open-Palm Companion Goal Renderer (Constraint 3)
# ---------------------------------------------------------------------------

def compute_open_palm_joint_pos(
    robot: Any,
    L: Any,
    joint_names: tuple[str, ...],
) -> torch.Tensor:
    """Construct physically valid open-palm hand posture (`q_open_palm`) with fingers extended
    outward near lower flexion limits so the object sits unobstructed in the palm center.
    """
    dev = robot.data.default_joint_pos.device
    q_def = robot.data.default_joint_pos[0, L.term.target_ids].clone().to(dev)
    lo, hi = L.term._joint_limits(slice(None))
    lo0, hi0 = lo[0].to(dev), hi[0].to(dev)
    q_open = q_def.clone()
    for j, name in enumerate(joint_names):
        span = float(hi0[j] - lo0[j])
        if "thumb" in name:
            if "MCP" in name or "PIP" in name or "DIP" in name:
                q_open[j] = lo0[j] + 0.12 * span
            elif "CMR" in name:
                q_open[j] = lo0[j] + 0.25 * span
        else:
            if "MPR" in name:
                q_open[j] = q_def[j].clamp(lo0[j] + 0.02, hi0[j] - 0.02)
            else:
                q_open[j] = lo0[j] + 0.08 * span
    return torch.clamp(q_open, lo0 + 1e-3, hi0 - 1e-3)


class OpenPalmGoalEnv:
    """Lightweight companion environment sharing the exact hand, white base_cradle,
    D405 extrinsics, lighting, and 30-object pool to render true in-domain open-palm
    goal frames `I_goal` on demand without advancing physics of the main rollout envs.
    """

    def __init__(
        self,
        args: Any,
        out_dir: Path,
        stack: Any,
        *,
        batch_worlds: int = 64,
        device: str = "cuda:0",
        split: str = "train",
    ):
        from graph_runtime import factory
        from in_hand_rotation_mjlab.world_model import record as R
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.rl import RslRlVecEnvWrapper
        from upstream_env import JOINTS, make_config, pure_yaw_dr_options

        self.device = torch.device(device)
        self.pool = build_object_pool(include_unseen=split == "unseen")
        atlas_options = _atlas_options(args, split)
        self.M = max(1, int(batch_worlds))

        raw_dr = pure_yaw_dr_options(args)
        dr_options = dict(raw_dr)
        dr_options.pop("dr_cube_size_mm", None)
        dr_options.pop("dr_cube_mass_fraction", None)

        g_dir = out_dir / "_open_palm_goal_tmp"
        g_dir.mkdir(parents=True, exist_ok=True)
        g_cfg = make_config(
            self.M,
            int(args.seed) + 777,
            g_dir,
            joint_limit_mode=getattr(args, "joint_limit_mode", "j4-corrected"),
            joint_limit_reserve_deg=float(getattr(args, "joint_limit_reserve_deg", 7.8)),
            joint_command_inset_deg=float(getattr(args, "joint_command_inset_deg", 6.55)),
            randomize_cube_size=False,
            fixed_cube_side_mm=56.7,
            pure_yaw_dr=dr_options,
        )
        g_cfg.events.clear()  # No random reset events needed; we write pose/mesh/camera directly

        img_w = int(getattr(args, "img_width", DEFAULT_MULTIOBJ_HW[1]))
        img_h = int(getattr(args, "img_height", DEFAULT_MULTIOBJ_HW[0]))
        self.out_hw = (img_h, img_w)
        install_d405_rgb_camera(
            g_cfg,
            width=img_w,
            height=img_h,
            fovy=float(getattr(args, "d405_fovy", D405_FOVY_DEG)),
            enable_depth=True,
        )

        asset_meta: dict[str, Any] = {}
        cube_entity = g_cfg.scene.entities["cube"]
        _orig_cube_spec_fn = cube_entity.spec_fn

        def _goal_cube_spec_fn(orig=_orig_cube_spec_fn, p=self.pool, holder=asset_meta) -> Any:
            cspec = orig()
            holder.update(install_multiobj_assets_on_spec(cspec, p, **atlas_options))
            return cspec

        cube_entity.spec_fn = _goal_cube_spec_fn

        _orig_spec_fn = g_cfg.scene.spec_fn
        if _orig_spec_fn is not None:
            def _patched_spec_fn(spec: Any) -> None:
                _orig_spec_fn(spec)
                for mesh in spec.meshes:
                    if getattr(mesh, "file", None) and not Path(mesh.file).exists():
                        alt = Path("/home/shuyang/_archive/cad_and_docs") / Path(mesh.file).name
                        if alt.exists():
                            mesh.file = str(alt)
                for g in spec.geoms:
                    if "cradle_visual" in str(g.name):
                        g.group = 2
                        g.rgba = [0.90, 0.89, 0.86, 1.0]
                try:
                    hand_body = spec.body(D405_PARENT_BODY)
                    hand_body.add_geom(
                        name="wrist_arm_visual",
                        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                        pos=[-0.065, -0.015, -0.015],
                        size=[0.032, 0.060, 0.0],
                        rgba=[0.84, 0.86, 0.89, 1.0],
                        contype=0,
                        conaffinity=0,
                        density=0.0,
                        group=1,
                    )
                    hand_body.add_light(
                        pos=[0.20, 0.02, 0.04],
                        dir=[-1.0, 0.0, -0.2],
                        diffuse=[0.38, 0.38, 0.38],
                        specular=[0.25, 0.25, 0.25],
                    )
                except Exception:
                    pass
            g_cfg.scene.spec_fn = _patched_spec_fn

        with factory(str(device).startswith("cuda")):
            self.env = ManagerBasedRlEnv(cfg=g_cfg, device=device)
        stack.callback(self.env.close)

        self.env.sim.expand_model_fields(
            ("geom_dataid", "geom_matid", "geom_rbound", "geom_aabb", "geom_rgba", "cam_pos", "cam_quat")
        )
        _wenv = RslRlVecEnvWrapper(self.env, clip_actions=1.0)
        _wenv.reset()
        self.L = R.layout(self.env)
        self.robot = self.env.scene["robot"]
        self.cube = self.env.scene["cube"]
        mjm = self.env.sim.mj_model
        self.coll_gid = _resolve_mj_id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
        self.vis_gid = _resolve_mj_id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "cube_visual")
        self.cam_id = int(self.env.scene[D405_CAMERA_NAME]._camera_idx)
        self.mesh_ids_t = torch.tensor(
            [_resolve_mj_id(mjm, mujoco.mjtObj.mjOBJ_MESH, n) for n in asset_meta["mesh_names"]],
            device=self.device,
            dtype=torch.int32,
        )
        g_mat_ids = [_resolve_mj_id(mjm, mujoco.mjtObj.mjOBJ_MATERIAL, n) for n in asset_meta["mat_names"]]
        if getattr(args, "fixed24_appearance", False):
            _verify_fixed24_atlases(mjm, g_mat_ids)
        if asset_meta.get("real_cube_mat_name"):
            g_mat_ids.append(_resolve_mj_id(mjm, mujoco.mjtObj.mjOBJ_MATERIAL, asset_meta["real_cube_mat_name"]))
        self.slot_to_mat_id = torch.tensor(g_mat_ids, device=self.device, dtype=torch.int32)
        self.obj_rbound = torch.tensor([o.rbound for o in self.pool], device=self.device, dtype=torch.float32)
        self.obj_aabb = torch.tensor(
            [[o.aabb_center, o.aabb_half] for o in self.pool], device=self.device, dtype=torch.float32
        )
        self.q_open_palm = compute_open_palm_joint_pos(self.robot, self.L, JOINTS)
        self.q_zero = torch.zeros_like(self.q_open_palm)
        self.palm_center = torch.tensor(PALM_CENTER_IN_HAND, device=self.device, dtype=torch.float32)
        self.zero_vel = torch.zeros((self.M, 6), device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def render_goal_rgbd(
        self,
        obj_indices: torch.Tensor,
        mat_ids: torch.Tensor,
        goal_quats_hand: torch.Tensor,
        cam_pos_batch: torch.Tensor | None = None,
        cam_quat_batch: torch.Tensor | None = None,
        *,
        object_rgba: torch.Tensor | None = None,
        photometric_aug: D405PhotometricAugmenter | None = None,
        env_ids_for_aug: torch.Tensor | None = None,
        training: bool = False,
        out_hw: tuple[int, int] | None = None,
        depth_noise_std_m: float = 0.0,
    ) -> torch.Tensor:
        """Render in-domain `(B, 4, H, W)` open-palm goal RGB-D images for arbitrary batch `B`."""
        B = obj_indices.shape[0]
        hw = self.out_hw if out_hw is None else tuple(out_hw)
        if B == 0:
            return torch.empty((0, 4, hw[0], hw[1]), device=self.device, dtype=torch.float32)

        chunks = []
        joint_ids = self.L.term.target_ids
        model = self.env.sim.model
        for start in range(0, B, self.M):
            end = min(start + self.M, B)
            k = end - start
            slot = torch.arange(k, device=self.device, dtype=torch.long)

            o_sub = obj_indices[start:end].to(self.device)
            m_sub = mat_ids[start:end].to(self.device)
            gq_sub = F.normalize(goal_quats_hand[start:end].to(self.device, dtype=torch.float32), dim=-1)

            q_hand = self.q_open_palm.unsqueeze(0).expand(k, -1).clone()
            qd_hand = self.q_zero.unsqueeze(0).expand(k, -1).clone()
            self.robot.write_joint_state_to_sim(q_hand, qd_hand, joint_ids=joint_ids, env_ids=slot)

            R_wh = quat_to_matrix(self.L.base_q[:k].float())
            p_obj_w = self.L.base_p[:k].float() + torch.einsum("bij,j->bi", R_wh, self.palm_center)
            q_obj_w = quat_mul(self.L.base_q[:k].float(), gq_sub)
            self.cube.write_root_link_pose_to_sim(torch.cat((p_obj_w, q_obj_w), dim=-1), env_ids=slot)
            self.cube.write_root_link_velocity_to_sim(self.zero_vel[:k], env_ids=slot)

            mids = self.mesh_ids_t[o_sub]
            mj_mats = torch.where(
                m_sub >= 0,
                self.slot_to_mat_id[m_sub.clamp(0, max(0, len(self.slot_to_mat_id) - 1))],
                torch.full_like(m_sub, -1),
            )
            model.geom_dataid[:k, self.coll_gid] = mids
            model.geom_dataid[:k, self.vis_gid] = mids
            model.geom_rbound[:k, self.coll_gid] = self.obj_rbound[o_sub]
            model.geom_rbound[:k, self.vis_gid] = self.obj_rbound[o_sub]
            model.geom_aabb[:k, self.coll_gid] = self.obj_aabb[o_sub]
            model.geom_aabb[:k, self.vis_gid] = self.obj_aabb[o_sub]
            model.geom_matid[:k, self.vis_gid] = mj_mats
            rgba = (model.geom_rgba[:k, self.vis_gid].clone() if object_rgba is None
                    else object_rgba[start:end].to(self.device).clone())
            has_mat = mj_mats >= 0
            rgba[has_mat] = torch.tensor([0.5, 0.5, 0.5, 1.0], device=self.device)
            model.geom_rgba[:k, self.vis_gid] = rgba

            if cam_pos_batch is not None and cam_quat_batch is not None:
                model.cam_pos[:k, self.cam_id] = cam_pos_batch[start:end].to(self.device)
                model.cam_quat[:k, self.cam_id] = cam_quat_batch[start:end].to(self.device)

            self.env.sim.forward()
            self.env.sim.sense()
            self.env.scene[D405_CAMERA_NAME].reset()

            # Read raw chunk + apply matching episode photometric aug if provided
            sensor_data = self.env.scene[D405_CAMERA_NAME].data
            raw_rgb = sensor_data.rgb[:k]
            raw_dep = sensor_data.depth[:k]
            rgb_bchw = raw_rgb.permute(0, 3, 1, 2).float()
            if rgb_bchw.max() > 1.5 or raw_rgb.dtype == torch.uint8:
                rgb_bchw = rgb_bchw / 255.0
            dep_b1hw = raw_dep.permute(0, 3, 1, 2).float()
            d_palm = compute_env_d_palm(self.env, self.L, self.cam_id, slice_bounds=(0, k))

            if photometric_aug is not None and training and env_ids_for_aug is not None and photometric_aug._ep is not None:
                # Re-index episode lighting parameters for exact target env IDs
                e_sub = env_ids_for_aug[start:end].to(self.device)
                saved_ep = photometric_aug._ep
                photometric_aug._ep = {key: val[e_sub] for key, val in saved_ep.items()}
                old_n = photometric_aug.num_envs
                photometric_aug.num_envs = k
                try:
                    c4 = build_rgbd_4ch(
                        rgb_bchw, dep_b1hw, d_palm, out_hw=hw,
                        photometric_aug=photometric_aug, training=True, env_slice=None,
                        depth_noise_std_m=depth_noise_std_m,
                    )
                finally:
                    photometric_aug._ep = saved_ep
                    photometric_aug.num_envs = old_n
            else:
                c4 = build_rgbd_4ch(
                    rgb_bchw, dep_b1hw, d_palm, out_hw=hw,
                    photometric_aug=photometric_aug, training=training, env_slice=None,
                    depth_noise_std_m=depth_noise_std_m,
                )
            chunks.append(c4)

        return torch.cat(chunks, dim=0)
