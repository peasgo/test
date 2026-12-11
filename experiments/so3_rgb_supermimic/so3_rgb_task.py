"""Core SO(3) continuous 6D rotation math, D405 RGB camera + photometric DR,
replay buffer (strictly zero raw image storage), rolling history window,
78D SO(3) WorldModel (`f_omega`), and reward/task definitions.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for _p in (
    ROOT / "experiments" / "so3_optb_supermimic",
    ROOT / "experiments" / "yaw_active_v9",
    ROOT / "experiments" / "yaw_upstream_v10" / "upstream_src",
    ROOT / "dexterity",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from in_hand_rotation_mjlab.world_model.model import CommandMap, WMConfig, mlp, quat_log, quat_mul
from in_hand_rotation_mjlab.world_model.policy import RunningNorm
import so3_task

# ---------------------------------------------------------------------------
# Hardware-calibrated RealSense D405 defaults (left_hand_base_link parent)
# ---------------------------------------------------------------------------
D405_EXTRINSICS_JSON = Path(__file__).resolve().parent / "revo3_u21_left_d405_extrinsics.json"
D405_PARENT_BODY = "robot/left_hand_base_link"
D405_CAMERA_NAME = "d405_rgb"
D405_FOVY_DEG = 63.0  # Calibrated D405 fy=391.725 @ 480p -> 2*atan(240/391.725) = 62.99 deg
D405_DEFAULT_HEIGHT = 120
D405_DEFAULT_WIDTH = 160

DEFAULT_REAL_CUBE_OBJ = Path("/home/shuyang/_archive/projects/cube_foundationpose_eval/mesh/cube_56.7mm_textured.obj")
DEFAULT_REAL_CUBE_TEX = Path("/home/shuyang/_archive/projects/cube_foundationpose_eval/mesh/cube_56.7mm_texture.png")

# Calibrated optical pose in left_hand_base_link frame (xyzw from hardware config):
# position_m = [0.1677434392191423, 0.01861691445129946, -0.0026934671885616114]
# quaternion_xyzw (optical) = [-0.3092730995023192, -0.3310307360483914, 0.630759836117624, 0.6300085958591016]
_FALLBACK_POS = (0.1677434392191423, 0.01861691445129946, -0.0026934671885616114)
_FALLBACK_OPT_QUAT_XYZW = (-0.3092730995023192, -0.3310307360483914, 0.630759836117624, 0.6300085958591016)


def _opt_xyzw_to_mj_wxyz(q_xyzw: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Convert OpenCV/RealSense optical frame (+Z forward, +Y down) to MuJoCo camera (-Z forward, +Y up)."""
    x, y, z, w = q_xyzw
    q_opt_wxyz = torch.tensor([w, x, y, z], dtype=torch.float64)
    q_rot_x_pi = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    q_mj = quat_mul(q_opt_wxyz.unsqueeze(0), q_rot_x_pi.unsqueeze(0)).squeeze(0)
    q_mj = q_mj / q_mj.norm().clamp_min(1e-12)
    return tuple(float(v) for v in q_mj.tolist())


def load_d405_nominal_extrinsics(
    extrinsics_path: Path | None = D405_EXTRINSICS_JSON,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float], tuple[float, float, float, float]]:
    if extrinsics_path is not None and Path(extrinsics_path).exists():
        cfg = json.loads(Path(extrinsics_path).read_text())
        pos = tuple(float(v) for v in cfg["translation_m"])
        q_xyzw = tuple(float(v) for v in cfg["quaternion_xyzw"])
        x, y, z, w = q_xyzw
        return pos, _opt_xyzw_to_mj_wxyz(q_xyzw), (w, x, y, z)
    x, y, z, w = _FALLBACK_OPT_QUAT_XYZW
    return _FALLBACK_POS, _opt_xyzw_to_mj_wxyz(_FALLBACK_OPT_QUAT_XYZW), (w, x, y, z)


D405_NOMINAL_POS, D405_NOMINAL_MJ_QUAT_WXYZ, D405_NOMINAL_OPT_QUAT_WXYZ = load_d405_nominal_extrinsics()

# ---------------------------------------------------------------------------
# Continuous 6D SO(3) Rotation Utilities (Contract C)
# ---------------------------------------------------------------------------

def rot6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
    """Gram-Schmidt orthonormalization from 6D vector [col0(3), col1(3)] -> (..., 3, 3) SO(3)."""
    x = rot6d[..., :3]
    y = rot6d[..., 3:6]
    c0 = F.normalize(x, dim=-1, eps=1e-7)
    y_ortho = y - (c0 * y).sum(dim=-1, keepdim=True) * c0
    # Fallback guard if c0 and y are nearly collinear.
    near_zero = (y_ortho.norm(dim=-1, keepdim=True) < 1e-6).expand_as(y_ortho)
    fallback = torch.zeros_like(c0)
    fallback[..., 1] = 1.0
    fallback = fallback - (c0 * fallback).sum(dim=-1, keepdim=True) * c0
    alt_fallback = torch.zeros_like(c0)
    alt_fallback[..., 2] = 1.0
    alt_fallback = alt_fallback - (c0 * alt_fallback).sum(dim=-1, keepdim=True) * c0
    fb = torch.where(fallback.norm(dim=-1, keepdim=True) > 1e-4, fallback, alt_fallback)
    y_safe = torch.where(near_zero, fb, y_ortho)
    c1 = F.normalize(y_safe, dim=-1, eps=1e-7)
    c2 = torch.cross(c0, c1, dim=-1)
    return torch.stack((c0, c1, c2), dim=-1)


def matrix_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    """First two columns [col0(3), col1(3)] of rotation matrix (..., 3, 3) -> (..., 6)."""
    return R[..., :, :2].transpose(-2, -1).reshape(*R.shape[:-2], 6)


def quat_to_matrix(q_wxyz: torch.Tensor) -> torch.Tensor:
    """Unit quaternion (w, x, y, z) -> rotation matrix (..., 3, 3)."""
    q = F.normalize(q_wxyz, dim=-1, eps=1e-8)
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    return torch.stack(
        (
            torch.stack((r00, r01, r02), dim=-1),
            torch.stack((r10, r11, r12), dim=-1),
            torch.stack((r20, r21, r22), dim=-1),
        ),
        dim=-2,
    )


def matrix_to_quat(R: torch.Tensor) -> torch.Tensor:
    """Rotation matrix (..., 3, 3) -> quaternion (w, x, y, z) via Shepperd's method."""
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]

    t0 = 1.0 + m00 + m11 + m22
    t1 = 1.0 + m00 - m11 - m22
    t2 = 1.0 - m00 + m11 - m22
    t3 = 1.0 - m00 - m11 + m22

    s0 = 2.0 * torch.sqrt(t0.clamp_min(1e-8))
    q0 = torch.stack((0.25 * s0, (m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0), dim=-1)

    s1 = 2.0 * torch.sqrt(t1.clamp_min(1e-8))
    q1 = torch.stack(((m21 - m12) / s1, 0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1), dim=-1)

    s2 = 2.0 * torch.sqrt(t2.clamp_min(1e-8))
    q2 = torch.stack(((m02 - m20) / s2, (m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2), dim=-1)

    s3 = 2.0 * torch.sqrt(t3.clamp_min(1e-8))
    q3 = torch.stack(((m10 - m01) / s3, (m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3), dim=-1)

    idx = torch.stack((t0, t1, t2, t3), dim=-1).argmax(dim=-1)
    q = torch.where(idx.unsqueeze(-1) == 0, q0, q1)
    q = torch.where(idx.unsqueeze(-1) == 2, q2, q)
    q = torch.where(idx.unsqueeze(-1) == 3, q3, q)
    return F.normalize(q, dim=-1, eps=1e-8)


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """Exponential map so(3) -> SO(3): axis-angle (..., 3) -> rotation matrix (..., 3, 3)."""
    theta2 = (omega * omega).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta2 + 1e-12)
    small = theta2 < 1e-4

    # Exact for normal theta, Taylor series for small theta to avoid 0/0.
    a_exact = torch.sin(theta) / theta
    b_exact = (1.0 - torch.cos(theta)) / theta2.clamp_min(1e-12)
    a_small = 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0
    b_small = 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0
    a = torch.where(small, a_small, a_exact)[..., None]
    b = torch.where(small, b_small, b_exact)[..., None]

    wx, wy, wz = omega.unbind(-1)
    z = torch.zeros_like(wx)
    K = torch.stack(
        (
            torch.stack((z, -wz, wy), dim=-1),
            torch.stack((wz, z, -wx), dim=-1),
            torch.stack((-wy, wx, z), dim=-1),
        ),
        dim=-2,
    )
    eye = torch.eye(3, device=omega.device, dtype=omega.dtype).expand_as(K)
    return eye + a * K + b * (K @ K)


def geodesic_error_matrix(R_a: torch.Tensor, R_b: torch.Tensor) -> torch.Tensor:
    """SO(3) geodesic angle in radians [0, pi] between rotation matrices."""
    trace = (R_a.transpose(-2, -1) @ R_b).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    cos = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos)


def geodesic_error_rot6d(r6_a: torch.Tensor, r6_b: torch.Tensor) -> torch.Tensor:
    """SO(3) geodesic angle in radians between two rot6d orientations."""
    return geodesic_error_matrix(rot6d_to_matrix(r6_a), rot6d_to_matrix(r6_b))


# ---------------------------------------------------------------------------
# 78D Continuous SO(3) State Layout & Delta State Conversion (Contracts C, D)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Rot6DStateSlices:
    nj: int
    dim: int
    jq: slice
    jv: slice
    cmd: slice
    oq: slice
    or6: slice
    ov: slice
    ow: slice
    obj: slice


def state_slices_rot6d(nj: int = 21) -> Rot6DStateSlices:
    o = 3 * nj
    return Rot6DStateSlices(
        nj=nj,
        dim=o + 15,
        jq=slice(0, nj),
        jv=slice(nj, 2 * nj),
        cmd=slice(2 * nj, o),
        oq=slice(o, o + 3),
        or6=slice(o + 3, o + 9),
        ov=slice(o + 9, o + 12),
        ow=slice(o + 12, o + 15),
        obj=slice(o, o + 15),
    )


def state_quat_to_rot6d(s_raw: torch.Tensor, nj: int = 21) -> torch.Tensor:
    """Convert raw 76D state [q, qd, cmd, p(3), quat(4), v(3), w(3)] -> 78D rot6d state."""
    o = 3 * nj
    p = s_raw[..., o : o + 3]
    q_wxyz = s_raw[..., o + 3 : o + 7]
    vel = s_raw[..., o + 7 : o + 13]
    r6 = matrix_to_rot6d(quat_to_matrix(q_wxyz))
    return torch.cat((s_raw[..., :o], p, r6, vel), dim=-1)


def state_rot6d_to_quat(s_r6: torch.Tensor, nj: int = 21) -> torch.Tensor:
    """Convert 78D rot6d state -> 76D [q, qd, cmd, p(3), quat(4), v(3), w(3)] state."""
    sl = state_slices_rot6d(nj)
    quat = matrix_to_quat(rot6d_to_matrix(s_r6[..., sl.or6]))
    return torch.cat((s_r6[..., : sl.cmd.stop], s_r6[..., sl.oq], quat, s_r6[..., sl.ov.start : sl.ow.stop]), dim=-1)


def canonicalize_state_rot6d(s_r6: torch.Tensor, nj: int = 21) -> torch.Tensor:
    """Project cube rot6d slice onto orthonormal SO(3) representation."""
    sl = state_slices_rot6d(nj)
    r6_clean = matrix_to_rot6d(rot6d_to_matrix(s_r6[..., sl.or6]))
    return torch.cat((s_r6[..., : sl.or6.start], r6_clean, s_r6[..., sl.or6.stop :]), dim=-1)


def compute_delta_s(s_hat_j: torch.Tensor, s_0: torch.Tensor, nj: int = 21) -> torch.Tensor:
    """State increment delta_s_j (78D) between predicted s_hat_j and anchor s_0:
    - joints, cmd, cube pos, cube lin/ang velocities: direct subtraction (s_hat_j - s_0)
    - cube rotation: rot6d(R_0^T @ R_hat_j), strictly avoiding quaternion subtraction.
    """
    sl = state_slices_rot6d(nj)
    diff_pre = s_hat_j[..., : sl.or6.start] - s_0[..., : sl.or6.start]
    R_0 = rot6d_to_matrix(s_0[..., sl.or6])
    R_j = rot6d_to_matrix(s_hat_j[..., sl.or6])
    R_rel = R_0.transpose(-2, -1) @ R_j
    rot_rel_6d = matrix_to_rot6d(R_rel)
    diff_post = s_hat_j[..., sl.ov.start :] - s_0[..., sl.ov.start :]
    return torch.cat((diff_pre, rot_rel_6d, diff_post), dim=-1)


# ---------------------------------------------------------------------------
# Non-Privileged Proprioception & Rolling Observation Window (Contract A, D)
# ---------------------------------------------------------------------------

def proprio_from_raw(
    q: torch.Tensor,
    cmd_or_prev: torch.Tensor,
    q_default: torch.Tensor,
    *,
    noise_std: float = 0.0,
    second_is_cmd: bool = True,
) -> torch.Tensor:
    """Compute strictly non-privileged proprioceptive vector o_prop_t (42D):
    concat([q_meas - q_default (21), cmd_or_prev - q_default (or prev_act) (21)]). Zero cube info.
    """
    q_rel = (q - q_default) + (torch.randn_like(q) * noise_std if noise_std > 0.0 else 0.0)
    sec = (cmd_or_prev - q_default) if second_is_cmd else cmd_or_prev
    return torch.cat((q_rel, sec), dim=-1)


def proprio_from_state(
    s_rot6d: torch.Tensor,
    cmd_or_prev: torch.Tensor,
    q_default: torch.Tensor,
    *,
    nj: int = 21,
    noise_std: float = 0.0,
    second_is_cmd: bool = True,
) -> torch.Tensor:
    """Analytic proprioception during imagination from predicted state s_hat_t (no renderer/cube leak)."""
    return proprio_from_raw(
        s_rot6d[..., :nj], cmd_or_prev, q_default, noise_std=noise_std, second_is_cmd=second_is_cmd
    )


class RollingObsWindow:
    """Differentiable sliding observation window of length L for (o_prop, z) + goal g_t."""

    def __init__(self, batch_size: int, window_len: int, d_prop: int, d_z: int, device: torch.device | str):
        self.batch_size = int(batch_size)
        self.window_len = int(window_len)
        self.d_prop = int(d_prop)
        self.d_z = int(d_z)
        self.d_step = self.d_prop + self.d_z
        self.device = torch.device(device)
        self.buf = torch.zeros(self.batch_size, self.window_len, self.d_step, device=self.device)

    def reset_all(self, o_prop_0: torch.Tensor, z_0: torch.Tensor) -> None:
        step = torch.cat((o_prop_0, z_0), dim=-1)
        self.buf = step.unsqueeze(1).repeat(1, self.window_len, 1).detach()

    def reset_envs(self, env_ids: torch.Tensor, o_prop_0: torch.Tensor, z_0: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        step = torch.cat((o_prop_0, z_0), dim=-1)
        self.buf = self.buf.clone()
        self.buf[env_ids] = step.unsqueeze(1).repeat(1, self.window_len, 1).detach()

    def reset_from_history(self, o_prop_hist: torch.Tensor, z_hist: torch.Tensor) -> None:
        """Initialize BPTT at t=0 from replay buffer real history (B, L, d_prop), (B, L, d_z)."""
        assert o_prop_hist.shape[:2] == (self.batch_size, self.window_len)
        assert z_hist.shape[:2] == (self.batch_size, self.window_len)
        self.buf = torch.cat((o_prop_hist, z_hist), dim=-1).detach()

    def push(self, o_prop_t: torch.Tensor, z_t: torch.Tensor) -> None:
        """Append one step functionally so BPTT autograd graph remains intact without in-place mutation."""
        step = torch.cat((o_prop_t, z_t), dim=-1).unsqueeze(1)
        self.buf = torch.cat((self.buf[:, 1:, :], step), dim=1)

    def actor_obs(self, g_t: torch.Tensor) -> torch.Tensor:
        """Flatten window [o_prop_{t-L+1:t}, z_{t-L+1:t}] and concat 6D goal g_t."""
        return torch.cat((self.buf.reshape(self.buf.shape[0], -1), g_t), dim=-1)


def build_rgb_actor_obs(
    o_prop_hist: torch.Tensor,
    z_hist: torch.Tensor,
    g_t: torch.Tensor,
) -> torch.Tensor:
    """Stateless helper: (B, L, 42), (B, L, d_z), (B, 6) -> (B, L*(42+d_z)+6)."""
    B = o_prop_hist.shape[0]
    feat = torch.cat((o_prop_hist, z_hist), dim=-1).reshape(B, -1)
    return torch.cat((feat, g_t), dim=-1)


# ---------------------------------------------------------------------------
# Real Baked ArUco Cube Mesh + D405 Camera Attachment & Photometric Augmenter
# ---------------------------------------------------------------------------

def _load_obj_verts_uvs_faces(obj_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    verts, uvs, faces_v, faces_vt = [], [], [], []
    for raw in obj_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "v":
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif parts[0] == "vt":
            uvs.append([float(parts[1]), float(parts[2])])
        elif parts[0] == "f":
            tri_v, tri_vt = [], []
            for tok in parts[1:4]:
                idx = tok.split("/")
                tri_v.append(int(idx[0]) - 1)
                tri_vt.append(int(idx[1]) - 1)
            faces_v.append(tri_v)
            faces_vt.append(tri_vt)
    return (
        np.asarray(verts, dtype=np.float64),
        np.asarray(uvs, dtype=np.float64),
        np.asarray(faces_v, dtype=np.int32),
        np.asarray(faces_vt, dtype=np.int32),
    )


def install_real_cube_visual_mesh(
    spec: mujoco.MjSpec,
    half_size: float = 0.02835,
    obj_path: Path = DEFAULT_REAL_CUBE_OBJ,
    tex_path: Path = DEFAULT_REAL_CUBE_TEX,
    flip_v: bool = True,
) -> None:
    """Replace box visual with centered real baked 56.7 mm ArUco mesh & 2D UV atlas texture."""
    from PIL import Image

    verts, uvs, faces_v, faces_vt = _load_obj_verts_uvs_faces(Path(obj_path))
    verts = (verts - 0.02835) * (float(half_size) / 0.02835)
    uvs = uvs.copy()
    if flip_v:
        uvs[:, 1] = 1.0 - uvs[:, 1]

    with Image.open(Path(tex_path)) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    th, tw = int(arr.shape[0]), int(arr.shape[1])

    spec.add_texture(
        name="real_cube_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        width=tw,
        height=th,
        nchannel=3,
        data=arr.ravel().tolist(),
    )
    mat = spec.add_material(name="real_cube_mat")
    mat.textures[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = "real_cube_tex"
    mat.rgba = [1.0, 1.0, 1.0, 1.0]
    mat.emission = 0.24
    mat.specular = 0.12
    mat.shininess = 0.2
    mat.reflectance = 0.0

    spec.add_mesh(
        name="real_cube_mesh",
        uservert=verts.ravel().tolist(),
        userface=faces_v.ravel().tolist(),
        usertexcoord=uvs.ravel().tolist(),
        userfacetexcoord=faces_vt.ravel().tolist(),
        smoothnormal=False,
    )

    for g in list(spec.geoms):
        if g.name == "cube_visual":
            spec.delete(g)
        elif g.name in ("cube_geom", "cube"):
            g.group = 3

    cube_body = spec.body("cube")
    cube_body.add_geom(
        name="cube_real_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="real_cube_mesh",
        material="real_cube_mat",
        rgba=[1.0, 1.0, 1.0, 1.0],
        contype=0,
        conaffinity=0,
        density=0.0,
        group=2,
    )


def install_d405_rgb_camera(
    cfg: Any,
    *,
    width: int = D405_DEFAULT_WIDTH,
    height: int = D405_DEFAULT_HEIGHT,
    fovy: float = D405_FOVY_DEG,
    pos: tuple[float, float, float] = D405_NOMINAL_POS,
    quat_wxyz: tuple[float, float, float, float] = D405_NOMINAL_MJ_QUAT_WXYZ,
    cam_name: str = D405_CAMERA_NAME,
    enable_depth: bool = True,
) -> None:
    """Attach RealSense D405 CameraSensorCfg to left_hand_base_link with exact fovy (~58 deg)."""
    from mjlab.sensor import CameraSensorCfg

    sensors = tuple(getattr(cfg.scene, "sensors", ()) or ())
    sensors = tuple(s for s in sensors if getattr(s, "name", None) != cam_name)
    data_types = ("rgb", "depth") if enable_depth else ("rgb",)
    cam_cfg = CameraSensorCfg(
        name=cam_name,
        parent_body=D405_PARENT_BODY,
        pos=tuple(float(v) for v in pos),
        quat=tuple(float(v) for v in quat_wxyz),
        fovy=float(fovy),
        width=int(width),
        height=int(height),
        data_types=data_types,
        use_textures=True,
        use_shadows=False,
        enabled_geom_groups=(0, 1, 2),
        clone_data=False,
    )
    cfg.scene.sensors = sensors + (cam_cfg,)


class D405ExtrinsicsRandomizer:
    """Per-reset camera extrinsics DR: +/- pos_jitter_m (default 3mm) & +/- rot_jitter_deg (2 deg)."""

    def __init__(
        self,
        cam_name: str = D405_CAMERA_NAME,
        pos_jitter_m: float = 0.003,
        rot_jitter_deg: float = 2.0,
        nominal_pos: tuple[float, float, float] = D405_NOMINAL_POS,
        nominal_quat_wxyz: tuple[float, float, float, float] = D405_NOMINAL_MJ_QUAT_WXYZ,
    ):
        self.cam_name = cam_name
        self.pos_jitter_m = float(pos_jitter_m)
        self.rot_jitter_rad = math.radians(float(rot_jitter_deg))
        self.nominal_pos = nominal_pos
        self.nominal_quat_wxyz = nominal_quat_wxyz
        self._cam_id: int | None = None
        self._expanded = False

    def _resolve(self, env: Any) -> int:
        if self._cam_id is None:
            cid = mujoco.mj_name2id(env.sim.mj_model, mujoco.mjtObj.mjOBJ_CAMERA, self.cam_name)
            if cid < 0:
                cid = mujoco.mj_name2id(env.sim.mj_model, mujoco.mjtObj.mjOBJ_CAMERA, f"robot/{self.cam_name}")
            if cid < 0:
                raise KeyError(f"Camera {self.cam_name!r} not found in compiled MuJoCo model")
            self._cam_id = int(cid)
        if not self._expanded and (self.pos_jitter_m > 0.0 or self.rot_jitter_rad > 0.0):
            # Ensure per-world storage in Warp model if cam_pos/cam_quat are shared across worlds.
            if env.sim.model.cam_pos.shape[0] == 1 and env.num_envs > 1:
                env.sim.expand_model_fields(("cam_pos", "cam_quat"))
            self._expanded = True
        return self._cam_id

    @torch.no_grad()
    def randomize(self, env: Any, env_ids: torch.Tensor | None = None) -> None:
        if self.pos_jitter_m <= 0.0 and self.rot_jitter_rad <= 0.0:
            return
        cid = self._resolve(env)
        dev = env.device
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=dev, dtype=torch.long)
        if env_ids.numel() == 0:
            return
        world_idx = env_ids if env.sim.model.cam_pos.shape[0] > 1 else torch.zeros_like(env_ids)

        base_p = torch.tensor(self.nominal_pos, device=dev, dtype=env.sim.model.cam_pos.dtype).unsqueeze(0)
        base_q = torch.tensor(self.nominal_quat_wxyz, device=dev, dtype=env.sim.model.cam_quat.dtype).unsqueeze(0)

        n = env_ids.numel()
        if self.pos_jitter_m > 0.0:
            dp = (torch.rand(n, 3, device=dev, dtype=base_p.dtype) * 2.0 - 1.0) * self.pos_jitter_m
            env.sim.model.cam_pos[world_idx, cid] = base_p + dp
        else:
            env.sim.model.cam_pos[world_idx, cid] = base_p

        if self.rot_jitter_rad > 0.0:
            axis = F.normalize(torch.randn(n, 3, device=dev, dtype=base_q.dtype), dim=-1)
            angle = (torch.rand(n, 1, device=dev, dtype=base_q.dtype) * 2.0 - 1.0) * self.rot_jitter_rad
            half = 0.5 * angle
            dq = torch.cat((torch.cos(half), axis * torch.sin(half)), dim=-1)
            env.sim.model.cam_quat[world_idx, cid] = quat_mul(base_q.expand(n, 4), dq)
        else:
            env.sim.model.cam_quat[world_idx, cid] = base_q


def dr_d405_extrinsics_event(env: Any, env_ids: torch.Tensor | None, randomizer: D405ExtrinsicsRandomizer) -> None:
    randomizer.randomize(env, env_ids)


dr_d405_extrinsics_event.model_fields = ("cam_pos", "cam_quat")


class D405SceneAppearanceRandomizer:
    """Per-reset visual appearance randomization for cradle/hand/table/cube in D405 foreground."""

    def __init__(self) -> None:
        self._resolved = False
        self._cradle_ids: torch.Tensor | None = None
        self._table_ids: torch.Tensor | None = None
        self._hand_ids: torch.Tensor | None = None
        self._cube_ids: torch.Tensor | None = None

    def _resolve(self, env: Any) -> None:
        if self._resolved:
            return
        mjm = env.sim.mj_model
        dev = env.device
        if env.sim.model.geom_rgba.shape[0] == 1 and env.num_envs > 1:
            env.sim.expand_model_fields(("geom_rgba",))
        cradle, table, hand, cube = [], [], [], []
        for gid in range(mjm.ngeom):
            gname = str(mjm.geom(gid).name)
            grp = int(mjm.geom_group[gid])
            if "cradle_visual" in gname:
                cradle.append(gid)
            elif "cube_real_visual" in gname:
                cube.append(gid)
            elif gname.startswith("fixture/") and "collision" not in gname and grp <= 2:
                table.append(gid)
            elif (gname.startswith("robot/") and "visual" in gname) or "wrist_arm_visual" in gname:
                hand.append(gid)
        self._cradle_ids = torch.tensor(cradle, dtype=torch.long, device=dev) if cradle else torch.empty(0, dtype=torch.long, device=dev)
        self._table_ids = torch.tensor(table, dtype=torch.long, device=dev) if table else torch.empty(0, dtype=torch.long, device=dev)
        self._hand_ids = torch.tensor(hand, dtype=torch.long, device=dev) if hand else torch.empty(0, dtype=torch.long, device=dev)
        self._cube_ids = torch.tensor(cube, dtype=torch.long, device=dev) if cube else torch.empty(0, dtype=torch.long, device=dev)
        self._resolved = True

    @torch.no_grad()
    def randomize(self, env: Any, env_ids: torch.Tensor | None = None) -> None:
        self._resolve(env)
        dev = env.device
        dtype = env.sim.model.geom_rgba.dtype
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=dev, dtype=torch.long)
        if env_ids.numel() == 0:
            return
        w_idx = env_ids if env.sim.model.geom_rgba.shape[0] > 1 else torch.zeros_like(env_ids)
        n = env_ids.numel()

        if self._cradle_ids is not None and self._cradle_ids.numel() > 0:
            # 50% bright grey/pure white (0.78..0.99), 50% tan/wood cardboard (0.45..0.85)
            is_white = torch.rand(n, 1, device=dev) < 0.50
            w_val = 0.78 + torch.rand(n, 3, device=dev, dtype=dtype) * 0.21
            tan_base = 0.45 + torch.rand(n, 1, device=dev, dtype=dtype) * 0.35
            tan_rgb = tan_base * torch.tensor([1.05, 0.90, 0.70], device=dev, dtype=dtype)
            c_rgb = torch.where(is_white, w_val, tan_rgb).clamp(0.05, 1.0)
            c_rgba = torch.cat((c_rgb, torch.ones(n, 1, device=dev, dtype=dtype)), dim=-1)
            env.sim.model.geom_rgba[w_idx[:, None], self._cradle_ids[None, :]] = c_rgba.unsqueeze(1)

        if self._hand_ids is not None and self._hand_ids.numel() > 0:
            base_g = 0.56 + torch.rand(n, 1, device=dev, dtype=dtype) * 0.42
            tint = (torch.rand(n, 3, device=dev, dtype=dtype) - 0.5) * 0.10
            h_rgb = (base_g + tint).clamp(0.10, 1.0)
            h_rgba = torch.cat((h_rgb, torch.ones(n, 1, device=dev, dtype=dtype)), dim=-1)
            env.sim.model.geom_rgba[w_idx[:, None], self._hand_ids[None, :]] = h_rgba.unsqueeze(1)

        if self._table_ids is not None and self._table_ids.numel() > 0:
            t_rgb = 0.12 + torch.rand(n, 3, device=dev, dtype=dtype) * 0.80
            t_rgba = torch.cat((t_rgb, torch.ones(n, 1, device=dev, dtype=dtype)), dim=-1)
            env.sim.model.geom_rgba[w_idx[:, None], self._table_ids[None, :]] = t_rgba.unsqueeze(1)

        if self._cube_ids is not None and self._cube_ids.numel() > 0:
            cu_rgb = 0.84 + torch.rand(n, 3, device=dev, dtype=dtype) * 0.16
            cu_rgba = torch.cat((cu_rgb, torch.ones(n, 1, device=dev, dtype=dtype)), dim=-1)
            env.sim.model.geom_rgba[w_idx[:, None], self._cube_ids[None, :]] = cu_rgba.unsqueeze(1)


def dr_d405_scene_appearance_event(
    env: Any, env_ids: torch.Tensor | None, randomizer: D405SceneAppearanceRandomizer
) -> None:
    randomizer.randomize(env, env_ids)


dr_d405_scene_appearance_event.model_fields = ("geom_rgba",)


class D405PhotometricAugmenter(nn.Module):
    """Sim2Real GPU photometric, contrast-compression, blur & structured desk clutter augmentation:
    - Episode-consistent color temp (independent R/G/B gains), exposure/gamma, black-level lift
      (simulating greyed-out ArUco blacks & diffuse glare), white compression, and 3x3 blur.
    - Structured procedural background clutter (desk gradient, rounded desk objects, cables, and
      partial depth-cutoff regions) injected ONLY on masked background pixels when bg_clutter_prob > 0.
    """

    def __init__(
        self,
        enabled: bool = True,
        num_envs: int | None = None,
        brightness_range: tuple[float, float] = (0.72, 1.28),
        brightness_bias: float = 0.04,
        contrast_range: tuple[float, float] = (0.72, 1.28),
        color_temp_jitter: float = 0.22,
        gamma_range: tuple[float, float] = (0.68, 1.42),
        black_lift_max: float = 0.15,
        white_scale_range: tuple[float, float] = (0.72, 1.05),
        blur_prob: float = 0.50,
        bg_clutter_prob: float = 0.80,
        glare_prob: float = 0.55,
        glare_strength: tuple[float, float] = (0.12, 0.42),
        shadow_prob: float = 0.75,
        shadow_darken: tuple[float, float] = (0.35, 0.65),
        hole_prob: float = 0.45,
        max_holes: int = 3,
        hole_radius: tuple[float, float] = (0.04, 0.11),
        noise_std: float = 0.012,
    ):
        super().__init__()
        self.enabled = bool(enabled)
        self.num_envs = None if num_envs is None else int(num_envs)
        self.brightness_range = brightness_range
        self.brightness_bias = float(brightness_bias)
        self.contrast_range = contrast_range
        self.color_temp_jitter = float(color_temp_jitter)
        self.gamma_range = gamma_range
        self.black_lift_max = float(black_lift_max)
        self.white_scale_range = white_scale_range
        self.blur_prob = float(blur_prob)
        self.bg_clutter_prob = float(bg_clutter_prob)
        self.glare_prob = float(glare_prob)
        self.glare_strength = glare_strength
        self.shadow_prob = float(shadow_prob)
        self.shadow_darken = shadow_darken
        self.hole_prob = float(hole_prob)
        self.max_holes = int(max_holes)
        self.hole_radius = hole_radius
        self.noise_std = float(noise_std)
        self._grid_cache: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        self._blur_k_cache: dict[tuple[str, torch.dtype], torch.Tensor] = {}
        self._ep: dict[str, torch.Tensor] | None = None

    def _get_grid(self, H: int, W: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (H, W, str(device))
        if key not in self._grid_cache:
            ys = torch.linspace(-1.0, 1.0, H, device=device).view(1, 1, H, 1)
            xs = torch.linspace(-1.0, 1.0, W, device=device).view(1, 1, 1, W)
            self._grid_cache[key] = (ys, xs)
        return self._grid_cache[key]

    def _get_blur_kernel(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (str(device), dtype)
        if key not in self._blur_k_cache:
            k1d = torch.tensor([1.0, 2.0, 1.0], device=device, dtype=dtype) / 4.0
            k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
            self._blur_k_cache[key] = k2d
        return self._blur_k_cache[key]

    def _sample_params(self, n: int, dev: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        lo_b, hi_b = self.brightness_range
        lo_c, hi_c = self.contrast_range
        lo_g, hi_g = self.gamma_range
        lo_w, hi_w = self.white_scale_range
        glo, ghi = self.glare_strength
        slo, shi = self.shadow_darken

        wb = 1.0 + (torch.rand(n, 3, 1, 1, device=dev, dtype=dtype) * 2.0 - 1.0) * self.color_temp_jitter
        gain = lo_b + torch.rand(n, 1, 1, 1, device=dev, dtype=dtype) * (hi_b - lo_b)
        bias = (torch.rand(n, 1, 1, 1, device=dev, dtype=dtype) * 2.0 - 1.0) * self.brightness_bias
        c_gain = lo_c + torch.rand(n, 1, 1, 1, device=dev, dtype=dtype) * (hi_c - lo_c)
        gamma = lo_g + torch.rand(n, 1, 1, 1, device=dev, dtype=dtype) * (hi_g - lo_g)
        black_lift = torch.rand(n, 1, 1, 1, device=dev, dtype=dtype) * self.black_lift_max
        white_scale = lo_w + torch.rand(n, 1, 1, 1, device=dev, dtype=dtype) * (hi_w - lo_w)
        blur_alpha = (
            (torch.rand(n, 1, 1, 1, device=dev) < self.blur_prob).to(dtype)
            * (0.35 + 0.65 * torch.rand(n, 1, 1, 1, device=dev, dtype=dtype))
        )

        glare_active = (torch.rand(n, 1, 1, 1, device=dev) < self.glare_prob).to(dtype)
        glare_cy = torch.rand(n, 1, 1, 1, device=dev, dtype=dtype) * 1.2 - 0.6
        glare_cx = torch.rand(n, 1, 1, 1, device=dev, dtype=dtype) * 1.2 - 0.6
        glare_sigma = 0.06 + torch.rand(n, 1, 1, 1, device=dev, dtype=dtype) * 0.12
        glare_amp = (glo + torch.rand(n, 1, 1, 1, device=dev, dtype=dtype) * (ghi - glo)) * glare_active

        # Up to 2 oriented hard-edge shadow strips simulating finger shadows across cube/palm.
        sh_active = (torch.rand(n, 2, 1, 1, device=dev) < self.shadow_prob).to(dtype)
        sh_theta = torch.rand(n, 2, 1, 1, device=dev, dtype=dtype) * math.pi
        sh_offset = torch.rand(n, 2, 1, 1, device=dev, dtype=dtype) * 1.1 - 0.55
        sh_width = 0.08 + torch.rand(n, 2, 1, 1, device=dev, dtype=dtype) * 0.14
        sh_dark = (slo + torch.rand(n, 2, 1, 1, device=dev, dtype=dtype) * (shi - slo)) * sh_active

        # Structured background clutter (desks, silver mouse/objects, dark cables, partial black depth cutoff)
        bg_active = (torch.rand(n, 1, 1, 1, device=dev) < self.bg_clutter_prob).to(dtype)
        bg_col_a = 0.08 + torch.rand(n, 3, 1, 1, device=dev, dtype=dtype) * 0.80
        bg_col_b = 0.08 + torch.rand(n, 3, 1, 1, device=dev, dtype=dtype) * 0.80
        bg_grad_ang = torch.rand(n, 1, 1, 1, device=dev, dtype=dtype) * (2.0 * math.pi)
        obj_cy = torch.rand(n, 4, 1, 1, device=dev, dtype=dtype) * 1.8 - 0.9
        obj_cx = torch.rand(n, 4, 1, 1, device=dev, dtype=dtype) * 1.8 - 0.9
        obj_ry = 0.10 + torch.rand(n, 4, 1, 1, device=dev, dtype=dtype) * 0.25
        obj_rx = 0.10 + torch.rand(n, 4, 1, 1, device=dev, dtype=dtype) * 0.28
        obj_col = 0.05 + torch.rand(n, 4, 3, 1, 1, device=dev, dtype=dtype) * 0.92
        cab_th = torch.rand(n, 3, 1, 1, device=dev, dtype=dtype) * math.pi
        cab_off = torch.rand(n, 3, 1, 1, device=dev, dtype=dtype) * 1.6 - 0.8
        cab_w = 0.015 + torch.rand(n, 3, 1, 1, device=dev, dtype=dtype) * 0.025
        cab_col = torch.where(
            torch.rand(n, 3, 1, 1, 1, device=dev) < 0.75,
            0.02 + torch.rand(n, 3, 3, 1, 1, device=dev, dtype=dtype) * 0.16,
            0.72 + torch.rand(n, 3, 3, 1, 1, device=dev, dtype=dtype) * 0.26,
        )
        cut_th = torch.rand(n, 1, 1, 1, device=dev, dtype=dtype) * (2.0 * math.pi)
        cut_off = -0.35 + torch.rand(n, 1, 1, 1, device=dev, dtype=dtype) * 0.90

        return {
            "wb": wb,
            "gain": gain,
            "bias": bias,
            "c_gain": c_gain,
            "gamma": gamma,
            "black_lift": black_lift,
            "white_scale": white_scale,
            "blur_alpha": blur_alpha,
            "glare_cy": glare_cy,
            "glare_cx": glare_cx,
            "glare_sigma": glare_sigma,
            "glare_amp": glare_amp,
            "sh_theta": sh_theta,
            "sh_offset": sh_offset,
            "sh_width": sh_width,
            "sh_dark": sh_dark,
            "bg_active": bg_active,
            "bg_col_a": bg_col_a,
            "bg_col_b": bg_col_b,
            "bg_grad_ang": bg_grad_ang,
            "obj_cy": obj_cy,
            "obj_cx": obj_cx,
            "obj_ry": obj_ry,
            "obj_rx": obj_rx,
            "obj_col": obj_col,
            "cab_th": cab_th,
            "cab_off": cab_off,
            "cab_w": cab_w,
            "cab_col": cab_col,
            "cut_th": cut_th,
            "cut_off": cut_off,
        }

    def _ensure_buffers(self, n: int, dev: torch.device, dtype: torch.dtype) -> None:
        if self._ep is None or self._ep["wb"].shape[0] != n or self._ep["wb"].device != dev:
            self._ep = self._sample_params(n, dev, dtype)

    @torch.no_grad()
    def reset_envs(
        self,
        env_ids: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if self.num_envs is None:
            return
        dev = torch.device(device) if device is not None else (
            self._ep["wb"].device if self._ep is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self._ensure_buffers(self.num_envs, dev, dtype)
        assert self._ep is not None
        if env_ids is None:
            self._ep = self._sample_params(self.num_envs, dev, dtype)
            return
        ids = env_ids.to(dev)
        if ids.numel() == 0:
            return
        fresh = self._sample_params(ids.numel(), dev, dtype)
        for k, v in fresh.items():
            self._ep[k][ids] = v

    @torch.no_grad()
    def forward(
        self,
        img_bchw: torch.Tensor,
        *,
        training: bool = True,
        env_slice: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        if not self.enabled or not training:
            return img_bchw
        B, C, H, W = img_bchw.shape
        dev = img_bchw.device
        dtype = img_bchw.dtype
        fg_mask = img_bchw.amax(dim=1, keepdim=True) > 1e-4
        has_bg_mask = bool((~fg_mask).any().item())

        if self.num_envs is not None and env_slice is not None:
            self._ensure_buffers(self.num_envs, dev, dtype)
            assert self._ep is not None
            s0, s1 = env_slice
            p = {k: v[s0:s1] for k, v in self._ep.items()}
        elif self.num_envs is not None and B == self.num_envs:
            self._ensure_buffers(self.num_envs, dev, dtype)
            assert self._ep is not None
            p = self._ep
        else:
            p = self._sample_params(B, dev, dtype)

        x = img_bchw
        wb = p["wb"] if C == 3 else torch.ones(B, C, 1, 1, device=dev, dtype=dtype)
        x = x * wb
        x = x.clamp(1e-6, 1.0).pow(p["gamma"]) * p["gain"] + p["bias"]

        # Contrast around foreground mean (avoid black masked background dragging mean to 0)
        if has_bg_mask:
            fg_cnt = fg_mask.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
            mean = (x * fg_mask).sum(dim=(-2, -1), keepdim=True) / fg_cnt
        else:
            mean = x.mean(dim=(-2, -1), keepdim=True)
        x = (x - mean) * p["c_gain"] + mean

        # Dynamic-range compression (ArUco black lift + white highlight compression)
        x = x.clamp(0.0, 1.0) * (p["white_scale"] - p["black_lift"]) + p["black_lift"]

        ys, xs = self._get_grid(H, W, dev)

        # Finger-cast hard shadow strips (episode anchor + tiny per-frame jitter +-0.02)
        if self.shadow_prob > 0.0:
            cos_t = torch.cos(p["sh_theta"])
            sin_t = torch.sin(p["sh_theta"])
            jitter_off = p["sh_offset"] + (torch.rand_like(p["sh_offset"]) * 2.0 - 1.0) * 0.02
            proj = xs * cos_t + ys * sin_t - jitter_off  # (B, 2, H, W)
            band = torch.sigmoid((proj + p["sh_width"]) * 28.0) * torch.sigmoid((p["sh_width"] - proj) * 28.0)
            shade = (1.0 - p["sh_dark"] * band).prod(dim=1, keepdim=True)
            x = x * shade

        # Inject structured cluttered background onto masked bg region (simulating near-field desk <=0.25m)
        if has_bg_mask and self.bg_clutter_prob > 0.0:
            g_proj = (xs * torch.cos(p["bg_grad_ang"]) + ys * torch.sin(p["bg_grad_ang"]) + 1.42) / 2.84
            g_proj = g_proj.clamp(0.0, 1.0)
            bg = p["bg_col_a"] * (1.0 - g_proj) + p["bg_col_b"] * g_proj  # (B, 3, H, W)
            # Elliptical desk clutter objects (silver mouse, bottles, keyboards)
            o_dist = ((ys.unsqueeze(1) - p["obj_cy"].unsqueeze(2)) / p["obj_ry"].unsqueeze(2)).pow(2) + (
                (xs.unsqueeze(1) - p["obj_cx"].unsqueeze(2)) / p["obj_rx"].unsqueeze(2)
            ).pow(2)
            o_mask = (o_dist <= 1.0).to(dtype)  # (B, 4, 1, H, W)
            for oi in range(4):
                m_oi = o_mask[:, oi]
                bg = bg * (1.0 - m_oi) + p["obj_col"][:, oi] * m_oi
            # Crossing thin cables / desk edges
            c_proj = xs.unsqueeze(1) * torch.cos(p["cab_th"].unsqueeze(2)) + ys.unsqueeze(1) * torch.sin(p["cab_th"].unsqueeze(2)) - p["cab_off"].unsqueeze(2)
            c_mask = (c_proj.abs() <= p["cab_w"].unsqueeze(2)).to(dtype)  # (B, 3, 1, H, W)
            for ci in range(3):
                m_ci = c_mask[:, ci]
                bg = bg * (1.0 - m_ci) + p["cab_col"][:, ci] * m_ci
            # Partial depth-cutoff black plane (keeps part of bg pure black 0 like far monitor wall)
            d_cut = ((xs * torch.cos(p["cut_th"]) + ys * torch.sin(p["cut_th"])) < p["cut_off"]).to(dtype)
            bg = bg * d_cut * p["bg_active"]
            fg_f = fg_mask.to(dtype)
            x = x * fg_f + bg[:, :C] * (1.0 - fg_f)
        elif has_bg_mask:
            x = x * fg_mask.to(dtype)

        # Mild optical defocus / lens blur (3x3 Gaussian)
        if self.blur_prob > 0.0 and C == 3:
            k2d = self._get_blur_kernel(dev, dtype)
            x_blur = F.conv2d(x, k2d, padding=1, groups=3)
            x = x * (1.0 - p["blur_alpha"]) + x_blur * p["blur_alpha"]

        # Localized 2D Gaussian specular highlight glare blobs
        if self.glare_prob > 0.0:
            cy = p["glare_cy"] + (torch.rand_like(p["glare_cy"]) * 2.0 - 1.0) * 0.02
            cx = p["glare_cx"] + (torch.rand_like(p["glare_cx"]) * 2.0 - 1.0) * 0.02
            blob = torch.exp(-((ys - cy) ** 2 + (xs - cx) ** 2) / (2.0 * p["glare_sigma"].pow(2)))
            x = x + p["glare_amp"] * blob

        if self.noise_std > 0.0:
            x = x + torch.randn_like(x) * self.noise_std

        # Random small black dropout holes on foreground (simulating residual D405 stereo depth==0 holes)
        if self.hole_prob > 0.0 and self.max_holes > 0:
            H_cnt = self.max_holes
            active_h = (torch.rand(B, H_cnt, 1, 1, device=dev) < (self.hole_prob / H_cnt))
            cy_h = torch.rand(B, H_cnt, 1, 1, device=dev, dtype=dtype) * 1.1 - 0.55
            cx_h = torch.rand(B, H_cnt, 1, 1, device=dev, dtype=dtype) * 1.1 - 0.55
            rlo, rhi = self.hole_radius
            rad_h = rlo + torch.rand(B, H_cnt, 1, 1, device=dev, dtype=dtype) * (rhi - rlo)
            asp_h = 0.6 + torch.rand(B, H_cnt, 1, 1, device=dev, dtype=dtype) * 0.8
            dist2 = ((ys - cy_h) / rad_h).pow(2) + ((xs - cx_h) / (rad_h * asp_h)).pow(2)
            in_hole = ((dist2 <= 1.0) & active_h).any(dim=1, keepdim=True)
            x = torch.where(in_hole, torch.zeros_like(x), x)

        x = x.clamp(0.0, 1.0)
        if has_bg_mask and self.bg_clutter_prob <= 0.0:
            x = x * fg_mask.to(dtype)
        return x


def apply_depth_foreground_mask(
    depth_b1hw: torch.Tensor,
    *,
    min_m: float = 0.04,
    max_m: float = 0.25,
    close_kernel: int = 5,
) -> torch.Tensor:
    """RealSense D405 depth foreground segmentation with zero-hole defense:
    1. Reject depth == 0 (invalid stereo / distant background) and invalid close range via > min_m (0.04m).
    2. Apply 5x5 morphological closing (dilation -> erosion) to fill small interior depth==0 holes
       caused by specular glare or dark rubber pads without expanding outer invalid zero regions.
    """
    raw = torch.isfinite(depth_b1hw) & (depth_b1hw > float(min_m)) & (depth_b1hw <= float(max_m))
    k = int(close_kernel)
    if k <= 1:
        return raw
    pad = k // 2
    m = raw.float()
    dilated = F.max_pool2d(m, kernel_size=k, stride=1, padding=pad)
    closed = -F.max_pool2d(-dilated, kernel_size=k, stride=1, padding=pad)
    return closed > 0.5


def read_d405_rgb_float(
    env: Any,
    cam_name: str = D405_CAMERA_NAME,
    *,
    out_hw: tuple[int, int] | None = None,
    depth_mask_min_m: float = 0.04,
    depth_mask_max_m: float = 0.25,
    depth_close_kernel: int = 5,
    slice_bounds: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Fetch (B, 3, H, W) float32 [0, 1] RGB tensor from MuJoCo/mjlab CameraSensor,
    applying metric depth background masking (min_m < d <= max_m + morphological closing).
    """
    sensor_data = env.scene[cam_name].data
    raw = sensor_data.rgb  # (N, H, W, 3)
    if slice_bounds is not None:
        raw = raw[slice_bounds[0] : slice_bounds[1]]
    if raw.dtype == torch.uint8:
        img = raw.permute(0, 3, 1, 2).float().div_(255.0)
    else:
        img = raw.permute(0, 3, 1, 2).float()
        if img.max() > 1.5:
            img = img.div(255.0)

    fg_mask: torch.Tensor | None = None
    depth = getattr(sensor_data, "depth", None)
    if depth_mask_max_m > 0.0 and depth is not None:
        d_sl = depth[slice_bounds[0] : slice_bounds[1]] if slice_bounds is not None else depth
        d_b1hw = d_sl.permute(0, 3, 1, 2).float()
        fg_mask = apply_depth_foreground_mask(
            d_b1hw,
            min_m=float(depth_mask_min_m),
            max_m=float(depth_mask_max_m),
            close_kernel=int(depth_close_kernel),
        )
        img = img * fg_mask.to(img.dtype)

    if out_hw is not None and (img.shape[-2], img.shape[-1]) != out_hw:
        img = F.interpolate(img, size=out_hw, mode="bilinear", align_corners=False)
        if fg_mask is not None:
            fg_rs = F.interpolate(fg_mask.float(), size=out_hw, mode="nearest") > 0.5
            img = img * fg_rs.to(img.dtype)
    return img.clamp_(0.0, 1.0)


# ---------------------------------------------------------------------------
# Replay Buffer (Strict Zero-Image Storage) & Bounded ProbeFeatureRing
# ---------------------------------------------------------------------------

class RGBReplayBuffer:
    """Episode-aware ring replay storing compact tensors ONLY:
    (s_rot6d, o_prop, z, g, a, r, done, xi, info). Rejects raw images (ndim >= 4).
    """

    def __init__(
        self,
        capacity: int,
        n_envs: int,
        d_state: int,
        d_prop: int,
        d_z: int,
        d_g: int,
        d_act: int,
        d_xi: int,
        d_info: int,
        n_rew: int,
        device: torch.device | str = "cuda",
        d_plant: int = 0,
        record_self_contact: bool = False,
    ):
        self.capacity = int(capacity)
        self.n_envs = int(n_envs)
        self.device = torch.device(device)
        self.d_plant = int(d_plant)
        self.record_self_contact = bool(record_self_contact)

        self.s = torch.zeros(self.capacity, self.n_envs, d_state, device=self.device, dtype=torch.float32)
        self.o_prop = torch.zeros(self.capacity, self.n_envs, d_prop, device=self.device, dtype=torch.float32)
        self.z = torch.zeros(self.capacity, self.n_envs, d_z, device=self.device, dtype=torch.float32)
        self.g = torch.zeros(self.capacity, self.n_envs, d_g, device=self.device, dtype=torch.float32)
        self.a = torch.zeros(self.capacity, self.n_envs, d_act, device=self.device, dtype=torch.float32)
        self.r = torch.zeros(self.capacity, self.n_envs, n_rew, device=self.device, dtype=torch.float32)
        self.done = torch.zeros(self.capacity, self.n_envs, device=self.device, dtype=torch.bool)
        self.drop = torch.zeros(self.capacity, self.n_envs, device=self.device, dtype=torch.bool)
        self.xi = torch.zeros(self.capacity, self.n_envs, d_xi, device=self.device, dtype=torch.float32)
        self.info = torch.zeros(self.capacity, self.n_envs, d_info, device=self.device, dtype=torch.float32)
        self.ep = torch.full((self.capacity, self.n_envs), -1, device=self.device, dtype=torch.long)
        self.plant = (
            torch.zeros(self.capacity, self.n_envs, self.d_plant, device=self.device, dtype=torch.float32)
            if self.d_plant > 0
            else None
        )
        self.self_contact = (
            torch.zeros(self.capacity, self.n_envs, device=self.device, dtype=torch.float32)
            if self.record_self_contact
            else None
        )

        # Compact terminal drop pool (up to 8192 transitions) storing pre-reset fall targets for 25% oversampling
        self.drop_cap = 8192
        self.drop_s = torch.zeros(self.drop_cap, d_state, device=self.device, dtype=torch.float32)
        self.drop_a = torch.zeros(self.drop_cap, d_act, device=self.device, dtype=torch.float32)
        self.drop_sn = torch.zeros(self.drop_cap, d_state, device=self.device, dtype=torch.float32)
        self.drop_xi = torch.zeros(self.drop_cap, d_xi, device=self.device, dtype=torch.float32)
        self.drop_sc = (
            torch.zeros(self.drop_cap, device=self.device, dtype=torch.float32) if self.record_self_contact else None
        )
        self.drop_head = 0
        self.drop_size = 0

        self._cur_ep = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.head = 0
        self.size = 0

    def add_step(
        self,
        *,
        s: torch.Tensor,
        o_prop: torch.Tensor,
        z: torch.Tensor,
        g: torch.Tensor,
        a: torch.Tensor,
        r: torch.Tensor,
        done: torch.Tensor,
        xi: torch.Tensor,
        info: torch.Tensor,
        s_next: torch.Tensor | None = None,
        drop: torch.Tensor | None = None,
        plant: torch.Tensor | None = None,
        self_contact: torch.Tensor | None = None,
        **forbidden_kwargs: Any,
    ) -> None:
        if forbidden_kwargs:
            raise ValueError(f"Replay buffer refuses extra fields (no raw image storage): {list(forbidden_kwargs)}")
        checks = [("s", s), ("o_prop", o_prop), ("z", z), ("g", g), ("a", a), ("r", r), ("xi", xi), ("info", info)]
        if plant is not None:
            checks.append(("plant", plant))
        if s_next is not None:
            checks.append(("s_next", s_next))
        for name, val in checks:
            if val.ndim >= 3:
                raise ValueError(f"Replay field {name!r} has ndim={val.ndim} >= 3; raw images/feature maps forbidden")

        idx = self.head
        self.s[idx] = s
        self.o_prop[idx] = o_prop
        self.z[idx] = z.detach()
        self.g[idx] = g
        self.a[idx] = a
        self.r[idx] = r
        done_b = done.bool()
        drop_b = done_b if drop is None else drop.bool()
        self.done[idx] = done_b
        self.drop[idx] = drop_b
        self.xi[idx] = xi
        self.info[idx] = info
        if self.plant is not None and plant is not None:
            self.plant[idx] = plant
        if self.self_contact is not None and self_contact is not None:
            self.self_contact[idx] = self_contact
        self.ep[idx] = self._cur_ep

        if drop_b.any():
            d_idx = drop_b.nonzero(as_tuple=False).squeeze(-1)
            k_d = int(d_idx.numel())
            sn_src = s_next[d_idx] if s_next is not None else s[d_idx]
            s_src = s[d_idx]
            a_src = a[d_idx]
            xi_src = xi[d_idx]
            sc_src = self_contact[d_idx] if (self.drop_sc is not None and self_contact is not None) else None
            if k_d >= self.drop_cap:
                self.drop_s[:] = s_src[-self.drop_cap :]
                self.drop_a[:] = a_src[-self.drop_cap :]
                self.drop_sn[:] = sn_src[-self.drop_cap :]
                self.drop_xi[:] = xi_src[-self.drop_cap :]
                if sc_src is not None:
                    self.drop_sc[:] = sc_src[-self.drop_cap :]
                self.drop_head = 0
                self.drop_size = self.drop_cap
            else:
                end = self.drop_head + k_d
                if end <= self.drop_cap:
                    sl_d = slice(self.drop_head, end)
                    self.drop_s[sl_d] = s_src
                    self.drop_a[sl_d] = a_src
                    self.drop_sn[sl_d] = sn_src
                    self.drop_xi[sl_d] = xi_src
                    if sc_src is not None:
                        self.drop_sc[sl_d] = sc_src
                else:
                    first = self.drop_cap - self.drop_head
                    self.drop_s[self.drop_head :] = s_src[:first]
                    self.drop_a[self.drop_head :] = a_src[:first]
                    self.drop_sn[self.drop_head :] = sn_src[:first]
                    self.drop_xi[self.drop_head :] = xi_src[:first]
                    rem = k_d - first
                    self.drop_s[:rem] = s_src[first:]
                    self.drop_a[:rem] = a_src[first:]
                    self.drop_sn[:rem] = sn_src[first:]
                    self.drop_xi[:rem] = xi_src[first:]
                    if sc_src is not None:
                        self.drop_sc[self.drop_head :] = sc_src[:first]
                        self.drop_sc[:rem] = sc_src[first:]
                self.drop_head = end % self.drop_cap
                self.drop_size = min(self.drop_size + k_d, self.drop_cap)

        # Advance episode ID on environments that terminated after recording this step.
        if done_b.any():
            self._cur_ep = self._cur_ep + done_b.long()

        self.head = (self.head + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _oldest_t(self) -> int:
        return 0 if self.size < self.capacity else self.head

    def _valid_window_mask(self, horizon: int, history_len: int = 1) -> torch.Tensor:
        """Boolean mask over valid logical start offsets `tau` in [history_len - 1, size - horizon - 1]."""
        need_back = history_len - 1
        if self.size <= horizon + need_back:
            return torch.zeros(0, self.n_envs, device=self.device, dtype=torch.bool)
        oldest = self._oldest_t()
        n_valid_pos = self.size - horizon - need_back
        taus = torch.arange(need_back, need_back + n_valid_pos, device=self.device)
        t_start = (oldest + taus) % self.capacity
        ep_start = self.ep[t_start]
        valid = ep_start >= 0
        # Ensure all history frames [t - (L - 1), ..., t] share the exact same episode ID.
        for b in range(1, need_back + 1):
            t_b = (oldest + taus - b) % self.capacity
            valid = valid & (self.ep[t_b] == ep_start)
        # Ensure steps t..t+horizon-1 are non-terminal before reaching t+horizon.
        # (Terminal step t+horizon itself MAY be done=True so WM/termination head learns transitions!)
        for f in range(horizon):
            t_f = (oldest + taus + f) % self.capacity
            valid = valid & (self.ep[t_f] == ep_start) & (~self.done[t_f])
        t_end = (oldest + taus + horizon) % self.capacity
        valid = valid & (self.ep[t_end] == ep_start)
        return valid

    def can_sample(self, horizon: int, history_len: int = 1) -> bool:
        return bool(self._valid_window_mask(horizon, history_len).any().item())

    @torch.no_grad()
    def sample_windows(
        self,
        batch_size: int,
        horizon: int,
        history_len: int = 1,
    ) -> dict[str, torch.Tensor]:
        mask = self._valid_window_mask(horizon, history_len)
        coords = mask.nonzero(as_tuple=False)
        if coords.numel() == 0:
            raise RuntimeError(f"No valid replay windows yet (size={self.size}, horizon={horizon}, L={history_len})")
        pick = torch.randint(0, coords.shape[0], (batch_size,), device=self.device)
        chosen = coords[pick]
        need_back = history_len - 1
        oldest = self._oldest_t()
        tau = chosen[:, 0] + need_back
        env_idx = chosen[:, 1]

        t_fut = (oldest + tau.unsqueeze(1) + torch.arange(horizon + 1, device=self.device).unsqueeze(0)) % self.capacity
        e_fut = env_idx.unsqueeze(1).expand(-1, horizon + 1)

        hist_offsets = torch.arange(-need_back, 1, device=self.device).unsqueeze(0)
        t_hist = (oldest + tau.unsqueeze(1) + hist_offsets) % self.capacity
        e_hist = env_idx.unsqueeze(1).expand(-1, history_len)

        if history_len >= 2:
            prev_a = self.a[(oldest + tau - 1) % self.capacity, env_idx]
        else:
            prev_a = torch.zeros_like(self.a[t_fut[:, 0], env_idx])

        out = {
            "s_seq": self.s[t_fut, e_fut],                  # (B, H+1, 78)
            "o_prop_seq": self.o_prop[t_fut, e_fut],        # (B, H+1, 42)
            "z_seq": self.z[t_fut, e_fut],                  # (B, H+1, d_z)
            "g_seq": self.g[t_fut, e_fut],                  # (B, H+1, 6)
            "a_seq": self.a[t_fut[:, :-1], e_fut[:, :-1]],  # (B, H, 21)
            "prev_a": prev_a,                               # (B, 21)
            "r_seq": self.r[t_fut[:, :-1], e_fut[:, :-1]],  # (B, H, n_rew)
            "done_seq": self.done[t_fut, e_fut],            # (B, H+1)
            "xi": self.xi[t_fut[:, 0], env_idx],            # (B, d_xi)
            "info_seq": self.info[t_fut, e_fut],            # (B, H+1, d_info)
            "o_prop_hist": self.o_prop[t_hist, e_hist],     # (B, L, 42)
            "z_hist": self.z[t_hist, e_hist],               # (B, L, d_z)
        }
        if self.plant is not None:
            out["plant"] = self.plant[t_fut[:, 0], env_idx]
        if self.self_contact is not None:
            out["self_contact_seq"] = self.self_contact[t_fut[:, :-1], e_fut[:, :-1]]
        return out

    @torch.no_grad()
    def sample_transition_batch(self, batch_size: int, term_frac: float = 0.25) -> dict[str, torch.Tensor]:
        """Sample single-step transitions (s, a, s_next, xi, drop, [self_contact]) with up to
        `term_frac` (default 25%) oversampled from exact pre-reset fall drops in `drop_ring`.
        """
        n_drop = min(self.drop_size, max(0, int(round(batch_size * float(term_frac)))))
        n_reg = batch_size - n_drop
        reg = self.sample_windows(n_reg, horizon=1, history_len=1)
        s_reg = reg["s_seq"][:, 0]
        sn_reg = reg["s_seq"][:, 1]
        a_reg = reg["a_seq"][:, 0]
        xi_reg = reg["xi"]
        d_reg = torch.zeros(n_reg, device=self.device, dtype=torch.float32)
        if n_drop > 0:
            pick = torch.randint(0, self.drop_size, (n_drop,), device=self.device)
            out = {
                "s": torch.cat((s_reg, self.drop_s[pick]), dim=0),
                "a": torch.cat((a_reg, self.drop_a[pick]), dim=0),
                "s_next": torch.cat((sn_reg, self.drop_sn[pick]), dim=0),
                "xi": torch.cat((xi_reg, self.drop_xi[pick]), dim=0),
                "drop": torch.cat((d_reg, torch.ones(n_drop, device=self.device, dtype=torch.float32)), dim=0),
            }
            if self.self_contact is not None and self.drop_sc is not None:
                sc_reg = reg["self_contact_seq"][:, 0]
                out["self_contact"] = torch.cat((sc_reg, self.drop_sc[pick]), dim=0)
            return out
        out = {"s": s_reg, "a": a_reg, "s_next": sn_reg, "xi": xi_reg, "drop": d_reg}
        if self.self_contact is not None:
            out["self_contact"] = reg["self_contact_seq"][:, 0]
        return out


class ProbeFeatureRing:
    """Optional fp16 pre-head spatial feature ring for updating proj_head via L_probe.
    Strictly caps total GPU memory allocation <= max_vram_gb (<= 4.0 GB).
    """

    def __init__(
        self,
        feat_shape: tuple[int, int, int],
        gt_dim: int = 9,
        max_capacity: int = 8192,
        max_vram_gb: float = 3.5,
        device: torch.device | str = "cuda",
    ):
        C, Hf, Wf = feat_shape
        bytes_per_sample = C * Hf * Wf * 2 + gt_dim * 4  # fp16 fmap + fp32 gt pose
        hard_cap_bytes = min(float(max_vram_gb), 4.0) * (1024 ** 3)
        allowed = max(64, int(hard_cap_bytes // max(bytes_per_sample, 1)))
        self.capacity = min(int(max_capacity), allowed)
        self.device = torch.device(device)
        self.vram_bytes = self.capacity * bytes_per_sample
        self.f_map = torch.zeros((self.capacity, C, Hf, Wf), device=self.device, dtype=torch.float16)
        self.gt_pose = torch.zeros((self.capacity, gt_dim), device=self.device, dtype=torch.float32)
        self.head = 0
        self.size = 0

    @torch.no_grad()
    def add_batch(self, f_map_batch: torch.Tensor, gt_pose_batch: torch.Tensor) -> None:
        N = f_map_batch.shape[0]
        if N <= 0:
            return
        src_f = f_map_batch.detach().to(device=self.device, dtype=torch.float16)
        src_g = gt_pose_batch.detach().to(device=self.device, dtype=torch.float32)
        if N >= self.capacity:
            self.f_map[:] = src_f[-self.capacity :]
            self.gt_pose[:] = src_g[-self.capacity :]
            self.head = 0
            self.size = self.capacity
            return
        end = self.head + N
        if end <= self.capacity:
            self.f_map[self.head : end] = src_f
            self.gt_pose[self.head : end] = src_g
        else:
            first = self.capacity - self.head
            self.f_map[self.head :] = src_f[:first]
            self.gt_pose[self.head :] = src_g[:first]
            rem = N - first
            self.f_map[:rem] = src_f[first:]
            self.gt_pose[:rem] = src_g[first:]
        self.head = end % self.capacity
        self.size = min(self.size + N, self.capacity)

    @torch.no_grad()
    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.size <= 0:
            raise RuntimeError("ProbeFeatureRing is empty")
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.f_map[idx].float(), self.gt_pose[idx]


# ---------------------------------------------------------------------------
# 78D Continuous SO(3) Physics World Model (f_omega) & Smooth State Loss
# ---------------------------------------------------------------------------

class SO3WorldModel(nn.Module):
    """Physics backbone f_omega operating strictly on continuous 78D rot6d state
    with semi-implicit velocity integration, cmd_next - q features, per-output o_sd scaling,
    and zero-initialized final residual layer (parity with proven WorldModel).
    """

    def __init__(self, nj: int, dc: int, hidden: tuple[int, ...] = (1024, 1024, 1024),
                 term_hidden: tuple[int, ...] = (256, 256), dt: float = 0.05,
                 film_cond: bool = False):
        super().__init__()
        self.sl = state_slices_rot6d(nj)
        self.nj = int(nj)
        self.dc = int(dc)
        self.dt = float(dt)
        self.film_cond = bool(film_cond)
        self.in_dim = 4 * self.nj + 15 + self.dc   # q, qd, cmd_next-q, cmd_prev-q, p, rot6d, ov, ow, xi
        self.out_dim = 2 * self.nj + 12            # o_qd, o_qc, o_v, o_pc, o_w, o_rc
        self.term_dim = (2 * self.nj + 15 + self.dc) if self.film_cond else (2 * self.nj + 15)
        if self.film_cond:
            w = int(hidden[0])
            n_blocks = max(2, len(hidden))
            self.net = None
            self.in_proj = nn.Sequential(nn.Linear(self.in_dim, w), nn.LayerNorm(w), nn.SiLU())
            self.ctx_enc = nn.Sequential(
                nn.Linear(self.dc, 256),
                nn.LayerNorm(256),
                nn.SiLU(),
                nn.Linear(256, 256),
                nn.SiLU(),
            )
            self.res_norms = nn.ModuleList([nn.LayerNorm(w) for _ in range(n_blocks)])
            self.res_blocks = nn.ModuleList(
                [nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w)) for _ in range(n_blocks)]
            )
            self.film_heads = nn.ModuleList([nn.Linear(256, 2 * w) for _ in range(n_blocks)])
            for fh in self.film_heads:
                nn.init.zeros_(fh.weight)
                nn.init.zeros_(fh.bias)
            self.out_norm = nn.LayerNorm(w)
            self.out_head = nn.Linear(w, self.out_dim)
            nn.init.zeros_(self.out_head.weight)
            nn.init.zeros_(self.out_head.bias)
        else:
            self.net = mlp(self.in_dim, hidden, self.out_dim, layer_norm=True)
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        self.term_net = mlp(self.term_dim, term_hidden, 1, layer_norm=True)
        self.contact_angular_residual = None

        self.register_buffer("x_mu", torch.zeros(self.in_dim))
        self.register_buffer("x_sd", torch.ones(self.in_dim))
        self.register_buffer("t_mu", torch.zeros(self.term_dim))
        self.register_buffer("t_sd", torch.ones(self.term_dim))
        default_o_sd = torch.tensor(
            [0.2] * self.nj + [0.01] * self.nj + [0.02] * 3 + [0.001] * 3 + [0.5] * 3 + [0.015] * 3,
            dtype=torch.float32,
        )
        self.register_buffer("o_sd", default_o_sd)

    def _feat(self, s: torch.Tensor, cmd_next: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        sl = self.sl
        q = s[..., sl.jq]
        return torch.cat(
            (q, s[..., sl.jv], cmd_next - q, s[..., sl.cmd] - q,
             s[..., sl.oq], s[..., sl.or6], s[..., sl.ov], s[..., sl.ow], xi),
            dim=-1,
        )

    def _forward_dynamics(self, x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        if not self.film_cond:
            return self.net(x)
        h = self.in_proj(x)
        c = self.ctx_enc(xi)
        for ln, blk, fh in zip(self.res_norms, self.res_blocks, self.film_heads):
            gamma, beta = fh(c).chunk(2, dim=-1)
            h = h + blk(ln(h) * (1.0 + 0.5 * torch.tanh(gamma)) + beta)
        return self.out_head(self.out_norm(h))

    def _term_feat(self, s: torch.Tensor, xi: torch.Tensor | None = None) -> torch.Tensor:
        sl = self.sl
        base = torch.cat(
            (s[..., sl.jq], s[..., sl.jv], s[..., sl.oq], s[..., sl.or6], s[..., sl.ov], s[..., sl.ow]),
            dim=-1,
        )
        if not self.film_cond:
            return base
        xi_use = xi if xi is not None else torch.zeros(*s.shape[:-1], self.dc, device=s.device, dtype=s.dtype)
        return torch.cat((base, xi_use), dim=-1)

    def term_logit(self, s_next: torch.Tensor, xi: torch.Tensor | None = None) -> torch.Tensor:
        return self.term_net((self._term_feat(s_next, xi) - self.t_mu) / self.t_sd).squeeze(-1)

    @torch.no_grad()
    def fit_stats(self, s: torch.Tensor, cmd_next: torch.Tensor, xi: torch.Tensor, s_next: torch.Tensor) -> None:
        sl, dt = self.sl, self.dt
        x = self._feat(s, cmd_next, xi)
        self.x_mu.copy_(x.mean(0))
        self.x_sd.copy_(x.std(0).clamp_min(1e-4))
        tf = self._term_feat(s_next, xi)
        self.t_mu.copy_(tf.mean(0))
        self.t_sd.copy_(tf.std(0).clamp_min(1e-4))

        s_f = s.reshape(-1, sl.dim)
        sn_f = s_next.reshape(-1, sl.dim)
        R_prev = rot6d_to_matrix(s_f[..., sl.or6])
        R_next = rot6d_to_matrix(sn_f[..., sl.or6])
        rv_step = quat_log(matrix_to_quat(R_next @ R_prev.transpose(-2, -1)))
        dp_step = sn_f[..., sl.oq] - s_f[..., sl.oq]
        inlier = (rv_step.norm(dim=-1) < 0.18) & (dp_step.norm(dim=-1) < 0.012)
        if int(inlier.sum().item()) >= 256:
            s_use, sn_use, rv_use = s_f[inlier], sn_f[inlier], rv_step[inlier]
        else:
            s_use, sn_use, rv_use = s_f, sn_f, rv_step

        d_qd = sn_use[..., sl.jv] - s_use[..., sl.jv]
        d_qc = sn_use[..., sl.jq] - s_use[..., sl.jq] - dt * sn_use[..., sl.jv]
        d_v = sn_use[..., sl.ov] - s_use[..., sl.ov]
        d_pc = sn_use[..., sl.oq] - s_use[..., sl.oq] - dt * sn_use[..., sl.ov]
        d_w = sn_use[..., sl.ow] - s_use[..., sl.ow]
        d_rc = rv_use - dt * sn_use[..., sl.ow]

        rms = lambda d: d.pow(2).mean(0).sqrt().clamp_min(1e-6)
        sd = torch.cat((
            rms(d_qd),
            rms(d_qc),
            rms(d_v).mean().clamp_max(0.030).expand(3),
            rms(d_pc).mean().clamp_max(0.0012).expand(3),
            rms(d_w).mean().clamp_max(0.65).expand(3),
            rms(d_rc).mean().clamp_max(0.022).expand(3),
        ))
        self.o_sd.copy_(sd)

    def step(
        self,
        s: torch.Tensor,
        act: torch.Tensor,
        xi: torch.Tensor,
        cmap: CommandMap,
        bias: torch.Tensor | None = None,
        *,
        return_contact_transition: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sl, dt, nj = self.sl, self.dt, self.nj
        q_obs = s[..., sl.jq] if bias is None else (s[..., sl.jq] + bias)
        cmd_next = cmap(s[..., sl.cmd], act, q_obs)
        x = (self._feat(s, cmd_next, xi) - self.x_mu) / self.x_sd
        o = self._forward_dynamics(x, xi) * self.o_sd

        o_qd = o[..., :nj]
        o_qc = o[..., nj : 2 * nj]
        o_v = o[..., 2 * nj : 2 * nj + 3]
        o_pc = o[..., 2 * nj + 3 : 2 * nj + 6]
        o_w = o[..., 2 * nj + 6 : 2 * nj + 9]
        o_rc = o[..., 2 * nj + 9 : 2 * nj + 12]

        qd_next = s[..., sl.jv] + o_qd
        q_next = s[..., sl.jq] + dt * qd_next + o_qc
        ov_next = s[..., sl.ov] + o_v
        p_next = s[..., sl.oq] + dt * ov_next + o_pc
        R_prev = rot6d_to_matrix(s[..., sl.or6])
        contact = self.contact_angular_residual
        transition = None
        if return_contact_transition and (contact is None or contact.contact_transition is None):
            raise ValueError('The world model has no contact-transition head')
        if contact is not None:
            if contact.motion_delta:
                # Use the same state and holding command for both evaluations.
                # The correction can respond only via the predicted finger motion.
                hold_cmd = cmap(s[..., sl.cmd], torch.zeros_like(act), q_obs)
                hold_x = (self._feat(s, hold_cmd, xi) - self.x_mu) / self.x_sd
                hold_motion = self._forward_dynamics(hold_x, xi)[..., :2 * nj] * self.o_sd[:2 * nj]
                hold_qd, hold_qc = hold_motion.split(nj, dim=-1)
                hold_q = s[..., sl.jq] + dt * (s[..., sl.jv] + hold_qd) + hold_qc
                extra = (contact(s, q_next, R_prev, xi, hold_x)
                         - contact(s, hold_q, R_prev, xi, hold_x))
            elif return_contact_transition:
                extra, transition = contact(s, q_next, R_prev, xi, x, return_transition=True)
            else:
                extra = contact(s, q_next, R_prev, xi, x)
            o_w = o_w + extra * self.o_sd[2 * nj + 6 : 2 * nj + 9]
        ow_next = s[..., sl.ow] + o_w
        R_next = so3_exp(dt * ow_next + o_rc) @ R_prev
        r6_next = matrix_to_rot6d(R_next)

        s_next = torch.cat((q_next, qd_next, cmd_next, p_next, r6_next, ov_next, ow_next), dim=-1)
        termination = self.term_logit(s_next, xi)
        if transition is not None:
            return s_next, termination, transition
        return s_next, termination


class SO3StateError(nn.Module):
    """Per-dimension squared error scaled by exact 1-step transition RMS + chordal SO(3) error."""

    def __init__(self, nj: int = 21):
        super().__init__()
        self.sl = state_slices_rot6d(nj)
        self.register_buffer("sq", torch.full((nj,), 0.02))
        self.register_buffer("sqd", torch.full((nj,), 0.25))
        self.register_buffer("sp", torch.tensor(0.001))
        self.register_buffer("sv", torch.tensor(0.02))
        self.register_buffer("sw", torch.tensor(0.5))
        self.register_buffer("sr", torch.tensor(0.02))

    @torch.no_grad()
    def fit(self, s: torch.Tensor, s_next: torch.Tensor) -> None:
        sl = self.sl
        s_f = s.reshape(-1, sl.dim)
        sn_f = s_next.reshape(-1, sl.dim)
        R_prev = rot6d_to_matrix(s_f[..., sl.or6])
        R_next = rot6d_to_matrix(sn_f[..., sl.or6])
        rv = quat_log(matrix_to_quat(R_next @ R_prev.transpose(-2, -1)))
        dp = sn_f[..., sl.oq] - s_f[..., sl.oq]
        inlier = (rv.norm(dim=-1) < 0.18) & (dp.norm(dim=-1) < 0.012)
        if int(inlier.sum().item()) >= 256:
            s_in, sn_in, rv_in, dp_in = s_f[inlier], sn_f[inlier], rv[inlier], dp[inlier]
        else:
            s_in, sn_in, rv_in, dp_in = s_f, sn_f, rv, dp

        r = lambda d: d.pow(2).mean().sqrt().clamp_min(1e-6)
        self.sq.copy_((sn_in[..., sl.jq] - s_in[..., sl.jq]).pow(2).mean(0).sqrt().clamp_min(1e-5))
        self.sqd.copy_((sn_in[..., sl.jv] - s_in[..., sl.jv]).pow(2).mean(0).sqrt().clamp_min(1e-4))
        self.sp.copy_(r(dp_in).clamp(1e-5, 0.0018))
        self.sv.copy_(r(sn_in[..., sl.ov] - s_in[..., sl.ov]).clamp(1e-4, 0.030))
        self.sw.copy_(r(sn_in[..., sl.ow] - s_in[..., sl.ow]).clamp(1e-3, 0.65))
        self.sr.copy_(r(rv_in).clamp(1e-4, 0.025))

    @torch.no_grad()
    def adapt(self, s_seq: torch.Tensor) -> None:
        if s_seq.ndim >= 2 and s_seq.shape[-2] >= 2:
            self.fit(s_seq[..., :-1, :].reshape(-1, self.sl.dim), s_seq[..., 1:, :].reshape(-1, self.sl.dim))

    def forward(self, s_hat: torch.Tensor, s_gt: torch.Tensor) -> torch.Tensor:
        sl = self.sl
        e = ((s_hat[..., sl.jq] - s_gt[..., sl.jq]) / self.sq).pow(2).sum(-1)
        e = e + ((s_hat[..., sl.jv] - s_gt[..., sl.jv]) / self.sqd).pow(2).sum(-1)
        e = e + ((s_hat[..., sl.oq] - s_gt[..., sl.oq]) / self.sp).pow(2).sum(-1)
        e = e + ((s_hat[..., sl.ov] - s_gt[..., sl.ov]) / self.sv).pow(2).sum(-1)
        e = e + ((s_hat[..., sl.ow] - s_gt[..., sl.ow]) / self.sw).pow(2).sum(-1)
        R_hat = rot6d_to_matrix(s_hat[..., sl.or6])
        R_gt = rot6d_to_matrix(s_gt[..., sl.or6])
        e_rot = 0.5 * (R_hat - R_gt).pow(2).sum(dim=(-2, -1)) / (self.sr * self.sr)
        return (e + e_rot).mean()


# ---------------------------------------------------------------------------
# SO(3) Task Reward, Goals, and Privileged Critic Features (wrapping so3_task)
# ---------------------------------------------------------------------------

REW_NAMES = (
    "rot_progress",
    "rot_align",
    "alive_bonus",
    "goal_reach",
    "ortho_spin",
    "pos_drift",
    "object_linvel_penalty",
    "pose_diff_penalty",
    "torque_work",
    "object_fallen",
    "action_rate",
)
TORQUE_WORK_IDX = REW_NAMES.index("torque_work")


class SO3RGBTask:
    """Thin wrapper over proven SO3Task supporting 78D rot6d state & 6D rot6d goal g_t."""

    def __init__(self, base_task: so3_task.SO3Task):
        self.base = base_task
        self.nj = base_task.nj
        self.sl = state_slices_rot6d(self.nj)
        self.dt = base_task.dt
        self.info_dim = base_task.info_dim  # nj + 8 = 29
        self.n_rew = len(REW_NAMES)

    def anchor(self, s_rot6d: torch.Tensor, goal_q: torch.Tensor | None = None, hold: torch.Tensor | None = None) -> torch.Tensor:
        """Build info tensor [q_reset(nj), anchor_world_pos(3), q_goal_palm(4), goal_hold(1)] (29D)."""
        s_76 = state_rot6d_to_quat(s_rot6d, nj=self.nj)
        anchor_pos = self.base.so3_anchor(s_76)
        if goal_q is None:
            goal_q = so3_task.normalize_quat(s_76[..., self.base.S["quat"]])
        else:
            goal_q = so3_task.normalize_quat(goal_q)
        hold_col = torch.zeros(s_rot6d.shape[:-1] + (1,), device=s_rot6d.device, dtype=s_rot6d.dtype) if hold is None else hold.unsqueeze(-1)
        return torch.cat((s_rot6d[..., : self.nj], anchor_pos, goal_q, hold_col), dim=-1)

    def goal_rot6d(self, goal_quat: torch.Tensor) -> torch.Tensor:
        """Convert (..., 4) wxyz goal quaternion -> continuous 6D goal g_t (..., 6)."""
        return matrix_to_rot6d(quat_to_matrix(goal_quat))

    def critic_features(
        self,
        s_rot6d: torch.Tensor,
        info: torch.Tensor,
        g_rot6d: torch.Tensor,
        hold: torch.Tensor,
        xi: torch.Tensor | None,
    ) -> torch.Tensor:
        """Privileged Critic V_psi input wrapping base SO3Task.so3_critic_features."""
        s_76 = state_rot6d_to_quat(s_rot6d, nj=self.nj)
        goal_q = matrix_to_quat(rot6d_to_matrix(g_rot6d))
        return self.base.so3_critic_features(s_76, info, goal_q, hold, xi)

    def critic_dim(self, dc: int) -> int:
        # base.so3_critic_features produces 3*nj + 56 + dc (= 119 + dc for nj=21)
        return 3 * self.nj + 56 + dc

    def step_reward_terms(
        self,
        s_prev_r6: torch.Tensor,
        s_next_r6: torch.Tensor,
        info: torch.Tensor,
        g_rot6d: torch.Tensor,
        hold: torch.Tensor,
        plant: torch.Tensor,
        *,
        act_cur: torch.Tensor,
        act_prev: torch.Tensor,
        encoder_bias: torch.Tensor | None = None,
        penalty_scale: float = 1.0,
        extra_aux_rate: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (reward_vec (B, 11), next_hold (B,), completed (B,), err_next (B,))."""
        s_prev_76 = state_rot6d_to_quat(s_prev_r6, nj=self.nj)
        s_next_76 = state_rot6d_to_quat(s_next_r6, nj=self.nj)
        q_goal = matrix_to_quat(rot6d_to_matrix(g_rot6d))
        aux_rate = self.base.torque_work_rate_with_bias(
            s_next_76, s_next_76[..., self.base.S["cmd"]], plant, encoder_bias=encoder_bias
        )
        if extra_aux_rate is not None:
            aux_rate = aux_rate + extra_aux_rate
        terms, next_hold, completed, err_next = self.base.reward_rates(
            s_prev_76,
            s_next_76,
            info,
            q_goal,
            hold,
            aux_rate,
            a_cur=act_cur,
            a_prev=act_prev,
            penalty_scale=penalty_scale,
        )
        r_vec = torch.stack([terms.get(k, torch.zeros_like(err_next)) for k in REW_NAMES], dim=-1)
        return r_vec, next_hold, completed, err_next


# ---------------------------------------------------------------------------
# Hardware-Aligned Revo3 U21 Left + D405 RGB Environment Builder
# ---------------------------------------------------------------------------

DEFAULT_PLANT_ARCHIVE = Path("/home/shuyang/left_full36_20261117_1794911353047866200_complete_results.zip")
DEFAULT_PLANT_PARAM_DIR = Path("/home/shuyang/revo3_verify/left_full36_20261117_1794911353047866200/parameters")
DEFAULT_CALIBRATION = ROOT / "calibration_revo3_left_20261124_full_lock" / "calibration_report.json"
DEFAULT_CALIBRATION_MULTIBOOT = ROOT / "calibration_revo3_left_20261124_full_lock" / "multiboot_stats.json"
DEFAULT_VIS_BACKBONE_CKPT = (
    ROOT / "experiments" / "goaldex_so3" / "runs" / "v5_d405_encoder_rotation6d_24000_seed42_20261120" / "visual_encoder_latest.pt"
)


def validated_plant(path: Path, parameter_dir: Path, joints: tuple[str, ...]):
    """Load and SHA256-verify the Option B Revo3 Left actuator plant identification."""
    from hashlib import sha256
    from zipfile import ZipFile

    with ZipFile(path) as archive:
        files = json.loads(archive.read("package_manifest.json"))["files"]
        report = json.loads(archive.read("results/report.json"))
    parameters = (parameter_dir / "best_parameters.json").read_bytes()
    hand = (parameter_dir / "hand.json").read_bytes()
    digest = sha256(parameters.replace(b"\r\n", b"\n")).hexdigest()
    if (
        report["phase_count"] != 36
        or not report["all_simulations_contact_free"]
        or digest != report["parameters_lf_sha256"]
        or sha256(parameters).hexdigest() != files["parameters/best_parameters.json"]
        or sha256(hand).hexdigest() != files["parameters/hand.json"]
    ):
        raise ValueError("The plant files do not match the validated actuator identification archive.")
    order = tuple(name.replace("right_", "left_", 1) for name in json.loads(hand)["joint_names"])
    if order != joints:
        raise ValueError("The fitted actuator order differs from the policy order.")
    values = json.loads(parameters)
    fields = dict(
        kp="effective_kp_Nm_rad",
        kd="effective_kd_Nm_s_rad",
        armature="armature_kg_m2",
        friction="friction_Nm",
        viscous_damping="viscous_Nm_s_rad",
    )
    rows = zip(*(values[key] for key in fields.values()), strict=True)
    return {name: dict(zip(fields, row, strict=True)) for name, row in zip(order, rows, strict=True)}, digest


def build_so3_rgb_env(
    args: Any,
    out_dir: Path,
    stack: Any,
    *,
    device: str = "cuda:0",
    enable_self_contact: bool = False,
):
    """Instantiate ManagerBasedRlEnv + RslRlVecEnvWrapper with calibrated D405 RGB camera & DR."""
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

    dr_options = pure_yaw_dr_options(args)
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
        fixed_cube_side_mm=float(getattr(args, "cube_side_mm", 56.7)),
        pace_validation_plant=pace_plant,
        pure_yaw_dr=dr_options,
        hardware_calibration=hw_cal,
    )
    if not dr_options.get("dr_cube_mass_fraction"):
        configure_fixed_cube_mass(env_cfg, float(getattr(args, "cube_mass_g", 104.31)))
    configure_encoder_frame_lead(env_cfg)
    delta_max_rad = float(getattr(args, "delta_max_rad", 0.07))
    env_cfg.actions["joint_pos"].delta_min = -delta_max_rad
    env_cfg.actions["joint_pos"].delta_max = delta_max_rad
    if hw_cal is not None:
        configure_calibrated_zero_bias(
            env_cfg, hw_cal, ramp_offset_mean=bool(getattr(args, "calibration_ramp_mean", False))
        )
    apply_pure_yaw_dr(
        env_cfg,
        dr_options,
        cube_mass_g=float(getattr(args, "cube_mass_g", 104.31)),
        cube_side_mm=float(getattr(args, "cube_side_mm", 56.7)),
    )
    env_cfg.episode_length_s = float(getattr(args, "episode_seconds", 20.0))

    # Full SO(3): disable tilt termination while retaining position & drop terminations.
    if "cube_pose_deviation" in env_cfg.terminations:
        env_cfg.terminations["cube_pose_deviation"].params["max_tilt_error"] = 1e9
        env_cfg.terminations["cube_pose_deviation"].params["max_position_error"] = 0.08

    # Attach RealSense D405 RGB+Depth camera with calibrated fovy (~58 deg) & extrinsics DR (+/-3 mm, +/-2 deg).
    install_d405_rgb_camera(
        env_cfg,
        width=int(getattr(args, "img_width", D405_DEFAULT_WIDTH)),
        height=int(getattr(args, "img_height", D405_DEFAULT_HEIGHT)),
        fovy=float(getattr(args, "d405_fovy", D405_FOVY_DEG)),
        enable_depth=(float(getattr(args, "depth_mask_max_m", 0.25)) > 0.0),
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

    cube_entity = env_cfg.scene.entities.get("cube")
    if (
        cube_entity is not None
        and getattr(cube_entity, "spec_fn", None) is not None
        and DEFAULT_REAL_CUBE_OBJ.exists()
        and DEFAULT_REAL_CUBE_TEX.exists()
        and bool(getattr(args, "use_real_cube_mesh", True))
    ):
        _orig_cube_spec_fn = cube_entity.spec_fn
        _half_m = float(getattr(args, "cube_side_mm", 56.7)) * 0.5e-3
        _flip_v = bool(getattr(args, "real_cube_flip_v", True))

        def _real_cube_spec_fn(
            orig=_orig_cube_spec_fn,
            half=_half_m,
            fv=_flip_v,
        ) -> Any:
            cspec = orig()
            install_real_cube_visual_mesh(cspec, half_size=half, flip_v=fv)
            return cspec

        cube_entity.spec_fn = _real_cube_spec_fn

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

    with factory(device.startswith("cuda")):
        env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    stack.callback(env.close)
    wenv = RslRlVecEnvWrapper(env, clip_actions=1.0)
    L = R.layout(env)
    rec = env.recorder_manager.get_term("wm_terminal")
    rec.L = L
    zero_bias_scale = float(getattr(args, "zero_bias_start_scale", 0.35 if hw_cal is not None else 1.0))
    env._joint_zero_bias_scale = zero_bias_scale
    env._thumb_zero_bias_scale = zero_bias_scale
    wenv.reset()
    rec.clear()
    if int(args.envs) >= 8 and hasattr(env, "episode_length_buf") and hasattr(env, "max_episode_length"):
        env.episode_length_buf[:] = torch.randint(
            0, max(1, int(env.max_episode_length)), (int(args.envs),), device=device
        )
    return env, wenv, L, rec, hw_cal, plant_digest, ext_rand

