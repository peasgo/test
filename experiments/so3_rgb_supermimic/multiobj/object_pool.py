"""Convex object assets (24 train, 6 validation, 4 optional zero-shot test),
8 asymmetric multi-color UV atlas textures, exact SO(3) symmetry disambiguation,
and 12D privileged object shape/physics descriptors (`xi_obj`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import sys
from typing import Any

import mujoco
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

from so3_rgb_task import DEFAULT_REAL_CUBE_OBJ, DEFAULT_REAL_CUBE_TEX, _load_obj_verts_uvs_faces

OBJ_XI_DIM = 12  # [lx, ly, lz(3), mass(1), Ixx*1e4, Iyy*1e4, Izz*1e4(3), friction(1), sphericity, flatness, elongation, vol_cbrt(4)]

SYM_NONE = 0
SYM_D2 = 1
SYM_C4_Z = 2
SYM_CUBE_24 = 3
SYM_SO2_Z = 4

SYM_NAME_TO_ID = {
    "none": SYM_NONE,
    "d2": SYM_D2,
    "c4_z": SYM_C4_Z,
    "cube_24": SYM_CUBE_24,
    "so2_z": SYM_SO2_Z,
}

# Bounding limits ensuring safe graspability inside Revo3 U21 Left palm
_TARGET_DENSITY_KG_M3 = 572.0  # matches ~104.31g for 56.7mm^3 cube (0.0567^3 * 572 = 0.1042 kg)
DEFAULT_ATLAS_SEED = 1234
UNSEEN_ATLAS_SEED = 671903


@dataclass(frozen=True)
class ObjectSpec:
    obj_id: int
    name: str
    family: str
    split: str  # "train", "ood", or "unseen"
    sym_group: str
    verts: np.ndarray        # (V, 3) float32
    faces_v: np.ndarray      # (F, 3) int32
    uvs: np.ndarray          # (U, 2) float32
    faces_vt: np.ndarray     # (F, 3) int32
    bbox_lwh: tuple[float, float, float]
    rbound: float
    aabb_center: tuple[float, float, float]
    aabb_half: tuple[float, float, float]
    mass_kg: float
    inertia_diag: tuple[float, float, float]
    shape_feats: tuple[float, float, float, float]  # sphericity, flatness, elongation, vol_cbrt


# ---------------------------------------------------------------------------
# Convex Geometry Builders + Triplanar 6-Cell UV Projection
# ---------------------------------------------------------------------------

def _hull_from_points(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute closed outward-oriented triangle mesh for convex point set via scipy ConvexHull
    (or pure analytic fallback if needed).
    """
    from scipy.spatial import ConvexHull

    pts_f64 = np.asarray(pts, dtype=np.float64)
    hull = ConvexHull(pts_f64)
    # Remap to hull vertices only & center at bounding-box / vertex centroid
    used_idx = np.unique(hull.simplices.ravel())
    remap = np.full(len(pts_f64), -1, dtype=np.int32)
    remap[used_idx] = np.arange(len(used_idx), dtype=np.int32)
    verts = pts_f64[used_idx].copy()
    center = verts.mean(axis=0)
    verts -= center
    faces = remap[hull.simplices].astype(np.int32)

    # Ensure strictly outward CCW winding relative to centroid (0, 0, 0)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    face_centers = (v0 + v1 + v2) / 3.0
    flip = (normals * face_centers).sum(axis=-1) < 0.0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    return verts.astype(np.float32), faces


def _assign_triplanar_uvs(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Assign 2x3 cell UV atlas coordinates per face by dominant outward normal (+X,-X,+Y,-Y,+Z,-Z)."""
    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    vmin = v.min(axis=0)
    vmax = v.max(axis=0)
    span = np.maximum(vmax - vmin, 1e-4)
    vn = (v - vmin) / span  # normalized [0, 1]^3

    # Cell grid (col in 0..2, row in 0..1): 6 distinct face regions
    # Cell 0: +X -> (0,0), 1: -X -> (1,0), 2: +Y -> (2,0), 3: -Y -> (0,1), 4: +Z -> (1,1), 5: -Z -> (2,1)
    cell_axes = (
        (1, 2, 0, 0),  # +X: (y, z)
        (1, 2, 1, 0),  # -X: (y, z)
        (0, 2, 2, 0),  # +Y: (x, z)
        (0, 2, 0, 1),  # -Y: (x, z)
        (0, 1, 1, 1),  # +Z: (x, y)
        (0, 1, 2, 1),  # -Z: (x, y)
    )

    uv_list: list[np.ndarray] = []
    faces_vt = np.arange(len(f) * 3, dtype=np.int32).reshape(len(f), 3)
    for idx in range(len(f)):
        i0, i1, i2 = f[idx]
        n = np.cross(v[i1] - v[i0], v[i2] - v[i0])
        ax = int(np.argmax(np.abs(n)))
        cell = 2 * ax + (0 if n[ax] >= 0.0 else 1)
        a_u, a_v, col, row = cell_axes[cell]
        for vi in (i0, i1, i2):
            u_loc = 0.08 + 0.84 * float(vn[vi, a_u])
            v_loc = 0.08 + 0.84 * float(vn[vi, a_v])
            u_tex = (col + u_loc) / 3.0
            v_tex = (row + v_loc) / 2.0
            uv_list.append([u_tex, v_tex])
    return np.asarray(uv_list, dtype=np.float32), faces_vt


def _mesh_mass_inertia_and_shape(
    verts: np.ndarray, faces: np.ndarray, density: float = _TARGET_DENSITY_KG_M3
) -> tuple[tuple[float, float, float], float, tuple[float, float, float], tuple[float, float, float], float, tuple[float, float, float], tuple[float, float, float, float]]:
    """Compute signed tetrahedral volume, principal bbox/rbound/AABB, mass, and solid principal inertia."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    signed_vols = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    vol = float(max(abs(signed_vols.sum()), 1e-7))
    mass = float(np.clip(vol * density, 0.055, 0.145))

    vmin = v.min(axis=0)
    vmax = v.max(axis=0)
    bbox = tuple(float(x) for x in (vmax - vmin))
    aabb_center = tuple(float(x) for x in (0.5 * (vmin + vmax)))
    aabb_half = tuple(float(x) for x in (0.5 * (vmax - vmin)))
    rbound = float(np.linalg.norm(v, axis=-1).max())

    # Solid polyhedral second moments about origin -> diagonal principal approx (axis-aligned symmetric)
    # Using exact canonical tetrahedral integration along each axis: sum_t w_t * (x0^2 + x1^2 + x2^2 + x0x1 + x1x2 + x0x2)/10
    w = signed_vols / signed_vols.sum()
    sec = np.zeros(3, dtype=np.float64)
    for ax in range(3):
        a0, a1, a2 = v0[:, ax], v1[:, ax], v2[:, ax]
        sec[ax] = np.sum(w * (a0*a0 + a1*a1 + a2*a2 + a0*a1 + a1*a2 + a0*a2) / 10.0)
    ixx = max(float(mass * (sec[1] + sec[2])), 1e-6)
    iyy = max(float(mass * (sec[0] + sec[2])), 1e-6)
    izz = max(float(mass * (sec[0] + sec[1])), 1e-6)

    # Shape descriptors: sphericity proxy (vol^(1/3) / max_dim), flatness (min/mid), elongation (mid/max), vol^(1/3)
    dims_sorted = sorted(bbox)
    d_min, d_mid, d_max = max(dims_sorted[0], 1e-4), max(dims_sorted[1], 1e-4), max(dims_sorted[2], 1e-4)
    vol_cbrt = vol ** (1.0 / 3.0)
    sphericity = float(vol_cbrt / d_max)
    flatness = float(d_min / d_mid)
    elongation = float(d_mid / d_max)
    return bbox, rbound, aabb_center, aabb_half, mass, (ixx, iyy, izz), (sphericity, flatness, elongation, float(vol_cbrt))


def _box_pts(lx: float, ly: float, lz: float) -> np.ndarray:
    hx, hy, hz = 0.5 * lx, 0.5 * ly, 0.5 * lz
    return np.array(
        [[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
        dtype=np.float32,
    )


def _prism_pts(n_sides: int, rx: float, ry: float, h: float, top_scale: float = 1.0, twist_rad: float = 0.0) -> np.ndarray:
    ang = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False)
    bot = np.stack([rx * np.cos(ang), ry * np.sin(ang), np.full(n_sides, -0.5 * h)], axis=-1)
    top = np.stack(
        [top_scale * rx * np.cos(ang + twist_rad), top_scale * ry * np.sin(ang + twist_rad), np.full(n_sides, 0.5 * h)],
        axis=-1,
    )
    return np.concatenate([bot, top], axis=0).astype(np.float32)


def _ellipsoid_pts(rx: float, ry: float, rz: float, n_lat: int = 7, n_lon: int = 12) -> np.ndarray:
    pts = [[0.0, 0.0, -rz], [0.0, 0.0, rz]]
    for il in range(1, n_lat):
        phi = -0.5 * math.pi + math.pi * il / n_lat
        cp, sp = math.cos(phi), math.sin(phi)
        for j in range(n_lon):
            th = 2.0 * math.pi * j / n_lon
            pts.append([rx * cp * math.cos(th), ry * cp * math.sin(th), rz * sp])
    return np.asarray(pts, dtype=np.float32)


def _capsule_pts(r: float, half_len: float, n_ring: int = 12) -> np.ndarray:
    pts = [[0.0, 0.0, -(r + half_len)], [0.0, 0.0, r + half_len]]
    for z_off, sgn in ((-half_len, -1.0), (half_len, 1.0)):
        for phi in (0.0, sgn * math.pi / 6.0, sgn * math.pi / 3.0):
            cp, sp = math.cos(phi), math.sin(phi)
            for j in range(n_ring):
                th = 2.0 * math.pi * j / n_ring
                pts.append([r * cp * math.cos(th), r * cp * math.sin(th), z_off + r * sp])
    return np.asarray(pts, dtype=np.float32)


def _make_obj(
    obj_id: int,
    name: str,
    family: str,
    split: str,
    sym_group: str,
    pts: np.ndarray,
    *,
    use_real_cube_file: bool = False,
) -> ObjectSpec:
    if use_real_cube_file and DEFAULT_REAL_CUBE_OBJ.exists():
        verts_raw, uvs_raw, faces_v, faces_vt = _load_obj_verts_uvs_faces(DEFAULT_REAL_CUBE_OBJ)
        verts = (verts_raw - 0.02835).astype(np.float32)
        uvs = uvs_raw.astype(np.float32).copy()
        uvs[:, 1] = 1.0 - uvs[:, 1]
    else:
        verts, faces_v = _hull_from_points(pts)
        uvs, faces_vt = _assign_triplanar_uvs(verts, faces_v)

    bbox, rbound, aabb_c, aabb_h, mass, inertia, sfeats = _mesh_mass_inertia_and_shape(verts, faces_v)
    return ObjectSpec(
        obj_id=obj_id,
        name=name,
        family=family,
        split=split,
        sym_group=sym_group,
        verts=verts,
        faces_v=faces_v,
        uvs=uvs,
        faces_vt=faces_vt,
        bbox_lwh=bbox,
        rbound=rbound,
        aabb_center=aabb_c,
        aabb_half=aabb_h,
        mass_kg=mass,
        inertia_diag=inertia,
        shape_feats=sfeats,
    )


def build_object_pool(*, include_unseen: bool = False) -> list[ObjectSpec]:
    """Build the historical 30 meshes. Load the reserved test geometries only on request."""
    specs: list[ObjectSpec] = []

    def add(name, family, split, sym, pts, real_cube=False):
        specs.append(_make_obj(len(specs), name, family, split, sym, pts, use_real_cube_file=real_cube))

    # --- Train Cuboids (8) ---
    add("cube_56p7", "box", "train", "cube_24", _box_pts(0.0567, 0.0567, 0.0567), real_cube=True)
    add("cube_46", "box", "train", "cube_24", _box_pts(0.046, 0.046, 0.046))
    add("cube_62", "box", "train", "cube_24", _box_pts(0.062, 0.062, 0.062))
    add("tile_62x58x38", "box", "train", "d2", _box_pts(0.062, 0.058, 0.038))
    add("brick_68x50x42", "box", "train", "d2", _box_pts(0.068, 0.050, 0.042))
    add("bar_46x46x68", "box", "train", "c4_z", _box_pts(0.046, 0.046, 0.068))
    add("slab_64x48x36", "box", "train", "d2", _box_pts(0.064, 0.048, 0.036))
    add("wide_70x54x44", "box", "train", "d2", _box_pts(0.070, 0.054, 0.044))

    # --- Train Polygonal Prisms (5) ---
    add("tri_prism", "prism", "train", "none", _prism_pts(3, 0.034, 0.034, 0.056))
    add("pent_prism", "prism", "train", "none", _prism_pts(5, 0.030, 0.030, 0.054))
    add("hex_prism", "prism", "train", "c4_z", _prism_pts(6, 0.030, 0.030, 0.058))
    add("tall_hex", "prism", "train", "c4_z", _prism_pts(6, 0.026, 0.026, 0.066))
    add("flat_oct", "prism", "train", "c4_z", _prism_pts(8, 0.032, 0.032, 0.042))

    # --- Train Cylinders & Frustums (4) ---
    add("cyl_std", "cylinder", "train", "so2_z", _prism_pts(14, 0.028, 0.028, 0.058))
    add("cyl_stout", "cylinder", "train", "so2_z", _prism_pts(14, 0.032, 0.032, 0.046))
    add("ellip_cyl", "cylinder", "train", "d2", _prism_pts(14, 0.032, 0.023, 0.058))
    add("frustum", "frustum", "train", "so2_z", _prism_pts(14, 0.032, 0.032, 0.058, top_scale=0.6875))

    # --- Train Ellipsoids & Capsules (3) ---
    add("tri_ellip", "ellipsoid", "train", "d2", _ellipsoid_pts(0.034, 0.027, 0.022))
    add("prolate_ellip", "ellipsoid", "train", "so2_z", _ellipsoid_pts(0.025, 0.025, 0.035))
    add("capsule_chunky", "capsule", "train", "so2_z", _capsule_pts(0.024, 0.014))

    # --- Train Asymmetric Convex Polyhedra (4) ---
    chamfer = np.array([
        [-0.032, -0.026, -0.022], [0.032, -0.026, -0.022], [0.032, 0.026, -0.022], [-0.032, 0.026, -0.022],
        [-0.022, -0.026, 0.022],  [0.032, -0.016, 0.022],  [0.022, 0.026, 0.022],  [-0.032, 0.020, 0.022],
    ], dtype=np.float32)
    add("chamfer_block", "poly", "train", "none", chamfer)

    wedge = np.array([
        [-0.033, -0.025, -0.024], [0.033, -0.025, -0.024], [0.033, 0.025, -0.024], [-0.033, 0.025, -0.024],
        [-0.012, -0.022, 0.024],  [0.033, -0.012, 0.024],  [0.015, 0.025, 0.024],
    ], dtype=np.float32)
    add("asym_wedge", "poly", "train", "none", wedge)

    bipy = np.array([
        [0.032, 0.0, 0.002], [-0.028, 0.018, -0.004], [-0.026, -0.024, 0.004],
        [0.006, 0.026, 0.002], [0.008, -0.026, -0.004],
        [0.005, 0.004, 0.030], [-0.006, -0.004, -0.028],
    ], dtype=np.float32)
    add("skew_bipyramid", "poly", "train", "none", bipy)

    house = np.array([
        [-0.028, -0.027, -0.026], [0.028, -0.027, -0.026], [0.028, 0.027, -0.026], [-0.028, 0.027, -0.026],
        [-0.028, -0.027, 0.010],  [0.028, -0.027, 0.010],  [0.028, 0.027, 0.010],  [-0.028, 0.027, 0.010],
        [0.006, -0.022, 0.032],   [0.006, 0.022, 0.032],
    ], dtype=np.float32)
    add("taper_house", "poly", "train", "none", house)

    # --- Held-out OOD Objects (6) ---
    add("ood_brick_66x44x52", "box", "ood", "d2", _box_pts(0.066, 0.044, 0.052))
    add("ood_flat_60x60x40", "box", "ood", "c4_z", _box_pts(0.060, 0.060, 0.040))
    add("ood_hept_prism", "prism", "ood", "none", _prism_pts(7, 0.029, 0.029, 0.056))
    add("ood_taper_cyl", "frustum", "ood", "so2_z", _prism_pts(14, 0.030, 0.030, 0.062, top_scale=0.6667))
    add("ood_tri_ellip", "ellipsoid", "ood", "d2", _ellipsoid_pts(0.033, 0.029, 0.021))
    ood_wedge = np.array([
        [-0.031, -0.024, -0.026], [0.031, -0.024, -0.026], [0.031, 0.024, -0.026], [-0.031, 0.024, -0.026],
        [-0.008, -0.024, 0.026],  [0.031, -0.006, 0.026],  [-0.020, 0.020, 0.026],
    ], dtype=np.float32)
    add("ood_asym_wedge", "poly", "ood", "none", ood_wedge)

    if include_unseen:
        # Distances in millimetres. These meshes and the unseen atlas seed are fixed
        # independently of policies; the historical split keeps its material and mesh IDs.
        shapes_mm = {
            "scalene_tetrahedron": [
                [-29, -26, -24], [33, 23, -17], [-21, 27, 29], [26, -24, 22],
            ],
            "faceted_gem": [
                [-28, -11, 1], [-12, -25, 1], [19, -21, 1], [32, 5, 1],
                [12, 26, 1], [-19, 23, 1], [-15, -8, 21], [8, -13, 21],
                [17, 6, 21], [-6, 14, 21], [3, -4, -27],
            ],
            "oblique_pentagonal_pyramid": [
                [-31, -12, -23], [-8, -25, -23], [27, -18, -23],
                [30, 14, -23], [-18, 26, -23], [19, 7, 31],
            ],
            "twisted_irregular_prism": [
                [-28, -17, -24], [22, -23, -24], [28, 16, -24], [-13, 26, -24],
                [-17, -26, 26], [29, -10, 26], [18, 25, 26], [-30, 10, 26],
            ],
        }
        for family, points_mm in shapes_mm.items():
            points_m = np.asarray(points_mm, dtype=np.float32) * 0.001
            add(f"unseen_{family}", family, "unseen", "none", points_m)

    return specs


# ---------------------------------------------------------------------------
# 8 Asymmetric Multi-Color UV Atlas Textures
# ---------------------------------------------------------------------------

def material_hashes(model: Any, slot_ids: list[int]) -> list[str]:
    role = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
    result = []
    for mat_id in slot_ids:
        tex_id = int(model.mat_texid[mat_id, role])
        if tex_id < 0:
            raise ValueError(f"Material {mat_id} has no RGB texture")
        start = int(model.tex_adr[tex_id])
        size = int(model.tex_width[tex_id]) * int(model.tex_height[tex_id]) * int(model.tex_nchannel[tex_id])
        result.append(hashlib.sha256(model.tex_data[start:start + size]).hexdigest())
    return result


def generate_asymmetric_uv_atlases(n_atlases: int = 8, seed: int = DEFAULT_ATLAS_SEED) -> list[np.ndarray]:
    """Generate distinct 128x128 RGB uint8 atlases (2x3 face cells) with high-contrast asymmetric
    corner blocks, diagonal stripes, and ArUco-like inner squares so every SO(3) orientation is visually unique.
    """
    rng = np.random.default_rng(seed)
    H = W = 128
    # Rich colorblind-friendly + saturated distinct palettes (avoid blending into gray metal hand/white cradle)
    base_colors = np.array([
        [225, 58, 52],    # red
        [45, 168, 86],    # green
        [48, 112, 232],   # blue
        [242, 198, 42],   # yellow
        [235, 118, 32],   # orange
        [168, 62, 212],   # purple
        [34, 196, 206],   # cyan
        [236, 76, 152],   # magenta
        [242, 238, 224],  # cream white
        [38, 44, 54],     # dark slate
    ], dtype=np.uint8)

    atlases: list[np.ndarray] = []
    cw, ch = W // 3, H // 2  # ~42x64 per face cell
    for ai in range(n_atlases):
        img = np.zeros((H, W, 3), dtype=np.uint8)
        perm = rng.permutation(len(base_colors))
        for cell in range(6):
            col = cell % 3
            row = cell // 3
            x0, x1 = col * cw, (col + 1) * cw if col < 2 else W
            y0, y1 = row * ch, (row + 1) * ch if row < 1 else H
            bg = base_colors[perm[cell]]
            fg = base_colors[perm[(cell + 3) % len(base_colors)]]
            acc = base_colors[perm[(cell + 5) % len(base_colors)]]
            patch = np.empty((y1 - y0, x1 - x0, 3), dtype=np.uint8)
            patch[:, :] = bg
            ph, pw = y1 - y0, x1 - x0
            # Outer high-contrast border
            patch[:4, :] = fg
            patch[-4:, :] = fg
            patch[:, :4] = fg
            patch[:, -4:] = fg
            # Asymmetric L-corner marker (breaks C4 symmetry on every single face!)
            patch[8 : ph // 2, 8 : pw // 2] = acc
            patch[10 : ph // 3, 10 : pw // 3] = 248 if bg.mean() < 140 else 28
            # Asymmetric diagonal bar
            ys, xs = np.mgrid[0:ph, 0:pw]
            bar = ((xs / max(pw, 1) - ys / max(ph, 1)) > 0.25) & ((xs / max(pw, 1) - ys / max(ph, 1)) < 0.42)
            patch[bar] = fg
            # Cell-specific dot count / stripe in bottom-right
            if cell % 2 == 0:
                patch[ph - 16 : ph - 6, pw - 16 : pw - 6] = 245 if fg.mean() < 140 else 25
            else:
                patch[ph // 2 + 4 : ph // 2 + 12, pw // 2 : pw - 6] = acc
            img[y0:y1, x0:x1] = patch
        atlases.append(img)
    return atlases


def install_multiobj_assets_on_spec(
    cspec: mujoco.MjSpec,
    pool: list[ObjectSpec],
    *,
    n_atlases: int = 8,
    include_real_cube_tex: bool = True,
    atlas_seed: int = DEFAULT_ATLAS_SEED,
) -> dict[str, Any]:
    """Register all meshes (`mobj_00..`) & asymmetric materials (`mat_mobj_0..`) on the cube entity spec,
    and configure a single collision geom (`cube_geom`) + single visual geom (`cube_visual`)
    suitable for fast per-world `geom_dataid` / `geom_matid` swapping in mujoco_warp.
    """
    atlases = generate_asymmetric_uv_atlases(n_atlases=n_atlases, seed=atlas_seed)
    mat_names: list[str] = []
    for ai, arr in enumerate(atlases):
        tex_name = f"mobj_tex_{ai}"
        mat_name = f"mobj_mat_{ai}"
        cspec.add_texture(
            name=tex_name,
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            width=int(arr.shape[1]),
            height=int(arr.shape[0]),
            nchannel=3,
            data=arr.ravel().tolist(),
        )
        mat = cspec.add_material(name=mat_name)
        mat.textures[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = tex_name
        mat.rgba = [1.0, 1.0, 1.0, 1.0]
        mat.emission = 0.22
        mat.specular = 0.14
        mat.shininess = 0.25
        mat.reflectance = 0.0
        mat_names.append(mat_name)

    real_cube_mat_name: str | None = None
    if include_real_cube_tex and DEFAULT_REAL_CUBE_TEX.exists():
        from PIL import Image

        with Image.open(DEFAULT_REAL_CUBE_TEX) as im:
            rc_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        cspec.add_texture(
            name="real_cube_tex",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            width=int(rc_arr.shape[1]),
            height=int(rc_arr.shape[0]),
            nchannel=3,
            data=rc_arr.ravel().tolist(),
        )
        rmat = cspec.add_material(name="real_cube_mat")
        rmat.textures[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = "real_cube_tex"
        rmat.rgba = [1.0, 1.0, 1.0, 1.0]
        rmat.emission = 0.24
        rmat.specular = 0.12
        rmat.shininess = 0.2
        rmat.reflectance = 0.0
        real_cube_mat_name = "real_cube_mat"

    mesh_names: list[str] = []
    for obj in pool:
        mname = f"mobj_{obj.obj_id:02d}_{obj.name}"
        cspec.add_mesh(
            name=mname,
            uservert=obj.verts.ravel().tolist(),
            userface=obj.faces_v.ravel().tolist(),
            usertexcoord=obj.uvs.ravel().tolist(),
            userfacetexcoord=obj.faces_vt.ravel().tolist(),
            smoothnormal=False,
        )
        mesh_names.append(mname)

    # Remove default box geoms (re-added as MESH collision + MESH visual sharing mesh_names[0] initially)
    old_friction = [0.6, 0.02, 0.0005]
    old_condim = 4
    for g in list(cspec.geoms):
        if g.name in ("cube_geom", "cube"):
            old_friction = list(g.friction)
            old_condim = int(g.condim)
        if g.name in ("cube_geom", "cube", "cube_visual"):
            cspec.delete(g)

    cube_body = cspec.body("cube")
    cube_body.mass = pool[0].mass_kg
    cube_body.fullinertia = [math.nan] * 6
    cube_body.inertia = list(pool[0].inertia_diag)
    cube_body.add_geom(
        name="cube_geom",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=mesh_names[0],
        friction=old_friction,
        condim=old_condim,
        contype=1,
        conaffinity=1,
        group=3,
    )
    cube_body.add_geom(
        name="cube_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=mesh_names[0],
        material=(real_cube_mat_name or mat_names[0]),
        rgba=[0.5, 0.5, 0.5, 1.0],  # Exact sentinel for mujoco_warp _geom_rgba to sample mat_rgba/texture
        contype=0,
        conaffinity=0,
        density=0.0,
        group=2,
    )
    return {
        "mesh_names": mesh_names,
        "mat_names": mat_names,
        "real_cube_mat_name": real_cube_mat_name,
    }


# ---------------------------------------------------------------------------
# Symmetry Group Precomputation & Disambiguation (Constraint 4)
# ---------------------------------------------------------------------------

def _rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)


def _build_cube_24_group() -> np.ndarray:
    # 24 proper rotations of the cube (det=+1 orthogonal signed permutation matrices)
    mats = []
    for px in range(3):
        for py in range(3):
            if py == px:
                continue
            pz = 3 - px - py
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    for sz in (-1.0, 1.0):
                        M = np.zeros((3, 3), dtype=np.float32)
                        M[0, px] = sx
                        M[1, py] = sy
                        M[2, pz] = sz
                        if round(float(np.linalg.det(M))) == 1:
                            mats.append(M)
    assert len(mats) == 24
    return np.stack(mats, axis=0)


_SYM_TABLES_NP: dict[int, np.ndarray] = {
    SYM_NONE: np.eye(3, dtype=np.float32)[None, :, :],
    SYM_D2: np.stack([np.eye(3, dtype=np.float32), _rot_x(180), _rot_y(180), _rot_z(180)], axis=0),
    SYM_C4_Z: np.stack([_rot_z(d) for d in (0, 90, 180, 270)], axis=0),
    SYM_CUBE_24: _build_cube_24_group(),
    SYM_SO2_Z: np.stack([_rot_z(d) for d in range(0, 360, 10)], axis=0),
}


def align_with_symmetry(
    R_cur: torch.Tensor,
    R_goal: torch.Tensor,
    sym_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute symmetry-disambiguated geodesic angle `d_theta* (B,)` in [0, pi]
    and directed relative rotation matrix `R_rel* = R_goal @ (R_cur @ S*)^T` (B, 3, 3).

    For visually textured objects (`sym_id == SYM_NONE`), this reduces exactly to
    the single-group identity S* = I: d_theta(R_cur, R_goal), R_goal @ R_cur^T.
    """
    if sym_ids is None:
        R_rel = R_goal @ R_cur.transpose(-2, -1)
        tr = R_rel.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        d_theta = torch.acos(((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6))
        return d_theta, R_rel

    B = R_cur.shape[0]
    dev = R_cur.device
    dtype = R_cur.dtype
    R_rel_out = R_goal @ R_cur.transpose(-2, -1)
    tr_out = R_rel_out.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    d_out = torch.acos(((tr_out - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6))

    for sid in (SYM_D2, SYM_C4_Z, SYM_CUBE_24, SYM_SO2_Z):
        mask = sym_ids == sid
        if not bool(mask.any().item()):
            continue
        S_grp = torch.as_tensor(_SYM_TABLES_NP[sid], device=dev, dtype=dtype)  # (K, 3, 3)
        Rc = R_cur[mask].unsqueeze(1)   # (M, 1, 3, 3)
        Rg = R_goal[mask].unsqueeze(1)  # (M, 1, 3, 3)
        # Candidate current frames: R_cand = Rc @ S_grp -> R_rel = Rg @ R_cand^T
        R_cand = Rc @ S_grp.unsqueeze(0)                    # (M, K, 3, 3)
        R_rel_k = Rg @ R_cand.transpose(-2, -1)             # (M, K, 3, 3)
        tr_k = R_rel_k.diagonal(dim1=-2, dim2=-1).sum(-1)   # (M, K)
        best_k = tr_k.argmax(dim=-1)                        # (M,) max trace == min geodesic angle!
        idx_m = torch.arange(best_k.shape[0], device=dev)
        best_rel = R_rel_k[idx_m, best_k]
        best_tr = tr_k[idx_m, best_k]
        R_rel_out[mask] = best_rel
        d_out[mask] = torch.acos(((best_tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6))

    return d_out, R_rel_out
