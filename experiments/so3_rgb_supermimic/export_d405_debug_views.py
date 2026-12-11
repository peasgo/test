"""Export paired raw D405 vs D405PhotometricAugmenter visualization grid for visual QA."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
YAW_V9 = ROOT / "experiments" / "yaw_active_v9"
YAW_V10 = ROOT / "experiments" / "yaw_upstream_v10"
UPSTREAM_SRC = YAW_V10 / "upstream_src"
SO3_OPTB = ROOT / "experiments" / "so3_optb_supermimic"

for _p in (str(HERE), str(SO3_OPTB), str(YAW_V9), str(UPSTREAM_SRC), str(ROOT / "dexterity"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from train_so3_rgb_supermimic import pick_idle_gpu

if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(pick_idle_gpu("auto"))

import numpy as np
from PIL import Image, ImageDraw
import torch

from pure_yaw_dr import PURE_YAW_DR_DEFAULTS
from so3_rgb_task import (
    D405_DEFAULT_HEIGHT,
    D405_DEFAULT_WIDTH,
    D405_FOVY_DEG,
    D405PhotometricAugmenter,
    DEFAULT_CALIBRATION,
    DEFAULT_CALIBRATION_MULTIBOOT,
    DEFAULT_PLANT_ARCHIVE,
    DEFAULT_PLANT_PARAM_DIR,
    build_so3_rgb_env,
    read_d405_rgb_float,
)


def main():
    dev = "cuda:0"
    n_envs = 16
    out_png = HERE / "debug_d405_views.png"
    tmp_dir = Path(tempfile.mkdtemp(prefix="d405_dbg_"))
    try:
        env_args = argparse.Namespace(
            envs=n_envs,
            seed=2026,
            img_height=D405_DEFAULT_HEIGHT,
            img_width=D405_DEFAULT_WIDTH,
            d405_fovy=D405_FOVY_DEG,
            depth_mask_max_m=0.25,
            d405_pos_jitter_mm=3.0,
            d405_rot_jitter_deg=2.0,
            cube_side_mm=56.7,
            cube_mass_g=104.31,
            delta_max_rad=0.07,
            episode_seconds=20.0,
            plant_archive=DEFAULT_PLANT_ARCHIVE,
            plant_parameter_dir=DEFAULT_PLANT_PARAM_DIR,
            hardware_calibration=DEFAULT_CALIBRATION,
            hardware_calibration_multiboot=DEFAULT_CALIBRATION_MULTIBOOT,
            calibration_bias_margin_deg=0.5,
            calibration_ramp_mean=False,
            zero_bias_start_scale=1.0,
            **{k: v for k, v in PURE_YAW_DR_DEFAULTS.items()},
        )
        with ExitStack() as stack:
            env, wenv, L, _rec, _hw, _dig, _ext = build_so3_rgb_env(env_args, tmp_dir, stack, device=dev)
            wenv.reset()
            gen = torch.Generator(device=dev).manual_seed(777)
            for _ in range(10):
                rand_act = torch.empty((n_envs, L.nj), device=dev).uniform_(-0.5, 0.5, generator=gen)
                wenv.step(rand_act)

            raw_rgb = read_d405_rgb_float(env, out_hw=(D405_DEFAULT_HEIGHT, D405_DEFAULT_WIDTH), depth_mask_max_m=0.25)
            aug = D405PhotometricAugmenter(enabled=True, num_envs=n_envs).to(dev)
            aug.reset_envs(device=dev)
            aug_rgb = aug(raw_rgb, training=True)

            def _stats(tag: str, x: torch.Tensor) -> None:
                sat = float((x > 0.98).float().mean().item()) * 100.0
                dark = float((x < 0.02).float().mean().item()) * 100.0
                print(
                    f"[d405 {tag}] shape={tuple(x.shape)} min={x.min().item():.3f} max={x.max().item():.3f} "
                    f"mean={x.mean().item():.3f} std={x.std().item():.3f} sat>0.98={sat:.2f}% dark<0.02={dark:.2f}%",
                    flush=True,
                )

            _stats("raw", raw_rgb)
            _stats("aug", aug_rgb)

            raw_u8 = (raw_rgb.permute(0, 2, 3, 1).clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            aug_u8 = (aug_rgb.permute(0, 2, 3, 1).clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)

            H, W = raw_u8.shape[1], raw_u8.shape[2]
            # 4 rows x 4 env pairs per row => 8 tiles wide ([Raw e | Aug e])
            pad = 6
            pair_gap = 12
            hdr = 22
            tile_w = W
            tile_h = H + hdr
            pairs_per_row = 4
            rows = (n_envs + pairs_per_row - 1) // pairs_per_row
            canvas_w = pairs_per_row * (2 * tile_w + pad) + (pairs_per_row - 1) * pair_gap + 2 * pad
            canvas_h = rows * tile_h + (rows + 1) * pad
            canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
            draw = ImageDraw.Draw(canvas)

            for idx in range(n_envs):
                r = idx // pairs_per_row
                c = idx % pairs_per_row
                x0 = pad + c * (2 * tile_w + pad + pair_gap)
                y0 = pad + r * (tile_h + pad)
                draw.text((x0 + 4, y0 + 4), f"env {idx:02d} RAW", fill=(220, 230, 245))
                draw.text((x0 + tile_w + pad + 4, y0 + 4), f"env {idx:02d} AUG", fill=(255, 220, 170))
                canvas.paste(Image.fromarray(raw_u8[idx]), (x0, y0 + hdr))
                canvas.paste(Image.fromarray(aug_u8[idx]), (x0 + tile_w + pad, y0 + hdr))

            canvas.save(out_png)
            print(f"[d405] saved debug grid -> {out_png}", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

