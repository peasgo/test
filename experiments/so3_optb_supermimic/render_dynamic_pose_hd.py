"""Render crisp HD single-world closed-loop SO(3) + Dynamic-Pose D405 videos on GPU 5."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

# Default to GPU 5 before torch/warp initialize unless the caller already pinned CUDA_VISIBLE_DEVICES.
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "5"
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch


DEFAULT_CONFIG = Path(
    "/home/shuyang/dynamic-pose-main/logs/revo3_u21_left_d405_pose_history/"
    "precision_stage10_20261130/so3_stage1.toml"
)
DEFAULT_VISION = Path(
    "/home/shuyang/dynamic-pose-main/logs/revo3_u21_left_d405_pose_history/"
    "precision_conditioned_fusion_20261130/trained/conditioned/wrist_pose_history_selected.pt"
)
EXPECTED_ACTOR_SHA256 = "a8bf5fd98075ad5c12c4fdbab8f4da64c59f6bde929a9053d6da6a8486949fbd"
EXPECTED_VISION_SHA256 = "c706d213998a030482d792b0ed4d969474b23336200d1a04322c7d7fdbf2d095"

# Group 0,1,2 = robot visuals; Group 5 = ASSET_GROUP where MjlabWristRollout places cube/cube_geom.
SCENE_GEOM_GROUPS = (1, 1, 1, 0, 0, 1)


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _make_camera(azimuth: float, elevation: float, distance: float, lookat: tuple[float, float, float]) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = float(distance)
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    return cam


def _make_option() -> mujoco.MjvOption:
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = SCENE_GEOM_GROUPS
    opt.sitegroup[:] = 0
    return opt


def _render_panel(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    cam: mujoco.MjvCamera,
    opt: mujoco.MjvOption,
) -> np.ndarray:
    renderer.update_scene(data, camera=cam, scene_option=opt)
    return renderer.render().copy()


def _deg_from_rot(rot_a: torch.Tensor, rot_b: torch.Tensor) -> torch.Tensor:
    rel = rot_a.transpose(-1, -2) @ rot_b
    trace = rel.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    return torch.rad2deg(torch.acos(((trace - 1.0) * 0.5).clamp(-1.0, 1.0)))


@torch.no_grad()
def run_closed_loop_rollout(
    config_path: Path,
    vision_path: Path,
    *,
    seed: int,
    seconds: float,
    d405_mode: str = "d405_faults",
) -> dict:
    from dynamic_pose.geometry import rotation_6d_to_matrix
    from dynamic_pose.wrist_config import PERIOD_S, digest, load_wrist_config
    from dynamic_pose.wrist_data import CameraDelivery, PalmPoseState, camera_tensor
    from dynamic_pose.wrist_evaluation import _predict
    from dynamic_pose.wrist_mjlab import MjlabWristRollout
    from dynamic_pose.wrist_pose import load_wrist_model

    if sha256(vision_path.read_bytes()).hexdigest() != EXPECTED_VISION_SHA256:
        raise ValueError(f"Vision sha256 mismatch for {vision_path}")

    config = load_wrist_config(config_path)
    if digest(config.policy) != EXPECTED_ACTOR_SHA256:
        raise ValueError(f"Actor sha256 mismatch for {config.policy}")

    device = torch.device("cuda:0")
    model = load_wrist_model(config, device, vision_path)
    steps = max(1, round(seconds / PERIOD_S))
    impair = d405_mode == "d405_faults"

    qpos_frames: list[np.ndarray] = []
    tick_indices: list[int] = []
    hud_rows: list[dict] = []
    d405_rgbs: list[np.ndarray] = []
    pos_errs_mm: list[float] = []
    rot_errs_deg: list[float] = []

    with TemporaryDirectory(prefix="dp-hd-render-") as tmpdir:
        with MjlabWristRollout(
            config,
            device,
            Path(tmpdir),
            num_envs=1,
            seed=seed,
            nominal_envs=1,
            diagnostics=True,
            estimated_policy=True,
            episode_length_s=seconds + 2.0,
        ) as session:
            native = session.env.sim.data
            mj_model = session.env.sim.mj_model
            decimation = int(session.env.cfg.decimation)
            substep_stride = max(1, decimation // 2)  # 2 frames per 50 ms step -> 40 Hz
            upstream_substep = session.env.metrics_manager.compute_substep

            # Record initial frame at t = 0
            qpos_frames.append(native.qpos[0].detach().cpu().numpy().copy())
            tick_indices.append(0)

            current_tick = 0
            substep_in_tick = 0

            def capture_substep():
                nonlocal substep_in_tick
                upstream_substep()
                if (substep_in_tick + 1) % substep_stride == 0:
                    qpos_frames.append(native.qpos[0].detach().cpu().numpy().copy())
                    tick_indices.append(current_tick)
                substep_in_tick += 1

            session.env.metrics_manager.compute_substep = capture_substep

            frame = session.capture()
            delivery = CameraDelivery(1, device, config, seed + 931, impair=impair, minimum_delay_steps=0)
            state = PalmPoseState(1, device)

            # Match MjlabWristRollout rollout accounting
            for tick in range(steps):
                current_tick = tick
                substep_in_tick = 0

                received = delivery.push(frame, camera_tensor(frame, augment=impair, config=config))
                _predict(model, state, frame, received, use_history=True)
                packet = state.actor_packet(session.step, session.actor_from_palm)

                # Current pose & tracking metrics before stepping
                truth = session.ground_truth_palm_pose()
                if state.available[0]:
                    p_err = float((state.pose[0, :3] - truth[0, :3]).norm() * 1000.0)
                    r_pred = rotation_6d_to_matrix(state.pose[:, 3:])
                    r_true = rotation_6d_to_matrix(truth[:, 3:])
                    r_err = float(_deg_from_rot(r_pred, r_true)[0])
                    pos_errs_mm.append(p_err)
                    rot_errs_deg.append(r_err)
                else:
                    p_err, r_err = None, None

                cur_q = session._cube_quaternion_base()
                goal_err_deg = float(torch.rad2deg(session.geodesic_error(cur_q, session.goal))[0])
                rgb_u8 = (frame.rgb[0].detach().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                d405_rgbs.append(rgb_u8)

                session.step_policy(packet)
                hud_rows.append(
                    {
                        "tick": tick,
                        "t_s": tick * PERIOD_S,
                        "goals_reached": int(session.goals_reached),
                        "goal_trials": int(session.goal_trials),
                        "drops": int(session.drops),
                        "goal_err_deg": goal_err_deg,
                        "last_goal_err_deg": float(torch.rad2deg(session.last_goal_error_rad)[0]),
                        "pose_pos_err_mm": p_err,
                        "pose_rot_err_deg": r_err,
                        "pose_available": bool(state.available[0]),
                    }
                )
                frame = session.capture()

            # Trim trailing initial duplicate if desired, or drop final unpaired sample so tick_indices match hud_rows
            if len(qpos_frames) > 1 and tick_indices[-1] >= steps:
                qpos_frames = qpos_frames[:-1]
                tick_indices = tick_indices[:-1]

            fps = round(1.0 / (PERIOD_S / max(1, decimation // substep_stride)))
            summary = {
                "seed": seed,
                "mode": d405_mode,
                "seconds": steps * PERIOD_S,
                "steps": steps,
                "fps": fps,
                "frames": len(qpos_frames),
                "goals_reached": int(session.goals_reached),
                "goal_trials": int(session.goal_trials),
                "drops": int(session.drops),
                "episodes_ended": int(session.episodes_ended),
                "pose_pos_err_mm_median": float(np.median(pos_errs_mm)) if pos_errs_mm else None,
                "pose_pos_err_mm_p90": float(np.quantile(pos_errs_mm, 0.9)) if pos_errs_mm else None,
                "pose_rot_err_deg_median": float(np.median(rot_errs_deg)) if rot_errs_deg else None,
                "pose_rot_err_deg_p90": float(np.quantile(rot_errs_deg, 0.9)) if rot_errs_deg else None,
                "actor_checkpoint": str(config.policy),
                "actor_sha256": EXPECTED_ACTOR_SHA256,
                "actor_update": int(session.checkpoint.get("update", -1)),
                "vision_checkpoint": str(vision_path),
                "vision_sha256": EXPECTED_VISION_SHA256,
            }

    return {
        "mj_model": mj_model,
        "qpos_frames": qpos_frames,
        "tick_indices": tick_indices,
        "hud_rows": hud_rows,
        "d405_rgbs": d405_rgbs,
        "summary": summary,
    }


def render_angle_probe(rollout: dict, out_path: Path, lookat: tuple[float, float, float]) -> None:
    mj_model: mujoco.MjModel = rollout["mj_model"]
    qpos_frames = rollout["qpos_frames"]
    sample_idx = min(20, len(qpos_frames) - 1)
    data = mujoco.MjData(mj_model)
    data.qpos[:] = qpos_frames[sample_idx]
    mujoco.mj_forward(mj_model, data)

    pw, ph = 640, 480
    mj_model.vis.global_.offwidth = max(mj_model.vis.global_.offwidth, pw)
    mj_model.vis.global_.offheight = max(mj_model.vis.global_.offheight, ph)
    opt = _make_option()
    font = _load_font(20)

    candidates = [
        ("A: az=0, el=+14, d=0.24", 0.0, 14.0, 0.24),
        ("B: az=38, el=+18, d=0.24", 38.0, 18.0, 0.24),
        ("C: az=-38, el=+18, d=0.24", -38.0, 18.0, 0.24),
        ("D: az=58, el=+24, d=0.25", 58.0, 24.0, 0.25),
        ("E: az=120, el=+22, d=0.26", 120.0, 22.0, 0.26),
        ("F: az=60, el=-36 (top-palm), d=0.25", 60.0, -36.0, 0.25),
    ]

    canvas = Image.new("RGB", (pw * 3, ph * 2), (16, 18, 22))
    with mujoco.Renderer(mj_model, height=ph, width=pw) as renderer:
        for i, (label, az, el, dist) in enumerate(candidates):
            cam = _make_camera(az, el, dist, lookat)
            img = Image.fromarray(_render_panel(renderer, data, cam, opt))
            draw = ImageDraw.Draw(img)
            draw.rectangle((0, 0, pw, 34), fill=(12, 16, 24))
            draw.text((12, 7), label, fill=(240, 244, 248), font=font)
            x = (i % 3) * pw
            y = (i // 3) * ph
            canvas.paste(img, (x, y))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Saved angle probe to {out_path}", flush=True)


def _draw_hud(img: Image.Image, row: dict, title: str, font_lg, font_sm, *, pip_rgb: np.ndarray | None = None) -> Image.Image:
    draw = ImageDraw.Draw(img)
    w, h = img.size
    bar_h = 40
    draw.rectangle((0, 0, w, bar_h), fill=(12, 16, 24))
    pos_txt = f"{row['pose_pos_err_mm']:.1f}mm" if row["pose_pos_err_mm"] is not None else "--"
    rot_txt = f"{row['pose_rot_err_deg']:.1f}deg" if row["pose_rot_err_deg"] is not None else "--"
    hud = (
        f"{title} | t={row['t_s']:4.1f}s | Goals:{row['goals_reached']} | "
        f"Err:{row['goal_err_deg']:4.1f}deg | D405:{pos_txt}/{rot_txt} | Drops:{row['drops']}"
    )
    font_use = font_sm if draw.textlength(hud, font=font_lg) > (w - 28) else font_lg
    draw.text((14, 11), hud, fill=(238, 243, 250), font=font_use)

    if pip_rgb is not None:
        pip_sz = 200
        pad = 16
        pip = Image.fromarray(pip_rgb).resize((pip_sz, pip_sz), Image.Resampling.BILINEAR)
        x0 = w - pip_sz - pad
        y0 = h - pip_sz - pad
        draw.rectangle((x0 - 3, y0 - 28, x0 + pip_sz + 3, y0 + pip_sz + 3), fill=(15, 20, 28), outline=(90, 180, 255), width=2)
        draw.text((x0 + 4, y0 - 24), "Wrist D405 Input (RGB)", fill=(160, 220, 255), font=font_sm)
        img.paste(pip, (x0, y0))
    return img


def encode_mp4_stream(out_path: Path, width: int, height: int, fps: int, frames_iter) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", str(fps), "-i", "pipe:0",
        "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "4",
        str(out_path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        for frame in frames_iter:
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret} for {out_path}")


def render_videos(
    rollout: dict,
    *,
    upward_cam_cfg: tuple[float, float, float],
    top_cam_cfg: tuple[float, float, float],
    lookat: tuple[float, float, float],
    out_upward: Path | None,
    out_dual: Path | None,
) -> None:
    mj_model: mujoco.MjModel = rollout["mj_model"]
    qpos_frames = rollout["qpos_frames"]
    tick_indices = rollout["tick_indices"]
    hud_rows = rollout["hud_rows"]
    d405_rgbs = rollout["d405_rgbs"]
    fps = int(rollout["summary"]["fps"])

    up_cam = _make_camera(*upward_cam_cfg, lookat)
    top_cam = _make_camera(*top_cam_cfg, lookat)
    opt = _make_option()
    font_lg = _load_font(17)
    font_sm = _load_font(14)
    data = mujoco.MjData(mj_model)

    if out_upward is not None:
        w, h = 1280, 960
        mj_model.vis.global_.offwidth = max(mj_model.vis.global_.offwidth, w)
        mj_model.vis.global_.offheight = max(mj_model.vis.global_.offheight, h)
        with mujoco.Renderer(mj_model, height=h, width=w) as renderer:
            def gen_upward():
                for qpos, tidx in zip(qpos_frames, tick_indices, strict=True):
                    data.qpos[:] = qpos
                    mujoco.mj_forward(mj_model, data)
                    arr = _render_panel(renderer, data, up_cam, opt)
                    row = hud_rows[min(tidx, len(hud_rows) - 1)]
                    img = _draw_hud(Image.fromarray(arr), row, "Revo3 Left SO(3) + Dynamic-Pose [Upward View]", font_lg, font_sm)
                    yield np.asarray(img, dtype=np.uint8)

            encode_mp4_stream(out_upward, w, h, fps, gen_upward())
            print(f"Wrote upward HD video: {out_upward}", flush=True)

    if out_dual is not None:
        pw, ph = 960, 960
        mj_model.vis.global_.offwidth = max(mj_model.vis.global_.offwidth, pw)
        mj_model.vis.global_.offheight = max(mj_model.vis.global_.offheight, ph)
        with mujoco.Renderer(mj_model, height=ph, width=pw) as renderer:
            def gen_dual():
                for qpos, tidx in zip(qpos_frames, tick_indices, strict=True):
                    data.qpos[:] = qpos
                    mujoco.mj_forward(mj_model, data)
                    left = _render_panel(renderer, data, up_cam, opt)
                    right = _render_panel(renderer, data, top_cam, opt)
                    combo = np.concatenate((left, right), axis=1)
                    row = hud_rows[min(tidx, len(hud_rows) - 1)]
                    pip = d405_rgbs[min(tidx, len(d405_rgbs) - 1)]
                    img = _draw_hud(
                        Image.fromarray(combo),
                        row,
                        "Dynamic-Pose D405 Closed-Loop SO(3)  [L: Upward View  |  R: Overhead Palm View]",
                        font_lg,
                        font_sm,
                        pip_rgb=pip,
                    )
                    yield np.asarray(img, dtype=np.uint8)

            encode_mp4_stream(out_dual, pw * 2, ph, fps, gen_dual())
            print(f"Wrote dual-view HD video: {out_dual}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--vision", type=Path, default=DEFAULT_VISION)
    parser.add_argument("--seeds", type=int, nargs="+", default=[587219, 593117, 27551, 82499])
    parser.add_argument("--min-goals", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--mode", choices=("d405_faults", "d405_clean"), default="d405_faults")
    parser.add_argument("--probe-angles", type=Path, default=None)
    parser.add_argument("--out-upward", type=Path, default=None)
    parser.add_argument("--out-dual", type=Path, default=None)
    parser.add_argument("--out-metrics", type=Path, default=None)
    parser.add_argument("--upward-az", type=float, default=38.0)
    parser.add_argument("--upward-el", type=float, default=18.0)
    parser.add_argument("--upward-dist", type=float, default=0.24)
    parser.add_argument("--top-az", type=float, default=60.0)
    parser.add_argument("--top-el", type=float, default=-42.0)
    parser.add_argument("--top-dist", type=float, default=0.25)
    parser.add_argument("--lookat", type=float, nargs=3, default=(0.175, 0.065, 0.232))
    args = parser.parse_args()

    t0 = time.monotonic()
    best_rollout = None
    candidate_summaries = []
    seconds = 2.0 if (args.probe_angles is not None and args.out_upward is None and args.out_dual is None) else args.seconds

    for seed in args.seeds:
        print(f"[rollout] Running seed={seed}, seconds={seconds}, mode={args.mode} on GPU {os.environ.get('CUDA_VISIBLE_DEVICES')}...", flush=True)
        rollout = run_closed_loop_rollout(
            args.config, args.vision, seed=seed, seconds=seconds, d405_mode=args.mode
        )
        s = rollout["summary"]
        candidate_summaries.append(s)
        print(f"[rollout] seed={seed}: goals={s['goals_reached']}/{s['goal_trials']}, drops={s['drops']}, "
              f"pos_med={s['pose_pos_err_mm_median']}, rot_med={s['pose_rot_err_deg_median']}", flush=True)
        if best_rollout is None:
            best_rollout = rollout
        else:
            bs = best_rollout["summary"]
            if (s["drops"] == 0 and bs["drops"] > 0) or (
                s["drops"] == bs["drops"] and s["goals_reached"] > bs["goals_reached"]
            ):
                best_rollout = rollout
        if args.probe_angles is not None and args.out_upward is None and args.out_dual is None:
            break
        if s["drops"] == 0 and s["goals_reached"] >= args.min_goals:
            print(f"[rollout] Selected clean seed {seed} ({s['goals_reached']} goals, 0 drops).", flush=True)
            break

    assert best_rollout is not None
    lookat = tuple(float(v) for v in args.lookat)

    if args.probe_angles is not None:
        render_angle_probe(best_rollout, args.probe_angles, lookat)

    if args.out_upward is not None or args.out_dual is not None:
        render_videos(
            best_rollout,
            upward_cam_cfg=(args.upward_az, args.upward_el, args.upward_dist),
            top_cam_cfg=(args.top_az, args.top_el, args.top_dist),
            lookat=lookat,
            out_upward=args.out_upward,
            out_dual=args.out_dual,
        )

    if args.out_metrics is not None:
        args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "selected": best_rollout["summary"],
            "candidates": candidate_summaries,
            "camera": {
                "lookat": list(lookat),
                "upward": {"azimuth": args.upward_az, "elevation": args.upward_el, "distance": args.upward_dist},
                "top": {"azimuth": args.top_az, "elevation": args.top_el, "distance": args.top_dist},
            },
            "wall_s": time.monotonic() - t0,
        }
        args.out_metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote metrics: {args.out_metrics}", flush=True)


if __name__ == "__main__":
    main()
