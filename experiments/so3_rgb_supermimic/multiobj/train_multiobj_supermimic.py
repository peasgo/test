"""Train single-stage Cross-Object Image-Goal SO(3) + 4ch D405 RGB-D SuperMimic
on Revo3 U21 Left (24 diverse train objects, 12D privileged xi_obj for WM/Critic only,
spherical-compatible DeltaVisHead, and zero-privileged ImageGoalMultiObjActor).
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import copy
import json
import math
import os
from pathlib import Path
import sys
import time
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

from pure_yaw_dr import add_pure_yaw_dr_args
from train_so3_rgb_supermimic import pick_idle_gpu


def proprio_3x(
    q: torch.Tensor,
    cmd: torch.Tensor,
    prev_a: torch.Tensor,
    q_default: torch.Tensor,
    *,
    noise_std: float = 0.0,
) -> torch.Tensor:
    """Strictly non-privileged 63D proprioception: [q_meas - q_default (21), cmd - q_default (21), prev_act (21)]."""
    import torch

    q_rel = (q - q_default) + (torch.randn_like(q) * noise_std if noise_std > 0.0 else 0.0)
    return torch.cat((q_rel, cmd - q_default, prev_a), dim=-1)


def _fixed24_replay_pose_metrics(batch, or6_slice, nj):
    """Physical SO(3) errors against labels from the same replay frame, including after a goal switch."""
    import torch
    from multiobj.fixed24_readout import aligned_rotation
    from so3_rgb_task import quat_to_matrix, rot6d_to_matrix

    wrist_obs = aligned_rotation(batch["z_seq"][:, -1])
    goal_obs = aligned_rotation(batch["g_seq"][:, -1])
    wrist_true = rot6d_to_matrix(batch["s_seq"][:, -1, or6_slice])
    goal_true = quat_to_matrix(batch["info_seq"][:, -1, nj + 3 : nj + 7])
    measurements = (
        ("wrist", wrist_obs, wrist_true),
        ("goal", goal_obs, goal_true),
        ("relative", goal_obs @ wrist_obs.mT, goal_true @ wrist_true.mT),
    )
    metrics = {}
    for name, measured, truth in measurements:
        residual = measured @ truth.mT
        skew = residual - residual.mT
        two_sin = torch.linalg.vector_norm(skew[..., (2, 0, 1), (1, 2, 0)], dim=-1)
        two_cos = residual.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0
        degrees = torch.atan2(two_sin, two_cos).rad2deg()
        metrics[f"fixed24_{name}_deg"] = degrees.mean().item()
        metrics[f"fixed24_{name}_p90_deg"] = torch.quantile(degrees, 0.9).item()
        metrics[f"fixed24_{name}_within2_frac"] = (degrees <= 2.0).float().mean().item()
    return metrics


def _pick_fixed24_goal(current, previous_goal, candidates, counts, min_angle, max_angle):
    """Uniformly select a different cached target in range. Empty rows have no continuation."""
    import torch
    from so3_task import geodesic_error

    current_dist = geodesic_error(current[:, None, :].expand_as(candidates), candidates)
    old_goal_dist = geodesic_error(previous_goal[:, None, :].expand_as(candidates), candidates)
    slots = torch.arange(candidates.shape[1], device=candidates.device)
    valid = (
        (slots < counts[:, None]) & (current_dist >= min_angle)
        & (current_dist <= max_angle) & (old_goal_dist > 1e-4)
    )
    picks = torch.rand_like(current_dist).masked_fill(~valid, -1.0).argmax(dim=1)
    return picks, valid.any(dim=1)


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
    ap.add_argument("command", nargs="?", choices=("train",), default="train")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--gpu", default="auto")
    ap.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-admit-wait", action="store_true")

    ap.add_argument("--envs", type=int, default=768)
    ap.add_argument("--updates", type=int, default=None)
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--episode-seconds", type=float, default=20.0)
    ap.add_argument("--replay", type=int, default=600)
    ap.add_argument("--replay-device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--wm-k", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--starts", type=int, default=2048)
    ap.add_argument("--reset-start-frac", type=float, default=0.18)
    ap.add_argument("--wm-steps", type=int, default=10)
    ap.add_argument("--wm-batch", type=int, default=1536)
    ap.add_argument("--wm-hidden", type=str, default="1024,1024,1024")
    ap.add_argument("--wm-film", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--wm-only", type=int, default=200)
    ap.add_argument("--critic-warmup", type=int, default=50)
    ap.add_argument("--closed-loop-warmup-updates", type=int, default=150)
    ap.add_argument("--closed-loop-dir-thresh", type=float, default=0.15)
    ap.add_argument("--closed-loop-w3d-thresh", type=float, default=0.60)
    ap.add_argument("--closed-loop-hold-updates", type=int, default=100)
    ap.add_argument("--closed-loop-max-drops", type=float, default=3.5)
    ap.add_argument("--warmstart-wm-ckpt", type=Path, default=None)
    ap.add_argument("--warmstart-actor-ckpt", type=Path, default=None)
    ap.add_argument("--warmstart-critic", action="store_true",
                    help="Initialize both value networks from the critic in --warmstart-wm-ckpt.")
    ap.add_argument("--critic-bootstrap-start", type=int, default=0)
    ap.add_argument("--critic-bootstrap-ramp", type=int, default=0)
    ap.add_argument("--utd", type=float, default=0.4)
    ap.add_argument("--warmup", type=int, default=64)
    ap.add_argument("--warmup-noise", type=float, default=0.18)
    ap.add_argument("--noise", type=float, default=0.09)
    ap.add_argument("--noise-final", type=float, default=0.05)
    ap.add_argument("--noise-anneal-updates", type=int, default=500)
    ap.add_argument("--clean-eval-frac", type=float, default=0.25)
    ap.add_argument("--ou-rho", type=float, default=0.82)
    ap.add_argument("--gait-explore-frac", type=float, default=0.20)
    ap.add_argument("--gait-explore-final-frac", type=float, default=0.10)
    ap.add_argument("--gait-taper-w3d-thresh", type=float, default=0.60)
    ap.add_argument("--gait-explore-warmup-updates", type=int, default=400)
    ap.add_argument("--gait-explore-amp", type=float, default=0.85)
    ap.add_argument("--dyn-sample-frac", type=float, default=0.60)
    ap.add_argument("--dyn-min-deg", type=float, default=8.0)
    ap.add_argument("--dyn-weight-scale", type=float, default=3.0)
    ap.add_argument("--wm-term-frac", type=float, default=0.05)
    ap.add_argument("--obs-noise", type=float, default=0.01)
    ap.add_argument("--imag-noise", type=float, default=0.04)
    ap.add_argument("--imag-noise-final", type=float, default=0.015)
    ap.add_argument("--imag-noise-updates", type=int, default=4500)

    # Vision + Image-Goal Readout
    ap.add_argument("--d-z", type=int, choices=(128, 192), default=192)
    ap.add_argument("--obs-window", type=int, default=4)
    ap.add_argument("--use-gru", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--gru-hidden", type=int, default=256)
    ap.add_argument("--multi-frame-vis", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--vis-chunk-size", type=int, default=256)
    ap.add_argument("--fixed24-readout", type=Path, help="Released fixed-object RGB-D reader directory or ZIP.")
    ap.add_argument("--vis-encoder-ckpt", type=Path, default=None)
    ap.add_argument("--use-vis-readout", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--imag-vis-mode", choices=("se3_geo", "delta_g"), default="delta_g")
    ap.add_argument("--collect-vis-mode", choices=("live_rgbd", "se3_cal"), default="live_rgbd")
    ap.add_argument("--vis-grad-mode", choices=("detached", "closed_loop"), default="closed_loop")
    ap.add_argument("--dg-width", type=int, default=1024)
    ap.add_argument("--dg-horizon", type=int, default=0)
    ap.add_argument("--w-vis", type=float, default=1.0)
    ap.add_argument("--w-vis-raw", type=float, default=0.02)
    ap.add_argument("--w-dg-rel", type=float, default=0.50)
    ap.add_argument("--w-dg-cont", type=float, default=0.50)
    ap.add_argument("--w-dg-shape", type=float, default=0.50)
    ap.add_argument("--w-dg-temp", type=float, default=0.25)
    ap.add_argument("--w-term", type=float, default=1.0)
    ap.add_argument("--tb", action=argparse.BooleanOptionalAction, default=True)

    # Camera + 4ch Depth
    ap.add_argument("--img-height", type=int, default=DEFAULT_MULTIOBJ_HW[0])
    ap.add_argument("--img-width", type=int, default=DEFAULT_MULTIOBJ_HW[1])
    ap.add_argument("--d405-fovy", type=float, default=D405_FOVY_DEG)
    ap.add_argument("--d405-pos-jitter-mm", type=float, default=3.0)
    ap.add_argument("--d405-rot-jitter-deg", type=float, default=2.0)
    ap.add_argument("--depth-mask-max-m", type=float, default=0.25)
    ap.add_argument("--photometric-aug", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--untextured-prob", type=float, default=0.0)
    ap.add_argument("--atlas-count", type=int, default=None,
                    help="Number of procedural texture atlases shared by the training and goal scenes (default 8).")
    ap.add_argument("--atlas-seed", type=int, default=None,
                    help="Override the split's procedural texture seed in the training and goal scenes.")

    # Opt
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--actor-lr", type=float, default=1.5e-4)
    ap.add_argument("--critic-lr", type=float, default=2e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--ckpt-every", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")

    # Hardware plant & calibration
    ap.add_argument("--plant-archive", type=Path, default=DEFAULT_PLANT_ARCHIVE)
    ap.add_argument("--plant-parameter-dir", type=Path, default=DEFAULT_PLANT_PARAM_DIR)
    ap.add_argument("--hardware-calibration", type=Path, default=DEFAULT_CALIBRATION)
    ap.add_argument("--hardware-calibration-multiboot", type=Path, default=DEFAULT_CALIBRATION_MULTIBOOT)
    ap.add_argument("--calibration-bias-margin-deg", type=float, default=0.5)
    ap.add_argument("--calibration-ramp-mean", action="store_true")
    ap.add_argument("--zero-bias-start-scale", type=float, default=0.35)
    ap.add_argument("--zero-bias-hold-updates", type=int, default=0)
    ap.add_argument("--zero-bias-ramp-updates", type=int, default=1500)
    ap.add_argument("--delta-max-rad", type=float, default=0.07)
    ap.add_argument("--joint-limit-mode", default="j4-corrected")
    ap.add_argument("--joint-limit-reserve-deg", type=float, default=7.8)
    ap.add_argument("--joint-command-inset-deg", type=float, default=6.55)
    ap.add_argument("--thumb-mcp-command-max-deg", type=float, default=39.0)
    ap.add_argument("--j4-command-min-deg", type=float, default=-11.0)
    ap.add_argument("--middle-mpr-command-max-deg", type=float, default=14.5)
    ap.add_argument("--actuator-torque-scale", type=float, default=1.0)

    # SO(3) task & safety weights
    ap.add_argument("--goal-tol-rad", type=float, default=0.25)
    ap.add_argument("--hold-steps", type=int, default=2)
    ap.add_argument("--goal-timeout-s", type=float, default=8.0)
    ap.add_argument("--goal-min-angle-deg", type=float, default=45.0)
    ap.add_argument("--goal-max-angle-deg", type=float, default=165.0)
    ap.add_argument("--goal-curr-levels", type=str, default="45,75,110,150,180")
    ap.add_argument("--goal-tol-curr-deg", type=str, default="35,25,18")
    ap.add_argument("--goal-max-curr-deg", type=str, default="")
    ap.add_argument("--goal-curr-min-actor-updates", type=int, default=150)
    ap.add_argument("--goal-curr-dir-thresh", type=float, default=0.16)
    ap.add_argument("--goal-curr-gpm-thresh", type=float, default=2.2)
    ap.add_argument("--goal-curr-max-drops", type=float, default=1.2)
    ap.add_argument("--full-so3-prob", type=float, default=0.15)
    ap.add_argument("--w-prog", type=float, default=8.0)
    ap.add_argument("--omega-clip", type=float, default=2.5)
    ap.add_argument("--w-alive", type=float, default=0.6)
    ap.add_argument("--w-align", type=float, default=0.5)
    ap.add_argument("--w-prec", type=float, default=2.0)
    ap.add_argument("--prec-scale", type=float, default=0.35)
    ap.add_argument("--w-reach", type=float, default=2.0)
    ap.add_argument("--w-complete", type=float, default=3.0)
    ap.add_argument("--w-ortho", type=float, default=-0.35)
    ap.add_argument("--w-pos-drift", type=float, default=120.0)
    ap.add_argument("--pos-free-m", type=float, default=0.015)
    ap.add_argument("--w-z-drop", type=float, default=0.0)
    ap.add_argument("--z-drop-free-m", type=float, default=0.010)
    ap.add_argument("--w-linvel", type=float, default=-0.3)
    ap.add_argument("--w-pose", type=float, default=-0.15)
    ap.add_argument("--pose-tol", type=float, default=0.35)
    ap.add_argument("--w-fall", type=float, default=-15.0)
    ap.add_argument("--w-act-rate", type=float, default=-0.01)
    ap.add_argument("--w-time-pen", type=float, default=-0.15)

    ap.add_argument("--effort-weight", type=float, default=0.20)
    ap.add_argument("--effort-budget", type=float, default=0.65)
    ap.add_argument("--effort-peak-weight", type=float, default=3.0)
    ap.add_argument("--effort-peak-budget", type=float, default=0.68)
    ap.add_argument("--joint-margin-deg", type=float, default=2.2)
    ap.add_argument("--joint-margin-weight", type=float, default=0.06)
    ap.add_argument("--thumb-clearance-weight", type=float, default=0.15)
    ap.add_argument("--thumb-clearance-mm", type=float, default=1.5)
    ap.add_argument("--self-contact-weight", type=float, default=2.5)
    ap.add_argument("--term-drop-penalty", type=float, default=80.0)
    ap.add_argument("--safety-start-scale", type=float, default=0.15)
    ap.add_argument("--safety-ramp-updates", type=int, default=1000)
    ap.add_argument("--safety-gate-dir-thresh", type=float, default=0.18)
    ap.add_argument("--safety-gate-w3d-thresh", type=float, default=0.65)
    ap.add_argument("--safety-gate-hold-updates", type=int, default=50)
    ap.add_argument("--safety-anneal-start-scale", type=float, default=0.05)
    ap.add_argument("--safety-anneal-updates", type=int, default=600)
    ap.add_argument("--safety-max-scale", type=float, default=0.85)
    ap.add_argument("--safety-force-unlock-actor-updates", type=int, default=200)
    ap.add_argument("--actor-out-init-gain", type=float, default=0.0)
    ap.add_argument("--actor-steps-per-update", type=int, default=1)
    ap.add_argument("--stall-steps", type=int, default=32)
    ap.add_argument("--stall-min-prog-deg", type=float, default=6.0)
    ap.add_argument("--stall-max-pos-m", type=float, default=0.055)
    ap.add_argument("--w-pre-tanh", type=float, default=0.001)
    ap.add_argument("--critic-boot-grad-ratio", type=float, default=0.30)

    add_pure_yaw_dr_args(ap)
    return ap


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    import warp as wp

    from dexterity.numerics import NumericalProgress, require_finite_model_state
    from finetune_safety import ThumbPalmClearance, clearance_cost, effort_cost, effort_peak_cost
    from in_hand_rotation_mjlab.world_model import record as R
    from in_hand_rotation_mjlab.world_model.model import CommandMap, quat_log
    from in_hand_rotation_mjlab.world_model.policy import Critic
    from mjlab.utils.lab_api.math import quat_apply
    if args.self_contact_weight > 0:
        sys.path.insert(0, str(YAW_V10))
        try:
            from operating_safety_monitor import OperatingSafetyMonitor
        finally:
            sys.path.pop(0)
    else:
        OperatingSafetyMonitor = None
    import so3_task
    from upstream_env import JOINTS, context_full, read_plant

    from so3_rgb_task import (
        D405PhotometricAugmenter,
        REW_NAMES,
        RGBReplayBuffer,
        RollingObsWindow,
        SO3RGBTask,
        SO3StateError,
        SO3WorldModel,
        geodesic_error_matrix,
        matrix_to_quat,
        geodesic_error_rot6d,
        matrix_to_rot6d,
        quat_to_matrix,
        rot6d_to_matrix,
        state_quat_to_rot6d,
        state_rot6d_to_quat,
        state_slices_rot6d,
    )
    from vis_networks import TrajectoryGradTracker
    from multiobj.multiobj_env import (
        DELTA_D_SCALE_M,
        NOMINAL_D_PALM_M,
        OpenPalmGoalEnv,
        build_multiobj_rgb_env,
        read_d405_rgbd_4ch,
    )
    from multiobj.fixed24_readout import Fixed24Readout, aligned_rotation
    from multiobj.multiobj_networks import (
        Fixed24CalibratedReadout,
        Fixed24ImaginedReadout,
        ImageGoalMultiObjActor,
        ImaginedVisualReadout,
        MultiObjDeltaVisHead,
        VisualEncoder4Ch,
        _state_err_per_sample,
        compute_multiobj_wm_and_vis_loss,
        unit_vec,
    )
    from multiobj.object_pool import OBJ_XI_DIM

    if args.smoke:
        if args.updates is None:
            args.updates = 20
        args.envs = min(args.envs, 16)
        args.starts = min(args.starts, 32)
        args.wm_batch = min(args.wm_batch, 32)
        args.wm_steps = min(args.wm_steps, 4)
        args.wm_only = min(args.wm_only, 4)
        args.critic_warmup = min(args.critic_warmup, 3)
        args.closed_loop_warmup_updates = min(args.closed_loop_warmup_updates, 3)
        args.warmup = max(min(args.warmup, 20), args.wm_k + args.obs_window + 2)
        args.replay = min(args.replay, 128)
        args.log_every = min(args.log_every, 5)
    if args.updates is None:
        args.updates = 25000
    if getattr(args, "atlas_count", None) is not None and args.atlas_count < 1:
        raise ValueError("--atlas-count must be positive")
    if getattr(args, "atlas_seed", None) is not None and args.atlas_seed < 0:
        raise ValueError("--atlas-seed must be nonnegative")
    if args.warmstart_critic and args.warmstart_wm_ckpt is None:
        raise ValueError("--warmstart-critic requires --warmstart-wm-ckpt")
    fixed24 = args.fixed24_readout is not None
    args.fixed24_appearance = fixed24
    use_se3_cal_collect = bool(getattr(args, "collect_vis_mode", "live_rgbd") == "se3_cal")
    fixed24_live = fixed24 and not use_se3_cal_collect
    if fixed24:
        if args.vis_encoder_ckpt:
            raise ValueError("The fixed24 reader replaces --vis-encoder-ckpt.")
        if (args.img_height, args.img_width) != Fixed24Readout.img_hw or abs(args.d405_fovy - 63.0) > 1e-5 or abs(args.depth_mask_max_m - .25) > 1e-6:
            raise ValueError("The calibrated fixed24 camera requires 96x128 RGB-D, 63 degree vertical FOV and .25 m foreground range.")
        args.imag_vis_mode = "se3_geo"
        args.atlas_seed, args.atlas_count, args.untextured_prob = 1234, 8, 0.0
        args.photometric_aug = False
        args.d_z = Fixed24Readout.d_z
    if use_se3_cal_collect and args.imag_vis_mode != "se3_geo":
        raise ValueError("--collect-vis-mode se3_cal requires --imag-vis-mode se3_geo")

    out = Path(args.out or (PARENT / "runs" / time.strftime("so3_multiobj_%Y%m%d_%H%M%S"))).resolve()
    ckpt_dir = out / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    (out / "train_config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    dev = args.device
    wp.config.kernel_cache_dir = os.environ.get("WARP_CACHE_PATH", "/tmp/warp_cache")
    wp.set_device(dev)

    curr_levels = [float(v) for v in args.goal_curr_levels.split(",") if v.strip()]
    tol_curr_levels = [float(v) for v in str(getattr(args, "goal_tol_curr_deg", "")).split(",") if v.strip()]
    max_curr_levels = [float(v) for v in str(getattr(args, "goal_max_curr_deg", "")).split(",") if v.strip()]
    use_tol_curr = len(tol_curr_levels) > 0
    curr_level = 0
    level_start_actor_up = 0
    ema_dir = 0.0
    ema_omega_3d = 0.0
    ema_gpm = 0.0
    ema_drops = 0.0
    ema_stalls = 0.0
    min_goal_rad_cfg = math.radians(max(60.0, args.goal_min_angle_deg) if use_tol_curr else args.goal_min_angle_deg)
    max_goal_rad_cfg = math.radians(float(getattr(args, "goal_max_angle_deg", 165.0)))

    def curr_max_angle_rad() -> float:
        if use_tol_curr:
            if max_curr_levels:
                return math.radians(max_curr_levels[min(curr_level, len(max_curr_levels) - 1)])
            return max_goal_rad_cfg
        return math.radians(curr_levels[curr_level])

    def curr_min_angle_rad() -> float:
        if use_tol_curr:
            return min_goal_rad_cfg
        return math.radians(25.0) if curr_levels[curr_level] <= 60.0 else min_goal_rad_cfg

    class BlindFingerGaitExplorer:
        """Strictly zero-privileged periodic alternating finger-gaiting explorer.
        Generates smooth multi-axis sinusoidal tripod/wave finger commands across all 3 SO(3) axes
        using ONLY internal step counters, per-env random phase/frequency/mode, and weak proprioceptive
        cmd centering (ZERO object pose, velocity, xi, or goal access).
        """

        def __init__(self, n_envs: int, nj: int, dt: float, device: str | torch.device, amp: float = 0.85):
            self.n_envs = int(n_envs)
            self.nj = int(nj)
            self.dt = float(dt)
            self.device = torch.device(device)
            self.amp = float(amp)
            self.step_cnt = torch.zeros(self.n_envs, dtype=torch.long, device=self.device)
            self.mode = torch.randint(0, 6, (self.n_envs,), dtype=torch.long, device=self.device)
            self.freq_hz = 0.65 + 0.70 * torch.rand(self.n_envs, device=self.device)
            self.phase = (2.0 * math.pi) * torch.rand(self.n_envs, device=self.device)
            self.amp_scale = 0.75 + 0.45 * torch.rand(self.n_envs, device=self.device)
            self.joint_gain = 0.65 + 0.70 * torch.rand(self.n_envs, self.nj, device=self.device)

        @torch.no_grad()
        def reset_envs(self, env_ids: torch.Tensor) -> None:
            if env_ids.numel() == 0:
                return
            k = int(env_ids.numel())
            self.step_cnt[env_ids] = 0
            self.mode[env_ids] = torch.randint(0, 6, (k,), dtype=torch.long, device=self.device)
            self.freq_hz[env_ids] = 0.65 + 0.70 * torch.rand(k, device=self.device)
            self.phase[env_ids] = (2.0 * math.pi) * torch.rand(k, device=self.device)
            self.amp_scale[env_ids] = 0.75 + 0.45 * torch.rand(k, device=self.device)
            self.joint_gain[env_ids] = 0.65 + 0.70 * torch.rand(k, self.nj, device=self.device)

        @torch.no_grad()
        def step(self, cmd_rel_default: torch.Tensor) -> torch.Tensor:
            rerand = (self.step_cnt > 0) & ((self.step_cnt % 40) == 0)
            if rerand.any():
                ids_m = rerand.nonzero(as_tuple=False).squeeze(-1)
                km = int(ids_m.numel())
                self.mode[ids_m] = torch.randint(0, 6, (km,), dtype=torch.long, device=self.device)
                self.freq_hz[ids_m] = 0.65 + 0.70 * torch.rand(km, device=self.device)
                self.joint_gain[ids_m] = 0.65 + 0.70 * torch.rand(km, self.nj, device=self.device)
            theta = (2.0 * math.pi) * self.freq_hz * (self.step_cnt.float() * self.dt) + self.phase
            s = torch.sin(theta)
            c = torch.cos(theta)
            self.step_cnt.add_(1)

            wave = torch.zeros(self.n_envs, self.nj, device=self.device, dtype=cmd_rel_default.dtype)
            yaw_mask = (self.mode == 0) | (self.mode == 1)
            pitch_mask = (self.mode == 2) | (self.mode == 3)
            roll_mask = (self.mode == 4) | (self.mode == 5)
            sgn = torch.where((self.mode % 2) == 0, 1.0, -1.0)

            if yaw_mask.any():
                m = yaw_mask
                sg = sgn[m]
                sm, cm = s[m], c[m]
                for j in (5, 9, 13, 17):
                    wave[m, j] = sg * sm
                for j in (6, 7, 14, 15):
                    wave[m, j] = cm
                for j in (10, 11, 18, 19):
                    wave[m, j] = -cm
                wave[m, 0] = -sg * sm
                wave[m, 1] = -sg * 0.8 * sm
                wave[m, 2] = 0.8 * cm
                wave[m, 3] = 0.8 * cm

            if pitch_mask.any():
                m = pitch_mask
                sg = sgn[m]
                sm, cm = s[m], c[m]
                for j in (6, 10, 14, 18):
                    wave[m, j] = sm
                for j in (7, 8, 11, 12, 15, 16, 19, 20):
                    wave[m, j] = sg * cm
                wave[m, 0] = -sm
                wave[m, 2] = -sm
                wave[m, 3] = -sg * cm
                wave[m, 4] = -sg * cm

            if roll_mask.any():
                m = roll_mask
                sg = sgn[m]
                sm, cm = s[m], c[m]
                for j in (6, 7, 10, 11):
                    wave[m, j] = sm
                for j in (5, 9):
                    wave[m, j] = sg * cm
                for j in (14, 15, 18, 19):
                    wave[m, j] = -sm
                for j in (13, 17):
                    wave[m, j] = sg * cm
                wave[m, 0] = -sg * cm
                wave[m, 1] = -sg * cm
                wave[m, 2] = 0.7 * sm
                wave[m, 3] = 0.7 * sm

            # Gentle proprioceptive centering prevents joint-limit saturation across multi-second waves
            return (self.amp * self.amp_scale[:, None] * (wave * self.joint_gain) - 0.25 * cmd_rel_default).clamp(-1.0, 1.0)

    class MultiObjReplayBuffer(RGBReplayBuffer):
        def __init__(self, *r_args, dyn_k: int = 8, or6_slice: slice = slice(66, 72), gru_hidden: int = 0, **r_kwargs):
            super().__init__(*r_args, **r_kwargs)
            self.dyn_k = max(1, int(dyn_k))
            self.or6_slice = or6_slice
            self.gru_hidden = max(0, int(gru_hidden))
            self.obj_idx = torch.zeros(self.capacity, self.n_envs, device=self.device, dtype=torch.long)
            self.mat_idx = torch.zeros(self.capacity, self.n_envs, device=self.device, dtype=torch.long)
            self.rot_k_deg = torch.zeros(self.capacity, self.n_envs, device=self.device, dtype=torch.float32)
            self.ep_age = torch.zeros(self.capacity, self.n_envs, device=self.device, dtype=torch.int16)
            self._cur_age = torch.zeros(self.n_envs, device=self.device, dtype=torch.int16)
            self.h_actor = (
                torch.zeros(self.capacity, self.n_envs, self.gru_hidden, device=self.device, dtype=torch.float16)
                if self.gru_hidden > 0
                else None
            )

            self.pdrop_cap = 2048
            self.pdrop_k = self.dyn_k
            d_s = self.s.shape[-1]
            d_a = self.a.shape[-1]
            d_x = self.xi.shape[-1]
            self.pdrop_s_seq = torch.zeros(self.pdrop_cap, self.pdrop_k + 1, d_s, device=self.device, dtype=torch.float32)
            self.pdrop_a_seq = torch.zeros(self.pdrop_cap, self.pdrop_k, d_a, device=self.device, dtype=torch.float32)
            self.pdrop_xi = torch.zeros(self.pdrop_cap, d_x, device=self.device, dtype=torch.float32)
            self.pdrop_valid = torch.zeros(self.pdrop_cap, self.pdrop_k, device=self.device, dtype=torch.float32)
            self.pdrop_drop = torch.zeros(self.pdrop_cap, self.pdrop_k, device=self.device, dtype=torch.float32)
            self.pdrop_head = 0
            self.pdrop_size = 0

        def add_multiobj_step(
            self,
            *,
            obj_idx: torch.Tensor,
            mat_idx: torch.Tensor,
            h_actor: torch.Tensor | None = None,
            **kwargs,
        ) -> None:
            idx = self.head
            done_in = kwargs["done"].to(self.device).bool()
            drop_in = kwargs["drop"].to(self.device).bool()
            sn_in = kwargs.get("s_next")
            self.ep_age[idx] = self._cur_age
            self.add_step(**kwargs)
            self._cur_age = torch.where(done_in, torch.zeros_like(self._cur_age), (self._cur_age + 1).clamp_max(30000))
            self.obj_idx[idx] = obj_idx.to(self.device)
            self.mat_idx[idx] = mat_idx.to(self.device)
            if self.h_actor is not None and h_actor is not None:
                self.h_actor[idx] = h_actor.to(self.device, dtype=torch.float16)
            self.rot_k_deg[idx].zero_()
            if self.size > self.dyn_k:
                prev_idx = (idx - self.dyn_k) % self.capacity
                same_ep = (self.ep[prev_idx] == self.ep[idx]) & (self.ep[idx] >= 0)
                rot_deg = geodesic_error_rot6d(self.s[idx, :, self.or6_slice], self.s[prev_idx, :, self.or6_slice]) * (180.0 / math.pi)
                self.rot_k_deg[prev_idx] = torch.where(same_ep, rot_deg, torch.zeros_like(rot_deg))
            if bool(drop_in.any().item()) and sn_in is not None:
                sn_dev = sn_in.to(self.device)
                max_back = min(self.size, self.pdrop_k)
                for eid in drop_in.nonzero(as_tuple=False).squeeze(-1).tolist():
                    ep_id = int(self.ep[idx, eid].item())
                    slots = [idx]
                    for b in range(1, max_back):
                        prev_slot = (idx - b) % self.capacity
                        if int(self.ep[prev_slot, eid].item()) == ep_id and not bool(self.done[prev_slot, eid].item()):
                            slots.append(prev_slot)
                        else:
                            break
                    slots.reverse()
                    m = len(slots)
                    w = self.pdrop_head
                    self.pdrop_s_seq[w].zero_()
                    self.pdrop_a_seq[w].zero_()
                    self.pdrop_valid[w].zero_()
                    self.pdrop_drop[w].zero_()
                    sl_t = torch.tensor(slots, dtype=torch.long, device=self.device)
                    self.pdrop_s_seq[w, :m] = self.s[sl_t, eid]
                    self.pdrop_s_seq[w, m:] = sn_dev[eid]
                    self.pdrop_a_seq[w, :m] = self.a[sl_t, eid]
                    self.pdrop_xi[w] = self.xi[slots[0], eid]
                    self.pdrop_valid[w, :m] = 1.0
                    self.pdrop_drop[w, m - 1] = 1.0
                    self.pdrop_head = (w + 1) % self.pdrop_cap
                    self.pdrop_size = min(self.pdrop_cap, self.pdrop_size + 1)

        @torch.no_grad()
        def sample_pre_drop_windows(self, batch_size: int) -> dict[str, torch.Tensor] | None:
            if self.pdrop_size <= 0 or batch_size <= 0:
                return None
            n = min(int(batch_size), self.pdrop_size)
            pick = torch.randint(0, self.pdrop_size, (n,), device=self.device)
            return {
                "s_seq": self.pdrop_s_seq[pick],
                "a_seq": self.pdrop_a_seq[pick],
                "xi": self.pdrop_xi[pick],
                "valid": self.pdrop_valid[pick],
                "drop_seq": self.pdrop_drop[pick],
            }

        @torch.no_grad()
        def dynamic_stats(self, horizon: int, history_len: int = 1, dyn_min_deg: float = 8.0) -> tuple[float, float]:
            mask = self._valid_window_mask(horizon, history_len)
            if mask.numel() == 0 or not bool(mask.any().item()):
                return 0.0, 0.0
            need_back = history_len - 1
            oldest = self._oldest_t()
            taus = torch.arange(need_back, need_back + mask.shape[0], device=self.device)
            t_start = (oldest + taus) % self.capacity
            vals = self.rot_k_deg[t_start][mask]
            return float(vals.mean().item()), float((vals >= float(dyn_min_deg)).float().mean().item())

        @torch.no_grad()
        def sample_windows(
            self,
            batch_size: int,
            horizon: int,
            history_len: int = 1,
            dyn_frac: float = 0.0,
            dyn_min_deg: float = 8.0,
            reset_start_frac: float = 0.0,
        ) -> dict[str, torch.Tensor]:
            if float(reset_start_frac) > 0.0 and horizon == 1 and self.size > 2:
                oldest = self._oldest_t()
                taus0 = torch.arange(0, self.size - 1, device=self.device)
                t0 = (oldest + taus0) % self.capacity
                t1 = (oldest + taus0 + 1) % self.capacity
                res_mask = (self.ep[t0] >= 0) & (self.ep_age[t0] == 0) & (~self.done[t0]) & (self.ep[t1] == self.ep[t0])
                res_coords = res_mask.nonzero(as_tuple=False)
                if res_coords.shape[0] > 0:
                    n_res = min(batch_size // 2, max(1, int(round(batch_size * float(reset_start_frac)))))
                    n_reg = batch_size - n_res
                    pick_r = torch.randint(0, res_coords.shape[0], (n_res,), device=self.device)
                    chosen_r = res_coords[pick_r]
                    t_r0 = t0[chosen_r[:, 0]]
                    t_r1 = t1[chosen_r[:, 0]]
                    e_r = chosen_r[:, 1]
                    t_fut_r = torch.stack((t_r0, t_r1), dim=1)
                    e_fut_r = e_r.unsqueeze(1).expand(-1, 2)
                    res_b = {
                        "s_seq": self.s[t_fut_r, e_fut_r],
                        "o_prop_seq": self.o_prop[t_fut_r, e_fut_r],
                        "z_seq": self.z[t_fut_r, e_fut_r],
                        "g_seq": self.g[t_fut_r, e_fut_r],
                        "a_seq": self.a[t_r0, e_r].unsqueeze(1),
                        "prev_a": torch.zeros_like(self.a[t_r0, e_r]),
                        "r_seq": self.r[t_r0, e_r].unsqueeze(1),
                        "done_seq": self.done[t_fut_r, e_fut_r],
                        "xi": self.xi[t_r0, e_r],
                        "info_seq": self.info[t_fut_r, e_fut_r],
                        "o_prop_hist": self.o_prop[t_r0, e_r].unsqueeze(1).expand(-1, history_len, -1).clone(),
                        "z_hist": self.z[t_r0, e_r].unsqueeze(1).expand(-1, history_len, -1).clone(),
                        "obj_idx": self.obj_idx[t_r0, e_r],
                        "mat_idx": self.mat_idx[t_r0, e_r],
                    }
                    if self.plant is not None:
                        res_b["plant"] = self.plant[t_r0, e_r]
                    if self.self_contact is not None:
                        res_b["self_contact_seq"] = self.self_contact[t_r0, e_r].unsqueeze(1)
                    if self.h_actor is not None:
                        res_b["h0"] = torch.zeros(n_res, self.gru_hidden, device=self.device, dtype=torch.float32)
                    if n_reg <= 0:
                        return res_b
                    reg_b = self.sample_windows(
                        n_reg, horizon, history_len=history_len, dyn_frac=dyn_frac, dyn_min_deg=dyn_min_deg, reset_start_frac=0.0
                    )
                    return {k: torch.cat((reg_b[k], res_b[k]), dim=0) for k in reg_b}

            mask = self._valid_window_mask(horizon, history_len)
            coords = mask.nonzero(as_tuple=False)
            if coords.numel() == 0:
                raise RuntimeError(f"No valid replay windows yet (size={self.size}, horizon={horizon}, L={history_len})")
            need_back = history_len - 1
            oldest = self._oldest_t()
            chosen = None
            if float(dyn_frac) > 0.0 and horizon >= self.dyn_k and mask.shape[0] > 0:
                taus = torch.arange(need_back, need_back + mask.shape[0], device=self.device)
                t_start = (oldest + taus) % self.capacity
                dyn_coords = (mask & (self.rot_k_deg[t_start] >= float(dyn_min_deg))).nonzero(as_tuple=False)
                if dyn_coords.shape[0] > 0:
                    n_dyn = min(batch_size, max(0, int(round(batch_size * float(dyn_frac)))))
                    n_uni = batch_size - n_dyn
                    parts = []
                    if n_dyn > 0:
                        parts.append(dyn_coords[torch.randint(0, dyn_coords.shape[0], (n_dyn,), device=self.device)])
                    if n_uni > 0:
                        parts.append(coords[torch.randint(0, coords.shape[0], (n_uni,), device=self.device)])
                    chosen = torch.cat(parts, dim=0)
                    chosen = chosen[torch.randperm(batch_size, device=self.device)]
            if chosen is None:
                pick = torch.randint(0, coords.shape[0], (batch_size,), device=self.device)
                chosen = coords[pick]
            tau = chosen[:, 0] + need_back
            env_idx = chosen[:, 1]

            t_fut = (oldest + tau.unsqueeze(1) + torch.arange(horizon + 1, device=self.device).unsqueeze(0)) % self.capacity
            e_fut = env_idx.unsqueeze(1).expand(-1, horizon + 1)
            hist_offsets = torch.arange(-need_back, 1, device=self.device).unsqueeze(0)
            t_hist = (oldest + tau.unsqueeze(1) + hist_offsets) % self.capacity
            e_hist = env_idx.unsqueeze(1).expand(-1, history_len)
            prev_a = self.a[(oldest + tau - 1) % self.capacity, env_idx] if history_len >= 2 else torch.zeros_like(self.a[t_fut[:, 0], env_idx])

            out_b = {
                "s_seq": self.s[t_fut, e_fut],
                "o_prop_seq": self.o_prop[t_fut, e_fut],
                "z_seq": self.z[t_fut, e_fut],
                "g_seq": self.g[t_fut, e_fut],
                "a_seq": self.a[t_fut[:, :-1], e_fut[:, :-1]],
                "prev_a": prev_a,
                "r_seq": self.r[t_fut[:, :-1], e_fut[:, :-1]],
                "done_seq": self.done[t_fut, e_fut],
                "xi": self.xi[t_fut[:, 0], env_idx],
                "info_seq": self.info[t_fut, e_fut],
                "o_prop_hist": self.o_prop[t_hist, e_hist],
                "z_hist": self.z[t_hist, e_hist],
                "obj_idx": self.obj_idx[t_fut[:, 0], env_idx],
                "mat_idx": self.mat_idx[t_fut[:, 0], env_idx],
            }
            if self.plant is not None:
                out_b["plant"] = self.plant[t_fut[:, 0], env_idx]
            if self.self_contact is not None:
                out_b["self_contact_seq"] = self.self_contact[t_fut[:, :-1], e_fut[:, :-1]]
            if self.h_actor is not None:
                out_b["h0"] = self.h_actor[t_fut[:, 0], env_idx].float()
            return out_b

    with ExitStack() as stack:
        if args.device.startswith("cuda") and not args.skip_admit_wait:
            from monitoring.evaluate_yaw_checkpoint import admit
            from portable import select_gpu

            gpu_idx = int(os.environ.get("YAW_GPU", pick_idle_gpu(args.gpu)))
            uuid = os.environ.get("YAW_GPU_UUID") or select_gpu(gpu_idx)
            stack.enter_context(admit(gpu_idx, uuid, out, ROOT))

        if args.self_contact_weight > 0 and dev.startswith("cuda"):
            stack.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream(dev))))

        if torch.cuda.is_available() and dev.startswith("cuda"):
            torch.cuda.init()
            torch.cuda.set_device(dev)
            torch.cuda.reset_peak_memory_stats(dev)

        env, wenv, L, rec, hw_cal, _dig, _ext, mobj_rand, cam_id = build_multiobj_rgb_env(
            args, out, stack, device=dev, split="train",
            enable_self_contact=(args.self_contact_weight > 0),
            untextured_prob=float(args.untextured_prob),
            enable_camera=(not use_se3_cal_collect),
        )
        goal_env = None if use_se3_cal_collect else OpenPalmGoalEnv(args, out, stack, batch_worlds=min(64, int(args.envs)), device=dev)

        nj, N, dt = L.nj, int(args.envs), env.step_dt
        sl = state_slices_rot6d(nj)
        robot = env.scene["robot"]
        q_default = robot.data.default_joint_pos[0, L.term.target_ids].clone().to(dev)

        init_tol_rad = math.radians(tol_curr_levels[0]) if use_tol_curr else float(args.goal_tol_rad)
        init_prec_scale = max(float(args.prec_scale), 0.90 * init_tol_rad) if use_tol_curr else float(args.prec_scale)
        base_task = so3_task.SO3Task(
            nj, q_default, L.base_p[0].clone(), L.base_q[0].clone(), dt,
            goal_tol_rad=init_tol_rad, hold_steps=args.hold_steps, w_prog=args.w_prog, omega_clip=args.omega_clip,
            w_alive=args.w_alive, w_align=args.w_align, w_prec=args.w_prec, prec_scale=init_prec_scale,
            w_reach=args.w_reach, w_complete=args.w_complete, w_ortho=args.w_ortho, w_pos_drift=args.w_pos_drift,
            pos_free_m=args.pos_free_m, w_linvel=args.w_linvel, w_pose=args.w_pose, pose_tol=args.pose_tol,
            w_fall=args.w_fall, w_act_rate=args.w_act_rate,
        )
        task = SO3RGBTask(base_task)

        full_ctx, cnames_all = context_full(env)
        cidx, cnames = R.varying_columns(full_ctx, cnames_all)
        bias_name_to_joint = {f"encoder_bias[{int(jid)}]": jn for jid, jn in zip(L.term.target_ids.tolist(), JOINTS, strict=True)}
        extra_bias = [n for n in bias_name_to_joint if n not in cnames]
        if extra_bias:
            cnames.extend(extra_bias)
            cidx = torch.tensor([cnames_all.index(n) for n in cnames], dtype=torch.long, device=dev)
        if len(cidx) == 0:
            cidx = torch.tensor([0], dtype=torch.long, device=dev)
            cnames = [cnames_all[0]]
        dc_env = len(cidx)
        dc = dc_env + OBJ_XI_DIM  # privileged xi = [env_ctx, obj_xi(12)] (NEVER fed to Actor)

        lower, upper = L.term._joint_limits(slice(None))
        limits = torch.stack((lower[0], upper[0]), dim=-1)
        meta = dict(
            delta_min=L.term._delta_min.tolist(),
            delta_max=L.term._delta_max.tolist(),
            max_lead=None if L.term._max_lead is None else L.term._max_lead.tolist(),
            soft_limits=limits.tolist(),
            clip_to_joint_limits=bool(L.term.cfg.clip_to_joint_limits),
            step_dt=dt,
            nj=nj,
        )
        cmap = CommandMap(meta).to(dev)

        img_hw = (int(args.img_height), int(args.img_width))
        pre_rel_sd = pre_shape_sd = None
        pre_rel_hidden = 384
        pre_alpha = 1.0
        if fixed24:
            vis_encoder = Fixed24Readout.load(
                args.fixed24_readout,
                device="cpu" if use_se3_cal_collect else dev,
                workers=1 if use_se3_cal_collect else 4,
            )
            stack.callback(vis_encoder.close)
        elif args.vis_encoder_ckpt is not None:
            payload = torch.load(Path(args.vis_encoder_ckpt), map_location="cpu", weights_only=False)
            vis_encoder = VisualEncoder4Ch.from_checkpoint_payload(payload).to(dev)
            args.d_z = int(vis_encoder.d_z)
            img_hw = tuple(int(v) for v in vis_encoder.img_hw)
            pre_rel_sd = payload.get("rel_rot_probe")
            pre_shape_sd = payload.get("shape_probe")
            pre_rel_hidden = int(payload.get("rel_hidden", 384))
            pre_alpha = float(payload.get("alpha", 1.0))
            print(
                f"[multiobj] loaded frozen 4ch E_vis (arch_v{vis_encoder.arch_version}, d_z={vis_encoder.d_z}, "
                f"dual_branch={vis_encoder.dual_branch}, roi={vis_encoder.roi_box}, near_dd={vis_encoder.near_dd_max}) "
                f"from {args.vis_encoder_ckpt} "
                f"(ood_near_rot={payload.get('ood_rel_rot_near_deg', payload.get('ood_rel_rot_deg', 'n/a'))}, "
                f"dot_corr={payload.get('ood_dot_corr', 'n/a')}, rel_hidden={pre_rel_hidden}, alpha={pre_alpha})",
                flush=True,
            )
        else:
            vis_encoder = VisualEncoder4Ch(d_z=args.d_z, img_hw=img_hw).to(dev)
        vis_encoder.set_freeze_mode(freeze_backbone=True, freeze_proj_head=True)

        if fixed24 or use_se3_cal_collect:
            photometric_aug = None
        else:
            photometric_aug = D405PhotometricAugmenter(enabled=bool(args.photometric_aug), num_envs=N).to(dev)
            photometric_aug.reset_envs(device=dev)

        wm_hidden = tuple(int(h) for h in args.wm_hidden.split(","))
        wm = SO3WorldModel(
            nj=nj, dc=dc, hidden=wm_hidden, dt=dt, film_cond=bool(getattr(args, "wm_film", False))
        ).to(dev)
        if wm.film_cond:
            print(f"[multiobj] enabled FiLM-conditioned Pre-LN Residual SO3WorldModel (w={wm_hidden[0]}, blocks={max(2, len(wm_hidden))})", flush=True)
        state_err = SO3StateError(nj=nj).to(dev)
        delta_g = MultiObjDeltaVisHead(
            d_state=sl.dim, d_z=args.d_z, d_xi=dc, width=int(getattr(args, "dg_width", 1024)), nj=nj
        ).to(dev)

        d_prop = 3 * nj  # [q_meas-q_def, cmd-q_def, prev_act]
        actor_obs_dim = args.obs_window * (d_prop + args.d_z) + args.d_z
        use_readout = fixed24 or bool(args.use_vis_readout and pre_rel_sd is not None and pre_shape_sd is not None)
        actor = ImageGoalMultiObjActor(
            actor_obs_dim, nj, obs_window=args.obs_window, d_z=args.d_z,
            use_vis_readout=use_readout, rel_hidden=pre_rel_hidden, fixed24_readout=fixed24,
            use_gru=bool(getattr(args, "use_gru", False)),
            gru_hidden=int(getattr(args, "gru_hidden", 256)),
            multi_frame_vis=bool(getattr(args, "multi_frame_vis", False)),
        ).to(dev)
        if actor.use_gru:
            print(f"[multiobj] enabled recurrent GRU ImageGoalMultiObjActor (gru_hidden={actor.gru_hidden})", flush=True)
        if actor.multi_frame_vis:
            print("[multiobj] enabled 32D multi-frame visual geo_feat readout (t, t-1, t-2, t-3)", flush=True)
        if use_readout and not fixed24:
            actor.load_vis_readouts(
                {k: v.to(dev) for k, v in pre_rel_sd.items()},
                {k: v.to(dev) for k, v in pre_shape_sd.items()},
            )
            print("[multiobj] enabled frozen RelRotProbe + ShapeProbe inside ImageGoalMultiObjActor", flush=True)
        if getattr(args, "warmstart_actor_ckpt", None) is not None:
            ack = torch.load(Path(args.warmstart_actor_ckpt), map_location="cpu", weights_only=False)
            actor_src = ImageGoalMultiObjActor.from_checkpoint(ack.get("actor", ack)).to(dev)
            if actor_src.fixed24_readout != fixed24:
                raise ValueError("Actor warm start uses different visual features.")
            actor.load_state_dict(actor_src.state_dict(), strict=True)
            print(
                f"[multiobj] warm-started ImageGoalMultiObjActor (incl. prop_norm) from {args.warmstart_actor_ckpt} "
                f"(up={ack.get('update', 'n/a')})",
                flush=True,
            )
        elif float(getattr(args, "actor_out_init_gain", 0.0)) > 0.0:
            gain = float(args.actor_out_init_gain)
            with torch.no_grad():
                if hasattr(actor.net, "trunk") and isinstance(actor.net.trunk[-1], torch.nn.Linear):
                    out_lin = actor.net.trunk[-1]
                elif hasattr(actor.net, "head") and isinstance(actor.net.head[-1], torch.nn.Linear):
                    out_lin = actor.net.head[-1]
                else:
                    out_lin = None
                for mod in actor.net.modules():
                    if isinstance(mod, torch.nn.Linear):
                        g_layer = gain if mod is out_lin else math.sqrt(2.0)
                        torch.nn.init.orthogonal_(mod.weight, gain=g_layer)
                        if mod.bias is not None:
                            torch.nn.init.zeros_(mod.bias)
            print(
                f"[multiobj] initialized Actor hidden layers (sqrt(2)) + output (gain={gain:.2f})",
                flush=True,
            )
        ema_actor = copy.deepcopy(actor) if args.ema > 0 else None
        rel_readout = actor.rel_readout
        actor_trainable = actor.trainable_parameters()

        clearance = ThumbPalmClearance(env.sim.mj_model, JOINTS, dev) if args.thumb_clearance_weight > 0 else None
        contact_samples = None
        self_contact_net = None
        if args.self_contact_weight > 0:
            from in_hand_rotation_mjlab.world_model.model import mlp as _wm_mlp

            monitor = OperatingSafetyMonitor(env)
            flags = wp.to_torch(monitor.step_flags)
            contact_samples = torch.zeros(N, device=dev)
            upstream_substep = env.metrics_manager.compute_substep

            def capture_self_contact():
                upstream_substep()
                flags.zero_()
                monitor.launch()
                contact_samples.add_((flags & 1) != 0)

            env.metrics_manager.compute_substep = capture_self_contact
            self_contact_net = _wm_mlp(4 * nj, (256, 256), 1, layer_norm=True).to(dev)

        cur_s_raw = R.read_state(env, L)
        cur_s = state_quat_to_rot6d(cur_s_raw, nj=nj)
        cur_ctx = torch.cat((full_ctx[:, cidx], mobj_rand.obj_xi), dim=-1).clone()
        cur_plant = read_plant(env)
        cur_prev_a = torch.zeros(N, nj, device=dev)

        goal_rng = torch.Generator(device=dev).manual_seed(args.seed + 4242)
        goal_timeout_steps = max(1, round(args.goal_timeout_s / dt))

        @torch.no_grad()
        def sample_goals_for_quats(q_cur: torch.Tensor, generator: Any = None) -> torch.Tensor:
            new_q = so3_task.sample_so3_goals(
                q_cur, curr_max_angle_rad(), curr_min_angle_rad(),
                device=dev, full_so3_prob=args.full_so3_prob, generator=generator,
            )
            if use_tol_curr:
                min_hard_rad = math.radians(60.0)
                for _ in range(4):
                    too_small = so3_task.geodesic_error(q_cur, new_q) < min_hard_rad
                    if not bool(too_small.any().item()):
                        break
                    rep = so3_task.sample_so3_goals(
                        q_cur[too_small], curr_max_angle_rad(), curr_min_angle_rad(),
                        device=dev, full_so3_prob=0.0, generator=generator,
                    )
                    new_q[too_small] = rep
            return new_q

        cur_goal_q = sample_goals_for_quats(cur_s_raw[:, base_task.S["quat"]], generator=goal_rng)
        cur_g_r6 = task.goal_rot6d(cur_goal_q)
        cur_hold = torch.zeros(N, device=dev)
        cur_goal_age = torch.zeros(N, dtype=torch.long, device=dev)
        cur_info = task.anchor(cur_s, cur_goal_q, cur_hold)

        critic = Critic(task.critic_dim(dc) + 1, hidden=(512, 256)).to(dev)
        target_critic = copy.deepcopy(critic)
        for p in target_critic.parameters():
            p.requires_grad_(False)
        target_critic.eval()

        def critic_feat_with_safety(
            s_in: torch.Tensor,
            info_in: torch.Tensor,
            g_in: torch.Tensor,
            hold_in: torch.Tensor,
            ctx_in: torch.Tensor,
            ss_val: float,
        ) -> torch.Tensor:
            cf = task.critic_features(s_in, info_in, g_in, hold_in, ctx_in)
            return torch.cat((cf, cf.new_full((cf.shape[0], 1), float(ss_val))), dim=-1)
        c_mu = torch.zeros(dc, device=dev)
        c_sd = torch.ones(dc, device=dev)
        norm_c = lambda c: (c - c_mu) / c_sd  # noqa: E731
        bias_cols = [(cnames.index(name), j) for j, name in enumerate(bias_name_to_joint) if name in cnames]
        bias_ctx_indices = [col for col, _ in bias_cols]
        bias_joint_indices = [j for _, j in bias_cols]

        def encoder_bias_from_norm_ctx(c_norm: torch.Tensor) -> torch.Tensor:
            if not bias_cols:
                return c_norm.new_zeros(c_norm.shape[0], nj)
            bias = c_norm.new_zeros(c_norm.shape[0], nj)
            bias[:, bias_joint_indices] = c_norm[:, bias_ctx_indices] * c_sd[bias_ctx_indices] + c_mu[bias_ctx_indices]
            return bias

        storage = "cpu" if args.replay_device == "cpu" else dev
        z_buf_dim = 1 if use_se3_cal_collect else args.d_z
        replay = MultiObjReplayBuffer(
            capacity=args.replay, n_envs=N, d_state=sl.dim, d_prop=d_prop, d_z=z_buf_dim, d_g=z_buf_dim,
            d_act=nj, d_xi=dc, d_info=task.info_dim, n_rew=task.n_rew, device=storage,
            d_plant=cur_plant.shape[-1], record_self_contact=(contact_samples is not None),
            dyn_k=int(args.wm_k), or6_slice=sl.or6,
            gru_hidden=(actor.gru_hidden if actor.use_gru else 0),
        )

        # Per-(object, mat_slot) goal ring cache (zero-render Stage 3 goal switches, texture-consistent!)
        num_pool = len(mobj_rand.pool)
        num_mat_slots = max(1, int(getattr(mobj_rand, "num_mat_slots", 9)))
        ring_cap = 32
        if use_se3_cal_collect:
            goal_ring_q = goal_ring_z = goal_ring_head = goal_ring_cnt = None
        else:
            goal_ring_q = torch.zeros((num_pool, num_mat_slots, ring_cap, 4), device=dev)
            goal_ring_z = torch.zeros((num_pool, num_mat_slots, ring_cap, args.d_z), device=dev)
            goal_ring_head = torch.zeros((num_pool, num_mat_slots), dtype=torch.long, device="cpu")
            goal_ring_cnt = torch.zeros((num_pool, num_mat_slots), dtype=torch.long, device="cpu")

        @torch.no_grad()
        def push_goal_ring(
            obj_ids_b: torch.Tensor, mat_slots_b: torch.Tensor, q_goals_b: torch.Tensor, z_goals_b: torch.Tensor
        ) -> None:
            if goal_ring_q is None:
                return
            oids = obj_ids_b.cpu().tolist()
            mids = mat_slots_b.cpu().tolist()
            for row_i, (oid, mslot) in enumerate(zip(oids, mids)):
                if mslot < 0 or mslot >= num_mat_slots:
                    continue
                pos = int(goal_ring_head[oid, mslot].item())
                goal_ring_q[oid, mslot, pos] = q_goals_b[row_i]
                goal_ring_z[oid, mslot, pos] = z_goals_b[row_i]
                goal_ring_head[oid, mslot] = (pos + 1) % ring_cap
                goal_ring_cnt[oid, mslot] = min(ring_cap, int(goal_ring_cnt[oid, mslot].item()) + 1)

        @torch.no_grad()
        def render_and_encode_goals(env_ids_sel: torch.Tensor, q_goals_sel: torch.Tensor) -> torch.Tensor:
            if env_ids_sel.numel() == 0:
                return torch.empty((0, z_buf_dim), device=dev)
            if use_se3_cal_collect:
                return torch.zeros((env_ids_sel.shape[0], 1), device=dev)
            cam_p = env.sim.model.cam_pos[env_ids_sel, cam_id]
            cam_q = env.sim.model.cam_quat[env_ids_sel, cam_id]
            rgbd_g = goal_env.render_goal_rgbd(
                mobj_rand.obj_idx[env_ids_sel],
                mobj_rand.mat_idx[env_ids_sel],
                q_goals_sel,
                cam_p,
                cam_q,
                photometric_aug=photometric_aug,
                env_ids_for_aug=env_ids_sel,
                training=not fixed24,
                out_hw=img_hw,
                depth_noise_std_m=0.0015,
            )
            z_g = torch.cat([vis_encoder.encode_goal(rgbd_g[i : i + 256]) for i in range(0, rgbd_g.shape[0], 256)], dim=0)
            push_goal_ring(mobj_rand.obj_idx[env_ids_sel], mobj_rand.mat_idx[env_ids_sel], q_goals_sel, z_g)
            return z_g

        @torch.no_grad()
        def encode_d405_chunked() -> torch.Tensor:
            if use_se3_cal_collect:
                return torch.zeros((N, 1), device=dev)
            vis_encoder.eval()
            chunk_sz = max(1, int(args.vis_chunk_size))
            z_chunks = []
            for start in range(0, N, chunk_sz):
                end = min(start + chunk_sz, N)
                rgbd = read_d405_rgbd_4ch(
                    env, L, cam_id, out_hw=img_hw, depth_mask_max_m=float(args.depth_mask_max_m),
                    photometric_aug=photometric_aug, training=not fixed24, slice_bounds=(start, end), depth_noise_std_m=0.0015,
                )
                z_chunks.append(vis_encoder(rgbd))
            return torch.cat(z_chunks, dim=0)

        with torch.no_grad():
            dummy_z = torch.zeros((N, 1), device=dev)
            if use_se3_cal_collect:
                cur_z_goal_raw = dummy_z
                cur_z_raw = dummy_z
            else:
                cur_z_goal_raw = render_and_encode_goals(torch.arange(N, device=dev, dtype=torch.long), cur_goal_q)
                cur_z_raw = encode_d405_chunked()
            wbias0 = robot.data.encoder_bias[:, L.term.target_ids] if hasattr(robot.data, "encoder_bias") else torch.zeros(N, nj, device=dev)
            cur_o_prop = proprio_3x(cur_s[:, sl.jq] + wbias0, cur_s[:, sl.cmd], cur_prev_a, q_default, noise_std=args.obs_noise)
        if use_se3_cal_collect:
            collect_win = None
            collect_prop_hist = cur_o_prop.unsqueeze(1).repeat(1, args.obs_window, 1)
            if fixed24:
                collect_vis = Fixed24CalibratedReadout(
                    cur_s,
                    cur_goal_q,
                    nj=nj,
                    multi_frame_vis=bool(getattr(args, "multi_frame_vis", False)),
                )
            else:
                collect_vis = ImaginedVisualReadout(
                    cur_s,
                    cur_goal_q,
                    mobj_rand.obj_xi[:, :3],
                    nj=nj,
                    alpha=pre_alpha,
                    multi_frame_vis=bool(getattr(args, "multi_frame_vis", False)),
                )
        else:
            collect_win = RollingObsWindow(N, args.obs_window, d_prop, args.d_z, dev)
            collect_win.reset_all(cur_o_prop, unit_vec(cur_z_raw))
            collect_prop_hist = None
            collect_vis = None

        wm_params = list(wm.parameters()) + (list(self_contact_net.parameters()) if self_contact_net is not None else [])
        opt_wm = torch.optim.Adam(wm_params, lr=args.lr)
        opt_dg = torch.optim.Adam(delta_g.parameters(), lr=args.lr)
        opt_pi = torch.optim.Adam(actor_trainable, lr=args.actor_lr, betas=(0.9, 0.95))
        opt_v = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)
        progress_guard = NumericalProgress(max_consecutive_actor_skips=50)

        collect_steps = 0
        actor_updates = 0
        actor_eval_steps_total = 0
        collect_time_s = 0.0
        alive_steps_total = 0
        ep_drops = 0
        ep_stalls = 0
        goal_hits_total = 0
        ang_speed_sum = torch.zeros(2, device=dev)
        r_sum_span = torch.zeros(task.n_rew, device=dev)
        r_cnt_span = 0
        last_alive_steps = last_collect_steps = last_eval_steps = last_hits = last_drops = last_stalls = 0
        last_ang_sum = torch.zeros(2, device=dev)
        stall_anchor_err = so3_task.geodesic_error(cur_s_raw[:, base_task.S["quat"]], cur_goal_q).clone()
        stall_no_prog = torch.zeros(N, dtype=torch.long, device=dev)
        rew_idx_prog = REW_NAMES.index("rot_progress")
        rew_idx_align = REW_NAMES.index("rot_align")
        rew_idx_ortho = REW_NAMES.index("ortho_spin")
        last_real_terms = dict(
            real_rot_progress=0.0,
            real_rot_align=0.0,
            real_ortho_spin=0.0,
            real_reward_per_s=0.0,
        )

        ou_eps = torch.zeros(N, nj, device=dev)
        gait_explorer = BlindFingerGaitExplorer(N, nj, dt, device=dev, amp=float(getattr(args, "gait_explore_amp", 0.55)))
        ou_rho = float(getattr(args, "ou_rho", 0.82))
        env_idx_arange = torch.arange(N, device=dev)
        h_actor_collect = actor.init_hidden(N, dev) if actor.use_gru else None
        h_ema_collect = (ema_actor.init_hidden(N, dev) if (actor.use_gru and ema_actor is not None) else None)

        @torch.no_grad()
        def collect_env_step(explore_noise: float, gait_frac: float = 0.0, clean_frac: float = 0.0) -> None:
            nonlocal cur_s, cur_s_raw, cur_ctx, cur_plant, cur_prev_a, cur_goal_q, cur_g_r6, cur_z_goal_raw
            nonlocal cur_hold, cur_goal_age, cur_info, cur_o_prop, cur_z_raw, collect_prop_hist
            nonlocal h_actor_collect, h_ema_collect
            nonlocal collect_steps, actor_eval_steps_total, collect_time_s, alive_steps_total, ep_drops, ep_stalls, goal_hits_total, r_cnt_span

            t_start = time.perf_counter()
            rec.clear()
            if contact_samples is not None:
                contact_samples.zero_()
            n_gait = max(0, min(N, int(round(N * float(gait_frac)))))
            is_gait = env_idx_arange < n_gait
            has_trained_actor = (actor_updates > 0) or (getattr(args, "warmstart_actor_ckpt", None) is not None)
            n_clean = max(0, min(N - n_gait, int(round(N * float(clean_frac))))) if (has_trained_actor and float(clean_frac) > 0.0) else 0
            is_clean = (~is_gait) & (env_idx_arange < (n_gait + n_clean))
            eval_mask = (~is_gait) if bool((~is_gait).any().item()) else torch.ones(N, dtype=torch.bool, device=dev)
            metric_mask = is_clean if bool(is_clean.any().item()) else eval_mask

            h_step_in = None
            if actor.use_gru and h_actor_collect is not None:
                h_step_in = h_actor_collect.squeeze(0).clone()
                if h_ema_collect is not None and bool(is_clean.any().item()):
                    h_step_in[is_clean] = h_ema_collect.squeeze(0)[is_clean]

            if use_se3_cal_collect:
                actor.prop_norm.update(actor._flatten_prop(collect_prop_hist[eval_mask]))
                if ema_actor is not None:
                    ema_actor.prop_norm.load_state_dict(actor.prop_norm.state_dict())
                geo_c = collect_vis.step(cur_s, quat_to_matrix(cur_goal_q), closed_loop=False)
                if actor.use_gru:
                    a, h_actor_collect = actor.forward_from_geo_step(collect_prop_hist, geo_c, h=h_actor_collect, noise=0.0)
                    if ema_actor is not None and h_ema_collect is not None and bool(is_clean.any().item()):
                        a_cl, h_cl = ema_actor.forward_from_geo_step(
                            collect_prop_hist[is_clean], geo_c[is_clean], h=h_ema_collect[:, is_clean], noise=0.0
                        )
                        a[is_clean] = a_cl
                        h_ema_collect[:, is_clean] = h_cl
                else:
                    a = actor.forward_from_geo(collect_prop_hist, geo_c, noise=0.0)
                    if ema_actor is not None and bool(is_clean.any().item()):
                        a[is_clean] = ema_actor.forward_from_geo(collect_prop_hist[is_clean], geo_c[is_clean], noise=0.0)
            else:
                obs_actor = collect_win.actor_obs(unit_vec(cur_z_goal_raw))
                actor.update_norm(obs_actor[eval_mask])
                if ema_actor is not None:
                    ema_actor.prop_norm.load_state_dict(actor.prop_norm.state_dict())
                if actor.use_gru:
                    a, h_actor_collect = actor.step_recurrent(obs_actor, h=h_actor_collect, noise=0.0)
                    if ema_actor is not None and h_ema_collect is not None and bool(is_clean.any().item()):
                        a_cl, h_cl = ema_actor.step_recurrent(obs_actor[is_clean], h=h_ema_collect[:, is_clean], noise=0.0)
                        a[is_clean] = a_cl
                        h_ema_collect[:, is_clean] = h_cl
                else:
                    a = actor(obs_actor, noise=0.0)
                    if ema_actor is not None and bool(is_clean.any().item()):
                        a[is_clean] = ema_actor(obs_actor[is_clean], noise=0.0)

            if n_gait > 0 and actor.use_gru and h_actor_collect is not None:
                h_actor_collect[:, is_gait] = 0.0

            if n_gait > 0:
                a_gait = gait_explorer.step(cur_s[:, sl.cmd] - q_default)
                a = torch.where(is_gait[:, None], a_gait, a)

            if explore_noise > 0.0:
                if ou_rho > 0.0:
                    ou_eps.mul_(ou_rho).add_(math.sqrt(max(1.0 - ou_rho * ou_rho, 0.0)) * explore_noise * torch.randn_like(ou_eps))
                else:
                    ou_eps.copy_(explore_noise * torch.randn_like(ou_eps))
                ou_eps[is_clean] = 0.0
                a = (a + torch.where(is_clean[:, None], 0.0, ou_eps)).clamp(-1.0, 1.0)
            else:
                ou_eps.zero_()
                a = a.clamp(-1.0, 1.0)

            _o2, _rw, dones, _ex = wenv.step(a)
            d = dones.bool()
            s_post_raw = R.read_state(env, L)
            s_true_raw = s_post_raw.clone()
            if d.any() and rec.ids is not None and len(rec.ids):
                s_true_raw[rec.ids] = rec.rows

            s_true = state_quat_to_rot6d(s_true_raw, nj=nj)
            s_post = state_quat_to_rot6d(s_post_raw, nj=nj)
            c_norm = norm_c(cur_ctx)
            wbias = encoder_bias_from_norm_ctx(c_norm)
            r_vec, next_hold, completed_hard, _ = task.step_reward_terms(
                cur_s, s_true, cur_info, cur_g_r6, cur_hold, cur_plant,
                act_cur=a, act_prev=cur_prev_a, encoder_bias=wbias,
            )

            dq_cube = so3_task.relative_quat(cur_s_raw[:, base_task.S["quat"]], s_true_raw[:, base_task.S["quat"]])
            omega_3d = quat_log(dq_cube).norm(dim=-1) / dt
            err_before = so3_task.geodesic_error(cur_s_raw[:, base_task.S["quat"]], cur_goal_q)
            err_after = so3_task.geodesic_error(s_true_raw[:, base_task.S["quat"]], cur_goal_q)
            directed_rate = (err_before - err_after) / dt
            alive_eval = (~d) & metric_mask
            if alive_eval.any():
                alive_steps_total += int(alive_eval.sum().item())
                ang_speed_sum.add_(torch.stack((omega_3d[alive_eval].sum(), directed_rate[alive_eval].sum())))

            is_drop = d & ~env.reset_time_outs.bool()
            reached = completed_hard & ~d
            prog_ok = (stall_anchor_err - err_after) >= math.radians(float(args.stall_min_prog_deg))
            stall_anchor_err.copy_(torch.where(prog_ok, err_after, stall_anchor_err))
            stall_no_prog.copy_(torch.where(prog_ok | reached, torch.zeros_like(stall_no_prog), stall_no_prog + 1))
            if actor_updates > 0:
                stall_prog_hit = (int(args.stall_steps) > 0) & (~d) & eval_mask & (stall_no_prog >= int(args.stall_steps))
                pos_err_true = (base_task.world_pos(s_true_raw) - cur_info[:, nj : nj + 3]).norm(dim=-1)
                stall_pos_hit = (float(args.stall_max_pos_m) > 0.0) & (~d) & (pos_err_true > float(args.stall_max_pos_m))
                stalled = (stall_prog_hit | stall_pos_hit) & (~reached)
            else:
                stalled = torch.zeros(N, dtype=torch.bool, device=dev)
            d_eff = d | stalled

            ep_drops += int((is_drop & metric_mask).sum().item())
            ep_stalls += int((stalled & metric_mask).sum().item())
            r_sum_span.add_(r_vec[metric_mask].sum(dim=0))
            n_eval_now = int(metric_mask.sum().item())
            r_cnt_span += n_eval_now
            actor_eval_steps_total += n_eval_now

            replay.add_multiobj_step(
                obj_idx=mobj_rand.obj_idx,
                mat_idx=mobj_rand.mat_idx,
                h_actor=(h_step_in.to(storage) if h_step_in is not None else None),
                s=cur_s.to(storage),
                o_prop=cur_o_prop.to(storage),
                z=cur_z_raw.to(storage),
                g=cur_z_goal_raw.to(storage),
                a=a.to(storage),
                r=r_vec.to(storage),
                done=d_eff.to(storage),
                xi=cur_ctx.to(storage),
                info=cur_info.to(storage),
                s_next=s_true.to(storage),
                drop=is_drop.to(storage),
                plant=cur_plant.to(storage),
                self_contact=(contact_samples / env.cfg.decimation).to(storage) if contact_samples is not None else None,
            )

            if stalled.any():
                stall_ids = stalled.nonzero(as_tuple=False).squeeze(-1)
                env._reset_idx(stall_ids)
                env.scene.write_data_to_sim()
                env.sim.forward()
                env.sim.sense()
                s_post_raw = R.read_state(env, L)
                s_post = state_quat_to_rot6d(s_post_raw, nj=nj)

            cur_hold = torch.where(d_eff, 0.0, next_hold)
            cur_goal_age = torch.where(d_eff, 0, cur_goal_age + 1)
            timed_out = (cur_goal_age >= goal_timeout_steps) & ~d_eff & ~reached
            goal_hits_total += int((reached & metric_mask).sum().item())

            if d_eff.any():
                ids_d = d_eff.nonzero(as_tuple=False).squeeze(-1)
                ou_eps[ids_d] = 0.0
                gait_explorer.reset_envs(ids_d)
                f2, _ = context_full(env)
                cur_ctx[ids_d] = torch.cat((f2[ids_d][:, cidx], mobj_rand.obj_xi[ids_d]), dim=-1)
                cur_plant = read_plant(env)
                if photometric_aug is not None:
                    photometric_aug.reset_envs(ids_d, device=dev)

            resample = d_eff | reached | timed_out
            if resample.any():
                ids_r = resample.nonzero(as_tuple=False).squeeze(-1)
                new_q = sample_goals_for_quats(s_post_raw[ids_r, base_task.S["quat"]], generator=goal_rng)
                cur_goal_q[ids_r] = new_q
                cur_g_r6[ids_r] = task.goal_rot6d(new_q)
                cur_hold[ids_r] = 0.0
                cur_goal_age[ids_r] = 0
                if not use_se3_cal_collect:
                    cur_z_goal_raw[ids_r] = render_and_encode_goals(ids_r, new_q)
                if d_eff.any():
                    cur_info[ids_d] = task.anchor(s_post[ids_d], cur_goal_q[ids_d], cur_hold[ids_d])
                if use_se3_cal_collect:
                    sw_only = (reached | timed_out) & ~d_eff
                    if sw_only.any():
                        collect_vis.on_goal_switch(sw_only, s_post, quat_to_matrix(cur_goal_q))
                stall_anchor_err[ids_r] = so3_task.geodesic_error(s_post_raw[ids_r, base_task.S["quat"]], cur_goal_q[ids_r])
                stall_no_prog[ids_r] = 0
                if actor.use_gru:
                    if h_actor_collect is not None:
                        h_actor_collect[:, ids_r] = 0.0
                    if h_ema_collect is not None:
                        h_ema_collect[:, ids_r] = 0.0
            cur_info[:, nj + 3 : nj + 7] = cur_goal_q
            cur_info[:, nj + 7] = cur_hold

            z_next_raw = dummy_z if use_se3_cal_collect else encode_d405_chunked()
            cur_prev_a = torch.where(d_eff[:, None], 0.0, a)
            wbias_post = robot.data.encoder_bias[:, L.term.target_ids] if hasattr(robot.data, "encoder_bias") else torch.zeros(N, nj, device=dev)
            o_prop_next = proprio_3x(s_post[:, sl.jq] + wbias_post, s_post[:, sl.cmd], cur_prev_a, q_default, noise_std=args.obs_noise)
            if use_se3_cal_collect:
                collect_prop_hist = torch.cat((collect_prop_hist[:, 1:], o_prop_next.unsqueeze(1)), dim=1)
                if d_eff.any():
                    ids_d = d_eff.nonzero(as_tuple=False).squeeze(-1)
                    collect_prop_hist[ids_d] = o_prop_next[ids_d].unsqueeze(1).repeat(1, args.obs_window, 1)
                    collect_vis.reset_envs(d_eff, s_post, quat_to_matrix(cur_goal_q), mobj_rand.obj_xi[:, :3])
            else:
                collect_win.push(o_prop_next, unit_vec(z_next_raw))
                if d_eff.any():
                    ids_d = d_eff.nonzero(as_tuple=False).squeeze(-1)
                    collect_win.reset_envs(ids_d, o_prop_next[ids_d], unit_vec(z_next_raw[ids_d]))

            cur_s = s_post
            cur_s_raw = s_post_raw
            cur_o_prop = o_prop_next
            cur_z_raw = z_next_raw
            collect_steps += N
            collect_time_s += max(time.perf_counter() - t_start, 1e-9)

        warmup_gait_frac = 0.50 if float(getattr(args, "gait_explore_frac", 0.20)) > 0.0 else 0.0
        print(
            f"[multiobj] warmup {args.warmup} steps in {N} Revo3 ({'se3_cal' if use_se3_cal_collect else 'D405 RGB-D'}) envs on {dev} "
            f"(ou_rho={ou_rho:.2f}, gait_warmup={warmup_gait_frac:.2f})",
            flush=True,
        )
        for _ in range(args.warmup):
            collect_env_step(args.warmup_noise, gait_frac=warmup_gait_frac)

        with torch.no_grad():
            if getattr(args, "warmstart_wm_ckpt", None) is not None:
                ws = torch.load(Path(args.warmstart_wm_ckpt), map_location="cpu", weights_only=False)
                if list(ws.get("cnames", [])) != list(cnames):
                    raise ValueError(f"Warmstart cnames mismatch: {ws.get('cnames')} vs {cnames}")
                wm.load_state_dict(ws["wm"])
                delta_g.load_state_dict(ws["delta_g"])
                state_err.load_state_dict(ws["state_err"])
                c_mu.copy_(ws["c_mu"].to(dev))
                c_sd.copy_(ws["c_sd"].to(dev))
                if args.warmstart_critic:
                    critic.load_state_dict(ws["critic"], strict=True)
                    target_critic.load_state_dict(critic.state_dict(), strict=True)
                critic_init = "restored from world-model checkpoint" if args.warmstart_critic else "fresh"
                print(
                    f"[multiobj] warm-started WM + DeltaG + state_err + ctx stats from {args.warmstart_wm_ckpt} "
                    f"(up={ws.get('update')}); critic={critic_init}",
                    flush=True,
                )
            else:
                ctx_buf = replay.xi[: replay.size].to(dev).reshape(-1, dc)
                c_mu.copy_(ctx_buf.mean(dim=0))
                c_sd.copy_(ctx_buf.std(dim=0).clamp_min(1e-6))
                if hw_cal is not None and isinstance(hw_cal, dict) and "joints" in hw_cal:
                    for i, name in enumerate(cnames):
                        if name in bias_name_to_joint:
                            jcfg = hw_cal["joints"][bias_name_to_joint[name]]
                            c_sd[i] = max(float(c_sd[i]), math.radians(jcfg["jitter_deg"]) / math.sqrt(3.0), 1e-6)
                fit_hist = 3 if replay.can_sample(1, 3) else 1
                wb_fit = replay.sample_windows(min(32768, max(2048, args.warmup * N // 2)), horizon=1, history_len=fit_hist)
                s0_fit, s1_fit = wb_fit["s_seq"][:, 0].to(dev), wb_fit["s_seq"][:, 1].to(dev)
                wm.fit_stats(s0_fit, s1_fit[:, sl.cmd], norm_c(wb_fit["xi"].to(dev)), s1_fit)
                state_err.fit(s0_fit, s1_fit)
                osd = wm.o_sd
                print(
                    f"[multiobj fit_stats] state_err(sq={float(state_err.sq.mean()):.5f}, sqd={float(state_err.sqd.mean()):.4f}, "
                    f"sp={float(state_err.sp):.5f}, sv={float(state_err.sv):.4f}, sw={float(state_err.sw):.4f}, sr={float(state_err.sr):.4f}) | "
                    f"o_sd(v={float(osd[2*nj:2*nj+3].mean()):.4f}, pc={float(osd[2*nj+3:2*nj+6].mean()):.5f}, "
                    f"w={float(osd[2*nj+6:2*nj+9].mean()):.4f}, rc={float(osd[2*nj+9:2*nj+12].mean()):.4f})",
                    flush=True,
                )
                dg_fit_h = max(args.wm_k, args.horizon) if int(getattr(args, "dg_horizon", 0)) <= 0 else int(args.dg_horizon)
                if replay.can_sample(dg_fit_h, 1):
                    wb_dg = replay.sample_windows(min(16384, max(1024, args.warmup * N // 4)), horizon=dg_fit_h, history_len=1)
                    delta_g.fit_stats(wb_dg["s_seq"].to(dev))
                elif replay.can_sample(args.wm_k, 1):
                    wb_dg = replay.sample_windows(min(16384, max(1024, args.warmup * N // 4)), horizon=args.wm_k, history_len=1)
                    delta_g.fit_stats(wb_dg["s_seq"].to(dev))
                else:
                    delta_g.fit_stats(wb_fit["s_seq"].to(dev))

        log_f = stack.enter_context((out / "log.jsonl").open("w"))
        tb_writer = None
        if bool(getattr(args, "tb", True)):
            from torch.utils.tensorboard import SummaryWriter

            tb_writer = SummaryWriter(log_dir=str(out / "tb"))
            stack.callback(tb_writer.close)

        t0 = time.time()
        last_up_wall = time.perf_counter()
        s_per_up_list: list[float] = []
        acc = 0.0
        n_up = 0
        closed_loop_gate_streak = 0
        closed_loop_unlocked = False
        safety_gate_streak = 0
        safety_anneal_unlocked = False
        safety_anneal_start_up = -1
        last_log: dict[str, Any] = {}
        r_max = task.base.max_step_reward()
        use_se3_geo = bool(args.imag_vis_mode == "se3_geo" and use_readout)
        best_score = (-1, -1e9)

        while time.time() - t0 < args.hours * 3600.0 and n_up < args.updates:
            if float(getattr(args, "gait_explore_frac", 0.0)) > 0.0:
                if n_up <= args.wm_only:
                    cur_gait_frac = max(0.35, float(args.gait_explore_frac))
                elif ema_omega_3d < float(getattr(args, "gait_taper_w3d_thresh", 0.60)):
                    cur_gait_frac = float(args.gait_explore_frac)
                else:
                    cur_gait_frac = float(getattr(args, "gait_explore_final_frac", 0.10))
            else:
                cur_gait_frac = 0.0
            if int(getattr(args, "noise_anneal_updates", 0)) > 0 and actor_updates > 0:
                n_frac = min(1.0, max(0.0, actor_updates / float(args.noise_anneal_updates)))
                cur_noise = float(args.noise) + (float(getattr(args, "noise_final", args.noise)) - float(args.noise)) * n_frac
            else:
                cur_noise = float(args.noise)
            cur_clean_frac = (
                float(getattr(args, "clean_eval_frac", 0.0))
                if (actor_updates > 0 or getattr(args, "warmstart_actor_ckpt", None) is not None)
                else 0.0
            )
            collect_env_step(cur_noise, gait_frac=cur_gait_frac, clean_frac=cur_clean_frac)
            acc += args.utd
            while acc >= 1.0 and n_up < args.updates:
                if not replay.can_sample(args.wm_k, args.obs_window):
                    break
                acc -= 1.0
                n_up += 1

                zb_frac = min(1.0, max(0.0, n_up - args.zero_bias_hold_updates) / max(1, args.zero_bias_ramp_updates))
                zb_scale = args.zero_bias_start_scale + (1.0 - args.zero_bias_start_scale) * zb_frac
                env._joint_zero_bias_scale = zb_scale
                env._thumb_zero_bias_scale = zb_scale

                # Stage 2: Decoupled WM fitting (+ DeltaVisHead only if --imag-vis-mode delta_g)
                wm_metrics: dict[str, float] = {}
                wm_hist_len = 3 if replay.can_sample(args.wm_k, 3) else 1
                dg_h_req = max(args.wm_k, args.horizon) if int(getattr(args, "dg_horizon", 0)) <= 0 else int(args.dg_horizon)
                stage2_h = dg_h_req if (not use_se3_geo and replay.can_sample(dg_h_req, wm_hist_len)) else args.wm_k
                buf_rot8_deg, buf_dyn_frac = replay.dynamic_stats(
                    args.wm_k, wm_hist_len, dyn_min_deg=float(getattr(args, "dyn_min_deg", 8.0))
                )
                for wm_step_i in range(args.wm_steps):
                    wb = replay.sample_windows(
                        args.wm_batch,
                        stage2_h,
                        history_len=wm_hist_len,
                        dyn_frac=float(getattr(args, "dyn_sample_frac", 0.0)),
                        dyn_min_deg=float(getattr(args, "dyn_min_deg", 8.0)),
                    )
                    wb = {k: v.to(dev) for k, v in wb.items()}
                    wb["xi"] = norm_c(wb["xi"])
                    tb = replay.sample_transition_batch(args.wm_batch, term_frac=float(getattr(args, "wm_term_frac", 0.05)))
                    s_tb, a_tb, sn_tb = tb["s"].to(dev), tb["a"].to(dev), tb["s_next"].to(dev)
                    xi_tb, drop_tb = norm_c(tb["xi"].to(dev)), tb["drop"].to(dev)
                    bias_tb = encoder_bias_from_norm_ctx(xi_tb)

                    train_drop_state = fixed24 or not use_se3_geo
                    with torch.set_grad_enabled(train_drop_state):
                        transition_prediction, _ = wm.step(s_tb, a_tb, xi_tb, cmap, bias=bias_tb)
                    sn_hat_tb = transition_prediction.detach()
                    l_term_bal = F.binary_cross_entropy_with_logits(wm.term_logit(sn_hat_tb, xi_tb), drop_tb)
                    loss_wm_aux = float(args.w_term) * l_term_bal
                    if train_drop_state:
                        # Includes recorded pre-reset endpoints for drops, mixed with ordinary steps.
                        loss_wm_aux = loss_wm_aux + 0.25 * state_err(transition_prediction, sn_tb)
                        pd_raw = replay.sample_pre_drop_windows(args.wm_batch // 5) if replay.pdrop_size >= 16 else None
                        if pd_raw is not None:
                            pd_s = pd_raw["s_seq"].to(dev)
                            pd_a = pd_raw["a_seq"].to(dev)
                            pd_xi = norm_c(pd_raw["xi"].to(dev))
                            pd_val = pd_raw["valid"].to(dev)
                            pd_drp = pd_raw["drop_seq"].to(dev)
                            pd_bias = encoder_bias_from_norm_ctx(pd_xi)
                            sh_pd = pd_s[:, 0]
                            pd_s_losses, pd_t_losses = [], []
                            for j in range(1, args.wm_k + 1):
                                sh_pd, _ = wm.step(sh_pd, pd_a[:, j - 1], pd_xi, cmap, bias=pd_bias)
                                vm = pd_val[:, j - 1]
                                vsum = vm.sum()
                                if float(vsum.item()) > 0.5:
                                    pd_s_losses.append((_state_err_per_sample(state_err, sh_pd, pd_s[:, j]) * vm).sum() / vsum)
                                    tl_j = F.binary_cross_entropy_with_logits(wm.term_logit(sh_pd.detach(), pd_xi), pd_drp[:, j - 1], reduction="none")
                                    pd_t_losses.append((tl_j * vm).sum() / vsum)
                            if pd_s_losses:
                                loss_wm_aux = loss_wm_aux + 0.35 * torch.stack(pd_s_losses).mean() + 0.50 * float(args.w_term) * torch.stack(pd_t_losses).mean()
                    if self_contact_net is not None and "self_contact" in tb:
                        sc_in = torch.cat((s_tb[..., sl.jq], sn_tb[..., sl.jq], sn_tb[..., sl.jv], sn_hat_tb[..., sl.cmd]), dim=-1)
                        loss_wm_aux = loss_wm_aux + F.binary_cross_entropy_with_logits(self_contact_net(sc_in).squeeze(-1), tb["self_contact"].to(dev))

                    if use_se3_geo:
                        s_seq = wb["s_seq"]
                        a_seq = wb["a_seq"]
                        xi_wb = wb["xi"]
                        bias_wb = encoder_bias_from_norm_ctx(xi_wb)
                        s_hat = s_seq[:, 0]
                        wm_losses = []
                        for j in range(1, args.wm_k + 1):
                            s_hat, _ = wm.step(s_hat, a_seq[:, j - 1], xi_wb, cmap, bias=bias_wb)
                            wm_losses.append(state_err(s_hat, s_seq[:, j]))
                        l_state = torch.stack(wm_losses).mean()
                        loss_wm_step = l_state + loss_wm_aux
                        if not torch.isfinite(loss_wm_step):
                            raise RuntimeError("Non-finite WM loss")

                        opt_wm.zero_grad(set_to_none=True)
                        loss_wm_step.backward()
                        torch.nn.utils.clip_grad_norm_(wm_params, 1.0)
                        opt_wm.step()

                        if wm_step_i == args.wm_steps - 1:
                            with torch.no_grad():
                                wm_rot_deg = float((geodesic_error_rot6d(s_hat[..., sl.or6], s_seq[:, -1, sl.or6]).mean() * 180.0 / math.pi).item())
                                wm_pos_mm = float(((s_hat[..., sl.oq] - s_seq[:, -1, sl.oq]).norm(dim=-1).mean() * 1e3).item())
                                R0_gt = rot6d_to_matrix(s_seq[:, 0, sl.or6])
                                Rk_gt = rot6d_to_matrix(s_seq[:, args.wm_k, sl.or6])
                                Rk_hat = rot6d_to_matrix(s_hat[..., sl.or6])
                                dtheta_k = geodesic_error_matrix(Rk_gt, R0_gt)
                                R_rel_gt = Rk_gt @ R0_gt.transpose(-2, -1)
                                R_rel_hat = Rk_hat @ R0_gt.transpose(-2, -1)
                                v_gt = torch.stack((R_rel_gt[:, 2, 1] - R_rel_gt[:, 1, 2], R_rel_gt[:, 0, 2] - R_rel_gt[:, 2, 0], R_rel_gt[:, 1, 0] - R_rel_gt[:, 0, 1]), dim=-1)
                                v_hat = torch.stack((R_rel_hat[:, 2, 1] - R_rel_hat[:, 1, 2], R_rel_hat[:, 0, 2] - R_rel_hat[:, 2, 0], R_rel_hat[:, 1, 0] - R_rel_hat[:, 0, 1]), dim=-1)
                                cos_all = F.cosine_similarity(v_hat, v_gt, dim=-1, eps=1e-8)
                                dm = dtheta_k >= math.radians(8.0)
                                if not bool(dm.any().item()):
                                    dm = dtheta_k >= math.radians(2.0)
                                wm_axis_cos = float(cos_all[dm].mean().item()) if bool(dm.any().item()) else float(cos_all.mean().item())
                                batch_rot_k_deg = float((dtheta_k.mean() * 180.0 / math.pi).item())
                                gt_rel_rot_deg = 0.0
                                if rel_readout is not None and not use_se3_cal_collect:
                                    R_goal_wb = quat_to_matrix(wb["info_seq"][:, 0, nj + 3 : nj + 7])
                                    R_gt_last = rot6d_to_matrix(s_seq[:, -1, sl.or6])
                                    R_rel_last = R_goal_wb @ R_gt_last.transpose(-2, -1)
                                    tr_last = R_rel_last.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
                                    d_theta_last = torch.acos(((tr_last - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6))
                                    obs_mask = d_theta_last <= math.radians(110.0)
                                    pred_gt_last = rel_readout(unit_vec(wb["z_seq"][:, -1]), unit_vec(wb["g_seq"][:, 0]))
                                    err_gt_last = geodesic_error_matrix(rot6d_to_matrix(pred_gt_last), R_rel_last) * (180.0 / math.pi)
                                    gt_rel_rot_deg = float(err_gt_last[obs_mask].mean().item()) if bool(obs_mask.any().item()) else float(err_gt_last.mean().item())
                                z_std = 0.0 if use_se3_cal_collect else float(wb["z_seq"].reshape(-1, wb["z_seq"].shape[-1]).std(dim=0).mean().item())
                            wm_metrics = {
                                "l_wm": float(l_state.item()),
                                "l_term": float(l_term_bal.item()),
                                "wm_rot_deg": wm_rot_deg,
                                "wm_pos_mm": wm_pos_mm,
                                "wm_axis_cos": wm_axis_cos,
                                "batch_rot_k_deg": batch_rot_k_deg,
                                "buf_rot8_deg": buf_rot8_deg,
                                "buf_dyn_frac": buf_dyn_frac,
                                "z_std": z_std,
                            }
                            if fixed24_live:
                                wm_metrics.update(_fixed24_replay_pose_metrics(wb, sl.or6, nj))
                            else:
                                wm_metrics.update(
                                    dg_rel_rot_deg=gt_rel_rot_deg, gt_rel_rot_deg=gt_rel_rot_deg,
                                    dg_cos_sim=1.0, vis_mse_loss=0.0, vis_skill_score=1.0,
                                )
                    else:
                        wb["goal_r6"] = matrix_to_rot6d(quat_to_matrix(wb["info_seq"][:, 0, nj + 3 : nj + 7]))
                        res = compute_multiobj_wm_and_vis_loss(
                            wm, state_err, delta_g, cmap, wb,
                            w_vis=args.w_vis, w_raw=args.w_vis_raw, w_term=0.0,
                            bias_from_ctx=encoder_bias_from_norm_ctx,
                            rel_readout=rel_readout,
                            shape_readout=actor.shape_readout,
                            w_dg_rel=(float(args.w_dg_rel) if rel_readout is not None else 0.0),
                            w_dg_shape=(float(getattr(args, "w_dg_shape", 0.5)) if actor.shape_readout is not None else 0.0),
                            w_dg_temp=(float(getattr(args, "w_dg_temp", 0.25)) if rel_readout is not None else 0.0),
                            w_dg_cont=float(getattr(args, "w_dg_cont", 0.5)),
                            alpha=pre_alpha,
                            wm_k=args.wm_k,
                            dyn_weight_scale=float(getattr(args, "dyn_weight_scale", 0.0)),
                            dyn_weight_ref_deg=15.0,
                        )
                        loss_wm_step = res["l_wm"] + loss_wm_aux
                        loss_dg_step = res["l_dg_total"]
                        if not (torch.isfinite(loss_wm_step) and torch.isfinite(loss_dg_step)):
                            raise RuntimeError("Non-finite WM/vis loss")

                        opt_wm.zero_grad(set_to_none=True)
                        loss_wm_step.backward()
                        torch.nn.utils.clip_grad_norm_(wm_params, 1.0)
                        opt_wm.step()

                        opt_dg.zero_grad(set_to_none=True)
                        loss_dg_step.backward()
                        torch.nn.utils.clip_grad_norm_(delta_g.parameters(), 1.0)
                        opt_dg.step()

                        if wm_step_i == args.wm_steps - 1:
                            wm_metrics = {
                                "l_wm": float(res["l_state"].item()),
                                "l_term": float(l_term_bal.item()),
                                "wm_rot_deg": float(res["wm_rot_deg"]),
                                "wm_pos_mm": float(res["wm_pos_mm"]),
                                "wm_axis_cos": float(res["wm_axis_cos"]),
                                "batch_rot_k_deg": float(res["batch_rot_k_deg"]),
                                "buf_rot8_deg": buf_rot8_deg,
                                "buf_dyn_frac": buf_dyn_frac,
                                "dg_rel_rot_deg": float(res["dg_rel_rot_deg"]),
                                "gt_rel_rot_deg": float(res["gt_rel_rot_deg"]),
                                "dg_cos_sim": float(res["dg_cos_sim"]),
                                "vis_mse_loss": float(res["vis_mse_loss"]),
                                "vis_skill_score": float(res["vis_skill_score"]),
                                "z_std": float(res["z_std"]),
                            }

                st: dict[str, Any] = dict(update=n_up, **wm_metrics)
                if fixed24_live:
                    visual_summary = (
                        f"image mean degrees wrist {st['fixed24_wrist_deg']:.2f} goal {st['fixed24_goal_deg']:.2f} "
                        f"relative {st['fixed24_relative_deg']:.2f} p90 {st['fixed24_relative_p90_deg']:.2f}"
                    )
                else:
                    visual_summary = (
                        f"dg_rel {st['dg_rel_rot_deg']:.2f}deg (gt {st['gt_rel_rot_deg']:.2f}deg) "
                        f"cos {st['dg_cos_sim']:.3f} skill {st['vis_skill_score']:.3f}"
                    )
                if n_up <= args.wm_only:
                    now_wall = time.perf_counter()
                    up_dt = now_wall - last_up_wall
                    last_up_wall = now_wall
                    s_per_up_list.append(up_dt)
                    st["s_per_update"] = up_dt
                    st["collect_fps"] = collect_steps / max(collect_time_s, 1e-6)
                    st["vram_peak_gb"] = (torch.cuda.max_memory_allocated(dev) / (1024 ** 3)) if dev.startswith("cuda") else 0.0
                    st["curr_tol_deg"] = float(math.degrees(base_task.goal_tol_rad))
                    log_f.write(json.dumps(st) + "\n")
                    log_f.flush()
                    last_log = st
                    if n_up % args.log_every == 0:
                        print(
                            f"[multiobj wm-only] up {n_up} | fps {st['collect_fps']:.1f} {up_dt:.2f}s/up vram {st['vram_peak_gb']:.2f}GB | "
                            f"buf_rot8 {buf_rot8_deg:.1f}deg ({buf_dyn_frac*100:.0f}%>=8) ax_cos {st['wm_axis_cos']:.3f} | "
                            f"L_wm {st['l_wm']:.2f} (rot@k {st['wm_rot_deg']:.2f}deg pos@k {st['wm_pos_mm']:.2f}mm) "
                            f"{visual_summary}",
                            flush=True,
                        )
                    if n_up == args.wm_only or n_up % args.ckpt_every == 0:
                        torch.save(
                            dict(
                                update=int(n_up),
                                wm=wm.state_dict(),
                                delta_g=delta_g.state_dict(),
                                critic=critic.state_dict(),
                                state_err=state_err.state_dict(),
                                c_mu=c_mu.detach().cpu(),
                                c_sd=c_sd.detach().cpu(),
                                cnames=cnames,
                                meta=meta,
                            ),
                            out / "models_multiobj_latest.pt",
                        )
                    continue

                # Stage 3: Zero-render Imagination BPTT (H=16, 0 E_vis calls)
                vis_calls_before = vis_encoder.forward_calls
                for m in (wm, delta_g):
                    for p in m.parameters():
                        p.requires_grad_(False)
                actor_enabled = n_up > args.wm_only + args.critic_warmup
                for p in actor_trainable:
                    p.requires_grad_(actor_enabled)

                n_actor_substeps = max(1, int(getattr(args, "actor_steps_per_update", 1))) if actor_enabled else 1
                for _pi_sub in range(n_actor_substeps):
                    starts_b = replay.sample_windows(
                        args.starts,
                        horizon=1,
                        history_len=args.obs_window,
                        reset_start_frac=float(getattr(args, "reset_start_frac", 0.0)),
                    )
                    s = starts_b["s_seq"][:, 0].to(dev)
                    s0_anchor = s.detach()
                    z0_anchor_raw = starts_b["z_seq"][:, 0].to(dev).detach()
                    xi_raw = starts_b["xi"].to(dev)
                    bbox_gt = xi_raw[:, -OBJ_XI_DIM : -OBJ_XI_DIM + 3]
                    ctx = norm_c(xi_raw)
                    plant = starts_b["plant"].to(dev)
                    info = starts_b["info_seq"][:, 0].to(dev)
                    imag_goal_q = info[:, nj + 3 : nj + 7]
                    imag_g_r6 = task.goal_rot6d(imag_goal_q)
                    imag_z_goal_raw = starts_b["g_seq"][:, 0].to(dev)
                    imag_hold = info[:, nj + 7]
                    prev_a = starts_b["prev_a"].to(dev)
                    start_obj_ids = starts_b["obj_idx"].to(dev)
                    start_mat_ids = starts_b["mat_idx"].to(dev)
                    enc_bias = encoder_bias_from_norm_ctx(ctx)

                    imag_frac = min(1.0, max(0, n_up - args.wm_only) / max(1, args.imag_noise_updates))
                    imag_sigma = args.imag_noise + (args.imag_noise_final - args.imag_noise) * imag_frac
                    if not safety_anneal_unlocked:
                        safety_scale = float(args.safety_start_scale)
                    else:
                        anneal_frac = min(
                            1.0,
                            max(0.0, (actor_updates - safety_anneal_start_up) / max(1, int(args.safety_anneal_updates))),
                        )
                        s_a0 = float(getattr(args, "safety_anneal_start_scale", 0.05))
                        s_max = float(getattr(args, "safety_max_scale", 1.0))
                        safety_scale = s_a0 + (s_max - s_a0) * anneal_frac

                    J = torch.zeros(args.starts, device=dev)
                    surv = torch.ones(args.starts, device=dev)
                    disc = 1.0
                    feats, rews, conts = [], [], []
                    goal_switches = 0
                    goal_ring_ends = 0
                    if fixed24_live:
                        active = torch.ones(args.starts, device=dev, dtype=torch.bool)
                        valid_steps = []

                    use_closed_loop = (
                        args.vis_grad_mode == "closed_loop"
                        and closed_loop_unlocked
                        and n_up > args.wm_only + args.critic_warmup + int(args.closed_loop_warmup_updates)
                    )

                    if use_se3_geo:
                        prop_hist = starts_b["o_prop_hist"].to(dev).detach()
                        if fixed24_live:
                            imag_R_goal = aligned_rotation(imag_z_goal_raw)
                            imag_vis = Fixed24ImaginedReadout(
                                s, starts_b["z_hist"].to(dev), nj=nj, multi_frame_vis=actor.multi_frame_vis,
                            )
                        elif fixed24:
                            imag_R_goal = quat_to_matrix(imag_goal_q)
                            imag_vis = Fixed24CalibratedReadout(
                                s, imag_goal_q, nj=nj, multi_frame_vis=actor.multi_frame_vis,
                            )
                        else:
                            imag_R_goal = quat_to_matrix(imag_goal_q)
                            imag_vis = ImaginedVisualReadout(
                                s,
                                imag_goal_q,
                                bbox_gt,
                                nj=nj,
                                alpha=pre_alpha,
                                multi_frame_vis=bool(getattr(args, "multi_frame_vis", False)),
                            )
                        imag_win = None
                        tracker_cm = ExitStack()
                    else:
                        prop_hist = None
                        imag_R_goal = None
                        imag_vis = None
                        imag_win = RollingObsWindow(args.starts, args.obs_window, d_prop, args.d_z, dev)
                        imag_win.reset_from_history(starts_b["o_prop_hist"].to(dev), unit_vec(starts_b["z_hist"].to(dev)))
                        tracker_cm = TrajectoryGradTracker(actor.net, multiplier=10.0) if (use_closed_loop and actor_enabled) else ExitStack()

                    with tracker_cm as grad_tracker:
                        pre_tanh_abs_sum = 0.0
                        h_imag = (
                            starts_b["h0"].to(dev).unsqueeze(0).detach()
                            if (actor.use_gru and "h0" in starts_b)
                            else (actor.init_hidden(args.starts, dev) if actor.use_gru else None)
                        )
                        for _h in range(args.horizon):
                            if fixed24_live:
                                valid_steps.append(active)
                            feats.append(critic_feat_with_safety(s, info, imag_g_r6, imag_hold, ctx, safety_scale).detach())
                            if use_se3_geo:
                                geo_feat = imag_vis.step(s, imag_R_goal, closed_loop=use_closed_loop)
                                if actor.use_gru:
                                    step_out, h_imag = actor.forward_from_geo_step(
                                        prop_hist, geo_feat, h=h_imag, noise=imag_sigma, return_pre_tanh=True
                                    )
                                    a, pre_tanh = step_out
                                else:
                                    a, pre_tanh = actor.forward_from_geo(
                                        prop_hist, geo_feat, noise=imag_sigma, return_pre_tanh=True
                                    )
                            else:
                                obs_in = imag_win.actor_obs(unit_vec(imag_z_goal_raw))
                                if actor.use_gru:
                                    step_out, h_imag = actor.step_recurrent(
                                        obs_in, h=h_imag, noise=imag_sigma, return_pre_tanh=True
                                    )
                                    a, pre_tanh = step_out
                                else:
                                    a, pre_tanh = actor(obs_in, noise=imag_sigma, return_pre_tanh=True)
                            pre_tanh_abs_sum += float(pre_tanh.detach().abs().mean().item())
                            s2, term_logit = wm.step(s, a, ctx, cmap, bias=enc_bias)

                            r_vec, next_hold, completed_hard, _ = task.step_reward_terms(
                                s, s2, info, imag_g_r6, imag_hold, plant,
                                act_cur=a, act_prev=prev_a, encoder_bias=enc_bias, penalty_scale=1.0,
                            )
                            extra_pen = torch.zeros(args.starts, device=dev)
                            q, next_q = s[..., sl.jq], s2[..., sl.jq]
                            cmd_phys = s2[..., sl.cmd] - enc_bias
                            qd, next_qd = s[..., sl.jv], s2[..., sl.jv]
                            if safety_scale > 0.0:
                                if args.effort_weight > 0:
                                    extra_pen = extra_pen - args.effort_weight * safety_scale * torch.maximum(
                                        effort_cost(q, qd, cmd_phys, plant, args.effort_budget),
                                        effort_cost(next_q, next_qd, cmd_phys, plant, args.effort_budget),
                                    )
                                if args.effort_peak_weight > 0:
                                    extra_pen = extra_pen - args.effort_peak_weight * safety_scale * torch.maximum(
                                        effort_peak_cost(q, qd, cmd_phys, plant, args.effort_peak_budget),
                                        effort_peak_cost(next_q, next_qd, cmd_phys, plant, args.effort_peak_budget),
                                    )
                                if clearance is not None:
                                    extra_pen = extra_pen - args.thumb_clearance_weight * safety_scale * clearance_cost(
                                        clearance, q, next_q, args.thumb_clearance_mm * 1e-3
                                    )
                                if args.joint_margin_weight > 0:
                                    margin = math.radians(args.joint_margin_deg)
                                    q_lim = next_q + enc_bias
                                    dist_lim = torch.minimum(q_lim - cmap.lo, cmap.hi - q_lim)
                                    extra_pen = extra_pen - args.joint_margin_weight * safety_scale * ((margin - dist_lim) / margin).clamp_min(0.0).square().sum(-1)
                                if self_contact_net is not None:
                                    sc_in_im = torch.cat((q, next_q, next_qd, s2[..., sl.cmd]), dim=-1)
                                    extra_pen = extra_pen - args.self_contact_weight * safety_scale * self_contact_net(sc_in_im).squeeze(-1).sigmoid()

                            p_term = torch.sigmoid(term_logit)
                            if args.term_drop_penalty > 0:
                                extra_pen = extra_pen - args.term_drop_penalty * p_term
                            if float(getattr(args, "w_z_drop", 0.0)) > 0.0:
                                z_world_s2 = (base_task.base_p + quat_apply(base_task.base_q.expand(s2.shape[0], 4), s2[..., sl.oq]))[:, 2]
                                dz_sag = (info[:, nj + 2] - z_world_s2 - float(getattr(args, "z_drop_free_m", 0.010))).clamp_min(0.0)
                                extra_pen = extra_pen - float(args.w_z_drop) * dz_sag.square()
                            if float(getattr(args, "w_time_pen", 0.0)) != 0.0:
                                extra_pen = extra_pen + float(args.w_time_pen)

                            r_step = (r_vec.sum(dim=-1) + extra_pen) * dt
                            if float(getattr(args, "w_pre_tanh", 0.0)) > 0.0:
                                r_step = r_step - float(args.w_pre_tanh) * pre_tanh.square().mean(dim=-1)
                            J = J + disc * surv * r_step
                            rews.append(r_step.detach())
                            conts.append((1.0 - p_term).detach())
                            surv = surv * (1.0 - p_term)
                            disc *= args.gamma

                            if fixed24_live:
                                completed_hard = completed_hard & active
                            if completed_hard.any():
                                if h_imag is not None:
                                    h_imag = h_imag * (~completed_hard).to(h_imag.dtype).view(1, -1, 1)
                                goal_switches += int(completed_hard.sum().item())
                                ch_idx = completed_hard.nonzero(as_tuple=False).squeeze(-1)
                                if fixed24_live:
                                    with torch.no_grad():
                                        oids, slots = start_obj_ids[ch_idx], start_mat_ids[ch_idx]
                                        counts = goal_ring_cnt[oids.cpu(), slots.cpu()].to(dev)
                                        candidates = goal_ring_q[oids, slots]
                                        current = matrix_to_quat(rot6d_to_matrix(s2[ch_idx, sl.or6]))
                                        picks, found = _pick_fixed24_goal(
                                            current, imag_goal_q[ch_idx], candidates, counts,
                                            max(curr_min_angle_rad(), base_task.goal_tol_rad + 1e-5),
                                            curr_max_angle_rad(),
                                        )
                                        switched = ch_idx[found]
                                        new_q = candidates[found, picks[found]]
                                        new_z = goal_ring_z[oids[found], slots[found], picks[found]]
                                        imag_goal_q = imag_goal_q.clone()
                                        imag_goal_q[switched] = new_q
                                        imag_g_r6 = imag_g_r6.clone()
                                        imag_g_r6[switched] = task.goal_rot6d(new_q)
                                        imag_z_goal_raw = imag_z_goal_raw.clone()
                                        imag_z_goal_raw[switched] = new_z
                                        imag_R_goal = aligned_rotation(imag_z_goal_raw)
                                        exhausted = ch_idx[~found]
                                        active = active.clone()
                                        active[exhausted] = False
                                        goal_switches -= exhausted.numel()
                                        goal_ring_ends += exhausted.numel()
                                    # The current completion reward counts exactly once. End the
                                    # actor and critic returns when we cannot supply a new image.
                                    conts[-1] = conts[-1] * active
                                    surv = surv * active
                                    next_hold = torch.where(completed_hard, 0.0, next_hold)
                                elif use_se3_geo:
                                    with torch.no_grad():
                                        s2_76 = state_rot6d_to_quat(s2[ch_idx], nj=nj)
                                        new_gq = sample_goals_for_quats(s2_76[:, base_task.S["quat"]])
                                    imag_goal_q = imag_goal_q.clone()
                                    imag_goal_q[ch_idx] = new_gq
                                    imag_g_r6 = imag_g_r6.clone()
                                    imag_g_r6[ch_idx] = task.goal_rot6d(new_gq)
                                    imag_R_goal = quat_to_matrix(imag_goal_q)
                                    imag_vis.on_goal_switch(completed_hard, s2, imag_R_goal)
                                    next_hold = torch.where(completed_hard, 0.0, next_hold)
                                else:
                                    with torch.no_grad():
                                        s2_76 = state_rot6d_to_quat(s2[ch_idx], nj=nj)
                                        q_cur_sub = s2_76[:, base_task.S["quat"]]
                                        oids_sub = start_obj_ids[ch_idx].cpu().tolist()
                                        mids_sub = start_mat_ids[ch_idx].cpu().tolist()
                                        new_q_list, new_z_list = [], []
                                        lo_a, hi_a = curr_min_angle_rad(), curr_max_angle_rad()
                                        for row_i, (oid, mslot) in enumerate(zip(oids_sub, mids_sub)):
                                            valid_slot = (0 <= mslot < num_mat_slots)
                                            cnt = int(goal_ring_cnt[oid, mslot].item()) if valid_slot else 0
                                            if cnt > 0:
                                                c_qs = goal_ring_q[oid, mslot, :cnt]
                                                ang = so3_task.geodesic_error(q_cur_sub[row_i : row_i + 1].expand(cnt, -1), c_qs)
                                                valid = (ang >= lo_a) & (ang <= hi_a)
                                                if not valid.any():
                                                    valid = ang >= 0.35
                                                cands = valid.nonzero(as_tuple=False).squeeze(-1)
                                                pick_i = int(cands[torch.randint(0, len(cands), (1,), device=dev)].item()) if len(cands) > 0 else int(torch.randint(0, cnt, (1,), device=dev).item())
                                                new_q_list.append(goal_ring_q[oid, mslot, pick_i])
                                                new_z_list.append(goal_ring_z[oid, mslot, pick_i])
                                            else:
                                                new_q_list.append(imag_goal_q[ch_idx[row_i]])
                                                new_z_list.append(imag_z_goal_raw[ch_idx[row_i]])
                                        new_gq = torch.stack(new_q_list, dim=0)
                                        new_gz = torch.stack(new_z_list, dim=0)
                                        new_gr6 = task.goal_rot6d(new_gq)
                                    imag_goal_q = imag_goal_q.clone()
                                    imag_goal_q[ch_idx] = new_gq
                                    imag_g_r6 = imag_g_r6.clone()
                                    imag_g_r6[ch_idx] = new_gr6
                                    imag_z_goal_raw = imag_z_goal_raw.clone()
                                    imag_z_goal_raw[ch_idx] = new_gz
                                    next_hold = torch.where(completed_hard, 0.0, next_hold)

                            if fixed24:
                                q_obs_imag = next_q + enc_bias
                            else:
                                lag = torch.rand(args.starts, device=dev) < 0.5
                                q_obs_imag = torch.where(lag[:, None], q, next_q) + enc_bias
                            o_prop_imag = proprio_3x(q_obs_imag, s2[..., sl.cmd], a, q_default, noise_std=args.obs_noise)
                            if use_se3_geo:
                                prop_hist = torch.cat((prop_hist[:, 1:], o_prop_imag.unsqueeze(1)), dim=1)
                            else:
                                z_hat_raw = delta_g(s2, s0_anchor, z0_anchor_raw, ctx)
                                z_hat_u = unit_vec(z_hat_raw)
                                z_for_actor = z_hat_u if use_closed_loop else z_hat_u.detach()
                                imag_win.push(o_prop_imag, z_for_actor)
                            s = s2
                            prev_a = a
                            imag_hold = next_hold

                        J_rew = J
                        fH = critic_feat_with_safety(s, info, imag_g_r6, imag_hold, ctx, safety_scale)
                        critic_scale = (
                            min(1.0, max(0.0, (actor_updates - int(args.critic_bootstrap_start)) / max(1, int(args.critic_bootstrap_ramp))))
                            if int(args.critic_bootstrap_ramp) > 0
                            else (1.0 if actor_updates >= int(args.critic_bootstrap_start) else 0.0)
                        )
                        boot_clip_frac = 0.0
                        if critic_scale > 0.0:
                            v_H = target_critic(fH)
                            boot_ratio = float(getattr(args, "critic_boot_grad_ratio", 0.0))
                            if actor_enabled and boot_ratio > 0.0:
                                g_boot_sH = torch.autograd.grad(
                                    (critic_scale * disc * surv.detach() * v_H).sum(),
                                    s,
                                    retain_graph=True,
                                    allow_unused=True,
                                )[0]
                                g_rew_sH = torch.autograd.grad(
                                    J_rew.sum(),
                                    s,
                                    retain_graph=True,
                                    allow_unused=True,
                                )[0]
                                if g_boot_sH is not None:
                                    if g_rew_sH is not None:
                                        ref_norm = g_rew_sH.detach().norm(dim=-1, keepdim=True).clamp_min(1e-4)
                                        boot_norm = g_boot_sH.detach().norm(dim=-1, keepdim=True)
                                        cap = boot_ratio * ref_norm
                                        scale = (cap / boot_norm.clamp_min(1e-6)).clamp_max(1.0)
                                        boot_clip_frac = float((boot_norm > cap).float().mean().item())
                                        g_boot_clamped = (g_boot_sH * scale).detach()
                                    else:
                                        g_boot_clamped = g_boot_sH.detach()
                                    J = (
                                        J_rew
                                        + critic_scale * disc * (surv * v_H.detach())
                                        + ((s - s.detach()) * g_boot_clamped).sum(dim=-1)
                                    )
                                else:
                                    J = J_rew + critic_scale * disc * surv * v_H
                            else:
                                J = J_rew + critic_scale * disc * surv * v_H
                        loss_per_traj = -J

                        grad_stats = {"g_median": 0.0, "g_max": 0.0, "clipped_frac": 0.0, "min_scale": 1.0}
                        gn_actor = 0.0
                        if actor_enabled:
                            opt_pi.zero_grad(set_to_none=True)
                            if (not use_se3_geo) and use_closed_loop:
                                grad_stats = grad_tracker.backward_with_median_cap(
                                    loss_per_traj, actor_trainable, max_global_grad_norm=1.0
                                )
                                gn_actor = float(grad_stats["g_median"])
                            else:
                                loss_per_traj.mean().backward()
                                gn_actor = float(torch.nn.utils.clip_grad_norm_(actor_trainable, 1.0))
                            torch.nn.utils.clip_grad_value_(actor_trainable, 0.15)
                            finite_ok = all(torch.isfinite(p.grad).all() for p in actor_trainable if p.grad is not None)
                            progress_guard.record("actor", bool(finite_ok))
                            if finite_ok:
                                opt_pi.step()
                                actor_updates += 1
                                if ema_actor is not None:
                                    with torch.no_grad():
                                        for pe, pa in zip(ema_actor.parameters(), actor.parameters(), strict=True):
                                            pe.lerp_(pa, 1.0 - args.ema)
                                        for be, ba in zip(ema_actor.buffers(), actor.buffers(), strict=True):
                                            be.copy_(ba)

                    with torch.no_grad():
                        feats.append(fH.detach())
                        X = torch.stack(feats)
                        if fixed24_live:
                            critic.norm.update(X[torch.stack(valid_steps + [active])])
                        else:
                            critic.norm.update(X)
                        target_critic.norm.load_state_dict(critic.norm.state_dict())
                        V = target_critic(X)
                        Rt = V[-1]
                        tgt = []
                        for h in reversed(range(args.horizon)):
                            Rt = rews[h] + args.gamma * conts[h] * ((1.0 - args.lam) * V[h + 1] + args.lam * Rt)
                            tgt.append(Rt)
                        T = torch.stack(tgt[::-1]).clamp(-r_max / (1.0 - args.gamma), r_max / (1.0 - args.gamma))
                    if fixed24_live:
                        valid_transitions = torch.stack(valid_steps)
                        Xf, Tf = X[:-1][valid_transitions], T[valid_transitions]
                    else:
                        Xf, Tf = X[:-1].reshape(-1, X.shape[-1]), T.reshape(-1)
                    lv_val = 0.0
                    for _ in range(5):
                        perm = torch.randperm(len(Xf), device=dev)
                        for mb in perm.chunk(4):
                            lv = (critic(Xf[mb]) - Tf[mb]).pow(2).mean()
                            opt_v.zero_grad(set_to_none=True)
                            lv.backward()
                            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                            opt_v.step()
                            lv_val = float(lv.item())
                    with torch.no_grad():
                        for pt, pc in zip(target_critic.parameters(), critic.parameters(), strict=True):
                            pt.lerp_(pc, 0.02)
                        target_critic.norm.load_state_dict(critic.norm.state_dict())

                assert vis_encoder.forward_calls == vis_calls_before, "Contract A violation inside Stage 3!"
                for m in (wm, delta_g):
                    for p in m.parameters():
                        p.requires_grad_(True)
                for p in actor_trainable:
                    p.requires_grad_(True)

                require_finite_model_state({"actor": actor, "critic": critic, "wm": wm, "delta_g": delta_g, "vis_encoder": vis_encoder})

                now_wall = time.perf_counter()
                up_dt = now_wall - last_up_wall
                last_up_wall = now_wall
                s_per_up_list.append(up_dt)

                if collect_steps > last_collect_steps:
                    eval_span = max(1, actor_eval_steps_total - last_eval_steps)
                    alive_span = max(1, alive_steps_total - last_alive_steps)
                    d_ang = (ang_speed_sum - last_ang_sum) / alive_span
                    omega_now, dir_now = float(d_ang[0]), float(d_ang[1])
                    env_min_span = max(1e-9, eval_span * dt / 60.0)
                    gpm_now = (goal_hits_total - last_hits) / env_min_span
                    drops_now = (ep_drops - last_drops) / env_min_span
                    stalls_now = (ep_stalls - last_stalls) / env_min_span
                    if actor_updates > 0:
                        ema_omega_3d = omega_now if ema_omega_3d == 0.0 else (0.95 * ema_omega_3d + 0.05 * omega_now)
                        ema_dir = 0.95 * ema_dir + 0.05 * dir_now
                        ema_gpm = 0.95 * ema_gpm + 0.05 * gpm_now
                        ema_drops = drops_now if actor_updates == 1 else (0.90 * ema_drops + 0.10 * drops_now)
                        ema_stalls = stalls_now if actor_updates == 1 else (0.90 * ema_stalls + 0.10 * stalls_now)
                        if (
                            ema_dir >= float(getattr(args, "safety_gate_dir_thresh", 0.18))
                            and ema_omega_3d >= float(getattr(args, "safety_gate_w3d_thresh", 0.65))
                        ):
                            safety_gate_streak += 1
                            if not safety_anneal_unlocked and safety_gate_streak >= int(getattr(args, "safety_gate_hold_updates", 50)):
                                safety_anneal_unlocked = True
                                safety_anneal_start_up = actor_updates
                                print(
                                    f"[multiobj] SAFETY GATE PASSED -> annealing safety_scale "
                                    f"{getattr(args, 'safety_anneal_start_scale', 0.05):.2f}->{getattr(args, 'safety_max_scale', 1.0):.2f} over "
                                    f"{getattr(args, 'safety_anneal_updates', 600)} pi updates at up {n_up} "
                                    f"(pi {actor_updates}, dir={ema_dir:.3f}, w3d={ema_omega_3d:.2f})",
                                    flush=True,
                                )
                        else:
                            safety_gate_streak = 0
                        if (
                            not safety_anneal_unlocked
                            and int(getattr(args, "safety_force_unlock_actor_updates", 0)) > 0
                            and actor_updates >= int(args.safety_force_unlock_actor_updates)
                        ):
                            safety_anneal_unlocked = True
                            safety_anneal_start_up = actor_updates
                            print(
                                f"[multiobj] SAFETY FORCE UNLOCK -> annealing safety_scale "
                                f"{getattr(args, 'safety_anneal_start_scale', 0.05):.2f}->{getattr(args, 'safety_max_scale', 1.0):.2f} "
                                f"at up {n_up} (pi {actor_updates}, dir={ema_dir:.3f}, w3d={ema_omega_3d:.2f})",
                                flush=True,
                            )
                        if (
                            ema_dir >= float(getattr(args, "closed_loop_dir_thresh", 0.15))
                            and ema_omega_3d >= float(getattr(args, "closed_loop_w3d_thresh", 0.60))
                            and ema_drops <= float(getattr(args, "closed_loop_max_drops", 3.5))
                        ):
                            closed_loop_gate_streak += 1
                            if not closed_loop_unlocked and closed_loop_gate_streak >= int(getattr(args, "closed_loop_hold_updates", 100)):
                                closed_loop_unlocked = True
                                print(
                                    f"[multiobj] PERFORMANCE GATE PASSED -> unlocking closed_loop at up {n_up} "
                                    f"(pi {actor_updates}, dir={ema_dir:.3f}, w3d={ema_omega_3d:.2f}, drops={ema_drops:.2f}/m)",
                                    flush=True,
                                )
                        else:
                            closed_loop_gate_streak = 0
                        n_lvl_max = len(tol_curr_levels) if use_tol_curr else len(curr_levels)
                        if (
                            curr_level + 1 < n_lvl_max
                            and actor_updates - level_start_actor_up >= args.goal_curr_min_actor_updates
                            and ema_drops <= args.goal_curr_max_drops
                            and (ema_dir >= args.goal_curr_dir_thresh or ema_gpm >= args.goal_curr_gpm_thresh)
                        ):
                            curr_level += 1
                            level_start_actor_up = actor_updates
                            if use_tol_curr:
                                new_tol_rad = math.radians(tol_curr_levels[curr_level])
                                base_task.goal_tol_rad = new_tol_rad
                                base_task.prec_scale = max(float(args.prec_scale), 0.90 * new_tol_rad)
                                print(
                                    f"[multiobj] tol-curriculum -> {tol_curr_levels[curr_level]:.0f} deg at up {n_up} "
                                    f"(pi {actor_updates}, dir={ema_dir:.3f}, gpm={ema_gpm:.2f}, drops={ema_drops:.2f}/m)",
                                    flush=True,
                                )
                            else:
                                print(
                                    f"[multiobj] curriculum -> {curr_levels[curr_level]:.0f} deg at up {n_up} "
                                    f"(pi {actor_updates}, dir={ema_dir:.3f}, gpm={ema_gpm:.2f}, drops={ema_drops:.2f}/m)",
                                    flush=True,
                                )
                    if r_cnt_span > 0:
                        r_mean = r_sum_span / r_cnt_span
                        last_real_terms = dict(
                            real_rot_progress=float(r_mean[rew_idx_prog].item()),
                            real_rot_align=float(r_mean[rew_idx_align].item()),
                            real_ortho_spin=float(r_mean[rew_idx_ortho].item()),
                            real_reward_per_s=float(r_mean.sum().item()) + float(getattr(args, "w_time_pen", 0.0)),
                        )
                        r_sum_span.zero_()
                        r_cnt_span = 0
                    last_collect_steps = collect_steps
                    last_eval_steps = actor_eval_steps_total
                    last_alive_steps = alive_steps_total
                    last_hits = goal_hits_total
                    last_drops = ep_drops
                    last_stalls = ep_stalls
                    last_ang_sum = ang_speed_sum.clone()

                fps = collect_steps / max(collect_time_s, 1e-6)
                vram_gb = (torch.cuda.max_memory_allocated(dev) / (1024 ** 3)) if dev.startswith("cuda") else 0.0
                imag_r = float(torch.stack(rews).mean().item() / dt) if rews else 0.0
                if fixed24_live:
                    imag_r = torch.stack(rews)[valid_transitions].mean().item() / dt
                pre_tanh_abs = float(pre_tanh_abs_sum / max(1, int(args.horizon)))
                curr_tol_deg = float(math.degrees(base_task.goal_tol_rad))
                curr_max_deg_val = float(math.degrees(curr_max_angle_rad()))
                st.update(
                    J=float(J.detach().mean().item()),
                    imag_r=imag_r,
                    surv=float(surv.detach().mean().item()),
                    v_loss=lv_val,
                    gn=gn_actor,
                    pre_tanh_abs=pre_tanh_abs,
                    boot_clip_frac=boot_clip_frac,
                    goal_switches=goal_switches,
                    goal_ring_ends=goal_ring_ends,
                    collect_fps=fps,
                    s_per_update=up_dt,
                    vram_peak_gb=vram_gb,
                    vis_grad_mode=args.vis_grad_mode,
                    active_grad_mode=("se3_closed" if (use_se3_geo and use_closed_loop) else ("se3_detached" if use_se3_geo else ("closed_loop" if use_closed_loop else "detached"))),
                    closed_loop_gate_streak=int(closed_loop_gate_streak),
                    closed_loop_unlocked=bool(closed_loop_unlocked),
                    safety_scale=float(safety_scale),
                    safety_gate_streak=int(safety_gate_streak),
                    safety_anneal_unlocked=bool(safety_anneal_unlocked),
                    actor_updates=actor_updates,
                    critic_scale=critic_scale,
                    curr_max_angle_deg=curr_max_deg_val,
                    curr_tol_deg=curr_tol_deg,
                    gait_explore_frac=cur_gait_frac,
                    explore_noise=float(cur_noise),
                    omega_3d_rad_s=ema_omega_3d,
                    ema_dir_rad_s=ema_dir,
                    ema_goals_per_env_min=ema_gpm,
                    ema_drops_per_env_min=ema_drops,
                    ema_stalls_per_env_min=ema_stalls,
                    **last_real_terms,
                    **grad_stats,
                )
                log_f.write(json.dumps(st) + "\n")
                log_f.flush()
                if tb_writer is not None:
                    for k_tb in (
                        "l_wm", "l_term", "wm_rot_deg", "wm_pos_mm", "wm_axis_cos", "buf_rot8_deg", "buf_dyn_frac",
                        "dg_rel_rot_deg", "gt_rel_rot_deg", "dg_cos_sim", "vis_mse_loss", "vis_skill_score",
                        "fixed24_wrist_deg", "fixed24_wrist_p90_deg", "fixed24_wrist_within2_frac",
                        "fixed24_goal_deg", "fixed24_goal_p90_deg", "fixed24_goal_within2_frac",
                        "fixed24_relative_deg", "fixed24_relative_p90_deg", "fixed24_relative_within2_frac",
                        "J", "imag_r", "surv", "gn", "pre_tanh_abs", "boot_clip_frac", "safety_scale",
                        "curr_max_angle_deg", "curr_tol_deg", "omega_3d_rad_s", "ema_dir_rad_s",
                        "ema_goals_per_env_min", "ema_drops_per_env_min", "ema_stalls_per_env_min",
                        "real_rot_progress", "collect_fps",
                    ):
                        if k_tb in st:
                            tb_writer.add_scalar(f"multiobj/{k_tb}", float(st[k_tb]), n_up)
                    if n_up % args.log_every == 0 or n_up == args.updates:
                        tb_writer.flush()
                last_log = st
                if n_up % args.log_every == 0 or n_up == args.updates:
                    print(
                        f"[multiobj {st['active_grad_mode']}] up {n_up} (pi {actor_updates}, max {curr_max_deg_val:.0f} tol {curr_tol_deg:.0f}deg) | "
                        f"fps {fps:.1f} {up_dt:.2f}s/up vram {vram_gb:.2f}GB | buf_rot8 {buf_rot8_deg:.1f}deg ax_cos {st.get('wm_axis_cos', 0.0):.3f} | "
                        f"L_wm {st['l_wm']:.2f} (rot@k {st['wm_rot_deg']:.2f}deg pos@k {st['wm_pos_mm']:.2f}mm) {visual_summary} | "
                        f"J {st['J']:.2f} cs {critic_scale:.2f} ss {safety_scale:.2f} imag {imag_r:.2f} surv {st['surv']:.3f} w3d {ema_omega_3d:.2f} dir {ema_dir:.3f} "
                        f"gpm {ema_gpm:.2f} drops/m {ema_drops:.2f} stalls/m {ema_stalls:.2f} rp {last_real_terms['real_rot_progress']:.2f} u_abs {pre_tanh_abs:.2f} bc {boot_clip_frac:.2f} gn {gn_actor:.2f}",
                        flush=True,
                    )

                if actor_updates >= 50 and (n_up % 50 == 0 or n_up % args.ckpt_every == 0) and ema_drops <= 3.5:
                    cand_score = (curr_level, float(ema_dir) - 0.015 * max(0.0, float(ema_drops) - 1.5))
                    if cand_score > best_score:
                        best_score = cand_score
                        _save_multiobj_deploy_ckpt(ckpt_dir / "actor_multiobj_best.pt", ema_actor or actor, vis_encoder, q_default, args, img_hw, n_up, meta, NOMINAL_D_PALM_M, DELTA_D_SCALE_M)

                if n_up % args.ckpt_every == 0:
                    _save_multiobj_deploy_ckpt(ckpt_dir / f"actor_multiobj_{n_up:06d}.pt", ema_actor or actor, vis_encoder, q_default, args, img_hw, n_up, meta, NOMINAL_D_PALM_M, DELTA_D_SCALE_M)
                    torch.save(
                        dict(
                            update=int(n_up),
                            wm=wm.state_dict(),
                            delta_g=delta_g.state_dict(),
                            critic=critic.state_dict(),
                            state_err=state_err.state_dict(),
                            c_mu=c_mu.detach().cpu(),
                            c_sd=c_sd.detach().cpu(),
                            cnames=cnames,
                            meta=meta,
                        ),
                        out / "models_multiobj_latest.pt",
                    )

        final_ckpt = ckpt_dir / "actor_multiobj_final.pt"
        _save_multiobj_deploy_ckpt(final_ckpt, ema_actor or actor, vis_encoder, q_default, args, img_hw, n_up, meta, NOMINAL_D_PALM_M, DELTA_D_SCALE_M)
        torch.save(
            dict(
                update=int(n_up),
                wm=wm.state_dict(),
                delta_g=delta_g.state_dict(),
                critic=critic.state_dict(),
                state_err=state_err.state_dict(),
                c_mu=c_mu.detach().cpu(),
                c_sd=c_sd.detach().cpu(),
                cnames=cnames,
                meta=meta,
            ),
            out / "models_multiobj_latest.pt",
        )
        return {"out": str(out), "actor_ckpt": str(final_ckpt), "updates": n_up, "actor_updates": actor_updates, **last_log}


def _save_multiobj_deploy_ckpt(
    path: Path,
    actor: Any,
    vis_encoder: Any,
    q_default: Any,
    args: Any,
    img_hw: tuple[int, int],
    update: int,
    cmap_meta: dict[str, Any],
    d_palm_nominal_m: float,
    delta_d_scale_m: float,
) -> None:
    import torch
    from upstream_env import JOINTS

    if getattr(args, "fixed24_appearance", False):
        vis_cfg = vis_encoder.checkpoint_config(path)
    else:
        vis_cfg = vis_encoder.config_dict() if hasattr(vis_encoder, "config_dict") else {}
        vis_cfg["vis_encoder"] = {k: v.detach().cpu() for k, v in vis_encoder.state_dict().items()}
    payload = {
        "recipe": "revo3_so3_multiobj_supermimic",
        "update": int(update),
        "actor": actor.checkpoint(),
        **vis_cfg,
        "d_z": int(args.d_z),
        "img_hw": tuple(int(v) for v in img_hw),
        "obs_window": int(args.obs_window),
        "d405_fovy": float(args.d405_fovy),
        "depth_mask_max_m": float(getattr(args, "depth_mask_max_m", 0.25)),
        "d_palm_nominal_m": float(d_palm_nominal_m),
        "delta_d_scale_m": float(delta_d_scale_m),
        "q_default": q_default.detach().cpu(),
        "joint_names": tuple(JOINTS),
        "delta_max_rad": float(args.delta_max_rad),
        "cmap_meta": cmap_meta,
        "env_args": {
            k: v for k, v in vars(args).items()
            if k.startswith("dr_") or k in ("d405_pos_jitter_mm", "d405_rot_jitter_deg", "scene_appearance_dr",
                                           "untextured_prob", "atlas_count", "atlas_seed", "fixed24_appearance")
        },
    }
    torch.save(payload, path)


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.device.startswith("cuda"):
        from portable import select_gpu

        gpu_idx = pick_idle_gpu(args.gpu)
        select_gpu(gpu_idx)
        args.gpu = gpu_idx
    summary = run_training(args)
    print(f"[multiobj] completed updates={summary['updates']} -> {summary['actor_ckpt']}", flush=True)


if __name__ == "__main__":
    main()
