"""Fast full-SO(3) SuperMimic trainer on the Revo3 U21 Left Option B hardware-safe plant."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import copy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
YAW_V9 = ROOT / "experiments/yaw_active_v9"
YAW_V10 = ROOT / "experiments/yaw_upstream_v10"

for path in (str(HERE), str(YAW_V9), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from pure_yaw_dr import add_pure_yaw_dr_args, pure_yaw_dr_options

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


def validated_plant(path: Path, parameter_dir: Path, joints: tuple[str, ...]):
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


def main():
    ap = argparse.ArgumentParser(description="Train Revo3 U21 Left fast SO(3) with Option B SuperMimic")
    ap.add_argument("command", nargs="?", choices=("train",), default="train")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--run-name")
    ap.add_argument("--gpu", type=int, default=5, help="physical GPU index")
    ap.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--envs", "--num-envs", type=int)
    ap.add_argument("--updates", "--iterations", type=int)
    ap.add_argument("--smoke", action="store_true", help="short verification run with smaller batches")
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--episode-seconds", type=float, default=20.0)
    ap.add_argument("--replay", type=int, default=900)
    ap.add_argument("--replay-device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--starts", type=int)
    ap.add_argument("--wm-steps", type=int)
    ap.add_argument("--wm-batch", type=int)
    ap.add_argument("--wm-k", type=int, default=8)
    ap.add_argument("--wm-hidden", default="1024,1024,1024")
    ap.add_argument("--wm-only", type=int)
    ap.add_argument("--critic-warmup", type=int, default=50)
    ap.add_argument("--finetune-from", type=Path, default=None, help="source SO(3) run dir for Stage 2 fine-tuning")
    ap.add_argument("--finetune-actor-update", type=int, default=None, help="optional periodic actor update to load")
    ap.add_argument("--warmstart-critic", action="store_true", help="also load critic state_dict from models_final.pt")
    ap.add_argument("--reset-start-frac", type=float, default=0.0, help="fraction of imagination starts sampled at ep_step==0")
    ap.add_argument("--utd", type=float, default=0.4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--actor-lr", type=float, default=1.5e-4)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--collect-ema", action="store_true")
    ap.add_argument("--warmup", type=int, default=64)
    ap.add_argument("--warmup-noise", type=float, default=0.20)
    ap.add_argument("--noise", type=float, default=0.08)
    ap.add_argument("--imag-noise", type=float, default=0.04)
    ap.add_argument("--imag-noise-final", type=float, default=0.01)
    ap.add_argument("--imag-noise-updates", type=int, default=4000)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--ckpt-min", type=float, default=10.0)
    ap.add_argument("--log-every", type=int)
    ap.add_argument("--torque", choices=("analytic", "learned"), default="analytic")

    # Hardware plant & cube
    ap.add_argument("--plant-archive", type=Path, required=True)
    ap.add_argument("--plant-parameter-dir", type=Path, required=True)
    ap.add_argument("--cube-side-mm", type=float, default=56.7)
    ap.add_argument("--cube-mass-g", type=float, default=104.31)
    ap.add_argument("--actuator-torque-scale", type=float, default=1.0)

    # Option B zero-bias calibration
    ap.add_argument("--encoder-frame-lead", action="store_true")
    ap.add_argument("--hardware-calibration", type=Path, required=True)
    ap.add_argument("--hardware-calibration-multiboot", type=Path, required=True)
    ap.add_argument("--calibration-bias-margin-deg", type=float, default=0.5)
    ap.add_argument("--calibration-ramp-mean", action="store_true")
    ap.add_argument("--zero-bias-start-scale", type=float, default=0.35)
    ap.add_argument("--zero-bias-hold-updates", type=int, default=0)
    ap.add_argument("--zero-bias-ramp-updates", type=int, default=1500)

    # 6D visual pose camera
    ap.add_argument("--cube-pose-frames", type=int, default=3)
    ap.add_argument("--camera-position-bias-mm", type=float, default=4.0)
    ap.add_argument("--camera-rotation-bias-deg", type=float, default=4.0)
    ap.add_argument("--camera-delay-steps", type=int, nargs=2, default=(1, 2))
    ap.add_argument("--camera-loss-prob", type=float, default=0.065)
    ap.add_argument("--camera-blank-prob", type=float, default=0.0)

    # Joint limits & safety barriers
    ap.add_argument("--joint-limit-mode", choices=("original", "inset5", "j4-corrected"), default="j4-corrected")
    ap.add_argument("--joint-limit-reserve-deg", type=float, default=7.8)
    ap.add_argument("--joint-command-inset-deg", type=float, default=6.55)
    ap.add_argument("--thumb-mcp-command-max-deg", type=float, default=39.0)
    ap.add_argument("--j4-command-min-deg", type=float, default=-11.0)
    ap.add_argument("--middle-mpr-command-max-deg", type=float, default=14.5)
    ap.add_argument("--joint-margin-deg", type=float, default=2.2)
    ap.add_argument("--joint-margin-weight", type=float, default=0.18)
    ap.add_argument("--effort-weight", type=float, default=3.2)
    ap.add_argument("--effort-budget", type=float, default=0.32)
    ap.add_argument("--effort-peak-weight", type=float, default=45.0)
    ap.add_argument("--effort-peak-budget", type=float, default=0.48)
    ap.add_argument("--self-contact-weight", type=float, default=22.0)
    ap.add_argument("--thumb-clearance-weight", type=float, default=0.50)
    ap.add_argument("--thumb-clearance-mm", type=float, default=1.5)
    ap.add_argument("--safety-start-scale", type=float, default=0.15)
    ap.add_argument("--safety-ramp-updates", type=int, default=600)
    ap.add_argument("--torque-ceil-weight", type=float, default=0.0)
    ap.add_argument("--torque-ceil-budget", type=float, default=0.56)

    # Fast SO(3) action & task settings
    ap.add_argument("--delta-max-rad", type=float, default=0.07)
    ap.add_argument("--goal-tol-rad", type=float, default=0.25)
    ap.add_argument("--hold-steps", type=int, default=2)
    ap.add_argument("--goal-timeout-s", type=float, default=8.0)
    ap.add_argument("--goal-min-angle-deg", type=float, default=45.0)
    ap.add_argument("--goal-curr-levels", default="45,75,110,150,180")
    ap.add_argument("--goal-curr-min-actor-updates", type=int, default=250)
    ap.add_argument("--goal-curr-dir-thresh", type=float, default=0.30)
    ap.add_argument("--goal-curr-gpm-thresh", type=float, default=4.0)
    ap.add_argument("--goal-curr-max-drops", type=float, default=1.0)
    ap.add_argument("--term-drop-penalty", type=float, default=80.0)
    ap.add_argument("--full-so3-prob", type=float, default=0.25)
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
    ap.add_argument("--w-linvel", type=float, default=-0.3)
    ap.add_argument("--w-pose", type=float, default=-0.15)
    ap.add_argument("--pose-tol", type=float, default=0.35)
    ap.add_argument("--w-fall", type=float, default=-15.0)
    ap.add_argument("--w-act-rate", type=float, default=-0.01)

    add_pure_yaw_dr_args(ap)
    args = ap.parse_args()
    try:
        pure_yaw_dr_options(args)
    except ValueError as exc:
        ap.error(str(exc))

    defaults = dict(
        envs=32 if args.smoke else 4096,
        starts=64 if args.smoke else 4096,
        wm_batch=64 if args.smoke else 2048,
        wm_steps=2 if args.smoke else 10,
        wm_only=2 if args.smoke else 300,
        log_every=1 if args.smoke else 50,
    )
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.smoke:
        args.envs = min(args.envs, 32)
        args.starts = min(args.starts, 64)
        args.wm_batch = min(args.wm_batch, 64)
        args.wm_steps = min(args.wm_steps, 2)
        args.wm_only = min(args.wm_only, 2)
        args.log_every = 1
        args.critic_warmup = min(args.critic_warmup, 1)
        if args.updates is None:
            args.updates = args.wm_only + 5
        args.warmup = min(args.warmup, 24)

    if not args.encoder_frame_lead:
        ap.error("Option B requires --encoder-frame-lead")
    if not (0.0 < args.delta_max_rad <= 0.15):
        ap.error("--delta-max-rad must be in (0, 0.15]")
    if args.replay < args.warmup or args.warmup <= max(args.wm_k, 10):
        ap.error("replay must exceed warmup, which must exceed max(wm_k, 10)")
    if not (0.0 <= args.safety_start_scale <= 1.0) or args.safety_ramp_updates < 1:
        ap.error("--safety-start-scale must be in [0, 1] and --safety-ramp-updates >= 1")
    if not (0.0 <= args.ema < 1.0) or (args.collect_ema and args.ema <= 0.0):
        ap.error("--ema must be in [0, 1)")
    if not (0.0 <= args.reset_start_frac <= 0.5):
        ap.error("--reset-start-frac must be in [0, 0.5]")
    curr_levels = [float(x.strip()) for x in args.goal_curr_levels.split(",") if x.strip()]
    if not curr_levels or any(not (0.0 < d <= 180.0) for d in curr_levels):
        ap.error("--goal-curr-levels must be a non-empty comma-separated list of degrees in (0, 180]")
    args.goal_curr_levels_list = curr_levels
    if args.finetune_actor_update is not None and (args.finetune_from is None or args.finetune_actor_update < 1):
        ap.error("--finetune-actor-update requires --finetune-from and a positive update")
    if args.finetune_from is not None:
        src = args.finetune_from.resolve()
        actor_file = "actor_final.pt" if args.finetune_actor_update is None else f"actor_{args.finetune_actor_update:06d}.pt"
        if not (src / "ckpt" / actor_file).is_file() or not (src / "models_final.pt").is_file():
            ap.error(f"--finetune-from must contain ckpt/{actor_file} and models_final.pt")
        args.finetune_from = src

    out = args.out or (HERE / "runs" / (args.run_name or time.strftime("so3_optb_%Y%m%d_%H%M%S")))
    out = out.resolve()
    with ExitStack() as stack:
        if args.device == "cuda:0":
            from portable import select_gpu
            from monitoring.evaluate_yaw_checkpoint import admit

            uuid = select_gpu(args.gpu)
            out.mkdir(parents=True, exist_ok=False)
            stack.enter_context(admit(args.gpu, uuid, out, ROOT))
        else:
            out.mkdir(parents=True, exist_ok=False)
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        run(args, out, stack)


def run(args, out: Path, stack: ExitStack):
    import torch
    import torch.nn.functional as F
    import warp as wp

    if args.self_contact_weight > 0:
        sys.path.insert(0, str(YAW_V10))
        try:
            from operating_safety_monitor import OperatingSafetyMonitor
        finally:
            sys.path.pop(0)
    else:
        OperatingSafetyMonitor = None

    from upstream_env import (
        JOINTS,
        MODEL_TORQUE_CAPS_NM,
        REVISION,
        apply_pure_yaw_dr,
        configure_calibrated_zero_bias,
        configure_encoder_frame_lead,
        configure_fixed_cube_mass,
        context_full,
        load_hardware_calibration,
        make_config,
        pure_yaw_dr_options,
        read_plant,
    )
    from finetune_safety import ThumbPalmClearance, clearance_cost, effort_cost, effort_peak_cost
    from graph_runtime import factory
    from in_hand_rotation_mjlab.world_model import record as R
    from in_hand_rotation_mjlab.world_model.gear_yaw import H_OBS
    from in_hand_rotation_mjlab.world_model.model import CommandMap, StateError, WMConfig, WorldModel, mlp
    from in_hand_rotation_mjlab.world_model.policy import Actor, Critic
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.recorder_manager import RecorderTermCfg
    from mjlab.rl import RslRlVecEnvWrapper
    from pose_observation import CubePoseCamera, FEATURES, ImaginedPoseCamera, PoseHistory, camera_profile
    from replay_storage import Replay
    from so3_task import (
        SO3Task,
        geodesic_error,
        goal_obs_from_pose_packet,
        normalize_quat,
        relative_quat,
        sample_so3_goals,
    )

    def actor_obs(observations):
        return observations["actor"] if not torch.is_tensor(observations) else observations

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = args.device
    wp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
    wp.set_device(dev)
    if args.self_contact_weight > 0 and dev == "cuda:0":
        stack.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream(dev))))

    pace_plant, plant_digest = validated_plant(args.plant_archive, args.plant_parameter_dir, JOINTS)
    hardware_calibration = load_hardware_calibration(
        args.hardware_calibration,
        jitter_margin_deg=args.calibration_bias_margin_deg,
        multiboot_path=args.hardware_calibration_multiboot,
    )
    dr_options = pure_yaw_dr_options(args)

    env_cfg = make_config(
        args.envs,
        args.seed,
        out,
        joint_limit_mode=args.joint_limit_mode,
        joint_limit_reserve_deg=args.joint_limit_reserve_deg,
        joint_command_inset_deg=args.joint_command_inset_deg,
        actuator_torque_scale=args.actuator_torque_scale,
        thumb_mcp_command_max_deg=args.thumb_mcp_command_max_deg,
        j4_command_min_deg=args.j4_command_min_deg,
        middle_mpr_command_max_deg=args.middle_mpr_command_max_deg,
        randomize_cube_size=False,
        fixed_cube_side_mm=args.cube_side_mm,
        pace_validation_plant=pace_plant,
        pure_yaw_dr=dr_options,
        hardware_calibration=hardware_calibration,
    )
    if not dr_options.get("dr_cube_mass_fraction"):
        configure_fixed_cube_mass(env_cfg, args.cube_mass_g)
    configure_encoder_frame_lead(env_cfg)
    # Override slew cap AFTER configure_encoder_frame_lead and BEFORE env instantiation.
    env_cfg.actions["joint_pos"].delta_min = -float(args.delta_max_rad)
    env_cfg.actions["joint_pos"].delta_max = float(args.delta_max_rad)

    configure_calibrated_zero_bias(env_cfg, hardware_calibration, ramp_offset_mean=args.calibration_ramp_mean)
    apply_pure_yaw_dr(env_cfg, dr_options, cube_mass_g=args.cube_mass_g, cube_side_mm=args.cube_side_mm)
    env_cfg.episode_length_s = float(args.episode_seconds)

    # CRITICAL SO(3) FIX: disable tilt termination while preserving position & drop terminations.
    if "cube_pose_deviation" in env_cfg.terminations:
        env_cfg.terminations["cube_pose_deviation"].params["max_tilt_error"] = 1e9
        env_cfg.terminations["cube_pose_deviation"].params["max_position_error"] = 0.08

    camera_settings = camera_profile(
        position_bias_mm=args.camera_position_bias_mm,
        rotation_bias_deg=args.camera_rotation_bias_deg,
    )
    camera_settings["minimum_delay_steps"] = int(args.camera_delay_steps[0])
    camera_settings["maximum_delay_steps"] = int(args.camera_delay_steps[1])
    camera_settings["loss_probability"] = float(args.camera_loss_prob)
    camera_frames = int(args.cube_pose_frames)

    identity = dict(
        recipe="revo3_so3_optb_supermimic",
        upstream_revision=REVISION,
        joint_names=JOINTS,
        action="normalized_joint_position_delta",
        delta_max_rad=float(args.delta_max_rad),
        physics_dt_s=env_cfg.sim.mujoco.timestep,
        physics_substeps=env_cfg.decimation,
        command_delay_steps=env_cfg.events["dr_action_delay"].params["lag_range"],
        cube_side_mm=args.cube_side_mm,
        cube_mass_g=args.cube_mass_g,
        cube_size_randomization=bool(dr_options.get("dr_cube_size_mm")),
        pure_yaw_dr=dr_options,
        pace_validation_plant=pace_plant,
        pace_validation_parameter_sha256=plant_digest,
        hardware_calibration_profile=hardware_calibration,
        calibration_ramp_mean=bool(args.calibration_ramp_mean),
        encoder_frame_lead=True,
        cube_pose_camera=camera_settings,
        cube_pose_history_frames=camera_frames,
        camera_train_blank_prob=float(args.camera_blank_prob),
        goal_obs_dim=12,
        goal_tol_rad=float(args.goal_tol_rad),
        hold_steps=int(args.hold_steps),
        joint_limit_mode=args.joint_limit_mode,
        joint_limit_reserve_deg=args.joint_limit_reserve_deg,
        joint_command_inset_deg=args.joint_command_inset_deg,
        thumb_mcp_command_max_deg=args.thumb_mcp_command_max_deg,
        j4_command_min_deg=args.j4_command_min_deg,
        middle_mpr_command_max_deg=args.middle_mpr_command_max_deg,
        actuator_torque_scale=args.actuator_torque_scale,
        ema=float(args.ema),
    )
    initial_actor = initial_models = None
    if args.finetune_from is not None:
        actor_file = "actor_final.pt" if args.finetune_actor_update is None else f"actor_{args.finetune_actor_update:06d}.pt"
        initial_actor = torch.load(args.finetune_from / "ckpt" / actor_file, map_location="cpu", weights_only=True)
        initial_models = torch.load(args.finetune_from / "models_final.pt", map_location="cpu", weights_only=True)
        for ck in (initial_actor, initial_models):
            if ck.get("recipe") != "revo3_so3_optb_supermimic":
                raise ValueError(f"Fine-tune source has incompatible recipe: {ck.get('recipe')!r}")
            if tuple(ck.get("joint_names", ())) != tuple(JOINTS):
                raise ValueError("Fine-tune source joint_names mismatch")
            if float(ck.get("delta_max_rad", 0.0)) != float(args.delta_max_rad):
                raise ValueError("Fine-tune source delta_max_rad mismatch")
        identity["parent_update"] = initial_actor["update"]
        identity["parent_run"] = str(args.finetune_from)
        print(
            f"[so3] warm-starting actor from update {initial_actor['update']} and WM from {initial_models.get('update')}",
            flush=True,
        )

    (out / "args.json").write_text(json.dumps({**vars(args), **identity, "out": str(out)}, indent=2, default=str))

    env_cfg.recorders = {"wm_terminal": RecorderTermCfg(func=R.TerminalRecorder)}
    with factory(dev == "cuda:0"):
        env = ManagerBasedRlEnv(cfg=env_cfg, device=dev)
    stack.callback(env.close)
    wenv = RslRlVecEnvWrapper(env, clip_actions=1.0)
    L = R.layout(env)
    rec = env.recorder_manager.get_term("wm_terminal")
    rec.L = L
    env._joint_zero_bias_scale = args.zero_bias_start_scale
    env._thumb_zero_bias_scale = args.zero_bias_start_scale
    wenv.reset()

    nj, N, dt = L.nj, args.envs, env.step_dt
    robot = env.scene["robot"]
    task = SO3Task(
        nj,
        robot.data.default_joint_pos[0, L.term.target_ids].clone(),
        L.base_p[0].clone(),
        L.base_q[0].clone(),
        dt,
        goal_tol_rad=args.goal_tol_rad,
        hold_steps=args.hold_steps,
        w_prog=args.w_prog,
        omega_clip=args.omega_clip,
        w_alive=args.w_alive,
        w_align=args.w_align,
        w_prec=args.w_prec,
        prec_scale=args.prec_scale,
        w_reach=args.w_reach,
        w_complete=args.w_complete,
        w_ortho=args.w_ortho,
        w_pos_drift=args.w_pos_drift,
        pos_free_m=args.pos_free_m,
        w_linvel=args.w_linvel,
        w_pose=args.w_pose,
        pose_tol=args.pose_tol,
        w_fall=args.w_fall,
        w_act_rate=args.w_act_rate,
    )

    full, names = context_full(env)
    bias_name_to_joint = {
        f"encoder_bias[{int(joint_id)}]": joint_name
        for joint_id, joint_name in zip(L.term.target_ids.tolist(), JOINTS, strict=True)
    }
    if initial_models is not None:
        cnames = list(initial_models["ctx_names"])
        missing = [name for name in cnames if name not in names]
        if missing:
            raise ValueError(f"Fine-tune context missing source features: {missing}")
        cidx = torch.tensor([names.index(name) for name in cnames], dtype=torch.long, device=dev)
    else:
        cidx, cnames = R.varying_columns(full, names)
        extra_bias = [name for name in bias_name_to_joint if name not in cnames]
        if extra_bias:
            cnames.extend(extra_bias)
            cidx = torch.tensor([names.index(name) for name in cnames], dtype=torch.long, device=dev)

    lower, upper = L.term._joint_limits(slice(None))
    limits = torch.stack((lower[0], upper[0]), dim=-1)
    (out / "joint_limits_deg.json").write_text(
        json.dumps(dict(zip(JOINTS, torch.rad2deg(limits).tolist(), strict=True)), indent=2) + "\n"
    )
    meta = dict(
        delta_min=L.term._delta_min.tolist(),
        delta_max=L.term._delta_max.tolist(),
        max_lead=None if L.term._max_lead is None else L.term._max_lead.tolist(),
        soft_limits=limits.tolist(),
        clip_to_joint_limits=bool(L.term.cfg.clip_to_joint_limits),
        step_dt=dt,
        nj=nj,
    )
    assert all(math.isclose(v, -args.delta_max_rad, abs_tol=1e-7) for v in meta["delta_min"])
    assert all(math.isclose(v, args.delta_max_rad, abs_tol=1e-7) for v in meta["delta_max"])
    cmap = CommandMap(meta).to(dev)
    nominal_caps = (
        torch.tensor([MODEL_TORQUE_CAPS_NM[name] for name in JOINTS], device=dev, dtype=torch.float32)
        * float(args.actuator_torque_scale)
    )

    camera = CubePoseCamera(env, L, camera_settings, args.seed + 931, blank_probability=args.camera_blank_prob)
    history = PoseHistory(robot.data.joint_pos, camera_frames)
    history.push(camera.observe())

    obs_dim = task.obs_dim + camera_frames * len(FEATURES) + 12
    assert obs_dim == 465, f"Expected 465D obs, got {obs_dim}"
    if initial_actor is not None:
        if initial_actor["obs_dim"] != obs_dim or initial_actor["act_dim"] != nj:
            raise ValueError(f"Fine-tune actor dims {initial_actor['obs_dim']}->{initial_actor['act_dim']} mismatch")
        actor = Actor.from_checkpoint(initial_actor).to(dev)
    else:
        actor = Actor(obs_dim, nj).to(dev)
    ema = copy.deepcopy(actor) if args.ema > 0 else None

    clearance = ThumbPalmClearance(env.sim.mj_model, JOINTS, dev) if args.thumb_clearance_weight > 0 else None
    contact_samples = None
    if args.self_contact_weight > 0:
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

    storage = "cpu" if args.replay_device == "cpu" else dev
    replay = Replay(
        args.replay,
        N,
        L.dim,
        nj,
        len(cidx),
        2 * nj,
        task.info_dim,
        len(REW_NAMES),
        device=dev,
        d_plant=4 * nj,
        storage=storage,
        record_self_contact=contact_samples is not None,
    )

    obs = wenv.get_observations()
    obs = obs[0] if isinstance(obs, tuple) else obs
    cur_s = R.read_state(env, L)
    ob = actor_obs(obs)
    if ob.shape[-1] != H_OBS * 2 * nj:
        raise ValueError(f"Expected {H_OBS * 2 * nj} base proprio dims, got {ob.shape[-1]}")
    newest = lambda o: torch.cat([o[:, (H_OBS - 1) * nj : H_OBS * nj], o[:, (2 * H_OBS - 1) * nj :]], -1)  # noqa: E731
    cur_frame = newest(ob)
    cur_epi = torch.arange(N, device=dev)
    n_epi = N
    cur_ctx = full[:, cidx].clone()
    cur_step = env.episode_length_buf.clone().long()
    cur_plant = read_plant(env)
    cur_prev_a = torch.zeros(N, nj, device=dev)

    goal_rng = torch.Generator(device=dev).manual_seed(args.seed + 4242)
    min_goal_rad = math.radians(args.goal_min_angle_deg)
    goal_timeout_steps = max(1, round(args.goal_timeout_s / dt))

    curr_levels = args.goal_curr_levels_list
    curr_level = 0
    level_start_actor_up = 0
    ema_dir = 0.0
    ema_gpm = 0.0
    ema_drops = 0.0

    def curr_max_angle_rad() -> float:
        return math.radians(curr_levels[curr_level])

    def curr_min_angle_rad() -> float:
        return math.radians(25.0) if curr_levels[curr_level] <= 60.0 else min_goal_rad

    cur_goal = sample_so3_goals(
        cur_s[:, task.S["quat"]],
        curr_max_angle_rad(),
        curr_min_angle_rad(),
        device=dev,
        full_so3_prob=args.full_so3_prob,
        generator=goal_rng,
    )
    cur_hold = torch.zeros(N, device=dev)
    cur_goal_age = torch.zeros(N, dtype=torch.long, device=dev)

    cur_info = torch.zeros(N, task.info_dim, device=dev)
    cur_info[:, :nj] = cur_s[:, :nj]
    cur_info[:, nj : nj + 3] = task.so3_anchor(cur_s)
    cur_info[:, nj + 3 : nj + 7] = cur_goal
    cur_info[:, nj + 7] = cur_hold
    cur_ok = torch.ones(N, dtype=torch.bool, device=dev)

    if args.smoke:
        # Verify goal_obs_from_pose_packet parity against analytical relative quaternion rot6d.
        from pose_observation import corrupt_pose
        from in_hand_rotation_mjlab.world_model.model import quat_to_rot6d

        q_test = cur_s[:, task.S["quat"]]
        pkt_clean = torch.cat(
            (
                corrupt_pose(cur_s[:, task.S["p"]], q_test, torch.zeros(N, 6, device=dev), {"position_std_m": 0.0, "rotation_std_deg": 0.0}),
                torch.ones(N, 1, device=dev),
                torch.zeros(N, 1, device=dev),
            ),
            dim=-1,
        )
        g_obs = goal_obs_from_pose_packet(pkt_clean, cur_goal)
        expected_rel = quat_to_rot6d(relative_quat(normalize_quat(q_test), normalize_quat(cur_goal)))
        torch.testing.assert_close(g_obs[:, 6:], expected_rel, atol=1e-5, rtol=1e-4)
        print("[smoke] goal_obs_from_pose_packet parity passed", flush=True)

    wcfg = WMConfig(nj=nj, dc=len(cidx), hidden=tuple(int(h) for h in args.wm_hidden.split(",")), dt=dt)
    wm = WorldModel(wcfg).to(dev)
    err = StateError(nj).to(dev)
    c_mu = torch.zeros(len(cidx), device=dev)
    c_sd = torch.ones(len(cidx), device=dev)
    aux = mlp(2 * nj + len(cidx), (256, 256), 1, layer_norm=True).to(dev)
    self_contact = mlp(4 * nj, (256, 256), 1, layer_norm=True).to(dev) if contact_samples is not None else None

    def contact_logit(s0, s1, command):
        return self_contact(
            torch.cat((s0[..., wm.S["q"]], s1[..., wm.S["q"]], s1[..., wm.S["qd"]], command), dim=-1)
        ).squeeze(-1)

    critic_in = task.so3_critic_features(cur_s[:2], cur_info[:2], cur_goal[:2], cur_hold[:2], cur_ctx[:2]).shape[-1]
    critic = Critic(critic_in, hidden=(512, 256)).to(dev)
    if initial_actor is not None:
        torch.nn.init.zeros_(critic.net[-1].weight)
        torch.nn.init.zeros_(critic.net[-1].bias)
    wm_modules = (wm, aux) if self_contact is None else (wm, aux, self_contact)
    wm_parameters = [p for m in wm_modules for p in m.parameters()]
    opt_wm = torch.optim.Adam(wm_parameters, lr=args.lr)
    opt_pi = torch.optim.Adam(actor.parameters(), lr=args.actor_lr, betas=(0.9, 0.95))
    opt_v = torch.optim.Adam(critic.parameters(), lr=args.lr)

    r_max = task.max_step_reward()
    aux_sd = torch.ones((), device=dev)

    ep_drops = 0
    goal_hits_total = 0
    goal_trials_total = 0
    alive_steps_total = 0
    ang_speed_sum = torch.zeros(2, device=dev)  # [3D omega norm sum, directed err progress sum]
    n_up = 0
    actor_updates = 0
    noise = args.warmup_noise

    def build_policy_obs(base_frames, pose_hist_flat, latest_pkt, q_goal):
        return torch.cat((base_frames, pose_hist_flat, goal_obs_from_pose_packet(latest_pkt, q_goal)), dim=-1)

    def cmd_step(cmd_prev, act, s_row, bias_vec):
        q_ref = s_row[..., task.S["q"]] + bias_vec
        return cmap(cmd_prev, act, q_ref)

    def env_step():
        nonlocal obs, cur_s, cur_frame, n_epi, cur_step, ep_drops, cur_plant
        nonlocal cur_goal, cur_hold, cur_goal_age, cur_prev_a, goal_hits_total, goal_trials_total, alive_steps_total
        with torch.no_grad():
            ob_raw = actor_obs(obs)
            ob = build_policy_obs(ob_raw, history.observation(), history.history[:, -1, :], cur_goal)
            if initial_actor is None:
                actor.norm.update(ob)
                if ema is not None:
                    for b_ema, b_act in zip(ema.buffers(), actor.buffers(), strict=True):
                        b_ema.copy_(b_act)
            pol = ema if (ema is not None and args.collect_ema) else actor
            a = pol(ob)
            a = (a + noise * torch.randn_like(a)).clamp(-1.0, 1.0)
            rec.clear()
            if contact_samples is not None:
                contact_samples.zero_()
            pre_bias = robot.data.encoder_bias[:, L.term.target_ids].clone() if args.smoke else None

            obs2, _, d, _ = wenv.step(a)
            d = d.bool()
            s_post = R.read_state(env, L)
            s_true = s_post.clone()
            if d.any():
                s_true[rec.ids] = rec.rows
            if pre_bias is not None:
                torch.testing.assert_close(
                    cmd_step(cur_s[:, task.S["cmd"]], a, cur_s, pre_bias),
                    s_true[:, task.S["cmd"]],
                    rtol=0.0,
                    atol=2e-6,
                )

            from in_hand_rotation_mjlab.world_model.model import quat_log as _qlog

            dq = relative_quat(cur_s[:, task.S["quat"]], s_true[:, task.S["quat"]])
            omega_3d = _qlog(dq).norm(dim=-1) / dt
            err_before = geodesic_error(cur_s[:, task.S["quat"]], cur_goal)
            err_after = geodesic_error(s_true[:, task.S["quat"]], cur_goal)
            directed_rate = (err_before - err_after) / dt
            alive = ~d
            if alive.any():
                alive_steps_total += int(alive.sum())
                ang_speed_sum.add_(torch.stack((omega_3d[alive].sum(), directed_rate[alive].sum())))

            done = torch.where(d, torch.where(env.reset_time_outs.bool(), 2, 1), 0).to(torch.uint8)
            ep_drops += int((done == 1).sum())

            native_rew = env.reward_manager._step_reward.clone()
            native_aux_rate = native_rew[:, 3:5].sum(-1)
            real_terms, next_hold, completed_hard, _ = task.reward_rates(
                cur_s,
                s_true,
                cur_info,
                cur_goal,
                cur_hold,
                native_aux_rate,
                a_cur=a,
                a_prev=cur_prev_a,
                penalty_scale=1.0,
            )
            reward = torch.stack([real_terms[name] for name in REW_NAMES], dim=-1)

            cur_info[:, nj + 3 : nj + 7] = cur_goal
            cur_info[:, nj + 7] = cur_hold
            row = dict(
                s=cur_s,
                s_next=s_true,
                a=a,
                ctx=cur_ctx,
                frame=cur_frame,
                info=cur_info.clone(),
                info_ok=cur_ok,
                plant=cur_plant,
                rew=reward,
                done=done,
                epi=cur_epi,
                ep_step=cur_step,
            )
            if contact_samples is not None:
                row["self_contact"] = contact_samples / env.cfg.decimation
            replay.add(**row)

            # Advance goal state & handle resets
            cur_hold = torch.where(d, 0.0, next_hold)
            cur_goal_age = torch.where(d, 0, cur_goal_age + 1)
            reached = completed_hard & ~d
            timed_out_goal = (cur_goal_age >= goal_timeout_steps) & ~d & ~reached
            goal_hits_total += int(reached.sum())
            goal_trials_total += int(reached.sum() + timed_out_goal.sum() + (done == 1).sum())

            resample = d | reached | timed_out_goal
            if resample.any():
                ids_r = resample.nonzero().squeeze(-1)
                new_goals = sample_so3_goals(
                    s_post[ids_r, task.S["quat"]],
                    curr_max_angle_rad(),
                    curr_min_angle_rad(),
                    device=dev,
                    full_so3_prob=args.full_so3_prob,
                    generator=goal_rng,
                )
                cur_goal[ids_r] = new_goals
                cur_hold[ids_r] = 0.0
                cur_goal_age[ids_r] = 0

            cur_prev_a = torch.where(d[:, None], 0.0, a)
            cur_s = s_post
            obs = obs2
            history.push(camera.observe(d), d)
            cur_frame = newest(actor_obs(obs2))
            cur_step = env.episode_length_buf.clone().long()
            if d.any():
                ids = d.nonzero().squeeze(-1)
                cur_epi[ids] = torch.arange(n_epi, n_epi + len(ids), device=dev)
                n_epi += len(ids)
                f2, _ = context_full(env)
                cur_ctx[ids] = f2[ids][:, cidx]
                cur_info[ids, :nj] = s_post[ids, :nj]
                cur_info[ids, nj : nj + 3] = task.so3_anchor(s_post[ids])
                cur_plant = read_plant(env)
            cur_info[:, nj + 3 : nj + 7] = cur_goal
            cur_info[:, nj + 7] = cur_hold

    print(f"[so3] collecting {args.warmup} warm-up controls in {N} Revo3 worlds", flush=True)
    for _ in range(args.warmup):
        env_step()
    noise = args.noise

    with torch.no_grad():
        G = replay.G
        rows = torch.arange(G, device=dev) % replay.L
        s_all = replay.s[rows].reshape(-1, L.dim)
        sn_all = replay.s_next[rows].reshape(-1, L.dim)
        cx_all = replay.ctx[rows].reshape(-1, len(cidx))
        if initial_models is not None:
            if initial_models["meta"] != meta or initial_models["cfg"] != wcfg.__dict__:
                raise ValueError("Fine-tune source has incompatible model config or command mapping")
            wm.load_state_dict(initial_models["wm"])
            aux.load_state_dict(initial_models["aux"])
            if self_contact is not None and initial_models.get("self_contact_head") is not None:
                self_contact.load_state_dict(initial_models["self_contact_head"])
            if args.warmstart_critic and initial_models.get("critic") is not None:
                critic.load_state_dict(initial_models["critic"])
                print("[so3] warm-started critic from models_final.pt", flush=True)
            c_mu.copy_(initial_models["c_mu"].to(dev))
            c_sd.copy_(initial_models["c_sd"].to(dev))
        else:
            c_mu.copy_(cx_all.mean(0))
            c_sd.copy_(cx_all.std(0).clamp_min(1e-6))
            for i, name in enumerate(cnames):
                if name in bias_name_to_joint:
                    jcfg = hardware_calibration["joints"][bias_name_to_joint[name]]
                    if args.calibration_ramp_mean:
                        c_mu[i] = 0.0
                        c_sd[i] = max(math.radians(abs(jcfg["offset_deg"]) + jcfg["jitter_deg"]), 1e-6)
                    else:
                        c_sd[i] = max(float(c_sd[i]), math.radians(jcfg["jitter_deg"]) / math.sqrt(3.0), 1e-6)
            wm.fit_stats(s_all, sn_all[:, wm.S["cmd"]], (cx_all - c_mu) / c_sd, sn_all)
        err.fit(s_all, sn_all)
        if initial_models is not None and "aux_sd" in initial_models:
            aux_sd.copy_(initial_models["aux_sd"].to(dev))
        else:
            aux_t = replay.rew[rows][..., TORQUE_WORK_IDX].reshape(-1)
            aux_sd.copy_(aux_t.std().clamp_min(1e-6))

    norm_c = lambda c: (c - c_mu) / c_sd  # noqa: E731
    bias_cols = [(cnames.index(name), j) for j, name in enumerate(bias_name_to_joint) if name in cnames]
    bias_ctx_indices = [col for col, _ in bias_cols]
    bias_joint_indices = [j for _, j in bias_cols]

    def encoder_bias_from_context(c):
        if not bias_cols:
            return torch.zeros(c.shape[0], nj, device=c.device, dtype=c.dtype)
        bias = c.new_zeros(c.shape[0], nj)
        bias[:, bias_joint_indices] = c[:, bias_ctx_indices] * c_sd[bias_ctx_indices] + c_mu[bias_ctx_indices]
        return bias

    def set_zero_bias_scale(update: int):
        frac = min(1.0, max(0.0, update - args.zero_bias_hold_updates) / max(1, args.zero_bias_ramp_updates))
        scale = args.zero_bias_start_scale + (1.0 - args.zero_bias_start_scale) * frac
        env._joint_zero_bias_scale = scale
        env._thumb_zero_bias_scale = scale

    def set_grad(mods, flag: bool):
        for m in mods:
            for p in m.parameters():
                p.requires_grad_(flag)

    (out / "ckpt").mkdir()
    log = stack.enter_context((out / "log.jsonl").open("w"))
    t0 = time.time()
    last_ckpt = t0
    acc, hist = 0.0, []
    last_G, last_drops, last_hits, last_trials = replay.G, ep_drops, goal_hits_total, goal_trials_total
    last_alive_steps = alive_steps_total
    last_ang_sum = ang_speed_sum.clone()

    def write_update_log():
        nonlocal hist, last_G, last_drops, last_hits, last_trials, last_alive_steps, last_ang_sum
        nonlocal curr_level, level_start_actor_up, ema_dir, ema_gpm, ema_drops
        G_now = replay.G
        k_span = max(1, min(G_now - last_G, replay.L))
        rows_now = torch.arange(G_now - k_span, G_now, device=dev) % replay.L
        real = replay.rew[rows_now].mean((0, 1))
        wall = time.time() - t0
        step_span = max(1, G_now - last_G)
        alive_span = max(1, alive_steps_total - last_alive_steps)
        d_ang = (ang_speed_sum - last_ang_sum) / alive_span
        w3d_now = float(d_ang[0])
        dir_now = float(d_ang[1])
        gpm_now = (goal_hits_total - last_hits) / N / max(1e-9, step_span * dt / 60.0)
        drops_now = (ep_drops - last_drops) / N / max(1e-9, step_span * dt / 60.0)
        if actor_updates > 0:
            ema_dir = 0.95 * ema_dir + 0.05 * dir_now
            ema_gpm = 0.95 * ema_gpm + 0.05 * gpm_now
            ema_drops = drops_now if actor_updates == 1 else (0.90 * ema_drops + 0.10 * drops_now)
            if (
                curr_level + 1 < len(curr_levels)
                and actor_updates - level_start_actor_up >= args.goal_curr_min_actor_updates
                and ema_drops <= args.goal_curr_max_drops
                and (ema_dir >= args.goal_curr_dir_thresh or ema_gpm >= args.goal_curr_gpm_thresh)
            ):
                curr_level += 1
                level_start_actor_up = actor_updates
                print(
                    f"[so3] curriculum advanced to {curr_levels[curr_level]:.0f} deg at up {n_up} (pi {actor_updates}, "
                    f"ema_dir={ema_dir:.3f} rad/s, ema_gpm={ema_gpm:.2f}, ema_drops={ema_drops:.2f}/m)",
                    flush=True,
                )
        row = dict(
            update=n_up,
            actor_updates=actor_updates,
            env_steps=G_now * N,
            wall_s=wall,
            s_per_update=wall / max(1, n_up),
            real_reward_per_s=float(real.sum()),
            real_rot_progress=float(real[REW_NAMES.index("rot_progress")]),
            real_rot_align=float(real[REW_NAMES.index("rot_align")]),
            real_alive_bonus=float(real[REW_NAMES.index("alive_bonus")]),
            real_goal_reach=float(real[REW_NAMES.index("goal_reach")]),
            real_ortho_spin=float(real[REW_NAMES.index("ortho_spin")]),
            real_3d_ang_speed_rad_s=w3d_now,
            real_directed_speed_rad_s=dir_now,
            real_dir_efficiency=dir_now / max(w3d_now, 1e-6),
            real_goals_per_env_min=gpm_now,
            real_goal_hits_interval=int(goal_hits_total - last_hits),
            real_goal_trials_interval=int(goal_trials_total - last_trials),
            real_drops_per_env_min=drops_now,
            curr_max_angle_deg=float(curr_levels[curr_level]),
            ema_dir_rad_s=ema_dir,
            ema_goals_per_env_min=ema_gpm,
            ema_drops_per_env_min=ema_drops,
            zero_bias_scale=env._joint_zero_bias_scale,
            **{
                key: sum(h[key] for h in hist if key in h) / max(1, sum(key in h for h in hist))
                for key in (
                    "wm",
                    "term",
                    "aux",
                    "wm_rot_deg",
                    "wm_pos_mm",
                    "J",
                    "imag_r",
                    "v",
                    "gn",
                    "surv",
                    "safety_weight_scale",
                    "imagined_effort_budget_penalty_per_s",
                    "imagined_effort_peak_penalty_per_s",
                    "imagined_torque_ceil_penalty_per_s",
                    "imagined_thumb_palm_clearance_penalty_per_s",
                    "imagined_joint_limit_margin_penalty_per_s",
                    "imagined_self_contact_penalty_per_s",
                    "imagined_term_drop_penalty_per_s",
                    "self_contact_prediction_mae",
                    "imagined_goal_switches",
                )
                if any(key in h for h in hist)
            },
        )
        if contact_samples is not None:
            row["real_self_contact_fraction"] = float(replay.self_contact[rows_now].mean())
        if hist and "finite" in hist[-1]:
            row["actor_gradients_finite"] = hist[-1]["finite"]
        log.write(json.dumps(row, allow_nan=False) + "\n")
        log.flush()
        if n_up % args.log_every == 0:
            print(
                f"[so3] up {n_up} (pi {actor_updates}) steps {G_now * N / 1e6:.1f}M {wall / 60:.1f}m | "
                f"w3d {row['real_3d_ang_speed_rad_s']:.3f} dir {row['real_directed_speed_rad_s']:.3f} rad/s "
                f"goals/m {row['real_goals_per_env_min']:.2f} drops/m {row['real_drops_per_env_min']:.3f} | "
                f"J {row.get('J', 0):.2f} imag {row.get('imag_r', 0):.2f} wm {row['wm']:.2f} (rot@k {row['wm_rot_deg']:.2f}deg) "
                f"term {row['term']:.3f} surv {row.get('surv', 0):.3f} {row['s_per_update']:.2f}s/up",
                flush=True,
            )
        hist = []
        last_G, last_drops, last_hits, last_trials = G_now, ep_drops, goal_hits_total, goal_trials_total
        last_alive_steps = alive_steps_total
        last_ang_sum = ang_speed_sum.clone()

    while time.time() - t0 < args.hours * 3600.0 and (args.updates is None or n_up < args.updates):
        env_step()
        acc += args.utd
        while acc >= 1.0 and (args.updates is None or n_up < args.updates):
            if not replay.has_window(args.wm_k):
                raise RuntimeError(f"No episode survived {args.wm_k}-step world-model window")
            acc -= 1.0
            n_up += 1
            set_zero_bias_scale(n_up)
            st = {}
            term_pool = replay.termination_pool()

            # 1. World model multi-step fit
            for _ in range(args.wm_steps):
                g, e = replay.sample_windows(args.wm_batch, args.wm_k)
                s0, acts, snx, cx, dn = replay.window(g, e, args.wm_k)
                c = norm_c(cx)
                wbias = encoder_bias_from_context(c)
                sh, ld = s0, 0.0
                for j in range(args.wm_k):
                    sh, _ = wm(sh, cmd_step(sh[..., wm.S["cmd"]], acts[j], sh, wbias), c)
                    ld = ld + err(sh, snx[j]).mean()
                ld = ld / args.wm_k
                with torch.no_grad():
                    acc_rot = float(
                        geodesic_error(sh[..., wm.S["quat"]], snx[-1][..., wm.S["quat"]]).mean() * 180.0 / math.pi
                    )
                    acc_pos = float((sh[..., wm.S["p"]] - snx[-1][..., wm.S["p"]]).norm(dim=-1).mean() * 1e3)

                nt = min(len(term_pool), args.wm_batch // 4)
                cap_g = replay.L if replay.G >= replay.L else replay.G
                rr = torch.randint(0, cap_g, (args.wm_batch - nt,), device=dev)
                ee = torch.randint(0, N, (args.wm_batch - nt,), device=dev)
                if nt:
                    pick = term_pool[torch.randint(len(term_pool), (nt,), device=dev)]
                    rr, ee = torch.cat([rr, pick[:, 0]]), torch.cat([ee, pick[:, 1]])
                s1, a1, n1, c1 = replay.s[rr, ee], replay.a[rr, ee], replay.s_next[rr, ee], norm_c(replay.ctx[rr, ee])
                b1 = encoder_bias_from_context(c1)
                cmd1 = cmd_step(s1[..., wm.S["cmd"]], a1, s1, b1)
                with torch.no_grad():
                    p1, _ = wm(s1, cmd1, c1)
                lt = F.binary_cross_entropy_with_logits(
                    wm.term((wm._term_feat(p1) - wm.t_mu) / wm.t_sd).squeeze(-1),
                    (replay.done[rr, ee] == 1).float(),
                )
                la = (
                    aux(task.aux_features(n1, cmd1, c1)).squeeze(-1) - replay.rew[rr, ee][:, TORQUE_WORK_IDX] / aux_sd
                ).pow(2).mean()

                opt_wm.zero_grad(set_to_none=True)
                loss = ld + lt + la
                if self_contact is not None:
                    target_contact = replay.self_contact[rr, ee]
                    contact_pred = contact_logit(s1, n1, cmd1)
                    loss = loss + F.binary_cross_entropy_with_logits(contact_pred, target_contact)
                    st["self_contact_prediction_mae"] = float((contact_pred.detach().sigmoid() - target_contact).abs().mean())
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite world-model loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(wm_parameters, 1.0)
                opt_wm.step()

            st.update(
                wm=float(ld.detach()),
                term=float(lt.detach()),
                aux=float(la.detach()),
                wm_rot_deg=acc_rot,
                wm_pos_mm=acc_pos,
            )
            if n_up <= args.wm_only:
                hist.append(st)
                write_update_log()
                continue

            # 2. Actor imagination BPTT
            frac = min(1.0, max(0, n_up - args.wm_only) / max(1, args.imag_noise_updates))
            imag_sigma = args.imag_noise + (args.imag_noise_final - args.imag_noise) * frac
            set_grad(wm_modules, False)
            actor_enabled = n_up > args.wm_only + args.critic_warmup
            set_grad([actor], actor_enabled)

            n_reset = int(round(args.starts * args.reset_start_frac)) if args.reset_start_frac > 0.0 else 0
            reset_pool = None
            if n_reset > 0:
                cap_g = min(replay.G, replay.L)
                ages_buf = (replay.ep_step.tensor if hasattr(replay.ep_step, "tensor") else replay.ep_step)[:cap_g]
                ok_buf = (replay.info_ok.tensor if hasattr(replay.info_ok, "tensor") else replay.info_ok)[:cap_g]
                reset_pool = ((ages_buf == 0) & ok_buf).nonzero()
            if n_reset > 0 and reset_pool is not None and len(reset_pool) > 0:
                g_reg, e_reg = replay.sample_starts(args.starts - n_reset, H_OBS)
                if not len(g_reg):
                    raise RuntimeError(f"No episode in replay has {H_OBS}-step history")
                r_reg = g_reg % replay.L
                n_reg = len(r_reg)
                pick = reset_pool[torch.randint(len(reset_pool), (n_reset,), device=reset_pool.device)]
                r_res = pick[:, 0].to(dev)
                e_res = pick[:, 1].to(dev)
                r0 = torch.cat([r_reg, r_res])
                e = torch.cat([e_reg, e_res])
                s, info, ctx, plant = (
                    replay.s[r0, e],
                    replay.info[r0, e],
                    norm_c(replay.ctx[r0, e]),
                    replay.plant[r0, e],
                )
                frames = torch.cat(
                    [replay.history("frame", g_reg, e_reg, H_OBS), replay.frame[r_res, e_res][:, None, :].expand(-1, H_OBS, -1)],
                    dim=0,
                )
                encoder_bias = encoder_bias_from_context(ctx)
                imag_goal = info[:, nj + 3 : nj + 7]
                imag_hold = info[:, nj + 7]
                prev_a = torch.cat(
                    [replay.a[(g_reg - 1) % replay.L, e_reg], torch.zeros(n_reset, nj, device=dev)],
                    dim=0,
                )

                imagined_camera = ImaginedPoseCamera(
                    s,
                    camera_settings,
                    dt,
                    blank_probability=args.camera_blank_prob,
                )
                imagined_history = PoseHistory(s, camera_frames)
                pose_steps = camera_frames + camera_settings["maximum_delay_steps"]
                s_hist = torch.cat(
                    [replay.history("s", g_reg, e_reg, pose_steps), replay.s[r_res, e_res][:, None, :].expand(-1, pose_steps, -1)],
                    dim=0,
                )
                reset_mask = torch.arange(len(r0), device=dev) >= n_reg
                for k_step, sample_s in enumerate(s_hist.unbind(dim=1)):
                    is_last = k_step == pose_steps - 1
                    if is_last:
                        imagined_camera.packet[n_reg:] = 0.0
                        imagined_camera.valid[n_reg:] = False
                        imagined_camera.blocked[n_reg:] = False
                        imagined_camera.age[n_reg:] = imagined_camera.max_age + 1
                        imagined_camera.last[n_reg:] = 0.0
                    pkt = imagined_camera.observe(sample_s[:, wm.S["p"]], sample_s[:, wm.S["quat"]])
                    imagined_history.push(pkt, done=reset_mask if is_last else None)
            else:
                g, e = replay.sample_starts(args.starts, H_OBS)
                if not len(g):
                    raise RuntimeError(f"No episode in replay has {H_OBS}-step history")
                r0 = g % replay.L
                s, info, ctx, plant = (
                    replay.s[r0, e],
                    replay.info[r0, e],
                    norm_c(replay.ctx[r0, e]),
                    replay.plant[r0, e],
                )
                frames = replay.history("frame", g, e, H_OBS)
                encoder_bias = encoder_bias_from_context(ctx)
                imag_goal = info[:, nj + 3 : nj + 7]
                imag_hold = info[:, nj + 7]
                prev_a = replay.a[(g - 1) % replay.L, e]

                imagined_camera = ImaginedPoseCamera(
                    s,
                    camera_settings,
                    dt,
                    blank_probability=args.camera_blank_prob,
                )
                imagined_history = PoseHistory(s, camera_frames)
                pose_steps = camera_frames + camera_settings["maximum_delay_steps"]
                for sample_s in replay.history("s", g, e, pose_steps).unbind(dim=1):
                    imagined_history.push(imagined_camera.observe(sample_s[:, wm.S["p"]], sample_s[:, wm.S["quat"]]))

            safety_scale = args.safety_start_scale + (1.0 - args.safety_start_scale) * min(
                1.0, max(0, n_up - args.wm_only - args.critic_warmup) / max(1, args.safety_ramp_updates)
            )
            J, surv, disc = 0.0, torch.ones(len(r0), device=dev), 1.0
            feats, rews, conts = [], [], []
            safety_rates = {}
            goal_switches = 0

            for _ in range(args.horizon):
                feats.append(task.so3_critic_features(s, info, imag_goal, imag_hold, ctx).detach())
                flat_frames = task.flatten(frames)
                obs_in = build_policy_obs(
                    flat_frames,
                    imagined_history.observation(),
                    imagined_history.history[:, -1, :],
                    imag_goal,
                )
                a = actor(obs_in, noise=imag_sigma)
                cmd = cmd_step(s[..., wm.S["cmd"]], a, s, encoder_bias)
                s2, logit = wm(s, cmd, ctx)
                if args.torque == "analytic":
                    aux_rate = task.torque_work_rate_with_bias(s2, cmd, plant, encoder_bias)
                else:
                    aux_rate = aux(task.aux_features(s2, cmd, ctx)).squeeze(-1) * aux_sd
                terms, next_hold, completed_hard, _ = task.reward_rates(
                    s,
                    s2,
                    info,
                    imag_goal,
                    imag_hold,
                    aux_rate,
                    a_cur=a,
                    a_prev=prev_a,
                    penalty_scale=1.0,
                )

                q, next_q = s[..., wm.S["q"]], s2[..., wm.S["q"]]
                cmd_phys = cmd - encoder_bias
                qd, next_qd = s[..., wm.S["qd"]], s2[..., wm.S["qd"]]
                if args.effort_weight > 0:
                    effort = torch.maximum(
                        effort_cost(q, qd, cmd_phys, plant, args.effort_budget),
                        effort_cost(next_q, next_qd, cmd_phys, plant, args.effort_budget),
                    )
                    terms["effort_budget"] = -args.effort_weight * safety_scale * effort
                if args.effort_peak_weight > 0:
                    mid_q, mid_qd = 0.5 * (q + next_q), 0.5 * (qd + next_qd)
                    peak = torch.maximum(
                        effort_peak_cost(q, qd, cmd_phys, plant, args.effort_peak_budget),
                        torch.maximum(
                            effort_peak_cost(mid_q, mid_qd, cmd_phys, plant, args.effort_peak_budget),
                            effort_peak_cost(next_q, next_qd, cmd_phys, plant, args.effort_peak_budget),
                        ),
                    )
                    terms["effort_peak"] = -args.effort_peak_weight * safety_scale * peak
                if args.torque_ceil_weight > 0:
                    mid_q, mid_qd = 0.5 * (q + next_q), 0.5 * (qd + next_qd)
                    kp_p, kd_p, _, _ = plant.chunk(4, dim=-1)

                    def _torque_ceil_cost(qv, qdv):
                        # Smooth C1 quadratic-to-linear wall + max-joint term against nominal caps.
                        nf = (kp_p * (cmd_phys - qv) - kd_p * qdv).abs() / nominal_caps
                        ov = (nf - args.torque_ceil_budget).clamp_min(0.0)
                        c = ov.clamp_max(0.25)
                        t = (ov - 0.25).clamp_min(0.0)
                        cost_sum = (c.square() + 0.50 * t).sum(-1)
                        ov_max = ov.amax(dim=-1)
                        cm = ov_max.clamp_max(0.25)
                        tm = (ov_max - 0.25).clamp_min(0.0)
                        return cost_sum + 2.0 * (cm.square() + 0.50 * tm)

                    ceil_cost = torch.maximum(
                        _torque_ceil_cost(q, qd),
                        torch.maximum(
                            _torque_ceil_cost(mid_q, mid_qd),
                            _torque_ceil_cost(next_q, next_qd),
                        ),
                    )
                    terms["torque_ceil"] = -args.torque_ceil_weight * safety_scale * ceil_cost
                if clearance is not None:
                    gap_cost = clearance_cost(clearance, q, next_q, args.thumb_clearance_mm * 1e-3)
                    terms["thumb_palm_clearance"] = -args.thumb_clearance_weight * safety_scale * gap_cost
                if args.joint_margin_weight > 0:
                    margin = math.radians(args.joint_margin_deg)
                    q_lim = next_q + encoder_bias
                    dist_lim = torch.minimum(q_lim - cmap.lo, cmap.hi - q_lim)
                    cost_lim = ((margin - dist_lim) / margin).clamp_min(0.0).square().sum(-1)
                    terms["joint_limit_margin"] = -args.joint_margin_weight * safety_scale * cost_lim
                if self_contact is not None:
                    risk = contact_logit(s, s2, cmd).sigmoid()
                    terms["self_contact"] = -args.self_contact_weight * safety_scale * risk
                for sname in (
                    "effort_budget",
                    "effort_peak",
                    "torque_ceil",
                    "thumb_palm_clearance",
                    "joint_limit_margin",
                    "self_contact",
                ):
                    if sname in terms:
                        safety_rates.setdefault(sname, []).append(terms[sname].detach().mean())

                p = torch.sigmoid(logit)
                if args.term_drop_penalty > 0.0:
                    terms["term_drop"] = -args.term_drop_penalty * p
                    safety_rates.setdefault("term_drop", []).append(terms["term_drop"].detach().mean())
                r = sum(terms.values()) * dt
                J = J + disc * surv * r
                rews.append(r.detach())
                conts.append((1.0 - p).detach())
                surv = surv * (1.0 - p)
                disc *= args.gamma

                if completed_hard.any():
                    goal_switches += int(completed_hard.sum())
                    with torch.no_grad():
                        new_g = sample_so3_goals(
                            s2[completed_hard, wm.S["quat"]],
                            curr_max_angle_rad(),
                            curr_min_angle_rad(),
                            device=dev,
                            full_so3_prob=args.full_so3_prob,
                        )
                    imag_goal = imag_goal.clone()
                    imag_goal[completed_hard] = new_g
                    next_hold = torch.where(completed_hard, 0.0, next_hold)

                lag = torch.rand(len(r0), device=dev) < 0.5
                q_obs = torch.where(lag[:, None], s[..., wm.S["q"]], s2[..., wm.S["q"]])
                frames = torch.cat([frames[:, 1:], task.obs_frame(q_obs + encoder_bias, cmd)[:, None]], 1)
                imagined_history.push(imagined_camera.observe(s2[:, wm.S["p"]], s2[:, wm.S["quat"]]))
                s = s2
                prev_a = a
                imag_hold = next_hold

            fH = task.so3_critic_features(s, info, imag_goal, imag_hold, ctx)
            J = J + disc * surv * critic(fH)
            loss_pi = -J.mean()
            gn, ok = 0.0, True
            if actor_enabled:
                opt_pi.zero_grad(set_to_none=True)
                loss_pi.backward()
                gn = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                torch.nn.utils.clip_grad_value_(actor.parameters(), 0.1)
                ok = all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None)
                if ok:
                    opt_pi.step()
                    actor_updates += 1
                    if ema is not None:
                        with torch.no_grad():
                            for p_ema, p_act in zip(ema.parameters(), actor.parameters(), strict=True):
                                p_ema.lerp_(p_act, 1.0 - args.ema)
                            for b_ema, b_act in zip(ema.buffers(), actor.buffers(), strict=True):
                                b_ema.copy_(b_act)
            set_grad([actor], True)
            set_grad(wm_modules, True)

            # 3. Critic TD(lambda)
            with torch.no_grad():
                feats.append(fH.detach())
                X = torch.stack(feats)
                critic.norm.update(X)
                V = critic(X)
                Rt = V[-1]
                tgt = []
                for h in reversed(range(args.horizon)):
                    Rt = rews[h] + args.gamma * conts[h] * ((1.0 - args.lam) * V[h + 1] + args.lam * Rt)
                    tgt.append(Rt)
                T = torch.stack(tgt[::-1]).clamp(-r_max / (1.0 - args.gamma), r_max / (1.0 - args.gamma))
            Xf, Tf = X[:-1].reshape(-1, X.shape[-1]), T.reshape(-1)
            lv = 0.0
            for _ in range(5):
                perm = torch.randperm(len(Xf), device=dev)
                for mb in perm.chunk(4):
                    l = (critic(Xf[mb]) - Tf[mb]).pow(2).mean()
                    opt_v.zero_grad(set_to_none=True)
                    l.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    opt_v.step()
                    lv = float(l.detach())

            st.update(
                J=float(J.detach().mean()),
                imag_r=float(torch.stack(rews).detach().mean() / dt),
                v=lv,
                gn=float(gn),
                surv=float(surv.detach().mean()),
                finite=ok,
                safety_weight_scale=safety_scale,
                imagined_goal_switches=goal_switches,
            )
            for sname, values in safety_rates.items():
                st[f"imagined_{sname}_penalty_per_s"] = float(torch.stack(values).mean())
            hist.append(st)
            write_update_log()

        if time.time() - last_ckpt > args.ckpt_min * 60.0 and n_up > args.wm_only:
            last_ckpt = time.time()
            saved_actor = ema if ema is not None else actor
            torch.save(
                saved_actor.checkpoint(**identity, update=n_up, env_steps=replay.G * N, wall_s=time.time() - t0),
                out / "ckpt" / f"actor_{n_up:06d}.pt",
            )
            if ema is not None:
                torch.save(
                    actor.checkpoint(**identity, update=n_up, env_steps=replay.G * N, wall_s=time.time() - t0),
                    out / "ckpt" / f"actor_raw_{n_up:06d}.pt",
                )

    saved_actor = ema if ema is not None else actor
    actor_path = out / "ckpt" / "actor_final.pt"
    models_path = out / "models_final.pt"
    torch.save(
        saved_actor.checkpoint(**identity, update=n_up, env_steps=replay.G * N, wall_s=time.time() - t0),
        actor_path,
    )
    if ema is not None:
        torch.save(
            actor.checkpoint(**identity, update=n_up, env_steps=replay.G * N, wall_s=time.time() - t0),
            out / "ckpt" / "actor_raw_final.pt",
        )
    torch.save(
        dict(
            wm=wm.state_dict(),
            cfg=wcfg.__dict__,
            critic=critic.state_dict(),
            aux=aux.state_dict(),
            update=n_up,
            ctx_names=cnames,
            c_mu=c_mu,
            c_sd=c_sd,
            aux_sd=aux_sd,
            meta=meta,
            ema_actor=None if ema is None else ema.state_dict(),
            self_contact_head=None if self_contact is None else self_contact.state_dict(),
            **identity,
        ),
        models_path,
    )

    if args.smoke:
        restored = Actor.from_checkpoint(torch.load(actor_path, weights_only=True, map_location=dev)).to(dev)
        with torch.no_grad():
            ob = build_policy_obs(
                actor_obs(obs),
                history.observation(),
                history.history[:, -1, :],
                cur_goal,
            )
            torch.testing.assert_close(saved_actor(ob), restored(ob), rtol=0.0, atol=0.0)
        assert actor_updates > 0, "Smoke run did not update the actor"
        print("[smoke] actor reload & parity passed", flush=True)

    summary = dict(
        updates=n_up,
        actor_updates=actor_updates,
        transitions=replay.G * N,
        control_steps=replay.G,
        step_dt=dt,
        total_goal_hits=goal_hits_total,
        total_goal_trials=goal_trials_total,
        total_drops=ep_drops,
        mean_3d_ang_speed_rad_s=float(ang_speed_sum[0]) / max(1, alive_steps_total),
        mean_directed_speed_rad_s=float(ang_speed_sum[1]) / max(1, alive_steps_total),
        wall_s=time.time() - t0,
        **identity,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(f"[so3] finished {n_up} WM updates and {actor_updates} actor updates in {out}", flush=True)


if __name__ == "__main__":
    main()
