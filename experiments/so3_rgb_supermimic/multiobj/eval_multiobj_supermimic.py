"""Zero-privileged `MultiObjImageGoalInference` & cross-object evaluator (`--split train|ood`, MP4 video)."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ROOT = HERE.parents[2]
for _p in (
    str(HERE),
    str(PARENT),
    str(ROOT / "experiments" / "so3_optb_supermimic"),
    str(ROOT / "experiments" / "yaw_active_v9"),
    str(ROOT / "experiments" / "yaw_upstream_v10" / "upstream_src"),
    str(ROOT / "dexterity"),
    str(ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from in_hand_rotation_mjlab.world_model.model import CommandMap
from pure_yaw_dr import PURE_YAW_DR_DEFAULTS, add_pure_yaw_dr_args
from so3_rgb_task import (
    D405_FOVY_DEG,
    DEFAULT_CALIBRATION,
    DEFAULT_CALIBRATION_MULTIBOOT,
    DEFAULT_PLANT_ARCHIVE,
    DEFAULT_PLANT_PARAM_DIR,
    RollingObsWindow,
    quat_to_matrix,
)
from multiobj.multiobj_env import (
    DELTA_D_SCALE_M,
    NOMINAL_D_PALM_M,
    OpenPalmGoalEnv,
    build_multiobj_rgb_env,
    build_rgbd_4ch,
    read_d405_rgbd_4ch,
)
from multiobj.fixed24_readout import FIXED24_KIND, Fixed24Readout, aligned_rotation
from multiobj.multiobj_networks import ImageGoalMultiObjActor, VisualEncoder4Ch, unit_vec
from multiobj.train_multiobj_supermimic import pick_idle_gpu, proprio_3x


class MultiObjImageGoalInference:
    """Strictly non-privileged deployment wrapper for Cross-Object Image-Goal SO(3).
    Holds ONLY `actor`, `vis_encoder`, `q_default`, `d_palm_m`, `delta_d_scale_m`, optional `_cmd_map`.
    Never holds `env`, `wm`, `critic`, `pose_probe`, `rel_rot_probe`, `delta_g`, or `xi_obj`.
    """

    def __init__(
        self,
        actor: torch.nn.Module,
        vis_encoder: VisualEncoder4Ch | Fixed24Readout,
        q_default: torch.Tensor,
        *,
        obs_window: int = 4,
        num_envs: int = 1,
        device: torch.device | str = "cuda:0",
        cmap: CommandMap | None = None,
        d_palm_m: float = NOMINAL_D_PALM_M,
        delta_d_scale_m: float = DELTA_D_SCALE_M,
    ):
        self.device = torch.device(device)
        self.actor = actor.to(self.device).eval()
        self.vis_encoder = vis_encoder.to(self.device).eval()
        for p in self.actor.parameters():
            p.requires_grad_(False)
        for p in self.vis_encoder.parameters():
            p.requires_grad_(False)
        self._cmd_map = cmap.to(self.device) if cmap is not None else None
        self.nj = int(actor.act_dim)
        self.obs_window = int(obs_window)
        self.num_envs = int(num_envs)
        self.d_palm_m = float(d_palm_m)
        self.delta_d_scale_m = float(delta_d_scale_m)
        self.q_default = q_default.to(self.device).clone()
        self.obs_win = RollingObsWindow(
            self.num_envs, self.obs_window, 3 * self.nj, self.vis_encoder.d_z, self.device
        )
        self.prev_act = torch.zeros(self.num_envs, self.nj, device=self.device)
        self.cur_cmd = torch.zeros(self.num_envs, self.nj, device=self.device)
        self.h = (
            self.actor.init_hidden(self.num_envs, self.device)
            if getattr(self.actor, "use_gru", False)
            else None
        )
        self._initialized = False

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Path | str,
        *,
        num_envs: int = 1,
        device: torch.device | str = "cuda:0",
    ) -> tuple["MultiObjImageGoalInference", dict[str, Any]]:
        ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
        if ckpt.get("recipe") != "revo3_so3_multiobj_supermimic":
            raise ValueError(f"Expected recipe 'revo3_so3_multiobj_supermimic', got {ckpt.get('recipe')!r}")
        actor = ImageGoalMultiObjActor.from_checkpoint(ckpt["actor"])
        fixed24 = ckpt.get("vis_readout_kind") == FIXED24_KIND
        if fixed24 != actor.fixed24_readout:
            raise ValueError("Checkpoint actor geometry and visual readout are incompatible.")
        if fixed24:
            if tuple(ckpt["img_hw"]) != Fixed24Readout.img_hw or int(ckpt["d_z"]) != Fixed24Readout.d_z:
                raise ValueError("Checkpoint RGB-D image size or latent dimensions disagree with the fixed24 release.")
            vis_enc = Fixed24Readout.from_checkpoint_payload(ckpt, ckpt_path, device=device)
        else:
            vis_enc = VisualEncoder4Ch.from_checkpoint_payload(ckpt)
        cmap = CommandMap(ckpt["cmap_meta"]).to(device) if ckpt.get("cmap_meta") is not None else None
        policy = cls(
            actor=actor,
            vis_encoder=vis_enc,
            q_default=ckpt["q_default"],
            obs_window=int(ckpt["obs_window"]),
            num_envs=num_envs,
            device=device,
            cmap=cmap,
            d_palm_m=float(ckpt.get("d_palm_nominal_m", NOMINAL_D_PALM_M)),
            delta_d_scale_m=float(ckpt.get("delta_d_scale_m", DELTA_D_SCALE_M)),
        )
        return policy, ckpt

    @torch.no_grad()
    def encode_goal_rgbd(self, goal_rgbd_4ch: torch.Tensor) -> torch.Tensor:
        return self.vis_encoder.encode_goal(goal_rgbd_4ch.to(self.device))

    @torch.no_grad()
    def encode_goal_rgb_depth(self, goal_rgb_bchw: torch.Tensor, goal_depth_m_b1hw: torch.Tensor) -> torch.Tensor:
        c4 = build_rgbd_4ch(
            goal_rgb_bchw.to(self.device),
            goal_depth_m_b1hw.to(self.device),
            self.d_palm_m,
            out_hw=self.vis_encoder.img_hw,
            delta_d_scale_m=self.delta_d_scale_m,
            training=False,
        )
        return self.vis_encoder.encode_goal(c4)

    @torch.no_grad()
    def reset_hidden(self, env_ids: torch.Tensor | None = None) -> None:
        if self.h is None or self.h.shape[-1] == 0:
            return
        if env_ids is None:
            self.h.zero_()
        elif len(env_ids) > 0:
            self.h[:, env_ids] = 0.0

    @torch.no_grad()
    def reset_state(
        self,
        rgbd_4ch: torch.Tensor,
        q_meas: torch.Tensor,
        env_ids: torch.Tensor | None = None,
        *,
        cmd_cur: torch.Tensor | None = None,
    ) -> None:
        if env_ids is not None:
            if env_ids.numel() == 0:
                return
            if rgbd_4ch.shape[0] == self.num_envs:
                rgbd_4ch = rgbd_4ch[env_ids]
        z_raw = self.vis_encoder(rgbd_4ch.to(self.device))
        z_u = unit_vec(z_raw)
        q_dev = q_meas.to(self.device)
        if env_ids is None:
            self.prev_act.zero_()
            self.cur_cmd = cmd_cur.to(self.device).clone() if cmd_cur is not None else q_dev.clone()
            o_prop = proprio_3x(q_dev, self.cur_cmd, self.prev_act, self.q_default, noise_std=0.0)
            self.obs_win.reset_all(o_prop, z_u)
            self.reset_hidden(None)
            self._initialized = True
        else:
            self.prev_act[env_ids] = 0.0
            c_src = cmd_cur.to(self.device)[env_ids] if cmd_cur is not None else q_dev[env_ids]
            self.cur_cmd[env_ids] = c_src
            o_prop = proprio_3x(q_dev[env_ids], c_src, self.prev_act[env_ids], self.q_default, noise_std=0.0)
            self.obs_win.reset_envs(env_ids, o_prop, z_u)
            self.reset_hidden(env_ids)

    @torch.no_grad()
    def act(
        self,
        rgbd_4ch: torch.Tensor,
        q_meas: torch.Tensor,
        z_goal: torch.Tensor,
    ) -> torch.Tensor:
        if not self._initialized:
            self.reset_state(rgbd_4ch, q_meas)
        return self.act_from_code(self.vis_encoder(rgbd_4ch.to(self.device)), q_meas, z_goal)

    @torch.no_grad()
    def act_from_code(self, z_current, q_meas, z_goal):
        q_dev = q_meas.to(self.device)
        z_u = unit_vec(z_current)
        o_prop = proprio_3x(q_dev, self.cur_cmd, self.prev_act, self.q_default, noise_std=0.0)
        self.obs_win.push(o_prop, z_u)
        obs = self.obs_win.actor_obs(unit_vec(z_goal.to(self.device)))
        a = self._actor_action(obs)
        self.prev_act.copy_(a)
        if self._cmd_map is not None:
            self.cur_cmd = self._cmd_map(self.cur_cmd, a, q_dev)
        return a

    def _actor_action(self, obs: torch.Tensor) -> torch.Tensor:
        if getattr(self.actor, "use_gru", False):
            a_raw, self.h = self.actor.step_recurrent(obs, self.h, noise=0.0)
        else:
            a_raw = self.actor(obs, noise=0.0)
        return a_raw.clamp(-1.0, 1.0)


_SCENE_KEYS = (
    "d405_pos_jitter_mm", "d405_rot_jitter_deg", "d405_scene_appearance_dr", "untextured_prob",
    "atlas_seed", "atlas_count", "joint_limit_mode", "joint_limit_reserve_deg", "joint_command_inset_deg",
    "actuator_torque_scale", "thumb_mcp_command_max_deg", "j4_command_min_deg", "middle_mpr_command_max_deg",
    "calibration_bias_margin_deg", "calibration_ramp_mean", "plant_archive", "plant_parameter_dir",
    "hardware_calibration", "hardware_calibration_multiboot",
)


def _saved_env_args(ckpt, ckpt_path):
    recovered = {}
    sources = []
    if ckpt_path is not None:
        parent = Path(ckpt_path).resolve().parent
        config = parent.parent / "train_config.json"
        if parent.name == "ckpt" and config.is_file():
            recovered.update(json.loads(config.read_text()))
            sources.append(str(config))
    if "env_args" in ckpt:
        recovered.update(ckpt["env_args"])
        sources.append("checkpoint.env_args")
    return recovered, sources


def eval_env_args(ckpt: dict[str, Any], worlds: int, seconds: float, seed: int,
                  *, ckpt_path=None, dr_overrides=None) -> argparse.Namespace:
    img_hw = tuple(int(v) for v in ckpt["img_hw"])
    cfg = argparse.Namespace(
        envs=int(worlds),
        fixed24_appearance=ckpt.get("vis_readout_kind") == FIXED24_KIND,
        seed=int(seed),
        img_height=img_hw[0],
        img_width=img_hw[1],
        d405_fovy=float(ckpt.get("d405_fovy", D405_FOVY_DEG)),
        d405_pos_jitter_mm=3.0,
        d405_rot_jitter_deg=2.0,
        delta_max_rad=float(ckpt.get("delta_max_rad", 0.07)),
        episode_seconds=max(float(seconds) + 2.0, 20.0),
        plant_archive=DEFAULT_PLANT_ARCHIVE,
        plant_parameter_dir=DEFAULT_PLANT_PARAM_DIR,
        hardware_calibration=DEFAULT_CALIBRATION,
        hardware_calibration_multiboot=DEFAULT_CALIBRATION_MULTIBOOT,
        calibration_bias_margin_deg=0.5,
        calibration_ramp_mean=False,
        zero_bias_start_scale=1.0,
        untextured_prob=0.0,
        d405_scene_appearance_dr=True,
        **PURE_YAW_DR_DEFAULTS,
    )
    saved, cfg.dr_sources = _saved_env_args(ckpt, ckpt_path)
    # None in a training DR option selects the simulation plant's native distribution.
    for key in (*PURE_YAW_DR_DEFAULTS, *_SCENE_KEYS):
        if key in saved:
            setattr(cfg, key, saved[key])
    if "scene_appearance_dr" in saved and "d405_scene_appearance_dr" not in saved:
        cfg.d405_scene_appearance_dr = saved["scene_appearance_dr"]
    overrides = {k: v for k, v in (dr_overrides or {}).items() if v is not None}
    unknown = set(overrides) - set(PURE_YAW_DR_DEFAULTS) - {"d405_pos_jitter_mm", "d405_rot_jitter_deg",
                                                          "d405_scene_appearance_dr", "zero_bias_start_scale"}
    if unknown:
        raise ValueError(f"Unknown evaluation domain override: {sorted(unknown)}")
    for key, value in overrides.items():
        setattr(cfg, key, value)
    cfg.dr_overrides = overrides
    return cfg


def _actual_domain(env, randomizer, args):
    reset_events = set(env.event_manager.active_terms.get("reset", ()))

    def value(event, key, default=None):
        if event not in reset_events:
            return default
        term = env.event_manager.get_term_cfg(event)
        if key in term.params:
            return term.params[key]
        param = inspect.signature(term.func).parameters.get(key)
        return param.default if param is not None and param.default is not inspect.Parameter.empty else default

    xy_bounds = {}
    for axis in ("x", "y"):
        low, high = randomizer.reset_pose_range.get(axis, (0.0, 0.0))
        xy_bounds[axis] = [1000 * max(float(low), -0.0025), 1000 * min(float(high), 0.0025)]
    return {
        "sources": args.dr_sources or ["legacy evaluation defaults"],
        "evaluation_overrides": args.dr_overrides,
        "pure_yaw_options": {key: getattr(args, key) for key in PURE_YAW_DR_DEFAULTS},
        "event_ranges": {
            "pad_friction": value("dr_split_contact_friction", "pad_range"),
            "cube_friction": value("dr_split_contact_friction", "other_range"),
            "lag_physics_substeps": value("dr_action_delay", "lag_range"),
            "kp_scale": value("dr_revo_pd", "gain_range"),
            "kd_scale": value("dr_revo_pd", "damping_range"),
            "joint_friction_scale": value("dr_motor_friction", "ranges"),
            "joint_damping_scale": value("dr_motor_damping", "ranges"),
            "torque_scale": value("dr_revo_torque_cap", "scale_range", (1.0, 1.0)),
            "object_mass_inertia_jitter_fraction": randomizer.mass_jitter_frac,
            "mesh_size_jitter_mm": 0.0,
            "initial_xy_jitter_mm_before_contact_refinement": xy_bounds,
            "initial_yaw_rad": randomizer.reset_pose_range.get("yaw", (0.0, 0.0)),
            "initial_z": "mesh lowest point above palm plus contact clearance refinement",
            "zero_bias_scale": float(env._joint_zero_bias_scale),
            "camera_pos_jitter_mm": args.d405_pos_jitter_mm,
            "camera_rot_jitter_deg": args.d405_rot_jitter_deg,
            "camera_scene_appearance_dr": "dr_d405_scene_appearance" in reset_events,
        },
    }


def _matrix_error_deg(a, b):
    r = a.double() @ b.double().mT
    skew = torch.stack((r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0],
                        r[:, 1, 0] - r[:, 0, 1]), dim=-1)
    return torch.atan2(skew.norm(dim=-1), r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1).rad2deg().float()


def _summarize_angles(parts):
    values = torch.cat(parts).cpu()
    finite = values[torch.isfinite(values)]
    result = {"n": values.numel(), "invalid": values.numel() - finite.numel(),
              "within_2_fraction": float(((values <= 2.0) & torch.isfinite(values)).float().mean())}
    for key, stat in (("mean", None), ("p50", 0.5), ("p90", 0.9), ("p95", 0.95), ("maximum", 1.0)):
        result[key] = None if finite.numel() == 0 else float(finite.mean() if stat is None else finite.quantile(stat))
    return result


def _summarize_first_goals(initial, best, final, status, obj, pool, scene_hashes):
    def group(mask):
        n = int(mask.sum())
        if not n:
            return {"n": 0}
        st = status[mask]
        return {"n": n, "hits": int((st == 1).sum()), "hit_fraction": float((st == 1).float().mean()),
                "drops": int((st == 2).sum()), "timeouts": int((st == 3).sum()),
                "active_at_end": int((st == 0).sum()), "mean_initial_deg": float(initial[mask].mean()),
                "mean_final_deg": float(final[mask].mean()), "mean_best_progress_deg": float((initial-best)[mask].mean())}

    rows = zip(obj.tolist(), initial.tolist(), best.tolist(), final.tolist(), status.tolist(), scene_hashes, strict=True)
    labels = ("active_at_end", "hit", "drop", "timeout")
    return {
        "worlds": [{"world": i, "object": pool[oid].name, "initial_deg": start, "best_deg": low,
                    "final_deg": end, "outcome": labels[outcome], "initial_scene_sha256": digest}
                   for i, (oid, start, low, end, outcome, digest) in enumerate(rows)],
        "all": group(torch.ones_like(obj, dtype=torch.bool)),
        "by_initial_deg": {f"{lo}-{lo+45}": group((initial >= lo) & ((initial < lo+45) if lo < 135 else True))
                           for lo in range(0, 180, 45)},
        "by_object": {pool[i].name: group(obj == i) for i in sorted(set(obj.tolist()))},
    }


def evaluate_checkpoint(
    ckpt_path: Path | str,
    *,
    split: str | None = None,
    worlds: int = 32,
    seconds: float = 20.0,
    max_goal_deg: float = 180.0,
    min_goal_deg: float = 45.0,
    full_so3_prob: float = 0.15,
    seed: int = 777,
    device: str = "cuda:0",
    out_dir: Path | None = None,
    out_video: Path | None = None,
    skip_admit: bool = False,
    dr_overrides: dict | None = None,
    action_mode: str = "policy",
    goal_input: str = "correct",
    transition_observer: Any = None,
) -> dict[str, Any]:
    import numpy as np
    from PIL import Image, ImageDraw
    import warp as wp
    from in_hand_rotation_mjlab.world_model import record as R
    import so3_task
    from upstream_env import context_full, read_plant

    started = time.monotonic()
    if action_mode not in ("policy", "zero") or goal_input not in ("correct", "opposite"):
        raise ValueError("Unknown action or goal input mode.")
    dev = device
    wp.config.kernel_cache_dir = os.environ.get("WARP_CACHE_PATH", "/tmp/warp_cache")
    wp.set_device(dev)

    policy, ckpt = MultiObjImageGoalInference.from_checkpoint(ckpt_path, num_envs=worlds, device=dev)
    img_hw = tuple(int(v) for v in ckpt["img_hw"])

    tmp_dir = Path(tempfile.mkdtemp(prefix="multiobj_eval_")) if out_dir is None else Path(out_dir).resolve()
    tmp_dir.mkdir(parents=True, exist_ok=True)

    args = eval_env_args(ckpt, worlds, seconds, seed, ckpt_path=ckpt_path, dr_overrides=dr_overrides)
    if split is None:
        split = "train" if args.fixed24_appearance else "ood"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    frames_video = []
    with ExitStack() as stack:
        if isinstance(policy.vis_encoder, Fixed24Readout):
            stack.callback(policy.vis_encoder.close)
        if dev.startswith("cuda") and not skip_admit:
            from monitoring.evaluate_yaw_checkpoint import admit
            from portable import select_gpu

            gpu_idx = int(os.environ["YAW_GPU"]) if "YAW_GPU" in os.environ else pick_idle_gpu("auto")
            uuid = os.environ.get("YAW_GPU_UUID") or select_gpu(gpu_idx)
            stack.enter_context(admit(gpu_idx, uuid, tmp_dir, ROOT))

        env, wenv, L, rec, _hw, _dig, _ext, mobj_rand, cam_id = build_multiobj_rgb_env(
            args, tmp_dir, stack, device=dev, split=split, grouped_per_env=True, untextured_prob=args.untextured_prob
        )
        domain_config = _actual_domain(env, mobj_rand, args)
        env.episode_length_buf.zero_()
        goal_env = OpenPalmGoalEnv(args, tmp_dir, stack, batch_worlds=min(64, int(worlds)), device=dev, split=split)
        robot = env.scene["robot"]
        dt = env.step_dt
        steps = max(1, round(float(seconds) / dt))
        max_rad = math.radians(float(max_goal_deg))
        min_rad = math.radians(float(min_goal_deg))
        rng = torch.Generator(device=dev).manual_seed(seed + 101)
        base_task = so3_task.SO3Task(L.nj, policy.q_default, L.base_p[0], L.base_q[0], dt)

        s_raw = R.read_state(env, L)
        goal_q = so3_task.sample_so3_goals(
            s_raw[:, base_task.S["quat"]], max_rad, min_rad, device=dev, full_so3_prob=full_so3_prob, generator=rng
        )
        all_ids = torch.arange(worlds, device=dev, dtype=torch.long)

        first_obj = mobj_rand.obj_idx.clone()
        quat_slice = base_task.S["quat"]
        init_deg = so3_task.geodesic_error(s_raw[:, quat_slice], goal_q).rad2deg()
        first_min, first_final = init_deg.clone(), init_deg.clone()
        first_status = torch.zeros(worlds, device=dev, dtype=torch.long)
        readout_errors = {"wrist": [], "goal": [], "relative": []}
        readout_objects = {key: [] for key in readout_errors}

        def _render_goals(ids, gq, curq):
            shown = gq
            if goal_input == "opposite":
                # Invert the commanded rotation in the hand frame at goal creation.
                delta = so3_task.relative_quat(curq, gq)
                shown = so3_task.quat_mul(so3_task.quat_conj(delta), curq)
            rgbd_g = goal_env.render_goal_rgbd(
                mobj_rand.obj_idx[ids], mobj_rand.mat_idx[ids], shown,
                env.sim.model.cam_pos[ids, cam_id], env.sim.model.cam_quat[ids, cam_id],
                training=False, out_hw=img_hw,
            )
            code = policy.encode_goal_rgbd(rgbd_g)
            if args.fixed24_appearance:
                readout_errors["goal"].append(_matrix_error_deg(aligned_rotation(code), quat_to_matrix(shown)))
                readout_objects["goal"].append(mobj_rand.obj_idx[ids].clone())
            return rgbd_g, code, shown.clone()

        goal_rgbd_cur, z_goal, shown_goal = _render_goals(all_ids, goal_q, s_raw[:, quat_slice])
        rgbd0 = read_d405_rgbd_4ch(env, L, cam_id, out_hw=img_hw, training=False)
        wb0 = robot.data.encoder_bias[:, L.term.target_ids] if hasattr(robot.data, "encoder_bias") else torch.zeros(worlds, L.nj, device=dev)
        # The paired fingerprint uses the true target, physical setup, sensor and encoder inputs.
        # The displayed goal is deliberately excluded so an opposite-target test has the same keys.
        model = env.sim.model
        setup = torch.cat((s_raw, goal_q, first_obj[:, None], mobj_rand.mat_idx[:, None], wb0,
                           model.cam_pos[:, cam_id], model.cam_quat[:, cam_id], model.body_mass[:, mobj_rand.body_id, None],
                           model.body_inertia[:, mobj_rand.body_id], model.geom_friction[:, mobj_rand.coll_gid]), dim=1)
        # Record the actually sampled PD, delay and friction too. These can vary between
        # worlds sharing the same starting pose and camera frame.
        context, _ = context_full(env)
        plant_rows = torch.cat((context, read_plant(env)), dim=1).cpu().contiguous().numpy()
        initial_plant_hashes = [hashlib.sha256(row.tobytes()).hexdigest() for row in plant_rows]
        setups = setup.detach().contiguous().cpu().numpy()
        images = rgbd0.detach().contiguous().cpu().numpy()
        scene_hashes = []
        for values, image in zip(setups, images, strict=True):
            sha = hashlib.sha256(values.tobytes())
            sha.update(image.tobytes())
            scene_hashes.append(sha.hexdigest())
        start_hash = hashlib.sha256("".join(scene_hashes).encode("ascii")).hexdigest()
        policy.reset_state(rgbd0, s_raw[:, : L.nj] + wb0, cmd_cur=s_raw[:, 2 * L.nj : 3 * L.nj])

        err_sum, dir_sum, w3d_sum, alive_tot, goal_hits, drops = 0.0, 0.0, 0.0, 0, 0, 0
        hold = torch.zeros(worlds, device=dev)
        goal_age = torch.zeros(worlds, dtype=torch.long, device=dev)
        timeout_steps = max(1, round(8.0 / dt))

        rollout_started = time.monotonic()
        for step_i in range(steps):
            rec.clear()
            rgbd = read_d405_rgbd_4ch(env, L, cam_id, out_hw=img_hw, training=False)
            wb = robot.data.encoder_bias[:, L.term.target_ids] if hasattr(robot.data, "encoder_bias") else torch.zeros(worlds, L.nj, device=dev)
            if args.fixed24_appearance:
                z_current = policy.vis_encoder(rgbd)
                read_R, goal_R = aligned_rotation(z_current), aligned_rotation(z_goal)
                true_R = quat_to_matrix(s_raw[:, quat_slice])
                wrist_objects = mobj_rand.obj_idx.clone()
                readout_objects["wrist"].append(wrist_objects)
                readout_objects["relative"].append(wrist_objects)
                readout_errors["wrist"].append(_matrix_error_deg(read_R, true_R))
                readout_errors["relative"].append(_matrix_error_deg(
                    goal_R @ read_R.mT, quat_to_matrix(shown_goal) @ true_R.mT,
                ))
            if action_mode == "zero":
                a = torch.zeros_like(policy.prev_act)
            elif args.fixed24_appearance:
                a = policy.act_from_code(z_current, s_raw[:, : L.nj] + wb, z_goal)
            else:
                a = policy.act(rgbd, s_raw[:, : L.nj] + wb, z_goal)

            if transition_observer is not None:
                transition_observer.before_step(env, L, mobj_rand, s_raw, a, goal_q)
            _o2, _rw, dones, _ex = wenv.step(a)
            d = dones.bool()
            s_post = R.read_state(env, L)
            s_true = s_post.clone()
            if d.any():
                # Auto-reset has already replaced these rows. Use the last valid pose when
                # a terminal recorder row is unavailable for a terminated world.
                s_true[d] = s_raw[d]
                if rec.ids is not None and len(rec.ids):
                    s_true[rec.ids] = rec.rows
            if transition_observer is not None:
                transition_observer.after_step(s_true, d, env.reset_time_outs.bool())

            err_prev = so3_task.geodesic_error(s_raw[:, base_task.S["quat"]], goal_q)
            err_cur = so3_task.geodesic_error(s_true[:, base_task.S["quat"]], goal_q)
            dq = so3_task.relative_quat(s_raw[:, base_task.S["quat"]], s_true[:, base_task.S["quat"]])
            from in_hand_rotation_mjlab.world_model.model import quat_log

            w3d = quat_log(dq).norm(dim=-1) / dt
            alive = ~d
            if alive.any():
                alive_tot += int(alive.sum().item())
                err_sum += float(err_cur[alive].sum().item())
                w3d_sum += float(w3d[alive].sum().item())
                dir_sum += float(((err_prev[alive] - err_cur[alive]) / dt).sum().item())

            if out_video is not None:
                # Visualize env 0 side-by-side: [Goal RGB | Live RGB | DeltaD Heatmap]
                g_rgb = (goal_rgbd_cur[0, :3].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                l_rgb = (rgbd[0, :3].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                dd = rgbd[0, 3].clamp(-1, 1).cpu().numpy()
                # Colorize DeltaD: near=-1 cyan/blue, zero=black, far=+1 orange/red
                dd_vis = np.zeros((img_hw[0], img_hw[1], 3), dtype=np.uint8)
                fg = np.abs(dd) > 1e-4
                dd_vis[fg, 0] = np.clip((0.5 + 0.5 * dd[fg]) * 255, 0, 255).astype(np.uint8)
                dd_vis[fg, 1] = np.clip((1.0 - np.abs(dd[fg])) * 200, 0, 255).astype(np.uint8)
                dd_vis[fg, 2] = np.clip((0.5 - 0.5 * dd[fg]) * 255, 0, 255).astype(np.uint8)
                canvas = Image.fromarray(np.concatenate([g_rgb, l_rgb, dd_vis], axis=1)).resize((768, 192))
                drw = ImageDraw.Draw(canvas)
                obj_name = mobj_rand.pool[int(mobj_rand.obj_idx[0].item())].name
                e_deg = float(err_cur[0].item() * 180.0 / math.pi)
                drw.text((8, 6), f"GOAL I_goal ({split}:{obj_name})", fill=(255, 255, 120))
                drw.text((264, 6), f"LIVE D405 t={step_i*dt:.1f}s err={e_deg:.1f}deg", fill=(120, 255, 160))
                drw.text((520, 6), f"DeltaD(d_palm) hits={goal_hits}", fill=(140, 220, 255))
                frames_video.append(np.asarray(canvas))

            is_drop = d & ~env.reset_time_outs.bool()
            drops += int(is_drop.sum().item())
            hold = torch.where(err_cur <= 0.25, hold + 1.0, 0.0)
            reached = (hold >= 2.0) & ~d
            goal_hits += int(reached.sum().item())
            goal_age = torch.where(d, 0, goal_age + 1)
            timed_out = (goal_age >= timeout_steps) & ~d & ~reached

            active = first_status == 0
            cur_deg = err_cur.rad2deg()
            first_min = torch.where(active, torch.minimum(first_min, cur_deg), first_min)
            first_final = torch.where(active, cur_deg, first_final)
            first_status[active & reached] = 1
            first_status[active & is_drop] = 2
            first_status[active & (timed_out | (d & ~is_drop))] = 3

            resample = d | reached | timed_out
            if step_i + 1 < steps and resample.any():
                ids_r = resample.nonzero(as_tuple=False).squeeze(-1)
                new_q = so3_task.sample_so3_goals(
                    s_post[ids_r, base_task.S["quat"]], max_rad, min_rad, device=dev, full_so3_prob=full_so3_prob, generator=rng
                )
                goal_q[ids_r] = new_q
                hold[ids_r] = 0.0
                goal_age[ids_r] = 0
                new_g_rgbd, new_zg, new_shown = _render_goals(ids_r, new_q, s_post[ids_r, quat_slice])
                shown_goal[ids_r] = new_shown
                goal_rgbd_cur[ids_r] = new_g_rgbd
                z_goal[ids_r] = new_zg
                policy.reset_hidden(ids_r)

            if step_i + 1 < steps and d.any():
                ids_d = d.nonzero(as_tuple=False).squeeze(-1)
                rgbd_post = read_d405_rgbd_4ch(env, L, cam_id, out_hw=img_hw, training=False, slice_bounds=None)
                wb_post = robot.data.encoder_bias[:, L.term.target_ids] if hasattr(robot.data, "encoder_bias") else torch.zeros(worlds, L.nj, device=dev)
                policy.reset_state(rgbd_post, s_post[:, : L.nj] + wb_post, env_ids=ids_d, cmd_cur=s_post[:, 2 * L.nj : 3 * L.nj])

            s_raw = s_post
        rollout_seconds = time.monotonic() - rollout_started

    if out_video is not None and frames_video:
        import imageio.v2 as imageio

        Path(out_video).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(out_video), frames_video, fps=20)

    readout_by_object = {}
    for channel, parts in readout_errors.items():
        if parts:
            errors = torch.cat(parts).cpu()
            indices = torch.cat(readout_objects[channel]).cpu()
            readout_by_object[channel] = {mobj_rand.pool[i].name: _summarize_angles([errors[indices == i]])
                                          for i in sorted(indices.unique().tolist())}
    per_goal = _summarize_first_goals(init_deg, first_min, first_final, first_status, first_obj, mobj_rand.pool, scene_hashes)
    for row, fingerprint in zip(per_goal["worlds"], initial_plant_hashes, strict=True):
        row["initial_plant_sha256"] = fingerprint
    env_min = worlds * steps * dt / 60.0
    return {
        "ckpt": str(ckpt_path),
        "update": ckpt.get("update"),
        "domain_randomization": domain_config,
        "seed": seed,
        "rollout_wall_seconds": rollout_seconds,
        "wall_seconds": time.monotonic() - started,
        "transitions_per_rollout_second": worlds * steps / max(rollout_seconds, 1e-9),
        "physics_steps_per_world": steps,
        "action_mode": action_mode,
        "goal_input": goal_input,
        "first_scene_sha256": start_hash,
        "first_goal": per_goal,
        "hit_threshold_deg": math.degrees(0.25),
        "hit_hold_steps": 2,
        "goal_timeout_s": 8.0,
        "min_goal_deg": float(min_goal_deg),
        "full_so3_prob": full_so3_prob,
        "readout_by_object_deg": readout_by_object,
        "readout_deg": {key: _summarize_angles(parts) for key, parts in readout_errors.items() if parts},
        "split": split,
        "worlds": int(worlds),
        "seconds": float(seconds),
        "max_goal_deg": float(max_goal_deg),
        "mean_geodesic_err_deg": float((err_sum / max(alive_tot, 1)) * 180.0 / math.pi),
        "omega_3d_rad_s": float(w3d_sum / max(alive_tot, 1)),
        "directed_rad_s": float(dir_sum / max(alive_tot, 1)),
        "goals_per_env_min": float(goal_hits / max(env_min, 1e-6)),
        "drops_per_env_min": float(drops / max(env_min, 1e-6)),
        "goal_hits": int(goal_hits),
        "drops": int(drops),
        "out_video": (str(out_video) if out_video is not None else None),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--split", choices=("train", "ood", "all"), default=None)
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--max-goal-deg", type=float, default=180.0)
    ap.add_argument("--min-goal-deg", type=float, default=45.0)
    ap.add_argument("--full-so3-prob", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--gpu", default="auto")
    ap.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--action-mode", choices=("policy", "zero"), default="policy")
    ap.add_argument("--goal-input", choices=("correct", "opposite"), default="correct")
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--out-video", type=Path, default=None)
    ap.add_argument("--skip-admit", action="store_true")
    ap.add_argument("--d405-pos-jitter-mm", type=float)
    ap.add_argument("--d405-rot-jitter-deg", type=float)
    ap.add_argument("--d405-scene-appearance-dr", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--zero-bias-start-scale", type=float)
    add_pure_yaw_dr_args(ap)
    args = ap.parse_args()
    if args.device.startswith("cuda"):
        from portable import select_gpu

        gpu_idx = pick_idle_gpu(args.gpu)
        select_gpu(gpu_idx)
    res = evaluate_checkpoint(
        args.ckpt,
        split=args.split,
        worlds=args.worlds,
        seconds=args.seconds,
        max_goal_deg=args.max_goal_deg,
        min_goal_deg=args.min_goal_deg,
        full_so3_prob=args.full_so3_prob,
        seed=args.seed,
        device=args.device,
        out_dir=args.out_dir,
        out_video=args.out_video,
        skip_admit=args.skip_admit,
        dr_overrides={k: getattr(args, k) for k in (*PURE_YAW_DR_DEFAULTS, "d405_pos_jitter_mm",
                                                     "d405_rot_jitter_deg", "d405_scene_appearance_dr",
                                                     "zero_bias_start_scale") if getattr(args, k) is not None},
        action_mode=args.action_mode,
        goal_input=args.goal_input,
    )
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=args.out_json.parent, delete=False) as out:
            json.dump(res, out, indent=2, allow_nan=False)
        os.replace(out.name, args.out_json)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()

