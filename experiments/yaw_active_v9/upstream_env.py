"""Revo3 U21 plant for the upstream Left Custom HandCube Gear yaw task."""

from dataclasses import dataclass, fields
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
from scipy.spatial.transform import Rotation
import torch

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "dexterity/results/yaw_left_upstream_v8"
UPSTREAM = ROOT / "provenance/upstream_yaw_audit_20261116"
REVISION = "0ab03eb2244b4a1a020d94ef38a4823bb9e15ba0"
PACKAGE = UPSTREAM / "src/in_hand_rotation_mjlab"
sys.path.insert(0, str(PACKAGE.parent))
# Load the upstream task implementation without registering its other robot tasks.
for suffix in ("tasks", "tasks.hand_cube", "robots", "robots.leap_hand"):
    name = f"in_hand_rotation_mjlab.{suffix}"
    module = ModuleType(name)
    module.__path__ = [str(PACKAGE.joinpath(*suffix.split(".")))]
    sys.modules.setdefault(name, module)

from in_hand_rotation_mjlab.robots.leap_hand.leap_plant import (
    LEAP_DRIVER_LEAD_CLAMP,
    LEAP_GEAR_SERVO_2026_10_DR,
)
from in_hand_rotation_mjlab.mdp.actions import JointPositionDeltaAction, JointPositionDeltaActionCfg
from in_hand_rotation_mjlab.tasks.hand_cube import mdp
from in_hand_rotation_mjlab.tasks.hand_cube.hand_cube_env_cfg import (
    MEASURED_PLANT_2026_10,
    make_hand_cube_embodiment_env_cfg,
)
from in_hand_rotation_mjlab.world_model import record
from mjlab.actuator.xml_actuator import XmlActuator, XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs.mdp.dr.geom import _recompute_geom_bounds
from mjlab.managers import EventTermCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields

from env_cfg import B as BINDINGS, FixedEntityCfg, cube_spec as measured_cube_spec
from fixture_spec import add_fixture, read_mount_contract
from polygon_normals import PolygonNormalMujocoCfg
from pure_yaw_dr import PURE_YAW_DR_DEFAULTS, add_pure_yaw_dr_args, pure_yaw_dr_options
from sysid_physics import JOINTS as MOTOR_PARAMETERS, PD_PERIOD, robot_spec

PROFILE = ROOT / "experiments/yaw_active_v9_pregrasp/reset_profile.json"
BANK = BASE / "support_pose_bank.npz"
Q_RESET = json.loads(PROFILE.read_text())["hand_q_rad"]
JOINTS = tuple(BINDINGS["action_joints"])
MODEL_TORQUE_CAPS_NM = {name: MOTOR_PARAMETERS[name]["effort_limit"] for name in JOINTS}
TIP_GEOMS = tuple(BINDINGS["tip_geom_to_site"])
PALM = "left_hand_base_link"
CUBE_HALF_SIZE = 0.027
LEAP_CUBE_HALF_SIZE = 0.0375
LEAP_GRASP_CACHE = PACKAGE / "tasks/hand_cube/cache/leap_left_custom_grasp_cache.npz"
SCALES = (0.95, 0.9, 1.0, 1.05, 1.1)
WORLD_LIFT = 0.15  # Keep the resting cube below the upstream 0.2 m fall threshold.
DR = LEAP_GEAR_SERVO_2026_10_DR
JOINT_LIMIT_MODES = ("original", "inset5", "j4-corrected")
J4_MODEL_JOINT = "left_ring_MPR_joint"
THUMB_MCP_JOINT = "left_thumb_MCP_joint"
MIDDLE_MPR_JOINT = "left_middle_MPR_joint"

# Stress profiles for loaded motion. These ranges are training choices, not
# identified hardware coefficients. The frozen PACE plant is the reference.
TRANSFER_DYNAMICS = {
    "moderate": dict(lag=(3, 8), kp=(.68, 1.05), kd=(.85, 1.28),
                     friction=(.85, 1.45), delta=.034, thumb_lead=.085),
    "wide": dict(lag=(3, 12), kp=(.52, 1.10), kd=(.80, 1.40),
                 friction=(.78, 1.75), delta=.030, thumb_lead=.072),
}
PACE_VALIDATION_FIELDS = ("kp", "kd", "armature", "friction", "viscous_damping")


class RelayRequestedTargetAction(JointPositionDeltaAction):
    """Keep the requested target used by the native relay demonstrations."""

    _estimated_encoder_limit_offset = None

    def physical_command_limits(self, env_ids):
        return super()._joint_limits(env_ids)

    def set_estimated_encoder_limit_offset(self, offset):
        if self._estimated_encoder_limit_offset is None:
            self._estimated_encoder_limit_offset = offset.clone()
        else:
            self._estimated_encoder_limit_offset.copy_(offset)

    def _joint_limits(self, env_ids):
        lower, upper = self.physical_command_limits(env_ids)
        if self._estimated_encoder_limit_offset is not None:
            offset = self._estimated_encoder_limit_offset[env_ids]
            return lower + offset, upper + offset
        if self.cfg.encoder_coordinate_limits:
            bias = self._entity.data.encoder_bias[env_ids][:, self._target_ids]
            return lower + bias, upper + bias
        return lower, upper

    def reset(self, env_ids=None):
        if self._estimated_encoder_limit_offset is not None:
            selected = slice(None) if env_ids is None else env_ids
            self._estimated_encoder_limit_offset[selected] = 0.
        super().reset(env_ids)

    def _apply_command_lead_limit(self, env_ids):
        if not self.cfg.clamp_requested_lead or self._max_lead is None:
            return
        # Both the stored request and measured joint angle use encoder coordinates.
        data = self._entity.data
        measured = data.joint_pos[env_ids][:, self._target_ids] + data.encoder_bias[env_ids][:, self._target_ids]
        self._target[env_ids] = self._target[env_ids].clamp(measured - self._max_lead, measured + self._max_lead)


@dataclass(kw_only=True)
class RelayRequestedTargetActionCfg(JointPositionDeltaActionCfg):
    encoder_coordinate_limits: bool = False
    clamp_requested_lead: bool = False

    def build(self, env):
        return RelayRequestedTargetAction(self, env)


def preserve_relay_requested_target(cfg, *, encoder_coordinate_limits=False, clamp_requested_lead=False):
    original = cfg.actions["joint_pos"]
    cfg.actions["joint_pos"] = RelayRequestedTargetActionCfg(
        **{f.name: getattr(original, f.name) for f in fields(JointPositionDeltaActionCfg) if f.init},
        encoder_coordinate_limits=encoder_coordinate_limits,
        clamp_requested_lead=clamp_requested_lead)


class EncoderFrameDeltaAction(JointPositionDeltaAction):
    """Integrate and lead-clamp targets in encoder coordinates (q_true + encoder_bias).

    On hardware the host controller only observes biased encoder angles, so both
    reset target initialization and per-step command-lead clamping operate around
    ``q_true + encoder_bias`` before ``apply_actions`` subtracts ``encoder_bias``.
    """

    def __init__(self, cfg, env):
        self._encoder_limit_lo = None
        self._encoder_limit_hi = None
        super().__init__(cfg, env)
        if cfg.encoder_limits is not None:
            missing = [name for name in self._target_names if name not in cfg.encoder_limits]
            if missing:
                raise ValueError(f"Missing encoder_limits for joints: {missing}")
            limits = torch.tensor(
                [cfg.encoder_limits[name] for name in self._target_names],
                dtype=self._raw_actions.dtype,
                device=self._raw_actions.device,
            )
            if not torch.isfinite(limits).all() or not torch.all(limits[:, 1] > limits[:, 0]):
                raise ValueError("encoder_limits must be finite with upper > lower for every joint")
            self._encoder_limit_lo = limits[:, 0].unsqueeze(0).expand(self.num_envs, -1)
            self._encoder_limit_hi = limits[:, 1].unsqueeze(0).expand(self.num_envs, -1)
            self._initialize_target(slice(None))

    def physical_command_limits(self, env_ids):
        return super()._joint_limits(env_ids)

    def _joint_limits(self, env_ids):
        if getattr(self, "_encoder_limit_lo", None) is not None:
            return self._encoder_limit_lo[env_ids], self._encoder_limit_hi[env_ids]
        return super()._joint_limits(env_ids)

    def _initialize_target(self, env_ids):
        source = (self._entity.data.default_joint_pos if self.cfg.use_default_offset
                  else self._entity.data.joint_pos)
        bias = self._entity.data.encoder_bias[env_ids][:, self._target_ids]
        self._target[env_ids] = source[env_ids][:, self._target_ids] + bias
        self._apply_command_lead_limit(env_ids)
        self._apply_target_limits(env_ids)
        self._processed_actions[env_ids] = self._target[env_ids]
        self._prev_target[env_ids] = self._target[env_ids]
        if hasattr(self, "_ema_action"):
            self._ema_action[env_ids] = 0.0

    def _apply_command_lead_limit(self, env_ids):
        if self._max_lead is None:
            return
        data = self._entity.data
        measured = data.joint_pos[env_ids][:, self._target_ids] + data.encoder_bias[env_ids][:, self._target_ids]
        lead = torch.clamp(self._target[env_ids] - measured, -self._max_lead, self._max_lead)
        self._target[env_ids] = measured + lead


@dataclass(kw_only=True)
class EncoderFrameDeltaActionCfg(JointPositionDeltaActionCfg):
    encoder_limits: dict[str, tuple[float, float]] | None = None

    def build(self, env):
        return EncoderFrameDeltaAction(self, env)


def configure_encoder_frame_lead(cfg, *, encoder_limits=None):
    original = cfg.actions["joint_pos"]
    if encoder_limits is None and isinstance(original, EncoderFrameDeltaActionCfg):
        encoder_limits = original.encoder_limits
    cfg.actions["joint_pos"] = EncoderFrameDeltaActionCfg(
        **{f.name: getattr(original, f.name) for f in fields(JointPositionDeltaActionCfg) if f.init},
        encoder_limits=encoder_limits,
    )


@dataclass(kw_only=True)
class RevoPositionActuatorCfg(XmlActuatorCfg):
    enforce_joint_limits: bool = False
    command_limits: dict[str, tuple[float, float]] | None = None
    thumb_mcp_tracking_error_deg: float = 0.
    thumb_mcp_lead_rad: float = .085
    tracking_seed: int = 0

    def build(self, entity, target_ids, target_names):
        return RevoPositionActuator(self, entity, target_ids, target_names)


class RevoPositionActuator(XmlActuator):
    """Native Revo PD at 5 ms with a per-episode position-command delay."""

    def initialize(self, mj_model, model, data, device):
        if not math.isclose(mj_model.opt.timestep, PD_PERIOD):
            raise ValueError("The Revo position actuator requires one physics step per PD sample")
        super().initialize(mj_model, model, data, device)
        self._control_bounds = None
        if self.cfg.enforce_joint_limits:
            joint_ids = mj_model.actuator_trnid[self.global_ctrl_ids.cpu().numpy(), 0]
            ranges = mj_model.jnt_range[joint_ids]
            if self.cfg.command_limits is not None:
                ranges = [self.cfg.command_limits[name] for name in self.target_names]
            self._control_bounds = torch.as_tensor(ranges, dtype=torch.float32, device=device).T

    def _init_delay_buffer(self, num_envs, device):
        self.lag_substeps = torch.full((num_envs,), self.cfg.delay_min_lag, dtype=torch.long, device=device)
        self._env_ids = torch.arange(num_envs, device=device)
        self._ticks = torch.zeros_like(self.lag_substeps)
        self._history = torch.zeros(num_envs, self.cfg.delay_max_lag + 1, len(self.target_names), device=device)
        self._reset_pos = torch.zeros_like(self._history[:, 0])
        if self.cfg.thumb_mcp_tracking_error_deg:
            self._tracking_column = self.target_names.index(THUMB_MCP_JOINT)
            self._tracking_rng = torch.Generator(device=device).manual_seed(self.cfg.tracking_seed)
            self._tracking_start_s = torch.full((num_envs,), float("inf"), device=device)
            self._tracking_amplitude_rad = torch.zeros_like(self._tracking_start_s)

    def set_lags(self, lags, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.lag_substeps[ids] = lags.clamp(self.cfg.delay_min_lag, self.cfg.delay_max_lag)

    def compute(self, cmd):
        # A partial reset also writes controls for the live worlds. Reusing
        # their current slot keeps those writes from advancing the delay.
        ring_size = self._history.shape[1]
        slots = self._ticks.remainder(ring_size)
        torch.where(self._ticks[:, None] == 0, cmd.pos, self._reset_pos, out=self._reset_pos)
        self._history[self._env_ids, slots] = cmd.position_target
        delayed = self._history[self._env_ids, (slots - self.lag_substeps).remainder(ring_size)]
        position = torch.where(self._ticks[:, None] < self.lag_substeps[:, None], self._reset_pos, delayed)
        if self.cfg.thumb_mcp_tracking_error_deg:
            # Apply a smooth, hidden servo disturbance downstream of the action delay.
            # Use actuator ticks so repeated control writes during resets stay idempotent.
            time = ((self._ticks * PD_PERIOD - self._tracking_start_s).clamp_min(0.) % 5.)
            phase = (time / 1.4).clamp_max(1.)
            envelope = (4. * phase * (1. - phase)).square()
            col = self._tracking_column
            nominal = position[:, col]
            feedback = cmd.pos[:, col]
            lead = self.cfg.thumb_mcp_lead_rad
            lower = torch.minimum(nominal, feedback - lead)
            upper = torch.maximum(nominal, feedback + lead)
            position[:, col] = (nominal + envelope * self._tracking_amplitude_rad).clamp(lower, upper)
        if self._control_bounds is not None:
            position = position.clamp(*self._control_bounds)
        return position

    def update(self, dt):
        self._ticks.add_(1)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        selected = slice(None) if env_ids is None else env_ids
        self._ticks[selected] = 0
        if self.cfg.thumb_mcp_tracking_error_deg:
            count = self._ticks[selected].numel()
            sampled = torch.rand((count, 2), device=self._ticks.device, generator=self._tracking_rng)
            self._tracking_start_s[selected] = 2. + 5. * sampled[:, 0]
            self._tracking_amplitude_rad[selected] = (2. * sampled[:, 1] - 1.) * math.radians(
                self.cfg.thumb_mcp_tracking_error_deg)

    def thumb_tracking_draws(self):
        if not self.cfg.thumb_mcp_tracking_error_deg:
            return None
        return torch.stack((self._tracking_start_s, torch.rad2deg(self._tracking_amplitude_rad)), dim=1)


def build_grasp_cache(path, cache_half_size=CUBE_HALF_SIZE):
    """Build Revo anchors on the upstream relative size grid."""
    profile = json.loads(PROFILE.read_text())
    if sha256(BANK.read_bytes()).hexdigest() != profile["support_bank_sha256"]:
        raise ValueError(f"The pregrasp profile does not match {BANK}")
    rows = np.asarray(profile["candidate_rows"], dtype=int)
    with np.load(LEAP_GRASP_CACHE, allow_pickle=False) as upstream:
        relative_sizes = np.unique(upstream["cube_size"].astype(np.float64)) / LEAP_CUBE_HALF_SIZE
    # The nearest-size search can select at most the two end rows of a group
    # with an identical size. Give each side a distinct, centered Revo anchor.
    relative_sizes = np.r_[np.repeat(relative_sizes, 2), 1.0]
    source_scales = np.asarray(SCALES)
    groups = np.abs(relative_sizes[:, None] - source_scales).argmin(axis=1)
    selected = np.empty(len(relative_sizes), dtype=int)
    with np.load(BANK, allow_pickle=False) as bank:
        for group, scale in enumerate(source_scales):
            slots = np.flatnonzero(groups == group)
            candidates = rows[np.isclose(bank["size_scale"][rows], scale)]
            poses = bank["cube_pose_wxyz"][candidates]
            # Level, centered contact anchors leave room for the upstream full-yaw jitter.
            xy_error = np.linalg.norm(poses[:, :2] - np.median(poses[:, :2], axis=0), axis=1)
            tilt_error = np.linalg.norm(poses[:, 4:6], axis=1)
            ranking = np.argsort(xy_error + CUBE_HALF_SIZE * tilt_error, kind="stable")
            selected[slots] = candidates[ranking[:len(slots)]]
        poses = bank["cube_pose_wxyz"][selected].copy()
        # Build anchors on the requested cube's size grid. In fixed-size runs,
        # reset_from_grasp_cache then selects the matching 1.0-scale pose rather
        # than borrowing a 54 mm cache pose for a larger measured cube.
        cube_sizes = cache_half_size * relative_sizes
        source_sizes = CUBE_HALF_SIZE * bank["size_scale"][selected]
    # Keep the lowest corner at the source pose's height when resizing the box.
    rotation = Rotation.from_quat(poses[:, 3:], scalar_first=True).as_matrix()
    height_per_half_size = np.abs(rotation[:, 2]).sum(axis=1)
    poses[:, 2] += WORLD_LIFT + (cube_sizes - source_sizes) * height_per_half_size
    np.savez(path, cube_size=cube_sizes, cube_pose_rel=poses, source_rows=selected)


def cube_spec(half_size=CUBE_HALF_SIZE):
    spec = measured_cube_spec()
    cube = spec.geom("cube")
    if half_size != CUBE_HALF_SIZE:
        scale = half_size / CUBE_HALF_SIZE
        body = spec.body("cube")
        cube.size[:] = half_size
        body.ipos[:] *= scale
        body.fullinertia[:] *= scale ** 2
    cube.name = "cube_geom"
    cube.material = "arucocube"
    cube.group = 2
    spec.delete(spec.geom("cube_visual"))
    return spec


def configure_scene(spec):
    add_fixture(spec, apply_mount=False)
    for name in ("fixture/table_body", "fixture/cradle_body"):
        spec.body(name).pos[2] += WORLD_LIFT
    for name in (*BINDINGS["hand_geoms"], "cube/cube_geom"):
        geom = spec.geom(name if name.startswith("cube/") else f"robot/{name}")
        geom.solref = (0.003, 1.0)
        geom.solimp = (0.95, 0.99, 0.001, 0.5, 2.0)
    for name in TIP_GEOMS:
        spec.geom(f"robot/{name}").priority = 2


@requires_model_fields("geom_size", "geom_rbound", "geom_aabb")
def reset_from_grasp_cache(env, env_ids, cache_file, scale_list, scale_jitter, cube_cfg, pose_range):
    mdp.reset_from_grasp_cache(env, env_ids, cache_file, pose_range, scale_list, scale_jitter, cube_cfg)
    geom_ids = env.scene[cube_cfg.name].indexing.geom_ids[cube_cfg.geom_ids].long()
    _recompute_geom_bounds(env, env_ids, geom_ids)


@requires_model_fields("geom_friction")
def split_contact_friction(env, env_ids, pad_range, other_range, low_surface_probability=0., low_surface_max=.45):
    if not hasattr(env, "_split_friction_ids"):
        model = env.sim.mj_model
        pads = [model.geom(f"robot/{name}").id for name in TIP_GEOMS]
        other = [model.geom(f"robot/{name}").id for name in BINDINGS["hand_geoms"]
                 if name not in TIP_GEOMS]
        other.append(model.geom("cube/cube_geom").id)
        env._split_friction_ids = tuple(torch.tensor(ids, device=env.device) for ids in (pads, other))
    mdp.randomize_split_contact_friction(env, env_ids, pad_range, other_range)
    if low_surface_probability:
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        _, other = env._split_friction_ids
        coefficients = env.sim.model.geom_friction
        draws = torch.rand((len(env_ids), 2), device=env.device)
        low = other_range[0] + (low_surface_max - other_range[0]) * draws[:, 1]
        friction = torch.where(draws[:, 0] < low_surface_probability, low, coefficients[env_ids, other[0], 0])
        coefficients[env_ids[:, None], other[None, :], 0] = friction[:, None]


@requires_model_fields("actuator_gainprm", "actuator_biasprm")
def randomize_pd(env, env_ids, gain_range=DR.current_gain_scale, damping_range=DR.current_damping_scale):
    """Apply upstream relative gain uncertainty to the measured Revo PD model."""
    aids = env.scene["robot"].actuators[0].global_ctrl_ids.long()
    model = env.sim.model
    gain = env.sim.get_default_field("actuator_gainprm")[aids, 0]
    damping = -env.sim.get_default_field("actuator_biasprm")[aids, 2]
    scales = torch.rand(len(env_ids), 2, device=env.device)
    scales[:, 0] = gain_range[0] + (gain_range[1] - gain_range[0]) * scales[:, 0]
    scales[:, 1] = damping_range[0] + (damping_range[1] - damping_range[0]) * scales[:, 1]
    kp = scales[:, :1] * gain
    kd = scales[:, 1:] * damping
    model.actuator_gainprm[env_ids[:, None], aids, 0] = kp
    model.actuator_biasprm[env_ids[:, None], aids, 1] = -kp
    model.actuator_biasprm[env_ids[:, None], aids, 2] = -kd
    if not hasattr(env, "revo_pd_scales"):
        env.revo_pd_scales = torch.ones(env.num_envs, 2, device=env.device)
    env.revo_pd_scales[env_ids] = scales


def configure_relay_nominal_plant(cfg):
    """Use the nominal native relay teacher's lag and contact coefficients."""
    retained = {"dr_action_delay", "dr_split_contact_friction"}
    for name in tuple(cfg.events):
        if name.startswith("dr_") and name not in retained:
            del cfg.events[name]
    cfg.events["dr_action_delay"].params["lag_range"] = (5, 5)
    cfg.events["dr_split_contact_friction"].params.update(
        pad_range=(.9, .9), other_range=(.55, .55))


@requires_model_fields("geom_pos")
def randomize_fingertip_pad_positions(env, env_ids, offset_m):
    """Translate each pad's convex parts together in the distal link frame."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if not hasattr(env, "fingertip_pad_offsets_m"):
        binding = BINDINGS["tip_geom_to_site"]
        sites = sorted(set(binding.values()))
        model = env.sim.mj_model
        env._fingertip_pad_geom_ids = torch.tensor(
            [model.geom(f"robot/{name}").id for name in binding], device=env.device)
        env._fingertip_pad_site_ids = torch.tensor(
            [sites.index(site) for site in binding.values()], device=env.device)
        env._fingertip_pad_rng = torch.Generator(device=env.device).manual_seed(env.cfg.seed + 97171)
        env.fingertip_pad_sites = tuple(sites)
        env.fingertip_pad_offsets_m = torch.zeros(env.num_envs, len(sites), 3, device=env.device)
    offsets = torch.rand(len(env_ids), len(env.fingertip_pad_sites), 3, device=env.device,
                         generator=env._fingertip_pad_rng)
    offsets = (2 * offsets - 1) * offset_m
    env.fingertip_pad_offsets_m[env_ids] = offsets
    ids = env._fingertip_pad_geom_ids
    nominal = env.sim.get_default_field("geom_pos")[ids]
    env.sim.model.geom_pos[env_ids[:, None], ids] = nominal + offsets[:, env._fingertip_pad_site_ids]


def configure_fingertip_pad_offsets(cfg, offset_mm):
    if not 0 <= offset_mm < math.inf:
        raise ValueError("Fingertip pad offsets must be finite and nonnegative.")
    if offset_mm:
        cfg.events["dr_fingertip_pad_positions"] = EventTermCfg(
            func=randomize_fingertip_pad_positions, mode="reset", params={"offset_m": offset_mm / 1000})


def _sample_joint_zero_bias(env, env_ids, bias_range, asset_cfg, scale_attr):
    from mjlab.envs.mdp.dr.joint import encoder_bias

    scale = getattr(env, scale_attr, getattr(env, "_joint_zero_bias_scale", 1.))
    anchor_mask = getattr(env, "_zero_bias_anchor_mask", None)
    full_mask = getattr(env, "_zero_bias_full_anchor_mask", None)
    if full_mask is not None and scale < 1.:
        encoder_bias(env, env_ids, bias_range, asset_cfg)
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        multiplier = torch.where(full_mask[env_ids], 1., scale)
        if anchor_mask is not None:
            multiplier.masked_fill_(anchor_mask[env_ids], min(scale, env._zero_bias_anchor_scale))
    else:
        encoder_bias(env, env_ids, tuple(scale * bound for bound in bias_range), asset_cfg)
        if anchor_mask is None or scale <= env._zero_bias_anchor_scale:
            return
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        multiplier = torch.where(anchor_mask[env_ids], env._zero_bias_anchor_scale / scale, 1.)
    asset = env.scene[asset_cfg.name]
    joint_ids = torch.arange(asset.num_joints, device=env.device)[asset_cfg.joint_ids]
    asset.data.encoder_bias[env_ids[:, None], joint_ids] *= multiplier[:, None]


def configure_joint_zero_bias(cfg, bound_deg, thumb_bound_deg):
    """Keep independent encoder offsets fixed for the duration of each episode."""
    from mjlab.managers import SceneEntityCfg

    if not all(math.isfinite(x) and x >= 0 for x in (bound_deg, thumb_bound_deg)):
        raise ValueError("Encoder zero-bias bounds must be finite and nonnegative")
    if not (bound_deg or thumb_bound_deg):
        return
    bounds = {
        "dr_finger_zero": ("left_(index|middle|ring|little)_.*_joint", bound_deg, "_joint_zero_bias_scale"),
        "dr_thumb_zero": ("left_thumb_.*_joint", thumb_bound_deg, "_thumb_zero_bias_scale"),
    }
    terms = {}
    for name, (joints, bound, scale_attr) in bounds.items():
        if bound:
            limit = math.radians(bound)
            terms[name] = EventTermCfg(
                func=_sample_joint_zero_bias, mode="reset",
                params=dict(bias_range=(-limit, limit), scale_attr=scale_attr,
                            asset_cfg=SceneEntityCfg("robot", joint_names=(joints,))),
            )
    # The reset places the initial command in the biased encoder frame.
    cfg.events = {**terms, **cfg.events}


def validate_hardware_calibration(profile):
    """Validate a hardware-calibration profile covering all 21 ordered joints."""
    if not isinstance(profile, dict):
        raise ValueError("Hardware calibration profile must be a dict")
    joints = profile.get("joints")
    if not isinstance(joints, dict) or set(joints) != set(JOINTS):
        raise ValueError("Hardware calibration profile must define entries for all 21 JOINTS")
    for name in JOINTS:
        entry = joints[name]
        if not isinstance(entry, dict):
            raise ValueError(f"Hardware calibration entry for {name} must be a dict")
        offset = entry.get("offset_deg")
        rmse = entry.get("rmse_deg")
        jitter = entry.get("jitter_deg")
        fw_limits = entry.get("fw_limits_deg")
        if offset is None or not math.isfinite(offset):
            raise ValueError(f"Non-finite calibration offset_deg for {name}")
        if rmse is None or not math.isfinite(rmse) or rmse < 0:
            raise ValueError(f"Invalid calibration rmse_deg for {name}: {rmse!r}")
        if jitter is None or not math.isfinite(jitter) or jitter < 0:
            raise ValueError(f"Invalid calibration jitter_deg for {name}: {jitter!r}")
        if "bias_range_deg" in entry and entry["bias_range_deg"] is not None:
            br = entry["bias_range_deg"]
            if (not isinstance(br, (list, tuple)) or len(br) != 2
                    or not all(math.isfinite(v) for v in br)
                    or not (br[0] <= offset <= br[1]) or br[0] >= br[1]):
                raise ValueError(f"Invalid calibration bias_range_deg for {name}: {br!r}")
        if (not isinstance(fw_limits, (list, tuple)) or len(fw_limits) != 2
                or not all(math.isfinite(v) for v in fw_limits) or fw_limits[0] >= fw_limits[1]):
            raise ValueError(f"Invalid calibration fw_limits_deg for {name}: {fw_limits!r}")
    return profile


def apply_calibration_jitter_margin(profile, jitter_margin_deg):
    """Return a copy of a validated calibration profile with recomputed per-joint jitter."""
    validate_hardware_calibration(profile)
    if not math.isfinite(jitter_margin_deg) or jitter_margin_deg < 0:
        raise ValueError(f"Calibration bias margin must be finite and nonnegative: {jitter_margin_deg!r}")
    margin = float(jitter_margin_deg)
    updated_joints = {}
    for name in JOINTS:
        orig = profile["joints"][name]
        entry = {
            **orig,
            "jitter_deg": float(orig["rmse_deg"]) + margin,
            "fw_limits_deg": list(orig["fw_limits_deg"]),
        }
        if "raw_min_deg" in orig and "raw_max_deg" in orig:
            raw_lo = float(orig["raw_min_deg"])
            raw_hi = float(orig["raw_max_deg"])
            off = float(orig["offset_deg"])
            entry["bias_range_deg"] = [raw_lo - margin, raw_hi + margin]
            entry["jitter_deg"] = max(raw_hi - off, off - raw_lo) + margin
        elif "bias_range_deg" in orig and orig["bias_range_deg"] is not None:
            old_margin = float(profile.get("jitter_margin_deg", 0.0))
            raw_lo = float(orig["bias_range_deg"][0]) + old_margin
            raw_hi = float(orig["bias_range_deg"][1]) - old_margin
            off = float(orig["offset_deg"])
            entry["bias_range_deg"] = [raw_lo - margin, raw_hi + margin]
            entry["jitter_deg"] = max(raw_hi - off, off - raw_lo) + margin
        updated_joints[name] = entry
    return {
        **profile,
        "jitter_margin_deg": margin,
        "joints": updated_joints,
    }


def load_hardware_calibration(path, *, jitter_margin_deg=0.5, multiboot_path=None):
    """Load calibration_report.json into a pure-primitive profile keyed by JOINTS."""
    if not math.isfinite(jitter_margin_deg) or jitter_margin_deg < 0:
        raise ValueError(f"Calibration bias margin must be finite and nonnegative: {jitter_margin_deg!r}")
    resolved = Path(path).resolve()
    raw = resolved.read_bytes()
    doc = json.loads(raw)
    joint_fits = doc["joint_fits"]
    limit_comparison = doc["limit_comparison"]
    margin = float(jitter_margin_deg)

    mb_doc = None
    mb_sha = None
    mb_resolved = None
    if multiboot_path is not None:
        mb_resolved = Path(multiboot_path).resolve()
        mb_raw = mb_resolved.read_bytes()
        mb_sha = sha256(mb_raw).hexdigest()
        mb_doc = json.loads(mb_raw)
        if str(mb_doc.get("device_serial", "")) != str(doc.get("device_serial", "")):
            raise ValueError(
                f"Multiboot serial {mb_doc.get('device_serial')!r} != report serial {doc.get('device_serial')!r}"
            )
        if "by_model_joint" not in mb_doc:
            raise ValueError(f"Multiboot stats {mb_resolved} missing 'by_model_joint'")

    joints = {}
    for name in JOINTS:
        if name not in joint_fits or name not in limit_comparison:
            raise ValueError(f"Calibration file {resolved} is missing joint {name!r}")
        fit = joint_fits[name]
        if fit.get("sign", 1) != 1:
            raise ValueError(f"Unsupported calibration sign for {name}: {fit.get('sign')!r}")
        fw_limits = limit_comparison[name]["fw_limits_deg"]
        offset = float(fit["offset_deg"])
        rmse = float(fit["rmse_deg"])
        entry = {
            "offset_deg": offset,
            "rmse_deg": rmse,
            "jitter_deg": rmse + margin,
            "fw_limits_deg": [float(fw_limits[0]), float(fw_limits[1])],
        }
        if mb_doc is not None:
            by_j = mb_doc["by_model_joint"]
            if name not in by_j:
                raise ValueError(f"Multiboot file {mb_resolved} missing joint {name!r}")
            ms = by_j[name]
            if abs(float(ms["mean_deg"]) - offset) > 0.02:
                raise ValueError(
                    f"Multiboot mean {ms['mean_deg']} differs from calibration offset {offset} for {name}"
                )
            raw_lo = min(float(ms["min_deg"]), offset)
            raw_hi = max(float(ms["max_deg"]), offset)
            entry["raw_min_deg"] = raw_lo
            entry["raw_max_deg"] = raw_hi
            entry["bias_range_deg"] = [raw_lo - margin, raw_hi + margin]
            entry["jitter_deg"] = max(raw_hi - offset, offset - raw_lo) + margin
        joints[name] = entry
    profile = {
        "schema_version": int(doc.get("schema_version", 1)),
        "device_serial": str(doc.get("device_serial", "")),
        "firmware_version": str(doc.get("firmware_version", "")),
        "source_path": str(resolved),
        "source_sha256": sha256(raw).hexdigest(),
        "jitter_margin_deg": margin,
        "joints": joints,
    }
    if mb_resolved is not None:
        profile["multiboot_source_path"] = str(mb_resolved)
        profile["multiboot_source_sha256"] = mb_sha
    return validate_hardware_calibration(profile)


def _sample_calibrated_zero_bias(env, env_ids, offset_rad, jitter_rad, ramp_offset_mean, asset_cfg,
                                 bias_lo_rad=None, bias_hi_rad=None):
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    else:
        env_ids = env_ids.to(device=env.device, dtype=torch.long)
    joint_ids = asset_cfg.joint_ids
    if isinstance(joint_ids, slice):
        joint_ids_tensor = torch.arange(asset.num_joints, device=env.device, dtype=torch.long)
    else:
        joint_ids_tensor = torch.as_tensor(joint_ids, device=env.device, dtype=torch.long)
    if tuple(asset.joint_names[i] for i in joint_ids_tensor.tolist()) != JOINTS:
        raise ValueError("Calibrated encoder_bias joint order mismatch against JOINTS")
    scale = float(getattr(env, "_joint_zero_bias_scale", 1.0))
    dtype = asset.data.encoder_bias.dtype
    offset = asset.data.encoder_bias.new_tensor(offset_rad)
    mean_scale = scale if ramp_offset_mean else 1.0
    if bias_lo_rad is not None and bias_hi_rad is not None:
        lo = asset.data.encoder_bias.new_tensor(bias_lo_rad)
        hi = asset.data.encoder_bias.new_tensor(bias_hi_rad)
        u = torch.rand((len(env_ids), len(joint_ids_tensor)), device=env.device, dtype=dtype)
        full = lo[None, :] + (hi - lo)[None, :] * u
        samples = mean_scale * offset[None, :] + scale * (full - offset[None, :])
    else:
        jitter = asset.data.encoder_bias.new_tensor(jitter_rad)
        unit = torch.rand((len(env_ids), len(joint_ids_tensor)), device=env.device, dtype=dtype) * 2.0 - 1.0
        samples = mean_scale * offset[None, :] + (scale * jitter)[None, :] * unit
    asset.data.encoder_bias[env_ids[:, None], joint_ids_tensor[None, :]] = samples


def configure_calibrated_zero_bias(cfg, calibration, *, ramp_offset_mean=False):
    """Apply measured per-joint SDK zero offsets plus repeatability jitter on reset."""
    from mjlab.managers import SceneEntityCfg

    validate_hardware_calibration(calibration)
    offset_rad = tuple(math.radians(calibration["joints"][n]["offset_deg"]) for n in JOINTS)
    jitter_rad = tuple(math.radians(calibration["joints"][n]["jitter_deg"]) for n in JOINTS)
    has_asym = any("bias_range_deg" in calibration["joints"][n] and calibration["joints"][n]["bias_range_deg"] is not None
                   for n in JOINTS)
    params = dict(
        offset_rad=offset_rad,
        jitter_rad=jitter_rad,
        ramp_offset_mean=bool(ramp_offset_mean),
        asset_cfg=SceneEntityCfg("robot", joint_names=JOINTS, preserve_order=True),
    )
    if has_asym:
        lo_list, hi_list = [], []
        for n in JOINTS:
            entry = calibration["joints"][n]
            if entry.get("bias_range_deg") is not None:
                lo_list.append(math.radians(entry["bias_range_deg"][0]))
                hi_list.append(math.radians(entry["bias_range_deg"][1]))
            else:
                off = math.radians(entry["offset_deg"])
                jit = math.radians(entry["jitter_deg"])
                lo_list.append(off - jit)
                hi_list.append(off + jit)
        params["bias_lo_rad"] = tuple(lo_list)
        params["bias_hi_rad"] = tuple(hi_list)
    term = EventTermCfg(
        func=_sample_calibrated_zero_bias,
        mode="reset",
        params=params,
    )
    # Run before reset events so initial encoder targets sit in the calibrated SDK frame.
    cfg.events = {"dr_calibrated_zero": term, **cfg.events}


def configure_fixed_cube_mass(cfg, mass_g, *, scale_inertia=True):
    """Fix the cube mass while preserving the reset random draws."""
    if not 0. < mass_g < math.inf:
        raise ValueError("Expected a positive and finite cube mass in grams")
    event = cfg.events["dr_cube_mass"]
    sample_mass = event.func
    mass_kg = mass_g / 1000.
    fields = ("body_mass", "body_inertia") if scale_inertia else ("body_mass",)

    @requires_model_fields(*fields, recompute=RecomputeLevel.set_const)
    def reset_cube_mass(env, env_ids, **params):
        sample_mass(env, env_ids, **params)
        nominal = env.sim.mj_model
        model = env.sim.model
        cube_id = nominal.body("cube/cube").id
        worlds = slice(None) if env_ids is None else env_ids
        model.body_mass[worlds, cube_id] = mass_kg
        if scale_inertia:
            inertia = nominal.body_inertia[cube_id] * (mass_kg / nominal.body_mass[cube_id])
            model.body_inertia[worlds, cube_id] = model.body_inertia.new_tensor(inertia)

    event.func = reset_cube_mass


@requires_model_fields("geom_size", "geom_rbound", "geom_aabb")
def _randomize_measured_cube_edge(env, env_ids, edge_mm):
    from mjlab.utils.lab_api.math import matrix_from_quat

    cube = env.scene["cube"]
    geom = env.sim.mj_model.geom("cube/cube_geom").id
    geom_ids = torch.as_tensor([geom], dtype=torch.long, device=env.device)
    size = env.sim.model.geom_size
    nominal_half = env.sim.get_default_field("geom_size")[geom, 0]
    previous_half = size[env_ids, geom, 0]
    half_size = nominal_half + (torch.rand(len(env_ids), device=env.device) * 2 - 1) * edge_mm / 2000.
    free_joint = cube.indexing.free_joint_q_adr
    pose = env.sim.data.qpos[env_ids[:, None], free_joint]
    height_per_half_size = matrix_from_quat(pose[:, 3:])[:, 2, :].abs().sum(-1)
    pose[:, 2] += (half_size - previous_half) * height_per_half_size
    size[env_ids, geom] = half_size[:, None].expand(-1, 3)
    _recompute_geom_bounds(env, env_ids, geom_ids)
    cube.write_root_link_pose_to_sim(pose, env_ids=env_ids)


@requires_model_fields("actuator_forcerange")
def _randomize_actuator_torque_cap(env, env_ids, scale_range):
    aids = env.scene["robot"].actuators[0].global_ctrl_ids.long()
    nominal = env.sim.get_default_field("actuator_forcerange")[aids]
    low, high = scale_range
    scale = low + (high - low) * torch.rand(len(env_ids), device=env.device)
    env.sim.model.actuator_forcerange[env_ids[:, None], aids] = nominal * scale[:, None, None]
    if not hasattr(env, "revo_torque_scale"):
        env.revo_torque_scale = scale.new_ones(env.num_envs)
    env.revo_torque_scale[env_ids] = scale


@requires_model_fields("dof_frictionloss")
def _randomize_pure_yaw_joint_friction(env, env_ids, **params):
    mdp.randomize_dof_frictionloss(env, env_ids, **params)
    env._pure_yaw_joint_friction = True


def apply_pure_yaw_dr(cfg, options, *, cube_mass_g=None, cube_side_mm=None):
    """Override selected reset events while leaving the seed plant and other DR intact."""
    if not options:
        return
    events = cfg.events
    friction = events["dr_split_contact_friction"].params
    pd = events["dr_revo_pd"].params
    for key, params, dest in (
        ("dr_pad_friction", friction, "pad_range"),
        ("dr_cube_friction", friction, "other_range"),
        ("dr_kp_scale", pd, "gain_range"),
        ("dr_kd_scale", pd, "damping_range"),
        ("dr_joint_friction_scale", events["dr_motor_friction"].params, "ranges"),
        ("dr_joint_damping_scale", events["dr_motor_damping"].params, "ranges"),
    ):
        if key in options:
            params[dest] = options[key]
    if "dr_joint_friction_scale" in options:
        events["dr_motor_friction"].func = _randomize_pure_yaw_joint_friction

    reset = events["reset_from_grasp_cache"].params
    placement = {key: options[flag] for key, flag in (("cube_xy_mm", "dr_reset_xy_mm"),
                 ("cube_z_mm", "dr_reset_z_mm"), ("cube_yaw_deg", "dr_reset_yaw_deg")) if flag in options}
    if placement:
        if "pose_range" in reset:
            ranges = reset["pose_range"]
            for key, axes, unit in (("cube_xy_mm", ("x", "y"), .001), ("cube_z_mm", ("z",), .001),
                                    ("cube_yaw_deg", ("yaw",), math.pi / 180.)):
                if key in placement:
                    bound = unit * placement[key]
                    ranges.update({axis: (-bound, bound) for axis in axes})
        else:
            reset["bounds"].update(placement)
            reset["legacy_jitter"] = False
            if not reset["randomization_scale"]:
                reset["randomization_scale"] = 1.

    edge = options.get("dr_cube_size_mm")
    mass_fraction = options.get("dr_cube_mass_fraction")
    if edge is not None:
        if cube_side_mm is None or not 0 <= edge < cube_side_mm:
            raise ValueError("Cube edge randomization requires --cube-side-mm and a smaller variation.")
        if "scale_list" in reset:
            reset.update(scale_list=(1.,), scale_jitter=0.)
        events["dr_measured_cube_edge"] = EventTermCfg(
            func=_randomize_measured_cube_edge, mode="reset", params={"edge_mm": edge})
    if mass_fraction is not None or edge is not None:
        if mass_fraction is not None and (cube_mass_g is None or not 0 < cube_mass_g < math.inf):
            raise ValueError("Cube mass randomization requires a positive --cube-mass-g.")
        fields_to_expand = ("body_mass", "body_inertia") if mass_fraction is not None else ("body_inertia",)
        recompute = RecomputeLevel.set_const if mass_fraction is not None else RecomputeLevel.set_const_0

        @requires_model_fields(*fields_to_expand, recompute=recompute)
        def sample_mass_inertia(env, env_ids):
            native, model = env.sim.mj_model, env.sim.model
            body, geom = native.body("cube/cube").id, native.geom("cube/cube_geom").id
            nominal_mass = native.body_mass[body]
            if mass_fraction is not None:
                factor = 1. + (torch.rand(len(env_ids), device=env.device) * 2 - 1) * mass_fraction
                masses = (cube_mass_g / 1000.) * factor
                model.body_mass[env_ids, body] = masses
            else:
                masses = model.body_mass[env_ids, body]
            ratio = masses / nominal_mass
            if edge is not None:
                ratio = ratio * (model.geom_size[env_ids, geom, 0] / native.geom_size[geom, 0]).square()
            nominal = env.sim.get_default_field("body_inertia")[body]
            model.body_inertia[env_ids, body] = ratio[:, None] * nominal

        if mass_fraction is not None:
            del events["dr_cube_mass"]
        events["dr_measured_cube_mass_inertia"] = EventTermCfg(func=sample_mass_inertia, mode="reset")
    if "dr_torque_scale" in options:
        events["dr_revo_torque_cap"] = EventTermCfg(
            func=_randomize_actuator_torque_cap, mode="reset",
            params={"scale_range": options["dr_torque_scale"]},
        )


def context_full(env):
    values, names = record.context_full(env)
    robot = env.scene["robot"]
    actuator = robot.actuators[0]
    lag = actuator.lag_substeps[:, None].float()
    names.extend(("lag_substeps", "revo.kp_scale", "revo.kd_scale"))
    columns = [values, lag, env.revo_pd_scales]
    if hasattr(env, "revo_torque_scale"):
        names.append("revo.torque_scale")
        columns.append(env.revo_torque_scale[:, None])
    if getattr(env, "_pure_yaw_joint_friction", False):
        dofs = robot.indexing.joint_v_adr[actuator.target_ids]
        names.extend(f"revo.joint_frictionloss[{name}]" for name in actuator.target_names)
        columns.append(env.sim.model.dof_frictionloss[:, dofs])
    return torch.cat(columns, dim=-1), names


def read_plant(env):
    robot = env.scene["robot"]
    aids = robot.actuators[0].global_ctrl_ids.long()
    model = env.sim.model
    kp = model.actuator_gainprm[:, aids, 0]
    kd = -model.actuator_biasprm[:, aids, 2]
    limit = model.actuator_forcerange[:, aids, 1].expand_as(kp)
    return torch.cat((kp, kd, limit, torch.ones_like(kp)), dim=-1)


def make_config(num_envs, seed, out, *, joint_limit_mode="original", joint_limit_reserve_deg=0.0,
                joint_command_inset_deg=0.0, actuator_torque_scale=1.0, thumb_mcp_command_max_deg=None,
                j4_command_min_deg=None, middle_mpr_command_max_deg=None, randomize_cube_size=True,
                transfer_dynamics=None, pace_validation_plant=None, actuator_torque_overrides=None,
                fixed_cube_side_mm=None, thumb_mcp_tracking_error_deg=0., pure_yaw_dr=None,
                hardware_calibration=None):
    if fixed_cube_side_mm is not None and (
        randomize_cube_size or not 0. < fixed_cube_side_mm < math.inf
    ):
        raise ValueError("A fixed cube side length requires positive millimeters and disabled size randomization.")
    cube_half_size = CUBE_HALF_SIZE if fixed_cube_side_mm is None else fixed_cube_side_mm / 2000.
    if joint_limit_mode not in JOINT_LIMIT_MODES:
        raise ValueError(f"Unknown joint limit mode: {joint_limit_mode!r}")
    if not math.isfinite(joint_limit_reserve_deg) or joint_limit_reserve_deg < 0:
        raise ValueError("Joint limit reserve must be finite and nonnegative")
    if joint_limit_reserve_deg and joint_limit_mode == "original":
        raise ValueError("Joint limit reserve requires an explicit range profile")
    if not math.isfinite(joint_command_inset_deg) or joint_command_inset_deg < 0:
        raise ValueError("The command inset must be finite and nonnegative")
    if joint_command_inset_deg and joint_limit_mode != "j4-corrected":
        raise ValueError("The command inset requires the J4-corrected range profile")
    if not 0 < actuator_torque_scale <= 1:
        raise ValueError("The actuator torque scale must be in (0, 1]")
    if not 0. <= thumb_mcp_tracking_error_deg < math.inf:
        raise ValueError("Thumb MCP tracking error must be finite and nonnegative")
    torque_overrides = dict(actuator_torque_overrides or {})
    if any(name not in MODEL_TORQUE_CAPS_NM or not 0 < scale <= actuator_torque_scale
           for name, scale in torque_overrides.items()):
        raise ValueError("Joint torque overrides must be positive and within the global cap.")
    extra_bounds = (thumb_mcp_command_max_deg, j4_command_min_deg, middle_mpr_command_max_deg)
    for cap in extra_bounds:
        if cap is not None and (not math.isfinite(cap) or joint_limit_mode != "j4-corrected"):
            raise ValueError("Additional command bounds must be finite and require the J4-corrected range profile")
    command_inset = math.radians(joint_command_inset_deg)
    profile = TRANSFER_DYNAMICS[transfer_dynamics] if transfer_dynamics is not None else None
    lag = DR.lag if profile is None else profile["lag"]
    if pure_yaw_dr:
        lag = pure_yaw_dr.get("dr_delay_steps", lag)
    if pace_validation_plant is not None and (
        set(pace_validation_plant) != set(JOINTS) or any(
            set(values) != set(PACE_VALIDATION_FIELDS)
            or any(not math.isfinite(v) or v < 0 for v in values.values())
            or values["kp"] <= 0
            for values in pace_validation_plant.values()
        )
    ):
        raise ValueError("Expected a finite fitted plant for all 21 ordered joints")
    cache = out / "grasp_cache.npz"
    build_grasp_cache(cache, cube_half_size)
    with np.load(cache, allow_pickle=False) as built_cache:
        if not np.any(np.isclose(built_cache["cube_size"], cube_half_size, atol=1e-9)):
            raise ValueError(f"Generated grasp cache has no exact {2 * cube_half_size * 1000:g} mm anchor")
    mount = read_mount_contract()["hand_base_world"]
    position = tuple(np.asarray(mount["position_m"]) + (0.0, 0.0, WORLD_LIFT))

    def limited_robot_spec():
        spec = robot_spec()
        actuators = {a.target: a for a in spec.actuators}
        if pace_validation_plant is not None:
            for name, values in pace_validation_plant.items():
                joint, actuator = spec.joint(name), actuators[name]
                joint.armature = values["armature"]
                joint.frictionloss = values["friction"]
                joint.damping[:] = (values["viscous_damping"], 0.0, 0.0)
                actuator.gainprm[0] = values["kp"]
                actuator.biasprm[1] = -values["kp"]
                actuator.biasprm[2] = -values["kd"]
        if actuator_torque_scale < 1 or torque_overrides:
            for name, nominal_cap in MODEL_TORQUE_CAPS_NM.items():
                scale = torque_overrides.get(name, actuator_torque_scale)
                if scale < 1:
                    cap = nominal_cap * scale
                    actuators[name].forcerange[:] = -cap, cap
        if joint_limit_mode != "original":
            for name in JOINTS if joint_limit_mode == "inset5" else (J4_MODEL_JOINT,):
                joint = spec.joint(name)
                lower, upper = joint.range
                if joint_limit_mode == "j4-corrected":
                    lower, upper = np.deg2rad((-20., 25.))
                else:
                    if name == J4_MODEL_JOINT:
                        lower, upper = np.deg2rad((-25., 20.))
                    inset = math.radians(5 + joint_limit_reserve_deg)
                    lower += inset
                    upper -= inset
                if not lower < Q_RESET[name] < upper:
                    raise ValueError(f"v9 reset pose is outside the requested range for {name}")
                joint.range[:] = lower, upper
        if joint_limit_mode == "j4-corrected" and joint_limit_reserve_deg:
            # Activate the existing native limit before reaching its original range.
            # Keep the actor's command range and the nominal joint endpoints unchanged.
            for name in JOINTS:
                joint = spec.joint(name)
                margin = math.radians(joint_limit_reserve_deg)
                lower, upper = joint.range
                if not lower + margin < Q_RESET[name] < upper - margin:
                    raise ValueError(f"The requested joint margin intersects the reset pose for {name}")
                joint.margin = max(joint.margin, margin)
        return spec

    spec_for_limits = None
    command_limits = None
    if command_inset or any(cap is not None for cap in extra_bounds):
        spec_for_limits = limited_robot_spec()
        command_limits = {}
        for name in JOINTS:
            lower, upper = spec_for_limits.joint(name).range
            lower += command_inset
            upper -= command_inset
            if name == THUMB_MCP_JOINT and thumb_mcp_command_max_deg is not None:
                upper = min(upper, math.radians(thumb_mcp_command_max_deg))
            if name == J4_MODEL_JOINT and j4_command_min_deg is not None:
                lower = max(lower, math.radians(j4_command_min_deg))
            if name == MIDDLE_MPR_JOINT and middle_mpr_command_max_deg is not None:
                upper = min(upper, math.radians(middle_mpr_command_max_deg))
            if not lower < Q_RESET[name] < upper:
                raise ValueError(f"The command limits exclude the reset pose for {name}")
            command_limits[name] = (float(lower), float(upper))

    encoder_limits = None
    if hardware_calibration is not None:
        validate_hardware_calibration(hardware_calibration)
        if spec_for_limits is None:
            spec_for_limits = limited_robot_spec()
        encoder_limits = {}
        for name in JOINTS:
            if command_limits is not None:
                phys_lo, phys_hi = command_limits[name]
            else:
                phys_lo, phys_hi = (float(v) for v in spec_for_limits.joint(name).range)
            entry = hardware_calibration["joints"][name]
            offset = math.radians(entry["offset_deg"])
            fw_lo = math.radians(entry["fw_limits_deg"][0])
            fw_hi = math.radians(entry["fw_limits_deg"][1])
            enc_lo = max(fw_lo, phys_lo + offset)
            enc_hi = min(fw_hi, phys_hi + offset)
            q_sdk = Q_RESET[name] + offset
            if not enc_lo < q_sdk < enc_hi:
                raise ValueError(
                    f"Calibrated encoder limits [{math.degrees(enc_lo):.2f}, {math.degrees(enc_hi):.2f}] deg "
                    f"exclude reset SDK pose {math.degrees(q_sdk):.2f} deg for {name}"
                )
            encoder_limits[name] = (float(enc_lo), float(enc_hi))

    def robot_cfg():
        return FixedEntityCfg(
            spec_fn=limited_robot_spec,
            init_state=EntityCfg.InitialStateCfg(pos=position, rot=tuple(mount["quaternion_wxyz"])),
            articulation=EntityArticulationInfoCfg(actuators=(RevoPositionActuatorCfg(
                target_names_expr=JOINTS, command_field="position",
                delay_min_lag=lag[0], delay_max_lag=lag[1],
                thumb_mcp_tracking_error_deg=thumb_mcp_tracking_error_deg,
                thumb_mcp_lead_rad=.085 if profile is None else profile["thumb_lead"],
                tracking_seed=seed + 83449,
                enforce_joint_limits=joint_limit_mode != "original", command_limits=command_limits),)),
        )

    cfg = make_hand_cube_embodiment_env_cfg(
        robot_cfg_fn=robot_cfg,
        grasp_init_joint_pos=Q_RESET,
        cube_spawn_pos=(0.1845, 0.065, 0.08 + WORLD_LIFT),
        grasp_cache_file=str(cache.resolve()),
        cube_half_size=cube_half_size,
        palm_body_name=PALM,
        palm_center_geom_expr=f"{PALM}_collision_.*",
        fingertip_geom_expr="left_.*_DIP_Link_collision_.*",
        negate_yaw_rate=True,
        sim2real=MEASURED_PLANT_2026_10,
        max_command_lead=LEAP_DRIVER_LEAD_CLAMP,
    )
    cfg.scene.num_envs = num_envs
    cfg.scene.entities["cube"].spec_fn = lambda: cube_spec(cube_half_size)
    cfg.scene.terrain = None
    cfg.scene.spec_fn = configure_scene
    cfg.commands.clear()  # Upstream's debug-only command uses an older mjlab callback signature.
    cfg.seed = seed
    cfg.actions["joint_pos"].interpolate_decimation = False
    if command_limits is not None:
        cfg.actions["joint_pos"].target_limit_overrides = command_limits
    cfg.events.pop("reset_base")  # The cradle and hand are fixed, without a mocap joint.
    cfg.events["dr_action_delay"].params["lag_range"] = lag
    cfg.events.pop("dr_effort_limits")
    cfg.events.pop("dr_robot_pd_gains")
    cfg.events["reset_from_grasp_cache"].func = reset_from_grasp_cache
    if not randomize_cube_size:
        cfg.events["reset_from_grasp_cache"].params.update(scale_list=(1.0,), scale_jitter=0.0)
    cfg.events["dr_revo_pd"] = EventTermCfg(func=randomize_pd, mode="reset")
    cfg.events["dr_split_contact_friction"].func = split_contact_friction
    cfg.events["dr_motor_damping"].params["ranges"] = DR.damping_scale
    cfg.events["dr_motor_friction"].params["ranges"] = DR.dry_friction_scale
    if profile is not None:
        action = cfg.actions["joint_pos"]
        action.delta_min, action.delta_max = -profile["delta"], profile["delta"]
        action.max_command_lead = .11
        action.max_command_lead_overrides = {THUMB_MCP_JOINT: profile["thumb_lead"]}
        cfg.events["dr_revo_pd"].params.update(gain_range=profile["kp"], damping_range=profile["kd"])
        cfg.events["dr_motor_friction"].params["ranges"] = profile["friction"]
    if encoder_limits is not None:
        configure_encoder_frame_lead(cfg, encoder_limits=encoder_limits)
    cfg.events["dr_reflected_inertia"].params.update(operation="scale", ranges=DR.armature_scale)
    mj = cfg.sim.mujoco
    # Revo's convex contacts can hit the LEAP iteration caps at the same step size.
    mj.iterations = 30
    mj.ls_iterations = 100
    cfg.sim.mujoco = PolygonNormalMujocoCfg(**{f.name: getattr(mj, f.name) for f in fields(mj) if f.init})
    cfg.sim.nconmax = 256
    cfg.sim.njmax = 2000
    cfg.sim.graph_conditional = False
    cfg.sim.nan_guard.output_dir = str(out / "nan_dumps")
    return cfg
