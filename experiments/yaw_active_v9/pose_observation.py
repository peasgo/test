"""Simulated camera observations for the Revo3 cube-rotation actor."""

import math

import torch
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply_inverse,
    quat_conjugate,
    quat_from_euler_xyz,
    quat_mul,
)


FEATURES = (
    "palm_frame_x / 0.05 m", "palm_frame_y / 0.05 m", "palm_frame_z / 0.05 m",
    "rotation_x_axis_x", "rotation_x_axis_y", "rotation_x_axis_z",
    "rotation_y_axis_x", "rotation_y_axis_y", "rotation_y_axis_z",
    "detection_available", "age / 0.25 s",
)
YAW_RATE_FEATURES = ("camera_clockwise_yaw_rad_s", "camera_yaw_rate_available")
ROLL_PITCH_RATE_FEATURES = ("camera_world_roll_rate_rad_s", "camera_world_pitch_rate_rad_s")


def camera_profile(position_bias_mm=0., rotation_bias_deg=0.):
    return dict(version=1, features=list(FEATURES), position_std_m=.0015, rotation_std_deg=2.,
                minimum_delay_steps=1, maximum_delay_steps=2, loss_probability=.065,
                recovery_probability=.42, expiry_s=.25,
                position_bias_mm=position_bias_mm, rotation_bias_deg=rotation_bias_deg)


class PoseHistory:
    """The actor reads recent pose packets, oldest to newest."""

    def __init__(self, template, frames):
        self.empty = template.new_zeros((len(template), frames, len(FEATURES)))
        self.empty[..., -1] = 1.
        self.history = self.empty

    def push(self, packet, done=None):
        if done is not None:
            self.history = torch.where(done.reshape(-1, 1, 1).bool(), self.empty, self.history)
        self.history = torch.cat((self.history[:, 1:], packet[:, None]), dim=1)
        return self.history.flatten(1)

    def observation(self):
        return self.history.flatten(1)


class CameraYawRate:
    """Fit a causal heading slope from distinct, delayed camera packets."""

    def __init__(self, camera, window_s, track_roll_pitch=False):
        like = camera.layout.base_q
        self.dt = camera.dt
        self.expiry = camera.max_age
        if not math.isfinite(window_s) or window_s < 3. * self.dt:
            raise ValueError("Camera yaw-rate fitting requires at least three control intervals")
        self.window = round(window_s / self.dt)
        self.palm_up = quat_apply_inverse(camera.layout.base_q, like.new_tensor([0., 0., 1.]).expand(len(like), 3))
        self.capture = torch.full((len(like),), -1, dtype=torch.long, device=like.device)
        self.previous = torch.eye(3, dtype=like.dtype, device=like.device).repeat(len(like), 1, 1)
        self.heading = like.new_zeros(len(like))
        slots = self.window + self.expiry + 1
        self.times = self.capture[:, None].repeat(1, slots)
        self.headings = like.new_zeros((len(like), slots))
        self.roll_pitch = None
        if track_roll_pitch:
            horizontal = like.new_tensor(((1., 0., 0.), (0., 1., 0.))).expand(len(like), -1, -1)
            self.horizontal_axes = quat_apply_inverse(like[:, None, :].expand(-1, 2, -1), horizontal)
            self.horizontal_angle = like.new_zeros((len(like), 2))
            self.horizontal_history = like.new_zeros((len(like), slots, 2))
            self.roll_pitch = torch.zeros_like(self.horizontal_angle)
        self.tick = -1

    def update(self, packet, done=None):
        self.tick += 1
        if done is not None:
            reset = done.reshape(-1).bool()
            self.capture.masked_fill_(reset, -1)
            self.times.masked_fill_(reset[:, None], -1)
            self.heading.masked_fill_(reset, 0.)
            if self.roll_pitch is not None:
                self.horizontal_angle.masked_fill_(reset[:, None], 0.)
        arrival = self.tick - (packet[:, -1] * self.expiry).round().long()
        fresh = (packet[:, -2] > .5) & (arrival >= 0)
        new = fresh & (arrival > self.capture)
        x = torch.nn.functional.normalize(packet[:, 3:6], dim=-1)
        y = packet[:, 6:9]
        y = torch.nn.functional.normalize(y - (y * x).sum(-1, keepdim=True) * x, dim=-1)
        rotation = torch.stack((x, y, torch.linalg.cross(x, y)), dim=-1)
        delta = rotation @ self.previous.transpose(-1, -2)
        sine_axis = .5 * torch.stack((delta[:, 2, 1] - delta[:, 1, 2], delta[:, 0, 2] - delta[:, 2, 0],
                                     delta[:, 1, 0] - delta[:, 0, 1]), dim=-1)
        magnitude = sine_axis.norm(dim=-1)
        cosine = .5 * (delta.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.)
        angular_scale = torch.atan2(magnitude, cosine) / magnitude.clamp_min(1.e-6)
        prior = new & (self.capture >= 0)
        increment = -(sine_axis * self.palm_up).sum(-1) * angular_scale
        self.heading.add_(increment.masked_fill(~prior, 0.))
        self.previous.copy_(torch.where(new[:, None, None], rotation, self.previous))
        self.capture.copy_(torch.where(new, arrival, self.capture))
        slot = self.tick % self.times.shape[1]
        self.times[:, slot] = torch.where(new, arrival, -1)
        self.headings[:, slot] = self.heading
        if self.roll_pitch is not None:
            horizontal = (sine_axis[:, None] * self.horizontal_axes).sum(-1) * angular_scale[:, None]
            self.horizontal_angle.add_(horizontal.masked_fill(~prior[:, None], 0.))
            self.horizontal_history[:, slot] = self.horizontal_angle
        age = self.capture[:, None] - self.times
        included = (self.times >= 0) & (age <= self.window)
        count = included.sum(-1).clamp_min(1)
        t = -age.to(packet.dtype) * self.dt
        mean_t = (t * included).sum(-1) / count
        centered = (t - mean_t[:, None]).masked_fill(~included, 0.)
        variance = centered.square().sum(-1).clamp_min(1.e-7)
        slope = (centered * self.headings).sum(-1) / variance
        span = age.masked_fill(~included, 0).amax(-1)
        available = fresh & (count >= 3) & (span >= .6 * self.window)
        if self.roll_pitch is not None:
            rate = (centered[..., None] * self.horizontal_history).sum(1) / variance[:, None]
            self.roll_pitch.copy_(rate.clamp(-2., 2.).masked_fill(~available[:, None], 0.))
        return torch.stack((slope.clamp(-2., 2.).masked_fill(~available, 0.), available.to(packet.dtype)), dim=-1)


class ImaginedPoseCamera:
    """Use the same delayed packet contract on predicted palm-frame states."""

    def __init__(self, template, profile, dt, *, blank_probability=0.0):
        self.profile = profile
        self.max_age = max(1, round(profile["expiry_s"] / dt))
        delay = profile["maximum_delay_steps"]
        self.packet = template.new_zeros((len(template), delay + 1, len(FEATURES) - 2))
        self.valid = torch.zeros(self.packet.shape[:2], dtype=torch.bool, device=template.device)
        self.blocked = self.valid[:, 0].clone()
        self.indices = torch.arange(len(template), device=template.device)
        self.lag = torch.randint(profile["minimum_delay_steps"], delay + 1, (len(template),), device=template.device)
        self.age = torch.full_like(self.lag, self.max_age + 1)
        self.last = self.packet[:, 0]
        pos_bias_mm = float(profile.get("position_bias_mm", 0.0))
        rot_bias_deg = float(profile.get("rotation_bias_deg", 0.0))
        if pos_bias_mm > 0.0:
            self.position_bias_m = (torch.rand((len(template), 3), device=template.device, dtype=template.dtype) * 2.0 - 1.0) * (pos_bias_mm * 0.001)
        else:
            self.position_bias_m = None
        if rot_bias_deg > 0.0:
            rot_axes = (torch.rand((len(template), 3), device=template.device, dtype=template.dtype) * 2.0 - 1.0) * math.radians(rot_bias_deg)
            self.rotation_bias_quat = quat_from_euler_xyz(*rot_axes.unbind(-1))
        else:
            self.rotation_bias_quat = None
        if not 0.0 <= blank_probability <= 1.0:
            raise ValueError("Imagined camera blank_probability must be in [0, 1]")
        self.force_blank = (
            torch.rand(len(template), device=template.device) < float(blank_probability)
            if blank_probability > 0.0
            else None
        )

    def observe(self, position, rotation):
        draw = torch.rand_like(position[:, 0])
        self.blocked = torch.where(self.blocked, draw >= self.profile["recovery_probability"],
                                   draw < self.profile["loss_probability"])
        noise = torch.randn_like(position.repeat(1, 2)).clamp(-3., 3.)
        if self.position_bias_m is not None:
            position = position + self.position_bias_m
        if self.rotation_bias_quat is not None:
            rotation = quat_mul(self.rotation_bias_quat, rotation)
        packet = corrupt_pose(position, rotation, noise, self.profile)
        self.packet = torch.cat((packet[:, None], self.packet[:, :-1]), dim=1)
        self.valid = torch.cat((~self.blocked[:, None], self.valid[:, :-1]), dim=1)
        ready = self.valid[self.indices, self.lag]
        self.last = torch.where(ready[:, None], self.packet[self.indices, self.lag], self.last)
        self.age = torch.where(ready, self.lag, (self.age + 1).clamp_max(self.max_age + 1))
        fresh = self.age <= self.max_age
        out = torch.cat((self.last * fresh[:, None], fresh[:, None],
                         self.age[:, None].clamp_max(self.max_age) / self.max_age), dim=1)
        if self.force_blank is not None:
            blank = torch.zeros_like(out)
            blank[:, -1] = 1.0
            out = torch.where(self.force_blank[:, None], blank, out)
        return out


class PoseActionBlend:
    """Mix a pose-conditioned action with a fixed camera-unavailable policy."""

    def __init__(self, reference_actor, weight):
        self.reference_actor = reference_actor
        self.weight = weight

    def __call__(self, observation, action):
        blank = torch.zeros_like(observation[:, -len(FEATURES):])
        blank[:, -1] = 1.
        reference_input = torch.cat((observation[:, :-len(FEATURES)], blank), dim=1)
        with torch.no_grad():
            reference = self.reference_actor(reference_input)
        return torch.lerp(reference, action, self.weight)


def corrupt_pose(position, rotation, noise, profile):
    position = position + profile["position_std_m"] * noise[:, :3]
    axes = (math.radians(profile["rotation_std_deg"]) * noise[:, 3:]).unbind(-1)
    rotation = quat_mul(quat_from_euler_xyz(*axes), rotation)
    basis = matrix_from_quat(rotation)[..., :, :2].transpose(-2, -1).flatten(1)
    return torch.cat((position / .05, basis), dim=-1)


def equivalent_cube_face(pose, quarter_turns):
    """Relabel identical cube faces by rotating its local x-y axes."""
    turns = quarter_turns[:, None]
    x, y = pose[:, 3:6], pose[:, 6:9]
    swap = turns.remainder(2) == 1
    first = torch.where(swap, y, x)
    second = torch.where(swap, x, y)
    first = torch.where(turns < 2, first, -first)
    second = torch.where((turns == 0) | (turns == 3), second, -second)
    return torch.cat((pose[:, :3], first, second, pose[:, 9:]), dim=-1)


class CubePoseCamera:
    """Sample noisy pose, then delay and hold camera packets through occlusion."""

    def __init__(self, env, layout, profile, seed, *, disabled=False, blank_probability=0.0):
        self.layout = layout
        self.qpos = env.sim.data.qpos
        self.settings = profile
        self.filter_alpha = profile.get("pose_filter_alpha", 1.)
        if not 0. < self.filter_alpha <= 1.:
            raise ValueError("Camera pose filter alpha must be in (0, 1].")
        if not math.isfinite(blank_probability) or not 0.0 <= blank_probability <= 1.0:
            raise ValueError("Camera blank_probability must be in [0, 1].")
        self.blank_probability = float(blank_probability)
        self.disabled = disabled
        self.dt = env.step_dt
        self.max_age = max(1, round(profile["expiry_s"] / self.dt))
        self.max_delay = profile["maximum_delay_steps"]
        self.random = torch.Generator(device=self.qpos.device).manual_seed(seed)
        self.ids = torch.arange(env.num_envs, device=self.qpos.device)
        self.ring = self.qpos.new_zeros((self.max_delay + 1, env.num_envs, len(FEATURES) - 2))
        self.valid = torch.zeros(self.ring.shape[:2], device=self.qpos.device, dtype=torch.bool)
        self.blocked = torch.zeros(env.num_envs, device=self.qpos.device, dtype=torch.bool)
        self.episode_blank = torch.zeros(env.num_envs, device=self.qpos.device, dtype=torch.bool)
        self.lag = torch.full_like(self.ids, self.max_delay)
        self.age = torch.full_like(self.ids, self.max_age + 1)
        self.last_value = self.ring[0].clone()
        self.slot = -1
        self.position_bias_mm = float(profile.get("position_bias_mm", 0.))
        self.rotation_bias_deg = float(profile.get("rotation_bias_deg", 0.))
        if (not math.isfinite(self.position_bias_mm) or self.position_bias_mm < 0.
                or not math.isfinite(self.rotation_bias_deg) or self.rotation_bias_deg < 0.):
            raise ValueError("Camera extrinsic bias bounds must be finite and nonnegative.")
        self.position_bias_m = self.qpos.new_zeros((env.num_envs, 3))
        self.rotation_bias_rad = self.qpos.new_zeros((env.num_envs, 3))
        self.rotation_bias_quat = self.qpos.new_zeros((env.num_envs, 4))
        self.rotation_bias_quat[:, 0] = 1.

    def observe(self, done=None):
        if self.disabled:
            unavailable = self.qpos.new_zeros((len(self.ids), len(FEATURES)))
            unavailable[:, -1] = 1.
            return unavailable
        if done is None:
            done = torch.ones_like(self.blocked)
        else:
            done = done.reshape(self.ids.shape).bool()
        self.valid.masked_fill_(done[None, :], False)
        self.blocked.masked_fill_(done, False)
        self.age.masked_fill_(done, self.max_age + 1)
        self.last_value.masked_fill_(done[:, None], 0.)
        if self.blank_probability > 0.0:
            blank_draw = torch.rand(len(self.ids), generator=self.random, device=self.qpos.device) < self.blank_probability
            self.episode_blank.copy_(torch.where(done, blank_draw, self.episode_blank))
        settings = self.settings
        if self.position_bias_mm or self.rotation_bias_deg:
            count = int(done.sum())
            if count:
                position = (torch.rand((count, 3), generator=self.random, device=self.qpos.device,
                                       dtype=self.qpos.dtype) * 2. - 1.)
                rotation = (torch.rand((count, 3), generator=self.random, device=self.qpos.device,
                                       dtype=self.qpos.dtype) * 2. - 1.)
                self.position_bias_m[done] = position * (self.position_bias_mm * .001)
                self.rotation_bias_rad[done] = rotation * math.radians(self.rotation_bias_deg)
                self.rotation_bias_quat[done] = quat_from_euler_xyz(*self.rotation_bias_rad[done].unbind(-1))
        delay = torch.randint(settings["minimum_delay_steps"], self.max_delay + 1,
                              self.ids.shape, generator=self.random, device=self.qpos.device)
        self.lag.copy_(torch.where(done, delay, self.lag))
        draw = torch.rand(self.ids.shape, generator=self.random, device=self.qpos.device)
        self.blocked.copy_(torch.where(self.blocked, draw >= settings["recovery_probability"],
                                       draw < settings["loss_probability"]))

        pose = self.qpos[:, self.layout.oq]
        position = quat_apply_inverse(self.layout.base_q, pose[:, :3] - self.layout.base_p)
        rotation = quat_mul(quat_conjugate(self.layout.base_q), pose[:, 3:])
        position = position + self.position_bias_m
        rotation = quat_mul(self.rotation_bias_quat, rotation)
        noise = torch.randn((len(self.ids), 6), generator=self.random, device=self.qpos.device,
                            dtype=self.qpos.dtype).clamp_(-3., 3.)
        self.slot = (self.slot + 1) % len(self.ring)
        self.ring[self.slot].copy_(corrupt_pose(position, rotation, noise, settings))
        self.valid[self.slot].copy_(~self.blocked)

        delayed = (self.slot - self.lag) % len(self.ring)
        available = self.valid[delayed, self.ids]
        delayed_value = self.ring[delayed, self.ids]
        if self.filter_alpha < 1.:
            filtered = torch.lerp(self.last_value, delayed_value, self.filter_alpha)
            axes = filtered[:, 3:].reshape(-1, 2, 3)
            filtered[:, 3:] = torch.nn.functional.normalize(axes, dim=-1).flatten(1)
            delayed_value = torch.where((self.age <= self.max_age)[:, None], filtered, delayed_value)
        self.last_value.copy_(torch.where(available[:, None], delayed_value, self.last_value))
        self.age.copy_(torch.where(available, self.lag, (self.age + 1).clamp_max(self.max_age + 1)))
        fresh = self.age <= self.max_age
        value = self.last_value * fresh[:, None]
        out = torch.cat((value, fresh[:, None], self.age[:, None].clamp_max(self.max_age) / self.max_age), dim=-1)
        if self.blank_probability > 0.0:
            unavailable = self.qpos.new_zeros((len(self.ids), len(FEATURES)))
            unavailable[:, -1] = 1.
            out = torch.where(self.episode_blank[:, None], unavailable, out)
        return out


def add_pose_inputs(base, actor_class, size):
    """Preserve the original actor function when adding new input columns."""
    if size not in (base.obs_dim, base.obs_dim + len(FEATURES)):
        raise ValueError("Checkpoint and pose observation have incompatible input sizes")
    return append_actor_inputs(base, actor_class, size)


def append_actor_inputs(base, actor_class, size, *, insert_at=None):
    if base.obs_dim == size:
        return base
    if size < base.obs_dim:
        raise ValueError("Cannot remove input columns while expanding an actor.")
    if insert_at is None:
        insert_at = base.obs_dim
    if not 0 <= insert_at <= base.obs_dim:
        raise ValueError("New observation columns must be inserted inside the actor input.")
    end = insert_at + size - base.obs_dim
    expanded = actor_class(size, base.act_dim, base.hidden).to(base.norm.mean.device)
    old = base.state_dict()
    new = expanded.state_dict()
    for key, value in old.items():
        if key == "net.0.weight":
            new[key].zero_()
            new[key][:, :insert_at].copy_(value[:, :insert_at])
            new[key][:, end:].copy_(value[:, insert_at:])
        elif key in ("norm.mean", "norm.var"):
            new[key][:insert_at].copy_(value[:insert_at])
            new[key][end:].copy_(value[insert_at:])
        else:
            new[key].copy_(value)
    expanded.load_state_dict(new)
    return expanded


@torch.no_grad()
def increase_pose_training_scale(actor, gain):
    """Rescale the camera columns for learning without changing the warm start."""
    pose = slice(-len(FEATURES), -2)
    variance = actor.norm.var[pose]
    old = variance.clone() + actor.norm.eps
    variance.copy_((old / (gain * gain) - actor.norm.eps).clamp_min(0.))
    adjustment = ((variance + actor.norm.eps) / old).sqrt()
    actor.net[0].weight[:, pose].mul_(adjustment)
