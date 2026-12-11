"""Shape and goal-direction corrections to the optical SO(3) action layer."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from multiobj.s9_feasible_commands import recenter_static_action
from multiobj.s9_goal_motion_history import FEATURES as GOAL_MOTION_FEATURES
from multiobj.s9_visual_contact_geometry import CONTACT_GEOMETRY_FEATURES, FINGER_MOTOR_FEATURES


SHAPE_CLASSES = 24
BASE_OBS_DIM = 465
SHAPE_HEAD_KIND = "fixed24_goal_rgbd_residual_v1"
DIRECTION_HEAD_KIND = "fixed24_goal_rgbd_direction_residual_v1"
EARLY_SHAPE_KIND = "fixed24_goal_rgbd_early_geometry_v1"
COMMAND_ACTION_RESIDUAL_KIND = "s9_static_command_residual_v1"
COMMAND_RESIDUAL_KIND = "s9_static_command_logit_residual_v2"
COMMAND_HISTORY_RESIDUAL_KIND = "s9_command_history_logit_residual_v3"
COMMAND_MOTION_RESIDUAL_KIND = "s9_command_motion_logit_residual_v4"
SHAPE_GEOMETRY_DIM = 7
WAYPOINT_MIXTURE_KIND = "s9_visual_waypoint_mixture_v1"
WAYPOINT_ANGLE_DEG = 60.
GOAL_STEERING_KIND = "s9_visual_goal_steering_v1"
MOTION_FEEDBACK_KIND = "s9_visual_motion_feedback_v1"
MOTION_FEATURES = 11
MOTION_ANGLE_PER_TICK = .25
COMMAND_HISTORY_WIDTH = 48
COMMAND_ANGULAR_FEATURES = 7


def fixed24_geometry():
    from multiobj.object_pool import build_object_pool

    objects = [obj for obj in build_object_pool() if obj.split == 'train']
    if [obj.obj_id for obj in objects] != list(range(SHAPE_CLASSES)):
        raise ValueError('The fixed24 geometry must follow the target image class order')
    geometry = torch.tensor([(*obj.bbox_lwh, *obj.shape_feats) for obj in objects], dtype=torch.float32)
    return (geometry - geometry.mean(0)) / geometry.std(0, unbiased=False).clamp_min(1.e-6)


def goal_direction_weights(relative):
    """Map visual SO(3) error to +x,+y,+z,-x,-y,-z weights in the hand frame."""
    from so3_rgb_task import matrix_to_quat, rot6d_to_matrix

    valid = torch.isfinite(relative).all(dim=-1, keepdim=True) & (relative[..., :3].square().sum(-1, keepdim=True) > .5)
    identity = relative.new_tensor([1., 0., 0., 0., 1., 0.])
    quaternion = matrix_to_quat(rot6d_to_matrix(torch.where(valid, relative, identity)))
    real, axis = quaternion.split((1, 3), dim=-1)
    magnitude = (2. / math.pi) * torch.atan2(axis.norm(dim=-1, keepdim=True), real.abs())
    unsigned = axis.abs() / axis.abs().sum(dim=-1, keepdim=True).clamp_min(1e-7)
    # Near 180 degrees the two axis signs reach the same orientation. Blend their
    # weights over the final six degrees so small camera errors do not flip the action.
    sign = axis.sign() * (real / math.sin(math.radians(3.))).clamp(-1., 1.)
    return .5 * magnitude * torch.cat((unsigned * (1. + sign), unsigned * (1. - sign)), dim=-1)


def waypoint_observation(base_obs):
    """Produce a shorter goal from the current visual pose and the original visual target."""
    from so3_rgb_task import matrix_to_quat, matrix_to_rot6d, rot6d_to_matrix, so3_exp

    absolute, relative = base_obs[..., -12:-6], base_obs[..., -6:]
    visible = relative[..., :3].square().sum(dim=-1, keepdim=True) > .5
    identity = relative.new_tensor([1., 0., 0., 0., 1., 0.])
    original_delta = rot6d_to_matrix(torch.where(visible, relative, identity))
    original_goal = rot6d_to_matrix(absolute)
    object_pose = original_delta.transpose(-1, -2) @ original_goal
    q = matrix_to_quat(original_delta)
    real, axis = q.split((1, 3), dim=-1)
    axis = torch.where(real >= 0., axis, -axis)
    norm = axis.norm(dim=-1, keepdim=True)
    angle = 2. * torch.atan2(norm, real.abs())
    cap = math.radians(WAYPOINT_ANGLE_DEG)
    waypoint_delta = so3_exp(axis * (angle.clamp_max(cap) / norm.clamp_min(1.e-7)))
    waypoint_goal = waypoint_delta @ object_pose
    shortened = visible & (angle > cap)
    waypoint = torch.cat((matrix_to_rot6d(waypoint_goal), matrix_to_rot6d(waypoint_delta)), dim=-1)
    goal = torch.where(shortened, waypoint, base_obs[..., -12:])
    # At a half turn the two geodesics have equal length and pose noise can flip their signs.
    blend = torch.where(shortened, ((math.pi - angle) / math.radians(6.)).clamp(0., 1.), 0.)
    return torch.cat((base_obs[..., :-12], goal), dim=-1), blend


def steered_goal_observation(base_obs, turn):
    """Apply the same hand-frame rotation to the absolute and relative optical goals."""
    from so3_rgb_task import matrix_to_quat, matrix_to_rot6d, rot6d_to_matrix, so3_exp

    absolute, relative = base_obs[..., -12:].split(6, dim=-1)
    visible = relative[..., :3].square().sum(dim=-1, keepdim=True) > .5
    identity6 = relative.new_tensor([1., 0., 0., 0., 1., 0.])
    delta = rot6d_to_matrix(torch.where(visible, relative, identity6))
    real, axis = matrix_to_quat(delta).split((1, 3), dim=-1)
    angle = 2. * torch.atan2(axis.norm(dim=-1, keepdim=True), real.abs())
    fraction = ((angle - math.pi / 4.) / (math.pi / 4.)).clamp(0., 1.)
    gate = (fraction.square() * (3. - 2. * fraction) * visible)
    bounded = turn / (1. + turn.square().sum(dim=-1, keepdim=True)).sqrt()
    offset = so3_exp((math.pi / 4.) * gate * bounded)
    identity = torch.eye(3, dtype=offset.dtype, device=offset.device)
    # Add only the incremental columns to preserve the parent observation at zero offset.
    offset_delta = offset - identity
    absolute = absolute + matrix_to_rot6d(offset_delta @ rot6d_to_matrix(absolute))
    relative = relative + matrix_to_rot6d(offset_delta @ delta)
    return torch.cat((base_obs[..., :-12], absolute, relative), dim=-1)


def motion_feedback_features(base_obs, expiry_ticks):
    """Measure object motion using two distinct, already delivered wrist captures."""
    from so3_rgb_task import matrix_to_quat, rot6d_to_matrix

    packets = base_obs[:, 420:453].reshape(-1, 3, 11)
    latest = packets[:, -1]
    history = packets[:, :2]
    age = torch.round(packets[..., 10] * expiry_ticks)
    lag = base_obs.new_tensor([2., 1.]) + age[:, :2] - age[:, -1:]
    usable = (packets[..., 9] > .5) & torch.isfinite(packets).all(dim=-1)
    prior = usable[:, :2] & (lag > 0.)
    use_recent = prior[:, 1]
    earlier = torch.where(use_recent[:, None], history[:, 1], history[:, 0])
    elapsed = torch.where(use_recent, lag[:, 1], lag[:, 0]).clamp_min(1.)[:, None]
    relative = base_obs[:, -6:]
    valid = usable[:, -1] & prior.any(dim=1) & torch.isfinite(relative).all(dim=1)
    valid &= relative[:, :3].square().sum(dim=1) > .5
    identity = base_obs.new_tensor([1., 0., 0., 0., 1., 0.])

    def rotation(features):
        return rot6d_to_matrix(torch.where(valid[:, None], features, identity))

    def axis_angle(matrix):
        w, vector = matrix_to_quat(matrix).split((1, 3), dim=-1)
        length = vector.norm(dim=1, keepdim=True)
        unit = vector * torch.where(w < 0., -1., 1.) / length.clamp_min(1e-7)
        angle = 2. * torch.atan2(length, w.abs())
        return unit, angle

    direction, error = axis_angle(rotation(relative))
    motion_axis, angle = axis_angle(rotation(latest[:, 3:9]) @ rotation(earlier[:, 3:9]).mT)
    motion = motion_axis * (angle / (MOTION_ANGLE_PER_TICK * elapsed)).clamp_max(2.)
    signed_speed = (motion * direction).sum(dim=1, keepdim=True)
    along = signed_speed * direction
    across = motion - along
    # Only the signed scalar changes discontinuously if the goal axis flips near pi.
    sign_confidence = ((math.pi - error) / math.radians(6.)).clamp(0., 1.)
    drift = ((latest[:, :3] - earlier[:, :3]) / (.10 * elapsed)).clamp(-2., 2.)
    features = torch.cat((error / math.pi, sign_confidence * signed_speed, along, across, drift), -1)
    return torch.where(valid[:, None], features, 0.)


def command_angular_motion(base_obs, expiry_ticks):
    """Angular motion resolved along and across the visible target axis."""
    motion = motion_feedback_features(base_obs, expiry_ticks)[:, 1:1 + COMMAND_ANGULAR_FEATURES]
    return torch.where(motion.norm(dim=-1, keepdim=True) > 1.e-6, motion, 0.)


class ShapeResidualActor(nn.Module):
    """Choose an additive last-layer correction from the shape seen in the target image."""

    def __init__(self, base):
        super().__init__()
        if base.obs_dim != BASE_OBS_DIM:
            raise ValueError("Expected the 465-D optical actor")
        self.base = base
        self.obs_dim = BASE_OBS_DIM + SHAPE_CLASSES
        self.act_dim = base.act_dim
        final = base.net[-1]
        self.shape_weight = nn.Parameter(final.weight.new_zeros(SHAPE_CLASSES, self.act_dim, final.in_features))
        self.shape_bias = nn.Parameter(final.weight.new_zeros(SHAPE_CLASSES, self.act_dim))
        self.directional = False
        self.early_shape = None
        self.waypoint_mixture = False
        self.goal_steering = None
        self.motion_feedback = False
        self.goal_motion_history = False
        self.visual_contact_geometry = False
        self.visual_distance_correction = False
        self.visual_motor_tracking = False
        self.command_residual_head = None
        self.command_history_gru = None
        self.command_motion_expiry_ticks = None
        self.recenter_command_actions = False
        self.command_residual_in_logits = True

    def enable_command_residual(self, lower, upper, delta_min, delta_max, *, recenter, in_logits=True,
                                with_history=False, motion_expiry_ticks=None, motion_scale=None):
        if self.command_residual_head is not None:
            raise ValueError('The command residual is already enabled')
        motion_conditioned = motion_expiry_ticks is not None
        if (with_history or motion_conditioned) and not (recenter and in_logits):
            raise ValueError('Temporal feedback requires the recentered logit residual')
        if motion_conditioned and with_history:
            raise ValueError('Choose either the history encoder or the measured-motion residual')
        if motion_conditioned != (motion_scale is not None):
            raise ValueError('Motion feedback requires both the packet expiry and angular scale')
        for name, value in (('command_lower', lower), ('command_upper', upper),
                            ('command_delta_min', delta_min), ('command_delta_max', delta_max)):
            if value.shape != (self.act_dim,):
                raise ValueError(f'Expected one {name} value per actuated joint')
            self.register_buffer(name, value.detach().clone().to(self.shape_weight))
        self.recenter_command_actions = bool(recenter)
        self.command_residual_in_logits = bool(in_logits)
        width = self.base.net[-1].in_features + self.act_dim
        outputs = self.act_dim
        if with_history:
            self.command_history_gru = nn.GRU(2 * self.act_dim + 11 + 6 + SHAPE_CLASSES,
                                              COMMAND_HISTORY_WIDTH, batch_first=True).to(self.shape_weight)
            width += COMMAND_HISTORY_WIDTH
        if motion_conditioned:
            scale = torch.as_tensor(motion_scale).detach().clone().to(self.shape_weight)
            if motion_expiry_ticks < 1 or scale.ndim or not torch.isfinite(scale) or scale <= 0.:
                raise ValueError('Expected a positive angular scale and a timestamped wrist stream')
            self.register_buffer('command_motion_scale', scale)
            self.command_motion_expiry_ticks = motion_expiry_ticks
            outputs *= COMMAND_ANGULAR_FEATURES
        self.command_residual_head = nn.Linear(width, outputs).to(self.shape_weight)
        nn.init.zeros_(self.command_residual_head.weight)
        nn.init.zeros_(self.command_residual_head.bias)

    def enable_early_shape(self, geometry):
        if self.early_shape is not None:
            return
        if geometry.shape != (SHAPE_CLASSES, SHAPE_GEOMETRY_DIM) or not torch.isfinite(geometry).all():
            raise ValueError('Expected seven finite geometry descriptors for each fixed24 object')
        if len(self.base.net) < 2 or not isinstance(self.base.net[0], nn.Linear):
            raise ValueError('Early geometry requires a linear first hidden layer')
        first = self.base.net[0]
        self.register_buffer('early_shape_geometry', geometry.detach().clone().to(first.weight))
        self.early_shape = nn.Linear(SHAPE_GEOMETRY_DIM, 2 * first.out_features, bias=False).to(first.weight)
        nn.init.zeros_(self.early_shape.weight)

    def enable_directional_head(self):
        if not self.directional:
            self.direction_weight = nn.Parameter(self.shape_weight.new_zeros(6, self.act_dim, self.shape_weight.shape[-1]))
            self.direction_shape_bias = nn.Parameter(self.shape_bias.new_zeros(SHAPE_CLASSES, 6, self.act_dim))
            self.directional = True

    def enable_waypoint_mixture(self):
        if not self.waypoint_mixture:
            self.waypoint_weight = nn.Parameter(self.shape_weight.new_zeros(1, self.shape_weight.shape[-1]))
            self.waypoint_shape_bias = nn.Parameter(self.shape_bias.new_zeros(SHAPE_CLASSES, 1))
            self.waypoint_mixture = True

    def enable_goal_steering(self):
        if self.goal_steering is None:
            self.goal_steering = nn.Linear(self.shape_weight.shape[-1], 3).to(self.shape_weight)
            nn.init.zeros_(self.goal_steering.weight)
            nn.init.zeros_(self.goal_steering.bias)

    def enable_motion_feedback(self, expiry_ticks):
        if not self.motion_feedback:
            self.motion_weight = nn.Parameter(self.shape_weight.new_zeros(self.act_dim, MOTION_FEATURES))
            self.motion_shape_weight = nn.Parameter(
                self.shape_weight.new_zeros(SHAPE_CLASSES, self.act_dim, MOTION_FEATURES))
            self.motion_expiry_ticks = expiry_ticks
            self.motion_feedback = True

    def enable_goal_motion_history(self):
        if not self.goal_motion_history:
            size = self.base.net[-1].in_features
            self.goal_motion_head = nn.Sequential(nn.Linear(size + GOAL_MOTION_FEATURES, 128),
                                                   nn.ELU(), nn.Linear(128, self.act_dim))
            self.goal_motion_head.to(self.shape_weight)
            nn.init.zeros_(self.goal_motion_head[-1].weight)
            nn.init.zeros_(self.goal_motion_head[-1].bias)
            self.obs_dim += GOAL_MOTION_FEATURES
            self.goal_motion_history = True

    def enable_visual_contact_geometry(self, *, distance_correction=False, motor_tracking=False):
        if not self.visual_contact_geometry:
            size = self.base.net[-1].in_features
            self.visual_contact_width = CONTACT_GEOMETRY_FEATURES + FINGER_MOTOR_FEATURES * motor_tracking
            self.visual_contact_head = nn.Sequential(nn.Linear(size + self.visual_contact_width, 96),
                                                       nn.ELU(), nn.Linear(96, self.act_dim))
            self.visual_contact_head.to(self.shape_weight)
            nn.init.zeros_(self.visual_contact_head[-1].weight)
            nn.init.zeros_(self.visual_contact_head[-1].bias)
            self.obs_dim += self.visual_contact_width
            self.visual_contact_geometry = True
            self.visual_distance_correction = distance_correction
            self.visual_motor_tracking = motor_tracking

    def _action_for_goal(self, base_obs, shape):
        hidden = self.base.norm(base_obs)
        for index, layer in enumerate(list(self.base.net.children())[:-1]):
            hidden = layer(hidden)
            if index == 0 and self.early_shape is not None:
                scale, offset = self.early_shape(self.early_shape_geometry[shape]).chunk(2, dim=-1)
                hidden = hidden * (1. + scale) + offset
        correction = torch.bmm(self.shape_weight[shape], hidden.unsqueeze(-1)).squeeze(-1)
        logits = self.base.net[-1](hidden) + correction + self.shape_bias[shape]
        if self.directional:
            weights = goal_direction_weights(base_obs[..., -6:])
            proposals = F.linear(hidden, self.direction_weight.flatten(0, 1)).reshape(len(base_obs), 6, self.act_dim)
            logits = logits + ((proposals + self.direction_shape_bias[shape]) * weights.unsqueeze(-1)).sum(dim=1)
        return logits, hidden

    def _command_history(self, base_obs, one_hot):
        # Align packets by their delivery ticks. The packets carry age and validity,
        # and the earlier proprioceptive ticks have no corresponding wrist packet.
        q_and_command = self.base.norm(base_obs)[:, :420].reshape(-1, 2, 10, self.act_dim)
        proprio = q_and_command.transpose(1, 2).flatten(2)
        packets = base_obs[:, 420:453].reshape(-1, 3, 11)
        optical = F.pad(packets, (0, 0, proprio.shape[1] - packets.shape[1], 0))
        goal_and_shape = torch.cat((base_obs[:, -6:], one_hot), dim=-1)
        context = goal_and_shape[:, None].expand(-1, proprio.shape[1], -1)
        _, summary = self.command_history_gru(torch.cat((proprio, optical, context), dim=-1))
        return summary[0]

    def action_logits(self, obs):
        if obs.ndim != 2 or obs.shape[-1] != self.obs_dim:
            raise ValueError(f"Expected a batch of {self.obs_dim} visual policy features")
        base_obs = obs[:, :BASE_OBS_DIM]
        one_hot = obs[:, BASE_OBS_DIM:BASE_OBS_DIM + SHAPE_CLASSES]
        shape = one_hot.argmax(dim=-1)
        logits, hidden = self._action_for_goal(base_obs, shape)
        if self.goal_steering is not None:
            base_obs = steered_goal_observation(base_obs, self.goal_steering(hidden))
            logits, hidden = self._action_for_goal(base_obs, shape)
        if self.waypoint_mixture:
            waypoint, confidence = waypoint_observation(base_obs)
            short_logits, _ = self._action_for_goal(waypoint, shape)
            gate = F.linear(hidden, self.waypoint_weight) + self.waypoint_shape_bias[shape]
            logits = logits + gate.tanh() * confidence * (short_logits - logits)
        if self.motion_feedback:
            features = motion_feedback_features(base_obs, self.motion_expiry_ticks)
            shared = F.linear(features, self.motion_weight)
            specific = torch.bmm(self.motion_shape_weight[shape], features.unsqueeze(-1)).squeeze(-1)
            logits = logits + .35 * ((shared + specific) / .35).tanh()
        if self.goal_motion_history:
            start = BASE_OBS_DIM + SHAPE_CLASSES
            trail = obs[:, start:start + GOAL_MOTION_FEATURES]
            logits = logits + self.goal_motion_head(torch.cat((hidden, trail), -1))
        if self.visual_contact_geometry:
            contact = obs[:, -self.visual_contact_width:]
            if self.visual_distance_correction:
                layer, activation, output = self.visual_contact_head
                # Express the measured gaps in units of 5 mm. Compare against
                # zero gaps at the same pose, joint state and availability.
                distances = 8. * contact[:, :CONTACT_GEOMETRY_FEATURES - 1]
                present = contact[:, CONTACT_GEOMETRY_FEATURES - 1:CONTACT_GEOMETRY_FEATURES]
                motor = contact[:, CONTACT_GEOMETRY_FEATURES:]
                observed = torch.cat((hidden, distances, present, motor), -1)
                reference = torch.cat((hidden, torch.zeros_like(distances), present, torch.zeros_like(motor)), -1)
                difference = activation(layer(observed)) - activation(layer(reference))
                logits = logits + F.linear(difference, output.weight)
            else:
                logits = logits + self.visual_contact_head(torch.cat((hidden, contact), -1))
        if self.command_residual_head is not None:
            previous_command = base_obs[:, 399:420]
            original = logits.tanh()
            baseline = original
            if self.recenter_command_actions:
                baseline = recenter_static_action(baseline, previous_command, self.command_lower, self.command_upper,
                                                  self.command_delta_min, self.command_delta_max)
            residual_input = (hidden, previous_command)
            if self.command_history_gru is not None:
                residual_input += (self._command_history(base_obs, one_hot),)
            residual = self.command_residual_head(torch.cat(residual_input, dim=-1))
            if self.command_motion_expiry_ticks is not None:
                motion = command_angular_motion(base_obs, self.command_motion_expiry_ticks) * self.command_motion_scale
                motion = motion / (motion.norm(dim=-1, keepdim=True) / 2.).clamp_min(1.)
                response = residual.reshape(-1, self.act_dim, COMMAND_ANGULAR_FEATURES)
                residual = (response * motion[:, None]).sum(dim=-1)
            if self.command_residual_in_logits:
                anchor = baseline.clamp(-1. + 1.e-6, 1. - 1.e-6).atanh()
                logits = torch.where(baseline != original, anchor, logits) + residual
            else:
                logits = (baseline + residual).clamp(-1. + 1.e-6, 1. - 1.e-6).atanh()
        return logits

    def forward(self, obs):
        return self.action_logits(obs).tanh()
