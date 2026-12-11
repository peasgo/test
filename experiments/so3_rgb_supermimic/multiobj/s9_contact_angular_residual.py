"""Predict a correction to object angular dynamics from hand and object geometry."""

import math

import torch
from torch import nn

from multiobj.s9_visual_contact_geometry import VisualContactGeometry


CONTACT_FEATURES = 75
DESCRIPTOR_COLUMNS = (0, 1, 2, 8, 9, 10, 11)
CHECKPOINT_KIND = 'fixed24_contact_angular_residual_v1'


def compact_geometry(geometry):
    """Keep the first four spread-out samples on each finger link."""
    indices = []
    for finger, valid in enumerate(geometry['valid_points']):
        links = geometry['links'][finger]
        indices.append(torch.cat([(valid & (links == link)).nonzero().flatten()[:4]
                                  for link in links[valid].unique()]))
    width = max(map(len, indices))
    keep = torch.zeros((len(indices), width), dtype=torch.bool)
    padded = torch.zeros_like(keep, dtype=torch.long)
    for finger, subset in enumerate(indices):
        keep[finger, :len(subset)] = True
        padded[finger, :len(subset)] = subset
    digit = torch.arange(len(indices))[:, None]
    return dict(geometry, points=geometry['points'][digit, padded], valid_points=keep,
                links=geometry['links'][digit, padded], ancestors=geometry['ancestors'][:, digit, padded])


class ContactAngularResidual(nn.Module):
    """Zero-initialized angular-velocity branch with contact-conditioned variants."""

    def __init__(self, input_size, state_slices, dt, context_mean, context_sd, config):
        super().__init__()
        mode = config['mode']
        if config['kind'] != CHECKPOINT_KIND or mode not in ('geometry', 'state_only', 'geometry_motion_delta'):
            raise ValueError('Unknown fixed24 contact residual configuration')
        self.sl, self.dt = state_slices, dt
        self.motion_delta = mode == 'geometry_motion_delta'
        self.geometry = None
        if mode != 'state_only':
            self.geometry = VisualContactGeometry(config['geometry'])
            self.register_buffer('descriptors', config['descriptors'].clone())
            self.register_buffer('descriptor_mean', context_mean[-12:][list(DESCRIPTOR_COLUMNS)].clone())
            self.register_buffer('descriptor_sd', context_sd[-12:][list(DESCRIPTOR_COLUMNS)].clone())
        else:
            generator = torch.Generator().manual_seed(993101013)
            self.register_buffer('state_projection', torch.randn(input_size, CONTACT_FEATURES, generator=generator)
                                 / math.sqrt(input_size))
        disabled = config.get('disabled_shape_ids', ())
        enabled = None
        if disabled:
            if self.geometry is None or any(not 0 <= shape < len(self.descriptors) for shape in disabled):
                raise ValueError('Mesh gating requires valid geometry-conditioned object IDs')
            enabled = torch.ones(len(self.descriptors), dtype=torch.bool)
            enabled[list(disabled)] = False
        self.register_buffer('enabled_mesh', enabled, persistent=False)
        calibration = config.get('contact_probability')
        if calibration is not None:
            scale = float(calibration['feature_scale_m'])
            weight = torch.as_tensor(calibration['weights'], dtype=torch.float32)
            intercept = torch.as_tensor(calibration['digit_intercepts'], dtype=torch.float32)
            if (self.geometry is None or not math.isfinite(scale) or scale <= 0 or weight.shape != (2,)
                    or intercept.shape != (5,) or not torch.isfinite(intercept).all()
                    or not torch.isfinite(weight).all() or (weight < 0).any()):
                raise ValueError('Contact probabilities require a finite calibration for five geometry-conditioned fingers')
            self.contact_scale = scale
        else:
            weight, intercept = None, None
        self.register_buffer('contact_weight', weight, persistent=False)
        self.register_buffer('contact_intercept', intercept, persistent=False)
        self.hidden = nn.Sequential(nn.Linear(input_size + CONTACT_FEATURES, 96), nn.LayerNorm(96), nn.SiLU(),
                                    nn.Linear(96, 64), nn.LayerNorm(64), nn.SiLU())
        self.out = nn.Linear(64, 3, bias=not self.motion_delta)
        nn.init.zeros_(self.out.weight)
        if self.out.bias is not None:
            nn.init.zeros_(self.out.bias)
        self.contact_transition = self.contact_embedding = None
        if config.get('supervise_contact_transitions'):
            if mode != 'geometry':
                raise ValueError('Contact-transition supervision requires geometry mode')
            # Five fingers and a separate palm-only state. Keep the geometry
            # control's initial angular prediction and sampling sequence.
            with torch.random.fork_rng(devices=[]):
                self.contact_transition = nn.Linear(64, 6)
                self.contact_embedding = nn.Linear(6, 64, bias=False)
            nn.init.zeros_(self.contact_embedding.weight)

    def mesh_ids(self, context):
        descriptors = context[:, -12:][:, DESCRIPTOR_COLUMNS] * self.descriptor_sd + self.descriptor_mean
        return (descriptors[:, None] - self.descriptors).square().sum(-1).argmin(-1)

    def contact_features(self, state, next_joint, rotation, mesh):
        sl = self.sl
        geometry = self.geometry
        points = geometry.finger_points(state[:, sl.jq])
        next_points = geometry.finger_points(next_joint)
        lever = points - state[:, None, None, sl.oq]
        local = lever @ rotation[:, None]
        planes = geometry.planes[mesh]
        sides = torch.einsum('bfxd,bpd->bfxp', local, planes[..., :3]) + planes[:, None, None, :, 3]
        outside, face = sides.masked_fill(~geometry.valid_planes[mesh, None, None], -torch.inf).max(-1)
        gap, point = outside.masked_fill(~geometry.valid_points, torch.inf).min(-1)
        batch = torch.arange(len(state), device=state.device)[:, None]
        digit = torch.arange(points.shape[1], device=state.device)[None]
        normal_local = planes[batch, face[batch, digit, point], :3]
        normal = normal_local @ rotation.mT
        displacement = (next_points - points)[batch, digit, point]
        lever = lever[batch, digit, point]
        object_spin = torch.linalg.cross(state[:, None, sl.ow].expand_as(lever), lever)
        slip = displacement / self.dt - state[:, None, sl.ov] - object_spin
        if self.contact_weight is None:
            near = (-gap.clamp_min(0.) / .01).exp()[..., None]
        else:
            distances = geometry.gaps(points, state[:, sl.oq], rotation, mesh)
            features = torch.stack(distances, dim=-1).clamp(-.03, .03) / self.contact_scale
            probability = torch.sigmoid(self.contact_intercept - (features * self.contact_weight).sum(-1))
            near = probability[..., None]
        signed_speed = (normal * slip).sum(-1, keepdim=True)
        turn = near * torch.linalg.cross(lever, slip)
        values = torch.cat((gap[..., None] / .02, near, normal, lever / .04, near * slip / .25,
                            near * signed_speed / .25, turn / .01), dim=-1)
        return values.flatten(1).clamp(-6., 6.)

    def forward(self, state, next_joint, rotation, context, transitions, *, return_transition=False):
        source = transitions.clamp(-6., 6.)
        enabled = None
        if self.geometry is None:
            extra = source @ self.state_projection
        else:
            mesh = self.mesh_ids(context.flatten(0, -2))
            extra = self.contact_features(state.flatten(0, -2), next_joint.flatten(0, -2),
                                          rotation.flatten(0, -3), mesh)
            extra = extra.reshape(*state.shape[:-1], CONTACT_FEATURES)
            if self.enabled_mesh is not None:
                enabled = self.enabled_mesh[mesh].reshape(state.shape[:-1])
        hidden = self.hidden(torch.cat((source, extra), dim=-1))
        transition = None
        if self.contact_transition is not None:
            transition = self.contact_transition(hidden)
            hidden = hidden + self.contact_embedding(transition.sigmoid() - .5)
        update = self.out(hidden)
        if enabled is not None:
            update = torch.where(enabled.unsqueeze(-1), update, 0.)
        if return_transition:
            if transition is None:
                raise ValueError('The world model has no contact-transition head')
            return update, transition
        return update
