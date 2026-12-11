"""Batched hand/object proximity from measured joints and delayed RGB-D pose."""

import torch
from torch import nn
from multiobj.s9_reset_encoder_bias import ResetEncoderBias


CONTACT_GEOMETRY_KIND = 's9_fixed24_visual_joint_contact_geometry_v1'
CONTACT_GEOMETRY_FEATURES = 11
FINGER_MOTOR_FEATURES = 40
DIGITS = ('thumb', 'index', 'middle', 'ring', 'little')


class FingerMotorHistory(nn.Module):
    """Causal per-finger motion and tracking summaries from encoder and command histories."""

    def __init__(self, joint_names):
        super().__init__()
        groups = [[i for i, name in enumerate(joint_names) if f'_{digit}_' in name] for digit in DIGITS]
        if any(not group for group in groups) or sorted(j for group in groups for j in group) != list(range(21)):
            raise ValueError('Finger tracking requires the fixed24 joint order')
        width = max(map(len, groups))
        counts = torch.tensor([len(group) for group in groups])
        self.register_buffer('indices', torch.tensor([group + [0] * (width - len(group)) for group in groups]))
        self.register_buffer('mask', torch.arange(width) < counts[:, None])
        self.register_buffer('counts', counts)

    def forward(self, q, command):
        measured = q[:, -4:, self.indices]
        target = command[:, -4:, self.indices]
        error = (target - measured) * self.mask
        current = error[:, -1]
        effort = torch.stack((current.abs().sum(-1) / self.counts, current.abs().amax(-1),
                              current.sum(-1) / self.counts, error.abs().sum(-1).mean(1) / self.counts,
                              error.diff(dim=1).abs().sum(-1).mean(1) / self.counts), dim=-1)
        q_step = measured.diff(dim=1) * self.mask
        cmd_step = target.diff(dim=1) * self.mask
        motion = torch.stack((q_step.abs().sum(-1).mean(1) / self.counts,
                              cmd_step.abs().sum(-1).mean(1) / self.counts,
                              (q_step * cmd_step).sum(-1).mean(1) / self.counts), dim=-1)
        return motion, effort


def normalize_finger_motor(motion, effort):
    motion = motion / motion.new_tensor([.05, .05, .0025])
    effort = effort / effort.new_tensor([.10, .10, .10, .10, .05])
    return torch.cat((motion, effort), dim=-1).flatten(1).clamp(-4., 4.)


class VisualContactGeometry(nn.Module):
    """Sample signed convex half-space gaps for the mobile surfaces of each finger."""

    def __init__(self, geometry):
        super().__init__()
        for field in ('points', 'ancestors', 'axes', 'anchors', 'valid_points', 'planes', 'valid_planes', 'links'):
            self.register_buffer(field, geometry[field].clone())
        self.joint_order = geometry['joint_order'].tolist()
        self.link_count = int(geometry['links'].max()) + 1
        self.register_buffer('valid_links', (geometry['links'][..., None] == torch.arange(self.link_count)).any(1))

    def finger_points(self, q):
        """Evaluate rigid-body surface positions with product-of-exponentials FK."""
        points = self.points.expand(len(q), -1, -1, -1)
        cosine = q.cos()[..., None, None, None]
        sine = q.sin()[..., None, None, None]
        for j in self.joint_order:
            local = points - self.anchors[j]
            axis = self.axes[j].reshape(1, 1, 1, 3)
            along = (local * axis).sum(-1, keepdim=True) * axis
            rotated = along + cosine[:, j] * (local - along) + sine[:, j] * torch.linalg.cross(axis, local, dim=-1)
            points = torch.where(self.ancestors[j, None, :, :, None], rotated + self.anchors[j], points)
        return points

    def forward(self, q, position, orientation, mesh):
        """Return two [B,5] signed geometric estimates in metres."""
        return self.gaps(self.finger_points(q), position, orientation, mesh)

    def gaps(self, points, position, orientation, mesh):
        local = (points - position[:, None, None]) @ orientation[:, None]
        planes = self.planes[mesh]
        sides = torch.einsum('bfxd,bnd->bfxn', local, planes[..., :3]) + planes[:, None, None, :, 3]
        outside = sides.masked_fill(~self.valid_planes[mesh, None, None], -torch.inf).amax(-1)
        point_gap = outside.masked_fill(~self.valid_points, torch.inf).amin(-1)
        # For an entire rigid link, a face plane separates the hull only if its
        # nearest sampled point remains outside that same plane.
        minima = sides.new_full((*sides.shape[:2], self.link_count, sides.shape[-1]), torch.inf)
        indices = self.links[None, ..., None].expand_as(sides)
        actual_points = self.valid_points[None, ..., None]
        minima.scatter_reduce_(2, indices, sides.masked_fill(~actual_points, torch.inf), reduce='amin')
        separating = minima.masked_fill(~self.valid_planes[mesh, None, None], -torch.inf).amax(-1)
        face_gap = separating.masked_fill(~self.valid_links, torch.inf).amin(-1)
        return point_gap, face_gap


class ContactObservation:
    """Associate the delivered wrist pose with joints measured at its exposure."""

    def __init__(self, geometry, neutral, expiry_ticks, motor_joint_names=None):
        self.bias = ResetEncoderBias(neutral)
        self.geometry = VisualContactGeometry(geometry).to(neutral.device)
        self.motor = FingerMotorHistory(motor_joint_names).to(neutral.device) if motor_joint_names is not None else None
        self.expiry_ticks = expiry_ticks
        self.model = {key: tensor.detach().cpu().clone() for key, tensor in geometry.items()}

    def clear(self):
        self.bias.clear()

    def features(self, packet, proprioception, mesh, reset):
        from so3_rgb_task import rot6d_to_matrix

        calibrated = self.bias.correct(proprioception, reset).reshape(-1, 20, 21)
        verified = packet[:, 9] > .5
        rows = verified.nonzero().flatten()
        output = packet.new_zeros((len(packet), CONTACT_GEOMETRY_FEATURES))
        if rows.numel():
            received = packet[rows]
            age = (received[:, 10] * self.expiry_ticks).round().long()
            q = calibrated[rows, (9 - age).clamp(0, 9)] + self.bias.neutral
            position = received[:, :3] * .05
            rotation = rot6d_to_matrix(received[:, 3:9])
            upper, lower = self.geometry(q, position, rotation, mesh[rows])
            output[rows, :10] = torch.cat((upper, lower), dim=-1).clamp(-.03, .04) / .04
            output[rows, 10] = 1.
        if self.motor is not None:
            q = calibrated[:, :10] + self.bias.neutral
            motion, effort = self.motor(q, calibrated[:, 10:])
            motor = normalize_finger_motor(motion, effort)
            output = torch.cat((output, torch.where(verified[:, None], motor, 0.)), dim=-1)
        return output
