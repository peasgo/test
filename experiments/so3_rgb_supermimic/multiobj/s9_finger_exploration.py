"""Temporally correlated Gaussian sampling in the coordinated finger subspace."""

import math

import torch
from torch.nn import functional as F

def orthogonal_finger_basis(joint_names, device):
    from multiobj.s9_synergy import finger_basis

    basis = F.normalize(finger_basis(joint_names), dim=-1)
    if not torch.allclose(basis @ basis.mT, torch.eye(len(basis)), atol=1e-6, rtol=0.):
        raise ValueError('Coordinated exploration requires the full orthogonal Revo3 finger basis')
    return basis.to(device)


def finger_projection(joint_names, device):
    basis = orthogonal_finger_basis(joint_names, 'cpu')
    return (basis.mT @ basis).to(device)


def coordinated_pulse_sequence(basis, starts, ticks, rms, generator, *, ordered):
    """Create four equal-duration finger pulses with the same two axes and doses."""
    if ticks < 4 or ticks % 4 or len(basis) < 2:
        raise ValueError('Finger sequences require four equal blocks and two independent directions')
    noise = torch.randn((starts, 2, len(basis)), device=basis.device, dtype=basis.dtype, generator=generator)
    a, b = noise.unbind(1)
    a = F.normalize(a, dim=-1)
    b = F.normalize(b - (a * b).sum(-1, keepdim=True) * a, dim=-1)
    scale = rms * math.sqrt(basis.shape[-1])
    a, b = scale * (a @ basis), scale * (b @ basis)
    blocks = (a, b, -a, -b) if ordered else (a, -a, b, -b)
    return torch.stack(blocks, dim=1).repeat_interleave(ticks // 4, dim=1)


def contact_finger_scales(contact, role):
    """Redistribute finger innovation across visible support while preserving total variance."""
    from multiobj.s9_visual_contact_geometry import CONTACT_GEOMETRY_FEATURES

    gap = .04 * (.7 * contact[:, :5] + .3 * contact[:, 5:10])
    motor = contact[:, CONTACT_GEOMETRY_FEATURES:].reshape(-1, 5, 8)
    tracking_error = motor[:, :, 3].clamp(0., 2.)
    support = torch.sigmoid((.004 - gap) / .004 + .5 * tracking_error)
    centered = support - support.mean(-1, keepdim=True)
    emphasis = contact.new_tensor([0., .65, 1., -.65])[role, None]
    available = contact[:, 10:11]
    flexion = 1. + emphasis * available * centered
    flexion = flexion / flexion.square().mean(-1, keepdim=True).sqrt()
    return torch.cat((flexion, torch.ones_like(flexion[:, :2])), dim=-1)


def project_previous(residual, projection, continued, rho, scale_ratio=None, basis=None):
    if basis is not None:
        coefficients = residual @ basis.mT
        if scale_ratio is not None:
            coefficients = coefficients * scale_ratio
        return rho * (coefficients @ basis) * continued[:, None]
    projected = rho * (residual @ projection) * continued[:, None]
    return projected if scale_ratio is None else projected * scale_ratio[:, None]


def scale_finger_innovation(noise, projection, continued, rho, *, inverse=False, multiplier=None, basis=None):
    """Scale the projected component only, or whiten it for Gaussian likelihood/KL."""
    scale = math.sqrt(1. - rho * rho)
    if basis is not None:
        projected = torch.where(continued[:, None], scale * multiplier, multiplier)
        factor = (projected.reciprocal() if inverse else projected) - 1.
        return noise + (((noise @ basis.mT) * factor) @ basis)
    if multiplier is not None:
        projected_scale = torch.where(continued, scale * multiplier, multiplier)
        factor = (projected_scale.reciprocal() if inverse else projected_scale) - 1.
        return noise + factor[:, None] * (noise @ projection)
    factor = (1. / scale if inverse else scale) - 1.
    return noise + factor * (noise @ projection) * continued[:, None]
