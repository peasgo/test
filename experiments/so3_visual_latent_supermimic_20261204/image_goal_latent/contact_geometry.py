"""Read hand-object contact geometry from public latent observations in Stage 2."""
import torch
from torch import nn
from torch.nn import functional as F

from learning import average, normalized_mlp


GROUPS = 6
LEVER_SCALE = .04


class ContactGeometryReadout(nn.Module):
    """Predict contact presence, a COM-relative lever arm, and the mean contact normal."""
    def __init__(self, latent_dim):
        super().__init__()
        self.geometry = normalized_mlp(latent_dim, (128,), GROUPS * 7)

    def forward(self, latent):
        return self.geometry(latent).unflatten(-1, (GROUPS, 7))


class ContactActionResidual(nn.Module):
    """Map a latent estimate of contact geometry and the next command to an angular residual."""
    def __init__(self, basis):
        super().__init__()
        self.register_buffer("basis", basis.detach().clone())
        self.command_force = nn.Linear(21, GROUPS * 3, bias=False)
        self.gain = nn.Linear(basis.size(1), GROUPS * 3)
        self.normal_gain = nn.Parameter(torch.zeros(GROUPS, 1))
        self.output = nn.Linear(GROUPS * 3, basis.size(0), bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, latent, action, geometry):
        strength = 1. + self.gain(latent).tanh()
        force = (self.command_force(action) * strength).unflatten(-1, (GROUPS, 3))
        normal = F.normalize(geometry[..., 4:7], dim=-1, eps=1e-4)
        normal_force = (force * normal).sum(dim=-1, keepdim=True) * normal
        force = force + self.normal_gain.tanh() * normal_force
        moment = torch.linalg.cross(geometry[..., 1:4], force)
        moment = geometry[..., :1].sigmoid() * moment
        return self.output(moment.flatten(-2)) @ self.basis, moment.sum(dim=-2)


def contact_geometry_loss(prediction, target, valid):
    active = target[..., 0] > 0
    mask = valid[..., None].expand_as(active)
    contact = F.binary_cross_entropy_with_logits(prediction[..., 0], active.float(), reduction="none")
    contact = average(contact, mask)
    lever = F.smooth_l1_loss(prediction[..., 1:4], target[..., 1:4] / LEVER_SCALE,
                             beta=.25, reduction="none").mean(dim=-1)
    normal = F.smooth_l1_loss(prediction[..., 4:7], target[..., 4:7],
                              beta=.25, reduction="none").mean(dim=-1)
    geometry = average(lever + .5 * normal, mask & active)
    return contact + geometry


def contact_geometry_pair_loss(prediction, target, held):
    """Calibrate changes caused by the two commands when both corresponding contacts survive."""
    present = target[..., 0] > 0
    common = held.all(dim=1)[..., None] & present.all(dim=1)
    shift = (target[:, 0, ..., 1:4] - target[:, 1, ..., 1:4]) / LEVER_SCALE
    change = prediction[:, 0, ..., 1:4] - prediction[:, 1, ..., 1:4]
    error = F.smooth_l1_loss(change, shift, beta=.25, reduction="none").mean(dim=-1)
    return average(error, common)


def contact_branch_loss(readout, start, observed, predicted, sample):
    initial = sample["start_contact_geometry"]
    target = sample["next_contact_geometry"]
    valid = (sample["valid"] & ~sample["drop"]).cumprod(dim=2).bool()
    valid &= sample["observed_valid"]
    visible = readout(observed)
    imagined = readout(predicted)
    start_loss = contact_geometry_loss(readout(start), initial, valid[..., 0].any(dim=1))
    real_loss = contact_geometry_loss(visible, target, valid) + .25 * contact_geometry_pair_loss(visible, target, valid)
    future_loss = contact_geometry_loss(imagined, target, valid) + .25 * contact_geometry_pair_loss(
        imagined, target, valid)
    return (start_loss + real_loss + future_loss) / 3.
