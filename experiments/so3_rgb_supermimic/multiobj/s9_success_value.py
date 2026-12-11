"""Training-time probability of first success before the eight-second deadline."""

import torch
from torch import nn
from torch.nn import functional as F

from so3_rgb_task import matrix_to_quat, quat_to_matrix, rot6d_to_matrix, state_slices_rot6d
from so3_task import geodesic_error


HORIZON = 160
CHECKPOINT_KIND = 'fixed24_physical_success_value_v1'


def features(state, initial, goal, shape, tick):
    sl = state_slices_rot6d(21)
    orientation = rot6d_to_matrix(state[..., sl.or6])
    relative = quat_to_matrix(goal) @ orientation.mT
    error = geodesic_error(matrix_to_quat(orientation), goal) / torch.pi
    base = torch.cat((error[:, None], (1 - tick / HORIZON)[:, None], F.one_hot(shape, 24)), dim=-1)
    dynamics = torch.cat((state, relative[:, :, :2].reshape(-1, 6), state[:, sl.oq] - initial[:, sl.oq],
                          state[:, sl.cmd] - state[:, sl.jq]), dim=-1)
    return base, torch.cat((base, dynamics), dim=-1)


class SuccessValue(nn.Module):
    def __init__(self, examples):
        super().__init__()
        self.register_buffer('center', examples.mean(0))
        self.register_buffer('scale', examples.std(0, unbiased=False).clamp_min(1.e-4))
        self.net = nn.Sequential(nn.Linear(examples.shape[1], 128), nn.SiLU(), nn.Linear(128, 96), nn.SiLU(),
                                 nn.Linear(96, 1))

    def forward(self, x):
        return self.net(((x - self.center) / self.scale).clamp(-8., 8.)).squeeze(-1)


def load_success_values(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['spec'] != CHECKPOINT_KIND:
        raise ValueError('Incompatible first-success value checkpoint')
    models = {}
    for key, state in checkpoint['models'].items():
        model = SuccessValue(state['center'][None])
        model.load_state_dict(state)
        models[key] = model.to(device).eval().requires_grad_(False)
    return models
