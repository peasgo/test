"""Estimate residual hand-frame translation from one optical capture and joint measurements."""

import torch
from torch import nn


class PositionCalibration(nn.Module):
    kind = 'fixed24_capture_position_residual_v1'

    def __init__(self):
        super().__init__()
        self.register_buffer('feature_mean', torch.zeros(51))
        self.register_buffer('feature_std', torch.ones(51))
        self.net = nn.Sequential(nn.Linear(75, 128), nn.SiLU(), nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, measurement, joints, optical_shape):
        # measurement is [position / 0.05 m, rotation6d]. Joint angles are in radians.
        features = torch.cat((measurement, joints), -1)
        normalized = ((features - self.feature_mean) / self.feature_std).clamp(-6., 6.)
        raw = self.net(torch.cat((normalized, optical_shape), -1)) * .01
        return raw * (.030 / raw.norm(dim=-1, keepdim=True).clamp_min(.030))

    def checkpoint(self):
        return dict(kind=self.kind, state_dict={k: v.detach().cpu() for k,v in self.state_dict().items()})

    @classmethod
    def load(cls, data, device):
        if data['kind'] != cls.kind:
            raise ValueError('Unknown wrist position calibration')
        net = cls()
        net.load_state_dict(data['state_dict'])
        return net.to(device).eval().requires_grad_(False)
