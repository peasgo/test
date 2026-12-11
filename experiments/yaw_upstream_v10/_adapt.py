"""Revo-specific adapters around the immutable upstream yaw task code."""
from __future__ import annotations

import torch

from in_hand_rotation_mjlab.world_model.gear_yaw import GearYaw


class RevoGearYaw(GearYaw):
    """Upstream reward/observation math with the temporary Revo lead vector."""

    def __init__(self, *args, max_lead: torch.Tensor, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_lead = max_lead

    def servo_torque(self, s2, cmd, plant):
        S, nj = self.S, self.nj
        G, Gd, Imax, Kt = plant[:, :nj], plant[:, nj:2 * nj], plant[:, 2 * nj:3 * nj], plant[:, 3 * nj:]
        q, qd = s2[..., S["q"]], s2[..., S["qd"]]
        limit = self.max_lead.to(device=q.device, dtype=q.dtype)
        lead = torch.clamp(cmd - q, -limit, limit)
        cur = torch.maximum(torch.minimum(G * lead - Gd * qd, Imax), -Imax)
        return Kt * cur


def context_full(env, read_plant, names):
    """Append the randomized PACE plant and episode delay to upstream context."""
    import torch
    from in_hand_rotation_mjlab.world_model import record as R

    base, base_names = R.context_full(env)
    plant = read_plant(env)
    delay = env.scene["robot"].actuators[0]._delay_pd_steps.to(torch.float32)[:, None]
    bias = env._v10_encoder_obs_bias
    full = torch.cat([base, plant, delay, bias], dim=-1)
    extra_names = list(names(plant.shape[1])) + ["pace.delay_pd_steps"] + [
        f"encoder_observation_bias[{j}]" for j in range(bias.shape[1])
    ]
    return full, base_names + extra_names

