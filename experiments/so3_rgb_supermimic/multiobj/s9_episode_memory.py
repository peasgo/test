"""A streaming GRU residual and contiguous trajectory blocks for visual PPO."""

import torch
from torch import nn


MODES = ('reset_each_tick', 'carry')
WIDTH = 48
BLOCK = 32
# The original observation supplies ten joint and command frames, three
# delivered wrist packets, a visual goal, and the target-image class.
LATEST_JOINTS = slice(189, 210)
LATEST_COMMAND = slice(399, 420)
LATEST_WRIST = slice(442, 453)
WRIST_POSE = slice(442, 451)
GOAL = slice(453, 465)
SHAPE = slice(465, 489)


class EpisodeMemory(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f'Unknown visual episode memory mode {mode!r}')
        self.mode = mode
        self.gru = nn.GRU(21 + 21 + 11 + 24, WIDTH, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(WIDTH + 12, WIDTH), nn.Tanh(), nn.Linear(WIDTH, 21))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def zero(self, observation):
        return observation.new_zeros((observation.shape[0], WIDTH))

    def forward(self, obs, hidden):
        """Process a batch of uninterrupted fragments shaped (world, time, feature)."""
        features = torch.cat((obs[..., LATEST_JOINTS], obs[..., LATEST_COMMAND],
                              obs[..., LATEST_WRIST], obs[..., SHAPE]), dim=-1)
        if self.mode == 'carry':
            output, _ = self.gru(features.contiguous(), hidden.unsqueeze(0).contiguous())
        else:
            # Each frame starts independently at zero. Use the same recurrent
            # weights and readout as the carried-memory condition.
            single, _ = self.gru(features.flatten(0, 1)[:, None])
            output = single.reshape(*features.shape[:2], WIDTH)
        return self.readout(torch.cat((output, obs[..., GOAL]), dim=-1)), output[:, -1]


def pack_trajectory(data, active, hidden, resets):
    """Make contiguous per-world blocks, retaining the behavior-policy initial state."""
    ticks, worlds = active.shape
    if active[1:].logical_and(resets[1:]).any():
        raise ValueError('The full-episode memory rollout cannot contain a second active reset')
    blocks = (ticks + BLOCK - 1) // BLOCK
    padded = blocks * BLOCK

    def pack(tensor):
        if ticks < padded:
            tensor = torch.cat((tensor, tensor.new_zeros((padded - ticks, *tensor.shape[1:]))))
        return tensor.reshape(blocks, BLOCK, worlds, *tensor.shape[2:]).transpose(1, 2).flatten(0, 1)

    mask = pack(active)
    selected = mask.any(dim=1)
    mask = mask[selected]
    packed = {}
    sequence_obs = None
    for key, tensor in data.items():
        frames = pack(tensor)[selected]
        if key == 'obs':
            sequence_obs = frames
        packed[key] = frames[mask]
    indices = mask.long().flatten().cumsum(0).reshape_as(mask) - 1
    initial = hidden[::BLOCK].masked_fill(resets[::BLOCK, :, None], 0.).flatten(0, 1)[selected]
    packed['sequence'] = (sequence_obs, initial, mask, indices)
    return packed
