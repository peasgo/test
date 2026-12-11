"""The upstream episode sampler with optional host storage for the replay ring."""

import torch

from in_hand_rotation_mjlab.world_model.replay import Replay as UpstreamReplay


class HostTensor:
    def __init__(self, tensor, device):
        self.tensor = tensor
        self.device = device

    def __getitem__(self, key):
        if isinstance(key, tuple):
            key = tuple(item.cpu() if torch.is_tensor(item) else item for item in key)
        elif torch.is_tensor(key):
            key = key.cpu()
        return self.tensor[key].to(self.device)

    def __setitem__(self, key, value):
        self.tensor[key] = value.detach().cpu()


class Replay(UpstreamReplay):
    def __init__(self, *dimensions, device, d_plant, storage, record_self_contact=False, relay_aux_dim=0):
        super().__init__(*dimensions, device=storage, d_plant=d_plant)
        if record_self_contact:
            self.self_contact = torch.empty((self.L, self.N), device=storage)
        if relay_aux_dim > 0:
            self.relay_aux = torch.zeros((self.L, self.N, relay_aux_dim), device=storage)
        self.device = device
        if torch.device(storage) != torch.device(device):
            for name, value in vars(self).copy().items():
                if torch.is_tensor(value):
                    setattr(self, name, HostTensor(value, device))

    def termination_pool(self):
        done = self.done.tensor if isinstance(self.done, HostTensor) else self.done
        return (done == 1).nonzero().to(self.device)

    def has_window(self, length):
        ages = self.ep_step.tensor if isinstance(self.ep_step, HostTensor) else self.ep_step
        if self.G <= length:
            return False
        first = max(0, self.G - self.L) + length - 1
        if self.G <= self.L:
            return bool((ages[first:self.G] >= length - 1).any())
        if first // self.L == (self.G - 1) // self.L:
            return bool((ages[first % self.L:(self.G - 1) % self.L + 1] >= length - 1).any())
        return bool((ages[first % self.L:] >= length - 1).any() or
                    (ages[:self.G % self.L] >= length - 1).any())
