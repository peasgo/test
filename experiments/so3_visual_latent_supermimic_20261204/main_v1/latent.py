from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, outputs))


class Observation(NamedTuple):
    rgb: torch.Tensor
    proprioception: torch.Tensor
    reset: torch.Tensor
    goal: torch.Tensor


class ObservationEncoder(nn.Module):
    def __init__(self, prop_dim, latent_dim):
        super().__init__()
        self.latent_dim = latent_dim
        self.camera = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.GroupNorm(4, 48), nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(), nn.Linear(48 * 12, 96), nn.LayerNorm(96),
        )
        self.proprio = mlp(prop_dim, 64, 48)
        self.fusion = nn.GRUCell(96 + 48, latent_dim)

    def forward(self, image, proprioception, reset):
        batch, steps = image.shape[:2]
        visual = self.camera(image.flatten(0, 1).float().div(255).sub(0.5))
        prop = self.proprio(proprioception.flatten(0, 1))
        features = torch.cat((visual, prop), dim=-1).unflatten(0, (batch, steps))
        latent = visual.new_zeros(batch, self.latent_dim)
        history = []
        for feature, restart in zip(features.unbind(1), reset.unbind(1)):
            latent = self.fusion(feature, latent.masked_fill(restart[:, None], 0.0))
            history.append(latent)
        return torch.stack(history, dim=1)


class VisualActor(nn.Module):
    def __init__(self, encoder, action_head):
        super().__init__()
        self.encoder = encoder
        self.action_head = action_head

    def forward(self, observation: Observation):
        latent = self.encoder(observation.rgb, observation.proprioception, observation.reset)[:, -1]
        return self.action_head(torch.cat((latent, observation.goal), dim=-1)).tanh()

    @classmethod
    def from_file(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        config = checkpoint["config"]
        model = cls(
            ObservationEncoder(config["prop_dim"], config["latent"]),
            mlp(config["latent"] + 6, 192, config["action_dim"]),
        ).to(device)
        model.load_state_dict(checkpoint["actor"])
        return model.eval(), config


class LatentModel(nn.Module):
    def __init__(self, prop_dim, action_dim, state_dim, latent_dim=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = ObservationEncoder(prop_dim, latent_dim)
        self.transition = mlp(latent_dim + action_dim, 192, latent_dim + 1)
        self.decoder = mlp(latent_dim, 192, state_dim)
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_scale", torch.ones(state_dim))

    def step(self, latent, action):
        change, drop_logit = self.transition(torch.cat((latent, action), dim=-1)).split((self.latent_dim, 1), dim=-1)
        return latent + 0.25 * change.tanh(), drop_logit.squeeze(-1)

    def physical(self, latent):
        return self.decoder(latent) * self.state_scale + self.state_mean


class Policy(nn.Module):
    def __init__(self, latent_dim, action_dim):
        super().__init__()
        self.actor = mlp(latent_dim + 6, 192, action_dim)
        self.value = mlp(latent_dim + 6, 192, 1)
        nn.init.uniform_(self.actor[-1].weight, -0.003, 0.003)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self, latent, goal):
        return self.actor(torch.cat((latent, goal), dim=-1)).tanh()

    def critic(self, latent, goal):
        return self.value(torch.cat((latent, goal), dim=-1)).squeeze(-1)


def masked_mean(value, valid):
    return (value * valid).sum() / valid.sum().clamp_min(1)


def state_error(predicted, target, state_slices):
    residual = F.smooth_l1_loss(predicted, target, reduction="none")
    return residual.mean(-1) + residual[..., state_slices.obj].mean(-1) + residual[..., state_slices.or6].mean(-1)


def world_loss(model, batch, history, state_slices):
    image, prop, state, terminal_state, actions, done, drop, reset = batch[:8]
    latent = model.encoder(image, prop, reset)
    first = history - 1
    current = latent[:, first]
    decoded = model.decoder(current)
    state_target = (state[:, first] - model.state_mean) / model.state_scale
    current_loss = state_error(decoded, state_target, state_slices).mean()
    active = torch.ones_like(done[:, first], dtype=torch.bool)
    prediction, alignment, termination, rotation_change = [], [], [], []
    orientation = state_slices.or6
    rotation_scale = model.state_scale[orientation]
    for index in range(first, actions.size(1) - 1):
        current, drop_logit = model.step(current, actions[:, index])
        target = (terminal_state[:, index] - model.state_mean) / model.state_scale
        predicted = model.decoder(current)
        prediction.append(masked_mean(state_error(predicted, target, state_slices), active))
        predicted_change = (predicted[:, orientation] - decoded[:, orientation]) * rotation_scale
        actual_change = terminal_state[:, index, orientation] - state[:, index, orientation]
        change_loss = F.smooth_l1_loss(5.0 * predicted_change, 5.0 * actual_change, reduction="none", beta=0.1)
        rotation_change.append(masked_mean(change_loss.mean(-1), active))
        decoded = predicted
        classification = F.binary_cross_entropy_with_logits(drop_logit, drop[:, index].float(), reduction="none")
        termination.append(masked_mean(classification, active))
        active = active & ~done[:, index]
        error = (current - latent[:, index + 1].detach()).square().mean(-1)
        alignment.append(masked_mean(error, active))
    pieces = torch.stack((current_loss, torch.stack(prediction).mean(), torch.stack(alignment).mean(),
                          torch.stack(termination).mean(), torch.stack(rotation_change).mean()))
    loss = pieces @ pieces.new_tensor((1.0, 1.0, 0.2, 0.2, 1.0))
    return loss, pieces.detach()
