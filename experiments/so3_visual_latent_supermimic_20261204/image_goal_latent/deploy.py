"""Torch-only recurrent policy. Images are float RGB in [0,1] and signed palm-relative depth."""
import math

import torch
from torch import nn


class SensorEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(
            nn.Conv2d(4, 24, 5, 2, 2), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 48, 3, 2, 1), nn.GroupNorm(6, 48), nn.SiLU(),
            nn.Conv2d(48, 64, 3, 2, 1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(), nn.Linear(64 * 12, 128), nn.LayerNorm(128))
        self.memory = nn.GRUCell(128 + 63, 256)

    def encode_image(self, image):
        # The fixed 96 x 128 D405 calibration uses the same palm ROI for both streams.
        if image.size(-2) != 96 or image.size(-1) != 128 or image.size(-3) != 4:
            raise ValueError("Expected a 4 x 96 x 128 RGB-delta-depth image")
        crop = image[:, :, :80, 16:112]
        return self.visual(torch.cat((crop[:, :3] * 2 - 1, crop[:, 3:]), dim=1))

    def encode_goal(self, image):
        return self.encode_image(image)

    def fuse(self, visual, proprio, memory):
        return self.memory(torch.cat((visual, proprio), dim=-1), memory)

    def forward(self, image, proprio, memory):
        return self.fuse(self.encode_image(image), proprio, memory)


class GoalInteraction(nn.Module):
    def __init__(self, goal_dim, latent_dim=256):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(latent_dim,192),nn.LayerNorm(192))
        self.goal = nn.Sequential(nn.Linear(goal_dim,192),nn.LayerNorm(192))
        self.action = nn.Sequential(nn.Linear(384,192),nn.ELU(),nn.Linear(192,21))
        self.gain = nn.Parameter(torch.zeros(()))
        for layer in self.modules():
            if isinstance(layer,nn.Linear):
                nn.init.orthogonal_(layer.weight,gain=.40 if layer is self.action[-1] else math.sqrt(2))
                nn.init.zeros_(layer.bias)

    def forward(self,state,goal):
        current,desired = self.state(state),self.goal(goal)
        relation = torch.cat((current*desired,desired-current),dim=-1)
        return self.gain.tanh()*self.action(relation)


class Actor(nn.Module):
    def __init__(self, goal_dim=128, goal_interaction=False, latent_dim=256):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(latent_dim + goal_dim, 256), nn.ELU(),
                                    nn.Linear(256, 192), nn.ELU(), nn.Linear(192, 21))
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=0.40 if layer is self.layers[-1] else math.sqrt(2))
                nn.init.zeros_(layer.bias)
        with torch.random.fork_rng(devices=[]):
            self.goal_interaction = GoalInteraction(goal_dim, latent_dim) if goal_interaction else None

    def forward(self, state, goal):
        pre = self.layers(torch.cat((state, goal), dim=-1))
        if self.goal_interaction is not None:
            pre = pre + self.goal_interaction(state,goal)
        return pre.tanh(), pre


class ImageGoalPolicy(nn.Module):
    def __init__(self, encoder=None, actor=None):
        super().__init__()
        self.encoder = SensorEncoder() if encoder is None else encoder
        self.actor = Actor() if actor is None else actor

    @torch.jit.export
    def encode_goal(self, image):
        return self.encoder.encode_goal(image)

    @torch.jit.export
    def step(self, image, proprio, goal_feature, previous_memory):
        memory = self.encoder(image, proprio, previous_memory)
        action, _ = self.actor(memory, goal_feature)
        return action, memory

    def forward(self, image, proprio, goal_image, previous_memory):
        return self.step(image, proprio, self.encode_goal(goal_image), previous_memory)
