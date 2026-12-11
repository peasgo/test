"""Run one frozen motor policy per episode using the original optical goal class."""

from torch import nn
import torch

from s9_goal_curriculum import HARD_SHAPE_IDS
from s9_shape_residual import BASE_OBS_DIM, SHAPE_CLASSES


class ClassRoutedActor(nn.Module):
    def __init__(self, ordinary, specialist):
        super().__init__()
        self.ordinary = ordinary
        self.specialist = specialist
        self.obs_dim = ordinary.obs_dim
        self.act_dim = ordinary.act_dim
        if self.obs_dim != BASE_OBS_DIM + SHAPE_CLASSES or self.obs_dim != specialist.obs_dim:
            raise ValueError('Expected the same standard shape-aware observation in both visual policies')
        if self.act_dim != specialist.act_dim:
            raise ValueError('Routed actor joint dimensions differ')
        selected = torch.zeros(SHAPE_CLASSES, dtype=torch.bool)
        selected[list(HARD_SHAPE_IDS)] = True
        self.register_buffer('specialist_classes', selected)

    def selects_specialist(self, one_hot):
        return self.specialist_classes[one_hot.argmax(-1)]

    def action_logits(self, observation):
        regular = self.ordinary.action_logits(observation)
        use_specialist = self.selects_specialist(observation[:, BASE_OBS_DIM:BASE_OBS_DIM+SHAPE_CLASSES])
        if use_specialist.any():
            candidate = self.specialist.action_logits(observation)
            return torch.where(use_specialist[:, None], candidate, regular)
        return regular

    def forward(self, observation):
        return self.action_logits(observation).tanh()
