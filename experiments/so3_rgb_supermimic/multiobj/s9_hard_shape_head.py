"""Update the existing five visual shape rows while retaining the ordinary Adam layout."""

import torch

from s9_goal_curriculum import HARD_SHAPE_IDS


class HardShapeHeadOnly:
    def __init__(self, actor, optimizer):
        if not hasattr(actor, 'shape_weight') or not hasattr(actor, 'shape_bias'):
            raise ValueError('Head-only PPO requires the fixed24 visual shape residual actor')
        actor.base.requires_grad_(False)
        self.head = (actor.shape_weight, actor.shape_bias)
        self.protected = torch.tensor([s for s in range(24) if s not in HARD_SHAPE_IDS],
                                      device=actor.shape_weight.device)
        self.weights = [p.detach().index_select(0, self.protected) for p in self.head]
        self.moments = []
        for p in self.head:
            if p.size(0) != 24:
                raise ValueError('Expected 24 target-image shape rows')
            p.register_hook(lambda grad: grad.index_fill(0, self.protected, 0))
            self.moments.append({k: v.index_select(0, self.protected) for k, v in optimizer.state.get(p, {}).items()
                                 if torch.is_tensor(v) and v.shape == p.shape})

    @torch.no_grad()
    def restore(self, optimizer=None):
        # Adam may still move a zero-gradient row through inherited moments or
        # weight decay. Keep protected rows and their moments exactly as loaded.
        for p, weights, moments in zip(self.head, self.weights, self.moments, strict=True):
            p.index_copy_(0, self.protected, weights)
            if optimizer is not None:
                for name, value in optimizer.state[p].items():
                    if torch.is_tensor(value) and value.shape == p.shape:
                        if name in moments:
                            value.index_copy_(0, self.protected, moments[name])
                        else:
                            value.index_fill_(0, self.protected, 0)
