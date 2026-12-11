"""Short-horizon orientation differences fitted to matched physical action interventions."""
import torch
from torch import nn

from so3_rgb_task import matrix_to_quat, rot6d_to_matrix
from so3_task import geodesic_error, quat_mul
from in_hand_rotation_mjlab.world_model.model import quat_exp


def summarize_actions(actions):
    """Encode early, late, and lag-weighted controls in their original 21-joint order."""
    h = actions.shape[-2]
    weights = torch.arange(h, 0, -1, device=actions.device, dtype=actions.dtype)
    weighted = (actions * weights[:, None]).sum(-2) / weights.sum()
    return torch.cat((weighted, .5 * actions[..., :h//2, :].mean(-2),
                      .5 * actions[..., h//2:, :].mean(-2)), -1)


class BranchRotation(nn.Module):
    def __init__(self, payload):
        super().__init__()
        if payload['schema'] != 's9_branch_rotation_v1':
            raise ValueError('Unsupported branch rotation checkpoint.')
        self.horizon = payload['horizon']
        self.bandwidth = payload['bandwidth']
        for key in ('mean', 'scale', 'field_weight', 'training_context', 'midpoint', 'difference',
                    'mean_dual', 'difference_dual'):
            self.register_buffer(key, payload[key])

    def pair(self, context, action, reference):
        """Predict both endpoint log rotations relative to their common start, in the hand frame."""
        x = ((context - self.mean) / self.scale).clamp(-3, 3) * self.field_weight
        kernel = .06 + torch.exp(-torch.cdist(x, self.training_context).square() / (x.shape[-1]*self.bandwidth))
        a, b = summarize_actions(action), summarize_actions(reference)
        midpoint = .5 * (a + b)
        mean = (kernel * (.5 + midpoint @ self.midpoint.T / 21)) @ self.mean_dual
        delta = (kernel * ((a-b) @ self.difference.T / 21)) @ self.difference_dual
        return mean + delta/2, mean - delta/2

    def progress_gain(self, start, actions, held_reference, physical_goal):
        if actions.shape[1] != self.horizon:
            raise ValueError('The action sequence must match the horizon used for the branch model.')
        context = torch.cat((start[:, :42], start[:, 63:66], start[:, 72:78]), -1)
        a, b = self.pair(context, actions, held_reference[:, None].expand_as(actions))
        q = matrix_to_quat(rot6d_to_matrix(start[:, 66:72]))
        return geodesic_error(quat_mul(quat_exp(b),q),physical_goal) - geodesic_error(quat_mul(quat_exp(a),q),physical_goal)
