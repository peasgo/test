"""Frame, pair symmetry and differentiability of the paired physical rotation return."""
import unittest

import torch

from s9_rgbd_actor import EXPERIMENTS
from branch_rotation import BranchRotation, summarize_actions
from so3_rgb_task import matrix_to_rot6d
from so3_task import quat_mul
from in_hand_rotation_mjlab.world_model.model import quat_exp
from mjlab.utils.lab_api.math import matrix_from_quat


class BranchRotationTest(unittest.TestCase):
    def test_pair_and_directional_gradient(self):
        H = 4
        actions = torch.zeros(1, H, 21)
        actions[0, :, 0] = 1
        direction = summarize_actions(actions)
        model = BranchRotation(dict(schema='s9_branch_rotation_v1', horizon=H, bandwidth=1.,
                                    mean=torch.zeros(51), scale=torch.ones(51), field_weight=torch.ones(51),
                                    training_context=torch.zeros(1,51), midpoint=torch.zeros(1,63),
                                    difference=direction, mean_dual=torch.zeros(1,3),
                                    difference_dual=torch.tensor([[1.,0.,0.]])))
        frame = quat_exp(torch.tensor([[0.,1.,.5]]))
        goal = quat_mul(quat_exp(torch.tensor([[.15,0.,0.]])), frame)
        s = torch.zeros(1,78)
        s[:,66:72] = matrix_to_rot6d(matrix_from_quat(frame))
        held = torch.zeros(1,21)
        gain = model.progress_gain(s, actions, held, goal)
        self.assertGreater(gain.item(),0)
        a = held[:,None].expand_as(actions).clone().requires_grad_()
        zero = model.progress_gain(s,a,held,goal)
        self.assertEqual(zero.item(), 0.)
        zero.sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertGreater(a.grad[0,:,0].sum().item(),0)
        self.assertEqual(a.grad[0,:,1:].abs().sum().item(),0.)
        x = torch.zeros(1,51)
        p,q = model.pair(x, actions, a.detach())
        qr,pr = model.pair(x, a.detach(), actions)
        torch.testing.assert_close(p,pr,rtol=0,atol=0)
        torch.testing.assert_close(q,qr,rtol=0,atol=0)


if __name__ == '__main__':
    unittest.main()
