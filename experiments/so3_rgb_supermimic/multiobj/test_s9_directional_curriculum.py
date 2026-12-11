import unittest

import torch

import s9_rgbd_actor  # Add the project SO(3) and observation packages to sys.path.
from s9_goal_curriculum import SIGNED_AXES, ShapeGoalCurriculum, signed_dominant_axis
from so3_rgb_task import matrix_to_quat, quat_to_matrix
from so3_task import axis_angle_quat, quat_mul


class DirectionalCurriculumTest(unittest.TestCase):
    def test_axis_matches_actual_physical_relative_target(self):
        gen = torch.Generator().manual_seed(9831)
        axes = torch.nn.functional.normalize(torch.randn(1536, 3, generator=gen),dim=1)
        q0 = torch.nn.functional.normalize(torch.randn(1536, 4, generator=gen),dim=1)
        angles = (25. + torch.rand(1536, generator=gen)*154.99).deg2rad()
        q_goal = quat_mul(axis_angle_quat(axes, angles), q0)
        delta = matrix_to_quat(quat_to_matrix(q_goal) @ quat_to_matrix(q0).mT)
        canonical = torch.where(delta[:,:1] < 0, -delta, delta)
        self.assertTrue(torch.equal(signed_dominant_axis(axes),signed_dominant_axis(canonical[:,1:])))
        self.assertEqual(SIGNED_AXES, ('-x','+x','-y','+y','-z','+z'))
        unit = torch.eye(3)
        self.assertEqual(signed_dominant_axis(torch.stack((-unit,unit),dim=1).flatten(0,1)).tolist(),list(range(6)))

    def test_full_replicas_are_still_balanced_and_have_all_angles(self):
        mesh = torch.arange(1536)%24
        axes = torch.nn.functional.normalize(torch.randn(1536,3,generator=torch.Generator().manual_seed(87401)),dim=1)
        basic = ShapeGoalCurriculum(180.,allow_nearer=True)
        curr = ShapeGoalCurriculum(180.,allow_nearer=True,by_axis=True)
        curr.ceiling[:] = torch.tensor([28.,35.,45.,85.,115.,175.])
        for update in (1,2):
            high,selection = curr.sample_ceiling(mesh,update,axes=axes)
            self.assertTrue(torch.equal(selection,basic.sample_ceiling(mesh,update)[1]))
            self.assertEqual(torch.bincount(mesh[selection]).tolist(), [32]*24)
            self.assertEqual(torch.bincount(mesh[~selection]).tolist(), [32]*24)
            self.assertTrue((high[~selection]==180).all())
            self.assertTrue((curr.lower_bound(25.,high)[~selection]==25.).all())
            self.assertTrue(torch.equal(high[selection],curr.ceiling[mesh[selection],signed_dominant_axis(axes[selection])]))
            self.assertTrue((curr.lower_bound(25.,high)[selection]>=18.).all())

    def test_only_selected_trials_update_their_exact_shape_and_axis(self):
        c = ShapeGoalCurriculum(180.,allow_nearer=True,by_axis=True)
        def advance(n):
            # The unselected full-range +Z group must never contribute a hit or trial.
            objects=torch.full((3*n,),19)
            axes=torch.tensor([[-1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]).repeat_interleave(n,0)
            selected=torch.tensor([True,True,False]).repeat_interleave(n)
            succeeded=torch.tensor([True,False,True]).repeat_interleave(n)
            c.update(objects, selected,succeeded,axes=axes)
        advance(15)
        self.assertEqual(c.ceiling[19].tolist(), [45.]*6)
        self.assertEqual(c.trials[19].tolist(),[15,0,0,15,0,0])
        advance(1)
        self.assertEqual(c.ceiling[19].tolist(),[65.,45.,45.,35.,45.,45.])
        self.assertEqual(c.trials.sum().item(),0)
        advance(16)
        self.assertEqual(c.ceiling[19].tolist(),[85.,45.,45.,28.,45.,45.])
        self.assertEqual(c.ceiling[18].tolist(),[45.]*6)
        advance(3)
        fresh=ShapeGoalCurriculum(180.,allow_nearer=True,by_axis=True)
        fresh.load_state_dict(c.state_dict())
        for k,v in c.state_dict().items():self.assertTrue(torch.equal(v,fresh.state_dict()[k]))
        old=ShapeGoalCurriculum(180.,allow_nearer=True)
        self.assertEqual(old.ceiling.shape,(24,))
        with self.assertRaises(ValueError):old.load_state_dict(c.state_dict())
        with self.assertRaises(ValueError):c.sample_ceiling(torch.arange(24),1)

if __name__ == '__main__':
    unittest.main()
