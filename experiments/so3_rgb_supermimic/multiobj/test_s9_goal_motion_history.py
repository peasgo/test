"""Test causal history masks, reset handling and the normal policy entry point."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from s9_rgbd_actor import Actor, OpticalPose, S9RGBDActor
from multiobj.s9_goal_motion_history import FEATURES, HISTORY_KIND, GoalMotionHistory
from multiobj.s9_shape_residual import BASE_OBS_DIM, SHAPE_CLASSES
from so3_rgb_task import matrix_to_quat, matrix_to_rot6d, so3_exp


def rotations(degrees):
    axes = torch.tensor([[degrees, 0., 0.], [0., degrees, 0.]])
    return so3_exp(axes.deg2rad())


class TestGoalMotionHistory(unittest.TestCase):
    def test_delivered_lags_respect_freshness_and_per_stream_reset(self):
        history = GoalMotionHistory()
        goal = matrix_to_quat(rotations(90.))
        for tick in range(33):
            packet = torch.zeros(2, 11)
            packet[:, 3:9] = matrix_to_rot6d(rotations(2. * tick))
            packet[:, :3] = tick / 100.
            fresh = torch.tensor([True, tick != 0 and tick != 20])
            reset = torch.tensor([False, tick == 31])
            features = history.update(packet, fresh, goal, reset)
            if tick == 10:
                torch.testing.assert_close(features[0, 9], torch.tensor(20. / 180.), atol=2.e-6, rtol=0.)
                self.assertEqual(features[0, 13], 1.)
                self.assertEqual(features[1, 3:14].count_nonzero(), 0)
            if tick == 20:
                self.assertEqual(features[1, 1:].count_nonzero(), 0)
            if tick == 30:
                torch.testing.assert_close(features[0, 20], torch.tensor(60. / 180.), atol=2.e-6, rtol=0.)
                self.assertEqual(features[0, 24], 1.)
                self.assertEqual(features[1, 3:].count_nonzero(), 0)
            if tick == 31:
                self.assertEqual(features[0, 24], 1.)
                self.assertEqual(features[1].count_nonzero(), 0)
        self.assertEqual(features.shape, (2, FEATURES))

    def test_goal_change_restarts_progress_without_restarting_episode_time(self):
        trail = GoalMotionHistory()
        current = torch.cat((torch.zeros(2, 3), matrix_to_rot6d(rotations(20.))), -1)
        goal = matrix_to_quat(rotations(50.))
        flag = torch.ones(2, dtype=torch.bool)
        for _ in range(31):
            values = trail.update(current, flag, goal, ~flag)
        self.assertTrue(values[:, 24].bool().all())
        goal[0] = matrix_to_quat(rotations(75.))[0]
        goal[1] = -goal[1]  # The same SO(3) goal in the other quaternion hemisphere.
        values = trail.update(current, flag, goal, ~flag)
        torch.testing.assert_close(values[:, 0], torch.full((2,), 31 / 160))
        self.assertEqual(values[0, 1:].count_nonzero(), 0)
        self.assertEqual(values[1, 13], 1.)
        self.assertEqual(values[1, 24], 1.)
        self.assertGreater(values[1, 1], 0.)

    def test_normal_checkpoint_keeps_exact_initial_actions_and_loads_trained_memory(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(OpticalPose, '__init__', return_value=None),
            patch.object(OpticalPose, 'to', return_value=None),
            patch('s9_rgbd_actor.Fixed24Readout.load'),
        ):
            base = Actor(BASE_OBS_DIM, 21, (8,))
            manifest = base.checkpoint(recipe='revo3_so3_optb_supermimic', cube_pose_history_frames=3,
                                       action='normalized_joint_position_delta', physics_dt_s=.005,
                                       physics_substeps=10, delta_max_rad=.07, joint_names=list(map(str, range(21))),
                                       cube_pose_camera={'expiry_s': .25, 'maximum_delay_steps': 2})
            path = Path(directory) / 'actor.pt'
            torch.save(manifest, path)
            legacy = S9RGBDActor(path, shape_residual=True)
            history = S9RGBDActor(path, goal_motion_history=True)
            proprio = torch.randn(2, 420)
            shapes = F.one_hot(torch.tensor([1, 7]), SHAPE_CLASSES).float()
            goal = matrix_to_quat(rotations(65.))
            measured = torch.cat((torch.zeros(2, 3), matrix_to_rot6d(rotations(0.))), -1)
            present = torch.ones(2, dtype=torch.bool)
            for ctrl in (legacy, history):
                ctrl._target_image_shape = shapes
                ctrl.observe_capture(measured, present, proprio, goal, present)
            old = legacy.observe_capture(measured, present, proprio, goal, ~present)
            extra = history.observe_capture(measured, present, proprio, goal, ~present)
            self.assertTrue(torch.equal(extra[:, :legacy.actor.obs_dim], old))
            self.assertTrue(torch.equal(history.action_logits(extra), legacy.action_logits(old)))
            self.assertEqual(history.normalized_observation(extra).shape, extra.shape)
            with torch.no_grad():
                history.actor.goal_motion_head[-1].bias[0] = .2
            saved = history.actor_checkpoint_config()
            self.assertEqual(saved['goal_motion_history'], HISTORY_KIND)
            torch.save(dict(manifest, **saved), path)
            restored = S9RGBDActor(path)
            self.assertTrue(torch.equal(restored.action_logits(extra), history.action_logits(extra)))
            self.assertFalse(torch.equal(restored.action_logits(extra), legacy.action_logits(old)))


if __name__ == '__main__':
    unittest.main()
