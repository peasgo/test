"""Regression tests for optical shape selection, actor compatibility and trainable action logits."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch.nn import functional as F

from s9_rgbd_actor import Actor, OpticalPose, S9RGBDActor
from multiobj.s9_shape_residual import (BASE_OBS_DIM, COMMAND_HISTORY_RESIDUAL_KIND, DIRECTION_HEAD_KIND,
                                        COMMAND_MOTION_RESIDUAL_KIND, EARLY_SHAPE_KIND, GOAL_STEERING_KIND,
                                        MOTION_FEEDBACK_KIND,
                                        SHAPE_CLASSES, SHAPE_GEOMETRY_DIM, WAYPOINT_MIXTURE_KIND, ShapeResidualActor,
                                        goal_direction_weights, motion_feedback_features, steered_goal_observation,
                                        waypoint_observation)
from so3_rgb_task import matrix_to_rot6d, rot6d_to_matrix, so3_exp


class TestShapeResidual(unittest.TestCase):
    def test_early_geometry_starts_identical_and_changes_shared_hidden_layers(self):
        actor = ShapeResidualActor(Actor(BASE_OBS_DIM, 21, (32, 12)))
        obs = torch.cat((torch.randn(1, BASE_OBS_DIM).expand(2, -1), F.one_hot(torch.tensor([2, 4]), SHAPE_CLASSES)), -1)
        original = actor.action_logits(obs).detach()
        geometry = torch.zeros(SHAPE_CLASSES, SHAPE_GEOMETRY_DIM)
        geometry[4, 0] = 1.
        actor.enable_early_shape(geometry)
        self.assertTrue(torch.equal(original, actor.action_logits(obs)))
        actor.action_logits(obs).sum().backward()
        self.assertGreater(actor.early_shape.weight.grad.abs().sum().item(), 0.)
        with torch.no_grad():
            actor.early_shape.weight.add_(.05 * actor.early_shape.weight.grad)
        output = actor.action_logits(obs)
        self.assertTrue(torch.equal(original[0], output[0]))
        self.assertFalse(torch.equal(original[1], output[1]))

    def test_residual_is_initially_exact_and_learns_per_shape(self):
        base = Actor(BASE_OBS_DIM, 21, (32, 12))
        actor = ShapeResidualActor(base)
        base_obs = torch.randn(5, BASE_OBS_DIM)
        shape = torch.tensor([2, 4, 2, 2, 4])
        obs = torch.cat((base_obs, F.one_hot(shape, SHAPE_CLASSES)), -1)
        self.assertTrue(torch.equal(actor(obs), base(base_obs)))
        with torch.no_grad():
            actor.shape_bias[2, 0] = .5
        self.assertTrue(torch.equal(actor(obs)[shape == 4], base(base_obs)[shape == 4]))
        self.assertTrue((actor(obs)[shape == 2, 0] > base(base_obs)[shape == 2, 0]).all())
        actor(obs).sum().backward()
        self.assertGreater(actor.shape_weight.grad[2].abs().sum().item(), 0)
        self.assertEqual(actor.shape_weight.grad[1].abs().sum().item(), 0)

    def test_target_image_selects_shape_and_partial_replacement(self):
        # Pixel values identify distinct synthetic images in this sensor stub.
        backend = MagicMock()
        backend.batch_size = 2
        def encode(image):
            pix = image[:, 0, 0, 0].long()
            rot = torch.eye(3).flatten().repeat(len(image), 1)
            return rot, dict(accepted=pix == 3, candidate_mesh=torch.where(pix == 3, 11, -1))
        backend.encode_with_info.side_effect = encode
        backend.core.kernels.side_effect = lambda im: (None, None, F.one_hot(im[:, 0, 0, 0].long(), 24))
        ctrl = S9RGBDActor.__new__(S9RGBDActor)
        ctrl.shape_residual, ctrl._target_image_shape = True, None
        ctrl.optics = SimpleNamespace(vision=SimpleNamespace(backend=backend))
        goal_images = torch.tensor([3., 5., 8.]).view(-1, 1, 1, 1)
        q = ctrl.encode_goal(goal_images)
        self.assertEqual(q.shape, (3, 4))
        self.assertEqual(ctrl._target_image_shape.argmax(-1).tolist(), [11, 5, 8])
        self.assertEqual(backend.encode_with_info.call_count, 1)
        ctrl.encode_goal(goal_images[:1], env_ids=torch.tensor([1]))
        self.assertEqual(ctrl._target_image_shape.argmax(-1).tolist(), [11, 11, 8])

    def test_checkpoint_reload_uses_the_same_head_and_normalizer(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(OpticalPose, '__init__', return_value=None), \
                patch.object(OpticalPose, 'to', return_value=None), patch('s9_rgbd_actor.Fixed24Readout.load'):
            base = Actor(BASE_OBS_DIM, 21, (8,))
            source = base.checkpoint(recipe='revo3_so3_optb_supermimic', cube_pose_history_frames=3,
                                     action='normalized_joint_position_delta', physics_dt_s=.005,
                                     physics_substeps=10, delta_max_rad=.07, joint_names=list(map(str, range(21))),
                                     cube_pose_camera={'expiry_s': .25, 'maximum_delay_steps': 2})
            p = Path(tmp) / 'actor.pt'
            torch.save(source, p)
            legacy = S9RGBDActor(p)
            shape = S9RGBDActor(p, shape_residual=True)
            obs = torch.randn(4, BASE_OBS_DIM)
            obs_extra = torch.cat((obs, F.one_hot(torch.arange(4), SHAPE_CLASSES)), dim=-1)
            self.assertTrue(torch.equal(shape.actor(obs_extra), legacy.actor(obs)))
            with torch.no_grad():
                shape.actor.shape_bias[1, 3] = -.3
            torch.save(dict(source, **shape.actor_checkpoint_config()), p)
            restored = S9RGBDActor(p)
            self.assertTrue(torch.equal(shape.action_logits(obs_extra), restored.action_logits(obs_extra)))
            self.assertTrue(torch.equal(legacy.normalized_observation(obs),
                                        restored.normalized_observation(obs_extra)[:, :BASE_OBS_DIM]))
            directional = S9RGBDActor(p, directional_action_head=True)
            self.assertTrue(torch.equal(restored.action_logits(obs_extra), directional.action_logits(obs_extra)))
            with torch.no_grad():
                directional.actor.direction_weight[1, 3] = .02
                directional.actor.direction_shape_bias[1, 2, 3] = 1.
            new_record = directional.actor_checkpoint_config()
            self.assertEqual(new_record['shape_head'], DIRECTION_HEAD_KIND)
            torch.save(dict(source, **new_record), p)
            reopened = S9RGBDActor(p)
            self.assertTrue(torch.equal(directional.action_logits(obs_extra), reopened.action_logits(obs_extra)))
            steering = S9RGBDActor(p)
            steering.actor.enable_goal_steering()
            with torch.no_grad():
                steering.actor.goal_steering.bias[1] = .2
            config = steering.actor_checkpoint_config()
            self.assertEqual(config['s9_goal_steering'], GOAL_STEERING_KIND)
            torch.save(dict(source, **config), p.with_name('steering.pt'))
            reopened_steering = S9RGBDActor(p.with_name('steering.pt'))
            self.assertTrue(torch.equal(steering.action_logits(obs_extra), reopened_steering.action_logits(obs_extra)))
            mixture = S9RGBDActor(p, waypoint_action_mixture=True)
            self.assertTrue(torch.equal(reopened.action_logits(obs_extra), mixture.action_logits(obs_extra)))
            with torch.no_grad():
                mixture.actor.waypoint_shape_bias[1] = .4
            new_record = mixture.actor_checkpoint_config()
            self.assertEqual(new_record['waypoint_action_mixture'], WAYPOINT_MIXTURE_KIND)
            torch.save(dict(source, **new_record), p)
            reload_mixture = S9RGBDActor(p)
            self.assertTrue(torch.equal(mixture.action_logits(obs_extra), reload_mixture.action_logits(obs_extra)))
            feedback = S9RGBDActor(p, motion_feedback=True)
            self.assertTrue(torch.equal(reload_mixture.action_logits(obs_extra), feedback.action_logits(obs_extra)))
            with torch.no_grad():
                feedback.actor.motion_weight[1, 0] = .4
            new_record = feedback.actor_checkpoint_config()
            self.assertEqual(new_record['motion_feedback'], MOTION_FEEDBACK_KIND)
            torch.save(dict(source, **new_record), p)
            reload_feedback = S9RGBDActor(p)
            self.assertTrue(torch.equal(feedback.action_logits(obs_extra), reload_feedback.action_logits(obs_extra)))
            descriptors = torch.randn(SHAPE_CLASSES, SHAPE_GEOMETRY_DIM)
            reload_feedback.actor.enable_early_shape(descriptors)
            with torch.no_grad():
                reload_feedback.actor.early_shape.weight[:, 0] = .03
            new_record = reload_feedback.actor_checkpoint_config()
            self.assertEqual(new_record['s9_early_shape'], EARLY_SHAPE_KIND)
            torch.save(dict(source, **new_record), p)
            reload_geometry = S9RGBDActor(p)
            self.assertTrue(torch.equal(reload_feedback.action_logits(obs_extra), reload_geometry.action_logits(obs_extra)))
            original = reload_geometry.action_logits(obs_extra).detach()
            zeros = torch.zeros(21)
            reload_geometry.actor.enable_command_residual(
                zeros - 5., zeros + 5., zeros - .07, zeros + .07, recenter=True, with_history=True,
            )
            self.assertTrue(torch.equal(original, reload_geometry.action_logits(obs_extra)))
            history = reload_geometry.actor.command_history_gru
            with torch.no_grad():
                reload_geometry.actor.command_residual_head.weight[:, -history.hidden_size:].fill_(.03)
            changed = reload_geometry.action_logits(obs_extra)
            self.assertFalse(torch.equal(original, changed))
            changed.sum().backward()
            self.assertGreater(history.weight_ih_l0.grad.abs().sum().item(), 0.)
            new_record = reload_geometry.actor_checkpoint_config()
            self.assertEqual(new_record['s9_static_command_residual']['kind'], COMMAND_HISTORY_RESIDUAL_KIND)
            torch.save(dict(source, **new_record), p)
            reload_history = S9RGBDActor(p)
            self.assertTrue(torch.equal(changed, reload_history.action_logits(obs_extra)))
            reload_feedback.actor.enable_command_residual(
                zeros - 5., zeros + 5., zeros - .07, zeros + .07, recenter=True,
                motion_expiry_ticks=reload_feedback.expiry_ticks, motion_scale=1.5,
            )
            with torch.no_grad():
                reload_feedback.actor.command_residual_head.bias[0] = .1
            new_record = reload_feedback.actor_checkpoint_config()
            self.assertEqual(new_record['s9_static_command_residual']['kind'], COMMAND_MOTION_RESIDUAL_KIND)
            torch.save(dict(source, **new_record), p)
            reload_motion = S9RGBDActor(p)
            self.assertTrue(torch.equal(reload_feedback.action_logits(obs_extra), reload_motion.action_logits(obs_extra)))

    def test_motion_features_compare_distinct_captures_in_the_hand_frame(self):
        base = torch.zeros(5, BASE_OBS_DIM)
        packets = base[:, 420:453].reshape(-1, 3, 11)
        start = so3_exp(torch.tensor([.1, -.2, .3]))
        turn = so3_exp(torch.tensor([[.25, 0., 0.], [-.25, 0., 0.], [0., 0., .25], [0., 0., 0.], [.5, 0., 0.]]))
        packets[:, :, 3:9] = matrix_to_rot6d(start)
        packets[:, -1, 3:9] = matrix_to_rot6d(turn @ start)
        packets[:, :, 9] = 1.
        packets[:, :, 10] = .2
        packets[3, :, 10] = torch.tensor([.2, .4, .6])  # All refer to one capture.
        packets[4, 1, 9] = 0.  # Use the two-tick rather than one-tick difference.
        packets[0, -1, 1] = .10
        base[:, -6:] = matrix_to_rot6d(so3_exp(torch.tensor([[1., 0., 0.]])))
        result = motion_feedback_features(base, 5)
        torch.testing.assert_close(result[:, 1], torch.tensor([1., -1., 0., 0., 1.]), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(result[2, 5:8], torch.tensor([0., 0., 1.]), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(result[0, 8:], torch.tensor([0., 1., 0.]))
        self.assertEqual(result[3].abs().sum().item(), 0.)
        actor = ShapeResidualActor(Actor(BASE_OBS_DIM, 21, (8,)))
        obs = torch.cat((base, F.one_hot(torch.arange(5), SHAPE_CLASSES)), dim=-1)
        initial = actor.action_logits(obs)
        actor.enable_motion_feedback(5)
        self.assertTrue(torch.equal(actor.action_logits(obs), initial))
        actor.action_logits(obs).sum().backward()
        self.assertGreater(actor.motion_weight.grad.abs().sum().item(), 0.)
        self.assertEqual(actor.motion_shape_weight.grad[3].abs().sum().item(), 0.)

        commands = ShapeResidualActor(Actor(BASE_OBS_DIM, 21, (8,)))
        nominal = commands.action_logits(obs).detach()
        zeros = torch.zeros(21)
        commands.enable_command_residual(zeros - 5., zeros + 5., zeros - .07, zeros + .07, recenter=True,
                                         motion_expiry_ticks=5, motion_scale=1.)
        self.assertTrue(torch.equal(nominal, commands.action_logits(obs)))
        with torch.no_grad():
            commands.command_residual_head.bias[0] = .1
        action_change = commands.action_logits(obs) - nominal
        torch.testing.assert_close(action_change[:2, 0], torch.tensor([.1, -.1]), atol=1.e-6, rtol=0.)
        self.assertTrue(torch.equal(action_change[3], zeros))

    def test_visual_direction_is_signed_and_continuous_across_half_turn(self):
        degrees = torch.tensor([[0., 150., 0.], [0., -150., 0.], [179.99, 0., 0.], [-179.99, 0., 0.]])
        rot = matrix_to_rot6d(so3_exp(degrees.deg2rad()))
        gates = goal_direction_weights(torch.cat((rot, torch.zeros((1, 6))), dim=0))
        self.assertAlmostEqual(gates[0, 1].item(), 150. / 180., places=5)
        self.assertAlmostEqual(gates[1, 4].item(), 150. / 180., places=5)
        self.assertEqual(gates[0, 4].item(), 0.)
        self.assertEqual(gates[1, 1].item(), 0.)
        torch.testing.assert_close(gates[2], gates[3], rtol=0., atol=.002)
        self.assertEqual(gates[4].sum().item(), 0.)

    def test_waypoint_shortens_only_visible_far_goals_in_the_hand_frame(self):
        object_pose = so3_exp(torch.tensor([.17, .31, -.22]))
        degree = torch.tensor([[120., 0., 0.], [-120., 0., 0.], [30., 0., 0.], [170., 0., 0.], [180., 0., 0.]])
        rel = so3_exp(degree.deg2rad())
        base = torch.randn(6, BASE_OBS_DIM)
        base[:5, -12:-6] = matrix_to_rot6d(rel @ object_pose)
        base[:5, -6:] = matrix_to_rot6d(rel)
        base[5, -6:] = 0.
        short, use = waypoint_observation(base)
        expected = so3_exp(torch.tensor([[60., 0., 0.], [-60., 0., 0.]]).deg2rad())
        torch.testing.assert_close(rot6d_to_matrix(short[:2, -6:]), expected)
        torch.testing.assert_close(rot6d_to_matrix(short[:2, -12:-6]), expected @ object_pose)
        self.assertTrue(torch.equal(short[2], base[2]))
        self.assertTrue(torch.equal(short[5], base[5]))
        self.assertEqual(use[:4, 0].tolist(), [1., 1., 0., 1.])
        self.assertLess(use[4, 0].item(), 1.e-4)
        self.assertEqual(use[5, 0].item(), 0.)

    def test_goal_steering_is_identity_at_initialization_and_learns_on_wide_goals(self):
        object_pose = so3_exp(torch.tensor([.15, .22, -.36]))
        relative = so3_exp(torch.tensor([[130., 0., 0.], [30., 0., 0.], [180., 0., 0.], [0., 0., 0.]]).deg2rad())
        base = torch.zeros(4, BASE_OBS_DIM)
        base[:, -12:-6] = matrix_to_rot6d(relative @ object_pose)
        base[:3, -6:] = matrix_to_rot6d(relative[:3])
        turn = torch.zeros(4, 3, requires_grad=True)
        observed = steered_goal_observation(base, turn)
        self.assertTrue(torch.equal(observed, base))
        observed[:, -12:].sum().backward()
        self.assertTrue(torch.isfinite(turn.grad).all())
        self.assertTrue((turn.grad[[0, 2]].norm(dim=-1) > 0.).all())
        self.assertEqual(torch.count_nonzero(turn.grad[[1, 3]]).item(), 0)

        turn = torch.tensor([0., 1., 0.]).expand(4, -1)
        steered = steered_goal_observation(base, turn)
        expected = so3_exp(torch.tensor([0., 45., 0.]).deg2rad() / (2. ** .5))
        torch.testing.assert_close(rot6d_to_matrix(steered[[0, 2], -6:]), expected @ relative[[0, 2]])
        torch.testing.assert_close(rot6d_to_matrix(steered[[0, 2], -12:-6]), expected @ relative[[0, 2]] @ object_pose)
        self.assertTrue(torch.equal(steered[[1, 3]], base[[1, 3]]))


if __name__ == '__main__':
    unittest.main()
