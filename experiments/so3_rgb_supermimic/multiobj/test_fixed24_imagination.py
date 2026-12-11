"""CPU regression tests for the fixed24 image-goal actor and its imagined observations."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multiobj.fixed24_readout import aligned_rotation
from multiobj.multiobj_networks import Fixed24ImaginedReadout, ImageGoalMultiObjActor, unit_vec
from multiobj.train_multiobj_supermimic import _fixed24_replay_pose_metrics, _pick_fixed24_goal
from so3_rgb_task import matrix_to_rot6d, matrix_to_quat, quat_to_matrix, so3_exp, state_slices_rot6d


def image_code(rotation):
    appearance = rotation.new_ones(*rotation.shape[:-2], 183)
    return unit_vec(torch.cat((appearance, rotation.flatten(-2)), dim=-1))


def actor_observation(proprioception, rotation_history, goal):
    steps = torch.cat((proprioception, image_code(rotation_history)), dim=-1)
    return torch.cat((steps.flatten(-2), image_code(goal)), dim=-1)


class TestFixed24Imagination(unittest.TestCase):
    def test_replay_readout_metrics_use_the_current_goal(self):
        sl = state_slices_rot6d(21)
        truth = so3_exp(torch.tensor([[[0., 0., 0.], [0., 0., 50.]]]).deg2rad())
        state = torch.zeros(1, 2, sl.dim)
        state[..., sl.or6] = matrix_to_rot6d(truth)
        goal = so3_exp(torch.tensor([[[0., 0., -80.], [0., 0., 15.]]]).deg2rad())
        info = torch.zeros(1, 2, 29)
        info[..., 24:28] = matrix_to_quat(goal)
        wrist_error = so3_exp(torch.tensor([0., 0., 1.]).deg2rad())
        goal_error = so3_exp(torch.tensor([0., 0., 4.]).deg2rad())
        metrics = _fixed24_replay_pose_metrics(
            dict(z_seq=image_code(wrist_error @ truth), g_seq=image_code(goal_error @ goal), info_seq=info, s_seq=state),
            sl.or6, 21,
        )
        for name, expected in (("wrist", 1), ("goal", 4), ("relative", 3)):
            self.assertAlmostEqual(metrics[f"fixed24_{name}_deg"], expected, places=4)
            self.assertAlmostEqual(metrics[f"fixed24_{name}_p90_deg"], expected, places=4)
            self.assertEqual(metrics[f"fixed24_{name}_within2_frac"], float(expected <= 2))

    def test_empty_or_repeated_cached_goal_ends_the_rollout(self):
        # Row 0 is empty. Row 1 has only its old goal. Row 2's only populated new
        # target is beyond 70 degrees. Row 3 has exactly one eligible slot.
        angles = torch.tensor([[0., 40., 60.], [40., 50., 60.], [40., 85., 55.], [40., 55., 12.]])
        rv = torch.zeros(4, 3, 3)
        rv[..., 2] = angles.deg2rad()
        candidates = matrix_to_quat(so3_exp(rv))
        current = torch.tensor([1., 0., 0., 0.]).expand(4, -1)
        old = -candidates[:, 0]
        picks, found = _pick_fixed24_goal(current, old, candidates, torch.tensor([0, 1, 2, 3]),
                                          torch.deg2rad(torch.tensor(30.)), torch.deg2rad(torch.tensor(70.)))
        self.assertEqual(found.tolist(), [False, False, False, True])
        self.assertEqual(picks[found].tolist(), [1])

    def test_visual_parity_when_the_goal_changes(self):
        rng = torch.Generator().manual_seed(2026)
        batch = 5
        sl = state_slices_rot6d(21)

        def rotation(*shape):
            return quat_to_matrix(torch.randn(*shape, 4, generator=rng))

        def model_state(R):
            state = torch.randn(batch, sl.dim, generator=rng)
            state[:, sl.or6] = matrix_to_rot6d(R)
            return state

        for window in (1, 4):
            for recurrent in (False, True):
                for multiframe in (False, True):
                    with self.subTest(window=window, recurrent=recurrent, multiframe=multiframe):
                        actor = ImageGoalMultiObjActor(
                            window * (63 + 192) + 192, 21, obs_window=window, d_z=192,
                            use_gru=recurrent, gru_hidden=32, hidden=(32,),
                            multi_frame_vis=multiframe, fixed24_readout=True,
                        )
                        observed = rotation(batch, window)
                        prop = torch.randn(batch, window, 63, generator=rng)
                        goal = rotation(batch)
                        start = rotation(batch)
                        s0 = model_state(start)
                        reader = Fixed24ImaginedReadout(s0, image_code(observed), multi_frame_vis=multiframe)

                        obs0 = actor_observation(prop, observed, goal)
                        geo0 = reader.step(s0, aligned_rotation(image_code(goal)))
                        torch.testing.assert_close(actor.compute_geo_feat(obs0), geo0, atol=3e-6, rtol=3e-5)
                        torch.testing.assert_close(actor(obs0), actor.forward_from_geo(prop, geo0))
                        restored = ImageGoalMultiObjActor.from_checkpoint(actor.checkpoint())
                        torch.testing.assert_close(actor(obs0), restored(obs0), atol=0, rtol=0)

                        next_rotation = rotation(batch)
                        next_state = model_state(next_rotation).requires_grad_()
                        next_goal = rotation(batch)
                        model_increment = next_rotation @ start.mT
                        next_measured = model_increment @ observed[:, -1]
                        next_observed = torch.cat((observed[:, 1:], next_measured.unsqueeze(1)), dim=1)
                        obs1 = actor_observation(prop, next_observed, next_goal)
                        geo1 = reader.step(next_state, next_goal, closed_loop=True)
                        torch.testing.assert_close(actor.compute_geo_feat(obs1), geo1, atol=3e-6, rtol=3e-5)
                        weights = torch.randn(geo1.shape, generator=rng)
                        grad, = torch.autograd.grad((weights * geo1).sum(), next_state)
                        self.assertTrue(torch.isfinite(grad).all())
                        self.assertGreater(float(grad[:, sl.or6].abs().sum()), 0)
                        grad[:, sl.or6] = 0
                        self.assertEqual(float(grad.abs().max()), 0)


if __name__ == "__main__":
    unittest.main()
