import unittest
from types import SimpleNamespace

import torch

# Import the training entry first to establish the shared SO(3) environment paths.
from train_s9_online_hindsight import PhysicalTransitions, TransitionBuffer
from s9_online_hindsight import ActorTrustRegion, replay_return_window, select_achieved_capture
from so3_rgb_task import matrix_to_quat, matrix_to_rot6d, rot6d_to_matrix, so3_exp
from so3_task import geodesic_error


class TestOnlineHindsight(unittest.TestCase):
    def test_physical_hit_uses_two_ticks_and_stops_replay(self):
        def step_reward(current, future, anchor, goal, hold, plant, **_):
            error = geodesic_error(matrix_to_quat(rot6d_to_matrix(future)), goal)
            return error.new_zeros(len(error), 1), hold + 1, (hold == 1) & (error <= .25), error

        task = SimpleNamespace(sl=SimpleNamespace(or6=slice(None)), base=SimpleNamespace(goal_tol_rad=.25),
                               anchor=lambda state, goal: goal, goal_rot6d=lambda goal: goal,
                               step_reward_terms=step_reward)
        args = SimpleNamespace(seed=100, device='cpu', seconds=.35, hit_bonus=25., termination_penalty=19.,
                               min_goal_deg=25., max_goal_deg=180., progress_reward=False,
                               prefer_wide_hindsight=False, return_steps=1, gamma=.9)
        controller = SimpleNamespace(dt=.05, delay=1, expiry_ticks=5)
        trace = PhysicalTransitions(args, update=1)
        angles = torch.tensor([0., 25., 44., 51., 56., 58., 60., 62.]).deg2rad()
        vectors = torch.zeros(len(angles), 3)
        vectors[:, 0] = angles
        poses = matrix_to_rot6d(so3_exp(vectors))
        for tick in range(7):
            observation = torch.zeros(1, 489)
            if tick == 6:
                observation[0, 445:451] = poses[5]
                observation[0, 451:453] = torch.tensor([1., .2])
            trace.observations.append(observation)
            trace.record_transition(poses[tick:tick+1], poses[tick+1:tick+2], torch.zeros(1, 21),
                                    torch.zeros(1), torch.ones(1, dtype=torch.bool),
                                    *[torch.zeros(1, dtype=torch.bool) for _ in range(3)],
                                    torch.zeros(1, 1), torch.zeros(1, 21))
        original, hindsight, stats = trace.replay(controller, task)
        self.assertEqual(original['terminal'].tolist(), [False] * 6 + [True])
        self.assertEqual(hindsight['terminal'].tolist(), [False, False, True])
        self.assertEqual(hindsight['reward'].tolist(), [0., 0., 1.])
        torch.testing.assert_close(hindsight['obs'][:, 453:459], poses[5].expand(3, -1))
        self.assertEqual(stats['achieved_goals'], 1)
        self.assertEqual(stats['hindsight_hits'], 1)
        self.assertAlmostEqual(stats['hindsight_median_angle_deg'], 58., places=4)
        args.return_steps = 2
        _, multi, _ = trace.replay(controller, task)
        self.assertEqual(multi['return_steps'].tolist(), [2, 2, 1])
        self.assertEqual(multi['terminal'].tolist(), [False, True, True])
        torch.testing.assert_close(multi['reward'], torch.tensor([0., .9, 1.]))

    def test_measured_return_keeps_bootstrap_at_a_nonterminal_cutoff(self):
        reward = torch.tensor([[1., 2.], [3., 5.], [7., 11.], [13., 17.]])
        recorded = torch.tensor([[True, True], [True, True], [True, False], [False, False]])
        terminal = torch.zeros_like(recorded)
        terminal[2, 0] = True
        total, ended, after, used = replay_return_window(
            reward, recorded, terminal, torch.tensor([0, 0, 2]), torch.tensor([0, 1, 0]), 4, .5)
        torch.testing.assert_close(total, torch.tensor([4.25, 4.5, 7.]))
        self.assertEqual(ended.tolist(), [True, False, True])
        self.assertEqual(after.tolist(), [2, 2, 2])
        self.assertEqual(used.tolist(), [3, 2, 1])

    def test_bounded_replay_resumes_with_the_same_physical_ring(self):
        src = TransitionBuffer(4, 'cpu')
        src.add(dict(reward=torch.arange(3).float(), terminal=torch.zeros(3, dtype=torch.bool)))
        src.add(dict(reward=torch.arange(3, 6).float(), terminal=torch.ones(3, dtype=torch.bool)))
        clone = TransitionBuffer(4, 'cpu')
        clone.restore(src.checkpoint())
        extra = dict(reward=torch.tensor([6.]), terminal=torch.tensor([False]))
        for buffer in (src, clone):
            buffer.add(extra)
        for key in src.columns:
            self.assertTrue(torch.equal(src.columns[key], clone.columns[key]))

    def test_wide_hindsight_selects_only_valid_captures(self):
        eligible = torch.tensor([[True, True], [True, False], [True, True]])
        angle = torch.tensor([[60., 90.], [122., 130.], [127., 115.]])
        lottery = torch.tensor([[.99, .4], [.1, 1.], [.5, .6]])
        selected = select_achieved_capture(eligible, angle, lottery, prefer_wide=True)
        self.assertEqual(selected.tolist(), [2, 2])

    def test_replay_actor_step_is_reduced_before_publishing_an_overlarge_change(self):
        actor = torch.nn.Linear(3, 2, bias=False)
        with torch.no_grad():
            actor.weight.zero_()
        controller = SimpleNamespace(actor=actor, action_logits=actor)
        trust = ActorTrustRegion(controller, torch.eye(3), .26, .015)
        before = trust.snapshot()
        with torch.no_grad():
            actor.weight.fill_(.5)
        self.assertGreater(trust.kl(), .015)
        self.assertFalse(trust.accept(before))
        self.assertGreater(trust.value, 0.)
        self.assertLessEqual(trust.value, .015)
        self.assertEqual(trust.steps_clipped, 1)


if __name__ == '__main__':
    unittest.main()
