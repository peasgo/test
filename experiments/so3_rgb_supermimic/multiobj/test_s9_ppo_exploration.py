"""Exact AR Gaussian and rollout-history tests for visual on-policy exploration."""

from types import SimpleNamespace

import unittest
import torch

from s9_finger_exploration import scale_finger_innovation
from s9_group_ppo import PairedEpisode, add_terminal_outcome_credit, branch_outcome_order, episode_returns
from train_s9_rgbd_ppo import conditional_mean, innovation_scale, rollout_batch


class Controller(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight)

    def action_logits(self, obs):
        return obs @ self.weight


def check_joint_trajectory(rho):
    # Two independent segments in the same stream. Observed actions are fixed
    # when differentiating the likelihood of a complete physical trajectory.
    torch.manual_seed(37)
    obs = torch.randn(5, 3, dtype=torch.float64)
    latent = torch.randn(5, 2, dtype=torch.float64)
    old = Controller(torch.randn(3, 2, dtype=torch.float64))
    new = Controller(old.weight.detach().clone() + .03 * torch.randn_like(old.weight))
    sigma = .32
    continued = torch.tensor([False, True, True, False, True])
    previous_obs = torch.roll(obs, 1, 0)
    previous_latent = torch.roll(latent, 1, 0)
    scale = innovation_scale(sigma, rho, continued)
    conditional_old = conditional_mean(old, obs, rho, previous_obs, previous_latent, continued)
    conditional_new = conditional_mean(new, obs, rho, previous_obs, previous_latent, continued)
    conditional_log_ratio = .5 * (((latent-conditional_old)/scale).square()
                                   - ((latent-conditional_new)/scale).square()).sum()
    conditional_kl = .5 * ((conditional_new-conditional_old)/scale).square().sum()
    joint_ratio = joint_kl = 0.
    for start,end in ((0,3),(3,5)):
        t = torch.arange(end-start)
        covariance = sigma**2 * (rho**(t[:,None]-t).abs().double())
        old_dist = torch.distributions.MultivariateNormal(old.action_logits(obs[start:end]).T, covariance)
        new_dist = torch.distributions.MultivariateNormal(new.action_logits(obs[start:end]).T, covariance)
        actions = latent[start:end].T
        joint_ratio += (new_dist.log_prob(actions) - old_dist.log_prob(actions)).sum()
        joint_kl += torch.distributions.kl_divergence(old_dist, new_dist).sum()
    torch.testing.assert_close(conditional_log_ratio, joint_ratio, rtol=2.e-6, atol=1.e-6)
    torch.testing.assert_close(conditional_kl, joint_kl, rtol=2.e-6, atol=1.e-6)
    actual = torch.autograd.grad(conditional_log_ratio, new.weight)[0]
    expected = torch.autograd.grad(joint_ratio, new.weight)[0]
    torch.testing.assert_close(actual, expected, rtol=2.e-6, atol=1.e-6)
    torch.testing.assert_close(conditional_new[~continued], new.action_logits(obs[~continued]))


def check_window_history():
    x = torch.tensor([[-1., 1.], [2., 1.]])
    a = torch.tensor([[.5],[-.5]])
    model = Controller(torch.tensor([[1.],[0.]]))
    keep = torch.tensor([True, False])
    scored = torch.ones(2)
    history = (x.clone(), a.clone(), torch.tensor([True, False]))
    args = SimpleNamespace(gamma=.99, gae_lambda=.97)
    state = x + .1
    old_mu = conditional_mean(model, state, .8, *history).detach()
    sample = old_mu + .01
    row = (state, old_mu, sample, scored, scored, scored, keep, *history)
    batch = rollout_batch([row], args, torch.zeros(2), torch.zeros(2,dtype=torch.bool))
    torch.testing.assert_close(batch['previous_obs'], x[:1])
    torch.testing.assert_close(batch['previous_latent'], a[:1])
    assert batch['continued'].tolist() == [True]
    # A boundary changes actor weights, without discarding the actually applied
    # preceding sample. A stale previous mean gives a different distribution.
    prev_old_mu = model.action_logits(x).detach().clone()
    with torch.no_grad():
        model.weight[0].add_(.25)
    new_mu = conditional_mean(model, batch['obs'], .8, batch['previous_obs'], batch['previous_latent'], batch['continued'])
    stale = model.action_logits(batch['obs']) + .8 * (batch['previous_latent']-prev_old_mu[:1])
    fresh = model.action_logits(batch['obs']) + .8 * (batch['previous_latent']-model.action_logits(batch['previous_obs']))
    torch.testing.assert_close(new_mu, fresh)
    assert not torch.allclose(new_mu, stale)
    iid_batch = rollout_batch([row[:7]], args, torch.zeros(2), torch.zeros(2,dtype=torch.bool))
    assert 'previous_obs' not in iid_batch
    torch.testing.assert_close(conditional_mean(model,x,0.),model.action_logits(x))
    assert innovation_scale(.4,0.) == .4


class TestExploration(unittest.TestCase):
    def test_independent_joint_likelihood(self):
        check_joint_trajectory(0.)

    def test_correlated_joint_likelihood(self):
        check_joint_trajectory(.85)

    def test_window_history(self):
        check_window_history()

    def test_group_outcome_credit_uses_actual_last_decisions_and_exact_starts(self):
        reward = torch.zeros(3, 6, 2)
        active_steps = torch.tensor([[4, 4], [6, 6], [3, 3]])
        outcomes = torch.tensor([[[True, True], [False, False]], [[False, False], [False, False]],
                                 [[False, False], [True, True]]])
        matched = torch.tensor([True, False])
        reward[1, 2, 0] = 10.
        original = reward.clone()
        amended = add_terminal_outcome_credit(reward, active_steps, outcomes, matched, 25.)
        expected = reward.clone()
        expected[0, 3, 0] += 25.
        expected[2, 2, 0] -= 25.
        torch.testing.assert_close(amended, expected)
        torch.testing.assert_close(reward, original)
        native_returns = episode_returns(reward, .9)[:, 2]
        amended_returns = episode_returns(amended, .9)[:, 2]
        self.assertEqual(branch_outcome_order(native_returns, outcomes, matched)['hit_vs_miss'],
                         dict(pairs=2, correct_order=0, tied=1))
        self.assertEqual(branch_outcome_order(amended_returns, outcomes, matched)['hit_vs_miss'],
                         dict(pairs=2, correct_order=2, tied=0))

    def test_finger_projection_likelihood_and_gradient(self):
        generator = torch.Generator().manual_seed(517)
        dtype = torch.float64
        rho, sigma = .9, .25
        direction = torch.tensor([.6, .8], dtype=dtype)
        projector = torch.outer(direction, direction)
        obs = torch.randn(3, 2, generator=generator, dtype=dtype)
        samples = torch.randn(3, 2, generator=generator, dtype=dtype)
        continued = torch.tensor([False, True, True])
        previous = obs.roll(1, dims=0), samples.roll(1, dims=0), continued
        old = Controller(torch.eye(2, dtype=dtype))
        new = Controller(old.weight.detach() + .03 * torch.randn(2, 2, generator=generator, dtype=dtype))
        mu0 = conditional_mean(old, obs, rho, *previous, projector)
        mu1 = conditional_mean(new, obs, rho, *previous, projector)

        def whiten(delta):
            return scale_finger_innovation(delta / sigma, projector, continued, rho, inverse=True)

        ratio = .5 * (whiten(samples-mu0).square() - whiten(samples-mu1).square()).sum()
        kl = .5 * whiten(mu1-mu0).square().sum()
        time = torch.arange(3)
        eye = torch.eye(3, dtype=dtype)
        ar = rho**(time[:, None]-time).abs().double()
        cov = sigma**2 * (torch.eye(6, dtype=dtype) + torch.kron(ar-eye, projector))
        joint_old = torch.distributions.MultivariateNormal(old.action_logits(obs).flatten(), covariance_matrix=cov)
        joint_new = torch.distributions.MultivariateNormal(new.action_logits(obs).flatten(), covariance_matrix=cov)
        expected = joint_new.log_prob(samples.flatten()) - joint_old.log_prob(samples.flatten())
        torch.testing.assert_close(ratio, expected)
        torch.testing.assert_close(kl, torch.distributions.kl_divergence(joint_old, joint_new))
        torch.testing.assert_close(torch.autograd.grad(ratio, new.weight)[0], torch.autograd.grad(expected, new.weight)[0])

    def test_variable_finger_variance_likelihood_and_kl_match_the_full_joint_law(self):
        dtype = torch.float64
        rho, sigma = .9, .25
        direction = torch.tensor([.6, .8], dtype=dtype)
        projection = torch.outer(direction, direction)
        generator = torch.Generator().manual_seed(8179)
        obs = torch.randn(4, 2, generator=generator, dtype=dtype)
        sampled = torch.randn(4, 2, generator=generator, dtype=dtype)
        continued = torch.tensor([False, True, True, False])
        scales = torch.tensor([1., .5, 2., 1.], dtype=dtype)
        parameters = (obs.roll(1, 0), sampled.roll(1, 0), continued, projection, scales / scales.roll(1, 0))
        old = Controller(torch.eye(2, dtype=dtype))
        new = Controller(old.weight.detach().clone() + .03 * torch.randn(2, 2, generator=generator, dtype=dtype))
        old_mean = conditional_mean(old, obs, rho, *parameters)
        new_mean = conditional_mean(new, obs, rho, *parameters)

        def whiten(difference):
            return scale_finger_innovation(difference / sigma, projection, continued, rho, inverse=True,
                                           multiplier=scales)

        ratio = .5 * (whiten(sampled - old_mean).square() - whiten(sampled - new_mean).square()).sum()
        kl = .5 * whiten(new_mean - old_mean).square().sum()
        tick = torch.arange(4)
        segment = (~continued).cumsum(0)
        ar = rho ** (tick[:, None] - tick[None, :]).abs().double() * (segment[:, None] == segment[None, :])
        block = torch.block_diag(*(torch.eye(2, dtype=dtype) + (s - 1) * projection for s in scales))
        covariance = sigma ** 2 * block @ (torch.eye(8, dtype=dtype) +
                                           torch.kron(ar - torch.eye(4, dtype=dtype), projection)) @ block.mT
        joint_old = torch.distributions.MultivariateNormal(old.action_logits(obs).flatten(), covariance)
        joint_new = torch.distributions.MultivariateNormal(new.action_logits(obs).flatten(), covariance)
        expected = joint_new.log_prob(sampled.flatten()) - joint_old.log_prob(sampled.flatten())
        torch.testing.assert_close(ratio, expected)
        torch.testing.assert_close(kl, torch.distributions.kl_divergence(joint_old, joint_new))
        torch.testing.assert_close(torch.autograd.grad(ratio, new.weight)[0], torch.autograd.grad(expected, new.weight)[0])

    def test_branch_variances_use_exact_prefix_and_balanced_start_assignments(self):
        args = SimpleNamespace(device='cpu', worlds=4, seed=87, group_branch_tick=2, sigma=.25, exploration_rho=.9,
                               finger_branch_scales=[.5, 1., 1., 2.])
        policy = Controller(torch.zeros(2, 2))
        policy.exploration_projection = torch.diag(torch.tensor([1., 0.]))
        obs = torch.zeros(4, 2)
        active = torch.ones(4, dtype=torch.bool)
        streams = [PairedEpisode(args, 7, i) for i in range(4)]
        for stream in streams:
            stream.record_opening(start=obs)
            for tick in range(4):
                stream.act(policy, obs, (active if tick == 0 else ~active), active, torch.ones(4), tick)
                stream.record(torch.zeros(4), active)
        records = [stream.batch() for stream in streams]
        for record in records:
            self.assertTrue(torch.equal(records[0]['latent'][:2], record['latent'][:2]))
            self.assertTrue(torch.equal(record['finger_sigma_scale'][:2], torch.ones(2, 4)))
            self.assertTrue(torch.equal(record['previous_finger_sigma_scale'][2], torch.ones(4)))
        assigned = torch.stack([d['finger_sigma_scale'][2] for d in records], dim=1)
        torch.testing.assert_close(assigned.sort(dim=1).values, torch.tensor([.5, 1., 1., 2.]).expand(4, -1))

    def test_periodic_finger_reversal_reconstructs_the_sampled_gaussian(self):
        args = SimpleNamespace(device='cpu', worlds=1, seed=87, group_branch_tick=3,
                               sigma=.25, exploration_rho=.9, finger_reversal_ticks=2)
        dtype = torch.float64
        p = torch.diag(torch.tensor([1., 0.], dtype=dtype))
        old = Controller(torch.eye(2, dtype=dtype))
        new = Controller(old.weight.detach() + torch.full((2, 2), .03, dtype=dtype))
        old.exploration_projection = p
        stream = PairedEpisode(args, 7, 0)
        obs = torch.arange(10, dtype=dtype).reshape(5, 2) / 4
        active = torch.ones(1, dtype=torch.bool)
        stream.record_opening(start=obs[:1])
        for tick, state in enumerate(obs):
            stream.act(old, state[None], active if tick == 0 else ~active, active, torch.ones(1), tick)
            stream.record(torch.zeros(1), active)
        batch = {k: v[:, 0] for k, v in stream.batch().items()}
        sign = batch['finger_reversal_sign'].to(dtype)
        past = batch['previous_obs'], batch['previous_latent'], batch['continued']
        old_mean = conditional_mean(old, obs, args.exploration_rho, *past, p, sign)
        new_mean = conditional_mean(new, obs, args.exploration_rho, *past, p, sign)
        torch.testing.assert_close(old_mean, batch['mean'], atol=0, rtol=0)

        def whiten(delta):
            return scale_finger_innovation(delta / args.sigma, p, past[-1], args.exploration_rho, inverse=True)

        phase = sign.cumprod(0)
        t = torch.arange(len(sign))
        ar = args.exploration_rho ** (t[:, None] - t).abs().to(dtype) * torch.outer(phase, phase)
        covariance = args.sigma ** 2 * (torch.eye(10, dtype=dtype) +
                                        torch.kron(ar - torch.eye(5, dtype=dtype), p))
        old_dist, new_dist = (torch.distributions.MultivariateNormal(actor.action_logits(obs).flatten(),
                              covariance_matrix=covariance) for actor in (old, new))
        latent = batch['latent']
        ratio = .5 * (whiten(latent - old_mean).square() - whiten(latent - new_mean).square()).sum()
        torch.testing.assert_close(ratio, new_dist.log_prob(latent.flatten()) - old_dist.log_prob(latent.flatten()))
        torch.testing.assert_close(.5 * whiten(new_mean - old_mean).square().sum(),
                                   torch.distributions.kl_divergence(old_dist, new_dist))


if __name__ == '__main__':
    unittest.main()
