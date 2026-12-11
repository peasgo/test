"""CPU regression for the S9 camera/physics boundary in the differentiable rollout."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from train_s9_rgbd_actor import (OpticalStarts, _actor_observation, _trust_region_step, observed_progressing_starts,
                                 optical_return, wide_optical_goal)
from s9_rgbd_actor import S9RGBDActor
from s9_achieved_imagination import select_achieved_goals
from s9_balanced_goals import BalancedStarts, goal_groups, shape_balanced_quantiles
from s9_finger_exploration import coordinated_pulse_sequence
from s9_kl_projection import step_shape_heads
from s9_reset_encoder_bias import ResetEncoderBias
from s9_snapshot_physics import (
    SnapshotRollout, apply_state_effect, fit_quadratic_step_response, quadratic_controls, step_response_forecast,
)
from so3_rgb_task import REW_NAMES, matrix_to_quat, matrix_to_rot6d, quat_to_matrix, rot6d_to_matrix, so3_exp, state_slices_rot6d
from so3_task import geodesic_error, goal_obs_from_pose_packet


class TestS9OpticalReturn(unittest.TestCase):
    def test_step_anchor_replays_measured_path_and_propagates_action_gradients(self):
        rotation = slice(1, 7)
        rotations = so3_exp(torch.tensor([[.03, 0., 0.], [0., .17, 0.], [.11, 0., -.09]]))
        measured = torch.cat((torch.tensor([[1.], [2.], [3.]]), matrix_to_rot6d(rotations)), -1)
        actions = torch.tensor([[[.09], [-.05]]], requires_grad=True)
        batch = dict(state=measured[:1], nominal_state=measured[1:][None],
                     nominal_action=actions.detach(), prev_action=actions[:, 0].detach(), bias=None)

        def step(state, action, _context, _command, *, bias):
            value = (state[:, :1] + 1.).square() + 2. * action
            change = torch.cat((action, torch.zeros_like(action), torch.full_like(action, .2)), -1)
            next_rotation = so3_exp(change) @ rot6d_to_matrix(state[:, rotation])
            return torch.cat((value, matrix_to_rot6d(next_rotation)), -1), value[:, 0] * 0.

        model = SimpleNamespace(sl=SimpleNamespace(or6=rotation), step=step, term_logit=lambda state, _: state[:, 0])
        rollout = SnapshotRollout(model, None, None, batch, 'step_anchored')
        first, _ = rollout.step(actions[:, 0], 0)
        second, stop = rollout.step(actions[:, 1], 1)
        torch.testing.assert_close(first, measured[1:2])
        torch.testing.assert_close(second, measured[2:])
        gradient, = torch.autograd.grad(stop.sum(), actions)
        torch.testing.assert_close(gradient, torch.tensor([[[12.], [2.]]]))

    def test_proximal_kl_references_each_pre_update_policy(self):
        logits = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.zeros_(logits.weight)
        actor = torch.nn.Sequential(logits, torch.nn.Tanh())
        optimizer = torch.optim.SGD(actor.parameters(), lr=.2)
        observations = torch.ones(3, 1)
        source = logits(observations).detach()
        for _ in range(3):
            logits.weight.grad = -torch.ones_like(logits.weight)
            info = _trust_region_step(actor, optimizer, observations, .25, logits=logits, source_logits=source,
                                      max_source_kl=.03, policy_sigma=1., proximal_kl=True)
            self.assertAlmostEqual(info['max_source_policy_kl'], .02, places=6)
        torch.testing.assert_close(logits(observations), torch.full_like(source, .6))

    def test_finger_pulse_order_changes_timing_with_the_same_signed_doses(self):
        def pulses(ordered):
            return coordinated_pulse_sequence(torch.eye(21)[:7], 6, 8, .08,
                                              torch.Generator().manual_seed(903), ordered=ordered)

        ordered, cancelled = pulses(True), pulses(False)
        torch.testing.assert_close(ordered, cancelled[:, [0, 1, 4, 5, 2, 3, 6, 7]])
        first, second = ordered[:, 0], ordered[:, 2]
        torch.testing.assert_close(ordered[:, 4], -first)
        torch.testing.assert_close(ordered[:, 6], -second)
        torch.testing.assert_close(ordered[:, 1::2], ordered[:, ::2])
        torch.testing.assert_close((first * second).sum(-1), torch.zeros(6), atol=1.e-7, rtol=0.)
        torch.testing.assert_close(ordered.square().mean(-1).sqrt(), torch.full((6, 8), .08))
        torch.testing.assert_close(ordered.sum(1), torch.zeros(6, 21), atol=1.e-7, rtol=0.)

    def test_step_response_identifies_action_timing_in_optical_rollout(self):
        rng = torch.Generator().manual_seed(4817)
        rotation = slice(3, 9)
        actions = torch.rand(2, 20, 4, 2, generator=rng) * 2. - 1.
        actions[:, 0] = 0.
        nominal = torch.zeros(2, 4, 10)
        nominal[..., 3] = nominal[..., 7] = 1.
        simulator = torch.randn(2, 4, 4, 7, generator=rng) * .03
        features = quadratic_controls(actions, torch.ones(2, 1, 1, 2))
        previous = torch.cat((torch.zeros_like(features[:, :, :1]), features[:, :, :-1]), 2)
        jumps = features - previous
        future = torch.stack([
            apply_state_effect(nominal[:, None, tick], sum(
                jumps[:, :, j] @ simulator[:, tick - j] for j in range(tick + 1)), rotation)
            for tick in range(4)
        ], dim=2)
        valid = torch.ones_like(actions[..., 0], dtype=torch.bool)
        valid[:, 5, -2:] = False
        future[~valid] = torch.nan
        response, scale = fit_quadratic_step_response(actions, future, rotation, 1e-6, valid)
        test_action = actions[:, 10].clone().requires_grad_()
        forecast = step_response_forecast(test_action, actions[:, 0], nominal, response, rotation, scale)
        torch.testing.assert_close(forecast, future[:, 10], atol=1e-5, rtol=0.)
        batch = dict(state=nominal[:, 0], prev_action=actions[:, 0, 0], nominal_action=actions[:, 0],
                     nominal_state=nominal, quadratic_scale=torch.ones(2, 4, 2),
                     snapshot_response=simulator * 0., step_response=response, step_response_scale=scale,
                     step_response_valid=torch.ones(2, 4, dtype=torch.bool))
        model = SimpleNamespace(sl=SimpleNamespace(or6=rotation), term_logit=lambda state, _: state[:, 0] * 0.)
        rollout = SnapshotRollout(model, None, None, batch, 'step_response')
        imagined = torch.stack([rollout.step(action, t)[0] for t, action in enumerate(test_action.unbind(1))], 1)
        torch.testing.assert_close(imagined, forecast, atol=1e-6, rtol=0.)
        gradient, = torch.autograd.grad(imagined[:, 1, :3].sum(), test_action)
        self.assertGreater(gradient[:, :2].abs().sum().item(), 0.)
        self.assertEqual(torch.count_nonzero(gradient[:, 2:]).item(), 0)

    def test_shape_head_backtracking_preserves_the_other_class_update(self):
        class ThreeShapeActor(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.shape_weight = torch.nn.Parameter(torch.zeros(3, 1, 1))
                self.shape_bias = torch.nn.Parameter(torch.tensor([[.10], [0.], [.05]]))

            def action_logits(self, shapes):
                return self.shape_weight[shapes, :, 0] + self.shape_bias[shapes]

            def forward(self, shapes):
                return self.action_logits(shapes).tanh()

        actor = ThreeShapeActor()
        shapes = torch.tensor([0, 1])
        optimizer = torch.optim.SGD(actor.parameters(), lr=.08)
        (-actor.action_logits(shapes).sum()).backward()
        result = step_shape_heads(actor, optimizer, actor.action_logits, shapes, shapes, torch.zeros(2, 1),
                                  rms_limit=.2, kl_limit=.0051, sigma=1.)
        adjusted = actor.action_logits(shapes).detach().flatten()
        self.assertLess(float(adjusted[0]), .102)
        self.assertGreater(float(adjusted[1]), .07)
        self.assertLessEqual(result['max_source_policy_kl'], .0051)
        torch.testing.assert_close(actor.shape_bias[2], torch.tensor([.05]), atol=0., rtol=0.)

    def test_wide_horizon_uses_only_valid_delivered_rotation(self):
        history = torch.zeros(3, 3, 11)
        history[:, -1, 3:9] = matrix_to_rot6d(torch.eye(3).expand(3, -1, -1))
        history[:, -1, 9] = torch.tensor([1., 1., 0.])
        rotation = torch.zeros(3, 3)
        rotation[:, 2] = torch.tensor([110., 130., 150.]).deg2rad()
        goal = matrix_to_quat(so3_exp(rotation))
        torch.testing.assert_close(wide_optical_goal(history, goal, 120.),
                                   torch.tensor([False, True, False]))

    def test_balanced_goal_draw_covers_four_opening_bins_per_shape(self):
        shapes = torch.arange(24).repeat(4)
        generator = torch.Generator().manual_seed(7)
        unit = torch.rand(len(shapes), generator=generator)
        draw = shape_balanced_quantiles(shapes, unit, generator)
        opening = 25. + (180. - 25.) * draw
        slots = goal_groups(shapes, opening, 25., 180.)
        torch.testing.assert_close(slots.bincount(), torch.ones(96, dtype=torch.long))

    def test_balanced_minibatches_ignore_group_size_and_respect_hard_mask(self):
        groups = torch.cat((torch.zeros(100, dtype=torch.long), torch.tensor([1, 2])))
        complete = BalancedStarts(groups, torch.arange(101))
        choice = groups[complete.sample(2000)]
        self.assertTrue(((choice.bincount() > 800) & (choice.bincount() < 1200)).all())
        eligible = torch.tensor([100, 101])
        hard = BalancedStarts(groups, eligible)
        self.assertTrue(torch.isin(hard.sample(2000), eligible).all())

    def test_achieved_goal_stays_in_same_world_and_requires_two_live_ticks(self):
        yaw = torch.zeros(26, 3)
        yaw[8:10, :2] = 35.
        yaw[16:18, :2] = 95.
        yaw[24, :2] = 150.
        yaw[25, :2] = 180.
        yaw[8:10, 2] = 15.
        half = yaw.deg2rad() / 2
        poses = torch.stack((half.cos(), torch.zeros_like(half), torch.zeros_like(half), half.sin()), dim=-1)
        active = torch.ones(26, 3, dtype=torch.bool)
        active[17:, 1] = False
        rows, target, angle = select_achieved_goals(poses, active, torch.zeros(3, dtype=torch.long),
                                                   torch.arange(3), tolerance=.25)
        self.assertEqual(rows.tolist(), [0, 1])
        torch.testing.assert_close(angle, torch.tensor([95., 35.]))
        torch.testing.assert_close(target, torch.stack((poses[16, 0], poses[8, 1])))

    def test_directed_hindsight_keeps_the_farthest_reached_goal_with_positive_progress(self):
        yaw = torch.zeros(18, 2)
        yaw[8:10] = 60.
        yaw[16:18] = -110.
        half = yaw.deg2rad() / 2
        poses = torch.stack((half.cos(), torch.zeros_like(half), torch.zeros_like(half), half.sin()), dim=-1)
        active = torch.ones_like(yaw, dtype=torch.bool)
        goal = poses[0].clone()
        target_half = torch.tensor(50.).deg2rad()
        goal[0, 0], goal[0, 3] = target_half.cos(), target_half.sin()
        tick, world = torch.zeros(2, dtype=torch.long), torch.arange(2)
        rows, _, angle = select_achieved_goals(poses, active, tick, world, tolerance=.25)
        self.assertEqual(rows.tolist(), [0, 1])
        torch.testing.assert_close(angle, torch.full((2,), 110.))
        rows, target, angle = select_achieved_goals(poses, active, tick, world, tolerance=.25, original_goal=goal)
        self.assertEqual(rows.tolist(), [0])
        torch.testing.assert_close(angle, torch.tensor([60.]))
        torch.testing.assert_close(target, poses[8, :1])

    def test_progress_sampling_uses_retained_physical_progress(self):
        degrees = torch.tensor([[90., 90., 90.], [80., 80., 80.], [82., 95., 82.]])
        rotation = torch.zeros(3, 3, 3)
        rotation[..., 2] = degrees.deg2rad()
        poses = matrix_to_quat(so3_exp(rotation))
        active = torch.tensor([[True, True, True], [True, True, True], [True, True, False]])
        tick = torch.tensor([0, 0, 0, 1])
        world = torch.tensor([0, 1, 2, 0])
        target = torch.tensor([[1., 0., 0., 0.]]).repeat(len(tick), 1)
        tagged = observed_progressing_starts(tick, world, target, poses, active, lookahead=2)
        self.assertEqual(tagged.tolist(), [True, False, False, False])

    def test_optical_starts_keep_calibrated_joint_history(self):
        state = torch.zeros(1, 76)
        state[:, 66] = 1.
        camera = S9RGBDActor.__new__(S9RGBDActor)
        camera.history, camera.delay, camera.expiry_ticks = None, 1, 5
        camera.reset_encoder_bias = ResetEncoderBias(torch.zeros(21))
        camera.shape_residual = True
        camera._target_image_shape = torch.nn.functional.one_hot(torch.tensor([6]), 24).float()
        packet = torch.zeros(1, 9)
        packet[:, 3:9] = matrix_to_rot6d(torch.eye(3).reshape(1, 3, 3))
        bias = torch.linspace(-.03, .04, 21)
        base = bias.repeat(20).reshape(1, -1)
        goal = state[:, 66:70]
        visible = torch.ones(1, dtype=torch.bool)
        camera.observe_capture(packet, visible, base, goal, visible)
        current = base + torch.linspace(0., .2, 420).reshape(1, -1)
        observation = camera.observe_capture(packet, visible, current, goal, ~visible)
        starts = OpticalStarts([], 1, {})
        starts.task = SimpleNamespace(anchor=lambda s, q: torch.zeros(1, 29))
        layout = SimpleNamespace(nj=21, term=SimpleNamespace(target_ids=torch.arange(21)))
        with (patch('train_s9_rgbd_actor.context_full', return_value=(torch.empty(1, 0), [])),
              patch('train_s9_rgbd_actor.read_plant', return_value=torch.empty(1, 0))):
            starts(camera, None, layout, SimpleNamespace(obj_xi=torch.empty(1, 0)), state, state,
                   goal, current, torch.zeros(1, 21), torch.zeros(1), visible, physical_goal=goal, tick=1)
        data = starts.batch('cpu')
        reconstructed = _actor_observation(data['base'], data['history'], data['optical_goal'], data['shape_one_hot'])
        torch.testing.assert_close(reconstructed, observation, atol=0., rtol=0.)

    def test_symmetric_rotation_replaces_native_term_and_backpropagates(self):
        sl = state_slices_rot6d(21)
        state = torch.zeros(1, sl.dim)
        state[:, sl.or6] = matrix_to_rot6d(so3_exp(torch.tensor([[0., 0., .8]])))
        goal = torch.tensor([[1., 0., 0., 0.]])
        gain = torch.nn.Parameter(torch.tensor(.1))
        packet9 = state[:, sl.or6].new_zeros(1, 9)
        packet9[:, 3:] = state[:, sl.or6]
        packet = torch.cat((packet9, torch.ones(1, 1), torch.zeros(1, 1)), dim=-1)
        batch = dict(state=state, optical_goal=goal, physical_goal=goal, ctx=torch.zeros(1, 1),
                     prev_action=torch.zeros(1, 21), hold=torch.zeros(1), base=torch.zeros(1, 420),
                     history=packet[:, None].repeat(1, 3, 1), queue=packet9[:, None].repeat(1, 2, 1),
                     available=torch.ones(1, 2, dtype=torch.bool), last=packet9, age=torch.zeros(1, dtype=torch.long),
                     bias=torch.zeros(1, 21), info=None, plant=None)

        def step(current, action, ctx, cmap, bias):
            next_state = current.clone()
            delta = torch.stack((action[:, 0] * 0., action[:, 0] * 0., -action[:, 0]), -1)
            next_state[:, sl.or6] = matrix_to_rot6d(so3_exp(delta) @ rot6d_to_matrix(current[:, sl.or6]))
            return next_state, torch.full((1,), -torch.inf)

        def reward(current, future, info, goal6, hold, plant, **kwargs):
            terms = torch.zeros(1, len(REW_NAMES))
            terms[:, REW_NAMES.index('rot_progress')] = -5.
            terms[:, REW_NAMES.index('pos_drift')] = -2.
            error = geodesic_error(matrix_to_quat(rot6d_to_matrix(future[:, sl.or6])), goal)
            return terms, hold, torch.zeros_like(hold, dtype=torch.bool), error

        model = SimpleNamespace(sl=sl, step=step)
        controller = SimpleNamespace(actor=lambda obs: gain.expand(1, 21), delay=1, expiry_ticks=5)
        task = SimpleNamespace(goal_rot6d=lambda q: matrix_to_rot6d(quat_to_matrix(q)), step_reward_terms=reward,
                               dt=.05, base=SimpleNamespace(dt=.05, w_prog=15.))
        result = optical_return(controller, model, None, torch.zeros(1), torch.ones(1), task, batch,
                                horizon=3, gamma=1., term_penalty=0., symmetric_rotation_progress=True)
        torch.testing.assert_close(result, (3 * (15. * gain - 2. * task.dt)).reshape(1))
        gradient, = torch.autograd.grad(result.sum(), gain)
        torch.testing.assert_close(gradient, torch.tensor(45.))
        limited = optical_return(controller, model, None, torch.zeros(1), torch.ones(1), task,
                                 dict(batch, remaining_ticks=torch.tensor([1])), horizon=3, gamma=1.,
                                 term_penalty=0., symmetric_rotation_progress=True)
        torch.testing.assert_close(limited, (15. * gain - 2. * task.dt).reshape(1))
        limited_gradient, = torch.autograd.grad(limited.sum(), gain)
        torch.testing.assert_close(limited_gradient, torch.tensor(15.))

    def test_first_camera_packet_and_reset_latency(self):
        # No optical model is required to check buffer and age behavior.
        camera = S9RGBDActor.__new__(S9RGBDActor)
        camera.history, camera.delay, camera.expiry_ticks = None, 1, 5
        packet9 = torch.arange(9, dtype=torch.float32)[None]
        fresh = torch.tensor([True])
        for _ in range(2):
            history, first = camera.advance(packet9, fresh, torch.tensor([True]))
            self.assertEqual(first[0, 9:].tolist(), [0., 1.])
            self.assertEqual(history.reshape(1, 3, 11)[..., 9].sum().item(), 0.)
            _, second = camera.advance(packet9 + 2, fresh, torch.tensor([False]))
            torch.testing.assert_close(second[:, :9], packet9)
            self.assertAlmostEqual(second[0, 10].item(), .2)

    def test_terminal_value_has_actor_gradient_only_before_deadline_and_while_alive(self):
        n = 4
        sl = state_slices_rot6d(21)
        state = torch.zeros(n, sl.dim)
        state[:, sl.or6] = matrix_to_rot6d(torch.eye(3).expand(n, -1, -1))
        goal = torch.tensor([[1., 0., 0., 0.]]).expand(n, -1)
        gain = torch.nn.Parameter(torch.tensor(.2))
        packet9 = torch.cat((torch.zeros(n, 3), state[:, sl.or6]), dim=-1)
        packet = torch.cat((packet9, torch.ones(n, 1), torch.zeros(n, 1)), dim=-1)
        batch = dict(state=state, value_initial=state, value_tick=torch.tensor([149, 156, 157, 149]),
                     shape_one_hot=torch.nn.functional.one_hot(torch.arange(n), 24),
                     optical_goal=goal, physical_goal=goal, ctx=torch.zeros(n, 1),
                     prev_action=torch.zeros(n, 21), hold=torch.zeros(n), base=torch.zeros(n, 420),
                     history=packet[:, None].repeat(1, 3, 1), queue=packet9[:, None].repeat(1, 2, 1),
                     available=torch.ones(n, 2, dtype=torch.bool), last=packet9, age=torch.zeros(n, dtype=torch.long),
                     bias=torch.zeros(n, 21), info=None, plant=None)

        def step(current, action, ctx, cmap, bias):
            next_state = current.clone()
            next_state[:, sl.oq.start] = current[:, sl.oq.start] + action[:, 0]
            return next_state, torch.tensor(.25).logit().expand(n)

        def reward(current, future, info, goal6, hold, plant, **kwargs):
            return torch.zeros(n, 1), hold, torch.tensor([False, False, False, True]), None

        model = SimpleNamespace(sl=sl, step=step)
        controller = SimpleNamespace(actor=lambda obs: gain.expand(n, 21), delay=1, expiry_ticks=5)
        task = SimpleNamespace(goal_rot6d=lambda q: q, step_reward_terms=reward, dt=.05,
                               base=SimpleNamespace(w_complete=5.5))
        value = lambda x: x[:, 26 + sl.oq.start]
        total = optical_return(controller, model, None, torch.zeros(1), torch.ones(1), task, batch, horizon=4,
                               gamma=.99, term_penalty=0., terminal_success=value)
        probability = (4 * gain.detach()).sigmoid()
        scale = 5.5 * (.99 * .75) ** 4
        torch.testing.assert_close(total, torch.stack((scale * probability, *[torch.tensor(0.)] * 3)))
        gradient, = torch.autograd.grad(total.sum(), gain)
        torch.testing.assert_close(gradient, 4 * scale * probability * (1 - probability))

    def test_action_offset_holds_across_the_imagined_closed_loop(self):
        sl = state_slices_rot6d(21)
        state = torch.zeros(1, sl.dim)
        state[:, sl.or6] = matrix_to_rot6d(torch.eye(3).unsqueeze(0))
        goal = torch.tensor([[1., 0., 0., 0.]])
        packet9 = torch.cat((torch.zeros(1, 3), state[:, sl.or6]), dim=-1)
        packet = torch.cat((packet9, torch.ones(1, 1), torch.zeros(1, 1)), dim=-1)
        batch = dict(state=state, optical_goal=goal, physical_goal=goal, ctx=torch.zeros(1, 1),
                     prev_action=torch.zeros(1, 21), hold=torch.zeros(1), base=torch.zeros(1, 420),
                     history=packet[:, None].repeat(1, 3, 1), queue=packet9[:, None].repeat(1, 2, 1),
                     available=torch.ones(1, 2, dtype=torch.bool), last=packet9, age=torch.zeros(1, dtype=torch.long),
                     bias=torch.zeros(1, 21), info=None, plant=None)
        mean = torch.nn.Parameter(torch.tensor(.1))
        offset = torch.full((1, 21), .14)

        def step(current, action, ctx, cmap, bias):
            reached_actions.append(action.clone())
            return current + action[:, :1] * 0., torch.full((1,), -torch.inf)

        def reward(current, future, info, goal6, hold, plant, *, act_cur, **kwargs):
            return act_cur[:, :1], hold, torch.zeros(1, dtype=torch.bool), None

        reached_actions = []
        model = SimpleNamespace(sl=sl, step=step)
        controller = SimpleNamespace(action_logits=lambda obs: mean.expand(1, 21), delay=1, expiry_ticks=5)
        task = SimpleNamespace(goal_rot6d=lambda q: q, step_reward_terms=reward, dt=.05)
        results = []
        for sign in (1, -1):
            results.append(optical_return(controller, model, None, torch.zeros(1), torch.ones(1), task, batch,
                                          horizon=4, gamma=1., term_penalty=0., action_offset=sign * offset))
        for steps, sign in ((reached_actions[:4], 1), (reached_actions[4:], -1)):
            for action in steps:
                torch.testing.assert_close(action, (mean + sign * offset).tanh())
        gradient, = torch.autograd.grad(torch.stack(results).mean(), mean)
        self.assertGreater(gradient.item(), 0.)

        reached_actions.clear()
        sequence = torch.stack((offset, -offset, offset * .5, torch.zeros_like(offset)), dim=1)
        total = optical_return(controller, model, None, torch.zeros(1), torch.ones(1), task, batch,
                               horizon=4, gamma=1., term_penalty=0., action_offset=sequence)
        torch.testing.assert_close(torch.stack(reached_actions, dim=1), (mean + sequence).tanh())
        gradient, = torch.autograd.grad(total.mean(), mean)
        self.assertGreater(gradient.item(), 0.)

    def test_optimizer_step_caps_action_change_on_each_physical_start(self):
        model = torch.nn.Linear(2, 2, bias=False)
        obs = torch.tensor([[.1, .1], [1., -2.], [8., 4.]])
        old = model(obs).detach()
        optimizer = torch.optim.Adam(model.parameters(), lr=.3)
        model(obs).sum().backward()
        stats = _trust_region_step(model, optimizer, obs, .01)
        actual = ((model(obs).detach() - old).square().mean(1)).sqrt()
        self.assertTrue((actual <= .01).all())
        self.assertGreater(stats['max_start_action_rms'], 0.)
        self.assertAlmostEqual(actual.max().item(), stats['max_start_action_rms'], places=6)
        self.assertLess(stats['parameter_step_scale'], 1.)
        self.assertGreater(len(optimizer.state), 0)

    def test_kl_guard_stays_relative_to_original_across_updates(self):
        logits = torch.nn.Linear(2, 3, bias=False)
        actor = torch.nn.Sequential(logits, torch.nn.Tanh())
        obs = torch.tensor([[.4, .2], [2., -1.]])
        source = logits(obs).detach().clone()
        optimizer = torch.optim.SGD(actor.parameters(), lr=.015)
        sigma, max_kl = .25, .035
        for _ in range(5):
            optimizer.zero_grad()
            actor(obs).sum().backward()
            stats = _trust_region_step(actor, optimizer, obs, limit=0., logits=logits, source_logits=source,
                                      max_source_kl=max_kl, policy_sigma=sigma)
            actual = ((logits(obs) - source).square().sum(-1) / (2 * sigma**2)).max().item()
            self.assertAlmostEqual(actual, stats['max_source_policy_kl'])
            self.assertLessEqual(actual, max_kl)
        self.assertGreater(actual, 0.)

    def test_kl_projection_keeps_an_independent_update_when_one_start_is_at_the_limit(self):
        observations = torch.eye(2)
        source_logits = torch.zeros(2, 1)
        sigma, limit = .25, .04
        boundary = (2 * sigma**2 * limit) ** .5
        output, stats = [], []
        for project in (False, True):
            logits = torch.nn.Linear(2, 1, bias=False)
            actor = torch.nn.Sequential(logits, torch.nn.Tanh())
            with torch.no_grad():
                logits.weight.copy_(torch.tensor([[.9999 * boundary, 0.]]))
            optimizer = torch.optim.SGD(actor.parameters(), lr=.02)
            (-logits.weight.sum()).backward()
            stats.append(_trust_region_step(actor, optimizer, observations, limit=.1, logits=logits,
                                            source_logits=source_logits, max_source_kl=limit, policy_sigma=sigma,
                                            project_kl=project))
            output.append(logits(observations).detach())
            actual_kl = output[-1].square().sum(-1) / (2 * sigma**2)
            self.assertTrue((actual_kl <= limit).all())
            self.assertAlmostEqual(actual_kl.max().item(), stats[-1]['max_source_policy_kl'])
        self.assertGreater(stats[1]['projected_kl_constraints'], 0)
        self.assertGreater(output[1][1].item(), .019)
        self.assertLess(output[0][1].item(), .001)

    def test_mean_kl_budget_allows_update_with_a_separate_outlier_ceiling(self):
        observations = torch.tensor([[.25]] * 7 + [[2.]])
        source = torch.zeros(8, 1)
        outputs = []
        for limit, mean in ((.04, 0.), (.20, .04)):
            logits = torch.nn.Linear(1, 1, bias=False)
            torch.nn.init.zeros_(logits.weight)
            actor = torch.nn.Sequential(logits, torch.nn.Tanh())
            optimizer = torch.optim.SGD(actor.parameters(), lr=.06)
            for _ in range(8):
                optimizer.zero_grad()
                (-actor(observations).mean()).backward()
                stats = _trust_region_step(actor, optimizer, observations, limit=.1, logits=logits,
                                           source_logits=source, max_source_kl=limit, mean_source_kl=mean)
                kl = logits(observations).detach().square().sum(-1) / .125
                self.assertAlmostEqual(stats['mean_source_policy_kl'], kl.mean().item())
                self.assertLessEqual(kl.max().item(), limit)
                self.assertLessEqual(stats['max_start_action_rms'], .1)
                if mean:
                    self.assertLessEqual(kl.mean().item(), mean)
            outputs.append(logits(observations).detach())
        self.assertGreater(outputs[1][:-1].mean(), outputs[0][:-1].mean() * 1.5)

    def test_mean_kl_projection_applies_without_a_maximum_violation(self):
        observations = torch.eye(2)
        logits = torch.nn.Linear(2, 1, bias=False)
        torch.nn.init.constant_(logits.weight, .049)
        actor = torch.nn.Sequential(logits, torch.nn.Tanh())
        optimizer = torch.optim.SGD(actor.parameters(), lr=.02)
        (-2. * logits.weight[0, 0] + logits.weight[0, 1]).backward()
        stats = _trust_region_step(actor, optimizer, observations, limit=.1, logits=logits,
                                   source_logits=torch.zeros(2, 1), max_source_kl=.20,
                                   mean_source_kl=.02, project_kl=True)
        self.assertEqual(stats['projected_kl_constraints'], 1)
        self.assertLessEqual(stats['mean_source_policy_kl'], .02)
        self.assertGreater(stats['max_start_action_rms'], 0.)

    def test_separate_goals_and_camera_motion_in_hand_frame(self):
        sl = state_slices_rot6d(21)
        state = torch.zeros(1, sl.dim)
        state[:, sl.or6] = matrix_to_rot6d(so3_exp(torch.tensor([[0., .8, 0.]])))
        state[:, sl.oq] = torch.tensor([.1, .2, .3])
        observed = so3_exp(torch.tensor([[.6, 0., 0.]]))
        packet9 = torch.cat((torch.tensor([[.4, -.1, .3]]), matrix_to_rot6d(observed)), dim=-1)
        packet = torch.cat((packet9, torch.ones(1, 1), torch.zeros(1, 1)), dim=-1)
        optical = torch.tensor([[1., 0., 0., 0.]])
        physical = torch.tensor([[.5, .5, .5, .5]])
        gain = torch.nn.Parameter(torch.tensor(.2))
        inputs, physical_rewards = [], []
        def actor(obs):
            inputs.append(obs.detach())
            return gain.expand(1, 21)

        def step(current, action, ctx, cmap, bias):
            nxt = current.clone()
            rv = torch.stack((action[:, 0] * 0, action[:, 0] * 0, action[:, 0]), -1)
            nxt[:, sl.or6] = matrix_to_rot6d(so3_exp(rv) @ rot6d_to_matrix(current[:, sl.or6]))
            nxt[:, sl.oq] = current[:, sl.oq] + action[:, :3] * .05
            return nxt, torch.tensor([-8.])

        def reward(s, nxt, info, goal, hold, plant, **kwargs):
            physical_rewards.append(goal)
            return nxt[:, sl.oq].sum(-1, keepdim=True), hold, torch.zeros_like(hold, dtype=torch.bool), None

        model = SimpleNamespace(sl=sl, step=step)
        task = SimpleNamespace(goal_rot6d=lambda q: matrix_to_rot6d(quat_to_matrix(q)), step_reward_terms=reward, dt=.05)
        controller = SimpleNamespace(actor=actor, delay=1, expiry_ticks=5)
        batch = dict(state=state, optical_goal=optical, physical_goal=physical, ctx=torch.ones(1, 2),
                     prev_action=torch.zeros(1, 21), hold=torch.zeros(1), base=torch.zeros(1, 420),
                     history=packet[:, None].repeat(1, 3, 1), queue=packet9[:, None].repeat(1, 2, 1),
                     available=torch.ones(1, 2, dtype=torch.bool), last=packet9, age=torch.ones(1, dtype=torch.long),
                     bias=torch.zeros(1, 21), info=None, plant=None)
        total = optical_return(controller, model, None, torch.zeros(2), torch.ones(2), task, batch,
                               horizon=3, gamma=.98, term_penalty=1.)
        for target in physical_rewards:
            torch.testing.assert_close(target, matrix_to_rot6d(quat_to_matrix(physical)))
        torch.testing.assert_close(inputs[0][:, -12:], goal_obs_from_pose_packet(packet, optical))
        # Tick one still consumes the previous capture. Tick two consumes the
        # frame captured after the first action, with the same hand-frame motion.
        latest = slice(420 + 2 * 11, 420 + 3 * 11)
        torch.testing.assert_close(inputs[1][:, latest][:, :9], packet9)
        predicted = inputs[2][:, latest]
        torch.testing.assert_close(predicted[:, :3], packet9[:, :3] + gain.detach())
        expected_rotation = so3_exp(torch.tensor([[0., 0., .2]])) @ observed
        torch.testing.assert_close(predicted[:, 3:9], matrix_to_rot6d(expected_rotation))
        grad, = torch.autograd.grad(total.sum(), gain)
        self.assertGreater(grad.item(), 0)

        inputs.clear()
        physical_rewards.clear()
        shape = torch.nn.functional.one_hot(torch.tensor([17]), 24).float()
        batch['shape_one_hot'] = shape
        shaped_return = optical_return(controller, model, None, torch.zeros(2), torch.ones(2), task, batch,
                                      horizon=3, gamma=.98, term_penalty=1.)
        for obs, reward_target in zip(inputs, physical_rewards, strict=True):
            self.assertEqual(obs.shape[-1], 489)
            torch.testing.assert_close(obs[:, -24:], shape)
            torch.testing.assert_close(reward_target, matrix_to_rot6d(quat_to_matrix(physical)))
        torch.testing.assert_close(shaped_return, total.detach())


if __name__ == "__main__":
    unittest.main()
