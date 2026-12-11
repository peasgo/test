import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from deploy import ImageGoalPolicy
from learning import (LatentWorld, RelativeGoalHead, paired_supervision, actor_update, critic_network, critic_targets, frozen, imagine, masks, model_objective,
                      pack_image, unpack_image)
from task_adapter import TaskReward, build_arg_parser, label, matrix_to_quat, rot6d_to_matrix


class TestImageGoal(unittest.TestCase):
    def test_headroom_gait_only_changes_exploration_inside_the_window(self):
        from fork_loss import BlindFingerGaitExplorer, headroom_gait

        gait = BlindFingerGaitExplorer(4, .05, "cpu", seed=20, fraction=1., amplitude=.86,
                                      headroom=True, window=(30, 56))
        gait.reset(torch.arange(4), torch.tensor([True, True, True, False]))
        gait.mode.fill_(2)
        gait.phase.zero_()
        age = torch.tensor([29, 30, 56, 40])
        actor = torch.full((4, 21), .6)
        actor[:, 4] = -1.
        action = gait.actions(actor, torch.full_like(actor, 2.), age)
        torch.testing.assert_close(action[[0, 2, 3]], actor[[0, 2, 3]])
        expected = headroom_gait(actor[1], gait.basis[1, 1], .86)
        torch.testing.assert_close(action[1], expected)
        self.assertLessEqual(float(action.abs().max()), 1.)
        self.assertGreater(float((action[1] - actor[1]).abs().sum()), .1)

    def test_alternating_release_changes_only_selected_flexion_commands(self):
        from collect_public_snapshot import alternating_release

        initial = torch.zeros(2, 6, 21)
        initial[1] = -.9
        released = alternating_release(initial, .26)
        expected = initial.clone()
        expected[:, :3, [6, 7, 8, 10, 11, 12]] -= .26
        expected[:, 3:, [14, 15, 16, 18, 19, 20]] -= .26
        torch.testing.assert_close(released, expected.clamp(-1., 1.))
        torch.testing.assert_close(initial[0], torch.zeros_like(initial[0]))
        torch.testing.assert_close(initial[1], torch.full_like(initial[1], -.9))

    def test_matched_finger_gait_preserves_signed_temporal_action_budget(self):
        from collect_public_snapshot import matched_gait_offsets
        from fork_loss import finger_gait_basis

        ticks = torch.arange(32).float() * .31
        phase = torch.stack((ticks, ticks + .8))
        permutation = torch.stack((torch.arange(21).roll(5), torch.arange(21).flip((0,))))
        for axis in range(3):
            structured, permuted = matched_gait_offsets(finger_gait_basis("cpu"), axis, phase, permutation)
            self.assertEqual(structured.shape, (2, 2, 32, 21))
            self.assertLessEqual(float(structured.abs().max()), 1.)
            torch.testing.assert_close(structured.norm(dim=-1), permuted.norm(dim=-1))
            torch.testing.assert_close(structured.diff(dim=2).norm(dim=-1), permuted.diff(dim=2).norm(dim=-1))
            torch.testing.assert_close(structured, permuted.gather(
                -1, permutation.argsort(dim=-1)[None, :, None, :].expand_as(permuted)))
            self.assertGreater(float((structured[0] - structured[1]).abs().sum()), 1.)

    def test_nominal_dynamics_diagnostic_preserves_object_ids_and_default_settings(self):
        from argparse import ArgumentParser

        from multiobj.multiobj_env import MultiObjRandomizer
        from multiobj.object_pool import build_object_pool
        from task_adapter import add_environment_profile_args, apply_environment_profile

        parser = ArgumentParser()
        add_environment_profile_args(parser)
        cfg = build_arg_parser().parse_args([])
        original_lag = cfg.dr_delay_steps
        original_bias = cfg.zero_bias_start_scale
        apply_environment_profile(cfg, parser.parse_args([]))
        self.assertEqual(cfg.dr_delay_steps, original_lag)
        self.assertEqual(cfg.zero_bias_start_scale, original_bias)
        self.assertIsNone(cfg.object_name)

        apply_environment_profile(cfg, parser.parse_args(
            ["--object-name", "cube_56p7", "--nominal-dynamics"]))
        self.assertEqual(cfg.dr_delay_steps, (0, 0))
        self.assertEqual(cfg.zero_bias_start_scale, 0.)
        self.assertTrue(cfg.calibration_ramp_mean)
        self.assertEqual(cfg.dr_kp_scale, (1., 1.))
        self.assertEqual(cfg.dr_cube_mass_fraction, 0.)
        pool = build_object_pool()
        cube = next(o for o in pool if o.name == "cube_56p7")
        self.assertEqual(MultiObjRandomizer(pool, object_name=cfg.object_name).active_indices, [cube.obj_id])
        other = next(o for o in pool if o.split == "train" and o.obj_id > 0)
        self.assertEqual(MultiObjRandomizer(pool, object_name=other.name).active_indices, [other.obj_id])
        self.assertEqual(len(MultiObjRandomizer(pool).active_indices), 24)
        with self.assertRaises(ValueError):
            MultiObjRandomizer(pool, split="ood", object_name=cfg.object_name)

    def test_full_pool_selection_rejects_cached_diagnostic_physics(self):
        import json

        from compare_policies import digest, evaluate

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            policy = root / "policy.ts"
            policy.write_bytes(b"policy fixture")
            cached = root / "report.json"
            report = dict(policy_sha256=digest(policy), seeds=[11], pairs=2, zero=False)
            cached.write_text(json.dumps(report))
            self.assertEqual(evaluate(root, policy, [11], 2), report)
            for overrides in (dict(object_name="cube_56p7"), dict(nominal_dynamics=True)):
                cached.write_text(json.dumps(dict(report, **overrides)))
                with self.assertRaisesRegex(ValueError, "Evaluation configuration mismatch"):
                    evaluate(root, policy, [11], 2)

    def test_finger_gait_changes_only_selected_exploratory_lanes(self):
        from fork_loss import BlindFingerGaitExplorer

        gait = BlindFingerGaitExplorer(3, .05, "cpu", seed=16, fraction=1., amplitude=.45)
        ids = torch.arange(3)
        gait.reset(ids, torch.tensor([True, True, False]))
        gait.mode[:] = torch.tensor([2, 3, 0])
        gait.gain.fill_(1.)
        gait.phase.zero_()
        angles = torch.zeros(3, 21)
        actor = torch.full_like(angles, .1)
        action = gait.actions(actor, angles, torch.zeros(3))
        torch.testing.assert_close(action[0] - actor[0], actor[1] - action[1])
        torch.testing.assert_close(action[2], actor[2])
        self.assertGreater(float(action[0].abs().max()), .4)
        shifted = gait.actions(actor, angles, torch.ones(3))
        self.assertGreater(float((shifted[0] - action[0]).norm()), .05)
        gait.turn_seen[:] = True
        gait.reset(ids[:1], torch.tensor([False]))
        self.assertEqual(gait.turn_seen.tolist(), [False, True, True])
        torch.testing.assert_close(gait.actions(actor, angles, torch.zeros(3))[0], actor[0])

    def test_cpu_replay_deduplicates_both_goals_across_ring_wrap(self):
        from learning import SequenceReplay

        dense = SequenceReplay(4)
        compact = SequenceReplay(4, storage_device="cpu", deduplicate_goals=True)
        identity = torch.zeros(2, 4)
        for tick in range(10):
            resets = (tick // 3) * 3
            goal = torch.tensor([10, 30 + resets], dtype=torch.uint8).reshape(2, 1, 1, 1).expand(2, 4, 3, 2)
            flag = torch.zeros(2, dtype=torch.bool)
            row = dict(image=goal, age=torch.tensor([tick, tick - resets]), prop=torch.zeros(2, 63),
                       state=torch.zeros(2, 57), target=torch.zeros(2, 57), action=torch.zeros(2, 21),
                       done=flag, drop=flag, reached=flag, reward=torch.zeros(2), info=torch.zeros(2, 29),
                       hold=torch.full((2,), tick), goal_image=goal, other_goal_image=goal + 100,
                       goal_q=identity, other_goal_q=identity, public_reset_latent=torch.zeros(2, 256),
                       collected_memory=torch.zeros(2, 256))
            for replay in (dense, compact):
                replay.add(**row)
        self.assertFalse({"goal_image", "other_goal_image"} & compact.data.keys())
        self.assertEqual(len(compact.goal_frames), 3)
        self.assertEqual(sum(compact.goal_uses.values()), 8)
        for sample in (lambda replay: replay.sample(6, 2),
                       lambda replay: replay.sample_actor_starts(8, .25, public_only=True)):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(31)
                expected = sample(dense)
                torch.manual_seed(31)
                actual = sample(compact)
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key])

    def test_wide_eager_policy_and_world_serialize_and_restore(self):
        from relative_motor import ProjectedGoalReadout
        from transfer_policy import (ConditionedActor, LatentGoalReadout, RelRotProbe, TransferredEncoder,
                                     VisualEncoder4Ch, configure_direct_actor, export_policy)

        latent_dim = 320
        visual = VisualEncoder4Ch(d_z=192, arch_version=2)
        encoder = TransferredEncoder(visual, latent_dim=latent_dim, temporal_gru=True, eager_vision=True)
        readout = LatentGoalReadout(RelRotProbe(192))
        policy = ImageGoalPolicy(encoder, ConditionedActor(readout))
        head = ProjectedGoalReadout(readout, 192, latent_dim)
        configure_direct_actor(policy, dict(projected_visual_width=192, goal_head=head.state_dict()),
                               add_goal_interaction=True)
        memory = torch.zeros(self.b, latent_dim)
        expected = policy(self.frame, self.prop, self.goal, memory)
        # Eager optics participate in optimization, including before the trace is created.
        expected[0].square().mean().backward()
        self.assertGreater(float(visual.backbone.net[0].weight.grad.norm()), 0.)
        exported = export_policy(policy)
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "policy.ts"
            exported.save(str(file))
            restored = torch.jit.load(str(file))
            actual = restored(self.frame, self.prop, self.goal, memory)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b)
        world = LatentWorld(latent_dim=latent_dim, transition_hidden=(384, 320), decoder_hidden=(320, 256),
                            unbounded_residual=True)
        state = actual[1].detach()
        torch.testing.assert_close(world.step(state, actual[0]), state, rtol=0., atol=0.)
        with torch.no_grad():
            world.transition[-1].bias.fill_(1.5)
        clone = LatentWorld.from_weights(world.state_dict())
        after = clone.step(state, actual[0])
        torch.testing.assert_close(after - state, torch.full_like(state, .225))
        torch.testing.assert_close(clone.decode(after)[0], world.decode(after)[0])

    def test_world_model_can_sample_drop_windows_without_crossing_an_earlier_reset(self):
        from learning import SequenceReplay

        replay = SequenceReplay(16)
        age = torch.zeros(2, dtype=torch.long)
        for tick in range(13):
            drop = torch.tensor([tick == 4, tick == 8])
            done = drop | torch.tensor([False, tick == 4])
            replay.add(
                age=age, image=torch.zeros(2, 4, 2, 2, dtype=torch.uint8),
                goal_image=torch.zeros(2, 4, 2, 2, dtype=torch.uint8), prop=torch.zeros(2, 63),
                state=torch.zeros(2, 57), target=torch.zeros(2, 57), action=torch.zeros(2, 21),
                done=done, drop=drop, reached=torch.zeros(2, dtype=torch.bool), reward=torch.zeros(2),
                goal_q=torch.zeros(2, 4), info=torch.zeros(2, 29), hold=torch.zeros(2))
            age = torch.where(done, 0, age + 1)
        events = replay.future_events(torch.tensor([3, 3, 6]), torch.tensor([0, 1, 1]), 6, "drop")
        torch.testing.assert_close(events, torch.tensor([True, False, True]))
        batch = replay.sample(12, 3, drop_fraction=1.)
        observed_drop = batch["drop"][:, :-1] & masks(batch["done"][:, :-1])
        self.assertTrue(observed_drop.any(dim=1).all())

    def test_angular_increment_loss_tracks_relative_turn_and_masks_drops(self):
        from in_hand_rotation_mjlab.world_model.model import quat_exp
        from learning import angular_increment_loss
        from task_adapter import matrix_to_rot6d, quat_to_matrix

        state = torch.zeros(1, 3, 57)
        rotations = quat_exp(torch.tensor([[0., 0., 0.], [0., 0., .10], [0., 0., .22]]))
        state[0, :, -6:] = matrix_to_rot6d(quat_to_matrix(rotations))
        state[0, :, 50] = torch.tensor([0., 2., 2.4])
        valid = torch.tensor([[True, False]])
        measured = angular_increment_loss(state[:, :1], state[:, 1:], state[:, :-1], state[:, 1:], valid)
        self.assertLess(float(measured), 1e-8)
        future = state[:, :1].expand(-1, 2, -1).clone().requires_grad_()
        missed_turn = angular_increment_loss(state[:, :1], future, state[:, :-1], state[:, 1:], valid)
        self.assertGreater(float(missed_turn.detach()), .4)
        missed_turn.backward()
        self.assertGreater(float(future.grad[0, 0, 48:].norm()), 0.)
        self.assertEqual(int(future.grad[0, 1].count_nonzero()), 0)

    def test_quiet_rotation_supervision_masks_motion_and_incomplete_windows(self):
        from learning import quiet_rotation_loss
        from in_hand_rotation_mjlab.world_model.model import quat_exp
        from task_adapter import matrix_to_rot6d, quat_to_matrix

        def pose(angles):
            yaw = torch.tensor(angles).deg2rad()
            axes = torch.stack((torch.zeros_like(yaw), torch.zeros_like(yaw), yaw), dim=-1)
            return matrix_to_rot6d(quat_to_matrix(quat_exp(axes)))

        start = pose([[0.], [0.], [0.]])
        actual = pose([[.5, 1.], [5., 0.], [.5, 1.]])
        predicted = pose([[4., 6.], [4., 6.], [4., 6.]]).requires_grad_()
        held = torch.tensor([[True, True], [True, True], [True, False]])
        loss, fraction = quiet_rotation_loss(start, predicted, start, actual, held)
        torch.testing.assert_close(fraction, torch.tensor(1/3))
        torch.testing.assert_close(loss.detach(), torch.tensor(2.125))
        loss.backward()
        self.assertTrue((predicted.grad[0].norm(dim=-1) > 0).all())
        self.assertEqual(int(predicted.grad[1:].count_nonzero()), 0)
        matched, _ = quiet_rotation_loss(start, actual, start, actual, held)
        self.assertLess(float(matched), 1e-4)
        empty, fraction = quiet_rotation_loss(start, actual, start, actual, torch.zeros_like(held))
        self.assertEqual(float(empty), 0.)
        self.assertEqual(float(fraction), 0.)

    def test_model_goal_distance_aligns_window_and_uses_held_tolerance_band(self):
        from in_hand_rotation_mjlab.world_model.model import quat_exp
        from learning import goal_distance_loss
        from task_adapter import matrix_to_rot6d, quat_to_matrix

        def quaternion(yaw):
            yaw = torch.tensor(yaw)
            zero = torch.zeros_like(yaw)
            return quat_exp(torch.stack((zero, zero, yaw), dim=-1))

        def pose(yaw):
            return matrix_to_rot6d(quat_to_matrix(quaternion(yaw)))

        measured_start = pose([[0.], [0.]])
        decoded_start = pose([[.4], [.3]])
        goal = quaternion([.6, .8])
        measured = pose([[.35, .36], [0., .04]])
        predicted = pose([[.62, .77], [.6, .65]]).requires_grad_()
        held = torch.tensor([[True, False], [True, True]])
        loss, fraction = goal_distance_loss(decoded_start, predicted, measured_start, measured, goal, held, .25)
        torch.testing.assert_close(fraction, torch.tensor(.25))
        self.assertGreater(float(loss.detach()), .12)
        loss.backward()
        self.assertGreater(float(predicted.grad[0, 0].norm()), 0.)
        self.assertEqual(int(predicted.grad[0, 1].count_nonzero() + predicted.grad[1].count_nonzero()), 0)
        aligned = pose([[.75, .76], [.3, .34]])
        loss, _ = goal_distance_loss(decoded_start, aligned, measured_start, measured, goal, held, .25)
        self.assertLess(float(loss), 1e-7)

    def test_cross_goal_rotation_cancels_pose_and_masks_later_frames(self):
        from learning import cross_goal_rotation_loss
        from so3_task import axis_angle_quat
        from task_adapter import matrix_to_rot6d, quat_to_matrix

        goal_axis = torch.tensor([[0., 0., 1.], [0., 0., 1.]])
        goals = quat_to_matrix(axis_angle_quat(goal_axis, torch.tensor([.6, -.6])))
        pose = quat_to_matrix(axis_angle_quat(torch.tensor([[1., 0., 0.], [0., 1., 0.]]), torch.tensor([.4, .8])))
        valid = torch.tensor([[True, False]])
        accurate = matrix_to_rot6d(goals[:, None] @ pose[None].mT)
        self.assertLess(float(cross_goal_rotation_loss(accurate, goals, valid)), 1e-8)

        wrong_goals = quat_to_matrix(axis_angle_quat(goal_axis, torch.tensor([.1, -.1])))
        wrong = matrix_to_rot6d(wrong_goals[:, None] @ pose[None].mT).requires_grad_()
        loss = cross_goal_rotation_loss(wrong, goals, valid)
        torch.testing.assert_close(loss.detach(), torch.tensor(.95), atol=1e-6, rtol=0.)
        loss.backward()
        self.assertGreater(float(wrong.grad[:, 0].norm()), 0.)
        self.assertEqual(int(wrong.grad[:, 1].count_nonzero()), 0)

    def test_cross_goal_supervision_skips_identical_goal_images(self):
        batch = self.batch()
        batch["other_goal_image"] = batch["goal_image"].clone()
        batch["other_goal_q"] = batch["goal_q"] * torch.tensor([1., -1., -1., -1.])
        observed = self.zero[:, None].expand(-1, batch["image"].size(1), -1)
        goal_head = RelativeGoalHead()
        plain, _ = paired_supervision(self.policy.encoder, goal_head, batch, observed)
        paired, _ = paired_supervision(self.policy.encoder, goal_head, batch, observed, pair_rotation_weight=.3)
        torch.testing.assert_close(paired, plain, atol=0., rtol=0.)

    def test_clipped_actuation_uses_latent_command_estimates_and_restores_from_checkpoint(self):
        world = LatentWorld(contact_conditioned=True)
        head = torch.nn.Linear(256, 42)
        with torch.no_grad():
            head.weight.zero_()
            head.bias[:21].fill_(.08)
            head.bias[21:].fill_(1.)
        calibration = dict(frame="EncoderFrameDeltaAction", ema_alpha=[1.], clip_to_joint_limits=True,
                           delta_min=[-.10], delta_max=[.10], lead=[.05], lower=[-.2], upper=[.2])
        world.configure_actuation(head, calibration, .50)
        memories = torch.zeros(2, 256)
        actions = torch.tensor([.4, -.4])[:, None].expand(-1, 21).clone().requires_grad_()
        effective = world.actuation(memories, actions, world.center[:21], world.scale[:21])
        expected = torch.tensor([.2, -.4])[:, None].expand_as(actions)
        torch.testing.assert_close(effective, expected, atol=2e-7, rtol=0.)
        delays = torch.autograd.grad(effective.sum(), actions)[0]
        torch.testing.assert_close(delays, torch.tensor([.5, 1.])[:, None].expand_as(actions))

        restored = LatentWorld(contact_conditioned=True)
        restored.load_state_dict(world.state_dict())
        torch.testing.assert_close(restored.step(memories, actions), world.step(memories, actions))
        with frozen(restored):
            derivative = torch.autograd.grad(restored.step(memories, actions).square().sum(), actions)[0]
        self.assertGreater(float(derivative.norm()), 0.)
        self.assertTrue(all(parameter.grad is None for parameter in restored.parameters()))

    def test_clipped_command_target_propagates_in_the_learned_latent_channels(self):
        world = LatentWorld()
        head = torch.nn.Linear(256, 42)
        with torch.no_grad():
            head.weight.zero_()
            head.bias.zero_()
            head.weight[:21, 23:44].copy_(torch.eye(21))
            head.weight[1, -1] = .5
            for parameter in world.transition.parameters():
                parameter.zero_()
            world.evolving[23] = 0.
        world.integrate_rotation(.02)
        calibration = dict(frame="EncoderFrameDeltaAction", ema_alpha=[1.], clip_to_joint_limits=True,
                           delta_min=[-.10], delta_max=[.10], lead=[.08], lower=[-2.], upper=[2.])
        world.configure_actuation(head, calibration, .50, 1.)
        initial = torch.zeros(2, 256)
        actions = torch.full((2, 21), .4, requires_grad=True)
        with frozen(world):
            latent = world.step(initial, actions)
            expected = torch.full((2, 20), .04 / 1.001)
            torch.testing.assert_close(latent[:, 24:44], expected, atol=1e-6, rtol=0.)
            self.assertEqual(int(latent[:, :24].count_nonzero()), 0)
            self.assertEqual(int(latent[:, 44:].count_nonzero()), 0)
            for _ in range(19):
                latent = world.step(latent, torch.full_like(actions, .4))
            derivative = torch.autograd.grad(latent.square().sum(), actions)[0]
        self.assertTrue(derivative.isfinite().all())
        self.assertEqual(int(derivative[:, 0].count_nonzero()), 0)
        self.assertGreater(float(derivative[:, 1:].norm()), 0.)
        self.assertTrue(all(parameter.grad is None for parameter in world.parameters()))

        restored = LatentWorld()
        restored.load_state_dict(world.state_dict())
        torch.testing.assert_close(restored.step(initial, actions), world.step(initial, actions))
        old = world.state_dict()
        del old["actuation.projection"]
        restored.load_state_dict(old)
        torch.testing.assert_close(restored.step(initial, actions), initial)

    def test_paired_applied_commands_train_blind_dynamics_only_while_held(self):
        from fork_loss import fork_command_error

        world = LatentWorld()
        head = torch.nn.Linear(256,42,bias=False)
        with torch.no_grad():
            head.weight.zero_()
            head.weight[:21,:21].copy_(torch.eye(21))
        start = torch.zeros(2,256)
        moves = torch.zeros(2,2,3,21)
        moves[:,0,:,0] = .08
        moves[:,1,:,0] = -.08
        valid = torch.ones(2,2,3,dtype=torch.bool)
        drop = torch.zeros_like(valid)
        drop[0,:,1] = True
        label = moves.requires_grad_()
        simulated = torch.nn.functional.pad(moves.detach(), (0,235))
        sample = dict(start_command=torch.zeros(2,21),next_command=label,valid=valid,drop=drop,
                      observed_valid=valid)
        self.assertLess(float(fork_command_error(world,head,start,simulated,sample).detach()), 1e-9)

        prediction = torch.zeros_like(simulated,requires_grad=True)
        loss = fork_command_error(world,head,start,prediction,sample)
        expected = (.25 * .5 * .08**2 + .5 * (.16 / .05 - .5)) / 21
        torch.testing.assert_close(loss.detach(), torch.tensor(expected))
        loss.backward()
        self.assertLess(float(prediction.grad[0,0,0,0]), 0.)
        self.assertGreater(float(prediction.grad[0,1,0,0]), 0.)
        self.assertEqual(int(prediction.grad[0,:,1:].count_nonzero()), 0)
        self.assertGreater(float(prediction.grad[1,:,2].norm()), 0.)
        self.assertIsNone(label.grad)

    def test_observed_one_step_rotation_fits_action_direction_from_sensory_latent(self):
        from fork_loss import observed_turn_error
        from so3_task import axis_angle_quat
        from task_adapter import matrix_to_rot6d, quat_to_matrix

        class RotationWorld:
            def __init__(self, gain):
                self.gain = torch.tensor(gain, requires_grad=True)

            def step(self, latent, command):
                increment = torch.cat((self.gain * command[..., :1], torch.zeros_like(latent[..., 1:])), -1)
                return latent + increment

            def decode(self, latent):
                turn = latent[..., 0]
                axis = turn.new_tensor([0., 0., 1.]).expand(*turn.shape, 3)
                rotation = matrix_to_rot6d(quat_to_matrix(axis_angle_quat(axis, turn)))
                return torch.cat((latent.new_zeros(*turn.shape, 51), rotation), -1), turn

        start = torch.zeros(1, 256)
        actions = torch.zeros(1, 2, 3, 21)
        actions[:, 0, :, 0], actions[:, 1, :, 0] = .12, -.1
        observed = torch.zeros(1, 2, 3, 256)
        observed[..., 0] = actions[..., 0].cumsum(dim=2)
        good = RotationWorld(1.)
        actual, _ = good.decode(observed)
        measured_start, _ = good.decode(start)
        valid = torch.ones(1, 2, 3, dtype=torch.bool)
        sample = dict(state=measured_start, target=actual, valid=valid,
                      observed_valid=valid, drop=torch.zeros_like(valid))
        self.assertLess(float(observed_turn_error(good,start,observed,actions,sample).detach()), 1e-5)
        wrong = RotationWorld(-1.)
        error = observed_turn_error(wrong,start,observed,actions,sample)
        self.assertGreater(float(error.detach()), 1.)
        error.backward()
        self.assertLess(float(wrong.gain.grad), 0.)

    def test_integrated_impulse_restores_the_metrics_callback(self):
        from types import SimpleNamespace
        from contact_labels import HandContacts

        class Metrics:
            def __init__(self):
                self.calls = 0

            def compute_substep(self):
                self.calls += 1

        metrics = Metrics()
        labels = HandContacts.__new__(HandContacts)
        labels.env = SimpleNamespace(metrics_manager=metrics, physics_dt=.01,
                                     cfg=SimpleNamespace(decimation=2), num_envs=1)
        labels.groups = torch.zeros(1, 6)
        features = torch.zeros(1, 6, 16)
        features[..., 13] = 2.
        labels.geometry = lambda layout: features
        with labels.angular_impulse(None) as accumulated:
            metrics.compute_substep()
            metrics.compute_substep()
        torch.testing.assert_close(accumulated[..., 0], torch.full((1, 6), .04))
        self.assertNotIn("compute_substep", vars(metrics))
        with self.assertRaises(ValueError), labels.angular_impulse(None):
            metrics.compute_substep()
        self.assertNotIn("compute_substep", vars(metrics))
        self.assertEqual(metrics.calls, 3)

    def test_impulse_prediction_supervises_the_latent_head_and_loads_from_checkpoint(self):
        from fork_loss import contact_impulse_error

        world = LatentWorld()
        z = torch.randn(2, 2, 256) * .1
        action = torch.randn(2, 2, 21) * .2
        original = world.step(z, action)
        world.enable_contact_impulse()
        stepped, prediction = world.step(z, action, return_impulse=True)
        torch.testing.assert_close(original, stepped, atol=0., rtol=0.)
        actual = torch.full((2, 2, 1, 6, 3), .001, requires_grad=True)
        keep = torch.ones(2, 2, 1, dtype=torch.bool)
        keep[:, 1] = False
        loss = contact_impulse_error(prediction.unsqueeze(2), actual, keep)
        loss.backward()
        self.assertGreater(float(world.impulse_head[-1].weight.grad.norm()), 0.)
        self.assertIsNone(actual.grad)
        clone = LatentWorld()
        clone.load_state_dict(world.state_dict())
        torch.testing.assert_close(clone.step(z, action, return_impulse=True)[1], prediction.detach())
        controls = action.clone().requires_grad_()
        with frozen(clone):
            clone.step(z, controls).square().sum().backward()
        self.assertGreater(float(controls.grad.norm()), 0.)
        self.assertTrue(all(parameter.grad is None for parameter in clone.parameters()))

    def test_contact_fork_supervises_latent_transition_and_excludes_reset_frames(self):
        from fork_loss import fork_contact_error

        world = LatentWorld(contact_conditioned=True)
        start = torch.randn(2, 256) * .1
        observed = (torch.randn(2, 2, 3, 256) * .1).requires_grad_()
        actions = torch.randn(2, 2, 3, 21) * .1
        latent = start[:, None].expand(-1, 2, -1)
        trajectory = []
        for action in actions.unbind(2):
            latent = world.step(latent, action)
            trajectory.append(latent)
        imagined = torch.stack(trajectory, dim=2)
        initial = torch.zeros(2, 6, dtype=torch.bool)
        future = torch.zeros(2, 2, 3, 6, dtype=torch.bool)
        future[:, 0, :, 1] = True
        valid = torch.ones(2, 2, 3, dtype=torch.bool)
        drop = torch.zeros_like(valid)
        drop[:, 1, 1] = True
        sample = dict(start_contact=initial, next_contact=future, observed_valid=valid,
                      valid=valid, drop=drop)
        loss = fork_contact_error(world, start, observed, imagined, sample)
        corrupted = future.clone()
        corrupted[:, 1, 1:] = True
        torch.testing.assert_close(loss, fork_contact_error(
            world, start, observed, imagined, dict(sample, next_contact=corrupted)))
        loss.backward()
        self.assertGreater(float(world.contact_logits.weight.grad.norm()), 0.)
        self.assertGreater(float(world.transition[0].weight.grad.norm()), 0.)
        self.assertEqual(int(observed.grad[:, 1, 1:].count_nonzero()), 0)
        self.assertGreater(float(observed.grad[:, 0].norm()), 0.)

    def test_goal_gap_prioritizes_real_orientation_difference_without_terminal_leakage(self):
        from fork_loss import fork_goal_gap_loss
        from so3_task import axis_angle_quat
        from task_adapter import matrix_to_rot6d, quat_to_matrix

        axis = torch.tensor([0., 0., 1.])
        goal = axis_angle_quat(axis, torch.tensor(.6)).unsqueeze(0)
        origin = torch.zeros(1, 57)
        origin[..., -6:] = torch.tensor([1., 0., 0., 0., 1., 0.])
        angles = torch.tensor([[[.24, .3, .1], [-.05, -.2, -.3]]])
        measured = origin[:, None, None].expand(1, 2, 3, 57).clone()
        measured[..., -6:] = matrix_to_rot6d(quat_to_matrix(axis_angle_quat(
            axis.expand(1, 2, 3, 3), angles)))
        valid = torch.ones(1, 2, 3, dtype=torch.bool)
        drop = torch.zeros_like(valid)
        drop[:, 1, 1] = True
        measured.requires_grad_()
        sample = dict(state=origin, target=measured, physical_goal=goal, valid=valid, drop=drop)
        same = measured.detach()
        reverse = same.flip(1).clone().requires_grad_()
        self.assertLess(float(fork_goal_gap_loss(same, origin, sample)), 1e-7)
        frame = quat_to_matrix(axis_angle_quat(torch.tensor([1., 0., 0.]), torch.tensor(.21)))
        rebased_start, rebased = origin.clone(), same.clone()
        for states in (rebased_start, rebased):
            states[..., -6:] = matrix_to_rot6d(rot6d_to_matrix(states[..., -6:]) @ frame)
        self.assertLess(float(fork_goal_gap_loss(rebased, rebased_start, sample)), 1e-7)
        loss = fork_goal_gap_loss(reverse, origin, sample)
        self.assertGreater(float(loss.detach()), 1.)
        loss.backward()
        self.assertGreater(float(reverse.grad[:, :, 0].norm()), 0.)
        self.assertEqual(int(reverse.grad[:, :, 1:].count_nonzero()), 0)
        self.assertIsNone(measured.grad)

        angles[:, :, 0] = torch.tensor([.025, 0.])
        small_difference = same.clone()
        small_difference[..., -6:] = matrix_to_rot6d(quat_to_matrix(axis_angle_quat(
            axis.expand(1, 2, 3, 3), angles)))
        reverse = small_difference.flip(1).clone().requires_grad_()
        small = dict(sample, target=small_difference, drop=torch.zeros_like(drop))
        self.assertEqual(float(fork_goal_gap_loss(reverse, origin, small, steps=1).detach()), 0.)
        loss = fork_goal_gap_loss(reverse, origin, small, minimum_deg=1., steps=1)
        loss.backward()
        self.assertGreater(float(reverse.grad[:, :, 0].norm()), 0.)
        self.assertEqual(int(reverse.grad[:, :, 1:].count_nonzero()), 0)

    def test_paired_state_response_relates_actions_only_until_a_drop(self):
        from fork_loss import paired_angular_velocity_loss, paired_state_response_loss

        state = torch.zeros(1, 2, 3, 57)
        state[0, 0, :, 0] = .2
        state[0, 1, :, 48] = .3
        held = torch.ones(1, 2, 3, dtype=torch.bool)
        held[0, 1, 1] = False
        scale = torch.ones(57)
        common_shift = state + 1.
        self.assertLess(float(paired_state_response_loss(common_shift, state, scale, held)), 1.e-9)
        prediction = torch.zeros_like(state, requires_grad=True)
        loss = paired_state_response_loss(prediction, state, scale, held)
        self.assertGreater(float(loss.detach()), 0.)
        loss.backward()
        self.assertGreater(float(prediction.grad[:, :, 0].norm()), 0.)
        self.assertEqual(int(prediction.grad[:, :, 1:].count_nonzero()), 0)

        prediction.grad = None
        velocity_scale = torch.ones(3)
        self.assertLess(float(paired_angular_velocity_loss(common_shift, state, velocity_scale, held)), 1.e-9)
        loss = paired_angular_velocity_loss(prediction, state, velocity_scale, held)
        loss.backward()
        self.assertGreater(float(prediction.grad[:, :, 0, 48:51].norm()), 0.)
        self.assertEqual(int(prediction.grad[..., :48].count_nonzero()), 0)
        self.assertEqual(int(prediction.grad[:, :, 1:].count_nonzero()), 0)

    def test_fork_counter_goal_reverses_the_turn_around_the_observed_pose(self):
        from fork_loss import fork_goal_pair
        from so3_task import geodesic_error, quat_conj, quat_mul
        from task_adapter import matrix_to_rot6d, quat_to_matrix
        from in_hand_rotation_mjlab.world_model.model import quat_exp

        observed = quat_exp(torch.tensor([[.4,.2,.6]]))
        command = quat_exp(torch.tensor([[0.,.3,0.]]))
        original = quat_mul(command, observed)
        rotation = matrix_to_rot6d(quat_to_matrix(observed))
        measured, opposite = fork_goal_pair(original, rotation, True).unbind(1)
        _, legacy = fork_goal_pair(original, rotation, False).unbind(1)
        torch.testing.assert_close(quat_to_matrix(measured),quat_to_matrix(command),atol=1.e-6,rtol=0.)
        torch.testing.assert_close(quat_to_matrix(opposite),quat_to_matrix(quat_conj(command)),atol=1.e-6,rtol=0.)
        self.assertGreater(float(geodesic_error(legacy,opposite)), .5)

    def test_replay_excursion_counts_forward_turn_before_a_drop(self):
        from fork_loss import measured_goal_axis_excursion
        from so3_task import quat_mul
        from task_adapter import matrix_to_rot6d, quat_to_matrix
        from in_hand_rotation_mjlab.world_model.model import quat_exp

        start_q=quat_exp(torch.tensor([[.4,.1,.2]]))
        state=torch.zeros(1,57)
        state[:,-6:]=matrix_to_rot6d(quat_to_matrix(start_q))
        relative=quat_exp(torch.tensor([[[[0.,-.4,0.],[0.,.8,0.]],[[0.,.2,0.],[.5,0.,0.]]]]))
        target=torch.zeros(1,2,2,57)
        target[...,-6:]=matrix_to_rot6d(quat_to_matrix(quat_mul(relative,start_q[:,None,None])))
        goal=quat_mul(quat_exp(torch.tensor([[0.,.3,0.]])),start_q)
        valid=torch.ones(1,2,2,dtype=torch.bool)
        drop=torch.tensor([[[False,True],[False,False]]])
        sample=dict(state=state,target=target,physical_goal=goal,valid=valid,drop=drop)
        torch.testing.assert_close(measured_goal_axis_excursion(sample),torch.tensor([.2]),atol=1.e-6,rtol=0.)

    def test_rotation_replay_bins_require_sustained_turn_before_drop(self):
        from in_hand_rotation_mjlab.world_model.model import quat_exp
        from learning import rotation_window_buckets
        from so3_task import quat_mul

        start = quat_exp(torch.tensor([[.4, -.2, .1]])).expand(5, -1)
        turn = torch.tensor([[[0., .40, 0.], [0., .50, 0.], [0., .70, 0.]],
                             [[0., -.40, 0.], [0., -.50, 0.], [0., .70, 0.]],
                             [[.70, 0., 0.], [.80, 0., 0.], [.90, 0., 0.]],
                             [[.40, 0., 0.], [-.50, 0., 0.], [.70, 0., 0.]],
                             [[0., 0., .20], [0., 0., .30], [0., 0., .48]]])
        terminal = quat_mul(quat_exp(turn), start[:, None])
        terminal[1, 0] *= -1
        held = torch.ones(5, 3, dtype=torch.bool)
        held[2, 1:] = False
        torch.testing.assert_close(rotation_window_buckets(start, terminal, held), torch.tensor([2, 3, -1, -1, -1]))

    def test_rotation_replay_reserves_windows_in_all_six_available_directions(self):
        from in_hand_rotation_mjlab.world_model.model import quat_exp
        from learning import SequenceReplay

        replay = SequenceReplay(8)
        lanes = 7
        motion = torch.zeros(lanes, 3)
        motion[:6] = torch.eye(3).repeat_interleave(2, dim=0) * torch.tensor([.45, -.45]).repeat(3)[:, None]
        start = torch.zeros(lanes, 76)
        start[:, 66] = 1.
        terminal = start.clone()
        terminal[:, 66:70] = quat_exp(motion)
        zeros = torch.zeros(lanes)
        images = torch.zeros(lanes, 4, 2, 2, dtype=torch.uint8)
        row = dict(raw=start, raw_terminal=terminal, image=images, goal_image=images, prop=zeros[:, None],
                   state=zeros[:, None], target=zeros[:, None], action=zeros[:, None], goal_q=zeros[:, None],
                   info=zeros[:, None], hold=zeros, done=zeros.bool(), drop=zeros.bool(),
                   reached=zeros.bool(), reward=zeros)
        for step in range(5):
            replay.add(**row, age=torch.full((lanes,), step, dtype=torch.long))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(310)
            sample = replay.sample(96, 3, turn_fraction=1.)
        self.assertEqual(sample["model_rotation_bucket"].bincount(minlength=6).tolist(), [16] * 6)
        diagnostics = {}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(311)
            later = replay.sample(96, 3, turn_fraction=1., late_fraction=.60, late_age=1,
                                  age_diagnostics=diagnostics)
        self.assertEqual(later["model_rotation_bucket"].bincount(minlength=6).tolist(), [16] * 6)
        self.assertGreaterEqual(float(diagnostics["model_late_window_fraction"]), .60)
        self.assertEqual(set(sample), set(later))
        self.assertEqual(sample["image"].shape[:2], (96, 4))

    def test_recorded_turn_replay_pairs_measured_targets_with_episode_safe_history(self):
        import tempfile
        from pathlib import Path
        from learning import RecordedTurnReplay

        ticks = torch.arange(8)[:, None].expand(-1, 2)
        age = ticks.clone()
        age[3:, 1] -= 3
        marker = ticks * 10 + torch.arange(2)
        physical = marker.unsqueeze(-1).float()
        data = dict(age=age, image=torch.zeros(8, 2, 4, 2, 2, dtype=torch.uint8), prop=physical,
                    state=physical, target=physical + 10, action=physical, goal_q=physical, info=physical,
                    hold=marker.float(), done=ticks < 0, drop=ticks < 0, reached=ticks < 0, reward=marker.float())
        data["done"][2, 1] = True
        meta = dict(seed=123, horizon=3, nominal_dynamics=False, object_name=None, goal_range_deg=[25., 55.])
        with tempfile.TemporaryDirectory() as path:
            file = Path(path) / "motion_123.pt"
            windows = torch.tensor([[4, 0, 2], [4, 1, 3], [1, 1, 1]])
            torch.save(dict(meta=meta, data=data, windows=windows), file)
            replay = RecordedTurnReplay(Path(path), 3, "cpu")
            batch = replay.sample(2)
        order = batch["prop"][:, 0, 0].argsort()
        torch.testing.assert_close(batch["target"][order, :, 0], torch.tensor([[50., 60., 70., 80.],
                                                                                [51., 61., 71., 81.]]))
        torch.testing.assert_close(batch["prefix_valid"][order],
                                   torch.tensor([[True, True, True, True], [False, False, False, True]]))
        self.assertNotIn("goal_image", batch)

    def test_fork_turn_weight_tracks_rotation_differences_before_drop(self):
        from fork_loss import fork_turn_weights
        from so3_task import quat_mul
        from task_adapter import matrix_to_rot6d, quat_to_matrix
        from in_hand_rotation_mjlab.world_model.model import quat_exp

        start = quat_exp(torch.tensor([[.4, .1, .2]]))
        initial = torch.zeros(1, 57)
        initial[:, -6:] = matrix_to_rot6d(quat_to_matrix(start))
        turn = torch.zeros(1, 2, 5, 3)
        turn[..., 1] = torch.tensor([[[.01, .08, .16, .30, .50], [.01, .02, .10, .10, .10]]])
        target = torch.zeros(1, 2, 5, 57)
        target[..., -6:] = matrix_to_rot6d(quat_to_matrix(quat_mul(quat_exp(turn), start[:, None, None])))
        held = torch.ones(1, 2, 5, dtype=torch.bool)
        held[:, 1, 3] = False
        torch.testing.assert_close(fork_turn_weights(target, initial, held),
                                   torch.tensor([[1., 4., 1., 1., 1.]]), atol=1e-5, rtol=0.)

    def test_evaluation_rotation_components_are_signed_and_use_the_start_frame(self):
        from task_adapter import rotation_components
        from so3_task import quat_conj, quat_mul
        from in_hand_rotation_mjlab.world_model.model import quat_exp

        goal = torch.tensor([[0.,1.,0.]]).expand(3, -1)
        start = quat_exp(torch.tensor([[.4,0.,.2]])).expand(3, -1)
        turn = quat_exp(torch.tensor([[0.,.3,0.],[0.,-.2,0.],[.3,0.,.4]]))
        target = quat_mul(turn, start)
        toward, across = rotation_components(target, quat_conj(start), goal)
        torch.testing.assert_close(toward, torch.tensor([.3,-.2,0.]), atol=1.e-6, rtol=0.)
        torch.testing.assert_close(across, torch.tensor([0.,0.,.5]), atol=1.e-6, rtol=0.)

    def test_finger_exploration_moves_only_the_selected_flexion_group(self):
        from fork_loss import finger_flexion_delta

        finger=torch.arange(5)
        amplitudes=torch.linspace(.2,.6,5)[:,None]
        delta=finger_flexion_delta(finger,amplitudes)
        self.assertEqual(delta.shape,(5,21))
        for i,expected in enumerate(((2,3,4),(6,7,8),(10,11,12),(14,15,16),(18,19,20))):
            self.assertEqual(delta[i].nonzero().flatten().tolist(),list(expected))
        torch.testing.assert_close(delta.sum(-1),3*amplitudes[:,0])

    def test_opposed_finger_pulses_balance_flexion_and_match_the_random_budget(self):
        from collect_public_snapshot import match_action_budget
        from fork_loss import opposed_finger_delta

        delta = opposed_finger_delta(torch.arange(3), torch.full((3, 1), .4))
        flexion = delta[:, [2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20]]
        expected = torch.tensor([[.4, -.2, -.2, 0., 0.],
                                 [.4, 0., 0., -.2, -.2],
                                 [0., .2, .2, -.2, -.2]])
        torch.testing.assert_close(flexion, expected.repeat_interleave(3, dim=1))
        self.assertTrue((delta[:, [0, 1, 5, 9, 13, 17]] == 0).all())
        room = torch.linspace(.08, .9, 21)
        structured, random = match_action_budget(delta.clamp(-room, room), room.expand_as(delta))
        self.assertTrue((structured.abs() <= room).all())
        self.assertTrue((random.abs() <= room).all())
        torch.testing.assert_close(structured.norm(dim=-1), random.norm(dim=-1))

    def test_stage3_probe_shares_budget_without_exceeding_either_action_bound(self):
        from collect_public_snapshot import match_probe_budgets

        room = torch.tensor([[.05, .6, .1], [.9, .4, .6], [0., 0., 0.]])
        directions = torch.tensor([[[-1., .2, 0.], [.1, -.2, .7], [.1, 0., 0.]],
                                   [[.2, 0., 1.], [0., .4, 0.], [.8, 0., 1.]],
                                   [[0., 1., 0.], [-.2, -.5, 0.], [0., .9, .2]]])
        offset = match_probe_budgets(directions, room)
        self.assertTrue((offset.abs() <= room).all())
        self.assertTrue((offset * directions >= 0.).all())
        self.assertTrue((offset[:, :2].norm(dim=-1) > 0).all())
        self.assertEqual(float(offset[:, 2].abs().max()), 0.)
        torch.testing.assert_close(offset.norm(dim=-1), offset[:1].norm(dim=-1).expand(3, -1))

    def test_reversed_pulse_pair_only_changes_prefix_order(self):
        from collect_public_snapshot import reversed_pulse_pair

        center = torch.tensor([[.8, -.7], [.2, -.3]])
        delta = torch.tensor([[.5, -.4], [.3, .2]])
        nominal = torch.linspace(-.5, .5, 40).reshape(2, 10, 2)
        plus_first, minus_first = reversed_pulse_pair(center, delta, nominal, 4)
        torch.testing.assert_close(plus_first[:, :4], minus_first[:, :4].flip(dims=(1,)))
        torch.testing.assert_close(plus_first[:, 4:], nominal[:, 4:])
        torch.testing.assert_close(minus_first[:, 4:], nominal[:, 4:])
        self.assertTrue((plus_first.abs() <= 1).all())
        self.assertTrue((minus_first.abs() <= 1).all())

    def test_pitch_exploration_respects_action_bounds_and_matches_the_reference_norm(self):
        from fork_loss import pitch_gait_pulse

        reference=torch.full((3,21),.15)
        reference[1].zero_()
        room=torch.full_like(reference,.7)
        room[2].zero_()
        norm_input=reference.clamp(-room,room)
        delta=pitch_gait_pulse(torch.tensor([.65,1.25,2.4]),torch.tensor([1,-1,1]),norm_input,room)
        self.assertTrue((delta.abs()<=room).all())
        torch.testing.assert_close(delta.norm(dim=-1),norm_input.norm(dim=-1),atol=.005,rtol=0.)
        self.assertTrue((delta[:,[1,5,9,13,17]]==0).all())

    def test_observed_rotation_supervision_uses_relative_motion_and_episode_mask(self):
        from learning import relative_rotation_loss
        from task_adapter import matrix_to_rot6d

        def rotation(angle):
            c,s=angle.cos(),angle.sin()
            zero,one=torch.zeros_like(c),torch.ones_like(c)
            return torch.stack((c,-s,zero,s,c,zero,zero,zero,one),-1).reshape(-1,3,3)

        local_basis=torch.tensor([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
        angles=torch.tensor([.19,0.],requires_grad=True)
        start=matrix_to_rot6d(local_basis)[None,None]
        end=matrix_to_rot6d(rotation(angles) @ local_basis)[None]
        truth_start=matrix_to_rot6d(torch.eye(3))[None,None]
        truth_end=matrix_to_rot6d(rotation(torch.tensor([.2,.8])))[None]
        valid=torch.tensor([[True,False]])
        loss=relative_rotation_loss(start,end,truth_start,truth_end,valid)
        torch.testing.assert_close(loss,torch.tensor(.01),atol=1e-6,rtol=0.)
        loss.backward()
        torch.testing.assert_close(angles.grad,torch.tensor([-1.,0.]),atol=1e-5,rtol=0.)

    def test_integrated_latent_rotation_and_restoration(self):
        from task_adapter import matrix_to_rot6d
        world = LatentWorld()
        world.integrate_rotation(.05)
        with torch.no_grad():
            world.transition[-1].weight.zero_()
            world.transition[-1].bias.zero_()
        z = torch.zeros(1, 256)
        # Start with the object rotated around x, then turn it about the palm z axis.
        initial = torch.tensor([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
        identity = matrix_to_rot6d(torch.eye(3))
        z[:, -6:] = (matrix_to_rot6d(initial) - identity) / 2
        z[:, -7] = 1 / 6
        action = torch.zeros(1, 21)
        next_z = world.step(z, action)
        angle = torch.tensor(.05 * (1. + .75) / 2)
        c, s = angle.cos(), angle.sin()
        turn = torch.tensor([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        physical, _ = world.decode(next_z)
        torch.testing.assert_close(physical[0, 48:51], torch.tensor([0., 0., .75]))
        torch.testing.assert_close(rot6d_to_matrix(physical[0, -6:]), turn @ initial)
        restored = LatentWorld()
        restored.load_state_dict(world.state_dict())
        torch.testing.assert_close(restored.step(z, action), next_z)
        torch.testing.assert_close(restored.decode(z)[0], world.decode(z)[0])
        from learning import subtick_rotation_loss
        start = world.decode(z)[0][:, None]
        end = physical[:, None].clone()
        end[..., 48:51] = 0
        valid = torch.ones(1, 1, dtype=torch.bool)
        torch.testing.assert_close(subtick_rotation_loss(start,end,start,end,valid,.05), torch.tensor(0.))
        self.assertGreater(float(subtick_rotation_loss(start,start,start,end,valid,.05)), 0.)

    def test_imagined_pulse_direction(self):
        from learning import pulse_direction

        def rotation(angle):
            c, s = angle.cos(), angle.sin()
            return torch.stack((c, s, 0*s, -s, c, 0*s), -1)

        class World:
            def step(self, z, action):
                return z + action[:, :1]

            def decode(self, z):
                return rotation(z[:, 0]), None

        class Actor:
            def comparator(self, z, goal):
                return rotation(goal[:, 0])

            def __call__(self, z, goal):
                return 0*z, None

        with torch.no_grad():
            z = torch.zeros(3, 1)
            center = torch.tensor([[0.], [0.], [1.]])
            goal = torch.tensor([[.7], [-.7], [.7]])
            delta, gain = pulse_direction(Actor(), World(), z, goal, center, 4, 2, .1)
        torch.testing.assert_close(delta.flatten(), torch.tensor([.1, -.1, 0.]))
        torch.testing.assert_close(gain, torch.tensor([.4, .4, 0.]).rad2deg())

    def setUp(self):
        torch.manual_seed(84)
        torch.set_num_threads(1)
        self.policy = ImageGoalPolicy()
        self.world = LatentWorld()
        self.world.center[-6:] = torch.tensor([1., 0., 0., 0., 1., 0.])
        self.world.scale[-6:] = 0.2
        self.b = 3
        self.frame = torch.rand(self.b, 4, 96, 128)
        self.goal = torch.rand_like(self.frame)
        self.prop = torch.randn(self.b, 63)
        self.zero = torch.zeros(self.b, 256)

    def test_export_sensor_only(self):
        self.check_sensor_only_export(self.policy)

    def test_paired_evaluation_retains_only_matching_individual_grasps(self):
        import copy
        import numpy as np
        from compare_policies import match_initial_conditions
        a=dict(start=np.zeros((4,76)),prop=np.zeros((4,63)),goals=np.zeros((2,4,4)),
               object=np.arange(4),material=np.arange(4),images=list("abcd"),goal_hash=[list("pqrs"),list("tuvw")])
        b=copy.deepcopy(a)
        b["start"][1,63]=.001
        b["goals"][1,3,0]=.03
        b["goal_hash"][0][2]="x"
        b["prop"][0,7]=1e-6
        physics,optics=match_initial_conditions(a,b)
        self.assertEqual(physics.tolist(),[True,False,True,False])
        self.assertEqual(optics.tolist(),[True,True,False,True])
        self.assertEqual((physics&optics).tolist(),[True,False,False,False])

    def test_servo_channels_fold_standardization_into_one_gru(self):
        from fit_servo_gru import embed_servo,recurrent_copy
        cell=torch.nn.GRUCell(255,256)
        x=torch.randn(4,9,255)
        center=torch.randn(63)
        scale=torch.rand(63)+.1
        for width in (64,128):
            servo=torch.nn.GRU(63,width,batch_first=True)
            embed_servo(cell,servo,center,scale)
            result=recurrent_copy(cell)(x)[0]
            expected=servo((x[...,192:]-center)/scale)[0]
            torch.testing.assert_close(result[...,-width:],expected)

    def test_reset_visual_reference_survives_blind_rollout_and_optimizer(self):
        from calibrate_reset_anchor import install_anchor
        memory=self.policy.encoder.memory
        indices=torch.tensor([3,19,26])
        install_anchor(memory,indices,torch.randn(2,memory.input_size)*.1,torch.zeros(2))
        self.world.evolving[indices]=0.
        restore=self.world.preserve_reference(memory)
        hidden=memory(torch.randn(3,memory.input_size),self.zero)
        anchor=hidden[:,indices].detach().clone()
        for _ in range(20):
            hidden=memory(torch.randn(3,memory.input_size),hidden)
        torch.testing.assert_close(hidden[:,indices],anchor,rtol=0,atol=3e-6)
        blind=self.world.step(hidden,torch.randn(3,21))
        torch.testing.assert_close(blind[:,indices],hidden[:,indices],rtol=0,atol=0)
        rows=torch.cat((indices,indices+256,indices+512))
        original=memory.weight_ih[rows].detach().clone()
        with torch.no_grad():
            memory.weight_ih.add_(.01)
        restore()
        torch.testing.assert_close(memory.weight_ih[rows],original,rtol=0,atol=0)
        saved=self.world.state_dict()
        del saved["evolving"]
        old=LatentWorld()
        old.load_state_dict(saved)
        self.assertIsNone(old.preserve_reference(memory))

    def test_calibration_streams_reproduce_public_gru_and_reject_missing_ticks(self):
        from fit_recurrent_context import pack_streams,recurrent_copy
        cell=torch.nn.GRUCell(4,5)
        sensor=torch.randn(5,4)
        time=dict(stream=torch.tensor([0,1,0,1,0]),tick=torch.tensor([0,0,1,1,2]))
        group=pack_streams(time,{"input":sensor})
        h=torch.zeros(2,5)
        zs=[]
        for x in group["input"].unbind(1):
            h=cell(x,h)
            zs.append(h)
        torch.testing.assert_close(recurrent_copy(cell)(group["input"])[0],torch.stack(zs,1))
        self.assertEqual(group["valid"].tolist(),[[True,True,True],[True,True,False]])
        for wrong_last_tick in (1,3):
            with self.assertRaises(ValueError):
                pack_streams(dict(time,tick=torch.tensor([0,0,1,1,wrong_last_tick])),{"input":sensor})

    def check_sensor_only_export(self, policy):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            prog = torch.jit.script(policy.eval())
            prog.save(str(path / "actor.ts"))
            reference, _ = policy(self.frame, self.prop, self.goal, self.zero)
            torch.save((self.frame, self.prop, self.goal, self.zero, reference.detach()), path / "data.pt")
            code = """
import sys
import torch
from pathlib import Path
base = Path(sys.argv[1])
policy = torch.jit.load(str(base / 'actor.ts'))
frame, prop, goal, h, reference = torch.load(base / 'data.pt', weights_only=True)
a, memory = policy(frame, prop, goal, h)
torch.testing.assert_close(a, reference)
a2, _ = policy.step(frame, prop, policy.encode_goal(goal), h)
torch.testing.assert_close(a, a2)
assert not any(name.split('.')[0] in ('mujoco', 'mjlab', 'warp', 'learning', 'task_adapter') for name in sys.modules)
assert not any('decoder' in k or 'transition' in k or 'critic' in k for k in policy.state_dict())
assert a.shape == (3,21) and memory.shape == (3,256)
assert not torch.equal(policy(frame, prop, goal.roll(1,0), h)[0], a)
assert not torch.equal(policy(frame, prop, goal, memory)[0], a)
"""
            subprocess.run([sys.executable, "-I", "-c", code, d], check=True, cwd=d, env=dict(os.environ, OMP_NUM_THREADS="1"))

    def test_transferred_actor_and_shared_trunk(self):
        from transfer_policy import (ConditionedActor, LatentGoalReadout, RelRotProbe,
                                     TransferredEncoder, VisualEncoder4Ch)
        encoder = TransferredEncoder(VisualEncoder4Ch(d_z=192, arch_version=2))
        head = LatentGoalReadout(RelRotProbe(192)).requires_grad_(False)
        policy = ImageGoalPolicy(encoder, ConditionedActor(head))
        self.check_sensor_only_export(policy)
        batch = self.batch()
        batch["other_goal_image"] = pack_image(self.goal.roll(1, 0))
        batch["other_goal_q"] = batch["goal_q"].clone()
        batch["other_goal_q"][:, 1:] *= -1
        loss, _, _, _, observed, predicted = model_objective(
            encoder, self.world, batch, return_live=True, return_predictions=True)
        aux, _ = paired_supervision(encoder, head, batch, observed, predicted)
        (loss + aux).backward()
        for module in (encoder.visual, encoder.memory, self.world.transition, self.world.decoder):
            self.assertGreater(sum(float(p.grad.norm()) for p in module.parameters() if p.grad is not None), 0.)
        cfg = build_arg_parser().parse_args([])
        reward = TaskReward(torch.zeros(21), torch.tensor([0., 0., .2]), torch.tensor([1., 0., 0., 0.]), .05, cfg)
        previous_output = policy.actor.output.weight.detach().clone()
        critic = critic_network(192)
        norm, _ = actor_update(policy, self.world, critic, torch.optim.Adam(policy.actor.parameters()),
                               batch, reward, 20, .99, .3)
        self.assertGreater(float(norm), 0.)
        self.assertFalse(torch.equal(previous_output, policy.actor.output.weight))
        for module in (encoder, self.world, critic, head):
            self.assertTrue(all(p.grad is None for p in module.parameters()))

    def batch(self):
        b, t = self.b, 5
        state = self.world.center.expand(b, t, -1) + 0.1 * torch.randn(b, t, 57)
        goal = matrix_to_quat(rot6d_to_matrix(torch.randn(b, 6)))
        return dict(image=pack_image(self.frame)[:, None].repeat(1,t,1,1,1),
                    goal_image=pack_image(self.goal), prop=self.prop[:, None].repeat(1,t,1),
                    state=state, target=state + 0.02, done=torch.zeros(b,t,dtype=torch.bool),
                    drop=torch.zeros(b,t,dtype=torch.bool), action=torch.rand(b,t,21),
                    info=torch.zeros(b,29), goal_q=goal, hold=torch.zeros(b),
                    prefix_valid=torch.zeros(b,0,dtype=torch.bool))

    def test_action_branch_embedding_reward_orders_the_two_real_outcomes(self):
        from fork_loss import branch_goal_embedding_loss
        from so3_task import axis_angle_quat
        from task_adapter import matrix_to_rot6d, quat_to_matrix
        import torch.nn.functional as F
        goal=pack_image(self.goal)
        vector=F.normalize(self.policy.encode_goal(unpack_image(goal)).detach(),dim=-1)
        orth=vector.roll(1,-1)
        orth=F.normalize(orth-(orth*vector).sum(-1,keepdim=True)*vector,dim=-1)
        dims=vector.size(-1)
        bands=torch.tensor([.3,.9])
        target=self.world.center.expand(self.b,2,5,-1).clone()
        rotation=axis_angle_quat(torch.tensor([[1.,0.,0.],[1.,0.,0.]]),bands)
        target[...,-6:]=matrix_to_rot6d(quat_to_matrix(rotation))[None,:,None]
        sample=dict(goal_image=goal,physical_goal=torch.tensor([[1.,0.,0.,0.]]).expand(self.b,4),
                    target=target,valid=torch.ones(self.b,2,5,dtype=torch.bool),
                    drop=torch.zeros(self.b,2,5,dtype=torch.bool))
        latent=torch.zeros(self.b,2,5,256)
        features=bands.cos()[None,:,None]*vector[:,None]+bands.sin()[None,:,None]*orth[:,None]
        latent[...,:dims]=features[:,:,None]
        bad=latent.flip(1).requires_grad_()
        correct=branch_goal_embedding_loss(self.policy.encoder,latent,sample)
        wrong=branch_goal_embedding_loss(self.policy.encoder,bad,sample)
        self.assertLess(float(correct.detach()),float(wrong.detach()))
        wrong.backward()
        self.assertGreater(float(bad.grad.norm()),0.)
        self.assertGreater(float(self.policy.encoder.visual[-2].weight.grad.norm()),0.)

    def test_paired_embedding_supervision_reaches_current_and_goal_features(self):
        class FixedHead(torch.nn.Module):
            def forward(self,z,goal):
                return z.new_tensor([1.,0.,0.,0.,1.,0.]).expand(*z.shape[:-1],-1)
        batch=self.batch()
        batch["other_goal_image"]=batch["goal_image"].roll(1,0)
        batch["other_goal_q"]=batch["goal_q"]*torch.tensor([1.,-1.,-1.,-1.])
        observed=torch.randn(self.b,5,256,requires_grad=True)
        loss,feature=paired_supervision(self.policy.encoder,FixedHead(),batch,observed,embedding_weight=.2)
        loss.backward()
        self.assertGreater(float(observed.grad.norm()),0.)
        self.assertGreater(float(self.policy.encoder.visual[-2].weight.grad.norm()),0.)
        self.assertFalse(feature.requires_grad)
        self.assertTrue(all(p.grad is None for p in self.policy.actor.parameters()))

    def test_visual_reward_goal_uses_only_starting_sensors_and_stays_fixed(self):
        from learning import observed_actor_starts
        from task_adapter import quat_to_matrix
        from transfer_policy import ConditionedActor,LatentGoalReadout,RelRotProbe,TransferredEncoder,VisualEncoder4Ch
        from relative_motor import ProjectedGoalReadout
        head=ProjectedGoalReadout(LatentGoalReadout(RelRotProbe(192)),111)
        policy=ImageGoalPolicy(TransferredEncoder(VisualEncoder4Ch(d_z=192,arch_version=2)),ConditionedActor(head))
        batch=self.batch()
        batch["other_goal_image"]=batch["goal_image"].roll(1,0)
        batch["other_goal_q"]=batch["goal_q"].clone()
        z,_,g=observed_actor_starts(policy,batch,0)
        z=z.repeat(2,1)
        expected=(rot6d_to_matrix(head(z,g))@rot6d_to_matrix(self.world.decode(z)[0][:,-6:])).detach()
        batch["goal_q"].fill_(float("nan"))
        batch["other_goal_q"].fill_(float("nan"))
        cfg=build_arg_parser().parse_args([])
        score=TaskReward(torch.zeros(21),torch.tensor([0.,0.,.2]),torch.tensor([1.,0.,0.,0.]),.05,cfg)
        actual=[]
        def capture(before,after,info,goal,hold,*args):
            actual.append(quat_to_matrix(goal))
            return score(before,after,info,goal,hold,*args)
        gn,_=actor_update(policy,self.world,critic_network(192),torch.optim.Adam(policy.actor.parameters()),batch,
                          capture,4,.99,.3,visual_reward_goal=True)
        self.assertEqual(len(actual),4)
        for value in actual:
            torch.testing.assert_close(value,expected,rtol=3e-5,atol=3e-6)
        self.assertGreater(float(gn),0.)
        self.assertTrue(all(p.grad is None for module in (policy.encoder,self.world,head) for p in module.parameters()))

    def test_reset_supervision_uses_retained_episode_starts(self):
        from learning import SequenceReplay,reset_anchor_loss
        replay=SequenceReplay(3)
        for ages in ([0,0,0],[1,1,1],[2,2,2],[3,0,3]):
            age=torch.tensor(ages)
            replay.add(image=pack_image(self.frame),prop=self.prop,state=age.float()[:,None].expand(-1,57),age=age)
        rows=replay.sample_resets(5)
        torch.testing.assert_close(rows["prop"],self.prop[1].expand(5,-1))
        reset_anchor_loss(self.policy.encoder,self.world,rows).backward()
        self.assertGreater(float(self.world.decoder[-1].weight.grad.norm()),0.)
        self.assertGreater(float(self.policy.encoder.memory.weight_ih.grad.norm()),0.)

    def test_actor_reward_works_without_any_simulator_fields_in_replay(self):
        from learning import SequenceReplay, observed_actor_starts
        from task_adapter import quat_to_matrix, reward_state
        from transfer_policy import ConditionedActor,LatentGoalReadout,RelRotProbe,TransferredEncoder,VisualEncoder4Ch
        policy=ImageGoalPolicy(TransferredEncoder(VisualEncoder4Ch(d_z=192,arch_version=2)),
                               ConditionedActor(LatentGoalReadout(RelRotProbe(192))))
        replay=SequenceReplay(8)
        first=policy.encoder(self.frame.roll(1,0),self.prop.roll(1,0),self.zero).detach()
        for tick in range(4):
            replay.add(image=pack_image(self.frame),prop=self.prop,goal_image=pack_image(self.goal),
                       other_goal_image=pack_image(self.goal.roll(1,0)),collected_memory=self.zero,
                       public_reset_latent=first,age=torch.full((self.b,),tick))
        batch=replay.sample_actor_starts(4,.25,public_only=True)
        self.assertEqual(set(batch),{"image","prop","goal_image","other_goal_image","collected_memory","public_reset_latent"})
        cfg=build_arg_parser().parse_args([])
        score=TaskReward(torch.zeros(21),torch.tensor([0.,0.,.2]),torch.tensor([1.,0.,0.,0.]),.05,cfg)
        with torch.no_grad():
            start=self.world.decode(batch["public_reset_latent"])[0]
            expected=torch.cat((start[:,:21],score.task.world_pos(reward_state(start))),-1).repeat(2,1)
        seen=[]
        def capture(before,after,info,goal,hold,*args):
            torch.testing.assert_close(info[:,:24],expected)
            seen.append(len(goal))
            return score(before,after,info,goal,hold,*args)
        capture.task=score.task
        norm,_=actor_update(policy,self.world,critic_network(192),torch.optim.Adam(policy.actor.parameters()),
                            batch,capture,20,.99,.3,visual_reward_goal=True,public_reward_anchors=True)
        self.assertEqual(seen,[8]*20)
        self.assertGreater(float(norm),0.)
        with torch.no_grad():
            _,_,features = observed_actor_starts(policy,batch,0)
            reset = batch["public_reset_latent"].repeat(2,1)
            rotation = rot6d_to_matrix(self.world.decode(reset)[0][:,-6:])
            visual_target = rot6d_to_matrix(policy.actor.comparator(reset,features)) @ rotation

        recorded = []
        def capture_reset(before,after,info,goal,hold,*args):
            recorded.append(quat_to_matrix(goal))
            return score(before,after,info,goal,hold,*args)

        capture_reset.task = score.task
        norm,_ = actor_update(policy,self.world,critic_network(192),torch.optim.Adam(policy.actor.parameters()),
                              batch,capture_reset,20,.99,.3,visual_reward_goal=True,public_reward_anchors=True,
                              visual_goal_at_reset=True)
        self.assertGreater(float(norm),0.)
        self.assertEqual(len(recorded),20)
        for value in recorded:
            torch.testing.assert_close(value,visual_target,rtol=3e-5,atol=3e-6)
        with self.assertRaisesRegex(ValueError,"independent public observations"):
            actor_update(policy,self.world,critic_network(192),torch.optim.Adam(policy.actor.parameters()),
                         dict(batch,info=torch.zeros(4,29)),capture,20,.99,.3,visual_reward_goal=True,public_reward_anchors=True)
        for module in (self.world,policy.encoder,policy.actor.comparator):
            self.assertTrue(all(p.grad is None for p in module.parameters()))

    def test_measured_branch_goal_supervision_uses_matching_camera_tick(self):
        from fit_public_goal import branch_rows
        from task_adapter import matrix_to_rot6d
        goal=self.zero[:,:4].clone()
        goal[:,0]=1.
        initial=self.world.center.expand(self.b,-1).clone()
        turn=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        states=initial[:,None,None].expand(-1,2,4,-1).clone()
        states[:,:,3,-6:]=matrix_to_rot6d(turn)
        frame=pack_image(self.frame)
        valid=torch.ones(self.b,2,4,dtype=torch.bool)
        valid[:,1,3]=False
        data=dict(image=frame[:,None],prop=self.prop[:,None],state=initial,target=states,
                  physical_goal=goal,goal_image=pack_image(self.goal),perturbation=torch.tensor([0,1,0]),
                  next_image=frame[:,None,None].expand(-1,2,4,-1,-1,-1),
                  next_prop=self.prop[:,None,None].expand(-1,2,4,-1),observed_valid=valid)
        with tempfile.TemporaryDirectory() as tmp:
            torch.save(dict(meta={"seed":17},batch=data),Path(tmp)/"forks_17.pt")
            start,future=list(branch_rows(self.policy,[Path(tmp)]))
        self.assertEqual(start[0],17)
        self.assertEqual(len(start[1]["z"]),2)
        torch.testing.assert_close(start[1]["correction"],matrix_to_rot6d(torch.eye(3)).expand(2,-1))
        torch.testing.assert_close(future[1]["correction"],matrix_to_rot6d(turn.T).expand(self.b,-1))

    def test_one_step_model_uses_real_causal_predecessors_and_stops_sensor_targets(self):
        from fork_loss import observed_step_loss
        class Add(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.slope=torch.nn.Parameter(torch.tensor(1.))
            def step(self,state,action):
                return state+self.slope*action
        world=Add()
        commands=torch.tensor([[[[.1],[.2],[.3]], [[-.2],[-.3],[-.4]]]])
        actual=commands.cumsum(2).requires_grad_()
        valid=torch.ones(1,2,3,dtype=torch.bool)
        valid[:,:,2]=False
        with torch.no_grad():
            actual[:,:,2]=13.
        start=torch.zeros(1,1,requires_grad=True)
        correct=observed_step_loss(world,start,actual,commands,valid)
        self.assertLess(float(correct.detach()),1e-10)
        with torch.no_grad():
            world.slope.zero_()
        wrong=observed_step_loss(world,start,actual,commands,valid)
        wrong.backward()
        self.assertLess(float(world.slope.grad),0.)
        self.assertIsNone(start.grad)
        self.assertIsNone(actual.grad)

    def test_paired_task_return_includes_terminal_once_and_keeps_state_gradients(self):
        from fork_loss import pair_task_returns, task_return_contrast
        def simple(before,after,info,goal,hold,action,previous,pre,drop):
            return after[:,0]-10*drop,hold,torch.zeros_like(drop,dtype=torch.bool)
        start = torch.zeros(1,57)
        future = torch.ones(2,4,57)
        drop = torch.tensor([[0.,1.,0.,0.],[0.,0.,0.,0.]])
        actions = torch.zeros(1,2,4,21)
        val = pair_task_returns(start,future,drop,torch.ones_like(drop),actions,torch.zeros(1,4),torch.zeros(1,24),
                                torch.zeros(1,21),simple,1.)
        torch.testing.assert_close(val,torch.tensor([[-8.,4.]]))
        z = torch.randn(self.b,256)
        reset = z.clone().requires_grad_()
        latents = torch.randn(self.b,2,4,256,requires_grad=True)
        goal = matrix_to_quat(rot6d_to_matrix(torch.randn(self.b,6)))
        target = self.world.center.expand(self.b,2,4,57)
        sample = dict(physical_goal=goal,state=target[:,0,0],target=target,action=torch.rand(self.b,2,4,21),
                      prop=self.prop[:,None],valid=torch.ones(self.b,2,4,dtype=torch.bool),
                      drop=torch.zeros(self.b,2,4,dtype=torch.bool))
        sample["drop"][:,0,-1]=True
        cfg = build_arg_parser().parse_args([])
        reward = TaskReward(torch.zeros(21),torch.tensor([0.,0.,.2]),torch.tensor([1.,0.,0.,0.]),.05,cfg)
        task_return_contrast(self.world,z,latents,sample,reward,.99,reset).backward()
        self.assertTrue(torch.isfinite(latents.grad).all() and latents.grad.norm()>0)
        self.assertGreater(float(self.world.decoder[-1].weight.grad[-1].norm()),0.)
        self.assertIsNone(reset.grad)

    def test_motion_sampling_buckets_ignore_separation_after_a_drop(self):
        from fork_loss import branch_motion_bins
        from so3_task import axis_angle_quat
        from task_adapter import matrix_to_rot6d,quat_to_matrix

        future=self.world.center.expand(4,2,3,-1).clone()
        axis=future.new_tensor([[0.,0.,1.]]).expand(4,-1)
        turn=matrix_to_rot6d(quat_to_matrix(axis_angle_quat(axis,future.new_tensor([.4,3.,10.,19.]).deg2rad())))
        future[:,0,:2,-6:]=turn[:,None]
        future[:,0,2,-6:]=turn[3]
        live=torch.ones(4,2,3,dtype=torch.bool)
        dropped=torch.zeros_like(live)
        dropped[:,0,-1]=True
        self.assertEqual(branch_motion_bins(dict(target=future,valid=live,drop=dropped)).tolist(),[0,1,2,3])

    def test_local_task_return_normalizes_the_commanded_action_secant(self):
        import torch.nn.functional as F
        from fork_loss import task_return_contrast

        class LinearReward:
            task = type("Task",(),{"world_pos":lambda self,state:state[:,63:66]})()

            def __call__(self, before, after, info, goal, hold, action, previous, pre, drop):
                return action[:,0],hold,torch.zeros_like(hold,dtype=torch.bool)

        z=torch.randn(self.b,256)
        latent=z[:,None,None].expand(-1,2,4,-1)
        goal=z.new_tensor([1.,0.,0.,0.]).expand(self.b,-1)
        state=self.world.center.expand(self.b,-1)
        class StableWorld:
            def decode(self, code):
                return state[0].expand(*code.shape[:-1],57),code.new_full(code.shape[:-1],-100.)

        action=z.new_zeros(self.b,2,4,21)
        action[:,0,:,0]=.35
        action[:,1,:,0]=-.35
        sample=dict(action=action,physical_goal=goal,state=state,target=state[:,None,None].expand(-1,2,4,-1),
                    drop=torch.zeros(self.b,2,4,dtype=torch.bool),valid=torch.ones(self.b,2,4,dtype=torch.bool),
                    prop=self.prop[:,None])
        fraction=.24
        loss=task_return_contrast(StableWorld(),z,latent,sample,LinearReward(),1.,z,
                                  local_actions=action*fraction,local_fraction=fraction,command_frame=True)
        torch.testing.assert_close(loss,.15*F.softplus(z.new_tensor(-2.8)))

    def test_task_return_uses_reverse_goal_about_the_measured_fork_pose(self):
        from fork_loss import task_return_contrast
        from so3_task import axis_angle_quat, quat_mul
        from task_adapter import geodesic_error, matrix_to_rot6d, quat_to_matrix

        q_start = axis_angle_quat(torch.tensor([[1., 0., 0.]]).expand(self.b, -1), torch.full((self.b,), .4))
        axis = torch.tensor([[0., 0., 1.]]).expand(self.b, -1)
        q_plus = quat_mul(axis_angle_quat(axis, torch.full((self.b,), .5)), q_start)
        q_minus = quat_mul(axis_angle_quat(axis, torch.full((self.b,), -.5)), q_start)
        state = torch.zeros(self.b, 57)
        state[:, -6:] = matrix_to_rot6d(quat_to_matrix(q_start))
        sample = dict(state=state, target=state[:, None, None].expand(-1, 2, 1, -1), physical_goal=q_plus,
                      prop=self.prop[:, None], action=torch.zeros(self.b, 2, 1, 21),
                      valid=torch.ones(self.b, 2, 1, dtype=torch.bool), drop=torch.zeros(self.b, 2, 1, dtype=torch.bool))

        class World:
            def decode(self, code):
                return torch.zeros_like(code[..., :57]), code[..., 57]

        class Reward:
            def __init__(self):
                self.task = type("Task", (), {"world_pos": lambda self, decoded: decoded[:, 63:66]})()
                self.goals = []

            def __call__(self, before, after, info, goal, hold, action, previous, pre, drop):
                self.goals.append(goal)
                return drop, hold, torch.zeros_like(hold, dtype=torch.bool)

        reward = Reward()
        z = torch.zeros(self.b, 256)
        latent = z[:, None, None].expand(-1, 2, 1, -1).clone().requires_grad_()
        task_return_contrast(World(), z, latent, sample, reward, .99, z, opposite_goals=True).backward()
        self.assertEqual(len(reward.goals), 4)
        for scored, expected in ((reward.goals[0], q_plus), (reward.goals[2], q_minus)):
            self.assertLess(float(geodesic_error(scored[::2], expected).max()), 1e-5)
        self.assertTrue(torch.isfinite(latent.grad).all())

    def test_direct_actor_uses_full_goal_and_training_readout_is_separate(self):
        from relative_motor import ProjectedGoalReadout
        from transfer_policy import (ConditionedActor, LatentGoalReadout, RelRotProbe, TransferredEncoder,
                                     VisualEncoder4Ch, configure_direct_actor)
        def create():
            return ImageGoalPolicy(TransferredEncoder(VisualEncoder4Ch(d_z=192,arch_version=2)),
                                   ConditionedActor(LatentGoalReadout(RelRotProbe(192))))
        policy = create()
        source = ProjectedGoalReadout(policy.actor.comparator,192,256)
        # A transition from the older architecture needs only its trained goal readout.
        saved = dict(projected_visual_width=192,goal_head=source.state_dict())
        head = configure_direct_actor(policy,saved)
        goal = policy.encode_goal(self.goal).detach().requires_grad_(True)
        self.assertEqual(policy.actor.layers[0].in_features,448)
        action,_ = policy.actor(self.zero,goal)
        self.assertGreater(float(torch.autograd.grad(action.square().mean(),goal)[0].norm()),0.)
        self.assertFalse(any("comparator" in key for key in torch.jit.script(policy).state_dict()))
        saved.update(direct_latent_actor=True,actor=policy.actor.state_dict())
        restored = create()
        restored_head = configure_direct_actor(restored,saved)
        torch.testing.assert_close(restored.actor(self.zero,goal)[0],action)
        torch.testing.assert_close(restored_head(self.zero,goal),head(self.zero,goal))
        interacting=create()
        configure_direct_actor(interacting,saved,add_goal_interaction=True)
        new_action=interacting.actor(self.zero,goal)[0]
        torch.testing.assert_close(new_action,action,rtol=0,atol=0)
        gain=interacting.actor.goal_interaction.gain
        self.assertGreater(float(torch.autograd.grad(new_action.square().mean(),gain)[0].abs()),0.)
        scripted=torch.jit.script(interacting)
        torch.testing.assert_close(scripted.actor(self.zero,goal)[0],new_action)
        evolved=dict(saved,direct_goal_interaction=True,actor=interacting.actor.state_dict())
        resumed=create()
        configure_direct_actor(resumed,evolved)
        self.assertIsNotNone(resumed.actor.goal_interaction)
        torch.testing.assert_close(resumed.actor(self.zero,goal)[0],new_action)
        batch = dict(image=pack_image(self.frame)[:,None],prop=self.prop[:,None],collected_memory=self.zero,
                     public_reset_latent=self.zero,goal_image=pack_image(self.goal))
        cfg = build_arg_parser().parse_args([])
        score = TaskReward(torch.zeros(21),torch.tensor([0.,0.,.2]),torch.tensor([1.,0.,0.,0.]),.05,cfg)
        calls = []
        with head.register_forward_hook(lambda *_: calls.append(1)):
            policy(self.frame,self.prop,self.goal,self.zero)
            self.assertEqual(calls,[])
            norm,_ = actor_update(policy,self.world,critic_network(192),torch.optim.Adam(policy.actor.parameters()),
                                  batch,score,20,.99,.3,visual_reward_goal=True,public_reward_anchors=True,
                                  reward_goal_head=head)
        self.assertEqual(calls,[1])
        self.assertGreater(float(norm),0.)
        for module in (head,policy.encoder,self.world):
            self.assertTrue(all(p.grad is None for p in module.parameters()))

    def test_state_supervision_and_boundary(self):
        batch = self.batch()
        batch["done"][:,1] = True
        batch["drop"][:,1] = True
        self.assertEqual(masks(batch["done"])[0].tolist(), [True,True,False,False,False])
        loss, *_, observed = model_objective(self.policy.encoder, self.world, batch)
        loss.backward()
        for module in (self.policy.encoder.visual, self.policy.encoder.memory, self.world.decoder, self.world.transition):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters()), 0.)
        batch["target"][:,2:] += 1000
        batch["image"][:,2:] = 0
        batch["state"][:,2:] += 1000
        torch.testing.assert_close(model_objective(self.policy.encoder,self.world,batch)[0], loss)
        self.assertEqual(observed.shape, (3,5,256))

    def test_online_impulse_supervises_the_blind_transition_before_drop(self):
        batch = self.batch()
        batch["done"][:, 1] = batch["drop"][:, 1] = True
        batch["contact"] = batch["done"].new_ones((*batch["done"].shape, 6))
        batch["contact_angular_impulse"] = batch["action"].new_full((*batch["done"].shape, 6, 3), .001)
        world = LatentWorld(contact_conditioned=True)
        world.enable_contact_impulse()
        diagnostics = {}

        def objective():
            return model_objective(self.policy.encoder, world, batch, online_contact_impulse_weight=.25,
                                   diagnostics=diagnostics)[0]

        unweighted = model_objective(self.policy.encoder, world, batch)[0]
        weighted = objective()
        measured_loss = diagnostics["online_contact_impulse_loss"]
        self.assertGreater(float(measured_loss), 0.)
        torch.testing.assert_close(weighted - unweighted, .25 * measured_loss)
        delta = torch.autograd.grad(weighted - unweighted, world.impulse_head[-1].bias)[0]
        self.assertGreater(float(delta.norm()), 0.)
        batch["contact_angular_impulse"][:, 1:] = 1000.
        torch.testing.assert_close(objective(), weighted)

    def test_stage2_impulse_response_excludes_inconsistent_and_ended_replays(self):
        from sustained_contact_metrics import impulse_response

        measured = torch.zeros(3, 20, 3)
        measured[..., 1] = .0001
        repeated = measured.clone()
        repeated[1].neg_()
        predicted = measured.clone()
        predicted[1:] = 5.
        held = torch.ones(3, 20, dtype=torch.bool)
        held[2, 7:] = False
        record = dict(held=held, measured_net_impulse_gap=measured, repeated_net_impulse_gap=repeated,
                      blind_net_impulse_gap=predicted, prev_observation_net_impulse_gap=predicted)
        response = impulse_response([record])
        self.assertEqual(response["1"]["vector_support"], 2)
        final = response["20"]
        self.assertEqual(final["held_pairs"], 2)
        self.assertEqual(final["vector_support"], 1)
        self.assertEqual(final["blind"]["axis_direction"]["y+"], {"support": 1, "correct": 1})
        self.assertAlmostEqual(final["blind"]["relative_magnitude"], 1.)

    def test_paired_sustained_commands_match_grasp_and_waveform_after_filtering(self):
        from collect_public_snapshot import matched_sustained_command_indices, sustained_exploration_offsets

        anchor = torch.zeros(2, 21)
        waveforms = sustained_exploration_offsets(anchor, .05, 20, torch.Generator().manual_seed(89))
        signed_waveforms = torch.stack((waveforms, -waveforms), dim=2)

        def packet(grasp, direction):
            actions = signed_waveforms[grasp, direction] * .65
            return dict(snapshot_stream=torch.tensor(grasp), perturbation=torch.tensor(direction),
                        object_id=torch.zeros(len(grasp), dtype=torch.long),
                        action=actions, replicate_action=actions.clone())

        early = packet([0, 0, 1], [0, 1, 2])
        late = packet([1, 0, 1], [2, 1, 0])
        self.assertEqual(matched_sustained_command_indices(early, late), ([1, 2], [1, 0]))
        self.assertEqual(matched_sustained_command_indices(early, {}), ([], []))
        late["action"][0, 0, 0, 0] += .01
        late["replicate_action"] = late["action"].clone()
        with self.assertRaises(AssertionError):
            matched_sustained_command_indices(early, late)

    def test_empty_paired_fork_archive_requires_zero_accepted_branches(self):
        from fork_loss import ForkReplay, archived_fork_batch

        path = Path("forks_200551.pt")
        self.assertEqual(archived_fork_batch({"batch": {}, "meta": {"accepted": 0}}, path), {})
        with self.assertRaisesRegex(ValueError, "Missing measured branches"):
            archived_fork_batch({"batch": {}, "meta": {"accepted": 1}}, path)
        with tempfile.TemporaryDirectory() as directory:
            general = Path(directory) / "general"
            focused = Path(directory) / "focused"
            general.mkdir()
            focused.mkdir()
            torch.save({"batch": {}, "meta": {"accepted": 0}}, focused / path)
            for folder, age in ((general, 4), (focused, 30)):
                torch.save({"batch": {"image": torch.tensor([age])}, "meta": {"rollin": age}},
                           folder / "forks_200552.pt")
            replay = ForkReplay(general, age_balance=.5, focus_directory=focused, focus_fraction=.7)
            torch.testing.assert_close(replay.counts, torch.ones(2))
            torch.testing.assert_close(replay.weights, torch.tensor([.3, .7]))

    def test_latent_turn_supervision_reaches_both_branches_without_reset_leakage(self):
        from in_hand_rotation_mjlab.world_model.model import quat_exp
        from learning import LatentTurnHead, measured_turn_vectors
        from task_adapter import matrix_to_rot6d, quat_mul, quat_to_matrix

        batch = self.batch()
        true_turn = torch.tensor([[0., .5, 0.], [0., -.5, 0.], [.5, 0., 0.]])
        origin = quat_exp(torch.tensor([[.2, -.15, .1]])).expand(3, -1)
        batch["state"][:, 0, -6:] = matrix_to_rot6d(quat_to_matrix(origin))
        batch["state"][:, 4, -6:] = matrix_to_rot6d(quat_to_matrix(quat_mul(quat_exp(true_turn), origin)))
        torch.testing.assert_close(measured_turn_vectors(batch["state"][:, 0], batch["state"][:, 4]), true_turn)
        batch["done"][2, 2] = True
        head = LatentTurnHead(256)
        start, end = torch.randn(2, 256), torch.randn(2, 256)
        torch.testing.assert_close(head(start, end), -head(end, start))
        diagnostics = {}
        plain = model_objective(self.policy.encoder, self.world, batch)[0]
        loss = model_objective(self.policy.encoder, self.world, batch, latent_turn_head=head,
                               latent_turn_weight=.5, diagnostics=diagnostics)[0]
        (loss - plain).backward()
        for module in (head, self.policy.encoder.memory, self.world.transition):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters()), 0.)
        batch["state"][2, 4, -6:] = batch["state"][2, 0, -6:]
        changed = {}
        model_objective(self.policy.encoder, self.world, batch, latent_turn_head=head,
                        latent_turn_weight=.5, diagnostics=changed)
        for key in ("latent_observed_turn_loss", "latent_imagined_turn_loss"):
            torch.testing.assert_close(diagnostics[key], changed[key])

    def test_action_response_warm_start_and_checkpoint_preserve_the_latent_transition(self):
        world = LatentWorld(latent_dim=32)
        state = torch.randn(3, 32)
        action = torch.randn(3, 21).tanh()
        old = world.step(state, action).detach()
        old_without_action = world.step(state, torch.zeros_like(action)).detach()
        basis = torch.eye(32)[:6]
        world.enable_action_response(basis)
        torch.testing.assert_close(world.step(state, action), old)
        with torch.no_grad():
            world.action_response.output.weight.fill_(.01)
        torch.testing.assert_close(world.step(state, torch.zeros_like(action)), old_without_action)
        future = world.step(state, action.requires_grad_())
        self.assertGreater(float((future - old).detach().norm()), 0.)
        future.square().mean().backward()
        self.assertGreater(float(action.grad.norm()), 0.)
        self.assertGreater(float(world.action_response.output.weight.grad.norm()), 0.)
        restored = LatentWorld.from_weights(world.state_dict())
        torch.testing.assert_close(restored.step(state, action), future)

    def test_action_history_projection_copies_the_public_command_and_shifts_older_commands(self):
        world = LatentWorld(latent_dim=72)
        state = .5 * torch.randn(2, 72).tanh()
        command = torch.randn(2, 21).tanh().requires_grad_()
        baseline = world.step(state, command).detach()
        readout = torch.eye(72)[:, :63]
        world.enable_action_history_projection(readout, torch.zeros(63), readout.mT, 1.)
        future = world.step(state, command)
        torch.testing.assert_close(future[:, :63], torch.cat((command, state[:, :42]), dim=-1))
        torch.testing.assert_close(future[:, 63:], baseline[:, 63:])
        future[:, :21].sum().backward()
        torch.testing.assert_close(command.grad, torch.ones_like(command))
        restored = LatentWorld.from_weights(world.state_dict())
        torch.testing.assert_close(restored.step(state, command), future)

    def test_exponential_action_traces_distinguish_reordered_commands_after_the_shared_tail(self):
        from local_dynamics import command_traces

        world = LatentWorld(latent_dim=72)
        readout = torch.eye(72)[:, :42]
        retention = torch.tensor([.75, .90])
        world.enable_action_history_projection(readout, torch.zeros(42), readout.mT, 1., retention)
        world.enable_action_response(torch.eye(72)[42:48], action_dim=63)
        with torch.no_grad():
            world.action_response.output.weight.fill_(.01)
        sequence = torch.zeros(2, 20, 21)
        sequence[0, :4] = .3
        sequence[0, 4:8] = -.3
        sequence[1, :8] = -sequence[0, :8]
        sequence.requires_grad_()
        torch.testing.assert_close(sequence[0].sum(0), sequence[1].sum(0))
        state = torch.zeros(2, 72)
        for action in sequence.unbind(dim=1):
            state = world.step(state, action)
        target = command_traces(sequence, retention)[:, -1]
        torch.testing.assert_close(state[:, :42], target, atol=1e-6, rtol=1e-6)
        self.assertGreater(float((state[0, :42] - state[1, :42]).detach().norm()), .02)
        state[0, :42].sum().backward()
        self.assertGreater(float(sequence.grad[0, 0].norm()), 0.)
        restored = LatentWorld.from_weights(world.state_dict())
        torch.testing.assert_close(restored.step(state, sequence[:, -1]), world.step(state, sequence[:, -1]))

    def test_contact_geometry_calibrates_only_valid_sensor_latents_and_restores(self):
        from contact_geometry import contact_geometry_loss

        world = LatentWorld(latent_dim=64)
        z = torch.randn(3, 64, requires_grad=True)
        action = torch.randn(3, 21).tanh()
        before = world.step(z, action)
        world.enable_contact_geometry()
        labelled = torch.zeros(3, 6, 16)
        labelled[:2, :, 0] = 1.
        labelled[:2, :, 1] = .015
        labelled[:2, :, 4] = 1.
        prediction = world.contact_geometry_readout(z)
        loss = contact_geometry_loss(prediction, labelled, torch.tensor([True, True, False]))
        loss.backward()
        self.assertGreater(float(z.grad[:2].norm()), 0.)
        self.assertEqual(float(z.grad[2].norm()), 0.)
        restored = LatentWorld.from_weights(world.state_dict())
        torch.testing.assert_close(restored.contact_geometry_readout(z), prediction)
        torch.testing.assert_close(restored.step(z, action), before)

    def test_contact_action_is_public_differentiable_and_restores(self):
        world = LatentWorld(latent_dim=64)
        latent = torch.randn(3, 64)
        action = torch.randn(3, 21).tanh().requires_grad_()
        before = world.step(latent, action)
        world.enable_contact_action(torch.eye(64)[-12:])
        after, impulse = world.step(latent, action, return_net_impulse=True)
        torch.testing.assert_close(after, before, atol=0., rtol=0.)
        self.assertGreater(float(torch.autograd.grad(impulse.square().sum(), action)[0].norm()), 0.)
        with torch.no_grad():
            world.contact_action.output.weight.normal_(std=.1)
        world.requires_grad_(False)
        after, impulse = world.step(latent, action, return_net_impulse=True)
        gradient = torch.autograd.grad((after - before.detach()).square().sum(), action)[0]
        self.assertGreater(float(gradient.norm()), 0.)
        self.assertTrue(all(parameter.grad is None for parameter in world.parameters()))
        restored = LatentWorld.from_weights(world.state_dict())
        torch.testing.assert_close(restored.step(latent, action, return_net_impulse=True), (after, impulse))

    def test_kinematic_turn_supervision_uses_palm_frame_and_reaches_omega(self):
        from in_hand_rotation_mjlab.world_model.model import quat_exp
        from learning import angular_velocity_rollout_loss
        from so3_task import quat_mul
        from task_adapter import matrix_to_rot6d,quat_to_matrix
        state=self.world.center.expand(1,4,57).clone()
        speeds=torch.tensor([[1.5,0.,0.],[0.,2.,0.],[0.,0.,1.5],[1.,.5,0.]])
        state[0,:,48:51]=speeds
        pose=quat_exp(torch.tensor([[.4,.5,-.2]]))
        for t in range(4):
            if t:
                pose=quat_mul(quat_exp(.025*(speeds[None,t-1]+speeds[None,t])),pose)
            state[:,t,-6:]=matrix_to_rot6d(quat_to_matrix(pose))
        live=torch.ones(1,3,dtype=torch.bool)
        def loss(v):
            return angular_velocity_rollout_loss(v[:,:1],v[:,1:],state[:,:1],state[:,1:],live,.05)
        self.assertLess(float(loss(state)),1e-5)
        changed=state.clone()
        changed[...,48:51]*=-1
        changed.requires_grad_(True)
        value=loss(changed)
        self.assertGreater(float(value.detach()),.05)
        value.backward()
        self.assertTrue(changed.grad.isfinite().all())
        self.assertGreater(float(changed.grad[...,48:51].abs().sum()),0.)

    def test_multistep_displacement_is_invariant_to_episode_reference(self):
        from task_adapter import matrix_to_rot6d
        b=self.batch()
        def extra():
            plain=model_objective(self.policy.encoder,self.world,b)[0]
            weighted=model_objective(self.policy.encoder,self.world,b,displacement_weight=1.)[0]
            return weighted-plain
        previous=extra()
        frame=rot6d_to_matrix(torch.randn(self.b,1,6))
        for key in ("state","target"):
            b[key][...,-6:]=matrix_to_rot6d(rot6d_to_matrix(b[key][...,-6:]) @ frame)
        torch.testing.assert_close(extra(),previous,rtol=1e-4,atol=2e-5)

    def test_reward_prefix_keeps_twenty_steps_and_late_gradients(self):
        horizon, prefix, gamma = 20, 8, .99
        batch = self.batch()
        goal = self.policy.encode_goal(self.goal).detach()
        reward_by_tick = torch.ones(horizon, requires_grad=True)

        def run(prefix_steps):
            ticks = iter(range(horizon))
            def reward(before, after, info, goal_q, hold, action, prev_action, pre, drop):
                value = reward_by_tick[next(ticks)].expand_as(hold)
                return value, hold, torch.zeros_like(hold, dtype=torch.bool)
            total, last, survival, _ = imagine(self.policy.actor, self.world, self.zero, goal, batch,
                                               reward, horizon, gamma, early_reward_steps=prefix_steps)
            self.assertIsNone(next(ticks, None))
            return torch.autograd.grad(total.sum(), reward_by_tick)[0], last, survival

        base, end, survival = run(0)
        weighted, other_end, other_survival = run(prefix)
        discounts = gamma ** torch.arange(horizon, dtype=base.dtype)
        factors = torch.full_like(base, .5)
        factors[:prefix] += .5 * discounts.sum() / discounts[:prefix].sum()
        torch.testing.assert_close(weighted, base * factors)
        torch.testing.assert_close((discounts * factors).sum(), discounts.sum())
        self.assertGreater(float(weighted[-1]), 0.)
        torch.testing.assert_close(other_end, end)
        torch.testing.assert_close(other_survival, survival)

    def test_final_physical_reward_reaches_first_action(self):
        cfg = build_arg_parser().parse_args([])
        reward = TaskReward(torch.zeros(21), torch.tensor([0.,0.,0.2]), torch.tensor([1.,0.,0.,0.]), .04, cfg)
        batch = self.batch()
        critic = critic_network()
        actor = self.policy.actor
        snapshot = {k:v.clone() for k,v in self.world.state_dict().items()}
        frozen_before = [p.detach().clone() for p in self.policy.encoder.parameters()]
        with frozen(self.world, self.policy.encoder, critic):
            z = self.policy.encoder(self.frame, self.prop, self.zero)
            goal = self.policy.encode_goal(self.goal)
            calls = [0]
            hook = self.policy.encoder.visual.register_forward_hook(lambda *_: calls.__setitem__(0, calls[0]+1))
            try:
                # Stop all direct Actor-parameter paths after a0. No pre-tanh, value or auxiliary loss.
                a0, _ = actor(z, goal)
                z = self.world.step(z, a0)
                for _ in range(19):
                    prev = z
                    z = self.world.step(z, actor(z,goal)[0].detach())
                s0 = self.world.decode(prev)[0]
                s1, _ = self.world.decode(z)
                q0 = matrix_to_quat(rot6d_to_matrix(s0[:, -6:]))
                q1 = matrix_to_quat(rot6d_to_matrix(s1[:, -6:]))
                from task_adapter import geodesic_error
                progress = (geodesic_error(q0,batch["goal_q"]) - geodesic_error(q1,batch["goal_q"])).mean()
                ga = torch.autograd.grad(progress,a0,retain_graph=True)[0]
                gp = torch.autograd.grad(progress,actor.layers[-1].weight)[0]
                self.assertGreater(float(ga.norm()), 1e-9)
                self.assertGreater(float(gp.norm()), 1e-9)
                imagine(actor,self.world,self.zero,goal,batch,reward,20,.99)
                self.assertEqual(calls[0], 0)
            finally:
                hook.remove()
        old_actor = actor.layers[-1].weight.detach().clone()
        opt = torch.optim.Adam(actor.parameters(),lr=1e-4)
        gn, _ = actor_update(self.policy,self.world,critic,opt,batch,reward,20,.99,.30)
        self.assertGreater(float(gn), 0)
        self.assertFalse(torch.equal(old_actor,actor.layers[-1].weight))
        for module in (self.world,self.policy.encoder,critic):
            self.assertTrue(all(p.grad is None for p in module.parameters()))
        for k,v in self.world.state_dict().items():
            self.assertTrue(torch.equal(snapshot[k],v))
        for old,p in zip(frozen_before,self.policy.encoder.parameters()):
            self.assertTrue(torch.equal(old,p))

    def test_opposite_goal_supervision_and_policy_update(self):
        batch = self.batch()
        batch["other_goal_image"] = pack_image(self.goal.roll(1, dims=0))
        batch["other_goal_q"] = batch["goal_q"].clone()
        batch["other_goal_q"][:, 1:] *= -1
        from learning import sequence_states
        observed = sequence_states(self.policy.encoder, batch)
        head = RelativeGoalHead()
        aux, goal = paired_supervision(self.policy.encoder, head, batch, observed)
        aux.backward()
        self.assertGreater(float(self.policy.encoder.visual[0].weight.grad.norm()), 0.)
        self.assertEqual(goal.shape, (self.b,128))
        cfg = build_arg_parser().parse_args([])
        reward = TaskReward(torch.zeros(21), torch.tensor([0.,0.,.2]), torch.tensor([1.,0.,0.,0.]),.05,cfg)
        seen = []
        def measured(before, after, info, target, *args):
            seen.append(target.detach().clone())
            return reward(before, after, info, target, *args)
        norm, _ = actor_update(self.policy,self.world,critic_network(),torch.optim.Adam(self.policy.actor.parameters()),
                               batch,measured,20,.99,.30)
        self.assertGreater(float(norm),0.)
        self.assertEqual(len(seen),20)
        torch.testing.assert_close(seen[-1],torch.cat((batch["goal_q"],batch["other_goal_q"])))
        self.assertTrue(all(p.grad is None for p in self.policy.encoder.parameters()))

    def test_paired_rotation_axis_loss_uses_signed_motion_before_drop(self):
        from fork_loss import paired_rotation_axis_loss
        from so3_task import axis_angle_quat
        from task_adapter import matrix_to_rot6d, quat_to_matrix

        def rotation(angles):
            axis = angles.new_tensor([0.,1.,0.]).expand(*angles.shape,3)
            return matrix_to_rot6d(quat_to_matrix(axis_angle_quat(axis,angles)))

        start = rotation(torch.zeros(1))
        target = rotation(torch.tensor([[[.20,.40,.50],[.0,.0,.0]]]))
        angles = torch.zeros(1,2,3,requires_grad=True)
        prediction = rotation(angles)
        sample = dict(state=start,target=target,valid=torch.ones(1,2,3,dtype=torch.bool),
                      drop=torch.tensor([[[False,True,False],[False,False,False]]]))
        x_loss = paired_rotation_axis_loss(prediction,start,sample,(1.,0.,0.))
        y_loss = paired_rotation_axis_loss(prediction,start,sample,(0.,1.,0.))
        torch.testing.assert_close(x_loss,torch.tensor(0.))
        torch.testing.assert_close(y_loss,torch.tensor(1.50))
        gradient, = torch.autograd.grad(y_loss,angles)
        self.assertLess(float(gradient[0,0,0]),0.)
        self.assertGreater(float(gradient[0,1,0]),0.)
        torch.testing.assert_close(gradient[...,1:],torch.zeros(1,2,2))

    def test_rotation_derivative_supervision_backpropagates_before_drop(self):
        from fork_loss import paired_rotation_derivative_loss
        from so3_task import axis_angle_quat
        from task_adapter import matrix_to_rot6d, quat_to_matrix

        def rotation(angle):
            axis = angle.new_tensor([0., 1., 0.]).expand(*angle.shape, 3)
            return matrix_to_rot6d(quat_to_matrix(axis_angle_quat(axis, angle)))

        class SimpleWorld:
            gain = torch.zeros((), requires_grad=True)

            def step(self, state, action):
                return state + self.gain * action[..., 0]

            def decode(self, state):
                return rotation(state), state

        world = SimpleWorld()
        z = torch.zeros(1)
        sample = dict(state=rotation(z), target=rotation(torch.tensor([[[.2, .4, .5], [0., 0., 0.]]])),
                      action=torch.tensor([[[.2], [-.2]]]), valid=torch.ones(1, 2, 3, dtype=torch.bool),
                      drop=torch.tensor([[[False, True, False], [False, False, False]]]))
        output = paired_rotation_derivative_loss(world, z, sample, (0., 1., 0.))
        gradient, = torch.autograd.grad(output, world.gain)
        torch.testing.assert_close(gradient, torch.tensor(-4.))
        off_axis = paired_rotation_derivative_loss(world, z, sample, (1., 0., 0.))
        torch.testing.assert_close(off_axis, torch.tensor(0.))

    def test_counterfactual_dynamics_gradients(self):
        from fork_loss import angular_difference, fork_objective
        from so3_task import axis_angle_quat
        b,t=self.b,4
        target=self.world.center.expand(b,2,t,57).clone()+.05*torch.randn(b,2,t,57)
        sample=dict(image=pack_image(self.frame)[:,None],prop=self.prop[:,None],target=target,
                    state=self.world.center.expand(b,-1),
                    physical_goal=axis_angle_quat(torch.tensor([[0.,1.,0.]]).expand(b,-1),torch.full((b,),.35)),
                    action=torch.randn(b,2,21)*.25,valid=torch.ones(b,2,t,dtype=torch.bool),
                    drop=torch.zeros(b,2,t,dtype=torch.bool))
        torch.testing.assert_close(angular_difference(target),-angular_difference(target.flip(1)),atol=1e-5,rtol=1e-4)
        for derivative in (False, True):
            with self.subTest(derivative=derivative):
                self.policy.encoder.zero_grad()
                self.world.zero_grad()
                diagnostics = {}
                loss, contrast = fork_objective(
                    self.policy.encoder, self.world, sample, step_rotation_weight=3.,
                    axial_rotation_weight=2., rotation_axis_response_weights=(0., 1., 0.),
                    axis_response_derivative=derivative, diagnostics=diagnostics,
                )
                loss.backward()
                self.assertTrue(torch.isfinite(contrast))
                self.assertGreater(float(diagnostics["fork_rotation_axis_response_loss"]), 0.)
                self.assertGreater(float(self.world.transition[0].weight.grad.norm()), 0.)
                self.assertGreater(float(self.world.decoder[-1].weight.grad.norm()), 0.)

    def test_branch_pose_and_public_reset_memory_train_stage_two(self):
        from fork_loss import encode_fork, fork_objective, fork_pose_error, fork_reference_error, observed_branches

        b, ticks = self.b, 3
        image = pack_image(self.frame)
        future_prop = self.prop[:, None, None].repeat(1, 2, ticks, 1).requires_grad_()
        measured = self.world.center.expand(b, 2, ticks, 57).clone()
        measured[..., -6:] = torch.tensor([1., 0., 0., 0., 1., 0.])
        valid = torch.ones(b, 2, ticks, dtype=torch.bool)
        drop = torch.zeros_like(valid)
        drop[:, 1, -1] = True
        sample = dict(image=image[:, None], prop=self.prop[:, None], state=measured[:, 0, 0],
                      next_image=image[:, None, None].expand(-1, 2, ticks, -1, -1, -1), next_prop=future_prop,
                      observed_valid=valid & ~drop, target=measured, action=torch.randn(b, 2, ticks, 21) * .1,
                      valid=valid, drop=drop)
        head = torch.nn.Linear(256, 128)
        start = encode_fork(self.policy.encoder, sample)
        self.assertFalse(observed_branches(self.policy.encoder, start, sample).requires_grad)
        filtered = observed_branches(self.policy.encoder, start, sample, train=True)
        state = start[:, None].expand(-1, 2, -1)
        rollout = []
        for action in sample["action"].unbind(2):
            state = self.world.step(state, action)
            rollout.append(state)
        imagined = torch.stack(rollout, dim=2)
        pose = fork_pose_error(self.world, start, filtered, imagined, sample)
        memory = fork_reference_error(self.policy.encoder, head, start, filtered, imagined, sample)
        self.assertGreater(float(torch.autograd.grad(pose, future_prop, retain_graph=True)[0].norm()), 0.)
        self.assertGreater(float(torch.autograd.grad(memory, head.weight)[0].norm()), 0.)
        loss, _ = fork_objective(self.policy.encoder, self.world, sample, observation_weight=.35, pose_weight=.6,
                                 reference_head=head, reference_weight=.2)
        loss.backward()
        for parameter in (self.policy.encoder.memory.weight_ih, self.world.transition[0].weight,
                          self.world.decoder[-1].weight, head.weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.norm()), 0.)
        self.assertTrue(all(parameter.grad is None for parameter in self.policy.actor.parameters()))

    def test_observed_goal_gap_trains_shared_decoder_only_on_observed_fork_ticks(self):
        from fork_loss import fork_objective
        from so3_task import axis_angle_quat
        from task_adapter import matrix_to_rot6d, quat_to_matrix

        count, ticks = self.b, 3
        image = pack_image(self.frame)
        future_prop = self.prop[:, None, None].repeat(1, 2, ticks, 1).requires_grad_()
        origin = self.world.center.expand(count, 57).clone()
        origin[..., -6:] = torch.tensor([1., 0., 0., 0., 1., 0.])
        states = origin[:, None, None].expand(-1, 2, ticks, -1).clone()
        axis = origin.new_tensor([0., 0., 1.])
        angles = origin.new_tensor([.22, -.18])[None, :, None].expand(count, -1, ticks)
        states[..., -6:] = matrix_to_rot6d(quat_to_matrix(axis_angle_quat(axis.expand(count, 2, ticks, 3), angles)))
        valid = torch.ones(count, 2, ticks, dtype=torch.bool)
        observed_valid = valid.clone()
        observed_valid[:, 1, 1] = False
        sample = dict(image=image[:, None], prop=self.prop[:, None], state=origin,
                      physical_goal=axis_angle_quat(axis.expand(count, 3), origin.new_full((count,), .65)),
                      next_image=image[:, None, None].expand(-1, 2, ticks, -1, -1, -1),
                      next_prop=future_prop, observed_valid=observed_valid, target=states,
                      action=origin.new_zeros(count, 2, ticks, 21), valid=valid, drop=torch.zeros_like(valid))
        without, _ = fork_objective(self.policy.encoder, self.world, sample)
        metrics = {}
        with_gap, _ = fork_objective(self.policy.encoder, self.world, sample, diagnostics=metrics,
                                     observed_goal_gap_weight=.2)
        gap = with_gap - without
        torch.testing.assert_close(gap.detach(), .2 * metrics["fork_observed_goal_gap_loss"])
        self.assertGreater(float(gap.detach()), .01)
        gap.backward()
        self.assertGreater(float(future_prop.grad[:, :, 0].norm()), 0.)
        self.assertEqual(int(future_prop.grad[:, :, 1:].count_nonzero()), 0)
        self.assertGreater(float(self.world.decoder[-1].weight.grad.norm()), 0.)
        self.assertGreater(float(self.policy.encoder.memory.weight_ih.grad.norm()), 0.)
        self.assertTrue(all(parameter.grad is None for parameter in self.policy.actor.parameters()))

    def test_bootstrap_boundaries(self):
        done = torch.tensor([[False, True, False]]).expand(3,-1)
        drop = torch.zeros_like(done)
        reached = torch.zeros_like(done)
        drop[0,1] = True
        reached[1,1] = True
        target, valid = critic_targets(torch.ones(3,3), torch.full((3,3),4.), done, drop, reached, .5)
        self.assertEqual(valid.tolist(), [[True,True,False],[True,True,False],[True,False,False]])
        self.assertEqual(target[:,1].tolist(), [1.,1.,1.])
        self.assertEqual(target[:,0].tolist(), [3.,3.,3.])

    def test_episode_relative_label(self):
        from so3_task import quat_mul
        from task_adapter import matrix_to_rot6d, quat_to_matrix
        raw = torch.zeros(self.b,76)
        raw[:,66:70] = torch.nn.functional.normalize(torch.rand(self.b,4), dim=-1)
        eye6 = torch.tensor([1.,0.,0.,0.,1.,0.]).expand(self.b,-1)
        torch.testing.assert_close(label(raw,raw[:,66:70])[:,-6:], eye6)
        initial = torch.nn.functional.normalize(torch.randn(self.b,4), dim=-1)
        local_axes = torch.nn.functional.normalize(torch.randn(self.b,4), dim=-1)
        expected = matrix_to_rot6d(quat_to_matrix(raw[:,66:70]) @ quat_to_matrix(initial).mT)
        torch.testing.assert_close(label(raw,initial)[:,-6:], expected)
        relabeled = raw.clone()
        relabeled[:,66:70] = quat_mul(raw[:,66:70], local_axes)
        torch.testing.assert_close(label(relabeled,quat_mul(initial,local_axes))[:,-6:], expected)
        depth = self.frame.clone()
        depth[:,3] = 0
        torch.testing.assert_close(unpack_image(pack_image(depth))[:,3], depth[:,3])

    def test_reward_anchor_preserves_measured_goal_error(self):
        from task_adapter import goal_in_decoded_frame, quat_to_matrix
        actual, decoded = torch.randn(2, self.b, 6)
        goal = matrix_to_quat(rot6d_to_matrix(torch.randn(self.b, 6)))
        adjusted = goal_in_decoded_frame(goal, actual, decoded)
        torch.testing.assert_close(quat_to_matrix(adjusted) @ rot6d_to_matrix(decoded).mT,
                                   quat_to_matrix(goal) @ rot6d_to_matrix(actual).mT)

    def test_native_frame_intervention_preserves_current_to_goal_and_missing_packets(self):
        from task_adapter import reset_frame_packet
        from so3_task import goal_obs_from_pose_packet,relative_quat
        from task_adapter import quat_to_matrix,matrix_to_rot6d
        initial,current,goal=torch.nn.functional.normalize(torch.randn(3,4,4),dim=-1).unbind()
        packet=torch.randn(4,11)
        packet[:,3:9]=matrix_to_rot6d(quat_to_matrix(current))
        packet[:,9]=1.
        packet[0].zero_()
        transformed=reset_frame_packet(packet,initial)
        torch.testing.assert_close(transformed[0],packet[0])
        torch.testing.assert_close(transformed[:,:3],packet[:,:3])
        torch.testing.assert_close(transformed[:,9:],packet[:,9:])
        old=goal_obs_from_pose_packet(packet,goal)
        new=goal_obs_from_pose_packet(transformed,relative_quat(initial,goal))
        torch.testing.assert_close(new[:,6:],old[:,6:])

    def test_relative_motor_factorizes_native_input_before_the_nonlinearity(self):
        from in_hand_rotation_mjlab.world_model.policy import Actor
        from relative_motor import RelativeMotor,native_affine
        from so3_task import goal_obs_from_pose_packet
        from task_adapter import matrix_to_rot6d,quat_to_matrix
        native=Actor(465,21)
        native.norm.mean.normal_(0,.2)
        native.norm.var.uniform_(.1,1.)
        prior=RelativeMotor(native)
        context=torch.randn(self.b,453)
        packet=context[:,-11:]
        q=torch.nn.functional.normalize(torch.randn(3,self.b,4),dim=-1)
        current,seen,goal=map(quat_to_matrix,q.unbind())
        packet[:,3:9]=matrix_to_rot6d(seen)
        packet[:,9]=1.
        packet[0]=0
        features=goal_obs_from_pose_packet(packet,q[2])
        expected=native(torch.cat((context,features),-1))
        weight,bias=native_affine(native)
        contribution=torch.nn.functional.linear(context,weight[:,:453],bias)
        output=prior.motor(contribution,matrix_to_rot6d(current),matrix_to_rot6d(current@seen.mT),packet[:,9:10],
                           matrix_to_rot6d(goal@current.mT))
        torch.testing.assert_close(output.tanh(),expected)
        compiled=torch.jit.script(prior)
        relative=matrix_to_rot6d(goal@current.mT)
        torch.testing.assert_close(compiled(self.zero,relative),prior(self.zero,relative))
        states=self.zero[:,None].expand(-1,3,-1)
        directions=relative[:,None].expand(-1,3,-1)
        torch.testing.assert_close(compiled(states,directions),prior(self.zero,relative)[:,None].expand(-1,3,-1))

    def test_restored_native_motor_remains_a_sensor_only_bptt_actor(self):
        from in_hand_rotation_mjlab.world_model.policy import Actor
        from relative_motor import RelativeMotor,VisualMotorActor,restore_motor
        from transfer_policy import ConditionedActor,LatentGoalReadout,RelRotProbe,TransferredEncoder,VisualEncoder4Ch
        encoder=TransferredEncoder(VisualEncoder4Ch(d_z=192,arch_version=2))
        base=ConditionedActor(LatentGoalReadout(RelRotProbe(192)))
        initialized=VisualMotorActor(base,RelativeMotor(Actor(465,21)),1.)
        policy=ImageGoalPolicy(encoder,base)
        restore_motor(policy,dict(relative_motor_mix=1.,actor=initialized.state_dict()))
        self.check_sensor_only_export(policy)
        batch=self.batch()
        reward=TaskReward(torch.zeros(21),torch.tensor([0.,0.,.2]),torch.tensor([1.,0.,0.,0.]),.05,
                          build_arg_parser().parse_args([]))
        tail=policy.actor.prior.tail[-1]
        previous=tail.weight.detach().clone()
        critic=critic_network(192)
        optimizer=torch.optim.Adam([p for p in policy.actor.parameters() if p.requires_grad],lr=1e-4)
        norm,_=actor_update(policy,self.world,critic,optimizer,batch,reward,20,.99,.3)
        self.assertGreater(float(norm),0.)
        self.assertFalse(torch.equal(tail.weight,previous))
        for module in (policy.encoder,self.world,policy.actor.prior.linear,policy.actor.prior.residual):
            self.assertTrue(all(p.grad is None for p in module.parameters()))

    def test_goal_projection_can_fold_and_restore_sensor_memory(self):
        from calibrate_trajectory_goals import GoalMemoryCalibration
        from relative_motor import ProjectedGoalReadout, restore_motor
        from transfer_policy import ConditionedActor, LatentGoalReadout, RelRotProbe
        z, goal = torch.randn(12,256), torch.randn(12,192)
        old = ProjectedGoalReadout(LatentGoalReadout(RelRotProbe(192)), 111)
        calibration = GoalMemoryCalibration(old, z)
        torch.testing.assert_close(calibration(z,goal), old(z,goal))
        with torch.no_grad():
            calibration.correction.weight.normal_(std=.002)
            expected = calibration(z,goal)
            head = calibration.fold()
        actor = ConditionedActor(head)
        restored = ImageGoalPolicy(actor=ConditionedActor(LatentGoalReadout(RelRotProbe(192))))
        restore_motor(restored,dict(actor=actor.state_dict(),projected_visual_width=111))
        self.assertEqual(restored.encoder.retained_visual_width,111)
        self.assertEqual(restored.actor.comparator.projection.in_features,256)
        torch.testing.assert_close(restored.actor.comparator(z,goal),expected)
        torch.testing.assert_close(torch.jit.script(restored.actor.comparator)(z,goal),expected)

    def test_calibrated_start_context_round_trips_in_a_sensor_only_export(self):
        from in_hand_rotation_mjlab.world_model.policy import Actor
        from relative_motor import ProjectedGoalReadout,RelativeMotor,VisualMotorActor,restore_motor
        from transfer_policy import ConditionedActor,LatentGoalReadout,RelRotProbe,TransferredEncoder,VisualEncoder4Ch
        encoder=TransferredEncoder(VisualEncoder4Ch(d_z=192,arch_version=2))
        optical=ProjectedGoalReadout(LatentGoalReadout(RelRotProbe(192)),111)
        original=VisualMotorActor(ConditionedActor(optical),RelativeMotor(Actor(465,21),240,3),1.)
        policy=ImageGoalPolicy(encoder,ConditionedActor(LatentGoalReadout(RelRotProbe(192))))
        restore_motor(policy,dict(actor=original.state_dict(),projected_visual_width=111,relative_motor_mix=1.))
        z=torch.randn(2,4,256)
        goal=torch.randn(2,4,192)
        torch.testing.assert_close(original(z,goal)[0],policy.actor(z,goal)[0])
        self.assertEqual(policy.actor.prior.reset_phases,3)
        self.check_sensor_only_export(policy)

    def test_two_goal_critic_scores_measured_hits_and_preserves_other_costs(self):
        from task_adapter import paired_value_labels
        reward=TaskReward(torch.zeros(21),torch.tensor([0.,0.,.2]),torch.tensor([1.,0.,0.,0.]),.05,
                          build_arg_parser().parse_args([]))
        batch=self.batch()
        identity=torch.tensor([1.,0.,0.,0.]).expand(self.b,-1)
        far=torch.tensor([.7071068,.7071068,0.,0.]).expand_as(identity)
        batch.update(goal_q=far,other_goal_q=identity,hold=torch.zeros(self.b),
                     hold_sequence=torch.zeros_like(batch["done"],dtype=torch.float),reward=torch.randn_like(batch["done"],dtype=torch.float),
                     reached=torch.zeros_like(batch["done"]))
        for key in ("state","target"):
            batch[key][...,-6:]=torch.tensor([1.,0.,0.,0.,1.,0.])
        batch["done"][1,1]=True
        batch["drop"][1,1]=True
        labels=paired_value_labels(batch,reward)
        torch.testing.assert_close(labels["reward"][:self.b],batch["reward"])
        self.assertGreater(float(labels["reward"][self.b,1]-batch["reward"][0,1]),0.)
        self.assertFalse(labels["reached"][self.b,0])
        self.assertTrue(labels["reached"][self.b,1])
        self.assertTrue(labels["drop"][self.b+1,1])
        self.assertFalse(labels["reached"][self.b+1,1])
        batch["other_goal_q"]=far
        same=paired_value_labels(batch,reward)
        torch.testing.assert_close(same["reward"][self.b:],batch["reward"])

    def test_lambda_return_stops_at_drop_and_bootstraps_before_stall(self):
        from learning import lambda_targets
        reward=torch.tensor([[1.,2.,90.],[1.,2.,90.]])
        slow=torch.tensor([[7.,8.,9.,10.],[7.,8.,9.,10.]])
        done=torch.tensor([[False,True,False],[False,True,False]])
        valid=torch.tensor([[True,True,False],[True,False,False]])
        y=lambda_targets(reward,slow,done,valid,.5,1.)
        torch.testing.assert_close(y[:,0],torch.tensor([2.,5.]))

    def test_real_critic_return_reaches_beyond_twenty_steps_and_stops_at_terminal(self):
        from learning import lambda_targets

        gamma, mixing = .99, .98
        reward = torch.zeros(2, 40)
        reward[0, 31] = 1.
        reward[0, 32:] = 100.
        reward[1, 31] = -2.
        reward[1, 32:] = 100.
        done = torch.zeros(2, 40, dtype=torch.bool)
        done[:, 31] = True
        reached, drop = torch.zeros_like(done), torch.zeros_like(done)
        reached[0, 31], drop[1, 31] = True, True
        slow = torch.zeros(2, 41)
        _, valid = critic_targets(reward, slow[:, 1:], done, drop, reached, gamma)
        long = lambda_targets(reward, slow, done, valid, gamma, mixing)
        short = lambda_targets(reward[:, :20], slow[:, :21], done[:, :20], valid[:, :20], gamma, mixing)
        torch.testing.assert_close(short[:, 0], torch.zeros(2))
        torch.testing.assert_close(long[:, 0], (gamma * mixing) ** 31 * torch.tensor([1., -2.]))
        self.assertTrue(valid[:, 31].all())
        self.assertFalse(valid[:, 32:].any())

    def test_chunked_critic_images_keep_the_same_causal_recurrent_states(self):
        from learning import sequence_states

        with torch.no_grad():
            batch = self.batch()
            expected = sequence_states(self.policy.encoder, batch)
            observed = sequence_states(self.policy.encoder, batch, image_batch_size=2)
        torch.testing.assert_close(observed, expected)

    def test_repeated_replay_images_keep_model_loss_and_visual_gradients(self):
        from learning import sequence_states

        batch = self.batch()
        lanes, steps = batch["image"].shape[:2]
        replay_ids = torch.arange(lanes)[:, None].expand(-1, steps)
        batch["prefix_image"] = batch["image"][:, :2]
        batch["prefix_prop"] = batch["prop"][:, :2]
        batch["prefix_valid"] = torch.ones(lanes, 2, dtype=torch.bool)
        reused = dict(batch, image_replay_ids=replay_ids, prefix_image_replay_ids=replay_ids[:, :2])
        encoder = self.policy.encoder
        visual_weight = next(encoder.visual.parameters())
        torch.testing.assert_close(sequence_states(encoder, reused), sequence_states(encoder, batch))
        baseline = model_objective(encoder, self.world, batch)[0]
        shared = model_objective(encoder, self.world, reused)[0]
        torch.testing.assert_close(shared, baseline)
        old_gradient = torch.autograd.grad(baseline, visual_weight)[0]
        new_gradient = torch.autograd.grad(shared, visual_weight)[0]
        self.assertGreater(float(new_gradient.norm()), 0.)
        torch.testing.assert_close(new_gradient, old_gradient, atol=2e-6, rtol=3e-4)

    def test_paired_motion_supervision_distinguishes_equal_rotations_in_opposite_directions(self):
        from fork_loss import paired_window_motion_loss
        from so3_task import axis_angle_quat
        from task_adapter import matrix_to_rot6d, quat_to_matrix

        axis = torch.tensor([0., 1., 0.])
        angle = torch.linspace(.01, .2, 20)
        target = torch.zeros(1, 2, 20, 57)
        start = torch.zeros(1, 57)
        start[..., -6:] = matrix_to_rot6d(torch.eye(3))
        rotation = axis_angle_quat(axis, torch.stack((angle, -angle)))
        target[0, ..., -6:] = matrix_to_rot6d(quat_to_matrix(rotation))
        reversed_motion = target.flip(1).requires_grad_(True)
        held = torch.ones(1, 2, 20, dtype=torch.bool)
        for window in (3, 20):
            exact = paired_window_motion_loss(target, start, target, start, held, window)
            reversed_loss = paired_window_motion_loss(reversed_motion, start, target, start, held, window)
            torch.testing.assert_close(exact, torch.zeros_like(exact))
            self.assertGreater(float(reversed_loss.detach()), .1)
            gradient = torch.autograd.grad(reversed_loss, reversed_motion)[0]
            self.assertGreater(float(gradient[..., -6:].norm()), 0.)
        held[:, 1, 10:] = False
        after_drop = paired_window_motion_loss(reversed_motion, start, target, start, held, window=20)
        torch.testing.assert_close(after_drop, torch.zeros_like(after_drop))

    def test_servo_reward_uses_decoded_q_and_command_limits(self):
        from types import SimpleNamespace
        from task_adapter import ServoReward
        cfg=build_arg_parser().parse_args([])
        reward=TaskReward(torch.zeros(21),torch.tensor([0.,0.,.2]),torch.tensor([1.,0.,0.,0.]),.05,cfg)
        ones=torch.ones(21)
        term=SimpleNamespace(_ema_alpha=ones*.5,_delta_min=-.07*ones,_delta_max=.07*ones,_max_lead=.1*ones)
        servo=ServoReward(reward.task,term,cfg,.2)
        batch=self.batch()
        start=batch["state"][:,0]
        q=start[:,:21]
        bias=torch.full_like(q,.01)
        ctx=torch.cat((bias,q-1,q+1,torch.ones_like(q)*8,torch.ones_like(q)*.2,
                       torch.ones_like(q),torch.ones_like(q)),1)
        a=torch.full_like(q,.5,requires_grad=True)
        command,filtered=servo.command(q+bias,torch.zeros_like(q),a,q,ctx)
        torch.testing.assert_close(command,q+bias+.0175)
        value=servo.rate(start,start,command,ctx)
        grad=torch.autograd.grad(value.sum(),a)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.norm()),0.)

    def test_fork_sampling_and_observed_history_burn_in(self):
        from fork_loss import ForkReplay,encode_fork
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            for seed,(n,age) in enumerate(((90,2),(10,4),(20,64))):
                torch.save(dict(batch=dict(image=torch.zeros(n,1)),meta=dict(rollin=age)),folder/f"forks_{seed}.pt")
            natural=ForkReplay(folder)
            balanced=ForkReplay(folder,age_balance=.6)
            torch.testing.assert_close(natural.weights,torch.tensor([90.,10.,20.]))
            torch.testing.assert_close(balanced.weights[:2].sum(),torch.tensor(.4*(100/120)+.6/2))
            torch.testing.assert_close(balanced.weights[0]/balanced.weights[1],torch.tensor(9.))
            focus=folder/"focus"
            focus.mkdir()
            for seed,(n,age) in enumerate(((1,2),(3,64))):
                torch.save(dict(batch=dict(image=torch.zeros(n,1)),meta=dict(rollin=age)),focus/f"forks_{seed}.pt")
            mixture=ForkReplay(folder,age_balance=.6,focus_directory=focus,focus_fraction=.2)
            torch.testing.assert_close(mixture.weights[:3].sum(),torch.tensor(.8))
            torch.testing.assert_close(mixture.weights[3:].sum(),torch.tensor(.2))
            torch.testing.assert_close(mixture.weights[0]/mixture.weights[1],torch.tensor(9.))
        sample=dict(image=pack_image(self.frame)[:,None].repeat(1,6,1,1,1),
                    prop=self.prop[:,None].repeat(1,6,1).requires_grad_())
        full=encode_fork(self.policy.encoder,sample)
        short=encode_fork(self.policy.encoder,sample,train_suffix=2)
        torch.testing.assert_close(short,full)
        grad=torch.autograd.grad(short.sum(),sample["prop"])[0]
        self.assertEqual(float(grad[:,:-2].abs().max()),0.)
        self.assertGreater(float(grad[:,-2:].norm()),0.)

    def test_snapshot_repeatability_checks_only_the_same_episode(self):
        from collect_public_snapshot import repeatability
        target=torch.zeros(3,4,57)
        target[:,:,-6:]=torch.tensor([1.,0.,0.,0.,1.,0.])
        valid=torch.ones(3,4,dtype=torch.bool)
        valid[2,2:]=False
        first=dict(target=target,valid=valid,drop=torch.zeros_like(valid),
                   observed_valid=valid.clone(),next_image=torch.zeros(3,4,4,2,2,dtype=torch.uint8))
        second={k:v.clone() for k,v in first.items()}
        second["target"][1,1,42]=.001
        second["target"][2,3,42]=1.
        second["next_image"][2,3]=255
        accepted,_=repeatability(first,second)
        self.assertEqual(accepted.tolist(),[True,False,True])
        second["drop"][0,3]=True
        self.assertFalse(repeatability(first,second)[0][0])

    def test_physical_trace_accounts_for_every_tick_once(self):
        from score_public_traces import score
        class TestWorld:
            def step(self,z,a):
                return z+a
            def decode(self,z):
                state=z.new_zeros(len(z),57)
                state[:,42]=z[:,0]
                state[:,-6:]=z.new_tensor([1,0,0,0,1,0])
                return state,z.new_zeros(len(z))
        world=TestWorld()
        rows=[(s,t) for t in range(22) for s in (0,1) if t<(4,22)[s]]
        stream,tick=torch.tensor(rows).T
        z=tick[:,None].float()*.001
        action=torch.full_like(z,.001)
        done=((stream==0) & (tick==3)) | ((stream==1) & (tick==21))
        data=dict(z=z,action=action,state=world.decode(z)[0],target=world.decode(z+action)[0],
                  stream=stream,tick=tick,done=done,drop=done & (stream==0))
        scored,risk,latent=score(world,data)
        torch.testing.assert_close(risk,torch.tensor([26.,1.,13.],dtype=torch.float64))
        self.assertEqual(len(scored[20]),1)
        self.assertLess(float(scored[20][:,2].max()),.001)
        self.assertGreater(float(scored[20][:,3].min()),19.9)
        self.assertEqual(float(latent[20][0]),1.)
        self.assertLess(float(latent[20][1]),1e-12)

    def test_fork_observations_follow_each_action_and_mask_resets(self):
        from fork_loss import observed_branches, branch_observation_loss
        encoder = self.policy.encoder
        frames = pack_image(self.frame)[:,None,None].repeat(1,2,3,1,1,1)
        props = self.prop[:,None,None].repeat(1,2,3,1)
        props[:,1,0,-21:] += .3
        live = torch.ones(self.b,2,3,dtype=torch.bool)
        live[:,1,1:] = False
        sample = dict(next_image=frames,next_prop=props,observed_valid=live)
        measured = observed_branches(encoder,self.zero,sample)
        direct = encoder(unpack_image(frames[:,1,0]),props[:,1,0],self.zero)
        torch.testing.assert_close(measured[:,1,0],direct)
        torch.testing.assert_close(measured[:,1,2],direct)
        self.assertFalse(measured.requires_grad)
        imagined = (measured + .1).requires_grad_()
        loss = branch_observation_loss(imagined,measured,live)
        loss.backward()
        self.assertGreater(float(imagined.grad[live].norm()),0.)
        self.assertEqual(float(imagined.grad[~live].norm()),0.)
        frames[:,1,1:] = 0
        props[:,1,1:] = 99.
        torch.testing.assert_close(observed_branches(encoder,self.zero,sample),measured)

    def test_feedback_forks_preserve_action_order(self):
        from fork_loss import branch_actions, fork_objective
        b,t=self.b,4
        action=torch.randn(b,2,21)
        tiled=action.unsqueeze(2).repeat(1,1,t,1)
        torch.testing.assert_close(branch_actions(action,t),tiled)
        sample=dict(image=pack_image(self.frame)[:,None],prop=self.prop[:,None],action=action,
                    target=self.world.center.expand(b,2,t,57).clone()+.05*torch.randn(b,2,t,57),
                    valid=torch.ones(b,2,t,dtype=torch.bool),drop=torch.zeros(b,2,t,dtype=torch.bool))
        original=fork_objective(self.policy.encoder,self.world,sample)[0]
        sample["action"]=tiled
        torch.testing.assert_close(fork_objective(self.policy.encoder,self.world,sample)[0],original)
        tiled[:,:,1:]*=-1
        self.assertGreater(float((fork_objective(self.policy.encoder,self.world,sample)[0]-original).abs().detach()),1e-7)

    def test_fork_feedback_uses_the_recorded_sensor_frame(self):
        from importlib.util import module_from_spec, spec_from_file_location
        from types import SimpleNamespace
        from unittest.mock import patch

        training_spec = spec_from_file_location("image_goal_training", Path(__file__).with_name("train.py"))
        training = module_from_spec(training_spec)
        training_spec.loader.exec_module(training)
        collector_spec = spec_from_file_location("image_goal_fork_collector", Path(__file__).with_name("collect_forks.py"))
        collect_forks = module_from_spec(collector_spec)
        with patch.dict(sys.modules, {"train": training}), patch.object(sys, "path", sys.path.copy()):
            collector_spec.loader.exec_module(collect_forks)

        received = []
        observed = [torch.full((1, 4, 2, 2), value) for value in (.1, .2, .3)]
        center = torch.zeros(1, 21)
        joint_data = SimpleNamespace(joint_pos_biased=center, joint_vel=center)
        done = torch.zeros(1, dtype=torch.bool)
        term = SimpleNamespace(_ema_action=center.clone(), _ema_enabled=True,
                               _joint_limits=lambda ids: (center - 1., center + 1.))

        def plant_step(action):
            term._ema_action.lerp_(action, .5)
            return None, None, done, None

        env = SimpleNamespace(env=SimpleNamespace(reset_time_outs=done), layout=SimpleNamespace(term=term), camera=None,
                              robot=SimpleNamespace(data=joint_data), jids=torch.arange(21), hidden=self.zero[:1],
                              rec=SimpleNamespace(clear=lambda: None),
                              vec=SimpleNamespace(step=plant_step))
        cfg = SimpleNamespace(center_recovery=False, pulse_steps=1, record_branch_observations=True,
                              record_branch_commands=True)

        def step(frame, prop, goal, hidden):
            received.append((frame, prop))
            return center + .15, hidden

        raw_samples = [torch.full((1,76), .25 * tick) for tick in range(4)]
        with patch.object(collect_forks, "read_d405_rgbd_4ch", side_effect=observed) as camera, \
             patch.object(collect_forks.record, "read_state", side_effect=raw_samples), \
             patch.object(collect_forks, "label", side_effect=lambda state, initial: state[..., :57]):
            sample = collect_forks.continue_arm(cfg, env, SimpleNamespace(step=step), None, None,
                                                ~done, center + .2, center, horizon=3)
        self.assertEqual(camera.call_count, 3)
        self.assertEqual(len(received), 2)
        for tick, (frame, prop) in enumerate(received):
            torch.testing.assert_close(frame, unpack_image(sample["next_image"][:, tick]))
            torch.testing.assert_close(prop, sample["next_prop"][:, tick])
            torch.testing.assert_close(prop[..., -21:], sample["action"][:, tick])
        torch.testing.assert_close(sample["start_command"], raw_samples[0][:,42:63])
        torch.testing.assert_close(sample["next_command"], torch.stack([row[:,42:63] for row in raw_samples[1:]], dim=1))
        torch.testing.assert_close(sample["start_command_filter"], center)
        torch.testing.assert_close(sample["next_command_filter"][0,:,0], torch.tensor([.1,.125,.1375]))
        torch.testing.assert_close(sample["command_limit_lo"], center - 1.)
        torch.testing.assert_close(sample["command_limit_hi"], center + 1.)

    def test_local_action_slopes_agree_with_finite_differences(self):
        from fork_loss import encode_fork
        from score_contact_forks import local_action_slopes
        from task_adapter import geodesic_error
        goal=self.batch()["goal_q"]
        sample=dict(image=pack_image(self.frame)[:,None],prop=self.prop[:,None],
                    action=torch.randn(self.b,2,3,21),target=torch.zeros(self.b,2,3,57))
        scores=local_action_slopes(self.policy.encoder,self.world,sample,[3],goal[:,None])[3]
        with torch.no_grad():
            start=encode_fork(self.policy.encoder,sample)
            base=rot6d_to_matrix(self.world.decode(start)[0][:,-6:])
            midpoint=sample["action"].mean(1)
            direction=(sample["action"][:,0]-sample["action"][:,1])*.5
            def reward(alpha):
                z=start
                for action in (midpoint+alpha*direction).unbind(1):
                    z=self.world.step(z,action)
                turn=matrix_to_quat(rot6d_to_matrix(self.world.decode(z)[0][:,-6:])@base.mT)
                return -geodesic_error(turn,goal).rad2deg()
            torch.testing.assert_close(scores[:,0],(reward(.05)-reward(-.05))/.1,rtol=.03,atol=.015)

    def test_response_supervision_updates_only_learned_dynamics(self):
        import copy
        from fit_local_rotation import ResponseSupervision
        from fork_loss import encode_fork
        teacher=object.__new__(ResponseSupervision)
        teacher.pulse_steps=8
        teacher.encoder=copy.deepcopy(self.policy.encoder).requires_grad_(False)
        teacher.center=torch.zeros(256)
        teacher.basis=.1*torch.randn(256,10)
        teacher.weight=.02*torch.randn(11*22,3)
        nominal=torch.zeros(self.b,21)
        optical=torch.tensor([[0.,1.,0.,-1.,0.,0.]]).expand(self.b,-1)
        proposal=teacher.exploratory_action(self.zero,nominal,optical)
        self.assertGreater(float(proposal.abs().max()),0.)
        self.assertTrue((proposal.abs()<=.55).all())
        sample=dict(image=pack_image(self.frame)[:,None],prop=self.prop[:,None],
                    action=torch.randn(self.b,2,8,21)*.2)
        teacher.loss(self.world,encode_fork(self.policy.encoder,sample),sample).backward()
        for group in (self.policy.encoder.memory,self.world.transition,self.world.decoder):
            magnitude=sum(p.grad.norm() for p in group.parameters())
            self.assertTrue(torch.isfinite(magnitude) and magnitude>0)
        self.assertTrue(all(p.grad is None for p in teacher.encoder.parameters()))

    def test_pulse_response_fit_uses_separate_seeds_and_common_recovery(self):
        from fit_local_rotation import load_samples
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for seed,magnitude in ((1,.1),(2,.3)):
                pulse=torch.tensor([magnitude,-magnitude])[None,:,None,None].expand(self.b,2,4,21)
                action=torch.cat((pulse,torch.zeros_like(pulse)),2)
                state=self.world.center.expand(self.b,57)
                batch=dict(image=pack_image(self.frame)[:,None],prop=self.prop[:,None],state=state,
                           target=state[:,None,None,:].expand(-1,2,8,-1),
                           valid=torch.ones(self.b,2,8,dtype=torch.bool),drop=torch.zeros(self.b,2,8,dtype=torch.bool),
                           action=action)
                torch.save(dict(batch=batch,meta=dict(seed=seed,center_recovery=True,pulse_steps=4)),folder/f"forks_{seed}.pt")
            for validation,magnitude in ((False,.1),(True,.3)):
                _,commands,_,_=load_samples(self.policy.encoder,[folder],4,[2],validation)
                torch.testing.assert_close(commands[:,0],torch.full((self.b,21),magnitude))
            batch["action"][:,:,6]+=.2
            torch.save(dict(batch=batch,meta=dict(seed=2,center_recovery=True,pulse_steps=4)),folder/"forks_2.pt")
            with self.assertRaises(AssertionError):
                load_samples(self.policy.encoder,[folder],4,[2],True)

    def test_command_memory_targets_preserve_encoder_bias_and_terminal_state(self):
        from learning import SequenceReplay,command_memory_loss
        replay=SequenceReplay(8)
        raw=torch.zeros(self.b,76)
        raw[:,:21]=.4
        raw[:,42:63]=.45
        terminal=raw.clone()
        terminal[:,:21]=.44
        terminal[:,42:63]=.47
        prop=self.prop.clone()
        prop[:,:21]=.41
        for tick in range(4):
            replay.add(raw=raw,raw_terminal=terminal,image=pack_image(self.frame),prop=prop,state=self.zero[:,:57],
                       target=self.zero[:,:57],action=self.prop[:,-21:],goal_image=pack_image(self.goal),goal_q=self.zero[:,:4],
                       age=torch.full((self.b,),tick),info=self.zero[:,:29],hold=self.zero[:,0],reward=self.zero[:,0],
                       done=torch.zeros(self.b,dtype=torch.bool),drop=torch.zeros(self.b,dtype=torch.bool),
                       reached=torch.zeros(self.b,dtype=torch.bool))
        batch=replay.sample(3,2,command_targets=True)
        torch.testing.assert_close(batch["command_error"],torch.full_like(batch["command_error"],.04))
        torch.testing.assert_close(batch["next_command_error"],torch.full_like(batch["next_command_error"],.02))
        _,_,_,_,observed,blind=model_objective(self.policy.encoder,self.world,batch,return_live=True,return_predictions=True)
        head=torch.nn.Linear(256,42)
        command_memory_loss(head,self.world,observed,blind,batch).backward()
        self.assertGreater(float(head.weight.grad.norm()),0.)
        self.assertGreater(float(self.world.transition[-1].weight.grad.norm()),0.)
        self.assertTrue(all(p.grad is None for p in self.policy.actor.parameters()))

    def test_bptt_reference_uses_frozen_sensor_policy(self):
        import copy
        batch=self.batch()
        cfg=build_arg_parser().parse_args([])
        reward=TaskReward(torch.zeros(21),torch.tensor([0.,0.,.2]),torch.tensor([1.,0.,0.,0.]),.05,cfg)
        reference=copy.deepcopy(self.policy.actor)
        goal=self.policy.encode_goal(self.goal).detach()
        def returns(weight):
            return imagine(self.policy.actor,self.world,self.zero,goal,batch,reward,4,.99,reference,weight)[0]
        torch.testing.assert_close(returns(1),returns(0))
        with torch.no_grad():
            reference.layers[-1].bias.add_(.5)
        regularized=returns(1)
        self.assertTrue((regularized<returns(0)).all())
        regularized.mean().backward()
        self.assertTrue(all(p.grad is None for p in reference.parameters()))

    def test_success_sampling_does_not_prioritize_hits_after_a_reset(self):
        from learning import SequenceReplay
        replay=SequenceReplay(24)
        for t in range(12):
            done=torch.tensor([t==8,t in (4,8),t==2])
            reached=torch.tensor([t==8,t==8,t==2])
            prop=self.prop.clone()
            prop[:,0]=t
            prop[:,1]=torch.arange(self.b)
            replay.add(image=pack_image(self.frame),prop=prop,age=torch.full((self.b,),t),
                       done=done,reached=reached,collected_memory=self.zero,public_reset_latent=self.zero,
                       goal_image=pack_image(self.goal))
        self.assertEqual(replay.future_hits(torch.zeros(self.b,dtype=torch.long),torch.arange(self.b),10).tolist(),
                         [True,False,False])
        batch=replay.sample_actor_starts(5,0.,public_only=True,success_fraction=1.,success_horizon=8)
        ids=batch["prop"][:,0,:2].long()
        self.assertTrue(replay.future_hits(ids[:,0],ids[:,1],8).all())
        self.assertNotIn("reached",batch)

    def test_commanded_goal_is_only_a_reference_for_decoded_rewards(self):
        from learning import SequenceReplay
        tick=torch.zeros(self.b,dtype=torch.long)
        references=torch.tensor([[1.,0.,0.,0.],[.96,.28,0.,0.],[.96,0.,.28,0.]])
        inverse=references*torch.tensor([1.,-1.,-1.,-1.])
        replay=SequenceReplay(8)
        replay.add(image=pack_image(self.frame),prop=self.prop,age=tick,collected_memory=self.zero,
                   public_reset_latent=self.zero,goal_image=pack_image(self.goal),other_goal_image=pack_image(self.frame),
                   reward_reference=references,other_reward_reference=inverse)
        batch,goal=replay.sample_actor_starts(3,1.,public_only=True,reward_reference=True)
        self.assertEqual(set(batch),{"image","prop","goal_image","other_goal_image","collected_memory","public_reset_latent"})
        cfg=build_arg_parser().parse_args([])
        reward=TaskReward(torch.zeros(21),torch.tensor([0.,0.,.2]),torch.tensor([1.,0.,0.,0.]),.05,cfg)
        calls=[]
        trace=[]
        expected=goal
        def score(before,after,info,target,hold,*inputs):
            torch.testing.assert_close(target,expected)
            calls.append(target)
            trace.append("reward")
            return reward(before,after,info,target,hold,*inputs)
        score.task=reward.task
        norm,_=actor_update(self.policy,self.world,critic_network(),torch.optim.Adam(self.policy.actor.parameters()),
                            batch,score,20,.99,.3,visual_reward_goal=True,public_reward_anchors=True,
                            reward_reference=goal)
        self.assertEqual(len(calls),20)
        self.assertGreater(float(norm),0.)
        self.assertTrue(all(p.grad is None for p in self.world.parameters()))
        from task_adapter import quat_to_matrix
        second=torch.arange(len(goal))>=len(goal)//2
        with torch.no_grad():
            z=self.policy.encoder(unpack_image(batch["image"][:,0]),batch["prop"][:,0],batch["collected_memory"])
            current=rot6d_to_matrix(self.world.decode(z)[0][:,-6:])
        expected=goal.clone()
        expected[second]=matrix_to_quat(quat_to_matrix(goal[second]) @ current)
        calls.clear()
        trace.clear()
        def record_input(_module, args):
            self.assertEqual(args[0].shape, (2*self.b,256+21))
            trace.append("transition")
        vision=self.policy.encoder.visual.register_forward_pre_hook(lambda *_:trace.append("cnn"))
        transition=self.world.transition.register_forward_pre_hook(record_input)
        try:
            actor_update(self.policy,self.world,critic_network(),torch.optim.Adam(self.policy.actor.parameters()),
                         batch,score,20,.99,.3,visual_reward_goal=True,public_reward_anchors=True,
                         reward_reference=goal,local_reward_reference=second)
        finally:
            vision.remove()
            transition.remove()
        self.assertEqual(len(calls),20)
        self.assertEqual(trace, ["cnn", "cnn"]+["transition", "reward"]*20)

    def test_goal_curriculum_restores_the_normal_training_distribution(self):
        from importlib.util import module_from_spec, spec_from_file_location

        spec=spec_from_file_location("image_goal_training",Path(__file__).with_name("train.py"))
        training=module_from_spec(spec)
        spec.loader.exec_module(training)
        goal=training.training_near_goals
        initial=(.75,17.,26.)
        self.assertEqual(goal(0,600,initial,.2),initial)
        for actual,expected in zip(goal(300,600,initial,.2),(.475,17.5,29.)):
            self.assertAlmostEqual(actual,expected)
        self.assertEqual(goal(600,600,initial,.2),(.2,18.,32.))
        self.assertEqual(goal(960,600,initial,.2),(.2,18.,32.))
        self.assertEqual(goal(960,0,None,.2),(.2,18.,32.))

    def test_near_goal_axis_focus_preserves_unselected_commands(self):
        from importlib.util import module_from_spec, spec_from_file_location

        spec=spec_from_file_location("image_goal_training",Path(__file__).with_name("train.py"))
        training=module_from_spec(spec)
        spec.loader.exec_module(training)
        rng=torch.Generator().manual_seed(71)
        axes=training.sample_goal_axes(2048,"cpu",rng)
        rng.manual_seed(71)
        mixed=training.sample_goal_axes(len(axes),"cpu",rng,("y+",.6))
        rng.manual_seed(71)
        torch.testing.assert_close(axes,torch.randn(axes.shape,generator=rng),rtol=0.,atol=0.)
        selected=torch.rand(len(axes),generator=rng)<.6
        torch.testing.assert_close(mixed[~selected],axes[~selected],rtol=0.,atol=0.)
        torch.testing.assert_close(mixed.norm(dim=-1),axes.norm(dim=-1))
        self.assertTrue((mixed[selected].abs().argmax(-1)==1).all())
        self.assertTrue((mixed[selected,1]>0).all())

    def test_near_goal_angle_scaling_preserves_signed_axes_and_lower_bound(self):
        from importlib.util import module_from_spec, spec_from_file_location

        spec = spec_from_file_location("image_goal_training", Path(__file__).with_name("train.py"))
        training = module_from_spec(spec)
        spec.loader.exec_module(training)
        origin = torch.tensor([1., 0., 0., 0.]).expand(512, 4)
        generator = torch.Generator()
        scales = (1., 1., .15, 1., 1., .30)
        normal = training.sample_bounded_goals(origin, (15.5, 35.), generator.manual_seed(97))
        scaled = training.sample_bounded_goals(
            origin, (15.5, 35.), generator.manual_seed(97), axis_angle_scales=scales)
        original = training.quat_log(normal)
        modified = training.quat_log(scaled)
        axis = original.abs().argmax(dim=1, keepdim=True)
        signed_axis = axis[:, 0] * 2 + (original.gather(1, axis)[:, 0] < 0).long()
        original_angle = original.norm(dim=1).rad2deg()
        expected_angle = 15.5 + (original_angle - 15.5) * torch.tensor(scales)[signed_axis]
        torch.testing.assert_close(modified.norm(dim=1).rad2deg(), expected_angle)
        torch.testing.assert_close(torch.nn.functional.normalize(modified),
                                   torch.nn.functional.normalize(original))
        steady = torch.tensor(scales)[signed_axis] == 1.
        torch.testing.assert_close(normal[steady], scaled[steady], rtol=0., atol=0.)

    def test_achieved_goal_renders_only_reachable_same_episode_image_for_actor(self):
        from importlib.util import module_from_spec, spec_from_file_location
        from learning import SequenceReplay
        from task_adapter import matrix_to_rot6d,quat_to_matrix
        from so3_task import axis_angle_quat
        spec=spec_from_file_location("image_goal_training",Path(__file__).with_name("train.py"))
        training=module_from_spec(spec)
        spec.loader.exec_module(training)
        replay=SequenceReplay(24)
        base=torch.zeros(3,76)
        base[:,66]=1.
        rotated=base.clone()
        target=axis_angle_quat(torch.tensor([[0.,0.,1.]]),torch.tensor([.5]))[0]
        rotated[:,66:70]=target
        initial_state=self.world.center.expand(self.b,-1).clone()
        future_state=initial_state.clone()
        future_state[:,-6:]=matrix_to_rot6d(quat_to_matrix(target))
        images=pack_image(self.frame)
        goals=pack_image(self.goal)
        for t in range(12):
            raw=base if t<5 else rotated
            physical=initial_state if t<5 else future_state
            replay.add(age=torch.tensor([t,t if t<=4 else t-5,t]),raw=raw,raw_terminal=raw,
                       state=physical,target=physical,
                       done=torch.tensor([False,t==4,False]),drop=torch.tensor([False,t==4,False]),
                       image=images,prop=self.prop,collected_memory=self.zero,public_reset_latent=self.zero,
                       goal_image=goals,other_goal_image=goals,goal_camera_pos=self.zero[:,:3],
                       goal_camera_quat=self.zero[:,:4],goal_object=torch.arange(3),
                       goal_material=torch.zeros(3,dtype=torch.long),goal_rgba=self.zero[:,:4],
                       reward_reference=base[:,66:70],other_reward_reference=base[:,66:70])
        candidates=replay.achieved_goals(torch.zeros(3,dtype=torch.long),torch.arange(3))
        self.assertEqual(candidates["achieved_valid"].tolist(),[True,False,True])
        for horizon, expected in ((5, [False, False, False]), (7, [True, False, True])):
            candidates = replay.achieved_goals(torch.zeros(3, dtype=torch.long), torch.arange(3), horizon)
            self.assertEqual(candidates["achieved_valid"].tolist(), expected)
        with torch.no_grad():
            sim=object.__new__(training.Interaction)
            rendered=torch.full_like(goals,19)
            def goal_images(data,mask,orientation):
                self.assertTrue((data["goal_object"][mask]!=1).all())
                torch.testing.assert_close(orientation,target.expand(len(orientation),4))
                return rendered[:1].expand(int(mask.sum()),-1,-1,-1)
            sim.replay_goal_images=goal_images
            public=dict(other_goal_image=goals.clone())
            refs=[base[:,66:70].clone(),base[:,66:70].clone()]
            fraction,local=sim.relabel_actor_goals(public,candidates,1.,refs)
            self.assertAlmostEqual(float(fraction),2/3)
            self.assertFalse(local.any())
            torch.testing.assert_close(public["other_goal_image"],torch.stack((rendered[0],goals[1],rendered[2])))
            torch.testing.assert_close(refs[0],base[:,66:70])
            torch.testing.assert_close(refs[1],torch.stack((target,base[1,66:70],target)))
        def replace(public,targets,refs):
            before=set(public)
            sim.relabel_actor_goals(public,targets,1.,refs)
            self.assertEqual(set(public),before)
        batch,refs=replay.sample_actor_starts(12,.5,public_only=True,relabel_goal=replace,reward_reference=True)
        self.assertEqual(set(batch),{"image","prop","goal_image","other_goal_image","collected_memory","public_reset_latent"})
        self.assertEqual(refs.shape,(24,4))
        def check_achieved(public, targets, refs):
            self.assertTrue(targets["achieved_valid"].all())
            self.assertTrue((targets["goal_object"] != 1).all())
            self.assertEqual(len(targets["goal_object"]), 5)
            self.assertEqual(set(public), set(batch))
        replay.sample_actor_starts(5, 0., public_only=True, relabel_goal=check_achieved, achieved_start_fraction=1.)
        from task_adapter import geodesic_error
        from so3_task import quat_mul
        with torch.no_grad():
            sim.device=torch.device("cpu")
            expected_reference=base[:,66:70].clone()
            rendered_commands=[]
            def render_commands(data,mask,orientation):
                rendered_commands.append(orientation.clone())
                return rendered[mask]
            sim.replay_goal_images=render_commands
            public=dict(other_goal_image=goals.clone())
            refs=[expected_reference.clone(),expected_reference.clone()]
            fraction,local=sim.relabel_actor_goals(public,candidates,0.,refs,local_rate=1.)
            self.assertEqual(float(fraction),0.)
            self.assertTrue(local.all())
            degrees=geodesic_error(expected_reference,refs[1]).rad2deg()
            self.assertTrue(((degrees>=17)&(degrees<=26)).all())
            torch.testing.assert_close(refs[0],expected_reference)
            torch.testing.assert_close(rendered_commands[0],quat_mul(refs[1],candidates["start_quat"]))
            self.assertEqual(set(public),{"other_goal_image"})

    def test_independent_imagination_starts_replay_real_memory(self):
        from learning import SequenceReplay, observed_actor_starts
        replay=SequenceReplay(12)
        for tick in range(7):
            age=torch.tensor([(tick+i)%4 for i in range(self.b)])
            h=torch.randn_like(self.zero)*(age!=0)[:,None]
            replay.add(image=pack_image(self.frame),prop=self.prop,collected_memory=h,age=age,
                       state=self.zero[:,:57],goal_image=pack_image(self.goal),goal_q=self.zero[:,:4],
                       info=self.zero[:,:29],hold=age.float(),other_goal_q=self.zero[:,:4],
                       other_goal_image=pack_image(self.goal))
        batch=replay.sample_actor_starts(12,.25,recent_ticks=5)
        self.assertEqual(len(batch["hold"]),12)
        self.assertGreaterEqual(int((batch["hold"]==0).sum()),3)
        torch.testing.assert_close(batch["collected_memory"][batch["hold"]==0],
                                   torch.zeros_like(batch["collected_memory"][batch["hold"]==0]))
        z,_,g=observed_actor_starts(self.policy,batch,0)
        expected=self.policy.encoder(unpack_image(batch["image"][:,0]),batch["prop"][:,0],batch["collected_memory"])
        torch.testing.assert_close(z,expected)
        self.assertEqual(g.shape,(24,128))
        diagnostics = {}
        shifted = replay.sample_actor_starts(8, .25, recent_ticks=5, late_start_fraction=.5, late_start_age=2,
                                             history_diagnostics=diagnostics)
        self.assertGreaterEqual(int((shifted["hold"] == 0).sum()), 2)
        self.assertGreaterEqual(int((shifted["hold"] >= 2).sum()), 4)
        torch.testing.assert_close(diagnostics["actor_late_start_fraction"], (shifted["hold"] >= 2).float().mean())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(227)
            expected = replay.sample_actor_starts(8, .25, recent_ticks=5)
            torch.manual_seed(227)
            sparse = replay.sample_actor_starts(8, .25, recent_ticks=5, late_start_fraction=.5, late_start_age=30)
        torch.testing.assert_close(sparse["hold"], expected["hold"])

    def test_actor_memory_refresh_uses_only_causal_retained_frames(self):
        from learning import SequenceReplay

        replay = SequenceReplay(4)
        image = pack_image(self.frame[:2])
        for tick in range(7):
            age = torch.tensor([tick, tick if tick < 4 else tick - 4])
            replay.add(image=image, prop=self.prop[:2] + .02 * tick, age=age,
                       collected_memory=self.zero[:2] + .02 * tick,
                       public_reset_latent=self.zero[:2] + .25, goal_image=image)
        starts = torch.tensor([6, 6, 5])
        lanes = torch.tensor([0, 1, 1])
        rows = starts % replay.capacity
        batch = {key: replay.data[key][rows, lanes] for key in ("collected_memory", "public_reset_latent")}
        encoder = self.policy.encoder
        diagnostics = {}
        replay.refresh_actor_memory(batch, encoder, starts, lanes, 2, diagnostics)

        expected = torch.stack((self.zero[0] + .08, self.zero[1]))
        for tick in (4, 5):
            expected = encoder(unpack_image(image), self.prop[:2] + .02 * tick, expected)
        expected_reset = encoder(unpack_image(image[1:2]), self.prop[1:2] + .08, self.zero[1:2])[0]
        torch.testing.assert_close(batch["collected_memory"], torch.cat((expected, expected_reset[None])))
        torch.testing.assert_close(batch["public_reset_latent"][1], expected_reset)
        torch.testing.assert_close(batch["public_reset_latent"][2], expected_reset)
        torch.testing.assert_close(batch["public_reset_latent"][0], self.zero[0] + .25)
        torch.testing.assert_close(diagnostics["actor_history_frames"], torch.tensor(5 / 3))
        torch.testing.assert_close(diagnostics["actor_refresh_encoded_frames"], torch.tensor(4.))
        self.assertFalse(batch["collected_memory"].requires_grad)

        oldest = {key: replay.data[key][3, :1].clone() for key in batch}
        expected_oldest = {key: value.clone() for key, value in oldest.items()}
        replay.refresh_actor_memory(oldest, encoder, torch.tensor([3]), torch.tensor([0]), 2, diagnostics)
        for key, value in expected_oldest.items():
            torch.testing.assert_close(oldest[key], value)
        torch.testing.assert_close(diagnostics["actor_refresh_encoded_frames"], torch.tensor(0.))

    def test_actor_starts_use_causal_real_states(self):
        from learning import observed_actor_starts, sequence_states
        batch=self.batch()
        b,t=batch["done"].shape
        index=torch.arange(b*t).reshape(b,t)
        batch["hold_sequence"]=index.float()
        batch["done"][0,1]=True
        batch["other_goal_image"]=pack_image(self.goal.roll(1,0))
        batch["other_goal_q"]=batch["goal_q"]
        observed=sequence_states(self.policy.encoder,batch)
        z,subset,goals=observed_actor_starts(self.policy,batch,100)
        row,tick=subset["hold"].long()//t,subset["hold"].long()%t
        self.assertTrue(masks(batch["done"])[row,tick].all())
        torch.testing.assert_close(z,observed[row,tick])
        torch.testing.assert_close(subset["prop"][:,0],batch["prop"][row,tick])
        torch.testing.assert_close(goals[:len(z)],self.policy.encode_goal(unpack_image(batch["goal_image"]))[row])
        self.assertEqual(goals.shape[0],2*len(z))

    def test_relabel_only_reaches_stable_goal_in_same_episode(self):
        from learning import SequenceReplay
        from so3_task import axis_angle_quat
        from task_adapter import matrix_to_rot6d, quat_to_matrix
        replay = SequenceReplay(64)
        raw = torch.zeros(3, 76)
        raw[:, 66] = 1.
        target = torch.zeros(3, 57)
        goal = axis_angle_quat(torch.tensor([[1.,0.,0.]]).expand(3,-1), torch.full((3,), .65))
        for t in range(6):
            post = raw.clone()
            if t >= 2:
                post[:,66:70] = goal
            target[:,-6:] = matrix_to_rot6d(quat_to_matrix(post[:,66:70]))
            target[2,42] = .06 if t >= 2 else 0.
            replay.add(raw=raw, raw_terminal=post, state=torch.zeros(3,57), target=target,
                       done=torch.tensor([False,t==1,False]), drop=torch.zeros(3,dtype=torch.bool),
                       **{k:torch.zeros(3) for k in ("goal_object","goal_material","goal_camera_pos",
                                                     "goal_camera_quat","goal_rgba")})
        batch = replay.achieved_goals(torch.zeros(3,dtype=torch.long),torch.arange(3))
        self.assertEqual(batch["achieved_valid"].tolist(),[True,False,False])
        torch.testing.assert_close(batch["achieved_quat"][0], goal[0])

    def test_independent_actor_goals_stop_at_newest_row_after_wrap(self):
        from learning import SequenceReplay
        from so3_task import axis_angle_quat
        replay = SequenceReplay(8)
        identity = torch.zeros(self.b,76)
        identity[:,66] = 1.
        terminal = identity.clone()
        terminal[:,66:70] = axis_angle_quat(torch.tensor([[1.,0.,0.]]).expand(self.b,-1),
                                            torch.full((self.b,),.65))
        for tick in range(18):
            replay.add(age=torch.full((self.b,),tick),hold=torch.full((self.b,),tick),
                       raw=identity,raw_terminal=terminal,state=self.zero[:,:57],target=self.zero[:,:57],
                       done=torch.zeros(self.b,dtype=torch.bool),drop=torch.zeros(self.b,dtype=torch.bool),
                       **{key:torch.zeros(self.b) for key in ("goal_object","goal_material","goal_camera_pos",
                                                               "goal_camera_quat","goal_rgba")})
        starts=replay.sample_actor_starts(4*self.b,0.,recent_ticks=4)
        self.assertEqual(starts["hold"].unique().tolist(),[14,15,16,17])
        torch.testing.assert_close(starts["achieved_valid"],starts["hold"]<17)

    def test_measured_windows_mask_padding_and_keep_drop_endpoint(self):
        from calibrate_servo_world import measured_objective
        terminal=self.world.center.expand(1,3,57).clone()
        episode=dict(z=torch.randn(1,3,256),action=torch.randn(1,3,21),state=terminal.clone(),
                     terminal=terminal,valid=torch.tensor([[True,True,False]]),
                     drop=torch.tensor([[[False],[True],[False]]]),done=torch.tensor([[[False],[True],[False]]]))
        args=(torch.tensor([[0,0]]),5,torch.ones(256),3.)
        result=measured_objective(self.world,episode,*args)
        episode["terminal"][:,2,:42]=100.
        torch.testing.assert_close(result,measured_objective(self.world,episode,*args))
        episode["terminal"][:,1,:42]=1.
        altered=measured_objective(self.world,episode,*args)
        self.assertGreater(float((altered[2]-result[2]).abs().detach()),1e-5)
        altered[0].backward()
        grad=self.world.transition[-1].weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.norm()),0.)

    def test_fork_return_supervision_reaches_world(self):
        from fork_loss import fork_objective
        cfg = build_arg_parser().parse_args([])
        reward = TaskReward(torch.zeros(21), torch.tensor([0.,0.,.2]), torch.tensor([1.,0.,0.,0.]), .05, cfg)
        b,t=self.b,4
        target=self.world.center.expand(b,2,t,57).clone()+.05*torch.randn(b,2,t,57)
        sample=dict(image=pack_image(self.frame)[:,None],prop=self.prop[:,None],target=target,
                    state=self.world.center.expand(b,-1),action=torch.randn(b,2,21)*.25,
                    valid=torch.ones(b,2,t,dtype=torch.bool),drop=torch.zeros(b,2,t,dtype=torch.bool))
        sample["physical_goal"]=matrix_to_quat(rot6d_to_matrix(torch.randn(b,6)))
        loss,_ = fork_objective(self.policy.encoder,self.world,sample,2.,reward,1.,.35)
        loss.backward()
        grad=self.world.transition[-1].weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.norm()),0.)

    def test_bounded_episode_goals_respect_high_minimum_angle(self):
        from importlib.util import module_from_spec, spec_from_file_location
        from task_adapter import geodesic_error
        from in_hand_rotation_mjlab.world_model.model import quat_exp

        spec = spec_from_file_location("image_goal_training", Path(__file__).with_name("train.py"))
        training = module_from_spec(spec)
        spec.loader.exec_module(training)
        generator = torch.Generator().manual_seed(74)
        origin = quat_exp(torch.randn(512, 3, generator=generator))
        target = training.sample_bounded_goals(origin, (45., 55.), generator)
        angles = geodesic_error(origin, target).rad2deg()
        self.assertTrue(((45. <= angles) & (angles <= 55.)).all())
        self.assertLess(float(angles.min()), 46.)
        self.assertGreater(float(angles.max()), 54.)

    def test_continued_grasp_starts_a_new_sensed_goal_along_achieved_turn(self):
        from importlib.util import module_from_spec, spec_from_file_location
        from types import SimpleNamespace
        from so3_task import axis_angle_quat, quat_log, quat_mul
        from task_adapter import relative_quat

        spec = spec_from_file_location("image_goal_training", Path(__file__).with_name("train.py"))
        training = module_from_spec(spec)
        spec.loader.exec_module(training)
        sim = object.__new__(training.Interaction)
        sim.cfg = SimpleNamespace()
        sim.continuation_fraction = 1.
        sim.continuation_generator = torch.Generator().manual_seed(37)
        axes = torch.tensor([[0., 1., 0.], [0., 0., -1.]])
        initial = axis_angle_quat(torch.tensor([[1., 0., 0.], [1., 0., 0.]]), torch.tensor([.2, .4]))
        current = quat_mul(axis_angle_quat(axes, torch.tensor([.48, .27])), initial)
        sim.initial_q = initial.clone()
        sim.physical_origin = initial.clone()
        sim.physical_turned_45 = torch.tensor([True, False])
        sim.continuation_active = torch.zeros(2, dtype=torch.bool)
        sim.raw = torch.zeros(2, 76)
        sim.raw[:, 66:70] = current
        sim.previous = torch.ones(2, 21) * .15
        sim.hidden = torch.ones(2, 4)
        sim.exploration = torch.ones_like(sim.previous)
        sim.age = torch.full((2,), 30)
        sim.stall_count = torch.ones(2, dtype=torch.long)
        sim.hold = torch.ones(2) * 2
        sim.goal_q = torch.zeros_like(initial)
        sim.relative_goal = torch.zeros_like(initial)
        sim.other_goal_q = torch.zeros_like(initial)
        sim.goal_image = torch.empty(2, 4, 2, 2, dtype=torch.uint8)
        sim.other_goal_image = torch.empty_like(sim.goal_image)
        sim.info = torch.zeros(2, 29)
        sim.anchor_error = torch.zeros(2)
        sim.reward = SimpleNamespace(task=SimpleNamespace(world_pos=lambda state: state[:, 63:66]))
        sim.objects = SimpleNamespace(obj_idx=torch.arange(2))
        sim.seen = set()
        sim.gait = sim.response_explorer = sim.behavior_policy = None
        sim.paired_goals = True
        sim.render_goal = lambda ids, orient: torch.zeros(len(ids), 4, 2, 2, dtype=torch.uint8)

        sim.new_episode(torch.arange(2), continuing=True)
        shift = quat_log(relative_quat(current, sim.goal_q))
        torch.testing.assert_close(torch.nn.functional.normalize(shift, dim=-1), axes, atol=1e-5, rtol=1e-5)
        self.assertTrue(((25. <= shift.norm(dim=-1).rad2deg()) & (shift.norm(dim=-1).rad2deg() <= 55.)).all())
        torch.testing.assert_close(sim.initial_q, current)
        torch.testing.assert_close(sim.physical_origin, initial)
        torch.testing.assert_close(sim.previous, torch.full_like(sim.previous, .15))
        self.assertEqual(sim.physical_turned_45.tolist(), [True, False])
        self.assertTrue(sim.continuation_active.all())
        self.assertTrue((sim.age == 0).all() and (sim.hidden == 0).all() and (sim.hold == 0).all())

    def test_achieved_target_pairing_requires_a_stable_held_turn_and_two_live_ticks(self):
        from evaluate_achieved_targets import score_rollout, select_goals
        from so3_task import axis_angle_quat

        angles = torch.tensor([[[0., 10., 28., 30.], [0., 27., 27., 27.], [0., 0., 65., 65.]],
                               [[28., 28., 31., 32.], [0., 9., 34., 33.], [0., 0., 55., 30.]]])
        states = torch.zeros(2, 3, 4, 76)
        axes = torch.tensor([0., 0., 1.]).expand(*angles.shape, 3)
        states[..., 66:70] = axis_angle_quat(axes, angles.deg2rad())
        states[0, 1, 1:, 63] = .08
        valid = torch.ones(2, 3, 4, dtype=torch.bool)
        valid[1, 1, -1] = False
        start = torch.zeros(3, 76)
        start[:, 66] = 1.
        goals, donors, ticks, present = select_goals(states, valid, start)
        self.assertEqual(present.tolist(), [True, False, False])
        self.assertEqual((int(donors[0]), int(ticks[0])), (1, 0))
        rows = torch.arange(len(goals))
        hit, _, _ = score_rollout(states[donors, rows], valid[donors, rows],
                                  torch.zeros_like(valid[donors, rows]), goals)
        self.assertTrue(hit[0])
        only_first = valid[donors, rows].clone()
        only_first[0, 1:] = False
        hit, _, _ = score_rollout(states[donors, rows], only_first, torch.zeros_like(only_first), goals)
        self.assertFalse(hit[0])

    def test_goal_preference_gradient_separates_actions_for_different_images(self):
        from learning import paired_goal_preference
        from so3_task import axis_angle_quat

        axis = torch.tensor([[0., 0., 1.], [0., 0., 1.]])
        goals = axis_angle_quat(axis, torch.tensor([.5, -.5]))
        margin = torch.full((2,), .1)
        turn = torch.zeros(2, requires_grad=True)
        score = paired_goal_preference(axis_angle_quat(axis, turn), goals, margin)
        torch.testing.assert_close(score, torch.zeros_like(score))
        score.sum().backward()
        self.assertGreater(float(turn.grad[0]), 0.)
        self.assertLess(float(turn.grad[1]), 0.)
        self.assertTrue((paired_goal_preference(goals, goals, margin) > 0).all())
        self.assertTrue((paired_goal_preference(goals.flip(0), goals, margin) < 0).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)

