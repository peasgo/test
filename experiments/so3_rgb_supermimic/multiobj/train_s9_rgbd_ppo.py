"""Continue a released fixed24 visual actor with on-policy physical-contact experience."""

import argparse
from contextlib import ExitStack
import fcntl
from functools import partial
import hashlib
import inspect
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
import warp as wp

from s9_rgbd_actor import DEFAULT_ACTOR, S9RGBDActor
from s9_finger_exploration import finger_projection, orthogonal_finger_basis, project_previous, scale_finger_innovation
from s9_episode_memory import BLOCK as MEMORY_BLOCK, MODES as MEMORY_MODES, pack_trajectory
from s9_physical_replay import PhysicalReplay
from s9_progress_reward import (
    PPO_HIT_BONUS, PPO_TERMINATION_PENALTY, PROGRESS_REWARD, ROTATION_PROGRESS_DURING_SHIFT,
    first_goal_potential, first_goal_reward, integrate_reward, progress_reward_delta, rotation_progress_during_shift,
)
from s9_goal_curriculum import (
    HARD_SHAPE_IDS, HARD_SHAPE_MID_RANGE_DEG, ShapeGoalCurriculum, hard_shape_mid_slots, hard_shape_mix,
)
from s9_motor_command_likelihood import direct_rate_credit, motor_ratio, sampled_motor_event, tail_log_prob, validate_motor
from s9_training_state import check_initial_resume, legacy_publication, load_training_fork, publish, save_atomic, write_configuration
from eval_multiobj_supermimic import OpenPalmGoalEnv, build_multiobj_rgb_env, eval_env_args, read_d405_rgbd_4ch
from in_hand_rotation_mjlab.world_model import record
from multiobj.fixed24_readout import FIXED24_KIND
from so3_rgb_task import REW_NAMES, SO3RGBTask, state_quat_to_rot6d
from so3_task import SO3Task, axis_angle_quat, quat_mul
from upstream_env import context_full, read_plant

SIGMA_MIN = .08
SIGMA_MAX = .85


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def value(critic, controller, obs, remaining, *, physical=None):
    if physical is None:
        features = controller.normalized_observation(obs)
    else:
        padding = getattr(controller, 'value_obs_dim', obs.shape[-1]) - physical.shape[-1]
        if padding < 0:
            raise ValueError('Physical Critic features exceed the shared input width')
        features = nn.functional.pad(physical, (0, padding))
    x = torch.cat((features, remaining.unsqueeze(-1)), -1)
    return critic(x).squeeze(-1)


def make_critic(observation_dim, device):
    return nn.Sequential(nn.Linear(observation_dim + 1, 256), nn.LayerNorm(256), nn.ELU(),
                         nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1)).to(device)


@torch.no_grad()
def audit_critics(args, controller, env_data, renderer, task, wrist_sensor, sim):
    critics = {}
    for name, path in zip(('visual', 'privileged'), args.audit_critics, strict=True):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        config = checkpoint['config']
        if (Path(config['actor']) != args.actor.resolve() or config.get('privileged_critic', False) != (name == 'privileged')
                or config['gamma'] != args.gamma):
            raise ValueError(f'Audit Critic has incompatible inputs, source Actor or discount: {path}')
        critics[name] = make_critic(controller.actor.obs_dim, args.device).eval()
        critics[name].load_state_dict(checkpoint['critic'])

    def zero_value(inputs):
        return inputs.new_zeros((len(inputs), 1))

    batches, scores = [], {name: [] for name in critics}
    for update in range(1, args.updates + 1):
        # A frozen common behavior policy and a zero baseline with lambda=1
        # give both Critics exactly the same observed full remaining returns.
        (data, stats), = collect(args, controller, zero_value, env_data, renderer, task, update,
                                 wrist_sensor=wrist_sensor, sim_cfg=sim)
        batches.append((data['returns'].cpu(), data['times'].cpu()))
        for name, critic in critics.items():
            physics = data['critic_physical'] if name == 'privileged' else None
            scores[name].append(value(critic, controller, data['obs'], data['times'], physical=physics).cpu())
        print(f"Audited {stats['frames']} held-out control ticks for batch {update}", flush=True)

    targets, times = (torch.cat(parts) for parts in zip(*batches, strict=True))
    masks = dict(all=torch.ones_like(times, dtype=torch.bool),
                 ticks_0_to_63=times > .6, ticks_64_to_127=(times > .2) & (times <= .6),
                 ticks_128_to_159=times <= .2)
    result = {}
    for name, predictions in scores.items():
        residual = torch.cat(predictions) - targets
        if not torch.isfinite(residual).all():
            raise ValueError(f'Nonfinite held-out {name} Critic residuals')
        result[name] = {}
        for label, mask in masks.items():
            err, truth = residual[mask], targets[mask]
            variance = float(truth.var(unbiased=False)) if len(truth) else 0.
            result[name][label] = dict(samples=len(err), rmse=float(err.square().mean().sqrt()) if len(err) else None,
                                       explained_variance=1. - float(err.var(unbiased=False)) / variance
                                       if variance > 1.e-8 else None)
    output = dict(seed=args.seed, rollout_seeds=[args.seed + 9973 * i for i in range(1, args.updates + 1)],
                  actor=str(args.actor.resolve()), gamma=args.gamma, checkpoints=list(map(str, args.audit_critics)),
                  results=result)
    write_configuration(args.out / 'heldout_values.json', output)


def innovation_scale(sigma, rho, continued=None):
    if rho == 0.:
        return sigma
    return torch.where(continued[:, None], sigma * math.sqrt(1. - rho * rho), sigma)


def diagonal_gaussian_kl(old_mean, old_log_std, mean, log_std):
    log_ratio = 2. * (old_log_std - log_std)
    displacement = ((mean - old_mean) * (-log_std).exp()).square()
    return .5 * (log_ratio.expm1() - log_ratio + displacement).sum(-1)


def conditional_mean(controller, obs, rho, previous_obs=None, previous_latent=None, continued=None, projection=None,
                     scale_ratio=None):
    mu = controller.action_logits(obs)
    if rho == 0.:
        return mu
    previous_mu = controller.action_logits(previous_obs)
    if projection is not None:
        basis = getattr(controller, 'exploration_finger_basis', None)
        return mu + project_previous(previous_latent - previous_mu, projection, continued, rho, scale_ratio, basis)
    correction = torch.where(continued[:, None], previous_latent - previous_mu, 0.)
    return mu + rho * correction


def gae(rewards, values, active, gamma, lam, next_value, next_active, continuation=None):
    result = torch.zeros_like(rewards)
    carry = torch.zeros_like(rewards[-1])
    for t in reversed(range(len(rewards))):
        bootstrap = next_active if continuation is None else (next_active & continuation[t])
        delta = rewards[t] + gamma * next_value * bootstrap - values[t]
        carry = (delta + gamma * lam * carry * bootstrap) * active[t]
        result[t] = carry
        next_value, next_active = values[t], active[t]
    return result


def rollout_batch(rows, args, next_value, next_active, log_std=None, *, continuation=None):
    observations, old_mu, latent, times, values, rewards, mask, *prior = (torch.stack(col) for col in zip(*rows))
    adv = gae(rewards, values, mask, args.gamma, args.gae_lambda, next_value, next_active, continuation)
    data = dict(obs=observations, mean=old_mu, latent=latent, times=times, returns=adv+values, advantage=adv)
    if getattr(args, 'privileged_critic', False):
        data['critic_physical'] = prior.pop()
    if getattr(args, 'episode_memory', None):
        hidden, resets = prior
        return pack_trajectory(data, mask, hidden, resets)
    if getattr(args, 'motor_command_likelihood', False):
        data['motor_event'], data['motor_threshold'], cost = prior
        data['direct_credit'] = direct_rate_credit(cost, mask, args.gamma * args.gae_lambda)
    elif prior:
        data['previous_obs'], data['previous_latent'], data['continued'] = prior
    frames = {k: v[mask] for k, v in data.items()}
    if log_std is not None:
        frames['old_log_std'] = log_std.detach().clone()
    return frames


@torch.no_grad()
def collect(args, controller, critic, env_data, goal_renderer, task, update, curriculum=None, wrist_sensor=None, sim_cfg=None,
            wrist_feature_check=None, decision_policy=None, achieved_goal_bank=None):
    env, vec, layout, rec, _, _, _, objects, cam = env_data
    device = args.device
    seed_all(args.seed + 9973 * update)
    course_slots = None
    if getattr(args, 'hard_shape_mix', False):
        object_ids, course_slots = hard_shape_mix(args.worlds, update, device)
        objects.assign_fixed24_slots(object_ids, update)
    vec.reset()
    env.episode_length_buf.zero_()
    controller.history = None
    episode_memory = getattr(args, 'episode_memory', None)
    if episode_memory:
        controller.memory_hidden = None
    initial_raw = record.read_state(env, layout)
    state = state_quat_to_rot6d(initial_raw)
    obs = vec.get_observations()['actor']
    rng = torch.Generator(device=device).manual_seed(args.seed + 9973 * update + 937)
    axes = nn.functional.normalize(torch.randn(args.worlds, 3, device=device, generator=rng), dim=-1)
    angle = torch.rand(args.worlds, device=device, generator=rng)
    upper = args.max_goal_deg
    lower = args.min_goal_deg
    mid_slots = None
    if curriculum is not None:
        upper, curriculum_mask = curriculum.sample_ceiling(objects.obj_idx, update, axes=axes, selected=course_slots)
        lower = curriculum.lower_bound(lower, upper)
        if getattr(args, 'hard_shape_mid_goals', False):
            mid_slots = hard_shape_mid_slots(objects.obj_idx, curriculum_mask, update)
            mid_lower, mid_upper = HARD_SHAPE_MID_RANGE_DEG
            lower = torch.where(mid_slots, mid_lower, lower)
            upper = torch.where(mid_slots, mid_upper, upper)
    angle = (lower + angle * (upper - lower)).deg2rad()
    attempts = None
    if achieved_goal_bank is not None:
        axes, attempts = achieved_goal_bank.sample(initial_raw, objects.obj_idx, axes, angle, curriculum_mask,
                                                  args.seed + 9973 * update, preserve_sector=curriculum.by_axis)
    q = initial_raw[:, 3 * layout.nj + 3:3 * layout.nj + 7]
    goal = quat_mul(axis_angle_quat(axes, angle), q)
    hybrid = getattr(args, 'hybrid_wrist', False)
    tracked = getattr(args, 'image_tracked_wrist', False)
    fit_from_images = hybrid or tracked
    keyframes = getattr(args, 'hybrid_wrist_stride', 1) > 1
    if wrist_sensor is not None:
        wrist_sensor.reset_streams(args.seed + 9973 * update + 167)
    if wrist_sensor is None or fit_from_images:
        cam_pos, cam_quat = env.sim.model.cam_pos[:, cam], env.sim.model.cam_quat[:, cam]
    else:
        cam_pos, cam_quat = wrist_sensor.target_extrinsics(goal_renderer, args.worlds, sim_cfg)
    if fit_from_images:
        from s9_hybrid_wrist import read_wrist_image
        read_wrist = partial(read_wrist_image, env, layout, cam)
    if tracked:
        from s9_image_tracked_wrist import WRIST_SOURCE
        wrist_source = WRIST_SOURCE
    elif hybrid:
        from s9_hybrid_wrist import WRIST_SOURCE
        wrist_source = wrist_sensor.wrist_source if keyframes else WRIST_SOURCE
    else:
        wrist_source = 'rendered_rgbd' if wrist_sensor is None else 'replayed_capture_errors'
    image = goal_renderer.render_goal_rgbd(objects.obj_idx, objects.mat_idx, goal, cam_pos, cam_quat,
                                           training=False, out_hw=(96, 128))
    goal_code = controller.encode_goal(image, cache_shape=True) if fit_from_images else controller.encode_goal(image)
    goal6, anchor, plant = task.goal_rot6d(goal), task.anchor(state, goal), read_plant(env)
    initial_object_position = state[:, task.sl.oq] if args.progress_reward else None
    followup = None
    if getattr(args, 'continue_curriculum_goal', False):
        from s9_continued_goal import CurriculumFollowup
        followup = CurriculumFollowup(angle, args.seed + 9973 * update + 257139)
        # Optical inference produces an inference-mode tensor; keep a writable
        # rollout-local goal table for the worlds that receive a second image.
        goal_code = goal_code.clone()
        if initial_object_position is not None:
            initial_object_position = initial_object_position.clone()
    ctx, columns = context_full(env)
    if decision_policy is not None and hasattr(decision_policy, 'record_opening'):
        direction = dict(goal_axis=axes) if getattr(args, 'finger_reversal_ticks', 0) else {}
        decision_policy.record_opening(physical_state=initial_raw, proprioception=obs, physical_goal=goal,
                                       optical_goal=goal_code, optical_shape=controller._target_image_shape,
                                       context=ctx, object_context=objects.obj_xi, object_id=objects.obj_idx,
                                       plant=plant, camera_pos=cam_pos, camera_quat=cam_quat, goal_angle_deg=angle.rad2deg(),
                                       **direction)
    replay = None
    if args.replay_slots:
        replay_folder = 'physics_replay_continued_goals' if followup is not None else 'physics_replay'
        replay = PhysicalReplay(args.out / replay_folder, args.replay_slots, update, state,
            metadata=dict(seed=args.seed + 9973 * update, step_dt=controller.dt,
                          wrist_source=wrist_source,
                          target_ids=layout.term.target_ids.tolist(), joint_names=list(controller.joint_names),
                          optical_goal=goal_code.clone(), physical_goal=goal.clone(),
                          initial_observation=obs.clone(), object_id=objects.obj_idx.clone(),
                          optical_shape=controller._target_image_shape.clone() if controller.shape_residual or fit_from_images else None,
                          context=ctx.clone(), context_columns=columns, object_context=objects.obj_xi.clone(),
                          plant=plant.clone()))
        if course_slots is not None:
            replay.meta['curriculum'] = course_slots.clone()
        if mid_slots is not None:
            replay.meta['hard_shape_mid_goals'] = mid_slots.clone()
        if followup is not None:
            replay.meta.update(first_anchor=anchor.clone(), first_angle_rad=angle.clone(), curriculum=curriculum_mask.clone())
    bias = torch.zeros_like(state[:, :layout.nj])
    for j, jid in enumerate(layout.term.target_ids.tolist()):
        name = f'encoder_bias[{jid}]'
        if name in columns:
            bias[:, j] = ctx[:, columns.index(name)]
    active = torch.ones(args.worlds, device=device, dtype=torch.bool)
    reset = active.clone()
    hold = torch.zeros_like(angle)
    previous = state.new_zeros((args.worlds, 21))
    score = torch.zeros_like(angle)
    final_err = angle.clone()
    succeeded = torch.zeros_like(active)
    dropped = torch.zeros_like(active)
    initial_objects = objects.obj_idx.clone()
    grip = None
    if getattr(args, 'grasp_acquisition', False) or getattr(args, 'measure_grasp_acquisition', False):
        from s9_grasp_acquisition import GraspAcquisition
        grip = GraspAcquisition(env, objects.coll_gid, dt=controller.dt)
    privileged_critic = getattr(args, 'privileged_critic', False)
    if privileged_critic:
        from s9_grasp_acquisition import GraspAcquisition
        critic_contacts = grip if grip is not None else GraspAcquisition(env, objects.coll_gid, dt=controller.dt)
        plant_columns = ('lag_substeps', 'revo.kp_scale', 'revo.kd_scale', 'revo.torque_scale')
        dynamics = ctx[:, [columns.index(name) for name in plant_columns if name in columns]]
    branch_tick = getattr(decision_policy, 'branch_tick', None)
    if branch_tick is not None:
        from s9_grasp_acquisition import GraspAcquisition
        branch_grip = grip if grip is not None else GraspAcquisition(env, objects.coll_gid, dt=controller.dt)
    contact_modes = objects.compiled_obb_active.clone() if args.mix_compiled_obb else None
    rows = []
    motor_likelihood = getattr(args, 'motor_command_likelihood', False)
    first_goal = getattr(args, 'first_goal_return', False)
    if motor_likelihood:
        if args.exploration_rho or decision_policy is not None:
            raise ValueError('Motor command likelihood requires independent tanh-Gaussian exploration')
        validate_motor(vec, layout.term)
    past_obs, past_latent = None, None
    frames = 0
    peak_device_bytes = 0
    steps = round(args.seconds / controller.dt)
    transition_observer = getattr(decision_policy, 'record_transition', None)
    contact_snapshot = getattr(decision_policy, 'contact_snapshot', None)
    resume_tick = 0
    if contact_snapshot is not None and contact_snapshot.saved is not None:
        saved = contact_snapshot.restore(controller, wrist_sensor, decision_policy)
        (angle, goal_code, goal6, anchor, plant, initial_object_position, bias,
         initial_objects, contact_modes, grip) = saved['goal']
        state, obs, active, reset, hold, previous, visual_obs = saved['observation']
        score, final_err, succeeded, dropped = saved['progress']
        frames = saved['frames']
        resume_tick = branch_tick
    for tick in range(resume_tick, steps):
        if args.device.startswith('cuda') and tick % 8 == 0:
            free_bytes, total_bytes = torch.cuda.mem_get_info(args.device)
            peak_device_bytes = max(peak_device_bytes, total_bytes - free_bytes)
        if resume_tick and tick == resume_tick:
            # The saved policy observation has already advanced the wrist queue for this tick.
            restored_state = state_quat_to_rot6d(record.read_state(env, layout))
            restored_obs = env.obs_buf['actor']
            if not torch.equal(restored_state[active], state[active]) or not torch.equal(restored_obs[active], obs[active]):
                raise RuntimeError('Contact snapshot did not restore physics and joint observations')
        elif tracked:
            visual_obs = wrist_sensor.observe(controller, read_wrist, obs, goal_code, reset, active, tick)
        elif keyframes:
            visual_obs = wrist_sensor.observe(controller, read_wrist, state[:, task.sl.oq], state[:, task.sl.or6],
                                               obs, goal_code, reset, active, tick)
        elif hybrid:
            visual_obs = wrist_sensor.observe(controller, read_wrist, state[:, task.sl.or6], obs, goal_code, reset, active, tick)
        elif wrist_sensor is None:
            wrist = read_d405_rgbd_4ch(env, layout, cam, out_hw=(96, 128))
            visual_obs = controller.observe(wrist, obs, goal_code, reset)
            if wrist_feature_check is not None and not wrist_feature_check.finished:
                wrist_feature_check.capture(controller, wrist, obs, goal_code)
        else:
            visual_obs = wrist_sensor.observe(controller, state, obs, goal_code, objects.obj_idx, reset)
        remaining = torch.full_like(angle, (steps - tick) / steps)
        if decision_policy is not None:
            if tick == branch_tick:
                decision_policy.record_branch(state, obs, visual_obs, branch_grip.contacts(), hold, active)
                if contact_snapshot is not None and contact_snapshot.saved is None:
                    saved = dict(goal=(angle, goal_code, goal6, anchor, plant, initial_object_position, bias,
                                       initial_objects, contact_modes, grip),
                                 observation=(state, obs, active, reset, hold, previous, visual_obs),
                                 progress=(score, final_err, succeeded, dropped), frames=frames)
                    contact_snapshot.capture(env_data, controller, wrist_sensor, grip, decision_policy, saved)
            action = decision_policy.act(controller, visual_obs, reset, active, remaining, tick)
        else:
            physical = None
            if privileged_critic:
                # These features are measured before the action, on the same tick
                # as the Actor observation and before any reward is available.
                context = torch.cat((objects.obj_xi, dynamics, previous, critic_contacts.contacts()), dim=-1)
                physical = task.critic_features(state, anchor, goal6, hold, context).asinh()
            if len(rows) == args.rollout_steps:
                # This is an optimizer boundary inside a running episode.
                bootstrap = value(critic, controller, visual_obs, remaining, physical=physical)
                yield rollout_batch(rows, args, bootstrap, active, getattr(controller, 'ppo_log_std', None)), None
                rows = []
            ar_history = ()
            if args.exploration_rho:
                if past_obs is None:
                    past_obs, past_latent = visual_obs, torch.zeros_like(previous)
                ar_history = (past_obs, past_latent, ~reset)
            # Re-evaluate the previous mean under today's weights even on the first
            # tick after a PPO window update. The observed previous latent is fixed.
            if episode_memory:
                mu, memory_start = controller.memory_step(visual_obs, reset)
            else:
                mu = conditional_mean(controller, visual_obs, args.exploration_rho, *ar_history)
            log_std = getattr(controller, 'ppo_log_std', None)
            scale = log_std.exp() if log_std is not None else innovation_scale(args.sigma, args.exploration_rho, ~reset)
            latent = mu + scale * torch.randn_like(mu)
            action = latent.tanh()
            baseline = value(critic, controller, visual_obs, remaining, physical=physical)
            if motor_likelihood:
                motor_event, motor_threshold = sampled_motor_event(layout.term, action)
        rec.clear()
        next_obs, _, done, _ = vec.step(torch.where(active[:, None], action, 0.))
        done = done.reshape(-1).bool()
        post = record.read_state(env, layout)
        if done.any():
            if rec.ids is None or not torch.isin(done.nonzero().flatten(), rec.ids).all():
                raise RuntimeError('Missing physical pre-reset transition')
            post[rec.ids] = rec.rows
        future = state_quat_to_rot6d(post)
        terms, next_hold, completed, error = task.step_reward_terms(
            state, future, anchor, goal6, hold, plant, act_cur=action, act_prev=previous, encoder_bias=bias)
        reached = active & ~done & completed
        fallen = active & done & ~env.reset_time_outs.reshape(-1).bool()
        rate = terms.sum(-1) + getattr(args, 'goal_distance_weight', 0.) * error
        if args.progress_reward:
            drift = (future[:, task.sl.oq] - initial_object_position).norm(dim=-1)
            rate = rate + progress_reward_delta(terms, final_err, error, drift, task.base,
                                                symmetric_rotation=getattr(args, 'symmetric_rotation_progress', False))
            if getattr(args, 'rotation_progress_during_shift', False):
                rate = rate + rotation_progress_during_shift(terms, drift, done)
        reward = integrate_reward(rate, controller.dt, reached, fallen, hit_bonus=args.hit_bonus,
                                  termination_penalty=args.termination_penalty)
        if first_goal:
            reward = first_goal_reward(final_err, error, tick, steps, reached, done, args.hit_bonus)
        grasp_bonus = None
        if grip is not None:
            contact_bonus = grip.step(tick, active & ~done)
            if args.grasp_acquisition:
                grasp_bonus = contact_bonus
                reward = reward + grasp_bonus
        if replay is not None:
            replay.add(visual_obs, action, future, active, done, reached, env.reset_time_outs.reshape(-1).bool(),
                       grasp_bonus=grasp_bonus, reward=reward if followup is not None else None)
        drop = active & env.termination_manager.get_term('cube_fell').reshape(-1).bool()
        if transition_observer is not None:
            transition_observer(state, future, action, reward, active, reached, done, fallen, plant, bias)
        if decision_policy is not None and getattr(decision_policy, 'record_option_steps', False):
            decision_policy.record_step(active, final_err - error, reached, drop, fallen)
        score += torch.where(active, reward, 0.)
        final_err = torch.where(active, error, final_err)
        if decision_policy is not None:
            decision_policy.record(reward, active)
        else:
            extras = ar_history
            if motor_likelihood:
                # The physical reward already contains this signed cost, including its penalty scale.
                cost = controller.dt * terms[:, REW_NAMES.index('action_rate')]
                extras = (motor_event, motor_threshold, cost)
            if episode_memory:
                extras = (memory_start, reset)
            if physical is not None:
                extras = (*extras, physical)
            rows.append((visual_obs, mu, latent, remaining, baseline, reward, active, *extras))
            if args.exploration_rho:
                past_obs, past_latent = visual_obs, latent
        terminal_hit = reached
        if followup is not None:
            first, switch = followup.record(tick, steps, curriculum_mask, active, reached, drop, fallen, error)
            succeeded |= first & reached
            dropped |= first & drop
            ids = switch.nonzero().flatten()
            if ids.numel():
                followup.issue(ids, tick + 1, future, task, goal_renderer, controller, objects, cam_pos, cam_quat,
                               goal, goal_code, goal6, anchor, next_hold, final_err, initial_object_position)
                # A successful switch keeps a physical world active. GAE includes the
                # next target's rewards and bootstraps its visual observation at chunk boundaries.
                terminal_hit = reached & ~switch
        else:
            succeeded |= reached
            dropped |= drop
        frames += int(active.sum())
        active = active & ~done & ~terminal_hit
        obs, state, hold, reset, previous = next_obs['actor'], future, next_hold, done, action
        if not active.any():
            break
        if (tick + 1) % 40 == 0:
            print(f'update={update} physical_step={tick+1}/{steps} active={int(active.sum())}', flush=True)
    if replay is not None:
        changes = followup.replay_changes(goal, goal_code, anchor) if followup is not None else None
        replay.write(goal_changes=changes)
    if wrist_feature_check is not None:
        wrist_feature_check.close_episode()
    by_shape = {}
    if followup is not None:
        final_err = followup.first_error
    for mesh in initial_objects.unique().tolist():
        selected = initial_objects == mesh
        by_shape[mesh] = dict(trials=int(selected.sum()), hits=int(succeeded[selected].sum()),
                              cube_fell=int(dropped[selected].sum()),
                              mean_progress_deg=float((angle-final_err)[selected].rad2deg().mean()))
    stats = dict(update=update, trials=args.worlds, hits=int(succeeded.sum()), cube_fell=int(dropped.sum()),
                 frames=frames, by_shape=by_shape,
                 mean_return=float(score.mean()), mean_progress_deg=float((angle-final_err).rad2deg().mean()))
    if first_goal:
        credit = score + first_goal_potential(angle, 1., args.hit_bonus)
        discrepancy = (credit - args.hit_bonus * succeeded).abs().max().item()
        if not math.isfinite(discrepancy) or discrepancy > 2e-4:
            raise RuntimeError(f'First-goal return disagrees with physical successes by {discrepancy}')
        stats['first_goal_return_max_error'] = discrepancy
    if attempts is not None:
        stats['achieved_goals'] = attempts.summary(succeeded)
    if followup is not None:
        stats['continued_curriculum_goals'] = followup.summary(initial_objects, steps, succeeded, dropped, frames)
    if tracked:
        stats['image_tracked_wrist'] = wrist_sensor.statistics(frames)
    elif hybrid:
        stats['hybrid_wrist'] = wrist_sensor.statistics(frames)
    if peak_device_bytes:
        stats['sampled_device_peak_mib'] = round(peak_device_bytes / 2**20, 1)
    if grip is not None:
        stats['grasp_acquisition'] = grip.summary(initial_objects)
        stats['grasp_acquisition']['reward_applied'] = args.grasp_acquisition
    if contact_modes is not None:
        stats['contact_bounds'] = {
            label: dict(trials=int(mask.sum()), hits=int(succeeded[mask].sum()), cube_fell=int(dropped[mask].sum()))
            for label, mask in [('original', ~contact_modes), ('compiled', contact_modes)]}
    if curriculum is not None:
        stats['training_goals'] = {label: dict(trials=int(mask.sum()), hits=int(succeeded[mask].sum()))
                                   for label, mask in [('full', ~curriculum_mask), ('curriculum', curriculum_mask)]}
        adaptive_slots = curriculum_mask
        if mid_slots is not None:
            stats['hard_shape_mid_goals'] = dict(trials=int(mid_slots.sum()), hits=int(succeeded[mid_slots].sum()),
                                                 cube_fell=int(dropped[mid_slots].sum()))
            adaptive_slots = curriculum_mask & ~mid_slots
        curriculum.update(initial_objects, adaptive_slots, succeeded, axes=axes)
        key = 'next_shape_axis_goal_ceilings_deg' if curriculum.by_axis else 'next_shape_goal_ceilings_deg'
        stats[key] = curriculum.ceiling.tolist()
    if decision_policy is not None:
        if hasattr(decision_policy, 'record_outcomes'):
            decision_policy.record_outcomes(succeeded, dropped)
        yield decision_policy.batch(), stats
    else:
        yield rollout_batch(rows, args, torch.zeros_like(angle), torch.zeros_like(active),
                            getattr(controller, 'ppo_log_std', None)), stats


def improve(args, controller, critic, optimizer, value_optimizer, data, hard_shape_head=None, *, update_actor=True):
    actor = controller.actor
    adv = data['advantage']
    adv_std = adv.std(unbiased=False).clamp_min(1.e-6)
    adv = (adv - adv.mean()) / adv_std
    n = len(adv)
    old_mu, latent = data['mean'], data['latent']
    log_std = getattr(controller, 'ppo_log_std', None)
    old_log_std = data.get('old_log_std')
    sigma_max = getattr(args, 'sigma_max', SIGMA_MAX)
    physical = data.get('critic_physical')
    rho = args.exploration_rho
    projection = getattr(controller, 'exploration_projection', None)
    basis = getattr(controller, 'exploration_finger_basis', None)
    continued = data.get('continued')
    if log_std is not None:
        old_scale = old_log_std.exp()
    else:
        old_scale = args.sigma if projection is not None else innovation_scale(args.sigma, rho, continued)
    finger_scale = data.get('finger_sigma_scale')
    finger_scale_ratio = None if finger_scale is None else finger_scale / data['previous_finger_sigma_scale']
    reversal_sign = data.get('finger_reversal_sign')
    if reversal_sign is not None:
        finger_scale_ratio = reversal_sign if finger_scale_ratio is None else finger_scale_ratio * reversal_sign

    def squared_distance(delta, scale, continuation=None, multiplier=None):
        normalized = delta / scale
        if projection is not None:
            normalized = scale_finger_innovation(normalized, projection, continuation, rho, inverse=True,
                                                 multiplier=multiplier, basis=basis)
        return normalized.square()

    scaled_old = squared_distance(latent - old_mu, old_scale, continued, finger_scale).sum(-1)
    motor_likelihood = 'motor_event' in data
    if motor_likelihood:
        event, threshold = data['motor_event'], data['motor_threshold']
        old_tail = tail_log_prob(old_mu, args.sigma, event, threshold)
        direct = data['direct_credit'] / adv_std

    sequence = data.get('sequence')

    def minibatches(shuffle):
        size = n if sequence is None else len(sequence[0])
        order = (torch.randperm(size, device=adv.device) if shuffle else torch.arange(size, device=adv.device))
        if sequence is None:
            for idx in order.split(args.batch_size):
                yield idx, None
        else:
            _, _, mask, indices = sequence
            for block_ids in order.split(max(1, args.batch_size // MEMORY_BLOCK)):
                yield indices[block_ids][mask[block_ids]], block_ids

    def conditional_batch(idx, block_ids):
        if block_ids is not None:
            observations, initial, mask, _ = sequence
            mu, _ = controller.memory_logits(observations[block_ids], initial[block_ids])
            return mu[mask[block_ids]], args.sigma
        if not rho:
            return controller.action_logits(data['obs'][idx]), log_std.exp() if log_std is not None else args.sigma
        mean = conditional_mean(controller, data['obs'][idx], rho, data['previous_obs'][idx],
                                data['previous_latent'][idx], continued[idx], projection,
                                None if finger_scale_ratio is None else finger_scale_ratio[idx])
        return mean, args.sigma if projection is not None else old_scale[idx]

    trainable = [p for p in actor.parameters() if p.requires_grad]
    if log_std is not None:
        trainable.append(log_std)
    before = [p.detach().clone() for p in trainable]
    actor_batches = 0
    actor_open = update_actor and bool(trainable)
    value_loss = nn.functional.mse_loss if args.value_loss == 'mse' else nn.functional.smooth_l1_loss
    for _ in range(args.epochs):
        for idx, block_ids in minibatches(shuffle=True):
            pred = value(critic, controller, data['obs'][idx], data['times'][idx],
                         physical=None if physical is None else physical[idx])
            vl = value_loss(pred, data['returns'][idx])
            value_optimizer.zero_grad(set_to_none=True)
            vl.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1., error_if_nonfinite=True)
            value_optimizer.step()
            if not actor_open:
                continue
            mu, scale = conditional_batch(idx, block_ids)
            # The same tanh transform in both policies cancels from the PPO ratio.
            continuation = continued[idx] if projection is not None else None
            multiplier = None if finger_scale is None else finger_scale[idx]
            if log_std is not None:
                kl_batch = diagonal_gaussian_kl(old_mu[idx], old_log_std, mu.detach(), log_std.detach()).mean()
            else:
                kl_batch = .5 * squared_distance(mu.detach() - old_mu[idx], scale, continuation, multiplier).sum(-1).mean()
            if not torch.isfinite(kl_batch):
                raise FloatingPointError('Nonfinite PPO KL')
            if kl_batch.item() > args.target_kl:
                actor_open = False
                continue
            new_sq = squared_distance(latent[idx] - mu, scale, continuation, multiplier).sum(-1)
            log_ratio = .5 * (scaled_old[idx] - new_sq)
            if log_std is not None:
                log_ratio = log_ratio + (old_log_std - log_std).sum(-1)
            ratio = log_ratio.clamp(-30, 30).exp()
            if motor_likelihood:
                effective = motor_ratio(ratio, latent[idx], mu, old_mu[idx], scale, event[idx], threshold[idx], old_tail[idx])
                objective = torch.minimum(effective * adv[idx], effective.clamp(1.-args.clip, 1.+args.clip) * adv[idx])
                correction = torch.where((event[idx] != 0).any(-1), (ratio - effective) * direct[idx], 0.)
                policy_loss = -(objective + correction).mean()
            else:
                policy_loss = -torch.minimum(ratio * adv[idx], ratio.clamp(1.-args.clip, 1.+args.clip) * adv[idx]).mean()
            optimizer.zero_grad(set_to_none=True)
            policy_loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
            optimizer.step()
            if log_std is not None:
                with torch.no_grad():
                    log_std.clamp_(math.log(SIGMA_MIN), math.log(sigma_max))
            if hard_shape_head is not None:
                hard_shape_head.restore(optimizer)
            actor_batches += 1
    with torch.no_grad():
        initial_kl = None
        for _ in range(12):
            kl = 0.
            for idx, block_ids in minibatches(shuffle=False):
                mu, scale = conditional_batch(idx, block_ids)
                continuation = continued[idx] if projection is not None else None
                multiplier = None if finger_scale is None else finger_scale[idx]
                if log_std is not None:
                    kl += diagonal_gaussian_kl(old_mu[idx], old_log_std, mu, log_std).sum().item() / n
                else:
                    kl += .5 * squared_distance(mu - old_mu[idx], scale, continuation, multiplier).sum().item()/n
            if initial_kl is None:
                initial_kl = kl
            if not math.isfinite(kl):
                raise FloatingPointError('Nonfinite full-rollout KL')
            if kl <= args.target_kl:
                break
            for param, old in zip(trainable, before, strict=True):
                param.lerp_(old, .5)
            if hard_shape_head is not None:
                hard_shape_head.restore()
        else:
            raise RuntimeError('Failed to meet the on-policy KL bound')
    return_variance = data['returns'].var(unbiased=False).item()
    explained = (1. - data['advantage'].var(unbiased=False).item() / return_variance
                 if return_variance > 1.e-8 else None)
    size = n if sequence is None else len(sequence[0])
    batch_size = args.batch_size if sequence is None else max(1, args.batch_size // MEMORY_BLOCK)
    result = dict(gaussian_kl=kl, proposed_kl=initial_kl, actor_minibatches=actor_batches,
                actor_minibatches_available=args.epochs * math.ceil(size / batch_size),
                pre_update_value_explained_variance=explained, policy_lr=optimizer.param_groups[0]['lr'])
    if motor_likelihood:
        result.update(motor_clipped_channel_fraction=(event != 0).float().mean().item(),
                      motor_constant_channel_fraction=(event == 2).float().mean().item())
    return result


def adaptive_actor_lr(rate, result, full_minibatches, target_kl, lower, upper):
    proposed = result['proposed_kl']
    # Backtracking can leave a small KL even when most actor updates were rejected.
    if result['actor_minibatches'] < full_minibatches or proposed > target_kl:
        return max(lower, rate * .7)
    if proposed < target_kl * .4:
        return min(upper, rate * 1.1)
    return rate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--actor', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reward-config', type=Path, default=DEFAULT_ACTOR.parents[1] / 'args.json')
    p.add_argument('--goal-distance-weight', type=float, default=0.,
                   help='Add this per-second weight for geodesic goal error in radians.')
    p.add_argument('--actor-warmup-updates', type=int, default=0,
                   help='Train only the Critic for this many initial updates.')
    p.add_argument('--policy-lr-bounds', type=float, nargs=2, metavar=('MIN', 'MAX'),
                   help='Use proposed KL and actor minibatch counts to adapt the learning rate within these bounds.')
    p.add_argument('--progress-reward', action='store_true',
                   help='Remove distant static living/alignment rates and retain more negative angular progress.')
    p.add_argument('--symmetric-rotation-progress', action='store_true',
                   help='With --progress-reward, replace the angular term with signed net SO(3) progress.')
    p.add_argument('--rotation-progress-during-shift', action='store_true',
                   help='Restore forward rotation reward during moderate nonterminal object translation.')
    p.add_argument('--first-goal-return', action='store_true',
                   help='Optimize the undiscounted first physical hit by the deadline, with angular potential shaping.')
    p.add_argument('--device', choices=('cuda:0','cpu'), default='cuda:0')
    p.add_argument('--seed', type=int, default=819731)
    p.add_argument('--worlds', type=int, default=96)
    p.add_argument('--seconds', type=float, default=8.)
    p.add_argument('--min-goal-deg', type=float, default=25.)
    p.add_argument('--max-goal-deg', type=float, default=180.)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--wrist-sensor', type=Path,
                   help='Optional training-only optical error replay. Targets still use real rendered RGB-D.')
    p.add_argument('--hybrid-wrist', action='store_true',
                   help='Fit position from each real wrist RGB-D frame and use replayed capture rotation/validity during training.')
    p.add_argument('--hybrid-wrist-stride', type=int,
                   help='Enable hybrid training and refresh the measured position residual every N control ticks.')
    p.add_argument('--image-tracked-wrist', action='store_true',
                   help='Estimate wrist pose from consecutive rendered RGB-D frames during training.')
    p.add_argument('--verify-wrist-feature-reuse', action='store_true',
                   help='Enable same-capture feature reuse after bitwise real-image and missed-frame checks on this device.')
    p.add_argument('--updates', type=int, default=100)
    p.add_argument('--shape-residual', action='store_true')
    p.add_argument('--early-shape', action='store_true',
                   help='Condition the first hidden layer on geometry selected by the optical object class.')
    p.add_argument('--grasp-acquisition', action='store_true',
                   help='Give a one-time early bonus for sustained physical contact between the object and distinct fingers.')
    p.add_argument('--measure-grasp-acquisition', action='store_true',
                   help='Measure the same contact milestones in a control run without adding their reward.')
    p.add_argument('--goal-curriculum', action='store_true',
                   help='Train half of each shape on angle ranges adjusted to its own recent success.')
    p.add_argument('--continue-curriculum-goal', action='store_true',
                   help='After one successful curriculum goal, spend the remaining episode on a fresh 25–180° target')
    p.add_argument('--axis-goal-curriculum', action='store_true',
                   help='Track each object and signed dominant target axis separately in the curriculum.')
    p.add_argument('--achieved-goal-bank', type=Path,
                   help='Sample axes for eligible 25–45 degree curriculum image targets from this historical pose bank')
    p.add_argument('--near-goal-curriculum', action='store_true',
                   help='Let the curriculum half move down to 18–28 degrees for struggling shapes.')
    p.add_argument('--hard-shape-mix', action='store_true',
                   help='Use half the training slots for all 24 shapes and half for shapes 6,17,18,19,22, balancing both goal ranges.')
    p.add_argument('--hard-shape-mid-goals', action='store_true',
                   help='Train three quarters of difficult objects’ curriculum slots on random 45–105 degree goals.')
    p.add_argument('--hard-shape-head-only', action='store_true',
                   help='Within the weighted batch, update only the five difficult visual classes in the existing actor head.')
    p.add_argument('--mix-compiled-obb', action='store_true',
                   help='Balance original and compiled-mesh collision bounds within each shape during training.')
    p.add_argument('--rollout-steps', type=int, default=64)
    p.add_argument('--group-rollouts', type=int, choices=(1, 2, 4), default=1,
                   help='Sample independent PPO action sequences from the same reset before each update.')
    p.add_argument('--group-branch-tick', type=int, default=0,
                   help='Repeat a common exploratory prefix before branching into independent PPO action sequences.')
    p.add_argument('--group-branch-snapshot', action='store_true',
                   help='Restore a single physical and optical prefix before each independent PPO continuation.')
    p.add_argument('--group-terminal-outcome-credit', type=float, default=0.,
                   help='Add this bonus for a true hit and subtract it for a true drop in an exact contact branch.')
    p.add_argument('--directional-action-head', action='store_true',
                   help='Train an additive action correction gated by the signed visual rotation axis.')
    p.add_argument('--waypoint-action-mixture', action='store_true',
                   help='Learn to blend the full visual goal and a shorter visual waypoint in the action policy.')
    p.add_argument('--motion-feedback', action='store_true',
                   help='Learn bounded joint feedback from signed visual rotation and object motion.')
    p.add_argument('--motion-feedback-only', action='store_true',
                   help='Freeze the source policy and train only the wrist-motion feedback weights.')
    p.add_argument('--goal-motion-history', action='store_true',
                   help='Use causal visual rotation and progress features from longer observation windows.')
    p.add_argument('--reset-encoder-bias', action='store_true',
                   help='Calibrate actor joint histories from the checkpoint neutral reset command.')
    p.add_argument('--visual-contact-geometry', type=Path,
                   help='Hand and object geometry for optical-proprioceptive finger proximity features.')
    p.add_argument('--visual-distance-correction', action='store_true',
                   help='Freeze the source policy and train a correction that vanishes at zero finger gaps.')
    p.add_argument('--visual-motor-tracking', action='store_true',
                   help='Condition the visual contact correction on causal per-finger motor tracking.')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=1024)
    p.add_argument('--sigma', type=float, default=.25)
    p.add_argument('--learn-sigma', action='store_true',
                   help='Learn a bounded diagonal exploration scale per motor during full-episode PPO.')
    p.add_argument('--log-std-lr', type=float, default=2.e-4)
    p.add_argument('--motor-command-likelihood', action='store_true',
                   help='Use executed motor command probabilities for PPO and retain raw action-change cost credit.')
    p.add_argument('--exploration-rho', type=float, default=0.,
                   help='Per-tick correlation of pre-tanh exploration. Sigma is the stationary standard deviation.')
    p.add_argument('--finger-correlated-exploration', action='store_true',
                   help='Apply temporal exploration only to coordinated finger modes in snapshot PPO.')
    p.add_argument('--finger-reversal-ticks', type=int, default=0,
                   help='Reverse coordinated exploration after each interval while preserving variance.')
    p.add_argument('--finger-branch-scales', nargs='+', type=float,
                   help='Projected Gaussian standard-deviation multipliers after an exact contact branch.')
    p.add_argument('--finger-contact-exploration', action='store_true',
                   help='Redistribute exploration across finger axes using visual and motor support cues.')
    p.add_argument('--lr', type=float, default=2.e-5)
    p.add_argument('--value-lr', type=float, default=6.e-4)
    p.add_argument('--value-loss', choices=('huber', 'mse'), default='huber',
                   help='Regression loss for the critic on the physical PPO return target')
    p.add_argument('--privileged-critic', action='store_true',
                   help='Use simulator state and contacts only in the PPO Critic.')
    p.add_argument('--episode-memory', choices=MEMORY_MODES,
                   help='Train the streaming visual GRU with carried or tick-local hidden state.')
    p.add_argument('--critic-init', type=Path, help='Initialize only the Critic from an earlier PPO checkpoint.')
    p.add_argument('--audit-critics', type=Path, nargs=2, metavar=('VISUAL_STATE', 'PHYSICAL_STATE'),
                   help='Score both saved Critics against the same held-out full returns, without training.')
    p.add_argument('--gamma', type=float, default=.99)
    p.add_argument('--gae-lambda', type=float, default=.97)
    p.add_argument('--target-kl', type=float, default=.045)
    p.add_argument('--clip', type=float, default=.18)
    p.add_argument('--hit-bonus', type=float, default=PPO_HIT_BONUS)
    p.add_argument('--termination-penalty', type=float, default=PPO_TERMINATION_PENALTY)
    p.add_argument('--save-every', type=int, default=5)
    p.add_argument('--replay-slots', type=int, default=16,
                   help='Keep this many recent physical episode batches for world-model updates (0 disables).')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--fork-training-state', type=Path,
                   help='Start a separate training variant with the full PPO state and physical seed schedule of this parent.')
    args = p.parse_args()
    if args.learn_sigma and (
            not SIGMA_MIN <= args.sigma <= SIGMA_MAX or not math.isfinite(args.log_std_lr) or args.log_std_lr <= 0.
            or args.rollout_steps < round(args.seconds / .05) or args.exploration_rho
            or args.group_rollouts != 1 or args.motor_command_likelihood or args.episode_memory
            or args.hard_shape_head_only or args.motion_feedback_only or args.visual_distance_correction
            or args.fork_training_state or args.audit_critics):
        p.error('Learned sigma requires bounded initialization, full-episode independent Gaussian PPO and full Actor updates')
    if args.episode_memory is not None:
        if (args.rollout_steps < round(args.seconds / .05) or args.group_rollouts != 1
                or args.exploration_rho or args.motor_command_likelihood or args.continue_curriculum_goal
                or args.hard_shape_head_only or args.motion_feedback_only or args.visual_distance_correction
                or args.fork_training_state or args.audit_critics):
            p.error('Episode memory requires fixed-policy full episodes, independent Gaussian exploration, and full Actor updates')
    if args.critic_init and (args.fork_training_state or args.audit_critics):
        p.error('Cannot combine Critic-only initialization with a training-state fork or audit')
    if args.audit_critics:
        if (not args.privileged_critic or args.resume or args.fork_training_state or args.replay_slots
                or args.goal_curriculum or args.group_rollouts != 1 or args.seconds != 8.
                or args.rollout_steps < 160 or args.gae_lambda != 1.):
            p.error('Critic audit needs --privileged-critic, a full 160-tick rollout, --gae-lambda 1 and no replay or curriculum')
    args.motion_feedback = args.motion_feedback or args.motion_feedback_only
    if args.early_shape and (not args.shape_residual or args.hard_shape_head_only or args.motion_feedback_only
                             or args.visual_distance_correction):
        p.error('Early geometry requires full shape-residual Actor training')
    if args.goal_motion_history and (not args.shape_residual or args.hard_shape_head_only or args.motion_feedback_only):
        p.error('Visual goal motion history requires full shape-residual PPO training')
    if args.visual_contact_geometry and (not args.shape_residual or args.hard_shape_head_only or args.motion_feedback_only):
        p.error('Visual geometric proximity requires full shape-residual PPO training')
    if args.visual_distance_correction and (args.visual_contact_geometry is None or args.fork_training_state is not None):
        p.error('Visual distance correction requires a geometry archive and a fresh optimizer')
    if args.visual_motor_tracking and not args.visual_distance_correction:
        p.error('Visual motor tracking requires the visual distance correction')
    if args.directional_action_head and (not args.shape_residual or args.hard_shape_head_only):
        p.error('The directional action head requires full shape-residual policy training')
    if args.waypoint_action_mixture and (not args.shape_residual or args.hard_shape_head_only):
        p.error('The waypoint action mixture requires full shape-residual policy training')
    if args.motion_feedback and (not args.shape_residual or args.hard_shape_head_only):
        p.error('Motion feedback requires full shape-residual policy training')
    if args.motion_feedback_only and args.fork_training_state is not None:
        p.error('Feedback-only training starts from an actor with a new optimizer')
    if args.symmetric_rotation_progress and (not args.progress_reward or args.rotation_progress_during_shift):
        p.error('--symmetric-rotation-progress requires --progress-reward and replaces --rotation-progress-during-shift')
    if not math.isfinite(args.goal_distance_weight) or args.goal_distance_weight > 0. or (
            args.goal_distance_weight and args.first_goal_return):
        p.error('Goal distance requires a finite nonpositive weight and a dense task reward')
    if args.actor_warmup_updates < 0:
        p.error('Actor warmup must be nonnegative')
    if args.policy_lr_bounds is not None:
        lower, upper = args.policy_lr_bounds
        if not (math.isfinite(lower) and math.isfinite(upper) and 0. < lower <= args.lr <= upper):
            p.error('Policy rate bounds must be finite and contain the initial learning rate')
    if args.rotation_progress_during_shift and not args.progress_reward:
        p.error('--rotation-progress-during-shift requires --progress-reward')
    if args.first_goal_return:
        if args.progress_reward or args.grasp_acquisition or args.continue_curriculum_goal or args.motor_command_likelihood:
            p.error('--first-goal-return requires the single-target objective without auxiliary reward terms or raw action cost credit')
        args.gamma = 1.
    if args.motor_command_likelihood and args.exploration_rho:
        p.error('--motor-command-likelihood requires --exploration-rho 0')
    if args.hybrid_wrist_stride is not None:
        if args.hybrid_wrist_stride < 1:
            p.error('--hybrid-wrist-stride must be positive')
        args.hybrid_wrist = True
    else:
        args.hybrid_wrist_stride = 1
    if (min(args.epochs,args.rollout_steps,args.batch_size,args.worlds,args.workers,args.updates,args.save_every)<1
            or args.seconds < .05 or not 0 < args.min_goal_deg <= args.max_goal_deg <= 180.
            or min(args.lr,args.value_lr,args.sigma,args.target_kl) <= 0.
            or not (0 < args.gamma <= 1 and 0 <= args.gae_lambda <= 1 and 0 < args.clip < 1
                    and -1 < args.exploration_rho < 1)):
        p.error('Invalid PPO dimensions, angle distribution or hyperparameters')
    if args.image_tracked_wrist and (args.wrist_sensor is not None or args.hybrid_wrist):
        p.error('--image-tracked-wrist is incompatible with --wrist-sensor, --hybrid-wrist and --hybrid-wrist-stride')
    if args.hybrid_wrist and args.wrist_sensor is None:
        p.error('--hybrid-wrist requires --wrist-sensor')
    if args.replay_slots < 0:
        p.error('Replay slots must be nonnegative')
    if args.group_branch_tick < 0 or (args.group_branch_tick and
                                     (args.group_rollouts == 1 or args.group_branch_tick >= round(args.seconds / .05))):
        p.error('A grouped branch requires multiple rollouts and a branch tick inside the control horizon')
    if args.group_branch_snapshot and not args.group_branch_tick:
        p.error('--group-branch-snapshot requires a positive --group-branch-tick')
    if (not math.isfinite(args.group_terminal_outcome_credit) or args.group_terminal_outcome_credit < 0.
            or (args.group_terminal_outcome_credit and not args.group_branch_snapshot)):
        p.error('Extra group outcome credit must be nonnegative and use restored contact snapshots')
    if args.finger_correlated_exploration and (not args.group_branch_snapshot or not 0. < args.exploration_rho < 1.):
        p.error('Finger-correlated exploration requires snapshot-grouped PPO and positive --exploration-rho')
    if args.finger_reversal_ticks < 0 or (args.finger_reversal_ticks and not args.finger_correlated_exploration):
        p.error('Finger reversals require coordinated Gaussian exploration and a positive tick interval')
    if args.finger_branch_scales and (not args.finger_correlated_exploration
            or len(args.finger_branch_scales) != args.group_rollouts
            or any(not math.isfinite(s) or s <= 0. for s in args.finger_branch_scales)):
        p.error('Branch scales require finger-correlated exploration and one positive multiplier per continuation')
    if args.finger_contact_exploration and (not args.finger_correlated_exploration or not args.visual_motor_tracking
                                           or args.group_rollouts != 4 or args.finger_branch_scales
                                           or args.finger_reversal_ticks):
        p.error('Contact exploration requires four coordinated branches with visual motor tracking')
    if args.group_rollouts > 1:
        if (not args.shape_residual or args.goal_curriculum or args.hard_shape_mix or args.motor_command_likelihood
                or args.privileged_critic
                or (args.exploration_rho and not args.finger_correlated_exploration)):
            p.error('Grouped PPO requires full-angle shape training and a supported exploration sampler')
        args.replay_slots = 0
    if args.privileged_critic and args.fork_training_state is not None:
        p.error('Start the physical Critic from a fresh value optimizer with --actor')
    if args.near_goal_curriculum and not args.goal_curriculum:
        p.error('--near-goal-curriculum requires --goal-curriculum')
    if args.hard_shape_mix and not args.goal_curriculum:
        p.error('--hard-shape-mix requires --goal-curriculum')
    mid_lower, mid_upper = HARD_SHAPE_MID_RANGE_DEG
    if args.hard_shape_mid_goals and (not args.goal_curriculum
                                      or args.min_goal_deg > mid_lower or args.max_goal_deg < mid_upper):
        p.error('--hard-shape-mid-goals requires --goal-curriculum and angle bounds including 45–105 degrees')
    if args.hard_shape_head_only and not args.hard_shape_mix:
        p.error('--hard-shape-head-only requires --hard-shape-mix')
    if args.continue_curriculum_goal and not args.goal_curriculum:
        p.error('--continue-curriculum-goal requires --goal-curriculum')
    if args.axis_goal_curriculum and not args.goal_curriculum:
        p.error('--axis-goal-curriculum requires --goal-curriculum')
    if args.achieved_goal_bank is not None and not args.goal_curriculum:
        p.error('--achieved-goal-bank requires --goal-curriculum')
    if args.device.startswith('cuda') and torch.cuda.device_count() != 1:
        p.error('Expose exactly one GPU')
    args.out.mkdir(exist_ok=args.resume, parents=True)
    cfg = {k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ('resume','updates','save_every')}
    if args.episode_memory is None:
        cfg.pop('episode_memory')
    if args.critic_init is None:
        cfg.pop('critic_init')
    else:
        with args.critic_init.open('rb') as handle:
            cfg['critic_init_sha256'] = hashlib.file_digest(handle, 'sha256').hexdigest()
    audit_paths = cfg.pop('audit_critics')
    if audit_paths:
        cfg['audit_critics'] = [str(path.resolve()) for path in audit_paths]
    if not args.first_goal_return:
        cfg.pop('first_goal_return')
    if not args.symmetric_rotation_progress:
        cfg.pop('symmetric_rotation_progress')
    if not args.motor_command_likelihood:
        cfg.pop('motor_command_likelihood')
    achieved_goal_bank = None
    if args.achieved_goal_bank is None:
        cfg.pop('achieved_goal_bank')
    else:
        from s9_achieved_goal import AchievedGoalBank
        achieved_goal_bank = AchievedGoalBank(args.achieved_goal_bank)
        cfg['achieved_goal_bank_sha256'] = achieved_goal_bank.sha256
    if args.image_tracked_wrist:
        from s9_image_tracked_wrist import CONFIG
        cfg['image_tracked_wrist_config'] = dict(CONFIG)
    else:
        cfg.pop('image_tracked_wrist')
    if not args.hybrid_wrist:
        cfg.pop('hybrid_wrist')
    if args.hybrid_wrist_stride == 1:
        cfg.pop('hybrid_wrist_stride')
    cfg.pop('replay_slots')
    if args.group_rollouts == 1:
        cfg.pop('group_rollouts')
    if not args.group_branch_tick:
        cfg.pop('group_branch_tick')
    if not args.group_branch_snapshot:
        cfg.pop('group_branch_snapshot')
    if not args.group_terminal_outcome_credit:
        cfg.pop('group_terminal_outcome_credit')
    if not args.directional_action_head:
        cfg.pop('directional_action_head')
    if not args.waypoint_action_mixture:
        cfg.pop('waypoint_action_mixture')
    if not args.motion_feedback:
        cfg.pop('motion_feedback')
    if not args.early_shape:
        cfg.pop('early_shape')
    if not args.motion_feedback_only:
        cfg.pop('motion_feedback_only')
    if not args.goal_motion_history:
        cfg.pop('goal_motion_history')
    if not args.reset_encoder_bias:
        cfg.pop('reset_encoder_bias')
    geometry = None
    if args.visual_contact_geometry is None:
        cfg.pop('visual_contact_geometry')
    else:
        cfg['visual_contact_geometry_sha256'] = hashlib.sha256(args.visual_contact_geometry.read_bytes()).hexdigest()
        geometry = torch.load(args.visual_contact_geometry, map_location='cpu', weights_only=True)
    if not args.visual_distance_correction:
        cfg.pop('visual_distance_correction')
    if not args.visual_motor_tracking:
        cfg.pop('visual_motor_tracking')
    if not args.finger_correlated_exploration:
        cfg.pop('finger_correlated_exploration')
    if not args.finger_reversal_ticks:
        cfg.pop('finger_reversal_ticks')
    if not args.finger_branch_scales:
        cfg.pop('finger_branch_scales')
    if not args.finger_contact_exploration:
        cfg.pop('finger_contact_exploration')
    cfg.pop('measure_grasp_acquisition')
    if not args.continue_curriculum_goal:
        cfg.pop('continue_curriculum_goal')
    if args.value_loss == 'huber':
        cfg.pop('value_loss')  # Historical optimizer checkpoints used the unit-width Huber loss.
    if not args.privileged_critic:
        cfg.pop('privileged_critic')
    if not args.goal_distance_weight:
        cfg.pop('goal_distance_weight')
    if not args.actor_warmup_updates:
        cfg.pop('actor_warmup_updates')
    if args.policy_lr_bounds is None:
        cfg.pop('policy_lr_bounds')
    if not args.learn_sigma:
        cfg.pop('learn_sigma')
        cfg.pop('log_std_lr')
    if args.grasp_acquisition:
        from s9_grasp_acquisition import GRASP_REWARD
        cfg['grasp_reward_parameters'] = GRASP_REWARD.copy()
    else:
        cfg.pop('grasp_acquisition')
    # A verified runtime optimization can be enabled on an existing optimizer checkpoint.
    cfg.pop('verify_wrist_feature_reuse')
    if not args.near_goal_curriculum:
        cfg.pop('near_goal_curriculum')
    if not args.hard_shape_mix:
        cfg.pop('hard_shape_mix')
    if not args.hard_shape_mid_goals:
        cfg.pop('hard_shape_mid_goals')
    if not args.hard_shape_head_only:
        cfg.pop('hard_shape_head_only')
    if not args.axis_goal_curriculum:
        cfg.pop('axis_goal_curriculum')
    if args.progress_reward:
        cfg['progress_reward_parameters'] = PROGRESS_REWARD.copy()
    else:
        cfg.pop('progress_reward')
    if args.rotation_progress_during_shift:
        cfg['rotation_progress_during_shift'] = ROTATION_PROGRESS_DURING_SHIFT.copy()
    else:
        cfg.pop('rotation_progress_during_shift')
    if args.wrist_sensor is None:
        cfg.pop('wrist_sensor')
    else:
        with args.wrist_sensor.open('rb') as handle:
            cfg['wrist_sensor_sha256'] = hashlib.file_digest(handle, 'sha256').hexdigest()
    if not args.goal_curriculum:
        cfg.pop('goal_curriculum')
    elif args.min_goal_deg >= min(45., args.max_goal_deg):
        p.error('The curriculum needs a minimum goal below its initial 45 degree ceiling')
    if not args.mix_compiled_obb:
        # The original training-state format predates the optional contact experiment.
        cfg.pop('mix_compiled_obb')
    if args.exploration_rho == 0.:
        cfg.pop('exploration_rho')
    parent = load_training_fork(args.fork_training_state, cfg) if args.fork_training_state else None
    if parent is None:
        cfg.pop('fork_training_state')
    schedule_offset = cfg.get('fork_parent_update', 0)
    seed_all(args.seed)
    wp.set_device(args.device)
    with ExitStack() as stack:
        lock = stack.enter_context((args.out/'.trainer.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.device.startswith('cuda'):
            stack.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream(args.device))))
        controller = S9RGBDActor(args.actor, device=args.device, workers=args.workers, shape_residual=args.shape_residual,
                                 reuse_wrist_features=False, directional_action_head=args.directional_action_head,
                                 waypoint_action_mixture=args.waypoint_action_mixture, motion_feedback=args.motion_feedback,
                                 goal_motion_history=args.goal_motion_history, reset_encoder_bias=args.reset_encoder_bias,
                                 contact_geometry=geometry, visual_distance_correction=args.visual_distance_correction,
                                 visual_motor_tracking=args.visual_motor_tracking, episode_memory=args.episode_memory)
        if getattr(controller.actor, 'episode_memory', None) is not None and args.episode_memory is None:
            p.error('Specify --episode-memory to train a recurrent checkpoint')
        if args.episode_memory is not None:
            controller.actor.episode_memory.train()
        stack.callback(controller.close)
        if args.finger_correlated_exploration:
            controller.exploration_projection = finger_projection(controller.joint_names, args.device)
        if args.finger_contact_exploration:
            controller.exploration_finger_basis = orthogonal_finger_basis(controller.joint_names, args.device)
        if controller.feedback_head is not None:
            p.error('Use train_s9_feedback_pgpe.py for an optical feedback PGPE policy')
        if controller.synergy_head is not None:
            p.error('Use train_s9_synergy_ppo.py when continuing a persistent finger synergy policy')
        actor = controller.actor
        if args.early_shape:
            from multiobj.s9_shape_residual import fixed24_geometry

            # A zero-initialized layer leaves the starting policy intact. Its
            # default Linear initialization must also leave the training RNG intact.
            with torch.random.fork_rng(devices=[]):
                actor.enable_early_shape(fixed24_geometry())
        actor_parameters = actor.parameters()
        if args.motion_feedback_only:
            actor.requires_grad_(False)
            actor.motion_weight.requires_grad_(True)
            actor.motion_shape_weight.requires_grad_(True)
            actor_parameters = (actor.motion_weight, actor.motion_shape_weight)
        elif args.visual_distance_correction:
            actor.requires_grad_(False)
            hidden, _, output = actor.visual_contact_head
            hidden.requires_grad_(True)
            output.weight.requires_grad_(True)
            actor_parameters = (*hidden.parameters(), output.weight)
        critic = make_critic(actor.obs_dim, args.device)
        optimizer = torch.optim.Adam(actor_parameters, lr=args.lr)
        log_std = None
        if args.learn_sigma:
            log_std = nn.Parameter(torch.full((len(controller.joint_names),), math.log(args.sigma), device=args.device))
            controller.ppo_log_std = log_std
            optimizer.add_param_group(dict(params=[log_std], lr=args.log_std_lr))
            thumb = torch.tensor(['_thumb_' in name for name in controller.joint_names])
        vf_optimizer = torch.optim.Adam(critic.parameters(), lr=args.value_lr)
        first = 1
        curriculum = (ShapeGoalCurriculum(args.max_goal_deg, allow_nearer=args.near_goal_curriculum,
                                          by_axis=args.axis_goal_curriculum) if args.goal_curriculum else None)
        state_path = args.out / 'training_state.pt'
        ck = None
        if args.resume and state_path.is_file():
            ck = torch.load(state_path, map_location='cpu', weights_only=True)
            if ck['config'] != cfg:
                raise ValueError('Resume configuration does not match this run')
            if ck['update'] > args.updates and not (args.out/f'actor_{args.updates:05d}.pt').is_file():
                raise ValueError('Cannot reconstruct an absent historical actor from a newer optimizer checkpoint')
            first = ck['update'] + 1
        elif args.resume:
            check_initial_resume(args.out, cfg)
        initial_state = ck if ck is not None else parent
        if initial_state is not None:
            actor.load_state_dict(initial_state['actor'])
            if log_std is not None:
                with torch.no_grad():
                    log_std.copy_(initial_state['exploration_log_std'])
            critic.load_state_dict(initial_state['critic'])
            optimizer.load_state_dict(initial_state['optimizer'])
            vf_optimizer.load_state_dict(initial_state['value_optimizer'])
            if curriculum is not None:
                curriculum.load_state_dict(initial_state['curriculum'])
        elif args.critic_init is not None:
            value_state = torch.load(args.critic_init, map_location='cpu', weights_only=True)
            value_config = value_state['config']
            if (Path(value_config['actor']) != args.actor.resolve()
                    or value_config.get('privileged_critic', False) != args.privileged_critic):
                raise ValueError('The initial Critic must use the matching Actor source and input mode')
            critic.load_state_dict(value_state['critic'])

        def commit(update, package, stats, numbered):
            state = dict(update=update, config=cfg, actor=package['state_dict'], critic=critic.state_dict(),
                         optimizer=optimizer.state_dict(), value_optimizer=vf_optimizer.state_dict(),
                         curriculum=curriculum.state_dict() if curriculum is not None else None,
                         export={k: v for k, v in package.items() if k != 'state_dict'},
                         stats=stats, numbered=numbered)
            if log_std is not None:
                state['exploration_log_std'] = log_std.detach()
            save_atomic(state, state_path)
            return state

        if args.resume:
            orphan = legacy_publication(args.out, first, cfg)
            if orphan is not None:
                if log_std is not None:
                    raise ValueError('The published deterministic Actor cannot recover missing PPO exploration state')
                # The old writer saved an immutable actor but its newer optimizer and
                # value state never reached disk. Preserve the published actor exactly.
                actor.load_state_dict(orphan['state_dict'])
                optimizer.state.clear()
                recovery = dict(preserved_snapshot=first, last_optimizer_checkpoint=first-1,
                                actor_optimizer='reinitialized', value_and_curriculum='last available state')
                write_configuration(args.out/'legacy_recovery.json', recovery)
                ck = commit(first, orphan, None, True)
                first += 1
            if ck is not None and 'export' in ck:
                if ck['update'] == args.updates:
                    ck['numbered'] = True
                publish(args.out, ck, recovering=True)
                if first > args.updates:
                    return
        if ck is None:
            write_configuration(args.out/'configuration.json', dict(training=cfg))
        hard_shape_head = None
        if args.hard_shape_head_only:
            from s9_hard_shape_head import HardShapeHeadOnly
            hard_shape_head = HardShapeHeadOnly(actor, optimizer)
        sim = eval_env_args(dict(img_hw=(96,128), vis_readout_kind=FIXED24_KIND),args.worlds,args.seconds,args.seed)
        sim.fixed24_mix_compiled_obb = args.mix_compiled_obb
        folder = args.out / 'simulation'
        wrist_sensor = None
        if args.wrist_sensor is not None:
            from s9_replay_sensor import ReplayWristSensor
            wrist_sensor = ReplayWristSensor.load(args.wrist_sensor, device=args.device, seed=args.seed)
        if args.hybrid_wrist_stride > 1:
            from s9_keyframe_wrist import KeyframeWristSensor
            wrist_sensor = KeyframeWristSensor(wrist_sensor, args.hybrid_wrist_stride)
        elif args.hybrid_wrist:
            from s9_hybrid_wrist import HybridWristSensor
            wrist_sensor = HybridWristSensor(wrist_sensor)
        elif args.image_tracked_wrist:
            from s9_image_tracked_wrist import TrackedWristSensor
            wrist_sensor = TrackedWristSensor()
        enable_camera = args.wrist_sensor is None or args.hybrid_wrist
        env_data = build_multiobj_rgb_env(sim, folder, stack, device=args.device, enable_camera=enable_camera)
        env, _, layout = env_data[:3]
        if not math.isclose(env.step_dt, controller.dt) or tuple(env.scene['robot'].joint_names[j] for j in layout.term.target_ids) != controller.joint_names:
            raise ValueError('Visual checkpoint does not match the physical joint/control contract')
        renderer = OpenPalmGoalEnv(sim, folder, stack, batch_worlds=min(64,args.worlds), device=args.device, split='train')
        source = torch.load(args.actor, map_location='cpu', weights_only=True)
        source.update(controller.optics.vision.checkpoint_config(args.out/'actor.pt'))
        settings = json.loads(args.reward_config.read_text())
        rewards = {k:settings[k] for k,param in inspect.signature(SO3Task).parameters.items()
                   if param.kind == inspect.Parameter.KEYWORD_ONLY}
        default_q = env.scene['robot'].data.default_joint_pos[0,layout.term.target_ids]
        source.update(q_default=default_q.detach().cpu().clone(), optical_delay_steps=controller.delay)
        task = SO3RGBTask(SO3Task(layout.nj, default_q, layout.base_p[0], layout.base_q[0], controller.dt, **rewards))
        if not math.isclose(task.base.goal_tol_rad, .25) or task.base.hold_steps != 2:
            raise ValueError('Reward must use the existing physical goal criterion')
        write_configuration(args.out/'configuration.json',
                            dict(training=cfg, qr_reward=rewards, physics_replay_slots=args.replay_slots))
        if args.audit_critics:
            audit_critics(args, controller, env_data, renderer, task, wrist_sensor, sim)
            return
        if args.resume and ck is not None and 'export' not in ck and ck['update'] == args.updates:
            source.update(controller.actor_checkpoint_config(), physical_ppo=dict(update=ck['update'], config=cfg))
            publish(args.out, commit(ck['update'], source, None, True), recovering=True)
            return
        wrist_feature_check = None
        if args.verify_wrist_feature_reuse:
            if wrist_sensor is None:
                from check_s9_wrist_features import TrainingWristFeatureCheck
                wrist_feature_check = TrainingWristFeatureCheck(args.out, first)
            else:
                if args.image_tracked_wrist:
                    reason = 'Same-capture feature reuse verification applies only to full optical readout'
                elif args.hybrid_wrist:
                    reason = 'Using the hybrid wrist center fit'
                else:
                    reason = 'Training uses replayed wrist observations'
                write_configuration(args.out/'wrist_feature_reuse.json',
                                    dict(enabled=False, update=first, reason=reason))
        for update in range(first,args.updates+1):
            chunks = []
            initial_sigma = log_std.detach().exp().cpu().tolist() if log_std is not None else None
            started = time.perf_counter()
            if args.device.startswith('cuda'):
                torch.cuda.reset_peak_memory_stats(args.device)
            physical_update = schedule_offset + update
            if args.group_rollouts > 1:
                from s9_group_ppo import collect_group
                batches = (collect_group(args, collect, controller, critic, env_data, renderer, task, physical_update,
                                         wrist_sensor, sim, value),)
            else:
                batches = collect(args, controller, critic, env_data, renderer, task, physical_update, curriculum,
                                  wrist_sensor, sim, wrist_feature_check, achieved_goal_bank=achieved_goal_bank)
            actor_enabled = update > args.actor_warmup_updates
            for data, episode in batches:
                result = improve(args,controller,critic,optimizer,vf_optimizer,data,hard_shape_head,
                                 update_actor=actor_enabled)
                chunks.append(result)
                mean_group = optimizer.param_groups[0]
                if actor_enabled:
                    if args.policy_lr_bounds is not None:
                        mean_group['lr'] = adaptive_actor_lr(
                            mean_group['lr'], result, result['actor_minibatches_available'],
                            args.target_kl, *args.policy_lr_bounds)
                    elif result['proposed_kl'] > args.target_kl*1.5:
                        mean_group['lr'] = max(args.lr*.05, mean_group['lr']*.7)
                    elif result['gaussian_kl'] < args.target_kl*.4:
                        mean_group['lr'] = min(args.lr, mean_group['lr']*1.1)
                if episode is not None:
                    stats = episode
            if schedule_offset:
                stats.update(update=update, physical_schedule_update=physical_update)
            physical_frames = stats.get('paired_rollouts', {}).get('branch', {}).get('physical_ticks', stats['frames'])
            stats.update(chunks=chunks, gaussian_kl=max(r['gaussian_kl'] for r in chunks),
                         active_training_frames_per_second=physical_frames/(time.perf_counter()-started),
                         actor_minibatches=sum(r['actor_minibatches'] for r in chunks),
                         policy_lr=optimizer.param_groups[0]['lr'])
            if args.device.startswith('cuda'):
                stats['torch_reserved_peak_mib'] = round(torch.cuda.max_memory_reserved(args.device) / 2**20, 1)
            if log_std is not None:
                sigma = log_std.detach().exp().cpu()
                stats['exploration_sigma'] = dict(joint_names=list(controller.joint_names),
                                                  rollout=initial_sigma, updated=sigma.tolist(),
                                                  quantiles=sigma.quantile(torch.tensor([0., .1, .5, .9, 1.])).tolist(),
                                                  thumb_mean=float(sigma[thumb].mean()),
                                                  other_mean=float(sigma[~thumb].mean()))
            if args.early_shape:
                stats['early_shape_weight_norm'] = float(actor.early_shape.weight.detach().norm())
                hard_shapes = [row for shape, row in stats['by_shape'].items() if shape in HARD_SHAPE_IDS]
                hard_trials = sum(row['trials'] for row in hard_shapes)
                stats['hard_mean_progress_deg'] = (
                    sum(row['mean_progress_deg'] * row['trials'] for row in hard_shapes) / hard_trials
                    if hard_trials else None)
            print(json.dumps(stats),flush=True)
            source.update(controller.actor_checkpoint_config(), physical_ppo=dict(update=update,config=cfg))
            numbered = update % args.save_every == 0 or update in (1, args.updates, args.actor_warmup_updates)
            publish(args.out, commit(update, source, stats, numbered))


if __name__ == '__main__':
    main()
