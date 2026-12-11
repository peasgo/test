"""Train the optical S9 actor on action-conditioned multiobject world-model returns."""

import argparse
from contextlib import ExitStack
from copy import copy
from functools import partial
import json
import inspect
import math
from pathlib import Path

import torch
import warp as wp

from eval_s9_rgbd_actor import evaluate
from eval_multiobj_wm_horizon import load_physics
from branch_rotation import BranchRotation
from s9_achieved_imagination import render_achieved_goals, select_achieved_goals
from s9_balanced_goals import BalancedStarts, goal_groups
from s9_finger_exploration import coordinated_pulse_sequence, orthogonal_finger_basis
from s9_kl_projection import project_source_kl, step_shape_heads
from s9_motor_command_likelihood import clipped_gaussian_kl, motor_latent_bounds
from s9_goal_curriculum import HARD_SHAPE_IDS
from s9_progress_reward import (PPO_HIT_BONUS, PPO_TERMINATION_PENALTY, integrate_reward,
                                progress_reward_delta, symmetric_rotation_rate)
from s9_rgbd_actor import DEFAULT_ACTOR, S9RGBDActor
from s9_snapshot_physics import SnapshotRollout
from multiobj.s9_shape_residual import BASE_OBS_DIM, SHAPE_CLASSES, fixed24_geometry
from s9_success_value import HORIZON as SUCCESS_VALUE_HORIZON, features as success_features, load_success_values
from multiobj.s9_reset_encoder_bias import ResetEncoderBias
from so3_rgb_task import REW_NAMES, SO3RGBTask, matrix_to_quat, matrix_to_rot6d, rot6d_to_matrix, state_quat_to_rot6d
from so3_task import SO3Task, geodesic_error, goal_obs_from_pose_packet
from upstream_env import context_full, read_plant


PROGRESS_LOOKAHEAD = 12
HARD_PROGRESS_TARGET_DEG = 5.


def load_reward_config(path):
    settings = json.loads(path.read_text())
    rewards = {name: settings[name] for name, param in inspect.signature(SO3Task).parameters.items()
               if param.kind == inspect.Parameter.KEYWORD_ONLY}
    term_penalty = float(settings['term_drop_penalty'])
    if term_penalty < 0:
        raise ValueError('Invalid termination penalty in the source reward config')
    return rewards, term_penalty


def observed_progressing_starts(start_tick, world, goal, physical_pose, active, lookahead=PROGRESS_LOOKAHEAD):
    """Tag training starts by progress retained on their own recorded later physical frames."""
    future = start_tick + lookahead
    last = future.clamp_max(len(physical_pose) - 1)
    current_error = geodesic_error(physical_pose[start_tick, world], goal)
    next_error = geodesic_error(physical_pose[last, world], goal)
    return (future < len(physical_pose)) & active[last, world] & (
        current_error - next_error >= math.radians(HARD_PROGRESS_TARGET_DEG))


class OpticalStarts:
    """Physical starts with separate camera/proprio histories and dynamics supervision."""

    def __init__(self, names, stride, rewards, *, stratify_hard_goals=False, collect_reset_offset=False,
                 collect_motion=False, collect_value_inputs=False, collect_achieved=False, collect_opening=False,
                 time_limit_ticks=None):
        self.names = names
        self.rewards = rewards
        self.stride = stride
        self.parts = []
        self.task = None
        self.stratify_hard_goals = stratify_hard_goals
        self.collect_reset_offset = collect_reset_offset
        self.reset_offset = None
        self.motion = [] if collect_motion or collect_achieved else None
        self.collect_progress = collect_motion
        self.collect_value_inputs = collect_value_inputs
        self.collect_opening = collect_opening
        self.time_limit_ticks = time_limit_ticks
        self.achieved = None
        self.achieved_progress = None

    def record_motion(self, tick, wrist, state, measurement, available, active, action):
        if tick != len(self.motion):
            raise ValueError('Expected consecutive original-goal samples for motion stratification')
        start = 3 * action.shape[-1] + 3
        self.motion.append((state[:, start:start + 4].detach().cpu().clone(), active.detach().cpu().clone()))

    def __call__(self, controller, env, layout, objects, initial, state, target_code, base_obs,
                 last_action, hold, active, *, physical_goal, tick):
        if tick % self.stride:
            return
        if self.collect_reset_offset and tick == 0:
            estimate = ResetEncoderBias(controller.q_default)
            estimate.correct(base_obs, torch.ones(len(base_obs), dtype=torch.bool, device=base_obs.device))
            self.reset_offset = estimate.offset
        if self.task is None:
            default_q = env.scene['robot'].data.default_joint_pos[0, layout.term.target_ids]
            with torch.inference_mode(False):
                self.task = SO3RGBTask(SO3Task(layout.nj, default_q.clone(), layout.base_p[0].clone(),
                                               layout.base_q[0].clone(), controller.dt, **self.rewards))
        keep = active & controller.available[:, -1]
        if not keep.any():
            return
        ctx, cols = context_full(env)
        columns = [cols.index(name) for name in self.names]
        joint_ids = layout.term.target_ids.tolist()
        bias = state.new_zeros((len(state), layout.nj))
        for j, jid in enumerate(joint_ids):
            name = f'encoder_bias[{jid}]'
            if name in self.names:
                bias[:, j] = ctx[:, cols.index(name)]
        calibration = controller.reset_encoder_bias
        if calibration is not None:
            base_obs = (base_obs.reshape(len(state), 20, 21) - calibration.offset[:, None]).reshape_as(base_obs)
        initial_rot6d = state_quat_to_rot6d(initial)
        data = dict(state=state_quat_to_rot6d(state), optical_goal=target_code,
                    physical_goal=physical_goal, base=base_obs,
                    info=self.task.anchor(initial_rot6d, physical_goal),
                    initial_object_pos=initial_rot6d[:, self.task.sl.oq],
                    history=controller.history.history, queue=controller.queue, available=controller.available,
                    last=controller.last, age=controller.age, plant=read_plant(env),
                    ctx=torch.cat((ctx[:, columns], objects.obj_xi), -1), bias=bias,
                    prev_action=last_action, hold=hold)
        if controller.shape_residual:
            # Cached once from the rendered target RGB-D image. obj_xi above is only for dynamics.
            data['shape_one_hot'] = controller._target_image_shape.expand(len(state), -1)
        if self.collect_reset_offset:
            data['reset_offset'] = self.reset_offset
        if self.collect_value_inputs:
            data['value_initial'] = state_quat_to_rot6d(initial)
            data['value_tick'] = torch.full_like(hold, tick)
        if self.time_limit_ticks is not None:
            data['remaining_ticks'] = torch.full_like(hold, self.time_limit_ticks - tick)
        if self.stratify_hard_goals or self.collect_opening:
            opening_quaternion = initial[:, 3 * layout.nj + 3:3 * layout.nj + 7]
            opening_angle = geodesic_error(opening_quaternion, physical_goal)
        if self.stratify_hard_goals:
            shape = data['shape_one_hot'].argmax(-1)
            hardest = torch.isin(shape, shape.new_tensor(HARD_SHAPE_IDS))
            data['hard_goal'] = hardest & (opening_angle >= math.radians(45.))
        if self.collect_opening:
            data['opening_deg'] = opening_angle.rad2deg()
        if self.motion is not None:
            world = torch.arange(len(state), device=state.device)
            data['trace_tick'] = torch.full_like(world, tick)
            data['trace_world'] = world
        self.parts.append({key: value[keep].detach().cpu() for key, value in data.items()})

    def batch(self, device):
        if not self.parts:
            raise RuntimeError('No active starts have a usable optical pose')
        data = {k: torch.cat([row[k] for row in self.parts]) for k in self.parts[0]}
        if self.collect_progress:
            poses, active = (torch.stack(seq) for seq in zip(*self.motion, strict=True))
            progressing = observed_progressing_starts(data['trace_tick'], data['trace_world'],
                                                      data['physical_goal'], poses, active)
            data['progressing_hard'] = data['hard_goal'] & progressing & data['history'][:, -1, 9].bool()
        data.pop('trace_tick', None)
        data.pop('trace_world', None)
        return {k: v.to(device) for k, v in data.items()}

    def capture_achieved(self, renderer, controller, target_inputs, min_goal_deg, max_goal_deg, compare_progress=False):
        if not self.parts:
            raise ValueError('No optical starts are available for relabeling')
        poses, active = (torch.stack(seq) for seq in zip(*self.motion, strict=True))
        tick, world = (torch.cat([row[key] for row in self.parts]) for key in ('trace_tick', 'trace_world'))
        device = target_inputs[0].device
        def render(original_goal=None):
            rows, physical, angle = select_achieved_goals(
                poses, active, tick, world, self.task.base.goal_tol_rad, min_goal_deg, max_goal_deg,
                original_goal=original_goal)
            if not len(rows):
                return None
            capture_worlds = world[rows].to(device)
            physical = physical.to(device)
            optical, shape = render_achieved_goals(renderer, controller, target_inputs, capture_worlds, physical)
            readable = (geodesic_error(physical, optical).rad2deg() <= 2.) & (
                shape.argmax(-1) == target_inputs[0][capture_worlds])
            if not readable.any():
                return None
            return dict(rows=rows.to(device)[readable], physical=physical[readable], optical=optical[readable],
                        shape=shape[readable], angle=angle.to(device)[readable])

        self.achieved = render()
        if compare_progress:
            original = torch.cat([row['physical_goal'] for row in self.parts])
            toward_goal = render(original)
            if self.achieved is None or toward_goal is None:
                raise ValueError('Goal-directed relabeling needs readable targets on both sides')
            first, second = self.achieved['rows'], toward_goal['rows']
            keep_first, keep_second = torch.isin(first, second), torch.isin(second, first)
            if not keep_first.any() or not torch.equal(first[keep_first], second[keep_second]):
                raise ValueError('Goal-directed relabeling needs matching physical starts')
            self.achieved = {key: value[keep_first] for key, value in self.achieved.items()}
            self.achieved_progress = {key: value[keep_second] for key, value in toward_goal.items()}

    def achieved_batch(self, native, bank=None):
        bank = self.achieved if bank is None else bank
        if bank is None:
            raise ValueError('No physically achieved goals passed the target image readout')
        data = {key: value[bank['rows']] for key, value in native.items()}
        data.update(physical_goal=bank['physical'], optical_goal=bank['optical'],
                    shape_one_hot=bank['shape'], hold=torch.zeros_like(data['hold']))
        if 'hard_goal' in data:
            shape = data['shape_one_hot'].argmax(-1)
            # In the paired direction study both arms sample the same hard starts.
            angles = self.achieved_progress['angle'] if self.achieved_progress is not None else bank['angle']
            data['hard_goal'] = torch.isin(shape, shape.new_tensor(HARD_SHAPE_IDS)) & (angles >= 45.)
        n = self.task.nj
        data['info'][:, n + 3:n + 7] = bank['physical']
        return data


def _actor_observation(base, history, optical_goal, shape_one_hot=None):
    goal_features = goal_obs_from_pose_packet(history[:, -1], optical_goal)
    features = (base, history.flatten(1), goal_features)
    if shape_one_hot is not None:
        features += (shape_one_hot,)
    return torch.cat(features, -1)


def wide_optical_goal(history, optical_goal, threshold_deg):
    delivered = history[:, -1]
    wrist = matrix_to_quat(rot6d_to_matrix(delivered[:, 3:9]))
    angle = geodesic_error(wrist, optical_goal).rad2deg()
    return delivered[:, 9].bool() & (angle >= threshold_deg)


def report_optical_start_coverage(data, rotation_slice):
    """Count the measured optical starts that actually enter the Actor fit."""
    current = matrix_to_quat(rot6d_to_matrix(data['state'][:, rotation_slice]))
    remaining = geodesic_error(current, data['physical_goal']).rad2deg()
    opening = data['opening_deg']
    summary = dict(starts=len(opening), opening_deg=[float(opening.min()), float(opening.max())],
                   remaining_at_least_120=int((remaining >= 120.).sum()))
    if 'shape_one_hot' in data:
        counts = data['shape_one_hot'].argmax(-1).bincount(minlength=data['shape_one_hot'].shape[-1])
        summary['starts_per_object'] = counts.cpu().tolist()
    if 'remaining_ticks' in data:
        late = data['remaining_ticks'] <= 80
        summary['remaining_at_least_120_with_80_ticks_left'] = int(((remaining >= 120.) & late).sum())
    return summary


def _probe_distance(action, support):
    origin, whitener, _ = support
    return float((whitener @ (action - origin)[..., None]).norm(dim=-2).amax())


@torch.no_grad()
def _trust_region_step(actor, optimizer, physical_obs, limit, *, logits=None, source_logits=None,
                       max_source_kl=0., mean_source_kl=0., policy_sigma=.25, project_kl=False, action_support=None,
                       action_metric=None, measure_kl=None, proximal_kl=False):
    """Bound action drift and Gaussian KL from the input checkpoint or the previous policy."""
    if proximal_kl:
        source_logits = logits(physical_obs)
    previous_action = actor(physical_obs)
    previous_metric = previous_action if action_metric is None else action_metric(previous_action)
    params = list(actor.parameters())
    previous_params = [p.detach().clone() for p in params]
    optimizer.step()
    proposed_delta = [p - old for p, old in zip(params, previous_params, strict=True)]
    projected_constraints = {}
    if project_kl:
        proposed_delta, projected = project_source_kl(logits, physical_obs, source_logits, params, previous_params,
                                                      proposed_delta, max_source_kl, policy_sigma, mean_source_kl,
                                                      measure_kl=measure_kl)
        projected_constraints['projected_kl_constraints'] = projected
    scale = 1.
    for attempts in range(24):
        action = actor(physical_obs)
        measured_action = action if action_metric is None else action_metric(action)
        change = (measured_action - previous_metric).square().mean(dim=-1).sqrt().max().item()
        distance = _probe_distance(action, action_support) if action_support is not None else 0.
        kl = mean_kl = 0.
        if max_source_kl:
            # The tanh bijection preserves the KL between equal-variance Gaussian action policies.
            candidate = logits(physical_obs)
            raw_kl = (candidate - source_logits).square().sum(-1) / (2 * policy_sigma**2)
            values = raw_kl if measure_kl is None else measure_kl(candidate, source_logits)
            kl, mean_kl = values.max().item(), values.mean().item()
        if not all(map(math.isfinite, (change, kl, mean_kl, distance))):
            for p, old in zip(params, previous_params, strict=True):
                p.copy_(old)
            raise FloatingPointError('Nonfinite physical-start action after optimizer step')
        if attempts == 0:
            proposed_change = change
        if ((not limit or change <= limit) and (not max_source_kl or kl <= max_source_kl)
                and (not mean_source_kl or mean_kl <= mean_source_kl)
                and (action_support is None or distance <= action_support[2])):
            result = dict(proposed_max_start_action_rms=proposed_change, max_start_action_rms=change,
                          max_source_policy_kl=kl if max_source_kl else None,
                          mean_source_policy_kl=mean_kl if max_source_kl else None, parameter_step_scale=scale,
                          **({'max_action_probe_distance': distance} if action_support is not None else {}),
                          **projected_constraints)
            if measure_kl is not None and max_source_kl:
                result.update(max_source_raw_kl=float(raw_kl.max()), mean_source_raw_kl=float(raw_kl.mean()))
            return result
        scale *= min(.5, .9 * limit / change) if limit and change > limit else .5
        for p, old, delta in zip(params, previous_params, proposed_delta, strict=True):
            p.copy_(old + scale * delta)
    for p, old in zip(params, previous_params, strict=True):
        p.copy_(old)
    if action_support is not None and not max_source_kl:
        distance = _probe_distance(previous_action, action_support)
        if distance <= action_support[2]:
            return dict(proposed_max_start_action_rms=proposed_change, max_start_action_rms=0.,
                        max_source_policy_kl=None, mean_source_policy_kl=None, parameter_step_scale=0.,
                        max_action_probe_distance=distance)
    if max_source_kl:
        candidate = logits(physical_obs)
        values = ((candidate - source_logits).square().sum(-1) / (2 * policy_sigma**2)
                  if measure_kl is None else measure_kl(candidate, source_logits))
        kl, mean_kl = values.max().item(), values.mean().item()
        if kl <= max_source_kl and (not mean_source_kl or mean_kl <= mean_source_kl):
            return dict(proposed_max_start_action_rms=proposed_change, max_start_action_rms=0.,
                        max_source_policy_kl=kl, mean_source_policy_kl=mean_kl, parameter_step_scale=0.,
                        **projected_constraints)
    raise RuntimeError('Could not satisfy the physical-start action trust region')


def optical_return(controller, model, cmap, ctx_mean, ctx_std, task, b, *, horizon, gamma, term_penalty,
                   branch_model=None, branch_weight=1., symmetric_rotation_progress=False, terminal_success=None,
                   action_offset=None, snapshot_mode=None, continuation_credit=None, online_ppo_reward=False,
                   task_distance_weight=None):
    """Propagate optical observations and the fixed target-image shape through differentiable physics."""
    sl = model.sl
    state = start = b['state']
    optical_goal = b['optical_goal']
    context = (b['ctx'] - ctx_mean) / ctx_std
    snapshot = SnapshotRollout(model, cmap, context, b, snapshot_mode) if snapshot_mode is not None else None
    prev, hold = b['prev_action'], b['hold'].float()
    history, queue, valid, last, age = (b[key] for key in ('history', 'queue', 'available', 'last', 'age'))
    current_anchor = queue[:, -1]
    camera_rotation = rot6d_to_matrix(current_anchor[:, 3:9])
    start_rotation = rot6d_to_matrix(start[:, sl.or6])
    joints = b['base'][:, :210].reshape(-1, 10, 21)
    commands = b['base'][:, 210:].reshape(-1, 10, 21)
    q_anchor, cmd_anchor = joints[:, -1], commands[:, -1]
    goal6 = task.goal_rot6d(b['physical_goal'])
    if symmetric_rotation_progress or online_ppo_reward:
        previous_error = geodesic_error(matrix_to_quat(start_rotation), b['physical_goal'])
    survival = torch.ones_like(hold)
    total = torch.zeros_like(hold)
    branch_actions = []
    remaining_ticks = b.get('remaining_ticks')
    if action_offset is not None and action_offset.ndim == 2:
        action_offset = action_offset[:, None].expand(-1, horizon, -1)
    for tick in range(horizon):
        obs = _actor_observation(torch.cat((joints.flatten(1), commands.flatten(1)), -1), history,
                                 optical_goal, b.get('shape_one_hot'))
        action = ((controller.action_logits(obs) + action_offset[:, tick]).tanh() if action_offset is not None
                  else controller.actor(obs))
        if branch_model is not None or continuation_credit is not None:
            branch_actions.append(action)
        if snapshot is None:
            future, stop_logit = model.step(state, action, context, cmap, bias=b['bias'])
        else:
            future, stop_logit = snapshot.step(action, tick)
        terms, hold, reached, error = task.step_reward_terms(state, future, b['info'], goal6, hold, b['plant'],
                                                           act_cur=action, act_prev=prev, encoder_bias=b['bias'])
        reward_rate = terms.sum(-1)
        stop = stop_logit.sigmoid()
        if online_ppo_reward:
            drift = (future[:, sl.oq] - b['initial_object_pos']).norm(dim=-1)
            reward_rate = reward_rate + progress_reward_delta(terms, previous_error, error, drift, task.base)
            per_step = integrate_reward(reward_rate, task.dt, reached * (1. - stop), stop,
                                        hit_bonus=PPO_HIT_BONUS, termination_penalty=PPO_TERMINATION_PENALTY)
            previous_error = error
        elif task_distance_weight is not None:
            reward_rate = reward_rate + task_distance_weight * error
            per_step = integrate_reward(reward_rate, task.dt, reached * (1. - stop), stop,
                                        hit_bonus=PPO_HIT_BONUS, termination_penalty=term_penalty)
        else:
            if symmetric_rotation_progress:
                reward_rate = (reward_rate - terms[:, REW_NAMES.index('rot_progress')]
                               + symmetric_rotation_rate(previous_error, error, task.base))
                previous_error = error
            per_step = (reward_rate - term_penalty * stop) * task.dt
        if remaining_ticks is not None:
            survival = survival * (tick < remaining_ticks)
        total = total + gamma**tick * survival * per_step
        survival = survival * (1 - stop) * (~reached)
        # Predict optical capture from the model's relative hand-frame motion. Absolute model
        # coordinates cancel. The lagged detector queue and joint histories start at measured values.
        r_increment = rot6d_to_matrix(future[:, sl.or6]) @ start_rotation.mT
        position = current_anchor[:, :3] + (future[:, sl.oq] - start[:, sl.oq]) / .05
        capture = torch.cat((position, matrix_to_rot6d(r_increment @ camera_rotation)), -1)
        queue = torch.cat((queue[:, 1:], capture[:, None]), dim=1)
        valid = torch.cat((valid[:, 1:], torch.ones_like(valid[:, :1])), dim=1)
        arrived = valid[:, 0]
        last = torch.where(arrived[:, None], queue[:, 0], last)
        age = torch.where(arrived, controller.delay, (age + 1).clamp_max(controller.expiry_ticks + 1))
        fresh = age <= controller.expiry_ticks
        packet = torch.cat((torch.where(fresh[:, None], last, 0), fresh[:, None],
                            (age.clamp_max(controller.expiry_ticks) / controller.expiry_ticks)[:, None]), -1)
        history = torch.cat((history[:, 1:], packet[:, None]), 1)
        measured_q = q_anchor + (future[:, sl.jq] - start[:, sl.jq])
        active_cmd = cmd_anchor + (future[:, sl.cmd] - start[:, sl.cmd])
        joints = torch.cat((joints[:, 1:], measured_q[:, None]), 1)
        commands = torch.cat((commands[:, 1:], active_cmd[:, None]), 1)
        state, prev = future, action
    if terminal_success is not None:
        terminal_tick = b['value_tick'] + horizon
        _, value_inputs = success_features(state, b['value_initial'], b['physical_goal'],
                                           b['shape_one_hot'].argmax(-1), terminal_tick)
        value = task.base.w_complete * terminal_success(value_inputs).sigmoid()
        total = total + gamma**horizon * survival * torch.where(terminal_tick < SUCCESS_VALUE_HORIZON, value, 0.)
    if branch_model is not None:
        # Estimate the gain over holding the last command on matched, contact-rich physical starts.
        # The physical goal enters this training loss only. Real and imagined actions use optical_goal.
        gain = branch_model.progress_gain(start, torch.stack(branch_actions,1), b['prev_action'], b['physical_goal'])
        cap = task.base.omega_clip * horizon * task.dt
        total = total + branch_weight * task.base.w_prog * gain.clamp(-cap, cap)
    if continuation_credit is not None:
        tail = continuation_credit(torch.stack(branch_actions, 1), b)
        total = total + gamma**horizon * survival * task.base.w_prog * tail
    return total


def fit_optical_actor(args, controller, model, cmap, payload, branch_model, task, rewards, term_penalty, data,
                      physical_obs, source_logits, out, *, symmetric_rotation_progress, prioritize_progress=False,
                      terminal_success=None, achieved=None, coordinated_exploration=0., project_kl=False,
                      balanced_coverage=False, short_horizon_for_near=None, snapshot_mode=None, action_support=None,
                      shape_only=False, continuation_credit=None, long_horizon_min_tick=None,
                      motor_command_trust=False, ordered_finger_pulses=None, proximal_motor_kl=False):
    """Fit and export one actor from a fixed collection of optical starts."""
    n = len(data['state'])
    torch.manual_seed(args.seed + 1)
    shape_ids = None
    if shape_only:
        if not controller.shape_residual or physical_obs is None or source_logits is None:
            raise ValueError('Shape-specific updates require separate visual heads and logged optical observations')
        controller.actor.requires_grad_(False)
        controller.actor.shape_weight.requires_grad_(True)
        controller.actor.shape_bias.requires_grad_(True)
        shape_ids = physical_obs[:, BASE_OBS_DIM:BASE_OBS_DIM + SHAPE_CLASSES].argmax(-1)
    optimizer = torch.optim.Adam([param for param in controller.actor.parameters() if param.requires_grad], lr=args.lr)
    trust_measurements = {}
    if proximal_motor_kl and not motor_command_trust:
        raise ValueError('Proximal motor KL requires the motor-command trust metric')
    if motor_command_trust:
        if shape_only or physical_obs is None or source_logits is None or args.max_source_kl <= 0.:
            raise ValueError('Motor-command trust requires shared optical starts and a source KL budget')
        previous = data['state'][:, model.sl.cmd].detach()
        measured = (data['state'][:, model.sl.jq] + data['bias']).detach()
        lower, upper = motor_latent_bounds(cmap, previous, measured)
        span = (cmap.dmax - cmap.dmin).clamp_min(1.e-8)

        def measure_action(action):
            return 2. * (cmap(previous, action, measured) - previous) / span

        def measure_kl(current, source, index=None):
            low, high = (lower, upper) if index is None else (lower[index], upper[index])
            return clipped_gaussian_kl(source, current, args.policy_sigma, low, high).sum(-1)

        trust_measurements = dict(action_metric=measure_action, measure_kl=measure_kl, proximal_kl=proximal_motor_kl)
    mu, sd = payload['c_mu'].to(args.device), payload['c_sd'].to(args.device)
    online_reward = getattr(args, 'online_ppo_reward', False)
    task_distance_weight = getattr(args, 'task_distance_weight', None)
    simulate = partial(optical_return, controller, model, cmap, mu, sd, task, horizon=args.horizon, gamma=args.gamma,
                       term_penalty=term_penalty, branch_model=branch_model, branch_weight=args.branch_rotation_weight,
                       symmetric_rotation_progress=symmetric_rotation_progress, terminal_success=terminal_success,
                       continuation_credit=continuation_credit,
                       snapshot_mode=snapshot_mode, online_ppo_reward=online_reward,
                       task_distance_weight=task_distance_weight)
    if short_horizon_for_near is not None:
        wide_threshold = args.wide_horizon_threshold_deg or args.compare_wide_horizon_deg
        wide = wide_optical_goal(data['history'], data['optical_goal'], wide_threshold)
        if long_horizon_min_tick is not None:
            if 'remaining_ticks' not in data:
                raise ValueError('The late long horizon requires recorded episode ticks')
            episode_ticks = round(args.seconds / controller.dt)
            wide &= data['remaining_ticks'] <= episode_ticks - long_horizon_min_tick
        data = dict(data, wide_goal=wide)

    def imagined_mean(batch, offset=None):
        if short_horizon_for_near is None:
            return simulate(batch, action_offset=offset).mean()
        wide = batch['wide_goal']
        total = 0.
        for select, horizon in ((wide, args.horizon), (~wide, short_horizon_for_near)):
            if not select.any():
                continue
            part = {key: value[select] for key, value in batch.items()}
            action_offset = offset[select] if offset is not None else None
            total = total + simulate(part, action_offset=action_offset, horizon=horizon).sum()
        return total / len(wide)
    basis = None
    if coordinated_exploration:
        basis = orthogonal_finger_basis(controller.joint_names, args.device)
        noise_rng = torch.Generator(device=args.device).manual_seed(args.seed + 31)
    if ordered_finger_pulses is not None:
        if basis is None or 'probe_action_offset' in data or achieved is not None:
            raise ValueError('Finger pulse exploration requires independent noise and native optical starts')
        if args.horizon < 4 or args.horizon % 4 or short_horizon_for_near is not None:
            raise ValueError('Finger pulse exploration requires four equal blocks in a fixed horizon')
        pulse_starts = wide_optical_goal(data['history'], data['optical_goal'], 90.)
    hard_starts = data['hard_goal'].nonzero().flatten() if args.hard_goal_stratified else None
    if hard_starts is not None and not len(hard_starts):
        raise ValueError('The hard-goal curriculum requires usable starts on the hard visual objects')
    if balanced_coverage:
        shape = data['shape_one_hot'].argmax(-1)
        groups = goal_groups(shape, data['opening_deg'], args.min_goal_deg, args.max_goal_deg)
        balanced = BalancedStarts(groups, torch.arange(n, device=args.device))
        balanced_hard = BalancedStarts(groups, hard_starts) if hard_starts is not None else None
    size = min(n, args.batch_size)
    achieved_count = size // 4 if achieved is not None else 0
    native_size = size - achieved_count
    achieved_hard = achieved['hard_goal'].nonzero().flatten() if achieved is not None and hard_starts is not None else None
    achieved_hard_count = achieved_count // 2 if achieved_hard is not None and len(achieved_hard) else 0
    hard_count = size // 2 - achieved_hard_count if hard_starts is not None else 0
    progressing = data['progressing_hard'].nonzero().flatten() if prioritize_progress else None
    progress_count = hard_count // 2 if progressing is not None and len(progressing) else 0
    logs = []
    for update in range(args.updates):
        if balanced_coverage:
            indices = balanced.sample(native_size - hard_count)
            if balanced_hard is not None:
                indices = torch.cat((indices, balanced_hard.sample(hard_count - progress_count)))
        else:
            indices = torch.randint(n, (native_size - hard_count,), device=args.device)
        if hard_count and not balanced_coverage:
            sampled = torch.randint(len(hard_starts), (hard_count - progress_count,), device=args.device)
            indices = torch.cat((indices, hard_starts[sampled]))
        if progress_count:
            sampled = torch.randint(len(progressing), (progress_count,), device=args.device)
            indices = torch.cat((indices, progressing[sampled]))
        batch = {key: value.index_select(0, indices) for key, value in data.items()}
        if achieved_count:
            selected = torch.randint(len(achieved['state']), (achieved_count - achieved_hard_count,), device=args.device)
            if achieved_hard_count:
                selected_hard = torch.randint(len(achieved_hard), (achieved_hard_count,), device=args.device)
                selected = torch.cat((selected, achieved_hard[selected_hard]))
            batch = {key: torch.cat((value, achieved[key][selected])) for key, value in batch.items()}
        if 'probe_action_offset' in batch:
            offset = batch['probe_action_offset']
            centered = imagined_mean(batch)
            symmetric = .5 * (imagined_mean(batch, offset) + imagined_mean(batch, -offset))
            obj = .5 * (centered + symmetric)
        elif basis is None:
            obj = imagined_mean(batch)
        elif ordered_finger_pulses is not None:
            offset = coordinated_pulse_sequence(basis, len(indices), args.horizon, coordinated_exploration, noise_rng,
                                                ordered=ordered_finger_pulses)
            offset = offset * pulse_starts[indices, None, None]
            centered = imagined_mean(batch)
            symmetric = .5 * (imagined_mean(batch, offset) + imagined_mean(batch, -offset))
            obj = .5 * (centered + symmetric)
        else:
            direction = torch.randn((size, len(basis)), device=args.device, generator=noise_rng) @ basis
            offset = direction * (coordinated_exploration / direction.square().mean(-1, keepdim=True).sqrt().clamp_min(1.e-6))
            obj = .5 * (imagined_mean(batch, offset) + imagined_mean(batch, -offset))
        if not torch.isfinite(obj):
            raise FloatingPointError('Nonfinite imagined return')
        optimizer.zero_grad(set_to_none=True)
        (-obj).backward()
        grad = torch.nn.utils.clip_grad_norm_(controller.actor.parameters(), 1., error_if_nonfinite=True)
        if not grad.item():
            raise RuntimeError('No gradient reached S9 from the imagined reward')
        shape_gradient = controller.actor.shape_weight.grad if controller.shape_residual else None
        shape_grad = shape_gradient.norm().item() if shape_gradient is not None else None
        trust = {}
        if physical_obs is None:
            optimizer.step()
        elif shape_ids is not None:
            trust = step_shape_heads(controller.actor, optimizer, controller.action_logits, physical_obs, shape_ids,
                                     source_logits, args.max_start_action_rms, args.max_source_kl, args.policy_sigma)
        else:
            trust = _trust_region_step(controller.actor, optimizer, physical_obs, args.max_start_action_rms,
                                      logits=controller.action_logits, source_logits=source_logits,
                                      max_source_kl=args.max_source_kl,
                                      mean_source_kl=getattr(args, 'mean_source_kl', 0.), policy_sigma=args.policy_sigma,
                                      project_kl=project_kl, action_support=action_support, **trust_measurements)
        logs.append(dict(update=update+1, imagined_return=float(obj.detach()), gradient_norm=float(grad),
                         clipped_shape_weight_gradient_norm=shape_grad, **trust))
        if trust.get('parameter_step_scale') == 0.:
            break
    output = torch.load(args.actor, map_location='cpu', weights_only=True)
    output.update(controller.optics.vision.checkpoint_config(out / 'actor.pt'))
    output['optical_delay_steps'] = controller.delay
    output['q_default'] = task.base.q_default.detach().cpu().clone()
    output.update(**controller.actor_checkpoint_config(),
                  visual_finetune=dict(source=str(args.actor.resolve()), world_model=str(args.wm.resolve()), seed=args.seed,
                                       reward_config=str(args.reward_config.resolve()), task_coefficients=rewards,
                                       branch_rotation_model=str(args.branch_rotation_model.resolve()) if branch_model is not None else None,
                                       branch_rotation_weight=args.branch_rotation_weight if branch_model is not None else 0.,
                                       term_drop_penalty=PPO_TERMINATION_PENALTY if online_reward else term_penalty,
                                       optical_delay_steps=controller.delay, max_start_action_rms=args.max_start_action_rms,
                                       max_source_kl=args.max_source_kl, policy_sigma=args.policy_sigma,
                                       horizon=args.horizon, updates=sum(row.get('parameter_step_scale', 1.) > 0 for row in logs),
                                       requested_updates=args.updates, starts=n,
                                       collection_worlds=args.worlds, collection_seconds=args.seconds,
                                       min_goal_deg=args.min_goal_deg, max_goal_deg=args.max_goal_deg,
                                       lr=args.lr, gamma=args.gamma, batch_size=args.batch_size,
                                       reward_goal='physical target', actor_goal='decoded target image',
                                       online_ppo_reward=online_reward,
                                       task_distance_weight=task_distance_weight,
                                       objective='finite horizon SO3Task, torque/work and term_drop',
                                       symmetric_rotation_progress=symmetric_rotation_progress,
                                       reset_encoder_bias=controller.reset_encoder_bias is not None,
                                       hard_goal_training_starts=len(hard_starts) if hard_starts is not None else None,
                                       hard_goal_minibatch_slots=hard_count,
                                       progressing_hard_starts=len(progressing) if progressing is not None else None,
                                       progressing_hard_minibatch_slots=progress_count,
                                       optics='fixed24 optical anchor and camera lag queue'))
    if terminal_success is not None:
        value_path = args.terminal_success or args.compare_terminal_success
        output['visual_finetune'].update(
            terminal_success_value=str(value_path.resolve()),
            objective='finite horizon SO3Task with a terminal expected completion reward')
    if continuation_credit is not None:
        output['visual_finetune']['continuation_credit_ticks'] = args.continuation_ticks
        output['visual_finetune']['continuation_credit_fraction'] = args.continuation_fraction
    if achieved is not None:
        output['visual_finetune']['achieved_image_starts'] = len(achieved['state'])
        output['visual_finetune']['achieved_image_minibatch_slots'] = achieved_count
        output['visual_finetune']['achieved_hard_minibatch_slots'] = achieved_hard_count
    if coordinated_exploration:
        output['visual_finetune']['coordinated_exploration_logit_rms'] = coordinated_exploration
    if ordered_finger_pulses is not None:
        output['visual_finetune'].update(
            coordinated_finger_pulses='ordered' if ordered_finger_pulses else 'cancelled',
            finger_pulse_start_min_deg=90., finger_pulse_starts=int(pulse_starts.sum()))
    if 'probe_action_offset' in data:
        output['visual_finetune']['paired_probe_exploration_weight'] = .5
    if project_kl:
        output['visual_finetune']['project_source_kl'] = True
    if motor_command_trust:
        output['visual_finetune']['trust_region'] = 'clipped_motor_targets'
    if proximal_motor_kl:
        output['visual_finetune']['motor_kl_reference'] = 'previous_update'
    if getattr(args, 'mean_source_kl', 0.):
        output['visual_finetune']['mean_source_kl'] = args.mean_source_kl
    if 'remaining_ticks' in data:
        output['visual_finetune']['respects_episode_time_limit'] = True
    if short_horizon_for_near is not None:
        output['visual_finetune'].update(short_horizon_for_near=short_horizon_for_near,
                                         wide_horizon_threshold_deg=wide_threshold,
                                         wide_horizon_starts=int(data['wide_goal'].sum()))
        if long_horizon_min_tick is not None:
            output['visual_finetune']['long_horizon_min_tick'] = long_horizon_min_tick
    if balanced_coverage:
        output['visual_finetune']['balanced_shape_angle_groups'] = len(balanced.counts)
        output['visual_finetune']['balanced_hard_angle_groups'] = len(balanced_hard.counts) if balanced_hard is not None else 0
    if snapshot_mode is not None:
        output['visual_finetune']['snapshot_dynamics'] = snapshot_mode
    if action_support is not None:
        output['visual_finetune']['action_probe_radius'] = action_support[2]
    if shape_only:
        output['visual_finetune']['shape_heads_only'] = True
    torch.save(output, out/'actor.pt')
    (out/'training.json').write_text(json.dumps(dict(actor=output['visual_finetune'], logs=logs), indent=2)+'\n')
    print(f'{n} optical starts, {output["visual_finetune"]["updates"]} model-gradient updates -> {out/"actor.pt"}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--actor', type=Path, default=DEFAULT_ACTOR)
    ap.add_argument('--wm', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', choices=('cpu', 'cuda:0'), default='cpu')
    ap.add_argument('--seed', type=int, default=273931)
    ap.add_argument('--worlds', type=int, default=24)
    ap.add_argument('--seconds', type=float, default=6.)
    ap.add_argument('--min-goal-deg', type=float, default=25.)
    ap.add_argument('--max-goal-deg', type=float, default=55.)
    ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--optical-delay-steps', type=int, choices=(0, 1, 2),
                    help='Control ticks from capture to the actor. Defaults to the checkpoint profile.')
    ap.add_argument('--reset-encoder-bias', action='store_true',
                    help='Calibrate optical actor joint histories with the neutral reset command.')
    ap.add_argument('--updates', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--horizon', type=int, default=5)
    ap.add_argument('--compare-imagination-horizon', type=int,
                    help='Train a second Actor with this longer horizon from the same starts, stopping rewards at the episode deadline.')
    ap.add_argument('--compare-wide-horizon-deg', type=float,
                    help='Add a third arm that uses the longer horizon at or above this delivered visual goal angle.')
    ap.add_argument('--short-horizon-for-near', type=int, help='Use this shorter horizon for near visual goals.')
    ap.add_argument('--wide-horizon-threshold-deg', type=float, help='Visual goal threshold for the full horizon.')
    ap.add_argument('--respect-episode-time-limit', action='store_true',
                    help='Stop imagined rewards at each recorded start’s episode deadline.')
    ap.add_argument('--report-optical-start-coverage', action='store_true',
                    help='Save observed object and angle coverage of the Actor training starts.')
    ap.add_argument('--gamma', type=float, default=.98)
    ap.add_argument('--lr', type=float, default=2e-6)
    ap.add_argument('--max-start-action-rms', type=float, default=0.,
                    help='Bound the per-update RMS action change across joints at every collected physical start (0 disables).')
    ap.add_argument('--max-source-kl', type=float, default=0.,
                    help='Bound cumulative action-policy KL to the input actor at every collected start (0 disables).')
    ap.add_argument('--policy-sigma', type=float, default=.25,
                    help='PPO pre-tanh Gaussian exploration standard deviation used to measure policy KL.')
    ap.add_argument('--branch-rotation-model', type=Path, help='Optional matched-action short-horizon rotation model.')
    ap.add_argument('--branch-rotation-weight', type=float, default=1.)
    ap.add_argument('--reward-config', type=Path, default=DEFAULT_ACTOR.parents[1] / 'args.json',
                    help='Original Option B SO3Task and predicted termination penalty coefficients.')
    rotation = ap.add_mutually_exclusive_group()
    rotation.add_argument('--symmetric-rotation-progress', action='store_true',
                          help='Score imagined SO(3) progress by the signed, position-independent angular potential.')
    rotation.add_argument('--compare-symmetric-rotation', action='store_true',
                          help='Train both rewards from identical starts, actor parameters and minibatch draws.')
    rotation.add_argument('--online-ppo-reward', action='store_true',
                          help='Use the original online angle shaping and first-hit and early-stop events.')
    rotation.add_argument('--task-distance-weight', type=float,
                          help='Use the loaded bounded SO(3) task reward, distance weight and discrete goal/reset events.')
    ap.add_argument('--compare-reset-encoder-bias', action='store_true',
                    help='Train uncalibrated and reset-calibrated joint histories on the same optical starts.')
    ap.add_argument('--hard-goal-stratified', action='store_true',
                    help='Draw half of each imagination minibatch from difficult visual shapes with initial goals ≥45°.')
    ap.add_argument('--compare-hard-progress', action='store_true',
                    help='Compare ordinary hard sampling with extra weight on hard starts followed by retained physical progress.')
    ap.add_argument('--compare-world-model', type=Path,
                    help='Train a second actor on the same optical starts using this world model.')
    trust = ap.add_mutually_exclusive_group()
    trust.add_argument('--compare-source-kl', type=float,
                       help='Train a second actor with this larger cumulative maximum KL limit on identical starts.')
    trust.add_argument('--compare-mean-source-kl', type=float, nargs=2, metavar=('MEAN', 'MAX'),
                       help='Compare the usual maximum KL to a mean KL budget with a higher per-start ceiling.')
    trust.add_argument('--mean-source-kl', type=float, default=0.,
                       help='Also constrain mean cumulative KL across the physically collected starts.')
    terminal = ap.add_mutually_exclusive_group()
    terminal.add_argument('--compare-terminal-success', type=Path,
                          help='Train a second actor with the specified terminal success value on identical starts.')
    terminal.add_argument('--terminal-success', type=Path,
                          help='Use this frozen terminal success value for all trained actors.')
    ap.add_argument('--compare-early-shape', action='store_true',
                    help='Compare the current Actor against geometry conditioning at its first hidden layer.')
    hindsight = ap.add_mutually_exclusive_group()
    hindsight.add_argument('--compare-achieved-rollouts', action='store_true',
                           help='Spend a quarter of one imagination minibatch on physically reached goals.')
    hindsight.add_argument('--compare-achieved-progress', action='store_true',
                           help='Compare farthest reached goals to reached goals that approach the original target.')
    exploration = ap.add_mutually_exclusive_group()
    exploration.add_argument('--compare-coordinated-exploration', type=float,
                             help='Compare the deterministic objective to matched positive and negative finger offsets.')
    exploration.add_argument('--coordinated-exploration', type=float, default=0.,
                             help='Use paired finger offsets at the given logit RMS for all trained Actors.')
    projection = ap.add_mutually_exclusive_group()
    projection.add_argument('--compare-kl-projection', action='store_true',
                            help='Compare ordinary backtracking to a projection against active source KL constraints.')
    projection.add_argument('--project-source-kl', action='store_true',
                            help='Project updates against active source KL constraints for all trained Actors.')
    coverage = ap.add_mutually_exclusive_group()
    coverage.add_argument('--compare-balanced-coverage', action='store_true',
                          help='Compare native start sampling against shape and opening-angle balanced sampling.')
    coverage.add_argument('--balanced-coverage', action='store_true',
                          help='Balance shape and opening-angle coverage for all trained Actors.')
    args = ap.parse_args()
    if args.online_ppo_reward and not args.respect_episode_time_limit:
        ap.error('--online-ppo-reward requires the recorded episode deadline')
    if args.task_distance_weight is not None and (
            not math.isfinite(args.task_distance_weight) or args.task_distance_weight > 0.
            or not args.respect_episode_time_limit):
        ap.error('--task-distance-weight requires a finite nonpositive weight and the recorded episode deadline')
    collect_achieved = args.compare_achieved_rollouts or args.compare_achieved_progress
    if sum(map(bool, (args.compare_reset_encoder_bias, args.compare_symmetric_rotation, args.compare_hard_progress,
                      args.compare_world_model, args.compare_terminal_success, args.compare_source_kl is not None,
                      args.compare_mean_source_kl,
                      args.compare_early_shape, collect_achieved,
                      args.compare_coordinated_exploration is not None, args.compare_kl_projection,
                      args.compare_balanced_coverage, args.compare_imagination_horizon is not None))) > 1:
        ap.error('Choose one paired comparison per collection')
    if args.compare_hard_progress:
        args.hard_goal_stratified = True
    if args.compare_balanced_coverage or args.balanced_coverage:
        if not 0 <= args.min_goal_deg < args.max_goal_deg <= 180.:
            ap.error('Balanced sampling requires a valid opening angle interval')
        args.hard_goal_stratified = True
        args.stratify_training_goals = True
    if min(args.stride, args.workers, args.worlds, args.updates, args.horizon, args.batch_size) < 1:
        ap.error('Positive dimensions and update count required')
    if args.compare_imagination_horizon is not None:
        if args.compare_imagination_horizon <= args.horizon:
            ap.error('The comparison horizon must exceed --horizon')
        if args.branch_rotation_model is not None:
            ap.error('The fixed-horizon branch rotation head cannot be shared across rollout lengths')
    if args.compare_wide_horizon_deg is not None and (
            args.compare_imagination_horizon is None or not 0. < args.compare_wide_horizon_deg < 180.):
        ap.error('The wide-angle arm needs a horizon comparison and an angle between 0 and 180 degrees')
    if args.short_horizon_for_near is not None or args.wide_horizon_threshold_deg is not None:
        if (args.short_horizon_for_near is None or args.wide_horizon_threshold_deg is None
                or not 1 <= args.short_horizon_for_near < args.horizon
                or not 0. < args.wide_horizon_threshold_deg < 180.
                or args.compare_imagination_horizon is not None or args.branch_rotation_model is not None
                or collect_achieved or args.compare_reset_encoder_bias):
            ap.error('Use a shorter horizon and a valid angle threshold for a fixed visual horizon schedule')
    if args.seconds < .1 or args.lr <= 0 or not 0 < args.gamma <= 1 or not 0 <= args.max_start_action_rms <= 2:
        ap.error('Check the time limit, learning rate, and discount')
    if not math.isfinite(args.max_source_kl) or args.max_source_kl < 0 or not math.isfinite(args.policy_sigma) or args.policy_sigma <= 0:
        ap.error('Expected nonnegative finite KL and positive finite Gaussian standard deviation')
    if args.compare_source_kl is not None and (
            not math.isfinite(args.compare_source_kl) or not 0 < args.max_source_kl < args.compare_source_kl):
        ap.error('A KL comparison needs a positive baseline and a larger finite comparison limit')
    if not math.isfinite(args.mean_source_kl) or not 0 <= args.mean_source_kl <= args.max_source_kl:
        ap.error('Mean source KL must be finite and between zero and the maximum')
    if args.compare_mean_source_kl is not None:
        mean, maximum = args.compare_mean_source_kl
        if (not all(map(math.isfinite, (mean, maximum))) or not 0 < mean < maximum
                or not 0 < args.max_source_kl < maximum):
            ap.error('A mean-KL comparison needs positive limits and a higher finite per-start ceiling')
    if args.compare_coordinated_exploration is not None and (
            not math.isfinite(args.compare_coordinated_exploration) or args.compare_coordinated_exploration <= 0.):
        ap.error('Coordinated exploration needs a positive finite logit RMS')
    if not math.isfinite(args.coordinated_exploration) or args.coordinated_exploration < 0.:
        ap.error('Coordinated exploration RMS must be finite and nonnegative')
    if (args.compare_kl_projection or args.project_source_kl) and args.max_source_kl <= 0.:
        ap.error('A KL projection comparison needs a positive source KL limit')
    if args.device.startswith('cuda') and torch.cuda.device_count() != 1:
        ap.error('Expose one physical GPU')
    wp.set_device(args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        if args.device.startswith('cuda'):
            stack.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream(args.device))))
        model, cmap, payload = load_physics(args.wm, args.device)
        model.requires_grad_(False)
        if args.compare_world_model is not None:
            refreshed = load_physics(args.compare_world_model, args.device)
            updated_model, updated_cmap, updated_payload = refreshed
            if (updated_payload['cnames'] != payload['cnames'] or updated_model.sl != model.sl
                    or updated_model.dt != model.dt
                    or any(not torch.equal(updated_payload[key], payload[key]) for key in ('c_mu', 'c_sd'))):
                raise ValueError('Paired imagination needs one physical state and context contract')
            updated_model.requires_grad_(False)
        branch_model = None
        if args.branch_rotation_model is not None:
            branch_model = BranchRotation(torch.load(args.branch_rotation_model, map_location='cpu', weights_only=True)).to(args.device).eval()
            if args.horizon != branch_model.horizon or not math.isfinite(args.branch_rotation_weight) or args.branch_rotation_weight <= 0:
                raise ValueError('Branch model horizon and positive finite reward weight required.')
        controller = S9RGBDActor(args.actor, device=args.device, workers=args.workers, delay_steps=args.optical_delay_steps,
                                 reset_encoder_bias=args.reset_encoder_bias)
        stack.callback(controller.close)
        if args.compare_reset_encoder_bias and controller.reset_encoder_bias is not None:
            raise ValueError('A reset-calibration comparison needs an uncalibrated source policy')
        if args.compare_early_shape and (not controller.shape_residual or controller.actor.early_shape is not None):
            raise ValueError('Early-shape comparison requires a fixed24 shape actor without first-layer geometry')
        value_path = args.terminal_success or args.compare_terminal_success
        terminal_success = None
        if value_path is not None:
            if not controller.shape_residual or not math.isclose(args.seconds / controller.dt, SUCCESS_VALUE_HORIZON):
                raise ValueError('Terminal success was fitted for the fixed24 policy and its eight-second time limit')
            terminal_success = load_success_values(value_path, args.device)['dynamic']
        rewards, term_penalty = load_reward_config(args.reward_config)
        if args.hard_goal_stratified and not controller.shape_residual:
            raise ValueError('Hard-goal sampling needs the fixed24 visual class readout')
        if collect_achieved and (not controller.shape_residual or args.batch_size < 4):
            raise ValueError('Achieved images require the fixed24 shape readout and at least four samples per update')
        starts = OpticalStarts(payload['cnames'], args.stride, rewards, stratify_hard_goals=args.hard_goal_stratified,
                               collect_reset_offset=args.compare_reset_encoder_bias, collect_motion=args.compare_hard_progress,
                               collect_value_inputs=terminal_success is not None, collect_achieved=collect_achieved,
                               collect_opening=(args.compare_balanced_coverage or args.balanced_coverage
                                                or args.report_optical_start_coverage),
                               time_limit_ticks=round(args.seconds / controller.dt)
                               if (args.respect_episode_time_limit or args.compare_imagination_horizon is not None
                                   or args.short_horizon_for_near is not None) else None)
        on_finish = None
        if collect_achieved:
            on_finish = partial(starts.capture_achieved, min_goal_deg=args.min_goal_deg, max_goal_deg=args.max_goal_deg,
                                compare_progress=args.compare_achieved_progress)
        evaluate(args, controller, args.seed, 'correct', args.out/'collection', on_start=starts,
                 on_frame=starts.record_motion if starts.motion is not None else None, on_finish=on_finish)
        data = starts.batch(args.device)
        if args.report_optical_start_coverage:
            coverage = report_optical_start_coverage(data, model.sl.or6)
            (args.out/'optical_start_coverage.json').write_text(json.dumps(coverage, indent=2) + '\n')
            print(f'Optical training coverage {coverage}', flush=True)
        achieved = starts.achieved_batch(data) if collect_achieved else None
        achieved_progress = starts.achieved_batch(data, starts.achieved_progress) if args.compare_achieved_progress else None
        if collect_achieved:
            def coverage_for(bank, batch):
                angles = bank['angle']
                counts = dict(starts=len(angles), at_least_45_deg=int((angles >= 45).sum()),
                              at_least_90_deg=int((angles >= 90).sum()))
                if 'hard_goal' in batch:
                    counts['hard_at_least_45_deg'] = int(batch['hard_goal'].sum())
                return counts

            statistics = coverage_for(starts.achieved, achieved)
            if achieved_progress is not None:
                statistics = dict(farthest=statistics,
                                  toward_goal=coverage_for(starts.achieved_progress, achieved_progress))
            print(f'Achieved image coverage {statistics}', flush=True)
            (args.out/'achieved_goal_coverage.json').write_text(json.dumps(statistics, indent=2) + '\n')
        physical_obs = source_logits = None
        if args.max_start_action_rms or args.max_source_kl:
            physical_obs = _actor_observation(data['base'], data['history'], data['optical_goal'], data.get('shape_one_hot'))
            for relabeled in (row for row in (achieved, achieved_progress) if row is not None):
                relabeled_obs = _actor_observation(relabeled['base'], relabeled['history'], relabeled['optical_goal'],
                                                    relabeled['shape_one_hot'])
                physical_obs = torch.cat((physical_obs, relabeled_obs))
        if args.max_source_kl:
            with torch.no_grad():
                source_logits = controller.action_logits(physical_obs).detach()
        common = (args, controller, model, cmap, payload, branch_model, starts.task, rewards, term_penalty, data,
                  physical_obs, source_logits)
        fit = partial(fit_optical_actor, terminal_success=terminal_success if args.terminal_success else None,
                      coordinated_exploration=args.coordinated_exploration, project_kl=args.project_source_kl,
                      balanced_coverage=args.balanced_coverage, short_horizon_for_near=args.short_horizon_for_near)
        if args.compare_symmetric_rotation:
            source = {k: v.detach().clone() for k, v in controller.actor.state_dict().items()}
            for label, symmetric in (('legacy', False), ('symmetric', True)):
                controller.actor.load_state_dict(source)
                out = args.out / label
                out.mkdir()
                fit(*common, out, symmetric_rotation_progress=symmetric)
        elif args.compare_reset_encoder_bias:
            source = {k: v.detach().clone() for k, v in controller.actor.state_dict().items()}
            raw = args.out / 'raw_joint_history'
            raw.mkdir()
            fit(*common, raw, symmetric_rotation_progress=args.symmetric_rotation_progress)
            controller.actor.load_state_dict(source)
            controller.reset_encoder_bias = ResetEncoderBias(controller.q_default)
            base = data['base']
            data['base'] = (base.reshape(len(base), 20, 21) - data.pop('reset_offset')[:, None]).reshape_as(base)
            if physical_obs is not None:
                physical_obs = _actor_observation(data['base'], data['history'], data['optical_goal'],
                                                  data.get('shape_one_hot'))
            if args.max_source_kl:
                with torch.no_grad():
                    source_logits = controller.action_logits(physical_obs).detach()
            calibrated = args.out / 'calibrated_joint_history'
            calibrated.mkdir()
            fit(args, controller, model, cmap, payload, branch_model, starts.task, rewards, term_penalty,
                data, physical_obs, source_logits, calibrated, symmetric_rotation_progress=args.symmetric_rotation_progress)
        elif args.compare_hard_progress:
            source = {k: v.detach().clone() for k, v in controller.actor.state_dict().items()}
            for label, prioritize in (('uniform_hard', False), ('progressing_hard', True)):
                controller.actor.load_state_dict(source)
                out = args.out / label
                out.mkdir()
                fit(*common, out, symmetric_rotation_progress=args.symmetric_rotation_progress,
                    prioritize_progress=prioritize)
        elif args.compare_world_model is not None:
            source = {key: value.detach().clone() for key, value in controller.actor.state_dict().items()}
            original = args.out / 'prior_model'
            original.mkdir()
            fit(*common, original, symmetric_rotation_progress=args.symmetric_rotation_progress)
            controller.actor.load_state_dict(source)
            updated = args.out / 'refreshed_model'
            updated.mkdir()
            updated_args = copy(args)
            updated_args.wm = args.compare_world_model
            fit(updated_args, controller, updated_model, updated_cmap, updated_payload, branch_model,
                starts.task, rewards, term_penalty, data, physical_obs, source_logits, updated,
                symmetric_rotation_progress=args.symmetric_rotation_progress)
        elif args.compare_imagination_horizon is not None:
            source = {key: value.detach().clone() for key, value in controller.actor.state_dict().items()}
            arms = [('short', args.horizon, None), ('long', args.compare_imagination_horizon, None)]
            if args.compare_wide_horizon_deg is not None:
                arms.append(('wide_only', args.compare_imagination_horizon, args.horizon))
            for label, horizon, near_horizon in arms:
                controller.actor.load_state_dict(source)
                arm_args = copy(args)
                arm_args.horizon = horizon
                out = args.out / label
                out.mkdir()
                fit(arm_args, *common[1:], out, symmetric_rotation_progress=args.symmetric_rotation_progress,
                    short_horizon_for_near=near_horizon)
        elif args.compare_source_kl is not None or args.compare_mean_source_kl is not None:
            source = {key: value.detach().clone() for key, value in controller.actor.state_dict().items()}
            if args.compare_mean_source_kl is None:
                arms = (('base_kl', args.max_source_kl, 0.), ('expanded_kl', args.compare_source_kl, 0.))
            else:
                mean, maximum = args.compare_mean_source_kl
                arms = (('maximum_kl', args.max_source_kl, 0.), ('mean_kl', maximum, mean))
            for label, limit, mean in arms:
                controller.actor.load_state_dict(source)
                arm_args = copy(args)
                arm_args.max_source_kl = limit
                arm_args.mean_source_kl = mean
                out = args.out / label
                out.mkdir()
                fit(arm_args, *common[1:], out, symmetric_rotation_progress=args.symmetric_rotation_progress)
        elif args.compare_terminal_success is not None:
            source = {key: value.detach().clone() for key, value in controller.actor.state_dict().items()}
            for label, value in (('short_return', None), ('terminal_success', terminal_success)):
                controller.actor.load_state_dict(source)
                out = args.out / label
                out.mkdir()
                fit(*common, out, symmetric_rotation_progress=args.symmetric_rotation_progress, terminal_success=value)
        elif args.compare_early_shape:
            source = {key: value.detach().clone() for key, value in controller.actor.state_dict().items()}
            original = args.out / 'late_shape'
            original.mkdir()
            fit(*common, original, symmetric_rotation_progress=args.symmetric_rotation_progress)
            controller.actor.load_state_dict(source)
            controller.actor.enable_early_shape(fixed24_geometry())
            updated = args.out / 'early_shape'
            updated.mkdir()
            fit(*common, updated, symmetric_rotation_progress=args.symmetric_rotation_progress)
        elif achieved is not None:
            source = {key: value.detach().clone() for key, value in controller.actor.state_dict().items()}
            arms = (('original_goals', None), ('achieved_goals', achieved))
            if achieved_progress is not None:
                arms = (('farthest', achieved), ('toward_goal', achieved_progress))
            for label, row_data in arms:
                controller.actor.load_state_dict(source)
                out = args.out / label
                out.mkdir()
                fit(*common, out, symmetric_rotation_progress=args.symmetric_rotation_progress, achieved=row_data)
        elif args.compare_coordinated_exploration is not None:
            source = {key: value.detach().clone() for key, value in controller.actor.state_dict().items()}
            for label, strength in (('deterministic', 0.), ('coordinated', args.compare_coordinated_exploration)):
                controller.actor.load_state_dict(source)
                out = args.out / label
                out.mkdir()
                fit(*common, out, symmetric_rotation_progress=args.symmetric_rotation_progress,
                    coordinated_exploration=strength)
        elif args.compare_kl_projection:
            source = {key: value.detach().clone() for key, value in controller.actor.state_dict().items()}
            for label, project in (('backtrack', False), ('projected', True)):
                controller.actor.load_state_dict(source)
                out = args.out / label
                out.mkdir()
                fit(*common, out, symmetric_rotation_progress=args.symmetric_rotation_progress, project_kl=project)
        elif args.compare_balanced_coverage:
            source = {key: value.detach().clone() for key, value in controller.actor.state_dict().items()}
            for label, balanced in (('native', False), ('balanced', True)):
                controller.actor.load_state_dict(source)
                out = args.out / label
                out.mkdir()
                fit(*common, out, symmetric_rotation_progress=args.symmetric_rotation_progress,
                    balanced_coverage=balanced)
        else:
            fit(*common, args.out, symmetric_rotation_progress=args.symmetric_rotation_progress)


if __name__ == '__main__':
    main()
