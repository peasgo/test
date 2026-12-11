"""Diagnostics for the startup-aware yaw experiment.

Native reward terms are observed at the existing analytic/native parity call.
They already include the control timestep. The optional control probe uses the
actual imagination starts, without drawing another replay batch or changing
actor parameters. Its Jacobian is local action-to-target sensitivity, not a
world-model yaw-return gradient or proof of policy safety.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

from actor_observation import flatten
from command_governor import PROFILE
from resources import write
from upstream_runner import memory


def phase_boundaries(dt: float) -> tuple[int, int]:
    if dt <= 0:
        raise ValueError('Control timestep must be positive')
    schedule = PROFILE['startup']
    hold = round(schedule['hold_until_seconds'] / dt)
    active = round((schedule['hold_until_seconds'] + schedule['policy_blend_seconds']) / dt)
    return hold, active


class RewardPhaseAccumulator:
    """World-step weighted sums, split by the pre-transition episode age."""

    def __init__(self, dt: float = .05):
        self.dt = float(dt)
        self.hold_steps, self.active_steps = phase_boundaries(self.dt)
        self.counts = {name: 0 for name in ('hold', 'blend', 'active')}
        self.sums = {name: {} for name in self.counts}
        self.calls = 0

    @torch.no_grad()
    def observe(self, m, terms: dict, total=None):
        age = m['age'].detach().reshape(-1)
        names = list(terms)
        values = []
        for name in names:
            value = terms[name].detach().reshape(-1)
            if value.numel() != age.numel():
                raise ValueError(f'Reward term {name} is not one scalar per world')
            values.append(value)
        if not values:
            raise ValueError('Native reward decomposition is empty')
        total_value = sum(values) if total is None else total.detach().reshape(-1)
        if total_value.numel() != age.numel():
            raise ValueError('Total reward is not one scalar per world')
        names.append('total_reward')
        values.append(total_value)
        matrix = torch.stack(values, -1)
        masks = torch.stack((age < self.hold_steps,
                             (age >= self.hold_steps) & (age < self.active_steps),
                             age >= self.active_steps))
        # One small host transfer per native control, rather than a GPU sync for
        # every phase and term. Reductions do not retain training graphs.
        mask_values = masks.to(matrix.dtype)
        counts = mask_values.sum(-1)
        # Avoid TF32 matmul truncation: phase rewards are small enough that a
        # biased diagnostic reduction could obscure the active rotation signal.
        sums = (mask_values[:, :, None] * matrix[None, :, :]).sum(1)
        row = torch.cat((counts[:, None], sums), -1).double().cpu().tolist()
        if sum(int(numbers[0]) for numbers in row) != age.numel():
            raise FloatingPointError('Invalid episode age in reward phase diagnostic')
        for phase, numbers in zip(self.counts, row):
            if not all(math.isfinite(value) for value in numbers):
                raise FloatingPointError('Non-finite native phase reward diagnostic')
            self.counts[phase] += int(numbers[0])
            dest = self.sums[phase]
            for name, value in zip(names, numbers[1:]):
                dest[name] = dest.get(name, 0.) + value
        self.calls += 1

    def flat_metrics(self):
        result = {}
        for phase, count in self.counts.items():
            prefix = f'reward_phase/{phase}'
            result[f'{prefix}/world_steps'] = count
            if count:
                for name, value in self.sums[phase].items():
                    result[f'{prefix}/{name}_sum'] = value
                    result[f'{prefix}/{name}_mean_step'] = value / count
                    result[f'{prefix}/{name}_mean_rate'] = value / count / self.dt
        return result

    def report(self):
        return dict(control_dt=self.dt, calls=self.calls,
                    phase_boundaries_steps=dict(hold_until=self.hold_steps,
                                                fully_active_from=self.active_steps),
                    phase_world_steps=dict(self.counts),
                    reward_step_sums={name: dict(value) for name, value in self.sums.items()},
                    units='Terms supplied by MDP already include dt; rates divide by dt once.')


def control_jacobian_probe(runner, start: dict):
    """Probe <=32 actual sampled starts, consuming no random numbers.

    Only a detached action leaf participates in this extra differentiation;
    actor parameter ``.grad`` buffers and normalization statistics are untouched.
    """
    if not start:
        raise ValueError('Control probe requires the current real replay starts')
    x = start['x'][:32].detach()
    packed = start['m'][:32].detach()
    history = start['history'][:32].detach()
    env_ids = start['env'][:32]
    if len(x) == 0:
        raise ValueError('Control probe cannot use an empty batch')
    m = memory(x, packed)
    bias = runner.bias[env_ids].detach()
    with torch.no_grad():
        action = runner.actor(flatten(history), noise=0.).detach()
    with torch.enable_grad():
        action = action.requires_grad_(True)
        target, _ = runner.control(action, x, m, bias)
        derivative = (torch.autograd.grad(target.sum(), action, allow_unused=True)[0]
                      if target.requires_grad else None)
    if derivative is None:
        derivative = torch.zeros_like(action)
    age = m['age'].reshape(-1)
    previous = torch.where((age < 1)[:, None], m['yaw_reset_q'] + bias, m['c1'])
    hold, active = phase_boundaries(runner.env.step_dt)
    values = dict(
        sample_worlds=len(x),
        nonzero_action_target_jacobian_fraction=float((derivative.abs() > 1e-12).float().mean()),
        mean_absolute_action_target_jacobian=float(derivative.abs().mean()),
        action_absolute_mean=float(action.detach().abs().mean()),
        target_delta_absolute_mean_rad=float((target.detach() - previous).abs().mean()),
        target_delta_absolute_max_rad=float((target.detach() - previous).abs().max()),
        starts_hold_fraction=float((age < hold).float().mean()),
        starts_blend_fraction=float(((age >= hold) & (age < active)).float().mean()),
        starts_active_fraction=float((age >= active).float().mean()))
    if not all(math.isfinite(value) for value in values.values()):
        raise FloatingPointError('Non-finite action-to-target Jacobian diagnostic')
    return {f'control_probe/{key}': value for key, value in values.items()}


def _append_json(path, value):
    with Path(path).open('a') as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


class DiagnosticsMixin:
    """Observe existing collection and actor updates without replacing them."""

    def collect(self, steps, noise):
        accumulator = RewardPhaseAccumulator(self.env.step_dt)
        # Restore the exact instance override state, including on exceptions.
        namespace = vars(self.mdp)
        had_override = 'rewards' in namespace
        old_override = namespace.get('rewards')
        original = self.mdp.rewards

        def captured_rewards(*args, **kwargs):
            value = original(*args, **kwargs)
            m = args[1] if len(args) > 1 else kwargs['m']
            accumulator.observe(m, value[2], total=value[0])
            if steps >= self.cfg.warmup_steps and accumulator.calls % 64 == 0:
                self.callback(collected_phase_world_steps=dict(accumulator.counts))
            return value

        self.mdp.rewards = captured_rewards
        try:
            result = super().collect(steps, noise)
        finally:
            if had_override:
                self.mdp.rewards = old_override
            else:
                del self.mdp.rewards
        # One parity call per native collection step is the expected observer
        # location. Failing this check prevents mislabeled imagined diagnostics.
        if accumulator.calls != steps:
            raise RuntimeError(f'Expected {steps} native reward captures, got {accumulator.calls}')
        metrics = accumulator.flat_metrics()
        result.update(metrics)
        report = dict(unix=time.time(), iteration=self.iteration,
                      transitions=self.transitions, **accumulator.report())
        self.latest_reward_phase_report = report
        # Full warmup and logged iterations get a durable decomposition; the
        # latest live snapshot exposes every collected block without growing a
        # large append-only file for every 2-3 step training collection.
        if steps >= self.cfg.warmup_steps or self.iteration % self.cfg.log_interval == 0:
            _append_json(self.folder / 'native_reward_phases.jsonl', report)
        live_path = self.folder / 'live_metrics.json'
        live = json.loads(live_path.read_text())
        live.update(metrics)
        write(live_path, live)
        return result

    def policy_update(self):
        result = super().policy_update()
        gradients = [parameter.grad.detach() for parameter in self.actor.parameters()
                     if parameter.grad is not None]
        if not gradients:
            raise RuntimeError('Actor update returned without parameter gradients')
        elements = sum(value.numel() for value in gradients)
        squared = torch.stack([value.float().square().sum() for value in gradients]).sum()
        absolute = torch.stack([value.float().abs().sum() for value in gradients]).sum()
        nonzero = torch.stack([value.count_nonzero() for value in gradients]).sum()
        result.update(actor_gradient_l2=float(squared.sqrt()),
                      actor_gradient_mean_absolute=float(absolute / elements),
                      actor_gradient_nonzero_fraction=float(nonzero / elements))
        sampling = getattr(self.replay, 'last_start_diagnostics', None)
        if sampling is None:
            sampling = getattr(self.replay, 'last_start_sampling', {})
        result.update(sampling)
        if self.iteration % self.cfg.log_interval == 0:
            start = getattr(self.replay, 'last_start_probe', None)
            if start is None:
                raise RuntimeError('Current replay starts missing for control sensitivity probe')
            metrics = control_jacobian_probe(self, start)
            result.update(metrics)
            _append_json(self.folder / 'control_jacobian.jsonl',
                         dict(unix=time.time(), iteration=self.iteration,
                              source='current native-replay imagination starts',
                              scope='Local action-to-target Jacobian; not a yaw-return gradient.',
                              **metrics))
        return result
