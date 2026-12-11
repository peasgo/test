"""Optional dense-reward adjustment for the physical image-goal PPO rollout."""
import math

import torch

from so3_rgb_task import REW_NAMES


PROGRESS_REWARD = dict(fade_start_deg=20., fade_end_deg=30., negative_clip_multiplier=3.)
ROTATION_PROGRESS_DURING_SHIFT = dict(full_credit_mm=35., original_credit_mm=55.)
PPO_HIT_BONUS = 25.
PPO_TERMINATION_PENALTY = 19.


def integrate_reward(rate, dt, hit, early_stop, *, hit_bonus, termination_penalty):
    """Integrate reward rates once and add first-hit and early-stop events."""
    return rate * dt + hit_bonus * hit - termination_penalty * early_stop


def first_goal_potential(error, remaining_fraction, hit_bonus):
    """A bounded potential that vanishes at the physical deadline."""
    return .5 * hit_bonus * (1. - error / math.pi) * remaining_fraction


def first_goal_reward(previous_error, next_error, tick, steps, reached, done, hit_bonus):
    """For gamma=1, the episode sum is hit_bonus * first_hit minus the initial potential."""
    before = first_goal_potential(previous_error, (steps - tick) / steps, hit_bonus)
    after = first_goal_potential(next_error, (steps - tick - 1) / steps, hit_bonus)
    return hit_bonus * reached + torch.where(done | reached, 0., after) - before


def symmetric_rotation_rate(previous_error, next_error, task):
    """Use the same signed angular potential in physical and imagined rollouts."""
    return task.w_prog * (previous_error - next_error) / task.dt


def progress_reward_delta(terms, previous_error, next_error, position_drift_m, task, *, symmetric_rotation=False):
    """Change the QR reward rate before integration over the control period."""
    lo = math.radians(PROGRESS_REWARD['fade_start_deg'])
    hi = math.radians(PROGRESS_REWARD['fade_end_deg'])
    x = ((next_error - lo) / (hi - lo)).clamp(0., 1.)
    far = x.square() * (3. - 2. * x)
    position_gate = .25 + .75 * torch.sigmoid((.025 - position_drift_m) / .005)
    linear_alignment = task.w_align * (1. - next_error/math.pi) * position_gate
    remove_static = far * (terms[..., REW_NAMES.index('alive_bonus')] + linear_alignment)

    old_rate = terms[..., REW_NAMES.index('rot_progress')]
    if symmetric_rotation:
        # SO(3) error is in [0, pi]. The integrated angular term sums to
        # w_prog * (initial_error - final_error), even through a detour.
        return symmetric_rotation_rate(previous_error, next_error, task) - old_rate - remove_static
    speed = (previous_error - next_error) / task.dt
    negative_rate = task.w_prog * speed.clamp_min(-PROGRESS_REWARD['negative_clip_multiplier'] * task.omega_clip)
    return torch.where(speed < 0., negative_rate - old_rate, 0.) - remove_static


def rotation_progress_during_shift(terms, position_drift_m, done):
    """Restore positive rotation credit during nonterminal object translations."""
    lo = ROTATION_PROGRESS_DURING_SHIFT['full_credit_mm'] / 1000.
    hi = ROTATION_PROGRESS_DURING_SHIFT['original_credit_mm'] / 1000.
    x = ((position_drift_m - lo) / (hi - lo)).clamp(0., 1.)
    restore = 1. - x.square() * (3. - 2. * x)
    position_gate = .25 + .75 * torch.sigmoid((.025 - position_drift_m) / .005)
    positive = terms[..., REW_NAMES.index('rot_progress')].clamp_min(0.)
    return torch.where(done, 0., positive * (position_gate.reciprocal() - 1.) * restore)
