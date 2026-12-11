"""Distribution statistics for clipped encoder-frame motor commands."""
import math

import torch


def validate_motor(vec, term):
    from upstream_env import EncoderFrameDeltaAction
    if (type(term) is not EncoderFrameDeltaAction or term._ema_enabled or term.forced_raw is not None
            or not term.cfg.clip_to_joint_limits or term.cfg.scale != 1. or term.cfg.offset != 0.
            or vec.clip_actions is not None and vec.clip_actions < 1.
            or not torch.equal(term._delta_min, -term._delta_max)
            or not torch.all(torch.isfinite(term._delta_max) & (term._delta_max > 0.))):
        raise ValueError('Motor command likelihood requires unfiltered symmetric encoder-frame deltas')


def motor_event(action, cmd, measured, lead, lower, upper, delta):
    """Encode each channel as interior (0), lower/upper atom (-1/+1), or constant (2)."""
    if lead is not None:
        lower, upper = (measured - lead).clamp(lower, upper), (measured + lead).clamp(lower, upper)
    low = ((lower - cmd) / delta).clamp(-1., 1.)
    high = ((upper - cmd) / delta).clamp(-1., 1.)
    left = (action <= low) & (low > -1.)
    right = (action >= high) & (high < 1.)
    event = torch.where(low == high, 2, right.to(torch.int8) - left.to(torch.int8))
    # Only a genuine atom has an interior threshold in the open tanh range.
    threshold = torch.where(event == -1, low, torch.where(event == 1, high, 0.)).atanh()
    return event, threshold


def motor_latent_bounds(command, previous, measured):
    """Find the pre-tanh interval over which a joint target responds to actions."""
    previous, measured = previous.double(), measured.double()
    lo, hi = command.lo.double(), command.hi.double()
    lower = (measured - command.lead).clamp(lo, hi)
    upper = (measured + command.lead).clamp(lo, hi)
    minimum = command.dmin.double()
    span = command.dmax.double() - minimum
    origin = previous + minimum
    floor = (2. * (lower - origin) / span.clamp_min(1.e-12) - 1.).clamp(-1., 1.)
    ceiling = (2. * (upper - origin) / span.clamp_min(1.e-12) - 1.).clamp(-1., 1.)
    fixed = span <= 0.
    return floor.atanh(), torch.where(fixed, floor, ceiling).atanh()


def clipped_gaussian_kl(source, current, sigma, lower, upper):
    """Exact source-to-current KL after both Gaussians hit the same motor limits."""
    source, current = source.double(), current.double()
    atom_left, atom_right = torch.isfinite(lower), torch.isfinite(upper)
    low = torch.where(atom_left, lower, 0.)
    high = torch.where(atom_right, upper, 0.)
    a, b = (low - source) / sigma, (high - source) / sigma
    left = torch.special.log_ndtr(a)
    right = torch.special.log_ndtr(-b)
    p_left = torch.where(atom_left, left.exp(), 0.)
    p_right = torch.where(atom_right, right.exp(), 0.)
    left_kl = p_left * (left - torch.special.log_ndtr((low - current) / sigma))
    right_kl = p_right * (right - torch.special.log_ndtr((current - high) / sigma))
    mass = (1. - p_left - p_right).clamp_min(0.)
    norm = math.sqrt(2. * math.pi)
    density_left = torch.where(atom_left, (-.5 * a.square()).exp() / norm, 0.)
    density_right = torch.where(atom_right, (-.5 * b.square()).exp() / norm, 0.)
    shift = (source - current) / sigma
    interior = .5 * shift.square() * mass + shift * (density_left - density_right)
    return torch.where(lower < upper, (left_kl + right_kl + interior).clamp_min(0.), 0.)


def sampled_motor_event(term, action):
    if term.forced_raw is not None:
        raise ValueError('Motor command likelihood cannot use forced raw actions')
    data = term._entity.data
    q = data.joint_pos[:, term.target_ids] + data.encoder_bias[:, term.target_ids]
    lower, upper = term._joint_limits(slice(None))
    return motor_event(action, term._target, q, term._max_lead, lower, upper, term._delta_max)


def tail_log_prob(mean, sigma, event, threshold):
    # Flip the upper tail into a lower tail. Interior/constant channels have no atom to evaluate.
    z = torch.where(event == -1, threshold - mean, mean - threshold) / sigma
    return torch.special.log_ndtr(torch.where(event.abs() == 1, z, 0.))


def motor_ratio(raw_ratio, latent, mean, old_mean, sigma, event, threshold, old_tail):
    atom_ratio = tail_log_prob(mean, sigma, event, threshold) - old_tail
    old_square = ((latent - old_mean) / sigma).square()
    new_square = ((latent - mean) / sigma).square()
    channel = torch.where(event == 0, .5 * (old_square - new_square),
                          torch.where(event == 2, 0., atom_ratio))
    # Preserve the original reduction order and its gradient for an entirely interior sample.
    return torch.where((event != 0).any(-1), channel.sum(-1).clamp(-30, 30).exp(), raw_ratio)


def direct_rate_credit(cost, active, gamma_lambda):
    """Only this and the next action-change cost within this GAE window depend on the raw action."""
    direct = cost.clone()
    direct[:-1] += gamma_lambda * torch.where(active[1:], cost[1:], 0.)
    return direct
