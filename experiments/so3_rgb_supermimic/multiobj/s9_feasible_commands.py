"""Express a clipped joint target with the smallest equivalent normalized action change."""

import torch


def recenter_static_action(action, previous_command, lower, upper, delta_min, delta_max):
    """Canonicalize position-clipped actions using only the previous joint target.

    The lead limiter is another scalar clamp and its effective output range is
    contained in [lower, upper]. Removing excess target travel outside these
    bounds preserves the realized motor target for every measured joint pose.
    """
    delta_span = delta_max - delta_min
    requested = previous_command + delta_min + .5 * (action + 1.) * delta_span
    supported = torch.maximum(torch.minimum(requested, upper), lower)
    alternative = 2. * (supported - previous_command - delta_min) / delta_span.clamp_min(1.e-8) - 1.
    use = (requested != supported) & (delta_span > 1.e-8)
    return torch.where(use, alternative.clamp(-1., 1.), action)
