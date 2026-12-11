"""Preserve feasible components of an Adam proposal at the source-policy KL boundary."""

import torch


@torch.no_grad()
def project_source_kl(logits, observations, source_logits, params, previous, delta, limit, sigma, mean_limit=0.,
                      measure_kl=None):
    """Project against the worst proposed KL constraints, leaving the exact line search to the caller."""
    denominator = 2. * sigma**2
    def divergence(current, source, index=None):
        if measure_kl is not None:
            return measure_kl(current, source, index)
        return (current - source).square().sum(-1) / denominator

    proposed = divergence(logits(observations), source_logits)
    if not torch.isfinite(proposed).all():
        return delta, 0
    violated = (proposed > limit).nonzero().flatten()
    mean_violated = bool(mean_limit and proposed.mean() > mean_limit)
    if not len(violated) and not mean_violated:
        return delta, 0
    worst = violated[torch.topk(proposed[violated], min(4, len(violated))).indices]
    active = [index for index, parameter in enumerate(params) if parameter.requires_grad]
    if not active:
        return delta, 0
    for parameter, old in zip(params, previous, strict=True):
        parameter.copy_(old)

    with torch.enable_grad():
        trainable = [params[index] for index in active]
        constraints = []

        def add_constraint(kl, threshold, retain_graph=False):
            grads = torch.autograd.grad(kl, trainable, retain_graph=retain_graph, allow_unused=True)
            used = [(position, grad.detach()) for position, grad in zip(active, grads, strict=True) if grad is not None]
            if used:
                norm = sum(grad.square().sum() for _, grad in used)
                if torch.isfinite(norm) and norm > 1.e-16:
                    constraints.append((kl.detach(), threshold, used, norm))

        if len(worst):
            old_kl = divergence(logits(observations[worst]), source_logits[worst], worst)
            for index, kl in enumerate(old_kl.unbind(0)):
                add_constraint(kl, limit, retain_graph=index + 1 < len(worst))
        if mean_violated:
            add_constraint(divergence(logits(observations), source_logits).mean(), mean_limit)

    for _ in range(2):
        for kl, threshold, gradients, norm in constraints:
            rate = sum((delta[index] * grad).sum() for index, grad in gradients)
            # A small inward margin leaves room for curvature in the exact KL.
            excess = (kl + rate - .995 * threshold).clamp_min(0.)
            for index, grad in gradients:
                delta[index].sub_(grad * (excess / norm))
    for parameter, old, step in zip(params, previous, delta, strict=True):
        parameter.copy_(old + step)
    return delta, len(constraints)


@torch.no_grad()
def step_shape_heads(actor, optimizer, logits, observations, shapes, source_logits, rms_limit, kl_limit, sigma):
    """Apply a separate exact backtracking scale to each independent visual shape head."""
    params = (actor.shape_weight, actor.shape_bias)
    count = len(params[0])
    previous = [param.detach().clone() for param in params]
    old_action = actor(observations)
    optimizer.step()
    variations = [param - old for param, old in zip(params, previous, strict=True)]
    present = shapes.bincount(minlength=count) > 0
    scales = present.to(dtype=old_action.dtype)

    def apply():
        for param, old, delta in zip(params, previous, variations, strict=True):
            view = scales.reshape(count, *([1] * (param.ndim - 1)))
            param.copy_(torch.where(view > 0., old + view * delta, old))

    def measured():
        current = logits(observations)
        change = (current.tanh() - old_action).square().mean(-1).sqrt()
        divergence = (current - source_logits).square().sum(-1) / (2. * sigma**2)
        rms = change.new_zeros(count).scatter_reduce_(0, shapes, change, reduce='amax')
        kl = divergence.new_zeros(count).scatter_reduce_(0, shapes, divergence, reduce='amax')
        return rms, kl, divergence

    apply()
    proposed, _, _ = measured()
    for attempt in range(25):
        rms, kl, values = measured()
        invalid = (rms > rms_limit) | (kl > kl_limit) | ~torch.isfinite(rms) | ~torch.isfinite(kl)
        if not invalid.any():
            return dict(proposed_max_start_action_rms=float(proposed.nan_to_num().amax()),
                        max_start_action_rms=float(rms.amax()), max_source_policy_kl=float(kl.amax()),
                        mean_source_policy_kl=float(values.mean()), parameter_step_scale=float(scales.amax()),
                        changed_shape_heads=int((rms > 1e-5).sum()))
        if attempt == 23:
            scales[invalid] = 0.
        else:
            scales[invalid] *= .5
        apply()
    for param, old in zip(params, previous, strict=True):
        param.copy_(old)
    raise RuntimeError('Unable to retain a feasible update for the shape-specific Actor heads')
