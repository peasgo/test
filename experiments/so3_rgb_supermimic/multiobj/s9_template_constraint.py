"""Resolve the measured cube/prism template ambiguity from the fixed target class."""

import math

import torch


def template_conflict(selected, target):
    return ((selected == 8) & (target == 0)) | ((selected == 0) & (target == 8))


def fit_conflict(backend, baseline, selected, target, cost, prior, rgb, weight, center, rays, depth, correction):
    pair = template_conflict(selected, target)
    selected_rows = pair.nonzero().flatten()
    higher_evidence = torch.zeros_like(pair)
    constrained = torch.zeros_like(pair)
    strict_pose, constrained_pose = baseline.clone(), baseline.clone()
    refit_cost = cost.clone()
    if not len(selected_rows):
        return strict_pose, constrained_pose, pair, higher_evidence, constrained, refit_cost

    # Score the original pose and the observed alternate object-z branch on the
    # same RGB-D image, using only the template identified in the goal image.
    c, s = math.cos(math.pi / 6), math.sin(math.pi / 6)
    offset = baseline.new_tensor([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
    owners = selected_rows.repeat(2)
    candidates = torch.cat((baseline[selected_rows], baseline[selected_rows] @ offset))
    uncorrected = correction[owners].mT @ candidates
    candidate_center = (center[owners, None] @ (prior[owners].mT @ uncorrected)).squeeze(1)
    nominal = backend.core.base.dense.hand_from_camera
    fit, values = backend.core.ppf_solve(nominal.mT @ uncorrected, target[owners], rgb[owners], weight[owners],
        candidate_center, rays[owners], depth[owners], correction[owners])
    valid = fit.isfinite().all((1, 2)) & values.isfinite() & (weight[owners].sum((1, 2)) > .9)
    table = torch.where(valid, values, torch.inf).reshape(2, -1)
    best, branch = table.min(0)
    chosen = fit[branch * len(selected_rows) + torch.arange(len(selected_rows), device=fit.device)]
    higher_evidence[selected_rows] = (best + .06 < cost[selected_rows]) & (best < backend.accept_max)
    constrained[selected_rows] = (best < .65) & (best < cost[selected_rows] + .20)
    strict_pose[selected_rows] = torch.where(higher_evidence[selected_rows, None, None], chosen, baseline[selected_rows])
    constrained_pose[selected_rows] = torch.where(constrained[selected_rows, None, None], chosen, baseline[selected_rows])
    refit_cost[selected_rows] = best
    return strict_pose, constrained_pose, pair, higher_evidence, constrained, refit_cost
