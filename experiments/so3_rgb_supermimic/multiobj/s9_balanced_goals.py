"""Stratify full-angle collection and imagined starts across fixed24 objects."""

import torch


ANGLE_BINS = 4
SHAPES = 24


def shape_balanced_quantiles(mesh, uniform, generator):
    """Spread each shape's independent goal draws over the full unit interval."""
    quantiles = torch.empty_like(uniform)
    for shape in mesh.unique().tolist():
        indices = (mesh == shape).nonzero().flatten()
        count = len(indices)
        order = torch.randperm(count, device=mesh.device, generator=generator)
        quantiles[indices] = (order + uniform[indices]) / count
    return quantiles


def goal_groups(shape, opening_deg, lower, upper):
    bucket = ((opening_deg - lower) * ANGLE_BINS / (upper - lower)).long().clamp(0, ANGLE_BINS - 1)
    return shape * ANGLE_BINS + bucket


class BalancedStarts:
    """Sample nonempty shape/angle groups uniformly, then select a start in each group."""

    def __init__(self, groups, indices):
        order = groups[indices].argsort()
        self.indices = indices[order]
        counts = groups[indices].bincount(minlength=SHAPES * ANGLE_BINS)
        keep = counts > 0
        self.offsets = (counts.cumsum(0) - counts)[keep]
        self.counts = counts[keep]
        if not len(self.counts):
            raise ValueError('Cannot balance a collection without eligible starts')

    def sample(self, count):
        device = self.indices.device
        groups = torch.randint(len(self.counts), (count,), device=device)
        relative = (torch.rand(count, device=device) * self.counts[groups]).long()
        return self.indices[self.offsets[groups] + relative]
