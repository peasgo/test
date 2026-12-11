"""Adjust a subset of training goal angles using successes for each fixed shape."""

import torch


SIGNED_AXES = ('-x', '+x', '-y', '+y', '-z', '+z')
HARD_SHAPE_IDS = (6, 17, 18, 19, 22)
HARD_SHAPE_MID_RANGE_DEG = (45., 105.)


def hard_shape_mid_slots(objects, course_slots, update):
    """Use three in four curriculum slots for mid-angle practice on each hard shape."""
    shape = objects[:, None] == objects.new_tensor(HARD_SHAPE_IDS)
    course = shape & course_slots[:, None]
    rank = course.cumsum(0) - 1
    return (course & ((rank + update) % 4 != 0)).any(-1)


def hard_shape_mix(worlds, update, device):
    """Half all fixed shapes, half hard shapes; balance both goal ranges within each pool."""
    phase = update - 1
    uniform_worlds = (worlds + phase % 2) // 2
    slots = torch.arange(worlds, device=device)
    uniform = slots[:uniform_worlds]
    # Preserve the original objects and curriculum per slot for complete groups of 24.
    # In small batches rotate which shapes receive the extra partial group.
    offset = 0 if uniform_worlds and uniform_worlds % 24 == 0 else phase // 2
    uniform_shapes = (uniform + offset) % 24
    uniform_course = (uniform // 24 + uniform_shapes + update) % 2 == 0

    hard = slots[uniform_worlds:] - uniform_worlds
    # When both pools have odd size, give their extra slots opposite goal ranges.
    parity = (uniform_worlds // 24 + offset + update + uniform_worlds) % 2
    hard_course = (hard + parity) % 2 == 0
    full_count = (len(hard) + parity) // 2
    # Deal full-range slots then curriculum slots from one cyclic list. Counts differ
    # by at most one across the five shapes in each range and in their union.
    ordinal = hard // 2 + hard_course.long() * full_count
    pool = torch.tensor(HARD_SHAPE_IDS, device=device)
    hard_shapes = pool[(ordinal + phase // 2) % len(pool)]
    return torch.cat((uniform_shapes, hard_shapes)), torch.cat((uniform_course, hard_course))


def signed_dominant_axis(axes):
    """Dominant signed component of the hand-frame axis used to left-multiply the initial pose."""
    component = axes.abs().argmax(dim=-1)
    value = axes.gather(-1, component.unsqueeze(-1)).squeeze(-1)
    return 2 * component + (value >= 0).long()


class ShapeGoalCurriculum:
    def __init__(self, high_deg, *, allow_nearer=False, by_axis=False):
        self.high_deg = high_deg
        self.initial_ceiling = min(45., high_deg)
        self.lowest_ceiling = min(28., high_deg) if allow_nearer else self.initial_ceiling
        self.by_axis = by_axis
        shape = (24, len(SIGNED_AXES)) if by_axis else (24,)
        self.ceiling = torch.full(shape, self.initial_ceiling)
        self.trials = torch.zeros(shape, dtype=torch.long)
        self.hits = torch.zeros_like(self.trials)

    def _groups(self, objects, axes):
        if not self.by_axis:
            return objects
        if axes is None or axes.shape != (*objects.shape, 3):
            raise ValueError('Provide the sampled hand-frame target axis for each object')
        return objects * len(SIGNED_AXES) + signed_dominant_axis(axes)

    def sample_ceiling(self, objects, round_index, *, axes=None, selected=None):
        if selected is None:
            # Ordinary fixed24 assigns replicas 0..23, 0..23, ... at reset.
            replica = torch.arange(len(objects), device=objects.device) // 24
            selected = (replica + objects + round_index) % 2 == 0
        per_shape = self.ceiling.flatten().to(objects.device)[self._groups(objects, axes)]
        return torch.where(selected, per_shape, self.high_deg), selected

    def lower_bound(self, minimum, upper):
        if self.lowest_ceiling == self.initial_ceiling:
            return minimum
        # Only struggling shapes' curriculum replicas enter the shorter interval.
        # The standard 25–180 degree population keeps its full original range.
        return (minimum * upper / self.initial_ceiling).clamp(min=min(18., minimum), max=minimum)

    def update(self, objects, selected, successful, *, axes=None):
        groups = self._groups(objects, axes)[selected].detach().cpu()
        won = successful[selected].detach().cpu()
        self.trials += torch.bincount(groups, minlength=self.trials.numel()).view_as(self.trials)
        self.hits += torch.bincount(groups[won], minlength=self.hits.numel()).view_as(self.hits)
        ready = self.trials >= 16
        rate = self.hits / self.trials.clamp_min(1)
        self.ceiling[ready & (rate >= .625)] += 20.
        self.ceiling[ready & (rate <= .25)] -= 10.
        self.ceiling.clamp_(self.lowest_ceiling, self.high_deg)
        self.hits[ready] = 0
        self.trials[ready] = 0

    def state_dict(self):
        return dict(ceiling=self.ceiling, trials=self.trials, hits=self.hits)

    def load_state_dict(self, data):
        for key, target in self.state_dict().items():
            if data[key].shape != target.shape:
                raise ValueError(f'Curriculum checkpoint has incompatible {key} shape')
            target.copy_(data[key].cpu())
