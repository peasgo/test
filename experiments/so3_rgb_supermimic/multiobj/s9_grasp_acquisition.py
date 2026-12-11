"""Training-only reward for initially acquiring distinct, persistent finger contacts."""

import math

import torch


DIGITS = ('thumb', 'index', 'middle', 'ring', 'little')
GRASP_REWARD = dict(capture_seconds=1.5, hold_seconds=.15, penetration_m=1.e-5,
                    stable_pair_once=1.5, thumb_in_stable_pair_once=.5)


class GraspAcquisition:
    """Create once per physical collection after reset. The visual actor never sees this state."""

    def __init__(self, env, object_geom, *, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Positive, finite control interval required')
        self.env = env
        self.object_geom = int(object_geom)
        self.window = int(math.floor(GRASP_REWARD['capture_seconds'] / dt + 1.e-7))
        self.hold = max(1, int(math.ceil(GRASP_REWARD['hold_seconds'] / dt - 1.e-7)))
        model = env.sim.mj_model
        if not 0 <= self.object_geom < model.ngeom or model.geom(self.object_geom).name.split('/')[-1] != 'cube_geom':
            raise ValueError('Expected the dynamic object collision geom')
        mapping = [-1] * model.ngeom
        for geom in range(model.ngeom):
            name = model.geom(geom).name
            if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            for digit, finger in enumerate(DIGITS):
                if name.startswith(f'robot/left_{finger}_'):
                    mapping[geom] = digit
                    break
        if not set(range(len(DIGITS))).issubset(mapping):
            raise ValueError('The hand must provide collision geometry for each of the five fingers')
        self.digit = torch.tensor(mapping, device=env.device)
        self.streak = torch.zeros((env.num_envs,len(DIGITS)), dtype=torch.int32, device=env.device)
        self.pair = self.streak[:,0].bool()
        self.thumb_pair = self.pair.clone()
        self.zeros = torch.zeros(env.num_envs, device=env.device)
        self.touch_count = torch.zeros_like(self.streak)

    def contacts(self):
        """True if any collision primitive on this finger penetrates the object's collision geom."""
        data = self.env.sim.data
        count = int(data.nacon[0])
        pairs = data.contact.geom[:count]
        worlds = data.contact.worldid[:count].long()
        first, second = pairs.unbind(1)
        has_object = (first == self.object_geom) | (second == self.object_geom)
        other = torch.where(first == self.object_geom, second, first).long()
        # The allocated contact buffer may contain padding that was not written this frame.
        # nacon limits reads to this physics step. The validity mask also rejects invalid slots.
        digits = self.digit[other.clamp(0, len(self.digit)-1)]
        valid = (has_object & (other >= 0) & (other < len(self.digit)) & (digits >= 0)
                 & (worlds >= 0) & (worlds < len(self.streak))
                 & (data.contact.dist[:count] < -GRASP_REWARD['penetration_m']))
        slots = worlds.clamp(0, len(self.streak)-1) * len(DIGITS) + digits.clamp_min(0)
        self.touch_count.zero_().view(-1).scatter_add_(0, slots, valid.to(torch.int32))
        return self.touch_count > 0

    def step(self, tick, eligible):
        """Call after the physics step using alive-before-step AND not-reset-after-step."""
        if tick >= self.window:
            return self.zeros
        touching = self.contacts() & eligible[:,None]
        self.streak = torch.where(touching, (self.streak + 1).clamp_max(self.hold), 0)
        stable = self.streak >= self.hold
        pair = stable.sum(1) >= 2
        thumb_pair = pair & stable[:,0]
        bonus = ((pair & ~self.pair).float() * GRASP_REWARD['stable_pair_once']
                 + (thumb_pair & ~self.thumb_pair).float() * GRASP_REWARD['thumb_in_stable_pair_once'])
        self.pair |= pair
        self.thumb_pair |= thumb_pair
        return bonus

    def summary(self, object_ids):
        object_ids = object_ids.detach().cpu()
        pair = self.pair.cpu()
        thumb = self.thumb_pair.cpu()
        def scores(mask):
            count = int(mask.sum())
            pairs = int(pair[mask].sum())
            thumb_pairs = int(thumb[mask].sum())
            return dict(trials=count, acquired_pair=pairs, acquired_thumb_pair=thumb_pairs,
                        mean_bonus=(GRASP_REWARD['stable_pair_once'] * pairs
                                    + GRASP_REWARD['thumb_in_stable_pair_once'] * thumb_pairs) / max(1, count))
        total = scores(torch.ones_like(object_ids, dtype=torch.bool))
        total['by_shape'] = {mesh:scores(object_ids == mesh) for mesh in object_ids.unique().tolist()}
        return total
