"""Sample an image-goal direction from orientations achieved in earlier physical episodes."""
import hashlib
import io
import math

import numpy as np
import torch


def sector(axes):
    """The donor protocol numbers positive/negative X, then Y, then Z."""
    dim = np.abs(axes).argmax(-1)
    return 2 * dim + (np.take_along_axis(axes, dim[..., None], axis=-1)[..., 0] < 0)


def select(bank, x, shape, uniform_axis, theta, seed, world, *, preserve_sector=False):
    """Apply the tested two-consecutive-pose donor matching rule to one opening."""
    rot_dist = 2 * np.rad2deg(np.arccos(np.abs(bank['opening_q'] @ x[66:70]).clip(0, 1)))
    dpos = np.linalg.norm(bank['opening_p'] - x[63:66], axis=1) * 1000
    dj = np.sqrt(np.mean((bank['opening_j'] - x[:21])**2, axis=1))
    matched = np.flatnonzero((bank['shape'] == shape) & (rot_dist <= 15) & (dpos <= 5) & (dj <= .1))
    meta = dict(matched_starts=len(matched), eligible_donors=0, fallback=True)
    if not len(matched):
        return uniform_axis, meta
    q = bank['achieved'][matched]
    a, b = q[:, :-1], q[:, 1:]
    dot = np.sum(a*b, axis=-1)
    mid = a + b * np.where(dot[:, :, None] < 0, -1., 1.)
    mid /= np.linalg.norm(mid, axis=-1, keepdims=True).clip(1e-8)
    mid = np.where(mid[:, :, :1] < 0, -mid, mid)
    axis = mid[:, :, 1:] / np.linalg.norm(mid[:, :, 1:], axis=-1, keepdims=True).clip(1e-8)
    mag = np.deg2rad(theta) / 2
    target = np.concatenate((np.full_like(axis[:, :, :1], np.cos(mag)), np.sin(mag)*axis), axis=-1)
    max_gap = np.maximum(np.abs(2*np.rad2deg(np.arccos(a[:, :, 0].clip(0, 1))) - theta),
                         np.abs(2*np.rad2deg(np.arccos(b[:, :, 0].clip(0, 1))) - theta))
    ok = bank['ok'][matched]
    ok = (ok[:, :-1] & ok[:, 1:] & (np.abs(dot) >= np.cos(np.deg2rad(4))) & (max_gap <= 5)
          & (np.abs((a*target).sum(-1)) >= np.cos(.25/2)) & (np.abs((b*target).sum(-1)) >= np.cos(.25/2)))
    if preserve_sector:
        # Restrict witness ticks before choosing the closest matching angle for each donor.
        ok &= sector(axis) == sector(uniform_axis)
    ids = np.flatnonzero(ok.any(1))
    meta['eligible_donors'] = len(ids)
    if not len(ids):
        return uniform_axis, meta
    tick = np.where(ok[ids], max_gap[ids], np.inf).argmin(1)
    sectors = sector(axis[ids, tick])
    counts = np.bincount(sectors, minlength=6)
    allowed = counts >= 2 if (counts >= 2).any() else counts > 0
    probabilities = np.sqrt(counts) * allowed
    rng = np.random.default_rng(np.random.SeedSequence([seed, world, 78191]))
    pick_sector = int(rng.choice(6, p=probabilities/probabilities.sum()))
    local = int(rng.choice(np.flatnonzero(sectors == pick_sector)))
    i, j = ids[local], tick[local]
    chosen = matched[i]
    meta.update(fallback=False, donor_seed=int(bank['seed'][chosen]), donor_world=int(bank['world'][chosen]),
                donor_update=int(bank['update'][chosen]), donor_sample_ticks=[int(j+1), int(j+2)],
                max_angle_magnitude_difference_deg=float(max_gap[i, j]),
                initial_pose_rotation_difference_deg=float(rot_dist[chosen]),
                initial_center_difference_mm=float(dpos[chosen]), initial_joint_rms_difference_rad=float(dj[chosen]),
                sector_support=counts.tolist())
    return axis[i, j], meta


class AchievedGoalAttempts:
    def __init__(self, shapes, rows):
        self.shapes = [str(int(k)) for k in np.unique(shapes)]
        self.rows = rows

    def summary(self, succeeded):
        hits = succeeded.detach().cpu().numpy()
        rows = [dict(attempt, success=bool(hits[attempt['world']])) for attempt in self.rows]

        def count(records):
            fallback = sum(row['fallback'] for row in records)
            successful = sum(row['success'] for row in records)
            fallback_successful = sum(row['fallback'] and row['success'] for row in records)
            return dict(attempted=len(records), replaced=len(records)-fallback, fallback=fallback,
                        successful=successful, replaced_successful=successful-fallback_successful,
                        fallback_successful=fallback_successful)

        by_shape = {k: count([row for row in rows if str(row['shape']) == k]) for k in self.shapes}
        return dict(**count(rows), by_shape=by_shape, attempts=rows)


class AchievedGoalBank:
    def __init__(self, path):
        # Hash and decode the same bytes so a newly published bank cannot be mixed with a prior digest.
        data = path.read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            fields = ('shape', 'opening_q', 'opening_p', 'opening_j', 'achieved', 'ok', 'seed', 'update', 'world')
            self.bank = {name:archive[name] for name in fields}
        bank = self.bank
        n = len(bank['shape'])
        if (any(bank[k].shape != (n,) for k in ('shape', 'seed', 'update', 'world'))
                or any(bank[k].shape != (n, w) for k, w in (('opening_q', 4), ('opening_p', 3), ('opening_j', 21)))
                or bank['achieved'].ndim != 3 or bank['achieved'].shape[0] != n
                or bank['achieved'].shape[2] != 4 or bank['ok'].shape != bank['achieved'].shape[:2]
                or bank['ok'].dtype != np.bool_):
            raise ValueError('Incompatible achieved-goal bank arrays')
        self.covered = np.unique(bank['shape'])

    def sample(self, initial_raw, objects, axes, angle_rad, curriculum_mask, seed, *, preserve_sector=False):
        """Retain the sampled angle and every noneligible axis. Only the target renderer consumes the result."""
        shape = objects.detach().cpu().numpy()
        eligible = (curriculum_mask & (angle_rad >= math.radians(25)) & (angle_rad <= math.radians(45)))
        worlds = np.flatnonzero(eligible.cpu().numpy() & np.isin(shape, self.covered))
        rows = []
        if not len(worlds):
            return axes, AchievedGoalAttempts(shape, rows)
        ids = torch.as_tensor(worlds, device=axes.device)
        states = initial_raw.detach().index_select(0, ids).cpu().numpy()
        ordinary = axes.detach().index_select(0, ids).cpu().numpy()
        degrees = angle_rad.detach().index_select(0, ids).rad2deg().cpu().numpy()
        replaced_worlds, new_axes = [], []
        for i, w in enumerate(worlds.tolist()):
            original = ordinary[i]
            axis, match = select(self.bank, states[i], int(shape[w]), original, float(degrees[i]),
                                 seed, w, preserve_sector=preserve_sector)
            if not match['fallback']:
                axis = axis / np.linalg.norm(axis)
                replaced_worlds.append(w)
                new_axes.append(axis)
            rows.append(dict(world=w, shape=int(shape[w]), angle_deg=float(degrees[i]),
                             uniform_axis=original.tolist(), selected_axis=axis.tolist(), **match))
        if replaced_worlds:
            axes = axes.clone()
            replacement = torch.as_tensor(np.stack(new_axes), dtype=axes.dtype, device=axes.device)
            axes.index_copy_(0, torch.tensor(replaced_worlds, device=axes.device), replacement)
        return axes, AchievedGoalAttempts(shape, rows)
