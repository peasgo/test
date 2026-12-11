"""Matched physical action interventions for the S9 multi-object dynamics fit."""

from hashlib import file_digest, sha256

import torch
from torch.nn import functional as F

from fit_s9_hindsight import read_pair
from fit_s9_onpolicy_rotation import baseline_context, old_forecast, paired_score
from so3_rgb_task import matrix_to_quat, quat_to_matrix, rot6d_to_matrix, state_quat_to_rot6d
from so3_task import geodesic_error


HAND_TRAIN_SEEDS = (857131, 857197, 857269, 857321, 857413, 857491, 857563, 857639)
HAND_HELDOUT_SEEDS = (857713, 857789)


def scene_signatures(state, xi):
    # Include physical parameters as well as the object and hand pose/velocities.
    # Rounding makes this second check independent of harmless float epsilon differences.
    rows = torch.cat((state, xi), dim=-1).mul(10000).round().to(torch.int64).contiguous().numpy()
    return {sha256(row.tobytes()).digest() for row in rows}


def visual_pair(folder, seed, source):
    model, cmap, physics = source
    a, b, matched = read_pair(folder, seed)
    for key in ('joint_names', 'target_ids', 'context_columns', 'step_dt'):
        if a[key] != b[key]:
            raise ValueError(f'Differing fork metadata in {key} for {seed}')
    if not torch.equal(a['object_context'], b['object_context']):
        raise ValueError(f'Differing shape descriptors at seed {seed}')
    names = [n.removeprefix('dof_armature[robot/').removesuffix('][0]') for n in a['context_columns']
             if n.startswith('dof_armature[robot/')]
    if [names[i] for i in a['target_ids']] != a['joint_names']:
        raise ValueError(f'Physical joint order mismatch in whole-hand fork {seed}')
    t, h = a['shared_steps'], 4
    keep = matched & a['active'][t] & a['active'][t+h] & b['active'][t+h]
    if not keep.any() or a['horizon'] != h or a['step_dt'] != physics['meta']['step_dt']:
        raise ValueError(f'Missing matched physical H4 in {seed}')
    norm, bias = baseline_context(a, a['physical_context'], physics)
    max_cmd_err = 0.
    for arm in (a,b):
        states = state_quat_to_rot6d(arm['physical_state'][t:t+h+1,keep])
        predicted_cmd = cmap(states[:-1,...,model.sl.cmd], arm['action'][t:t+h,keep],
                             states[:-1,...,model.sl.jq] + bias[keep])
        residual = (predicted_cmd - states[1:,...,model.sl.cmd]).abs()
        if not torch.isfinite(residual).all() or residual.max() > 2e-6:
            raise ValueError(f'Executed 21-joint actions do not reproduce the recorded commands in {seed}')
        max_cmd_err = max(max_cmd_err, float(residual.max()))
    joint_states = torch.stack([state_quat_to_rot6d(z['physical_state'][t,keep]) for z in (a,b)], 1)
    actions = torch.stack([z['action'][t:t+h, keep].transpose(0,1) for z in (a,b)], 1)
    end = torch.stack([state_quat_to_rot6d(z['physical_state'][t+h,keep])[:,66:72] for z in (a,b)], 1)
    row = dict(s=joint_states, action=actions, end=end, xi=norm[keep], bias=bias[keep], goal=a['goal_physical'][keep])
    files = []
    for sign in (1,-1):
        path = folder/f's{seed}_{sign:+}.pt'
        with path.open('rb') as stream:
            files.append(dict(path=str(path), sha256=file_digest(stream, 'sha256').hexdigest()))
    audit = dict(seed=seed, files=files, matched_rollins=int(matched.sum()), total=a['worlds'], survived_pairs=int(keep.sum()),
                 actor_sha256=a['actor_sha256'], shared_steps=t, strength=a['strength'], horizon=h,
                 joint_names=a['joint_names'], target_ids=a['target_ids'], max_command_error_rad=max_cmd_err)
    return row, audit


@torch.no_grad()
def score_visual_pairs(source, shards):
    all_scores = []
    by_seed = {}
    selected_gains = {}
    for seed, row in shards.items():
        q = matrix_to_quat(rot6d_to_matrix(row['end']))
        p = torch.stack([old_forecast(source, row['s'][:,arm], row['action'][:,arm], row['xi'], row['bias'])
                         for arm in (0,1)], 1)
        def advantage(rotations):
            return (geodesic_error(rotations[:,1], row['goal']) - geodesic_error(rotations[:,0], row['goal'])).rad2deg()
        scores = (advantage(q), advantage(p), geodesic_error(q.flatten(0,1), p.flatten(0,1)).rad2deg())
        by_seed[str(seed)] = paired_score(*scores)
        selected_gains[str(seed)] = (scores[0] * scores[1].sign() * .5).tolist()
        all_scores.append(scores)
    return dict(pooled=paired_score(*(torch.cat(s) for s in zip(*all_scores))), by_seed=by_seed,
                physical_selected_gain_deg_by_trial=selected_gains)


def compare_selections(before, after):
    changes = {}
    for seed, old in before['physical_selected_gain_deg_by_trial'].items():
        new = after['physical_selected_gain_deg_by_trial'][seed]
        changes[seed] = torch.tensor(new) - torch.tensor(old)
    delta = torch.cat(list(changes.values()))
    rng = torch.Generator().manual_seed(583715)
    # Resample matched worlds within each of the two new seeds. This quantifies
    # trial variation conditional on these seeds; do not extrapolate to all seeds.
    draws = [v[torch.randint(len(v), (4000, len(v)), generator=rng)] for v in changes.values()]
    bounds = torch.cat(draws, 1).mean(1).quantile(torch.tensor([.025,.975])).tolist()
    return dict(trials=len(delta), improved=int((delta > 1e-5).sum()), worse=int((delta < -1e-5).sum()),
                mean_physical_gain_change_deg=float(delta.mean()), matched_trial_bootstrap95_deg=bounds,
                by_seed_mean_deg={k:float(v.mean()) for k,v in changes.items()})


def load_contact_pairs(source, root, pilot, context_dir, train, heldout, fork_seeds, horizon,
                       whole_hand_train=None, whole_hand_heldout=None):
    model, _, physics = source
    if horizon != 4:
        raise ValueError('The matched physical intervention objective is calibrated for four ticks')
    reference = root/'live_pose_20261204/direct_sm/branch_wm/data'
    shards = []
    provenance = []
    sets = {'ppo_train':set(), 'ppo_heldout':set(), 'native_train':set(), 'native_validation':set(), 'visual_forks':set()}
    for role, collection in [('ppo_train', train), ('ppo_heldout', heldout)]:
        for shard in collection:
            sets[role].update(scene_signatures(shard['s'][0], shard['xi']))
    occupied = {z['info']['seed'] for z in train + heldout}
    for split, seeds in [('train', range(12071, 12077)), ('val', (12081, 12082))]:
        for seed in seeds:
            if seed in occupied or seed in fork_seeds:
                raise ValueError(f'Overlapping physical intervention seed {seed}')
            occupied.add(seed)
            path = reference/split/str(seed)/'branches.pt'
            with path.open('rb') as stream:
                digest = file_digest(stream, 'sha256').hexdigest()
                stream.seek(0)
                p = torch.load(stream, map_location='cpu', weights_only=True)
            m = p['meta']
            n_physical = len(physics['cnames'])
            if (m['seed'] != seed or m['context_normalized'] or m['context_columns'][:n_physical] != physics['cnames']
                    or m['context_columns'][n_physical:] != ['bbox_x','bbox_y','bbox_z','mass','Ixx_x1e4','Iyy_x1e4','Izz_x1e4',
                                                             'friction','sphericity','flatness','elongation','volume_cbrt']
                    or not torch.equal(p['ctx'][:, n_physical:], p['obj_xi'])):
                raise ValueError(f'Unexpected matched-fork provenance in {path}')
            valid = p['alive'][:, :, horizon-1].all(0)
            xi = (p['ctx'][valid] - physics['c_mu']) / physics['c_sd']
            start = p['start_state'][:, valid]
            tag = 'native_train' if split == 'train' else 'native_validation'
            sets[tag].update(scene_signatures(start[0], xi))
            if split == 'train':
                shards.append(dict(s=start.transpose(0, 1), action=p['action'][:, valid, :horizon].transpose(0, 1),
                                   end=p['next_state'][:, valid, horizon-1, model.sl.or6].transpose(0, 1),
                                   xi=xi, bias=p['encoder_bias'][valid]))
            provenance.append(dict(path=str(path), sha256=digest, role=tag, seed=seed, survived_pairs=int(valid.sum())))
    for seed in fork_seeds:
        a, _, matched = read_pair(pilot/'hindsight_pilot', seed)
        ti = a['shared_steps']
        state = state_quat_to_rot6d(a['physical_state'][ti])
        meta = torch.load(context_dir/f'physical_context_{seed}.pt', map_location='cpu', weights_only=True)
        norm, _ = baseline_context(meta, a['physical_context'], physics)
        sets['visual_forks'].update(scene_signatures(state[matched], norm[matched]))
    cols = tuple(shards[0])
    native = {k:torch.cat([z[k] for z in shards]) for k in cols}
    train_sources = [native]
    fresh = {}
    train_roles, eval_roles = ['ppo_train','native_train'], ['ppo_heldout','native_validation','visual_forks']
    if whole_hand_train is not None:
        if whole_hand_heldout is None:
            raise ValueError('Provide independent train and fresh-test whole hand fork directories')
        expected = torch.load(pilot/'hindsight_pilot'/f's{fork_seeds[0]}_+1.pt', map_location='cpu', weights_only=True)
        train_roles.append('whole_hand_train')
        eval_roles.append('whole_hand_fresh')
        for role, folder, seeds in [('whole_hand_train',whole_hand_train,HAND_TRAIN_SEEDS),
                                    ('whole_hand_fresh',whole_hand_heldout,HAND_HELDOUT_SEEDS)]:
            rows = []
            sets[role] = set()
            for seed in seeds:
                if seed in occupied or seed in fork_seeds:
                    raise ValueError(f'Overlapping whole-hand seed {seed}')
                occupied.add(seed)
                row, audit = visual_pair(folder, seed, source)
                for key in ('actor_sha256','shared_steps','strength'):
                    if audit[key] != expected[key]:
                        raise ValueError(f'Training and reference physical forks disagree on {key}')
                sets[role].update(scene_signatures(row['s'][:,0], row['xi']))
                provenance.append(dict(audit,role=role))
                if role == 'whole_hand_fresh':
                    fresh[seed] = row
                rows.append(row)
            if role == 'whole_hand_train':
                train_sources.append({k:torch.cat([z[k] for z in rows]) for k in cols})
    overlap = {f'{tr}__{ev}':len(sets[tr] & sets[ev]) for tr in train_roles for ev in eval_roles}
    if any(overlap.values()):
        raise ValueError(f'Physical starts cross the training and test partitions: {overlap}')
    report = dict(files=provenance, distinct_starts={k:len(v) for k,v in sets.items()},
                  train_test_scene_intersections=overlap, fingerprint='hand/object state and normalized physical context, rounded to 1e-4')
    return train_sources, report, fresh


def response_sampling_weights(hard_shape, response_deg, threshold_deg):
    groups = 2 * hard_shape.long() + (response_deg >= threshold_deg).long()
    counts = groups.bincount(minlength=4)
    return counts[groups].float().reciprocal(), counts


def object_angular_momentum(rotation, angular_velocity, principal_inertia):
    velocity = (rotation.mT @ angular_velocity.unsqueeze(-1)).squeeze(-1)
    return (rotation @ (principal_inertia * velocity).unsqueeze(-1)).squeeze(-1)


def matched_loss(source, contacts, batch_size, generator, angular_velocity_weight=0.,
                 contact_transition_weight=0., *, supervise_impulse=False):
    model, cmap, payload = source
    # The target is the measured movement difference caused by changing the
    # actions. Both arms preserve their own matched physical roll-in state.
    # Sample each action family equally. The same minibatch budget applies to
    # fits with and without whole-hand data, and the absolute-state RNG is separate.
    selected = []
    for j, pool in enumerate(contacts):
        n = batch_size // len(contacts) + int(j < batch_size % len(contacts))
        if not n:
            continue
        weight = pool.get('sampling_weight')
        if weight is None:
            i = torch.randint(len(pool['xi']), (n,), generator=generator)
        else:
            i = torch.multinomial(weight, n, replacement=True, generator=generator)
        selected.append({k: v[i] for k, v in pool.items() if k != 'sampling_weight'})
    data = {k:torch.cat([r[k] for r in selected]) for k in selected[0]}
    n = len(data['xi'])
    s = data['s'].flatten(0, 1)
    a = data['action'].flatten(0, 1)
    xi, bias = (data[k].repeat_interleave(2, dim=0) for k in ('xi','bias'))
    spin, paired_rotations = [], []
    contact_logits = []
    contact_states = data['contact_states'].flatten(0, 1) if contact_transition_weight else None
    trace_ticks = (1, 2, 4, 8) if 'rotation_quat' in data else ()
    impulse_ticks = ()
    momentum = []
    if supervise_impulse:
        impulse_mask = data['impulse_available']
        if impulse_mask.any():
            impulse_ticks = (1, 2, 4, 8)
            inertia = data['impulse_inertia'][impulse_mask]
    for tick, act in enumerate(a.unbind(1), 1):
        if contact_states is not None and tick < contact_states.shape[1]:
            s, _, logits = model.step(s, act, xi, cmap, bias=bias, return_contact_transition=True)
            contact_logits.append(logits)
        else:
            s, _ = model.step(s, act, xi, cmap, bias=bias)
        if angular_velocity_weight:
            spin.append(s[:, model.sl.ow].reshape(n, 2, 3))
        if tick in trace_ticks:
            paired_rotations.append(rot6d_to_matrix(s[:, model.sl.or6]).reshape(n, 2, 3, 3))
        if tick in impulse_ticks:
            labelled_states = s.reshape(n, 2, -1)[impulse_mask]
            rotation = rot6d_to_matrix(labelled_states[..., model.sl.or6])
            state_momentum = object_angular_momentum(rotation, labelled_states[..., model.sl.ow], inertia[:, None])
            momentum.append(state_momentum[:, 0] - state_momentum[:, 1])
    if trace_ticks:
        predicted = torch.stack(paired_rotations, dim=2)
        measured = quat_to_matrix(data['rotation_quat'][:, :, [tick - 1 for tick in trace_ticks]])
    else:
        predicted = rot6d_to_matrix(s[:, model.sl.or6]).reshape(n, 2, 3, 3)
        measured = rot6d_to_matrix(data['end'])
    def relative(r):
        return r[:, 0] @ r[:, 1].mT
    # Frobenius distance between the relative rotations is a smooth chordal SO(3) loss.
    # Three degrees makes the loss dimensionless in the range of the H4 physical effect.
    loss = .5 * (relative(predicted) - relative(measured)).square().sum((-2,-1)).mean() / .05236**2
    if angular_velocity_weight:
        estimated = torch.stack(spin, dim=2)
        observed = data['angular_velocity']
        spin_error = (estimated[:, 0] - estimated[:, 1]) - (observed[:, 0] - observed[:, 1])
        loss = loss + angular_velocity_weight * (
            spin_error / payload['state_err']['sw'].to(spin_error)).square().sum(-1).mean()
    if contact_states is not None:
        # Labels are pre-action snapshots, so action t predicts contact at
        # snapshot t+1. There is no contact label after the last recorded action.
        logits = torch.stack(contact_logits, dim=1)
        targets = contact_states[:, 1:].float()
        switched = contact_states[:, 1:] != contact_states[:, :-1]
        weights = 1. + 3. * switched
        contact_loss = (F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
                        * weights).sum() / weights.sum()
        loss = loss + contact_transition_weight * contact_loss
    if supervise_impulse:
        impulse_loss = None
        if momentum:
            predicted = torch.stack(momentum, dim=1)
            impulse = data['cumulative_angular_impulse'][impulse_mask][:, :, [t - 1 for t in impulse_ticks]]
            target = impulse[:, 0] - impulse[:, 1]
            floor = inertia.mean(-1)[:, None, None] * payload['state_err']['sw'].to(inertia).mean()
            scale = torch.maximum(target.norm(dim=-1, keepdim=True), floor).clamp_min(1.e-8)
            impulse_loss = F.smooth_l1_loss((predicted - target) / scale, torch.zeros_like(target))
        return loss, impulse_loss
    return loss
