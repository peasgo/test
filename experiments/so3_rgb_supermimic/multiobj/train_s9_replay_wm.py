"""Fine-tune the existing fixed24 physics WM on recorded S9 contact transitions."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from s9_rgbd_actor import EXPERIMENTS
from eval_multiobj_wm_horizon import load_physics
from fit_s9_onpolicy_rotation import baseline_context, old_forecast, paired_score, test_forks
from s9_wm_contact_pairs import compare_selections, load_contact_pairs, matched_loss, score_visual_pairs
from so3_rgb_task import SO3StateError, geodesic_error_rot6d, matrix_to_quat, rot6d_to_matrix
from so3_task import geodesic_error


RUNS = EXPERIMENTS / 'so3_rgb_supermimic/runs'
PILOT = RUNS / 'fixed24_policy90'
FORK_SEEDS = (764183, 764241, 764297, 764353)


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def replay_wrist_source(config):
    if config.get('hybrid_wrist'):
        stride = config.get('hybrid_wrist_stride', 1)
        if stride > 1:
            return f'rendered_rgbd_keyframe_center_stride_{stride}_replayed_rotation'
        return 'rendered_rgbd_center_replayed_rotation'
    if config.get('image_tracked_wrist'):
        from s9_image_tracked_wrist import WRIST_SOURCE
        return WRIST_SOURCE
    return 'replayed_capture_errors' if config.get('wrist_sensor') else 'rendered_rgbd'


def open_replay(path, source, names, legacy_ids, config, *, wrist_source=None, mmap=False):
    model, cmap, payload = source
    # Keep the exact inode while a live producer rotates slots.
    with path.open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
        stream.seek(0)
        # The FD pathname pins the exact hashed inode even if a live ring replaces its slot.
        z = torch.load(f'/proc/self/fd/{stream.fileno()}', map_location='cpu', weights_only=True, mmap=True) if mmap else load(stream)
    meta = z['meta']
    state, action, active = z['state'], z['action'], z['active']
    steps, worlds, joints = action.shape
    if (meta['schema'] != 's9_physical_replay_v1' or not math.isclose(meta['step_dt'], model.dt)
            or joints != model.nj or state.shape != (steps+1, worlds, model.sl.dim)
            or active.shape != (steps, worlds) or not active.any()
            or meta['seed'] != config['seed'] + 9973 * meta['update']):
        raise ValueError(f'Incompatible replay in {path}')
    configured_source = replay_wrist_source(config)
    wrist_source = wrist_source if wrist_source is not None else configured_source
    if wrist_source != configured_source or meta.get('wrist_source', 'rendered_rgbd') != wrist_source:
        raise ValueError(f'Expected wrist source {wrist_source} for the physical rollout in {path}')
    columns = meta['context_columns']
    dof_names = [k.removeprefix('dof_armature[robot/').removesuffix('][0]')
                 for k in columns if k.startswith('dof_armature[robot/')]
    ids = meta.get('target_ids', legacy_ids)
    if (len(set(ids)) != joints or len(ids) != joints or any(i < 0 or i >= len(dof_names) for i in ids)
            or [dof_names[i] for i in ids] != names or list(meta.get('joint_names', names)) != names):
        raise ValueError(f'Action joint order differs from the source actor and recorded physics in {path}')
    norm, bias = baseline_context(dict(meta, target_ids=ids), meta['context'], payload)
    predicted_cmd = cmap(state[:-1, :, model.sl.cmd], action, state[:-1, :, model.sl.jq] + bias)
    cmd_err = float((predicted_cmd - state[1:, :, model.sl.cmd])[active].abs().max())
    if not math.isfinite(cmd_err) or cmd_err > 2e-6:
        raise ValueError(f'Recorded actions, encoder offsets and next commands disagree in {path}: {cmd_err}')
    done = z['physics_done']
    if 'time_out' in z:
        non_timeout_done = done & ~z['time_out']
    else:
        # The PPO collector zeroes the age at roll-in. eval_env_args configures
        # at least 20 s, and always two seconds beyond the requested rollout.
        duration = steps * model.dt
        if duration > config['seconds'] + 1e-5 or duration >= max(20., config['seconds'] + 2.):
            raise ValueError(f'Cannot disambiguate legacy timeout flags in {path}')
        non_timeout_done = done
    if (active & done & z['goal_reached']).any():
        raise ValueError(f'Contact failure and scored success overlap in {path}')
    info = dict(path=str(path.resolve()), sha256=digest, seed=meta['seed'], update=meta['update'],
                active_frames=int(active.sum()), terminal_frames=int((active & non_timeout_done).sum()),wrist_source=wrist_source,
                joint_map='recorded' if 'target_ids' in meta else 'physical_forks_and_named_sim_context',
                max_command_error_rad=cmd_err)
    return dict(s=state, a=action, xi=norm, bias=bias, active=active,
                done=done, terminal=non_timeout_done, info=info)


def indices(shards, horizon, terminal=False):
    parts = []
    for i, shard in enumerate(shards):
        if terminal:
            valid = shard['active'] & shard['terminal']
        else:
            if len(shard['active']) < horizon:
                continue
            valid = shard['active'].unfold(0, horizon, 1).all(-1)
            if horizon > 1:
                valid &= ~shard['done'].unfold(0, horizon, 1)[..., :-1].any(-1)
        t, e = valid.nonzero(as_tuple=True)
        parts.append(torch.stack((torch.full_like(t, i), t, e), 1))
    return torch.cat(parts) if parts else torch.empty((0, 3), dtype=torch.long)


def batch(shards, selected, horizon):
    fields = {key: [] for key in ('s', 'a', 'xi', 'bias', 'terminal')}
    for i in selected[:, 0].unique().tolist():
        t, e = selected[selected[:, 0] == i, 1:].T
        rows = t[:, None] + torch.arange(horizon + 1)
        z = shards[i]
        fields['s'].append(z['s'][rows, e[:, None]])
        fields['a'].append(z['a'][rows[:, :-1], e[:, None]])
        fields['terminal'].append(z['terminal'][rows[:, :-1], e[:, None]])
        for key in ('xi', 'bias'):
            fields[key].append(z[key][e])
    return {key: torch.cat(parts) for key, parts in fields.items()}


def step_sequence(model, cmap, rows):
    state = rows['s'][:, 0]
    for action in rows['a'].unbind(1):
        state, _ = model.step(state, action, rows['xi'], cmap, bias=rows['bias'])
        yield state


def optimize(source, train, args, contact=None, *, replay=(), replay_count=0, on_update=None):
    model, cmap, payload = source
    error = SO3StateError(model.nj)
    error.load_state_dict(payload['state_err'])
    fit_termination = getattr(args, 'fit_termination', True)
    if replay_count and (fit_termination or not 0 < replay_count < args.batch_size):
        raise ValueError('Mixed replay requires a frozen termination head and both sources in each batch')
    if not fit_termination:
        model.term_net.requires_grad_(False)
    optimizer = torch.optim.Adam((param for param in model.parameters() if param.requires_grad), lr=args.lr)
    full = indices(train, args.horizon)
    singles = indices(train, 1)
    if not len(full):
        raise ValueError('Training requires complete physical windows')
    shards = [*train, *replay] if replay_count else train
    replay_full = replay_singles = None
    if replay_count:
        replay_full, replay_singles = (indices(replay, h) for h in (args.horizon, 1))
        if not len(replay_full):
            raise ValueError('Mixed replay requires complete replay windows')
        replay_full[:, 0] += len(train)
        replay_singles[:, 0] += len(train)
    replay_generator = torch.Generator().manual_seed(args.seed + 302)
    if fit_termination:
        positive = indices(train, 1, terminal=True)
        single_terminal = torch.cat([shard['terminal'][shard['active']] for shard in train])
        negative = singles[~single_terminal]
        if not len(positive) or not len(negative):
            raise ValueError('Termination training requires both physical outcomes')
        positives = max(1, round(args.batch_size * .05))
    draw = lambda x, n: x[torch.randint(len(x), (n,))]

    def draw_absolute(windows, anchors):
        selected = draw(windows, args.batch_size)
        if not replay_count:
            return selected
        sampled = anchors[torch.randint(len(anchors), (replay_count,), generator=replay_generator)]
        # The control and mixed runs share the first fork rows with the same seed.
        return torch.cat((selected[:-replay_count], sampled))

    pair_generator = torch.Generator().manual_seed(args.seed + 301)
    angular_velocity_weight = getattr(args, 'contact_angular_velocity_weight', 0.)
    transition_weight = getattr(args, 'contact_transition_weight', 0.)
    impulse_weight = getattr(args, 'contact_impulse_weight', 0.)
    model.train()
    for update in range(args.updates):
        rows = batch(shards, draw_absolute(full, replay_full), args.horizon)
        loss = torch.stack([error(s, rows['s'][:, j]) for j, s in
                            enumerate(step_sequence(model, cmap, rows), 1)]).mean()
        # The source fixed24 trainer uses a 5% terminal sample and the physical
        # pre-reset endpoint, with the failure label on the predicted next state.
        if fit_termination:
            sample = torch.cat((draw(negative, args.batch_size - positives), draw(positive, positives)))
        else:
            sample = draw_absolute(singles, replay_singles)
        one = batch(shards, sample, 1)
        future = next(step_sequence(model, cmap, one))
        loss = loss + .25 * error(future, one['s'][:, 1])
        if fit_termination:
            logit = model.term_logit(future.detach(), one['xi'])
            loss = loss + args.term_weight * F.binary_cross_entropy_with_logits(logit, one['terminal'][:, 0].float())
        if contact is not None and update % getattr(args,'contact_every',1)==0:
            directional = matched_loss(source, contact, args.batch_size, pair_generator, angular_velocity_weight,
                                       transition_weight, supervise_impulse=bool(impulse_weight))
            impulse = None
            if impulse_weight:
                directional, impulse = directional
            # Put paired and absolute objectives on comparable parameter-gradient
            # scales; the 78-dimensional state uses per-coordinate RMS whitening.
            contact_residual = model.contact_angular_residual
            head = contact_residual.out if contact_residual is not None else (
                model.out_head if model.film_cond else model.net[-1])
            reference = head.weight
            absolute_grad = torch.autograd.grad(loss, reference, retain_graph=True)[0].norm().detach()
            paired_grad = torch.autograd.grad(directional, reference, retain_graph=True)[0].norm().detach()
            balance = (absolute_grad / paired_grad.clamp_min(1e-8)).clamp(max=1000.)
            loss = loss + args.contact_weight * balance * directional
            if impulse is not None:
                impulse_grad = torch.autograd.grad(impulse, reference, retain_graph=True)[0].norm().detach()
                balance = (absolute_grad / impulse_grad.clamp_min(1e-8)).clamp(max=1000.)
                loss = loss + impulse_weight * balance * impulse
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite multi-step physical loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if on_update is not None:
            on_update(update + 1)
        if getattr(args,'log_every',0) and (update+1) % args.log_every==0:
            print(f'physical WM update {update+1}/{args.updates} loss={float(loss.detach()):.4f}',flush=True)
    model.eval()


@torch.no_grad()
def score_termination(source, heldout, args):
    model, cmap, _ = source
    singles = indices(heldout, 1)
    labels = torch.cat([z['terminal'][z['active']] for z in heldout])
    out = {}
    generator = torch.Generator().manual_seed(args.seed + 177)
    for name, mask in [('terminal', labels), ('survived', ~labels)]:
        selected = singles[mask]
        total = len(selected)
        if not total:
            out[name] = dict(population=0, sampled=0)
            continue
        if total > args.eval_windows:
            selected = selected[torch.randperm(total, generator=generator)[:args.eval_windows]]
        probabilities = []
        for part in selected.split(args.batch_size):
            b = batch(heldout, part, 1)
            future = next(step_sequence(model, cmap, b))
            probabilities.append(model.term_logit(future, b['xi']).sigmoid())
        probability = torch.cat(probabilities)
        out[name] = dict(population=total, sampled=len(probability),
                         mean_predicted_probability=float(probability.mean()),
                         brier=float((probability - float(name == 'terminal')).square().mean()))
    return out


@torch.no_grad()
def score_replay(source, heldout, args):
    model, cmap, payload = source
    scores = {}
    for horizon in sorted({1, args.horizon, 8, 16}):
        all_rows = indices(heldout, horizon)
        if not len(all_rows):
            if horizon in (1, args.horizon):
                raise ValueError(f'No held-out windows of {horizon} steps')
            continue
        g = torch.Generator().manual_seed(args.seed + horizon)
        rows = all_rows[torch.randperm(len(all_rows), generator=g)[:args.eval_windows]]
        pos, rot = [], []
        for selected in rows.split(args.batch_size):
            b = batch(heldout, selected, horizon)
            end = list(step_sequence(model, cmap, b))[-1]
            true = b['s'][:, -1]
            pos.append((end[:, model.sl.oq] - true[:, model.sl.oq]).norm(dim=-1) * 1000)
            rot.append(geodesic_error_rot6d(end[:, model.sl.or6], true[:, model.sl.or6]).rad2deg())
        pos, rot = torch.cat(pos), torch.cat(rot)
        scores[str(horizon)] = dict(windows=len(pos), position_mm=float(pos.mean()), position_p90_mm=float(pos.quantile(.9)),
                                    rotation_deg=float(rot.mean()), rotation_p90_deg=float(rot.quantile(.9)))
    return dict(heldout=scores, termination=score_termination(source, heldout, args))


@torch.no_grad()
def score(source, heldout, args):
    model, cmap, payload = source
    replay = score_replay(source, heldout, args)
    # The exact same independent H4 forks are evaluated before and after; compare
    # to the true result of switching actions from a matched physical contact.
    differential = []
    for seed in (12081, 12082):
        d = load(RUNS / f'live_pose_20261204/direct_sm/branch_wm/data/val/{seed}/branches.pt')
        if d['meta']['context_normalized'] or d['meta']['context_names'] != payload['cnames']:
            raise ValueError('Unexpected physical context for the independent action pairs')
        keep = d['alive'][:, :, 3].all(0)
        xi = (d['ctx'][keep] - payload['c_mu']) / payload['c_sd']
        goal = d['goal'][keep]
        truth, predictions = [], []
        for arm in (0, 1):
            truth.append(matrix_to_quat(rot6d_to_matrix(d['next_state'][arm, keep, 3, model.sl.or6])))
            predictions.append(old_forecast(source, d['start_state'][arm, keep], d['action'][arm, keep, :4],
                                            xi, d['encoder_bias'][keep]))
        def advantage(q):
            return (geodesic_error(q[1], goal) - geodesic_error(q[0], goal)).rad2deg()
        differential.append((advantage(truth), advantage(predictions),
                             torch.cat([geodesic_error(y, p).rad2deg() for y,p in zip(truth, predictions)])))
    contact = paired_score(*(torch.cat(part) for part in zip(*differential)))
    fork_args = SimpleNamespace(forks=PILOT/'hindsight_pilot', out=args.context_dir, fork_seeds=FORK_SEEDS, horizon=4)
    current = test_forks(fork_args, {}, source)
    return dict(**replay,
                varied_action_h4=contact, visual_policy_forks_h4=current['pooled']['wm_u2342'],
                matched_visual_fork_counts=current['pairs'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wm', type=Path, default=RUNS/'so3_multiobj_posv_v3_s42/models_multiobj_latest.pt')
    p.add_argument('--replays', type=Path, default=PILOT/'shape_ppo/physics_replay')
    p.add_argument('--context-dir', type=Path, default=PILOT/'h24_onpolicy')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--updates', type=int, default=48)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--eval-windows', type=int, default=768)
    p.add_argument('--horizon', type=int, default=4)
    p.add_argument('--holdout-seeds', type=int, default=3)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--term-weight', type=float, default=1.)
    p.add_argument('--contact-pairs', action='store_true', help='Fit independent training action interventions at H4.')
    p.add_argument('--contact-weight', type=float, default=1., help='Paired gradient weight relative to the physical state loss.')
    p.add_argument('--whole-hand-train', type=Path)
    p.add_argument('--whole-hand-heldout', type=Path)
    p.add_argument('--reference-wm', type=Path, nargs='*',
                   help='Previously frozen checkpoints to compare on the fresh whole-hand intervention trials.')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--seed', type=int, default=553537)
    args = p.parse_args()
    if min(args.updates, args.eval_windows, args.threads, args.holdout_seeds) < 1 or args.batch_size < 2 or not 1 <= args.horizon <= 16 or not 0 < args.lr < 1 or not 0 < args.term_weight or not 0 < args.contact_weight:
        p.error('Invalid training dimensions or loss settings')
    if args.out.exists():
        p.error('Choose a fresh output directory for this comparison')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    source = load_physics(args.wm, 'cpu')
    cfg = json.loads((args.replays.parent/'configuration.json').read_text())['training']
    names = list(load(Path(cfg['actor']))['joint_names'])
    mappings = [load(args.context_dir/f'physical_context_{seed}.pt')['target_ids'] for seed in FORK_SEEDS]
    if any(m != mappings[0] for m in mappings):
        raise ValueError('Physical fork reference layouts disagree')
    data = [open_replay(path, source, names, mappings[0], cfg, mmap=True) for path in sorted(args.replays.glob('batch_*.pt'))]
    data.sort(key=lambda z: z['info']['update'])
    seeds = [z['info']['seed'] for z in data]
    if len(seeds) <= args.holdout_seeds or len(set(seeds)) != len(seeds) or set(seeds) & {*FORK_SEEDS, 12081, 12082}:
        raise ValueError('Insufficient independent replay or overlaps between replay and physical fork seeds')
    train, heldout = data[:-args.holdout_seeds], data[-args.holdout_seeds:]
    contact, contact_provenance, fresh = None, None, {}
    if (args.whole_hand_train is None) != (args.whole_hand_heldout is None) or (args.whole_hand_train and not args.contact_pairs):
        p.error('Whole-hand fitting requires both split directories and --contact-pairs')
    if args.contact_pairs:
        contact, contact_provenance, fresh = load_contact_pairs(source, RUNS, PILOT, args.context_dir, train, heldout,
                                                                FORK_SEEDS, args.horizon, args.whole_hand_train, args.whole_hand_heldout)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f'Train seeds {seeds[:-args.holdout_seeds]}, held-out {seeds[-args.holdout_seeds:]}', flush=True)
    base = score(source, heldout, args)
    if fresh:
        base['fresh_whole_hand_h4'] = score_visual_pairs(source, fresh)
    optimize(source, train, args, contact)
    tuned = score(source, heldout, args)
    comparisons = []
    if fresh:
        tuned['fresh_whole_hand_h4'] = score_visual_pairs(source, fresh)
        tuned['fresh_paired_change_vs_source'] = compare_selections(base['fresh_whole_hand_h4'], tuned['fresh_whole_hand_h4'])
        defaults = [PILOT/'replay_wm_pilot/models_replay.pt', PILOT/'replay_wm_contact_pilot/models_replay.pt']
        references = [f for f in defaults if f.is_file()] if args.reference_wm is None else args.reference_wm
        for path in references:
            ref = load_physics(path, 'cpu')
            if (source[2]['cnames'] != ref[2]['cnames'] or not torch.equal(source[2]['c_mu'], ref[2]['c_mu'])
                    or not torch.equal(source[2]['c_sd'], ref[2]['c_sd'])):
                raise ValueError(f'Cannot compare a reference WM with different physical-context scales: {path}')
            baseline = score_visual_pairs(ref, fresh)
            with path.open('rb') as stream:
                sha = file_digest(stream, 'sha256').hexdigest()
            comparisons.append(dict(path=str(path), sha256=sha, fresh=baseline,
                                    paired_change_to_candidate=compare_selections(baseline, tuned['fresh_whole_hand_h4'])))
    config = json.loads(json.dumps(vars(args), default=str))
    with args.wm.open('rb') as stream:
        source_hash = file_digest(stream, 'sha256').hexdigest()
    report = dict(config=config,
                  source_update=source[2]['update'], source_sha256=source_hash, joint_names=names, physical_target_ids=mappings[0],
                  train=[z['info'] for z in train], heldout=[z['info'] for z in heldout],
                  contact_pairs=contact_provenance, frozen_references=comparisons, before=base, after=tuned)
    # Keep the regular SO3WorldModel payload consumable by the existing imagination entry.
    fork_train_seeds = ([f['seed'] for f in contact_provenance['files'] if f['role'] in ('native_train','whole_hand_train')]
                        if contact_provenance is not None else [])
    ckpt = dict(source[2], wm=source[0].state_dict(), replay_fit=dict(updates=args.updates, seed=args.seed,
                source_sha256=source_hash, train_seeds=seeds[:-args.holdout_seeds], contact_train_seeds=fork_train_seeds))
    with TemporaryDirectory(dir=args.out.parent) as stage:
        result = Path(stage)/'result'
        result.mkdir()
        torch.save(ckpt, result/'models_replay.pt')
        (result/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        result.rename(args.out)
    print(json.dumps(dict(before=base, after=tuned)), flush=True)


if __name__ == '__main__':
    main()
