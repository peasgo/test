"""Commit an optimizer update before publishing its reproducible actor snapshot."""

import hashlib
import json
import torch


def load_training_fork(path, cfg):
    """Restore an immutable physical PPO parent for a controlled training variant."""
    with path.open('rb') as src:
        digest = hashlib.file_digest(src, 'sha256').hexdigest()
        src.seek(0)
        parent = torch.load(src, map_location='cpu', weights_only=True)
    previous = parent['config']
    fork_keys = {'fork_training_state', 'fork_parent_sha256', 'fork_parent_update'}
    allowed = fork_keys | {'out', 'hard_shape_mix', 'hard_shape_head_only', 'rotation_progress_during_shift',
                           'group_terminal_outcome_credit', 'finger_branch_scales', 'hard_shape_mid_goals',
                           'symmetric_rotation_progress'}
    differences = sorted(k for k in (previous.keys() | cfg.keys()) - allowed if previous.get(k) != cfg.get(k))
    if differences or previous['out'] == cfg['out']:
        raise ValueError(f'Fork needs a separate directory and matching physical PPO configuration. Differences: {differences}')
    if parent['update'] < 1 or parent['stats'] is None or not parent['optimizer']['state'] or not parent['value_optimizer']['state']:
        raise ValueError('A fork requires a fully committed physical PPO update')
    cfg.update(fork_parent_sha256=digest, fork_parent_update=previous.get('fork_parent_update', 0) + parent['update'])
    return parent


def save_atomic(data, path):
    tmp = path.with_suffix('.partial')
    torch.save(data, tmp)
    tmp.replace(path)


def write_configuration(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def check_initial_resume(folder, cfg):
    """Accept an interrupted first rollout only inside the matching run directory."""
    log = folder/'progress.jsonl'
    if ((log.exists() and log.stat().st_size > 0) or
            any(p.name != 'actor_00001.pt' for p in folder.glob('actor_[0-9]*.pt'))):
        raise ValueError('Missing optimizer checkpoint for a run with completed training history')
    config_path = folder/'configuration.json'
    if config_path.exists():
        if json.loads(config_path.read_text())['training'] != cfg:
            raise ValueError('Initial run configuration differs from the requested resume')
        return
    known = {'simulation', 'fixed24_rgbd', 'configuration.partial', 'training_state.partial', '.trainer.lock'}
    if any(p.name not in known for p in folder.iterdir()):
        raise ValueError(f'Cannot establish the initial training configuration of {folder}')


def publish(folder, state, *, recovering=False):
    """Publish the mutable alias, log and finally the immutable, evaluator-visible actor."""
    update = state['update']
    package = dict(state['export'], state_dict=state['actor'])
    log = folder/'progress.jsonl'
    last_update = None
    if recovering and log.exists():
        # A killed append may have written only a prefix of the final JSON line.
        with log.open('rb+') as f:
            while line := f.readline():
                if not line.endswith(b'\n'):
                    f.truncate(f.tell() - len(line))
                    break
                last_update = json.loads(line)['update']
        if last_update is not None and last_update > update:
            raise ValueError('Training log is ahead of the committed optimizer checkpoint')
    save_atomic(package, folder/'actor.pt')
    if state.get('stats') is not None and last_update != update:
        with log.open('a') as f:
            f.write(json.dumps(state['stats'], allow_nan=False) + '\n')
    snapshot = folder / f'actor_{update:05d}.pt'
    if state['numbered'] and not snapshot.exists():
        save_atomic(package, snapshot)


def legacy_publication(folder, next_update, cfg):
    """Find a numbered actor published by the older writer before its optimizer commit."""
    path = folder / f'actor_{next_update:05d}.pt'
    if not path.is_file():
        return None
    package = torch.load(path, map_location='cpu', weights_only=True)
    if package.get('physical_ppo') != dict(update=next_update, config=cfg):
        raise ValueError(f'Unexpected training configuration for {path}')
    return package
