"""Compare physical first-goal trajectories from two matched S9 RGB-D evaluations."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean


def compare_paths(before_path, after_path, modes):
    """Verify older whole-shard hashes against the recorded inputs in newer reports."""
    before = json.loads(before_path.read_text())
    after = json.loads(after_path.read_text())
    formats = [report.get('schema_version', 1) >= 3 for report in (before, after)]
    if formats[0] != formats[1]:
        import hashlib
        import numpy as np

        modern, path = (before, before_path) if formats[0] else (after, after_path)
        legacy_inputs = {}
        for seed, captures in modern['initial_inputs'].items():
            per_mode = []
            for mode in modes:
                with np.load(path.parent / captures[mode], allow_pickle=False) as frames:
                    original = {key: frames[key] for key in ('wrist', 'proprio', 'material', 'mesh', 'mass',
                                                              'friction', 'camera_pos', 'camera_quat', 'state')}
                    original['goals'] = np.stack((frames['physical_goal'], frames['opposite_goal']))
                    original['goal_images'] = np.stack((frames['correct_goal_image'], frames['opposite_goal_image']))
                    per_mode.append({key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in original.items()})
            if any(digest != per_mode[0] for digest in per_mode[1:]):
                raise ValueError(f'Cannot verify the legacy whole-shard captures across all requested arms for seed {seed}')
            legacy_inputs[seed] = per_mode[0]
        modern['initial_fingerprints'] = legacy_inputs
    report = compare(before, after, modes)
    report['capture_comparison'] = ('legacy whole-shard hashes reconstructed from raw per-world arrays'
                                    if formats[0] != formats[1] else
                                    ('per-world hashes' if formats[0] else 'legacy whole-shard hashes'))
    return report


def compare(before, after, modes=('zero', 'opposite', 'correct')):
    def protocol_for(report):
        return {'cpu_shards': 1, 'shard_seed_stride': 0, **report['protocol']}

    protocol = protocol_for(before)
    if protocol != protocol_for(after):
        raise ValueError('Evaluation protocols differ')
    shards = protocol['cpu_shards']
    worlds = protocol['worlds']
    if shards < 1 or worlds < 1 or worlds % shards:
        raise ValueError('Invalid shard size in evaluation protocol')
    keys = {
        (s + (i // (worlds // shards)) * protocol['shard_seed_stride'], i)
        for s in protocol['seeds'] for i in range(worlds)
    }
    fingerprints = [report.get('initial_fingerprints') for report in (before, after)]
    both_have_fingerprints = all(fingerprints)
    per_world = all(report.get('schema_version', 1) >= 3 for report in (before, after))
    excluded = {}
    if per_world:
        required = {'state', 'wrist', 'proprio', 'physical_goal', 'opposite_goal', 'correct_goal_image',
                    'opposite_goal_image', 'material', 'mesh', 'object_context', 'mass', 'inertia', 'friction',
                    'camera_pos', 'camera_quat', 'plant', 'context', 'hand_base_pos', 'hand_base_quat', 'episode_age'}
        for seed, world in sorted(keys):
            reference = None
            differences = set()
            for report in (before, after):
                index = report['world_ids'][str(seed)].index(world)
                for mode in modes:
                    captures = report['arm_fingerprints'][str(seed)][mode]['per_world'][index]
                    if not required <= captures.keys():
                        raise ValueError(f'Incomplete per-world captures for seed {seed}, world {world}, arm {mode}')
                    if reference is None:
                        reference = captures
                    differences.update(k for k in captures.keys() | reference.keys() if captures.get(k) != reference.get(k))
            if differences:
                excluded[(seed, world)] = sorted(differences)
    elif both_have_fingerprints:
        required = {'wrist', 'proprio', 'goals', 'goal_images', 'material', 'mesh', 'mass', 'friction', 'camera_pos', 'camera_quat'}
        for seed in {str(s) for s, _ in keys}:
            old = fingerprints[0].get(seed, {})
            new = fingerprints[1].get(seed, {})
            if not required <= old.keys() & new.keys() or any(old[k] != new[k] for k in required):
                raise ValueError(f'Initial goal, sensor or physical setup differs at seed {seed}')
            if old.get('state') != new.get('state') or 'state' not in old:
                old_state = before.get('initial_states', {}).get(seed)
                new_state = after.get('initial_states', {}).get(seed)
                if old_state is None or new_state is None:
                    raise ValueError(f'Cannot verify initial physical states at seed {seed}')
                if any(not math.isclose(a, b, abs_tol=1e-5, rel_tol=0.) for a_row, b_row in zip(old_state, new_state, strict=True)
                       for a, b in zip(a_row, b_row, strict=True)):
                    raise ValueError(f'Initial physical states differ at seed {seed}')
    elif 'zero' not in modes:
        raise ValueError('Comparing only goal-conditioned arms requires complete scene fingerprints')

    def indexed(report, mode):
        rows = report['trials'][mode]
        indexed_rows = {(r['seed'], r['world']): r for r in rows}
        if set(indexed_rows) != keys or len(rows) != len(keys):
            raise ValueError(f'Missing or repeated worlds in {mode}')
        return indexed_rows

    result = {}
    accepted = keys - excluded.keys()
    for mode in modes:
        a, b = indexed(before, mode), indexed(after, mode)
        progress, hits_gained, hits_lost, falls_before, falls_after = [], 0, 0, 0, 0
        progress_by_object = {}
        for key in sorted(accepted):
            old, new = a[key], b[key]
            if old['object'] != new['object'] or abs(old['initial_deg'] - new['initial_deg']) > 1e-4:
                raise ValueError(f'Start mismatch at {mode} {key}')
            if not all(math.isfinite(row[name]) for row in (old, new) for name in ('initial_deg', 'min_deg', 'final_deg')):
                raise ValueError(f'Nonfinite physical angle at {mode} {key}')
            if mode == 'zero' and (
                any(old[k] != new[k] for k in ('hit', 'cube_fell', 'ended_early', 'steps'))
                or max(abs(old[k] - new[k]) for k in ('min_deg', 'final_deg')) > 1e-4
            ):
                raise ValueError(f'Zero-action reference trajectories differ at {key}')
            delta = (new['initial_deg'] - new['final_deg']) - (old['initial_deg'] - old['final_deg'])
            progress.append(delta)
            progress_by_object.setdefault(new['object'], []).append(delta)
            hits_gained += new['hit'] and not old['hit']
            hits_lost += old['hit'] and not new['hit']
            falls_before += int(old['cube_fell'])
            falls_after += int(new['cube_fell'])
        result[mode] = dict(
            pairs=len(accepted),
            before_mean_physical_progress_deg=mean(a[k]['initial_deg'] - a[k]['final_deg'] for k in accepted) if accepted else None,
            after_mean_physical_progress_deg=mean(b[k]['initial_deg'] - b[k]['final_deg'] for k in accepted) if accepted else None,
            mean_progress_change_deg=mean(progress) if progress else None,
            improved=sum(p > 1e-4 for p in progress), worsened=sum(p < -1e-4 for p in progress),
            before_hits=sum(a[k]['hit'] for k in accepted), after_hits=sum(b[k]['hit'] for k in accepted),
            hits_gained=hits_gained, hits_lost=hits_lost, before_cube_falls=falls_before, after_cube_falls=falls_after,
            paired_mean_progress_change_by_object_deg={obj: mean(v) for obj, v in sorted(progress_by_object.items())},
        )
    return dict(protocol=protocol, before_sha256=before['actor_sha256'], after_sha256=after['actor_sha256'],
                matched_scene_fingerprints=bool(both_have_fingerprints or per_world), matched_zero_action_trials=bool(accepted and 'zero' in modes),
                total_worlds=len(keys), matched_worlds=len(accepted),
                excluded=[dict(seed=k[0], world=k[1], mismatched_fields=fields) for k, fields in excluded.items()],
                results=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', required=True, type=Path)
    parser.add_argument('--after', required=True, type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--modes', nargs='+', choices=('zero', 'opposite', 'correct'), default=('zero', 'opposite', 'correct'))
    args = parser.parse_args()
    report = compare_paths(args.before, args.after, args.modes)
    encoded = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(encoded + '\n')
    print(encoded)
