"""Evaluate a frozen v9 actor with actual world yaw and native safety traces.

Run through python_left_upstream_v8.sh. This entry uses a new output directory
and an admitted spare GPU; it never calls learning, normalization updates or
checkpoint restoration. The v9 actor has the unchanged 420-input v8 layout.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / 'dexterity/results/yaw_left_upstream_v8'
for path in reversed([HERE, BASE, ROOT, ROOT/'vendor/mjlab/src',
        ROOT/'dexterity/third_party/Dex-Supermimic/src',
        ROOT/'dexterity/third_party/Dex-Supermimic/packages/wuji-description/src', ROOT/'dexterity']):
    sys.path.insert(0, str(path))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.pending')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def phase_name(age, hold=40, active=100):
    return 'hold' if age < hold else 'blend' if age < active else 'active'


class NativePhaseStatistics:
    """Aggregate measured world-yaw increments, excluding all reset jumps."""

    def __init__(self, dt, hold, active, late_seconds):
        self.dt, self.hold, self.active, self.late_seconds = dt, hold, active, late_seconds
        self.rows = {name: dict(world_steps=0, target_yaw_rad=0., absolute_yaw_rad=0.,
            forward_steps=0, reward_sum=0., unsafe_world_steps=0, native_flags=0,
            terminated_world_steps=0, truncated_world_steps=0, max_drift_m=0.,
            max_tilt_rad=0.) for name in ('hold', 'blend', 'active', 'late_active')}
        self.worlds = {name: set() for name in self.rows}
        self.unsafe_worlds = {name: set() for name in self.rows}

    def observe(self, ages, deltas, rewards, flags, terminated, truncated, drift, tilt):
        for world, age in enumerate(ages):
            names = [phase_name(age, self.hold, self.active)]
            if age * self.dt >= self.late_seconds:
                names.append('late_active')
            for name in names:
                row = self.rows[name]
                row['world_steps'] += 1
                row['target_yaw_rad'] += deltas[world]
                row['absolute_yaw_rad'] += abs(deltas[world])
                row['forward_steps'] += int(deltas[world] > 0)
                row['reward_sum'] += rewards[world]
                row['unsafe_world_steps'] += int(flags[world] != 0)
                row['native_flags'] |= int(flags[world])
                row['terminated_world_steps'] += int(terminated[world])
                row['truncated_world_steps'] += int(truncated[world])
                row['max_drift_m'] = max(row['max_drift_m'], drift[world])
                row['max_tilt_rad'] = max(row['max_tilt_rad'], tilt[world])
                self.worlds[name].add(world)
                if flags[world]:
                    self.unsafe_worlds[name].add(world)

    def report(self):
        result = {}
        for name, row in self.rows.items():
            count = row['world_steps']
            result[name] = dict(row, worlds=len(self.worlds[name]),
                unsafe_worlds=sorted(self.unsafe_worlds[name]), world_seconds=count*self.dt,
                net_target_yaw_rate_rad_s=row['target_yaw_rad']/(count*self.dt) if count else None,
                mean_step_reward=row['reward_sum']/count if count else None,
                forward_step_fraction=row['forward_steps']/count if count else None)
        return result


def new_episode(world, index):
    return dict(world=world, index=index, steps=0, active_steps=0,
        active_target_yaw_rad=0., absolute_active_yaw_rad=0., forward_steps=0,
        max_drift_m=0., max_tilt_rad=0., flags=0)


def checkpoint_contract(saved):
    # No v8 format spoofing and no loading an incompatible critic into a v8
    # runner. Evaluation only needs the unchanged actor observation contract.
    from active_runner import ActiveConfig, ALGORITHM, RECIPE_ID, CRITIC_FEATURE_CONTRACT
    assert saved.get('format_version') == 9, 'Expected a v9 checkpoint'
    assert saved.get('algorithm') == ALGORITHM, 'Checkpoint algorithm mismatch'
    assert saved.get('recipe_id') == RECIPE_ID, 'Checkpoint recipe mismatch'
    assert saved.get('critic_feature_contract') == CRITIC_FEATURE_CONTRACT, 'Checkpoint critic contract mismatch'
    values = dict(saved['config'])
    values['wm_hidden'] = tuple(values['wm_hidden'])
    config = ActiveConfig(**values)
    config.validate()
    assert set(('actor', 'wm', 'aux', 'state_error', 'critic')) <= set(saved['modules'])
    return config


def plot_trajectory(folder, records, checkpoint, safe, np):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    times = np.asarray([row['seconds'] for row in records])
    episode = np.asarray([row['episode'] for row in records])
    yaw = np.rad2deg(np.asarray([row['late_active_episode_target_yaw_rad'] for row in records]))
    yaw[1:][episode[1:] != episode[:-1]] = np.nan
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(times, yaw, alpha=.7)
    axes[0].set_ylabel('Late active yaw / episode (deg)')
    axes[1].plot(times, 1000*np.asarray([row['drift_m'] for row in records]), alpha=.7)
    axes[1].axhline(20, color='red', linestyle='--')
    axes[1].set_ylabel('Cube drift (mm)')
    axes[2].plot(times, (np.asarray([row['native_step_flags'] for row in records]) != 0).sum(1))
    axes[2].set_ylabel('Unsafe worlds / control')
    axes[2].set_xlabel('Simulated seconds')
    for axis in axes:
        axis.grid(alpha=.2)
    fig.suptitle(f'{checkpoint.name}; native safety passed={safe}; reset jumps excluded')
    fig.tight_layout()
    fig.savefig(folder/'rotation_and_safety.png', dpi=160)
    plt.close(fig)


def run(args):
    # Verification precedes device admission. Adding this standalone reader does
    # not change the sealed training sources or invalidate a running smoke test.
    from train import verify_experiment
    binding = verify_experiment(require_smoke=True)
    source_sha = sha(__file__)
    helper_source = ROOT/'monitoring/evaluate_yaw_checkpoint.py'
    helper_sha = sha(helper_source)
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    assert checkpoint.is_file()
    checkpoint_sha = sha(checkpoint)
    folder = args.folder.expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=False)
    started = time.time()
    from portable import select_gpu, verify_support_preview
    from monitoring.evaluate_yaw_checkpoint import admit, native_world_yaw, target_yaw_delta
    gpu_uuid = select_gpu(args.gpu)
    env = probe = None

    def status(**values):
        write(folder/'status.json', dict(pid=os.getpid(), wall_seconds=time.time()-started, **values))

    # Keep the physical GPU lock until every environment/probe is closed.
    with admit(args.gpu, gpu_uuid, folder, ROOT):
        try:
            import numpy as np
            import torch
            import warp as wp
            from actor_observation import OBS_DIM
            from active_diagnostics import RewardPhaseAccumulator, phase_boundaries
            from collision_safety import FLAG_NAMES
            from native_telemetry import CurrentProbe
            from physics_guard import require_no_overflow
            from yaw_learning.networks import UpstreamActor
            from yaw_learning.state import unpack
            from yaw_math import rpy
            from yaw_runtime import make_env, physical
            torch.backends.cuda.matmul.allow_tf32 = True
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            checkpoint_contract(saved)
            status(state='initializing', checkpoint=str(checkpoint), gpu=args.gpu)
            env = make_env(args.num_envs, device='cuda:0', seed=args.seed,
                evaluation=True, randomized=args.randomized, seconds=max(60., args.seconds+1.))
            assert not hasattr(env, '_reset_support_preview_seconds_override'), 'Short support preview is forbidden'
            env._reset_support_progress_callback = lambda value: status(state='support_preview', progress=value)
            # Build support on this evaluation plant. The training cache key
            # does not encode evaluation/nominal mode, so it cannot certify
            # that a stored private proof used these exact physical fields.
            obs = env.reset()[0]['policy']
            assert obs.shape == (args.num_envs, OBS_DIM) and OBS_DIM == 420
            support = env._static_support_cache.report()
            verify_support_preview(support, args.num_envs, full=True)
            write(folder/'startup_support.json', support)
            assert list(saved['joint_names']) == list(env.scene['robot'].joint_names), 'Joint order mismatch'
            with torch.random.fork_rng(devices=[0]):
                actor = UpstreamActor(OBS_DIM, 21).to(env.device)
            actor.load_state_dict(saved['modules']['actor'], strict=True)
            actor.eval().requires_grad_(False)
            before_actor = {key: value.detach().clone() for key, value in actor.state_dict().items()}
            probe = CurrentProbe(env)
            safety = env._contact_monitor.safety
            dt = env.step_dt
            assert abs(dt-.05) < 1e-12 and env.cfg.decimation == 500
            hold, active = phase_boundaries(dt)
            phases = NativePhaseStatistics(dt, hold, active, args.active_after_seconds)
            rewards_by_phase = RewardPhaseAccumulator(dt)
            episodes = [new_episode(i, 0) for i in range(args.num_envs)]
            completed, records = [], []
            episode_ids = [0]*args.num_envs
            previous = native_world_yaw(env).cpu().tolist()
            live_yaw = [0.]*args.num_envs
            yaw_frame_parity_max = 0.
            steps = round(args.seconds/dt)
            with (folder/'native_trace.jsonl').open('x') as trace, torch.inference_mode():
                def emit(value):
                    trace.write(json.dumps(value, allow_nan=False) + '\n')

                emit(dict(event='initial_reset', step=0, episode=episode_ids.copy(),
                    world_yaw_rad=previous, native_step_flags=wp.to_torch(safety.step_flags).cpu().tolist(),
                    native_history_flags=wp.to_torch(safety.history_flags).cpu().tolist(),
                    native_physics_samples=wp.to_torch(safety.physics_samples).cpu().tolist()))
                for step in range(steps):
                    age = env._yaw_age[:, 0].clone()
                    counts_before = wp.to_torch(safety.physics_samples).clone()
                    action = actor(obs, noise=0.)
                    observation, reward, terminated, truncated, _ = env.step(action)
                    samples = wp.to_torch(safety.physics_samples)-counts_before
                    assert torch.equal(samples, torch.full_like(samples, 500)), 'Native monitoring missed a physics substep'
                    angles_tensor = native_world_yaw(env)
                    converted = rpy(unpack(physical(env))[3])[:, 2]
                    difference = angles_tensor-converted
                    parity = float(torch.atan2(torch.sin(difference), torch.cos(difference)).abs().max())
                    yaw_frame_parity_max = max(yaw_frame_parity_max, parity)
                    assert parity <= 1e-4, ('Native world/palm-converted yaw disagree', parity)
                    angles = angles_tensor.cpu().tolist()
                    ages = age.cpu().tolist()
                    flags = wp.to_torch(safety.step_flags).cpu().tolist()
                    history = wp.to_torch(safety.history_flags).clone()
                    drift = env._yaw_metrics['drift_m'].cpu().tolist()
                    tilt = env._yaw_metrics['tilt_rad'].cpu().tolist()
                    rewards = reward.cpu().tolist()
                    terms_step = {name: value*dt for name, value in env._yaw_terms.items()}
                    assert torch.allclose(sum(terms_step.values()), reward, atol=1e-4, rtol=1e-5), 'Native reward terms do not sum to reward'
                    rewards_by_phase.observe({'age': age[:, None]}, terms_step, total=reward)
                    term, trunc = terminated.cpu().tolist(), truncated.cpu().tolist()
                    delta = [target_yaw_delta(old, new) for old, new in zip(previous, angles)]
                    phases.observe(ages, delta, rewards, flags, term, trunc, drift, tilt)
                    for world, episode in enumerate(episodes):
                        episode['steps'] += 1
                        episode['flags'] |= int(flags[world])
                        if ages[world]*dt >= args.active_after_seconds:
                            episode['active_steps'] += 1
                            episode['active_target_yaw_rad'] += delta[world]
                            episode['absolute_active_yaw_rad'] += abs(delta[world])
                            episode['forward_steps'] += int(delta[world] > 0.)
                            episode['max_drift_m'] = max(episode['max_drift_m'], drift[world])
                            episode['max_tilt_rad'] = max(episode['max_tilt_rad'], tilt[world])
                        live_yaw[world] = episode['active_target_yaw_rad']
                    reset_mask = [bool(t or u) for t, u in zip(term, trunc)]
                    row = dict(event='control', step=step+1, seconds=(step+1)*dt,
                        episode=episode_ids.copy(), age_before_steps=ages,
                        phase=[phase_name(value, hold, active) for value in ages],
                        world_yaw_before_rad=previous.copy(), world_yaw_rad=angles,
                        target_yaw_increment_rad=delta, late_active_episode_target_yaw_rad=live_yaw.copy(),
                        reward=rewards, reward_terms_step={name: value.cpu().tolist() for name, value in terms_step.items()},
                        native_step_flags=flags, native_history_flags=history.cpu().tolist(),
                        native_samples_in_control=samples.cpu().tolist(), terminated=term, truncated=trunc,
                        reset_after_control=reset_mask, drift_m=drift, tilt_rad=tilt,
                        penetration_peak_m=wp.to_torch(env._contact_monitor.peaks).cpu().tolist(),
                        sdk_current_violation_flags=wp.to_torch(probe.violation).cpu().tolist(),
                        sdk_current_peak_A=wp.to_torch(probe.peak).amax(-1).cpu().tolist(),
                        native_joint_speed_peak_rad_s=wp.to_torch(safety.joint_speeds).amax(-1).cpu().tolist(),
                        native_effort_fraction_peak=wp.to_torch(safety.effort_utilization).amax(-1).cpu().tolist())
                    records.append(row)
                    emit(row)
                    require_no_overflow(env, folder, 0, step, steps)
                    ids = (terminated | truncated).nonzero().flatten()
                    obs = observation['policy']
                    previous = angles.copy()
                    if len(ids):
                        worlds = ids.cpu().tolist()
                        before_episodes = episode_ids.copy()
                        for world in worlds:
                            completed.append(dict(episodes[world], terminated=bool(term[world]),
                                truncated=bool(trunc[world]), final=True))
                            episode_ids[world] += 1
                            episodes[world] = new_episode(world, episode_ids[world])
                        reset_obs, _ = env.reset(env_ids=ids)
                        obs[ids] = reset_obs['policy'][ids]
                        reset_angles = native_world_yaw(env).cpu().tolist()
                        assert torch.equal(history, wp.to_torch(safety.history_flags)), 'Reset erased native safety history'
                        emit(dict(event='reset', step=step+1, seconds=(step+1)*dt, worlds=worlds,
                            episode_before=before_episodes, episode_after=episode_ids.copy(),
                            world_yaw_before_rad=angles, world_yaw_after_rad=reset_angles,
                            reset_jump_excluded=True,
                            native_step_flags_before=flags,
                            native_step_flags_after=wp.to_torch(safety.step_flags).cpu().tolist(),
                            native_history_flags_before=history.cpu().tolist(),
                            native_history_flags_after=wp.to_torch(safety.history_flags).cpu().tolist(),
                            native_physics_samples=wp.to_torch(safety.physics_samples).cpu().tolist()))
                        for world in worlds:
                            previous[world] = reset_angles[world]
                            live_yaw[world] = 0.
                    if step % 20 == 0 or step+1 == steps:
                        trace.flush()
                        progress = dict(state='measuring', control=step+1, total=steps,
                            simulated_seconds=(step+1)*dt, completed_episodes=len(completed),
                            current_target_yaw_deg=[math.degrees(value) for value in live_yaw])
                        status(**progress)
                        print(json.dumps(progress), flush=True)
            completed.extend(dict(episode, final=False, terminated=False, truncated=False) for episode in episodes)
            for episode in completed:
                episode['active_seconds'] = episode['active_steps']*dt
                episode['active_target_yaw_degrees'] = math.degrees(episode['active_target_yaw_rad'])
                episode['active_net_rate_rad_s'] = episode['active_target_yaw_rad']/max(episode['active_seconds'], dt)
                episode['forward_step_fraction'] = episode['forward_steps']/max(episode['active_steps'], 1)
                episode['sustained_rotation_observed'] = (episode['active_seconds'] >= 10
                    and episode['active_target_yaw_rad'] >= math.pi/2 and episode['flags'] == 0
                    and episode['max_drift_m'] <= .02 and episode['max_tilt_rad'] <= .35
                    and episode['forward_step_fraction'] >= .65)
            native, depth = safety.result(), env._contact_monitor.result()
            current = probe.summary()
            assert current['native_steps_observed'] == steps*500, 'Current probe missed a native physics substep'
            safe = (native['native_operating_safety_passed'] and current['current_proxy_peak_A'] <= .350001
                    and current['current_proxy_violation_worlds'] == 0 and depth['maximum_depth_m'] <= .002)
            assert all(torch.equal(before_actor[name], value) for name, value in actor.state_dict().items()), 'Evaluation changed actor parameters/statistics'
            assert sha(checkpoint) == checkpoint_sha, 'Checkpoint changed during evaluation'
            assert sha(__file__) == source_sha and sha(helper_source) == helper_sha, 'Evaluation source changed'
            assert verify_experiment(require_smoke=True) == binding, 'Training inputs/evidence changed'
            arrays = {name: np.asarray([row[name] for row in records]) for name in (
                'seconds', 'episode', 'age_before_steps', 'world_yaw_before_rad', 'world_yaw_rad',
                'target_yaw_increment_rad', 'late_active_episode_target_yaw_rad', 'reward',
                'native_step_flags', 'native_history_flags', 'native_samples_in_control',
                'terminated', 'truncated', 'reset_after_control', 'drift_m', 'tilt_rad',
                'penetration_peak_m', 'sdk_current_violation_flags', 'sdk_current_peak_A')}
            np.savez_compressed(folder/'trajectory.npz', **arrays)
            plot_trajectory(folder, records, checkpoint, safe, np)
            report = dict(state='measured', checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_sha,
                checkpoint_iteration=saved['iteration'], format_version=9, algorithm=saved['algorithm'],
                recipe_id=saved['recipe_id'], critic_feature_contract=saved['critic_feature_contract'],
                checkpoint_training_config=saved['config'], fingerprints=binding,
                seed=args.seed, num_envs=args.num_envs, randomized=args.randomized,
                actor='raw', actor_observation_dim=OBS_DIM, action_noise=0.,
                actor_parameters_and_statistics_unchanged=True,
                learning_modules_and_optimizers_not_constructed=True,
                checkpoint_context_indices=saved['context_indices'].tolist(),
                seconds=steps*dt, requested_seconds=args.seconds, active_after_seconds=args.active_after_seconds,
                phase_boundaries_steps=dict(hold_until=hold, fully_active_from=active),
                phase_statistics=phases.report(), reward_phases=rewards_by_phase.report(),
                reward_phase_metrics=rewards_by_phase.flat_metrics(), native_flag_names=FLAG_NAMES,
                yaw_direction='negative world Z yaw is positive task progress', no_reset_jump_counted=True,
                yaw_measurement_source='native world-frame MuJoCo quaternion wxyz',
                world_yaw_frame_parity_max_rad=yaw_frame_parity_max,
                episodes=completed, sustained_rotation_worlds=sorted({episode['world'] for episode in completed if episode['sustained_rotation_observed']}),
                rotation_detection_criteria=dict(active_seconds_min=10, net_target_yaw_degrees_min=90,
                    forward_step_fraction_min=.65, drift_max_m=.02, tilt_max_rad=.35, native_flags=0),
                safe_for_entire_evaluation=safe, native_operating_safety=native, current_proxy=current,
                depth=depth, startup_support=support, full_support_verified=True,
                trace='native_trace.jsonl', reset_events_include_before_and_after_flags=True,
                source_sha256={str(Path(__file__).resolve()): source_sha,
                    str(helper_source): helper_sha},
                wall_seconds=time.time()-started)
            write(folder/'result.json', report)
            status(state='measured', safe=safe, sustained_rotation_worlds=report['sustained_rotation_worlds'])
        except BaseException as error:
            write(folder/'error.json', dict(error=repr(error), wall_seconds=time.time()-started))
            status(state='error', error=repr(error))
            raise
        finally:
            try:
                if probe is not None:
                    probe.close()
            finally:
                if env is not None:
                    env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--folder', type=Path, required=True, help='A new output directory; existing directories are rejected')
    parser.add_argument('--gpu', type=int, default=4)
    parser.add_argument('--num-envs', type=int, default=16)
    parser.add_argument('--seed', type=int, default=31415)
    parser.add_argument('--seconds', type=float, default=38.)
    parser.add_argument('--active-after-seconds', type=float, default=8.)
    parser.add_argument('--randomized', action='store_true')
    args = parser.parse_args()
    assert args.num_envs >= 1 and math.isfinite(args.seconds) and math.isfinite(args.active_after_seconds)
    assert args.seconds > args.active_after_seconds >= 5.
    run(args)


if __name__ == '__main__':
    main()
