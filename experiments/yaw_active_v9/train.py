"""Isolated startup-aware yaw experiment using the verified v8 physical plant."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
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
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.pending')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def fingerprints():
    return dict(base_manifest_sha256=sha(BASE/'v8_manifest.json'),
        sources={str(HERE/name):sha(HERE/name) for name in
                 ('active_runner.py', 'active_diagnostics.py', 'test_active_runner.py', 'train.py')})


def verify_experiment(require_smoke=False):
    from upstream_entry import verify, evidence
    verify()
    evidence()
    current = fingerprints()
    assert json.loads((HERE/'manifest.json').read_text()) == current, 'Experiment source changed; run seal/check again'
    receipt = json.loads((HERE/'cpu_validation.json').read_text())
    assert receipt['state'] == 'passed' and receipt['fingerprints'] == current, 'CPU checks are stale'
    if require_smoke:
        receipt = json.loads((HERE/'gpu_validation.json').read_text())
        assert receipt['state'] == 'passed' and receipt['fingerprints'] == current, 'GPU learning check is missing or stale'
    return current


def run(args):
    binding = verify_experiment(require_smoke=args.command == 'train')
    from portable import select_gpu, verify_support_preview
    helper = args.helper_gpu if args.command == 'train' else None
    primary_uuid = select_gpu(args.gpu, helper)
    # The shared physical locks protect existing jobs, including other v8 runs.
    from monitoring.evaluate_yaw_checkpoint import admit
    name = args.run_name or f'smoke_{int(time.time())}'
    assert Path(name).name == name and name not in ('.', '..')
    folder = HERE/'runs'/name
    folder.mkdir(parents=True, exist_ok=False)
    env = runner = probe = None
    state = dict(state='initializing', pid=os.getpid(), recipe='startup_aware_yaw_v9',
                 gpu=args.gpu, helper_gpu=helper)

    def status(**values):
        state.update(values, updated_unix=time.time())
        write(folder/'status.json', state)

    try:
        with ExitStack() as locks:
            devices = [(args.gpu, primary_uuid)]
            if helper is not None:
                devices.append((helper, os.environ['YAW_HELPER_GPU_UUID']))
            for gpu, uuid in sorted(devices):
                admission = folder/f'gpu{gpu}'
                admission.mkdir()
                locks.enter_context(admit(gpu, uuid, admission, ROOT))
            import torch
            import numpy as np
            import random
            from active_runner import ActiveConfig, ActiveRunner
            from yaw_runtime import make_env
            from native_telemetry import CurrentProbe
            from upstream_entry import restore_support_cache, save_support_cache
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            random.seed(args.seed)
            cfg = ActiveConfig(num_envs=args.num_envs, seed=args.seed,
                iterations=args.iterations, helper=helper is not None, tensorboard=args.command == 'train')
            if args.command == 'gpu-smoke':
                cfg.diagnostic = True
                cfg.min_active_statistics_worlds = min(4, args.num_envs)
                cfg.min_active_statistics_samples = min(256, args.num_envs*32)
            else:
                assert args.num_envs == 4096, 'Production recipe uses4096 worlds'
            cfg.validate()
            write(folder/'launch.json', dict(fingerprints=binding, config=asdict(cfg),
                fresh_initialization=getattr(args, 'resume_from', None) is None,
                resumed_from=getattr(args, 'resume_from', None),
                diagnostic=args.command == 'gpu-smoke'))
            status(phase='native environment')
            env = make_env(cfg.num_envs, device='cuda:0', seed=cfg.seed)
            locks.callback(env.close)
            env.max_common_steps = cfg.warmup_max_steps + int(cfg.iterations/cfg.utd)
            cached = restore_support_cache(env, cfg.seed, cfg.num_envs)
            env._reset_support_progress_callback = lambda value: status(phase='startup support', support_progress=value)
            probe = CurrentProbe(env)
            locks.callback(probe.close)
            runner = ActiveRunner(env, cfg, folder, status)
            locks.callback(runner.close)
            support = env._static_support_cache.report()
            verify_support_preview(support, cfg.num_envs, full=True)
            if cached is None:
                save_support_cache(env, cfg.seed, cfg.num_envs, support)
            write(folder/'startup_support.json', support)
            if args.command == 'support-cache':
                status(state='completed', phase='support cache', support_cached=cached is not None)
                return
            assert all(not opt.state for opt in (runner.opt_wm, runner.opt_actor, runner.opt_critic))
            if args.command == 'gpu-smoke':
                runner.collect(cfg.warmup_steps, cfg.warmup_noise)
                runner.fit_statistics()
                losses = []
                for step in range(3):
                    runner.iteration = step
                    runner.collect(3, cfg.action_noise)
                    values = runner.fit_world_model()
                    values.update(runner.policy_update())
                    assert values['actor_gradient_l2'] > 0, 'Actor update has no return gradient'
                    assert values['actor_gradient_nonzero_fraction'] > 0
                    losses.append(values)
                assert runner.updates['actor'] == 3 and runner.updates['critic'] == 60
                # Check the actual GPU restore path with a CPU-loaded checkpoint,
                # including replay and curriculum, before admitting long runs.
                runner.save('resume_check.pt')
                saved = torch.load(folder/'resume_check.pt', map_location='cpu', weights_only=False)
                restored_iteration, restored_replay = runner._restore(saved, keep_replay=True)
                assert restored_replay and restored_iteration == runner.iteration
                assert runner.updates['actor'] == 3 and runner.updates['critic'] == 60
                (folder/'resume_check.pt').unlink()
                del saved
                assert fingerprints() == binding, 'Sources changed during GPU check'
                receipt = dict(state='passed', fingerprints=binding, config=asdict(cfg),
                    optimizer_updates=runner.updates, losses=losses, gpu_resume_check=True,
                    fixed_statistics=json.loads((folder/'fixed_statistics.json').read_text()),
                    folder=str(folder), diagnostic_weights_discarded=True,
                    scope='Native plant, startup-aware samples/statistics and learning updates; not policy rotation or safety acceptance')
                write(folder/'result.json', receipt)
                write(HERE/'gpu_validation.json', receipt)
            else:
                stopped = [False]
                def stop(*_):
                    stopped[0] = True
                signal.signal(signal.SIGINT, stop)
                signal.signal(signal.SIGTERM, stop)
                resume = (torch.load(args.resume_from, map_location='cpu', weights_only=False)
                          if args.resume_from else None)
                runner.learn(lambda: stopped[0], resume=resume, keep_replay=args.keep_replay)
                status(state='interrupted_saved' if stopped[0] else 'completed')
            if args.command == 'gpu-smoke':
                status(state='completed', phase='GPU learning check')
    except BaseException as error:
        status(state='error', error=repr(error))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('check')
    for command in ('gpu-smoke', 'train', 'support-cache'):
        sub = commands.add_parser(command)
        sub.add_argument('--gpu', type=int, default=4 if command == 'gpu-smoke' else 5)
        sub.add_argument('--helper-gpu', type=int, default=6)
        sub.add_argument('--num-envs', type=int, default=16 if command == 'gpu-smoke' else 4096)
        sub.add_argument('--iterations', type=int, default=21000)
        sub.add_argument('--seed', type=int, default=42)
        sub.add_argument('--run-name')
        if command == 'train':
            sub.add_argument('--resume-from')
            sub.add_argument('--keep-replay', action='store_true')
    args = parser.parse_args()
    if args.command == 'seal':
        from upstream_entry import verify
        verify()
        write(HERE/'manifest.json', fingerprints())
        print('Experiment sources sealed against the existing v8 physical inputs.')
    elif args.command == 'check':
        before = fingerprints()
        assert json.loads((HERE/'manifest.json').read_text()) == before
        result = subprocess.run([sys.executable, '-m', 'unittest', 'discover',
            '-s', str(HERE), '-p', 'test_active_runner.py', '-v'],
            cwd=ROOT, capture_output=True, text=True)
        print(result.stdout, end='')
        print(result.stderr, end='', file=sys.stderr)
        assert result.returncode == 0, 'CPU checks failed'
        assert fingerprints() == before
        write(HERE/'cpu_validation.json', dict(state='passed', fingerprints=before,
            output=result.stdout+result.stderr))
    else:
        run(args)


if __name__ == '__main__':
    main()
