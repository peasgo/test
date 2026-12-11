"""Train the optical actor with twin-Q learning and live SO(3) experience replay."""

import argparse
from contextlib import ExitStack
from copy import deepcopy
import fcntl
import hashlib
import inspect
import json
import math
from pathlib import Path
import time

import torch
import warp as wp

from train_s9_rgbd_ppo import (
    DEFAULT_ACTOR, FIXED24_KIND, OpenPalmGoalEnv, S9RGBDActor, SO3RGBTask, SO3Task,
    build_multiobj_rgb_env, collect, eval_env_args, seed_all,
)
from s9_online_hindsight import PhysicalTransitions, TransitionBuffer, TwinQ, update_td3
from s9_training_state import check_initial_resume, publish, save_atomic, write_configuration


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actor', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cuda:0')
    parser.add_argument('--seed', type=int, default=8923067)
    parser.add_argument('--worlds', type=int, default=384)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seconds', type=float, default=8.)
    parser.add_argument('--updates', type=int, default=8)
    parser.add_argument('--save-every', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--replay-capacity', type=int, default=262144)
    parser.add_argument('--prefer-wide-hindsight', action='store_true',
                        help='Select an attained 120-180 degree goal when the same trajectory has one')
    parser.add_argument('--gradient-steps', type=int, default=160)
    parser.add_argument('--return-steps', type=int, default=1,
                        help='Accumulate this many consecutive physical rewards before bootstrapping')
    parser.add_argument('--critic-warmup', type=int, default=2)
    parser.add_argument('--policy-lr', type=float, default=5e-5)
    parser.add_argument('--actor-kl-limit', type=float,
                        help='Limit each actor update block on real observations from the latest physical rollout')
    parser.add_argument('--value-lr', type=float, default=3e-4)
    parser.add_argument('--gamma', type=float, default=.99)
    parser.add_argument('--sigma', type=float, default=.26)
    parser.add_argument('--hit-bonus', type=float, default=25.)
    parser.add_argument('--termination-penalty', type=float, default=19.)
    parser.add_argument('--min-goal-deg', type=float, default=25.)
    parser.add_argument('--max-goal-deg', type=float, default=180.)
    parser.add_argument('--reward-config', type=Path, default=DEFAULT_ACTOR.parents[1] / 'args.json')
    parser.add_argument('--wrist-sensor', type=Path)
    parser.add_argument('--hybrid-wrist', action='store_true')
    parser.add_argument('--hybrid-wrist-stride', type=int, default=1)
    parser.add_argument('--shape-residual', action='store_true')
    parser.add_argument('--progress-reward', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.set_defaults(replay_slots=0, mix_compiled_obb=False)
    args = parser.parse_args()
    if (min(args.worlds, args.workers, args.updates, args.save_every, args.batch_size,
            args.replay_capacity, args.gradient_steps, args.hybrid_wrist_stride, args.return_steps) < 1
            or args.critic_warmup < 0 or not 0 < args.min_goal_deg <= args.max_goal_deg <= 180
            or args.seconds < .05 or not 0 < args.gamma <= 1
            or args.return_steps > round(args.seconds / .05)
            or min(args.policy_lr, args.value_lr, args.sigma, args.hit_bonus) <= 0.
            or (args.actor_kl_limit is not None and (not math.isfinite(args.actor_kl_limit) or args.actor_kl_limit <= 0.))):
        parser.error('Invalid online hindsight or physical rollout parameters')
    args.hybrid_wrist = args.hybrid_wrist or args.hybrid_wrist_stride > 1
    if args.hybrid_wrist and args.wrist_sensor is None:
        parser.error('The hybrid wrist requires a capture error model')
    if args.device.startswith('cuda') and torch.cuda.device_count() != 1:
        parser.error('Expose exactly one physical GPU')
    return args


def wrist_reader(args):
    if args.wrist_sensor is None:
        return None
    from s9_replay_sensor import ReplayWristSensor

    sensor = ReplayWristSensor.load(args.wrist_sensor, device=args.device, seed=args.seed)
    if args.hybrid_wrist_stride > 1:
        from s9_keyframe_wrist import KeyframeWristSensor
        return KeyframeWristSensor(sensor, args.hybrid_wrist_stride)
    if args.hybrid_wrist:
        from s9_hybrid_wrist import HybridWristSensor
        return HybridWristSensor(sensor)
    return sensor


def parameters_cpu(module):
    return {name: value.detach().cpu() for name, value in module.state_dict().items()}


def run(args):
    args.out.mkdir(parents=True, exist_ok=args.resume)
    cfg = {key: str(value.resolve()) if isinstance(value, Path) else value
           for key, value in vars(args).items() if key not in ('resume', 'updates', 'save_every')}
    if not args.prefer_wide_hindsight:
        cfg.pop('prefer_wide_hindsight')
    if args.actor_kl_limit is None:
        cfg.pop('actor_kl_limit')
    if args.return_steps == 1:
        cfg.pop('return_steps')
    for key in ('actor', 'reward_config', 'wrist_sensor'):
        path = getattr(args, key)
        if path is not None:
            with path.open('rb') as handle:
                cfg[key + '_sha256'] = hashlib.file_digest(handle, 'sha256').hexdigest()
    seed_all(args.seed)
    wp.set_device(args.device)
    with ExitStack() as stack:
        lock = stack.enter_context((args.out / '.trainer.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.device.startswith('cuda'):
            stack.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream(args.device))))
        controller = S9RGBDActor(args.actor, device=args.device, workers=args.workers,
                                 shape_residual=args.shape_residual)
        stack.callback(controller.close)
        actor = controller.actor.eval()
        if controller.synergy_head is not None or controller.feedback_head is not None or controller.delay != 1:
            raise ValueError('Online hindsight requires a direct policy and the one-tick optical delay')
        critic = TwinQ(actor.obs_dim, len(controller.joint_names)).to(args.device)
        target_actor = deepcopy(actor).requires_grad_(False)
        target_critic = deepcopy(critic).requires_grad_(False)
        actor_opt = torch.optim.Adam(actor.parameters(), lr=args.policy_lr)
        critic_opt = torch.optim.Adam(critic.parameters(), lr=args.value_lr)
        original, hindsight = (TransitionBuffer(args.replay_capacity, args.device) for _ in range(2))
        checkpoint = args.out / 'training_state.pt'
        first = 1
        if args.resume and checkpoint.is_file():
            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if saved['config'] != cfg:
                raise ValueError('Online hindsight resume configuration differs from the checkpoint')
            for module, name in ((actor, 'actor'), (critic, 'critic'),
                                 (target_actor, 'target_actor'), (target_critic, 'target_critic')):
                module.load_state_dict(saved[name])
            actor_opt.load_state_dict(saved['optimizer'])
            critic_opt.load_state_dict(saved['value_optimizer'])
            original.restore(saved['original_replay'])
            hindsight.restore(saved['hindsight_replay'])
            publish(args.out, saved, recovering=True)
            first = saved['update'] + 1
            if first > args.updates:
                if not (args.out / f'actor_{args.updates:05d}.pt').is_file():
                    raise ValueError('The requested numbered checkpoint was not published')
                return
            del saved
        elif args.resume:
            check_initial_resume(args.out, cfg)
        write_configuration(args.out / 'configuration.json', dict(training=cfg))

        sim = eval_env_args(dict(img_hw=(96, 128), vis_readout_kind=FIXED24_KIND),
                            args.worlds, args.seconds, args.seed)
        folder = args.out / 'simulation'
        sensor = wrist_reader(args)
        env_data = build_multiobj_rgb_env(sim, folder, stack, device=args.device,
                                         enable_camera=sensor is None or args.hybrid_wrist)
        env, _, layout = env_data[:3]
        if not math.isclose(env.step_dt, controller.dt) or tuple(
            env.scene['robot'].joint_names[i] for i in layout.term.target_ids
        ) != controller.joint_names:
            raise ValueError('Physical control order or frequency differs from the optical policy')
        renderer = OpenPalmGoalEnv(sim, folder, stack, batch_worlds=min(64, args.worlds),
                                   device=args.device, split='train')
        settings = json.loads(args.reward_config.read_text())
        rewards = {key: settings[key] for key, parameter in inspect.signature(SO3Task).parameters.items()
                   if parameter.kind == inspect.Parameter.KEYWORD_ONLY}
        default_q = env.scene['robot'].data.default_joint_pos[0, layout.term.target_ids]
        task = SO3RGBTask(SO3Task(layout.nj, default_q, layout.base_p[0], layout.base_q[0], controller.dt, **rewards))
        if not math.isclose(task.base.goal_tol_rad, .25) or task.base.hold_steps != 2:
            raise ValueError('Use the original physical tolerance and hold requirement')
        write_configuration(args.out / 'configuration.json', dict(training=cfg, qr_reward=rewards))
        source = torch.load(args.actor, map_location='cpu', weights_only=True)
        source.update(controller.actor_checkpoint_config(), **controller.optics.vision.checkpoint_config(args.out / 'actor.pt'))
        source.pop('state_dict')
        source.update(q_default=default_q.detach().cpu().clone(), optical_delay_steps=controller.delay)

        for update in range(first, args.updates + 1):
            start = time.perf_counter()
            policy = PhysicalTransitions(args, update)
            _, stats = next(collect(args, controller, None, env_data, renderer, task, update,
                                    wrist_sensor=sensor, sim_cfg=sim, decision_policy=policy))
            real_rows, her_rows, relabel_stats = policy.replay(controller, task)
            original.add(real_rows)
            hindsight.add(her_rows)
            stats.update(relabel_stats)
            stats['real_replay_added'] = len(real_rows['reward'])
            stats['hindsight_replay_added'] = len(her_rows['reward']) if her_rows is not None else 0
            audit_obs = None
            if args.actor_kl_limit is not None and update > args.critic_warmup:
                candidates = real_rows['obs']
                pick = torch.linspace(0, len(candidates) - 1, min(len(candidates), 4096),
                                      device=candidates.device).long()
                audit_obs = candidates[pick]
            del policy, real_rows, her_rows
            stats.update(update_td3(args, controller, critic, target_actor, target_critic, actor_opt,
                                    critic_opt, original, hindsight, update, audit_obs))
            stats['active_training_frames_per_second'] = stats['frames'] / (time.perf_counter() - start)
            export = dict(source, online_hindsight_td3=dict(update=update, config=cfg))
            state = dict(update=update, config=cfg, export=export,
                         actor=parameters_cpu(actor), critic=parameters_cpu(critic),
                         target_actor=parameters_cpu(target_actor), target_critic=parameters_cpu(target_critic),
                         optimizer=actor_opt.state_dict(), value_optimizer=critic_opt.state_dict(),
                         original_replay=original.checkpoint(), hindsight_replay=hindsight.checkpoint(), stats=stats,
                         numbered=(update % args.save_every == 0 or update in (1, args.updates)
                                   or args.actor_kl_limit is not None and update == args.critic_warmup + 1))
            save_atomic(state, checkpoint)
            publish(args.out, state)
            del state
            print(json.dumps(stats, allow_nan=False), flush=True)


if __name__ == '__main__':
    run(options())
