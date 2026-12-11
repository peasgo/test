"""Train persistent optical finger synergies by direct physical episodic policy gradients."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import inspect
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
import warp as wp

from train_s9_rgbd_ppo import (DEFAULT_ACTOR, FIXED24_KIND, OpenPalmGoalEnv, S9RGBDActor, SO3RGBTask,
    SO3Task, ShapeGoalCurriculum, build_multiobj_rgb_env, collect, eval_env_args, seed_all)
from multiobj.s9_synergy import CategoricalSynergyHead, SynergyHead, VisualRouteHead
from s9_training_state import check_initial_resume, publish, save_atomic, write_configuration


class Decisions:
    """Collect the return-to-go and optional physical outcomes of executed decisions."""
    def __init__(self, sigma, *, record_option_steps=False):
        self.sigma = sigma
        self.record_option_steps = record_option_steps
        self.rows = []
        self.rewards = []
        self.physical_steps = []
        self.logit_squared = 0.
        self.action_squared = 0.

    def act(self, controller, obs, reset, active, remaining, tick):
        stream = controller.synergy_stream
        action, decision = stream.step(controller, obs, reset, active=active, sigma=self.sigma)
        if decision is not None:
            ids, normalized, mean, latent = decision
            self.rows.append((tick, ids, normalized, remaining[ids], mean, latent))
        self.logit_squared += stream.offset[active].square().sum()
        self.action_squared += stream.last_action_difference[active].square().sum()
        return action

    def record(self, reward, active):
        self.rewards.append(torch.where(active,reward,0.))

    def record_step(self, active, progress, hit, drop, ended):
        self.physical_steps.append((active.clone(), torch.where(active, progress, 0.), hit, drop, ended))

    def option_replay(self, batch):
        """Link each decision to the next decision from the same still-active episode."""
        if batch is None:
            return None
        obs, time_left, logits, action, returns = batch
        start = torch.cat([torch.full_like(ids, t) for t, ids, *_ in self.rows])
        world = torch.cat([row[1] for row in self.rows])
        active, progress, hit, drop, ended = [torch.stack(parts) for parts in zip(*self.physical_steps, strict=True)]
        reward = torch.stack(self.rewards)
        horizon, worlds = active.shape
        if (not self.record_option_steps or reward.shape != active.shape or action.ndim != 1
                or not torch.equal(active, torch.arange(horizon, device=active.device)[:, None] < active.sum(0))):
            raise ValueError('Option replay requires uninterrupted first-target episodes and discrete actions')
        ordered = torch.argsort(world * horizon + start)
        predecessor, successor = ordered[:-1], ordered[1:]
        same_episode = world[predecessor] == world[successor]
        following = torch.full_like(start, -1)
        following[predecessor[same_episode]] = successor[same_episode]
        terminal = following < 0
        stop = torch.where(terminal, active.sum(0)[world], start[following])
        if not (stop > start).all() or not active[start, world].all():
            raise ValueError('An option has no executed physical step')

        def span(values):
            total = torch.cat((values.new_zeros(1, worlds), values.cumsum(0)))
            return total[stop, world] - total[start, world]

        # For either a terminal option or a continued option, the physical
        # reward through the boundary must telescope to the existing PPO return.
        remaining_return = torch.where(terminal, 0., returns[following])
        option_reward = span(reward)
        torch.testing.assert_close(option_reward, returns - remaining_return, rtol=1.e-5, atol=1.e-4)
        return dict(observation=obs, time_left=time_left, action=action, behavior_logits=logits,
                    world=world, start_tick=start, ticks=stop-start, next_index=following,
                    reward=option_reward, progress_deg=span(progress).rad2deg(),
                    hit=span(hit).bool(), drop=span(drop).bool(), ended=span(ended).bool())

    def batch(self):
        if not self.rows:
            return None
        rewards = torch.stack(self.rewards)
        future = rewards.flip((0,)).cumsum(0).flip((0,))
        obs, remaining, means, latent = [torch.cat([row[i] for row in self.rows]) for i in range(2,6)]
        returns = torch.cat([future[t,ids] for t,ids,*_ in self.rows])
        return obs, remaining, means, latent, returns

    def measurements(self, frames, worlds):
        n=sum(len(row[1]) for row in self.rows)
        return dict(synergy_decisions=n, decisions_per_world=n/worlds,
                    applied_logit_offset_rms=math.sqrt(float(self.logit_squared)/max(1,21*frames)),
                    applied_normalized_action_delta_rms=math.sqrt(float(self.action_squared)/max(1,21*frames)))


def physical_update(args, head, critic, actor_opt, critic_opt, data):
    categorical = isinstance(head, (CategoricalSynergyHead, VisualRouteHead))
    kl_name = 'categorical_kl' if categorical else 'gaussian_kl'
    if data is None:
        return dict(actor_minibatches=0, **{kl_name: 0.})
    obs, remaining, old, sampled, returns = data
    value_obs = torch.cat((obs,remaining[:,None]),1)

    def log_probability(parameters, action):
        if categorical:
            return parameters.log_softmax(-1).gather(1, action[:, None]).squeeze(1)
        return -.5 * ((action - parameters) / args.sigma).square().sum(-1)

    def divergence(before, after):
        if categorical:
            first, second = before.log_softmax(-1), after.log_softmax(-1)
            return ((first - second) * first.exp()).sum(-1).mean()
        return .5 * ((after - before) / args.sigma).square().sum(-1).mean()

    with torch.no_grad():
        before_v=critic(value_obs).squeeze(-1)
        advantage=returns-before_v
        advantage=(advantage-advantage.mean())/advantage.std(unbiased=False).clamp_min(1e-6)
        old_log_probability = log_probability(old, sampled)
        initial=[p.detach().clone() for p in head.parameters()]
    open_actor=True
    minibatches=0
    for _ in range(args.epochs):
        for ids in torch.randperm(len(returns),device=obs.device).split(args.batch_size):
            estimate=critic(value_obs[ids]).squeeze(-1)
            value_loss=nn.functional.smooth_l1_loss(estimate,returns[ids])
            critic_opt.zero_grad(set_to_none=True)
            value_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(),2.,error_if_nonfinite=True)
            critic_opt.step()
            if not open_actor:
                continue
            mu=head(obs[ids])
            if divergence(old[ids], mu.detach()).item() > args.target_kl:
                open_actor=False
                continue
            ratio = (log_probability(mu, sampled[ids]) - old_log_probability[ids]).clamp(-25., 25.).exp()
            adv=advantage[ids]
            loss=-torch.minimum(ratio*adv,ratio.clamp(1.-args.clip,1.+args.clip)*adv).mean()
            actor_opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            actor_opt.step()
            minibatches+=1
    with torch.no_grad():
        for _ in range(12):
            mu=torch.cat([head(part) for part in obs.split(args.batch_size)])
            kl = divergence(old, mu).item()
            if not math.isfinite(kl):
                raise FloatingPointError('Nonfinite option policy KL')
            if kl<=args.target_kl:
                break
            for p, start in zip(head.parameters(),initial,strict=True):
                p.lerp_(start,.5)
        else:
            raise RuntimeError('Could not satisfy KL bound for the persistent action policy')
    result = dict(actor_minibatches=minibatches, decision_mean_return=float(returns.mean()),
                  decision_return_std=float(returns.std(unbiased=False)), pre_update_value_mae=float((returns-before_v).abs().mean()),
                  **{kl_name: kl})
    if categorical:
        key = 'route_counts' if isinstance(head, VisualRouteHead) else 'finger_action_counts'
        result[key] = torch.bincount(sampled, minlength=head.net[-1].out_features).tolist()
    return result


def options():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--actor',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda:0'),default='cuda:0')
    p.add_argument('--seed',type=int,default=1923487)
    p.add_argument('--worlds',type=int,default=1536)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seconds',type=float,default=8.)
    p.add_argument('--updates',type=int,default=8)
    p.add_argument('--save-every',type=int,default=8)
    p.add_argument('--batch-size',type=int,default=512)
    p.add_argument('--epochs',type=int,default=6)
    p.add_argument('--period',type=int,default=24)
    options = p.add_mutually_exclusive_group()
    options.add_argument('--categorical-synergy', action='store_true')
    options.add_argument('--visual-route', action='store_true')
    p.add_argument('--matched-visual-route', action='store_true',
                   help='Train one route decision on the physical returns of all four exact continuations')
    p.add_argument('--route-ticks', type=int, default=12)
    p.add_argument('--start-tick', type=int, default=80)
    p.add_argument('--strength',type=float,default=.6)
    p.add_argument('--sigma',type=float,default=.65)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--value-lr',type=float,default=6e-4)
    p.add_argument('--target-kl',type=float,default=.035)
    p.add_argument('--clip',type=float,default=.18)
    p.add_argument('--hit-bonus',type=float,default=25.)
    p.add_argument('--termination-penalty',type=float,default=19.)
    p.add_argument('--min-goal-deg',type=float,default=25.)
    p.add_argument('--max-goal-deg',type=float,default=180.)
    p.add_argument('--reward-config',type=Path,default=DEFAULT_ACTOR.parents[1]/'args.json')
    p.add_argument('--wrist-sensor',type=Path)
    p.add_argument('--hybrid-wrist', action='store_true')
    p.add_argument('--hybrid-wrist-stride', type=int, default=1)
    p.add_argument('--shape-residual', action='store_true')
    p.add_argument('--goal-curriculum',action='store_true')
    p.add_argument('--axis-goal-curriculum',action='store_true')
    p.add_argument('--near-goal-curriculum',action='store_true')
    p.add_argument('--progress-reward',action='store_true')
    p.add_argument('--grasp-acquisition',action='store_true')
    p.add_argument('--measure-grasp-acquisition',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.set_defaults(replay_slots=0, mix_compiled_obb=False, exploration_rho=0.)
    args=p.parse_args()
    if (min(args.worlds,args.workers,args.updates,args.save_every,args.epochs,args.period,args.batch_size)<1
            or not 0<args.min_goal_deg<=args.max_goal_deg<=180 or args.seconds<.05
            or min(args.sigma,args.lr,args.value_lr,args.target_kl)<=0 or not 0<args.clip<1
            or not 0<args.strength<=2 or ((args.near_goal_curriculum or args.axis_goal_curriculum) and not args.goal_curriculum)):
        p.error('Invalid persistent action or environment settings')
    if args.hybrid_wrist_stride > 1:
        args.hybrid_wrist = True
    if args.hybrid_wrist_stride < 1 or (args.hybrid_wrist and args.wrist_sensor is None):
        p.error('A hybrid wrist requires an optical error model and a positive image stride')
    if (args.categorical_synergy or args.visual_route) and not 0 <= args.start_tick < round(args.seconds / .05):
        p.error('The first categorical decision must be inside the physical episode')
    if args.visual_route and (not 0 < args.route_ticks <= args.period or args.strength > 1.):
        p.error('The visual route window must fit inside its decision period with a convex mixing strength')
    if args.matched_visual_route and (not args.visual_route or args.goal_curriculum or not args.start_tick
                                     or args.start_tick + args.route_ticks > round(args.seconds / .05)):
        p.error('Matched routes require a live branch with its full route window and the original goal distribution')
    if args.device=='cuda:0' and torch.cuda.device_count()!=1:
        p.error('Expose precisely one GPU')
    return args


def tensor_state(module):
    return {k:v.detach().cpu() for k,v in module.state_dict().items()}


def run(args):
    args.out.mkdir(exist_ok=args.resume,parents=True)
    cfg={k:(str(v.resolve()) if isinstance(v,Path) else v) for k,v in vars(args).items()
         if k not in ('resume','updates','save_every','exploration_rho')}
    if not args.categorical_synergy:
        cfg.pop('categorical_synergy')
    if not (args.categorical_synergy or args.visual_route):
        cfg.pop('start_tick')
    if not args.visual_route:
        cfg.pop('visual_route')
        cfg.pop('route_ticks')
    if not args.matched_visual_route:
        cfg.pop('matched_visual_route')
    if not args.hybrid_wrist:
        cfg.pop('hybrid_wrist')
        cfg.pop('hybrid_wrist_stride')
    if not args.axis_goal_curriculum:
        cfg.pop('axis_goal_curriculum')
    for key in ('actor','wrist_sensor','reward_config'):
        source=getattr(args,key)
        if source is not None:
            with source.open('rb') as f:
                cfg[key+'_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    seed_all(args.seed)
    wp.set_device(args.device)
    with ExitStack() as stack:
        lock=stack.enter_context((args.out/'.trainer.lock').open('a'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.device.startswith('cuda'):
            stack.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream(args.device))))
        controller=S9RGBDActor(args.actor,device=args.device,workers=args.workers,shape_residual=args.shape_residual)
        stack.callback(controller.close)
        controller.actor.eval().requires_grad_(False)
        if controller.feedback_head is not None:
            raise ValueError('Use train_s9_feedback_pgpe.py for an optical feedback PGPE policy')
        width=controller.actor.obs_dim
        if controller.synergy_head is None:
            if args.visual_route:
                controller.synergy_head = VisualRouteHead(width, controller.joint_names, args.period,
                    args.strength, args.start_tick, args.route_ticks, once=args.matched_visual_route).to(args.device)
            elif args.categorical_synergy:
                controller.synergy_head = CategoricalSynergyHead(width, controller.joint_names, args.period,
                                                               args.strength, args.start_tick).to(args.device)
            else:
                controller.synergy_head = SynergyHead(width, controller.joint_names, args.period, args.strength).to(args.device)
        head=controller.synergy_head
        expected_type = (VisualRouteHead if args.visual_route else
                         CategoricalSynergyHead if args.categorical_synergy else SynergyHead)
        if type(head) is not expected_type or (head.period, head.strength) != (args.period, args.strength):
            raise ValueError('Initial persistent actor uses a different option period or strength')
        if (args.categorical_synergy or args.visual_route) and head.start_tick != args.start_tick:
            raise ValueError('Initial categorical actor uses a different first decision tick')
        if args.visual_route and (head.route_ticks != args.route_ticks or head.once != args.matched_visual_route):
            raise ValueError('Initial visual route actor uses a different steering window')
        critic=nn.Sequential(nn.Linear(width+1,128),nn.LayerNorm(128),nn.ELU(),nn.Linear(128,64),
                             nn.ELU(),nn.Linear(64,1)).to(args.device)
        actor_opt=torch.optim.Adam(head.parameters(),lr=args.lr)
        critic_opt=torch.optim.Adam(critic.parameters(),lr=args.value_lr)
        curriculum=(ShapeGoalCurriculum(args.max_goal_deg,allow_nearer=args.near_goal_curriculum,
                                        by_axis=args.axis_goal_curriculum) if args.goal_curriculum else None)
        first=1
        state_path=args.out/'training_state.pt'
        if args.resume and state_path.exists():
            ck=torch.load(state_path,map_location='cpu',weights_only=True)
            if ck['config']!=cfg:
                raise ValueError('Resume configuration differs from committed persistent policy')
            head.load_state_dict(ck['export']['s9_synergy']['weights'])
            critic.load_state_dict(ck['critic'])
            actor_opt.load_state_dict(ck['optimizer'])
            critic_opt.load_state_dict(ck['value_optimizer'])
            if curriculum is not None:
                curriculum.load_state_dict(ck['curriculum'])
            publish(args.out,ck,recovering=True)
            first=ck['update']+1
            if first>args.updates:
                if not (args.out/f'actor_{args.updates:05d}.pt').is_file():
                    raise ValueError('Requested historical snapshot was not published')
                return
        elif args.resume:
            check_initial_resume(args.out,cfg)
        write_configuration(args.out/'configuration.json',dict(training=cfg))
        sim=eval_env_args(dict(img_hw=(96,128),vis_readout_kind=FIXED24_KIND),args.worlds,args.seconds,args.seed)
        folder=args.out/'simulation'
        wrist_sensor=None
        if args.wrist_sensor is not None:
            from s9_replay_sensor import ReplayWristSensor
            wrist_sensor=ReplayWristSensor.load(args.wrist_sensor,device=args.device,seed=args.seed)
        if args.hybrid_wrist_stride > 1:
            from s9_keyframe_wrist import KeyframeWristSensor
            wrist_sensor = KeyframeWristSensor(wrist_sensor, args.hybrid_wrist_stride)
        elif args.hybrid_wrist:
            from s9_hybrid_wrist import HybridWristSensor
            wrist_sensor = HybridWristSensor(wrist_sensor)
        env_data = build_multiobj_rgb_env(sim, folder, stack, device=args.device,
                                         enable_camera=wrist_sensor is None or args.hybrid_wrist)
        env,_,layout=env_data[:3]
        if not math.isclose(env.step_dt,controller.dt) or tuple(env.scene['robot'].joint_names[j] for j in layout.term.target_ids)!=controller.joint_names:
            raise ValueError('Incompatible physical control ordering or period')
        renderer=OpenPalmGoalEnv(sim,folder,stack,batch_worlds=min(64,args.worlds),device=args.device,split='train')
        settings=json.loads(args.reward_config.read_text())
        rewards={key:settings[key] for key,v in inspect.signature(SO3Task).parameters.items() if v.kind==inspect.Parameter.KEYWORD_ONLY}
        default_q=env.scene['robot'].data.default_joint_pos[0,layout.term.target_ids]
        task=SO3RGBTask(SO3Task(layout.nj,default_q,layout.base_p[0],layout.base_q[0],controller.dt,**rewards))
        if not math.isclose(task.base.goal_tol_rad,.25) or task.base.hold_steps!=2:
            raise ValueError('Use the registered physical success and hold criterion')
        write_configuration(args.out/'configuration.json',dict(training=cfg,qr_reward=rewards,discount=1.))
        source=torch.load(args.actor,map_location='cpu',weights_only=True)
        source.update(controller.actor_checkpoint_config(),**controller.optics.vision.checkpoint_config(args.out/'actor.pt'))
        source.pop('state_dict')
        source.update(q_default=default_q.detach().cpu().clone(),optical_delay_steps=controller.delay)
        frozen=tensor_state(controller.actor)
        for update in range(first,args.updates+1):
            started=time.perf_counter()
            if args.matched_visual_route:
                from s9_matched_visual_route import collect_routes, improve_routes
                batch, stats = collect_routes(args, collect, controller, env_data, renderer, task, update,
                                              wrist_sensor, sim)
                stats.update(improve_routes(args, head, actor_opt, batch))
                frames = sum(stats.get('route_frames', [stats['frames']])) - (
                    3 * stats.get('route_shared_prefix_frames', 0))
            else:
                policy=Decisions(args.sigma, record_option_steps=args.categorical_synergy)
                batch,stats=next(collect(args,controller,None,env_data,renderer,task,update,curriculum,wrist_sensor,sim,decision_policy=policy))
                stats.update(policy.measurements(stats['frames'],stats['trials']))
                stats.update(physical_update(args,head,critic,actor_opt,critic_opt,batch))
                frames = stats['frames']
            stats['active_training_frames_per_second']=frames/(time.perf_counter()-started)
            export=dict(source,s9_synergy=head.checkpoint(),physical_synergy_ppo=dict(update=update,config=cfg))
            state=dict(update=update,config=cfg,export=export,actor=frozen,critic=tensor_state(critic),
                       optimizer=actor_opt.state_dict(),value_optimizer=critic_opt.state_dict(),
                       curriculum=curriculum.state_dict() if curriculum is not None else None,stats=stats,
                       numbered=update%args.save_every==0 or update in (1,args.updates))
            if args.categorical_synergy:
                replay = policy.option_replay(batch)
                if replay is not None:
                    replay_folder = args.out / 'option_replay'
                    replay_folder.mkdir(exist_ok=True)
                    save_atomic(dict(schema=1, update=update, train_seed=args.seed, horizon=round(args.seconds/controller.dt),
                                     actor_sha256=cfg['actor_sha256'], menu=head.menu.detach().cpu(),
                                     **{key: value.detach().cpu() for key, value in replay.items()}),
                                replay_folder / f'update_{update:05d}.pt')
            save_atomic(state,state_path)
            publish(args.out,state)
            print(json.dumps(stats,allow_nan=False),flush=True)


if __name__=='__main__':
    run(options())
