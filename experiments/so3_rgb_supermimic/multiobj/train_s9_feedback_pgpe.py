"""Train image-conditioned finger feedback using whole-episode PGPE on actual physical returns."""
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
import warp as wp

from train_s9_rgbd_ppo import (DEFAULT_ACTOR, FIXED24_KIND, OpenPalmGoalEnv, S9RGBDActor, SO3RGBTask,
    SO3Task, ShapeGoalCurriculum, build_multiobj_rgb_env, collect, eval_env_args, seed_all)
from multiobj.s9_feedback_pgpe import EpisodeGains, FeedbackGains, improve_feedback
from s9_training_state import check_initial_resume, publish, save_atomic, write_configuration


def options():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--actor',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda:0'),default='cuda:0')
    p.add_argument('--seed',type=int,default=2123487)
    p.add_argument('--worlds',type=int,default=1536)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seconds',type=float,default=8.)
    p.add_argument('--updates',type=int,default=8)
    p.add_argument('--save-every',type=int,default=8)
    p.add_argument('--strength',type=float,default=.6)
    p.add_argument('--sigma',type=float,default=.55)
    p.add_argument('--step-size',type=float,default=1.)
    p.add_argument('--return-scale',type=float,default=20.)
    p.add_argument('--target-kl',type=float,default=.035)
    p.add_argument('--hit-bonus',type=float,default=25.)
    p.add_argument('--termination-penalty',type=float,default=19.)
    p.add_argument('--min-goal-deg',type=float,default=25.)
    p.add_argument('--max-goal-deg',type=float,default=180.)
    p.add_argument('--reward-config',type=Path,default=DEFAULT_ACTOR.parents[1]/'args.json')
    p.add_argument('--wrist-sensor',type=Path)
    for flag in ('shape-residual','goal-curriculum','axis-goal-curriculum','near-goal-curriculum',
                 'progress-reward','grasp-acquisition','measure-grasp-acquisition','resume'):
        p.add_argument('--'+flag,action='store_true')
    p.set_defaults(replay_slots=0,mix_compiled_obb=False)
    a=p.parse_args()
    if (min(a.worlds,a.workers,a.updates,a.save_every)<1 or not 0<a.min_goal_deg<=a.max_goal_deg<=180
            or not 0<a.strength<=2 or min(a.sigma,a.step_size,a.target_kl,a.return_scale)<=0 or a.seconds<.05
            or (a.axis_goal_curriculum or a.near_goal_curriculum) and not a.goal_curriculum):
        p.error('Invalid feedback training settings')
    if a.device=='cuda:0' and torch.cuda.device_count()!=1:
        p.error('Expose precisely one GPU')
    return a


def make_physics(args,controller,stack):
    sim=eval_env_args(dict(img_hw=(96,128),vis_readout_kind=FIXED24_KIND),args.worlds,args.seconds,args.seed)
    folder=args.out/'simulation'
    wrist=None
    if args.wrist_sensor is not None:
        from s9_replay_sensor import ReplayWristSensor
        wrist=ReplayWristSensor.load(args.wrist_sensor,device=args.device,seed=args.seed)
    env_data=build_multiobj_rgb_env(sim,folder,stack,device=args.device,enable_camera=wrist is None)
    env,_,layout=env_data[:3]
    if not math.isclose(env.step_dt,controller.dt) or tuple(env.scene['robot'].joint_names[j] for j in layout.term.target_ids)!=controller.joint_names:
        raise ValueError('Incompatible physical control ordering or period')
    renderer=OpenPalmGoalEnv(sim,folder,stack,batch_worlds=min(64,args.worlds),device=args.device,split='train')
    settings=json.loads(args.reward_config.read_text())
    rewards={k:settings[k] for k,v in inspect.signature(SO3Task).parameters.items() if v.kind==inspect.Parameter.KEYWORD_ONLY}
    default_q=env.scene['robot'].data.default_joint_pos[0,layout.term.target_ids]
    task=SO3RGBTask(SO3Task(layout.nj,default_q,layout.base_p[0],layout.base_q[0],controller.dt,**rewards))
    if not math.isclose(task.base.goal_tol_rad,.25) or task.base.hold_steps!=2:
        raise ValueError('Use the registered physical success and hold criterion')
    return sim,env_data,renderer,wrist,task,default_q,rewards


def run(args):
    args.out.mkdir(exist_ok=args.resume,parents=True)
    cfg={k:(str(v.resolve()) if isinstance(v,Path) else v) for k,v in vars(args).items() if k not in ('resume','updates','save_every')}
    for key in ('actor','wrist_sensor','reward_config'):
        source=getattr(args,key)
        if source is not None:
            with source.open('rb') as f:cfg[key+'_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    seed_all(args.seed)
    wp.set_device(args.device)
    with ExitStack() as stack:
        lock=stack.enter_context((args.out/'.trainer.lock').open('a'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.device.startswith('cuda'):
            stack.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream(args.device))))
        controller=S9RGBDActor(args.actor,device=args.device,workers=args.workers,shape_residual=args.shape_residual)
        stack.callback(controller.close)
        if controller.synergy_head is not None or not controller.shape_residual:
            raise ValueError('PGPE needs a shape-conditioned frozen S9 actor with no persistent synergy head')
        controller.actor.eval().requires_grad_(False)
        if controller.feedback_head is None:
            controller.feedback_head=FeedbackGains(controller.joint_names,args.strength).to(args.device)
        head=controller.feedback_head
        if head.strength!=args.strength:
            raise ValueError('The initial feedback policy uses a different strength')
        curriculum=ShapeGoalCurriculum(args.max_goal_deg,allow_nearer=args.near_goal_curriculum,
                                      by_axis=args.axis_goal_curriculum) if args.goal_curriculum else None
        first=1
        state_path=args.out/'training_state.pt'
        if args.resume and state_path.exists():
            ck=torch.load(state_path,map_location='cpu',weights_only=True)
            if ck['config']!=cfg:
                raise ValueError('Resume configuration differs from the committed feedback policy')
            head.load_state_dict(ck['export']['s9_feedback_pgpe']['weights'])
            if curriculum is not None:curriculum.load_state_dict(ck['curriculum'])
            if ck['update']==args.updates:ck['numbered']=True
            publish(args.out,ck,recovering=True)
            first=ck['update']+1
            if first>args.updates:
                if not (args.out/f'actor_{args.updates:05d}.pt').is_file():
                    raise ValueError('Requested historical snapshot was not published')
                return
        elif args.resume:
            check_initial_resume(args.out,cfg)
        write_configuration(args.out/'configuration.json',dict(training=cfg))
        sim,env_data,renderer,wrist,task,default_q,rewards=make_physics(args,controller,stack)
        write_configuration(args.out/'configuration.json',dict(training=cfg,qr_reward=rewards,discount=1.))
        source=torch.load(args.actor,map_location='cpu',weights_only=True)
        source.update(controller.actor_checkpoint_config(),**controller.optics.vision.checkpoint_config(args.out/'actor.pt'))
        frozen=source.pop('state_dict');source.pop('s9_feedback_pgpe',None)
        source.update(q_default=default_q.detach().cpu().clone(),optical_delay_steps=controller.delay)
        for update in range(first,args.updates+1):
            started=time.perf_counter();policy=EpisodeGains(args.sigma)
            batch,stats=next(collect(args,controller,None,env_data,renderer,task,update,curriculum,wrist,sim,decision_policy=policy))
            stats.update(policy.measurements(stats['frames']))
            stats.update(improve_feedback(head,batch,sigma=args.sigma,step_size=args.step_size,target_kl=args.target_kl,return_scale=args.return_scale))
            stats['active_training_frames_per_second']=stats['frames']/(time.perf_counter()-started)
            export=dict(source,s9_feedback_pgpe=head.checkpoint(),physical_feedback_pgpe=dict(update=update,config=cfg))
            state=dict(update=update,config=cfg,export=export,actor=frozen,
                       curriculum=curriculum.state_dict() if curriculum is not None else None,stats=stats,
                       numbered=update%args.save_every==0 or update in (1,args.updates))
            save_atomic(state,state_path);publish(args.out,state)
            print(json.dumps(stats,allow_nan=False),flush=True)


if __name__=='__main__':run(options())
