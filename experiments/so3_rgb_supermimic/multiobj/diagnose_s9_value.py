"""Paired held-seed value diagnostics against actual discounted physical rewards."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import tempfile

import torch
from torch import nn
import warp as wp

from fit_s9_offline_her import RUN, SOURCE, FORK_SEEDS, observation_history, S9RGBDActor
from fit_s9_hindsight import read_pair
from s9_value_features import contact_parameters, value_physics
from s9_progress_reward import first_goal_reward, progress_reward_delta, rotation_progress_during_shift
from eval_s9_rgbd_actor import evaluate
from eval_multiobj_supermimic import build_multiobj_rgb_env, eval_env_args
from multiobj.fixed24_readout import FIXED24_KIND
from so3_rgb_task import SO3RGBTask, matrix_to_quat, rot6d_to_matrix, state_quat_to_rot6d
from so3_task import SO3Task,geodesic_error
from upstream_env import read_plant,context_full


def rewards(d,task,cfg,ids):
    m=d['meta']; s=d['state']; a=d['action']; active=d['active']; T,N=active.shape
    inds=torch.arange(N).repeat(T)
    eligible=d['goal_reached']; done=d['physics_done']
    time_out=d.get('time_out',torch.zeros_like(done))
    def repeat(v): return v[inds]
    g=m['physical_goal']
    q=matrix_to_quat(rot6d_to_matrix(s[...,task.sl.or6]))
    err=geodesic_error(q,g.expand(T+1,-1,-1))
    hold=torch.zeros_like(err)
    for t in range(T):
        hold[t+1]=(hold[t]+1).clamp(max=2)*(err[t+1]<=task.base.goal_tol_rad)
    bias=torch.zeros_like(a[0]);cols=m['context_columns']
    for k,jid in enumerate(ids):
        col=f'encoder_bias[{jid}]'
        if col in cols: bias[:,k]=m['context'][:,cols.index(col)]
    prev=torch.cat((torch.zeros_like(a[:1]),a[:-1]))
    rates,_,completed,_=task.step_reward_terms(s[:-1].flatten(0,1),s[1:].flatten(0,1),
        repeat(task.anchor(s[0],g)),repeat(task.goal_rot6d(g)),hold[:-1].flatten(),repeat(m['plant']),
        act_cur=a.flatten(0,1),act_prev=prev.flatten(0,1),encoder_bias=repeat(bias))
    if not torch.equal(completed.reshape(T,N)&active&~done,eligible):
        raise ValueError('Reconstructed success events disagree with measured episode events')
    if cfg.get('first_goal_return'):
        dt = m.get('step_dt', task.base.dt)
        if not math.isclose(dt, task.base.dt, rel_tol=1.e-6):
            raise ValueError('Replay and physical task control intervals differ')
        steps = round(cfg['seconds']/dt)
        tick = torch.arange(T, device=s.device)[:,None]
        reward = first_goal_reward(err[:-1], err[1:], tick, steps, eligible, done, cfg['hit_bonus'])
        return active*reward, hold[:-1]
    rates=rates.reshape(T,N,-1)
    r=rates.sum(-1)+cfg.get('goal_distance_weight',0.)*err[1:]
    if cfg.get('progress_reward'):
        drift=(s[1:,:,task.sl.oq]-s[0,:,task.sl.oq]).norm(dim=-1)
        r=r+progress_reward_delta(rates,err[:-1],err[1:],drift,task.base,
                                  symmetric_rotation=cfg.get('symmetric_rotation_progress', False))
        if cfg.get('rotation_progress_during_shift'):
            r=r+rotation_progress_during_shift(rates,drift,done)
    reward = r*.05+cfg['hit_bonus']*eligible-cfg['termination_penalty']*(done&~time_out)
    if cfg.get('grasp_acquisition'):
        reward = reward + d['grasp_bonus']
    return active*reward,hold[:-1]


def physical_returns(reward,gamma,horizon):
    # Discount the next at most horizon actual rewards, closing at the episode end.
    tail=torch.zeros_like(reward[0]); full=torch.empty_like(reward)
    for t in reversed(range(len(reward))):
        tail=reward[t]+gamma*tail
        full[t]=tail
    limited=full.clone()
    limited[:-horizon]-=gamma**horizon*full[horizon:]
    return limited


def compact(d,ids):
    worlds=d['active'].shape[1]
    out={k:v[:,ids] for k,v in d.items() if k!='meta'}
    out['meta']={k:(v[ids] if torch.is_tensor(v) and v.ndim and v.shape[0]==worlds else v) for k,v in d['meta'].items()}
    return out


def metrics(pred,y):
    err=pred-y
    return dict(rows=len(y),rmse=float(err.square().mean().sqrt()),mae=float(err.abs().mean()),
                ev=float(1-err.var(unbiased=False)/y.var(unbiased=False)),mean_actual=float(y.mean()),mean_predicted=float(pred.mean()))


def combine(rows,key):
    return torch.cat([x[key] for x in rows])


def make_model(dim):
    return nn.Sequential(nn.Linear(dim,256),nn.LayerNorm(256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,1))


def train_model(rows,name,seed):
    x=combine(rows,name); y=combine(rows,'y')
    torch.manual_seed(seed); model=make_model(x.shape[1]);opt=torch.optim.Adam(model.parameters(),lr=.0006)
    rng=torch.Generator().manual_seed(seed+19)
    for _ in range(14):
        for ix in torch.randperm(len(x),generator=rng).split(768):
            prediction=model(x[ix]).squeeze(1)
            loss=nn.functional.smooth_l1_loss(prediction,y[ix])
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    return model.eval().requires_grad_(False)


@torch.no_grad()
def prepare(d,controller,task,cfg,ids):
    active=d['active'];T,N=active.shape
    obs=observation_history(d)
    sh=d['meta']['optical_shape'].expand(T,-1,-1)
    t,e=active[::3].nonzero(as_tuple=True);t=t*3
    rgb=controller.normalized_observation(torch.cat((obs[t,e],sh[t,e]),-1))
    visual=torch.cat((rgb,(1.-t.float()/160)[:,None]),-1)
    r,hold=rewards(d,task,cfg,ids)
    cp=contact_parameters(d['meta']['object_context'],d['meta']['context'],d['meta']['context_columns'])
    phys=value_physics(d['state'][t,e],d['state'][0,e],d['meta']['physical_goal'][e],hold[t,e],cp[e])
    return dict(visual=visual,physical=torch.cat((visual,phys),1),y=physical_returns(r,cfg['gamma'],64)[t,e],
                seed=d['meta']['seed'],update=d['meta']['update'],frames=int(active.sum()),mean_episode_return=float(r.sum(0).mean()))


def pair_score(difference,real):
    valid=real.abs()>=.25
    p=difference>0
    gp,gn=real>=.25,real<=-.25
    return dict(rows=len(real),meaningful=int(valid.sum()),positive_wins=int(gp.sum()),negative_wins=int(gn.sum()),
                rank=float((p[valid]==(real[valid]>0)).float().mean()) if valid.any() else None,
                balanced_rank=float(.5*(p[gp].float().mean()+(~p[gn]).float().mean())) if gp.any() and gn.any() else None,
                mean_selected_gain_vs_uniform=float(((p.float()-.5)*real).mean()) if len(real) else None,
                positive_constant_rank=float((real[valid]>0).float().mean()) if valid.any() else None)


class FirstFrame(Exception):
    pass


def branch_context(seed,a,controller,tmp):
    from types import SimpleNamespace
    x=SimpleNamespace(worlds=a['worlds'],device='cpu',seconds=(a['horizon']+a['shared_steps']+1)*.05,
                      min_goal_deg=a['min_goal_deg'],max_goal_deg=a['max_goal_deg'])
    measured={}
    def capture(policy,env,layout,objects,initial,state,target_code,base_obs,previous_action,hold,active,**kwargs):
        ctx,col=context_full(env)
        if not torch.equal(state,a['physical_state'][0]) or not torch.equal(ctx,a['physical_context']):
            raise ValueError('Branch context does not reproduce the initial physical state')
        optical_error=geodesic_error(a['goal_optical'],target_code).rad2deg()
        if not torch.equal(a['goal_physical'],kwargs['physical_goal']) or optical_error.max()>.05:
            raise ValueError(f'Branch target reproduction differs by up to {float(optical_error.max())} degrees')
        measured['max_recreated_optical_target_error_deg']=float(optical_error.max())
        measured.update(context=ctx.clone(),context_columns=col,object_context=objects.obj_xi.clone(),plant=read_plant(env).clone(),
                        physical_goal=a['goal_physical'],optical_shape=policy._target_image_shape.clone())
        raise FirstFrame()
    try: evaluate(x,controller,seed,'correct',Path(tmp)/str(seed),on_start=capture)
    except FirstFrame: return measured
    raise RuntimeError('Missing physical evaluation start')


@torch.no_grad()
def fork_continuations(controller,models,task,cfg,ids):
    records=[];counts={}
    with tempfile.TemporaryDirectory() as tmp:
        for seed in FORK_SEEDS:
            a,b,matched=read_pair(RUN/'hindsight_pilot',seed)
            meta=branch_context(seed,a,controller,tmp)
            start=a['shared_steps']+4;end=a['shared_steps']+a['horizon']
            keep=matched & a['active'][end] & b['active'][end]
            counts[str(seed)]={'matched':int(matched.sum()),'both_recorded_through_endpoint':int(keep.sum()),
                               'max_recreated_optical_target_error_deg':meta['max_recreated_optical_target_error_deg']}
            arms=[]
            for f in (a,b):
                s=state_quat_to_rot6d(f['physical_state'])
                # These recorded branches lack pre-reset terminal states. Only pairs
                # with complete measured states/actions in both continuations enter.
                d=dict(state=s[:end+1,keep],action=f['action'][:end,keep],active=f['active'][:end,keep],
                       goal_reached=torch.zeros_like(f['active'][:end,keep]),physics_done=torch.zeros_like(f['active'][:end,keep]),
                       meta={k:v[keep] if torch.is_tensor(v) else v for k,v in meta.items()})
                r,h=rewards(d,task,cfg,ids)
                observed=(r[start:end]*cfg['gamma']**torch.arange(end-start)[:,None]).sum(0)
                rgb=controller.normalized_observation(torch.cat((f['obs'][start,keep],meta['optical_shape'][keep]),-1))
                visual=torch.cat((rgb,torch.full((len(rgb),1),1.-start/160)),1)
                cp=contact_parameters(meta['object_context'],meta['context'],meta['context_columns'])[keep]
                phys=value_physics(s[start,keep],s[0,keep],meta['physical_goal'][keep],h[start],cp)
                inputs=dict(visual=visual,physical=torch.cat((visual,phys),1))
                pred={name:torch.stack([m(inputs[name]).squeeze(1) for m in ensemble]).mean(0) for name,ensemble in models.items()}
                arms.append(dict(y=observed,**pred))
            records.append({k:arms[0][k]-arms[1][k] for k in arms[0]})
    truth=combine(records,'y')
    return dict(counts=counts,measurements={n:pair_score(combine(records,n),truth) for n in models},
                by_seed={str(seed):{n:pair_score(rows[n],rows['y']) for n in models} for seed,rows in zip(FORK_SEEDS,records)},
                target='Branch opening through +4 controls is known when predicting. Compare with next 20 measured rewards through +24 controls, independently discounted 0.99 per tick. The 64-step tail is unobserved. The dataset lacks pre-reset states for truncated arms; both continuations must last to +24.')


def run(args):
    torch.set_num_threads(2);wp.set_device('cpu');args.out.mkdir(parents=True,exist_ok=True)
    if not args.forks_only and any(args.out.iterdir()):
        raise ValueError('Output already contains a diagnostic; use --forks-only to complete its branch check')
    controller=S9RGBDActor(SOURCE,device='cpu',workers=1,shape_residual=True)
    root=RUN/'shape_sensor1536_progress'
    settings=json.loads((root/'configuration.json').read_text()); cfg=settings['training']; tasks=[]
    try:
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            sim=eval_env_args(dict(img_hw=(96,128),vis_readout_kind=FIXED24_KIND),1,8.,912473)
            _,_,layout=build_multiobj_rgb_env(sim,Path(tmp),stack,device='cpu',enable_camera=False)[:3]
            ids=layout.term.target_ids.tolist()
            task=SO3RGBTask(SO3Task(21,controller.q_default,layout.base_p[0].clone(),layout.base_q[0].clone(),.05,**settings['qr_reward']))
        if args.forks_only:
            file=args.out/'report.json';result=json.loads(file.read_text());models={}
            for name,dim in result['inputs'].items():
                ensemble=[]
                for ck in torch.load(args.out/(name+'.pt'),weights_only=True,map_location='cpu'):
                    m=make_model(dim);m.load_state_dict(ck);ensemble.append(m.eval().requires_grad_(False))
                models[name]=ensemble
            result['paired_H4_continuations']=fork_continuations(controller,models,task,cfg,ids)
            file.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            return
        manifest=[]
        for path in sorted((root/'physics_replay').glob('*.pt')):
            with path.open('rb') as f:
                digest=hashlib.file_digest(f,'sha256').hexdigest();f.seek(0)
                d=torch.load(f,map_location='cpu',weights_only=True)
            update=d['meta']['update'];seed=d['meta']['seed']
            if update>8: continue
            if seed!=cfg['seed']+9973*update or seed in {*FORK_SEEDS,613711} or not cfg['progress_reward']:
                raise ValueError('Unexpected training seed or reward')
            rng=torch.Generator().manual_seed(seed+1729); group=d['meta']['object_id']; world_indices=[]
            for shape in range(24):
                members=(group==shape).nonzero().flatten()
                world_indices.append(members[torch.randperm(len(members),generator=rng)[:8]])
            selected=torch.cat(world_indices)
            row=prepare(compact(d,selected),controller,task,cfg,ids);tasks.append(row)
            manifest.append(dict(file=str(path),sha256=digest,update=update,seed=seed,worlds=len(selected),frames=row['frames'],
                                 mean_sampled_episode_return=row['mean_episode_return']))
            print('batch',update,seed,row['frames'],flush=True)
        if len(tasks)<7 or len(set(r['seed'] for r in tasks))!=len(tasks): raise ValueError('Need seven distinct physical updates')
        held=[r for r in tasks if r['update'] in (2,5,8)]
        train=[r for r in tasks if r['update'] not in (2,5,8)]
        test_y=combine(held,'y');models={};comparison={}
        for name in ('visual','physical'):
            ensemble=[];results=[]
            for initialization in (19017,782113):
                m=train_model(train,name,initialization);ensemble.append(m)
                p=m(combine(held,name)).squeeze(1);results.append(metrics(p,test_y))
                print(name,initialization,results[-1],flush=True)
            models[name]=ensemble
            byseed={str(row['seed']):metrics(torch.stack([m(row[name]).squeeze(1) for m in ensemble]).mean(0),row['y']) for row in held}
            avg=torch.stack([m(combine(held,name)).squeeze(1) for m in ensemble]).mean(0)
            comparison[name]=dict(initializations=results,pooled=metrics(avg,test_y),by_seed=byseed)
        v,p=(comparison[n] for n in ('visual','physical'))
        gate=(p['pooled']['ev']-v['pooled']['ev']>=.04 and p['pooled']['rmse']<=.97*v['pooled']['rmse']
              and sum(p['by_seed'][s]['ev']>val['ev'] for s,val in v['by_seed'].items())>len(held)/2)
        result=dict(source='shape_sensor1536_progress',data=manifest,training_seeds=[r['seed'] for r in train],
                    heldout_seeds=[r['seed'] for r in held],inputs=dict(visual=train[0]['visual'].shape[1],physical=train[0]['physical'].shape[1]),
                    target='Next 64 actual shaped PPO step rewards, gamma=.99; after physical or goal termination the return is zero. Reward units are the logged progress-reward units. No value bootstrap in this diagnostic.',
                    sample='Per seed, eight uniformly drawn physical worlds per shape. Include every third active control tick. Current actor visual hand history, image goal/shape and remaining episode time are inputs to both baselines.',
                    physical_observations='True current object position, rotation, linear/angular velocity, target angle, hold counter, joint velocity and displacement from reset; static object/friction, finger collision friction, action lag and actuator scale. No per-tick contact force field exists in this replay.',
                    comparison=comparison,passes_predeclared_gate=gate,gate='EV gain >=0.04, RMSE reduction >=3%, and improved EV on a majority of held seeds')
        file=args.out/'report.json';file.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        for name,ensemble in models.items():
            torch.save([m.state_dict() for m in ensemble],args.out/(name+'.pt'))
        result['paired_H4_continuations']=fork_continuations(controller,models,task,cfg,ids)
        file.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print('forks',result['paired_H4_continuations'],flush=True)
    finally:controller.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--forks-only',action='store_true');run(parser.parse_args())
