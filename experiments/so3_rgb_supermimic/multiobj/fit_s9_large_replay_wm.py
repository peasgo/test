"""Fit the original FiLM physics model on large physical roll-ins and test transfer to rendered roll-ins."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from train_s9_replay_wm import (
    FORK_SEEDS, PILOT, RUNS, load, load_physics, open_replay, optimize, score, score_replay,
)
from s9_wm_contact_pairs import compare_selections, load_contact_pairs, score_visual_pairs
from fit_s9_hindsight import read_pair
from fit_s9_onpolicy_rotation import baseline_context
from so3_rgb_task import state_quat_to_rot6d


SOURCE = RUNS/'so3_multiobj_posv_v3_s42/models_multiobj_latest.pt'
RECIPES = ('shape_sensor1536_progress', 'shape_sensor1536_near')
EXCLUDED = {903161,903179,613711,12081,12082,*FORK_SEEDS}


def scan(name,model,joints,ids,updates,wrist):
    folder=PILOT/name
    cfg=json.loads((folder/'configuration.json').read_text())['training']
    if wrist=='replayed_capture_errors':
        sensor=Path(cfg['wrist_sensor'])
        with sensor.open('rb') as f:
            if file_digest(f,'sha256').hexdigest()!=cfg['wrist_sensor_sha256']:
                raise ValueError(f'Unrecognized wrist roll-in configuration: {name}')
    result=[]
    for p in sorted((folder/'physics_replay').glob('batch_*.pt')):
        meta=torch.load(p,mmap=True,weights_only=True,map_location='cpu')['meta']
        if meta['update'] not in updates:continue
        shard=open_replay(p,model,joints,ids,cfg,wrist_source=wrist,mmap=True)
        if shard['info']['update']!=meta['update'] or shard['info']['seed'] in EXCLUDED:
            raise ValueError('Rotated or reserved physical batch')
        shard['info']['recipe']=name
        result.append(shard)
    result.sort(key=lambda z:z['info']['update'])
    if {z['info']['update'] for z in result}!=set(updates):
        raise ValueError(f'Missing enrolled physical batches for {name}: {updates}')
    return result


def write_report(path,data):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def verify_fork_changes(out):
    """Compare choices on the very same contact, direction and physical outcomes for each model."""
    doc=json.loads((out/'report.json').read_text())
    source=load_physics(SOURCE,'cpu')
    candidate=load_physics(out/'models_replay.pt','cpu')
    model,_,payload=source
    sets={'native_H4':{},'wrist_policy_H4':{}}
    for seed in (12081,12082):
        d=load(RUNS/f'live_pose_20261204/direct_sm/branch_wm/data/val/{seed}/branches.pt')
        keep=d['alive'][:,:,3].all(0)
        sets['native_H4'][seed]=dict(s=d['start_state'][:,keep].transpose(0,1),action=d['action'][:,keep,:4].transpose(0,1),
            end=d['next_state'][:,keep,3,model.sl.or6].transpose(0,1),goal=d['goal'][keep],
            xi=(d['ctx'][keep]-payload['c_mu'])/payload['c_sd'],bias=d['encoder_bias'][keep])
    for seed in FORK_SEEDS:
        a,b,matched=read_pair(PILOT/'hindsight_pilot',seed)
        meta=load(PILOT/f'h24_onpolicy/physical_context_{seed}.pt')
        t=a['shared_steps'];end=t+4
        keep=matched&a['active'][t]&a['active'][end]&b['active'][end]
        xi,bias=baseline_context(meta,a['physical_context'],payload)
        sets['wrist_policy_H4'][seed]=dict(s=torch.stack([state_quat_to_rot6d(z['physical_state'][t,keep]) for z in (a,b)],1),
            action=torch.stack([z['action'][t:end,keep].transpose(0,1) for z in (a,b)],1),
            end=torch.stack([state_quat_to_rot6d(z['physical_state'][end,keep])[:,model.sl.or6] for z in (a,b)],1),
            goal=a['goal_physical'][keep],xi=xi[keep],bias=bias[keep])
    check={}
    for family,rows in sets.items():
        old=score_visual_pairs(source,rows);new=score_visual_pairs(candidate,rows)
        check[family]=dict(before=old['by_seed'],after=new['by_seed'],paired_change=compare_selections(old,new))
    check['whole_hand_H4']=dict(before=doc['before']['whole_hand_h4']['by_seed'],
                                after=doc['after']['whole_hand_h4']['by_seed'],paired_change=doc['paired_whole_hand_change'])
    write_report(out/'matched_interventions.json',check)


def evaluate_all(model,real,proxy,exact,args,forks):
    out=score(model,real,args)
    out['heldout_proxy']=score_replay(model,proxy,args)
    out['original_three_batch_benchmark']=score_replay(model,exact,SimpleNamespace(**dict(vars(args),seed=553537,eval_windows=768)))
    out['whole_hand_h4']=score_visual_pairs(model,forks)
    prospective={k:dict(v,action=v['action'][:,:,:1].expand_as(v['action'])) for k,v in forks.items()}
    out['whole_hand_opening_action_proxy']=score_visual_pairs(model,prospective)
    return out


def run(args):
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed)
    if args.verify_forks:
        verify_fork_changes(args.out)
        return
    args.out.mkdir(parents=True,exist_ok=False)
    original=load_physics(SOURCE,'cpu')
    if not original[0].film_cond:
        raise ValueError('Expected the original FiLM dynamics model')
    with SOURCE.open('rb') as stream:
        original_hash=file_digest(stream,'sha256').hexdigest()
    joints=list(load(PILOT.parent/'fixed24_s1_visual_sm/gpu/actor.pt')['joint_names'])
    ids=load(args.context_dir/'physical_context_764183.pt')['target_ids']
    train=[]; held=[]
    for recipe in RECIPES:
        for shard in scan(recipe,original,joints,ids,range(1,9),'replayed_capture_errors'):
            (held if shard['info']['update'] in (3,7) else train).append(shard)
    real=scan('shape_ppo',original,joints,ids,range(17,30),'rendered_rgbd')
    real.extend(scan('shape_curriculum',original,joints,ids,(3,7),'rendered_rgbd'))
    exact=[z for z in real if z['info']['recipe']=='shape_ppo' and z['info']['update'] in (27,28,29)]
    tr={z['info']['seed'] for z in train}
    if len(tr)!=len(train) or tr & {z['info']['seed'] for z in held+real}:
        raise ValueError('A physical seed crosses the fit and evaluation partitions')
    contacts,pairs,fresh=load_contact_pairs(original,RUNS,PILOT,args.context_dir,train,held+real,FORK_SEEDS,args.horizon,
                    PILOT/'whole_hand_train_forks',PILOT/'whole_hand_validation_forks')
    report=dict(source=str(SOURCE),source_sha256=original_hash,source_update=original[2]['update'],
        protocol=dict(config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                      sensor_usage='Only simulator state, actual executed 21-joint actions, physical terminal flags, and randomized plant/object parameters enter the FiLM model. No wrist readings are a target or an input.',
                      endpoints='H1/H4/H8/H16 physical forecast errors in held-out 20 Hz wrist-rendered control roll-ins. Fork net gain is the measured angular advantage over choosing uniformly. Whole-hand nominal scoring evaluates executed four-action sequences; the opening-action approximation only sees first controls.',
                      gate='H4/8/16 mean angular errors improve in rendered roll-ins and original 3-batch benchmark. Both closed-loop wrist intervention datasets and the native varied-action dataset must produce positive physical choice gains above the original WM. The whole-hand matched choice improvement must have a positive trial-bootstrap lower endpoint.'),
        training=[z['info'] for z in train],proxy_heldout=[z['info'] for z in held],rendered_heldout=[z['info'] for z in real],
        train_active_frames=sum(z['info']['active_frames'] for z in train),train_terminal_frames=sum(z['info']['terminal_frames'] for z in train),
        proxy_heldout_active_frames=sum(z['info']['active_frames'] for z in held),
        rendered_heldout_active_frames=sum(z['info']['active_frames'] for z in real),contact_forks=pairs)
    write_report(args.out/'enrollment.json',report)
    print('physical training frames',report['train_active_frames'],'held out',report['proxy_heldout_active_frames'],
          'rendered evaluation',report['rendered_heldout_active_frames'],flush=True)
    report['before']=evaluate_all(original,real,held,exact,args,fresh)
    write_report(args.out/'before.json',report['before'])
    prior_path=PILOT/'replay_wm_whole_hand_pilot/models_replay.pt'
    prior=load_physics(prior_path,'cpu')
    report['previous_whole_hand_fit']=evaluate_all(prior,real,held,exact,args,fresh)
    del prior
    optimize(original,train,args,contacts)
    ck=dict(original[2],wm=original[0].state_dict(),replay_fit=dict(
        source_sha256=original_hash,train_seeds=sorted(tr),updates=args.updates,seed=args.seed,
        contact_train_seeds=[r['seed'] for r in pairs['files'] if r['role'] in ('native_train','whole_hand_train')]))
    tmp=args.out/'models_replay.partial'
    torch.save(ck,tmp);tmp.replace(args.out/'models_replay.pt')
    after=evaluate_all(load_physics(args.out/'models_replay.pt','cpu'),real,held,exact,args,fresh)
    before=report['before'];report['after']=after
    report['paired_whole_hand_change']=compare_selections(before['whole_hand_h4'],after['whole_hand_h4'])
    report['paired_change_vs_prior_whole_hand_fit']=compare_selections(report['previous_whole_hand_fit']['whole_hand_h4'],after['whole_hand_h4'])
    def gains(row):
        return [row['varied_action_h4']['selected_minus_uniform_deg'],row['visual_policy_forks_h4']['selected_minus_uniform_deg'],
                row['whole_hand_h4']['pooled']['selected_minus_uniform_deg']]
    def improves(x,y):return all(x[str(h)]['rotation_deg']<y[str(h)]['rotation_deg'] for h in (4,8,16))
    report['gate_components']=dict(rendered_multistep=improves(after['heldout'],before['heldout']),
        previous_benchmark_multistep=improves(after['original_three_batch_benchmark']['heldout'],before['original_three_batch_benchmark']['heldout']),
        cross_distribution_net_gains=all(a>max(0.,b) for a,b in zip(gains(after),gains(before),strict=True)),
        whole_hand_gain_uncertainty=report['paired_whole_hand_change']['matched_trial_bootstrap95_deg'][0]>0)
    report['eligible_for_imagination']=all(report['gate_components'].values())
    write_report(args.out/'report.json',report)
    verify_fork_changes(args.out)
    print(json.dumps(dict(gates=report['gate_components'],before=gains(before),after=gains(after),
                          real_rotation_deg={k:v['rotation_deg'] for k,v in after['heldout'].items()})),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--verify-forks',action='store_true',help='Report matched choices by intervention seed for a completed run.')
    args=p.parse_args();args.threads=4;args.horizon=4;args.batch_size=320;args.updates=1536;args.eval_windows=3072
    args.lr=1.e-5;args.contact_weight=.75;args.contact_every=4;args.term_weight=1.;args.log_every=96
    args.seed=712769;args.context_dir=PILOT/'h24_onpolicy';run(args)
