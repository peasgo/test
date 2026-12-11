"""Fit and cross-check a visual achieved-goal critic on matched physical action forks."""

import argparse
import json
from pathlib import Path

import torch

from s9_rgbd_actor import S9RGBDActor  # registers the project's upstream imports
from so3_rgb_task import matrix_to_quat, rot6d_to_matrix
from so3_task import geodesic_error, goal_obs_from_pose_packet


def relabel(obs, goal_from_image):
    """Replace both absolute and relative target channels, keeping the causal observation."""
    x = obs.clone()
    x[:,453:465] = goal_obs_from_pose_packet(x[:,442:453], goal_from_image)
    return x


def features(obs, primitive):
    """Linear Q features for a candidate finger offset held by the original closed-loop actor."""
    relative = matrix_to_quat(rot6d_to_matrix(obs[:,459:465]))
    axis = torch.nn.functional.normalize(relative[:,1:],dim=-1)
    axis = torch.where(relative[:,:1] < 0., -axis, axis)
    return (axis.unsqueeze(2) * primitive.unsqueeze(1)).flatten(1)


def choose_primitive(weights, obs, first, second):
    return (features(obs, first-second).double() @ weights).gt(0)


def per_world_equal(a,b,worlds):
    return (a==b).reshape(worlds,-1).all(-1)


def read_pair(folder, seed):
    pos,neg = (torch.load(folder/f's{seed}_{s:+}.pt', weights_only=True,map_location='cpu') for s in (1,-1))
    for key in ('actor_sha256','horizon','shared_steps','worlds','strength','min_goal_deg','max_goal_deg'):
        if pos[key]!=neg[key]:
            raise ValueError(f'Mismatching branch configuration {key}')
    if not torch.equal(pos['primitive'], -neg['primitive']):
        raise ValueError('Expected antithetic closed-loop exploration')
    fork, n = pos['shared_steps'],pos['worlds']
    matched = torch.ones(n,dtype=torch.bool)
    for key in ('goal_optical','goal_physical','physical_context','object_id'):
        matched &= per_world_equal(pos[key],neg[key],n)
    for key in ('obs','active','detected','q_camera','physical_state','action'):
        last = fork if key=='action' else fork+1
        matched &= per_world_equal(pos[key][:last].transpose(0,1),neg[key][:last].transpose(0,1),n)
    return pos, neg, matched


def make_rows(folder, seeds):
    result = {}
    audits = []
    for seed in seeds:
        a,b,matched = read_pair(folder, seed)
        start, end = a['shared_steps'], a['shared_steps']+a['horizon']
        if min(len(a['obs']),len(b['obs'])) <= end:
            raise ValueError('Both action forks need at least one physical outcome frame')
        base = matched & a['active'][start] & a['detected'][start] & a['obs'][start,:,451].gt(.5)
        live = base & a['active'][end] & b['active'][end] & a['detected'][end] & b['detected'][end]
        prim = a['primitive'] - b['primitive']
        aq,bq = a['q_physical'][end], b['q_physical'][end]
        for group, camera, true in (
                ('original',a['goal_optical'],a['goal_physical']),
                ('future_a',a['q_camera'][end],aq),('future_b',b['q_camera'][end],bq)):
            obs = relabel(a['obs'][start], camera)
            valid = live & (geodesic_error(a['q_camera'][start],camera).rad2deg() >= 2.)
            delta = (geodesic_error(bq,true) - geodesic_error(aq,true)).rad2deg()
            outcome = (features(obs,prim)[valid],delta[valid])
            result.setdefault(group,[]).append(outcome)
        audits.append(dict(seed=seed,total=a['worlds'],matched=int(matched.sum()),valid_start=int(base.sum()),
                           survived_detected_both=int(live.sum()),early_termination_a=sum(r['ended_early'] for r in a['rows']),
                           early_termination_b=sum(r['ended_early'] for r in b['rows'])))
    return {group:(torch.cat([x for x,_ in items]).double(),torch.cat([y for _,y in items]).double())
            for group,items in result.items()}, audits


def score(rows,w):
    x,y = rows
    select_pos = x @ w > 0
    sign = 2*select_pos.double()-1
    relevant = y.abs() >= 1.
    m = int(relevant.sum())
    return dict(n=len(y),meaningful=m,rank_correct=int((sign[relevant]*y[relevant]>0).sum()),
                rank_fraction=float((sign[relevant]*y[relevant]>0).double().mean()) if m else None,
                positive_arm_baseline_rank=float((y[relevant]>0).double().mean()) if m else None,
                selected_minus_uniform_physical_progress_deg=float((.5*sign*y).mean()) if len(y) else None,
                best_possible_minus_uniform_deg=float((.5*y.abs()).mean()) if len(y) else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--train-seeds',type=int,nargs='+',required=True)
    p.add_argument('--validation-seeds',type=int,nargs='+',required=True)
    p.add_argument('--ridge',type=float,default=8.)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    seeds = args.train_seeds + args.validation_seeds
    if len(set(seeds)) != len(seeds) or args.ridge <= 0:
        p.error('Train and validation seeds must be disjoint, with positive regularization')
    protocol_keys = ('actor_sha256', 'horizon', 'shared_steps', 'strength', 'min_goal_deg', 'max_goal_deg')
    protocol = None
    for seed in seeds:
        a = torch.load(args.data/f's{seed}_+1.pt', weights_only=True, map_location='cpu', mmap=True)
        settings = {k: a[k] for k in protocol_keys}
        if protocol is not None and settings != protocol:
            raise ValueError('All splits must share the same enrolled policy and experimental protocol')
        protocol = settings
    train,train_audit=make_rows(args.data,args.train_seeds)
    val,val_audit=make_rows(args.data,args.validation_seeds)
    dim=train['original'][0].shape[1]
    reports={}
    models={}
    by_seed={seed:make_rows(args.data,[seed])[0] for seed in args.validation_seeds}
    for label,groups in [('original_only',['original']),('achieved_and_original',['original','future_a','future_b'])]:
        x=torch.cat([train[g][0] for g in groups])
        y=torch.cat([train[g][1] for g in groups])
        if len(y)<dim:
            raise ValueError(f'Only {len(y)} decision/goal examples for a {dim}-coefficient critic')
        # Preserve equal overall shrinkage across the two goal mixtures.
        penalty=args.ridge*len(groups)*torch.eye(dim,dtype=x.dtype)
        w=torch.linalg.solve(x.T@x+penalty,x.T@y)
        models[label]=w
        reports[label]={g:score(z,w) for g,z in val.items()}
    args.out.mkdir(parents=True,exist_ok=True)
    args_out=dict(train_seeds=args.train_seeds,validation_seeds=args.validation_seeds,ridge=args.ridge)
    per_seed={str(seed):{name:score(data['original'],w) for name,w in models.items()} for seed,data in by_seed.items()}
    report=dict(config=args_out,physical_protocol=protocol,
                task='Rank two preselected offsets on top of a closed-loop visual actor at one shared decision.',
                achieved_goal='Future valid wrist RGB-D pose supplies the target orientation for actor features. Physical pose scores the achieved target.',
                validation='Independent simulation seeds. Rank on paired surviving/detected endpoints with >=1 degree physical outcome difference. All eligible endpoints enter mean progress.',
                train_pairs=train_audit,validation_pairs=val_audit,
                independent_physical_ranking=reports,original_goal_by_seed=per_seed,
                train_goal_counts={g:len(z[0]) for g,z in train.items()})
    torch.save(dict(weights=models['achieved_and_original'],feature='unit_relative_axis_x_seven_held_joint_offsets',
                    configuration=args_out),args.out/'hindsight_critic.pt')
    (args.out/'critic_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
