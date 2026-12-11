"""Fit a forward rotation model to paired physical action sequences and score independent seeds."""
import argparse
import json
import math
from pathlib import Path

import torch

from s9_rgbd_actor import EXPERIMENTS
from branch_rotation import BranchRotation, summarize_actions
from so3_rgb_task import matrix_to_quat, quat_to_matrix, rot6d_to_matrix
from so3_task import geodesic_error
from in_hand_rotation_mjlab.world_model.model import quat_exp, quat_log


def load_pairs(path, horizon):
    payload = torch.load(path, mmap=True, weights_only=False, map_location='cpu')
    seed = int(payload['meta']['seed'])
    if 'batch' in payload:
        d = payload['batch']
        start = d['state']
        context = start[:, :51]
        a = d['action'][:, :, None].expand(-1, -1, horizon, -1)
        initial = rot6d_to_matrix(start[:, -6:])
        end = rot6d_to_matrix(d['target'][:, :, horizon-1, -6:])
        valid = (d['valid'][:, :, horizon-1] & ~d['drop'][:, :, horizon-1]).all(1)
        if 'physical_goal' in d:
            g = quat_to_matrix(d['physical_goal'])
            goals = matrix_to_quat(torch.stack((g, g.mT), 1) @ initial[:, None].mT)
        else:
            goals = None
    else:
        start = payload['start_state'][0]
        context = torch.cat((start[:, :42], start[:, 63:66], start[:, 72:78]), -1)
        a = payload['action'][:, :, :horizon].transpose(0, 1)
        initial = rot6d_to_matrix(start[:, 66:72])
        end = rot6d_to_matrix(payload['next_state'][:, :, horizon-1, 66:72].transpose(0,1))
        valid = payload['alive'][:, :, horizon-1].all(0)
        goals = matrix_to_quat(quat_to_matrix(payload['goal']) @ initial.mT)[:, None]
    rotation = quat_log(matrix_to_quat((end @ initial[:, None].mT)[valid]))
    return dict(seed=seed, x=context[valid], a=a[valid], y=rotation,
                goal=goals[valid] if goals is not None else None)


def fit(shards, h, bandwidth, ridge):
    x = torch.cat([s['x'] for s in shards])
    a = summarize_actions(torch.cat([s['a'] for s in shards]))
    y = torch.cat([s['y'] for s in shards])
    mean, scale = x.mean(0), x.std(0).clamp_min(1e-3)
    fields = ((21,1.), (21,.6), (3,.8), (3,.35), (3,.35))
    fw = torch.cat([torch.full((n,), k*math.sqrt(10/n)) for n,k in fields])
    x = ((x-mean)/scale).clamp(-3,3)*fw
    K = .06 + torch.exp(-torch.cdist(x,x).square()/(len(mean)*bandwidth))
    diff, mid = a[:, 0]-a[:, 1], a.mean(1)
    dy = y[:, 0]-y[:, 1]
    weights = (1 + dy.norm(dim=-1)/.25).clamp(1,4)
    def solve(gram, target, diag):
        gram.diagonal().add_(ridge*diag)
        return torch.cholesky_solve(target, torch.linalg.cholesky(gram))
    return dict(schema='s9_branch_rotation_v1', horizon=h, bandwidth=bandwidth, ridge=ridge,
                mean=mean, scale=scale, field_weight=fw, training_context=x,
                midpoint=mid, difference=diff, mean_dual=solve(K*(.5 + mid@mid.T/21), y.mean(1), 1.),
                difference_dual=solve(K*(diff@diff.T/21),dy,weights))


def measure(model, shards):
    actual, forecast, absolute = [], [], []
    for d in shards:
        if d['goal'] is None:
            raise ValueError('Held-out scoring needs the physical goal for each branch start.')
        for x,a,y,g in zip(*(d[k].split(96) for k in ('x','a','y','goal')), strict=True):
            a1,a2 = model.pair(x,a[:,0],a[:,1])
            pred = torch.stack((a1,a2),1)
            for values, out in ((y,actual),(pred,forecast)):
                errors = geodesic_error(quat_exp(values)[:,:,None], g[:,None]).rad2deg()
                out.append(errors[:,1]-errors[:,0])
            absolute.append(geodesic_error(quat_exp(y),quat_exp(pred)).rad2deg())
    measured, predicted = torch.cat(actual), torch.cat(forecast)
    scores = {}
    for threshold in (.5,1.):
        keep = measured.abs()>threshold
        scores[str(threshold)] = dict(correct=int((predicted[keep]*measured[keep]>0).sum()), informative=int(keep.sum()))
    return dict(ranking=scores, starts=len(measured), mean_selected_gain_deg=float((predicted.sign()*measured/2).mean()),
                differential_mae_deg=float((measured-predicted).abs().mean()), absolute_err_deg=float(torch.cat(absolute).mean()))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--horizon',type=int,choices=(4,8),default=4)
    cli.add_argument('--threads',type=int,default=4)
    args=cli.parse_args()
    torch.set_num_threads(args.threads)
    ext = EXPERIMENTS/'so3_visual_latent_supermimic_20261204/runs'
    native = EXPERIMENTS/'so3_rgb_supermimic/runs/live_pose_20261204/direct_sm/branch_wm/data'
    groups = ('overnight_forks_dec04','overnight_goal_action_forks','image_goal_action_forks_train')
    files = sorted((native/'train').glob('*/*.pt')) + [f for g in groups for f in sorted((ext/g).glob('forks*.pt'))]
    validation = {'varied_actions':sorted((native/'val').glob('*/*.pt')), 'held_actions':sorted((ext/'overnight_contact_dev').glob('forks*.pt'))}
    if not files or any(not f for f in validation.values()):
        raise ValueError('Training data and both independent validation collections are required.')
    train = [load_pairs(f,args.horizon) for f in files]
    payload = fit(train,args.horizon,4.,.25)
    model = BranchRotation(payload).eval()
    report = {'horizon':args.horizon,'training_starts':len(payload['training_context']), 'training_files':[str(f) for f in files], 'validation':{}}
    for name, paths in validation.items():
        items=[load_pairs(f,args.horizon) for f in paths]
        if {r['seed'] for r in train} & {r['seed'] for r in items}:
            raise ValueError('Training and validation seeds overlap')
        report['validation'][name]=dict(files=[str(f) for f in paths],**measure(model,items))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(payload,args.out)
    args.out.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['validation']),flush=True)


if __name__=='__main__':
    main()
