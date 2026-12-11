"""Fit a differentiable horizon rotation forecast to PPO contacts and test it on separate physical forks."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
import warp as wp

from s9_rgbd_actor import EXPERIMENTS
from train_s9_rgbd_ppo import seed_all
from eval_multiobj_supermimic import build_multiobj_rgb_env, eval_env_args
from eval_multiobj_wm_horizon import load_physics
from fit_s9_hindsight import read_pair
from in_hand_rotation_mjlab.world_model import record
from in_hand_rotation_mjlab.world_model.model import quat_exp, quat_log
from multiobj.fixed24_readout import FIXED24_KIND
from so3_rgb_task import matrix_to_quat, quat_to_matrix, rot6d_to_matrix, state_quat_to_rot6d
from so3_task import geodesic_error, quat_mul
from upstream_env import context_full


class HorizonRotation(nn.Module):
    """Hand-frame endpoint change, in radians. All dynamic inputs are from the start or the action plan."""

    def __init__(self, horizon, state_dim=78, context_dim=12, use_actions=True):
        super().__init__()
        if horizon<4:
            raise ValueError('The action plan must contain at least four control ticks')
        self.horizon = horizon
        self.use_actions = use_actions
        n = state_dim + context_dim + (4*21 if use_actions else 0)
        self.register_buffer('x_mean',torch.zeros(n))
        self.register_buffer('x_scale',torch.ones(n))
        self.register_buffer('y_scale',torch.ones(3))
        self.net = nn.Sequential(nn.Linear(n,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,128),
                                 nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,3))

    def features(self, state, context, actions):
        if actions.shape[-2:] != (self.horizon,21):
            raise ValueError('Expected a complete horizon of normalized 21D joint actions')
        if not self.use_actions:
            return torch.cat((state,context),-1)
        pieces = [part.mean(-2) for part in torch.tensor_split(actions,4,dim=-2)]
        return torch.cat((state,context,*pieces),-1)

    def forward(self, state, context, actions):
        x = self.features(state, context, actions)
        z = ((x-self.x_mean)/self.x_scale).clamp(-7.,7.)
        return self.y_scale * self.net(z)

    def goal_progress_gain(self, state, context, actions, reference_actions, goal_quaternion):
        """Expected reduction in final goal error, relative to a supplied reference action plan."""
        q0 = matrix_to_quat(rot6d_to_matrix(state[:,66:72]))
        candidate = projected(self(state,context,actions),q0)
        reference = projected(self(state,context,reference_actions),q0)
        return geodesic_error(reference,goal_quaternion) - geodesic_error(candidate,goal_quaternion)

    @classmethod
    def load(cls,path):
        blob = torch.load(path,map_location='cpu',weights_only=True)
        if blob.get('schema') != 's9_horizon_rotation_v1':
            raise ValueError('Unknown horizon rotation model format')
        model = cls(blob['horizon'],use_actions=blob['use_actions'])
        model.load_state_dict(blob['state_dict'])
        return model.eval().requires_grad_(False)


def relative_vector(q0,q1):
    return quat_log(matrix_to_quat(quat_to_matrix(q1) @ quat_to_matrix(q0).mT))


def projected(delta,q):
    return quat_mul(quat_exp(delta),q)


def make_windows(replay,h,stride):
    state,actions = replay['state'], replay['action']
    active = replay['active'] & ~replay['physics_done']
    if len(state)!=len(actions)+1 or len(actions)<h:
        raise ValueError('Incomplete physical state/action horizon')
    starts,envs = active.unfold(0,h,1).all(-1)[::stride].nonzero(as_tuple=True)
    starts = starts*stride
    if not len(starts):
        raise ValueError('No active terminal-free physical windows')
    # Continued physics after a scored success belongs to a different goal.
    # The exact last transition achieving the current goal is a valid endpoint.
    times = starts[:,None]+torch.arange(h)
    state0, final = state[starts,envs],state[starts+h,envs]
    q0 = matrix_to_quat(rot6d_to_matrix(state0[:,66:72]))
    end = matrix_to_quat(rot6d_to_matrix(final[:,66:72]))
    return dict(state=state0, context=replay['meta']['object_context'][envs],
                actions=actions[times,envs[:,None]], target=relative_vector(q0,end), env=envs)


def fit(rows,horizon,use_actions,epochs,seed):
    torch.manual_seed(seed)
    model = HorizonRotation(horizon,use_actions=use_actions)
    state,context,actions,target = (rows[k] for k in ('state','context','actions','target'))
    with torch.no_grad():
        features = model.features(state,context,actions)
        model.x_mean.copy_(features.mean(0))
        model.x_scale.copy_(features.std(0).clamp_min(.001))
        model.y_scale.copy_(target.std(0).clamp_min(.03))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.0001)
    for _ in range(epochs):
        for idx in torch.randperm(len(state)).split(256):
            pred = model(state[idx],context[idx],actions[idx])
            loss = nn.functional.smooth_l1_loss(pred/model.y_scale,target[idx]/model.y_scale)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
    return model.eval()


def prepare_context(args):
    """Recover the descriptors used by the original WM without inventing missing context columns."""
    wp.set_device('cpu')
    for seed in args.fork_seeds:
        a,b,_ = read_pair(args.forks, seed)
        out = args.out/f'physical_context_{seed}.pt'
        cfg = eval_env_args(dict(img_hw=(96,128),vis_readout_kind=FIXED24_KIND),a['worlds'],1.55,seed)
        seed_all(seed)
        with ExitStack() as stack:
            env, _, layout, _, _, _, _, objects, _ = build_multiobj_rgb_env(cfg,args.out/f'context_env_{seed}',stack,device='cpu')
            context, names = context_full(env)
            state = record.read_state(env,layout)
            for data in (a,b):
                if not (torch.equal(data['physical_state'][0],state)
                        and torch.equal(data['physical_context'],context)
                        and torch.equal(data['object_id'],objects.obj_idx)):
                    raise ValueError(f'Recovered environment differs from captured fork {seed}')
            torch.save(dict(context_columns=names,object_context=objects.obj_xi.clone(),
                            target_ids=layout.term.target_ids.tolist(),seed=seed),out)
        print(f'Verified physical context for seed {seed}',flush=True)


def baseline_context(meta,ctx,payload):
    expected = payload['cnames']
    names = meta['context_columns']
    if ctx.shape[-1]!=len(names):
        raise ValueError('Full physics context and column names disagree')
    raw = torch.cat((ctx[:,[names.index(c) for c in expected]],meta['object_context']),dim=-1)
    norm = (raw-payload['c_mu'])/payload['c_sd']
    bias = raw.new_zeros((len(ctx),21))
    for i,j in enumerate(meta['target_ids']):
        col = f'encoder_bias[{j}]'
        if col in expected:
            bias[:,i] = raw[:,expected.index(col)]
    return norm,bias


@torch.no_grad()
def old_forecast(physics,state,actions,norm,bias):
    model,cmap,_ = physics
    for a in actions.unbind(1):
        state,_=model.step(state,a,norm,cmap,bias=bias)
    return matrix_to_quat(rot6d_to_matrix(state[:,66:72]))


def forecast(model,z):
    with torch.no_grad():
        return torch.cat([model(z['state'][idx],z['context'][idx],z['actions'][idx])
                          for idx in torch.arange(len(z['state'])).split(512)])


def paired_score(actual,predicted,endpoint,threshold=1.):
    meaningful = actual.abs()>=threshold
    tie = predicted.abs()<1.e-5
    correct = (predicted.sign()==actual.sign()) & ~tie
    n = int(meaningful.sum())
    return dict(worlds=len(actual),informative=n,correct=int((correct&meaningful).sum()),
                ties=int((tie&meaningful).sum()),
                rank_fraction_random_ties=float((correct[meaningful].float()+.5*tie[meaningful]).mean()) if n else None,
                selected_minus_uniform_deg=float((actual*torch.where(tie,0.,predicted.sign())/2).mean()),
                oracle_minus_uniform_deg=float(actual.abs().mean()/2),
                differential_mae_deg=float((predicted-actual).abs().mean()),
                predicted_mean_abs_effect_deg=float(predicted.abs().mean()),
                physical_mean_abs_effect_deg=float(actual.abs().mean()),
                physical_effect_pearson=float(torch.corrcoef(torch.stack((actual,predicted)))[0,1])
                if len(actual)>1 and actual.std()>1.e-6 and predicted.std()>1.e-6 else None,
                endpoint_mean_deg=float(endpoint.mean()),endpoint_p90_deg=float(endpoint.quantile(.9)))


@torch.no_grad()
def test_forks(args,models,physics):
    outputs={k:[] for k in (*models,'wm_u2342')}
    audits=[]
    by_seed={}
    for seed in args.fork_seeds:
        a,b,matched = read_pair(args.forks,seed)
        t=a['shared_steps']
        end=t+args.horizon
        if end>=min(len(a['obs']),len(b['obs'])):
            raise ValueError('Insufficient physical fork length')
        keep=matched & a['active'][t] & a['active'][end] & b['active'][end]
        meta=torch.load(args.out/f'physical_context_{seed}.pt',weights_only=True)
        norm,bias=baseline_context(meta,a['physical_context'],physics[2])
        state=state_quat_to_rot6d(a['physical_state'][t])[keep]
        obj=meta['object_context'][keep]
        q=a['q_physical'][t,keep]
        goal=a['goal_physical'][keep]
        true=[d['q_physical'][end,keep] for d in (a,b)]
        actual=(geodesic_error(true[1],goal)-geodesic_error(true[0],goal)).rad2deg()
        actions=[d['action'][t:end,keep].transpose(0,1) for d in (a,b)]
        candidates={k:[projected(m(state,obj,act),q) for act in actions] for k,m in models.items()}
        candidates['wm_u2342']=[old_forecast(physics,state,act,norm[keep],bias[keep]) for act in actions]
        by_seed[str(seed)]={}
        for key,pred in candidates.items():
            difference=(geodesic_error(pred[1],goal)-geodesic_error(pred[0],goal)).rad2deg()
            absolute=torch.cat([geodesic_error(y,yhat).rad2deg() for y,yhat in zip(true,pred)])
            outputs[key].append((actual,difference,absolute))
            by_seed[str(seed)][key]=paired_score(actual,difference,absolute)
        audits.append(dict(seed=seed,total=a['worlds'],matched=int(matched.sum()),both_active=int(keep.sum())))
    pooled={k:paired_score(*(torch.cat(x) for x in zip(*v))) for k,v in outputs.items()}
    return dict(pooled=pooled,by_seed=by_seed,pairs=audits)


def run(args):
    files=sorted(args.replays.glob('batch_*.pt'))
    if not files:
        raise ValueError('No on-policy PPO replay available')
    raw=[]
    for path in files:
        with path.open('rb') as handle:
            # The collector atomically replaces ring slots. Hash and deserialize the same open inode.
            digest=hashlib.file_digest(handle,'sha256').hexdigest()
            handle.seek(0); d=torch.load(handle,map_location='cpu',weights_only=True)
        if d['meta']['schema']!='s9_physical_replay_v1' or not d['meta']['step_dt']==.05:
            raise ValueError('Unexpected training replay')
        upd=d['meta']['update']
        if args.min_update<=upd<=args.max_update:
            rows=make_windows(d,args.horizon,args.stride)
            raw.append((upd,d,rows,dict(update=upd,seed=d['meta']['seed'],sha256=digest,windows=len(rows['state']),
                                       active_frames=int(d['active'].sum()),file=str(path))))
    raw.sort(key=lambda x:x[0])
    if len(raw)<4 or len({x[3]['seed'] for x in raw})!=len(raw) or {x[3]['seed'] for x in raw}&set(args.fork_seeds):
        raise ValueError('Need four independent PPO batches, disjoint from physical intervention seeds')
    train={k:torch.cat([x[2][k] for x in raw[:-1]]) for k in raw[0][2]}
    _,vem,val,_=raw[-1]
    models={k:fit(train,args.horizon,enabled,args.epochs,args.seed) for k,enabled in (
        ('state_and_object_only',False),('action_conditioned',True))}
    heldout={}
    for k,m in models.items():
        pred=forecast(m,val)
        err=geodesic_error(quat_exp(pred),quat_exp(val['target'])).rad2deg()
        heldout[k]=dict(average=float(err.mean()),p90=float(err.quantile(.9)),windows=len(err))
    physics=load_physics(args.wm,'cpu')
    m=vem['meta']
    baseline_meta=dict(m,target_ids=torch.load(args.out/f'physical_context_{args.fork_seeds[0]}.pt',weights_only=True)['target_ids'])
    context,bias=baseline_context(baseline_meta,m['context'],physics[2])
    out=[]
    with torch.no_grad():
        for ix in torch.arange(len(val['state'])).split(128):
            q0=matrix_to_quat(rot6d_to_matrix(val['state'][ix,66:72]))
            truth=projected(val['target'][ix],q0)
            env_ids=val['env'][ix]
            qpred=old_forecast(physics,val['state'][ix],val['actions'][ix],context[env_ids],bias[env_ids])
            out.append(geodesic_error(qpred,truth).rad2deg())
    errors=torch.cat(out)
    heldout['wm_u2342']=dict(average=float(errors.mean()),p90=float(errors.quantile(.9)),windows=len(errors))
    check=test_forks(args,models,physics)
    for name,model in models.items():
        output=dict(schema='s9_horizon_rotation_v1',use_actions=model.use_actions,horizon=args.horizon,state_dict=model.state_dict())
        torch.save(output,args.out/(name+'.pt'))
    plan=val['actions'][:32].detach().clone().requires_grad_(True)
    predicted=models['action_conditioned'](val['state'][:32],val['context'][:32],plan)
    gradient=torch.autograd.grad(predicted[:,0].sum(),plan)[0]
    if not gradient.isfinite().all() or not (gradient.abs().sum((1,2))>0).all():
        raise ValueError('No usable derivative to the action plan')
    with torch.no_grad():
        direction = torch.randn(plan.shape, generator=torch.Generator().manual_seed(args.seed+5))
        pred_plus = models['action_conditioned'](val['state'][:32],val['context'][:32],plan+.001*direction)
        pred_minus = models['action_conditioned'](val['state'][:32],val['context'][:32],plan-.001*direction)
        numerical = (pred_plus[:,0]-pred_minus[:,0])/.002
        analytic = (direction*gradient).sum((1,2))
    report=dict(config=dict(horizon=args.horizon,stride=args.stride,epochs=args.epochs,seed=args.seed,
                            train_source='current visual policy contact transitions only',old_physics=str(args.wm),
                            old_physics_update=physics[2]['update']),training=[x[3] for x in raw[:-1]],
                heldout=raw[-1][3],heldout_endpoint_error_deg=heldout,physical_action_interventions=check,
                finite_plan_gradient_mean_abs=float(gradient.abs().mean()),
                model_directional_derivative_finite_difference_mae=float((analytic-numerical).abs().mean()),
                interpretation='Fork forecasts condition on executed action sequences including later closed-loop corrections. Only the starting state and physical context are supplied; subsequent measured states are withheld.')
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(heldout=heldout,paired=check['pooled'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    root=EXPERIMENTS/'so3_rgb_supermimic/runs'
    pilot=root/'fixed24_policy90'
    p.add_argument('--replays',type=Path,default=pilot/'shape_ppo/physics_replay')
    p.add_argument('--forks',type=Path,default=pilot/'hindsight_pilot')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fork-seeds',nargs='+',type=int,default=[764183,764241,764297,764353])
    p.add_argument('--wm',type=Path,default=root/'so3_multiobj_posv_v3_s42/models_multiobj_latest.pt')
    p.add_argument('--prepare-context',action='store_true')
    p.add_argument('--horizon',type=int,choices=(12,24),default=24)
    p.add_argument('--epochs',type=int,default=24)
    p.add_argument('--stride',type=int,default=3)
    p.add_argument('--min-update',type=int,default=17)
    p.add_argument('--max-update',type=int,default=1000000)
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--seed',type=int,default=125117)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True,exist_ok=True)
    if args.prepare_context:
        prepare_context(args)
    else:
        run(args)
