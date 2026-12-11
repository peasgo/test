"""Direct finite-horizon visual Q learning from the policy's own physical PPO transitions."""

import argparse
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path
import tempfile

import torch
from torch import nn
import warp as wp

from eval_multiobj_supermimic import build_multiobj_rgb_env, eval_env_args
from fit_s9_hindsight import read_pair, relabel
from multiobj.fixed24_readout import FIXED24_KIND
from pose_observation import PoseHistory
from s9_rgbd_actor import S9RGBDActor
from so3_rgb_task import SO3RGBTask, matrix_to_quat, rot6d_to_matrix
from so3_task import SO3Task, geodesic_error, goal_obs_from_pose_packet


RUN = Path(__file__).resolve().parents[1]/'runs/fixed24_policy90'
SOURCE = RUN.parent/'fixed24_s1_visual_sm/gpu/actor.pt'
FORK_SEEDS = (764183, 764241, 764297, 764353)
HORIZON = 8
STRIDE = 4
MODEL_SEED = 471119
INTERVENTION_PROTOCOL = (
    'Four independent held-offset physical branches from the original image actor. Selection uses only the two '
    'opening actions and their identical causal observation. After 0.4 seconds the two measured endpoint goal '
    'errors are compared. Early successes score 0 degrees and early failures 180 degrees. With persistent '
    'interventions the later controller actions differ from the stochastic continuation in the training data.'
)


def observation_history(replay):
    meta = replay['meta']
    base = meta['initial_observation']
    hand, command = (a.unflatten(1, (10,21)) for a in base.split(210, dim=-1))
    history = PoseHistory(base, 3)
    obs = []
    for tick, frame in enumerate(replay['sensors']):
        if tick:
            hand = torch.cat((hand[:, 1:], frame[:, None, :21]), 1)
            command = torch.cat((command[:, 1:], frame[:, None, 21:42]), 1)
            base = torch.cat((hand.flatten(1), command.flatten(1)), -1)
        reset = replay['physics_done'][tick-1] if tick else torch.ones(len(base), dtype=torch.bool)
        packet = frame[:, -11:]
        optical = history.push(packet, reset)
        obs.append(torch.cat((base, optical, goal_obs_from_pose_packet(packet, meta['optical_goal'])), 1))
    return torch.stack(obs)


def features(obs):
    return torch.cat((obs[:,189:210], obs[:,399:420], obs[:,189:210]-obs[:,168:189],
                      obs[:,399:420]-obs[:,378:399], obs[:,431:465]), dim=1)


def replay_return(d, starts, worlds, physical_goals, task, meta_cfg, target_ids):
    state, action, active = d['state'], d['action'], d['active']
    meta = d['meta']
    bias = torch.zeros_like(action[0])
    for j, target_id in enumerate(target_ids):
        name = f'encoder_bias[{target_id}]'
        if name in meta['context_columns']:
            bias[:,j] = meta['context'][:,meta['context_columns'].index(name)]
    q = matrix_to_quat(rot6d_to_matrix(state[...,task.sl.or6]))
    anchor = task.anchor(state[0,worlds], physical_goals)
    g6 = task.goal_rot6d(physical_goals)
    # If already reached in the original episode, there is no next decision. HER
    # windows start outside tolerance so their counterfactual hold starts at zero.
    inside = geodesic_error(q[starts,worlds], physical_goals) <= task.base.goal_tol_rad
    hold = ((starts > 0) & inside).float()
    live = torch.ones_like(hold, dtype=torch.bool)
    total = torch.zeros_like(hold)
    for offset in range(HORIZON):
        raw_tick = starts + offset
        tick = raw_tick.clamp_max(len(action)-1)
        valid = live & (raw_tick < len(action)) & active[tick,worlds]
        previous = action[(tick-1).clamp_min(0),worlds] * (tick>0)[:,None]
        terms, hold, completed, _ = task.step_reward_terms(
            state[tick,worlds],state[tick+1,worlds],anchor,g6,hold,meta['plant'][worlds],
            act_cur=action[tick,worlds],act_prev=previous,encoder_bias=bias[worlds])
        done = d['physics_done'][tick,worlds]
        # On older runs timeout was recorded only by fixed 160-tick duration. The
        # data builder excludes the last 8 ticks of such batches from the sample.
        timeout = d['time_out'][tick,worlds] if 'time_out' in d else False
        fallen = done & ~torch.as_tensor(timeout)
        reached = completed & ~done
        reward = terms.sum(1)*meta['step_dt'] + meta_cfg['hit_bonus']*reached - meta_cfg['termination_penalty']*fallen
        total += meta_cfg['gamma']**offset * reward * valid
        live = valid & ~done & ~reached
    return total


@torch.no_grad()
def gather(d, task, cfg, target_ids, actor):
    obs = observation_history(d)
    active, actions = d['active'], d['action']
    rng = torch.Generator().manual_seed(d['meta']['seed'] + 7919)
    # Every study start has eight recorded control slots. Physical terminals are
    # retained and stop the return at their own measured transition.
    mask = active.clone()
    mask[-HORIZON:] = False
    mask &= obs[...,451].gt(.5)
    times, envs = mask[::STRIDE].nonzero(as_tuple=True)
    times = times*STRIDE
    orig = obs[times,envs]
    reference = torch.cat([actor.actor(x) for x in orig.split(512)])
    rows = []
    state_q = matrix_to_quat(rot6d_to_matrix(d['state'][...,task.sl.or6]))
    cap_t = times + torch.randint(HORIZON, HORIZON + 33,(len(times),), generator=rng)
    available = cap_t + 1 < len(obs)
    cap_t = cap_t.clamp_max(len(obs)-2)
    future = obs[cap_t+1,envs,442:453]
    age = actor.delay / actor.expiry_ticks
    good = (available & active[cap_t+1,envs] & future[:,9].gt(.5)
            & torch.isclose(future[:,10], future.new_tensor(age)))
    good &= geodesic_error(state_q[times,envs],state_q[cap_t,envs]).rad2deg() >= 25.
    if actor.delay != 1:
        raise ValueError('Expected a one-tick delayed received wrist packet')
    for achieved in (False, True):
        keep = good if achieved else torch.ones_like(good)
        t, w = times[keep], envs[keep]
        if achieved:
            target_q = state_q[cap_t[keep],w]
            cam_q = matrix_to_quat(rot6d_to_matrix(future[keep,3:9]))
            visual = relabel(orig[keep],cam_q)
        else:
            target_q = d['meta']['physical_goal'][w]
            visual = orig[keep]
        y = replay_return(d,t,w,target_q,task,cfg,target_ids)
        # Only the action actually taken at this time is supplied to Q; later
        # actions are part of the on-policy outcome, never prediction inputs.
        rows.append(dict(x=features(visual), action=actions[t,w], reference=reference[keep], y=y,
                         her=torch.full((len(t),),achieved)))
    # Keep a bounded, uniformly selected training-only set of full observations for policy improvement.
    sample = torch.randperm(len(orig),generator=rng)[:512]
    return merge(rows), orig[sample]


def merge(rows):
    return {k:torch.cat([r[k] for r in rows]) for k in rows[0]}


class VisualQ(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer('mean',torch.zeros(dim))
        self.register_buffer('scale',torch.ones(dim))
        self.register_buffer('reward_mean',torch.tensor(0.))
        self.register_buffer('reward_scale',torch.tensor(1.))
        self.value = nn.Sequential(nn.Linear(dim,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))
        self.advantage = nn.Sequential(nn.Linear(dim,96),nn.LayerNorm(96),nn.Tanh(),nn.Linear(96,21))
        nn.init.zeros_(self.advantage[-1].bias)
        nn.init.zeros_(self.advantage[-1].weight)

    def normalized(self, x):
        return ((x-self.mean)/self.scale).clamp(-8.,8.)

    def q(self, x, action, behavior_reference):
        x = self.normalized(x)
        return self.reward_mean + self.reward_scale * (self.value(x).squeeze(1) +
            (self.advantage(x)*(action-behavior_reference)).sum(1))


def fit(rows):
    torch.manual_seed(MODEL_SEED)
    m = VisualQ(rows['x'].shape[-1])
    m.mean.copy_(rows['x'].mean(0))
    m.scale.copy_(rows['x'].std(0).clamp_min(.015))
    m.reward_mean.copy_(rows['y'].mean())
    m.reward_scale.copy_(rows['y'].std().clamp_min(.1))
    x = m.normalized(rows['x'])
    y = (rows['y']-m.reward_mean)/m.reward_scale
    def optimize(parameters, loss, epochs):
        opt = torch.optim.AdamW(parameters,lr=.001,weight_decay=.003)
        for _ in range(epochs):
            for ids in torch.randperm(len(y)).split(768):
                opt.zero_grad(set_to_none=True)
                value = loss(ids)
                value.backward()
                opt.step()
    optimize(m.value.parameters(),lambda i:nn.functional.smooth_l1_loss(m.value(x[i]).squeeze(1),y[i]),10)
    with torch.no_grad():
        resid = y - m.value(x).squeeze(1)
    action = rows['action'] - rows['reference']
    def advantage_loss(ids):
        weights = m.advantage(x[ids])
        estimates = (weights * action[ids]).sum(1)
        return nn.functional.smooth_l1_loss(estimates, resid[ids]) + .003*weights.square().mean()
    optimize(m.advantage.parameters(),advantage_loss,8)
    return m.eval().requires_grad_(False)


@torch.no_grad()
def branch_scores(model, folder):
    data = []
    per_seed = {}
    for seed in FORK_SEEDS:
        a,b,matched = read_pair(folder,seed)
        if a['actor_sha256'] != hashlib.sha256(SOURCE.read_bytes()).hexdigest():
            raise ValueError('The physical intervention actor changed')
        start = a['shared_steps']
        end = start+HORIZON
        mask = matched & a['active'][start] & a['obs'][start,:,451].gt(.5)
        obs = a['obs'][start,mask]
        # Only these first actions are known at the shared decision point, before any feedback diverges.
        slope = model.advantage(model.normalized(features(obs)))
        pref = (slope*(a['action'][start,mask] - b['action'][start,mask])).sum(1) > 0
        goal = a['goal_physical'][mask]
        errors = []
        for arm in (a,b):
            error = geodesic_error(arm['q_physical'][end,mask], goal).rad2deg()
            stopped = ~arm['active'][end,mask]
            # A completed goal beats either surviving branch; a physical failure receives the full-range error.
            hits = torch.tensor([row['hit'] for row in arm['rows']],dtype=torch.bool)[mask]
            error[stopped & hits] = 0.
            error[stopped & ~hits] = 180.
            errors.append(error)
        delta = errors[1]-errors[0]
        data.append((pref,delta))
        per_seed[str(seed)] = describe(pref,delta)
    pooled = describe(*(torch.cat(y) for y in zip(*data,strict=True)))
    gate = (pooled['meaningful']>=40 and pooled['balanced_rank']>.55 and pooled['rank_fraction']>.55
            and pooled['selected_minus_best_constant_deg']>0
            and sum(v['selected_minus_uniform_deg']>0 for v in per_seed.values())>=3)
    return dict(per_seed=per_seed,pooled=pooled,gate_passed=gate,protocol=INTERVENTION_PROTOCOL,
                gate='>=40 pairs with >=1 degree absolute difference; pooled balanced rank and rank >.55; positive mean benefit vs better fixed sign; positive benefit vs random on >=3/4 seeds')


def describe(pref, delta):
    good = delta.abs()>=1
    positives, negatives = delta>=1, delta<=-1
    rank = (pref[good]==(delta[good]>0)).float().mean()
    balanced = (pref[positives].float().mean() + (~pref[negatives]).float().mean())*.5
    benefit = ((pref.float()-.5)*delta).mean()
    return dict(n=len(delta),meaningful=int(good.sum()),rank_fraction=float(rank),balanced_rank=float(balanced),
                preferred_positive_fraction=float(pref.float().mean()),fixed_positive_rank=float((delta[good]>0).float().mean()),
                selected_minus_uniform_deg=float(benefit),selected_minus_best_constant_deg=float(benefit-.5*delta.mean().abs()))


def policy_update(model, controller, observations):
    obs = torch.cat(observations)
    snapshots = controller.actor(obs).detach()
    q_slope = (model.reward_scale*model.advantage(model.normalized(features(obs)))).detach()
    # Only the existing shared final action layer changes. The step maximizes Q;
    # the quadratic trust penalty anchors each output to this actor's own initial action.
    controller.actor.requires_grad_(False)
    last = controller.actor.net[-1]
    last.requires_grad_(True)
    opt = torch.optim.Adam(last.parameters(),lr=2e-5)
    for ids in torch.randperm(len(obs)).split(256):
        d = controller.actor(obs[ids])-snapshots[ids]
        loss = -(q_slope[ids]*d).sum(1).mean() + 180*d.square().sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        d = controller.actor(obs)-snapshots
        return dict(normalized_action_rms=float(d.square().mean().sqrt()),maximum_action_change=float(d.abs().max()),
                    estimated_Q_gain=float((q_slope*d).sum(1).mean()))


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(MODEL_SEED)
    args.out.mkdir(parents=True,exist_ok=False)
    actor = S9RGBDActor(SOURCE,device='cpu',workers=1)
    try:
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            cfg = eval_env_args(dict(img_hw=(96,128),vis_readout_kind=FIXED24_KIND),1,8.,MODEL_SEED)
            wp.set_device('cpu')
            env,_,layout = build_multiobj_rgb_env(cfg, Path(tmp), stack, device='cpu',enable_camera=False)[:3]
            ids = layout.term.target_ids.tolist()
            bp,bq = layout.base_p[0].clone(),layout.base_q[0].clone()
        batches = []
        sources = []
        for name in ('shape_ppo','shape_curriculum'):
            root = RUN/name
            settings = json.loads((root/'configuration.json').read_text())
            task = SO3RGBTask(SO3Task(21,actor.q_default,bp,bq,.05,**settings['qr_reward']))
            for path in sorted((root/'physics_replay').glob('batch_*.pt')):
                content = path.read_bytes()
                d = torch.load(io.BytesIO(content),weights_only=True,map_location='cpu')
                meta = d['meta']
                seed = meta['seed']
                if (meta['schema']!='s9_physical_replay_v1' or meta.get('wrist_source','rendered_rgbd')!='rendered_rgbd'
                        or seed != settings['training']['seed']+9973*meta['update']
                        or seed in {*FORK_SEEDS,613711} or seed>=26000011):
                    raise ValueError(f'Unexpected training provenance in {path}')
                records, full_obs = gather(d,task,settings['training'],ids,actor)
                batches.append((seed,records,full_obs))
                sources.append(dict(file=str(path),sha256=hashlib.sha256(content).hexdigest(),seed=seed,update=meta['update'],
                                    active_frames=int(d['active'].sum()),examples=len(records['y']),achieved=int(records['her'].sum())))
                print(name,seed,sources[-1]['examples'],flush=True)
        unique = sorted(set(x[0] for x in batches))
        if len(unique)<8:
            raise ValueError('Require independent physical batches for fitting and validation')
        # Every fifth distinct seed is withheld. Entire trajectories stay together across recipes.
        held = set(unique[::5])
        training = merge([rows for seed,rows,_ in batches if seed not in held])
        test = merge([rows for seed,rows,_ in batches if seed in held])
        model = fit(training)
        with torch.no_grad():
            prediction = model.q(test['x'],test['action'],test['reference'])
            v = model.q(test['x'],test['reference'],test['reference'])
            heldout = {label:dict(rows=int(mask.sum()),action_mae=float((prediction[mask]-test['y'][mask]).abs().mean()),
                                   state_only_mae=float((v[mask]-test['y'][mask]).abs().mean()))
                       for label,mask in [('original',~test['her']),('future',test['her'])]}
        intervention = branch_scores(model,RUN/'hindsight_pilot')
        torch.save(dict(state_dict=model.state_dict(),input_dim=training['x'].shape[-1],horizon=HORIZON),args.out/'visual_q.pt')
        update=policy_update(model,actor,[observations for seed,_,observations in batches if seed not in held])
        if update['normalized_action_rms']>.02 or update['maximum_action_change']>.12:
            raise ValueError(f'Offline update exceeded the predeclared action trust region: {update}')
        package = torch.load(SOURCE,weights_only=True,map_location='cpu')
        package.update(actor.actor_checkpoint_config(),**actor.optics.vision.checkpoint_config(args.out/'actor.pt'))
        torch.save(package,args.out/'actor.pt')
        report = dict(source_actor=str(SOURCE),data=sources,train_seeds=sorted(set(unique)-held),heldout_seeds=sorted(held),
                      fork_seeds=FORK_SEEDS,controller_horizon=HORIZON,seconds=HORIZON*.05,active_frames=sum(x['active_frames'] for x in sources),
                      train_examples=len(training['y']),achieved_train_examples=int(training['her'].sum()),heldout=heldout,
                      physical_forks=intervention,policy_update=update,eligible_for_closed_loop=intervention['gate_passed'],
                      target='Native QR SO(3) reward discounted over eight actions. HER uses fresh future wrist RGB-D readouts, aligned to physical capture time. Value targets stop at the first physical or relabeled success terminal.')
        (args.out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(heldout=heldout,physical=intervention,policy_update=update)),flush=True)
    finally:
        actor.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,2),default=2)
    run(p.parse_args())
