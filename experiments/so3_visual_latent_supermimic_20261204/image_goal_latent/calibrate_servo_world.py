"""Refit the shared decoder and blind transitions after changing the GRU's servo coordinates."""
import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from fit_recurrent_context import combine, pack_streams, recurrent_copy, verify_camera_features
from fork_loss import encode_fork, fork_objective
from learning import LatentWorld, angular_velocity_rollout_loss, average, state_loss
from task_adapter import geodesic_error, matrix_to_quat, relative_quat, rot6d_to_matrix
from transfer_policy import initialize


@torch.no_grad()
def encode_episodes(folder,encoder,train_seeds,dev_seed,with_endpoints=False):
    groups=[[],[]]
    gru=recurrent_copy(encoder.memory)
    digest=verify_camera_features(encoder,folder)
    for path in sorted(folder.glob("motor_context_*.pt")):
        shard=torch.load(path,weights_only=True,mmap=True)
        seed=shard["seed"]
        if seed not in train_seeds and seed!=dev_seed:
            continue
        if digest!=shard["policy_sha256"]:
            raise ValueError("Unexpected visual policy in the dynamics trajectories")
        d=shard["data"]
        fields=dict(public=d["public_proprio"],visual=d["visual"],rotation=d["current_relative"])
        if with_endpoints:
            fields.update(state=d["state"],action=d["action"],terminal=d["terminal"],drop=d["drop"][:,None],
                          done=d["done"][:,None])
        data=pack_streams(d,fields)
        sensor=torch.cat((data.pop("visual"),data["public"]),dim=-1)
        data["z"]=torch.cat([gru(x)[0] for x in sensor.split(24)])
        if with_endpoints:
            # Each stream ends exactly once. Its last endpoint precedes any environment reset.
            last=data["valid"].sum(1)-1
            expected=torch.arange(data["valid"].size(1))[None,:]==last[:,None]
            if not torch.equal(data["done"].squeeze(-1),expected):
                raise ValueError("Expected a single complete physical episode per stream")
        groups[seed==dev_seed].append(data)
    return [combine(g) for g in groups]


@torch.no_grad()
def encode_forks(folders,encoder):
    shards=[]
    for folder in folders:
        for path in sorted(folder.glob("forks_*.pt")):
            batch=torch.load(path,map_location="cpu",weights_only=True,mmap=True)["batch"]
            parts=[]
            for index in range(0,len(batch["image"]),24):
                sample={k:batch[k][index:index+24] for k in ("image","prop")}
                parts.append(encode_fork(encoder,sample))
            shards.append(dict(z=torch.cat(parts),**{k:batch[k] for k in
                 ("state","action","target","valid","drop","physical_goal") if k in batch}))
    if not shards:
        raise ValueError("At least one set of measured action forks is required")
    return shards


def real_objective(world,episode,starts,scale,k,displacement_weight=0.):
    stream,tick=starts.unbind(1)
    index=tick[:,None]+torch.arange(k+1)
    states=episode["z"][stream[:,None],index]
    public=episode["public"][stream[:,None],index]
    turns=episode["rotation"][stream[:,None],index]
    z=states[:,0]
    predicted=[]
    # Previous action at observation t+1 is the command actually executed at t.
    for action in public[:,1:,-21:].unbind(1):
        z=world.step(z,action)
        predicted.append(z)
    blind=torch.stack(predicted,1)
    latent_loss=F.smooth_l1_loss((blind-states[:,1:])/scale,torch.zeros_like(blind),beta=.5)
    decoded,_=world.decode(torch.cat((states[:,:1],blind),1))
    rot=matrix_to_quat(rot6d_to_matrix(decoded[...,-6:]))
    angle=geodesic_error(rot,turns)
    displacement=geodesic_error(relative_quat(rot[:,:1],rot[:,1:]),relative_quat(turns[:,:1],turns[:,1:]))
    actual_q_delta=public[:,1:,:21]-public[:,:1,:21]
    pred_q_delta=decoded[:,1:,:21]-decoded[:,:1,:21]
    hand_loss=F.smooth_l1_loss(pred_q_delta/world.scale[:21],actual_q_delta/world.scale[:21])
    speed_loss=F.smooth_l1_loss(decoded[...,21:42]/world.scale[21:42],public[...,21:42]/world.scale[21:42])
    loss=latent_loss+.65*angle.mean()+.25*(hand_loss+speed_loss)+displacement_weight*displacement.mean()
    return loss,latent_loss.detach(),angle[:,-1].mean().detach(),displacement[:,-1].mean().detach()


def measured_objective(world,episode,starts,k,scale,displacement_weight,kinematic_weight=0.):
    stream,tick=starts.unbind(1)
    ticks=tick[:,None]+torch.arange(k,device=tick.device)
    width=episode["valid"].size(1)
    index=ticks.clamp_max(width-1)
    def window(key):
        return episode[key][stream[:,None],index]
    valid=(ticks<width)&window("valid")
    drop=window("drop").squeeze(-1)
    observed=window("z")
    z=observed[:,0]
    trajectory=[]
    for action in window("action").unbind(1):
        z=world.step(z,action)
        trajectory.append(z)
    blind=torch.stack(trajectory,1)
    state,terminal=window("state"),window("terminal")
    recon=state_loss(world,observed,state,torch.zeros_like(valid),valid)
    pred=state_loss(world,blind,terminal,drop,valid)
    following=(ticks+1).clamp_max(width-1)
    actual=episode["z"][stream[:,None],following]
    continuous=valid&~window("done").squeeze(-1)
    consistency=F.smooth_l1_loss((blind-actual)/scale,torch.zeros_like(blind),beta=.5,reduction="none")
    align=average(consistency.mean(-1),continuous)
    def rotation(x):
        return matrix_to_quat(rot6d_to_matrix(x[...,-6:]))
    future=world.decode(blind)[0]
    current=world.decode(observed[:,:1])[0]
    decoded=rotation(future)
    initial=rotation(current)
    expected=rotation(terminal)
    error=geodesic_error(relative_quat(initial,decoded),relative_quat(rotation(state[:,:1]),expected))
    live=valid&~drop
    displacement=average(error,live)
    total=recon+pred+.2*align+displacement_weight*displacement
    if kinematic_weight:
        total=total+kinematic_weight*angular_velocity_rollout_loss(current,future,state[:,:1],terminal,live,.05)
    return torch.stack((total,recon,pred,displacement,average(error[:,-1],live[:,-1])))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("models","contexts","reward-from","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--forks",type=Path,nargs="+",required=True)
    ap.add_argument("--train-seeds",type=int,nargs="+",required=True)
    ap.add_argument("--development-seed",type=int,required=True)
    ap.add_argument("--updates",type=int,default=800)
    ap.add_argument("--displacement-weight",type=float,default=0.)
    ap.add_argument("--transition-context",type=Path)
    ap.add_argument("--transition-train-seeds",type=int,nargs="+")
    ap.add_argument("--transition-dev-seed",type=int)
    ap.add_argument("--kinematic-weight",type=float,default=0.)
    args=ap.parse_args()
    if args.development_seed in args.train_seeds or args.updates<=0:
        ap.error("Use a separate development seed and a positive number of updates")
    if args.kinematic_weight<0 or (args.kinematic_weight and not args.transition_context):
        ap.error("Kinematic supervision needs measured full transition endpoints and a nonnegative weight")
    torch.manual_seed(7158)
    torch.set_num_threads(4)
    base=torch.load(args.models,map_location="cpu",weights_only=True)
    policy=initialize(Path(base["vision_source"])).eval().requires_grad_(False)
    policy.encoder.load_state_dict(base["encoder"])
    world=LatentWorld(base.get("contact_conditioned",False))
    world.load_state_dict(base["world"])
    train,dev=encode_episodes(args.contexts,policy.encoder,set(args.train_seeds),args.development_seed)
    extra=None
    if any(x is not None for x in (args.transition_context,args.transition_train_seeds,args.transition_dev_seed)):
        if not all(x is not None for x in (args.transition_context,args.transition_train_seeds,args.transition_dev_seed)):
            ap.error("Physical transition calibration needs a separate context and explicit training and development seeds")
        if args.transition_dev_seed in args.transition_train_seeds or set(args.transition_train_seeds+[args.transition_dev_seed])&set(args.train_seeds+[args.development_seed]):
            ap.error("Physical transition seed splits must be disjoint")
        extra,extra_dev=encode_episodes(args.transition_context,policy.encoder,set(args.transition_train_seeds),
                                        args.transition_dev_seed,with_endpoints=True)
        extra_starts=extra["valid"].nonzero()
        extra_dev_starts=extra_dev["valid"].nonzero()
        extra_dev_starts=extra_dev_starts[torch.randperm(len(extra_dev_starts))[:1024]]
    forks=encode_forks(args.forks,policy.encoder)
    counts=torch.tensor([len(s["z"]) for s in forks],dtype=torch.float)
    reward=SimpleNamespace(dt=.05,task=SimpleNamespace(**json.loads(args.reward_from.read_text())))
    k=20
    train_starts=train["valid"][:,k:].nonzero()
    valid_starts=dev["valid"][:,k:].nonzero()
    valid_starts=valid_starts[torch.randperm(len(valid_starts))[:1024]]
    scale=train["z"][train["valid"]].std(0).clamp_min(.08)
    optimizer=torch.optim.AdamW(world.parameters(),lr=3e-4)
    @torch.no_grad()
    def validate():
        rows=[torch.stack(real_objective(world,dev,part,scale,k,args.displacement_weight))
              for part in valid_starts.split(32)]
        total,latent,radians,displacement=torch.stack(rows).mean(0).tolist()
        row=dict(total=total,normalized_latent_loss=latent,angle_at_20_deg=radians*180/torch.pi,
                 displacement_error_at_20_deg=displacement*180/torch.pi)
        if extra is not None:
            measured=torch.stack([measured_objective(world,extra_dev,part,k,scale,args.displacement_weight,args.kinematic_weight)
                                  for part in extra_dev_starts.split(32)]).mean(0)
            value,recon,pred,_,end=measured.tolist()
            row.update(total=total+value,measured_recon=recon,measured_pred=pred,measured_displacement_at_20_deg=end*180/torch.pi)
        return row
    history=[dict(update=0,**validate())]
    best=copy.deepcopy(world.state_dict())
    pick=0
    for update in range(1,args.updates+1):
        starts=train_starts[torch.randint(len(train_starts),(32,))]
        dynamic,*_=real_objective(world,train,starts,scale,k,args.displacement_weight)
        if extra is not None:
            ids=extra_starts[torch.randint(len(extra_starts),(32,))]
            dynamic=dynamic+measured_objective(world,extra,ids,k,scale,args.displacement_weight,args.kinematic_weight)[0]
        shard=forks[int(torch.multinomial(counts,1))]
        ids=torch.randint(len(shard["z"]),(16,))
        data={key:v[ids] for key,v in shard.items()}
        physical,_=fork_objective(policy.encoder,world,data,delta_weight=2.,reward=reward,
                                  reward_weight=.5,encoded_start=data["z"])
        optimizer.zero_grad(set_to_none=True)
        (dynamic+physical).backward()
        torch.nn.utils.clip_grad_norm_(world.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if update%100==0 or update==args.updates:
            result=dict(update=update,**validate())
            history.append(result)
            print(result,flush=True)
            if result["total"]<history[pick]["total"]:
                pick=len(history)-1
                best=copy.deepcopy(world.state_dict())
    args.out.mkdir(parents=True,exist_ok=False)
    torch.save(best,args.out/"world.pt")
    torch.save(dict(base,world=best),args.out/"models.pt")
    report=dict(encoder_checkpoint=str(args.models.resolve()),train_seeds=args.train_seeds,
                development_seed=args.development_seed,withheld_starts=len(valid_starts),
                train_windows=len(train_starts),training_action_forks=int(counts.sum()),
                history=history,selected=history[pick],displacement_weight=args.displacement_weight,kinematic_weight=args.kinematic_weight)
    if extra is not None:
        report.update(transition_context=str(args.transition_context.resolve()),transition_train_seeds=args.transition_train_seeds,
                      transition_dev_seed=args.transition_dev_seed,measured_training_transitions=len(extra_starts),
                      measured_training_drops=int(extra["drop"].sum()))
    (args.out/"calibration.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
