"""Retain a compressed first camera observation in a goal-independent, single-cell GRU."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from fit_recurrent_context import pack_streams, recurrent_copy, verify_camera_features
from fit_servo_gru import ridge
from learning import LatentWorld
from transfer_policy import initialize


@torch.no_grad()
def install_anchor(cell,indices,weight,bias):
    # Reset memory is zero. A dedicated GRU unit goes to one at the first tick,
    # switching the other selected units' update gates to an exact FP32 one.
    size=cell.hidden_size
    flag=int(indices[-1])
    gates=torch.cat((indices,indices+size,indices+2*size))
    cell.weight_hh[:,indices]=0.
    for parameter in cell.parameters():
        parameter[gates]=0.
    cell.bias_ih[indices+size]=-18.
    cell.weight_hh[indices+size,flag]=45.
    cell.weight_ih[indices[:-1]+2*size]=weight
    cell.bias_ih[indices[:-1]+2*size]=bias
    cell.bias_ih[flag+2*size]=9.


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("contexts","models","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--train-seeds",type=int,nargs="+",required=True)
    ap.add_argument("--development-seed",type=int,required=True)
    args=ap.parse_args()
    if args.development_seed in args.train_seeds:
        ap.error("Use different training and development seeds")
    torch.manual_seed(7833)
    torch.set_num_threads(3)
    base=torch.load(args.models,map_location="cpu",weights_only=True)
    if base.get("relative_motor_mix") is not None:
        ap.error("Initialize the standard image-conditioned actor here")
    policy=initialize(Path(base["vision_source"])).eval()
    policy.encoder.load_state_dict(base["encoder"])
    policy.actor.load_state_dict(base["actor"])
    world=LatentWorld(base.get("contact_conditioned",False))
    world.load_state_dict(base["world"])
    source_digest=verify_camera_features(policy.encoder,args.contexts)
    parts=[]
    for path in sorted(args.contexts.glob("motor_context_*.pt")):
        shard=torch.load(path,map_location="cpu",mmap=True,weights_only=True)
        if shard["seed"] not in set(args.train_seeds)|{args.development_seed}:
            continue
        if shard["policy_sha256"]!=source_digest:
            raise ValueError("A reset reference was recorded by a different policy")
        d=shard["data"]
        data=pack_streams(d,dict(sensor=torch.cat((d["visual"],d["public_proprio"]),1),
                                 old=d["latent"],goal=d["goal_feature"]))
        parts.append((shard["seed"]==args.development_seed,data))
    if len({dev for dev,_ in parts})!=2:
        raise ValueError("Missing training or development episodes")
    with torch.no_grad():
        ref=recurrent_copy(policy.encoder.memory)
        for _,p in parts:
            h=ref(p["sensor"][:4])[0]
            keep=p["valid"][:4]
            torch.testing.assert_close(h[keep],p["old"][:4][keep],atol=3e-5,rtol=1e-4)
        first=torch.cat([p["old"][:,0,:192] for dev,p in parts if not dev])
        inputs=torch.cat([p["sensor"][:,0] for dev,p in parts if not dev])
        center=first.mean(0)
        values,axes=torch.linalg.eigh(torch.cov(first.T))
        basis=axes[:,-16:]/values[-16:].clamp_min(.0001).sqrt()
        target=.16*((first-center)@basis)
        w,b=ridge(inputs,target,.02)
        sampled=torch.cat([p["old"][p["valid"]][::23] for dev,p in parts if not dev])
        goals=torch.cat([p["goal"][p["valid"]][::23] for dev,p in parts if not dev])
    # Use the least sensitive visual channels while preserving all 64 existing motor channels.
    sampled.requires_grad_(True)
    signal,_=policy.actor(sampled,goals)
    jac=torch.autograd.grad((signal*torch.randn_like(signal)).sum(),sampled)[0]
    importance=(jac[:,:192].square().mean(0)*sampled[:,:192].detach().square().mean(0)).sqrt()
    indices=importance.argsort()[:17]
    install_anchor(policy.encoder.memory,indices,w,b)
    world.evolving[indices]=0.
    with torch.no_grad():
        cell=recurrent_copy(policy.encoder.memory)
        examples=[[],[]]
        deviation=0.
        for dev,p in parts:
            h=torch.cat([cell(x)[0] for x in p["sensor"].split(16)])
            diff=(h[:,:,indices]-h[:,:1,indices]).abs()
            deviation=max(deviation,float(diff[p["valid"]].max()))
            valid=p["valid"]
            examples[dev].append((h[valid][::3],p["old"][valid][::3],p["goal"][valid][::3]))
        if deviation>2e-6:
            raise RuntimeError(f"The episode reference drifted by {deviation}")
        (x,y,_),(xt,yt,g)= [tuple(map(torch.cat,zip(*group))) for group in examples]
        previous=policy.actor(yt,g)[0]
        before=float((policy.actor(xt,g)[0]-previous).square().mean().sqrt())
        w,b=ridge(x,y,.002)
        motor=policy.actor.state[0]
        motor.bias.add_(motor.weight@b)
        motor.weight.copy_(motor.weight@w)
        after=float((policy.actor(xt,g)[0]-previous).square().mean().sqrt())
        args.out.mkdir(parents=True,exist_ok=False)
        torch.jit.script(policy.eval()).save(str(args.out/"reset_anchor.ts"))
        torch.save(dict(base,actor=policy.actor.state_dict(),encoder=policy.encoder.state_dict(),
                        world=world.state_dict()),args.out/"models.pt")
        report=dict(train_seeds=args.train_seeds,development_seed=args.development_seed,channels=indices.tolist(),
                    reset_features=16,max_episode_drift=deviation,action_rmse_before_alignment=before,
                    action_rmse_after_alignment=after,development_rows=len(xt),source=str(args.models.resolve()))
        (args.out/"calibration.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print(report,flush=True)


if __name__=="__main__":
    main()
