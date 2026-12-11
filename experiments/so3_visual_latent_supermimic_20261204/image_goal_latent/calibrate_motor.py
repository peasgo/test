"""Calibrate the sensory contribution to a frozen S9 motor prior using training contact trajectories."""
import argparse
import copy
import json
from pathlib import Path
import torch
from learning import unpack_image
from motor_prior import MotorInitializedActor, MotorPrior
from transfer_policy import initialize
from in_hand_rotation_mjlab.world_model.policy import Actor
from upstream_env import JOINTS


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("models","forks","s9","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--mix",type=float,nargs="+",default=[.45,.8])
    args=ap.parse_args()
    torch.set_num_threads(3)
    weights=torch.load(args.models,map_location="cpu",weights_only=True)
    policy=initialize(Path(weights["vision_source"])).eval()
    policy.encoder.load_state_dict(weights["encoder"])
    policy.actor.load_state_dict(weights["actor"])
    source=torch.load(args.s9,map_location="cpu",weights_only=True)
    if (tuple(source["joint_names"])!=tuple(JOINTS) or source["act_dim"]!=21 or source["obs_dim"]!=465
            or source["delta_max_rad"]!=.07 or abs(source["physics_dt_s"]*source["physics_substeps"]-.05)>1e-6):
        raise ValueError("Incompatible S9 control contract")
    prior=MotorPrior(Actor.from_checkpoint(source).eval()).eval()
    z_all,labels,seed_ids=[],[],[]
    for path in sorted(args.forks.glob("forks_*.pt")):
        payload=torch.load(path,weights_only=True,map_location="cpu",mmap=True)
        s=payload["batch"]
        if "native_proprio" not in s:
            continue
        for i in range(0,len(s["image"]),12):
            sl=slice(i,i+12)
            images=s["image"][sl]
            n,t=images.shape[:2]
            views=policy.encoder.encode_image(unpack_image(images.flatten(0,1))).reshape(n,t,-1)
            z=torch.zeros(n,256)
            for v,p in zip(views.unbind(1),s["prop"][sl].unbind(1)):
                z=policy.encoder.fuse(v,p,z)
            z_all.append(z)
            labels.append(prior.posture_label(s["native_proprio"][sl],s["state"][sl,42:45]))
            seed_ids.append(torch.full((n,),payload["meta"]["seed"]))
    x,y,seeds=map(torch.cat,(z_all,labels,seed_ids))
    train=seeds%5!=0
    if not train.any() or train.all():
        raise ValueError("Separate calibration and validation seed groups are required")
    def fit(keep):
        xx,yy=x[keep].double(),y[keep].double()
        xm,ym=xx.mean(0),yy.mean(0)
        scale=xx.std(0).clamp_min(.015)
        design=(xx-xm)/scale
        coeff=torch.linalg.solve(design.T@design + .012*len(xx)*torch.eye(256,dtype=xx.dtype), design.T@(yy-ym))
        weight=coeff/scale[:,None]
        return weight.T.float(),(ym-xm@weight).float()
    w,b=fit(train)
    err=(x[~train]@w.T+b-y[~train]).square().mean()
    baseline=(y[~train]-y[train].mean(0)).square().mean()
    report=dict(train=int(train.sum()),validation=int((~train).sum()),posture_r2=float(1-err/baseline),
                models=str(args.models.resolve()),s9=str(args.s9.resolve()),action_targets_used=False)
    args.out.mkdir(exist_ok=False,parents=True)
    w,b=fit(torch.ones_like(train))
    prior.posture.weight.copy_(w)
    prior.posture.bias.copy_(b)
    output=args.out/"motor_prior.pt"
    torch.save(dict(state=prior.state_dict(),s9=report["s9"],calibration=report),output)
    for mix in args.mix:
        candidate=copy.deepcopy(policy)
        candidate.actor=MotorInitializedActor(candidate.actor,copy.deepcopy(prior),mix)
        path=args.out/f"mix_{round(100*mix):03d}.ts"
        exported=torch.jit.script(candidate).save(str(path))
        print(path,flush=True)
    (args.out/"calibration.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
