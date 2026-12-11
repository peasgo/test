"""Recover the physical start-of-grasp motor context from the recurrent visual state."""
import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from fit_servo_gru import ridge
from refine_motor_state import measured_history
from relative_motor import RelativeMotor, restore_motor
from transfer_policy import initialize
from in_hand_rotation_mjlab.world_model.policy import Actor


def phase_labels(tick):
    return (tick>0).long()+(tick>2).long()+(tick>5).long()


def fit_phase(train,dev):
    z,tick=train[0],train[-1]
    phase=phase_labels(tick)
    groups=[(phase==j).nonzero().flatten() for j in range(4)]
    center=z.mean(0)
    scale=z.std(0).clamp_min(.04)
    prior=torch.bincount(phase).float().log()
    prior-=prior.mean()
    net=nn.Sequential(nn.Linear(256,64),nn.SiLU(),nn.Linear(64,4))
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    dev_z=(dev[0]-center)/scale
    dev_label=phase_labels(dev[-1])
    score=float("inf")
    for step in range(1,1201):
        ix=torch.cat([ids[torch.randint(len(ids),(64,))] for ids in groups])
        loss=F.cross_entropy(net((z[ix]-center)/scale),phase[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step%100==0:
            with torch.no_grad():
                ce=float(F.cross_entropy(net(dev_z)+prior,dev_label))
                if ce<score:
                    score=ce
                    best=copy.deepcopy(net.state_dict())
    net.load_state_dict(best)
    with torch.no_grad():
        net[0].weight.div_(scale)
        net[0].bias.sub_(net[0].weight@center)
        net[-1].bias.add_(prior)
    return net


@torch.no_grad()
def metrics(policy,data):
    z,truth,_,goal,change,tick=data
    motor=policy.actor.prior
    rows=[]
    for ids in torch.arange(len(z)).split(512):
        h=z[ids]
        state=motor.state(h)
        actual=truth[ids]
        true=motor.motor(actual[:,:512],actual[:,-13:-7],actual[:,-7:-1],actual[:,-1:],change[ids]).tanh()
        predicted=policy.actor(h,goal[ids])[0]
        rows.append(torch.stack(((predicted-true).square().mean(-1),state[:,-1],
                                (state[:,:512]-actual[:,:512]).square().mean(-1)),1))
    scores=torch.cat(rows)
    results={}
    for key,sel in (("reset",tick==0),("ticks_1_5",(tick>0)&(tick<6)),("later",tick>=6),("all",tick>=0)):
        s=scores[sel]
        results[key]=dict(count=len(s),action_rmse=float(s[:,0].mean().sqrt()),mean_valid=float(s[:,1].mean()),
                          context_rmse=float(s[:,2].mean().sqrt()))
    if motor.reset_phases:
        pred=torch.cat([motor.phase_gate(h).argmax(-1) for h in z.split(512)])
        matrix=torch.bincount(4*phase_labels(tick)+pred,minlength=16).reshape(4,4)
        results["phase_confusion"]=matrix.tolist()
    return results


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("models","native","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    ap.add_argument("--contexts",type=Path,nargs="+",required=True)
    for key in ("development-seeds","test-seeds"):
        ap.add_argument("--"+key,type=int,nargs="+",required=True)
    args=ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(82411)
    ck=torch.load(args.models,map_location="cpu",weights_only=True)
    native=Actor.from_checkpoint(torch.load(args.native,map_location="cpu",weights_only=True))
    policy=initialize(Path(ck["vision_source"])).eval()
    policy.encoder.load_state_dict(ck["encoder"])
    restore_motor(policy,ck)
    if policy.actor.prior.reset_phases:
        ap.error("Expected a motor without a fitted initialization readout")
    policy.requires_grad_(False)
    train,dev,test=measured_history(policy,native,args.contexts,set(args.development_seeds),set(args.test_seeds))
    before=metrics(policy,test)
    gate=fit_phase(train,dev)
    old=policy.actor.prior
    model=RelativeMotor(native,old.residual[0].out_features,3)
    missing,extra=model.load_state_dict(old.state_dict(),strict=False)
    if extra or any(not name.startswith(("phase_gate.","start_context.")) for name in missing):
        raise ValueError("The new motor must exactly retain all existing action parameters")
    with torch.no_grad():
        model.phase_gate.load_state_dict(gate.state_dict())
        z,truth,_,_,_,tick=train
        phase=phase_labels(tick)
        weights,biases=[],[]
        for j in range(3):
            mask=phase==j
            w,b=ridge(z[mask],truth[mask],.035)
            if j==0:
                # Relative orientation is identity at reset and native packets are empty.
                # Verify the actual labels across the full training split.
                identity=truth.new_tensor([1.,0.,0.,0.,1.,0.])
                expected=torch.cat((identity,identity,truth.new_zeros(1)))
                torch.testing.assert_close(truth[mask,-13:],expected.expand(int(mask.sum()),-1),atol=3e-5,rtol=0.)
                w[-13:]=0.
                b[-13:]=expected
            weights.append(w)
            biases.append(b)
        model.start_context.weight.copy_(torch.cat(weights))
        model.start_context.bias.copy_(torch.cat(biases))
    policy.actor.prior=model.eval()
    after=metrics(policy,test)
    args.out.mkdir(parents=True,exist_ok=False)
    torch.save(dict(ck,actor=policy.actor.state_dict()),args.out/"models.pt")
    torch.jit.script(policy.eval()).save(str(args.out/"reset_context.ts"))
    report=dict(models=str(args.models.resolve()),development_seeds=args.development_seeds,test_seeds=args.test_seeds,
                original_test=before,calibrated_test=after,training_frames=len(train[0]))
    (args.out/"calibration.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(before,after,flush=True)


if __name__=="__main__":
    main()
