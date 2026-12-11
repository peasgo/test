"""Calibrate an S9 motor initialization from simulated sensor labels on pure visual trajectories."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from relative_motor import RelativeMotor, VisualMotorActor, frame, native_affine
from task_adapter import matrix_to_quat, matrix_to_rot6d, quat_to_matrix, geodesic_error
from transfer_policy import initialize
from so3_task import goal_obs_from_pose_packet
from in_hand_rotation_mjlab.world_model.policy import Actor


def objective(error):
    ctx,rotation,delay,valid=error.split([512,6,6,1],-1)
    return ctx.square().mean()+rotation.square().mean()+.35*delay.square().mean()+.15*valid.square().mean()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("contexts","policy","models","native","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--validation-seeds",type=int,nargs="+",required=True)
    parser.add_argument("--epochs",type=int,default=15)
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(721)
    digest=hashlib.sha256(args.policy.read_bytes()).hexdigest()
    payload=torch.load(args.models,map_location="cpu",weights_only=True)
    policy=initialize(Path(payload["vision_source"])).eval()
    policy.encoder.load_state_dict(payload["encoder"])
    policy.actor.load_state_dict(payload["actor"])
    native=Actor.from_checkpoint(torch.load(args.native,map_location="cpu",weights_only=True)).eval()
    model=RelativeMotor(native)
    weight,bias=native_affine(native)
    parts=[]
    for path in sorted(args.contexts.glob("motor_context_*.pt")):
        shard=torch.load(path,map_location="cpu",weights_only=True)
        if shard["policy_sha256"]!=digest:
            raise ValueError(f"Unexpected visual encoder at {path}")
        d=shard["data"]
        proprio,packets=d["proprio"],d["packets"]
        valid=packets[:,-2:-1]
        current=quat_to_matrix(d["current_relative"])
        lag=current @ frame(packets[:,-8:-2]).mT
        lag=torch.where(valid[:,:,None]>.5,lag,torch.eye(3))
        physical=torch.cat((proprio,packets),-1)
        ctx=F.linear(physical,weight[:,:453],bias)
        y=torch.cat((ctx,matrix_to_rot6d(current),matrix_to_rot6d(lag),valid),-1)
        goal=d["goal_relative"]
        correction=matrix_to_rot6d(quat_to_matrix(goal) @ current.mT)
        with torch.no_grad():
            orig=native(torch.cat((physical,goal_obs_from_pose_packet(packets[:,-11:],goal)),-1))
            exact=model.motor(ctx,y[:,-13:-7],y[:,-7:-1],valid,correction).tanh()
            torch.testing.assert_close(exact,orig,rtol=1e-4,atol=2e-5)
            optics=policy.actor.comparator(d["latent"],d["goal_feature"])
        parts.append((d["latent"],y,correction,optics,orig,torch.full((len(ctx),),shard["seed"])))
    if not parts:
        raise ValueError("No physical sensor contexts were found")
    x,y,correction,optics,reference,seeds=map(torch.cat,zip(*parts))
    valid=torch.isin(seeds,torch.tensor(args.validation_seeds))
    if not valid.any() or valid.all() or set(seeds[valid].tolist())!=set(args.validation_seeds):
        raise ValueError("Calibration and validation require separate, present seeds")
    train=~valid
    with torch.no_grad():
        model.input_center.copy_(x[train].mean(0))
        model.input_scale.copy_(x[train].std(0).clamp_min(.01))
        model.target_center.copy_(y[train].mean(0))
        model.target_scale.copy_(y[train].std(0).clamp_min(.05))
        normalized=(x[train]-model.input_center)/model.input_scale
        target=(y[train]-model.target_center)/model.target_scale
        design=normalized.double()
        w=torch.linalg.solve(design.T@design+.004*len(design)*torch.eye(256),design.T@target.double())
        model.linear.weight.copy_(w.T)
        model.linear.bias.zero_()
    optimizer=torch.optim.AdamW([*model.residual.parameters(),*model.linear.parameters()],lr=7e-4)
    eligible=train.nonzero().flatten()
    def validate():
        with torch.no_grad():
            yhat=model.state(x[valid])
            error=(yhat-y[valid])/model.target_scale
            return dict(loss=float(objective(error)),context_r2=float(1-(yhat[:,:512]-y[valid,:512]).square().mean()/
                        (y[valid,:512]-model.target_center[:512]).square().mean()),
                        mean_current_deg=float(geodesic_error(matrix_to_quat(frame(yhat[:,-13:-7])),
                                               matrix_to_quat(frame(y[valid,-13:-7]))).rad2deg().mean()),
                        motor_rms_with_exact_direction=float((model(x[valid],correction[valid]).tanh()-reference[valid]).square().mean().sqrt()),
                        motor_rms_with_visual_direction=float((model(x[valid],optics[valid]).tanh()-reference[valid]).square().mean().sqrt()))
    history=[validate()]
    best=copy.deepcopy(model.state_dict())
    best_index=0
    for epoch in range(1,args.epochs+1):
        for ix in eligible[torch.randperm(len(eligible))].split(384):
            error=(model.state(x[ix])-y[ix])/model.target_scale
            loss=objective(error)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        history.append(validate())
        if history[-1]["loss"]<history[best_index]["loss"]:
            best_index=epoch
            best=copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    args.out.mkdir(parents=True,exist_ok=False)
    torch.save(best,args.out/"relative_motor.pt")
    for amount in (.65,1.0):
        candidate=copy.deepcopy(policy)
        candidate.actor=VisualMotorActor(candidate.actor,copy.deepcopy(model).eval(),amount)
        name=f"relative_{round(100*amount):03d}"
        torch.jit.script(candidate.eval()).save(str(args.out/(name+".ts")))
        torch.save(dict(payload,actor=candidate.actor.state_dict(),relative_motor_mix=amount),args.out/(name+".pt"))
    report=dict(train=int(train.sum()),validation=int(valid.sum()),validation_seeds=args.validation_seeds,
                policy_sha256=digest,native=str(args.native.resolve()),source_models=str(args.models.resolve()),
                best_epoch=best_index,history=history,action_targets_used_for_training=False)
    (args.out/"calibration.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(history[best_index],flush=True)


if __name__=="__main__":
    main()
