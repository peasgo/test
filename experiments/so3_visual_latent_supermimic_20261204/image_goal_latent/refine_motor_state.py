"""Fit a sensor-only motor context residual to measured joint and object history labels."""
import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from fit_recurrent_context import pack_streams, recurrent_copy, verify_camera_features
from relative_motor import frame, native_affine, restore_motor
from task_adapter import geodesic_error, matrix_to_quat, matrix_to_rot6d, quat_to_matrix
from transfer_policy import initialize
from in_hand_rotation_mjlab.world_model.policy import Actor


@torch.no_grad()
def measured_history(policy,native,folders,development,test):
    groups=[[],[],[]]
    weight,bias=native_affine(native)
    cell=recurrent_copy(policy.encoder.memory)
    seen=set()
    for folder in folders:
        digest=verify_camera_features(policy.encoder,folder)
        for path in sorted(folder.glob("motor_context_*.pt")):
            record=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
            seed=record["seed"]
            seen.add(seed)
            if record["policy_sha256"]!=digest:
                raise ValueError(f"Unexpected camera or goal extractor at {path}")
            d=record["data"]
            sensor=pack_streams(d,dict(x=torch.cat((d["visual"],d["public_proprio"]),-1)))["x"]
            h=torch.cat([cell(x)[0] for x in sensor.split(24)])
            z=h[d["stream"],d["tick"]]
            packet=d["packets"]
            current=quat_to_matrix(d["current_relative"])
            valid=packet[:,-2:-1]
            lag=torch.where(valid[:,:,None]>.5,current@frame(packet[:,-8:-2]).mT,torch.eye(3))
            context=F.linear(torch.cat((d["proprio"],packet),1),weight[:,:453],bias)
            truth=torch.cat((context,matrix_to_rot6d(current),matrix_to_rot6d(lag),valid),1)
            actual_goal=matrix_to_rot6d(quat_to_matrix(d["goal_relative"])@current.mT)
            base=policy.actor.prior.state(z)
            parts=(z,truth,base,d["goal_feature"],actual_goal,d["tick"])
            groups[2 if seed in test else int(seed in development)].append(parts)
    if development&test or not (development|test)<=seen or not all(groups):
        raise ValueError("Supply distinct training, development and test trajectories")
    return [tuple(map(torch.cat,zip(*group))) for group in groups]


@torch.no_grad()
def fold_context_residual(prior,net,center,scale,output_scale):
    old=prior.residual
    width=old[0].out_features
    full=width+net[0].out_features
    packed=nn.Sequential(nn.Linear(old[0].in_features,full),nn.SiLU(),nn.Linear(full,old[-1].out_features))
    packed[0].weight[:width].copy_(old[0].weight)
    packed[0].bias[:width].copy_(old[0].bias)
    packed[-1].weight[:,:width].copy_(old[-1].weight)
    packed[0].weight[width:].copy_(net[0].weight*(prior.input_scale/scale))
    packed[0].bias[width:].copy_(net[0].bias+net[0].weight@((prior.input_center-center)/scale))
    rescale=output_scale/prior.target_scale
    packed[-1].weight[:,width:].copy_(net[-1].weight*rescale[:,None])
    packed[-1].bias.copy_(old[-1].bias+net[-1].bias*rescale)
    prior.residual=packed


def angular(pred,truth):
    return geodesic_error(matrix_to_quat(frame(pred)),matrix_to_quat(frame(truth)))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("models","native","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    ap.add_argument("--contexts",type=Path,nargs="+",required=True)
    ap.add_argument("--development-seeds",type=int,nargs="+",required=True)
    ap.add_argument("--test-seeds",type=int,nargs="+",required=True)
    ap.add_argument("--epochs",type=int,default=24)
    args=ap.parse_args()
    torch.manual_seed(21614)
    torch.set_num_threads(4)
    ck=torch.load(args.models,map_location="cpu",weights_only=True)
    policy=initialize(Path(ck["vision_source"])).eval()
    policy.encoder.load_state_dict(ck["encoder"])
    restore_motor(policy,ck)
    policy.requires_grad_(False)
    native=Actor.from_checkpoint(torch.load(args.native,map_location="cpu",weights_only=True))
    train,dev,test=measured_history(policy,native,args.contexts,set(args.development_seeds),set(args.test_seeds))
    z,truth,base,_,_,tick=train
    center,scale=z.mean(0),z.std(0).clamp_min(.04)
    out_scale=(truth-base).std(0).clamp_min(.05)
    net=nn.Sequential(nn.Linear(256,160),nn.SiLU(),nn.Linear(160,truth.size(1)))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    opt=torch.optim.AdamW(net.parameters(),lr=4e-4)
    def predict(hidden,old):
        return old+net((hidden-center)/scale)*out_scale
    def loss(pred,label):
        normalized=F.smooth_l1_loss((pred-label)/out_scale,torch.zeros_like(pred),reduction="none")
        terms=normalized.split([512,6,6,1],dim=1)
        angle=angular(pred[:,-13:-7],label[:,-13:-7])
        return terms[0].mean()+terms[1].mean()+.3*terms[2].mean()+.1*terms[3].mean()+.5*angle.mean()
    @torch.no_grad()
    def measure(batch):
        z,y,old,g,c,tick=batch
        pieces=[]
        for ids in torch.arange(len(z)).split(768):
            pred=predict(z[ids],old[ids])
            actual=y[ids]
            direction=policy.actor.comparator(z[ids],g[ids])
            def act(state,change):
                return policy.actor.prior.motor(state[:,:512],state[:,-13:-7],state[:,-7:-1],state[:,-1:],change).tanh()
            error=(act(pred,direction)-act(actual,c[ids])).square().mean(1)
            pieces.append(torch.stack(((pred[:,:512]-actual[:,:512]).square().mean(1),
                         angular(pred[:,-13:-7],actual[:,-13:-7]).rad2deg(),error,tick[ids]),1))
        rows=torch.cat(pieces)
        return dict(context_rmse=float(rows[:,0].mean().sqrt()),current_turn_deg=float(rows[:,1].mean()),
                    early_current_turn_deg=float(rows[rows[:,-1]<20,1].mean()),action_rmse=float(rows[:,2].mean().sqrt()))
    history=[measure(dev)]
    original=measure(test)
    chosen=0
    best=copy.deepcopy(net.state_dict())
    early=(tick<12).nonzero().flatten()
    def score(row):
        return row["context_rmse"]+.007*row["current_turn_deg"]+.004*row["early_current_turn_deg"]
    for epoch in range(1,args.epochs+1):
        for index in torch.randperm(len(z)).split(512):
            ids=torch.cat((index,early[torch.randint(len(early),(96,))]))
            value=loss(predict(z[ids],base[ids]),truth[ids])
            opt.zero_grad(set_to_none=True)
            value.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
        history.append(measure(dev))
        if score(history[-1])<score(history[chosen]):
            chosen=epoch
            best=copy.deepcopy(net.state_dict())
        if epoch%4==0:
            print(epoch,history[-1],flush=True)
    net.load_state_dict(best)
    final=measure(test)
    with torch.no_grad():
        sample=test[0][::71]
        expected=predict(sample,policy.actor.prior.state(sample))
        fold_context_residual(policy.actor.prior,net,center,scale,out_scale)
        torch.testing.assert_close(policy.actor.prior.state(sample),expected,rtol=2e-4,atol=1e-5)
    args.out.mkdir(parents=True,exist_ok=False)
    torch.save(dict(ck,actor=policy.actor.state_dict()),args.out/"models.pt")
    torch.jit.script(policy.eval()).save(str(args.out/"history_refined.ts"))
    report=dict(model=str(args.models.resolve()),targets="measured joint/pose history",train_frames=len(train[0]),
                development_seeds=args.development_seeds,test_seeds=args.test_seeds,chosen_epoch=chosen,
                history=history,original_test=original,selected_test=final)
    (args.out/"calibration.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(original,final,flush=True)


if __name__=="__main__":
    main()
