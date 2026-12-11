"""Fit the visual GRU to chronological servo and relative pose labels on sensor-only trajectories."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from fit_relative_motor import frame, native_affine, objective
from relative_motor import RelativeMotor, VisualMotorActor
from task_adapter import geodesic_error, matrix_to_quat, matrix_to_rot6d, quat_to_matrix
from transfer_policy import initialize
from in_hand_rotation_mjlab.world_model.policy import Actor


def verify_camera_features(encoder,folder,source_path=None):
    report=json.loads((folder/"report.json").read_text())
    path=Path(source_path or report["policy"])
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=report["policy_sha256"]:
        raise ValueError(f"Source policy does not match the recorded trajectories at {folder}")
    source=torch.jit.load(str(path),map_location="cpu")
    for name in ("visual","goal_adapter"):
        current=getattr(encoder,name).state_dict()
        recorded=getattr(source.encoder,name).state_dict()
        if current.keys()!=recorded.keys() or any(not torch.equal(v,recorded[k]) for k,v in current.items()):
            raise ValueError("Current and goal feature extractors must match the recorded images")
    return digest


def pack_streams(data, rows):
    stream,tick=data["stream"],data["tick"]
    if not len(stream) or (tick<0).any() or (stream<0).any():
        raise ValueError("Expected nonnegative indices for a nonempty stream")
    width=int(tick.max())+1
    length=torch.bincount(stream)
    if (length==0).any() or torch.bincount(stream*width+tick).max()>1:
        raise ValueError("Missing streams or repeated ticks")
    live=torch.arange(width)[None,:]<length[:,None]
    if not live[stream,tick].all():
        raise ValueError("The recurrent calibration requires a complete episode prefix")
    result={}
    for key,val in rows.items():
        padded=val.new_zeros((*live.shape,val.size(-1)))
        padded[stream,tick]=val
        result[key]=padded
    return dict(result,valid=live)


def combine(shards):
    width=max(shard["valid"].size(1) for shard in shards)
    return {key:torch.cat([F.pad(s[key],(0,width-s[key].size(1)) if key=="valid" else
                                  (0,0,0,width-s[key].size(1))) for s in shards]) for key in shards[0]}


def recurrent_copy(cell):
    rnn=nn.GRU(cell.input_size,cell.hidden_size,batch_first=True)
    rnn.load_state_dict({name+"_l0":value for name,value in cell.state_dict().items()})
    return rnn


@torch.no_grad()
def samples(folder, digest, valid_seeds, weight, bias):
    groups=[[],[]]
    found=set()
    for path in sorted(folder.glob("motor_context_*.pt")):
        shard=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
        if shard["policy_sha256"]!=digest:
            raise ValueError(f"Visual feature provenance mismatch at {path}")
        data=shard["data"]
        found.add(shard["seed"])
        packet=data["packets"]
        valid=packet[:,-2:-1]
        current=quat_to_matrix(data["current_relative"])
        delay=torch.where(valid[:,:,None]>.5,current @ frame(packet[:,-8:-2]).mT,torch.eye(3))
        state=F.linear(torch.cat((data["proprio"],packet),1),weight[:,:453],bias)
        labels=torch.cat((state,matrix_to_rot6d(current),matrix_to_rot6d(delay),valid),1)
        target=matrix_to_rot6d(quat_to_matrix(data["goal_relative"]) @ current.mT)
        group=pack_streams(data,dict(sensor=torch.cat((data["visual"],data["public_proprio"]),1),
                           recorded=data["latent"],labels=labels,goal=data["goal_feature"],correction=target))
        groups[shard["seed"] in valid_seeds].append(group)
    if not valid_seeds<=found or not all(groups):
        raise ValueError("Training and validation need disjoint, present seed groups")
    return tuple(combine(group) for group in groups)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("contexts","fit","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--validation-seeds",type=int,nargs="+",required=True)
    parser.add_argument("--epochs",type=int,default=24)
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(743)
    calibration=json.loads((args.fit/"calibration.json").read_text())
    payload=torch.load(calibration["source_models"],map_location="cpu",weights_only=True)
    policy=initialize(Path(payload["vision_source"])).eval().requires_grad_(False)
    policy.encoder.load_state_dict(payload["encoder"])
    policy.actor.load_state_dict(payload["actor"])
    native=Actor.from_checkpoint(torch.load(calibration["native"],map_location="cpu",weights_only=True)).eval()
    motor=RelativeMotor(native)
    motor.load_state_dict(torch.load(args.fit/"relative_motor.pt",map_location="cpu",weights_only=True))
    train,validation=samples(args.contexts,calibration["policy_sha256"],set(args.validation_seeds),*native_affine(native))
    gru=recurrent_copy(policy.encoder.memory)
    # Updating the fusion weights leaves the shared frame and goal CNNs intact.
    opt=torch.optim.AdamW([{"params":gru.parameters(),"lr":4e-4},
                           {"params":[*motor.linear.parameters(),*motor.residual.parameters()],"lr":5e-4}])
    def forward(batch,ids,stride=1,offset=0):
        z=gru(batch["sensor"][ids])[0][:,offset::stride]
        valid=batch["valid"][ids,offset::stride]
        z=z[valid]
        old,y,goal,correction=(batch[key][ids,offset::stride][valid] for key in ("recorded","labels","goal","correction"))
        prediction=motor.state(z)
        loss=objective((prediction-y)/motor.target_scale)
        direction=policy.actor.comparator(z,goal)
        loss=loss+.25*F.smooth_l1_loss(direction,correction,beta=.15)+.35*F.smooth_l1_loss(z,old,beta=.1)
        return loss,z,old,prediction,y,direction,correction
    @torch.no_grad()
    def validate():
        totals=torch.zeros(6,dtype=torch.double)
        delta=0.
        for ids in torch.arange(len(validation["valid"])).split(16):
            loss,z,old,p,y,d,c=forward(validation,ids)
            truth=motor.motor(y[:,:512],y[:,-13:-7],y[:,-7:-1],y[:,-1:],c).tanh()
            estimated=motor.motor(p[:,:512],p[:,-13:-7],p[:,-7:-1],p[:,-1:],d).tanh()
            angle=geodesic_error(matrix_to_quat(frame(d)),matrix_to_quat(frame(c))).rad2deg()
            totals+=torch.tensor([len(z),len(z)*loss,(p[:,:512]-y[:,:512]).square().mean(1).sum(),
                        (y[:,:512]-motor.target_center[:512]).square().mean(1).sum(),
                        (truth-estimated).square().mean(1).sum(),angle.sum()],dtype=torch.double)
            delta=max(delta,float((z-old).abs().max()))
        n,loss,err,base,actions,angles=totals.tolist()
        return dict(frames=int(n),loss=loss/n,context_r2=1-err/base,action_rmse=(actions/n)**.5,
                    visual_direction_mean_deg=angles/n,max_change_from_recorded=delta)
    history=[validate()]
    if history[0]["max_change_from_recorded"]>.002:
        raise RuntimeError(f"Chronological replay disagrees with the deployed GRU: {history[0]}")
    best=0
    saved=copy.deepcopy((gru.state_dict(),motor.state_dict()))
    print(0,history[0],flush=True)
    for epoch in range(1,args.epochs+1):
        for ids in torch.randperm(len(train["valid"])).split(24):
            loss,*_=forward(train,ids,3,int(torch.randint(3,())))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([*gru.parameters(),*motor.parameters()],4.,error_if_nonfinite=True)
            opt.step()
        history.append(validate())
        print(epoch,history[-1],flush=True)
        if history[-1]["loss"]<history[best]["loss"]:
            best=epoch
            saved=copy.deepcopy((gru.state_dict(),motor.state_dict()))
    gru.load_state_dict(saved[0])
    motor.load_state_dict(saved[1])
    policy.encoder.memory.load_state_dict({k.removesuffix("_l0"):v for k,v in gru.state_dict().items()})
    args.out.mkdir(parents=True,exist_ok=False)
    for mix in (.65,1.):
        candidate=copy.deepcopy(policy)
        candidate.actor=VisualMotorActor(candidate.actor,copy.deepcopy(motor),mix)
        stem=f"recurrent_{round(mix*100):03d}"
        torch.jit.script(candidate.eval()).save(str(args.out/(stem+".ts")))
        torch.save(dict(payload,encoder=policy.encoder.state_dict(),actor=candidate.actor.state_dict(),
                        relative_motor_mix=mix),args.out/(stem+".pt"))
    report=dict(training_frames=int(train["valid"].sum()),validation_seeds=args.validation_seeds,
                best_epoch=best,history=history,original_policy_sha256=calibration["policy_sha256"],
                initial_motor_sha256=hashlib.sha256((args.fit/"relative_motor.pt").read_bytes()).hexdigest(),
                trained_on_teacher_actions=False)
    (args.out/"calibration.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
