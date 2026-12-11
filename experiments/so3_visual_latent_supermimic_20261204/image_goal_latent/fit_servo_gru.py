"""Initialize 64 channels of the visual GRU from chronological, sensor-only joint histories."""
import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from fit_recurrent_context import combine, pack_streams, recurrent_copy, verify_camera_features
from relative_motor import ProjectedGoalReadout, RelativeMotor, VisualMotorActor, frame, native_affine
from task_adapter import matrix_to_rot6d, quat_to_matrix
from transfer_policy import initialize
from in_hand_rotation_mjlab.world_model.policy import Actor


@torch.no_grad()
def streams(folder, digest, weight, bias, dev, test, base_encoder=None):
    groups=[[],[],[]]
    seen=set()
    reference=recurrent_copy(base_encoder.memory) if base_encoder is not None else None
    for path in sorted(folder.glob("motor_context_*.pt")):
        shard=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
        if shard["policy_sha256"]!=digest:
            raise ValueError(f"Unexpected source policy in {path}")
        seed=shard["seed"]
        seen.add(seed)
        d=shard["data"]
        current=quat_to_matrix(d["current_relative"])
        packet=d["packets"]
        valid=packet[:,-2:-1]
        lag=torch.where(valid[:,:,None]>.5,current @ frame(packet[:,-8:-2]).mT,torch.eye(3))
        optic=torch.cat((F.linear(packet,weight[:,420:453]),matrix_to_rot6d(current),
                         matrix_to_rot6d(lag),valid),1)
        group=pack_streams(d,dict(sensor=torch.cat((d["visual"],d["public_proprio"]),1),
            native_joint=F.linear(d["proprio"],weight[:,:420],bias),optical=optic,old=d["latent"],
            goal=d["goal_feature"],correction=matrix_to_rot6d(quat_to_matrix(d["goal_relative"])@current.mT)))
        if reference is not None:
            group["old"]=torch.cat([reference(x)[0] for x in group["sensor"].split(24)])
        groups[2 if seed in test else int(seed==dev)].append(group)
    if dev in test or not (test|{dev}) <= seen or not all(groups):
        raise ValueError("Expected disjoint training, development and test trajectories")
    return tuple(combine(g) for g in groups)


@torch.no_grad()
def embed_servo(cell,servo,center,scale):
    # Fold physical input standardization into the GRU affine. All 256 output channels
    # are produced by the same GRUCell from one visual + proprioceptive observation.
    width=servo.hidden_size
    start=cell.hidden_size-width
    for gate in range(3):
        visual=slice(gate*256,gate*256+start)
        physical=slice(gate*256+start,(gate+1)*256)
        rows=slice(gate*width,(gate+1)*width)
        weight=servo.weight_ih_l0[rows]/scale
        cell.weight_hh[visual,start:].zero_()
        cell.weight_ih[physical,:192].zero_()
        cell.weight_ih[physical,192:].copy_(weight)
        cell.bias_ih[physical].copy_(servo.bias_ih_l0[rows]-weight@center)
        cell.weight_hh[physical,:start].zero_()
        cell.weight_hh[physical,start:].copy_(servo.weight_hh_l0[rows])
        cell.bias_hh[physical].copy_(servo.bias_hh_l0[rows])


def ridge(x,y,reg):
    mean,center=x.mean(0),y.mean(0)
    scale=x.std(0).clamp_min(.01)
    normalized=((x-mean)/scale).double()
    coef=torch.linalg.solve(normalized.T@normalized+reg*len(x)*torch.eye(x.size(1)),
                            normalized.T@(y-center).double()).float()/scale[:,None]
    return coef.T,center-mean@coef


@torch.no_grad()
def compress_visual(cell,train,servo_width):
    from calibrate_reset_anchor import install_anchor
    # Separate instantaneous camera information from a reference that stays fixed for the grasp.
    current_width=256-servo_width-17
    visible=train["old"][train["valid"]][::3,:192]
    image=train["sensor"][train["valid"]][::3,:192]
    def coordinates(source,width):
        mean=source.mean(0)
        values,axes=torch.linalg.eigh(torch.cov(source.T))
        return .16*((source-mean)@axes[:,-width:])/values[-width:].clamp_min(1e-5).sqrt()
    weight,bias=ridge(image,coordinates(visible,current_width),.001)
    for param in cell.parameters():
        param.zero_()
    cell.weight_ih[512:512+current_width,:192].copy_(weight)
    cell.bias_ih[512:512+current_width].copy_(bias)
    cell.bias_ih[256:256+current_width].fill_(-6.)
    reset=train["old"][:,0,:192]
    weight,bias=ridge(train["sensor"][:,0],coordinates(reset,16),.02)
    indices=torch.arange(current_width,current_width+17)
    install_anchor(cell,indices,weight,bias)
    return current_width,indices


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("contexts","fit","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    ap.add_argument("--development-seed",type=int,required=True)
    ap.add_argument("--test-seeds",type=int,nargs="+",required=True)
    ap.add_argument("--epochs",type=int,default=80)
    ap.add_argument("--additional-context",type=Path)
    ap.add_argument("--additional-policy",type=Path)
    ap.add_argument("--additional-development-seed",type=int)
    ap.add_argument("--additional-test-seeds",type=int,nargs="+")
    ap.add_argument("--nonlinear-servo",action="store_true")
    ap.add_argument("--servo-width",choices=(64,128),type=int,default=64,
                    help="128 dedicates 111 coordinates to current vision and 17 to first-frame memory.")
    args=ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(7804)
    meta=json.loads((args.fit/"calibration.json").read_text())
    payload=torch.load(meta["source_models"],map_location="cpu",weights_only=True)
    policy=initialize(Path(payload["vision_source"])).eval().requires_grad_(False)
    policy.encoder.load_state_dict(payload["encoder"])
    policy.actor.load_state_dict(payload["actor"])
    native=Actor.from_checkpoint(torch.load(meta["native"],map_location="cpu",weights_only=True)).eval()
    train,dev,test=streams(args.contexts,meta["policy_sha256"],*native_affine(native),
                           args.development_seed,set(args.test_seeds))
    extra=(args.additional_context,args.additional_policy,args.additional_development_seed,args.additional_test_seeds)
    if any(x is not None for x in extra):
        if not all(x is not None for x in extra):
            ap.error("Additional public trajectories need their source policy and disjoint seed splits")
        first_seeds=set(json.loads((args.contexts/"report.json").read_text())["seeds"])
        extra_seeds=set(json.loads((args.additional_context/"report.json").read_text())["seeds"])
        if first_seeds & extra_seeds:
            raise ValueError("Additional on-policy trajectories must use independent seeds")
        digest=verify_camera_features(policy.encoder,args.additional_context,args.additional_policy)
        more=streams(args.additional_context,digest,
                     *native_affine(native),args.additional_development_seed,set(args.additional_test_seeds),policy.encoder)
        train,dev,test=(combine([a,b]) for a,b in zip((train,dev,test),more))
    servo=nn.GRU(63,args.servo_width,batch_first=True)
    readout=nn.Linear(args.servo_width,512)
    residual=None
    if args.nonlinear_servo:
        residual=nn.Sequential(nn.Linear(args.servo_width,192),nn.SiLU(),nn.Linear(192,512))
        nn.init.zeros_(residual[-1].weight)
        nn.init.zeros_(residual[-1].bias)
    physical=train["sensor"][train["valid"]][:,-63:]
    c,s=physical.mean(0),physical.std(0).clamp_min(.01)
    target=train["native_joint"][train["valid"]]
    yc,ys=target.mean(0),target.std(0).clamp_min(.025)
    # Balance errors along populated independent directions of the joint trajectory.
    norm=(target-yc)/ys
    vals,axes=torch.linalg.eigh(norm.T@norm/len(norm))
    proj=axes[:,-48:]/vals[-48:].clamp_min(.08).sqrt()
    params=[*servo.parameters(),*readout.parameters()]
    if residual is not None:
        params.extend(residual.parameters())
    opt=torch.optim.AdamW(params,lr=.002)
    def prediction(batch,ids):
        x=(batch["sensor"][ids,:,-63:]-c)/s
        mask=batch["valid"][ids]
        z=servo(x)[0][mask]
        y=readout(z)
        if residual is not None:
            y=y+residual(z)
        return y,batch["native_joint"][ids][mask]
    @torch.no_grad()
    def check(batch):
        sums=0.
        for ids in torch.arange(len(batch["valid"])).split(32):
            y,truth=prediction(batch,ids)
            sums+=float((y*ys+yc-truth).square().mean(1).sum())
        return (sums/int(batch["valid"].sum()))**.5
    best=float("inf")
    history=[]
    for epoch in range(args.epochs):
        if epoch in (40,65):
            for group in opt.param_groups:
                group["lr"]*=.4
        for ids in torch.randperm(len(train["valid"])).split(32):
            y,truth=prediction(train,ids)
            err=y-(truth-yc)/ys
            loss=err.square().mean()+.2*(err@proj).square().mean()
            if residual is not None:
                keep=train["valid"][ids]
                early=torch.arange(keep.size(1)).expand_as(keep)[keep]<16
                loss=loss+.4*err[early].square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params,3.,error_if_nonfinite=True)
            opt.step()
        dev_rmse=check(dev)
        history.append(dev_rmse)
        if dev_rmse<best:
            best=dev_rmse
            chosen=copy.deepcopy((servo.state_dict(),readout.state_dict(),residual.state_dict() if residual else None))
        if (epoch+1)%10==0:
            print(epoch+1,dev_rmse,flush=True)
    servo.load_state_dict(chosen[0])
    readout.load_state_dict(chosen[1])
    if residual is not None:
        residual.load_state_dict(chosen[2])
    with torch.no_grad():
        start=256-args.servo_width
        current_width=None
        world=payload["world"].copy()
        if args.servo_width!=64:
            current_width,anchors=compress_visual(policy.encoder.memory,train,args.servo_width)
            mask=torch.ones(256)
            mask[anchors]=0.
            world["evolving"]=mask
        embed_servo(policy.encoder.memory,servo,c,s)
        joint_rnn=recurrent_copy(policy.encoder.memory)
        def encode(batch):
            return torch.cat([joint_rnn(batch["sensor"][i])[0][batch["valid"][i]]
                             for i in torch.arange(len(batch["valid"])).split(24)])
        z=encode(train)
        old=train["old"][train["valid"]]
        if current_width is not None:
            comp=ProjectedGoalReadout(policy.actor.comparator,current_width)
            proj,bias=ridge(z[:,:current_width],old[:,:192],.001)
            comp.projection.weight.copy_(proj)
            comp.projection.bias.copy_(bias)
            policy.actor.comparator=comp
            policy.encoder.retained_visual_width=current_width
        w,b=ridge(z,train["optical"][train["valid"]],.004)
        w[:512,start:]+=ys[:,None]*readout.weight
        b[:512]+=yc+ys*readout.bias
        model=RelativeMotor(native)
        model.linear.weight.copy_(w)
        model.linear.bias.copy_(b)
        if residual is not None:
            model.residual[0].weight.zero_()
            model.residual[0].weight[:,start:].copy_(residual[0].weight)
            model.residual[0].bias.copy_(residual[0].bias)
            model.residual[-1].weight[:512].copy_(ys[:,None]*residual[-1].weight)
            model.residual[-1].bias[:512].copy_(ys*residual[-1].bias)
        # Re-express the original action head's first affine in the new GRU coordinates.
        map_w,map_b=ridge(z,old,.002)
        base=policy.actor.state[0]
        base.bias.add_(base.weight@map_b)
        base.weight.copy_(base.weight@map_w)
        def motor_error(batch):
            z=encode(batch)
            valid=batch["valid"]
            optic=batch["optical"][valid]
            true=model.motor(batch["native_joint"][valid]+optic[:,:512],optic[:,-13:-7],
                 optic[:,-7:-1],optic[:,-1:],batch["correction"][valid]).tanh()
            est=model(z,policy.actor.comparator(z,batch["goal"][valid])).tanh()
            return float((est-true).square().mean().sqrt())
        report=dict(train_frames=int(train["valid"].sum()),development_seed=args.development_seed,
                    test_seeds=args.test_seeds,test_frames=int(test["valid"].sum()),
                    best_epoch=history.index(best)+1,dev_joint_context_rmse=best,
                    test_joint_context_rmse=check(test),test_action_rmse=motor_error(test),history=history,
                    source_policy_sha256=meta["policy_sha256"],trained_on_teacher_actions=False,
                    nonlinear_servo=args.nonlinear_servo,servo_width=args.servo_width,
                    projected_visual_width=current_width,additional_development_seed=args.additional_development_seed,
                    additional_test_seeds=args.additional_test_seeds)
        args.out.mkdir(parents=True,exist_ok=False)
        for fraction in (.65,1.):
            candidate=copy.deepcopy(policy)
            candidate.actor=VisualMotorActor(candidate.actor,copy.deepcopy(model),fraction)
            stem=f"servo_gru_{round(100*fraction):03d}"
            torch.jit.script(candidate.eval()).save(str(args.out/(stem+".ts")))
            torch.save(dict(payload,actor=candidate.actor.state_dict(),encoder=candidate.encoder.state_dict(),
                            goal_head=candidate.actor.comparator.state_dict(),world=world,
                            projected_visual_width=current_width,relative_motor_mix=fraction),args.out/(stem+".pt"))
        (args.out/"calibration.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print({k:v for k,v in report.items() if k!="history"},flush=True)


if __name__=="__main__":
    main()
