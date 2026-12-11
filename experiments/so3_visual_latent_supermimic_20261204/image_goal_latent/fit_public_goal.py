"""Stage 2 calibration of the visual goal readout using the acting policy's own sensor traces."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from relative_motor import restore_motor
from task_adapter import geodesic_error,matrix_to_quat,matrix_to_rot6d,quat_to_matrix,rot6d_to_matrix
from transfer_policy import configure_direct_actor, initialize


def read_traces(directory, digest, validation):
    splits=[[],[]]
    found=set()
    for path in sorted(directory.glob("optical_*.pt")):
        record=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
        if record["policy_sha256"]!=digest:
            raise ValueError(f"Trace for a different policy at {path}")
        found.add(record["seed"])
        splits[record["seed"] in validation].append(record["data"])
    if not validation <= found or not all(splits):
        raise ValueError("Expected disjoint training and validation seeds")
    return [{key:torch.cat([shard[key] for shard in split]) for key in ("z","goal","correction")}
            for split in splits]


@torch.no_grad()
def branch_rows(policy, folders, include_reset_target=False, full_pulse_branches=False):
    from fork_loss import encode_fork, observed_branches
    from learning import unpack_image
    device=next(policy.encoder.parameters()).device
    for folder in folders:
        for path in sorted(folder.glob("forks_*.pt")):
            src=torch.load(path,map_location="cpu",mmap=True,weights_only=True)
            data=src["batch"]
            indices=torch.arange(len(data["state"]))
            if full_pulse_branches and "pulse_scale" in data:
                # Both pulse sizes have the same goal image and initial observation sequence.
                indices=indices[data["pulse_scale"]==1.]
            for ix in indices.split(8):
                if not len(ix):
                    continue
                rows={k:data[k][ix].to(device) for k in (
                    "image","prop","next_image","next_prop","observed_valid","goal_image","physical_goal","state","target")}
                z=encode_fork(policy.encoder,rows)
                feature=policy.encode_goal(unpack_image(rows["goal_image"]))
                goal=quat_to_matrix(rows["physical_goal"])
                def correction(q,state):
                    return matrix_to_rot6d(q @ rot6d_to_matrix(state[...,-6:]).mT)
                start=(data["perturbation"][ix]==0 if "perturbation" in data else torch.ones(len(ix),dtype=torch.bool)).to(device)
                if start.any():
                    yield src["meta"]["seed"],dict(z=z[start],goal=feature[start],
                                                   correction=correction(goal[start],rows["state"][start]))
                    if include_reset_target:
                        reset=policy.encoder(unpack_image(rows["image"][start,0]),rows["prop"][start,0],
                                             torch.zeros_like(z[start]))
                        yield src["meta"]["seed"],dict(z=reset,goal=feature[start],
                                                       correction=matrix_to_rot6d(goal[start]))
                observed=observed_branches(policy.encoder,z,rows)[:,:,3::4]
                sample,arm,tick=rows["observed_valid"][:,:,3::4].nonzero(as_tuple=True)
                if len(sample):
                    state=rows["target"][sample,arm,tick*4+3]
                    yield src["meta"]["seed"],dict(z=observed[sample,arm,tick],goal=feature[sample],
                                                   correction=correction(goal[sample],state))


def optical_splits(policy,folders,validation,probe_folders,include_reset_target=False,full_pulse_branches=False):
    groups=[[],[],[]]
    seeds=[set(),set(),set()]
    for probe,directories in ((False,folders),(True,probe_folders)):
        for seed,rows in branch_rows(policy,directories,include_reset_target,full_pulse_branches):
            split=2 if probe else int(seed in validation)
            groups[split].append(rows)
            seeds[split].add(seed)
    if seeds[1]!=validation or not seeds[0] or ((seeds[0]|seeds[1])&seeds[2]):
        raise ValueError("Optical fitting and evaluation require separate physical seed sets")
    tensors=[{k:torch.cat([row[k] for row in group]) for k in ("z","goal","correction")} if group else None
             for group in groups]
    return tensors,[sorted(s) for s in seeds]


def bins(rows):
    target=matrix_to_quat(rot6d_to_matrix(rows["correction"]))
    identity=torch.zeros_like(target)
    identity[:,0]=1
    degrees=geodesic_error(target,identity).rad2deg()
    return torch.bucketize(degrees,degrees.new_tensor([14.32394,30.,60.]))


@torch.inference_mode()
def assess(head,rows,groups):
    errors=[]
    near=[]
    for ix in torch.arange(len(groups),device=groups.device).split(256):
        got=head(rows["z"][ix],rows["goal"][ix])
        truth=rows["correction"][ix]
        predicted=matrix_to_quat(rot6d_to_matrix(got))
        errors.append(geodesic_error(predicted,matrix_to_quat(rot6d_to_matrix(truth))).rad2deg())
        identity=torch.zeros_like(predicted)
        identity[:,0]=1.
        near.append(geodesic_error(predicted,identity) <= .25)
    errors=torch.cat(errors)
    by_angle=[]
    for k in groups.unique().tolist():
        e=errors[groups==k]
        by_angle.append(dict(bin=k,count=len(e),mean_deg=float(e.mean()),
                             within_tol=float((e<14.32394).float().mean())))
    within=torch.cat(near)
    reached=groups==0
    correct=int((within&reached).sum())
    return dict(mean_deg=float(errors.mean()),balanced_deg=sum(x["mean_deg"] for x in by_angle)/len(by_angle),
                by_angle=by_angle,perceived_near=int(within.sum()),measured_near=int(reached.sum()),
                correct_near=correct,near_precision=correct/max(1,int(within.sum())),
                near_recall=correct/max(1,int(reached.sum())))


def main():
    ap=argparse.ArgumentParser()
    for name in ("models","policy","out"):
        ap.add_argument("--"+name,required=True,type=Path)
    input_mode=ap.add_mutually_exclusive_group(required=True)
    input_mode.add_argument("--traces",type=Path)
    input_mode.add_argument("--branches",type=Path,nargs="+",help="Re-encode measured branch cameras using the supplied encoder.")
    ap.add_argument("--probe-branches",nargs="*",type=Path,default=[])
    ap.add_argument("--validation-seeds",type=int,nargs="+",required=True)
    ap.add_argument("--epochs",type=int,default=12)
    ap.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    ap.add_argument("--include-reset-target",action="store_true",
                    help="Also learn the goal rotation from the public episode-reset observation.")
    ap.add_argument("--full-pulse-branches",action="store_true",
                    help="Use only the full-amplitude trajectories in multi-amplitude datasets.")
    ap.add_argument("--proximity-weight",type=float,default=0.,
                    help="Supervise the visual estimate of the fixed goal tolerance using measured orientations.")
    args=ap.parse_args()
    if not 0<=args.proximity_weight<=1:
        ap.error("Proximity weight must be in [0,1]")
    if (args.include_reset_target or args.full_pulse_branches) and not args.branches:
        ap.error("Reset targets and amplitude selection require measured branch histories")
    if args.device=="cuda" and torch.cuda.device_count()!=1:
        ap.error("Expose exactly one physical GPU")
    torch.manual_seed(151900)
    torch.set_num_threads(4)
    saved=torch.load(args.models,map_location="cpu",weights_only=True)
    cfg=json.loads((args.models.parent/"settings.json").read_text())
    if not cfg.get("public_reward_anchors") or saved.get("relative_motor_mix") is not None:
        raise ValueError("Expected the independent visual BPTT checkpoint")
    policy=initialize(Path(saved["vision_source"]), latent_dim=saved["encoder"]["memory.weight_hh"].size(1)).eval()
    policy.encoder.load_state_dict(saved["encoder"])
    if saved.get("direct_latent_actor"):
        head=configure_direct_actor(policy,saved)
    else:
        restore_motor(policy,saved)
        head=policy.actor.comparator
    exported=torch.jit.load(str(args.policy),map_location="cpu")
    original=policy.state_dict()
    if original.keys()!=exported.state_dict().keys() or any(
            not torch.equal(original[k],v) for k,v in exported.state_dict().items()):
        raise ValueError("Sensor features must correspond to the supplied encoder and motor weights")
    digest=hashlib.sha256(args.policy.read_bytes()).hexdigest()
    policy.to(args.device)
    head.to(args.device)
    probe,split_seeds=None,None
    if args.branches:
        (train,valid,probe),split_seeds=optical_splits(
            policy,args.branches,set(args.validation_seeds),args.probe_branches,args.include_reset_target,
            args.full_pulse_branches)
    else:
        train,valid=read_traces(args.traces,digest,set(args.validation_seeds))
        train,valid=({key:tensor.to(args.device) for key,tensor in rows.items()} for rows in (train,valid))
    groups,dev=bins(train),bins(valid)
    head.requires_grad_(True)
    base=assess(head,valid,dev)
    base_probe=assess(head,probe,bins(probe)) if probe is not None else None
    best,best_state=base,copy.deepcopy(head.state_dict())
    history=[]
    opt=torch.optim.AdamW(head.parameters(),lr=2e-5)
    freq=torch.bincount(groups,minlength=4).float()
    # Half of the draws follow the physical occupancy; half balance distance to the shown goal.
    weight=.5/len(groups)+.5/(freq[groups]*int((freq>0).sum()))
    for _ in range(args.epochs):
        for ix in torch.multinomial(weight,len(groups),replacement=True).split(192):
            pred=head(train["z"][ix],train["goal"][ix])
            truth=train["correction"][ix]
            pred_q=matrix_to_quat(rot6d_to_matrix(pred))
            angle=geodesic_error(pred_q,matrix_to_quat(rot6d_to_matrix(truth)))
            loss=F.smooth_l1_loss(pred,truth,beta=.15)+F.smooth_l1_loss(angle,torch.zeros_like(angle),beta=.1)
            if args.proximity_weight:
                identity=torch.zeros_like(pred_q)
                identity[:,0]=1.
                predicted_angle=geodesic_error(pred_q,identity)
                near=F.binary_cross_entropy_with_logits((.25-predicted_angle)/.07,(groups[ix]==0).float(),reduction="none")
                # Recover the actual rollout frequency from the distance-balanced angular minibatch.
                loss=loss+args.proximity_weight*(near/(len(groups)*weight[ix])).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        result=assess(head,valid,dev)
        history.append(result)
        if result["balanced_deg"] < best["balanced_deg"]:
            best,best_state=result,copy.deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    probe_selected=assess(head,probe,bins(probe)) if probe is not None else None
    policy.cpu()
    head.cpu()
    saved.update(actor=policy.actor.state_dict(),goal_head=head.state_dict())
    args.out.mkdir(parents=True,exist_ok=False)
    torch.save(saved,args.out/"models.pt")
    torch.jit.script(policy.eval()).save(str(args.out/"policy.ts"))
    source=[str(p.resolve()) for p in args.branches] if args.branches else str(args.traces.resolve())
    cfg.update(out=str(args.out.resolve()),init_model=str(args.models.resolve()),goal_trace_source=source,
               proximity_weight=args.proximity_weight,include_reset_target=args.include_reset_target,
               full_pulse_branches=args.full_pulse_branches,goal_calibration_only=True)
    (args.out/"settings.json").write_text(json.dumps(cfg,indent=2,allow_nan=False)+"\n")
    report=dict(training_rows=len(groups),validation_rows=len(dev),validation_seeds=args.validation_seeds,
                source_policy_sha256=digest,baseline=base,best=best,history=history)
    if probe is not None:
        report.update(physical_seed_splits=split_seeds,probe_baseline=base_probe,
                      probe_selected=probe_selected)
    if saved.get("direct_latent_actor"):
        report["deployment_weights_identical"]=all(torch.equal(v,exported.state_dict()[k])
                                                  for k,v in policy.state_dict().items())
        if not report["deployment_weights_identical"]:
            raise RuntimeError("Training-only optical calibration changed the direct deployment")
    (args.out/"calibration.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(base,best)


if __name__=="__main__":
    main()
