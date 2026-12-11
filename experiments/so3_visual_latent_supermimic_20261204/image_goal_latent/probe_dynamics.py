"""Evaluate two local action alternatives from a matched reset, with physical and visual ground truth."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from deploy import ImageGoalPolicy
from evaluate import digests
from collect_forks import branch_fingerprint, context_full, matching_worlds
from learning import LatentWorld, RelativeGoalHead, pack_image, unpack_image
from task_adapter import matrix_to_quat, rot6d_to_matrix
from train import Interaction, build_arg_parser, geodesic_error, record, read_d405_rgbd_4ch
from so3_task import quat_conj, quat_mul


@torch.no_grad()
def arm(args, cfg, policy, world, head, seed, sign, reference=None):
    torch.manual_seed(seed)
    cfg.seed = seed
    with ExitStack() as stack:
        stack.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream("cuda:0"))))
        sim = Interaction(cfg,args.out/f"{seed}_{sign}",stack,policy,None)
        dev=sim.device
        image=pack_image(read_d405_rgbd_4ch(sim.env,sim.layout,sim.camera,out_hw=(96,128)))
        prop=torch.cat((sim.robot.data.joint_pos_biased[:,sim.jids],sim.robot.data.joint_vel[:,sim.jids],sim.previous),-1)
        z=policy.encoder(unpack_image(image),prop,sim.hidden)
        gf=policy.encode_goal(unpack_image(sim.goal_image))
        qg=sim.relative_goal.clone()
        opposite=quat_conj(qg)
        other=sim.render_goal(torch.arange(cfg.envs,device=dev),quat_mul(opposite,sim.initial_q))
        opposite_gf=policy.encode_goal(unpack_image(other))
        pred_q=matrix_to_quat(rot6d_to_matrix(head(z,gf)))
        other_q=matrix_to_quat(rot6d_to_matrix(head(z,opposite_gf)))
        q0=torch.zeros_like(qg)
        q0[:,0]=1
        if reference is None:
            base=policy.actor(z,gf)[0]
        else:
            # Both interventions start at the identical encoded state and act around the identical command.
            z=torch.from_numpy(reference["latent"]).to(dev)
            base=torch.from_numpy(reference["base"]).to(dev)
        rng=torch.Generator(device=dev).manual_seed(seed+202)
        delta=torch.randn(base.shape,generator=rng,device=dev)*.30
        null=torch.arange(cfg.envs,device=dev)%8==0
        delta[null]=0.
        action=(base+sign*delta).clamp(-1,1)
        fingerprint=branch_fingerprint(sim.env,sim.layout,sim.objects,context_full(sim.env)[0])
        data=dict(start=sim.raw.clone(),image=image,prop=prop,base=base,latent=z,action=action,object=sim.objects.obj_idx.clone(),
                  goal=sim.goal_q.clone(),null=null,initial_err=geodesic_error(q0,qg).rad2deg(),
                  vision_err=.5*(geodesic_error(pred_q,qg)+geodesic_error(other_q,opposite)).rad2deg(),
                  wrong_vision_err=.5*(geodesic_error(pred_q,opposite)+geodesic_error(other_q,qg)).rad2deg())
        alive=torch.ones(cfg.envs,dtype=torch.bool,device=dev)
        for t in range(1,9):
            z=world.step(z,action)
            sim.rec.clear()
            _,_,done,_=sim.vec.step(action)
            alive &= ~done.flatten().bool()
            if t in (4,8):
                predicted=matrix_to_quat(rot6d_to_matrix(world.decode(z)[0][:,-6:]))
                physical=record.read_state(sim.env,sim.layout)[:,66:70]
                data[f"alive{t}"]=alive.clone()
                data[f"true{t}"]=geodesic_error(physical,sim.goal_q).rad2deg()
                data[f"model{t}"]=geodesic_error(predicted,qg).rad2deg()
        if sign == 1:
            torch.save(dict(current=image.cpu(),goal=sim.goal_image.cpu(),opposite=other.cpu(),target=qg.cpu(),
                            prop=prop.cpu(),object=data["object"].cpu()),args.out/f"sensors_{seed}.pt")
        data["image"]=np.array(digests(image))
        data["goal_images"]=np.array([digests(sim.goal_image),digests(other)]).T
        return {k:v.cpu().numpy() if torch.is_tensor(v) else v for k,v in data.items()},fingerprint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--envs",type=int,default=144)
    p.add_argument("--seeds",type=int,nargs="+",default=[99501,99502])
    args=p.parse_args()
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Expose one GPU")
    torch.cuda.set_device(0)
    wp.set_device("cuda:0")
    weights=torch.load(args.models,map_location="cuda:0",weights_only=True)
    if weights.get("vision_source"):
        from transfer_policy import initialize
        from relative_motor import restore_motor
        policy=initialize(Path(weights["vision_source"])).cuda().eval()
        restore_motor(policy,weights)
        policy=policy.cuda().eval()
    else:
        policy=ImageGoalPolicy().cuda().eval()
        policy.actor.load_state_dict(weights["actor"])
    policy.encoder.load_state_dict(weights["encoder"])
    head=policy.actor.comparator if weights.get("vision_source") else RelativeGoalHead().cuda().eval()
    head.load_state_dict(weights["goal_head"])
    world=LatentWorld(weights.get("contact_conditioned",False)).cuda().eval()
    world.load_state_dict(weights["world"])
    cfg=build_arg_parser().parse_args([])
    cfg.envs,cfg.img_height,cfg.img_width,cfg.episode_seconds=args.envs,96,128,6.
    args.out.mkdir(parents=True,exist_ok=False)
    groups=[]
    match_counts=[]
    for seed in args.seeds:
        a,fp_a=arm(args,cfg,policy,world,head,seed,1)
        b,fp_b=arm(args,cfg,policy,world,head,seed,-1,reference=a)
        for k in ("start","prop","goal","object"):
            np.testing.assert_allclose(a[k],b[k],atol=1e-5,rtol=0)
        np.testing.assert_array_equal(a["action"][a["null"]],b["action"][a["null"]])
        physical,_=matching_worlds(fp_a,fp_b)
        optical=(a["image"]==b["image"]) & (a["goal_images"]==b["goal_images"]).all(1)
        matched=physical.numpy() & optical
        match_counts.append(dict(seed=seed, physical=int(physical.sum()), optical=int(optical.sum()), used=int(matched.sum())))
        if not matched.any():
            raise ValueError("No matched physical and optical starts")
        row={k:a[k] for k in ("vision_err","wrong_vision_err","initial_err","null","object")}
        row["seed"]=np.full(args.envs,seed)
        for t in (4,8):
            row[f"live{t}"]=a[f"alive{t}"] & b[f"alive{t}"]
            for field in ("true","model"):
                row[f"{field}{t}"]=b[f"{field}{t}"]-a[f"{field}{t}"]
        groups.append({k:v[matched] for k,v in row.items()})
    data={k:np.concatenate([row[k] for row in groups]) for k in groups[0]}
    np.savez_compressed(args.out/"trials.npz",**data)
    report=dict(attempted=args.envs*len(args.seeds), match_counts=match_counts, starts=len(data["seed"]),goal_error_identity_deg=float(data["initial_err"].mean()),
                goal_readout_error_deg=float(data["vision_err"].mean()),opposite_scored_error_deg=float(data["wrong_vision_err"].mean()),
                correct_image_closer_fraction=float((data["vision_err"]<data["wrong_vision_err"]).mean()))
    for t in (4,8):
        true,pred=data[f"true{t}"],data[f"model{t}"]
        null=data["null"] & data[f"live{t}"]
        eligible=~data["null"] & data[f"live{t}"]
        meaningful=eligible & (np.abs(true)>.5)
        actual=np.sign(pred[eligible])*true[eligible]/2
        seeds=data["seed"][eligible]
        rng=np.random.default_rng(9184)
        boot=sum(rng.choice(actual[seeds==s],(5000,(seeds==s).sum())).sum(1) for s in np.unique(seeds))/len(actual)
        report[f"step_{t}"]=dict(eligible=int(eligible.sum()),informative=int(meaningful.sum()),
                                correct=int(((true*pred>0)&meaningful).sum()),max_null_repeat_gap=float(np.max(abs(true[null]))),
                                gain_vs_random_deg=float(actual.mean()),gain_ci95_deg=np.quantile(boot,[.025,.975]).tolist(),
                                achievable_gain_deg=float(np.abs(true[eligible]).mean()/2))
    (args.out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
