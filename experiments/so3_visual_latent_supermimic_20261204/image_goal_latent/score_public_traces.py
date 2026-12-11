"""Score blind H20 rollouts on the selected policy's consecutively recorded actions."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from learning import LatentWorld
from task_adapter import geodesic_error, matrix_to_quat, rot6d_to_matrix


@torch.inference_mode()
def score(world, data):
    streams,ticks=data["stream"],data["tick"]
    count,steps=int(streams.max())+1,int(ticks.max())+1
    lookup=torch.full((count,steps+20),-1,dtype=torch.long)
    lookup[streams,ticks]=torch.arange(len(ticks))
    if int((lookup>=0).sum())!=len(ticks):
        raise ValueError("Duplicate records in a trajectory")
    live=(lookup[:,:steps]>=0)
    if (live[:,1:] & ~live[:,:-1]).any() or not live[:,0].all():
        raise ValueError("Discontinuous recorded stream")
    last=lookup[torch.arange(count),live.sum(1)-1]
    if not data["done"][last].all() or int(data["done"].sum())!=count:
        raise ValueError("Expected one complete physical episode per stream")
    starts=(ticks%20==0).nonzero().flatten()
    buckets={h:[] for h in (1,4,8,20)}
    latent_errors={h:torch.zeros(3,dtype=torch.float64) for h in buckets}
    hazard=torch.zeros(3,dtype=torch.float64)
    for chunk in starts.split(96):
        z=data["z"][chunk]
        initial_z=z
        s,t=streams[chunk],ticks[chunk]
        state,_=world.decode(z)
        real=data["state"][chunk]
        def rotation(x):
            return rot6d_to_matrix(x[...,-6:])
        initial,actual_start=rotation(state),rotation(real)
        for h in range(1,21):
            row=lookup[s,t+h-1]
            active=row>=0
            ix=row.clamp_min(0)
            z=world.step(z,data["action"][ix])
            predicted,logit=world.decode(z)
            dropped=data["drop"][ix]
            hazard+=torch.stack((active.sum(),dropped[active].sum(),logit[active].sigmoid().sum())).double()
            if h not in buckets:
                continue
            keep=active & ~dropped
            next_row=lookup[s,t+h]
            visible=keep & (next_row>=0)
            observed=data["z"][next_row[visible]]
            latent_errors[h]+=torch.stack((visible.sum(),(z[visible]-observed).square().mean(-1).sum(),
                                           (initial_z[visible]-observed).square().mean(-1).sum())).double()
            truth=data["target"][ix]
            got=matrix_to_quat(rotation(predicted)@initial.mT)
            turn=matrix_to_quat(rotation(truth)@actual_start.mT)
            rest=torch.zeros_like(turn)
            rest[:,0]=1
            forecast=(predicted[:,42:45]-state[:,42:45])
            motion=truth[:,42:45]-real[:,42:45]
            values=torch.stack((geodesic_error(got,turn).rad2deg(),geodesic_error(rest,turn).rad2deg(),
                                1000*(forecast-motion).norm(dim=-1),1000*motion.norm(dim=-1)),dim=-1)
            buckets[h].append(values[keep])
    return {h:torch.cat(rows) for h,rows in buckets.items()},hazard,latent_errors


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("models","policy","traces","out"):
        ap.add_argument("--"+key,required=True,type=Path)
    ap.add_argument("--seeds",type=int,nargs="+",required=True)
    args=ap.parse_args()
    torch.set_num_threads(2)
    saved=torch.load(args.models,map_location="cpu",weights_only=True)
    world=LatentWorld.from_weights(saved["world"]).eval()
    digest=hashlib.sha256(args.policy.read_bytes()).hexdigest()
    hazard=torch.zeros(3,dtype=torch.float64)
    all_rows={h:[] for h in (1,4,8,20)}
    latent_errors={h:torch.zeros(3,dtype=torch.float64) for h in all_rows}
    for seed in args.seeds:
        for sign in (1,-1):
            record=torch.load(args.traces/f"dynamics_{seed}_{sign}.pt",map_location="cpu",weights_only=True,mmap=True)
            if (record["policy_sha256"],record["seed"],record["sign"])!=(digest,seed,sign):
                raise ValueError("Unexpected policy or trace")
            rows,risk,errors=score(world,record["data"])
            hazard+=risk
            for h,x in rows.items():
                all_rows[h].append(x)
                latent_errors[h]+=errors[h]
    exposures,measured,expected=hazard.tolist()
    report=dict(policy_sha256=digest,seeds=args.seeds,exposures=int(exposures),
                measured_drops=int(measured),expected_drops=expected,horizons={})
    keys=("turn_error_deg","no_turn_error_deg","motion_error_mm","no_motion_error_mm")
    for h,chunks in all_rows.items():
        vals=torch.cat(chunks)
        observed,squared_error,squared_motion=latent_errors[h].tolist()
        report["horizons"][h]=dict(live=len(vals),observed_next=int(observed),
                                   latent_rms=(squared_error/observed)**.5 if observed else None,
                                   copy_latent_rms=(squared_motion/observed)**.5 if observed else None,
                                   **dict(zip(keys,vals.mean(0).tolist())))
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report)


if __name__=="__main__":
    main()
