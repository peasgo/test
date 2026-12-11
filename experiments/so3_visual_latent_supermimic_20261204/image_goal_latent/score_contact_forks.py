"""Score latent dynamics on untouched, paired contact interventions without rerunning the simulator."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from learning import LatentWorld, unpack_image
from fork_loss import branch_actions, encode_fork
from task_adapter import geodesic_error, matrix_to_quat, quat_to_matrix, rot6d_to_matrix
from so3_task import quat_conj, quat_mul, axis_angle_quat
from transfer_policy import initialize


def grasp_bootstrap(gain, seeds, streams, rng):
    total = np.zeros(3000)
    count = np.zeros(3000)
    for seed in np.unique(seeds):
        keep = seeds == seed
        _, group = np.unique(streams[keep], return_inverse=True)
        summed = np.bincount(group, weights=gain[keep])
        sizes = np.bincount(group)
        draws = rng.integers(len(summed), size=(len(total), len(summed)))
        total += summed[draws].sum(1)
        count += sizes[draws].sum(1)
    return np.quantile(total / count, [.025, .975]).tolist()


@torch.inference_mode()
def predict(encoder, world, data, h, omega_mix=0., dt=.05):
    n, frames = data["image"].shape[:2]
    views = torch.cat([encoder.encode_image(unpack_image(chunk))
                       for chunk in data["image"].flatten(0, 1).split(64)]).reshape(n, frames, -1)
    z = views.new_zeros(n,encoder.memory.hidden_size)
    for feature, proprio in zip(views.unbind(1),data["prop"].unbind(1)):
        z = encoder.fuse(feature,proprio,z)
    initial = world.decode(z)[0]
    start = rot6d_to_matrix(initial[:,-6:])
    previous_omega = initial[:,48:51].repeat_interleave(2,0)
    integrated = z.new_zeros(n*2,4)
    integrated[:,0] = 1.
    state = z.repeat_interleave(2,0)
    actions = branch_actions(data["action"],data["target"].size(2)).flatten(0,1)
    sampled = {}
    for t in range(1,max(h)+1):
        state=world.step(state,actions[:,t-1])
        if omega_mix or t in h:
            decoded=world.decode(state)[0]
        if omega_mix:
            omega=decoded[:,48:51]
            turn=.5*dt*(previous_omega+omega)
            integrated=quat_mul(axis_angle_quat(turn,turn.norm(dim=-1)),integrated)
            previous_omega=omega
        if t in h:
            rot=rot6d_to_matrix(decoded[:,-6:]).reshape(n,2,3,3) @ start[:,None].mT
            if omega_mix:
                absolute=matrix_to_quat(rot)
                velocity=integrated.reshape(n,2,4)
                velocity=torch.where((absolute*velocity).sum(-1,keepdim=True)<0,-velocity,velocity)
                rot=quat_to_matrix(torch.nn.functional.normalize(torch.lerp(absolute,velocity,omega_mix),dim=-1))
            sampled[t]=rot
    return sampled


def error_gap(rotation, goals):
    # Axes are start, candidate action, scoring goal. Positive favors the first candidate.
    q=matrix_to_quat(rotation).unsqueeze(2)
    errs=geodesic_error(q,goals[:,None]).rad2deg()
    return errs[:,1] - errs[:,0]


def local_action_slopes(encoder, world, data, horizons, goals):
    """Slope at the midpoint action sequence toward the positive intervention for each scoring goal."""
    with torch.no_grad():
        state = encode_fork(encoder,data)
        start = rot6d_to_matrix(world.decode(state)[0][:,-6:])
        actions = branch_actions(data["action"],data["target"].size(2))
        midpoint = actions.mean(1)
        direction = (actions[:,0] - actions[:,1]) * .5
    mixture = midpoint.new_zeros(len(state),requires_grad=True)
    scores = {}
    for step in range(1,max(horizons)+1):
        action = midpoint[:,step-1] + mixture[:,None] * direction[:,step-1]
        state = world.step(state,action)
        if step in horizons:
            rotation = rot6d_to_matrix(world.decode(state)[0][:,-6:]) @ start.mT
            predicted = matrix_to_quat(rotation)[:,None]
            progress = -geodesic_error(predicted,goals).rad2deg()
            scores[step] = torch.stack([torch.autograd.grad(column.sum(),mixture,retain_graph=True)[0]
                                        for column in progress.unbind(1)],1).detach()
    return scores


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models",type=Path,required=True)
    ap.add_argument("--forks",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--threads",type=int,default=2)
    ap.add_argument("--device",default="cpu",help="Device for encoding and latent rollouts.")
    ap.add_argument("--horizons",type=int,nargs="+",default=[4,8,16])
    ap.add_argument("--per-start",type=Path,help="Save matching start IDs and measured/predicted action differences in an NPZ.")
    ap.add_argument("--omega-mix",type=float,default=0.)
    ap.add_argument("--local-gradient",action="store_true",
                    help="Rank the measured action pair by the backpropagated rotation gradient at its midpoint.")
    ap.add_argument("--choice-horizon",type=int,
                    help="Use at most this many imagined steps when choosing actions, then score their later physical outcome.")
    args=ap.parse_args()
    horizons=sorted(set(args.horizons))
    if min(horizons)<1 or (args.choice_horizon is not None and args.choice_horizon not in horizons):
        ap.error("Use positive horizons and include the action-choice horizon among them")
    if not 0. <= args.omega_mix <= 1.:
        ap.error("Angular velocity blend must be in [0,1]")
    if args.local_gradient and args.omega_mix:
        ap.error("The local gradient scores the shared decoder rotation directly")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    ck=torch.load(args.models,map_location="cpu",weights_only=True)
    policy=initialize(Path(ck["vision_source"]), latent_dim=ck["encoder"]["memory.weight_hh"].size(1)).eval()
    policy.encoder.load_state_dict(ck["encoder"])
    policy.encoder.to(device)
    world=LatentWorld.from_weights(ck["world"]).to(device).eval()
    world.requires_grad_(False)
    records={h:[] for h in horizons}
    for path in sorted(args.forks.glob("forks_*.pt")):
        shard=torch.load(path,weights_only=True,map_location="cpu",mmap=True)
        batch=shard["batch"]
        if max(horizons)>batch["target"].size(2):
            raise ValueError(f"Requested horizon exceeds the measured action sequence in {path}")
        for i in range(0,len(batch["image"]),10):
            data={key: batch[key][i:i+10].to(device)
                  for key in ("image", "prop", "state", "physical_goal", "action", "target", "valid", "drop")}
            initial=rot6d_to_matrix(data["state"][:,-6:])[:,None]
            q=data["physical_goal"]
            goal=matrix_to_quat(quat_to_matrix(torch.stack((q,quat_conj(q)),1)) @ initial.mT)
            if args.local_gradient:
                ranking=local_action_slopes(policy.encoder,world,data,horizons,goal)
            else:
                predicted=predict(policy.encoder,world,data,horizons,args.omega_mix)
                ranking={h:error_gap(values,goal) for h,values in predicted.items()}
            for h in horizons:
                ok=(data["valid"][:,:,h-1] & ~data["drop"][:,:,h-1]).all(1)
                actual=rot6d_to_matrix(data["target"][:,:,h-1,-6:]) @ initial.mT
                measured=error_gap(actual,goal)[ok]
                forecast=ranking[min(h,args.choice_horizon or h)][ok]
                if len(measured):
                    index = i + ok.nonzero().cpu()
                    ids=torch.cat((torch.full_like(index,shard["meta"]["seed"]),index),1)
                    stream = batch["snapshot_stream"][index[:, 0]] if "snapshot_stream" in batch else index[:, 0]
                    records[h].append((ids.numpy(), measured.cpu().numpy(), forecast.cpu().numpy(), stream.numpy()))
    report={"checkpoint":str(args.models.resolve()),"forks":str(args.forks.resolve()),
            "omega_mix":args.omega_mix,"local_gradient":args.local_gradient,
            "choice_horizon":args.choice_horizon,"horizons":{}}
    rng=np.random.default_rng(7131)
    per_start={}
    for h,chunks in records.items():
        if not chunks:
            raise ValueError(f"No valid action pairs at horizon {h} in {args.forks}")
        ids, actual, forecast, streams = (np.concatenate(parts) for parts in zip(*chunks))
        seeds=ids[:,0]
        if args.per_start:
            per_start[f"ids_{h}"]=ids
            per_start[f"measured_{h}"]=actual
            per_start[f"predicted_{h}"]=forecast
            per_start[f"stream_{h}"]=streams
        useful=np.abs(actual)>.5
        gain=(np.sign(forecast)*actual/2).mean(1)
        report["horizons"][h]=dict(starts=len(ids),informative=int(useful.sum()),
            correct=int(((forecast*actual>0)&useful).sum()),gain_deg=float(gain.mean()),
            grasps=len(np.unique(np.column_stack((seeds, streams)), axis=0)),
            ci95=grasp_bootstrap(gain,seeds,streams,rng),possible_deg=float(np.abs(actual).mean()/2))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.per_start:
        args.per_start.parent.mkdir(parents=True,exist_ok=True)
        with args.per_start.open("wb") as file:
            np.savez_compressed(file,**per_start)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
