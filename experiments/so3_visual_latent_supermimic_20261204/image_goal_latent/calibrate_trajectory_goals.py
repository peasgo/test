"""Calibrate the existing visual comparator on same-grasp opposite and measured near-goal views."""
import argparse
import copy
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from fit_recurrent_context import pack_streams, recurrent_copy, verify_camera_features
from relative_motor import ProjectedGoalReadout, restore_motor
from task_adapter import geodesic_error, matrix_to_quat, matrix_to_rot6d, quat_to_matrix, rot6d_to_matrix
from transfer_policy import initialize


class GoalMemoryCalibration(torch.nn.Module):
    """Fit the contribution of unused GRU channels while preserving the existing image comparison."""

    def __init__(self, head, training_states):
        super().__init__()
        if not isinstance(head, ProjectedGoalReadout):
            raise ValueError("GRU-memory calibration requires an existing visual goal projection")
        self.head = head.requires_grad_(False)
        self.width = head.projection.in_features
        extra = training_states[:, self.width:]
        if not extra.size(1):
            raise ValueError("The goal projection already reads the entire state")
        self.register_buffer("center", extra.mean(0))
        self.register_buffer("scale", extra.std(0, unbiased=False).clamp_min(.03))
        self.correction = torch.nn.Linear(extra.size(1), head.projection.out_features, bias=False).to(head.projection.weight)
        torch.nn.init.zeros_(self.correction.weight)

    def forward(self, z, goal):
        current = self.head.projection(z[..., :self.width])
        extra = (z[..., self.width:] - self.center) / self.scale
        return self.head.readout(current + self.correction(extra), goal)

    @torch.no_grad()
    def fold(self):
        previous = self.head.projection
        weights = self.correction.weight / self.scale
        merged = torch.nn.Linear(self.width + weights.size(1), previous.out_features).to(previous.weight)
        merged.weight.copy_(torch.cat((previous.weight, weights), dim=1))
        merged.bias.copy_(previous.bias - weights @ self.center)
        self.head.projection = merged
        return self.head


@torch.no_grad()
def dataset(policy,folders,source_policies,dev_seeds,test_seeds):
    groups=[[],[],[]]
    gru=recurrent_copy(policy.encoder.memory)
    found=set()
    for folder,source_path in zip(folders,source_policies,strict=True):
        digest=verify_camera_features(policy.encoder,folder,source_path)
        trials=json.loads((folder/"trials.json").read_text())
        matched={(r["seed"],r["env"]) for r in trials}
        seeds=sorted({r["seed"] for r in trials})
        for seed in seeds:
            found.add(seed)
            group=groups[2 if seed in test_seeds else int(seed in dev_seeds)]
            shards=[torch.load(folder/f"motor_context_{seed}_{s}.pt",map_location="cpu",weights_only=True,mmap=True)
                    for s in (1,-1)]
            for index,shard in enumerate(shards):
                if shard["policy_sha256"]!=digest:
                    raise ValueError("Unexpected policy digest in trajectory")
                data=shard["data"]
                sensor=pack_streams(data,dict(x=torch.cat((data["visual"],data["public_proprio"]),1)))["x"]
                z=torch.cat([gru(part)[0] for part in sensor.split(16)])
                valid=torch.tensor([(seed,i) in matched for i in range(len(z))])
                lane,tick=data["stream"],data["tick"]
                # Keep temporally distinct views with extra sampling around reset.
                keep=valid[lane]&((tick<3)|(tick%4==0))
                lane,tick=lane[keep],tick[keep]
                current=quat_to_matrix(data["current_relative"][keep])
                for target in (shard,shards[1-index]):
                    ref=target["data"]
                    first=ref["tick"]==0
                    order=ref["stream"][first].argsort()
                    goal=ref["goal_feature"][first][order][lane]
                    rotation=quat_to_matrix(ref["goal_relative"][first][order][lane]) @ current.mT
                    group.append((z[lane,tick],goal,matrix_to_rot6d(rotation),tick))
                if "calibrated_goals" in shard:
                    extra=shard["calibrated_goals"]
                    keep=valid[extra["stream"]]
                    lane,tick=extra["stream"][keep],extra["tick"][keep]
                    group.append((z[lane,tick],extra["goal_feature"][keep],extra["correction"][keep],tick))
    if not (dev_seeds|test_seeds)<=found or dev_seeds & test_seeds or not all(groups):
        raise ValueError("Use present, disjoint training, development and test seeds")
    return [tuple(map(torch.cat,zip(*parts))) for parts in groups]


def magnitude(q):
    return 2*torch.atan2(q[:,1:].norm(dim=-1),q[:,0].abs())


@torch.no_grad()
def measure(head,data):
    z,g,y,tick=data
    true=matrix_to_quat(rot6d_to_matrix(y))
    pred=torch.cat([matrix_to_quat(rot6d_to_matrix(head(z[i],g[i]))) for i in torch.arange(len(z)).split(512)])
    angle=geodesic_error(true,pred).rad2deg()
    a,b=magnitude(true),magnitude(pred)
    reset=(tick==0)&(a>=torch.deg2rad(a.new_tensor(25.)))&(a<=torch.deg2rad(a.new_tensor(55.)))
    near=a<=.25
    return dict(count=len(y),mean_deg=float(angle.mean()),p90_deg=float(angle.quantile(.9)),
                reset_25_55_deg=float(angle[reset].mean()),near_count=int(near.sum()),
                near_mean_deg=float(angle[near].mean()),within_14_deg=float((angle<=14.324).float().mean()),
                angle_magnitude_mae_deg=float((a-b).abs().rad2deg().mean()))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("models","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    for key in ("contexts","source-policies"):
        ap.add_argument("--"+key,type=Path,nargs="+",required=True)
    for key in ("development-seeds","test-seeds"):
        ap.add_argument("--"+key,type=int,nargs="+",required=True)
    ap.add_argument("--epochs",type=int,default=24)
    ap.add_argument("--add-gru-memory",action="store_true",
                    help="Freeze the calibrated vision readout and fit only the contribution from unused GRU channels.")
    args=ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(72643)
    ck=torch.load(args.models,map_location="cpu",weights_only=True)
    policy=initialize(Path(ck["vision_source"])).eval()
    policy.encoder.load_state_dict(ck["encoder"])
    restore_motor(policy,ck)
    train,dev,test=dataset(policy,args.contexts,args.source_policies,set(args.development_seeds),set(args.test_seeds))
    z,g,y,tick=train
    head=(GoalMemoryCalibration(policy.actor.comparator,z) if args.add_gru_memory
          else policy.actor.comparator.requires_grad_(True))
    yq=matrix_to_quat(rot6d_to_matrix(y))
    near=(magnitude(yq)<.36).nonzero().flatten()
    early=(tick<3).nonzero().flatten()
    optimizer=torch.optim.AdamW([p for p in head.parameters() if p.requires_grad],lr=2e-5)
    history=[measure(head,dev)]
    baseline=measure(head,test)
    chosen=0
    best=copy.deepcopy(head.state_dict())
    def score(row):
        return row["mean_deg"]+.5*row["reset_25_55_deg"]+.2*row["near_mean_deg"]
    for epoch in range(1,args.epochs+1):
        for batch in torch.randperm(len(z)).split(320):
            ids=torch.cat((batch,near[torch.randint(len(near),(64,))],early[torch.randint(len(early),(64,))]))
            pred=head(z[ids],g[ids])
            q=matrix_to_quat(rot6d_to_matrix(pred))
            angular=geodesic_error(q,yq[ids])
            loss=F.smooth_l1_loss(pred,y[ids],beta=.12)+.45*angular.mean()+.25*(magnitude(q)-magnitude(yq[ids])).abs().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
        history.append(measure(head,dev))
        if score(history[-1])<score(history[chosen]):
            chosen=epoch
            best=copy.deepcopy(head.state_dict())
    head.load_state_dict(best)
    if args.add_gru_memory:
        with torch.no_grad():
            expected=head(z[:128],g[:128])
            head=head.fold()
            torch.testing.assert_close(head(z[:128],g[:128]),expected,atol=2e-6,rtol=2e-5)
    args.out.mkdir(parents=True,exist_ok=False)
    torch.jit.script(policy.eval()).save(str(args.out/"trajectory_optics.ts"))
    torch.save(dict(ck,actor=policy.actor.state_dict(),goal_head=head.state_dict()),args.out/"models.pt")
    report=dict(models=str(args.models.resolve()),train_pairs=len(y),add_gru_memory=args.add_gru_memory,development_seeds=args.development_seeds,
                test_seeds=args.test_seeds,best_epoch=chosen,history=history,test_before=baseline,test_after=measure(head,test))
    (args.out/"calibration.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(baseline,report["test_after"],flush=True)


if __name__=="__main__":
    main()
