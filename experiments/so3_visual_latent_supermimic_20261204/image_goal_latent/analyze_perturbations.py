"""Compare measured visual action corrections against the nominal action from the same contact state."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from task_adapter import geodesic_error, matrix_to_quat, rot6d_to_matrix


def summarize(folder):
    rows={tick:[] for tick in (4,8,16,20)}
    torch.set_num_threads(2)
    for path in sorted(folder.glob("forks_*.pt")):
        payload=torch.load(path,map_location="cpu",mmap=True,weights_only=True)
        data,meta=payload["batch"],payload["meta"]
        if not meta.get("response_exploration") or meta["horizon"]!=20:
            raise ValueError("Expected twenty-step paired response corrections")
        goal=data["physical_goal"]
        start=geodesic_error(matrix_to_quat(rot6d_to_matrix(data["state"][:,-6:])),goal)
        error=geodesic_error(matrix_to_quat(rot6d_to_matrix(data["target"][...,-6:])),goal[:,None,None])
        live=data["valid"] & ~data["drop"]
        best=torch.where(live,(start[:,None,None]-error).rad2deg().clamp_min(0),0.).cummax(2).values
        close=(error<.25)&live
        hit=close[:,:,1:]&close[:,:,:-1]
        for t,parts in rows.items():
            potential=best[:,:,t-1]
            hit_pair=hit[:,:,:t-1].any(2).int()
            drop=data["drop"][:,:,:t].any(2).int()
            both_live=live[:,:,t-1].all(1)
            # Positive means that the correction steered closer to the shown goal.
            progress=(error[:,1,t-1]-error[:,0,t-1]).rad2deg()
            progress=torch.where(both_live,progress,float("nan"))
            parts.append((meta["seed"],torch.stack((progress,potential[:,0]-potential[:,1],
                         hit_pair[:,0],hit_pair[:,1],drop[:,0],drop[:,1]),1).numpy()))
    rng=np.random.default_rng(4021)
    result={}
    for t,parts in rows.items():
        if not parts:
            raise ValueError("No measured branches")
        combined=np.concatenate([p for _,p in parts])
        sim=rng.choice
        boot=sum(sim(a[:,1],size=(3000,len(a)),replace=True).sum(1) for _,a in parts)/len(combined)
        result[t]=dict(pairs=len(combined),seeds=[s for s,_ in parts],
                       both_live=int(np.isfinite(combined[:,0]).sum()),
                       final_advantage_live_deg=float(np.nanmean(combined[:,0])),
                       best_advantage_deg=float(combined[:,1].mean()),
                       best_ci95_deg=np.quantile(boot,[.025,.975]).tolist(),
                       guided_hits=int(combined[:,2].sum()),nominal_hits=int(combined[:,3].sum()),
                       guided_drops=int(combined[:,4].sum()),nominal_drops=int(combined[:,5].sum()))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    result=summarize(args.folder)
    (args.folder/"physical_comparison.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result))
