"""Score local pretrained image features on the same simulator camera pairs."""
import argparse
import json
from pathlib import Path

import torch

from learning import unpack_image
from task_adapter import LEGACY, geodesic_error, matrix_to_quat, rot6d_to_matrix
from multiobj.multiobj_networks import VisualEncoder4Ch, RelRotProbe, unit_vec
from so3_task import quat_conj


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    v8=LEGACY/"runs/multiobj_pretrain_v8_fullso3/multiobj_encoder_pretrained.pt"
    bundle=torch.load(v8,weights_only=True,map_location="cpu")
    encoder=VisualEncoder4Ch.from_checkpoint_payload(bundle).eval()
    probe=RelRotProbe(bundle["d_z"],bundle["rel_hidden"]).eval()
    probe.load_state_dict(bundle["rel_rot_probe"])
    fixed=LEGACY/"runs/vision_stage0_e01R2L/fixed_objects/contact/fixed24_rgbd_encoder.ts"
    visual=torch.jit.load(str(fixed),map_location="cpu").eval()
    results={"v8":[],"fixed24":[]}
    paths=sorted(args.folder.glob("sensors_*.pt"))
    if not paths:
        raise ValueError("No sensor trials")
    for path in paths:
        data=torch.load(path,weights_only=True,map_location="cpu")
        for ix in torch.arange(len(data["target"])).split(12):
            img=unpack_image(data["current"][ix])
            goals=unpack_image(torch.cat((data["goal"][ix],data["opposite"][ix])))
            target=torch.cat((data["target"][ix],quat_conj(data["target"][ix])))
            z=encoder(img).repeat(2,1)
            out8=rot6d_to_matrix(probe(unit_vec(z),unit_vec(encoder.encode_goal(goals))))
            zf=visual(img).repeat(2,1)
            outf=visual.relative(zf,visual(goals))
            for key,mat in (("v8",out8),("fixed24",outf)):
                q=matrix_to_quat(mat)
                right=geodesic_error(q,target).rad2deg()
                wrong=geodesic_error(q,quat_conj(target)).rad2deg()
                results[key].append(torch.stack((right,wrong,(right<wrong).float()),-1))
    report={}
    for key,chunks in results.items():
        e=torch.cat(chunks)
        report[key]=dict(views=len(e),correct_goal_error_deg=float(e[:,0].mean()),opposite_error_deg=float(e[:,1].mean()),
                         own_image_closer=float(e[:,2].mean()))
    (args.folder/"visual_transfer.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report))


if __name__=="__main__":
    main()
