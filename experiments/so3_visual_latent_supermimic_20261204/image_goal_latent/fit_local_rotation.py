"""Fit and check an action-linear eight-tick rotation model on matched grasp perturbations."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from learning import unpack_image
from fork_loss import encode_fork
from score_contact_forks import error_gap
from task_adapter import matrix_to_quat, quat_to_matrix, rot6d_to_matrix
from transfer_policy import initialize
from so3_task import axis_angle_quat, quat_conj
from in_hand_rotation_mjlab.world_model.model import quat_log


@torch.inference_mode()
def load_samples(encoder, folders, pulse_steps=8, validation_seeds=(), validation=False):
    samples = []
    for folder in folders:
        for path in sorted(folder.glob("forks_*.pt")):
            payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if validation_seeds and (payload["meta"]["seed"] in validation_seeds) != validation:
                continue
            batch = payload["batch"]
            for ix in range(0, len(batch["state"]), 24):
                rows = slice(ix, ix+24)
                live = (batch["valid"][rows,:,7] & ~batch["drop"][rows,:,7]).all(1)
                if not live.any():
                    continue
                imgs = batch["image"][rows][live]
                props = batch["prop"][rows][live]
                n, ticks = imgs.shape[:2]
                view = encoder.encode_image(unpack_image(imgs.flatten(0,1))).reshape(n,ticks,-1)
                z = props.new_zeros(n,256)
                for v,p in zip(view.unbind(1),props.unbind(1)):
                    z=encoder.fuse(v,p,z)
                state = batch["state"][rows][live]
                start = rot6d_to_matrix(state[:,-6:])
                target = batch["target"][rows][live][:,:,7]
                motion = rot6d_to_matrix(target[:,:,-6:]) @ start[:,None].mT
                rotation = quat_log(matrix_to_quat(motion))
                commands = batch["action"][rows][live]
                if commands.ndim == 4:
                    if commands.size(2) < 8:
                        raise ValueError("The intervention is shorter than the response horizon")
                    first = commands[:,:,0]
                    torch.testing.assert_close(commands[:,:,:pulse_steps],first[:,:,None].expand_as(commands[:,:,:pulse_steps]))
                    if pulse_steps < 8:
                        if not payload["meta"].get("center_recovery") or payload["meta"]["pulse_steps"] != pulse_steps:
                            raise ValueError("Expected measured common-recovery pulses")
                        recovered = first.mean(1)[:,None,None].expand_as(commands[:,:,pulse_steps:8])
                        torch.testing.assert_close(commands[:,:,pulse_steps:8],recovered,atol=1e-6,rtol=1e-5)
                    commands = first
                elif commands.ndim != 3 or pulse_steps != 8:
                    raise ValueError("Expected eight held commands or a matched pulse and recovery")
                goal = batch.get("physical_goal")
                if goal is None:
                    goals = state.new_zeros(n,2,4)
                else:
                    g=goal[rows][live]
                    goals=matrix_to_quat(quat_to_matrix(torch.stack((g,quat_conj(g)),1)) @ start[:,None].mT)
                samples.append((z, commands, rotation, goals))
    if not samples:
        raise ValueError("No live matched episodes in the requested seed split")
    return tuple(map(torch.cat,zip(*samples)))


def design(state, commands, center, basis):
    coordinates = (state-center) @ basis
    features = torch.cat((torch.ones_like(coordinates[:,:1]), coordinates.clamp(-3,3)),dim=1)
    # Multiplicative state terms allow each joint's response to vary with the grasp.
    action = torch.cat((torch.ones_like(commands[:,:,:1]),commands),-1)
    return (features[:,None,:,None]*action[:,:,None,:]).flatten(2)


class ResponseSupervision:
    """Stage 2 only. Fit blind decoded motion near measured controls to a local empirical response."""
    def __init__(self, path, device):
        response=torch.load(path,map_location="cpu",weights_only=True)
        self.pulse_steps=response["metadata"].get("pulse_steps",8)
        anchor=Path(response["metadata"]["encoder_checkpoint"])
        if hashlib.sha256(anchor.read_bytes()).hexdigest()!=response["metadata"]["encoder_checkpoint_sha256"]:
            raise ValueError("The response model's reference encoder has changed")
        saved=torch.load(anchor,map_location="cpu",weights_only=True)
        encoder=initialize(Path(saved["vision_source"])).encoder
        encoder.load_state_dict(saved["encoder"])
        self.encoder=encoder.eval().requires_grad_(False).to(device)
        self.center,self.basis,self.weight=(response[k].to(device) for k in ("center","basis","weight"))

    @torch.no_grad()
    def exploratory_action(self, anchor, nominal, relative_goal):
        """Propose a bounded perturbation for physical exploration from sensor features only."""
        coordinates=((anchor-self.center)@self.basis).clamp(-3,3)
        features=torch.cat((torch.ones_like(coordinates[:,:1]),coordinates),dim=-1)
        affine=torch.einsum("bf,fjr->bjr",features,self.weight.reshape(features.size(1),22,3))
        derivative=affine[:,1:].mT
        nominal_turn=affine[:,0]+(derivative@nominal.unsqueeze(-1)).squeeze(-1)
        desired=quat_log(matrix_to_quat(rot6d_to_matrix(relative_goal)))
        desired=desired*(.30/desired.norm(dim=-1,keepdim=True).clamp_min(1.e-5)).clamp_max(.5)
        normal=derivative@derivative.mT+.12**2*torch.eye(3,device=anchor.device)
        change=(derivative.mT@torch.linalg.solve(normal,(desired-nominal_turn).unsqueeze(-1))).squeeze(-1)
        change=change*(.24/change.square().mean(-1,keepdim=True).clamp_min(1.e-8).sqrt()).clamp_max(1.)
        return (nominal+change.clamp(-.55,.55)).clamp(-1,1)

    def loss(self, world, z, sample):
        with torch.no_grad():
            anchor=encode_fork(self.encoder,sample)
            action=sample["action"]
            first=action[:,:,0] if action.ndim==4 else action
            middle=first.mean(1)
            pulse=torch.randn_like(middle)*.22
            room = 1-middle.abs()
            pulse = pulse.clamp(-room,room) if self.pulse_steps < 8 else pulse
            probes=torch.stack((middle+pulse,middle-pulse),1).clamp(-1,1)
            turn=design(anchor,probes,self.center,self.basis)@self.weight
            orientation=quat_to_matrix(axis_angle_quat(turn,turn.norm(dim=-1)))
            expected=quat_log(matrix_to_quat(orientation[:,0] @ orientation[:,1].mT))
        state=z.repeat_interleave(2,0)
        active = probes.flatten(0,1)
        recovery = middle.repeat_interleave(2,0)
        for tick in range(8):
            state=world.step(state,active if tick < self.pulse_steps else recovery)
        physical=world.decode(state)[0].reshape(len(z),2,-1)
        rotation=rot6d_to_matrix(physical[...,-6:])
        predicted=quat_log(matrix_to_quat(rotation[:,0] @ rotation[:,1].mT))
        return F.smooth_l1_loss(5*predicted,5*expected,beta=.08)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models",type=Path,required=True)
    parser.add_argument("--train",type=Path,nargs="+",required=True)
    parser.add_argument("--validation",type=Path,required=True)
    parser.add_argument("--validation-seeds",type=int,nargs="+",default=[])
    parser.add_argument("--pulse-steps",type=int,default=8)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if not 1 <= args.pulse_steps <= 8:
        parser.error("The measured pulse must fit within the eight-step response")
    if not args.validation_seeds and args.validation.resolve() in {path.resolve() for path in args.train}:
        parser.error("Use separate validation data or hold out a named seed group")
    torch.set_num_threads(4)
    checkpoint=torch.load(args.models,map_location="cpu",weights_only=True)
    encoder=initialize(Path(checkpoint["vision_source"])).encoder.eval()
    encoder.load_state_dict(checkpoint["encoder"])
    z,a,rotation,_=load_samples(encoder,args.train,args.pulse_steps,args.validation_seeds)
    center=z.mean(0)
    _,singular,axes=torch.linalg.svd(z-center,full_matrices=False)
    basis=axes[:10].T/(singular[:10]/len(z)**.5).clamp_min(.01)
    x=design(z,a,center,basis)
    # The paired difference removes the drift common to both alternatives.
    xx=torch.cat((x.flatten(0,1),2*(x[:,0]-x[:,1]))).double()
    yy=torch.cat((rotation.flatten(0,1),2*(rotation[:,0]-rotation[:,1]))).double()
    weight=torch.linalg.solve(xx.T@xx+.01*len(z)*torch.eye(xx.size(1)),xx.T@yy).float()
    zv,av,rv,goals=load_samples(encoder,[args.validation],args.pulse_steps,args.validation_seeds,validation=True)
    output=design(zv,av,center,basis)@weight
    def gap(v):
        return error_gap(quat_to_matrix(axis_angle_quat(v,v.norm(dim=-1))),goals)
    pred,actual=gap(output),gap(rv)
    useful=actual.abs()>.5
    gain=(pred.sign()*actual/2).mean(1)
    report=dict(horizon=8,pulse_steps=args.pulse_steps,validation_seeds=args.validation_seeds,
                train=len(z),validation=len(zv),informative=int(useful.sum()),
                encoder_checkpoint=str(args.models.resolve()),
                encoder_checkpoint_sha256=hashlib.sha256(args.models.read_bytes()).hexdigest(),
                training_paths=[str(p.resolve()) for p in args.train],validation_path=str(args.validation.resolve()),
                correct=int(((pred*actual>0)&useful).sum()),gain_deg=float(gain.mean()),
                possible_deg=float((actual.abs()/2).mean()))
    args.out.mkdir(parents=True,exist_ok=False)
    torch.save(dict(center=center,basis=basis,weight=weight,metadata=report),args.out/"response.pt")
    (args.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    main()
