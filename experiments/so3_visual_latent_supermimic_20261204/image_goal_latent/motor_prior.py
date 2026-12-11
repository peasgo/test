"""Transfer the single-cube motor weights into an actor that still accepts only two latent codes."""
import copy
import torch
from torch import nn
from transfer_policy import ConditionedActor


def columns(rotation):
    return rotation.transpose(-2,-1)[...,:2,:].flatten(-2)


class MotorPrior(nn.Module):
    def __init__(self, src):
        super().__init__()
        self.posture = nn.Linear(256,512)
        self.tail=copy.deepcopy(src.net[1:])
        # Fold the original running-normalization transform into the first affine layer.
        first=src.net[0]
        weights=(first.weight / (src.norm.var+src.norm.eps).sqrt()).detach()
        offset=(first.bias - weights@src.norm.mean).detach()
        pos_weights=sum(weights[:,420+j*11:423+j*11] for j in range(3))
        current_weights=sum(weights[:,423+j*11:429+j*11] for j in range(3))
        for j in range(3):
            offset=offset+weights[:,429+j*11]+.2*weights[:,430+j*11]
        # Average over four valid coordinate conventions. The input is always the measured relative rotation.
        frames=torch.diag_embed(torch.tensor([[1.,1.,1.],[1.,-1.,-1.],[-1.,1.,-1.],[-1.,-1.,1.]]))
        self.register_buffer("frames",frames)
        self.register_buffer("frame_bias",columns(frames)@current_weights.T+offset)
        self.register_buffer("absolute_weight",weights[:,453:459].clone())
        self.register_buffer("relative_weight",weights[:,459:465].clone())
        self.register_buffer("joint_weight",weights[:,:420].clone())
        self.register_buffer("position_weight",pos_weights.clone())

    def posture_label(self, native_proprio, position):
        # Labels are measured joint history plus metric object position from training only.
        return native_proprio@self.joint_weight.T + (position/.05)@self.position_weight.T

    def forward(self,z,relative):
        a,b=relative.split(3,dim=-1)
        rotation=torch.stack((a,b,torch.linalg.cross(a,b,dim=-1)),-1)
        absolute=columns(rotation.unsqueeze(-3)@self.frames)
        hidden=(self.posture(z)+relative@self.relative_weight.T).unsqueeze(-2)
        per_frame=self.tail(hidden+self.frame_bias+absolute@self.absolute_weight.T)
        return per_frame.tanh().mean(-2).clamp(-.995,.995).atanh()


class MotorInitializedActor(ConditionedActor):
    def __init__(self, current, prior, mix):
        super().__init__(current.comparator)
        self.load_state_dict(current.state_dict())
        self.prior=prior.requires_grad_(False)
        self.mix=float(mix)

    def forward(self,z,goal):
        relative=self.comparator(z,goal)
        pre=torch.lerp(self.motor_pre(z,relative), self.prior(z,relative), self.mix)
        return pre.tanh(),pre
