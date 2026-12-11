"""Reuse native S9 motor layers with sensor-history contributions estimated from a visual latent."""
import copy

import torch
from torch import nn
from torch.nn import functional as F
from transfer_policy import ConditionedActor


def frame(six):
    x,y=six.split(3,dim=-1)
    x=F.normalize(x,dim=-1,eps=1e-6)
    y=F.normalize(y-(x*y).sum(-1,keepdim=True)*x,dim=-1,eps=1e-6)
    return torch.stack((x,y,torch.linalg.cross(x,y,dim=-1)),-1)


def native_affine(native):
    layer=native.net[0]
    weight=(layer.weight/(native.norm.var+native.norm.eps).sqrt()).detach()
    return weight,(layer.bias-weight@native.norm.mean).detach()


class RelativeMotor(nn.Module):
    def __init__(self, native,residual_width=192,reset_phases=0):
        super().__init__()
        weight,_=native_affine(native)
        self.register_buffer("goal_weight",weight[:,453:].clone())
        self.tail=copy.deepcopy(native.net[1:]).requires_grad_(False)
        width=weight.size(0)+13
        self.register_buffer("input_center",torch.zeros(256))
        self.register_buffer("input_scale",torch.ones(256))
        self.register_buffer("target_center",torch.zeros(width))
        self.register_buffer("target_scale",torch.ones(width))
        self.linear=nn.Linear(256,width)
        self.residual=nn.Sequential(nn.Linear(256,residual_width),nn.SiLU(),nn.Linear(residual_width,width))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.reset_phases=reset_phases
        self.phase_gate=nn.Sequential(nn.Linear(256,64),nn.SiLU(),nn.Linear(64,reset_phases+1)) if reset_phases else nn.Identity()
        self.start_context=nn.Linear(256,width*reset_phases) if reset_phases else nn.Identity()

    def state(self,z):
        x=(z-self.input_center)/self.input_scale
        base=(self.linear(x)+self.residual(x))*self.target_scale+self.target_center
        if self.reset_phases:
            probability=self.phase_gate(z).softmax(-1)
            start=self.start_context(z).unflatten(-1,(self.reset_phases,base.size(-1)))
            return base*probability[...,-1:]+(start*probability[...,:-1].unsqueeze(-1)).sum(-2)
        return base

    def motor(self,context,current_rotation,packet_to_current,valid,goal_correction):
        correction=frame(goal_correction)
        goal=(correction @ frame(current_rotation))[...,:,:2].transpose(-2,-1).flatten(-2)
        packet_correction=(correction @ frame(packet_to_current))[...,:,:2].transpose(-2,-1).flatten(-2)
        condition=torch.cat((goal,packet_correction*valid.clamp(0,1)),-1)
        return self.tail(context+F.linear(condition,self.goal_weight))

    def forward(self,z,correction):
        state=self.state(z)
        return self.motor(state[...,:-13],state[...,-13:-7],state[...,-7:-1],state[...,-1:],correction)


class VisualMotorActor(ConditionedActor):
    def __init__(self,baseline,prior,mix):
        super().__init__(baseline.comparator)
        self.load_state_dict(baseline.state_dict())
        self.prior=prior
        self.mix=float(mix)

    def motor_pre(self,z,relative):
        return torch.lerp(self.base_motor_pre(z,relative),self.prior(z,relative),self.mix)


class ProjectedGoalReadout(nn.Module):
    """Restore the optical coordinates expected by the pretrained relative rotation probe."""
    def __init__(self,readout,width,input_width=None):
        super().__init__()
        self.width=width
        self.projection=nn.Linear(width if input_width is None else input_width,192)
        self.readout=readout

    def forward(self,z,goal):
        return self.readout(self.projection(z[...,:self.projection.in_features]),goal)


def restore_motor(policy, saved):
    width=saved.get("projected_visual_width")
    if width is not None:
        policy.encoder.retained_visual_width=width
        inputs=saved["actor"]["comparator.projection.weight"].size(1)
        policy.actor.comparator=ProjectedGoalReadout(policy.actor.comparator,width,inputs)
    mix=saved.get("relative_motor_mix")
    if mix is not None:
        from in_hand_rotation_mjlab.world_model.policy import Actor
        hidden=saved["actor"]["prior.residual.0.weight"].size(0)
        gate=saved["actor"].get("prior.phase_gate.2.bias")
        prior=RelativeMotor(Actor(465,21),hidden,0 if gate is None else gate.numel()-1).requires_grad_(False)
        prior.tail.requires_grad_(True)
        policy.actor=VisualMotorActor(policy.actor,prior,mix)
    policy.actor.load_state_dict(saved["actor"])
