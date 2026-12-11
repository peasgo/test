"""Initialize the shared optical backbone and a latent goal comparison from the local RGB-D pretraining."""
import math
import copy
from pathlib import Path
import types

import torch
from torch import nn
from torch.nn import functional as F

from deploy import Actor, ImageGoalPolicy
from task_adapter import LEGACY
from multiobj.multiobj_networks import RelRotProbe, VisualEncoder4Ch


class FixedPalmView(nn.Module):
    def __init__(self, vision):
        super().__init__()
        self.backbone = vision.backbone
        self.pool = vision.proj_head
        self.crop = vision.roi_box
        self.depth_limit = float(vision.near_dd_max)
        with torch.no_grad():
            fmap = self.backbone(torch.zeros(1,4,self.crop[1]-self.crop[0],self.crop[3]-self.crop[2]))
            x,y = self.pool._coords(*fmap.shape[-2:], torch.device("cpu"), torch.float32)
        self.pool.register_buffer("grid_x",x.clone())
        self.pool.register_buffer("grid_y",y.clone())
        # A registered grid moves with the portable module across CPU and CUDA.
        self.pool._coords = types.MethodType(lambda layer,h,w,dev,dtype: (layer.grid_x,layer.grid_y),self.pool)

    def forward(self, image):
        x = image * (image[:,3:4] < self.depth_limit)
        y0,y1,x0,x1=self.crop
        crop=x[:,:,y0:y1,x0:x1]
        return self.pool(self.backbone(torch.cat((2*crop[:,:3]-1,crop[:,3:]),1)))


class TransferredEncoder(nn.Module):
    def __init__(self, vision, *, latent_dim=256, temporal_gru=False, eager_vision=False):
        super().__init__()
        visual = FixedPalmView(vision)
        self.visual = visual if eager_vision else torch.jit.trace(visual,torch.zeros(2,4,96,128),check_trace=False)
        self.goal_adapter = vision.goal_adapter
        self.memory = nn.GRUCell(192+63,latent_dim)
        if temporal_gru:
            return
        # Initialize 192 GRU channels as a low-distortion observation of the pretrained feature.
        # All gates and recurrent weights remain trainable; 64 channels start with ordinary GRU memory.
        with torch.no_grad():
            update = slice(latent_dim, latent_dim + 192)
            candidate = slice(2 * latent_dim, 2 * latent_dim + 192)
            self.memory.weight_ih[candidate].zero_()
            self.memory.weight_hh[candidate].zero_()
            self.memory.weight_ih[candidate,:192].copy_(.15*torch.eye(192))
            self.memory.bias_ih[candidate].zero_()
            self.memory.bias_hh[candidate].zero_()
            self.memory.weight_ih[update].zero_()
            self.memory.weight_hh[update].zero_()
            self.memory.bias_ih[update].fill_(-3.0)
            self.memory.bias_hh[update].zero_()

    def encode_image(self, image):
        if image.size(-2)!=96 or image.size(-1)!=128 or image.size(-3)!=4:
            raise ValueError("Expected RGB-delta-depth at 96 x 128")
        return self.visual(image)

    def encode_goal(self, image):
        feature=self.encode_image(image)
        return feature+self.goal_adapter(feature)

    def fuse(self, visual, proprio, memory):
        return self.memory(torch.cat((visual,proprio),-1), memory)

    def forward(self, image, proprio, memory):
        return self.fuse(self.encode_image(image),proprio,memory)


class LatentGoalReadout(nn.Module):
    def __init__(self, probe):
        super().__init__()
        self.probe=probe

    def forward(self,z,goal):
        raw=self.probe(F.normalize(z[...,:192],dim=-1),F.normalize(goal,dim=-1))
        a,b=raw.split(3,dim=-1)
        x=F.normalize(a,dim=-1)
        y=F.normalize(b-(x*b).sum(-1,keepdim=True)*x,dim=-1)
        return torch.cat((x,y),-1)


class ConditionedActor(nn.Module):
    def __init__(self, comparator):
        super().__init__()
        self.comparator=comparator
        self.state=nn.Sequential(nn.Linear(256,192),nn.LayerNorm(192),nn.ELU(),nn.Linear(192,192))
        self.goal_modulation=nn.Linear(6,384)
        self.output=nn.Linear(192,21)
        self.register_buffer("identity6",torch.tensor([1.,0.,0.,0.,1.,0.]))
        for mod in [self.state[0],self.state[-1],self.goal_modulation,self.output]:
            nn.init.orthogonal_(mod.weight,gain=.4 if mod is self.output else math.sqrt(2.))
            nn.init.zeros_(mod.bias)

    def base_motor_pre(self,z,relative):
        comparison=relative-self.identity6
        gain,bias=self.goal_modulation(3*comparison).chunk(2,-1)
        feature=self.state(z)*(1+gain.tanh())+bias
        return self.output(F.elu(feature))

    def motor_pre(self,z,relative):
        return self.base_motor_pre(z,relative)

    def forward(self,z,goal):
        pre=self.motor_pre(z,self.comparator(z,goal))
        return pre.tanh(),pre


def initialize(path: Path, *, latent_dim=256, temporal_gru=False, eager_vision=False):
    bundle=torch.load(path,map_location="cpu",weights_only=True)
    if bundle["d_z"] != 192 or not bundle["dual_branch"]:
        raise ValueError("Expected a 192-D pretrained visual encoder with an open-palm adapter")
    source=VisualEncoder4Ch.from_checkpoint_payload(bundle)
    probe=RelRotProbe(bundle["d_z"],bundle["rel_hidden"])
    probe.load_state_dict(bundle["rel_rot_probe"])
    readout=LatentGoalReadout(probe).requires_grad_(False)
    encoder = TransferredEncoder(source, latent_dim=latent_dim, temporal_gru=temporal_gru, eager_vision=eager_vision)
    return ImageGoalPolicy(encoder, ConditionedActor(readout))


def export_policy(policy):
    portable = copy.deepcopy(policy).eval().cpu()
    if isinstance(portable.encoder.visual, FixedPalmView):
        portable.encoder.visual = torch.jit.trace(portable.encoder.visual, torch.zeros(2,4,96,128), check_trace=False)
    return torch.jit.script(portable)


def configure_direct_actor(policy, saved=None, add_goal_interaction=False):
    """Install the sensor-only motor and return the separate training-time goal readout."""
    from relative_motor import ProjectedGoalReadout
    device = next(policy.encoder.parameters()).device
    goal_head = policy.actor.comparator
    width = saved.get("projected_visual_width") if saved is not None else None
    if width is not None:
        input_width = saved["goal_head"]["projection.weight"].size(1)
        goal_head = ProjectedGoalReadout(goal_head, width, input_width).to(device)
        policy.encoder.retained_visual_width = width
    if saved is not None:
        goal_head.load_state_dict(saved["goal_head"])
    prior_interaction = saved is not None and saved.get("direct_goal_interaction",False)
    policy.actor = Actor(policy.encoder.memory.input_size - 63, prior_interaction or add_goal_interaction,
                         latent_dim=policy.encoder.memory.hidden_size).to(device)
    if saved is not None and saved.get("direct_latent_actor"):
        if add_goal_interaction and not prior_interaction:
            missing,unexpected=policy.actor.load_state_dict(saved["actor"],strict=False)
            if unexpected or any(not name.startswith("goal_interaction.") for name in missing):
                raise ValueError("A goal interaction must preserve the full direct actor")
        else:
            policy.actor.load_state_dict(saved["actor"])
    return goal_head
