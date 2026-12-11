"""Persistent seven-dimensional finger exploration on top of a per-frame optical S9 policy."""
import math

import torch
from torch import nn
from torch.nn import functional as F

KIND = 's9_closed_loop_finger_synergy_v1'
CATEGORICAL_KIND = 's9_categorical_finger_synergy_v1'
OPTION_VALUE_KIND = 's9_replay_finger_option_value_v1'
VISUAL_ROUTE_KIND = 's9_visual_rotation_route_v1'


def finger_basis(names):
    """Each column acts on one named joint, using the basis of the physical fork experiments."""
    fingers = ('thumb','index','middle','ring','little')
    basis = torch.zeros(7, len(names))
    for j, name in enumerate(names):
        fields = name.split('_')
        finger = fingers.index(fields[1])
        if fields[2] in ('MCP','PIP','DIP'):
            basis[finger,j] = 1.
        elif finger == 0:
            basis[5,j] = 1.
        else:
            basis[6,j] = (0.,-1.,-.3,.3,1.)[finger]
    return basis


def discrete_finger_menu(names, strength):
    generator = torch.Generator().manual_seed(81390017)
    positive = torch.cat((torch.eye(7), 2 * torch.rand(2, 7, generator=generator) - 1))
    coefficients = torch.cat((torch.zeros(1, 7), torch.stack((positive, -positive), dim=1).flatten(0, 1)))
    return strength * (coefficients @ finger_basis(names))


class SynergyHead(nn.Module):
    def __init__(self, width, names, period=24, strength=.6):
        super().__init__()
        if period < 1 or not 0 < strength <= 2:
            raise ValueError('Invalid finger synergy period or strength')
        self.period = period
        self.strength = strength
        self.net = nn.Sequential(nn.Linear(width,128),nn.LayerNorm(128),nn.ELU(),
                                 nn.Linear(128,64),nn.ELU(),nn.Linear(64,7))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('basis', finger_basis(names), persistent=False)

    def forward(self, normalized):
        return self.net(normalized)

    def checkpoint(self):
        return dict(kind=KIND,period=self.period,strength=self.strength,
                    weights={k:v.detach().cpu() for k,v in self.state_dict().items()})

    @classmethod
    def from_checkpoint(cls, width, names, data, device):
        if data['kind'] == CATEGORICAL_KIND:
            return CategoricalSynergyHead.from_checkpoint(width, names, data, device)
        if data['kind'] == OPTION_VALUE_KIND:
            return OptionValueHead.from_checkpoint(width, names, data, device)
        if data['kind'] == VISUAL_ROUTE_KIND:
            return VisualRouteHead.from_checkpoint(width, names, data, device)
        if data['kind'] != KIND:
            raise ValueError('Unknown S9 finger synergy head')
        head=cls(width,names,data['period'],data['strength'])
        head.load_state_dict(data['weights'])
        return head.to(device).eval()


class CategoricalSynergyHead(SynergyHead):
    """One nominal action and eighteen bounded corrections to the live actor."""

    def __init__(self, width, names, period=8, strength=.6, start_tick=80):
        super().__init__(width, names, period, strength)
        if start_tick < 0:
            raise ValueError('The first eligible decision tick must be nonnegative')
        self.start_tick = start_tick
        self.net[-1] = nn.Linear(64, 19)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            # Begin sampling nominal and the full menu with equal total probability.
            self.net[-1].bias[0] = math.log(self.net[-1].out_features - 1)
        self.register_buffer('menu', discrete_finger_menu(names, self.strength), persistent=False)

    def checkpoint(self):
        return dict(super().checkpoint(), kind=CATEGORICAL_KIND, start_tick=self.start_tick)

    @classmethod
    def from_checkpoint(cls, width, names, data, device):
        if data['kind'] != CATEGORICAL_KIND:
            raise ValueError('Unknown categorical finger action checkpoint')
        head = cls(width, names, data['period'], data['strength'], data['start_tick'])
        head.load_state_dict(data['weights'])
        return head.to(device).eval()


class VisualRouteHead(SynergyHead):
    """Choose a short visual rotation route with the current wrist observation."""

    def __init__(self, width, names, period=32, strength=1., start_tick=60, route_ticks=12, once=False):
        super().__init__(width, names, period, strength)
        if not 0. < strength <= 1. or start_tick < 0 or not 0 < route_ticks <= period:
            raise ValueError('Invalid visual route timing or mixing strength')
        self.start_tick = start_tick
        self.route_ticks = route_ticks
        self.once = once
        self.net[-1] = nn.Linear(self.net[-1].in_features, 4)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def checkpoint(self):
        data = dict(super().checkpoint(), kind=VISUAL_ROUTE_KIND, start_tick=self.start_tick,
                    route_ticks=self.route_ticks)
        if self.once:
            data['once'] = True
        return data

    @classmethod
    def from_checkpoint(cls, width, names, data, device):
        head = cls(width, names, data['period'], data['strength'], data['start_tick'], data['route_ticks'],
                   once=data.get('once', False))
        head.load_state_dict(data['weights'])
        return head.to(device).eval()

    def eligible(self, obs):
        from so3_rgb_task import rot6d_to_matrix

        relative = obs[:, 459:465]
        trace = rot6d_to_matrix(relative).diagonal(dim1=-2, dim2=-1).sum(-1)
        return ((obs[:, 451] > .5) & (relative[:, :3].square().sum(-1) > .5)
                & (trace < 2.) & (trace > -1. + 1e-6))

    def route_input(self, obs, route):
        from multiobj.s9_shape_residual import BASE_OBS_DIM, waypoint_observation
        from so3_rgb_task import matrix_to_quat, matrix_to_rot6d, rot6d_to_matrix, so3_exp

        short, confidence = waypoint_observation(obs[:, :BASE_OBS_DIM])
        relative = short[:, -6:]
        identity = relative.new_tensor([1., 0., 0., 0., 1., 0.])
        delta = rot6d_to_matrix(torch.where(confidence > 0., relative, identity))
        axis = F.normalize(matrix_to_quat(delta)[:, 1:], dim=-1)
        z = axis.new_tensor([0., 0., 1.]).expand_as(axis)
        x = axis.new_tensor([1., 0., 0.]).expand_as(axis)
        reference = torch.where(axis[:, 2:].abs() < .9, z, x)
        tilt_axis = F.normalize(torch.linalg.cross(axis, reference), dim=-1)
        bend = torch.where(route == 2, 1., -1.)[:, None] * math.radians(35.)
        tilt = so3_exp(bend * tilt_axis)
        altered_delta = tilt @ delta @ tilt.mT
        object_pose = delta.mT @ rot6d_to_matrix(short[:, -12:-6])
        altered = torch.cat((matrix_to_rot6d(altered_delta @ object_pose), matrix_to_rot6d(altered_delta)), -1)
        steer = (route[:, None] > 1) & (confidence > 0.)
        goal = torch.where(steer, altered, short[:, -12:])
        return torch.cat((short[:, :-12], goal, obs[:, BASE_OBS_DIM:]), -1), confidence

    def route_offset(self, controller, obs, route, original):
        routed, confidence = self.route_input(obs, route)
        return self.strength * confidence * (controller.action_logits(routed) - original)


class OptionValueHead(nn.Module):
    """Two estimates of the remaining physical return for each of the same actions."""
    def __init__(self, width, names, period, strength, start_tick, horizon, margin):
        super().__init__()
        if period < 1 or not 0. < strength <= 2. or not 0 <= start_tick < horizon or margin < 0.:
            raise ValueError('Invalid option timing, strength or intervention margin')
        self.period, self.strength, self.start_tick = period, strength, start_tick
        self.horizon, self.margin = horizon, margin
        self.register_buffer('menu', discrete_finger_menu(names, strength), persistent=False)
        self.critics = nn.ModuleList([
            nn.Sequential(nn.Linear(width + 1, 128), nn.LayerNorm(128), nn.ELU(),
                          nn.Linear(128, 64), nn.ELU(), nn.Linear(64, len(self.menu)))
            for _ in range(2)
        ])

    def values(self, observation, time_left):
        features = torch.cat((observation, time_left[:, None]), dim=-1)
        return torch.stack([critic(features) for critic in self.critics])

    def scores(self, observation, age):
        remaining = (self.horizon - age).clamp_min(0).to(observation.dtype) / self.horizon
        estimates = self.values(observation, remaining)
        improvement = (estimates - estimates[..., :1]).amin(0)
        improvement[:, 1:] -= self.margin
        return improvement

    def checkpoint(self):
        return dict(kind=OPTION_VALUE_KIND, period=self.period, strength=self.strength, start_tick=self.start_tick,
                    horizon=self.horizon, margin=self.margin,
                    weights={k: v.detach().cpu() for k, v in self.state_dict().items()})

    @classmethod
    def from_checkpoint(cls, width, names, data, device):
        head = cls(width, names, data['period'], data['strength'], data['start_tick'], data['horizon'], data['margin'])
        head.load_state_dict(data['weights'])
        return head.to(device).eval()


class SynergyStream:
    """Hold an offset for each stream while the frozen optical policy observes every tick."""
    def __init__(self):
        self.remaining = None
        self.offset = None
        self.age = None
        self.route = None

    def reset(self, env_ids=None):
        if env_ids is None:
            self.remaining = self.offset = self.age = self.route = None
        elif self.remaining is not None:
            self.remaining[env_ids] = 0
            self.offset[env_ids] = 0
            self.age[env_ids] = 0
            if self.route is not None:
                self.route[env_ids] = 0

    def step(self, controller, obs, reset, *, active=None, sigma=0.):
        head=controller.synergy_head
        visual_route = isinstance(head, VisualRouteHead)
        n=len(obs)
        if self.remaining is None:
            self.remaining=reset.new_zeros(n,dtype=torch.long)
            self.offset=obs.new_zeros((n,len(controller.joint_names)))
            self.age=torch.zeros_like(self.remaining)
            if visual_route:
                self.route=torch.zeros_like(self.remaining)
        if len(self.remaining)!=n:
            raise ValueError('Reset the finger synergy stream when changing batch size')
        reset=reset.reshape(n).bool()
        self.remaining[reset]=0
        self.offset[reset]=0
        self.age[reset]=0
        if visual_route:
            self.route[reset]=0
        if active is None:
            active=torch.ones_like(reset)
        # The first observation can predate the first delayed wrist frame. The base policy
        # continues to run while waiting for an available optical packet for a new decision.
        expired=self.remaining==0
        self.offset[expired]=0
        due=expired & active & (obs[:,451]>.5) & (self.age >= getattr(head,'start_tick',0))
        if visual_route and head.once:
            due &= self.age == head.start_tick
        ids=due.nonzero(as_tuple=True)[0]
        if visual_route:
            ids = ids[head.eligible(obs[ids])]
        decision=None
        if len(ids):
            normalized=controller.normalized_observation(obs[ids])
            if isinstance(head,OptionValueHead):
                if sigma:
                    raise ValueError('The replay-trained option selector has no PPO sampling rule')
                mean = head.scores(normalized, self.age[ids])
                latent = mean.argmax(-1)
                self.offset[ids] = head.menu[latent]
            elif isinstance(head,CategoricalSynergyHead):
                mean=head(normalized)
                latent=torch.distributions.Categorical(logits=mean).sample() if sigma else mean.argmax(-1)
                self.offset[ids]=head.menu[latent]
            elif visual_route:
                mean=head(normalized)
                latent=torch.distributions.Categorical(logits=mean).sample() if sigma else mean.argmax(-1)
                self.route[ids]=latent
            else:
                mean=head(normalized)
                latent=mean+sigma*torch.randn_like(mean) if sigma else mean
                self.offset[ids]=(head.strength*latent.tanh()) @ head.basis
            self.remaining[ids]=head.period
            decision=(ids,normalized,mean,latent)
        mu=controller.action_logits(obs)
        if visual_route:
            self.offset.zero_()
            steering = active & (self.route > 0) & (self.remaining > head.period - head.route_ticks)
            ids = steering.nonzero(as_tuple=True)[0]
            if len(ids):
                self.offset[ids] = head.route_offset(controller, obs[ids], self.route[ids], mu[ids])
        combined=torch.where(self.offset==0,mu,mu+self.offset)
        action=combined.tanh()
        if sigma:
            self.last_action_difference=action-mu.tanh()
        self.remaining=(self.remaining-active.long()).clamp_min(0)
        self.age+=active.long()
        return action,decision
