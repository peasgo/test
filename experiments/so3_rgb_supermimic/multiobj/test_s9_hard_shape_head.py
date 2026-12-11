from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from s9_goal_curriculum import HARD_SHAPE_IDS
from s9_shape_residual import ShapeResidualActor
from train_s9_rgbd_ppo import improve
from in_hand_rotation_mjlab.world_model.policy import Actor


def bit_equal(x,y):
    return torch.equal(x.contiguous().reshape(-1).view(torch.uint8),y.contiguous().reshape(-1).view(torch.uint8))


class Control:
    def __init__(self):
        self.actor=ShapeResidualActor(Actor(465,21,(16,)))

    def normalized_observation(self,obs):
        return torch.cat((self.actor.base.norm(obs[:,:465]),obs[:,465:]),1)

    def action_logits(self,obs):
        return self.actor.action_logits(obs)


class RestrictedHead(unittest.TestCase):
    def test_protected_parameters_moments_and_deployable_actions(self):
        from s9_hard_shape_head import HardShapeHeadOnly
        torch.set_num_threads(1);torch.manual_seed(81337)
        other=[i for i in range(24) if i not in HARD_SHAPE_IDS]
        obs=torch.cat((torch.randn(96,465),torch.eye(24).repeat(4,1)),1)
        select=torch.isin(obs[:,465:].argmax(1),torch.tensor(HARD_SHAPE_IDS))
        args=SimpleNamespace(epochs=2,batch_size=24,sigma=.25,exploration_rho=0.,target_kl=.02,
                             clip=.18,value_loss='mse')
        for optim in (torch.optim.Adam,torch.optim.AdamW):
            with self.subTest(optimizer=optim.__name__):
                c=Control();vf=nn.Linear(490,1)
                opt=optim(c.actor.parameters(),lr=.001,weight_decay=.31,amsgrad=True)
                vo=torch.optim.Adam(vf.parameters())
                # Give every head row and every shared parameter real optimizer history.
                (c.action_logits(obs).mean(0)*torch.arange(1.,22.)).sum().backward();opt.step()
                opt.zero_grad(set_to_none=True)
                before=deepcopy(c.actor.state_dict());history=deepcopy(opt.state_dict())
                initial=c.actor(obs).detach()
                guard=HardShapeHeadOnly(c.actor,opt)
                for _ in range(2):
                    mu=c.action_logits(obs).detach()
                    batch=dict(obs=obs,mean=mu,latent=mu+torch.randn_like(mu)*args.sigma,
                               times=torch.rand(96),returns=torch.randn(96),advantage=torch.randn(96))
                    stat=improve(args,c,vf,opt,vo,batch,guard)
                    self.assertGreater(stat['actor_minibatches'],0)
                for k,x in c.actor.state_dict().items():
                    if k in ('shape_weight','shape_bias'):
                        self.assertTrue(bit_equal(x[other],before[k][other]))
                        self.assertTrue(all(not bit_equal(x[i],before[k][i]) for i in HARD_SHAPE_IDS))
                    else:self.assertTrue(bit_equal(x,before[k]))
                for i,st in opt.state_dict()['state'].items():
                    for k,v in st.items():
                        if i<2 and v.ndim:
                            self.assertTrue(history['state'][i][k][other].abs().sum()>0)
                            self.assertTrue(bit_equal(v[other],history['state'][i][k][other]))
                        elif i>=2:self.assertTrue(bit_equal(v,history['state'][i][k]))
                exported=Control()
                exported.actor.load_state_dict(c.actor.state_dict())
                self.assertTrue(bit_equal(initial[~select],exported.actor(obs)[~select]))
                self.assertFalse(bit_equal(initial[select],exported.actor(obs)[select]))


if __name__=='__main__':unittest.main()
