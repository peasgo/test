import math
from types import SimpleNamespace
import unittest

import torch
from s9_rgbd_actor import S9RGBDActor  # project paths
from multiobj.s9_feedback_pgpe import FeedbackGains,FeedbackStream,EpisodeGains,improve_feedback
from so3_rgb_task import so3_exp,matrix_to_rot6d

NAMES=tuple('left_'+finger+'_'+joint for finger in ('thumb','index','middle','ring','little')
            for joint in (('CBC','AA','MCP','PIP','DIP') if finger=='thumb' else ('AA','MCP','PIP','DIP')))


def controller():
    return SimpleNamespace(feedback_head=FeedbackGains(NAMES),feedback_stream=FeedbackStream(),delay=1,expiry_ticks=5,
                           action_logits=lambda obs:obs[:,:21])


def observed(deg,ids=None):
    deg=torch.tensor(deg,dtype=torch.float32)
    obs=torch.zeros(len(deg),489);obs[:,451]=1.;obs[:,452]=.2
    rot=torch.zeros(len(deg),3);rot[:,0]=deg.deg2rad()
    obs[:,459:465]=matrix_to_rot6d(so3_exp(rot))
    shape=torch.arange(len(deg))%24 if ids is None else ids
    obs[torch.arange(len(deg)),465+shape]=1.
    return obs


class SignedFeedback(unittest.TestCase):
    def test_zero_initialization_and_shape_conditioning(self):
        c=controller();a=observed([50,-60]);a[:,:21]=torch.randn(2,21)
        reset=torch.ones(2,dtype=torch.bool)
        action,base,_,_=c.feedback_stream.step(c,a,reset)
        self.assertTrue(torch.equal(action.view(torch.int32),base.tanh().view(torch.int32)))
        c.feedback_head.per_shape[1,2,3]=1.5
        c.feedback_head=FeedbackGains.from_checkpoint(NAMES,c.feedback_head.checkpoint(),'cpu')
        action,base,off,_=c.feedback_stream.step(c,a,~reset)
        self.assertEqual(off[0].abs().max(),0.)
        self.assertGreater(off[1].abs().max(),0.)

    def test_current_signed_angle_and_invalid_or_aged_wrist(self):
        c=controller();c.feedback_head.common[0,0]=1.
        z=torch.zeros(3,dtype=torch.bool)
        o=observed([90.,-90.,0.]);a,_,off,valid=c.feedback_stream.step(c,o,~z)
        self.assertTrue(valid.all());self.assertTrue(torch.equal(off[0],-off[1]));self.assertTrue((off[2]==0).all())
        o[0,452]=.4;o[1,451]=0.;o[1,459:465]=torch.nan
        a,base,off,valid=c.feedback_stream.step(c,o,z)
        self.assertTrue((~valid[:2]).all());self.assertTrue(torch.equal(a[:2],base[:2].tanh()));self.assertTrue((c.feedback_stream.previous[:2]==0).all())
        o=observed([-60.,45.,.0001]);a,_,_,_=c.feedback_stream.step(c,o,z)
        self.assertLess(a[0].min(),0.);self.assertGreater(a[1].max(),0.);self.assertLess(float(a[2].abs().max()),2e-6)

    def test_pi_continuity_and_independent_goal_reset(self):
        c=controller();z=torch.zeros(3,dtype=torch.bool)
        c.feedback_stream.step(c,observed([179.,-179.,180.]),~z)
        old=c.feedback_stream.previous.clone();self.assertTrue(torch.isfinite(old).all())
        c.feedback_stream.reset(torch.tensor([0]))
        c.feedback_stream.step(c,observed([181.,-181.,-180.]),z)
        new=c.feedback_stream.previous
        self.assertLess(new[0,0],0.);self.assertLess(new[1,0],-math.pi);self.assertGreater(new[2,0],0.)
        self.assertLess(abs(new[1,0]-old[1,0]),.04)
        c.feedback_stream.reset();self.assertIsNone(c.feedback_stream.previous)

    def test_one_sample_per_episode_and_masked_return(self):
        torch.manual_seed(634);c=controller();policy=EpisodeGains(.4);z=torch.zeros(2,dtype=torch.bool)
        first=policy.act(c,observed([80.,45.]),~z,~z,None,0)
        y=policy.gains.clone();policy.record(torch.tensor([2.,3.]),~z)
        second=policy.act(c,observed([-80.,-45.]),z,~z,None,1)
        policy.record(torch.tensor([4.,9.]),torch.tensor([True,False]));shape,eps,returns=policy.batch()
        self.assertTrue(torch.equal(y,policy.gains));self.assertFalse(torch.equal(first,second));self.assertEqual(returns.tolist(),[6.,3.])

    def test_same_shape_leave_one_out_and_per_class_kl(self):
        c,d=controller(),controller();shape=torch.tensor([0,0,1,1,2]);torch.manual_seed(28)
        noise=torch.randn(5,7,4);reward=torch.tensor([-1.,1.,-4.,4.,1000.]);kwargs=dict(sigma=.55,step_size=10.,return_scale=1.,target_kl=.025)
        h=c.feedback_head;g=d.feedback_head;before=h.mean(torch.arange(24)).clone()
        result=improve_feedback(h,(shape,noise,reward),**kwargs)
        improve_feedback(g,(shape,noise,reward+torch.tensor([100.,100.,-80.,-80.,-800.])),**kwargs)
        self.assertTrue(torch.equal(h.common,g.common));self.assertTrue(torch.equal(h.per_shape,g.per_shape));self.assertEqual(result['usable_pgpe_episodes'],4)
        kl=.5*((h.mean(torch.arange(24))-before)/.55).square().sum((1,2))
        self.assertLessEqual(kl.max(),.025001);self.assertGreater(kl.max(),.02499)
        self.assertTrue((h.per_shape[2]==0).all());self.assertGreater(float(h.per_shape[:2].abs().max()),0.)

if __name__=='__main__':unittest.main()
