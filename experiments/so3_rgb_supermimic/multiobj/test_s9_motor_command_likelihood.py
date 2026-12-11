"""Check the motor pushforward distribution and its raw action-rate correction."""
import copy
import math
import unittest
from types import SimpleNamespace

import torch
from torch import nn
from scipy.integrate import quad

from s9_motor_command_likelihood import (clipped_gaussian_kl, direct_rate_credit, motor_event,
                                         motor_latent_bounds, motor_ratio, tail_log_prob, validate_motor)
from train_s9_rgbd_ppo import improve


def ratio_for(z, mu, old, sigma, tags, threshold):
    raw = (.5 * (((z-old)/sigma).square().sum(-1) - ((z-mu)/sigma).square().sum(-1))).clamp(-30, 30).exp()
    return raw, motor_ratio(raw, z, mu, old, sigma, tags, threshold, tail_log_prob(old,sigma,tags,threshold))


class TestMotorLikelihood(unittest.TestCase):
    def test_clipped_kl_matches_integral_and_ignores_constant_commands(self):
        sigma, mu, target = .43, .2, .52
        lo, hi = -.3, .4
        normalizer = sigma * math.sqrt(2 * math.pi)

        def integrate(current):
            def density(x):
                return math.exp(-.5 * ((x - mu) / sigma)**2) / normalizer

            left = lambda m: .5 * math.erfc((m - lo) / (sigma * math.sqrt(2)))
            right = lambda m: .5 * math.erfc((hi - m) / (sigma * math.sqrt(2)))
            continuous = quad(lambda x: density(x) * ((x - current)**2 - (x - mu)**2) / (2 * sigma**2),
                              lo, hi)[0]
            return continuous + sum(tail(mu) * math.log(tail(mu) / tail(current)) for tail in (left, right))

        lower = torch.tensor([lo, -math.inf, -.3], dtype=torch.float64)
        upper = torch.tensor([hi, math.inf, -.3], dtype=torch.float64)
        source = torch.full_like(lower, mu)
        current = torch.full_like(lower, target, requires_grad=True)
        measured = clipped_gaussian_kl(source, current, sigma, lower, upper)
        expected = lower.new_tensor([integrate(target), (target - mu)**2 / (2 * sigma**2), 0.])
        torch.testing.assert_close(measured, expected, atol=1.e-12, rtol=1.e-12)
        grad, = torch.autograd.grad(measured.sum(), current)
        self.assertAlmostEqual(grad[0].item(), (integrate(target + 1.e-5) - integrate(target - 1.e-5)) / 2.e-5, 8)
        self.assertEqual(grad[2].item(), 0.)

    def test_latent_bounds_recover_lead_and_joint_clamps(self):
        values = torch.zeros(4, dtype=torch.float64)
        command = SimpleNamespace(lo=values - 1., hi=values + 1., lead=values + .6,
                                  dmin=values - .4, dmax=values + .8)
        previous = values
        measured = torch.tensor([0., .6, 4., -.6], dtype=values.dtype)
        lower, upper = motor_latent_bounds(command, previous, measured)
        self.assertEqual(torch.isneginf(lower).tolist(), [True, False, False, True])
        self.assertEqual(torch.isposinf(upper).tolist(), [False, True, True, False])
        request = command.dmin + .5 * (lower.tanh() + 1.) * (command.dmax - command.dmin)
        physical = (measured + (request - measured).clamp(-command.lead, command.lead)).clamp(command.lo, command.hi)
        torch.testing.assert_close(physical, torch.tensor([-.4, 0., 1., -.4], dtype=values.dtype))
        self.assertEqual(lower[2], upper[2])

    def test_lead_then_absolute_and_full_collapse(self):
        # Left, right, interior, commanded range entirely above/below a stop, and disjoint lead windows.
        x = torch.tensor([-.4,.3,0.,-.8,.7,.1,-.3],dtype=torch.float64)
        cmd = torch.tensor([0.,0.,0.,-2.,2.,0.,0.],dtype=x.dtype)
        q = torch.tensor([0.,0.,0.,0.,0.,10.,-10.],dtype=x.dtype)
        limit = torch.ones_like(x)
        kind, boundary = motor_event(x,cmd,q,.25,-limit,limit,1.)
        self.assertEqual(kind.tolist(),[-1,1,0,2,2,2,2])
        self.assertEqual(kind.dtype,torch.int8)
        torch.testing.assert_close(boundary.tanh(),torch.tensor([-.25,.25,0.,0.,0.,0.,0.],dtype=x.dtype))
        # At the range endpoints, the continuous tanh law has no atom; exact +/-1 can occur in floating point.
        tags, bounds = motor_event(torch.tensor([-1.,1.]),torch.zeros(2),torch.zeros(2),None,
                                  torch.tensor([-1.,-1.]),torch.ones(2),1.)
        self.assertEqual(tags.tolist(),[0,0])
        self.assertTrue(bounds.isfinite().all())

    def test_tail_ratio_against_distribution_and_finite_difference(self):
        dtype = torch.float64
        old = torch.tensor([[.2,-.5,.1,3.]],dtype=dtype)
        mu = torch.tensor([[.3,-.4,.15,-1.]],dtype=dtype,requires_grad=True)
        z = torch.tensor([[-1.,.65,.02,1.]],dtype=dtype)
        tags = torch.tensor([[-1,1,0,2]],dtype=torch.int8)
        threshold = torch.tensor([[-.7,.4,0.,0.]],dtype=dtype)
        sigma = .6
        _, fitted = ratio_for(z,mu,old,sigma,tags,threshold)
        def interval_log_ratio(m):
            # Evaluate the actual two tail masses directly using erfc and the interior density.
            left = math.erfc((m[0]+.7)/(sigma*math.sqrt(2))) / math.erfc((old[0,0]+.7)/(sigma*math.sqrt(2)))
            right = math.erfc((.4-m[1])/(sigma*math.sqrt(2))) / math.erfc((.4-old[0,1])/(sigma*math.sqrt(2)))
            interior = .5*((.02-old[0,2])**2-(.02-m[2])**2)/sigma**2
            return math.log(left*right)+float(interior)
        values=mu.detach()[0].tolist()
        self.assertAlmostEqual(fitted.log().item(),interval_log_ratio(values),12)
        grad, = torch.autograd.grad(fitted.log().sum(),mu)
        for i in range(4):
            plus, minus = values.copy(), values.copy()
            plus[i] += 1.e-5
            minus[i] -= 1.e-5
            estimate = (interval_log_ratio(plus)-interval_log_ratio(minus))/2.e-5
            self.assertAlmostEqual(grad[0,i].item(),estimate,8)
        rare = torch.tensor([[10.,-10.]],requires_grad=True)
        lp = tail_log_prob(rare,.25,tags[:,:2],threshold[:,:2])
        self.assertTrue(lp.isfinite().all() and torch.autograd.grad(lp.sum(),rare)[0].isfinite().all())

    def test_monte_carlo_physical_and_direct_gradient(self):
        # Integrate a physical command reward plus the current and next raw-action change penalties.
        # Stratified Gaussian samples exercise the same actor likelihood and the finite-difference integral
        # independently evaluates the original unclipped-action expectation.
        n, sigma, old_mean = 50000, .55, -.12
        p=(torch.arange(n,dtype=torch.float64)+.5)/n
        z=(old_mean+sigma*torch.special.ndtri(p))[:,None]
        a=z.tanh()
        cmd = a.clamp(-.22,.38)
        direct = -.03*(a-.18).square() - .83*.03*(-.4-a).square()
        physical = cmd + .35*cmd.square()
        tags,threshold=motor_event(a,torch.zeros_like(a),torch.zeros_like(a),None,-.22,.38,1.)
        old=torch.full_like(z,old_mean)
        mu=torch.tensor(old_mean,dtype=z.dtype,requires_grad=True)
        raw,eff=ratio_for(z,mu,old,sigma,tags,threshold)
        estimate=(eff*(physical+direct)[:,0]+(raw-eff)*direct[:,0]).mean()
        def expectation(mean):
            def f(v):
                act=math.tanh(v)
                command=min(.38,max(-.22,act))
                r=command+.35*command**2-.03*(act-.18)**2-.83*.03*(-.4-act)**2
                return math.exp(-.5*((v-mean)/sigma)**2)*r/(sigma*math.sqrt(2*math.pi))
            return quad(f,-8.,8.,points=[math.atanh(-.22),math.atanh(.38)],epsabs=1.e-12)[0]
        finite=(expectation(old_mean+1.e-5)-expectation(old_mean-1.e-5))/2.e-5
        self.assertAlmostEqual(torch.autograd.grad(estimate,mu)[0].item(),finite,4)

    def test_terminal_and_window_credit(self):
        cost=torch.tensor([[-.1,-.2],[-.3,-9.],[-.4,-8.]])
        active=torch.tensor([[1,1],[1,0],[1,0]],dtype=torch.bool)
        out=direct_rate_credit(cost,active,.5)
        torch.testing.assert_close(out[active],torch.tensor([-.25,-.2,-.5,-.4]))

    def test_raw_ppo_bit_identical_with_interior_samples(self):
        class Policy(nn.Module):
            def __init__(self):
                super().__init__()
                self.actor=nn.Linear(3,2)
            def action_logits(self,x):
                return self.actor(x)
            def normalized_observation(self,x):
                return x
        torch.manual_seed(13)
        model=Policy()
        critic=nn.Linear(4,1)
        x=torch.randn(12,3)
        old=model.action_logits(x).detach()
        batch=dict(obs=x,mean=old,latent=old+.25*torch.randn_like(old),times=x[:,0],
                   returns=x[:,1],advantage=x[:,2])
        args=SimpleNamespace(exploration_rho=0.,sigma=.25,epochs=2,batch_size=4,clip=.18,target_kl=.04,value_loss='mse')
        states=[]
        for effective in [False,True]:
            actor, value = copy.deepcopy(model), copy.deepcopy(critic)
            if effective:
                batch.update(motor_event=torch.zeros_like(old,dtype=torch.int8),motor_threshold=torch.zeros_like(old),
                             direct_credit=torch.randn(len(old)))
            torch.manual_seed(19)
            opt=torch.optim.Adam(actor.parameters(),lr=.001)
            vo=torch.optim.Adam(value.parameters(),lr=.001)
            stat=improve(args,actor,value,opt,vo,batch)
            states.append(([p.clone() for p in (*actor.parameters(),*value.parameters())],stat))
        for a,b in zip(states[0][0],states[1][0]):
            self.assertTrue(torch.equal(a,b))
        for k,v in states[0][1].items():
            self.assertEqual(v,states[1][1][k])

    def test_unsupported_motor_rejected(self):
        from upstream_env import EncoderFrameDeltaAction
        vec=SimpleNamespace(clip_actions=1.)
        term=object.__new__(EncoderFrameDeltaAction)
        term.cfg=SimpleNamespace(scale=1.,offset=0.,clip_to_joint_limits=True)
        term._ema_enabled=False
        term.forced_raw=None
        term._delta_max=torch.tensor([.07,.05])
        term._delta_min=-term._delta_max
        validate_motor(vec,term)
        for field, bad in [('_ema_enabled',True),('forced_raw',torch.zeros(2)),('_delta_min',torch.tensor([-.04,-.05]))]:
            good=getattr(term,field)
            setattr(term,field,bad)
            with self.assertRaises(ValueError):
                validate_motor(vec,term)
            setattr(term,field,good)
        vec.clip_actions=.5
        with self.assertRaises(ValueError):
            validate_motor(vec,term)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
