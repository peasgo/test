"""Deterministic checks on the optional QR reward adjustment."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from so3_rgb_task import REW_NAMES
from s9_progress_reward import progress_reward_delta, rotation_progress_during_shift


class ProgressRewardTest(unittest.TestCase):
    def test_near_far_and_reverse(self):
        task=SimpleNamespace(dt=.05,w_prog=15.,omega_clip=2.5,w_align=.5)
        error=torch.tensor([10.,30.,70.,70.,70.,25.]).deg2rad()
        prev=error+torch.tensor([.01,0.,-1.,-1.,.3,0.])
        drift=torch.tensor([0.,0.,0.,.06,.06,0.])
        gate=.25+.75*torch.sigmoid((.025-drift)/.005)
        alive=.6*gate
        linear=.5*(1-error/math.pi)*gate
        precision=2.5*torch.exp(-(error/.35).square())*gate
        original=15.*((prev-error)/.05).clamp(-2.5,2.5)*gate
        rates=torch.zeros((len(error),len(REW_NAMES)))
        rates[:,REW_NAMES.index('rot_progress')]=original
        rates[:,REW_NAMES.index('rot_align')]=linear+precision
        rates[:,REW_NAMES.index('alive_bonus')]=alive
        delta=progress_reward_delta(rates,prev,error,drift,task)
        self.assertEqual(float(delta[0]),0.)
        selected=rates.sum(-1)+delta
        self.assertAlmostEqual(float(selected[1]),float(precision[1]),places=5)
        torch.testing.assert_close(selected[2:4]-precision[2:4],torch.full((2,),-3.*2.5*15.),atol=2e-5,rtol=0.)
        self.assertAlmostEqual(float(selected[4]-precision[4]),float(original[4]),places=5)
        self.assertAlmostEqual(float(delta[5]),float(-.5*(alive[5]+linear[5])),places=5)

    def test_translation_restores_only_positive_nonterminal_rotation(self):
        drift = torch.tensor([.025, .035, .045, .055, .065, .025, .025])
        gate = .25 + .75 * torch.sigmoid((.025 - drift) / .005)
        original_ungated = torch.tensor([2., 2., 2., 2., 2., -2., 2.])
        rates = torch.zeros((len(drift), len(REW_NAMES)))
        rates[:, REW_NAMES.index('rot_progress')] = original_ungated * gate
        done = torch.tensor([False, False, False, False, False, False, True])
        restored = rotation_progress_during_shift(rates, drift, done)
        expected = original_ungated * (1. - gate) * torch.tensor([1., 1., .5, 0., 0., 0., 0.])
        torch.testing.assert_close(restored, expected)

    def test_symmetric_rotation_treats_detour_as_net_angle_change(self):
        task = SimpleNamespace(dt=.05, w_prog=15., omega_clip=2.5, w_align=.5)
        angles = torch.tensor([45., 55., 55., 50., 45.]).deg2rad()
        drift = torch.tensor([.035, .055, .040, 0.])
        gate = .25 + .75 * torch.sigmoid((.025 - drift) / .005)
        rates = torch.zeros((len(drift), len(REW_NAMES)))
        progress = REW_NAMES.index('rot_progress')
        speed = (angles[:-1] - angles[1:]) / task.dt
        rates[:, progress] = task.w_prog * speed.clamp(-task.omega_clip, task.omega_clip) * gate
        rates[:, REW_NAMES.index('alive_bonus')] = .6 * gate
        rates[:, REW_NAMES.index('rot_align')] = task.w_align * (1. - angles[1:] / math.pi) * gate
        rates[:, REW_NAMES.index('pos_drift')] = -.19

        adjusted = rates.sum(-1) + progress_reward_delta(
            rates, angles[:-1], angles[1:], drift, task, symmetric_rotation=True)
        angular = (adjusted + .19) * task.dt
        torch.testing.assert_close(angular, task.w_prog * (angles[:-1] - angles[1:]), atol=1e-6, rtol=0.)
        torch.testing.assert_close(angular.sum(), torch.zeros(()), atol=1e-6, rtol=0.)


if __name__=='__main__':
    unittest.main()
