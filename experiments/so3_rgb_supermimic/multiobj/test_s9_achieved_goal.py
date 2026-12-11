"""Regression checks for goal-only donor sampling on the near-target curriculum."""
import hashlib
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from s9_achieved_goal import AchievedGoalBank
import train_s9_rgbd_ppo as ppo


def quaternion(degrees, axis):
    half = np.deg2rad(degrees)/2
    return np.array([np.cos(half), *(np.sin(half)*np.asarray(axis))], dtype=np.float32)


def sample_bank(path):
    axes = ([1.,0.,0.], [1.,0.,0.], [0.,1.,0.], [0.,1.,0.], [0.,0.,1.])
    q = np.stack([quaternion(35., a) for a in axes])
    # Shape 6 has two well-supported +x donors, one +y singleton falls back in sector selection.
    sh = np.array([6,6,6,17,17])
    np.savez(path, seed=np.arange(20,25), world=np.arange(5), update=np.full(5,17),
             shape=sh, opening_q=np.tile(np.array([1,0,0,0],np.float32),(5,1)),
             opening_p=np.zeros((5,3),np.float32), opening_j=np.zeros((5,21),np.float32),
             achieved=np.repeat(q[:,None],3,axis=1), ok=np.ones((5,3),bool))


def inputs(count):
    raw = torch.zeros(count,76)
    raw[:,66] = 1.
    objects = torch.full((count,),6,dtype=torch.long)
    uniform = torch.zeros(count,3)
    uniform[:,2] = -1
    theta = torch.full((count,),35.).deg2rad()
    curriculum = torch.ones(count,dtype=torch.bool)
    return raw,objects,uniform,theta,curriculum


class TestAchievedGoal(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/'bank.npz'
        sample_bank(self.path)
        self.bank = AchievedGoalBank(self.path)

    def test_consistent_donor_sector_and_file_identity(self):
        self.assertEqual(self.bank.sha256,hashlib.sha256(self.path.read_bytes()).hexdigest())
        start,shape,original,angle,mask=inputs(3)
        existing=[v.clone() for v in (start,shape,original,angle,mask)]
        axes,log=self.bank.sample(start,shape,original,angle,mask,77123)
        torch.testing.assert_close(axes,torch.tensor([[1.,0.,0.]]).expand_as(axes),atol=1e-6,rtol=0)
        for before,after in zip(existing,(start,shape,original,angle,mask)):
            self.assertTrue(torch.equal(before,after))
        counts=log.summary(torch.tensor([True,False,True]))
        self.assertEqual(counts['attempted'],3)
        self.assertEqual(counts['replaced'],3)
        self.assertEqual(counts['fallback'],0)
        self.assertEqual(counts['successful'],2)

    def test_curriculum_opt_in_shape_and_angle_scope_and_fallback(self):
        start,shape,original,angle,mask=inputs(8)
        mask[1]=False               # same angle and supported donor, full-angle replica
        shape[2]=4                  # absent shape
        angle[3]=np.deg2rad(24.9)
        angle[4]=np.deg2rad(45.1)
        start[5,63]=.02             # eligible request, no sufficiently close physical opening
        angle[6]=np.deg2rad(25.)    # in-range, no matching achieved angle
        angle[7]=np.deg2rad(45.)
        axes,log=self.bank.sample(start,shape,original,angle,mask,15871)
        self.assertTrue(torch.equal(axes[1:],original[1:]))
        torch.testing.assert_close(axes[0],torch.tensor([1.,0.,0.]))
        counts=log.summary(torch.tensor([True,True,True,True,True,True,False,False]))
        self.assertEqual((counts['attempted'],counts['replaced'],counts['fallback'],counts['successful']),(4,1,3,2))
        self.assertEqual(counts['by_shape']['6']['attempted'],4)

    def test_no_global_rng_consumption_and_world_local_choice(self):
        state=inputs(10)
        state[1][:]=17
        seed=49217
        cpu=torch.get_rng_state().clone()
        numpy=np.random.get_state()
        py=random.getstate()
        all_axes,all_log=self.bank.sample(*state,seed)
        self.assertTrue(torch.equal(torch.get_rng_state(),cpu))
        self.assertEqual(random.getstate(),py)
        n2=np.random.get_state()
        self.assertEqual(numpy[0],n2[0]);np.testing.assert_array_equal(numpy[1],n2[1])
        self.assertEqual(numpy[2:],n2[2:])
        state[4][:5]=False
        some,some_log=self.bank.sample(*state,seed)
        self.assertTrue(torch.equal(all_axes[5:],some[5:]))
        self.assertTrue(torch.equal(some[:5],state[2][:5]))
        self.assertTrue(torch.equal(self.bank.sample(*state,seed)[0],some))
        self.assertEqual(all_log.summary(torch.ones(10,dtype=torch.bool))['attempted'],10)
        self.assertEqual(some_log.summary(torch.ones(10,dtype=torch.bool))['attempted'],5)

    def test_zero_allowed_and_multiple_shape_accounting(self):
        st=inputs(5)
        st[1][2:4]=17
        st[0][1,0:21]=.15
        st[0][3,63]=.02
        st[4][4]=False
        won=torch.tensor([True,False,False,True,True])
        _,log=self.bank.sample(*st,292)
        data=log.summary(won)
        self.assertEqual((data['attempted'],data['replaced'],data['fallback'],data['successful']),(4,2,2,2))
        self.assertEqual((data['replaced_successful'],data['fallback_successful']),(1,1))
        self.assertEqual([row['world'] for row in data['attempts']],[0,1,2,3])
        for i,row in enumerate(data['attempts']):
            self.assertEqual(row['shape'],int(st[1][i]))
            self.assertEqual(row['success'],bool(won[i]))
            self.assertAlmostEqual(row['angle_deg'],35.,places=4)
            self.assertEqual(row['uniform_axis'],st[2][i].tolist())
        for shape,by_hit in [('6',(1,0)),('17',(0,1))]:
            r=data['by_shape'][shape]
            self.assertEqual((r['attempted'],r['replaced'],r['fallback'],r['successful']),(2,1,1,1))
            self.assertEqual((r['replaced_successful'],r['fallback_successful']),by_hit)
        st[4].zero_()
        sampled,no_attempts=self.bank.sample(*st,292)
        self.assertTrue(torch.equal(sampled,st[2]))
        empty=no_attempts.summary(won)
        self.assertEqual((empty['attempted'],empty['replaced'],empty['fallback'],empty['successful']),(0,0,0,0))

    def test_preserved_signed_sector_precedes_global_donor_support(self):
        start,shape,axes,angle,mask=inputs(3)
        axes[:]=torch.nn.functional.normalize(torch.tensor([[.15,1.,0.],[-1.,0.,0.],[1.,.18,0.]]),dim=-1)
        unconstrained,_=self.bank.sample(start,shape,axes,angle,mask,554)
        constrained,log=self.bank.sample(start,shape,axes,angle,mask,554,preserve_sector=True)
        torch.testing.assert_close(unconstrained,torch.tensor([[1.,0.,0.]]).expand_as(axes))
        torch.testing.assert_close(constrained,torch.tensor([[0.,1.,0.],[-1.,0.,0.],[1.,0.,0.]]))
        rows=log.summary(torch.tensor([True,False,False]))['attempts']
        self.assertEqual([r['fallback'] for r in rows],[False,True,False])

    def test_only_adjacent_physical_poses_from_valid_ticks_are_eligible(self):
        with np.load(self.path) as archive:
            data=dict(archive)
        data['ok'][:]=[True,False,True]
        np.savez(self.path,**data)
        bank=AchievedGoalBank(self.path)
        st=inputs(2)
        st[0][0,66]=-1
        replaced,log=bank.sample(*st,551)
        self.assertTrue(torch.equal(replaced,st[2]))
        rows=log.summary(torch.tensor([True,False]))['attempts']
        for row in rows:
            self.assertTrue(row['fallback'])
            self.assertGreater(row['matched_starts'],0)
            self.assertEqual(row['eligible_donors'],0)

    def test_without_option_collect_constructs_original_sampled_rotation(self):
        n,seed,u=96,989197,3
        raw,*_=inputs(n)
        for curriculum in (None, ppo.ShapeGoalCurriculum(180.,allow_nearer=True)):
            objects=SimpleNamespace(obj_idx=torch.arange(n)%24)
            args=SimpleNamespace(device='cpu',worlds=n,seed=seed,min_goal_deg=25.,max_goal_deg=180.)
            env=SimpleNamespace(episode_length_buf=torch.zeros(n))
            vec=SimpleNamespace(reset=Mock(),get_observations=lambda:{'actor':torch.zeros(n,420)})
            model=(env,vec,SimpleNamespace(nj=21),None,None,None,None,objects,None)
            generator=torch.Generator().manual_seed(seed+9973*u+937)
            expected_axis=torch.nn.functional.normalize(torch.randn(n,3,generator=generator),dim=-1)
            p=torch.rand(n,generator=generator)
            if curriculum is None:
                lower,upper=25.,180.
            else:
                upper,_=curriculum.sample_ceiling(objects.obj_idx,u,axes=expected_axis)
                lower=curriculum.lower_bound(25.,upper)
            expected_angle=(lower+p*(upper-lower)).deg2rad()
            class Captured(Exception):
                pass
            captured=[]
            def capture(a,angle):
                captured.append((a,angle))
                raise Captured
            with patch.object(ppo,'seed_all'), patch.object(ppo.record,'read_state',return_value=raw), patch.object(ppo,'axis_angle_quat',capture):
                with self.assertRaises(Captured):
                    next(ppo.collect(args,SimpleNamespace(history=None),None,model,None,None,u,curriculum))
            self.assertTrue(torch.equal(captured[0][0],expected_axis))
            self.assertTrue(torch.equal(captured[0][1],expected_angle))


if __name__=='__main__':
    unittest.main()
