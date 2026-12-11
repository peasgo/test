"""Checks for selective, nonterminal, single re-issuance at the physical PPO boundary."""
import unittest
from types import SimpleNamespace

import torch

from train_s9_rgbd_ppo import SO3Task, SO3RGBTask, gae
from s9_continued_goal import CurriculumFollowup
from so3_rgb_task import matrix_to_rot6d, quat_to_matrix


class ContinuedGoalTest(unittest.TestCase):
    def test_only_live_first_curriculum_success_before_deadline(self):
        f=CurriculumFollowup(torch.ones(5),51)
        curriculum=torch.tensor([True,False,True,True,True])
        active=torch.tensor([True,True,True,False,True])
        reached=torch.tensor([True,True,True,True,False])
        terminated=torch.tensor([False,False,True,False,False])
        first,reissue=f.record(1,4,curriculum,active,reached,terminated,terminated,torch.zeros(5))
        self.assertTrue(first.all()); self.assertEqual(reissue.tolist(),[True,False,False,False,False])
        f.switch_tick[0]=2
        first2,reissue2=f.record(2,4,curriculum,active,reached,terminated,terminated,torch.zeros(5))
        self.assertFalse(first2[0]); self.assertTrue(f.hits[0]);self.assertFalse(reissue2.any())
        final=torch.ones_like(active)
        self.assertFalse(f.record(3,4,final,final,final,~final,~final,torch.zeros(5))[1].any())

    def test_only_issued_world_target_anchor_and_streak_change(self):
        task=SO3RGBTask(SO3Task(21,torch.zeros(21),torch.zeros(3),torch.tensor([1.,0.,0.,0.]),.05))
        s=torch.zeros(3,78)
        s[:,task.sl.or6]=matrix_to_rot6d(torch.eye(3)).repeat(3,1)
        s[:,task.sl.oq]=torch.tensor([[1.,2.,3.],[2.,1.,0.],[.4,.5,.6]])
        goal=torch.tensor([[1.,0.,0.,0.]]).repeat(3,1)
        code=goal.clone();g6=task.goal_rot6d(goal);anchor=task.anchor(s,goal)
        hold=torch.tensor([2.,2.,2.]);err=torch.tensor([.12,.15,.11]);origin=torch.zeros(3,3)
        ids=torch.tensor([1]); c=SimpleNamespace(class_cache=torch.eye(3),wrist=torch.rand(3,2,9))
        before=[x.clone() for x in (s,goal,code,g6,anchor,hold,err,origin,c.class_cache,c.wrist)]
        def read(q):return q
        c.encode_goal_rotation=read
        class Renderer:
            def render_goal_rgbd(self,objects,mats,q,cam_pos,cam_quat,**opts):
                self.matched=(objects.tolist(),mats.tolist(),cam_pos.tolist(),cam_quat.tolist())
                return q
        renderer=Renderer(); ptr=torch.arange(3)
        f=CurriculumFollowup(torch.ones(3),281)
        f.issue(ids,2,s,task,renderer,c,SimpleNamespace(obj_idx=ptr,mat_idx=ptr+3),ptr+6,ptr+9,
                goal,code,g6,anchor,hold,err,origin)
        self.assertEqual(renderer.matched,([1],[4],[7],[10]))
        untouched=torch.tensor([0,2])
        for x,old in zip((s,goal,code,g6,anchor,hold,err,origin,c.class_cache,c.wrist),before):
            self.assertTrue(torch.equal(x[untouched],old[untouched]))
        self.assertTrue(torch.equal(c.wrist,before[-1]) and torch.equal(c.class_cache,before[-2]))
        self.assertTrue(torch.equal(s,before[0]));self.assertEqual(f.switch_tick.tolist(),[-1,2,-1])
        self.assertTrue(torch.equal(code,goal)); self.assertEqual(hold.tolist(),[2.,0.,2.])
        torch.testing.assert_close(origin[ids],s[ids,task.sl.oq])
        torch.testing.assert_close(anchor[ids],task.anchor(s[ids],goal[ids]))
        torch.testing.assert_close(g6[ids],matrix_to_rot6d(quat_to_matrix(goal[ids])))

    def test_gae_tracks_a_continued_world_at_a_chunk_boundary(self):
        # Identical hit rewards; only one world takes another goal before this horizon ends.
        r=torch.tensor([[25.,25.]])
        a=gae(r,torch.zeros_like(r),torch.ones_like(r,dtype=torch.bool),.99,.97,
              torch.tensor([5.,5.]), torch.tensor([True,False]))
        torch.testing.assert_close(a,torch.tensor([[29.95,25.]]))


if __name__=='__main__':unittest.main()
