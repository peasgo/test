import unittest
from types import SimpleNamespace

import torch

from s9_grasp_acquisition import DIGITS, GraspAcquisition


class Model:
    def __init__(self):
        self.names = (['cube/cube_geom', 'cube/cube_visual', 'robot/left_hand_base_link_collision']
                      + [f'robot/left_{digit}_MCP_Link_collision' for digit in DIGITS]
                      + ['robot/left_index_DIP_Link_collision', 'robot/left_ring_visual'])
        self.ngeom = len(self.names)
        self.geom_contype = [1] * self.ngeom
        self.geom_contype[1] = self.geom_contype[-1] = 0
        self.geom_conaffinity = self.geom_contype

    def geom(self, index):
        return SimpleNamespace(name=self.names[index])


class GraspTest(unittest.TestCase):
    def setUp(self):
        self.data = SimpleNamespace(nacon=torch.tensor([0]), contact=SimpleNamespace())
        env = SimpleNamespace(sim=SimpleNamespace(mj_model=Model(), data=self.data), device='cpu', num_envs=2)
        self.grip = GraspAcquisition(env, 0, dt=.05)
        self.live = torch.tensor([True,True])

    def frames(self, rows):
        rows = torch.tensor(rows, dtype=torch.float64).reshape(-1,4)
        self.data.nacon[0] = len(rows)
        self.data.contact.geom = rows[:,:2].int()
        self.data.contact.worldid = rows[:,2].int()
        self.data.contact.dist = rows[:,3].float()

    def test_geoms_worlds_and_penetration(self):
        self.frames([(0,4,0,-.001), (8,0,0,-.0001), (1,5,0,-.001),
                     (0,2,0,-.005), (0,9,0,-.001), (3,5,0,-.001),
                     (0,6,0,.0001), (0,7,0,-.000001), (3,0,1,-.002),
                     (3,0,2,-.002), (-1,0,1,-.002), (0,90,0,-.001)])
        self.assertEqual(self.grip.contacts().tolist(),[[False,True,False,False,False],[True,False,False,False,False]])
        self.data.nacon.fill_(0)
        self.assertFalse(self.grip.contacts().any())

    def test_stability_reset_and_reward_cap(self):
        self.frames([(0,4,0,-.001),(0,5,0,-.001),(0,3,1,-.001),(4,0,1,-.001)])
        self.assertEqual(self.grip.step(0,self.live).tolist(),[0,0])
        self.assertEqual(self.grip.step(1,self.live).tolist(),[0,0])
        self.assertEqual(self.grip.step(2,torch.tensor([True,False])).tolist(),[1.5,0])
        self.assertEqual(self.grip.step(3,self.live).tolist(),[0,0])
        self.assertEqual(self.grip.step(4,self.live).tolist(),[0,0])
        self.assertEqual(self.grip.step(5,self.live).tolist(),[0,2])
        self.frames([(0,4,0,-.001),(0,3,0,-.001)])
        self.assertEqual(self.grip.step(6,self.live).tolist(),[0,0])
        self.assertEqual(self.grip.step(7,self.live).tolist(),[0,0])
        self.assertEqual(self.grip.step(8,self.live).tolist(),[.5,0])
        self.frames([])
        self.grip.step(9,self.live)
        self.frames([(0,4,0,-.001),(0,3,0,-.001)])
        for t in range(10,33):
            self.assertEqual(self.grip.step(t,self.live).tolist(),[0,0])
        self.assertEqual(self.grip.summary(torch.tensor([0,1]))['mean_bonus'],2.)

    def test_two_frames_before_deadline_give_no_reward(self):
        self.frames([(0,4,0,-.001),(0,3,0,-.001)])
        for t in (28,29,30):
            self.assertEqual(self.grip.step(t,self.live).tolist(),[0,0])
        self.assertFalse(self.grip.pair.any())
