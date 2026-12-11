import unittest
from types import SimpleNamespace
import torch
from s9_rgbd_actor import S9RGBDActor
from s9_synergy import CategoricalSynergyHead, OptionValueHead, SynergyHead, SynergyStream, VisualRouteHead
from so3_rgb_task import matrix_to_rot6d, so3_exp
from train_s9_synergy_ppo import Decisions

NAMES = tuple('left_'+finger+'_'+joint for finger in ('thumb','index','middle','ring','little')
              for joint in (('CMC','AA','MCP','PIP','DIP') if finger=='thumb' else ('AA','MCP','PIP','DIP')))


class PersistentActions(unittest.TestCase):
    def setup_controller(self):
        torch.manual_seed(182)
        linear = torch.nn.Linear(489,21)
        controller=SimpleNamespace(joint_names=NAMES,synergy_head=SynergyHead(489,NAMES,3,.6),
                                   normalized_observation=lambda x:x,action_logits=linear,synergy_stream=SynergyStream())
        return controller

    def test_zero_init_matches_base_and_loaded_head(self):
        c=self.setup_controller()
        obs=torch.randn(3,489)
        obs[:,451]=1.
        reset=torch.ones(3,dtype=torch.bool)
        for tick in range(10):
            act,_=c.synergy_stream.step(c,obs+0.01*tick,reset if tick==0 else ~reset)
            self.assertTrue(torch.equal(act.view(torch.int32),c.action_logits(obs+0.01*tick).tanh().view(torch.int32)))
        saved=c.synergy_head.checkpoint()
        other=SynergyHead.from_checkpoint(489,NAMES,saved,'cpu')
        self.assertTrue(torch.equal(other(obs),c.synergy_head(obs)))

    def test_holder_observes_each_frame_with_async_reset_and_optical_missing(self):
        c=self.setup_controller()
        with torch.no_grad():
            c.synergy_head.net[-1].bias.fill_(.5)
        active=torch.tensor([True,True])
        obs=torch.zeros(2,489)
        obs[:,451]=1.
        starts=[]
        actions=[]
        for t in range(7):
            obs[:,0]=float(t)
            obs[0,451]=float(t>0)
            reset=torch.tensor([t==0,t in (0,2)])
            act,decision=c.synergy_stream.step(c,obs,reset,active=active)
            starts.append([] if decision is None else decision[0].tolist())
            actions.append(act.clone())
        self.assertEqual(starts,[[1],[0],[1],[],[0],[1],[]])
        self.assertFalse(torch.equal(actions[2][0],actions[3][0]))

    def test_expired_vision_and_goal_replacement_clear_offsets(self):
        c=self.setup_controller()
        with torch.no_grad():
            c.synergy_head.net[-1].bias.fill_(1.)
        obs=torch.zeros(2,489)
        obs[:,451]=1.
        reset=torch.tensor([True,True])
        for tick in range(6):
            if tick==1:
                obs[0,451]=0.
            action,_=c.synergy_stream.step(c,obs,reset if tick==0 else ~reset)
            if tick>=3:
                self.assertTrue(torch.equal(action[0],c.action_logits(obs).tanh()[0]))
            self.assertTrue(c.synergy_stream.offset[1].abs().max()>0)
        c.synergy_stream.reset(torch.tensor([1]))
        self.assertEqual(c.synergy_stream.remaining.tolist(),[0,0])
        self.assertEqual(c.synergy_stream.offset.abs().max().item(),0.)
        c.synergy_stream.reset()
        self.assertIsNone(c.synergy_stream.offset)

    def test_terminal_return_and_last_short_window(self):
        decisions=Decisions(.5)
        ids=torch.tensor([0,1])
        features=torch.zeros(2,489)
        means=torch.zeros(2,7)
        decisions.rows=[(0,ids,features,torch.ones(2),means,means),
                        (3,ids[1:],features[:1],torch.ones(1),means[:1],means[:1])]
        for r,a in [([1.,2.],[True,True]),([3.,4.],[True,True]),([9.,6.],[False,True]),([8.,7.],[False,True])]:
            decisions.record(torch.tensor(r),torch.tensor(a))
        self.assertEqual(decisions.batch()[-1].tolist(),[4.,19.,7.])

    def test_categorical_checkpoint_keeps_native_prefix_and_holds_a_selected_action(self):
        controller = self.setup_controller()
        head = CategoricalSynergyHead(489, NAMES, period=2, start_tick=2)
        with torch.no_grad():
            head.net[-1].bias[15] = 5.
        controller.synergy_head = SynergyHead.from_checkpoint(489, NAMES, head.checkpoint(), 'cpu')
        torch.testing.assert_close(controller.synergy_head.menu, head.menu, atol=0., rtol=0.)
        obs = torch.zeros(2, 489)
        obs[:, 451] = 1.
        native = controller.action_logits(obs).tanh()
        for tick in range(6):
            reset = torch.tensor([tick == 0, tick in (0, 3)])
            action, decision = controller.synergy_stream.step(controller, obs, reset)
            if tick < 2:
                self.assertIsNone(decision)
                torch.testing.assert_close(action, native, atol=0., rtol=0.)
            elif tick in (2, 4):
                self.assertEqual(decision[3].tolist(), [15, 15] if tick == 2 else [15])
                self.assertFalse(torch.equal(action[0], native[0]))
            if tick in (3, 4):
                torch.testing.assert_close(action[1], native[1], atol=0., rtol=0.)

    def test_visual_routes_keep_native_prefix_near_targets_and_followup_ticks(self):
        c = self.setup_controller()
        head = VisualRouteHead(489, NAMES, period=4, start_tick=2, route_ticks=2)
        c.synergy_head = head
        obs = torch.zeros(2, 489)
        obs[:, 451] = 1.
        relative = matrix_to_rot6d(so3_exp(torch.tensor([[120., 0., 0.], [30., 0., 0.]]).deg2rad()))
        obs[:, 453:459] = obs[:, 459:465] = relative
        native = c.action_logits(obs).tanh()
        direct, _ = head.route_input(obs[:1], torch.tensor([1]))
        left, _ = head.route_input(obs[:1], torch.tensor([2]))
        right, _ = head.route_input(obs[:1], torch.tensor([3]))
        direct_expected = matrix_to_rot6d(so3_exp(torch.tensor([[60., 0., 0.]]).deg2rad()))
        torch.testing.assert_close(direct[:, -30:-24], direct_expected)
        self.assertFalse(torch.equal(left[:, -30:-24], right[:, -30:-24]))
        with torch.no_grad():
            head.net[-1].bias[2] = 5.
        c.synergy_head = SynergyHead.from_checkpoint(489, NAMES, head.checkpoint(), 'cpu')
        for tick in range(5):
            action, decision = c.synergy_stream.step(c, obs, torch.tensor([tick == 0, tick == 0]))
            if tick == 2:
                self.assertEqual(decision[0].tolist(), [0])
                self.assertEqual(decision[3].tolist(), [2])
            else:
                self.assertIsNone(decision)
            if tick in (2, 3):
                torch.testing.assert_close(action[0], c.action_logits(left).tanh()[0])
                self.assertTrue(torch.equal(action[1], native[1]))
            else:
                self.assertTrue(torch.equal(action, native))

    def test_matched_route_only_chooses_at_the_trained_tick(self):
        controller = self.setup_controller()
        head = VisualRouteHead(489, NAMES, period=3, start_tick=2, route_ticks=2, once=True)
        with torch.no_grad():
            head.net[-1].bias[1] = 5.
        controller.synergy_head = SynergyHead.from_checkpoint(489, NAMES, head.checkpoint(), 'cpu')
        obs = torch.zeros(2, 489)
        obs[:, 453:459] = obs[:, 459:465] = matrix_to_rot6d(
            so3_exp(torch.tensor([[120., 0., 0.]]).deg2rad()))
        choices = []
        for tick in range(8):
            obs[:, 451] = torch.tensor([1., float(tick != 2)])
            action, decision = controller.synergy_stream.step(controller, obs, torch.full((2,), tick == 0))
            choices.append(None if decision is None else decision[0].tolist())
            torch.testing.assert_close(action[1], controller.action_logits(obs)[1].tanh(), atol=0., rtol=0.)
        self.assertEqual(choices, [None, None, [0], None, None, None, None, None])

    def test_option_replay_preserves_async_boundaries_and_terminal_rewards(self):
        decisions = Decisions(.5, record_option_steps=True)
        obs, logits = torch.zeros(2, 489), torch.zeros(2, 19)
        time_left = torch.ones(2)
        decisions.rows = [(0, torch.tensor([0, 1]), obs, time_left, logits, torch.tensor([2, 3])),
                          (3, torch.tensor([1]), obs[:1], time_left[:1], logits[:1], torch.tensor([4]))]
        for t in range(5):
            active = torch.tensor([t < 2, t < 5])
            values = torch.tensor([float(t + 1), 2.])
            hit = torch.tensor([t == 1, False])
            fall = torch.tensor([False, t == 4])
            decisions.record(values, active)
            decisions.record_step(active, values, hit, fall, fall)
        replay = decisions.option_replay(decisions.batch())
        self.assertEqual(replay['next_index'].tolist(), [-1, 2, -1])
        self.assertEqual(replay['ticks'].tolist(), [2, 3, 2])
        self.assertEqual(replay['reward'].tolist(), [3., 6., 4.])
        self.assertEqual(replay['hit'].tolist(), [True, False, False])
        self.assertEqual(replay['drop'].tolist(), [False, False, True])

    def test_option_value_requires_both_critics_to_improve_on_nominal(self):
        controller = self.setup_controller()
        head = OptionValueHead(489, NAMES, period=2, strength=.6, start_tick=2, horizon=10, margin=.025)
        with torch.no_grad():
            for critic in head.critics:
                critic[-1].weight.zero_()
                critic[-1].bias.zero_()
                critic[-1].bias[3] = .25
            head.critics[1][-1].bias[3] = -.25
        controller.synergy_head = SynergyHead.from_checkpoint(489, NAMES, head.checkpoint(), 'cpu')
        obs = torch.zeros(1, 489)
        obs[:, 451] = 1.
        reset = torch.ones(1, dtype=torch.bool)
        for tick in range(5):
            if tick == 3:
                with torch.no_grad():
                    controller.synergy_head.critics[1][-1].bias[3] = .25
            action, decision = controller.synergy_stream.step(controller, obs, reset if tick == 0 else ~reset)
            if tick < 4:
                torch.testing.assert_close(action, controller.action_logits(obs).tanh(), atol=0., rtol=0.)
            else:
                self.assertEqual(decision[3].tolist(), [3])

if __name__=='__main__':
    unittest.main()
