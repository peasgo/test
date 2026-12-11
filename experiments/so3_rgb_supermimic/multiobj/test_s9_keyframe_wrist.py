import unittest
from unittest.mock import patch

import torch

from test_s9_hybrid_wrist import make_controller, make_traces
from s9_keyframe_wrist import KeyframeWristSensor
from s9_replay_sensor import ReplayWristSensor, capture_errors
from so3_rgb_task import matrix_to_rot6d


class KeyframeTests(unittest.TestCase):
    def prepare(self, missing=False):
        self.traces = make_traces(alternatives=2)
        for _, trace in self.traces:
            trace[:, :3] = .007
            if missing:
                trace[1:7, 9] = 0
        self.controller = make_controller()
        self.goal = self.controller.encode_goal(torch.tensor([2., 3.]).reshape(2,1,1,1), cache_shape=True)
        self.sensor = KeyframeWristSensor(ReplayWristSensor(self.traces), 4)
        self.sensor.reset_streams(613)
        self.physical = matrix_to_rot6d(torch.eye(3)).repeat(2, 1)
        self.image = torch.ones(2, 4, 96, 128)

    def observe(self, tick, reset, image, position=None):
        pos = torch.full((2,3), tick * .001) if position is None else position
        return self.sensor.observe(self.controller, image, pos, self.physical, torch.zeros(2,420), self.goal,
                                   torch.tensor(reset), torch.ones(2, dtype=torch.bool), tick)

    def test_scheduled_reads_and_asynchronous_reset(self):
        self.prepare();keys=[];packets=[]
        for t in range(10):
            def read():
                keys.append(t)
                if t == 4:
                    corrupt = self.image.clone();corrupt[0,0,0,0] = torch.nan
                    return corrupt
                return self.image
            self.observe(t,[t == 0,t in (0,2)],read)
            packets.append(self.controller.queue[:,-1].clone())
        packets=torch.stack(packets)
        self.assertEqual(keys,[0,4,8])
        torch.testing.assert_close(.05 * packets[1,:,0],torch.tensor([.051,.051]))
        # Only resetting world 1 at tick 2 drops its earlier optical anchor.
        torch.testing.assert_close(.05 * packets[2,:,0],torch.tensor([.052,.009]))
        self.assertEqual(packets[4,0].abs().sum().item(),0.)
        torch.testing.assert_close(.05 * packets[5,:,0],torch.tensor([.012,.051]))
        torch.testing.assert_close(.05 * packets[9,:,0],torch.tensor([.051,.051]))
        info=self.sensor.statistics(20)
        self.assertEqual((info['read_image_calls'],info['active_keyframe_attempts'],info['active_keyframe_valid']),(3,6,5))
        self.assertEqual(info['active_replay_position_fallbacks'],5)
        self.sensor.reset_streams(613)
        self.observe(1,[True,True],lambda:self.fail('off-grid camera access'))
        torch.testing.assert_close(self.controller.queue[:,-1,0],torch.full((2,),.008/.05))
        with self.assertRaises(ValueError):capture_errors(dict(meta=dict(schema='s9_physical_replay_v1',wrist_source=self.sensor.wrist_source)))

    def test_exactly_one_draw_each_tick_and_expiry(self):
        self.prepare(missing=True);reference=ReplayWristSensor(self.traces);reference.reset_streams(613)
        latest=[];shape=self.controller._target_image_shape.argmax(-1)
        with patch.object(self.sensor.replay,'sample',wraps=self.sensor.replay.sample) as draws:
            for t in range(10):
                reset=[t == 0,t == 0];obs=self.observe(t,reset,lambda:self.image)
                packet,valid=reference.capture(torch.zeros(2,3),torch.eye(3).repeat(2,1,1),shape,torch.tensor(reset))
                torch.testing.assert_close(packet[:,3:],self.controller.queue[:,-1,3:])
                torch.testing.assert_close(valid,self.controller.available[:,-1]);latest.append(obs[:,442:453])
            self.assertEqual(draws.call_count,10)
        received=torch.stack(latest)
        self.assertEqual(received[:9,0,9].bool().tolist(),[False,True,True,True,True,True,False,False,True])
        torch.testing.assert_close(received[:9,0,10],torch.tensor([1.,.2,.4,.6,.8,1.,1.,1.,.2]))
        self.assertFalse(received[6:8,0,:9].any())
        torch.testing.assert_close(reference.rng.get_state(),self.sensor.replay.rng.get_state())

    def test_changed_shape_missing_image_and_nonfinite_state(self):
        self.prepare();self.observe(0,[True,True],lambda:self.image)
        self.goal=self.controller.encode_goal(torch.tensor([5.,3.]).reshape(2,1,1,1),cache_shape=True)
        self.observe(1,[False,False],lambda:self.fail('off-grid camera access'))
        torch.testing.assert_close(self.controller.queue[:,-1,0],torch.tensor([.008/.05,.051/.05]))
        position=torch.zeros(2,3);position[1,0]=torch.inf
        self.observe(2,[False,False],lambda:self.fail('off-grid camera access'),position)
        self.assertFalse(self.controller.available[1,-1]);self.assertTrue(self.controller.queue.isfinite().all())
        self.observe(4,[False,False],lambda:None)
        self.assertFalse(self.controller.available[:,-1].any());self.assertFalse(self.sensor.has_anchor.any())


if __name__=='__main__':unittest.main()
