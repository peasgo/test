import unittest

import torch

from s9_replay_sensor import ReplayWristSensor, capture_errors
from so3_rgb_task import matrix_to_rot6d, rot6d_to_matrix, so3_exp, state_slices_rot6d


class TestWristSensor(unittest.TestCase):
    def test_delayed_packets_recover_capture_error_and_missing_frames(self):
        sl = state_slices_rot6d(21)
        state = torch.zeros(5, 1, sl.dim)
        capture = so3_exp(torch.tensor([[.1, 0., 0.]]))[0]
        rot = so3_exp(torch.tensor([[0., 0., .2*i] for i in range(5)]))
        state[:, 0, sl.or6] = matrix_to_rot6d(rot)
        state[:, 0, sl.oq] = torch.arange(5.)[:, None]
        observations = torch.zeros(4, 1, 53)
        for t in (0, 2):
            packet = observations[t+1, 0, -11:]
            packet[:3] = (state[t, 0, sl.oq] + .005) / .05
            packet[3:9] = matrix_to_rot6d(capture @ rot[t])
            packet[9:] = torch.tensor([1., .2])
        observations[2] = observations[1]
        observations[2, 0, -1] = .4
        data = dict(meta=dict(schema='s9_physical_replay_v1', object_id=torch.tensor([7]), seed=123, step_dt=.05),
                    state=state, sensors=observations, active=torch.ones(4, 1, dtype=torch.bool))
        _, [(obj, trace)] = capture_errors(data)
        self.assertEqual(obj, 7)
        self.assertEqual(trace[:, 9].tolist(), [1., 0., 1.])
        torch.testing.assert_close(trace[[0, 2], :3], torch.full((2, 3), .005))
        torch.testing.assert_close(rot6d_to_matrix(trace[[0, 2], 3:9]), capture.expand(2,-1,-1))
        data['meta']['wrist_source'] = 'replayed_capture_errors'
        with self.assertRaisesRegex(ValueError, 'rendered'):
            capture_errors(data)

    def test_sensor_preserves_sequences_and_resets_by_object(self):
        traces = []
        for i in range(24):
            x = torch.zeros(3, 10)
            x[:, 0] = i
            x[:, 1] = torch.arange(3.)
            x[:, 3:9] = matrix_to_rot6d(torch.eye(3))
            x[:, 9] = torch.tensor([1, 0, 1])
            traces.append((i, x))
        sensor = ReplayWristSensor(traces)
        meshes, pos, rotation = torch.tensor([2, 3]), torch.zeros(2, 3), torch.eye(3).repeat(2, 1, 1)
        cap, valid = sensor.capture(pos, rotation, meshes, torch.ones(2, dtype=torch.bool))
        torch.testing.assert_close(cap[:, 0] * .05, meshes.float())
        self.assertTrue(valid.all())
        cap, valid = sensor.capture(pos, rotation, meshes, torch.tensor([False, True]))
        self.assertEqual(valid.tolist(), [False, True])
        self.assertEqual(cap[0].abs().sum().item(), 0)


if __name__ == '__main__':
    unittest.main()
