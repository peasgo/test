from io import BytesIO
import unittest
from unittest.mock import MagicMock, patch

import torch

from s9_rgbd_actor import S9RGBDActor
from fit_s9_position_calibration import examples
from s9_image_tracked_wrist import CONFIG, WRIST_SOURCE, TrackedWristSensor
from s9_replay_sensor import capture_errors
from so3_rgb_task import matrix_to_rot6d


def full_read(frame, *, reuse_wrist_features):
    assert not reuse_wrist_features
    position = .05 * frame[:, :3, 0, 0].clone()
    rotation = torch.eye(3).expand(len(frame), -1, -1).clone()
    valid = frame[:, 3, 0, 0] != .5
    return position, rotation, valid


def local_read(optics, frame, previous_rotation, mesh):
    jump = frame[:, 2, 0, 0] == .25
    packet = torch.cat((frame[:, :3, 0, 0], matrix_to_rot6d(previous_rotation)), 1)
    return packet, previous_rotation, ~jump, jump


class TestImageTrackedWrist(unittest.TestCase):
    def setUp(self):
        self.controller = S9RGBDActor.__new__(S9RGBDActor)
        self.controller.history = None
        self.controller.shape_residual = False
        self.controller.delay, self.controller.expiry_ticks = 1, 5
        self.mesh = torch.tensor([3, 8, 1])
        self.controller._target_image_shape = torch.eye(24)[self.mesh]
        self.optics = MagicMock(side_effect=full_read)
        self.optics.vision.backend.batch_size = 2
        self.controller.optics = self.optics
        self.sensor = TrackedWristSensor()
        self.active = torch.ones(3, dtype=torch.bool)
        self.frame = torch.ones(3, 4, 96, 128)
        self.frame[:, 0, 0, 0] = torch.tensor([.1, .2, .3])
        self.local = self.enterContext(patch('s9_image_tracked_wrist.local_capture', side_effect=local_read))

    def observe(self, frame, tick, *, reset=None, active=None):
        if reset is None:
            reset = self.active if tick == 0 else ~self.active
        if active is None:
            active = self.active
        goal = torch.tensor([[1., 0., 0., 0.]]).expand(3, -1)
        obs = self.sensor.observe(self.controller, lambda: frame, torch.zeros(3, 420), goal, reset, active, tick)
        return obs[:, 442:453]

    def test_black_nonfinite_and_missing_frames_force_new_anchors(self):
        self.sensor.capture(self.optics, self.frame, self.mesh, self.active, self.active)
        frame = self.frame.clone()
        frame[0] = 0.
        frame[1, 0, 11, 19] = torch.nan
        self.optics.reset_mock()
        packet, good, diag = self.sensor.capture(self.optics, frame, self.mesh, ~self.active, self.active)
        self.assertEqual(good.tolist(), [False, False, True])
        self.assertTrue(torch.isfinite(packet).all())
        self.assertEqual(packet[:2].count_nonzero().item(), 0)
        self.assertEqual(diag['local'].tolist(), [False, False, True])
        self.optics.assert_not_called()
        self.assertEqual(self.local.call_args.args[-1].tolist(), [1])

        _, good, diag = self.sensor.capture(self.optics, self.frame, self.mesh, ~self.active, self.active)
        self.assertTrue(good.all())
        self.assertEqual(diag['full'].tolist(), [True, True, False])
        self.local.reset_mock()
        self.optics.reset_mock()
        packet, good, diag = self.sensor.capture(self.optics, None, self.mesh, ~self.active, self.active)
        self.assertFalse(good.any())
        self.assertEqual(packet.count_nonzero().item(), 0)
        self.assertFalse(diag['full'].any())
        self.optics.assert_not_called()
        self.local.assert_not_called()
        _, good, diag = self.sensor.capture(self.optics, self.frame, self.mesh, ~self.active, self.active)
        self.assertTrue((good & diag['full']).all())

    def test_local_rejection_uses_same_frame_full_result_and_reanchors(self):
        self.sensor.capture(self.optics, self.frame, self.mesh, self.active, self.active)
        frame = self.frame.clone()
        frame[:2, 2, 0, 0] = .25  # First two rows reject local registration.
        frame[1, 3, 0, 0] = .5    # Full readout also rejects the second row.
        packet, good, diag = self.sensor.capture(self.optics, frame, self.mesh, ~self.active, self.active)
        self.assertEqual(diag['rejected'].tolist(), [True, True, False])
        self.assertTrue(torch.equal(diag['jump'], diag['rejected']))
        self.assertTrue(torch.equal(diag['full'], diag['rejected']))
        self.assertEqual(good.tolist(), [True, False, True])
        self.assertEqual(packet[1].count_nonzero().item(), 0)
        torch.testing.assert_close(packet[0, :3], frame[0, :3, 0, 0])
        _, _, diag = self.sensor.capture(self.optics, self.frame, self.mesh, ~self.active, self.active)
        self.assertEqual(diag['full'].tolist(), [False, True, False])

    def test_asynchronous_reset_and_new_target_class_clear_queued_object(self):
        self.observe(self.frame, 0)
        self.assertTrue(self.observe(self.frame, 1)[:, 9].bool().all())
        self.controller._target_image_shape[1] = torch.eye(24)[15]
        reset = torch.tensor([True, False, False])
        self.optics.reset_mock()
        self.local.reset_mock()
        new_frame = self.frame.clone()
        new_frame[:, 0, 0, 0] += .4
        latest = self.observe(new_frame, 2, reset=reset)
        self.assertEqual(latest[:, 9].bool().tolist(), [False, False, True])
        self.assertEqual(latest[:2, :9].count_nonzero().item(), 0)
        torch.testing.assert_close(self.optics.call_args.args[0], new_frame[:2])
        self.assertEqual(self.local.call_args.args[-1].tolist(), [1])
        arrived = self.observe(new_frame, 3)
        torch.testing.assert_close(arrived[:, 0], new_frame[:, 0, 0, 0])
        torch.testing.assert_close(arrived[:, 9:], torch.tensor([[1., .2]]).expand(3, -1))

    def test_last_seen_age_expiry_and_next_valid_capture(self):
        packets = []
        for tick in range(9):
            frame = self.frame if tick == 0 or tick >= 7 else None
            packets.append(self.observe(frame, tick)[0])
        latest = torch.stack(packets)
        self.assertEqual(latest[:, 9].bool().tolist(), [False, True, True, True, True, True, False, False, True])
        torch.testing.assert_close(latest[:, 10], torch.tensor([1., .2, .4, .6, .8, 1., 1., 1., .2]))
        self.assertEqual(latest[6:8, :9].count_nonzero().item(), 0)

    def test_seven_local_steps_between_full_reads_only_for_active_worlds(self):
        self.assertEqual(CONFIG['full_anchor_interval'], 8)
        ages = []
        frames = 0
        for tick in range(9):
            active = torch.tensor([True, tick < 4, tick == 0])
            self.observe(self.frame, tick, active=active)
            ages.append(self.sensor.age.clone())
            frames += int(active.sum())
        self.assertEqual(torch.stack(ages)[:, 0].tolist(), [0, 1, 2, 3, 4, 5, 6, 7, 0])
        stats = self.sensor.statistics(frames)
        self.assertEqual(stats['wrist_source'], WRIST_SOURCE)
        self.assertEqual((stats['valid_active_captures'], stats['active_captures']), (14, 14))
        self.assertEqual((stats['accepted_local'], stats['full_image_lookups'], stats['local_rejected']), (10, 4, 0))

    def test_source_rejected_by_sensor_and_calibration_fits(self):
        replay = dict(meta=dict(schema='s9_physical_replay_v1', wrist_source=WRIST_SOURCE))
        with self.assertRaisesRegex(ValueError, 'requires rendered'):
            capture_errors(replay)
        file = BytesIO()
        torch.save(replay, file)
        file.seek(0)
        with self.assertRaisesRegex(ValueError, 'live wrist images'):
            examples([file])


if __name__ == '__main__':
    unittest.main()
