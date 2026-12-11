"""Check the capture-time semantics of the optional wrist translation calibration."""
import unittest
from unittest.mock import Mock

import torch

from s9_rgbd_actor import S9RGBDActor
from multiobj.s9_position_calibration import PositionCalibration


class TestPositionCalibration(unittest.TestCase):
    def test_bound_and_checkpoint_reload(self):
        model = PositionCalibration()
        rows = torch.randn(8, 9)
        joints = torch.randn(8, 42)
        shape = torch.eye(24)[:8]
        self.assertTrue(torch.equal(model(rows, joints, shape), torch.zeros(8, 3)))
        with torch.no_grad():
            model.net[-1].bias.fill_(100.)
        prediction = model(rows, joints, shape)
        torch.testing.assert_close(prediction.norm(dim=1), torch.full((8,), .030))
        restored = PositionCalibration.load(model.checkpoint(), 'cpu')
        torch.testing.assert_close(prediction, restored(rows, joints, shape), atol=0, rtol=0)

    def test_capture_uses_same_tick_joints_and_delays_only_position(self):
        def controller(calibration):
            ctrl = S9RGBDActor.__new__(S9RGBDActor)
            ctrl.position_calibration = calibration
            ctrl.shape_residual = False
            ctrl.delay, ctrl.expiry_ticks, ctrl.history = 1, 5, None
            ctrl._target_image_shape = torch.eye(24)[6:7]
            return ctrl
        calibration = Mock(return_value=torch.tensor([[.01, 0., -.005]]).expand(2,-1))
        raw, calibrated = controller(None), controller(calibration)
        joints = torch.arange(840).float().reshape(2,420)
        measurement = torch.arange(18).float().reshape(2,9)
        goal = torch.tensor([[1.,0.,0.,0.]]).expand(2,-1)
        for t in range(3):
            reset = torch.full((2,), t==0)
            observed = torch.tensor([t==0, False])
            a = raw.observe_capture(measurement, observed, joints, goal, reset)
            b = calibrated.observe_capture(measurement, observed, joints, goal, reset)
            self.assertEqual(a.shape, (2,465))
            torch.testing.assert_close(a[:,:420], b[:,:420], atol=0, rtol=0)
            torch.testing.assert_close(a[:,453:], b[:,453:], atol=0, rtol=0)
            raw_hist, cal_hist = [x[:,420:453].reshape(2,3,11) for x in (a,b)]
            torch.testing.assert_close(raw_hist[:,:,3:], cal_hist[:,:,3:], atol=0, rtol=0)
            torch.testing.assert_close(raw_hist[1], cal_hist[1], atol=0, rtol=0)
            expected = torch.zeros(3) if t==0 else torch.tensor([.2,0.,-.1])
            torch.testing.assert_close(cal_hist[0,-1,:3] - raw_hist[0,-1,:3], expected)
        args = calibration.call_args.args
        torch.testing.assert_close(args[0], measurement)
        torch.testing.assert_close(args[1], torch.cat((joints[:,189:210], joints[:,399:420]), 1))
        torch.testing.assert_close(args[2], torch.eye(24)[6:7].expand(2,-1))


if __name__ == '__main__':
    unittest.main()
