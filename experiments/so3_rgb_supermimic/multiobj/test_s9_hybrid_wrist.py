import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from s9_rgbd_actor import S9RGBDActor
from multiobj.multiobj_env import read_d405_rgbd_4ch
from s9_hybrid_wrist import D405_CAMERA_NAME, HybridWristSensor, WRIST_SOURCE, read_wrist_image
from s9_replay_sensor import ReplayWristSensor, capture_errors
from so3_rgb_task import matrix_to_rot6d, so3_exp


def make_traces(alternatives=1):
    traces = []
    for shape in range(24):
        for trial in range(alternatives):
            trace = torch.zeros(8, 10)
            # Deliberately unusable position errors: the hybrid must use only RGB-D for position.
            trace[:, :3] = 1234
            axis_angle = torch.zeros(8, 3)
            axis_angle[:, 2] = .01 * (shape + 1) + .1 * trial + .001 * torch.arange(8)
            trace[:, 3:9] = matrix_to_rot6d(so3_exp(axis_angle))
            trace[:, 9] = 1
            traces.append((shape, trace))
    return traces


def make_controller():
    # Encode the synthetic class in one target pixel. Fit the wrist center to two
    # wrist pixels and the selected atlas id, exposing all three inputs to assertions.
    backend = MagicMock()
    backend.batch_size = 2

    def encode(image):
        rotation = torch.eye(3).reshape(1, 9).expand(len(image), -1)
        return rotation, dict(accepted=torch.ones(len(image), dtype=torch.bool),
                              candidate_mesh=image[:, 0, 0, 0].long())

    def kernels(image):
        rgb = image[:, :3, 0, 0]
        mask = rgb.ne(0.).any(1).float().reshape(-1, 1, 1)
        return None, None, None, rgb, mask, None, None, None

    def fit(image, rotation, shape, rgb, weights, center, correction):
        return .05 * torch.stack((rgb[:, 0], shape.float(), image[:, 3, 0, 0]), dim=1)

    backend.encode_with_info.side_effect = encode
    backend.core.kernels.side_effect = kernels
    controller = S9RGBDActor.__new__(S9RGBDActor)
    controller.optics = SimpleNamespace(vision=SimpleNamespace(backend=backend), image_center=fit)
    controller.history = None
    controller.delay, controller.expiry_ticks = 1, 5
    controller.shape_residual, controller._target_image_shape = False, None
    return controller


class TestHybridWrist(unittest.TestCase):
    def test_raw_camera_missing_and_nonfinite_pixels(self):
        depth = torch.full((3, 48, 64, 1), .14)
        raw = SimpleNamespace(rgb=None, depth=depth)
        data = SimpleNamespace(cam_xpos=torch.zeros(3, 1, 3), cam_xmat=torch.eye(3).expand(3, 1, 3, 3))
        env = SimpleNamespace(scene={D405_CAMERA_NAME: SimpleNamespace(data=raw)}, sim=SimpleNamespace(data=data))
        layout = SimpleNamespace(base_p=torch.zeros(3, 3), base_q=torch.tensor([1.,0.,0.,0.]).expand(3, -1))
        self.assertIsNone(read_wrist_image(env, layout, 0))
        raw.rgb, raw.depth = torch.ones(3, 48, 64, 3), None
        self.assertIsNone(read_wrist_image(env, layout, 0))
        for level, corrupt in [(.25, torch.inf), (63.75, torch.nan)]:
            raw.rgb.fill_(level)
            raw.depth = depth.fill_(.14)
            clean = read_wrist_image(env, layout, 0)
            self.assertAlmostEqual(clean[0, 0, 40, 50].item(), .25)
            raw.rgb[1, 0, 0, 1] = corrupt
            depth[2, 3, 1, 0] = torch.nan
            result = read_wrist_image(env, layout, 0)
            self.assertTrue(torch.equal(result[0], clean[0]))
            self.assertEqual(result[1:].count_nonzero().item(), 0)
        raw.rgb = torch.randint(256, (3, 48, 64, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(13))
        raw.depth.fill_(.14)
        raw.depth[:, :10] = .3
        self.assertTrue(torch.equal(read_wrist_image(env, layout, 0), read_d405_rgbd_4ch(env, layout, 0)))

    def test_uses_goal_image_class_and_live_center(self):
        controller = make_controller()
        traces = make_traces()
        sensor = HybridWristSensor(ReplayWristSensor(traces))
        sensor.reset_streams(71)
        classes = torch.tensor([6, 2, 19])
        goal = controller.encode_goal(classes.float().view(-1, 1, 1, 1), cache_shape=True)
        wrist = torch.ones(3, 4, 96, 128)
        wrist[:, 0, 0, 0] = torch.tensor([.4, .9, .1])
        wrist[:, 3, 0, 0] = torch.tensor([-.3, .6, .8])
        # Use a noncommuting physical rotation to distinguish left- from right-applied errors.
        physical = so3_exp(torch.tensor([[.3, -.2, 0.]])).expand(3, -1, -1)
        active = torch.ones(3, dtype=torch.bool)
        for tick in range(2):
            obs = sensor.observe(controller, lambda: wrist, matrix_to_rot6d(physical),
                                 torch.zeros(3, 420), goal, active if tick == 0 else ~active, active, tick)
        latest = obs[:, 442:453]
        torch.testing.assert_close(latest[:, :3], torch.stack((wrist[:, 0, 0, 0], classes, wrist[:, 3, 0, 0]), 1))
        axis_angle = torch.zeros(3, 3)
        axis_angle[:, 2] = .01 * (classes + 1)
        torch.testing.assert_close(latest[:, 3:9], matrix_to_rot6d(so3_exp(axis_angle) @ physical))
        torch.testing.assert_close(latest[:, 9:], torch.tensor([[1., .2]]).expand(3, -1))

    def test_missing_nonfinite_empty_and_trace_misses_are_independent(self):
        optics = make_controller().optics
        traces = make_traces()
        traces[4][1][0, 9] = 0
        sensor = HybridWristSensor(ReplayWristSensor(traces))
        sensor.reset_streams(3)
        classes = torch.arange(5)
        physical = matrix_to_rot6d(torch.eye(3)).repeat(5, 1)
        physical[3, 0] = torch.inf
        image = torch.ones(5, 4, 96, 128)
        image[1] = 0.
        image[2, 2, 36, 40] = torch.nan
        reset = torch.ones(5, dtype=torch.bool)
        packet, valid = sensor.capture(optics, image, physical, classes, reset)
        self.assertEqual(valid.tolist(), [True, False, False, False, False])
        self.assertTrue(torch.isfinite(packet).all())
        self.assertEqual(torch.count_nonzero(packet[~valid]).item(), 0)

        packet, valid = sensor.capture(optics, None, physical, classes, ~reset)
        self.assertFalse(valid.any())
        self.assertEqual(torch.count_nonzero(packet).item(), 0)
        packet, valid = sensor.capture(optics, torch.ones_like(image), physical, classes, ~reset)
        self.assertEqual(valid.tolist(), [True, True, True, False, True])
        torch.testing.assert_close(packet[0, 3:], traces[0][1][2, 3:9])

    def test_partial_reset_queue_expiry_and_recovery(self):
        controller = make_controller()
        sensor = HybridWristSensor(ReplayWristSensor(make_traces()))
        sensor.reset_streams(35)
        goal = controller.encode_goal(torch.tensor([3., 5.]).view(-1, 1, 1, 1), cache_shape=True)
        image = torch.ones(2, 4, 96, 128)
        physical = matrix_to_rot6d(torch.eye(3)).repeat(2, 1)
        active = torch.ones(2, dtype=torch.bool)
        latest = []
        # First world loses six consecutive captures. The second resets at tick 3,
        # without clearing the first world's pending observation or its last-seen age.
        for tick in range(9):
            wrist = image.clone()
            if 1 <= tick <= 6:
                wrist[0] = 0.
            if tick >= 7:
                wrist[0, 0, 0, 0] = .75
            reset = torch.tensor([tick == 0, tick in (0, 3)])
            obs = sensor.observe(controller, lambda: wrist, physical, torch.zeros(2,420),
                                 goal, reset, active, tick)
            latest.append(obs[:, 442:453])
        latest = torch.stack(latest)
        self.assertEqual(latest[:, 0, 9].bool().tolist(), [False,True,True,True,True,True,False,False,True])
        torch.testing.assert_close(latest[:, 0, 10], torch.tensor([1.,.2,.4,.6,.8,1.,1.,1.,.2]))
        self.assertEqual(torch.count_nonzero(latest[6:8, 0, :9]).item(), 0)
        self.assertEqual(latest[8, 0, 0].item(), .75)
        self.assertEqual(latest[:, 1, 9].bool().tolist(), [False,True,True,False,True,True,True,True,True])
        torch.testing.assert_close(latest[1, 1], latest[4, 1])

    def test_seeded_error_selection_and_training_provenance(self):
        optics = make_controller().optics
        sensor = HybridWristSensor(ReplayWristSensor(make_traces(alternatives=3)))
        classes = torch.arange(8)
        physical = matrix_to_rot6d(torch.eye(3)).repeat(len(classes), 1)
        wrist = torch.ones(len(classes), 4, 96, 128)
        reset = torch.ones(len(classes), dtype=torch.bool)

        def sample(seed):
            sensor.reset_streams(seed)
            return sensor.capture(optics, wrist, physical, classes, reset)[0]

        global_rng = torch.get_rng_state().clone()
        first = sample(123)
        self.assertTrue(torch.equal(torch.get_rng_state(), global_rng))
        with torch.random.fork_rng(devices=[]):
            torch.rand(31)
            self.assertTrue(torch.equal(first, sample(123)))
        self.assertFalse(torch.equal(first[:, 3:9], sample(321)[:, 3:9]))
        with self.assertRaisesRegex(ValueError, 'rendered'):
            capture_errors(dict(meta=dict(schema='s9_physical_replay_v1', wrist_source=WRIST_SOURCE)))


if __name__ == '__main__':
    unittest.main()
