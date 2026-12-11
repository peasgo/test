"""Training-only wrist rotation errors and live RGB-D surface-center fitting."""
from time import perf_counter

import torch

from multiobj.multiobj_env import build_rgbd_4ch, compute_env_d_palm
from so3_rgb_task import D405_CAMERA_NAME, matrix_to_rot6d, rot6d_to_matrix

WRIST_SOURCE = 'rendered_rgbd_center_replayed_rotation'


def read_wrist_image(env, layout, cam_id):
    """Mask a missing or corrupt capture before preprocessing can hide a nonfinite pixel."""
    raw = env.scene[D405_CAMERA_NAME].data
    if raw.rgb is None or raw.depth is None:
        return None
    valid = torch.isfinite(raw.depth).flatten(1).all(1)
    rgb = raw.rgb.permute(0, 3, 1, 2).float()
    if raw.rgb.dtype == torch.uint8:
        rgb = rgb / 255.
    else:
        valid &= torch.isfinite(rgb).flatten(1).all(1)
        rgb = torch.where(rgb.amax((1, 2, 3), keepdim=True) > 1.5, rgb / 255., rgb)
    valid = valid[:, None, None, None]
    rgb = torch.where(valid, rgb, 0.)
    depth = torch.where(valid, raw.depth.permute(0, 3, 1, 2).float(), 0.)
    palm_depth = compute_env_d_palm(env, layout, cam_id)
    return build_rgbd_4ch(rgb, depth, palm_depth, out_hw=(96, 128))


class HybridWristSensor:
    def __init__(self, replay):
        self.replay = replay

    def reset_streams(self, seed):
        self.replay.reset_streams(seed)
        self.timings = []
        self.valid = None

    @torch.inference_mode()
    def capture(self, optics, image, physical_rotation_6d, optical_class, reset):
        # Advance the independent rotation error trace even when a camera frame goes missing.
        error = self.replay.sample(optical_class, reset)
        available = (error[:, 9].bool() & torch.isfinite(error[:, 3:10]).all(1)
                     & torch.isfinite(physical_rotation_6d).all(1))
        if image is None:
            return physical_rotation_6d.new_zeros((len(optical_class), 9)), torch.zeros_like(available)
        if image.shape != (len(optical_class), 4, 96, 128) or image.dtype != torch.float32:
            raise ValueError('Expected one float32 4-channel wrist frame per physical world')
        available &= torch.isfinite(image).flatten(1).all(1)
        safe_image = torch.where(available[:, None, None, None], image, 0.)
        identity = error.new_tensor([1., 0., 0., 0., 1., 0.])
        error_rotation = rot6d_to_matrix(torch.where(available[:, None], error[:, 3:9], identity))
        capture_rotation = rot6d_to_matrix(torch.where(available[:, None], physical_rotation_6d, identity))
        rotation = error_rotation @ capture_rotation

        backend = optics.vision.backend
        positions, masks = [], []
        batches = zip(safe_image.split(backend.batch_size), rotation.split(backend.batch_size),
                      optical_class.split(backend.batch_size), strict=True)
        for frame, rot, mesh in batches:
            _, _, _, rgb, weights, center, _, _ = backend.core.kernels(frame)
            correction = backend.core.kernels.pose_correction(frame)
            pos = optics.image_center(frame, rot, mesh, rgb, weights, center, correction)
            positions.append(pos)
            masks.append((weights.sum((1, 2)) > .9) & torch.isfinite(pos).all(1))
        valid = available & torch.cat(masks) & torch.isfinite(rotation).all((1, 2))
        packet = torch.cat((torch.cat(positions) / .05, matrix_to_rot6d(rotation)), dim=1)
        return torch.where(valid[:, None], packet, 0.), valid

    @staticmethod
    def clock(device):
        if device.type == 'cuda':
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        return perf_counter()

    def observe(self, controller, read_image, physical_rotation_6d, base, goal, reset, active, tick):
        if controller.delay != 1 or controller.expiry_ticks != 5:
            raise ValueError('Hybrid error traces require the recorded one-tick delay and five-tick expiry')
        shape = controller._target_image_shape
        if shape is None or len(shape) != len(base):
            raise ValueError('Decode one target image per stream before fitting wrist centers')
        measure_time = tick % 16 == 0
        if measure_time:
            start = self.clock(base.device)
        image = read_image()
        if measure_time:
            read = self.clock(base.device)
        packet, observed = self.capture(controller.optics, image, physical_rotation_6d, shape.argmax(-1), reset)
        obs = controller.observe_capture(packet, observed, base, goal, reset)
        if measure_time:
            self.timings.append((start, read, self.clock(base.device)))
        count = (active & observed).sum()
        self.valid = count if self.valid is None else self.valid + count
        return obs

    def statistics(self, frames):
        if isinstance(self.timings[0][0], torch.cuda.Event):
            self.timings[-1][-1].synchronize()
            durations = [(a.elapsed_time(b), b.elapsed_time(c)) for a, b, c in self.timings]
        else:
            durations = [(1000 * (b - a), 1000 * (c - b)) for a, b, c in self.timings]
        return dict(valid_active_captures=int(self.valid), active_captures=frames, timed_batches=len(durations),
                    image_read_and_preprocess_ms_per_batch=sum(a for a, _ in durations) / len(durations),
                    capture_and_history_ms_per_batch=sum(b for _, b in durations) / len(durations))
