"""Training sensor that refreshes its optical position residual on scheduled RGB-D frames."""
import torch

from s9_hybrid_wrist import HybridWristSensor
from so3_rgb_task import rot6d_to_matrix


class KeyframeWristSensor:
    def __init__(self, replay, stride):
        if stride < 2:
            raise ValueError('Keyframe wrist requires a stride of at least two')
        self.stride = stride
        self.wrist_source = f'rendered_rgbd_keyframe_center_stride_{stride}_replayed_rotation'
        self.replay = replay
        self.hybrid = HybridWristSensor(replay)

    def reset_streams(self, seed):
        self.replay.reset_streams(seed)
        self.residual = self.has_anchor = self.shape = None
        self.counts = None
        self.read_calls = self.image_batches = self.requested_images = 0
        self.timings = []

    @torch.inference_mode()
    def observe(self, controller, read_image, position, rotation_6d, base, goal, reset, active, tick):
        if controller.delay != 1 or controller.expiry_ticks != 5:
            raise ValueError('Keyframe wrist requires the recorded one-tick delay and five-tick expiry')
        shape_code = controller._target_image_shape
        if shape_code is None or len(shape_code) != len(base):
            raise ValueError('Decode one target image per stream before fitting wrist centers')
        shape = shape_code.argmax(-1)
        if self.residual is None:
            self.residual = torch.zeros_like(position)
            self.has_anchor = torch.zeros_like(active)
            self.counts = active.new_zeros(5, dtype=torch.long)
        else:
            reset = reset | (self.shape != shape)
        self.shape = shape
        finite_pose = torch.isfinite(position).all(1) & torch.isfinite(rotation_6d).all(1)
        self.has_anchor &= ~reset & finite_pose
        keyframe = tick % self.stride == 0
        timer = self.hybrid.clock
        start = timer(base.device)
        if keyframe:
            image = read_image()
            read = timer(base.device)
            self.read_calls += 1
            self.requested_images += len(base)
            self.image_batches += int(image is not None)
            packet, observed = self.hybrid.capture(controller.optics, image, rotation_6d, shape, reset)
            observed &= finite_pose
            self.has_anchor = observed.clone()
            self.residual = torch.where(observed[:, None], .05 * packet[:, :3] - position, 0.)
            self.counts[1] += active.sum()
            self.counts[2] += (active & observed).sum()
        else:
            read = start
            joints = (torch.cat((base[:, 189:210], base[:, 399:420]), 1)
                      if self.replay.position_model is not None else None)
            packet, observed = self.replay.capture(position, rot6d_to_matrix(rotation_6d), shape, reset, joints=joints)
            observed &= finite_pose & torch.isfinite(packet).all(1)
            anchored = self.has_anchor & observed
            position_packet = torch.where(anchored[:, None], (position + self.residual) / .05, packet[:, :3])
            packet = torch.cat((position_packet, packet[:, 3:]), dim=1)
            self.counts[3] += (active & anchored).sum()
            self.counts[4] += (active & observed & ~self.has_anchor).sum()
        # A reset between grid ticks clears the anchor. A missed keyframe does likewise.
        # The replay packet serves later nonkeyframes until a new observed keyframe.
        packet = torch.where(observed[:, None], packet, 0.)
        obs = controller.observe_capture(packet, observed, base, goal, reset)
        self.counts[0] += (active & observed).sum()
        self.timings.append((keyframe, start, read, timer(base.device)))
        return obs

    def statistics(self, frames):
        if isinstance(self.timings[-1][-1], torch.cuda.Event):
            self.timings[-1][-1].synchronize()
            duration = lambda a, b: a.elapsed_time(b)
        else:
            duration = lambda a, b: (b - a) * 1000.
        read_ms = sum(duration(start, read) for key, start, read, end in self.timings if key)
        key_ms = sum(duration(read, end) for key, start, read, end in self.timings if key)
        nonkey_ms = sum(duration(start, end) for key, start, read, end in self.timings if not key)
        valid, attempts, key_valid, anchored, fallback = self.counts.tolist()
        return dict(stride=self.stride, wrist_source=self.wrist_source, active_captures=frames,
                    valid_active_captures=valid, active_keyframe_attempts=attempts, active_keyframe_valid=key_valid,
                    active_propagated_captures=anchored, active_replay_position_fallbacks=fallback,
                    read_image_calls=self.read_calls, nonmissing_image_batches=self.image_batches,
                    requested_image_worlds=self.requested_images, timed_batches=len(self.timings),
                    image_read_and_preprocess_ms_per_batch=read_ms / len(self.timings),
                    capture_and_history_ms_per_batch=(key_ms + nonkey_ms) / len(self.timings),
                    keyframe_read_preprocess_total_ms=read_ms, keyframe_fit_and_history_total_ms=key_ms,
                    nonkey_capture_and_history_total_ms=nonkey_ms)
