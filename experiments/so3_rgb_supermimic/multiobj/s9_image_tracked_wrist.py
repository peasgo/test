"""Image-only local surface registration for training with the frozen fixed-24 wrist readout."""
import math

import torch

from s9_hybrid_wrist import HybridWristSensor
from so3_rgb_task import matrix_to_rot6d, so3_exp

WRIST_SOURCE = 'rendered_rgbd_tracked_sparse_surface_v1'
CONFIG = dict(version=1, full_anchor_interval=8, weighted_points=256, local_iterations=9,
              max_surface_cost=.5, max_image_prior_jump_deg=65.)


def sparse_surface_fit(core, rotation, mesh, rgb, weights, center, rays, depth):
    """Fit rotation, visible centroid offset and depth to this frame's color and depth atlas."""
    count = CONFIG['weighted_points']
    quantiles = (torch.arange(count, device=rgb.device, dtype=rgb.dtype) + .5) / count
    sample = torch.searchsorted(weights.squeeze(-1).cumsum(1),
                                quantiles.expand(len(mesh), -1).contiguous()).clamp_max(rgb.shape[1] - 1)

    def gather(values):
        return values.gather(1, sample[..., None].expand(-1, -1, values.shape[-1]))

    rgb, rays, depth = gather(rgb), gather(rays), gather(depth)
    atlas, smooth = core.kernels.alignment.atlas[mesh], core.smooth_atlas[mesh]
    scale = core.scale[mesh]
    eye = torch.eye(3, device=rgb.device, dtype=rgb.dtype)
    offsets = torch.cat((torch.zeros_like(eye[:1]), eye))
    observation = torch.cat((rgb, torch.zeros_like(rgb[..., :1])), -1)
    axis_weight = rgb.new_tensor([1., 1., 1., 5.])
    distance = rgb.new_full((len(mesh), 1, 1), core.base.dense.depth_offset / .04)

    for step in range(CONFIG['local_iterations']):
        points = (rays * distance + depth) @ rotation
        eps = .022 if step < 3 else .011
        template = smooth if step < 3 else atlas
        probe = points[:, None] + center[:, None, None] + eps * offsets[None, :, None]
        sampled = core.kernels.surface(template, probe, scale)
        residual = (sampled[:, 0] - observation) * axis_weight
        gradient = ((sampled[:, 1:] - sampled[:, :1]) / eps).permute(0, 2, 3, 1) * axis_weight[None, None, :, None]
        x, y, z = points.unbind(-1)
        zero = torch.zeros_like(x)
        skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))
        motion = torch.cat((skew, eye.expand(len(mesh), count, 3, 3), (rays @ rotation).unsqueeze(-1)), -1)
        robust_scale = .19 if step < 4 else .11
        weight = (count * (1 + residual.square().sum(-1, keepdim=True) / robust_scale**2)).rsqrt()
        jacobian = ((gradient @ motion) * weight.unsqueeze(-1)).flatten(1, 2)
        hessian = jacobian.mT @ jacobian
        damping = .014 + .015 * hessian.diagonal(dim1=1, dim2=2)
        if step == 0:
            damping[:, :3] += 1.e4  # Settle centroid and depth before changing orientation.
        residual = (residual * weight).flatten(1, 2).unsqueeze(-1)
        delta = -torch.linalg.solve(hessian + torch.diag_embed(damping), jacobian.mT @ residual).squeeze(-1)
        axis_angle = delta[:, :3]
        axis_angle = axis_angle * (.09 / axis_angle.norm(dim=1, keepdim=True).clamp_min(.09))
        rotation = rotation @ so3_exp(axis_angle)
        center = center + delta[:, 3:6].clamp(-.13, .13)
        distance = (distance + delta[:, 6:, None].clamp(-.13, .13)).clamp(2.4, 6.)
    return rotation, center, distance


def local_capture(optics, frame, previous_rotation, mesh):
    backend = optics.vision.backend
    core = backend.core
    _, prior, _, rgb, weights, center, rays, depth = core.kernels(frame)
    correction = core.kernels.pose_correction(frame)
    camera = correction @ core.base.dense.hand_from_camera
    # A fresh image-only orientation prior can reveal a jump for which the local basin is wrong.
    current_prior = correction @ prior
    trace = (current_prior * previous_rotation).sum((1, 2))
    jump = trace < 1 + 2 * math.cos(math.radians(CONFIG['max_image_prior_jump_deg']))
    usable = (weights.sum((1, 2)) > .9) & torch.isfinite(trace) & ~jump
    selected = usable.nonzero().flatten()
    packet = frame.new_zeros(len(frame), 9)
    rotation = previous_rotation.clone()
    valid = torch.zeros_like(usable)
    if len(selected):
        idx = selected
        rot, offset, distance = sparse_surface_fit(core, camera[idx].mT @ previous_rotation[idx], mesh[idx],
                                                   rgb[idx], weights[idx], center[idx], rays[idx], depth[idx])
        # Validate on the entire observed surface after fitting with 256 weighted points.
        points = (rays[idx] * distance + depth[idx]) @ rot + offset[:, None]
        sampled = core.kernels.surface(core.kernels.alignment.atlas[mesh[idx]], points[:, None], core.scale[mesh[idx]])[:, 0]
        color_cost = torch.log1p((sampled[:, :, :3] - rgb[idx]).square().sum(-1, keepdim=True) / .10**2)
        depth_cost = torch.log1p(sampled[:, :, 3:].square() / .035**2)
        cost = (weights[idx] * (color_cost + depth_cost)).sum((1, 2))
        hand_rotation = camera[idx] @ rot
        accepted = (cost < CONFIG['max_surface_cost']) & torch.isfinite(hand_rotation).all((1, 2))
        if accepted.any():
            src = idx[accepted]
            chosen_rotation = hand_rotation[accepted]
            position = optics.image_center(frame[src], chosen_rotation, mesh[src], rgb[src],
                                           weights[src], center[src], correction[src])
            finite = torch.isfinite(position).all(1)
            dst = src[finite]
            rotation[dst] = chosen_rotation[finite]
            packet[dst] = torch.cat((position[finite] / .05, matrix_to_rot6d(rotation[dst])), 1)
            valid[dst] = True
    return packet, rotation, valid, jump


class TrackedWristSensor:
    """Keep independent optical anchors and use the standard full-image solver after ambiguous frames."""
    def __init__(self):
        self.reset_streams()

    def reset_streams(self, seed=None):
        self.rotation = self.valid = self.age = self.mesh = None
        self.counts = None
        self.timings = []

    @torch.inference_mode()
    def capture(self, optics, image, mesh, reset, active):
        reset = reset.reshape(-1).bool()
        active = active.reshape(-1).bool()
        n = len(mesh)
        if self.valid is None:
            self.rotation = torch.eye(3, device=mesh.device).expand(n, -1, -1).clone()
            self.valid = torch.zeros_like(active)
            self.age = torch.zeros_like(mesh)
            self.mesh = mesh.clone()
        if len(self.valid) != n:
            raise ValueError('Reset the optical tracking streams before changing the batch size')
        packet = self.rotation.new_zeros(n, 9)
        local = torch.zeros_like(active)
        jumped = torch.zeros_like(active)
        if image is None:
            self.valid.zero_()
            self.age.zero_()
            return packet, local, dict(local=local, full=local, rejected=local, jump=jumped)
        if image.shape != (n, 4, 96, 128) or image.dtype != torch.float32:
            raise ValueError('Expected one float32 [4,96,128] wrist frame per world')
        possible = active & torch.isfinite(image).flatten(1).all(1) & (image[:, :3].amax((1, 2, 3)) > .05)
        need_anchor = reset | (mesh != self.mesh) | ~self.valid | (self.age >= CONFIG['full_anchor_interval'] - 1)
        self.mesh = mesh.clone()
        attempted = possible & ~need_anchor
        for idx in attempted.nonzero().flatten().split(optics.vision.backend.batch_size):
            if len(idx):
                found, rotation, ok, jump = local_capture(optics, image[idx], self.rotation[idx], mesh[idx])
                packet[idx], self.rotation[idx], local[idx], jumped[idx] = found, rotation, ok, jump
        full = possible & ~local
        good = local.clone()
        for idx in full.nonzero().flatten().split(optics.vision.backend.batch_size):
            if len(idx):
                pos, rotation, ok = optics(image[idx], reuse_wrist_features=False)
                ok &= torch.isfinite(rotation).all((1, 2)) & torch.isfinite(pos).all(1)
                measurement = torch.cat((pos / .05, matrix_to_rot6d(rotation)), 1)
                packet[idx] = torch.where(ok[:, None], measurement, 0.)
                self.rotation[idx] = rotation
                good[idx] = ok
        self.valid = good
        self.age = torch.where(local, self.age + 1, 0)
        return packet, good, dict(local=local, full=full, rejected=attempted & ~local, jump=jumped)

    def observe(self, controller, read_image, base, goal, reset, active, tick):
        if controller.delay != 1 or controller.expiry_ticks != 5:
            raise ValueError('Image tracking expects one tick of latency and a five-tick expiry')
        shape = controller._target_image_shape
        if shape is None or len(shape) != len(base):
            raise ValueError('Encode the target image for every tracker before reading the wrist')
        time_batch = tick % 17 == 0  # Avoid aliasing the eight-tick anchor interval.
        if time_batch:
            start = HybridWristSensor.clock(base.device)
        image = read_image()
        if time_batch:
            read = HybridWristSensor.clock(base.device)
        mesh = shape.argmax(1)
        if self.mesh is not None:
            reset = reset | (self.mesh != mesh)
        packet, good, diag = self.capture(controller.optics, image, mesh, reset, active)
        obs = controller.observe_capture(packet, good, base, goal, reset)
        if time_batch:
            self.timings.append((start, read, HybridWristSensor.clock(base.device)))
        counts = torch.stack([x.sum() for x in (good, diag['local'], diag['full'], diag['rejected'], diag['jump'])])
        self.counts = counts if self.counts is None else self.counts + counts
        return obs

    def statistics(self, frames):
        valid, local, full, rejected, jump = self.counts.tolist()
        if isinstance(self.timings[0][0], torch.cuda.Event):
            self.timings[-1][-1].synchronize()
            durations = [(a.elapsed_time(b), b.elapsed_time(c)) for a, b, c in self.timings]
        else:
            durations = [(1000 * (b - a), 1000 * (c - b)) for a, b, c in self.timings]
        return dict(wrist_source=WRIST_SOURCE, active_captures=frames, valid_active_captures=valid,
                    accepted_local=local, full_image_lookups=full, local_rejected=rejected,
                    large_image_prior_jumps=jump, timed_batches=len(durations),
                    image_read_and_preprocess_ms_per_batch=sum(a for a, _ in durations) / len(durations),
                    capture_and_history_ms_per_batch=sum(b for _, b in durations) / len(durations))
