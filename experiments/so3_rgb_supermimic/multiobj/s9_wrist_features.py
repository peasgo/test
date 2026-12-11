"""Reuse same-capture intermediate tensors from the versioned fixed24 optical readout."""
import math

import torch


class _CaptureCore:
    """Same local pose equations as the verified fixed24 TorchScript ppf_inputs method."""

    def __init__(self, core):
        self.original = core
        self.ppf_solve = core.ppf_solve
        self.geometry = None

    def ppf_inputs(self, image):
        core = self.original
        latent, prior, logits, rgb, weights, center, rays, depth = core.kernels(image)
        geometry = latent[:, -9:].reshape(-1, 3, 3) * math.sqrt(3.)
        scores, candidates, meshes = core.bank(image, latent, logits)
        rotation, cost = core.ranked_with_cost(
            prior, scores, rgb, weights, center, rays, depth, core.iterations,
            core.rank, geometry, core.rescue, core.global_search, candidates, meshes,
        )
        correction = core.kernels.pose_correction(image)
        self.geometry = logits, rgb, weights, center, correction
        corrected = correction @ rotation
        code = torch.cat((latent[:, :183], corrected.flatten(1) / math.sqrt(3.)), 1)
        cloud = rays * (core.base.dense.depth_offset / .04) + depth
        return code, cost, rgb, weights, rays, depth, cloud, correction


class _CaptureChunk:
    """Use the released global candidate generation, scoring, and branch selection verbatim."""

    def __init__(self, backend):
        self.backend = backend
        self.core = _CaptureCore(backend.core)

    def __getattr__(self, name):
        return getattr(self.backend, name)


def wrist_pose_features(backend, image):
    """Return optical code, mesh, acceptance cost, and already computed wrist geometry."""
    if image.ndim != 4 or tuple(image.shape[1:]) != (4, 96, 128) or image.dtype != torch.float32 or len(image) == 0:
        raise ValueError('Expected nonempty float32 wrist images [B,4,96,128]')
    device = next(backend.core.buffers()).device
    chunks = []
    for part in image.split(backend.batch_size):
        capture = _CaptureChunk(backend)
        code, info = type(backend)._encode(capture, part.to(device))
        logits, rgb, weights, center, correction = capture.core.geometry
        mesh = torch.where(info['accepted'], info['candidate_mesh'], logits.argmax(-1))
        chunks.append((code, mesh, info['cost_after'], rgb, weights, center, correction))
    return chunks[0] if len(chunks) == 1 else tuple(torch.cat(values) for values in zip(*chunks, strict=True))
