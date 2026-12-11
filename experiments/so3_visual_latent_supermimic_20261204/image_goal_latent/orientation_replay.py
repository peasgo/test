"""Stage 2 visual rotation labels with hand and camera held fixed."""
from pathlib import Path

import torch
from torch.nn import functional as F

from learning import average, unpack_image
from task_adapter import geodesic_error, matrix_to_quat, quat_mul, rot6d_to_matrix
from so3_task import quat_conj
from in_hand_rotation_mjlab.world_model.model import quat_exp, quat_log


class OrientationReplay:
    def __init__(self, directory: Path):
        files = [torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                 for path in sorted(directory.glob("grasp_*.pt"))]
        if not files:
            raise ValueError(f"No fixed-grasp orientation renders in {directory}")
        self.seeds = [file["meta"]["seed"] for file in files]
        if len(set(self.seeds)) != len(self.seeds) or not all(
                file["meta"]["object_only_scene_intervention"] for file in files):
            raise ValueError("Orientation replay requires independent fixed-grasp captures")
        fields = ("in_hand", "open_palm", "motion", "object", "stream")
        self.data = {key: torch.cat([file["batch"][key] for file in files]) for key in fields}
        self.seed = torch.cat([file["batch"]["stream"].new_full(
            file["batch"]["stream"].shape, file["meta"]["seed"]) for file in files])
        if self.data["in_hand"].shape != self.data["open_palm"].shape or self.data["motion"].shape[:2] != (
                self.data["in_hand"].shape[:2]):
            raise ValueError("Fixed-grasp images and rotation labels are not aligned")
        if self.data["motion"].size(0) == 0 or self.data["motion"].size(1) < 2:
            raise ValueError("Orientation replay requires a grasp with at least two views")

    def sample(self, count, device, generator=None):
        grasps, views = self.data["motion"].shape[:2]
        rows = torch.randint(grasps, (count,), generator=generator)
        first = torch.randint(views, (count,), generator=generator)
        shift = torch.randint(1, views, (count,), generator=generator)
        first[torch.rand(count, generator=generator) < .5] = 0
        second = (first + shift) % views
        return self.pair(rows, first, second, device)

    def pair(self, rows, first, second, device):
        motion = self.data["motion"]
        rotations = quat_exp(torch.stack((motion[rows, first], motion[rows, second]), dim=0).to(device))
        target = quat_mul(rotations[1], quat_conj(rotations[0]))
        return (self.data["in_hand"][rows, first].to(device), self.data["in_hand"][rows, second].to(device),
                self.data["open_palm"][rows, second].to(device), target)


def predicted_rotations(encoder, goal_head, first, second, goal=None):
    """Apply the existing relative visual readout directly to shared image features."""
    length = len(first)
    images = unpack_image(torch.cat((first, second) if goal is None else (first, second, goal)))
    features = encoder.encode_image(images).split(length)
    before, after = features[:2]
    readout = getattr(goal_head, "readout", goal_head)
    rotations = [readout(before, after)]
    if goal is not None:
        open_palm = features[2]
        if hasattr(encoder, "goal_adapter"):
            open_palm = open_palm + encoder.goal_adapter(open_palm)
        rotations.append(readout(before, open_palm))
    return matrix_to_quat(rot6d_to_matrix(torch.stack(rotations, dim=0)))


def orientation_loss(encoder, goal_head, first, second, goal, target):
    predicted = predicted_rotations(encoder, goal_head, first, second, goal)
    errors = geodesic_error(predicted, target)
    scaled = errors / .35
    return F.smooth_l1_loss(scaled, torch.zeros_like(scaled))


def imagined_optical_motion_loss(head, start, imagined, sample):
    """Require blind states to retain measured turns in the calibrated optical coordinates."""
    horizon = imagined.size(2)
    ticks = torch.arange(min(3, horizon - 1), horizon, 4, device=imagined.device)
    projection = head.projection
    weights, bias = projection.weight.detach(), projection.bias.detach()
    first = F.linear(start.detach()[..., :projection.in_features], weights, bias)
    predicted = F.linear(imagined[:, :, ticks, :projection.in_features], weights, bias)
    first = first[:, None, None].expand_as(predicted)
    frozen = {key: parameter.detach() for key, parameter in head.readout.named_parameters()}
    estimate = torch.func.functional_call(head.readout, frozen, (first, predicted))
    estimate = quat_log(matrix_to_quat(rot6d_to_matrix(estimate)))
    initial = rot6d_to_matrix(sample["state"][..., -6:])[:, None, None]
    target = rot6d_to_matrix(sample["target"][:, :, ticks, -6:])
    measured = quat_log(matrix_to_quat(target @ initial.mT))
    scale = measured.norm(dim=-1, keepdim=True).clamp_min(.10)
    residual = (estimate - measured) / scale
    alive = (sample["valid"] & ~sample["drop"]).cumprod(dim=2).bool()[:, :, ticks]
    error = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=.25, reduction="none").sum(dim=-1)
    relative_error = (estimate[:, 0] - estimate[:, 1]) - (measured[:, 0] - measured[:, 1])
    relative_scale = (measured[:, 0] - measured[:, 1]).norm(dim=-1, keepdim=True).clamp_min(.10)
    relative_error = relative_error / relative_scale
    pair = F.smooth_l1_loss(relative_error, torch.zeros_like(relative_error), beta=.25,
                           reduction="none").sum(dim=-1)
    return average(error, alive) + .5 * average(pair, alive.all(dim=1))
