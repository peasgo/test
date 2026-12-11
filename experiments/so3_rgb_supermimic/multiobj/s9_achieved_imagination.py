"""Relabel optical imagination starts with held poses from the same physical rollout."""

import torch

from so3_task import geodesic_error


OFFSETS = (8, 16, 24, 32, 48, 64, 80, 96)


def select_achieved_goals(poses, active, start_tick, world, tolerance, lower_deg=25., upper_deg=180., *,
                          original_goal=None, min_progress_deg=5.):
    """Choose the farthest sampled rotation that the same world held for two ticks."""
    if poses.shape[:2] != active.shape:
        raise ValueError('Pose and activity histories must use the same tick and world axes')
    row = torch.arange(len(start_tick), device=start_tick.device)
    if len(poses) < 2:
        return row[:0], poses.new_empty((0, 4)), poses.new_empty((0,))
    future = start_tick[:, None] + start_tick.new_tensor(OFFSETS)
    valid_future = future < len(poses) - 1
    capture = future.clamp_max(len(poses) - 2)
    observed = poses[capture, world[:, None]]
    next_pose = poses[capture + 1, world[:, None]]
    start_pose = poses[start_tick, world]
    error = geodesic_error(start_pose[:, None], observed).rad2deg()
    held = geodesic_error(observed, next_pose) <= tolerance
    valid = valid_future & active[capture, world[:, None]] & active[capture + 1, world[:, None]] & held
    valid &= (error >= lower_deg) & (error <= upper_deg + 1.e-4)
    if original_goal is not None:
        before = geodesic_error(start_pose, original_goal)[:, None]
        after = geodesic_error(observed, original_goal[:, None])
        valid &= (before - after).rad2deg() >= min_progress_deg
    choose = torch.where(valid, error, -1.).argmax(-1)
    keep = valid.any(-1)
    return row[keep], observed[row[keep], choose[keep]], error[row[keep], choose[keep]]


def render_achieved_goals(renderer, controller, target_inputs, world, physical_goal):
    """Render, then decode, each relabeled goal with the original object and camera settings."""
    meshes, materials, camera_p, camera_q = target_inputs
    original_shape = controller._target_image_shape
    optical, shape = [], []
    try:
        for indices in torch.arange(len(world), device=world.device).split(64):
            selected = world[indices]
            image = renderer.render_goal_rgbd(meshes[selected], materials[selected], physical_goal[indices],
                                              camera_p[selected], camera_q[selected], training=False, out_hw=(96, 128))
            optical.append(controller.encode_goal(image))
            shape.append(controller._target_image_shape.clone())
    finally:
        controller._target_image_shape = original_shape
    return torch.cat(optical), torch.cat(shape)
