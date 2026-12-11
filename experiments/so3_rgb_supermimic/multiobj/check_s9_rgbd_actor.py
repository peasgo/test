"""CPU held-out optical measurements and S9 action-interface sanity check."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from s9_rgbd_actor import DEFAULT_ACTOR, S9RGBDActor
from multiobj.fixed24_readout import DEFAULT_FIXED24_DIR


def decode_image(stored):
    values = stored.float() / 255
    return torch.cat((values[:, :3], 2 * values[:, 3:] - 1), 1)


def labelled_center(data, ids):
    # Evaluation labels only. Each valid depth point minus its labelled object-frame offset
    # independently estimates the body origin; averaging mitigates NOCS/depth quantization.
    surface = data['wrist_surface_hi'][ids]
    mask = surface[:, 0] > 0
    xy = surface[:, 1:].permute(0, 2, 3, 1).float() / 90.
    xyz_object = xy * data['bbox'][ids, None, None] / 2
    y, x = torch.meshgrid(torch.arange(0, 80, 2), torch.arange(16, 112, 2), indexing='ij')
    K = data['K']
    rays = torch.stack(((x - K[0, 2]) / K[0, 0], (K[1, 2] - y) / K[1, 1], -torch.ones_like(x)), -1)
    xyz_camera = data['wrist_depth_hi'][ids, :, :, None].float() * rays
    hand_points = torch.einsum('bij,bhwj->bhwi', data['wrist_R_hand_from_camera'][ids], xyz_camera)
    offsets = torch.einsum('bij,bhwj->bhwi', data['rc'][ids], xyz_object)
    count = mask.sum((1, 2))
    center = data['wrist_t_hand_from_camera'][ids] + ((hand_points - offsets) * mask[..., None]).sum((1, 2)) / count.clamp_min(1)[:, None]
    return center, count > 0


def summary(x):
    if not len(x):
        return dict(n=0)
    p50, p90, p99 = x.quantile(torch.tensor([.5, .9, .99])).tolist()
    return dict(n=len(x), mean=float(x.mean()), p50=p50, p90=p90, p99=p99, max=float(x.max()))


def history_check(controller):
    controller.history = None
    measurement = torch.arange(9).float().unsqueeze(0)
    observed = torch.tensor([True])
    reset = torch.tensor([False])
    outputs = []
    for tick in range(controller.delay + controller.expiry_ticks + 3):
        _, packet = controller.advance(measurement, observed & (tick == 0), reset)
        outputs.append(packet.clone())
    if any(bool(packet[0, 9]) for packet in outputs[:controller.delay]):
        raise RuntimeError('A new camera measurement reached the actor before its configured delay')
    torch.testing.assert_close(outputs[controller.delay][0, :9], measurement[0])
    torch.testing.assert_close(outputs[controller.delay][0, 10], torch.tensor(controller.delay / controller.expiry_ticks))
    if bool(outputs[controller.expiry_ticks + 1][0, 9]):
        raise RuntimeError('An expired packet was reported as available')
    controller.advance(measurement, observed, reset)
    hist, _ = controller.advance(measurement, ~observed, ~reset)
    if hist.reshape(1, 3, 11)[:, :, 9].any():
        raise RuntimeError('An image from a preceding episode survived reset')
    controller.history = None


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actor', type=Path, default=DEFAULT_ACTOR)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_FIXED24_DIR.parent / 'precision2_data/independent')
    parser.add_argument('--per-object-per-shard', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if min(args.per_object_per_shard, args.batch_size) < 1:
        parser.error('Set positive sample and batch sizes')
    controller = S9RGBDActor(args.actor)
    try:
        pos_errors, angles, avail, objects, reported = [], [], [], [], []
        shards = sorted(args.data_dir.glob('*.pt'))
        if not shards:
            raise FileNotFoundError(f'No optical test shards in {args.data_dir}')
        for shard in shards:
            data = torch.load(shard, map_location='cpu', weights_only=True, mmap=True)
            selected = []
            for mesh in range(24):
                ids = (data['object'] == mesh).nonzero().flatten()
                if len(ids) < args.per_object_per_shard:
                    raise ValueError(f'{shard.name} lacks data for object {mesh}')
                selected.append(ids[torch.linspace(0, len(ids) - 1, args.per_object_per_shard).long()])
            for ids in torch.cat(selected).split(args.batch_size):
                current = decode_image(data['wrist'][ids])
                pos, rot, valid = controller.optics(current)
                gt, label_ok = labelled_center(data, ids)
                if not label_ok.all():
                    raise ValueError('A sampled position has no visible reference pixels')
                pos_errors.append((pos - gt).norm(dim=1) * 1000)
                angle = ((rot.mT @ data['rc'][ids]).diagonal(dim1=1, dim2=2).sum(1) - 1) / 2
                angles.append(angle.clamp(-1, 1).acos().rad2deg())
                avail.append(valid)
                objects.append(data['object'][ids])
            reported.append(shard.stem)
        pos_errors, angles, avail, objects = map(torch.cat, (pos_errors, angles, avail, objects))
        history_check(controller)
        # The precision shards omit measured joint histories. A fixed in-distribution synthetic
        # joint vector checks the checkpoint's input contract, not manipulation performance.
        same = (data['world'] == data['world'][0]) & (data['episode'] == data['episode'][0])
        seq = same.nonzero().flatten()[:3]
        if len(seq) != 3 or (data['frame'][seq].diff() != 1).any():
            raise ValueError('Cannot check control chronology on the first consecutive track')
        current = decode_image(data['wrist'][seq])
        goals = [controller.encode_goal(decode_image(data['goal'][seq[i:i+1]])) for i in (0, 1)]
        proprio = controller.actor.norm.mean[:420].reshape(1, -1)
        arm_actions = []
        for goal in goals:
            controller.history = None
            for tick in range(3):
                action = controller.step(current[tick:tick + 1], proprio, goal, torch.tensor([tick == 0]))
            if action.shape != (1, 21) or not torch.isfinite(action).all() or abs(action).max() > 1:
                raise RuntimeError('Invalid source actor output')
            arm_actions.append(action.clone())
        delta = float((arm_actions[0] - arm_actions[1]).abs().mean())
        if delta == 0:
            raise RuntimeError('No response to changing the goal image in the interface check')
        report = dict(shards=reported, per_object_per_shard=args.per_object_per_shard,
                      objects=len(objects.unique()), optical_available=int(avail.sum()),
                      camera_position_source='nominal D405 translation; camera rotation inferred from RGB-D',
                      position_mm_all=summary(pos_errors), position_mm_available=summary(pos_errors[avail]),
                      wrist_rotation_deg_all=summary(angles), wrist_rotation_deg_available=summary(angles[avail]),
                      per_object_position_mm={str(i): summary(pos_errors[objects == i]) for i in range(24)},
                      source_actor_sha256=hashlib.sha256(args.actor.read_bytes()).hexdigest(),
                      history_delay_expiry_reset='passed', tested_delay_ticks=controller.delay,
                      step_action_shape=list(action.shape), goal_image_mean_abs_action_delta=delta,
                      action_check_proprio='source normalizer mean; no physics rollout')
        print(json.dumps(report, allow_nan=False), flush=True)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    finally:
        controller.close()


if __name__ == '__main__':
    main()
