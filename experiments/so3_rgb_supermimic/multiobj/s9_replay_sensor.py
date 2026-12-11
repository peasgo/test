"""Training-only wrist sensor: replay measured SE(3) errors and missed captures by shape."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from s9_rgbd_actor import SHAPE_CLASSES
from so3_rgb_task import D405ExtrinsicsRandomizer, matrix_to_rot6d, quat_to_matrix, rot6d_to_matrix, state_quat_to_rot6d, state_slices_rot6d
from so3_task import goal_obs_from_pose_packet
from pose_observation import PoseHistory


def capture_errors(replay, *, expiry_ticks=5):
    """Recover captures before camera latency. Dataset streams stop at a hit or physical reset."""
    meta = replay.get('meta', {})
    if meta.get('schema') == 's9_physical_replay_v1':
        if meta.get('wrist_source', 'rendered_rgbd') != 'rendered_rgbd':
            raise ValueError('Optical error fitting requires rendered wrist images')
        received, state = replay['sensors'][..., -11:], replay['state'][:-1]
        active, mesh, seed = replay['active'], meta['object_id'], int(meta['seed'])
        if abs(meta['step_dt'] - .05) > 1e-6 or state.shape[:2] != received.shape[:2]:
            raise ValueError('Expected the 20 Hz online physical-replay layout')
    elif all(k in replay for k in ('primitive', 'shared_steps', 'q_camera', 'detected', 'physical_state', 'obs')):
        received = replay['obs'][..., 442:453]
        state = state_quat_to_rot6d(replay['physical_state'].flatten(0, 1)).reshape(*received.shape[:2], -1)
        active, mesh, seed = replay['active'], replay['object_id'], int(replay['seed'])
    else:
        raise ValueError('Only optical training replay with synchronized physical states is supported')
    if active.dtype != torch.bool or bool((active[1:] & ~active[:-1]).any()):
        raise ValueError('Expected single-episode, prefix-active camera streams')
    sl = state_slices_rot6d(21)
    packet = received[1:]  # capture at t arrives in the action observation at t+1
    detected = (packet[..., 9] > .5) & torch.isclose(packet[..., 10], packet.new_tensor(1. / expiry_ticks))
    keep = active[1:] & active[:-1]
    if not detected[keep].any():
        raise ValueError('No one-tick captures. Check the optical delay and expiry profile')
    physical_r = rot6d_to_matrix(state[:-1, :, sl.or6])
    observed_r = rot6d_to_matrix(packet[..., 3:9])
    if 'q_camera' in replay:  # independent capture-time trace available in branch pilots
        same_frame = detected & keep
        if not torch.equal(replay['detected'][:-1][keep], detected[keep]):
            raise ValueError('Recovered availability disagrees with the recorded raw captures')
        same_r = quat_to_matrix(replay['q_camera'][:-1])
        if not torch.allclose(observed_r[same_frame], same_r[same_frame], atol=5e-5, rtol=0):
            raise ValueError('Recovered orientation disagrees with capture-time orientation')
    delta_r = observed_r @ physical_r.mT
    delta_p = .05 * packet[..., :3] - state[:-1, :, sl.oq]
    delta = torch.cat((delta_p, matrix_to_rot6d(delta_r), detected.unsqueeze(-1)), dim=-1)
    # Failed captures carry no usable orientation or translation. The controller later
    # implements last-seen/expiry using this validity bit exactly as on an RGB-D rollout.
    delta = torch.where(detected.unsqueeze(-1), delta, 0.)
    traces = [(int(mesh[i]), delta[keep[:, i], i]) for i in range(len(mesh)) if keep[:, i].any()]
    return seed, traces


def load_traces(paths):
    all_traces, seeds = [], set()
    for path in paths:
        replay = torch.load(path, map_location='cpu', weights_only=True)
        seed, traces = capture_errors(replay)
        seeds.add(seed)
        all_traces.extend(traces)
    return seeds, all_traces


class ReplayWristSensor:
    """Sample measured error sequences for each simulated object's wrist capture. Training only."""

    def __init__(self, traces, *, device='cpu', seed=0, position_model=None):
        if not traces or any(t.ndim != 2 or t.shape[1] != 10 or not len(t) for _, t in traces):
            raise ValueError('Expected nonempty sequences of capture errors')
        self.offsets = pad_sequence([t for _, t in traces], batch_first=True).to(device)
        self.lengths = torch.tensor([len(t) for _, t in traces], device=device)
        groups = [[i for i, (mesh, _) in enumerate(traces) if mesh == obj] for obj in range(SHAPE_CLASSES)]
        if not all(groups):
            raise ValueError('Every one of the 24 fixed shapes needs optical training captures')
        self.counts = torch.tensor([len(group) for group in groups], device=device)
        self.indices = pad_sequence([torch.tensor(g) for g in groups], batch_first=True).to(device)
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.trace = self.cursor = None
        self.extrinsics = None
        self.position_model = position_model

    @classmethod
    def load(cls, path, *, device, seed):
        data = torch.load(path, map_location='cpu', weights_only=True)
        if data['schema'] == 's9_conditional_wrist_position_v1':
            from s9_position_calibration import PositionCalibration
            position = PositionCalibration.load(data['position'], device)
            return cls(data['traces'], device=device, seed=seed, position_model=position)
        if data['schema'] != 's9_one_tick_wrist_capture_v1':
            raise ValueError('Unknown wrist sensor checkpoint')
        return cls(data['traces'], device=device, seed=seed)

    def reset_streams(self, seed=None):
        self.trace = self.cursor = None
        if seed is not None:
            self.rng.manual_seed(seed)

    def target_extrinsics(self, renderer, count, sim_cfg):
        """Sample the actual companion camera with the same per-reset DR as the live wrist."""
        if self.extrinsics is None:
            self.extrinsics = D405ExtrinsicsRandomizer(pos_jitter_m=sim_cfg.d405_pos_jitter_mm / 1000.,
                                                      rot_jitter_deg=sim_cfg.d405_rot_jitter_deg)
        pos, quat = [], []
        for offset in range(0, count, renderer.M):
            slots = torch.arange(min(renderer.M, count-offset), device=renderer.device)
            self.extrinsics.randomize(renderer.env, slots)
            model = renderer.env.sim.model
            pos.append(model.cam_pos[slots, renderer.cam_id].clone())
            quat.append(model.cam_quat[slots, renderer.cam_id].clone())
        return torch.cat(pos), torch.cat(quat)

    def sample(self, mesh, reset):
        """Advance one contiguous error sequence per world. Reshuffle on reset or exhaustion."""
        if self.trace is None:
            self.trace = torch.zeros_like(mesh)
            self.cursor = torch.zeros_like(mesh)
            reset = torch.ones_like(mesh, dtype=torch.bool)
        new = reset | (self.cursor >= self.lengths[self.trace])
        chosen = (torch.rand(mesh.shape, generator=self.rng, device=mesh.device) * self.counts[mesh]).long()
        self.trace = torch.where(new, self.indices[mesh, chosen], self.trace)
        self.cursor = torch.where(new, 0, self.cursor)
        error = self.offsets[self.trace, self.cursor]
        self.cursor = self.cursor + 1
        return error

    def capture(self, position, rotation, mesh, reset, *, joints=None):
        if self.position_model is not None and (joints is None or joints.shape != (len(mesh), 42)):
            raise ValueError('The conditional training sensor requires current measured and commanded joints')
        error = self.sample(mesh, reset)
        valid = error[:, 9].bool()
        measured_r = rot6d_to_matrix(error[:, 3:9]) @ rotation
        measured_p = position + error[:, :3]
        if self.position_model is not None:
            pose = torch.cat((position / .05, matrix_to_rot6d(rotation)), -1)
            shape = torch.nn.functional.one_hot(mesh, SHAPE_CLASSES).to(position)
            measured_p = measured_p + self.position_model(pose, joints, shape)
        packet = torch.cat((measured_p / .05, matrix_to_rot6d(measured_r)), dim=-1)
        return torch.where(valid[:, None], packet, 0.), valid

    def observe(self, controller, state, base, encoded_goal, mesh, reset):
        if controller.delay != 1 or controller.expiry_ticks != 5:
            raise ValueError('These sequences use one control tick of optical latency and five ticks of expiry')
        sl = state_slices_rot6d(21)
        joints = (torch.cat((base[:, 189:210], base[:, 399:420]), -1)
                  if self.position_model is not None else None)
        measurement, valid = self.capture(state[:, sl.oq], rot6d_to_matrix(state[:, sl.or6]), mesh, reset,
                                           joints=joints)
        return controller.observe_capture(measurement, valid, base, encoded_goal, reset)


def describe(traces):
    def stats(rows):
        flat = torch.cat(rows)
        usable = flat[flat[:, 9].bool()]
        if not len(usable):
            return dict(frames=len(flat), valid=0)
        r = rot6d_to_matrix(usable[:, 3:9])
        cos = ((r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * .5).clamp(-1., 1.)
        sin = .5 * (r - r.mT).square().sum(dim=(-1, -2)).sqrt() / 2**.5
        angle = torch.atan2(sin, cos).rad2deg()
        position = 1000 * usable[:, :3].norm(dim=-1)
        q = angle.new_tensor([.50, .90, .99])
        longest_gap = 0
        for row in rows:
            gap = 0
            for ok in row[:, 9].tolist():
                gap = 0 if ok else gap + 1
                longest_gap = max(longest_gap, gap)
        return dict(frames=len(flat), valid=len(usable), valid_fraction=len(usable)/len(flat),
                    orientation_p50_p90_p99_deg=torch.quantile(angle, q).tolist(),
                    position_p50_p90_p99_mm=torch.quantile(position, q).tolist(),
                    fraction_valid_and_within_2_deg=int((angle <= 2).sum())/len(flat), longest_missed_run=longest_gap)
    return dict(all=stats([x for _, x in traces]),
                by_object={o:stats([x for m, x in traces if m == o]) for o in sorted(set(m for m, _ in traces))})


def replay_validation(sensor, trajectories):
    # Each independent trajectory gets its own simulated error sequence. The portfolio of
    # episode lengths and object identities matches the validation side exactly.
    outputs = []
    for mesh, trace in trajectories:
        sensor.reset_streams()
        obj = torch.tensor([mesh])
        seq = [sensor.sample(obj, torch.tensor([i == 0])) for i in range(len(trace))]
        outputs.append((mesh, torch.cat(seq)))
    return describe(outputs)


@torch.inference_mode()
def compare_actions(sensor, controller, replay):
    """Replay the same recorded hand states, joints and image targets through one frozen actor."""
    meta = replay['meta']
    if meta['schema'] != 's9_physical_replay_v1' or meta.get('wrist_source', 'rendered_rgbd') != 'rendered_rgbd':
        raise ValueError('Action comparison requires physical replay of rendered wrist images')
    sensor.reset_streams(meta['seed'] + 167)
    controller.history = None
    controller._target_image_shape = meta['optical_shape']
    base, target = meta['initial_observation'], meta['optical_goal']
    n = len(base)
    hand = base[:, :210].reshape(n, 10, 21)
    command = base[:, 210:].reshape(n, 10, 21)
    actual_history = PoseHistory(base, 3)
    reset = torch.ones(n, dtype=torch.bool)
    differences = []
    for t, current in enumerate(replay['sensors']):
        if t:
            hand = torch.cat((hand[:, 1:], current[:, None, :21]), 1)
            command = torch.cat((command[:, 1:], current[:, None, 21:42]), 1)
            base = torch.cat((hand.flatten(1), command.flatten(1)), -1)
            reset = replay['physics_done'][t-1]
        packet = current[:, -11:]
        actual = (base, actual_history.push(packet, reset), goal_obs_from_pose_packet(packet, target))
        if controller.shape_residual:
            actual += (meta['optical_shape'],)
        synthetic = sensor.observe(controller, replay['state'][t], base, target, meta['object_id'], reset)
        diff = controller.actor(torch.cat(actual, dim=-1)) - controller.actor(synthetic)
        differences.append(diff[replay['active'][t]])
    return torch.cat(differences)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', nargs='+', type=Path, required=True)
    parser.add_argument('--validate', nargs='+', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--actor', type=Path, help='Score action fidelity on online PPO validation replays')
    args = parser.parse_args()
    fit_seeds, fit = load_traces(args.fit)
    validation_seeds, validation = load_traces(args.validate)
    if fit_seeds & validation_seeds:
        raise ValueError('Entire seeds, including every action branch, must stay on one side')
    sensor = ReplayWristSensor(fit)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save(dict(schema='s9_one_tick_wrist_capture_v1', traces=fit, seeds=sorted(fit_seeds)), args.out/'sensor.pt')
    result = dict(fit_files=[str(p.resolve()) for p in args.fit], validation_files=[str(p.resolve()) for p in args.validate],
                  fit_seeds=sorted(fit_seeds), validation_seeds=sorted(validation_seeds),
                  real_validation=describe(validation), simulated_validation=replay_validation(sensor, validation))
    if args.actor is not None:
        from s9_rgbd_actor import S9RGBDActor
        controller = S9RGBDActor(args.actor, device='cpu', workers=1)
        try:
            errors = [compare_actions(sensor, controller, torch.load(p, map_location='cpu', weights_only=True))
                      for p in args.validate]
            errors = torch.cat(errors)
            rms = errors.square().mean(dim=-1).sqrt()
            result['actions'] = dict(actor=str(args.actor.resolve()), frames=len(rms),
                                     normalized_frame_rms_p50_p90_p99=torch.quantile(rms,torch.tensor([.5,.9,.99])).tolist(),
                                     normalized_rms=float(errors.square().mean().sqrt()))
        finally:
            controller.close()
    (args.out/'validation.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({arm: result[arm]['all'] for arm in ('real_validation','simulated_validation')})
