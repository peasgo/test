"""Compare the released and same-frame reuse paths on RGB-D, detection history, and actions."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from s9_rgbd_actor import S9RGBDActor, matrix_to_rot6d


def _store(result, name, left, right):
    bits_equal = torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))
    result['bitwise_equal'][name] = result['bitwise_equal'].get(name, True) and bits_equal
    finite = torch.isfinite(left) & torch.isfinite(right)
    error = (left[finite].float() - right[finite].float()).abs().max().item() if finite.any() else None
    old = result['max_finite_abs_difference'].get(name)
    result['max_finite_abs_difference'][name] = max(old or 0., error or 0.) if old is not None or error is not None else None


@torch.inference_mode()
def check_wrist_features(policy, wrist_sequence, base_sequence, encoded_goal):
    """Read current device tensors in an existing process; leave the live controller's history untouched.

    wrist_sequence is [T,B,4,96,128], base_sequence is [T,B,420], and encoded_goal is
    [B,4] from recent target images. To exercise a packet arriving, supply at least delay+1 ticks.
    """
    if (wrist_sequence.ndim != 5 or wrist_sequence.shape[0] <= policy.delay
            or base_sequence.shape != (*wrist_sequence.shape[:2],420)
            or encoded_goal.shape != (wrist_sequence.shape[1],4)):
        raise ValueError('Expected time-aligned wrist sequence, joint history, and encoded image goals')
    controllers = [copy.copy(policy), copy.copy(policy)]
    for ctrl in controllers:
        ctrl.history = None
    result = dict(device=str(encoded_goal.device), ticks=len(wrist_sequence), streams=len(encoded_goal),
                  valid=0, missed=0, missed_per_tick=[], bitwise_equal={}, max_finite_abs_difference={})
    for tick, (image, joints) in enumerate(zip(wrist_sequence, base_sequence, strict=True)):
        image = image.to(encoded_goal.device)
        joints = joints.to(encoded_goal.device)
        outputs = []
        reset = torch.full((len(image),), tick == 0, dtype=torch.bool, device=image.device)
        for reuse, ctrl in zip((False, True), controllers, strict=True):
            pos, rot, valid = ctrl.optics(image, reuse_wrist_features=reuse)
            packet = torch.cat((pos / .05, matrix_to_rot6d(rot)), -1)
            obs = ctrl.observe_capture(packet, valid, joints, encoded_goal, reset)
            outputs.append((pos, rot, valid, obs, ctrl.actor(obs)))
        result['valid'] += int(outputs[0][2].sum())
        misses = int((~outputs[0][2]).sum())
        result['missed'] += misses
        result['missed_per_tick'].append(misses)
        names = ('position_m','rotation','detected','delayed_policy_input','action')
        for name, (left, right) in zip(names, zip(*outputs, strict=True), strict=True):
            _store(result, name, left, right)
    result['passed'] = all(result['bitwise_equal'].values())
    return result


class TrainingWristFeatureCheck:
    """Verify same-device arithmetic once per process using consecutive live training captures."""

    def __init__(self, directory, update):
        self.directory = Path(directory)
        self.update = update
        self.samples = []
        self.finished = False

    def _save(self, result):
        from s9_training_state import write_configuration
        result['update'] = self.update
        write_configuration(self.directory / f'wrist_feature_reuse_{self.update:05d}.json', result)
        write_configuration(self.directory / 'wrist_feature_reuse.json', result)
        self.samples.clear()
        self.finished = True

    def capture(self, policy, image, joints, goal):
        if self.finished:
            return
        self.samples.append((image.detach().to('cpu', copy=True), joints.detach().to('cpu', copy=True)))
        if len(self.samples) < max(4, policy.delay + 2):
            return
        try:
            frames, bases = (torch.stack(xs) for xs in zip(*self.samples, strict=True))
            live = check_wrist_features(policy, frames, bases, goal)
            missed_frames = frames[:, :1].clone()
            missed_frames[1, :, :3] = 0.
            missed_frames[1, :, 3:] = 1.
            single = copy.copy(policy)
            if single._target_image_shape is not None:
                single._target_image_shape = single._target_image_shape[:1]
            missing = check_wrist_features(single, missed_frames, bases[:, :1], goal[:1])
            enabled = live['passed'] and live['valid'] > 0 and missing['passed'] and missing['missed_per_tick'][1] == 1
            result = dict(enabled=enabled, live=live, blank_capture_at_tick_1=missing)
        except (RuntimeError, ValueError) as error:
            result = dict(enabled=False, error=f'{type(error).__name__}: {error}')
        self._save(result)
        policy.optics.reuse_wrist_features = result['enabled']
        print(f"same-frame wrist feature check: enabled={result['enabled']} report={self.directory/'wrist_feature_reuse.json'}", flush=True)

    def close_episode(self):
        if not self.finished:
            self._save(dict(enabled=False, collected_ticks=len(self.samples),
                            reason='First real episode ended before sufficient consecutive capture ticks'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actor', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu','cuda:0'), default='cpu')
    parser.add_argument('--capture', type=Path, required=True, nargs='+',
                        help='Per-shard evaluator initial_inputs.npz files with wrist, proprio, and goal image')
    parser.add_argument('--exercise-miss', action='store_true', help='Include an additional blank wrist capture at tick one')
    parser.add_argument('--rescue-source', type=Path, help='Validation replay with uint8 wrist frames')
    parser.add_argument('--rescue-index', type=int, action='append', default=[])
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if args.device.startswith('cuda') and torch.cuda.device_count() != 1:
        parser.error('Expose the one GPU already assigned to this process')
    if bool(args.rescue_source) != bool(args.rescue_index):
        parser.error('Specify the source and its recorded wrist indices together')
    torch.set_num_threads(1)
    fields = {key: [] for key in ('wrist','proprio','correct_goal_image')}
    for path in args.capture:
        with np.load(path) as source:
            for key in fields:
                fields[key].append(torch.from_numpy(source[key]))
    images, base, goals = [torch.cat(rows).to(args.device) for rows in fields.values()]
    if args.rescue_source:
        data = torch.load(args.rescue_source, weights_only=True, mmap=True, map_location='cpu')
        frames = data['wrist'][args.rescue_index].float() / 255.
        frames = torch.cat((frames[:, :3], 2 * frames[:, 3:] - 1), 1).to(images)
        images = torch.cat((images,frames))
        base = torch.cat((base,base[:1].expand(len(frames),-1)))
        goals = torch.cat((goals,goals[:1].expand(len(frames),-1,-1,-1)))
    policy = S9RGBDActor(args.actor, device=args.device, workers=1)
    try:
        encoded = policy.encode_goal(goals)
        sequence = images.expand(4,*images.shape).clone()
        if args.exercise_miss:
            sequence[1,0,:3] = 0.
            sequence[1,0,3:] = 1.
        report = check_wrist_features(policy, sequence, base.expand(4,*base.shape), encoded)
        if args.exercise_miss and not report['missed']:
            report['passed'] = False
        print(json.dumps(report,indent=2))
        if args.report:
            args.report.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        if not report['passed']:
            raise SystemExit(1)
    finally:
        policy.close()


if __name__ == '__main__':
    main()
