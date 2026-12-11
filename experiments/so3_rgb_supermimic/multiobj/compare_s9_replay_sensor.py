"""Development-only paired wrist-sensor intervention. Score against an existing true RGB-D arm."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
import warp as wp

import eval_s9_rgbd_actor as evaluation
from in_hand_rotation_mjlab.world_model import record
from s9_replay_sensor import ReplayWristSensor
from s9_rgbd_actor import S9RGBDActor
from so3_rgb_task import state_quat_to_rot6d


def run(args):
    reference = json.loads(args.rgbd_report.read_text())
    protocol = reference['protocol']
    seed, = protocol['seeds']
    digest = hashlib.sha256(args.actor.read_bytes()).hexdigest()
    if (not reference['complete'] or digest != reference['actor_sha256'] or protocol['cpu_shards'] != 1
            or 'correct' not in reference['trials'] or protocol['device'] != 'cpu'):
        raise ValueError('Expected a completed, single-seed, unsharded CPU RGB-D report from these weights')
    cfg = argparse.Namespace(device='cpu', worlds=protocol['worlds'], seconds=protocol['duration_s'],
                             min_goal_deg=protocol['min_goal_deg'], max_goal_deg=protocol['max_goal_deg'])
    wp.set_device('cpu')
    make_env = evaluation.build_multiobj_rgb_env
    context = {}
    def bind_env(*a, **kw):
        environment = make_env(*a, **kw)
        context.update(env=environment[0], layout=environment[2], objects=environment[-2])
        return environment

    sensor = ReplayWristSensor.load(args.sensor, device='cpu', seed=seed+167)
    class SimulatedCaptureActor(S9RGBDActor):
        @torch.inference_mode()
        def step(self, wrist, base, goal, reset):
            state = state_quat_to_rot6d(record.read_state(context['env'], context['layout']))
            obs = sensor.observe(self, state, base, goal, context['objects'].obj_idx, reset)
            return self.actor(obs)

    policy = SimulatedCaptureActor(args.actor, device='cpu', workers=1)
    try:
        with patch.object(evaluation, 'build_multiobj_rgb_env', bind_env):
            _, fingerprints, first, rows = evaluation.evaluate(cfg, policy, seed, 'correct', args.out.parent/'sensor_closed_loop_env')
    finally:
        policy.close()
    actual = reference['arm_fingerprints'][str(seed)]['correct']['per_world']
    if fingerprints['per_world'] != actual:
        raise ValueError('Physical/sensory starts differ; cannot compare trajectories')
    before = reference['trials']['correct']
    for a,b in zip(before, rows, strict=True):
        if (a['world'], a['object']) != (b['world'], b['object']):
            raise ValueError('World order differs')
    result = dict(protocol=protocol, actor_sha256=digest, sensor_sha256=hashlib.sha256(args.sensor.read_bytes()).hexdigest(),
                  comparison='Identical physics, RGB-D target, weights and joint measurements; replace live wrist readout only.',
                  matched_worlds=len(rows), matched_fields=sorted(actual[0]),
                  real_rgbd=evaluation.score_rows(before), replay_wrist=evaluation.score_rows(rows),
                  gained=sum(b['hit'] and not a['hit'] for a,b in zip(before,rows)),
                  lost=sum(a['hit'] and not b['hit'] for a,b in zip(before,rows)),
                  rgbd_report=str(args.rgbd_report.resolve()), simulated_wrist_trials=[
                      {k:v for k,v in row.items() if k!='optical'} for row in rows])
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['real_rgbd'], result['replay_wrist'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('actor', 'sensor', 'rgbd-report', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(parser.parse_args())
