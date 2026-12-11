"""Save independent, paired CPU visual-policy rollouts for achieved-goal relabeling."""

import argparse
import hashlib
from pathlib import Path
import torch
import warp as wp

from eval_s9_rgbd_actor import evaluate
from s9_rgbd_actor import S9RGBDActor
from so3_rgb_task import matrix_to_quat, rot6d_to_matrix
from upstream_env import context_full


def finger_basis(joint_names):
    """Seven signed intervention directions in the supplied actuator order."""
    fingers = ['thumb', 'index', 'middle', 'ring', 'little']
    basis = torch.zeros(len(fingers) + 2, len(joint_names))
    for i, name in enumerate(joint_names):
        finger = fingers.index(name.split('_')[1])
        joint = name.split('_')[2]
        if joint in ('MCP','PIP','DIP'):
            basis[finger, i] = 1.
        elif finger == 0:
            basis[5, i] = 1.
        else:
            basis[6, i] = [0., -1., -.3, .3, 1.][finger]
    return basis


class ForkedActor(S9RGBDActor):
    """Explore one known action offset from a shared physical and visual decision state."""

    def configure(self, worlds, seed, branch, shared_steps, strength):
        self.tick = 0
        self.shared_steps = shared_steps
        basis = finger_basis(self.joint_names)
        rng = torch.Generator().manual_seed(seed + 60353)
        self.primitive = (torch.rand(worlds, len(basis), generator=rng) * 2. - 1.) * branch
        self.joint_offset = strength * (self.primitive @ basis)

    @torch.inference_mode()
    def step(self, image, base_proprio, encoded_goal, reset):
        self.last_observation = self.observe(image, base_proprio, encoded_goal, reset)
        mean = self.action_logits(self.last_observation)
        if self.tick >= self.shared_steps:
            mean = mean + self.joint_offset
        self.tick += 1
        self.last_action = mean.tanh()
        return self.last_action


def collect(args):
    args.device = 'cpu'
    args.seconds = (args.shared_steps + args.horizon + 1) * .05
    wp.set_device(args.device)
    controller = ForkedActor(args.actor, device='cpu', workers=args.workers)
    try:
        for seed in args.seeds:
            for branch in ((1,-1,0) if getattr(args, 'include_nominal', False) else (1,-1)):
                output = args.out / f's{seed}_{branch:+}.pt'
                if output.is_file():
                    saved = torch.load(output, map_location='cpu', weights_only=True)
                    if (saved['actor_sha256'], saved['worlds'], saved['shared_steps'], saved['horizon'],
                        saved['strength'], saved['min_goal_deg'], saved['max_goal_deg']) != (
                            args.actor_sha256, args.worlds, args.shared_steps, args.horizon, args.strength,
                            args.min_goal_deg, args.max_goal_deg):
                        raise ValueError(f'Incompatible existing rollout {output}')
                    continue
                controller.configure(args.worlds, seed, branch, args.shared_steps, args.strength)
                capture = {}
                metadata = {}

                def observe(policy, env, layout, objects, initial, state, target_code, base_obs,
                            previous_action, hold, active, *, physical_goal, tick):
                    if tick == 0:
                        ctx, columns = context_full(env)
                        metadata.update(object_id=objects.obj_idx.cpu().clone(), goal_optical=target_code.cpu().clone(),
                                        goal_physical=physical_goal.cpu().clone(), primitive=policy.primitive.clone(),
                                        physical_context=ctx.cpu().clone(), context_columns=columns,
                                        object_context=objects.obj_xi.cpu().clone(), joint_names=list(policy.joint_names),
                                        target_ids=layout.term.target_ids.tolist(), step_dt=policy.dt)
                    rotation = rot6d_to_matrix(policy.queue[:, -1, 3:9])
                    q = slice(3 * layout.nj + 3, 3 * layout.nj + 7)
                    sample = dict(obs=policy.last_observation, action=policy.last_action,
                                  q_camera=matrix_to_quat(rotation), detected=policy.available[:, -1],
                                  q_physical=state[:, q], active=active, physical_state=state)
                    for k, v in sample.items():
                        capture.setdefault(k, []).append(v.cpu().clone())

                _, _, _, rows = evaluate(args, controller, seed, 'correct',
                                         args.out/f'env_{seed}_{branch:+}', on_start=observe)
                payload = {k:torch.stack(v) for k,v in capture.items()}
                payload.update(metadata, rows=rows, seed=seed, branch=branch, shared_steps=args.shared_steps,
                               horizon=args.horizon, strength=args.strength, worlds=args.worlds,
                               min_goal_deg=args.min_goal_deg, max_goal_deg=args.max_goal_deg,
                               weights=str(args.actor.resolve()), actor_sha256=args.actor_sha256)
                temp = output.with_suffix('.partial')
                torch.save(payload,temp)
                temp.replace(output)
                print(f'Wrote {output} with {len(rows)} visual-policy rollouts', flush=True)
    finally:
        controller.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--actor', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seeds', nargs='+', type=int, required=True)
    p.add_argument('--worlds', type=int, default=24)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--shared-steps', type=int, default=6)
    p.add_argument('--horizon', type=int, default=24)
    p.add_argument('--strength', type=float, default=.6)
    p.add_argument('--include-nominal', action='store_true',
                   help='Also record the unchanged optical controller from the identical physical prefix.')
    p.add_argument('--min-goal-deg', type=float, default=25.)
    p.add_argument('--max-goal-deg', type=float, default=180.)
    args = p.parse_args()
    if min(args.worlds,args.workers,args.shared_steps,args.horizon)<1 or not 0 < args.strength <= 2:
        p.error('Positive physical batch, horizon, shared prefix and exploration strength required')
    if len(set(args.seeds)) != len(args.seeds):
        p.error('Use unique simulation seeds')
    args.actor_sha256 = hashlib.sha256(args.actor.read_bytes()).hexdigest()
    args.out.mkdir(exist_ok=True, parents=True)
    collect(args)
