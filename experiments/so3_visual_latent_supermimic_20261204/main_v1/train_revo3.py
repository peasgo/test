import argparse
from collections import deque
from contextlib import ExitStack
import json
import math
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from latent import LatentModel, Observation, Policy, VisualActor, world_loss


class Replay:
    def __init__(self, capacity):
        self.capacity = capacity
        self.total = 0
        self.data = ()

    def append(self, *values):
        if not self.data:
            self.data = tuple(value.new_empty((self.capacity, *value.shape)) for value in values)
        for buffer, value in zip(self.data, values):
            buffer[self.total % self.capacity].copy_(value)
        self.total += 1

    def sample(self, batch_size, steps):
        first = max(0, self.total - self.capacity)
        last = self.total - steps + 1
        device = self.data[0].device
        starts = torch.randint(first, last, (batch_size,), device=device)
        env = torch.randint(self.data[0].size(1), (batch_size, 1), device=device)
        rows = (starts[:, None] + torch.arange(steps, device=device)) % self.capacity
        return tuple(value[rows, env] for value in self.data)


def angle_cosine(to_rotation, pose, goal):
    relative_trace = (to_rotation(pose) * to_rotation(goal)).sum(dim=(-2, -1))
    return ((relative_trace - 1.0) * 0.5).clamp(-1.0, 1.0)


def update_policy(model, policy, latent, goal, state_slices, to_rotation, horizon, actor_optimizer, critic_optimizer,
                  replay_action, anchor_weight, grasp_position):
    model.requires_grad_(False)
    policy.value.requires_grad_(False)
    try:
        features, rewards, continuations, values = [], [], [], []
        drift = F.mse_loss(policy(latent, goal), replay_action)
        physical = model.physical(latent)
        for _ in range(horizon):
            features.append(latent.detach())
            values.append(policy.critic(latent, goal))
            action = policy(latent, goal)
            latent, drop_logit = model.step(latent, action)
            future = model.physical(latent)
            progress = angle_cosine(to_rotation, future[..., state_slices.or6], goal) - angle_cosine(
                to_rotation, physical[..., state_slices.or6], goal,
            )
            drop = drop_logit.sigmoid()
            drift_from_grasp = (future[..., state_slices.oq] - grasp_position).norm(dim=-1)
            reward = (8.0 * progress - 1.5 * drop - 45.0 * (drift_from_grasp - 0.012).clamp_min(0)
                      - 0.02 * action.square().mean(-1))
            rewards.append(reward)
            continuations.append(1.0 - drop)
            physical = future
        values.append(policy.critic(latent, goal))
        future_return = values[-1]
        targets = []
        for reward, continuation, next_value in zip(reversed(rewards), reversed(continuations), reversed(values[1:])):
            future_return = reward + 0.98 * continuation * (0.05 * next_value + 0.95 * future_return)
            targets.append(future_return)
        actor_loss = -future_return.mean() + anchor_weight * drift
        step_optimizer(actor_loss, actor_optimizer, policy.actor.parameters())
    finally:
        model.requires_grad_(True)
        policy.value.requires_grad_(True)
    estimate = policy.critic(torch.stack(features), goal.expand(horizon, -1, -1))
    target = torch.stack(targets[::-1]).detach()
    critic_loss = F.smooth_l1_loss(estimate, target)
    step_optimizer(critic_loss, critic_optimizer, policy.value.parameters())
    return actor_loss.detach(), critic_loss.detach(), drift.detach()


def step_optimizer(loss, optimizer, parameters):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, 5.0, error_if_nonfinite=True)
    optimizer.step()


def write_model(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def run(args):
    legacy = args.project / "experiments" / "so3_rgb_supermimic"
    sys.path.insert(0, str(legacy))
    import so3_rgb_task as task
    from in_hand_rotation_mjlab.world_model import record
    from train_so3_rgb_supermimic import build_arg_parser
    import warp as wp

    device = "cuda:0"
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU using CUDA_VISIBLE_DEVICES before running this experiment")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    noise_rng = torch.Generator(device=device).manual_seed(args.seed + 2)
    wp.set_device(device)
    goal_rng = torch.Generator(device=device).manual_seed(args.seed + 1)
    sim_args = build_arg_parser().parse_args([
        "train", "--envs", str(args.envs), "--seed", str(args.seed), "--img-height", str(args.height),
        "--img-width", str(args.width), "--episode-seconds", str(args.episode_seconds),
        "--self-contact-weight", "0", "--d405-pos-jitter-mm", "0", "--d405-rot-jitter-deg", "0",
    ])
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "settings.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    with ExitStack() as stack:
        stack.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream(device))))
        env, wrapped, layout, recorder, _, _, _ = task.build_so3_rgb_env(
            sim_args, args.out, stack, device=device, enable_self_contact=False,
        )
        env.episode_length_buf.zero_()
        joints = layout.nj
        slices = task.state_slices_rot6d(joints)
        robot = env.scene["robot"]
        neutral = robot.data.default_joint_pos[0, layout.term.target_ids].clone()
        model = LatentModel(joints * 2, joints, slices.dim, args.latent).to(device)
        policy = Policy(args.latent, joints).to(device)
        visual_actor = VisualActor(model.encoder, policy.actor)
        architecture = {key: getattr(args, key) for key in ("history", "height", "width", "latent")}
        architecture.update(prop_dim=joints * 2, action_dim=joints)
        if args.evaluate:
            visual_actor, config = VisualActor.from_file(args.evaluate, device)
            if config != architecture:
                raise ValueError(f"evaluation dimensions must match the Actor checkpoint: {config}")
        model_optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        actor_optimizer = torch.optim.AdamW(policy.actor.parameters(), lr=1e-4)
        critic_optimizer = torch.optim.AdamW(policy.value.parameters(), lr=3e-4)
        replay = Replay(args.replay)
        observations = deque(maxlen=args.history)

        def observe(state):
            rgb = task.read_d405_rgb_float(env, out_hw=(args.height, args.width), depth_mask_max_m=0.25)
            prop = task.proprio_from_raw(state[:, slices.jq], state[:, slices.cmd], neutral, noise_std=sim_args.obs_noise)
            return (rgb.clamp(0, 1).mul(255).round().to(torch.uint8), prop)

        def new_goals(raw_state):
            batch = raw_state.size(0)
            axis = F.normalize(torch.randn(batch, 3, device=device, generator=goal_rng), dim=-1)
            yaw = axis.new_tensor((0, 0, 1)) * torch.where(axis[:, 2:] >= 0, 1, -1)
            sample_3d = torch.rand(batch, 1, device=device, generator=goal_rng) < args.full_so3_prob
            axis = torch.where(sample_3d, axis, yaw)
            angle = torch.rand(batch, 1, device=device, generator=goal_rng)
            angle = math.radians(args.goal_min) + angle * math.radians(args.goal_max - args.goal_min)
            initial_rotation = task.quat_to_matrix(raw_state[:, 3 * joints + 3:3 * joints + 7])
            return task.matrix_to_rot6d(task.so3_exp(axis * angle) @ initial_rotation)

        raw = record.read_state(env, layout)
        state = task.state_quat_to_rot6d(raw, nj=joints)
        initial_state = state.clone()
        goal = new_goals(raw)
        initial_goal = goal.clone()
        grasp_position = state[:, slices.oq].clone()
        reset = torch.ones(args.envs, dtype=torch.bool, device=device)
        reached = torch.zeros_like(reset)
        hold = torch.zeros_like(reset, dtype=torch.long)
        finished = torch.zeros_like(reset)
        initial_angle = angle_cosine(task.rot6d_to_matrix, state[:, slices.or6], goal).acos().rad2deg()
        best_angle = initial_angle.clone()
        result = torch.zeros(args.envs, dtype=torch.int8, device=device)
        outcome_step = torch.zeros(args.envs, dtype=torch.int32, device=device)
        action_visual_delta = None
        explore_noise = torch.zeros(args.envs, joints, device=device)
        outcomes = torch.zeros(4, device=device)
        angle_total = torch.zeros((), device=device)
        samples = 0

        @torch.no_grad()
        def collect(explore, step):
            nonlocal state, goal, reset, reached, hold, best_angle, finished, samples, action_visual_delta
            rgb, prop = observe(state)
            if args.vision_input == "shuffled":
                rgb = rgb.roll(1, dims=0)
            observations.append((rgb, prop, reset))
            if len(observations) < args.history:
                obs = [observations[0]] * (args.history - len(observations)) + list(observations)
            else:
                obs = observations
            rgb_hist, prop_hist, resets = (torch.stack(items, dim=1) for items in zip(*obs))
            action = visual_actor(Observation(rgb_hist, prop_hist, resets, goal))
            if args.evaluate and step == 1:
                changed = visual_actor(Observation(rgb_hist.roll(1, dims=0), prop_hist, resets, goal))
                action_visual_delta = (changed - action).abs().mean(-1)
            if explore:
                noise = torch.randn(action.shape, device=device, generator=noise_rng)
                explore_noise.mul_(0.85).add_(noise, alpha=math.sqrt(1.0 - 0.85**2))
                action = (action + explore * explore_noise).clamp(-1, 1)
            recorder.clear()
            _, _, done, _ = wrapped.step(action)
            done = done.bool().flatten()
            raw_next = record.read_state(env, layout)
            raw_terminal = raw_next.clone()
            if done.any() and len(recorder.ids):
                raw_terminal[recorder.ids] = recorder.rows
            next_state = task.state_quat_to_rot6d(raw_next, nj=joints)
            terminal_state = task.state_quat_to_rot6d(raw_terminal, nj=joints)
            drop = done & ~env.reset_time_outs.bool().flatten()
            cosine = angle_cosine(task.rot6d_to_matrix, terminal_state[:, slices.or6], goal)
            near = (cosine >= math.cos(0.25)) & ~drop
            hold = torch.where(near, hold + 1, 0)
            reached = reached | (hold >= 2)
            error = cosine.acos().rad2deg()
            if args.evaluate:
                valid = ~finished
                best_angle = torch.where(valid & ~drop, torch.minimum(best_angle, error), best_angle)
                ended = (done | reached) & valid
                result[ended] = torch.where(reached[ended], 1, torch.where(drop[ended], 2, 3)).to(result.dtype)
                outcome_step[ended] = step
                finished = finished | ended
            else:
                valid = torch.ones_like(done)
                ended = done
                replay.append(rgb, prop, state, terminal_state, action, done, drop, reset, goal, grasp_position)
            outcomes.add_(torch.stack((ended.sum(), (reached & ended).sum(), (drop & ended).sum(), (ended & ~drop & ~reached).sum())))
            angle_total.add_((error * valid).sum())
            samples += int(valid.sum()) if args.evaluate else args.envs
            if done.any():
                goal = goal.clone()
                goal[done] = new_goals(raw_next[done])
                grasp_position[done] = next_state[done, slices.oq]
                explore_noise[done] = 0
                hold[done] = 0
            state, reset, reached = next_state, done, reached & ~done

        if args.evaluate:
            for step in range(1, math.ceil(args.episode_seconds / env.step_dt) + 3):
                collect(0.0, step)
                if finished.all():
                    break
            episodes, hits, drops, timeouts = [int(x) for x in outcomes.tolist()]
            if episodes != args.envs or hits + drops + timeouts != episodes:
                raise RuntimeError(f"Evaluation accounted for {episodes} of {args.envs} first episodes")
            metrics = dict(
                episodes=episodes, hits=hits, drops=drops, timeouts=timeouts, seed=args.seed,
                vision_input=args.vision_input, mean_angle_deg=float(angle_total / samples),
                mean_initial_angle_deg=float(initial_angle.mean()),
                mean_best_progress_deg=float((initial_angle - best_angle).mean()),
                mean_image_action_delta=float(action_visual_delta.mean()),
            )
            summary = json.dumps(metrics, allow_nan=False)
            (args.out / "evaluation.json").write_text(summary + "\n")
            trials = [dict(environment=i, initial_angle_deg=start, best_angle_deg=best, outcome=outcome, steps=steps,
                           goal=target, initial_state=initial, image_action_delta=delta)
                      for i, (start, best, outcome, steps, target, initial, delta) in enumerate(zip(
                          initial_angle.tolist(), best_angle.tolist(), result.tolist(), outcome_step.tolist(),
                          initial_goal.tolist(), initial_state.tolist(), action_visual_delta.tolist()))]
            (args.out / "trials.json").write_text(json.dumps(trials, allow_nan=False) + "\n")
            print(summary, flush=True)
            return

        for step in range(args.warmup):
            collect(args.warmup_noise, step)
        stored_state = replay.data[2][:args.warmup]
        model.state_mean.copy_(stored_state.mean(dim=(0, 1)))
        model.state_scale.copy_(stored_state.std(dim=(0, 1)).clamp_min(0.05))
        write_model(args.out / "initial_actor.pt", {"actor": visual_actor.state_dict(), "config": architecture, "update": 0})
        with (args.out / "metrics.jsonl").open("w") as metrics_file:
            for update in range(1, args.updates + 1):
                for step in range(args.collect):
                    explore = args.warmup_noise if update <= args.model_warmup else args.exploration_noise
                    collect(explore, step)
                for _ in range(args.model_steps):
                    batch = replay.sample(args.batch, args.history + args.horizon)
                    loss, components = world_loss(model, batch, args.history, slices)
                    step_optimizer(loss, model_optimizer, model.parameters())
                actor, critic, drift = None, None, None
                if update > args.model_warmup:
                    with torch.no_grad():
                        latent = model.encoder(batch[0][:, :args.history], batch[1][:, :args.history], batch[7][:, :args.history])[:, -1]
                    actor, critic, drift = update_policy(
                        model, policy, latent, batch[8][:, args.history - 1], slices, task.rot6d_to_matrix,
                        args.horizon, actor_optimizer, critic_optimizer, batch[4][:, args.history - 1],
                        args.behavior_anchor_weight, batch[9][:, args.history - 1],
                    )
                if update == 1 or update % args.log_every == 0 or update == args.updates:
                    reconstruction, prediction, alignment, drop_loss, motion_loss = components.tolist()
                    episodes, hits, drops, timeouts = [int(x) for x in outcomes.tolist()]
                    row = dict(
                        update=update, state_loss=reconstruction, prediction_loss=prediction, latent_loss=alignment,
                        drop_loss=drop_loss, motion_loss=motion_loss, actor_loss=float(actor) if actor is not None else None,
                        critic_loss=float(critic) if critic is not None else None, episodes=episodes,
                        replay_action_mse=float(drift) if drift is not None else None,
                        hits=hits, drops=drops, timeouts=timeouts, mean_angle_deg=float(angle_total / samples),
                        peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30,
                    )
                    message = json.dumps(row, allow_nan=False)
                    print(message, flush=True)
                    metrics_file.write(message + "\n")
                    metrics_file.flush()
                if update % args.checkpoint_every == 0 or update == args.updates:
                    write_model(args.out / "latest.pt", {
                        "model": model.state_dict(), "policy": policy.state_dict(), "config": architecture, "update": update,
                    })
                    actor_checkpoint = {"actor": visual_actor.state_dict(), "config": architecture, "update": update}
                    write_model(args.out / f"actor_{update:05d}.pt", actor_checkpoint)
                    write_model(args.out / "actor.pt", actor_checkpoint)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a visual latent SuperMimic policy for Revo3 in simulation")
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument("--vision-input", choices=("observed", "shuffled"), default="observed")
    parser.add_argument("--goal-min", type=float, default=25.0)
    parser.add_argument("--goal-max", type=float, default=55.0)
    parser.add_argument("--full-so3-prob", type=float, default=1.0)
    parser.add_argument("--episode-seconds", type=float, default=6.0)
    parser.add_argument("--behavior-anchor-weight", type=float, default=0.0)
    parser.add_argument("--warmup-noise", type=float, default=0.32)
    parser.add_argument("--exploration-noise", type=float, default=0.18)
    for key, value in dict(envs=32, seed=42, height=96, width=128, replay=160, history=4, horizon=4,
                           latent=128, batch=48, warmup=32, model_warmup=30, updates=160,
                           model_steps=2, collect=4, log_every=10, checkpoint_every=25).items():
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=value)
    args = parser.parse_args()
    if min(args.history, args.horizon, args.collect, args.model_steps, args.log_every, args.checkpoint_every) < 1:
        parser.error("history, horizon, collect, model steps and logging/checkpoint intervals must be positive")
    if not args.history + args.horizon <= args.warmup <= args.replay:
        parser.error("replay must hold every warmup step, and warmup must fill at least one training window")
    if not 0 < args.goal_min <= args.goal_max <= 180 or not 0 <= args.full_so3_prob <= 1:
        parser.error("invalid goal angles or SO(3) sampling probability")
    if not math.isfinite(args.behavior_anchor_weight) or args.behavior_anchor_weight < 0:
        parser.error("behavior anchor weight must be finite and nonnegative")
    if not all(0 <= noise <= 1 for noise in (args.warmup_noise, args.exploration_noise)):
        parser.error("exploration noise must be within [0, 1]")
    if args.vision_input == "shuffled" and (not args.evaluate or args.envs < 2):
        parser.error("shuffled images require evaluation with at least two environments")
    return args


if __name__ == "__main__":
    run(parse_args())
