"""Evaluate image-conditioned actors on separately replayed, physically attained goals."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
from runpy import run_path

import torch
import warp as wp

from collect_public_snapshot import capture_simulator, frame_and_prop
from learning import unpack_image
from task_adapter import GOAL_TOL_RAD, HOLD_STEPS, build_arg_parser, geodesic_error, relative_quat
from in_hand_rotation_mjlab.world_model import record
from so3_task import quat_conj, quat_mul


def record_rollout(sim, count, *, actor=None, goal_images=None, commands=None, noise=0., generator=None):
    """Keep terminal observations and monotone validity when the simulator auto-resets."""
    sim.previous.zero_()
    running = torch.ones(len(sim.previous), dtype=torch.bool, device=sim.device)
    perturbation = torch.zeros_like(sim.previous)
    if actor is not None:
        memory = sim.previous.new_zeros(len(running), actor.encoder.memory.weight_hh.size(1))
        goals = actor.encode_goal(unpack_image(goal_images))
    states, controls, valid, fallen = [], [], [], []
    for tick in range(count):
        if actor is None:
            action = commands[:, tick]
        else:
            image, prop = frame_and_prop(sim)
            action, memory = actor.step(unpack_image(image), prop, goals, memory)
            if noise:
                eps = torch.randn(action.shape, device=sim.device, generator=generator)
                perturbation.mul_(.85).add_(eps, alpha=math.sqrt(1 - .85**2))
                action = (action + noise * perturbation).clamp(-1., 1.)
        sim.rec.clear()
        _, _, done, _ = sim.vec.step(action)
        done = done.flatten().bool()
        drop = done & ~sim.env.reset_time_outs.flatten().bool()
        state = record.read_state(sim.env, sim.layout).clone()
        if done.any():
            recorded = sim.rec.ids
            if recorded is None or not torch.isin(done.nonzero().flatten(), recorded).all():
                raise RuntimeError("The simulator did not preserve the terminal states")
            state[recorded] = sim.rec.rows
        states.append(state)
        controls.append(action)
        fallen.append(running & drop)
        valid.append(running & ~drop)
        running = running & ~done
        sim.previous.copy_(action)
    return tuple(torch.stack(items, dim=1) for items in (states, controls, valid, fallen))


def select_goals(states, valid, start):
    """Choose the earliest stable 25–55 degree turn from physically executed trajectories."""
    future = states[..., 66:70]
    turn = geodesic_error(start[None, :, None, 66:70], future)
    steady = geodesic_error(future[:, :, :-1], future[:, :, 1:]) < math.radians(5.7)
    close = (states[..., 63:66] - start[None, :, None, 63:66]).norm(dim=-1) < .035
    valid = valid & close
    angle = turn[..., :-1]
    eligible = (valid[..., :-1] & valid[..., 1:] & steady &
                (angle >= math.radians(25.)) & (angle <= math.radians(55.)))
    # Rank by time first, then by the registered donor order to break ties.
    donors, n, _ = eligible.shape
    options = eligible.permute(1, 2, 0).reshape(n, -1)
    ix = options.int().argmax(dim=1)
    donor = ix % donors
    tick = ix // donors
    rows = torch.arange(n, device=states.device)
    return future[donor, rows, tick], donor, tick, options.any(dim=1)


def score_rollout(states, valid, fallen, goal):
    distance = geodesic_error(states[..., 66:70], goal[:, None])
    ok = (distance <= GOAL_TOL_RAD) & valid
    held = ok.unfold(1, HOLD_STEPS, 1).all(-1)
    hit = torch.nn.functional.pad(held, (HOLD_STEPS - 1, 0)).cummax(1).values
    return hit.any(1), (fallen & ~hit).any(1), distance.masked_fill(~valid, torch.pi).amin(1).rad2deg()


@torch.no_grad()
def evaluate_seed(args, seed, donor, control, candidate, interaction):
    torch.manual_seed(seed)
    cfg = build_arg_parser().parse_args([])
    cfg.envs, cfg.img_height, cfg.img_width, cfg.episode_seconds = args.envs, 96, 128, 6.
    cfg.seed = seed
    with ExitStack() as stack:
        stack.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream("cuda:0"))))
        sim = interaction(cfg, args.out / str(seed), stack, donor, None)
        frame, prop = frame_and_prop(sim)
        start = record.read_state(sim.env, sim.layout).clone()
        objects = sim.objects.obj_idx.clone()
        restore = capture_simulator(sim)

        def reset():
            restore()
            sim.previous.zero_()
            replay_frame, replay_prop = frame_and_prop(sim)
            physical = record.read_state(sim.env, sim.layout)
            return ((replay_frame == frame).flatten(1).all(1) &
                    (replay_prop - prop).abs().amax(1).le(1e-5) &
                    (physical - start).abs().amax(1).le(1e-5) &
                    (sim.objects.obj_idx == objects))

        donor_rollouts, matched = [], []
        for ix, noise in enumerate((0., .26, .42)):
            matched.append(reset())
            generator = torch.Generator(device=sim.device).manual_seed(seed + 8107 + ix)
            donor_rollouts.append(record_rollout(sim, 49, actor=donor, goal_images=sim.goal_image,
                                                 noise=noise, generator=generator))
        states, commands, alive, _ = (torch.stack(value) for value in zip(*donor_rollouts))
        alive &= torch.stack(matched)[..., None]
        goal, donor_id, when, witnessed = select_goals(states, alive, start)
        rows = torch.arange(len(goal), device=goal.device)
        replayable = reset()
        replay_state, _, replay_live, replay_fallen = record_rollout(sim, 49, commands=commands[donor_id, rows])
        reproduced, _, _ = score_rollout(replay_state, replay_live, replay_fallen, goal)
        proof = witnessed & replayable & reproduced

        restored = [reset()]
        pixels = sim.render_goal(rows, goal)
        scored = {}
        for name, policy in (("control", control), ("candidate", candidate)):
            if name == "candidate":
                restored.append(reset())
            trajectory, _, valid, fallen = record_rollout(sim, sim.env.max_episode_length, actor=policy, goal_images=pixels)
            scored[name] = score_rollout(trajectory, valid, fallen, goal)
        if args.swap_goal:
            origin = start[:, 66:70]
            opposite = quat_mul(quat_conj(relative_quat(origin, goal)), origin)
            restored.append(reset())
            opposite_pixels = sim.render_goal(rows, opposite)
            for name, policy in (("control", control), ("candidate", candidate)):
                if name == "candidate":
                    restored.append(reset())
                trajectory, _, valid, fallen = record_rollout(sim, sim.env.max_episode_length, actor=policy,
                                                               goal_images=opposite_pixels)
                scored[name + "_swap_reachable"] = score_rollout(trajectory, valid, fallen, goal)
                scored[name + "_swap_opposite"] = score_rollout(trajectory, valid, fallen, opposite)
        comparable = proof & torch.stack(restored).all(0)
        angle = geodesic_error(start[:, 66:70], goal).rad2deg()
        eligible = comparable.nonzero().flatten().tolist()
        trials = [dict(seed=seed, lane=i, object=int(objects[i]), angle_deg=float(angle[i]), donor=int(donor_id[i]),
                       donor_step=int(when[i]) + 1, **{
                           name: dict(hit=bool(hit[i]), drop=bool(drop[i]), best_error_deg=float(error[i]))
                           for name, (hit, drop, error) in scored.items()}) for i in eligible]
    return dict(seed=seed, starts=args.envs, observed=int(witnessed.sum()), replayed=int(proof.sum()),
                matched=int(comparable.sum())), trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("donor", "control", "candidate", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--swap-goal", action="store_true", help="Also show the opposite goal at the identical start.")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or args.envs < 1:
        parser.error("Use distinct seeds and at least one environment")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one physical GPU")
    torch.cuda.set_device(0)
    wp.set_device("cuda:0")
    interaction = run_path(str(Path(__file__).with_name("train.py")))["Interaction"]
    args.out.mkdir(parents=True, exist_ok=False)
    policies = [torch.jit.load(str(x), map_location="cuda:0").eval() for x in (args.donor, args.control, args.candidate)]
    scenarios, trials = [], []
    for seed in args.seeds:
        counts, rows = evaluate_seed(args, seed, *policies, interaction)
        scenarios.append(counts)
        trials.extend(rows)
        print(json.dumps(counts), flush=True)
    labels = ("control", "candidate")
    if args.swap_goal:
        labels += tuple(label + suffix for label in labels for suffix in ("_swap_reachable", "_swap_opposite"))
    stats = {label: dict(hits=sum(r[label]["hit"] for r in trials), drops=sum(r[label]["drop"] for r in trials),
                         mean_best_error_deg=(sum(r[label]["best_error_deg"] for r in trials) / len(trials) if trials else None))
             for label in labels}
    report = dict(candidate=str(args.candidate.resolve()), control=str(args.control.resolve()),
                  donor=str(args.donor.resolve()), seeds=scenarios, paired_grasps=len(trials), scores=stats, trials=trials)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(paired_grasps=len(trials), scores=stats)), flush=True)


if __name__ == "__main__":
    main()
