"""Archive public observations around actual signed turns for Stage 2 supervision."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
import warp as wp

from learning import SequenceReplay
from train import Interaction, build_arg_parser
from task_adapter import TASK_FIELDS, add_environment_profile_args, apply_environment_profile


ARCHIVED_FIELDS = ("age", "image", "prop", "state", "target", "action", "done", "drop",
                   "reached", "reward", "goal_q", "info", "hold")


def episode_turn_windows(replay, horizon):
    starts, envs = replay.window_starts(horizon)
    if not len(starts):
        return torch.empty((0, 3), dtype=torch.long)
    axes = replay.measured_turn_buckets(starts, envs, horizon)
    live = (axes >= 0) & replay.continuous_windows(starts, envs, horizon)
    starts, envs, axes = starts[live], envs[live], axes[live]
    ages = replay.data["age"][starts % replay.capacity, envs]
    representatives = {}
    for tick, lane, axis, age in zip(starts.tolist(), envs.tolist(), axes.tolist(), ages.tolist(), strict=True):
        representatives.setdefault((tick - age, lane, axis), (tick, lane, axis))
    return torch.tensor(list(representatives.values()), dtype=torch.long).reshape(-1, 3)


@torch.no_grad()
def collect(args, policy, digest, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cfg = build_arg_parser().parse_args([])
    apply_environment_profile(cfg, args)
    cfg.envs, cfg.seed, cfg.img_height, cfg.img_width = args.envs, seed, 96, 128
    cfg.episode_seconds = 6.
    cfg.episode_goal_range_deg = (25., 55.)
    cfg.noise, cfg.explore_rho = .16, .84
    cfg.rotate_clean, cfg.full_episode_fraction = True, .6
    if args.reward_from:
        rewards = json.loads(args.reward_from.read_text())
        for field in (*TASK_FIELDS, "term_drop_penalty"):
            setattr(cfg, field, rewards[field])

    replay = SequenceReplay(args.steps, storage_device="cpu", deduplicate_goals=True)
    with ExitStack() as stack:
        if args.device != "cpu":
            stack.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream(args.device))))
        scratch = stack.enter_context(tempfile.TemporaryDirectory(prefix="capture-", dir=args.out))
        sim = Interaction(cfg, Path(scratch), stack, policy, replay, device=args.device)
        sim.collect(args.steps, actor_updates=1)
        windows = episode_turn_windows(replay, args.horizon)
        counts = torch.bincount(windows[:, 2], minlength=6).tolist()
        meta = dict(seed=seed, horizon=args.horizon, envs=args.envs, steps=args.steps, device=args.device,
                    object_name=cfg.object_name, nominal_dynamics=cfg.nominal_dynamics,
                    policy_sha256=digest, policy=str(args.policy.resolve()),
                    goal_range_deg=[25., 55.], window_counts=counts, objects=len(sim.seen), outcomes=sim.totals)
        path = args.out / f"motion_{seed}.pt"
        pending = path.with_suffix(".tmp")
        torch.save(dict(meta=meta, windows=windows,
                        data={key: replay.data[key][:replay.total] for key in ARCHIVED_FIELDS}), pending)
        pending.replace(path)
    print(json.dumps(meta, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--envs", type=int, default=18)
    parser.add_argument("--horizon", type=int, default=17)
    parser.add_argument("--reward-from", type=Path)
    add_environment_profile_args(parser)
    args = parser.parse_args()
    if args.steps <= args.horizon or args.horizon < 2 or args.envs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide distinct collection seeds and at least one complete rollout window")
    if args.device == "cuda:0" and torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one GPU for archive collection")
    policy = torch.jit.load(str(args.policy), map_location=args.device).eval()
    if set(dict(policy.named_children())) != {"encoder", "actor"}:
        raise ValueError("Collection requires a sensor-only deployed policy")
    with args.policy.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        collect(args, policy, digest, seed)


if __name__ == "__main__":
    main()
