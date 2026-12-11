"""Audit actor goal sampling and BPTT on one shared, unmodified online replay."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
import warp as wp

from train import Interaction
from collect_public_snapshot import RewardGradient
from learning import SequenceReplay, actor_update
from task_adapter import apply_environment_profile, build_arg_parser


def contact_by_age(replay):
    contacts = replay.data["contact"][:replay.total]
    ages = replay.data["age"][:replay.total]
    groups = {}
    for low, high in ((0, 6), (6, 12), (12, 24), (24, 48), (48, 120)):
        values = contacts[(ages >= low) & (ages < high)]
        if len(values):
            groups[f"{low}-{high - 1}"] = {
                "frames": len(values), "thumb_contact_fraction": float(values[:, 0].float().mean()),
                "thumb_and_other_finger_fraction": float((values[:, 0] & values[:, 1:5].any(-1)).float().mean()),
                "palm_contact_fraction": float(values[:, -1].float().mean()),
            }
    return groups


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", required=True, type=Path)
    cli.add_argument("--policy", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--seed", type=int, default=200521)
    cli.add_argument("--envs", type=int, default=24)
    cli.add_argument("--draws", type=int, default=3)
    cli.add_argument("--starts", type=int, default=96)
    args = cli.parse_args()
    if torch.cuda.device_count() != 1 or min(args.envs, args.draws, args.starts) <= 0:
        cli.error("Expose exactly one GPU and use positive collection and sampling sizes")
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    wp.set_device("cuda:0")
    torch.manual_seed(args.seed)
    settings = json.loads((args.models.parent / "settings.json").read_text())
    cfg = build_arg_parser().parse_args([])
    apply_environment_profile(cfg, SimpleNamespace(object_name="cube_56p7", nominal_dynamics=True))
    cfg.seed, cfg.envs, cfg.img_height, cfg.img_width = args.seed, args.envs, 96, 128
    cfg.episode_seconds, cfg.episode_goal_range_deg = 6., (25., 55.)
    cfg.paired_goals, cfg.public_reward_anchors, cfg.contact_conditioned = True, True, True
    cfg.independent_starts = args.starts
    cfg.actor_hindsight_rate = .85
    cfg.noise, cfg.warmup_noise = 0., 0.
    for key in ("stall_steps", "stall_min_prog_deg", "stall_max_pos_m", "full_episode_fraction"):
        setattr(cfg, key, settings[key])
    reward = RewardGradient(args.models, "cuda:0", cfg, with_critic=True)
    policy = torch.jit.load(str(args.policy), map_location="cuda:0").eval()
    reward.validate(policy)
    # A zero learning rate permits the normal backward path without modifying the saved policy.
    params = tuple(policy.actor.parameters())
    for parameter in params:
        parameter.requires_grad_(True)
    original = [param.detach().clone() for param in params]
    optimizer = torch.optim.SGD(params, lr=0.)
    replay = SequenceReplay(128, storage_device="cpu", deduplicate_goals=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as scope:
        scope.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream("cuda:0"))))
        scratch = scope.enter_context(tempfile.TemporaryDirectory(prefix="actor-axis-audit-", dir=args.out.parent))
        env = Interaction(cfg, Path(scratch), scope, policy, replay)
        wdir, clean = env.collect(120, actor_updates=1)
        results = {}
        for name, rate, bias_starts in (("current", .85, .55), ("less_hindsight", .2, .55),
                                        ("uniform_starts", .85, 0.)):
            logs = []
            for draw in range(args.draws):
                diagnostic = {}

                def relabel(public, candidates, references):
                    measured, _ = env.relabel_actor_goals(public, candidates, rate, references,
                                                          axis_diagnostics=diagnostic)
                    diagnostic["actual_hindsight_fraction"] = measured

                with torch.random.fork_rng(devices=[0]):
                    torch.manual_seed(args.seed + 515 + draw)
                    batch = replay.sample_actor_starts(
                        args.starts, settings["reset_start_fraction"], public_only=True, relabel_goal=relabel,
                        success_fraction=settings["actor_success_fraction"], achieved_start_fraction=bias_starts,
                        achieved_goal_horizon=settings["achieved_goal_horizon"], history_diagnostics=diagnostic)
                norm, clipped = actor_update(
                    policy, reward.world, reward.critic, optimizer, batch, reward.reward, 20, reward.gamma,
                    reward.boot_grad_ratio, public_reward_anchors=True, visual_reward_goal=True,
                    reward_goal_head=reward.head, visual_goal_at_reset=settings["visual_goal_at_reset"],
                    axis_diagnostics=diagnostic)
                logs.append({"actor_grad_norm": float(norm), "bootstrap_clip_fraction": float(clipped),
                             **{key: float(value) for key, value in diagnostic.items()}})
            results[name] = {"actor_hindsight_rate": rate, "achieved_start_fraction": bias_starts, "draws": logs}
        for start, param in zip(original, params, strict=True):
            torch.testing.assert_close(start, param, atol=0., rtol=0.)
        report = {"models": str(args.models), "policy": str(args.policy), "seed": args.seed, "envs": args.envs,
                  "observed_ticks": replay.total, "clean_wdir": wdir / max(clean, 1),
                  "real_closed_loop_events": env.totals, "contact_by_age": contact_by_age(replay),
                  "settings": results}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
