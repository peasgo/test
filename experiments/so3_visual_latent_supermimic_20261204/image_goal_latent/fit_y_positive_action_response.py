"""Isolate Stage 2 kinematic difference supervision on archived nominal branches."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import torch
from torch.nn import functional as F

from audit_y_positive_candidates import HORIZON
from fork_loss import encode_fork, observed_branches
from learning import LatentWorld, state_loss

FIELDS = (21, 21, 3)


def kinematics(states):
    return torch.cat((states[..., :42], states[..., 48:51]), dim=-1)


def differences(values, initial):
    values = kinematics(values)
    anchor = kinematics(initial)
    previous = torch.cat((anchor[:, None, None].expand(-1, values.size(1), 1, -1), values[:, :, :-1]), dim=2)
    return values[:, 0] - values[:, 1], values - previous


def masked_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


def difference_loss(predicted, predicted_start, target, true_start, held, scales):
    errors = []
    for residual, expected, valid, scale in zip(
            differences(predicted, predicted_start), differences(target, true_start),
            (held.all(1), held), scales, strict=True):
        normalized = (residual - expected) / scale
        grouped = F.smooth_l1_loss(normalized, torch.zeros_like(normalized), reduction="none").split(FIELDS, -1)
        error = torch.stack([group.mean(-1) for group in grouped]).mean(0)
        errors.append(masked_mean(error, valid))
    return .5 * sum(errors)


def training_scales(data):
    terms = differences(data["target"], data["state"])
    held = data["valid"] & ~data["drop"] & data["observed_valid"]
    scales = []
    for change, mask in zip(terms, (held.all(1), held), strict=True):
        complete = change[mask]
        if not len(complete):
            raise ValueError("Archived branches have no valid physical differences")
        group_rms = [group.square().mean().sqrt().clamp_min(1e-4) for group in complete.split(FIELDS, -1)]
        scales.append(torch.cat([scale.expand(width) for scale, width in zip(group_rms, FIELDS, strict=True)]))
    return scales


def subset(shard, ids, device):
    plain = ("image", "prop", "state")
    future = ("target", "action", "valid", "drop", "next_image", "next_prop", "observed_valid")
    sample = {key: shard[key][ids].to(device) for key in plain}
    sample.update({key: shard[key][ids, :, :HORIZON].to(device) for key in future})
    return sample


@torch.no_grad()
def prepare(paths, encoder, device):
    pieces = []
    used_seeds = []
    for path in paths:
        source = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        metadata = source["meta"]
        used_seeds.append(metadata["seed"])
        shard = source["batch"]
        if shard["action"].shape[1] != 2 or shard["action"].shape[2] < HORIZON:
            raise ValueError(f"Expected paired full-length branches at {path}")
        for ids in torch.arange(len(shard["state"])).split(24):
            batch = subset(shard, ids, device)
            start = encode_fork(encoder, batch)
            observed = observed_branches(encoder, start, batch)
            chunks = {k: batch[k] for k in ("state", "target", "action", "valid", "drop", "observed_valid")}
            chunks.update(start=start, observed=observed)
            pieces.append({key: value.cpu() for key, value in chunks.items()})
        print(f"cached archived seed={metadata['seed']} pairs={len(shard['state'])}", flush=True)
    stored = {key: torch.cat([chunk[key] for chunk in pieces]) for key in pieces[0]}
    return stored, used_seeds


def rollout(world, start, action):
    batch, arms, horizon, dim = action.shape
    z = start.repeat_interleave(arms, dim=0)
    trail = []
    for step in action.reshape(batch * arms, horizon, dim).unbind(1):
        z = world.step(z, step)
        trail.append(z.reshape(batch, arms, -1))
    return torch.stack(trail, dim=2)


def update(world, batch, scales, weight, optimizer):
    target, actual_root = batch["target"], batch["state"]
    live, drop, observed_valid = (batch[k] for k in ("valid", "drop", "observed_valid"))
    held = live & ~drop & observed_valid
    start, observed = batch["start"], batch["observed"]
    blind = rollout(world, start, batch["action"])
    observed_loss = state_loss(world, observed, target, torch.zeros_like(drop), held)
    blind_loss = state_loss(world, blind, target, drop, live)
    start_loss = state_loss(world, start, actual_root, torch.zeros_like(live[:, 0, 0]),
                            torch.ones_like(live[:, 0, 0]))
    alignment = masked_mean((blind - observed).square().mean(-1), held)
    total = observed_loss + blind_loss + .5 * start_loss + .1 * alignment
    if weight:
        estimated_start = world.decode(start)[0]
        terms = [difference_loss(world.decode(branch)[0], estimated_start, target, actual_root, held, scales)
                 for branch in (observed, blind)]
        contrast = .5 * sum(terms)
        total = total + weight * contrast
    else:
        contrast = total.new_zeros(())
    optimizer.zero_grad(set_to_none=True)
    total.backward()
    norm = torch.nn.utils.clip_grad_norm_(world.parameters(), 10., error_if_nonfinite=True)
    optimizer.step()
    return {"loss": float(total.detach()), "recon": float(observed_loss.detach()), "pred": float(blind_loss.detach()),
            "difference": float(contrast.detach()), "gradient_norm": float(norm)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("models", "policy", "forks", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--updates", default=96, type=int)
    parser.add_argument("--batch", default=16, type=int)
    parser.add_argument("--difference-weight", default=.5, type=float)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--compare-residual-gain", action="store_true",
                        help="Hold the difference loss fixed and compare only the residual step gain")
    args = parser.parse_args()
    torch.set_num_threads(2)
    paths = sorted(args.forks.glob("forks_*.pt"))
    if args.updates < 1 or args.batch < 1 or args.difference_weight <= 0. or not paths:
        parser.error("Need archived branches and positive updates, batch size and loss weight")
    if args.device != "cpu" and torch.cuda.device_count() != 1:
        parser.error("Expose exactly the authorized GPU")
    args.out.mkdir(parents=True, exist_ok=True)
    saved = torch.load(args.models, map_location="cpu", weights_only=True)
    policy = torch.jit.load(str(args.policy), map_location=args.device).eval()
    for weights, module in (("encoder", policy.encoder), ("actor", policy.actor)):
        expected, actual = saved[weights], module.state_dict()
        if expected.keys() != actual.keys() or any(not torch.equal(expected[k], actual[k].cpu()) for k in expected):
            raise ValueError(f"Deployment policy does not match the input model's {weights}")
    stored, seeds = prepare(paths, policy.encoder, args.device)
    scales = [v.to(args.device) for v in training_scales(stored)]
    rng = torch.Generator().manual_seed(20261207)
    schedule = torch.randint(len(stored["start"]), (args.updates, args.batch), generator=rng)
    if args.compare_residual_gain:
        profiles = [("reference", args.difference_weight, .15), ("gain_030", args.difference_weight, .30),
                    ("gain_100", args.difference_weight, 1.)]
    else:
        profiles = [("control", 0., .15), ("difference", args.difference_weight, .15)]
    for title, weight, gain in profiles:
        dst = args.out / title
        dst.mkdir(exist_ok=True)
        world = LatentWorld.from_weights(saved["world"]).to(args.device).train()
        if gain != .15:
            world.set_residual_step_gain(gain)
        optimizer = torch.optim.AdamW(world.parameters(), lr=args.lr)
        report = []
        for index, ids in enumerate(schedule, 1):
            batch = {key: t[ids].to(args.device) for key, t in stored.items()}
            row = update(world, batch, scales, weight, optimizer)
            report.append(dict(update=index, **row))
            if index == 1 or index % 24 == 0 or index == args.updates:
                print(title, report[-1], flush=True)
        warm = dict(saved, world={key: value.detach().cpu() for key, value in world.state_dict().items()})
        temp = dst / "models.tmp"
        torch.save(warm, temp)
        temp.replace(dst / "models.pt")
        shutil.copyfile(args.models.parent / "settings.json", dst / "settings.json")
        (dst / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    metadata = {"models": str(args.models), "model_sha256": hashlib.sha256(args.models.read_bytes()).hexdigest(),
                "fork_seeds": seeds, "archived_pairs": len(stored["start"]), "batch": args.batch,
                "updates": args.updates, "lr": args.lr, "difference_weight": args.difference_weight,
                "field_order": ["q", "dq", "omega"], "scale_order": ["action_branch_delta", "time_delta"],
                "profiles": {name: {"step_gain": gain, "difference_weight": weight}
                             for name, weight, gain in profiles},
                "training_rms": [[float(group[0]) for group in scale.split(FIELDS)] for scale in scales]}
    (args.out / "fit.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
