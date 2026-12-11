"""Fit the same sustained physical trajectories with frozen or trainable public perception."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from collect_public_snapshot import load_committed_sustained_pair
from fit_y_positive_action_response import difference_loss, masked_mean, subset, training_scales
from fork_loss import (archived_fork_batch, contact_impulse_error, encode_fork, fork_contact_error, observed_branches,
                       paired_window_motion_loss)
from learning import LatentWorld, state_loss
from transfer_policy import configure_direct_actor, export_policy, initialize


def load_policy(saved, device):
    policy = initialize(Path(saved["vision_source"]), latent_dim=saved["encoder"]["memory.weight_hh"].size(1),
                        eager_vision=True).to(device).eval()
    policy.encoder.load_state_dict(saved["encoder"])
    head = configure_direct_actor(policy, saved).to(device).eval().requires_grad_(False)
    policy.actor.requires_grad_(False)
    return policy, head


def measured_batch(archive, ids, device):
    batch = subset(archive, ids, device)
    for field in ("start_contact", "next_contact", "contact_angular_impulse"):
        batch[field] = archive[field][ids].to(device)
    return batch


def forecast(world, root, action, impulses=False):
    b, arms, horizon, width = action.shape
    z = root.repeat_interleave(arms, dim=0)
    future, measured = [], []
    for command in action.reshape(b * arms, horizon, width).unbind(1):
        if impulses:
            z, next_impulse = world.step(z, command, return_impulse=True)
            measured.append(next_impulse.reshape(b, arms, 6, 3))
        else:
            z = world.step(z, command)
        future.append(z.reshape(b, arms, -1))
    return torch.stack(future, dim=2), torch.stack(measured, dim=2) if impulses else None


def encode_observations(encoder, batch, joint):
    root = encode_fork(encoder, batch, train_suffix=8)
    sensed = observed_branches(encoder, root, batch, train=joint)
    return root, sensed


@torch.no_grad()
def cached_frozen_observations(encoder, batch, ids, cache):
    """Reuse recurrent outputs for rows sampled again from the same archive."""
    rows = ids.tolist()
    missing = {row: position for position, row in enumerate(rows) if row not in cache}
    if missing:
        positions = list(missing.values())
        sensors = ("image", "prop", "next_image", "next_prop", "observed_valid")
        new_batch = {field: batch[field][positions] for field in sensors}
        roots, branches = encode_observations(encoder, new_batch, joint=False)
        encoded_rows = zip(roots, branches, strict=True)
        cache.update(zip(missing, encoded_rows, strict=True))
    roots, branches = zip(*(cache[row] for row in rows), strict=True)
    return torch.stack(roots), torch.stack(branches)


def objective(encoder, world, batch, scale, joint, contact_weight, impulse_weight, paired_window_motion_weight=0.,
              *, observations=None):
    root, sensed = encode_observations(encoder, batch, joint) if observations is None else observations
    future, impulse = forecast(world, root, batch["action"], impulses=True)
    state, target = batch["state"], batch["target"]
    valid, drop = batch["valid"], batch["drop"]
    held = (valid & ~drop).cumprod(dim=2).bool() & batch["observed_valid"]
    recon = state_loss(world, sensed, target, torch.zeros_like(drop), held)
    start_valid = torch.ones(len(root), device=root.device, dtype=torch.bool)
    recon = recon + .5 * state_loss(world, root, state, ~start_valid, start_valid)
    prediction = state_loss(world, future, target, drop, valid)
    alignment = masked_mean((future - sensed.detach()).square().mean(-1), held)
    estimated_root = world.decode(root)[0]
    decoded = [world.decode(branch)[0] for branch in (sensed, future)]
    differences = [.5 * difference_loss(branch, estimated_root, target, state, held, scale) for branch in decoded]
    contact_loss = fork_contact_error(world, root, sensed, future, batch)
    impulse_loss = contact_impulse_error(impulse, batch["contact_angular_impulse"], held)
    total = recon + prediction + .1 * alignment + .5 * sum(differences)
    total = total + contact_weight * contact_loss + impulse_weight * impulse_loss
    metrics = dict(state_recon_loss=recon, multi_step_pred_loss=prediction, latent_mse=alignment,
                   contact_loss=contact_loss, impulse_loss=impulse_loss)
    if paired_window_motion_weight:
        response = torch.stack([
            paired_window_motion_loss(branch, estimated_root, target, state, held, window=window)
            for branch in decoded for window in (3, target.size(2))
        ]).mean()
        total = total + paired_window_motion_weight * response
        metrics["paired_window_motion_loss"] = response
    return total, metrics


def save_snapshot(destination, original, policy, world, configuration, export=False):
    destination.mkdir(parents=True, exist_ok=True)
    weights = dict(original, encoder={key: value.cpu() for key, value in policy.encoder.state_dict().items()},
                   world={key: value.cpu() for key, value in world.state_dict().items()})
    for key, value in original["actor"].items():
        torch.testing.assert_close(policy.actor.state_dict()[key].cpu(), value, atol=0., rtol=0.)
    updated = any(not torch.equal(weights["encoder"][key], value) for key, value in original["encoder"].items())
    if updated == configuration["stage2_frozen_encoder"]:
        raise AssertionError("Encoder weights do not match the requested freeze schedule")
    pending = destination / "models.pending"
    torch.save(weights, pending)
    pending.replace(destination / "models.pt")
    (destination / "settings.json").write_text(json.dumps(configuration, indent=2) + "\n")
    if export:
        export_policy(policy).save(str(destination / "policy.ts"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "forks", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--updates", type=int, default=96)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--perception", choices=("both", "frozen", "joint"), default="both",
                        help="Fit both perception settings or run one arm of a controlled comparison.")
    parser.add_argument("--checkpoints", type=int, nargs="+", default=(),
                        help="Save additional intermediate weights for fixed-horizon evaluation.")
    parser.add_argument("--contact-weight", type=float, default=.25)
    parser.add_argument("--impulse-weight", type=float, default=.25)
    parser.add_argument("--paired-window-motion-weight", type=float, default=0.,
                        help="Supervise the signed rotation difference between actions over 3- and 20-step windows.")
    parser.add_argument("--paired-earlier-fraction", type=float, default=0.,
                        help="Fraction of updates sampled from earlier snapshots in the same paired training archives.")
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if min(args.updates, args.batch, args.contact_weight, args.impulse_weight) <= 0:
        parser.error("Use positive update counts, batch size and contact loss weights")
    if not math.isfinite(args.paired_window_motion_weight) or args.paired_window_motion_weight < 0.:
        parser.error("The paired rotation loss weight must be finite and nonnegative")
    if not 0. <= args.paired_earlier_fraction < 1.:
        parser.error("The paired earlier fraction must be in [0, 1)")
    if any(step <= 0 or step >= args.updates for step in args.checkpoints):
        parser.error("Intermediate checkpoints must precede the final update")
    if args.device != "cpu" and torch.cuda.device_count() != 1:
        parser.error("Expose exactly one GPU")
    archives, sampling_info, empty_seeds = [], [], []
    for path in sorted(args.forks.glob("forks_*.pt")):
        late = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        meta = late["meta"]
        snapshots = [(False, late)]
        if args.paired_earlier_fraction or (meta.get("exploration_anchor") == "zero_increment"
                                            and "paired_earlier_age" in meta):
            early, _ = load_committed_sustained_pair(path, late)
            if args.paired_earlier_fraction:
                snapshots.append((True, early))
        for earlier, packet in snapshots:
            batch_path = path.parent / "earlier" / path.name if earlier else path
            batch = archived_fork_batch(packet, batch_path)
            if batch:
                archives.append(batch)
                sampling_info.append((earlier, packet["meta"]["seed"], packet["meta"].get("rollin")))
            else:
                empty_seeds.append(packet["meta"]["seed"])
    if not archives:
        parser.error("Need physical Stage 1 branch archives")
    required = {"start_contact", "next_contact", "contact_angular_impulse", "next_image", "next_prop", "observed_valid"}
    if any(not required <= batch.keys() or batch["action"].shape[1:] != (2, 20, 21)
           or batch["contact_angular_impulse"].shape[1:] != (2, 20, 6, 3) for batch in archives):
        raise ValueError("Stage 2 needs all measured labels on every 20-step branch")
    scale_fields = ("target", "state", "valid", "drop", "observed_valid")
    data = {field: torch.cat([batch[field] for batch in archives]) for field in scale_fields}
    scale = [value.to(args.device) for value in training_scales(data)]
    counts = torch.tensor([len(batch["state"]) for batch in archives])
    weights = counts.float()
    if args.paired_earlier_fraction:
        earlier = torch.tensor([earlier for earlier, _, _ in sampling_info])
        if not earlier.any() or earlier.all():
            parser.error("Both ages need measured branches to sample a paired mix")
        weights[earlier] *= args.paired_earlier_fraction / weights[earlier].sum()
        weights[~earlier] *= (1. - args.paired_earlier_fraction) / weights[~earlier].sum()
    rng = torch.Generator().manual_seed(20261207)
    schedule = [(int(source), torch.randint(int(counts[source]), (args.batch,), generator=rng))
                for source in torch.multinomial(weights, args.updates, replacement=True, generator=rng)]
    original = torch.load(args.models, weights_only=True, map_location="cpu")
    settings = json.loads((args.models.parent / "settings.json").read_text())
    training_seeds = {seed for _, seed, _ in sampling_info} | set(settings.get("stage2_train_seeds", ()))
    empty_seeds = (set(empty_seeds) | set(settings.get("stage2_empty_train_seeds", ()))) - training_seeds
    device_name = "cpu" if args.device == "cpu" else torch.cuda.get_device_name(args.device)
    base_config = {**settings, "device": device_name, "stage2_train_seeds": sorted(training_seeds),
                   "stage2_empty_train_seeds": sorted(empty_seeds),
                   "stage2_paired_earlier_fraction": args.paired_earlier_fraction,
                   "stage2_model_sha256": hashlib.sha256(args.models.read_bytes()).hexdigest(),
                   "contact_conditioned": True, "fork_contact_weight": args.contact_weight,
                   "fork_contact_impulse_weight": args.impulse_weight,
                   "stage2_paired_window_motion_weight": args.paired_window_motion_weight}
    arms = ("frozen", "joint") if args.perception == "both" else (args.perception,)
    for name in arms:
        joint = name == "joint"
        torch.manual_seed(1729)
        policy, _ = load_policy(original, args.device)
        policy.encoder.requires_grad_(joint)
        world = LatentWorld.from_weights(original["world"], contact_conditioned=True).to(args.device)
        world.enable_contact_impulse()
        params = [{"params": world.parameters(), "lr": 1e-4}]
        params.extend(({"params": policy.encoder.visual.parameters(), "lr": 1e-5},
                       {"params": policy.encoder.memory.parameters(), "lr": 1e-4}))
        policy.encoder.goal_adapter.requires_grad_(False)
        optimizer = torch.optim.AdamW(params)
        destination = args.out / name
        destination.mkdir(parents=True, exist_ok=True)
        configuration = {**base_config, "stage2_frozen_encoder": not joint}
        metrics = []
        frozen_observations = [{} for _ in archives] if not joint and args.device == "cpu" else None
        for update, (index, ids) in enumerate(schedule, 1):
            batch = measured_batch(archives[index], ids, args.device)
            observations = None
            if frozen_observations is not None:
                observations = cached_frozen_observations(policy.encoder, batch, ids, frozen_observations[index])
            objective_value, stats = objective(policy.encoder, world, batch, scale, joint,
                                               args.contact_weight, args.impulse_weight,
                                               args.paired_window_motion_weight, observations=observations)
            optimizer.zero_grad(set_to_none=True)
            objective_value.backward()
            parameters = [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad]
            norm = torch.nn.utils.clip_grad_norm_(parameters, 10., error_if_nonfinite=True)
            optimizer.step()
            _, seed, age = sampling_info[index]
            row = {"update": update, "seed": seed, "rollin_age": age,
                   "loss": float(objective_value.detach()), "gradient_norm": float(norm)}
            row.update({field: float(value.detach()) for field, value in stats.items()})
            metrics.append(row)
            if update == 1 or update % 24 == 0 or update == args.updates:
                print(name, json.dumps(row), flush=True)
            if update in args.checkpoints:
                save_snapshot(destination / f"update_{update:05d}", original, policy, world,
                              {**configuration, "stage2_updates": update})
        save_snapshot(destination, original, policy, world, {**configuration, "stage2_updates": args.updates},
                      export=True)
        (destination / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
