"""Calibrate the shared rotation rows on observed and imagined Stage 2 latents."""
import argparse
import json
from pathlib import Path

import torch

from fit_servo_gru import ridge
from fork_loss import branch_actions, encode_fork, observed_branches
from learning import LatentWorld, unpack_image
from task_adapter import geodesic_error, matrix_to_quat, quat_log, rot6d_to_matrix
from transfer_policy import initialize


ROTATION = slice(51, 57)


@torch.no_grad()
def measured_pairs(encoder, world, paths, max_horizon=None):
    for path in paths:
        shard = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        data = shard["batch"]
        indices = torch.arange(len(data["state"]))
        if "pulse_scale" in data:
            indices = indices[data["pulse_scale"] == 1.]
        horizons = [data[key].size(2) for key in ("next_image", "next_prop", "observed_valid", "valid", "drop", "target")]
        horizon = min(horizons if max_horizon is None else [*horizons, max_horizon])
        if horizon < 1:
            raise ValueError(f"No common measured and imagined interval in {path}")
        for ix in indices.split(12):
            sample = {key: data[key][ix] for key in ("image", "prop", "state")}
            for key in ("next_image", "next_prop", "observed_valid", "valid", "drop", "target"):
                sample[key] = data[key][ix, :, :horizon]
            actions = branch_actions(data["action"][ix], data["valid"].size(2))[:, :, :horizon]
            start = encode_fork(encoder, sample)
            first = encoder(unpack_image(sample["image"][:, 0]), sample["prop"][:, 0], torch.zeros_like(start))
            observed = observed_branches(encoder, start, sample)
            imagined = []
            current = start[:, None].expand(-1, 2, -1)
            for action in actions.unbind(2):
                current = world.step(current, action)
                imagined.append(current)
            imagined = torch.stack(imagined, dim=2)
            held = (sample["valid"] & ~sample["drop"]).cumprod(dim=2).bool()
            ticks = sorted(set(range(3, horizon, 4)) | {horizon - 1})
            yield start, first, sample["state"][:, ROTATION], {
                tick + 1: (observed[:, :, tick], imagined[:, :, tick], sample["target"][:, :, tick, ROTATION],
                           held[:, :, tick] & sample["observed_valid"][:, :, tick])
                for tick in ticks
            }


@torch.no_grad()
def features(encoder, world, paths, horizon=None):
    groups = {"first": [], "start": [], "observed": [], "imagined": []}
    trunk = world.decoder[:-1]
    for start, first, truth, steps in measured_pairs(encoder, world, paths, horizon):
        base = trunk(start)
        identity = truth.new_tensor([1., 0., 0., 0., 1., 0.]).expand_as(truth)
        groups["first"].append((trunk(first), identity, trunk(first), identity))
        groups["start"].append((base, truth, base, truth))
        for observed, imagined, target, valid in steps.values():
            if not valid.any():
                continue
            for name, latent in (("observed", observed), ("imagined", imagined)):
                groups[name].append((trunk(latent[valid]), target[valid],
                                     base[:, None].expand(-1, 2, -1)[valid],
                                     truth[:, None].expand(-1, 2, -1)[valid]))
    if not all(groups.values()):
        raise ValueError("Need reset, observed and live imagined examples in each physical split")
    return {name: tuple(torch.cat(column) for column in zip(*rows)) for name, rows in groups.items()}


def degrees(a, b):
    return geodesic_error(matrix_to_quat(a), matrix_to_quat(b)).rad2deg()


def assess(readout, rows):
    result = {}
    for name, (feature, truth, before_feature, before_truth) in rows.items():
        pred = rot6d_to_matrix(readout(feature))
        target = rot6d_to_matrix(truth)
        err = degrees(pred, target)
        summary = dict(rows=len(err), mean_deg=float(err.mean()), within_tolerance=float((err <= .25 * 180 / torch.pi).float().mean()))
        if name in ("observed", "imagined"):
            previous = rot6d_to_matrix(readout(before_feature))
            before = rot6d_to_matrix(before_truth)
            estimated_change, actual_change = pred @ previous.mT, target @ before.mT
            change = degrees(estimated_change, actual_change)
            summary["relative_deg"] = float(change.mean())
            estimate = quat_log(matrix_to_quat(estimated_change)).rad2deg()
            actual = quat_log(matrix_to_quat(actual_change)).rad2deg()
            summary["signed_y"] = {}
            for label, sign in (("y+", 1), ("y-", -1)):
                present = (actual.abs().argmax(dim=1) == 1) & (actual[:,1]*sign >= 10)
                if present.any():
                    error = (estimate[present,1] - actual[present,1]).abs()
                    summary["signed_y"][label] = dict(
                        rows=int(present.sum()), correct_sign=int((estimate[present,1]*sign > 0).sum()),
                        y_mae_deg=float(error.mean()))
        result[name] = summary
    return result


def split_paths(folders, probe_folders, validation):
    groups = [[], [], []]
    seeds = [set(), set(), set()]
    for is_probe, directories in ((False, folders), (True, probe_folders)):
        for directory in directories:
            for path in sorted(directory.glob("forks_*.pt")):
                seed = int(path.stem.rsplit("_", 1)[1])
                split = 2 if is_probe else int(seed in validation)
                groups[split].append(path)
                seeds[split].add(seed)
    if not all(groups) or seeds[1] != validation or (seeds[0] | seeds[1]) & seeds[2]:
        raise ValueError("Expected disjoint Stage 2 training, selection and physical probe seeds")
    return groups, [sorted(group) for group in seeds]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("branches", "probe-branches"):
        parser.add_argument("--" + name, type=Path, nargs="+", required=True)
    parser.add_argument("--validation-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--horizon", type=int, help="Maximum number of physically recorded control steps to use.")
    args = parser.parse_args()
    if args.horizon is not None and args.horizon < 1:
        parser.error("The maximum horizon must be positive")
    torch.set_num_threads(4)
    saved = torch.load(args.models, map_location="cpu", weights_only=True)
    cfg = json.loads((args.models.parent / "settings.json").read_text())
    if not all(cfg.get(key) for key in ("direct_latent_actor", "public_reward_anchors", "visual_reward_goal")):
        raise ValueError("Expected an image-only direct actor checkpoint")
    latent_dim = saved["encoder"]["memory.weight_hh"].size(1)
    encoder = initialize(Path(saved["vision_source"]), latent_dim=latent_dim).encoder.eval()
    encoder.load_state_dict(saved["encoder"])
    world = LatentWorld.from_weights(saved["world"]).eval()
    if hasattr(world, "rotation_dt"):
        raise ValueError("This checkpoint integrates rotation directly in its latent state")
    paths, seeds = split_paths(args.branches, args.probe_branches, set(args.validation_seeds))
    train, validation, probe = (features(encoder, world, group, args.horizon) for group in paths)
    output = world.decoder[-1]
    weight = output.weight[ROTATION].detach().clone()
    bias = output.bias[ROTATION].detach().clone()
    center, scale = world.center[ROTATION], world.scale[ROTATION]

    def baseline(x):
        return (x @ weight.T + bias) * scale + center

    def score(report):
        return sum(report[name]["mean_deg"] + report[name].get("relative_deg", 0.)
                   for name in ("observed", "imagined")) + report["first"]["mean_deg"]

    # Fit a correction to the existing readout, with both branches sharing the same six rows.
    combined_x, combined_y, row_count = [], [], []
    for feature, truth, _, _ in train.values():
        combined_x.append(feature)
        combined_y.append((truth - baseline(feature)) / scale)
        row_count.append(len(feature))
    x, y = torch.cat(combined_x), torch.cat(combined_y)
    base, base_probe = assess(baseline, validation), assess(baseline, probe)
    best = (score(base), 0., None, base)
    history = []
    for regularization in (.005, .02, .08):
        dw, db = ridge(x, y, regularization)
        for strength in (.25, .5, 1.):
            candidate = lambda f: baseline(f) + strength * (f @ dw.T + db) * scale
            measures = assess(candidate, validation)
            objective = score(measures)
            history.append(dict(regularization=regularization, strength=strength, score=objective,
                                validation=measures))
            if objective < best[0]:
                best = objective, strength, (dw, db, regularization), measures
    objective, scale_factor, correction, selected = best
    if correction is not None:
        dw, db, regularization = correction
        with torch.no_grad():
            output.weight[ROTATION].add_(dw, alpha=scale_factor)
            output.bias[ROTATION].add_(db, alpha=scale_factor)
    else:
        regularization = None
    after = world.state_dict()
    output_state_keys = {f"decoder.{len(world.decoder)-1}.{parameter}" for parameter in ("weight", "bias")}
    for key, value in saved["world"].items():
        if key in output_state_keys:
            torch.testing.assert_close(torch.cat((after[key][:51], after[key][57:])),
                                       torch.cat((value[:51], value[57:])), rtol=0., atol=0.)
        else:
            torch.testing.assert_close(after[key], value, rtol=0., atol=0.)

    def readout(feature):
        return (feature @ output.weight[ROTATION].detach().T + output.bias[ROTATION].detach()) * scale + center

    args.out.mkdir(parents=True, exist_ok=False)
    result = dict(source=str(args.models.resolve()), latent_dim=latent_dim, horizon=args.horizon,
                  seed_splits=seeds, training_rows=dict(zip(train, row_count)),
                  validation_baseline=base, validation_selected=selected, probe_baseline=base_probe,
                  probe_selected=assess(readout, probe), selected_strength=scale_factor,
                  selected_regularization=regularization, selection_score=objective, history=history)
    (args.out / "calibration.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if correction is not None:
        torch.save(dict(saved, world=after), args.out / "models.pt")
        cfg.update(out=str(args.out.resolve()), init_model=str(args.models.resolve()), decoder_calibration_only=True)
        (args.out / "settings.json").write_text(json.dumps(cfg, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
