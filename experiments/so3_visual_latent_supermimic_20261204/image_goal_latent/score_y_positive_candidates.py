"""Score nominal +Y coverage and matched latent action choices without training."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from audit_y_positive_candidates import FAMILIES, HORIZON, TOLERANCE, coverage_panel, rotation
from collect_public_snapshot import RewardGradient
from learning import unpack_image
from task_adapter import geodesic_error, matrix_to_quat, quat_log, quat_to_matrix, rot6d_to_matrix


def interval(values, seeds):
    values = np.asarray(values, dtype=float)
    seeds = np.asarray(seeds)
    if not len(values):
        return {"mean": None, "ci95": None, "grasps": 0}
    if len(seeds) != len(values):
        raise ValueError("Each paired difference needs its collection seed")
    rng = np.random.default_rng(20261207)
    sums = np.zeros(10_000)
    for seed in np.unique(seeds):
        cluster = values[seeds == seed]
        sums += rng.choice(cluster, (len(sums), len(cluster)), replace=True).sum(axis=1)
    return {"mean": float(values.mean()), "ci95": (np.quantile(sums / len(values), [.025, .975])).tolist(),
            "grasps": len(values)}


def sustained_error(pose, goal, live=None):
    errors = geodesic_error(pose, goal[:, None])
    edges = torch.maximum(errors[:, :-1], errors[:, 1:])
    if live is not None:
        edges = edges.masked_fill(~(live[:, :-1] & live[:, 1:]), torch.pi)
    return edges.amin(1)


def physical_stable(branch, goal):
    return sustained_error(rotation(branch["target"]), goal, branch["valid"] & ~branch["drop"])


@torch.no_grad()
def forecasts(bundle, policy, gradient, device):
    world = gradient.world
    root = bundle["initial_latent"].to(device)
    image = policy.encode_goal(unpack_image(bundle["goal_image"].to(device)))
    decoded_start = rotation(world.decode(root)[0])
    measured_start = rotation(bundle["runs"][0]["first"]["state"].to(device))
    true_goal = bundle["goal"].to(device)
    camera_goal = matrix_to_quat(rot6d_to_matrix(gradient.head(root, image)) @ quat_to_matrix(measured_start))
    alignment = quat_to_matrix(decoded_start).mT @ quat_to_matrix(measured_start)
    predictions, observed, true_scores, image_scores = [], [], [], []
    for item in bundle["runs"]:
        first = item["first"]
        z = root
        seen = root
        command_path = first["action"].to(device).unbind(1)
        frames = first["next_image"].to(device).unbind(1)
        proprio_path = first["next_prop"].to(device).unbind(1)
        future, later = [], []
        for command, frame, proprio in zip(command_path, frames, proprio_path, strict=True):
            z = world.step(z, command)
            seen = policy.encoder(unpack_image(frame), proprio, seen)
            future.append(world.decode(z)[0])
            later.append(world.decode(seen)[0])
        future, later = torch.stack(future, dim=1), torch.stack(later, dim=1)
        predicted = matrix_to_quat(rot6d_to_matrix(future[..., -6:]) @ alignment[:, None])
        # Rank by the same two-tick orientation metric. Actual drops are counted at scoring time.
        true_scores.append(sustained_error(predicted, true_goal).cpu())
        image_scores.append(sustained_error(predicted, camera_goal).cpu())
        predictions.append(future.cpu())
        observed.append(later.cpu())
    return torch.stack(true_scores, dim=1), torch.stack(image_scores, dim=1), predictions, observed


def response_rows(bundle, predicted, observed):
    base = bundle["runs"][0]["first"]
    # Candidate-vs-original action contrasts, rather than error on the mean pose.
    contrasts = []
    for branch, forecast, sense in zip(bundle["runs"][1:], predicted[1:], observed[1:], strict=True):
        current = branch["first"]
        live = (bundle["eligible"] & base["matched"] & current["matched"])[:, None]
        live = live & base["valid"] & current["valid"] & ~base["drop"] & ~current["drop"]
        all_pairs = ((current["target"], base["target"]), (forecast, predicted[0]), (sense, observed[0]))
        by_field = {}
        for name, span in (("q", slice(0, 21)), ("dq", slice(21, 42)), ("omega", slice(48, 51))):
            by_field[name] = [(a[..., span] - b[..., span]).square().mean(-1).sqrt() for a, b in all_pairs]
        by_field["y_rot_deg"] = [quat_log(matrix_to_quat(
            rot6d_to_matrix(a[..., -6:]) @ rot6d_to_matrix(b[..., -6:]).mT))[..., 1].rad2deg()
                                  for a, b in all_pairs]
        contrasts.append((live, by_field))
    out = {}
    for step in (4, 8, HORIZON):
        tick = step - 1
        selected = torch.cat([live[:, tick] for live, _ in contrasts])
        fields = {}
        for name in ("q", "dq", "omega", "y_rot_deg"):
            parts = [torch.cat([values[name][arm][:, tick] for _, values in contrasts])[selected]
                     for arm in range(3)]
            fields[name] = {key: float(value.abs().mean()) if len(value) else None
                            for key, value in zip(("physical", "blind", "observed"), parts, strict=True)}
            if name == "y_rot_deg":
                stable = parts[0].abs() >= 1.
                fields[name]["direction_samples"] = int(stable.sum())
                for key, part in zip(("blind", "observed"), parts[1:], strict=True):
                    fields[name][key + "_same_direction"] = int((parts[0][stable] * part[stable] > 0).sum())
        out[str(step)] = {"physical_alive_contrasts": int(selected.sum()), "fields": fields}
    return out


def evaluate(args):
    from task_adapter import build_arg_parser

    device = args.device
    policy = torch.jit.load(str(args.policy), map_location=device).eval()
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    gradient = RewardGradient(args.models, device, build_arg_parser().parse_args([]))
    gradient.validate(policy)
    digest = hashlib.sha256(args.policy.read_bytes()).hexdigest()
    outcomes = {"uniform": [], "measured_selection": [], "world_true_goal": [], "world_image_goal": []}
    factors = {family: {"hit": [], "gain": [], "y_peak": [], "drop_probability": [], "active_rms": [],
                        "saturation_rate": []} for family in FAMILIES}
    fingerprints, grasp_keys = [], []
    counterfactual = []
    seeds, eligible_seeds = [], []
    informative = []
    responses = {}
    for path in sorted(args.archive.glob("seed_*.pt")):
        bundle = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        meta = bundle["meta"]
        if meta["policy_sha256"] != digest or not meta["observations"]:
            raise ValueError(f"Model or data configuration differs at {path}")
        seed = meta["seed"]
        table, hits, supported = coverage_panel(bundle, args.difference_floor)
        informative.extend(supported.tolist())
        seeds.extend([seed] * len(supported))
        original = bundle["runs"][0]["first"]["action"]
        matched = torch.stack([entry[1] for entry in table], dim=1)
        for name, group in factors.items():
            idx = [i for i, item in enumerate(table) if item[0] == name]
            records = [table[i] for i in idx]
            gain = torch.stack([torch.minimum(first["gain_deg"], repeat["gain_deg"]).masked_fill(~valid, -torch.inf)
                                for _, valid, first, repeat in records])
            peak = torch.stack([torch.minimum(first["y_peak_deg"], repeat["y_peak_deg"]).masked_fill(~valid, 0.)
                                for _, valid, first, repeat in records])
            dropped = torch.stack([(first["dropped"] | repeat["dropped"]).float().masked_fill(~valid, 0.)
                                   for _, valid, first, repeat in records])
            commands = torch.stack([bundle["runs"][i]["first"]["action"] for i in idx])
            group["hit"].extend(hits[idx].any(0).float().tolist())
            best_gain = gain.amax(0)
            group["gain"].extend(best_gain.masked_fill(~torch.isfinite(best_gain), 0.).tolist())
            group["y_peak"].extend(peak.amax(0).tolist())
            group["drop_probability"].extend(dropped.mean(0).tolist())
            group["active_rms"].extend((commands[..., :12, :] - original[..., :12, :]).square()
                                       .mean(dim=(0, 2, 3)).sqrt().tolist())
            group["saturation_rate"].extend((commands[..., :12, :].abs() >= .999).float()
                                            .mean(dim=(0, 2, 3)).tolist())
        true_errors, image_errors, forecast, observed = forecasts(bundle, policy, gradient, device)
        first = torch.stack([physical_stable(item["first"], bundle["goal"]) for item in bundle["runs"]], dim=1)
        repeated = torch.stack([physical_stable(item["repeat"], bundle["goal"]) for item in bundle["runs"]], dim=1)
        common = matched.all(1)
        counterfactual.extend(common.tolist())
        eligible_seeds.extend([seed] * int(common.sum()))
        grasp_keys.extend((seed, int(lane)) for lane in common.nonzero().flatten())
        first, repeated = first[common], repeated[common]
        for name, scores in (("measured_selection", first), ("world_true_goal", true_errors[common]),
                             ("world_image_goal", image_errors[common])):
            outcome = repeated.gather(1, scores.argmin(1, keepdim=True)).squeeze(1)
            outcomes[name].extend(outcome.rad2deg().tolist())
        outcomes["uniform"].extend(repeated.mean(1).rad2deg().tolist())
        fingerprints.append({"seed": seed, "fully_matched": int(common.sum()),
                             "eligible": int(bundle["eligible"].sum()), "informative": int(supported.sum())})
        responses[str(seed)] = response_rows(bundle, forecast, observed)
        print(f"score seed={seed} matched={int(common.sum())}", flush=True)
    if not seeds:
        raise ValueError(f"No scored shards at {args.archive}")
    base = factors["original"]
    family_report = {}
    for name, group in factors.items():
        hit, original = np.array(group["hit"]), np.array(base["hit"])
        family_report[name] = {"hits": int(hit.sum()), "only_this_family": int(((hit > 0) & (original == 0)).sum()),
                               "only_original": int(((hit == 0) & (original > 0)).sum()),
                               "both": int(((hit > 0) & (original > 0)).sum()),
                               "hit_difference_pp": interval(100 * (hit - original), seeds),
                               "best_repeated_gain_deg": interval(group["gain"], seeds),
                               "gain_vs_original_deg": interval(np.array(group["gain"]) - base["gain"], seeds),
                               "peak_positive_y_deg": interval(group["y_peak"], seeds),
                               "candidate_drop_rate": float(np.mean(group["drop_probability"])),
                               "mean_active_action_rms": float(np.mean(group["active_rms"])),
                               "prefix_saturation_rate": float(np.mean(group["saturation_rate"]))}
    exchange_comparisons = {}
    exchange = factors["finger_exchange"]
    for name in ("shuffled_exchange", "fixed_pulse", "local_noise"):
        control = factors[name]
        hits = np.array(exchange["hit"]) > 0
        control_hits = np.array(control["hit"]) > 0
        exchange_comparisons[name] = {
            "only_exchange": int((hits & ~control_hits).sum()),
            "only_control": int((~hits & control_hits).sum()),
            "both": int((hits & control_hits).sum()),
            "coverage_difference_pp": interval(100. * (hits.astype(float) - control_hits), seeds),
            "repeated_gain_difference_deg": interval(np.array(exchange["gain"]) - control["gain"], seeds),
        }
    score_report = {key: interval(outcome, eligible_seeds) for key, outcome in outcomes.items()}
    deltas = {}
    for better, worse in (("measured_selection", "uniform"), ("world_true_goal", "uniform"),
                          ("world_image_goal", "uniform"), ("measured_selection", "world_true_goal"),
                          ("world_true_goal", "world_image_goal")):
        deltas[f"{better}_over_{worse}_deg"] = interval(np.array(outcomes[worse]) - outcomes[better], eligible_seeds)
    report = {"policy_sha256": digest, "model_sha256": gradient.digest, "attempted_grasps": len(seeds),
              "fully_matched_grasps": sum(counterfactual), "informative_grasps": sum(informative),
              "information_gate_met": sum(informative) >= 24, "fingerprints": fingerprints,
              "coverage": family_report, "exchange_comparisons": exchange_comparisons,
              "repeat_stable_error_deg": score_report,
              "action_selection": deltas, "response": responses,
              "per_grasp_repeat_stable_error_deg": [
                  {"seed": seed, "lane": lane, **{name: values[i] for name, values in outcomes.items()}}
                  for i, (seed, lane) in enumerate(grasp_keys)]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "policy", "models", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--difference-floor", required=True, type=float)
    parser.add_argument("--device", default="cuda:0", choices=("cpu", "cuda:0"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.device != "cpu" and torch.cuda.device_count() != 1:
        parser.error("Expose exactly the authorized GPU")
    evaluate(args)


if __name__ == "__main__":
    main()
