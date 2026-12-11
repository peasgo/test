"""Score Stage 2 response and physical action ranking on held sustained trajectories."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from audit_y_positive_candidates import rotation
from fit_sustained_stage2 import forecast, load_policy
from fit_y_positive_action_response import subset
from fork_loss import angular_difference, archived_fork_batch, encode_fork, observed_branches
from learning import LatentWorld, signed_dominant_axis, unpack_image
from score_sustained_exploration import AXES
from score_y_positive_candidates import interval
from sustained_contact_metrics import IMPULSE_STEPS, contact_calibration, impulse_response
from task_adapter import geodesic_error, matrix_to_quat, quat_log, quat_to_matrix, relative_quat, rot6d_to_matrix


STEPS = (4, 8, 20)
RANKING_STEPS = (8, 20)
RANKERS = ("physical", "true", "image", "observed_true")


def stable_error(pose, goal, valid=None):
    error = geodesic_error(pose, goal)
    paired = torch.maximum(error[..., 1:], error[..., :-1])
    if valid is not None:
        paired = paired.masked_fill(~(valid[..., 1:] & valid[..., :-1]), torch.pi)
    return paired.amin(dim=-1)


@torch.no_grad()
def score_pack(data, policy, head, world, device, batch_size, impulse_steps=0):
    result = []
    score_impulse = impulse_steps >= max(IMPULSE_STEPS) and hasattr(world, "impulse_head") and {
        "contact_angular_impulse", "replicate_contact_angular_impulse"
    } <= data.keys()
    score_contact = world.contact_conditioned and "start_contact" in data
    for ids in torch.arange(len(data["state"])).split(batch_size):
        sample = subset(data, ids, device)
        root = encode_fork(policy.encoder, sample)
        action = sample["action"]
        blind, blind_impulse = forecast(world, root, action, impulses=score_impulse)
        observed = observed_branches(policy.encoder, root, sample)
        raw, sensed = world.decode(blind)[0], world.decode(observed)[0]
        actual, repeat = sample["target"], data["replicate_target"][ids].to(device)
        valid = sample["valid"] & ~sample["drop"] & sample["observed_valid"]
        repeat_valid = (data["replicate_valid"][ids] & ~data["replicate_drop"][ids]).to(device)
        held = (valid & repeat_valid).cumprod(dim=2).bool().all(dim=1)
        origin_q = rotation(sample["state"])
        origin = quat_to_matrix(origin_q)
        start = rot6d_to_matrix(world.decode(root)[0][..., -6:])
        alignment = start.mT @ origin
        predicted = matrix_to_quat(rot6d_to_matrix(raw[..., -6:]) @ alignment[:, None, None])
        filtered = matrix_to_quat(rot6d_to_matrix(sensed[..., -6:]) @ alignment[:, None, None])
        goal = data["physical_goal"][ids].to(device)
        view = unpack_image(data["goal_image"][ids].to(device))
        desired = rot6d_to_matrix(head(root, policy.encode_goal(view)))
        image_goal = matrix_to_quat(desired @ origin)
        row = {"lane": data["snapshot_stream"][ids],
               "perturbation": data["perturbation"][ids],
               "goal_axis": signed_dominant_axis(quat_log(relative_quat(origin_q, goal))),
               "held": held}
        if score_contact:
            row["start_contact_measured"] = data["start_contact"][ids]
            row["start_contact_probability"] = world.contact_logits(root).sigmoid()
        if score_impulse:
            preceding = torch.cat((root[:, None, None].expand(-1, action.size(1), 1, -1),
                                   observed[:, :, :-1]), dim=2)
            _, observed_impulse = world.step(preceding, action, return_impulse=True)
            measurements = (data["contact_angular_impulse"][ids], data["replicate_contact_angular_impulse"][ids])
            # Undo the label transform used by contact_impulse_error.
            predictions = (blind_impulse.sinh() / 1000., observed_impulse.sinh() / 1000.)
            for name, values in zip(("measured", "repeated", "blind", "prev_observation"),
                                    (*measurements, *predictions), strict=True):
                row[name + "_net_impulse_gap"] = (values[:, 0] - values[:, 1]).sum(dim=2).cumsum(dim=1)
        for n in RANKING_STEPS:
            suffix = "" if n == 20 else f"_{n}"
            pose = predicted[..., :n, :]
            row["true_score" + suffix] = stable_error(pose, goal[:, None, None])
            row["image_score" + suffix] = stable_error(pose, image_goal[:, None, None])
            row["observed_true_score" + suffix] = stable_error(filtered[..., :n, :], goal[:, None, None],
                                                               valid[..., :n])
            row["physical_score" + suffix] = stable_error(rotation(actual[..., :n, :]), goal[:, None, None],
                                                          valid[..., :n])
            row["physical_repeat" + suffix] = stable_error(rotation(repeat[..., :n, :]), goal[:, None, None],
                                                           repeat_valid[..., :n])
        for name, values in (("physical", actual), ("repeat", repeat), ("blind", raw), ("observed", sensed)):
            diff = values[:, 0] - values[:, 1]
            row[name + "_rot"] = angular_difference(values).rad2deg()
            for field, indices in (("q", slice(0, 21)), ("dq", slice(21, 42)), ("omega", slice(48, 51))):
                row[name + "_" + field] = diff[..., indices].square().mean(dim=-1).sqrt()
        result.append({key: value.cpu() for key, value in row.items()})
    return {key: torch.cat([row[key] for row in result]) for key in result[0]}


def ranking_by_grasp(report, seed, age, result):
    for lane in result["lane"].unique().tolist():
        mask = result["lane"] == lane
        if result["perturbation"][mask].unique().numel() != 6:
            continue
        axis = result["goal_axis"][mask].unique()
        if axis.numel() != 1:
            raise ValueError(f"Grasp {lane} in seed {seed} has inconsistent goal axes")
        row = {"seed": seed, "lane": lane, "rollin_age": age, "goal_axis": tuple(AXES)[int(axis[0])]}
        for n in RANKING_STEPS:
            suffix = "" if n == 20 else f"_{n}"
            measured = result["physical_repeat" + suffix][mask].flatten().rad2deg()
            uniform = measured.mean()
            for name in RANKERS:
                choice = result[name + "_score" + suffix][mask].flatten().argmin()
                row[name + "_gain_deg" + suffix] = float(uniform - measured[choice])
        report.append(row)


def ranking_intervals(rows):
    seeds = [row["seed"] for row in rows]
    result = {}
    for n in RANKING_STEPS:
        suffix = "" if n == 20 else f"_{n}"
        measures = {key: interval([row[key + "_gain_deg" + suffix] for row in rows], seeds)
                    for key in RANKERS}
        measures["observed_minus_blind_true"] = interval(
            [row["observed_true_gain_deg" + suffix] - row["true_gain_deg" + suffix] for row in rows], seeds)
        result[str(n)] = measures
    return result


def response_metrics(records):
    metrics = ("held", *(name + "_" + field for name in ("physical", "repeat", "blind", "observed")
                         for field in ("q", "dq", "omega", "rot")))
    data = {key: torch.cat([row[key] for row in records]) for key in metrics}
    summary = {}
    for step in STEPS:
        tick = step - 1
        valid = data["held"][:, tick]
        row = {"valid_pairs": int(valid.sum())}
        for field in ("q", "dq", "omega"):
            scale = data["physical_" + field][:, tick][valid].sum().clamp_min(1e-6)
            row[field] = {branch: float(data[branch + "_" + field][:, tick][valid].sum() / scale)
                          for branch in ("blind", "observed")}
        actual = data["physical_rot"][:, tick]
        repeat = data["repeat_rot"][:, tick]
        size = actual.norm(dim=-1)
        kept = valid & (size >= 1.) & (repeat.norm(dim=-1) >= 1.)
        kept &= torch.nn.functional.cosine_similarity(actual, repeat, dim=-1) >= .5
        denom = size[kept].sum().clamp_min(1e-6)
        row["rotation_supported_pairs"] = int(kept.sum())
        row["rotation"] = {}
        for branch in ("blind", "observed"):
            estimate = data[branch + "_rot"][:, tick]
            projection = (estimate * actual).sum(dim=-1) / size.clamp_min(1e-6)
            directions = {}
            for name, (axis, sign) in AXES.items():
                mask = valid & (actual[:, axis] * sign >= 1.) & (repeat[:, axis] * sign >= 1.)
                n = int(mask.sum())
                hits = int((estimate[mask, axis] * sign > 0).sum())
                directions[name] = {"support": n, "correct": hits, "fraction": hits / n if n else None}
            all_fractions = [item["fraction"] for item in directions.values() if item["support"]]
            row["rotation"][branch] = {
                "stable_aligned_retention": float(projection[kept].sum() / denom) if kept.any() else None,
                "stable_amplitude_retention": float(estimate[kept].norm(dim=-1).sum() / denom) if kept.any() else None,
                "axis_direction": directions,
                "axis_macro_direction": sum(all_fractions) / len(all_fractions) if len(all_fractions) == 6 else None,
            }
        summary[str(step)] = row
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "held", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    cli.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    cli.add_argument("--batch", type=int, default=8)
    cli.add_argument("--update-zero-reference", action="store_true",
                     help="Score the pre-Stage-2 checkpoint against the same independently collected panel.")
    args = cli.parse_args()
    torch.set_num_threads(2)
    if args.batch < 1 or (args.device != "cpu" and torch.cuda.device_count() != 1):
        cli.error("Use a positive batch size and expose only the designated GPU")
    saved = torch.load(args.models, weights_only=True, map_location="cpu")
    policy, head = load_policy(saved, args.device)
    world = LatentWorld.from_weights(saved["world"]).to(args.device).eval()
    settings = json.loads((args.models.parent / "settings.json").read_text())
    rank, responses, seeds, empty_seeds = [], [], [], []
    if args.update_zero_reference:
        if "stage2_train_seeds" in settings:
            raise ValueError("The reference must be the input checkpoint before the new Stage 2 fit")
        occupied = set()
    else:
        occupied = set(settings["stage2_train_seeds"]) | set(settings.get("stage2_empty_train_seeds", ()))
    for file in sorted(args.held.glob("forks_*.pt")):
        archive = torch.load(file, weights_only=True, map_location="cpu", mmap=True)
        seed = archive["meta"]["seed"]
        if seed in occupied or seed in seeds:
            raise ValueError(f"Held seeds must be distinct and unseen: {file}")
        seeds.append(seed)
        batch = archived_fork_batch(archive, file)
        if not batch:
            empty_seeds.append(seed)
            continue
        if not torch.equal(batch["action"], batch["replicate_action"]):
            raise ValueError(f"Held action replay differs in {file}")
        result = score_pack(batch, policy, head, world, args.device, args.batch,
                            impulse_steps=archive["meta"].get("contact_impulse_steps") or 0)
        ranking_by_grasp(rank, seed, archive["meta"].get("rollin"), result)
        responses.append(result)
    if not responses:
        raise ValueError("No held branches scored")
    ranked = ranking_intervals(rank)
    by_age_axis = {}
    ages = sorted({row["rollin_age"] for row in rank}, key=lambda age: -1 if age is None else age)
    for age in ages:
        by_age_axis["unknown" if age is None else str(age)] = {
            axis: ranking_intervals([row for row in rank if row["rollin_age"] == age and row["goal_axis"] == axis])
            for axis in AXES
        }
    summary = {"models": str(args.models), "model_sha256": hashlib.sha256(args.models.read_bytes()).hexdigest(),
               "device": args.device,
               "update_zero_reference": args.update_zero_reference,
               "train_seeds": settings.get("stage2_train_seeds", []),
               "empty_train_seeds": settings.get("stage2_empty_train_seeds", []),
               "held_seeds": seeds, "held_empty_seeds": empty_seeds,
               "pairs": sum(len(row["lane"]) for row in responses),
               "model_response": response_metrics(responses), "per_grasp_ranking": rank,
               "physical_gain_vs_uniform_deg": ranked["20"], "physical_gain_vs_uniform_by_step_deg": ranked,
               "physical_gain_by_rollin_age_and_goal_axis": by_age_axis}
    contact = contact_calibration(responses)
    impulse = impulse_response(responses)
    if contact is not None:
        summary["start_contact_calibration"] = contact
    if impulse is not None:
        summary["net_angular_impulse_response"] = impulse
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
