"""Compare image-conditioned BPTT action directions at two ages of the same physical grasp."""

import argparse
from contextlib import ExitStack
import fcntl
from functools import partial
import hashlib
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import warp as wp

from audit_y_positive_candidates import HORIZON, action_sequence_objective, rotation
from collect_forks import (Interaction, branch_fingerprint, build_arg_parser, context_full,
                           continue_arm, matching_worlds, record, unpack_image)
from collect_public_snapshot import RewardGradient, capture_simulator, frame_and_prop
from learning import signed_dominant_axis
from score_y_positive_candidates import interval
from task_adapter import (apply_environment_profile, geodesic_error, label, matrix_to_quat, quat_log,
                          quat_mul, relative_quat, rot6d_to_matrix)
from so3_task import axis_angle_quat


BRANCHES = ("nominal", "gradient_plus", "gradient_minus", "random_plus", "random_minus")
AXES = {"x+": (1., 0., 0.), "y+": (0., 1., 0.), "y-": (0., -1., 0.)}


def matched_offsets(nominals, gradients, random_direction, strength):
    """Match action L2 across interventions and ages separately at every lane and tick."""
    directions = []
    for gradient in gradients:
        unit = torch.nn.functional.normalize(gradient, dim=-1)
        orthogonal = random_direction - (random_direction * unit).sum(-1, keepdim=True) * unit
        directions.append(torch.stack((unit, torch.nn.functional.normalize(orthogonal, dim=-1))))
    directions = torch.stack(directions)
    room = (1. - torch.stack(nominals)[:, None].abs()).clamp_min(0.)
    magnitude = directions.abs()
    allowance = (room / magnitude.clamp_min(1e-12)).masked_fill(magnitude == 0., torch.inf)
    limits = allowance.amin(dim=(0, 1, 4))
    defined = (directions.norm(dim=-1) > .99).all(dim=(0, 1))
    budget = limits.clamp_max(strength * np.sqrt(random_direction.shape[-1])).masked_fill(~defined, 0.)
    return directions * budget[None, None, ..., None], budget


def shared_free_coordinates(nominals, margin):
    """Use the same symmetric action support at both ages."""
    return torch.stack(nominals).abs().amax(dim=0) <= 1. - margin


def projection_summary(sample):
    if "free_joint_count_per_tick" not in sample[0]:
        return {}
    total, kept = (sum(row[key] for row in sample)
                   for key in ("total_gradient_energy", "free_gradient_energy"))
    counts = np.asarray([row["free_joint_count_per_tick"] for row in sample])
    masked = np.asarray([row["masked_age_joint_ticks"] for row in sample])
    shared_masked = np.asarray([row["masked_shared_joint_ticks"] for row in sample])
    return {"grad_energy_retained_fraction": kept / total if total else None,
            "free_joint_count_per_tick_median": float(np.median(counts)),
            "masked_joint_tick_fraction_at_this_age": (masked.sum(0) / counts.size).tolist(),
            "masked_joint_tick_fraction_across_both_ages": (shared_masked.sum(0) / counts.size).tolist()}


def nominal_actions(actor, world, z, goal):
    commands = []
    for _ in range(HORIZON):
        command, _ = actor(z, goal)
        commands.append(command)
        z = world.step(z, command)
    return torch.stack(commands, dim=1)


def trajectory_outcome(run, goal, direction):
    start, end = rotation(run["state"]), rotation(run["target"])
    delta = quat_log(relative_quat(start[:, None], end)).rad2deg()
    projected = (delta * direction).sum(-1)
    angle = delta.norm(dim=-1)
    live = run["valid"] & ~run["drop"]
    in_cone = (angle >= 10.) & (projected >= np.sqrt(.5) * angle) & live
    error = geodesic_error(start, goal).rad2deg()[:, None] - geodesic_error(end, goal[:, None]).rad2deg()
    # A terminated branch retains its last measured pose and cannot receive coverage credit after the drop.
    final_tick = run["valid"].sum(-1).clamp_min(1) - 1
    return {"projected_deg": projected.gather(1, final_tick[:, None]).squeeze(1),
            "target_gain_deg": error.gather(1, final_tick[:, None]).squeeze(1),
            "dropped": run["drop"].any(1), "held_at_end": live[:, -1], "in_cone": in_cone}


@torch.no_grad()
def collect(args, seed, policy, gradient, identity):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cfg = build_arg_parser().parse_args([])
    apply_environment_profile(cfg, SimpleNamespace(object_name="cube_56p7", nominal_dynamics=True))
    cfg.seed, cfg.envs, cfg.img_height, cfg.img_width = seed, args.envs, 96, 128
    cfg.episode_seconds, cfg.pulse_steps, cfg.center_recovery = 6., 4, False
    cfg.contact_conditioned = True
    settings = json.loads((args.models.parent / "settings.json").read_text())
    for key, value in settings["task_reward"].items():
        setattr(cfg, key, value)
    cfg.w_pre_tanh, cfg.w_time_pen = settings["pre_tanh"], settings["time_cost"]
    cfg.record_branch_observations = False
    with ExitStack() as scope:
        if args.device != "cpu":
            scope.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream(args.device))))
        scratch = scope.enter_context(tempfile.TemporaryDirectory(prefix="age-gradient-", dir=args.out))
        sim = Interaction(cfg, Path(scratch), scope, policy, None, device=args.device)
        initial = sim.initial_q.clone()
        goal_feature = policy.encode_goal(unpack_image(sim.goal_image))
        live = torch.ones(args.envs, dtype=torch.bool, device=sim.device)
        captures = []

        def fingerprint():
            image, prop = frame_and_prop(sim)
            state = branch_fingerprint(sim.env, sim.layout, sim.objects, context_full(sim.env)[0])
            return dict(state, image=image.flatten(1).cpu().clone(), public_prop=prop.cpu().clone())

        for tick in range(args.ages[-1] + 1):
            frame, prop = frame_and_prop(sim)
            previous_hidden = sim.hidden.clone()
            action, sim.hidden = policy.step(unpack_image(frame), prop, goal_feature, previous_hidden)
            if tick == 0:
                reset_hidden = sim.hidden.clone()
            if tick in args.ages:
                raw = record.read_state(sim.env, sim.layout)
                captures.append({
                    "age": tick, "restore": capture_simulator(sim), "fingerprint": fingerprint(),
                    "frame": frame.clone(), "prop": prop.clone(), "memory": previous_hidden,
                    "previous": sim.previous.clone(), "live": live.clone(), "contact": sim.contacts.read().cpu(),
                    "rotation": raw[:, 66:70].clone(), "relative_rot6d": label(raw, initial)[:, -6:],
                })
            if tick < args.ages[-1]:
                _, _, done, _ = sim.vec.step(action)
                live &= ~done.flatten().bool()
                sim.previous = action

        rng = torch.Generator(device=sim.device).manual_seed(seed + 4105)
        angle = (args.angle[0] + (args.angle[1] - args.angle[0]) * torch.rand(args.envs, device=sim.device,
                                                                            generator=rng)).deg2rad()
        random_direction = torch.randn((args.envs, HORIZON, 21), device=sim.device, generator=rng)

        def make_arm(capture, image_goal):
            action, hidden = policy.step(unpack_image(capture["frame"]), capture["prop"],
                                         image_goal, capture["memory"])

            def execute(sequence):
                capture["restore"]()
                sim.hidden = hidden.clone()
                sim.previous = capture["previous"].clone()
                matched, mismatches = matching_worlds(capture["fingerprint"], fingerprint())
                result = continue_arm(cfg, sim, policy, image_goal, initial, capture["live"], action, action, HORIZON,
                                      action_sequence=sequence)
                torch.testing.assert_close(result["action"], sequence.cpu(), rtol=0., atol=0.)
                result["matched"] = matched
                result["fingerprint_mismatches"] = {key: count for key, count in mismatches.items() if count}
                return result

            return execute, hidden

        output = {}
        for signed_axis in args.axes:
            directions = angle.new_tensor(AXES[signed_axis]).expand(args.envs, -1)
            axis_turn = axis_angle_quat(directions, angle)
            targets, arms, slopes, scores, observations = [], [], [], [], []
            for capture in captures:
                # Ground truth renders the desired image and labels the later physical outcome.
                capture["restore"]()
                physical_goal = quat_mul(axis_turn, capture["rotation"])
                feature = policy.encode_goal(unpack_image(sim.render_goal(sim.env_slots, physical_goal)))
                target = relative_quat(initial, physical_goal)
                targets.append(target.cpu())
                run, hidden = make_arm(capture, feature)
                nominal = nominal_actions(policy.actor, gradient.world, hidden, feature)
                score = partial(action_sequence_objective, gradient, hidden, reset_hidden, feature, capture["prop"])
                with torch.enable_grad():
                    differentiable = nominal.detach().clone().requires_grad_()
                    slope = torch.autograd.grad(score(differentiable).sum(), differentiable)[0]
                if not torch.isfinite(slope).all():
                    raise ValueError("Nonfinite trajectory BPTT gradient")
                predicted_turn = matrix_to_quat(rot6d_to_matrix(gradient.head(hidden, feature)))
                observations.append({
                    "contact_probability": gradient.world.contact_logits(hidden).sigmoid().cpu(),
                    "goal_error_deg": geodesic_error(axis_turn, predicted_turn).rad2deg().cpu(),
                    "goal_rotation_magnitude_error_deg": (quat_log(predicted_turn).norm(dim=-1) - angle).rad2deg().cpu(),
                    "goal_axis_correct": (signed_dominant_axis(quat_log(predicted_turn))
                                          == signed_dominant_axis(directions)).cpu(),
                    "trajectory_gradient_norm": slope.flatten(1).norm(dim=-1).cpu(),
                })
                arms.append((run, nominal))
                slopes.append(slope)
                scores.append((score, partial(score, physical_reference=(target, capture["relative_rot6d"]))))
            nominals = [arm[1] for arm in arms]
            control_noise = random_direction
            if args.free_margin is not None:
                free = shared_free_coordinates(nominals, args.free_margin)
                clipped_slopes = [slope * free for slope in slopes]
                for index, (nominal, original, clipped) in enumerate(zip(nominals, slopes, clipped_slopes, strict=True)):
                    observations[index].update(
                        free_joint_count_per_tick=free.sum(-1).cpu(),
                        masked_age_joint_ticks=(nominal.abs() > 1. - args.free_margin).sum(1).cpu(),
                        masked_shared_joint_ticks=(~free).sum(1).cpu(),
                        total_gradient_energy=original.square().sum(dim=(1, 2)).cpu(),
                        free_gradient_energy=clipped.square().sum(dim=(1, 2)).cpu(),
                    )
                slopes = clipped_slopes
                control_noise = random_direction * free
            matched, energy = matched_offsets(nominals, slopes, control_noise, args.strength)
            output[signed_axis] = []
            for age_index, (capture, target, arm, score) in enumerate(zip(captures, targets, arms, scores, strict=True)):
                run, nominal = arm
                gradient_offset, control_offset = matched[age_index]
                plans = (nominal, nominal + gradient_offset, nominal - gradient_offset,
                         nominal + control_offset, nominal - control_offset)
                branch_rows = {}
                for name, plan in zip(BRANCHES, plans, strict=True):
                    if plan.abs().amax() > 1.000001:
                        raise ValueError("Matched action plan exceeds the action bounds")
                    plan = plan.clamp(-1., 1.)
                    branch_rows[name] = {"first": run(plan), "repeat": run(plan),
                                         "image_reward": score[0](plan).cpu(), "true_reward": score[1](plan).cpu()}
                output[signed_axis].append({
                    "age": capture["age"], "goal": target, "eligible": capture["live"].cpu(),
                    "contact": capture["contact"], "commands": branch_rows,
                    **observations[age_index],
                })
                print(json.dumps({"seed": seed, "axis": signed_axis, "age": capture["age"],
                                  "completed_branches": len(branch_rows)}), flush=True)
            output[signed_axis + "_matched_l2"] = energy.cpu()
        return {"identity": identity, "seed": seed, "rotation_difficulty_deg": angle.rad2deg().cpu(), "probes": output}


def summarize(directory, seeds=None):
    rows = {}
    eligibility = {}
    paths = sorted(directory.glob("seed_*.pt")) if seeds is None else [
        directory / f"seed_{seed}.pt" for seed in sorted(seeds)
    ]
    for file in paths:
        report = torch.load(file, weights_only=True, map_location="cpu", mmap=True)
        seed, probes = report["seed"], report["probes"]
        for axis in report["identity"]["axes"]:
            early, late = probes[axis]
            energy = probes[axis + "_matched_l2"]
            survived = early["eligible"] & late["eligible"]
            has_budget = (energy > 1e-6).any(1)
            common = survived & has_budget
            mismatches = {}
            for age in (early, late):
                for case in age["commands"].values():
                    common &= case["first"]["matched"] & case["repeat"]["matched"]
                    torch.testing.assert_close(case["first"]["action"], case["repeat"]["action"], atol=0., rtol=0.)
                    for replay in (case["first"], case["repeat"]):
                        for key, count in replay.get("fingerprint_mismatches", {}).items():
                            mismatches[key] = mismatches.get(key, 0) + count
                nominal = age["commands"]["nominal"]["first"]["action"]
                offsets = {key: age["commands"][key]["first"]["action"] - nominal for key in BRANCHES[1:]}
                for offset in offsets.values():
                    torch.testing.assert_close(offset.norm(dim=-1), energy, atol=1e-6, rtol=1e-5)
                dot = (offsets["gradient_plus"] * offsets["random_plus"]).sum(-1)
                torch.testing.assert_close(dot, torch.zeros_like(dot), atol=1e-6, rtol=0.)
            eligibility.setdefault(axis, []).append({
                "seed": seed, "simulated_roots": len(common), "survived_both_ages": int(survived.sum()),
                "survived_with_perturbation_budget": int((survived & has_budget).sum()),
                "matched_both_ages": int(common.sum()),
                "fingerprint_mismatches": mismatches,
            })
            axis_rows = rows.setdefault(axis, [])
            for age in (early, late):
                plans = age["commands"]
                direction = torch.tensor(AXES[axis])
                outcomes = [[trajectory_outcome(plans[branch][repeat], age["goal"], direction) for branch in BRANCHES]
                            for repeat in ("first", "repeat")]
                projected, gains, drops, held, cones = (torch.stack([
                    torch.stack([branch[key] for branch in replay], dim=1) for replay in outcomes
                ]) for key in ("projected_deg", "target_gain_deg", "dropped", "held_at_end", "in_cone"))
                both_in_cone = cones.all(dim=0)
                coverage = (both_in_cone[:, :, :-1] & both_in_cone[:, :, 1:]).any(-1)
                both_held = held.all(dim=0)
                signed = projected.mean(dim=0)
                replay_gap = (projected[0] - projected[1]).abs()
                gradient_replay_gap = ((projected[0, :, 1] - projected[0, :, 2])
                                       - (projected[1, :, 1] - projected[1, :, 2])).abs()
                target_gain = gains.mean(dim=0)
                modeled_rank = {
                    reference: torch.stack([plans[branch][reference + "_reward"] for branch in BRANCHES],
                                           dim=-1).argmax(-1)
                    for reference in ("image", "true")
                }
                for lane in common.nonzero().flatten().tolist():
                    gradient_pair = signed[lane, 1] - signed[lane, 2]
                    random_center = (signed[lane, 3] + signed[lane, 4]) / 2
                    random_champ = signed[lane, 3:].max()
                    projection = {key: age[key][lane].tolist() for key in (
                        "free_joint_count_per_tick", "masked_age_joint_ticks", "masked_shared_joint_ticks",
                        "total_gradient_energy", "free_gradient_energy") if key in age}
                    axis_rows.append({
                        "seed": seed, "lane": lane, "age": age["age"], "contact": age["contact"][lane].tolist(),
                        "contact_probability": age["contact_probability"][lane].tolist(),
                        "goal_error_deg": float(age["goal_error_deg"][lane]),
                        "goal_magnitude_error_deg": float(age["goal_rotation_magnitude_error_deg"][lane]),
                        "goal_axis_correct": bool(age["goal_axis_correct"][lane]),
                        "trajectory_gradient_norm": float(age["trajectory_gradient_norm"][lane]),
                        "perturbed_ticks": int((energy[lane] > 1e-6).sum()),
                        "average_tick_action_l2": float(energy[lane].mean()),
                        "trajectory_rms_action_l2": float(energy[lane].square().mean().sqrt()),
                        "matched_l2_by_tick": energy[lane].tolist(),
                        "both_replays_held_all": bool(both_held[lane].all()),
                        "gradient_pair_deg": float(gradient_pair),
                        "gradient_pair_repeat_gap_deg": float(gradient_replay_gap[lane]),
                        "random_pair_deg": float(signed[lane, 3] - signed[lane, 4]),
                        "gradient_over_nominal_deg": float(signed[lane, 1] - signed[lane, 0]),
                        "gradient_over_random_mean_deg": float(signed[lane, 1] - random_center),
                        "gradient_over_random_best_deg": float(signed[lane, 1] - random_champ),
                        **projection,
                        **{f"{reference}_rank_over_uniform_{metric}_deg": float(
                            values[lane, rank[lane]] - values[lane].mean())
                           for reference, rank in modeled_rank.items()
                           for metric, values in (("projected", signed), ("target", target_gain))},
                        **{f"{reference}_bptt_return_gap": float(
                            plans["gradient_plus"][f"{reference}_reward"][lane]
                            - plans["gradient_minus"][f"{reference}_reward"][lane])
                           for reference in modeled_rank},
                        "branches": {name: {"projected_deg": float(signed[lane, index]),
                                            "target_gain_deg": float(target_gain[lane, index]),
                                            "repeat_projected_gap_deg": float(replay_gap[lane, index]),
                                            "drop_replays": int(drops[:, lane, index].sum()),
                                            "held_both_at_end": bool(both_held[lane, index]),
                                            "covered_10_deg": bool(coverage[lane, index])}
                                     for index, name in enumerate(BRANCHES)},
                    })
    result = {}
    keys = ("gradient_pair_deg", "random_pair_deg", "gradient_over_nominal_deg", "gradient_over_random_mean_deg",
            "gradient_over_random_best_deg", "image_rank_over_uniform_projected_deg", "true_rank_over_uniform_projected_deg",
            "image_rank_over_uniform_target_deg", "true_rank_over_uniform_target_deg")
    for axis, entries in rows.items():
        ages = sorted({row["age"] for row in entries})
        paired = {age: {(row["seed"], row["lane"]): row for row in entries if row["age"] == age} for age in ages}
        summary = {"eligibility_by_seed": eligibility[axis], "by_age": {},
                   "paired_late_minus_early": {}, "per_grasp": entries}
        for age in ages:
            sample = list(paired[age].values())
            actual, predicted = (np.asarray([row[key] for row in sample]) for key in ("contact", "contact_probability"))
            seeds = [row["seed"] for row in sample]
            all_held = [row for row in sample if row["both_replays_held_all"]]
            summary["by_age"][age] = {
                "matched_starts": len(sample),
                "represented_seeds": len(set(seeds)),
                "all_replays_held_starts": len(all_held),
                "contact_mean_actual": actual.mean(0).tolist(),
                "contact_mean_predicted": predicted.mean(0).tolist(),
                "contact_brier": np.square(predicted - actual).mean(0).tolist(),
                "goal_axis_correct": sum(row["goal_axis_correct"] for row in sample),
                **projection_summary(sample),
                "goal_error_median_deg": float(np.median([row["goal_error_deg"] for row in sample])),
                "goal_abs_magnitude_error_median_deg": float(np.median([abs(row["goal_magnitude_error_deg"])
                                                                       for row in sample])),
                "perturbed_ticks_mean": float(np.mean([row["perturbed_ticks"] for row in sample])),
                "average_tick_action_l2": float(np.mean([row["average_tick_action_l2"] for row in sample])),
                "tick_action_l2_quartiles": np.quantile([row["matched_l2_by_tick"] for row in sample],
                                                      [.25, .5, .75]).tolist(),
                "trajectory_rms_action_l2_quartiles": np.quantile(
                    [row["trajectory_rms_action_l2"] for row in sample], [.25, .5, .75]).tolist(),
                "gradient_pair_repeat_gap_deg_p50_p90": np.quantile(
                    [row["gradient_pair_repeat_gap_deg"] for row in sample], [.5, .9]).tolist(),
                "trajectory_gradient_norm": interval([row["trajectory_gradient_norm"] for row in sample], seeds),
                **{key: interval([row[key] for row in sample], seeds) for key in keys},
                **{key: interval([row[key] for row in sample], seeds)
                   for key in ("image_bptt_return_gap", "true_bptt_return_gap")},
                "when_all_branches_held": {
                    key: interval([row[key] for row in all_held], [row["seed"] for row in all_held]) for key in keys
                },
                "branches": {name: {
                    **{key: interval([row["branches"][name][key] for row in sample], seeds)
                       for key in ("projected_deg", "target_gain_deg")},
                    **{key: sum(row["branches"][name][key] for row in sample)
                       for key in ("drop_replays", "held_both_at_end", "covered_10_deg")},
                    "repeat_projected_gap_deg_p50_p90": np.quantile(
                        [row["branches"][name]["repeat_projected_gap_deg"] for row in sample], [.5, .9]).tolist(),
                } for name in BRANCHES},
            }
        if len(ages) == 2:
            early, late = (paired[age] for age in ages)
            for name, ids in (("all", sorted(early.keys() & late.keys())),
                              ("all_replays_held", sorted(key for key in early.keys() & late.keys()
                                                          if early[key]["both_replays_held_all"]
                                                          and late[key]["both_replays_held_all"]))):
                summary["paired_late_minus_early"][name] = {
                    key: interval([late[index][key] - early[index][key] for index in ids], [seed for seed, _ in ids])
                    for key in keys
                }
        result[axis] = summary
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "models", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ages", type=int, nargs=2, default=(4, 30))
    parser.add_argument("--axes", nargs="+", choices=tuple(AXES), default=("y+", "y-"))
    parser.add_argument("--angle", type=float, nargs=2, default=(25., 55.))
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--strength", type=float, default=.14)
    parser.add_argument("--free-margin", type=float,
                        help="Restrict both perturbations to joints separated from both ages' action bounds.")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--collect-only", action="store_true", help="Write seed shards for later aggregation.")
    action.add_argument("--summarize-only", action="store_true", help="Aggregate the requested existing seed shards.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if (not 0 <= args.ages[0] < args.ages[1] < 100 or not 0. < args.angle[0] <= args.angle[1] < 180.
            or args.envs < 1 or not 0. < args.strength <= 1. or len(args.seeds) != len(set(args.seeds))
            or len(args.axes) != len(set(args.axes))
            or (args.free_margin is not None and not 0. < args.free_margin < 1.)):
        parser.error("Use two increasing within-episode ages, valid rotation magnitudes and distinct seeds")
    if args.device != "cpu" and torch.cuda.device_count() != 1:
        parser.error("Expose exactly one GPU")
    wp.set_device(args.device)
    policy = torch.jit.load(str(args.policy), map_location=args.device).eval()
    gradient = RewardGradient(args.models, args.device, build_arg_parser().parse_args([]), with_critic=True)
    gradient.validate(policy)
    identity = dict(policy_sha256=hashlib.sha256(args.policy.read_bytes()).hexdigest(), model_sha256=gradient.digest,
                    ages=list(args.ages), axes=list(args.axes), angle_range_deg=list(args.angle),
                    envs=args.envs, strength=args.strength, protocol="full_actor_bptt_orthogonal",
                    device=args.device, object="cube_56p7", nominal_dynamics=True)
    if args.free_margin is not None:
        identity["free_margin"] = args.free_margin
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        path = args.out / f"seed_{seed}.pt"
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                if torch.load(path, weights_only=True, mmap=True, map_location="cpu")["identity"] != identity:
                    raise ValueError(f"Existing shard has a different configuration: {path}")
                continue
            if args.summarize_only:
                raise FileNotFoundError(f"Expected existing seed shard: {path}")
            packet = collect(args, seed, policy, gradient, identity)
            staged = path.with_suffix(".tmp")
            torch.save(packet, staged)
            staged.replace(path)
            print(json.dumps({"seed": seed, "ages": list(args.ages)}), flush=True)
    if not args.collect_only:
        with (args.out / "report.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            report = {"identity": identity, "seeds": args.seeds, "axes": summarize(args.out, args.seeds)}
            pending = args.out / "report.tmp"
            pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            pending.replace(args.out / "report.json")


if __name__ == "__main__":
    main()
