"""Matched fixed-command collection and coverage for the nominal +Y diagnostic."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

from collect_forks import (Interaction, branch_fingerprint, build_arg_parser, context_full,
                           continue_arm, matching_worlds, record, unpack_image)
from collect_public_snapshot import RewardGradient, capture_simulator, frame_and_prop
from task_adapter import (geodesic_error, goal_in_decoded_frame, label, matrix_to_quat,
                          quat_log, quat_mul, relative_quat, reward_state, rot6d_to_matrix)

HORIZON = 20
PREFIX = 12
TOLERANCE = .25
FAMILIES = ("original", "local_noise", "fixed_pulse", "finger_exchange", "shuffled_exchange")
FLEXION = torch.tensor(((2, 3, 4), (6, 7, 8), (10, 11, 12), (14, 15, 16), (18, 19, 20)))


def clamp_offset(center, offset):
    return (center + offset).clamp(-1., 1.)


def exchange_template(center, donor, receiver, strength):
    offset = torch.zeros_like(center)
    offset[:, :8, donor] = -strength
    offset[:, 4:PREFIX, receiver] = strength
    offset[:, 8:PREFIX, donor] = .5 * strength
    return offset


def exchange_pair(center, variant, strength):
    """Fit two matched finger-permuted schedules to the same available command range."""
    digits = FLEXION.to(center.device)
    donor = 1 + variant
    receiver = 1 + (variant + 1) % 4
    permutation = torch.arange(21, device=center.device)
    permutation[digits[1:].flatten()] = digits[[3, 1, 4, 2]].flatten()
    inverse = permutation.argsort()
    template = exchange_template(center, digits[donor], digits[receiver], strength)
    shuffled = template.index_select(-1, inverse)
    first_room = torch.where(template < 0, 1. + center, 1. - center)
    second_room = torch.where(shuffled < 0, 1. + center, 1. - center)
    magnitude = torch.minimum(template.abs(), torch.minimum(first_room, second_room.index_select(-1, permutation)))
    matched = magnitude * template.sign()
    first = clamp_offset(center, matched)
    second = clamp_offset(center, matched.index_select(-1, inverse))
    torch.testing.assert_close((first - center).square().sum(-1), (second - center).square().sum(-1),
                               rtol=1e-5, atol=1e-6)
    return first, second


def thumb_exchange_panel(center, strength):
    """Compare joint subspaces under the same per-tick post-clipping energy."""
    families = ("finger_exchange", "shuffled_exchange", "thumb_mpr_exchange", "thumb_mpr_shuffled")
    arms = [("original", 0, center)]
    thumb_flex = (2, 3, 4)
    for variant, mpr in enumerate((5, 9, 13, 17)):
        thumb_lateral = (0, 1, mpr)
        legacy = exchange_pair(center, variant, strength)
        thumb = (clamp_offset(center, exchange_template(center, thumb_flex, thumb_lateral, strength)),
                 clamp_offset(center, exchange_template(center, thumb_lateral, thumb_flex, strength)))
        offsets = torch.stack(legacy + thumb) - center
        sizes = offsets.norm(dim=-1, keepdim=True)
        budget = sizes.amin(dim=0, keepdim=True)
        matched = center + offsets * (budget / sizes.clamp_min(1e-12))
        matched = matched.clamp(-1., 1.)
        energy = (matched - center).square().sum(-1)
        torch.testing.assert_close(energy, energy[:1].expand_as(energy), atol=1e-6, rtol=1e-5)
        arms.extend((name, variant, command) for name, command in zip(families, matched, strict=True))
    return arms


def candidates(nominal, seed, amplitude, exchange_boost=None, thumb_exchange=False):
    if thumb_exchange:
        return thumb_exchange_panel(nominal, 2. * amplitude)
    if exchange_boost is not None:
        arms = [("original", 0, nominal)]
        for suffix, strength in (("base", amplitude), ("boost", exchange_boost)):
            for variant in range(4):
                primary, shuffled = exchange_pair(nominal, variant, 2. * strength)
                arms.extend(((f"exchange_{suffix}", variant, primary), (f"shuffle_{suffix}", variant, shuffled)))
        return arms
    rng = torch.Generator(device=nominal.device).manual_seed(seed + 314)
    groups = {family: [] for family in FAMILIES[1:]}
    for variant in range(4):
        directions = torch.randn((len(nominal), 3, 21), device=nominal.device, generator=rng)
        noise = torch.zeros_like(nominal)
        noise[:, :PREFIX] = directions.tanh().repeat_interleave(4, dim=1) * amplitude
        groups["local_noise"].append(clamp_offset(nominal, noise))
        pulse = torch.zeros_like(nominal)
        digit = FLEXION[variant + 1].to(nominal.device)
        other = FLEXION[1 + (variant + 2) % 4].to(nominal.device)
        pulse[:, :4, digit] = -2. * amplitude
        pulse[:, :4, other] = 2. * amplitude
        groups["fixed_pulse"].append(clamp_offset(nominal, pulse))
        primary, shuffled = exchange_pair(nominal, variant, 2. * amplitude)
        groups["finger_exchange"].append(primary)
        groups["shuffled_exchange"].append(shuffled)
    return [("original", 0, nominal)] + [
        (family, index, command) for family, commands in groups.items() for index, command in enumerate(commands)
    ]


def rotation(state):
    return matrix_to_quat(rot6d_to_matrix(state[..., -6:]))


def trajectory_metrics(run, goal):
    start = rotation(run["state"])
    end = rotation(run["target"])
    initial_error = geodesic_error(start, goal).rad2deg()
    error = geodesic_error(end, goal[:, None])
    live = run["valid"] & ~run["drop"]
    twice_live = live[:, :-1] & live[:, 1:]
    stable = torch.maximum(error[:, :-1], error[:, 1:]).masked_fill(~twice_live, torch.pi)
    sustained = stable.amin(1)
    gain = (initial_error - sustained.rad2deg()).masked_fill(~twice_live.any(1), 0.)
    y = quat_log(relative_quat(start[:, None], end))[..., 1].rad2deg()
    return {"hit": sustained < TOLERANCE, "gain_deg": gain,
            "y_peak_deg": y.masked_fill(~live, 0.).amax(1).clamp_min(0.),
            "dropped": run["drop"].any(1), "paired_live": twice_live.any(1)}


def action_sequence_objective(gradient, z, reset_z, goal, prop, nominal, offset=None, physical_reference=None):
    """Evaluate a fixed command sequence with the same image-conditioned Stage 3 objective."""
    from learning import clamped_critic_return, imagine

    start = gradient.world.decode(z)[0]
    reset = gradient.world.decode(reset_z)[0]
    if physical_reference is None:
        image_delta = rot6d_to_matrix(gradient.head(z, goal))
        target = matrix_to_quat(image_delta @ rot6d_to_matrix(start[:, -6:]))
    else:
        actual_goal, actual_pose = physical_reference
        target = goal_in_decoded_frame(actual_goal, actual_pose, start[:, -6:])
    hold = z.new_zeros(len(z))
    anchor = gradient.reward.task.world_pos(reward_state(reset))
    info = torch.cat((reset[:, :21], anchor, target, hold[:, None]), dim=1)
    batch = {"goal_q": target, "hold": hold, "info": info, "prop": prop[:, None]}
    steps = iter(range(HORIZON))

    def commands(state, goal_feature):
        tick = next(steps)
        command = nominal[:, tick] + offset if offset is not None and tick < 4 else nominal[:, tick]
        return command, command.clamp(-.99999, .99999).atanh()

    reward, last, survival, _ = imagine(commands, gradient.world, z, goal, batch, gradient.reward,
                                        HORIZON, gradient.gamma)
    if not torch.is_grad_enabled():
        value = gradient.critic(torch.cat((last, goal), dim=-1)).squeeze(-1)
        return reward + gradient.gamma ** HORIZON * survival * value
    objective, _ = clamped_critic_return(reward, last, goal, survival, gradient.critic,
                                         HORIZON, gradient.gamma, gradient.boot_grad_ratio)
    return objective


def gradient_candidates(gradient, z, reset_z, goal, prop, nominal, strength, physical_reference=None):
    """Move equally along and against the Stage 3 gradient of the first four live commands."""
    with torch.enable_grad():
        offset = torch.zeros_like(nominal[:, 0], requires_grad=True)
        objective = action_sequence_objective(gradient, z, reset_z, goal, prop, nominal, offset, physical_reference)
        slope = torch.autograd.grad(objective.sum(), offset)[0]
    if not torch.isfinite(slope).all():
        raise ValueError("The candidate gradient contains nonfinite values")
    direction = torch.nn.functional.normalize(slope, dim=-1) * (strength * np.sqrt(nominal.shape[-1]))
    room = (1. - nominal[:, :4].abs()).amin(1).clamp_min(0.)
    feasible = direction.clamp(-room, room)
    offset = torch.zeros_like(nominal)
    offset[:, :4] = feasible[:, None]
    return [("gradient_plus", 0, nominal + offset), ("gradient_minus", 0, nominal - offset)], slope


def match_gradient_pairs(image_pair, true_pair, nominal):
    offsets = torch.stack((image_pair[0][2] - nominal, true_pair[0][2] - nominal))
    sizes = offsets.flatten(2).norm(dim=-1)
    budget = sizes.amin(0)
    matched = offsets * (budget / sizes.clamp_min(1e-12)).unsqueeze(-1).unsqueeze(-1)
    return [("gradient_plus", 0, nominal + delta) if sign > 0 else
            ("gradient_minus", 0, nominal - delta)
            for delta in matched for sign in (1, -1)]


@torch.no_grad()
def collect(args, seed, policy, digest, gradient=None):
    import warp as wp
    from so3_task import axis_angle_quat
    from task_adapter import apply_environment_profile
    from train import sample_goal_axes

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cfg = build_arg_parser().parse_args([])
    apply_environment_profile(cfg, argparse.Namespace(object_name="cube_56p7", nominal_dynamics=True))
    cfg.envs, cfg.seed, cfg.img_height, cfg.img_width, cfg.episode_seconds = args.envs, seed, 96, 128, 6.
    cfg.pulse_steps, cfg.center_recovery = 4, False
    cfg.record_branch_commands, cfg.record_branch_contacts = True, False
    folder = args.out / f"seed_{seed}.pt"
    identity = {"seed": seed, "age": args.age, "starts": args.envs, "amplitude": args.amplitude,
                "policy_sha256": digest, "goal_range_deg": [25., 55.], "goal_axis": "y+",
                "object": "cube_56p7", "nominal_dynamics": True, "horizon": HORIZON,
                "hold_steps": 2, "tolerance": TOLERANCE, "observations": args.observations, "device": args.device}
    if gradient is not None:
        identity["gradient_model_sha256"] = gradient.digest
    if args.exchange_boost is not None:
        identity["exchange_boost"] = args.exchange_boost
    if args.thumb_exchange:
        identity["thumb_exchange"] = True
    if args.compare_reward_goals:
        identity["compare_reward_goals"] = True
    if folder.exists():
        saved = torch.load(folder, weights_only=True, mmap=True)
        if saved["meta"] != identity:
            raise ValueError(f"Existing shard has different diagnostic settings: {folder}")
        print(f"seed={seed} already collected", flush=True)
        return
    with ExitStack() as scope:
        if args.device != "cpu":
            scope.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream(args.device))))
        scratch = scope.enter_context(tempfile.TemporaryDirectory(prefix="sim-", dir=args.out))
        sim = Interaction(cfg, Path(scratch), scope, policy, None, device=args.device)
        initial = sim.initial_q.clone()
        original_goal = policy.encode_goal(unpack_image(sim.goal_image))
        live = torch.ones(cfg.envs, dtype=torch.bool, device=sim.device)
        images, props = [], []
        for tick in range(args.age):
            frame, prop = frame_and_prop(sim)
            images.append(frame.cpu())
            props.append(prop.cpu())
            command, sim.hidden = policy.step(unpack_image(frame), prop, original_goal, sim.hidden)
            if tick == 0:
                reset_hidden = sim.hidden.clone()
            _, _, done, _ = sim.vec.step(command)
            live &= ~done.flatten().bool()
            sim.previous = command
        frame, prop = frame_and_prop(sim)
        images.append(frame.cpu())
        props.append(prop.cpu())
        current = record.read_state(sim.env, sim.layout)[:, 66:70]
        goal_rng = torch.Generator(device=sim.device).manual_seed(seed + 4105)
        axis = torch.nn.functional.normalize(sample_goal_axes(cfg.envs, sim.device, goal_rng, ("y+", 1.)), dim=-1)
        angle = (25. + 30. * torch.rand(cfg.envs, device=sim.device, generator=goal_rng)).deg2rad()
        target = quat_mul(axis_angle_quat(axis, angle), current)
        goal_image = sim.render_goal(sim.env_slots, target)
        goal = policy.encode_goal(unpack_image(goal_image))
        physical_goal = relative_quat(initial, target).cpu()
        center, hidden = policy.step(unpack_image(frame), prop, goal, sim.hidden)
        previous = sim.previous.clone()

        def fingerprint():
            public_frame, public_prop = frame_and_prop(sim)
            ref = branch_fingerprint(sim.env, sim.layout, sim.objects, context_full(sim.env)[0])
            return dict(ref, image=public_frame.flatten(1).cpu(), public_prop=public_prop.cpu())

        reference = fingerprint()
        restore = capture_simulator(sim)
        eligible = live.cpu() & (reference["hand_contacts"].sum(1) > 0)

        def run_branch(sequence=None, capture=False):
            restore()
            sim.hidden = hidden.clone()
            sim.previous = previous.clone()
            matched, differences = matching_worlds(reference, fingerprint())
            cfg.record_branch_observations = capture
            out = continue_arm(cfg, sim, policy, goal, initial, live, center, center, HORIZON,
                               action_sequence=sequence,
                               pulse_command=(lambda feedback, tick: feedback) if sequence is None else None)
            if sequence is not None:
                torch.testing.assert_close(out["action"], sequence.cpu(), rtol=0., atol=0.)
            out["matched"] = matched
            return out, {key: count for key, count in differences.items() if count}

        def run_library(library, observations, nominal=None):
            results = []
            for family, variant, sequence in library:
                first, first_changes = nominal if family == "original" else run_branch(sequence, capture=observations)
                repeated, repeat_changes = run_branch(sequence)
                result = {"family": family, "variant": variant, "first": first, "repeat": repeated,
                          "first_fingerprint_mismatch": first_changes, "repeat_fingerprint_mismatch": repeat_changes}
                results.append(result)
            return results

        baseline, baseline_changes = run_branch(capture=args.observations)
        nominal_plan = baseline["action"].to(sim.device)
        library = candidates(nominal_plan, seed, args.amplitude, args.exchange_boost, args.thumb_exchange)
        results = run_library(library, args.observations, (baseline, baseline_changes))
        bundle = {"meta": identity, "eligible": eligible, "goal": physical_goal, "goal_image": goal_image.cpu(),
                  "history_image": torch.stack(images, dim=1), "history_prop": torch.stack(props, dim=1),
                  "initial_latent": hidden.cpu(), "runs": results}
        if gradient is not None:
            # Cross-process GPU roll-in can diverge despite equal seeds. Reuse this live snapshot.
            probes, slope = gradient_candidates(gradient, hidden, reset_hidden, goal, prop, nominal_plan,
                                                args.amplitude / 2.)
            bundle["gradient"] = slope.cpu()
            if args.compare_reward_goals:
                # Ground truth changes only the fixed reward target of the diagnostic.
                measured = baseline["state"][:, -6:].to(sim.device)
                alternative, true_slope = gradient_candidates(
                    gradient, hidden, reset_hidden, goal, prop, nominal_plan, args.amplitude / 2.,
                    physical_reference=(physical_goal.to(sim.device), measured))
                matched = match_gradient_pairs(probes, alternative, nominal_plan)
                bundle["gradient_runs"] = run_library(matched[:2], False)
                bundle["true_gradient_runs"] = run_library(matched[2:], False)
                bundle["true_gradient"] = true_slope.cpu()
            else:
                bundle["gradient_runs"] = run_library(probes, False)
        temp = folder.with_suffix(".tmp")
        torch.save(bundle, temp)
        temp.replace(folder)
        print(f"seed={seed} eligible={int(eligible.sum())}/{len(eligible)} candidates={len(results)}", flush=True)


def coverage_panel(bundle, noise_floor):
    paired = []
    for row in bundle["runs"]:
        first, repeat = row["first"], row["repeat"]
        matches = bundle["eligible"] & first["matched"] & repeat["matched"]
        torch.testing.assert_close(first["action"], repeat["action"], rtol=0., atol=0.)
        actual = trajectory_metrics(first, bundle["goal"])
        again = trajectory_metrics(repeat, bundle["goal"])
        paired.append((row["family"], matches, actual, again))
    valid = torch.stack([item[1] for item in paired])
    gains = torch.stack([item[2]["gain_deg"] for item in paired])
    repeated_gains = torch.stack([item[3]["gain_deg"] for item in paired])
    both_live = torch.stack([item[2]["paired_live"] & item[3]["paired_live"] for item in paired])
    hits = torch.stack([item[2]["hit"] & item[3]["hit"] for item in paired]) & valid
    diff = gains[:, None] - gains[None, :]
    again = repeated_gains[:, None] - repeated_gains[None, :]
    support = valid & both_live
    informative = (support[:, None] & support[None, :] & (diff * again > 0) &
                   (diff.abs() >= noise_floor) & (again.abs() >= noise_floor)).any(dim=(0, 1))
    return paired, hits, informative


def summarize(directory, noise_floor):
    report = {"seeds": [], "attempted_grasps": 0, "contact_starts": 0, "informative_grasps": 0,
              "covered_by_any_family": 0, "families": {}}
    for path in sorted(directory.glob("seed_*.pt")):
        bundle = torch.load(path, weights_only=True, mmap=True)
        paired, hits, informative = coverage_panel(bundle, noise_floor)
        families = dict.fromkeys(item[0] for item in paired)
        if not report["families"]:
            for family in families:
                report["families"][family] = {"covered": 0, "matched_candidates": 0, "drops": 0,
                                              "only_this_family_vs_original": 0, "only_original_vs_this_family": 0,
                                              "both_vs_original": 0}
        elif report["families"].keys() != families.keys():
            raise ValueError("Coverage shards have differing candidate families")
        report["seeds"].append(bundle["meta"]["seed"])
        report["attempted_grasps"] += len(informative)
        report["contact_starts"] += int(bundle["eligible"].sum())
        report["informative_grasps"] += int(informative.sum())
        report["covered_by_any_family"] += int(hits.any(0).sum())
        for name, stats in report["families"].items():
            members = [i for i, item in enumerate(paired) if item[0] == name]
            got = hits[members].any(0)
            stats["covered"] += int(got.sum())
            stats["only_this_family_vs_original"] += int((got & ~hits[0]).sum())
            stats["only_original_vs_this_family"] += int((~got & hits[0]).sum())
            stats["both_vs_original"] += int((got & hits[0]).sum())
            for i in members:
                _, valid, first, again = paired[i]
                stats["matched_candidates"] += int(valid.sum())
                stats["drops"] += int((valid & (first["dropped"] | again["dropped"])).sum())
    if not report["seeds"]:
        raise ValueError(f"No completed shards at {directory}")
    report["individual_difference_floor_deg"] = noise_floor
    path = directory / "coverage.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(path)
    print(json.dumps(report, allow_nan=False), flush=True)
    return report


def summarize_gradient(directory, compare_reward_goals=False):
    from score_y_positive_candidates import interval

    gains, seeds, repeat_signs, drops, amplitude = [], [], [], [], []
    alternate, cosines = [], []
    attempted = 0
    for path in sorted(directory.glob("seed_*.pt")):
        bundle = torch.load(path, weights_only=True, mmap=True)
        attempted += len(bundle["eligible"])
        valid = bundle["eligible"].clone()

        def outcomes(pair_key):
            plus, minus = bundle[pair_key]
            take = []
            for run in (plus, minus):
                torch.testing.assert_close(run["first"]["action"], run["repeat"]["action"], atol=0., rtol=0.)
                valid.logical_and_(run["first"]["matched"] & run["repeat"]["matched"])
                take.append([trajectory_metrics(run[key], bundle["goal"]) for key in ("first", "repeat")])
            gap = torch.stack([take[0][i]["gain_deg"] - take[1][i]["gain_deg"] for i in range(2)])
            keep = torch.stack([~summary["dropped"] for pair in take for summary in pair]).all(0)
            offset = (plus["first"]["action"][:, :4] - minus["first"]["action"][:, :4]) / 2.
            norm = offset.square().mean((1, 2)).sqrt()
            valid.logical_and_(norm > 1e-6)
            return gap, keep, norm

        gap, both_keep, norm = outcomes("gradient_runs")
        if compare_reward_goals:
            true_gap, true_keep, true_norm = outcomes("true_gradient_runs")
            torch.testing.assert_close(norm, true_norm, atol=1e-6, rtol=1e-5)
            alternate.extend(true_gap.mean(0)[valid].tolist())
            cosine = torch.nn.functional.cosine_similarity(bundle["gradient"], bundle["true_gradient"])
            cosines.extend(cosine[valid].tolist())
            both_keep &= true_keep
        gains.extend(gap.mean(0)[valid].tolist())
        repeat_signs.extend((gap.prod(0) > 0)[valid].tolist())
        drops.extend((~both_keep)[valid].tolist())
        amplitude.extend(norm[valid].tolist())
        seeds.extend([bundle["meta"]["seed"]] * int(valid.sum()))
    result = {"attempted_grasps": attempted, "matched_grasps": len(gains), "same_sign_in_both_runs": sum(repeat_signs),
              "either_dropped": sum(drops), "command_offset_rms": interval(amplitude, seeds),
              "plus_minus_repeated_target_progress_deg": interval(gains, seeds)}
    if compare_reward_goals:
        result.update(true_goal_plus_minus_deg=interval(alternate, seeds),
                      true_goal_over_image_goal_deg=interval(np.array(alternate) - gains, seeds),
                      image_true_gradient_cosine=interval(cosines, seeds))
    (directory / "physical_gradient.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False), flush=True)


def summarize_exchange_study(directory, noise_floor, thumb_exchange):
    from score_y_positive_candidates import interval

    comparisons = ({"thumb_vs_finger": ("finger_exchange", "thumb_mpr_exchange"),
                    "thumb_vs_shuffled": ("thumb_mpr_shuffled", "thumb_mpr_exchange"),
                    "finger_vs_shuffled": ("shuffled_exchange", "finger_exchange")} if thumb_exchange else
                   {"exchange": ("exchange_base", "exchange_boost"), "shuffle": ("shuffle_base", "shuffle_boost")})
    families = dict.fromkeys(name for pair in comparisons.values() for name in pair)
    rows = {name: {key: [] for key in ("hit", "gain", "y", "drop", "rms")} for name in families}
    seeds = []
    for path in sorted(directory.glob("seed_*.pt")):
        bundle = torch.load(path, weights_only=True, mmap=True)
        paired, hits, _ = coverage_panel(bundle, noise_floor)
        seeds.extend([bundle["meta"]["seed"]] * len(bundle["eligible"]))
        original = bundle["runs"][0]["first"]["action"][:, :PREFIX]
        for family, summaries in rows.items():
            ids = [i for i, entry in enumerate(paired) if entry[0] == family]
            table = [paired[i] for i in ids]
            gains = torch.stack([torch.minimum(f["gain_deg"], r["gain_deg"]).masked_fill(~valid, -torch.inf)
                                 for _, valid, f, r in table]).amax(0)
            peaks = torch.stack([torch.minimum(f["y_peak_deg"], r["y_peak_deg"]).masked_fill(~valid, 0.)
                                 for _, valid, f, r in table]).amax(0)
            drops = torch.stack([(valid & (f["dropped"] | r["dropped"])).float()
                                 for _, valid, f, r in table]).mean(0)
            commands = torch.stack([bundle["runs"][i]["first"]["action"][:, :PREFIX] for i in ids])
            rms = (commands - original).square().mean((0, 2, 3)).sqrt()
            summaries["hit"].extend(hits[ids].any(0).tolist())
            summaries["gain"].extend(gains.masked_fill(~gains.isfinite(), 0.).tolist())
            summaries["y"].extend(peaks.tolist())
            summaries["drop"].extend(drops.tolist())
            summaries["rms"].extend(rms.tolist())
    report = {"attempted_grasps": len(seeds), "families": {}, "paired": {}}
    for name, value in rows.items():
        report["families"][name] = {"hits": sum(value["hit"]), "at_least_10deg_y": sum(v >= 10. for v in value["y"]),
                                    "best_repeated_target_gain_deg": interval(value["gain"], seeds),
                                    "best_repeated_positive_y_deg": interval(value["y"], seeds),
                                    "drop_rate": sum(value["drop"]) / len(seeds), "rms": sum(value["rms"]) / len(seeds)}
    for name, (baseline, intervention) in comparisons.items():
        base, boost = rows[baseline], rows[intervention]
        before, after = np.array(base["hit"]), np.array(boost["hit"])
        report["paired"][name] = {
            "only_boost_hit": int((after & ~before).sum()), "only_base_hit": int((before & ~after).sum()),
            "hit_difference_pp": interval(100. * (after.astype(float) - before), seeds),
            "target_gain_difference_deg": interval(np.array(boost["gain"]) - base["gain"], seeds),
            "positive_y_difference_deg": interval(np.array(boost["y"]) - base["y"], seeds),
        }
    basename = "thumb_exchange.json" if thumb_exchange else "exchange_amplitude.json"
    (directory / basename).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--age", type=int, default=10)
    parser.add_argument("--amplitude", type=float, default=.22)
    parser.add_argument("--exchange-boost", type=float,
                        help="Isolate the amplitude of the exchange and matching shuffled control")
    parser.add_argument("--difference-floor", type=float, default=.5)
    parser.add_argument("--observations", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--gradient-model", type=Path)
    parser.add_argument("--thumb-exchange", action="store_true")
    parser.add_argument("--compare-reward-goals", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.difference_floor < .5:
        parser.error("The physical difference floor must be at least 0.5 degrees")
    if args.exchange_boost is not None and (not args.amplitude < args.exchange_boost <= .5 or args.gradient_model):
        parser.error("The amplitude control needs a stronger feasible exchange and uses no gradient candidates")
    if args.exchange_boost is not None and args.thumb_exchange:
        parser.error("Choose just one exchange intervention")
    if args.compare_reward_goals and args.gradient_model is None and not args.summary_only:
        parser.error("The goal comparison needs matching model weights")
    if not args.summary_only:
        if args.policy is None or not args.seeds or not 0 < args.amplitude <= .5 or args.age < 1 or args.envs < 1:
            parser.error("Collection needs policy, seeds, valid age, lanes and amplitude")
        import warp as wp

        if args.device != "cpu" and torch.cuda.device_count() != 1:
            parser.error("Expose exactly the authorized GPU")
        wp.set_device(args.device)
        args.out.mkdir(parents=True, exist_ok=True)
        policy = torch.jit.load(str(args.policy), map_location=args.device).eval()
        for parameter in policy.parameters():
            parameter.requires_grad_(False)
        digest = hashlib.sha256(args.policy.read_bytes()).hexdigest()
        gradient = None
        if args.gradient_model is not None:
            gradient = RewardGradient(args.gradient_model, args.device, build_arg_parser().parse_args([]), with_critic=True)
            gradient.validate(policy)
        for seed in args.seeds:
            collect(args, seed, policy, digest, gradient)
    summarize(args.out, args.difference_floor)
    if args.gradient_model is not None or args.compare_reward_goals:
        summarize_gradient(args.out, args.compare_reward_goals)
    if args.exchange_boost is not None or args.thumb_exchange:
        summarize_exchange_study(args.out, args.difference_floor, args.thumb_exchange)


if __name__ == "__main__":
    main()
