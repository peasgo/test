"""Measure repeat-stable six-axis rotation coverage in the sustained Stage 1 panel."""

import argparse
import json
from pathlib import Path

import torch

from audit_y_positive_candidates import TOLERANCE, rotation
from collect_public_snapshot import load_committed_sustained_pair, matched_sustained_command_indices
from score_y_positive_candidates import interval
from task_adapter import geodesic_error, quat_log, relative_quat


AXES = {"x+": (0, 1), "x-": (0, -1), "y+": (1, 1), "y-": (1, -1), "z+": (2, 1), "z-": (2, -1)}
Y_CONES = {"45": 1., "30": 3 ** -.5}
JOINT_LIMIT_TOLERANCE_RAD = .001


def replay_stats(root, goal, first, second, live_first, live_second, drop_first, drop_second):
    pose_first, pose_second = rotation(first), rotation(second)
    alive_first = (live_first & ~drop_first).cumprod(dim=-1).bool()
    alive_second = (live_second & ~drop_second).cumprod(dim=-1).bool()
    alive = alive_first & alive_second
    turns_first = quat_log(relative_quat(root, pose_first)).rad2deg()
    turns_second = quat_log(relative_quat(root, pose_second)).rad2deg()
    peak = {}
    for name, (axis, sign) in AXES.items():
        both = torch.minimum(sign * turns_first[..., axis], sign * turns_second[..., axis])
        peak[name] = both.masked_fill(~alive, 0.).amax(dim=-1).clamp_min(0.)
    error = torch.maximum(geodesic_error(pose_first, goal), geodesic_error(pose_second, goal))
    within = alive & (error < TOLERANCE)
    success = (within[..., 1:] & within[..., :-1]).any(dim=-1)
    drift = geodesic_error(pose_first, pose_second).rad2deg()
    both_held = alive[..., -1]
    drop = drop_first | drop_second
    drop_step = torch.where(drop.any(dim=-1), drop.long().argmax(dim=-1) + 1, 0)
    y = torch.minimum(turns_first[..., 1], turns_second[..., 1])
    early_y = y[..., :12]
    early_y = early_y.masked_fill(~alive[..., :12], 0.).amax(dim=-1).clamp_min(0.)
    result = {"peak": peak, "success": success, "held": both_held,
              "drop": drop_step > 0, "drop_step": drop_step,
              "early_y_peak": early_y, "both_held_at12": alive[..., 11],
              "repeat_error_at8_deg": drift[..., 7].masked_fill(~alive[..., 7], torch.nan),
              "repeat_error_at20_deg": drift[..., -1].masked_fill(~both_held, torch.nan)}
    cross_first = turns_first[...,(0, 2)].norm(dim=-1)
    cross_second = turns_second[...,(0, 2)].norm(dim=-1)
    for angle, tangent in Y_CONES.items():
        inside = (cross_first <= tangent * turns_first[..., 1]) & (cross_second <= tangent * turns_second[..., 1])
        result[f"y_cone_{angle}"] = y.masked_fill(~(alive & inside), 0.).amax(dim=-1).clamp_min(0.)
    return result


def record_group(groups, name, stats, start_ids, threshold):
    row = groups.setdefault(name, {"starts": set(), "physical_windows": 0,
                                  "drop_windows": 0, "both_held_at20": 0,
                                  "goal_success_windows": 0, "goal_success_starts": set(),
                                  "drop_windows_by_step": {"1-8": 0, "9-12": 0, "13-20": 0},
                                  "early_y_positive": 0, "early_y_positive_held12": 0,
                                  "early_y_positive_held20": 0, "held_y_positive_starts": set(),
                                  "held_y_cones": {angle: {"windows": 0, "starts": set()} for angle in Y_CONES},
                                  "axes": {axis: {"windows": 0, "held_windows": 0, "starts": set()}
                                           for axis in AXES},
                                  "repeat_errors": [[], []]})
    row["starts"].update(start_ids)
    row["physical_windows"] += len(start_ids)
    row["drop_windows"] += int(stats["drop"].sum())
    row["both_held_at20"] += int(stats["held"].sum())
    for label, begin, end in (("1-8", 1, 8), ("9-12", 9, 12), ("13-20", 13, 20)):
        row["drop_windows_by_step"][label] += int(((stats["drop_step"] >= begin) & (stats["drop_step"] <= end)).sum())
    early = stats["early_y_peak"] >= threshold
    row["early_y_positive"] += int(early.sum())
    row["early_y_positive_held12"] += int((early & stats["both_held_at12"]).sum())
    row["early_y_positive_held20"] += int((early & stats["held"]).sum())
    y_held = (stats["peak"]["y+"] >= threshold) & stats["held"]
    row["held_y_positive_starts"].update(key for key, hit in zip(start_ids, y_held.tolist(), strict=True) if hit)
    for angle, details in row["held_y_cones"].items():
        hit = (stats[f"y_cone_{angle}"] >= threshold) & stats["held"]
        details["windows"] += int(hit.sum())
        details["starts"].update(key for key, reached in zip(start_ids, hit.tolist(), strict=True) if reached)
    success = stats["success"]
    row["goal_success_windows"] += int(success.sum())
    row["goal_success_starts"].update(key for key, hit in zip(start_ids, success.tolist(), strict=True) if hit)
    for name, peak in stats["peak"].items():
        support = peak >= threshold
        details = row["axes"][name]
        details["windows"] += int(support.sum())
        details["held_windows"] += int((support & stats["held"]).sum())
        details["starts"].update(key for key, hit in zip(start_ids, support.tolist(), strict=True) if hit)
    for values, field in zip(row["repeat_errors"], ("repeat_error_at8_deg", "repeat_error_at20_deg"), strict=True):
        numbers = stats[field]
        values.extend(numbers[numbers.isfinite()].tolist())


def compact(row):
    for field in ("starts", "goal_success_starts", "held_y_positive_starts"):
        row[field] = len(row[field])
    for axis in row["axes"].values():
        axis["starts"] = len(axis["starts"])
    for cone in row["held_y_cones"].values():
        cone["starts"] = len(cone["starts"])
    positive = row["axes"]["y+"]["held_windows"]
    row["negative_positive_y_held_window_ratio"] = row["axes"]["y-"]["held_windows"] / positive if positive else None
    values = row.pop("repeat_errors")
    row["repeat_rotation_error_deg"] = {}
    for tick, data in zip((8, 20), values, strict=True):
        percentiles = torch.tensor(data).quantile(torch.tensor([.5, .9])).tolist() if data else [None, None]
        row["repeat_rotation_error_deg"][tick] = {"windows": len(data), "median": percentiles[0],
                                                  "p90": percentiles[1]}
    return row


def score(directory, threshold, age=None):
    groups, seeds, n_attempts, paired_ids, support = {}, [], 0, [], {}
    ages = set()
    prefix_rotation_errors, drops_by_start, prefix_matched = [], {}, {}
    limit_counts = {step: [0, 0, 0] for step in (4, 8, 12, 20)}
    for path in sorted(directory.glob("forks_*.pt")):
        archive = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        data, meta = archive["batch"], archive["meta"]
        if age is not None and meta["rollin"] != age:
            continue
        ages.add(meta["rollin"])
        seed = meta["seed"]
        seeds.append(seed)
        n_attempts += 2 * meta["attempted"]
        if not (torch.equal(data["action"], data["replicate_action"])
                and torch.equal(data["nominal_action"], data["repeat_action"])):
            raise ValueError(f"Inexact command replay for {path}")
        start = rotation(data["state"])
        goal = data["physical_goal"]
        lanes = data["snapshot_stream"]
        first_by_lane = {}
        for index, lane in enumerate(lanes.tolist()):
            first_by_lane.setdefault(lane, index)
        nominal_indices = list(first_by_lane.values())
        ids = [(seed, lane) for lane in lanes[nominal_indices].tolist()]
        paired_ids.extend(ids)
        root_q, goal_q = start[nominal_indices, None], goal[nominal_indices, None]
        nominal = replay_stats(root_q, goal_q,
                               *(data[f"{name}_target"][nominal_indices] for name in ("nominal", "repeat")),
                               *(data[f"{name}_valid"][nominal_indices] for name in ("nominal", "repeat")),
                               *(data[f"{name}_drop"][nominal_indices] for name in ("nominal", "repeat")))
        record_group(groups, "nominal", nominal, ids, threshold)
        for name, peak in nominal["peak"].items():
            support.setdefault(name, {}).update(zip(ids, (peak >= threshold).tolist(), strict=True))
        keep = {"exploration": torch.arange(len(start)),
                "finger_cycles": (data["perturbation"] < 3).nonzero().flatten(),
                "orthogonal_cycles": (data["perturbation"] >= 3).nonzero().flatten()}
        exploration = replay_stats(start[:, None, None], goal[:, None, None], data["target"], data["replicate_target"],
                                   data["valid"], data["replicate_valid"], data["drop"], data["replicate_drop"])
        for name, indices in keep.items():
            keys = [(seed, lane) for lane in lanes[indices].repeat_interleave(2).tolist()]
            sub = {field: value[indices].flatten() for field, value in exploration.items() if field != "peak"}
            sub["peak"] = {axis: peak[indices].flatten() for axis, peak in exploration["peak"].items()}
            record_group(groups, name, sub, keys, threshold)
        if (meta.get("grip_tail") or meta.get("early_exploration_amplitude") or meta.get("zero_exploration_anchor")
                or meta.get("low_exploration_frequency") or meta.get("fingertip_twist") or meta.get("fingertip_preload")):
            is_grip = bool(meta.get("grip_tail"))
            is_zero = bool(meta.get("zero_exploration_anchor"))
            is_low = bool(meta.get("low_exploration_frequency"))
            is_twist = bool(meta.get("fingertip_twist"))
            is_preload = bool(meta.get("fingertip_preload"))
            if is_grip:
                variant_name = "grip_tail"
            elif is_zero:
                variant_name = "zero_anchor"
            elif is_low:
                variant_name = "low_frequency"
            elif is_twist:
                variant_name = "fingertip_twist"
            elif is_preload:
                variant_name = "fingertip_preload"
            else:
                variant_name = "early_amplitude"
            treatment = "grip_" if is_grip else variant_name + "_"
            command = data[treatment + "action"]
            if not torch.equal(command, data["replicate_" + treatment + "action"]):
                raise ValueError(f"Unexpected exploration contrast command in {path}")
            if is_zero:
                anchor = .5 * data["prop"][:, -1, -21:][:, None, None]
                torch.testing.assert_close(command[:, 0], -command[:, 1], rtol=0, atol=0)
                torch.testing.assert_close(data["action"], anchor + (1. - anchor.abs()) * command)
                for step, values in limit_counts.items():
                    joint_limit_counts(data, step, values)
            elif is_low or is_twist or is_preload:
                baseline = data["action"]
                if is_preload:
                    delayed = data["perturbation"] % 2 == 1
                    torch.testing.assert_close(baseline[:, 0, 0], -baseline[:, 1, 0])
                    torch.testing.assert_close(command[delayed, 0, :6], command[delayed, 1, :6], rtol=0, atol=0)
                    torch.testing.assert_close(command.norm(dim=-1), baseline.norm(dim=-1))
                elif is_twist:
                    torch.testing.assert_close(baseline[:, 0], -baseline[:, 1], rtol=0, atol=0)
                    torch.testing.assert_close(command[:, 0, 0], -command[:, 1, 0])
                    torch.testing.assert_close(command.norm(dim=-1), baseline.norm(dim=-1))
                else:
                    torch.testing.assert_close(baseline[:, 0], -baseline[:, 1], rtol=0, atol=0)
                    torch.testing.assert_close(command[:, 0], -command[:, 1], rtol=0, atol=0)
            else:
                identical = slice(0, 12) if is_grip else slice(12, None)
                torch.testing.assert_close(command[:, :, identical], data["action"][:, :, identical], rtol=0, atol=0)
            candidate_prefixes = (treatment, "replicate_" + treatment)
            alternative = replay_stats(start[:, None, None], goal[:, None, None],
                                       *(data[p + "target"] for p in candidate_prefixes),
                                       *(data[p + "valid"] for p in candidate_prefixes),
                                       *(data[p + "drop"] for p in candidate_prefixes))
            flat = {field: values.flatten() for field, values in alternative.items() if field != "peak"}
            flat["peak"] = {axis: values.flatten() for axis, values in alternative["peak"].items()}
            keys = [(seed, lane) for lane in lanes.repeat_interleave(2).tolist()]
            record_group(groups, variant_name, flat, keys, threshold)
            if is_twist:
                for pick, label in enumerate(("tip_arcs", "proximal_arcs")):
                    mask = (data["perturbation"] % 2 == pick).repeat_interleave(2)
                    selected = {name: value[mask] for name, value in flat.items() if name != "peak"}
                    selected["peak"] = {axis: values[mask] for axis, values in flat["peak"].items()}
                    record_group(groups, label, selected, [keys[index] for index in mask.nonzero().flatten().tolist()],
                                 threshold)
            if is_preload:
                for pick, label in enumerate(("simultaneous", "preload_then_turn")):
                    mask = data["perturbation"] % 2 == pick
                    subset_ids = [(seed, lane) for lane in lanes[mask].repeat_interleave(2).tolist()]
                    for tag, stats in (("control", exploration), ("treatment", alternative)):
                        part = {key: value[mask].flatten() for key, value in stats.items() if key != "peak"}
                        part["peak"] = {axis: values[mask].flatten() for axis, values in stats["peak"].items()}
                        record_group(groups, f"{label}_{tag}", part, subset_ids, threshold)
            for _, lane in ids:
                same_start = lanes == lane
                reduction = exploration["drop"][same_start].float() - alternative["drop"][same_start].float()
                drops_by_start[(seed, lane)] = float(100. * reduction.mean())
            if not is_grip:
                continue
            prefix_live = []
            prefix_error = []
            for original, adjusted in (("", "grip_"), ("replicate_", "replicate_grip_")):
                live_original = data[original + "valid"][:, :, :12] & ~data[original + "drop"][:, :, :12]
                live_adjusted = data[adjusted + "valid"][:, :, :12] & ~data[adjusted + "drop"][:, :, :12]
                drift = geodesic_error(rotation(data[original + "target"][:, :, :12]),
                                       rotation(data[adjusted + "target"][:, :, :12])).rad2deg()
                prefix_error.append(drift.masked_fill(~(live_original & live_adjusted), 0.).amax(-1))
                prefix_live.append(live_original.all(-1) & live_adjusted.all(-1))
            max_drift = torch.maximum(*prefix_error)
            prefix_rotation_errors.extend(max_drift.flatten().tolist())
            close = prefix_live[0] & prefix_live[1] & (max_drift <= 1.)
            for _, lane in ids:
                same_start = lanes == lane
                physical_close = close & same_start[:, None]
                if physical_close.any():
                    outcomes = tuple(bool(((arm["peak"]["y+"] >= threshold) & arm["held"] & physical_close).any())
                                     for arm in (exploration, alternative))
                    prefix_matched[(seed, lane)] = (outcomes, int(physical_close.sum()))
    if not seeds:
        raise ValueError(f"No matched action shards in {directory}")
    differences = {}
    for axis, nominal in support.items():
        exploration_starts = groups["exploration"]["axes"][axis]["starts"]
        differences[axis] = interval(
            [100. * (int(key in exploration_starts) - nominal[key]) for key in paired_ids],
            [seed for seed, _ in paired_ids])
    report = {"seeds": seeds, "ages": sorted(ages), "angle_threshold_deg": threshold,
              "expected_exploration_windows": n_attempts,
              "matched_starts": len(paired_ids), "paired_start_coverage_gain_pp": differences}
    for treatment in ("grip_tail", "early_amplitude", "zero_anchor", "low_frequency", "fingertip_twist",
                      "fingertip_preload"):
        if treatment not in groups:
            continue
        ctrl = groups["exploration"]["held_y_positive_starts"]
        test = groups[treatment]["held_y_positive_starts"]
        paired_seeds = [seed for seed, _ in paired_ids]
        diff = [100. * (int(key in test) - int(key in ctrl)) for key in paired_ids]
        contrast = {f"only_with_{treatment}": len(test - ctrl), "only_with_exploration": len(ctrl - test),
                    "held_y_positive_grasp_coverage_gain_pp": interval(diff, paired_seeds),
                    "paired_grasp_drop_reduction_pp": interval([drops_by_start[key] for key in paired_ids], paired_seeds)}
        report[treatment + "_vs_exploration"] = contrast
        if treatment in ("zero_anchor", "low_frequency", "fingertip_twist", "fingertip_preload"):
            contrast["cone_coverage_gain_pp"] = {}
            for angle in Y_CONES:
                before = groups["exploration"]["held_y_cones"][angle]["starts"]
                after = groups[treatment]["held_y_cones"][angle]["starts"]
                cone_diff = [100. * (int(key in after) - int(key in before)) for key in paired_ids]
                contrast["cone_coverage_gain_pp"][angle] = interval(cone_diff, paired_seeds)
            if treatment == "fingertip_preload":
                contrast["by_timing"] = {}
                for timing in ("simultaneous", "preload_then_turn"):
                    control_group, treatment_group = (groups.get(f"{timing}_{mode}")
                                                      for mode in ("control", "treatment"))
                    if control_group is None or treatment_group is None:
                        continue
                    ids = sorted(control_group["starts"] & treatment_group["starts"])
                    fields = {"projection": (control_group["held_y_positive_starts"],
                                             treatment_group["held_y_positive_starts"])}
                    fields.update({angle: (control_group["held_y_cones"][angle]["starts"],
                                           treatment_group["held_y_cones"][angle]["starts"]) for angle in Y_CONES})
                    contrast["by_timing"][timing] = {
                        metric: interval([100. * (int(key in new) - int(key in old)) for key in ids],
                                         [seed for seed, _ in ids])
                        for metric, (old, new) in fields.items()
                    }
            if treatment == "zero_anchor":
                contrast["joint_command_at_limit"] = {}
                for step, (old, new, joints) in limit_counts.items():
                    contrast["joint_command_at_limit"][step] = {
                        "common_windows": joints // 42, "joint_samples_per_arm": joints,
                        "half_previous_fraction": old / joints if joints else None,
                        "zero_anchor_fraction": new / joints if joints else None}
            continue
        if treatment == "early_amplitude":
            contrast["identical_action_tail_steps"] = 8
            continue
        prefix = torch.tensor(prefix_rotation_errors)
        stable_rows = list(prefix_matched.items())
        contrast.update({
            "identical_action_prefix_steps": 12,
            "maximum_physical_prefix_rotation_error_deg": {
                "median": float(prefix.median()), "p90": float(prefix.quantile(.9)),
                "over_half_degree": int((prefix > .5).sum()), "windows": len(prefix)},
            "matched_physical_prefix_sensitivity": {
                "max_error_threshold_deg": 1.,
                "windows": sum(count for _, (_, count) in stable_rows),
                "control_y_positive_grasps": sum(before for _, ((before, _), _) in stable_rows),
                "grip_y_positive_grasps": sum(after for _, ((_, after), _) in stable_rows),
                "held_y_positive_coverage_gain_pp": interval(
                    [100. * (int(after) - int(before)) for _, ((before, after), _) in stable_rows],
                    [seed for (seed, _), _ in stable_rows]),
            },
        })
    report["groups"] = {name: compact(row) for name, row in groups.items()}
    return report


def joint_limit_counts(data, step, values):
    prefixes = ("", "replicate_", "zero_anchor_", "replicate_zero_anchor_")
    common = torch.ones_like(data["valid"][:, :, 0])
    for prefix in prefixes:
        active = data[prefix + "valid"][:, :, :step] & ~data[prefix + "drop"][:, :, :step]
        common &= active.all(dim=-1)
    lo = data["command_limit_lo"][:, None]
    hi = data["command_limit_hi"][:, None]
    for index, prefix in enumerate(prefixes):
        command = data[prefix + "next_command"][:, :, step - 1]
        at_limit = ((command - lo).abs() <= JOINT_LIMIT_TOLERANCE_RAD) | (
            (command - hi).abs() <= JOINT_LIMIT_TOLERANCE_RAD)
        values[index // 2] += int(at_limit[common].sum())
    values[2] += 42 * int(common.sum())


def replayed_impulse_totals(batch, indexes):
    expected = (len(indexes), 2, 20, 6, 3)
    fields = ("contact_angular_impulse", "replicate_contact_angular_impulse")
    if any(key not in batch for key in fields):
        raise ValueError("Paired impulse scoring requires both measured executions")
    first, repeat = (batch[key][indexes] for key in fields)
    if any(value.shape != expected or not torch.isfinite(value).all() for value in (first, repeat)):
        raise ValueError("Paired impulse labels must be finite six-region, 20-step sequences")
    alive = ((batch["valid"][indexes] & ~batch["drop"][indexes])
             & (batch["replicate_valid"][indexes] & ~batch["replicate_drop"][indexes])).cumprod(-1).bool()
    first_change = (first[:, 0] - first[:, 1]).flatten(-2)[alive.all(1)]
    repeat_change = (repeat[:, 0] - repeat[:, 1]).flatten(-2)[alive.all(1)]
    supported = (first_change.norm(dim=-1) > 1e-12) & (repeat_change.norm(dim=-1) > 1e-12)
    measured = first[alive]
    replayed = repeat[alive]
    return {
        "held_control_ticks": int(alive.sum()),
        "nonzero_impulse_ticks": int((measured.abs().sum(dim=(-1, -2)) > 0).sum()),
        "impulse_l1": float(.5 * (measured.abs().sum() + replayed.abs().sum())),
        "replay_difference_l1": float((measured - replayed).abs().sum()),
        "nonzero_arm_difference_ticks": int(supported.sum()),
        "arm_difference_cosine_sum": float(torch.nn.functional.cosine_similarity(
            first_change[supported], repeat_change[supported], dim=-1, eps=1e-12).sum()),
    }


def score_paired_ages(directory, threshold):
    """Compare coverage on the grasps and normalized waveforms present at both ages."""
    panels = {}
    for path in sorted(directory.glob("forks_*.pt")):
        late = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        seed = late["meta"]["seed"]
        early, marker = load_committed_sustained_pair(path, late)
        rolls = (early["meta"], late["meta"])
        ages = (marker["earlier_age"], marker["later_age"])
        early_batch, late_batch = early["batch"], late["batch"]
        rows = matched_sustained_command_indices(early_batch, late_batch)
        if len(rows[0]) != marker["matched_sustained_command_pairs"]:
            raise ValueError(f"Paired sustained command count differs from the commit marker for {path}")
        panel = panels.setdefault(ages, {"seeds": [], "command_pairs": 0, "groups": {}, "attempts_by_seed": [],
                                         "start_contacts": {"earlier": {}, "later": {}}, "impulse_totals": {}})
        panel["seeds"].append(seed)
        panel["command_pairs"] += len(rows[0])
        panel["attempts_by_seed"].append({
            "seed": seed, "matched_command_pairs": len(rows[0]),
            **{name: {key: meta.get(key) for key in ("distinct_envs", "distinct_accepted_starts",
                                                     "attempted", "accepted")}
               for name, meta in zip(("earlier", "later"), rolls, strict=True)},
        })
        if not rows[0]:
            continue
        for name, batch, indexes in zip(("earlier", "later"), (early_batch, late_batch), rows, strict=True):
            starts = rotation(batch["state"][indexes])[:, None, None]
            goals = batch["physical_goal"][indexes, None, None]
            stats = replay_stats(starts, goals, *(batch[key][indexes] for key in
                                 ("target", "replicate_target", "valid", "replicate_valid", "drop", "replicate_drop")))
            flat = {key: value.flatten() for key, value in stats.items() if key != "peak"}
            flat["peak"] = {axis: value.flatten() for axis, value in stats["peak"].items()}
            grasp_ids = [(seed, lane) for lane in batch["snapshot_stream"][indexes].tolist()]
            record_group(panel["groups"], name, flat, [key for key in grasp_ids for _ in range(2)], threshold)
            if "start_contact" in batch:
                contacts = panel["start_contacts"][name]
                for key, labels in zip(grasp_ids, batch["start_contact"][indexes].tolist(), strict=True):
                    if len(labels) != 6 or contacts.setdefault(key, labels) != labels:
                        raise ValueError(f"Inconsistent measured contact for grasp {key} in {path}")
            if "contact_angular_impulse" in batch or "replicate_contact_angular_impulse" in batch:
                impulse = panel["impulse_totals"].setdefault(name, {})
                for key, value in replayed_impulse_totals(batch, indexes).items():
                    impulse[key] = impulse.get(key, 0) + value
    if not panels:
        raise ValueError(f"No committed paired sustained archives found in {directory}")
    results = {}
    for (early_age, late_age), panel in sorted(panels.items()):
        groups = panel["groups"]
        gains = {}
        count = 0
        if groups:
            before, after = groups["earlier"], groups["later"]
            ids = sorted(before["starts"])
            if before["starts"] != after["starts"]:
                raise ValueError("Paired coverage denominators differ between ages")
            count = len(ids)
            endpoints = {"projection": (before["held_y_positive_starts"], after["held_y_positive_starts"])}
            endpoints.update({f"cone_{angle}": (before["held_y_cones"][angle]["starts"],
                                               after["held_y_cones"][angle]["starts"]) for angle in Y_CONES})
            for name, (old, new) in endpoints.items():
                gains[name] = interval([100. * (int(key in new) - int(key in old)) for key in ids],
                                       [seed for seed, _ in ids])
        earlier_contact, later_contact = (panel["start_contacts"][name] for name in ("earlier", "later"))
        contact_grasps = sorted(earlier_contact.keys() & later_contact.keys())
        contact_report = {"paired_grasps": len(contact_grasps), "by_region": {}}
        if contact_grasps:
            earlier, later = (torch.tensor([source[key] for key in contact_grasps], dtype=torch.bool)
                              for source in (earlier_contact, later_contact))
            regions = ("thumb", "index", "middle", "ring", "little", "palm")
            contact_indicators = [(name, earlier[:, i], later[:, i]) for i, name in enumerate(regions)]
            contact_indicators.append(("thumb_and_another_finger", earlier[:, 0] & earlier[:, 1:5].any(1),
                                      later[:, 0] & later[:, 1:5].any(1)))
            for name, old, new in contact_indicators:
                contact_report["by_region"][name] = {
                    "earlier_count": int(old.sum()), "later_count": int(new.sum()),
                    "later_minus_earlier_pp": interval((100. * (new.float() - old.float())).tolist(),
                                                      [seed for seed, _ in contact_grasps]),
                }
        impulses = {}
        for name, totals in panel["impulse_totals"].items():
            magnitude = totals.pop("impulse_l1")
            difference = totals.pop("replay_difference_l1")
            cosine_sum = totals.pop("arm_difference_cosine_sum")
            supported = totals["nonzero_arm_difference_ticks"]
            impulses[name] = {**totals, "normalized_replay_l1_difference": difference / magnitude if magnitude else None,
                              "arm_difference_mean_cosine": cosine_sum / supported if supported else None}
        results[f"{early_age}_to_{late_age}"] = {
            "seeds": panel["seeds"], "matched_command_pairs": panel["command_pairs"], "paired_grasps": count,
            "attempts_by_seed": panel["attempts_by_seed"], "paired_start_contact": contact_report,
            "paired_contact_impulse": impulses,
            "held_positive_y_coverage_gain_pp": gains, "groups": {name: compact(group) for name, group in groups.items()},
        }
    return {"threshold_deg": threshold, "age_comparisons": results}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--threshold-deg", type=float, default=10.)
    cli.add_argument("--paired-ages", action="store_true",
                     help="Compare identical zero-centered waveform pairs from a shared earlier and later roll-in.")
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    if not 0. < args.threshold_deg < 180.:
        cli.error("The threshold must be between 0 and 180 degrees")
    torch.set_num_threads(2)
    if args.paired_ages:
        report = score_paired_ages(args.path, args.threshold_deg)
    else:
        report = score(args.path, args.threshold_deg)
        if len(report["ages"]) > 1:
            report["by_age"] = {age: score(args.path, args.threshold_deg, age) for age in report["ages"]}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
