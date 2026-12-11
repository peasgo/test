"""Collect paired nominal manipulation snapshots with public histories and offline contact labels."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import tempfile
import uuid

import numpy as np
import torch
import warp as wp

from audit_y_positive_candidates import HORIZON, candidates, coverage_panel, rotation, summarize
from collect_forks import (Interaction, branch_fingerprint, build_arg_parser, context_full,
                           continue_arm, matching_worlds, record)
from collect_public_snapshot import capture_simulator, frame_and_prop
from learning import unpack_image
from so3_task import axis_angle_quat
from task_adapter import apply_environment_profile, geodesic_error, quat_mul, relative_quat
from train import sample_goal_axes


def match_age_energy(early, late, early_center, late_center):
    result = ([], [])
    for left, right in zip(early, late, strict=True):
        if left[:2] != right[:2]:
            raise ValueError("Age variants must use the same candidate templates")
        first, second = left[2] - early_center, right[2] - late_center
        first_size, second_size = first.norm(dim=-1, keepdim=True), second.norm(dim=-1, keepdim=True)
        budget = torch.minimum(first_size, second_size)
        arm_early = (early_center + first * (budget / first_size.clamp_min(1e-12))).clamp(-1., 1.)
        arm_late = (late_center + second * (budget / second_size.clamp_min(1e-12))).clamp(-1., 1.)
        torch.testing.assert_close((arm_early - early_center).square().sum(-1),
                                   (arm_late - late_center).square().sum(-1), rtol=1e-5, atol=1e-6)
        result[0].append((*left[:2], arm_early))
        result[1].append((*right[:2], arm_late))
    return result


@torch.no_grad()
def collect(args, seed, policy, digest):
    ages = (args.early_age, 10) if args.pair_reset else (10,)
    dirs = [args.out / f"age_{age}" for age in ages]
    paths = [directory / f"seed_{seed}.pt" for directory in dirs]
    settings = {"seed": seed, "lanes": args.envs, "policy_sha256": digest, "amplitude": .28, "device": args.device,
                "horizon": HORIZON, "ages": list(ages), "goal": "fixed_reset_y_positive_25_55",
                "object": "cube_56p7", "nominal_dynamics": True}
    if all(path.exists() for path in paths):
        metadata = [torch.load(path, weights_only=True, mmap=True)["meta"] for path in paths]
        if all(m["settings"] == settings for m in metadata) and len({m["pair_id"] for m in metadata}) == 1:
            print(f"seed {seed} already collected", flush=True)
            return
        raise ValueError(f"Existing shards differ at {paths}")
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    cfg = build_arg_parser().parse_args([])
    apply_environment_profile(cfg, argparse.Namespace(object_name="cube_56p7", nominal_dynamics=True))
    cfg.envs, cfg.seed, cfg.img_height, cfg.img_width, cfg.episode_seconds = args.envs, seed, 96, 128, 6.
    cfg.pulse_steps, cfg.center_recovery = 4, False
    cfg.contact_conditioned = True
    cfg.record_branch_contacts = False
    cfg.record_branch_observations = False
    cfg.record_branch_commands = True
    with ExitStack() as scope:
        if args.device != "cpu":
            scope.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream(args.device))))
        scratch = scope.enter_context(tempfile.TemporaryDirectory(prefix="sim-", dir=args.out))
        sim = Interaction(cfg, Path(scratch), scope, policy, None, device=args.device)
        initial = sim.initial_q.clone()
        rng = torch.Generator(device=sim.device).manual_seed(seed + 4105)
        axis = torch.nn.functional.normalize(sample_goal_axes(cfg.envs, sim.device, rng, ("y+", 1.)), dim=-1)
        angle = (25. + 30. * torch.rand(cfg.envs, device=sim.device, generator=rng)).deg2rad()
        target = quat_mul(axis_angle_quat(axis, angle), initial)
        goal_image = sim.render_goal(sim.env_slots, target)
        goal_feature = policy.encode_goal(unpack_image(goal_image))
        goal = relative_quat(initial, target).cpu()
        live = torch.ones(cfg.envs, dtype=torch.bool, device=sim.device)
        frames, props, states = [], [], {}
        contact_trace, angle_trace = [], []

        def fingerprint():
            frame, prop = frame_and_prop(sim)
            fingerprint_values = branch_fingerprint(sim.env, sim.layout, sim.objects, context_full(sim.env)[0])
            return dict(fingerprint_values, image=frame.flatten(1).cpu(), public_prop=prop.cpu())

        for tick in range(ages[-1] + 1):
            frame, prop = frame_and_prop(sim)
            frames.append(frame.cpu())
            props.append(prop.cpu())
            center, hidden = policy.step(unpack_image(frame), prop, goal_feature, sim.hidden)
            if args.onset_only or (args.pair_reset and args.early_age > 0):
                contact_trace.append((sim.contacts.read().any(-1) & live).cpu())
            if args.onset_only:
                raw = record.read_state(sim.env, sim.layout)
                angle_trace.append(geodesic_error(raw[:, 66:70], target).rad2deg().cpu())
            elif tick in ages:
                reference = fingerprint()
                contact = sim.contacts.read().cpu().clone()
                geometry = sim.contacts.geometry(sim.layout).cpu().clone()
                states[tick] = {
                    "reference": reference, "restore": capture_simulator(sim), "center": center, "hidden": hidden,
                    "previous": sim.previous.clone(), "live": live.clone(),
                    "history_image": torch.stack(frames, dim=1), "history_prop": torch.stack(props, dim=1),
                    "contact": contact, "geometry": geometry,
                }
            if tick < ages[-1]:
                _, _, done, _ = sim.vec.step(center)
                live &= ~done.flatten().bool()
                sim.hidden, sim.previous = hidden, center
        if args.onset_only:
            contacts, error = torch.stack(contact_trace, 1), torch.stack(angle_trace, 1)
            row = {"seed": seed, "contacts_by_tick": contacts.sum(0).tolist(),
                   "two_ticks_contact_by_start": (contacts[:, 1:] & contacts[:, :-1]).sum(0).tolist(),
                   "goal_error_deg_by_tick": error.mean(0).tolist(),
                   "lanes": cfg.envs}
            (args.out / f"onset_{seed}.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
            return

        def run(at, sequence=None):
            at["restore"]()
            sim.hidden = at["hidden"].clone()
            sim.previous = at["previous"].clone()
            matched, changes = matching_worlds(at["reference"], fingerprint())
            center = at["center"]
            readout = continue_arm(cfg, sim, policy, goal_feature, initial, at["live"], center, center, HORIZON,
                                   action_sequence=sequence,
                                   pulse_command=(lambda feedback, tick: feedback) if sequence is None else None)
            if sequence is not None:
                torch.testing.assert_close(readout["action"], sequence.cpu(), atol=0., rtol=0.)
            return dict(readout, matched=matched), {k: v for k, v in changes.items() if v}

        baseline = [run(states[age]) for age in ages]
        centers = [recorded[0]["action"].to(sim.device) for recorded in baseline]
        libraries = [candidates(center, seed, .28, thumb_exchange=True) for center in centers]
        if args.pair_reset:
            libraries = match_age_energy(*libraries, *centers)
        pair_id = uuid.uuid4().hex
        for age, path, library, original in zip(ages, paths, libraries, baseline, strict=True):
            at = states[age]
            rows = []
            for family, variant, sequence in library:
                first, first_changes = original if family == "original" else run(at, sequence)
                repeated, repeat_changes = run(at, sequence)
                rows.append({"family": family, "variant": variant, "first": first, "repeat": repeated,
                             "first_fingerprint_mismatch": first_changes, "repeat_fingerprint_mismatch": repeat_changes})
            contacts = at["contact"].any(-1)
            data = {"meta": {"settings": settings, "seed": seed, "age": age, "pair_id": pair_id},
                    "eligible": at["live"].cpu(), "contact_start": contacts,
                    "goal": goal, "goal_image": goal_image.cpu(), "initial_latent": at["hidden"].cpu(),
                    "history_image": at["history_image"], "history_prop": at["history_prop"],
                    "root_contact": at["contact"], "root_geometry": at["geometry"], "runs": rows}
            if args.pair_reset and args.early_age > 0 and age == args.early_age:
                data["sustained_contact_start"] = contact_trace[age] & contact_trace[age + 1]
            temp = path.with_suffix(".tmp")
            torch.save(data, temp)
            temp.replace(path)
            print(f"seed {seed} age={age} alive={int(at['live'].sum())}/{cfg.envs} contacts={int(contacts.sum())}",
                  flush=True)


def summarize_ages(root, early_age=0):
    from score_y_positive_candidates import interval

    seeds, ratios, early_stable_contact = [], [], []
    age_data = {age: {key: [] for key in ("contact", "contact_groups", "hit", "gain", "drop", "start_error")}
                for age in (early_age, 10)}
    for first in sorted((root / f"age_{early_age}").glob("seed_*.pt")):
        early, late = [torch.load(path, weights_only=True, mmap=True) for path in
                       (first, root / "age_10" / first.name)]
        if (early["meta"]["pair_id"] != late["meta"]["pair_id"]
                or not torch.equal(early["goal"], late["goal"])
                or not torch.equal(early["goal_image"], late["goal_image"])):
            raise ValueError("Age scores require two snapshots from the same episode and goal")
        pair = [coverage_panel(bundle, .5) for bundle in (early, late)]
        matched = torch.stack([entry[1] for group, _, _ in pair for entry in group]).all(0)
        for (age, summaries), bundle, (group, hits, informative) in zip(age_data.items(), (early, late), pair):
            gain = torch.stack([torch.minimum(p["gain_deg"], r["gain_deg"]).masked_fill(~valid, -torch.inf)
                                for _, valid, p, r in group]).amax(0)
            initial_error = geodesic_error(rotation(bundle["runs"][0]["first"]["state"]), bundle["goal"]).rad2deg()
            drops = torch.stack([(p["dropped"] | r["dropped"]).float() for _, _, p, r in group]).mean(0)
            hit = hits.any(0)
            summaries["contact"].extend(bundle["contact_start"].tolist())
            summaries["contact_groups"].extend(bundle["root_contact"].tolist())
            summaries["hit"].extend(hit.tolist())
            summaries["gain"].extend(gain.masked_fill(~gain.isfinite(), 0.).tolist())
            summaries["drop"].extend(drops.tolist())
            summaries["start_error"].extend(initial_error.tolist())
        ratios.extend(matched.tolist())
        if "sustained_contact_start" in early:
            early_stable_contact.extend(early["sustained_contact_start"].tolist())
        seeds.extend([early["meta"]["seed"]] * len(matched))
    all_matched = np.array(ratios, dtype=bool)
    seed_array = np.array(seeds)
    both_contact = all_matched & np.array(age_data[early_age]["contact"]) & np.array(age_data[10]["contact"])
    report = {"attempted_pairs": len(seeds), "matched_pairs": int(all_matched.sum()), "both_contact": int(both_contact.sum()),
              "ages": {}, "early_minus_late": {}}
    for age, data in age_data.items():
        report["ages"][age] = {"contact_starts": sum(data["contact"]), "covered": sum(data["hit"]),
                               "best_gain_deg": interval(data["gain"], seeds),
                               "start_error_deg": interval(data["start_error"], seeds),
                               "drop_candidate_fraction": interval(data["drop"], seeds)}
    cohorts = [("all_matched", all_matched), ("both_contact", both_contact)]
    if early_stable_contact:
        cohorts.append(("both_contact_early_sustained", both_contact & np.array(early_stable_contact, dtype=bool)))
    for name, mask in cohorts:
        diff_gain = np.array(age_data[early_age]["gain"]) - age_data[10]["gain"]
        diff_hits = np.array(age_data[early_age]["hit"], dtype=float) - age_data[10]["hit"]
        diff_start = np.array(age_data[10]["start_error"]) - age_data[early_age]["start_error"]
        report["early_minus_late"][name] = {"best_gain_deg": interval(diff_gain[mask], seed_array[mask]),
                                             "coverage_pp": interval(100. * diff_hits[mask], seed_array[mask]),
                                             "late_start_error_increase_deg": interval(diff_start[mask], seed_array[mask]),
                                             "only_early": int((diff_hits[mask] > 0).sum()),
                                             "only_late": int((diff_hits[mask] < 0).sum())}
        if early_age:
            report["early_minus_late"][name].update(
                attempted_pairs=int(mask.sum()),
                early_covered=int(np.array(age_data[early_age]["hit"])[mask].sum()),
                late_covered=int(np.array(age_data[10]["hit"])[mask].sum()),
                contact_group_counts={
                    age: np.array(data["contact_groups"])[mask].sum(axis=0).tolist()
                    for age, data in age_data.items()
                },
            )
    (root / "paired_age.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--pair-reset", action="store_true")
    parser.add_argument("--early-age", type=int, choices=(0, 1), default=0)
    parser.add_argument("--onset-only", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.envs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Need distinct seeds and a positive lane count")
    if args.early_age and not args.pair_reset:
        parser.error("An early age needs paired collection")
    if args.device != "cpu" and torch.cuda.device_count() != 1:
        parser.error("Expose exactly one designated GPU")
    wp.set_device(args.device)
    policy = torch.jit.load(str(args.policy), map_location=args.device).eval()
    digest = hashlib.sha256(args.policy.read_bytes()).hexdigest()
    for seed in args.seeds:
        collect(args, seed, policy, digest)
    if args.onset_only:
        return
    for age in ((args.early_age, 10) if args.pair_reset else (10,)):
        summarize(args.out / f"age_{age}", .5)
    if args.pair_reset:
        summarize_ages(args.out, args.early_age)


if __name__ == "__main__":
    main()
