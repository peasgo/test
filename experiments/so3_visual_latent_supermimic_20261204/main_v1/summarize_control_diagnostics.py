"""Summarize paired simulator trials saved by eval_control_diagnostics.py."""
import argparse
import json
from pathlib import Path

import numpy as np


def interval(values, seeds):
    if not len(values):
        return None
    rng = np.random.default_rng(6182)
    boot_sum = np.zeros(5000)
    for seed in np.unique(seeds):
        x = values[seeds == seed]
        boot_sum += rng.choice(x, (len(boot_sum), len(x))).sum(axis=1)
    return {"mean": float(np.mean(values)), "ci95": np.quantile(boot_sum / len(values), [0.025, 0.975]).tolist()}


def read(run, mode, seeds):
    rows = []
    for seed in seeds:
        with np.load(run / f"{mode}_{seed}.npz") as data:
            row = dict(data)
            row["seed"] = np.full(len(row["matched"]), seed)
            rows.append(row)
    return {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}


def rank(data):
    x = data
    null = x["plus_null"]
    assert np.array_equal(null, x["minus_null"])
    match = x["matched"]
    assert np.allclose(x["plus_goal"][match], x["minus_goal"][match], atol=1.e-5)
    assert np.allclose(x["plus_first_action"][match], x["minus_first_action"][match], atol=1.e-5)
    start = match & x["contact"] & x["plus_survived_prefix"] & x["minus_survived_prefix"]
    live = start & x["plus_live"] & x["minus_live"]
    eligible = live & ~null
    true = x["minus_sim_error"] - x["plus_sim_error"]
    pred = x["minus_model_error"] - x["plus_model_error"]
    if not np.isfinite(true[live]).all() or not np.isfinite(pred[live]).all():
        raise ValueError("Non-finite endpoint")
    abs_null = np.abs(true[live & null])
    assert np.array_equal(x["plus_action"][live & null], x["minus_action"][live & null])
    summary = dict(attempted=len(match), matched=int(match.sum()), exact_sim_and_policy_fields=int(x["exact_start"].sum()), contacted_and_survived_rollin=int(start.sum()),
                   nonnull_both_alive=int(eligible.sum()), nonnull_with_termination=int((start & ~null & ~live).sum()),
                   identical_actions_both_alive=len(abs_null),
                   identical_actions_max_gap_deg=float(abs_null.max()) if len(abs_null) else None,
                   identical_actions_p95_gap_deg=float(np.quantile(abs_null, 0.95)) if len(abs_null) else None,
                   median_abs_true_gap_deg=float(np.median(np.abs(true[eligible]))) if eligible.any() else None)
    for margin in (0.25, 0.5, 1.0, 2.0):
        valid = eligible & (np.abs(true) > margin)
        # A model tie earns chance credit.
        score = (np.sign(true[valid]) * np.sign(pred[valid]) + 1) / 2
        summary[f"margin_{margin}"] = {
            "n": int(valid.sum()), "correct": int((score == 1).sum()), "ties": int((score == 0.5).sum()),
            "accuracy": interval(score, x["seed"][valid])}
    gain = np.sign(pred[eligible]) * true[eligible] / 2
    summary["gain_over_random_choice_deg"] = interval(gain, x["seed"][eligible])
    summary["best_possible_gain_over_random_deg"] = interval(np.abs(true[eligible]) / 2, x["seed"][eligible])
    return summary


def goal(data):
    x = data
    ok = x["matched"] & x["plus_survived_prefix"] & x["minus_survived_prefix"]
    summary = {"attempted": len(ok), "matched": int(ok.sum())}
    if not ok.any():
        return summary
    for s in ("plus", "minus"):
        assert np.allclose(x[s + "_start_error"][ok], 30, atol=0.01)
        sign = 1 if s == "plus" else -1
        hit, drop = x[s + "_hit"][ok], x[s + "_drop"][ok]
        signed = x[s + "_signed"][ok]
        summary[s] = dict(hits=int(hit.sum()), non_timeout_terminations=int(drop.sum()),
                          timeouts=int((~hit & ~drop).sum()), final_signed_deg=float(signed.mean()),
                          final_goal_error_deg=float(x[s + "_final_error"][ok].mean()),
                          best_progress_deg=float((30 - x[s + "_best_error"][ok]).mean()),
                          correct_direction_over_1deg=int((signed * sign > 1).sum()))
    contrast = (x["plus_signed"] - x["minus_signed"]) / 2
    summary["half_signed_difference_deg"] = interval(contrast[ok], x["seed"][ok])
    summary["both_correct_direction_over_1deg"] = int((ok & (x["plus_signed"] > 1) & (x["minus_signed"] < -1)).sum())
    summary["both_hit"] = int((ok & x["plus_hit"] & x["minus_hit"]).sum())
    summary["mean_abs_first_action_difference"] = float(np.abs(x["plus_first_action"] - x["minus_first_action"])[ok].mean())
    summary["by_axis"] = {}
    for i, axis in enumerate("xyz"):
        keep = ok & (x["plus_axis"][:, i] == 1)
        summary["by_axis"][axis] = dict(n=int(keep.sum()), plus_hits=int(x["plus_hit"][keep].sum()),
                                        minus_hits=int(x["minus_hit"][keep].sum()),
                                        half_signed_difference_deg=interval(contrast[keep], x["seed"][keep]))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("seeds", nargs="+", type=int)
    args = parser.parse_args()
    report = {"seeds": args.seeds, "world_model_update": 1200, "goal_actor_update": 400,
              "primary_action_gap_deg": 0.5,
              "checkpoints": {"rank": "runs/single_gpu_main_v1/train/latest.pt + actor_01200.pt",
                              "goal": "runs/single_gpu_main_v1/train/actor_00400.pt"},
              "episode_seconds": 6,
              "rank_protocol": "128 worlds per seed; reset start or 4 zero-action steps with a shared observation, contact required, 4 repetitions of one locally perturbed Actor command; 1/8 identical-action controls",
              "goal_protocol": "each pair has the same reset and initial observation; final rotation is the SO(3) log projected on the assigned hand-base axis at first hit or episode end; hit below 0.25 rad for 2 steps", "four_step_perturbation_std": 0.18,
              "ci_method": "5000 paired-start bootstrap resamples stratified by seed",
              "controlled_goal": "hand-base X/Y/Z, equal allocation up to rounding; plus/minus 30 degrees"}
    for mode, fn in [("rank", rank), ("rank_rollin", rank), ("goal", goal)]:
        report[mode] = fn(read(args.run, mode, args.seeds))
        report[mode]["by_seed"] = {str(seed): fn(read(args.run, mode, [seed])) for seed in args.seeds}
    (args.run / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
