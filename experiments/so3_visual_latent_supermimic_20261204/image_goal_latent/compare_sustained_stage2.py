"""Compare two Stage 2 rankings on the same physical grasp and action panel."""

import argparse
import hashlib
import json
from pathlib import Path

from score_sustained_exploration import AXES
from score_sustained_stage2 import RANKING_STEPS, STEPS
from score_y_positive_candidates import interval


def grasp_rows(report):
    keyed = {}
    for row in report["per_grasp_ranking"]:
        key = (row["seed"], row["lane"], row["rollin_age"])
        if key in keyed:
            raise ValueError(f"Repeated grasp in ranking report: {key}")
        keyed[key] = row
    return keyed


def compare(before, after):
    for field in ("held_seeds", "held_empty_seeds", "pairs"):
        if before[field] != after[field]:
            raise ValueError(f"Comparison uses different held panels: {field}")
    old, new = map(grasp_rows, (before, after))
    if not old or old.keys() != new.keys():
        raise ValueError("Both reports need the same nonempty grasp roster")
    matched = [(old[key], new[key]) for key in sorted(old)]
    ranking = {}
    for n in RANKING_STEPS:
        suffix = "" if n == max(RANKING_STEPS) else f"_{n}"
        for old_row, new_row in matched:
            if (old_row["goal_axis"] != new_row["goal_axis"]
                    or old_row["physical_gain_deg" + suffix] != new_row["physical_gain_deg" + suffix]):
                raise ValueError(f"Physical ranking reference changed for seed {old_row['seed']}, lane {old_row['lane']}")
        ranking[str(n)] = {}
        for axis in ("all", *AXES):
            rows = [pair for pair in matched if axis == "all" or pair[0]["goal_axis"] == axis]
            seeds = [row["seed"] for row, _ in rows]
            rankers = {}
            for name in ("true", "image", "observed_true"):
                name_field = name + "_gain_deg" + suffix
                deltas = [new_row[name_field] - old_row[name_field] for old_row, new_row in rows]
                rankers[name] = {
                    "after_minus_before": interval(deltas, seeds),
                    "physical_minus_after": interval(
                        [new_row["physical_gain_deg" + suffix] - new_row[name_field] for _, new_row in rows], seeds),
                    "improved": sum(delta > 0. for delta in deltas),
                    "worsened": sum(delta < 0. for delta in deltas),
                }
            ranking[str(n)][axis] = rankers
    directions = {}
    for n in STEPS:
        before_rotation = before["model_response"][str(n)]["rotation"]
        after_rotation = after["model_response"][str(n)]["rotation"]
        directions[str(n)] = {}
        for branch in ("blind", "observed"):
            old_axes = before_rotation[branch]["axis_direction"]
            new_axes = after_rotation[branch]["axis_direction"]
            directions[str(n)][branch] = {}
            for axis in AXES:
                support = old_axes[axis]["support"]
                if support != new_axes[axis]["support"]:
                    raise ValueError(f"Physical direction support changed at {n}, {branch}, {axis}")
                old_correct, new_correct = old_axes[axis]["correct"], new_axes[axis]["correct"]
                directions[str(n)][branch][axis] = {
                    "support": support, "before_correct": old_correct, "after_correct": new_correct,
                    "change_pp": 100. * (new_correct - old_correct) / support if support else None,
                }
    return {
        "held_seeds": before["held_seeds"], "pairs": before["pairs"], "matched_grasps": len(matched),
        "ranking_gain_deg": ranking, "direction_counts": directions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    inputs = {name: getattr(args, name).read_bytes() for name in ("before", "after")}
    reports = {name: json.loads(data) for name, data in inputs.items()}
    result = compare(reports["before"], reports["after"])
    result["reports"] = {
        name: {"path": str(getattr(args, name)), "report_sha256": hashlib.sha256(data).hexdigest(),
               "model_sha256": reports[name]["model_sha256"]}
        for name, data in inputs.items()
    }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
