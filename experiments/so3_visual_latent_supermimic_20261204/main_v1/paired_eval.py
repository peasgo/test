import argparse
import json
from pathlib import Path
import random
from statistics import mean


def read_trials(path):
    rows = json.loads((path / "trials.json").read_text())
    identifiers = {row["environment"] for row in rows}
    if not rows or identifiers != set(range(len(rows))) or any(row["outcome"] not in (1, 2, 3) for row in rows):
        raise ValueError(f"Invalid episode coverage in {path}")
    return sorted(rows, key=lambda row: row["environment"])


def vector_delta(left, right):
    return max(abs(a - b) for a, b in zip(left, right, strict=True))


def percent_interval(samples):
    samples.sort()
    return [samples[int((len(samples) - 1) * fraction)] for fraction in (0.025, 0.975)]


def compare(reference_groups, alternative_groups):
    paired = []
    for reference, alternative in zip(reference_groups, alternative_groups, strict=True):
        group = []
        for left, right in zip(reference, alternative, strict=True):
            if (left["environment"] != right["environment"] or vector_delta(left["goal"], right["goal"]) > 1e-4
                    or vector_delta(left["initial_state"], right["initial_state"]) > 1e-4):
                raise ValueError(f"Start or goal mismatch in environment {left['environment']}")
            hit_difference = int(left["outcome"] == 1) - int(right["outcome"] == 1)
            drop_difference = int(left["outcome"] == 2) - int(right["outcome"] == 2)
            progress_difference = right["best_angle_deg"] - left["best_angle_deg"]
            group.append((100 * hit_difference, 100 * drop_difference, progress_difference))
        paired.append(group)
    rng = random.Random(20261204)
    bootstraps = [[], [], []]
    for _ in range(2500):
        sample = [row for group in paired for row in rng.choices(group, k=len(group))]
        for values, metric in zip(zip(*sample), bootstraps):
            metric.append(mean(values))
    measurements = zip(*(row for group in paired for row in group))
    return {f"trained_minus_{metric}": {"estimate": mean(values), "ci95": percent_interval(interval)}
            for metric, values, interval in zip(("hit_pp", "drop_pp", "best_progress_deg"), measurements, bootstraps)}


def aggregate(groups):
    rows = [row for group in groups for row in group]
    return dict(episodes=len(rows), hits=sum(row["outcome"] == 1 for row in rows),
                drops=sum(row["outcome"] == 2 for row in rows), timeouts=sum(row["outcome"] == 3 for row in rows),
                mean_best_progress_deg=mean(row["initial_angle_deg"] - row["best_angle_deg"] for row in rows),
                mean_image_action_delta=mean(row["image_action_delta"] for row in rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()
    arms = {label: [read_trials(args.run / f"holdout_{seed}_{label}") for seed in args.seeds]
            for label in ("observed", "shuffled", "initial", "previous")}
    report = dict(
        seeds=args.seeds,
        metrics={label: aggregate(groups) for label, groups in arms.items()},
        paired_effects={label: compare(arms["observed"], arms[label]) for label in ("shuffled", "initial", "previous")},
        selected=json.loads((args.run / "selected.json").read_text()),
    )
    summary = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (args.run / "report.json").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
