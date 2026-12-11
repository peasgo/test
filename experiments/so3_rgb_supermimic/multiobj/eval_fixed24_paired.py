"""Compare a fixed24 checkpoint on identical physical starts with three goal/action inputs."""
import argparse
import json
from pathlib import Path

import torch

from eval_multiobj_supermimic import evaluate_checkpoint


def save(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ckpt", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--worlds", type=int, default=96)
    cli.add_argument("--seconds", type=float, default=8.)
    cli.add_argument("--min-goal-deg", type=float, default=25.)
    cli.add_argument("--max-goal-deg", type=float, default=150.)
    cli.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    args = cli.parse_args()
    if args.worlds < 24 or args.worlds % 24:
        cli.error("Use a positive multiple of the 24 fixed objects.")
    if args.device.startswith("cuda") and torch.cuda.device_count() != 1:
        cli.error("Expose a single GPU.")
    args.out.mkdir(parents=True, exist_ok=True)
    modes = [("correct", "policy", "correct"), ("opposite", "policy", "opposite"), ("zero", "zero", "correct")]
    for name, action, goal in modes:
        report = evaluate_checkpoint(args.ckpt, split="train", worlds=args.worlds, seconds=args.seconds,
                                     min_goal_deg=args.min_goal_deg, max_goal_deg=args.max_goal_deg,
                                     full_so3_prob=0., seed=args.seed, device=args.device,
                                     skip_admit=True, action_mode=action, goal_input=goal,
                                     out_dir=args.out / (name + "_env"))
        save(args.out / (name + ".json"), report)
        print(name, report["first_goal"]["all"], flush=True)
    summarize(args.out)


def summarize(out):
    """Compare only trials whose recorded physical and camera inputs match across all three arms."""
    modes = ("correct", "opposite", "zero")
    reports = {mode: json.loads((out / (mode + ".json")).read_text()) for mode in modes}
    for key in ("ckpt", "seed", "worlds", "seconds", "min_goal_deg", "max_goal_deg", "hit_hold_steps", "hit_threshold_deg"):
        if len({r[key] for r in reports.values()}) != 1:
            raise ValueError("Mixed evaluation protocols at " + key)
    records = {m: r["first_goal"]["worlds"] for m, r in reports.items()}
    first = reports["correct"]
    count = first["worlds"]
    accepted, rejected = [], []
    for i in range(count):
        signatures = {tuple((k, v) for k, v in sorted(rows[i].items())
                            if k in ("world", "object", "initial_deg") or "sha256" in k)
                      for rows in records.values()}
        (accepted if len(signatures) == 1 else rejected).append(i)
    if not accepted:
        raise ValueError("No verifiably matched starts")
    summary, pairs = {}, {}
    for mode, rows in records.items():
        group = [rows[i] for i in accepted]
        summary[mode] = {"trials": len(group), "hits": sum(r["outcome"] == "hit" for r in group),
                         "drops": sum(r["outcome"] == "drop" for r in group),
                         "mean_final_deg": sum(r["final_deg"] for r in group) / len(group),
                         "mean_progress_deg": sum(r["initial_deg"] - r["final_deg"] for r in group) / len(group)}
        if mode != "correct":
            diff = [(records["correct"][i], rows[i]) for i in accepted]
            pairs[mode] = {"correct_only_hits": sum(x["outcome"] == "hit" and y["outcome"] != "hit" for x,y in diff),
                           "control_only_hits": sum(x["outcome"] != "hit" and y["outcome"] == "hit" for x,y in diff),
                           "mean_final_deg_advantage": sum(y["final_deg"] - x["final_deg"] for x,y in diff) / len(diff)}
    save(out / "paired.json", {"checkpoint": first["ckpt"], "seed": first["seed"], "seconds": first["seconds"],
                               "worlds_attempted": count, "matched_worlds": accepted, "mismatched_worlds": rejected,
                               "summaries": summary, "paired": pairs})



if __name__ == "__main__":
    main()
