"""Select on validation and score the frozen visual policy against paired held-out controls."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def match_initial_conditions(a,b):
    """Apply the numerical and image checks independently to each pair of simulated grasps."""
    n=len(a["images"])
    if len(b["images"])!=n:
        raise ValueError("Paired rollouts have different numbers of starts")
    physical=np.ones(n,dtype=bool)
    for key in ("start","prop","goals","object","material"):
        left,right=np.asarray(a[key]),np.asarray(b[key])
        if key=="goals":
            left,right=np.moveaxis(left,1,0),np.moveaxis(right,1,0)
        if left.shape!=right.shape or left.shape[0]!=n:
            raise ValueError(f"Paired {key} shapes mismatch")
        equal=(left==right) if key in ("object","material") else np.isclose(left,right,atol=1e-5,rtol=0.)
        physical&=equal.reshape(n,-1).all(1)
    optical=np.asarray(a["images"])==np.asarray(b["images"])
    optical&=(np.asarray(a["goal_hash"])==np.asarray(b["goal_hash"])).all(0)
    return physical,optical


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(out, policy, seeds, envs, zero=False, hold_first_frame=False,goal_range=(25.,55.)):
    cached = out / "report.json"
    if cached.exists():
        report = json.loads(cached.read_text())
        if (report["policy_sha256"] != digest(policy) or report["seeds"] != seeds
                or report.get("attempted_pairs",report["pairs"]) != len(seeds)*envs or report["zero"] != zero
                or report.get("oracle_direction",False) or report.get("hold_first_frame",False)!=hold_first_frame
                or report.get("native_s9_pose_packets",False)
                or report.get("object_split","train")!="train"
                or report.get("object_name") is not None or report.get("nominal_dynamics", False)
                or report.get("goal_range_deg",[25.,55.]) != list(goal_range)):
            raise ValueError(f"Evaluation configuration mismatch at {out}")
        return report
    command = [sys.executable, "-B", str(Path(__file__).with_name("evaluate.py")), "--policy", str(policy),
               "--out", str(out), "--envs", str(envs),"--min-goal-deg",str(goal_range[0]),
               "--max-goal-deg",str(goal_range[1]),"--seeds", *map(str,seeds)]
    if zero:
        command.append("--zero")
    if hold_first_frame:
        command.append("--hold-first-frame")
    with out.with_suffix(".log").open("x") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.loads(cached.read_text())


def compare_trials(a, b):
    aa, bb = [json.loads((folder/"trials.json").read_text()) for folder in (a,b)]
    return compare_trial_rows(aa, bb)


def compare_trial_rows(aa, bb):
    def identity(row):
        return (row["seed"],row["env"],row["object"],row["material"],row["start_hash"],row["image_hash"],*row["goal_hashes"])
    by_start={identity(row):row for row in bb}
    aa=[row for row in aa if identity(row) in by_start]
    if not aa:
        raise ValueError("No matched physical and optical conditions across policies")
    bb=[by_start[identity(row)] for row in aa]
    seed=np.array([r["seed"] for r in aa])
    rng=np.random.default_rng(1104)
    result={"matched_pairs":len(aa)}
    for name, weight in [("own_hits",50.),("own_best",1.),("own_final",1.),("drops",50.)]:
        diffs=np.array([weight*(x[name]-y[name]) for x,y in zip(aa,bb)])
        boot=sum(rng.choice(diffs[seed==s],(5000,(seed==s).sum())).sum(1) for s in np.unique(seed))/len(aa)
        result[name]={"mean":float(diffs.mean()),"ci95":np.quantile(boot,[.025,.975]).tolist()}
    return result


def heldout_controls(selection,baseline,controls,out,envs,goal_range=(25.,55.),initial_policy=None):
    """Evaluate a fixed dev selection, including the live-versus-first-frame contrast."""
    decision=json.loads(selection.read_text())
    selected=Path(decision["selected"])
    seeds=decision["sealed_test_seeds"]
    if digest(selected)!=decision["selected_sha256"] or len(set(seeds))!=len(seeds):
        raise ValueError("Invalid frozen selection or repeated held-out seed")
    for dev in decision["validation"].values():
        if set(dev["seeds"]) & set(seeds):
            raise ValueError("Overlapping selection and evaluation seeds")
    out.mkdir(exist_ok=True,parents=True)
    controls.mkdir(exist_ok=True,parents=True)
    settings=[("trained",out/"trained",selected,False,False),
              ("held_first_frame",out/"held_first_frame",selected,False,True),
              ("baseline",controls/"baseline",baseline,False,False),("zero",controls/"zero",baseline,True,False)]
    if initial_policy is not None:
        settings.append(("initial_policy",controls/"initial_policy",initial_policy,False,False))
    reports={}
    folders={}
    for name,folder,policy,zero,hold in settings:
        if name in ("baseline","initial_policy") and digest(policy)==decision["selected_sha256"]:
            reports[name]=reports["trained"]
            folders[name]=folders["trained"]
            continue
        if name=="initial_policy" and digest(policy)==reports["baseline"]["policy_sha256"]:
            reports[name]=reports["baseline"]
            folders[name]=folders["baseline"]
            continue
        reports[name]=evaluate(folder,policy,seeds,envs,zero,hold,goal_range)
        folders[name]=folder
    pairs={name:compare_trials(folders["trained"],folders[name]) for name in folders if name!="trained"}
    result=dict(selection=str(selection.resolve()),selected=str(selected),selected_sha256=digest(selected),
                heldout=reports,paired_comparisons=pairs)
    tmp=out/"report.tmp"
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    tmp.replace(out/"report.json")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    pool=ap.add_mutually_exclusive_group(required=True)
    pool.add_argument("--train",type=Path)
    pool.add_argument("--candidates",type=Path,nargs="+")
    ap.add_argument("--validation-only", action="store_true")
    ap.add_argument("--heldout-controls",type=Path,
                    help="After selection, run matched baseline, zero-action and held-frame tests; store reusable controls here.")
    ap.add_argument("--baseline",type=Path,required=True)
    ap.add_argument("--initial-policy",type=Path,help="Additionally compare against this training run's own initialization on the sealed seeds.")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--envs",type=int,default=96)
    ap.add_argument("--validation-seed",type=int,default=99401)
    ap.add_argument("--validation-seeds",type=int,nargs="+")
    ap.add_argument("--control-selection", action="store_true",
                    help="Include the incumbent. Select by own-goal hit rate, then fewer pre-hit drops and visual gain.")
    ap.add_argument("--test-seeds",type=int,nargs="+",default=[99411,99412])
    args=ap.parse_args()
    if args.initial_policy and not args.heldout_controls:
        ap.error("The initialization comparison requires a held-out controls directory")
    validation_seeds=args.validation_seeds or [args.validation_seed]
    if set(validation_seeds) & set(args.test_seeds):
        ap.error("Validation and test seeds must be disjoint")
    candidates=args.candidates or sorted(args.train.glob("policy_[0-9]*.ts"))
    if not candidates:
        ap.error("No periodic checkpoints")
    if len({p.name for p in candidates})!=len(candidates):
        ap.error("Candidate filenames must be unique within the evaluation")
    if args.control_selection:
        candidates.append(args.baseline)
    def label(path):
        return "incumbent" if args.control_selection and path == args.baseline else path.name
    args.out.mkdir(exist_ok=True,parents=True)
    val={}
    for p in candidates:
        folder="val_incumbent" if label(p)=="incumbent" else f"val_{p.stem}"
        val[label(p)]=evaluate(args.out/folder,p,validation_seeds,args.envs)
        print("validation",label(p),val[label(p)]["hits"],val[label(p)]["own_minus_wrong_hit_pp"],flush=True)
    def score(p):
        r=val[label(p)]
        if args.control_selection:
            return (r["hits"]/r["episodes"], -r["drops_before_hit"]/r["episodes"],
                    r["own_minus_wrong_hit_pp"]["mean"], r["own_minus_wrong_best_deg"]["mean"])
        return (r["own_minus_wrong_hit_pp"]["mean"], r["hits"], r["own_minus_wrong_best_deg"]["mean"], -r["drops"])
    selected=max(candidates,key=score)
    criterion=(["own_hit_rate","negative_pre_hit_drop_rate","own_minus_wrong_hit_pp","own_minus_wrong_best_deg"]
               if args.control_selection else ["own_minus_wrong_hit_pp","hits","own_minus_wrong_best_deg","negative_drops"])
    decision={"criterion":criterion,
              "selected":str(selected.resolve()),"selected_sha256":digest(selected),"validation":val,
              "sealed_test_seeds":args.test_seeds}
    (args.out/"selection.json").write_text(json.dumps(decision,indent=2)+"\n")
    if args.validation_only:
        return
    if args.heldout_controls is not None:
        heldout_controls(args.out/"selection.json",args.baseline,args.heldout_controls,args.out,args.envs,initial_policy=args.initial_policy)
        return
    reports={}
    for label,policy,zero in [("trained",selected,False),("baseline",args.baseline,False),("zero",args.baseline,True)]:
        reports[label]=evaluate(args.out/label,policy,args.test_seeds,args.envs,zero)
        print("test",label,reports[label]["hits"],reports[label]["own_minus_wrong_hit_pp"],flush=True)
    comparisons={label:compare_trials(args.out/"trained",args.out/label) for label in ("baseline","zero")}
    (args.out/"report.json").write_text(json.dumps(dict(selection=decision,heldout=reports,paired_comparisons=comparisons),
                                                  indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
