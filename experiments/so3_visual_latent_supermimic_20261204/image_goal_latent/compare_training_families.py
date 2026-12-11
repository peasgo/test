"""Compare the strongest post-BPTT checkpoint from each family against its sensory initializations."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from compare_policies import compare_trials, digest, evaluate, heldout_controls


def rank(report):
    return (report["hits"]/report["episodes"],-report["drops_before_hit"]/report["episodes"],
            report["own_minus_wrong_hit_pp"]["mean"],report["own_minus_wrong_best_deg"]["mean"])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family",action="append",nargs=3,metavar=("SELECTION","TRAINING_DIR","INITIAL_POLICY"),required=True)
    ap.add_argument("--initial-controls",type=Path,nargs="+",required=True)
    ap.add_argument("--baseline",type=Path,required=True)
    ap.add_argument("--older-control",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    for name in ("validation-seeds","test-seeds"):
        ap.add_argument("--"+name,type=int,nargs="+",required=True)
    ap.add_argument("--envs",type=int,default=96)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    aliases=args.out/"finalists"
    aliases.mkdir(exist_ok=True)
    candidates=[]
    controls={}
    family_paths={}
    manifest={}
    taken={digest(args.baseline)}
    def nominate(label,policy):
        sha=digest(policy)
        if sha in taken:
            return
        taken.add(sha)
        path=aliases/(label+".ts")
        if path.is_symlink():
            if path.resolve()!=policy.resolve():
                raise ValueError(f"Candidate changed at {path}")
        else:
            path.symlink_to(policy.resolve())
        candidates.append(path)
    for fields in args.family:
        selection,folder,initial=map(Path,fields)
        earlier=json.loads(selection.read_text())
        rows=[rep for rep in earlier["validation"].values() if Path(rep["policy"]).parent.resolve()==folder.resolve()
              and Path(rep["policy"]).stem.startswith("policy_")]
        if not rows:
            raise ValueError(f"No validated post-training checkpoint under {folder}")
        winner=max(rows,key=rank)
        policy=Path(winner["policy"])
        label=folder.name+"_"+policy.stem
        if digest(policy)!=winner["policy_sha256"]:
            raise ValueError(f"Policy changed after development selection at {policy}")
        nominate(label,policy)
        family_paths[digest(policy)]=policy
        controls[digest(policy)]=initial
        manifest[label]=dict(checkpoint=str(policy.resolve()),sha256=digest(policy),initial=str(initial.resolve()),
                             family_selection=str(selection.resolve()),development_hits=winner["hits"],
                             development_episodes=winner["episodes"])
    for initial in args.initial_controls+[args.older_control]:
        nominate(initial.parent.name+"_"+initial.stem,initial)
    (args.out/"family_nominations.json").write_text(json.dumps(manifest,indent=2)+"\n")
    command=[sys.executable,str(Path(__file__).with_name("compare_policies.py")),"--candidates",*map(str,candidates),
             "--baseline",str(args.baseline),"--control-selection","--validation-only","--envs",str(args.envs),
             "--out",str(args.out),"--validation-seeds",*map(str,args.validation_seeds),
             "--test-seeds",*map(str,args.test_seeds)]
    subprocess.run(command,check=True)
    selection=args.out/"selection.json"
    decision=json.loads(selection.read_text())
    trained=max((v for v in decision["validation"].values() if v["policy_sha256"] in family_paths),key=rank)
    trained_path=family_paths[trained["policy_sha256"]]
    initial=controls[trained["policy_sha256"]]
    ctrl=args.out/"controls"
    heldout_controls(selection,args.baseline,ctrl,args.out,args.envs,initial_policy=initial)
    overall=json.loads((args.out/"report.json").read_text())
    dirs={"trained":args.out/"trained","held_first_frame":args.out/"held_first_frame","zero":ctrl/"zero"}
    dirs["baseline"]=dirs["trained"] if digest(args.baseline)==decision["selected_sha256"] else ctrl/"baseline"
    dirs["initial_policy"]=next((dirs[k] for k in ("trained","baseline")
                                 if overall["heldout"][k]["policy_sha256"]==digest(initial)),ctrl/"initial_policy")
    def compare_policy(path,folder_name):
        for key in ("trained","baseline","initial_policy"):
            if digest(path)==overall["heldout"][key]["policy_sha256"]:
                return dirs[key],overall["heldout"][key]
        folder=ctrl/folder_name
        return folder,evaluate(folder,path,args.test_seeds,args.envs)
    final,post=compare_policy(trained_path,"post_bptt")
    older,old=compare_policy(args.older_control,"older_visual")
    summary=dict(overall=str(Path(decision["selected"]).resolve()),post_bptt=str(trained_path.resolve()),
                 initial=str(initial.resolve()),post_report=post,older_visual_report=old,
                 post_vs_own_initial=compare_trials(final,dirs["initial_policy"]),
                 post_vs_previous=compare_trials(final,dirs["baseline"]),
                 post_vs_overall=compare_trials(final,dirs["trained"]),
                 overall_vs_older_visual=compare_trials(dirs["trained"],older))
    (args.out/"post_bptt_comparisons.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
