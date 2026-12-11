"""Evaluate a selected visual checkpoint against the original policy, zero actions and held wrist frames."""
import argparse
from pathlib import Path

from compare_policies import heldout_controls


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("selection","baseline","controls","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--envs",type=int,default=96)
    p.add_argument("--initial-policy",type=Path)
    p.add_argument("--goal-range",type=float,nargs=2,default=(25.,55.),metavar=("MIN","MAX"))
    args=p.parse_args()
    if not 0<=args.goal_range[0]<args.goal_range[1]<=180:
        p.error("Goal range must lie within [0,180] degrees")
    heldout_controls(args.selection,args.baseline,args.controls,args.out,args.envs,args.goal_range,args.initial_policy)
