#!/usr/bin/env bash
set -euo pipefail

project="$(realpath "${1:?project directory required}")"
run="$(realpath -m "${2:?new run directory required}")"
gpu="${3:?one GPU UUID is required}"
previous="$(realpath "${4:?previous Actor checkpoint required}")"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
[[ "$gpu" =~ ^GPU-[0-9a-fA-F-]+$ ]]
test -s "$previous"
nvidia-smi --id="$gpu" --query-gpu=index --format=csv,noheader > /dev/null

mkdir -- "$run"
exec 9>"$script_dir/single_gpu.lock"
if ! flock -n 9; then
    printf 'Another run is already using the experiment lock\n' >&2
    exit 1
fi
trap 'status=$?; printf "%s\n" "$status" > "$run/exit_status"' EXIT
printf '%s\n' "$$" > "$run/pid"
printf '%s\n' "$gpu" > "$run/gpu_uuid"
export CUDA_VISIBLE_DEVICES="$gpu" PYTHONDONTWRITEBYTECODE=1
cd "$project"

train() {
    bash python_left_upstream_v8.sh -B "$script_dir/train_revo3.py" --project "$project" "$@"
}

train --out "$run/smoke" --envs 8 --batch 8 --warmup 12 --replay 24 \
    --model-warmup 0 --model-steps 1 --updates 2 --collect 2 > "$run/smoke.log" 2>&1
train --out "$run/train" --envs 64 --batch 64 --replay 256 --warmup 96 \
    --updates 1200 --model-warmup 120 --model-steps 3 --collect 4 --checkpoint-every 400 \
    --behavior-anchor-weight 2.0 --log-every 40 > "$run/train.log" 2>&1

evaluate() {
    local label="$1" actor="$2" seed="$3" envs="$4" images="$5"
    train --out "$run/$label" --envs "$envs" --seed "$seed" \
        --evaluate "$actor" --vision-input "$images" > "$run/$label.log" 2>&1
}

for update in 00400 00800 01200; do
    evaluate "select_$update" "$run/train/actor_$update.pt" 2030 64 observed
done
selected="$(python3 - "$run" <<'PY'
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
metrics = {path.name.removeprefix('select_'): json.loads((path / 'evaluation.json').read_text())
           for path in sorted(run.glob('select_*')) if path.is_dir()}
best = max(metrics, key=lambda key: (metrics[key]['hits'], -metrics[key]['drops'], metrics[key]['mean_best_progress_deg']))
(run / 'selected.json').write_text(json.dumps({'update': int(best), 'selection_seed': 2030, 'metrics': metrics}, indent=2) + '\n')
print(best)
PY
)"

for seed in 2031 2032; do
    evaluate "holdout_${seed}_observed" "$run/train/actor_$selected.pt" "$seed" 128 observed
    evaluate "holdout_${seed}_shuffled" "$run/train/actor_$selected.pt" "$seed" 128 shuffled
    evaluate "holdout_${seed}_initial" "$run/train/initial_actor.pt" "$seed" 128 observed
    evaluate "holdout_${seed}_previous" "$previous" "$seed" 128 observed
done
python3 "$script_dir/paired_eval.py" "$run" 2031 2032
