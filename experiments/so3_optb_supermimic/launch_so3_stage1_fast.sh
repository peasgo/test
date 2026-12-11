#!/usr/bin/env bash
set -euo pipefail

EXP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$EXP_DIR/../.." && pwd)"
GPU="${1:-5}"
OUT="${2:-$EXP_DIR/runs/so3_optb_fast_s1_v2_20261129/train_01}"
if [ "$#" -ge 2 ]; then
  shift 2
elif [ "$#" -eq 1 ]; then
  shift 1
fi
case "$GPU" in
  [0-7]) ;;
  *) printf 'Invalid GPU index: %s\n' "$GPU" >&2; exit 2 ;;
esac

mkdir -p "$(dirname -- "$OUT")"
cd -- "$ROOT"
exec bash python_left_upstream_v8.sh experiments/so3_optb_supermimic/train_so3_supermimic.py train \
  --out "$OUT" \
  --gpu "$GPU" \
  --device cuda:0 \
  --seed 42 \
  --envs 4096 \
  --hours 2.5 \
  --episode-seconds 20 \
  --replay 900 \
  --replay-device cpu \
  --horizon 16 \
  --starts 4096 \
  --wm-steps 10 \
  --wm-batch 2048 \
  --wm-k 8 \
  --wm-hidden 1024,1024,1024 \
  --wm-only 300 \
  --critic-warmup 50 \
  --utd 0.4 \
  --lr 0.00020 \
  --actor-lr 0.00015 \
  --ema 0.995 \
  --warmup 64 \
  --warmup-noise 0.18 \
  --noise 0.09 \
  --imag-noise 0.04 \
  --imag-noise-final 0.015 \
  --imag-noise-updates 4000 \
  --ckpt-min 10 \
  --log-every 50 \
  --torque analytic \
  --plant-archive /home/shuyang/left_full36_20261117_1794911353047866200_complete_results.zip \
  --plant-parameter-dir /home/shuyang/revo3_verify/left_full36_20261117_1794911353047866200/parameters \
  --cube-side-mm 56.7 \
  --cube-mass-g 104.31 \
  --encoder-frame-lead \
  --hardware-calibration /home/shuyang/revo3_yaw_fresh/calibration_revo3_left_20261124_full_lock/calibration_report.json \
  --hardware-calibration-multiboot /home/shuyang/revo3_yaw_fresh/calibration_revo3_left_20261124_full_lock/multiboot_stats.json \
  --calibration-bias-margin-deg 0.5 \
  --zero-bias-start-scale 0.35 \
  --zero-bias-hold-updates 0 \
  --zero-bias-ramp-updates 1500 \
  --cube-pose-frames 3 \
  --camera-position-bias-mm 4.0 \
  --camera-rotation-bias-deg 4.0 \
  --camera-delay-steps 1 2 \
  --camera-loss-prob 0.065 \
  --camera-blank-prob 0.0 \
  --actuator-torque-scale 1.0 \
  --effort-weight 0.20 \
  --effort-budget 0.65 \
  --effort-peak-weight 3.0 \
  --effort-peak-budget 0.68 \
  --joint-limit-mode j4-corrected \
  --joint-limit-reserve-deg 7.8 \
  --joint-command-inset-deg 6.55 \
  --thumb-mcp-command-max-deg 39 \
  --j4-command-min-deg -11 \
  --middle-mpr-command-max-deg 14.5 \
  --joint-margin-deg 2.2 \
  --joint-margin-weight 0.06 \
  --self-contact-weight 2.5 \
  --thumb-clearance-weight 0.15 \
  --thumb-clearance-mm 1.5 \
  --safety-start-scale 0.15 \
  --safety-ramp-updates 1000 \
  --term-drop-penalty 80.0 \
  --dr-pad-friction 0.35 1.25 \
  --dr-cube-friction 0.15 0.85 \
  --dr-cube-mass-fraction 0.15 \
  --dr-cube-size-mm 1.5 \
  --dr-delay-steps 0 10 \
  --dr-kp-scale 0.50 1.35 \
  --dr-kd-scale 0.40 1.65 \
  --dr-joint-friction-scale 0.35 2.30 \
  --dr-joint-damping-scale 0.50 1.65 \
  --dr-torque-scale 0.70 1.00 \
  --dr-reset-xy-mm 6 \
  --dr-reset-z-mm 4 \
  --dr-reset-yaw-deg 180 \
  --delta-max-rad 0.07 \
  --goal-tol-rad 0.25 \
  --hold-steps 2 \
  --goal-timeout-s 8.0 \
  --goal-min-angle-deg 45.0 \
  --goal-curr-levels 45,75,110,150,180 \
  --goal-curr-min-actor-updates 250 \
  --goal-curr-dir-thresh 0.30 \
  --goal-curr-gpm-thresh 4.0 \
  --goal-curr-max-drops 1.0 \
  --full-so3-prob 0.15 \
  --w-prog 8.0 \
  --omega-clip 2.5 \
  --w-alive 0.6 \
  --w-align 0.5 \
  --w-prec 2.0 \
  --prec-scale 0.35 \
  --w-reach 2.0 \
  --w-complete 3.0 \
  --w-ortho -0.35 \
  --w-pos-drift 120.0 \
  --pos-free-m 0.015 \
  --w-linvel -0.3 \
  --w-pose -0.15 \
  --pose-tol 0.35 \
  --w-fall -15.0 \
  --w-act-rate -0.01 \
  "$@"
