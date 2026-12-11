#!/usr/bin/env bash
set -euo pipefail

MULTIOBJ_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd -- "$MULTIOBJ_DIR/.." && pwd)"
ROOT="$(cd -- "$EXP_DIR/../.." && pwd)"
GPU="${1:-auto}"
OUT="${2:-$EXP_DIR/runs/so3_multiobj_v5_5_s42}"
PRETRAIN_CKPT="${3:-$EXP_DIR/runs/multiobj_pretrain_v5_s42/multiobj_encoder_pretrained.pt}"
if [ "$#" -ge 3 ]; then
  shift 3
elif [ "$#" -eq 2 ]; then
  shift 2
elif [ "$#" -eq 1 ]; then
  shift 1
fi

mkdir -p "$(dirname -- "$OUT")"
cd -- "$ROOT"
exec bash python_left_upstream_v8.sh experiments/so3_rgb_supermimic/multiobj/train_multiobj_supermimic.py train \
  --out "$OUT" \
  --gpu "$GPU" \
  --device cuda:0 \
  --seed 42 \
  --envs 2400 \
  --hours 4.0 \
  --updates 25000 \
  --episode-seconds 20 \
  --replay 700 \
  --replay-device cpu \
  --utd 0.4 \
  --wm-k 8 \
  --horizon 16 \
  --starts 3072 \
  --wm-steps 10 \
  --wm-batch 2048 \
  --wm-only 250 \
  --critic-warmup 50 \
  --closed-loop-warmup-updates 100 \
  --critic-bootstrap-start 100 \
  --critic-bootstrap-ramp 300 \
  --d-z 128 \
  --obs-window 6 \
  --vis-encoder-ckpt "$PRETRAIN_CKPT" \
  --use-vis-readout \
  --imag-vis-mode se3_geo \
  --collect-vis-mode se3_cal \
  --w-vis-raw 0.02 \
  --w-dg-rel 0.20 \
  --vis-grad-mode closed_loop \
  --d405-fovy 63.0 \
  --d405-pos-jitter-mm 3.0 \
  --d405-rot-jitter-deg 2.0 \
  --photometric-aug \
  --depth-mask-max-m 0.25 \
  --img-height 96 \
  --img-width 128 \
  --lr 0.00020 \
  --actor-lr 0.00015 \
  --critic-lr 0.00020 \
  --ema 0.995 \
  --warmup 64 \
  --warmup-noise 0.18 \
  --noise 0.09 \
  --obs-noise 0.01 \
  --imag-noise 0.04 \
  --imag-noise-final 0.015 \
  --imag-noise-updates 4500 \
  --log-every 25 \
  --ckpt-every 200 \
  --delta-max-rad 0.07 \
  --calibration-bias-margin-deg 0.5 \
  --zero-bias-start-scale 0.35 \
  --zero-bias-hold-updates 0 \
  --zero-bias-ramp-updates 1500 \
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
  --dr-cube-friction 0.20 0.85 \
  --dr-cube-mass-fraction 0.15 \
  --dr-delay-steps 0 10 \
  --dr-kp-scale 0.50 1.35 \
  --dr-kd-scale 0.40 1.65 \
  --dr-joint-friction-scale 0.35 2.30 \
  --dr-joint-damping-scale 0.50 1.65 \
  --dr-torque-scale 0.70 1.00 \
  --dr-reset-xy-mm 6 \
  --dr-reset-z-mm 4 \
  --dr-reset-yaw-deg 180 \
  --goal-tol-rad 0.25 \
  --hold-steps 2 \
  --goal-timeout-s 8.0 \
  --goal-min-angle-deg 45.0 \
  --goal-curr-levels 45,75,110,150,180 \
  --goal-curr-min-actor-updates 150 \
  --goal-curr-dir-thresh 0.16 \
  --goal-curr-gpm-thresh 2.2 \
  --goal-curr-max-drops 1.2 \
  --full-so3-prob 0.15 \
  "$@"
