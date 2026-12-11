#!/usr/bin/env bash
set -euo pipefail

EXP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$EXP_DIR/../.." && pwd)"
GPU="${1:-auto}"
OUT="${2:-$EXP_DIR/runs/so3_rgb_v4_goal_s42}"
if [ "$#" -ge 2 ]; then
  shift 2
elif [ "$#" -eq 1 ]; then
  shift 1
fi

mkdir -p "$(dirname -- "$OUT")"
cd -- "$ROOT"
exec bash python_left_upstream_v8.sh experiments/so3_rgb_supermimic/train_so3_rgb_supermimic.py train \
  --out "$OUT" \
  --gpu "$GPU" \
  --device cuda:0 \
  --seed 42 \
  --envs 1024 \
  --hours 4.5 \
  --updates 20000 \
  --episode-seconds 20 \
  --replay 600 \
  --replay-device cpu \
  --utd 0.5 \
  --wm-k 8 \
  --horizon 16 \
  --starts 2048 \
  --wm-steps 8 \
  --wm-batch 1536 \
  --wm-only 200 \
  --critic-warmup 50 \
  --closed-loop-warmup-updates 200 \
  --d-z 128 \
  --obs-window 4 \
  --vis-encoder-ckpt "$EXP_DIR/runs/vis_pretrain_realcube_v2_s42/vis_encoder_pretrained.pt" \
  --vis-backbone-type conv_res \
  --vis-proj-type spatial_softmax \
  --freeze-vis-encoder \
  --actor-arch goal_bilinear \
  --use-vis-readout \
  --w-dg-pose 0.25 \
  --vis-grad-mode closed_loop \
  --d405-fovy 63.0 \
  --d405-pos-jitter-mm 3.0 \
  --d405-rot-jitter-deg 2.0 \
  --photometric-aug \
  --depth-mask-max-m 0.25 \
  --img-height 120 \
  --img-width 160 \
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
  --cube-side-mm 56.7 \
  --cube-mass-g 104.31 \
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
  --goal-tol-rad 0.25 \
  --hold-steps 2 \
  --goal-timeout-s 8.0 \
  --goal-min-angle-deg 45.0 \
  --goal-curr-levels 45,75,110,150,180 \
  --goal-curr-min-actor-updates 200 \
  --goal-curr-dir-thresh 0.25 \
  --goal-curr-gpm-thresh 3.5 \
  --goal-curr-max-drops 1.2 \
  --full-so3-prob 0.15 \
  "$@"
