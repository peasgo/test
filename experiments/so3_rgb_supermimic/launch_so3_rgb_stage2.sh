#!/usr/bin/env bash
set -euo pipefail

EXP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$EXP_DIR/../.." && pwd)"
GPU="${1:-auto}"
SRC_RUN="${2:-$EXP_DIR/runs/so3_rgb_stage1_v2_s42}"
OUT="${3:-$EXP_DIR/runs/so3_rgb_stage2_closedloop_v2_s42}"
if [ "$#" -ge 3 ]; then
  shift 3
elif [ "$#" -eq 2 ]; then
  shift 2
elif [ "$#" -eq 1 ]; then
  shift 1
fi

mkdir -p "$(dirname -- "$OUT")"
cd -- "$ROOT"
exec bash python_left_upstream_v8.sh experiments/so3_rgb_supermimic/train_so3_rgb_supermimic.py train \
  --out "$OUT" \
  --resume-from "$SRC_RUN" \
  --gpu "$GPU" \
  --device cuda:0 \
  --seed 142 \
  --envs 512 \
  --hours 2.5 \
  --updates 12000 \
  --episode-seconds 20 \
  --replay 600 \
  --replay-device cpu \
  --wm-k 10 \
  --horizon 16 \
  --starts 2048 \
  --wm-steps 8 \
  --wm-batch 1024 \
  --wm-only 40 \
  --critic-warmup 20 \
  --utd 1.0 \
  --d-z 128 \
  --obs-window 4 \
  --vis-encoder-ckpt "$EXP_DIR/runs/vis_pretrain_realcube_v2_s42/vis_encoder_pretrained.pt" \
  --vis-backbone-type conv_res \
  --vis-proj-type spatial_softmax \
  --freeze-vis-encoder \
  --vis-grad-mode closed_loop \
  --d405-fovy 63.0 \
  --d405-pos-jitter-mm 3.0 \
  --d405-rot-jitter-deg 2.0 \
  --photometric-aug \
  --depth-mask-max-m 0.25 \
  --img-height 120 \
  --img-width 160 \
  --lr 0.00015 \
  --actor-lr 0.00012 \
  --critic-lr 0.00020 \
  --ema 0.995 \
  --warmup 64 \
  --warmup-noise 0.08 \
  --noise 0.08 \
  --obs-noise 0.01 \
  --imag-noise 0.035 \
  --imag-noise-final 0.015 \
  --imag-noise-updates 4000 \
  --log-every 25 \
  --ckpt-every 200 \
  --cube-side-mm 56.7 \
  --cube-mass-g 104.31 \
  --delta-max-rad 0.07 \
  --calibration-bias-margin-deg 0.5 \
  --zero-bias-start-scale 1.0 \
  --zero-bias-hold-updates 0 \
  --zero-bias-ramp-updates 1 \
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
  --safety-start-scale 1.0 \
  --safety-ramp-updates 1 \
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
