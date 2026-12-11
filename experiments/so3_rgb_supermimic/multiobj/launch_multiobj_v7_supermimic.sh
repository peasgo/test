#!/usr/bin/env bash
set -euo pipefail

MULTIOBJ_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd -- "$MULTIOBJ_DIR/.." && pwd)"
ROOT="$(cd -- "$EXP_DIR/../.." && pwd)"
GPU="${1:-auto}"
OUT="${2:-$EXP_DIR/runs/so3_multiobj_posv_v3_s42}"
PRETRAIN_CKPT="${3:-$EXP_DIR/runs/multiobj_pretrain_v8_fullso3/multiobj_encoder_pretrained.pt}"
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
  --envs 1024 \
  --hours 4.0 \
  --updates 2600 \
  --episode-seconds 20 \
  --replay 650 \
  --replay-device cpu \
  --utd 0.5 \
  --wm-k 8 \
  --horizon 16 \
  --starts 2048 \
  --reset-start-frac 0.18 \
  --wm-film \
  --wm-hidden 1024,1024,1024 \
  --wm-steps 12 \
  --wm-batch 1536 \
  --wm-only 160 \
  --critic-warmup 40 \
  --closed-loop-warmup-updates 20 \
  --closed-loop-dir-thresh -0.05 \
  --closed-loop-w3d-thresh 0.25 \
  --closed-loop-hold-updates 5 \
  --closed-loop-max-drops 6.0 \
  --critic-bootstrap-start 80 \
  --critic-bootstrap-ramp 160 \
  --critic-boot-grad-ratio 0.50 \
  --d-z 192 \
  --obs-window 8 \
  --use-gru \
  --gru-hidden 256 \
  --multi-frame-vis \
  --vis-chunk-size 256 \
  --vis-encoder-ckpt "$PRETRAIN_CKPT" \
  --use-vis-readout \
  --imag-vis-mode delta_g \
  --collect-vis-mode live_rgbd \
  --vis-grad-mode closed_loop \
  --dg-width 1024 \
  --dg-horizon 16 \
  --w-vis 1.0 \
  --w-vis-raw 0.02 \
  --w-dg-rel 0.50 \
  --w-dg-cont 0.50 \
  --w-dg-shape 0.50 \
  --w-dg-temp 0.25 \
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
  --actor-out-init-gain 0.20 \
  --actor-steps-per-update 2 \
  --ema 0.995 \
  --warmup 80 \
  --warmup-noise 0.22 \
  --noise 0.12 \
  --noise-final 0.04 \
  --noise-anneal-updates 1000 \
  --clean-eval-frac 0.28 \
  --ou-rho 0.75 \
  --stall-steps 110 \
  --stall-min-prog-deg 5.0 \
  --stall-max-pos-m 0.0 \
  --gait-explore-frac 0.18 \
  --gait-explore-final-frac 0.10 \
  --gait-taper-w3d-thresh 0.55 \
  --gait-explore-warmup-updates 400 \
  --gait-explore-amp 0.75 \
  --dyn-sample-frac 0.60 \
  --dyn-min-deg 8.0 \
  --dyn-weight-scale 3.0 \
  --wm-term-frac 0.25 \
  --obs-noise 0.01 \
  --imag-noise 0.03 \
  --imag-noise-final 0.01 \
  --imag-noise-updates 3000 \
  --log-every 25 \
  --ckpt-every 200 \
  --delta-max-rad 0.07 \
  --calibration-bias-margin-deg 0.5 \
  --zero-bias-start-scale 0.35 \
  --zero-bias-hold-updates 0 \
  --zero-bias-ramp-updates 1200 \
  --effort-weight 0.20 \
  --effort-budget 0.65 \
  --effort-peak-weight 2.5 \
  --effort-peak-budget 0.68 \
  --joint-limit-mode j4-corrected \
  --joint-limit-reserve-deg 7.8 \
  --joint-command-inset-deg 6.55 \
  --thumb-mcp-command-max-deg 39 \
  --j4-command-min-deg -11 \
  --middle-mpr-command-max-deg 14.5 \
  --joint-margin-deg 2.2 \
  --joint-margin-weight 0.08 \
  --self-contact-weight 2.0 \
  --thumb-clearance-weight 0.15 \
  --thumb-clearance-mm 1.5 \
  --safety-start-scale 0.15 \
  --safety-ramp-updates 1000 \
  --safety-gate-dir-thresh 0.15 \
  --safety-gate-w3d-thresh 0.65 \
  --safety-gate-hold-updates 40 \
  --safety-anneal-start-scale 0.15 \
  --safety-max-scale 0.65 \
  --safety-anneal-updates 1000 \
  --safety-force-unlock-actor-updates 0 \
  --w-prog 18.0 \
  --w-alive 0.35 \
  --w-align 0.0 \
  --w-prec 1.5 \
  --prec-scale 0.35 \
  --w-reach 3.0 \
  --w-complete 6.0 \
  --w-ortho -0.45 \
  --w-pos-drift 220.0 \
  --pos-free-m 0.015 \
  --w-z-drop 0.0 \
  --z-drop-free-m 0.010 \
  --w-linvel -0.35 \
  --w-pose -0.15 \
  --pose-tol 0.35 \
  --w-pre-tanh 0.0012 \
  --w-act-rate -0.03 \
  --w-time-pen 0.0 \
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
  --goal-tol-rad 0.40 \
  --hold-steps 2 \
  --goal-timeout-s 7.0 \
  --goal-min-angle-deg 55.0 \
  --goal-max-angle-deg 180.0 \
  --goal-curr-levels 110,150,180 \
  --goal-tol-curr-deg "" \
  --goal-max-curr-deg "" \
  --goal-curr-min-actor-updates 180 \
  --goal-curr-dir-thresh 0.055 \
  --goal-curr-gpm-thresh 1.2 \
  --goal-curr-max-drops 2.6 \
  --full-so3-prob 0.30 \
  "$@"
