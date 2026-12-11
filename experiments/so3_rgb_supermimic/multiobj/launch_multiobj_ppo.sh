#!/usr/bin/env bash
set -euo pipefail

MULTIOBJ_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd -- "$MULTIOBJ_DIR/.." && pwd)"
ROOT="$(cd -- "$EXP_DIR/../.." && pwd)"
GPU="${1:-auto}"
OUT="${2:-$EXP_DIR/runs/so3_multiobj_ppo_v6_1_s42}"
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
exec bash python_left_upstream_v8.sh experiments/so3_rgb_supermimic/multiobj/train_multiobj_ppo.py train \
  --out "$OUT" \
  --gpu "$GPU" \
  --device cuda:0 \
  --seed 42 \
  --envs 2400 \
  --rollout-steps 32 \
  --iters 1500 \
  --hours 2.0 \
  --episode-seconds 20 \
  --vis-encoder-ckpt "$PRETRAIN_CKPT" \
  --d-z 128 \
  --obs-window 4 \
  --obs-noise 0.01 \
  --img-height 96 \
  --img-width 128 \
  --d405-fovy 63.0 \
  --depth-mask-max-m 0.25 \
  --init-std 0.25 \
  --min-std 0.04 \
  --max-std 0.45 \
  --ppo-epochs 5 \
  --num-minibatches 4 \
  --clip-param 0.2 \
  --desired-kl 0.01 \
  --lr 0.0005 \
  --critic-lr 0.001 \
  --entropy-coef 0.0 \
  --value-loss-coef 1.0 \
  --max-grad-norm 1.0 \
  --gamma 0.99 \
  --lam 0.95 \
  --drop-penalty 5.0 \
  --zero-bias-start-scale 0.25 \
  --zero-bias-ramp-iters 350 \
  --safety-start-scale 0.10 \
  --safety-ramp-iters 300 \
  --vis-noise-ramp-iters 250 \
  --log-every 10 \
  --ckpt-every 100 \
  --delta-max-rad 0.07 \
  --calibration-bias-margin-deg 0.5 \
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
  --goal-curr-min-iters 25 \
  --goal-curr-dir-thresh 0.20 \
  --goal-curr-gpm-thresh 2.5 \
  --goal-curr-max-drops 1.2 \
  --full-so3-prob 0.15 \
  --w-prog 15.0 \
  --w-alive 0.25 \
  --w-align 0.0 \
  --w-prec 1.5 \
  --w-reach 2.0 \
  --w-complete 5.0 \
  --w-ortho 0.0 \
  --w-rot-dist -0.25 \
  --w-pos-drift 100.0 \
  --w-linvel -0.20 \
  --w-pose 0.0 \
  "$@"
