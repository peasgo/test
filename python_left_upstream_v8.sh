#!/usr/bin/env bash
set -euo pipefail
YAW_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export YAW_ENV_PREFIX="${YAW_ENV_PREFIX:-$YAW_ROOT/env}"
if [[ ! -x "$YAW_ENV_PREFIX/bin/python" ]]; then
  echo '请先运行 bash install.sh 解包离线环境。' >&2
  exit 1
fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$YAW_ROOT/vendor/mjlab/src:$YAW_ROOT/dexterity/third_party/Dex-Supermimic/src:$YAW_ROOT/dexterity/third_party/Dex-Supermimic/packages/wuji-description/src:$YAW_ROOT/dexterity/results/yaw_left_upstream_v8:$YAW_ROOT/dexterity"
export PATH="$YAW_ENV_PREFIX/bin:$PATH"
export TMPDIR="$YAW_ROOT/dexterity/tmp"
export XDG_CACHE_HOME="$YAW_ROOT/dexterity/cache"
export XDG_CONFIG_HOME="$XDG_CACHE_HOME/config" XDG_DATA_HOME="$XDG_CACHE_HOME/data"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp_left_upstream_v8" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor_left_upstream_v8" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton_left_upstream_v8"
export TORCH_HOME="$XDG_CACHE_HOME/torch" HF_HOME="$XDG_CACHE_HOME/huggingface"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export WANDB_MODE=disabled WANDB_DIR="$YAW_ROOT/dexterity/results/wandb"
export WANDB_CACHE_DIR="$XDG_CACHE_HOME/wandb" WANDB_CONFIG_DIR="$XDG_CACHE_HOME/wandb-config"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
cd -- "$YAW_ROOT"
exec "$YAW_ENV_PREFIX/bin/python" -B "$@"
