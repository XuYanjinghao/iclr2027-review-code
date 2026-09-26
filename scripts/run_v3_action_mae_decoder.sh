#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 CONFIG_PATH WANDB_RUN_NAME" >&2
  exit 2
fi

workspace=/path/to/workspace/Dex
python_bin=/path/to/conda/envs/dex_env/bin/python
config_path=$1
wandb_run_name=$2

cd "$workspace"
export CONDA_PREFIX=/path/to/conda/envs/dex_env
export PATH="$CONDA_PREFIX/bin:$PATH"
unset LD_LIBRARY_PATH
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6"
export CUDA_VISIBLE_DEVICES=0

"$python_bin" -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(f"CUDA preflight passed: {torch.cuda.get_device_name(0)}")'
"$python_bin" -u -m train.train \
  --config "$config_path" \
  --use_wandb \
  --wandb_project dexterous-v3-action-mae-decoder \
  --wandb_run_name "$wandb_run_name"
