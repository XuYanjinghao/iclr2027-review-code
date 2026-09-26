#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

export CUDA_VISIBLE_DEVICES=6
export PYTHON_BIN=/data/miniconda/envs/dex_env/bin/python
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

CACHE_CONFIG=configs/vjepa_extraction/real_robot_d324_v3_int8_shards_1gpu_pad.yaml
TRAIN_CONFIG=configs/train/v3_stage2_real_robot_taskid_pad_300k_gpu6.yaml
LATENT_STATS=runtime/v3_latent_stats/by_encoder/f53a34003b10537c20090ba6b4840169bf6a9854f69aceca4241833f9fac3ad2/v3_action_latent_stats_k2_real_robot_last2__normalizers-ed5001aacec0b96d.pt

echo "[pipeline] extracting padded V-JEPA INT8 cache on physical GPU 6"
"${PYTHON_BIN}" -u scripts/precompute_real_robot_v3_int8_shards.py --config "${CACHE_CONFIG}"

echo "[pipeline] verifying padded cache and task-ID training sample contract"
"${PYTHON_BIN}" -u scripts/preflight_v3_stage2_data.py \
  --config "${TRAIN_CONFIG}" --splits train --batch-size 1 --num-workers 0

echo "[pipeline] verifying checkpoint transfer and task-ID model"
"${PYTHON_BIN}" -u -m train.train \
  --config "${TRAIN_CONFIG}" --latent_stats_path "${LATENT_STATS}" \
  --dataloader_num_workers 0 --dry-run --no-wandb

echo "[pipeline] starting Stage-2 training on physical GPU 6"
exec bash scripts/run_real_robot_stage2_taskid_pad_300k_gpu6.sh
