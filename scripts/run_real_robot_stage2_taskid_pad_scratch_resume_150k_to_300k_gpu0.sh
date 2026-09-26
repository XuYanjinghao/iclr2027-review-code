#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

export CUDA_VISIBLE_DEVICES=0
export PYTHON_BIN=/data/miniconda/envs/dex_env/bin/python
export CONFIG_PATH=configs/train/v3_stage2_real_robot_taskid_pad_scratch_resume_150k_to_300k_gpu0.yaml
export LATENT_STATS_PATH=runtime/v3_latent_stats/by_encoder/f53a34003b10537c20090ba6b4840169bf6a9854f69aceca4241833f9fac3ad2/v3_action_latent_stats_k2_real_robot_last2__normalizers-ed5001aacec0b96d.pt
export OUTPUT_DIR=outputs/v3_stage2_real_robot_taskid_pad_scratch_resume_150k_to_300k_gpu0
export CHECKPOINT_DIR=checkpoints/v3_stage2_real_robot_taskid_pad_scratch_300k_gpu0
export LOG_DIR=logs/v3_stage2_real_robot_taskid_pad_scratch_resume_150k_to_300k_gpu0
export USE_WANDB=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="${PROJECT_ROOT}/runtime/torchinductor_cache/real_robot_taskid_pad_scratch_gpu0"

exec bash scripts/run_train_v3_stage2.sh
