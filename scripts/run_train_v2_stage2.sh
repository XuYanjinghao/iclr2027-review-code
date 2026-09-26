#!/usr/bin/env bash
# V2 Stage-2: Latent DiT policy training.
#
# ========================== 实验配置选择 ==========================
# 修改下面的 CONFIG_PATH，即可切换不同的 Stage-2 实验：
#
# 1. Direct State Latent Space（默认实验）
#    configs/train/v2_stage2_direct_state_latent_space.yaml
#    使用当前 proprio 和当前/历史图像作为 DiT 条件，在 Stage-1 latent 空间生成 future latent。
#
# 2. Direct State Action Space
#    configs/train/v2_stage2_direct_state_action_space.yaml
#    条件与实验 1 相同，但直接在归一化 D324 action space 中做 flow matching。
#
# 3. Encoded State Latent Space
#    configs/train/v2_stage2_encoded_state_latent_space.yaml
#    actor visual + proprio 先经过 Stage-1 encoder 和 Actor Q-Former，再作为 DiT 条件。
#
# 也可以在命令行临时覆盖：
# CONFIG_PATH=configs/train/v2_stage2_encoded_state_latent_space.yaml bash scripts/run_train_v2_stage2.sh
# ================================================================

CONFIG_PATH="${CONFIG_PATH:-configs/train/v2_stage2_direct_state_latent_space.yaml}"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_ROOT}"


export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,max_split_size_mb:256}"

# 默认 run name 和输出目录均读取实验配置的 runtime 段；以下环境变量只做显式覆盖。
WANDB_RUN_NAME="${WANDB_RUN_NAME:-${RUN_TAG:-}}"
AUTO_STAGE1_LATENT_CACHE="${AUTO_STAGE1_LATENT_CACHE:-1}"
STAGE1_LATENT_CACHE_CHECK_MODE="${STAGE1_LATENT_CACHE_CHECK_MODE:-quick}"
STAGE1_LATENT_CACHE_SPLITS="${STAGE1_LATENT_CACHE_SPLITS:-train val}"
read -r -a CACHE_SPLITS <<< "${STAGE1_LATENT_CACHE_SPLITS}"

CMD=(
    python -u -m train.train
    --config "${CONFIG_PATH}"
)

if [[ -n "${OUTPUT_DIR:-}" ]]; then
    CMD+=(--output_dir "${OUTPUT_DIR}")
fi
if [[ -n "${CHECKPOINT_DIR:-}" ]]; then
    CMD+=(--checkpoint_dir "${CHECKPOINT_DIR}")
fi
if [[ -n "${LOG_DIR:-}" ]]; then
    CMD+=(--log_dir "${LOG_DIR}")
fi
if [[ -n "${WANDB_RUN_NAME}" ]]; then
    CMD+=(--wandb_run_name "${WANDB_RUN_NAME}")
fi
case "${TRUST_LEGACY_STAGE1_CHECKPOINT_NORMALIZER:-0}" in
    1|true|TRUE|yes|YES|on|ON)
        CMD+=(--trust_legacy_stage1_checkpoint_normalizer)
        TRUST_NORMALIZER_LABEL="enabled"
        ;;
    *)
        TRUST_NORMALIZER_LABEL="disabled"
        ;;
esac

if [[ "${AUTO_STAGE1_LATENT_CACHE}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
    CACHE_CHECK_CMD=(
        python -u scripts/ensure_stage1_latent_cache_stage2.py
        --config "${CONFIG_PATH}"
        --mode "${STAGE1_LATENT_CACHE_CHECK_MODE}"
        --splits "${CACHE_SPLITS[@]}"
    )

    echo "=========================================================================="
    echo "检查 Stage-1 离线 latent cache"
    echo "=========================================================================="
    printf '检查命令:'
    printf ' %q' "${CACHE_CHECK_CMD[@]}"
    printf '\n'
    echo "=========================================================================="

    if "${CACHE_CHECK_CMD[@]}"; then
        echo "Stage-1 离线 latent cache 已存在，直接开始训练。"
    else
        CACHE_CHECK_RC=$?
        if [[ "${CACHE_CHECK_RC}" -ne 2 ]]; then
            echo "Stage-1 离线 latent cache 检查失败，退出码: ${CACHE_CHECK_RC}" >&2
            exit "${CACHE_CHECK_RC}"
        fi

        PRECOMPUTE_CMD=(
            python -u scripts/precompute_stage1_latents_stage2.py
            --config "${CONFIG_PATH}"
            --splits "${CACHE_SPLITS[@]}"
            --device "${STAGE1_LATENT_CACHE_DEVICE:-auto}"
            --store_dtype "${STAGE1_LATENT_CACHE_STORE_DTYPE:-bfloat16}"
            --amp_dtype "${STAGE1_LATENT_CACHE_AMP_DTYPE:-bfloat16}"
            # pooled V-JEPA 特征较小，A100 80GB 默认用 256 条件/批做
            # Stage-1 latent 预计算。相比旧的 GPU microbatch=8 放大 32 倍。
            --batch_size "${STAGE1_LATENT_CACHE_BATCH_SIZE:-256}"
            --encode_batch_size "${STAGE1_LATENT_CACHE_ENCODE_BATCH_SIZE:-256}"
            --loader_workers "${STAGE1_LATENT_CACHE_LOADER_WORKERS:-32}"
            --prefetch_batches "${STAGE1_LATENT_CACHE_PREFETCH_BATCHES:-4}"
            --writer_workers "${STAGE1_LATENT_CACHE_WRITER_WORKERS:-4}"
            --empty_cache_every "${STAGE1_LATENT_CACHE_EMPTY_CACHE_EVERY:-100}"
        )
        if [[ "${TRUST_NORMALIZER_LABEL}" == "enabled" ]]; then
            PRECOMPUTE_CMD+=(--trust_legacy_stage1_checkpoint_normalizer)
        fi
        if [[ "${STAGE1_LATENT_CACHE_NO_AMP:-0}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
            PRECOMPUTE_CMD+=(--no_amp)
        fi
        if [[ -n "${STAGE1_LATENT_CACHE_ROLES:-}" ]]; then
            read -r -a CACHE_ROLES <<< "${STAGE1_LATENT_CACHE_ROLES}"
            PRECOMPUTE_CMD+=(--roles "${CACHE_ROLES[@]}")
        fi
        if [[ -n "${STAGE1_LATENT_CACHE_WINDOW_STRIDE:-}" ]]; then
            PRECOMPUTE_CMD+=(--window_stride "${STAGE1_LATENT_CACHE_WINDOW_STRIDE}")
        fi
        if [[ -n "${STAGE1_LATENT_CACHE_PROFILE_EVERY:-}" ]]; then
            PRECOMPUTE_CMD+=(--profile_every "${STAGE1_LATENT_CACHE_PROFILE_EVERY}")
        fi
        if [[ "${STAGE1_LATENT_CACHE_PROFILE_CUDA_SYNC:-0}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
            PRECOMPUTE_CMD+=(--profile_cuda_sync)
        fi

        echo "=========================================================================="
        echo "未发现完整 Stage-1 离线 latent cache，开始自动预计算"
        echo "=========================================================================="
        printf '预计算命令:'
        printf ' %q' "${PRECOMPUTE_CMD[@]}"
        printf '\n'
        echo "=========================================================================="
        "${PRECOMPUTE_CMD[@]}"

        echo "=========================================================================="
        echo "预计算完成，重新检查 Stage-1 离线 latent cache"
        echo "=========================================================================="
        "${CACHE_CHECK_CMD[@]}"
    fi
else
    echo "AUTO_STAGE1_LATENT_CACHE=${AUTO_STAGE1_LATENT_CACHE}，跳过 Stage-1 离线 latent cache 自动检查。"
fi

echo "=========================================================================="
echo "V2 Stage-2 训练: Latent DiT policy"
echo "=========================================================================="
echo "配置文件: ${CONFIG_PATH}"
echo "Run tag: ${RUN_TAG:-<from config runtime.run_name_prefix>}"
echo "输出目录: ${OUTPUT_DIR:-<from config runtime.output_dir>}"
echo "检查点目录: ${CHECKPOINT_DIR:-<from config runtime.checkpoint_dir>}"
echo "终端日志目录: ${LOG_DIR:-<from config runtime.log_dir>}"
echo "WandB run: ${WANDB_RUN_NAME:-<from config runtime.wandb_run_name>}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "PYTORCH_CUDA_ALLOC_CONF: ${PYTORCH_CUDA_ALLOC_CONF}"
echo "Trust legacy Stage-1 normalizer metadata: ${TRUST_NORMALIZER_LABEL}"
echo "Auto Stage-1 latent cache: ${AUTO_STAGE1_LATENT_CACHE}"
echo "Stage-1 cache check mode: ${STAGE1_LATENT_CACHE_CHECK_MODE}"
echo "Stage-1 cache splits: ${STAGE1_LATENT_CACHE_SPLITS}"
echo "=========================================================================="
printf '运行命令:'
printf ' %q' "${CMD[@]}"
printf '\n'
echo "=========================================================================="

"${CMD[@]}"

echo ""
echo "=========================================================================="
echo "训练完成"
echo "输出目录: ${OUTPUT_DIR:-<from config runtime.output_dir>}"
echo "检查点目录: ${CHECKPOINT_DIR:-<from config runtime.checkpoint_dir>}"
echo "=========================================================================="
