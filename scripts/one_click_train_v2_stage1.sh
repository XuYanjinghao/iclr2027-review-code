#!/usr/bin/env bash
set -euo pipefail

# V2 Stage-1 一键流水线：normalizer -> V-JEPA cache -> 数据 smoke -> 模型 dry-run -> 训练。
# 常用示例：
#   CUDA_VISIBLE_DEVICES=0 bash scripts/one_click_train_v2_stage1.sh
#   CONFIG_PATH=configs/train/v2_stage1_action_query_true_action_d324.yaml bash scripts/one_click_train_v2_stage1.sh
#   CONFIG_PATH=configs/train/v2_stage1_action_block_native44.yaml bash scripts/one_click_train_v2_stage1.sh
#   NORMALIZER_MODE=force START_TRAINING=0 bash scripts/one_click_train_v2_stage1.sh
#   ASK_CONFIG=0 bash scripts/one_click_train_v2_stage1.sh  # 非交互，使用默认配置

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEFAULT_CONFIG_PATH="configs/train/v2_stage1_action_query_true_action_d324.yaml"

# 显式 CONFIG_PATH 优先；交互终端显示菜单；nohup/调度器等非交互环境使用默认值。
if [[ -n "${CONFIG_PATH:-}" ]]; then
    CONFIG_SELECTION_SOURCE="CONFIG_PATH environment override"
elif [[ "${ASK_CONFIG:-1}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ && -t 0 && -t 1 ]]; then
    echo "请选择 V2 Stage-1 训练配置："
    echo "  1) Ego 数据集训练配置（EgoDex + EgoVerse + DexJoCo，推荐）"
    echo "  2) Action-Query + V-JEPA cache（legacy dataset paths）"
    echo "  3) Action-Query + raw video"
    echo "  4) Shared-Query + V-JEPA cache（消融）"
    echo "  5) Shared-Query + raw video（消融）"
    echo "  6) D324 Action-Block + 198维动作解码（30步非重叠窗口）"
    echo "  7) 输入自定义配置路径"
    read -r -p "请输入序号 [1]: " CONFIG_CHOICE
    case "${CONFIG_CHOICE:-1}" in
        1) CONFIG_PATH="configs/train/v2_stage1_action_query_true_action_d324.yaml" ;;
        2) CONFIG_PATH="configs/train/v2_stage1_action_query_vjepa_cached.yaml" ;;
        3) CONFIG_PATH="configs/train/v2_stage1_action_query.yaml" ;;
        4) CONFIG_PATH="configs/train/v2_stage1_pretrain_vjepa_cached.yaml" ;;
        5) CONFIG_PATH="configs/train/v2_stage1_pretrain.yaml" ;;
        6) CONFIG_PATH="configs/train/v2_stage1_action_block_native44.yaml" ;;
        7)
            read -r -p "请输入配置文件路径: " CONFIG_PATH
            if [[ -z "${CONFIG_PATH}" ]]; then
                echo "配置文件路径不能为空。" >&2
                exit 2
            fi
            ;;
        *)
            echo "无效选项: ${CONFIG_CHOICE}" >&2
            exit 2
            ;;
    esac
    CONFIG_SELECTION_SOURCE="interactive menu"
else
    CONFIG_PATH="${DEFAULT_CONFIG_PATH}"
    CONFIG_SELECTION_SOURCE="non-interactive default"
fi
if [[ ! -f "${CONFIG_PATH}" ]]; then
    echo "配置文件不存在: ${CONFIG_PATH}" >&2
    exit 2
fi
if [[ "${CONFIG_PATH}" == *"v2_stage1_action_query_true_action_d324.yaml" ]]; then
    CONFIG_DISPLAY_NAME="Ego 数据集训练配置"
elif [[ "${CONFIG_PATH}" == *"v2_stage1_action_block_native44.yaml" ]]; then
    CONFIG_DISPLAY_NAME="D324 Action-Block + 198维动作解码"
else
    CONFIG_DISPLAY_NAME="自定义/消融配置"
fi
VJEPA_PRECOMPUTE_CONFIG="${VJEPA_PRECOMPUTE_CONFIG:-configs/vjepa_extraction/vjepa_precompute.yaml}"
NORMALIZER_MODE="${NORMALIZER_MODE:-auto}"
PREFLIGHT_SPLITS="${PREFLIGHT_SPLITS:-train val}"
read -r -a PREFLIGHT_SPLIT_ARGS <<< "${PREFLIGHT_SPLITS}"
DEFAULT_RUN_NORMALIZER=1
if [[ "${CONFIG_PATH}" == *"v2_stage1_action_query_true_action_d324.yaml" ]]; then
    # 该正式配置的三个数据集均已预提取 V-JEPA 特征；默认只做缓存消费与 preflight。
    DEFAULT_RUN_VJEPA_CACHE=0
    DEFAULT_VERIFY_VJEPA_CACHE=1
elif [[ "${CONFIG_PATH}" == *"v2_stage1_action_block_native44.yaml" ]]; then
    # D324 normalizer 已生成；该步骤默认只做逐数据集 metadata/维度校验。
    DEFAULT_RUN_NORMALIZER=1
    DEFAULT_RUN_VJEPA_CACHE=1
    DEFAULT_VERIFY_VJEPA_CACHE=0
else
    DEFAULT_RUN_VJEPA_CACHE=1
    DEFAULT_VERIFY_VJEPA_CACHE=0
fi

# Pillow/torchvision 等二进制依赖需要优先使用当前 conda 环境的新版 libstdc++。
if [[ -n "${CONDA_PREFIX:-}" && -e "${CONDA_PREFIX}/lib/libstdc++.so.6" ]]; then
    export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
fi

enabled() {
    [[ "${1:-0}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]
}

run_step() {
    local title="$1"
    shift
    echo "=========================================================================="
    echo "${title}"
    echo "=========================================================================="
    printf '运行命令:'
    printf ' %q' "$@"
    printf '\n'
    "$@"
}

echo "=========================================================================="
echo "V2 Stage-1 端到端训练流水线"
echo "实验名称: ${CONFIG_DISPLAY_NAME}"
echo "配置文件: ${CONFIG_PATH}"
echo "配置来源: ${CONFIG_SELECTION_SOURCE}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "=========================================================================="

if enabled "${RUN_NORMALIZER:-${DEFAULT_RUN_NORMALIZER}}"; then
    NORMALIZER_CMD=(
        "${PYTHON_BIN}" -u scripts/prepare_v2_normalizers.py
        --config "${CONFIG_PATH}"
        --mode "${NORMALIZER_MODE}"
        --split "${NORMALIZER_SPLIT:-train}"
    )
    if [[ -n "${NORMALIZER_MAX_SAMPLES:-}" ]]; then
        NORMALIZER_CMD+=(--max-samples "${NORMALIZER_MAX_SAMPLES}")
    fi
    run_step "[1/6] 准备并校验 D324 normalizer" "${NORMALIZER_CMD[@]}"
else
    echo "[1/6] RUN_NORMALIZER=0，跳过 normalizer 准备。"
fi

if enabled "${RUN_VJEPA_CACHE:-${DEFAULT_RUN_VJEPA_CACHE}}"; then
    VJEPA_CMD=(
        "${PYTHON_BIN}" -u scripts/precompute_vjepa_features.py
        --config "${VJEPA_PRECOMPUTE_CONFIG}"
        --source-config "${CONFIG_PATH}"
        --use-source-settings
        --resume-from-missing
    )
    VJEPA_BATCH_OVERRIDE="${VJEPA_CACHE_BATCH_SIZE:-}"
    if [[ -z "${VJEPA_BATCH_OVERRIDE}" && "${CONFIG_PATH}" == *"v2_stage1_action_block_native44.yaml" ]]; then
        VJEPA_BATCH_OVERRIDE=128
    fi
    if [[ -n "${VJEPA_BATCH_OVERRIDE}" ]]; then
        VJEPA_CMD+=(--batch-size "${VJEPA_BATCH_OVERRIDE}")
    fi
    run_step "[2/6] 检查并补齐离线 V-JEPA feature cache" "${VJEPA_CMD[@]}"
else
    if enabled "${VERIFY_VJEPA_CACHE:-${DEFAULT_VERIFY_VJEPA_CACHE}}"; then
        run_step "[2/6] 全量校验离线 V-JEPA feature cache" \
            "${PYTHON_BIN}" -u scripts/precompute_vjepa_features.py \
            --config "${VJEPA_PRECOMPUTE_CONFIG}" \
            --source-config "${CONFIG_PATH}" \
            --use-source-settings \
            --verify-only
    else
        echo "[2/6] RUN_VJEPA_CACHE=0 且 VERIFY_VJEPA_CACHE=0，跳过 V-JEPA cache 校验。"
    fi
fi

DEFAULT_RUN_NATIVE_ACTION_CACHE=0

if enabled "${RUN_NATIVE_ACTION_CACHE:-${DEFAULT_RUN_NATIVE_ACTION_CACHE}}"; then
    run_step "[3/6] 预计算并校验 native action cache" \
        "${PYTHON_BIN}" -u scripts/precompute_native_action_cache.py \
        --config "${CONFIG_PATH}" \
        --num-workers "${NATIVE_CACHE_NUM_WORKERS:-160}" \
        --batch-size "${NATIVE_CACHE_BATCH_SIZE:-16}"
else
    echo "[3/6] RUN_NATIVE_ACTION_CACHE=0，跳过 native raw44 action cache。"
fi

if enabled "${RUN_DATA_PREFLIGHT:-1}"; then
    run_step "[4/6] 真实 train/val 数据与 collator smoke" \
        "${PYTHON_BIN}" -u scripts/preflight_v2_data.py \
        --config "${CONFIG_PATH}" \
        --splits "${PREFLIGHT_SPLIT_ARGS[@]}" \
        --batch-size "${PREFLIGHT_BATCH_SIZE:-1}" \
        --num-workers "${PREFLIGHT_NUM_WORKERS:-0}"
else
    echo "[4/6] RUN_DATA_PREFLIGHT=0，跳过数据 smoke。"
fi

if enabled "${RUN_MODEL_PREFLIGHT:-1}"; then
    run_step "[5/6] 配置与模型构建 dry-run" \
        "${PYTHON_BIN}" -u -m train.train --config "${CONFIG_PATH}" --dry-run
else
    echo "[5/6] RUN_MODEL_PREFLIGHT=0，跳过模型 dry-run。"
fi

if enabled "${START_TRAINING:-1}"; then
    echo "=========================================================================="
    echo "[6/6] 所有前置步骤通过，启动 Stage-1 正式训练"
    echo "=========================================================================="
    CONFIG_PATH="${CONFIG_PATH}" PYTHON_BIN="${PYTHON_BIN}" bash scripts/run_train_v2_stage1.sh
else
    echo "[6/6] START_TRAINING=0，准备和校验已完成，不启动正式训练。"
fi
