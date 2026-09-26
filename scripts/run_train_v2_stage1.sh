#!/usr/bin/env bash
set -euo pipefail

# V2 Stage-1：V-JEPA2.1 + 结构化 Action-Query 编码器预训练。
# 默认使用离线 V-JEPA 特征缓存训练当前 Action-Query 编码器；如需在线 raw_video，可显式传入：
#   CONFIG_PATH=configs/train/v2_stage1_action_query.yaml scripts/run_train_v2_stage1.sh
# 高容量 Shared-Query 消融使用 configs/train/v2_stage1_pretrain(_vjepa_cached).yaml。
# 常用覆盖参数：
#   CUDA_VISIBLE_DEVICES=1 scripts/run_train_v2_stage1.sh
#   ASK_CONFIG=0 scripts/run_train_v2_stage1.sh  # 非交互，使用默认配置
#   WANDB_RUN_NAME=my_run OUTPUT_DIR=outputs/my_run scripts/run_train_v2_stage1.sh
#   CHECKPOINT_DIR=checkpoints/my_run LOG_DIR=logs/my_run scripts/run_train_v2_stage1.sh
#   NUM_WORKERS=12 scripts/run_train_v2_stage1.sh
#   USE_WANDB=0 scripts/run_train_v2_stage1.sh
#   WANDB_MODE=online scripts/run_train_v2_stage1.sh
#   HTTPS_PROXY=http://proxy.example.com:7890 scripts/run_train_v2_stage1.sh
#   WANDB_HTTPS_PROXY=http://proxy.example.com:7890 scripts/run_train_v2_stage1.sh
#   WANDB_PREFLIGHT=0 scripts/run_train_v2_stage1.sh
#   WANDB_INIT_TIMEOUT=30 scripts/run_train_v2_stage1.sh
#   RESUME_CHECKPOINT=checkpoints/.../checkpoint_epoch_1.pth scripts/run_train_v2_stage1.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

cd "${PROJECT_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
# 动态采样与短样本 packing 仍会产生不同大小的 CUDA allocation。
# 默认只启用可扩展段与 split 上限，不设置 garbage_collection_threshold，
# 避免 YAML 中 cuda_empty_cache_* 关闭后 allocator 仍提前回收 unused cache。
# 如需更积极回收缓存，可在运行前手动设置：
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8,max_split_size_mb:256
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,max_split_size_mb:256}"
# 避免 conda / SIMULIA / 旧 CUDA 路径中的动态库遮蔽系统 NVIDIA driver。
# 服务器上若 LD_LIBRARY_PATH 污染，PyTorch 可能误判 driver 过旧并回退 CPU。
unset LD_LIBRARY_PATH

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
    echo "  6) 输入自定义配置路径"
    read -r -p "请输入序号 [1]: " CONFIG_CHOICE
    case "${CONFIG_CHOICE:-1}" in
        1) CONFIG_PATH="configs/train/v2_stage1_action_query_true_action_d324.yaml" ;;
        2) CONFIG_PATH="configs/train/v2_stage1_action_query_vjepa_cached.yaml" ;;
        3) CONFIG_PATH="configs/train/v2_stage1_action_query.yaml" ;;
        4) CONFIG_PATH="configs/train/v2_stage1_pretrain_vjepa_cached.yaml" ;;
        5) CONFIG_PATH="configs/train/v2_stage1_pretrain.yaml" ;;
        6)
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

CONFIG_STEM="$(basename "${CONFIG_PATH}" .yaml)"
RUN_TAG="${RUN_TAG:-${CONFIG_STEM}_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/${CONFIG_STEM}/${RUN_TAG}}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/${CONFIG_STEM}/${RUN_TAG}}"
LOG_DIR="${LOG_DIR:-logs/${CONFIG_STEM}}"

USE_WANDB="${USE_WANDB:-1}"
# 本训练脚本默认要求在线连接 W&B；连接失败必须暴露错误，不能静默降级为离线运行。
export WANDB_MODE="${WANDB_MODE:-online}"
WANDB_PREFLIGHT="${WANDB_PREFLIGHT:-1}"
WANDB_PROJECT="${WANDB_PROJECT:-dexterous-v2-stage1}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-${RUN_TAG}}"
WANDB_INIT_TIMEOUT="${WANDB_INIT_TIMEOUT:-30}"
RESUME_PATH="${RESUME_CHECKPOINT:-${RESUME:-}}"

check_wandb_connectivity() {
    local endpoint="${WANDB_BASE_URL:-https://api.wandb.ai}"
    local host="${endpoint#*://}"
    local -a proxy_args=()
    host="${host%%/*}"
    host="${host%%:*}"

    # W&B Settings 支持 WANDB_HTTPS_PROXY；curl 不会自动读取它，因此预检时显式传入。
    if [[ -n "${WANDB_HTTPS_PROXY:-}" ]]; then
        proxy_args=(--proxy "${WANDB_HTTPS_PROXY}")
    fi

    if ! command -v curl >/dev/null 2>&1; then
        echo "⚠️ 未找到 curl，跳过 WandB 网络预检，由 wandb.init 执行实际连接检查。"
        return 0
    fi

    echo "WandB 网络预检: ${endpoint}"
    if curl --silent --show-error --output /dev/null "${proxy_args[@]}" --connect-timeout 8 --max-time 12 "${endpoint}"; then
        echo "✅ WandB 网络端点可达（使用当前代理配置）"
        return 0
    fi

    if [[ -n "${WANDB_HTTP_PROXY:-}${WANDB_HTTPS_PROXY:-}${HTTP_PROXY:-}${HTTPS_PROXY:-}${ALL_PROXY:-}${http_proxy:-}${https_proxy:-}${all_proxy:-}" ]]; then
        echo "⚠️ 当前代理链路无法访问 WandB，正在检测服务器是否可以直连..."
        if curl --silent --show-error --output /dev/null --noproxy '*' --connect-timeout 8 --max-time 12 "${endpoint}"; then
            # 只绕过 WandB 域名，不破坏服务器访问其它服务时所需的代理设置。
            unset WANDB_HTTP_PROXY WANDB_HTTPS_PROXY
            export NO_PROXY="${host}${NO_PROXY:+,${NO_PROXY}}"
            export no_proxy="${host}${no_proxy:+,${no_proxy}}"
            echo "✅ 服务器可直连 ${host}；已对该域名绕过失效代理"
            return 0
        fi
    fi

    echo "❌ 服务器无法连接 WandB 网络端点: ${endpoint}" >&2
    echo "   当前代理变量: WANDB_HTTPS_PROXY=${WANDB_HTTPS_PROXY:+已设置} HTTP_PROXY=${HTTP_PROXY:+已设置} HTTPS_PROXY=${HTTPS_PROXY:+已设置} ALL_PROXY=${ALL_PROXY:+已设置}" >&2
    echo "   请在服务器上配置可用的 HTTPS_PROXY，或确认防火墙/DNS允许访问 ${host}:443。" >&2
    echo "   修复后可先运行: curl -Iv --connect-timeout 8 ${endpoint}" >&2
    return 1
}

mkdir -p "${OUTPUT_DIR}" "${CHECKPOINT_DIR}" "${LOG_DIR}"

CMD=(
    "${PYTHON_BIN}" -u -m train.train
    --config "${CONFIG_PATH}"
    --output_dir "${OUTPUT_DIR}"
    --checkpoint_dir "${CHECKPOINT_DIR}"
    --log_dir "${LOG_DIR}"
)

if [[ -n "${NUM_WORKERS:-}" ]]; then
    CMD+=(--dataloader_num_workers "${NUM_WORKERS}")
fi

if [[ -n "${RESUME_PATH}" ]]; then
    CMD+=(--resume "${RESUME_PATH}")
fi

case "${USE_WANDB}" in
    1|true|TRUE|yes|YES)
        CMD+=(
            --use_wandb
            --wandb_project "${WANDB_PROJECT}"
            --wandb_run_name "${WANDB_RUN_NAME}"
            --wandb_init_timeout "${WANDB_INIT_TIMEOUT}"
        )
        ;;
esac

if [[ -n "${EXTRA_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    EXTRA_ARGS_ARRAY=(${EXTRA_ARGS})
    CMD+=("${EXTRA_ARGS_ARRAY[@]}")
fi

echo "=========================================================================="
if [[ "${CONFIG_PATH}" == *"action_query"* ]]; then
    echo "V2 Stage-1 训练: V-JEPA2.1 + structured Action-Query encoder"
elif [[ "${CONFIG_PATH}" == *"v2_stage1_pretrain"* ]]; then
    echo "V2 Stage-1 训练: V-JEPA2.1 + source-balanced Shared-Query encoder"
else
    echo "V2 Stage-1 训练: 使用自定义配置"
fi
echo "=========================================================================="
echo "配置文件: ${CONFIG_PATH}"
echo "配置来源: ${CONFIG_SELECTION_SOURCE}"
if [[ "${CONFIG_PATH}" == *"vjepa_cached"* || "${CONFIG_PATH}" == *"true_action_d324"* ]]; then
    echo "视觉输入: 离线 V-JEPA cache (data.visual_feature_cache.enabled=true)"
else
    echo "视觉输入: 按配置文件设置"
fi
echo "输出目录: ${OUTPUT_DIR}"
echo "检查点目录: ${CHECKPOINT_DIR}"
echo "终端日志目录: ${LOG_DIR}"
echo "恢复检查点: ${RESUME_PATH:-<none>}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "PYTORCH_CUDA_ALLOC_CONF: ${PYTORCH_CUDA_ALLOC_CONF}"
echo "LD_LIBRARY_PATH: <unset>"
if [[ -n "${NUM_WORKERS:-}" ]]; then
    echo "DataLoader workers: ${NUM_WORKERS} (env override)"
else
    echo "DataLoader workers: from ${CONFIG_PATH} data.num_workers"
fi
echo "WandB: ${USE_WANDB}"
if [[ "${USE_WANDB}" == "1" || "${USE_WANDB}" == "true" || "${USE_WANDB}" == "TRUE" || "${USE_WANDB}" == "yes" || "${USE_WANDB}" == "YES" ]]; then
    echo "WandB project: ${WANDB_PROJECT}"
    echo "WandB run: ${WANDB_RUN_NAME}"
    echo "WandB mode: ${WANDB_MODE}"
    echo "WandB network preflight: ${WANDB_PREFLIGHT}"
    echo "WandB init timeout: ${WANDB_INIT_TIMEOUT}s"
fi
echo "=========================================================================="
printf '运行命令:'
printf ' %q' "${CMD[@]}"
printf '\n'
echo "=========================================================================="

if [[ -n "${CONDA_PREFIX:-}" && -e "${CONDA_PREFIX}/lib/libstdc++.so.6" ]]; then
    export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
    echo "LD_PRELOAD: ${LD_PRELOAD}"
fi

if [[ "${USE_WANDB}" =~ ^(1|true|TRUE|yes|YES)$ && "${WANDB_MODE}" == "online" && "${WANDB_PREFLIGHT}" =~ ^(1|true|TRUE|yes|YES)$ ]]; then
    check_wandb_connectivity
fi

"${CMD[@]}"

echo ""
echo "=========================================================================="
echo "训练完成"
echo "运行输出目录: ${OUTPUT_DIR}"
echo "检查点目录: ${CHECKPOINT_DIR}"
echo "终端日志目录: ${LOG_DIR}"
echo "=========================================================================="
