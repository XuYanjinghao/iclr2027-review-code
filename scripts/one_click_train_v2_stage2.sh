#!/usr/bin/env bash
set -euo pipefail

# V2 Stage-2 一键流水线：normalizer -> V-JEPA cache -> Stage-1 latent cache
# -> 数据 smoke -> 模型/checkpoint dry-run -> 训练。
# 常用示例：
#   CUDA_VISIBLE_DEVICES=0 bash scripts/one_click_train_v2_stage2.sh
#   CONFIG_PATH=configs/train/v2_stage2_encoded_state_latent_space.yaml bash scripts/one_click_train_v2_stage2.sh
#   CONFIG_PATH=configs/train/v2_stage2_encoded_state_latent_space_REPA.yaml bash scripts/one_click_train_v2_stage2.sh
#   CONFIG_PATH=configs/train/v2_stage2_encoded_state_latent_space_REPA_multirate_h40.yaml bash scripts/one_click_train_v2_stage2.sh
#   CONFIG_PATH=configs/train/v2_stage2_encoded_state_latent_space_REPA_mlp2x_gelu.yaml bash scripts/one_click_train_v2_stage2.sh
#   CONFIG_PATH=configs/train/v2_stage2_encoded_state_latent_space_REPA_latent_loss_only.yaml bash scripts/one_click_train_v2_stage2.sh
#   CONFIG_PATH=configs/train/v2_stage2_encoded_state_latent_space_REPA_spatiotemporal_ablation.yaml bash scripts/one_click_train_v2_stage2.sh
#   CONFIG_PATH=configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_fixed_intent_branch.yaml bash scripts/one_click_train_v2_stage2.sh
#   CONFIG_PATH=configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj.yaml bash scripts/one_click_train_v2_stage2.sh
#   CONFIG_PATH=configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_bimanual.yaml bash scripts/one_click_train_v2_stage2.sh
#   CONFIG_PATH=configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_bimanual_assembly.yaml bash scripts/one_click_train_v2_stage2.sh
#   CONFIG_PATH=configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pick_bucket.yaml bash scripts/one_click_train_v2_stage2.sh
#   CONFIG_PATH=configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pick_bucket_rae_normalized.yaml bash scripts/one_click_train_v2_stage2.sh
#   CONFIG_PATH=configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pick_bucket_target_native44.yaml bash scripts/one_click_train_v2_stage2.sh
#   CONFIG_PATH=configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pick_bucket_task_id.yaml bash scripts/one_click_train_v2_stage2.sh
#   CONFIG_PATH=configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pick_bucket_stage1_e500.yaml bash scripts/one_click_train_v2_stage2.sh
#   CONFIG_PATH=configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randfull.yaml bash scripts/one_click_train_v2_stage2.sh
#   CONFIG_PATH=configs/train/dexjoco_dp_t_native44_latent_noise.yaml bash scripts/one_click_train_v2_stage2.sh
#   CONFIG_PATH=configs/train/dexjoco_dp_native44_observation_latent_v2_repa.yaml bash scripts/one_click_train_v2_stage2.sh
#   START_TRAINING=0 bash scripts/one_click_train_v2_stage2.sh
#   ASK_CONFIG=0 bash scripts/one_click_train_v2_stage2.sh  # 非交互，使用默认配置

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEFAULT_CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA.yaml"

# 显式 CONFIG_PATH 优先；交互终端显示菜单；nohup/调度器等非交互环境使用默认值。
if [[ -n "${CONFIG_PATH:-}" ]]; then
    CONFIG_SELECTION_SOURCE="CONFIG_PATH environment override"
elif [[ "${ASK_CONFIG:-1}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ && -t 0 && -t 1 ]]; then
    echo "请选择 V2 Stage-2 训练配置："
    echo "  1) Direct State -> Latent Space, true-action D324（对照）"
    echo "  2) Direct State -> Action Space, true-action D324（消融）"
    echo "  3) Encoded State -> Latent Space, true-action D324"
    echo "  4) Encoded State -> Latent Space, REPA H50 + 时空编码/因果视觉修复（主实验，推荐）"
    echo "  5) Encoded State -> Latent Space, REPA + LLaVA MLP（Q-Former 消融）"
    echo "  6) Encoded State -> Latent Space, REPA + Latent Loss Only（重建损失消融）"
    echo "  7) 输入自定义配置路径"
    echo "  8) Encoded State -> Latent Space, REPA H16 + 时空编码/因果视觉修复（动作块长度对照）"
    echo "  9) Encoded State -> Latent Space, REPA H50 + Fixed Intent Branch（固定意图支路消融）"
    echo " 10) REPA H50 + RandObj + click_mouse（actor_stride=1）"
    echo " 11) REPA H50 + RandObj + fold_glasses（actor_stride=1）"
    echo " 12) REPA H50 + RandObj + hammer_nail（actor_stride=1）"
    echo " 13) REPA H50 + RandObj + pick_bucket（actor_stride=1）"
    echo " 14) REPA H50 + RandObj + pinch_tongs（actor_stride=1）"
    echo " 15) REPA H50 + RandObj + water_plant（actor_stride=1）"
    echo " 16) Encoded State -> Latent Space, REPA H50 + DexJoCo RandFull Only"
    echo " 17) Encoded State -> Latent Space, REPA H50 + DexJoCo RandObj Only"
    echo " 18) REPA H50 + RandObj + pick_bucket + Stage-1 EMA Epoch 500（20260806）"
    echo " 19) Encoded State -> Latent Space, REPA H50 + DexJoCo RandObj Bimanual Only"
    echo " 20) REPA H50 + RandObj + bimanual_assembly（actor_stride=1）"
    echo " 21) REPA H50 + RandObj + bimanual_hanoi（actor_stride=1）"
    echo " 22) REPA H50 + RandObj + bimanual_microwave_cook（actor_stride=1）"
    echo " 23) REPA H50 + RandObj + bimanual_photograph（actor_stride=1）"
    echo " 24) REPA H50 + RandObj + bimanual_unlock_ipad（actor_stride=1）"
    echo " 25) REPA H50 + RandObj + pick_bucket + Task-ID Intent（消融）"
    echo " 26) REPA H40 + Multi-rate + Per-task Normalizer"
    echo " 27) 原始 DP 视觉/raw46 条件 -> native44 Stage-1 latent（V2 Flow/REPA）"
    echo " 28) 原始 DP 视觉/raw46 条件 -> native44 Stage-1 latent（V2 Flow/REPA）"
    echo " 29) REPA H50 + RandObj + pick_bucket + RAE latent normalization"
    echo " 30) REPA H50 + RandObj + pick_bucket + native44 target encoder"
    read -r -p "请输入序号 [4]: " CONFIG_CHOICE
    case "${CONFIG_CHOICE:-4}" in
        1) CONFIG_PATH="configs/train/v2_stage2_direct_state_latent_space_true_action_d324.yaml" ;;
        2) CONFIG_PATH="configs/train/v2_stage2_direct_state_action_space_true_action_d324.yaml" ;;
        3) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_true_action_d324.yaml" ;;
        4) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA.yaml" ;;
        5) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_mlp2x_gelu.yaml" ;;
        6) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_latent_loss_only.yaml" ;;
        7)
            read -r -p "请输入配置文件路径: " CONFIG_PATH
            if [[ -z "${CONFIG_PATH}" ]]; then
                echo "配置文件路径不能为空。" >&2
                exit 2
            fi
            ;;
        8) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_spatiotemporal_ablation.yaml" ;;
        9) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_fixed_intent_branch.yaml" ;;
        10) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_click_mouse.yaml" ;;
        11) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_fold_glasses.yaml" ;;
        12) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_hammer_nail.yaml" ;;
        13) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pick_bucket.yaml" ;;
        14) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pinch_tongs.yaml" ;;
        15) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_water_plant.yaml" ;;
        16) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randfull.yaml" ;;
        17) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj.yaml" ;;
        18) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pick_bucket_stage1_e500.yaml" ;;
        19) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_bimanual.yaml" ;;
        20) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_bimanual_assembly.yaml" ;;
        21) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_bimanual_hanoi.yaml" ;;
        22) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_bimanual_microwave_cook.yaml" ;;
        23) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_bimanual_photograph.yaml" ;;
        24) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_bimanual_unlock_ipad.yaml" ;;
        25) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pick_bucket_task_id.yaml" ;;
        26) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_multirate_h40.yaml" ;;
        27) CONFIG_PATH="configs/train/dexjoco_dp_t_native44_latent_noise.yaml" ;;
        28) CONFIG_PATH="configs/train/dexjoco_dp_native44_observation_latent_v2_repa.yaml" ;;
        29) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pick_bucket_rae_normalized.yaml" ;;
        30) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pick_bucket_target_native44.yaml" ;;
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
VJEPA_PRECOMPUTE_CONFIG="${VJEPA_PRECOMPUTE_CONFIG:-configs/vjepa_extraction/vjepa_precompute.yaml}"
NORMALIZER_MODE="${NORMALIZER_MODE:-auto}"
CACHE_SPLITS_TEXT="${STAGE1_LATENT_CACHE_SPLITS:-train}"
PREFLIGHT_SPLITS="${PREFLIGHT_SPLITS:-train}"
read -r -a CACHE_SPLITS <<< "${CACHE_SPLITS_TEXT}"
read -r -a PREFLIGHT_SPLIT_ARGS <<< "${PREFLIGHT_SPLITS}"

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

# Menu item 27 is an actor-only standalone DP experiment.  Its target cache is
# still produced by the frozen Stage-1 encoder, so resolve a cache-only V2
# companion config and run the same check/precompute/recheck lifecycle.
TRAINING_METHOD="$("${PYTHON_BIN}" - "${CONFIG_PATH}" <<'PY'
import sys
from train.common.config_loader import load_config
print(load_config(sys.argv[1]).get("experiment", {}).get("method", ""))
PY
)"
if [[ "${TRAINING_METHOD}" == "dexjoco_dp_t_native44_latent" ]]; then
    LATENT_CACHE_CONFIG="$("${PYTHON_BIN}" scripts/resolve_latent_dp_cache_config.py --config "${CONFIG_PATH}")"
    if [[ ! -f "${LATENT_CACHE_CONFIG}" ]]; then
        echo "无法生成 latent cache producer 配置: ${LATENT_CACHE_CONFIG}" >&2
        exit 2
    fi
    echo "=========================================================================="
    echo "Standalone native DP latent-space pipeline"
    echo "配置文件: ${CONFIG_PATH}"
    echo "缓存生产配置: ${LATENT_CACHE_CONFIG}"
    echo "条件: actor-only RGB/raw46（无 intent/actor pairing）"
    echo "目标: Stage-1 H30x64 latent；cosine DDPM epsilon prediction"
    echo "=========================================================================="

    if enabled "${RUN_VJEPA_CACHE:-1}"; then
        run_step "[1/6] 检查并补齐离线 V-JEPA feature cache" \
            "${PYTHON_BIN}" -u scripts/precompute_vjepa_features.py \
            --config "${VJEPA_PRECOMPUTE_CONFIG}" \
            --source-config "${LATENT_CACHE_CONFIG}" \
            --use-source-settings \
            --splits "${CACHE_SPLITS[@]}" \
            --resume-from-missing \
            --batch-size "${VJEPA_CACHE_BATCH_SIZE:-2}"
    else
        echo "[1/6] RUN_VJEPA_CACHE=0，跳过 V-JEPA cache。"
    fi

    if enabled "${RUN_STAGE1_LATENT_CACHE:-1}"; then
        LATENT_CACHE_CHECK_CMD=(
            "${PYTHON_BIN}" -u scripts/ensure_stage1_latent_cache_stage2.py
            --config "${LATENT_CACHE_CONFIG}"
            --mode "${STAGE1_LATENT_CACHE_CHECK_MODE:-full}"
            --splits "${CACHE_SPLITS[@]}"
        )
        echo "=========================================================================="
        echo "[2/6] 检查并补齐当前编码器的 Stage-1 latent cache"
        echo "=========================================================================="
        if "${LATENT_CACHE_CHECK_CMD[@]}"; then
            echo "[stage1-latent-cache] 当前编码器缓存已完整，无需预计算。"
        else
            LATENT_CACHE_CHECK_RC=$?
            if [[ "${LATENT_CACHE_CHECK_RC}" -ne 2 && "${LATENT_CACHE_CHECK_RC}" -ne 3 ]]; then
                echo "Stage-1 latent cache 检查失败，退出码: ${LATENT_CACHE_CHECK_RC}" >&2
                exit "${LATENT_CACHE_CHECK_RC}"
            fi
            LATENT_CACHE_OVERWRITE=0
            if [[ "${LATENT_CACHE_CHECK_RC}" -eq 3 ]]; then
                LATENT_CACHE_OVERWRITE=1
                echo "[stage1-latent-cache] 当前命名空间 metadata 不兼容，将覆盖重建。"
            fi
            LATENT_CACHE_BATCH="${STAGE1_LATENT_CACHE_BATCH_SIZE:-512}"
            LATENT_PRECOMPUTE_CMD=(
                "${PYTHON_BIN}" -u scripts/precompute_stage1_latents_stage2.py
                --config "${LATENT_CACHE_CONFIG}"
                --splits "${CACHE_SPLITS[@]}"
                --roles windows
                --device "${STAGE1_LATENT_CACHE_DEVICE:-cuda}"
                --store_dtype "${STAGE1_LATENT_CACHE_STORE_DTYPE:-bfloat16}"
                --amp_dtype "${STAGE1_LATENT_CACHE_AMP_DTYPE:-bfloat16}"
                --batch_size "${LATENT_CACHE_BATCH}"
                --window_batch_size "${STAGE1_LATENT_CACHE_WINDOW_BATCH_SIZE:-${LATENT_CACHE_BATCH}}"
                --encode_batch_size "${STAGE1_LATENT_CACHE_ENCODE_BATCH_SIZE:-512}"
                --loader_workers "${STAGE1_LATENT_CACHE_LOADER_WORKERS:-16}"
                --video_decode_threads "${STAGE1_LATENT_CACHE_VIDEO_DECODE_THREADS:-1}"
                --prefetch_batches "${STAGE1_LATENT_CACHE_PREFETCH_BATCHES:-8}"
                --writer_workers "${STAGE1_LATENT_CACHE_WRITER_WORKERS:-16}"
                --max_pending_writes "${STAGE1_LATENT_CACHE_MAX_PENDING_WRITES:-4096}"
                --empty_cache_every "${STAGE1_LATENT_CACHE_EMPTY_CACHE_EVERY:-200}"
                --profile_every "${STAGE1_LATENT_CACHE_PROFILE_EVERY:-256}"
            )
            if enabled "${TRUST_LEGACY_STAGE1_CHECKPOINT_NORMALIZER:-0}"; then
                LATENT_PRECOMPUTE_CMD+=(--trust_legacy_stage1_checkpoint_normalizer)
            fi
            if enabled "${STAGE1_LATENT_CACHE_NO_AMP:-0}"; then
                LATENT_PRECOMPUTE_CMD+=(--no_amp)
            fi
            LATENT_CACHE_MAX_ATTEMPTS="${STAGE1_LATENT_CACHE_PRECOMPUTE_ATTEMPTS:-4}"
            if ! [[ "${LATENT_CACHE_MAX_ATTEMPTS}" =~ ^[1-9][0-9]*$ ]]; then
                echo "STAGE1_LATENT_CACHE_PRECOMPUTE_ATTEMPTS 必须为正整数" >&2
                exit 2
            fi
            LATENT_CACHE_ATTEMPT=1
            while true; do
                LATENT_RUN_CMD=("${LATENT_PRECOMPUTE_CMD[@]}")
                if [[ "${LATENT_CACHE_OVERWRITE}" -eq 1 ]]; then
                    LATENT_RUN_CMD+=(--overwrite)
                fi
                run_step "生成当前编码器的 Stage-1 latent cache（${LATENT_CACHE_ATTEMPT}/${LATENT_CACHE_MAX_ATTEMPTS}）" \
                    "${LATENT_RUN_CMD[@]}"
                if "${LATENT_CACHE_CHECK_CMD[@]}"; then
                    echo "[stage1-latent-cache] 预计算及完整性校验通过。"
                    break
                else
                    LATENT_CACHE_RECHECK_RC=$?
                fi
                if [[ "${LATENT_CACHE_RECHECK_RC}" -ne 2 && "${LATENT_CACHE_RECHECK_RC}" -ne 3 ]]; then
                    exit "${LATENT_CACHE_RECHECK_RC}"
                fi
                LATENT_CACHE_OVERWRITE=0
                if [[ "${LATENT_CACHE_RECHECK_RC}" -eq 3 ]]; then
                    LATENT_CACHE_OVERWRITE=1
                fi
                if [[ "${LATENT_CACHE_ATTEMPT}" -ge "${LATENT_CACHE_MAX_ATTEMPTS}" ]]; then
                    echo "Stage-1 latent cache 多次补算后仍不完整，停止训练。" >&2
                    exit 2
                fi
                LATENT_CACHE_ATTEMPT=$((LATENT_CACHE_ATTEMPT + 1))
            done
        fi
    else
        echo "[2/6] RUN_STAGE1_LATENT_CACHE=0，跳过 Stage-1 latent cache。"
    fi

    if enabled "${RUN_DATA_PREFLIGHT:-1}"; then
        run_step "[3/6] actor-only 真实数据与 latent cache smoke" \
            "${PYTHON_BIN}" -u -m train.train_dexjoco_native_dp \
            --config "${CONFIG_PATH}" --data-preflight \
            --preflight-batch-size "${PREFLIGHT_BATCH_SIZE:-2}" \
            --preflight-num-workers "${PREFLIGHT_NUM_WORKERS:-0}"
    else
        echo "[3/6] RUN_DATA_PREFLIGHT=0，跳过数据 smoke。"
    fi
    if enabled "${RUN_MODEL_PREFLIGHT:-1}"; then
        run_step "[4/6] standalone latent DP 模型/checkpoint dry-run" \
            "${PYTHON_BIN}" -u -m train.train_dexjoco_native_dp \
            --config "${CONFIG_PATH}" --dry-run
    else
        echo "[4/6] RUN_MODEL_PREFLIGHT=0，跳过模型 dry-run。"
    fi
    echo "[5/6] 缓存命名空间、数据与模型前置检查完成。"
    if enabled "${START_TRAINING:-1}"; then
        run_step "[6/6] 启动 standalone latent DP 正式训练" \
            "${PYTHON_BIN}" -u -m train.train_dexjoco_native_dp \
            --config "${CONFIG_PATH}"
    else
        echo "[6/6] START_TRAINING=0，准备和校验已完成，不启动正式训练。"
    fi
    exit 0
fi

echo "=========================================================================="
echo "V2 Stage-2 端到端训练流水线"
echo "配置文件: ${CONFIG_PATH}"
echo "配置来源: ${CONFIG_SELECTION_SOURCE}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
"${PYTHON_BIN}" - "${CONFIG_PATH}" <<'PY'
import sys
from train.common.config_loader import load_config

cfg = load_config(sys.argv[1])
runtime = dict(cfg.get("runtime", {}))
task_normalizer = dict(cfg.get("data", {}).get("task_normalizer", {}))
print("training_route: baseline")
print("checkpoint_output_dir: " + str(runtime.get("checkpoint_dir", "<config default>")))
print(
    "normalizer_scope: "
    + ("per-task" if bool(task_normalizer.get("enabled", False)) else "global")
)
PY
echo "=========================================================================="

if enabled "${RUN_NORMALIZER:-1}"; then
    ACTION_NORMALIZER_REPRESENTATION="$("${PYTHON_BIN}" - "${CONFIG_PATH}" <<'PY'
import sys
from dataset.action_preprocessing import resolve_action_normalizer_representation
from train.common.config_loader import load_config

print(resolve_action_normalizer_representation(load_config(sys.argv[1]).get("data", {})))
PY
)"
    if [[ "${ACTION_NORMALIZER_REPRESENTATION}" == "dexjoco_native44" ]]; then
        run_step "[1/6] 校验 native44 action normalizer 与 D324 state normalizer" \
            "${PYTHON_BIN}" -c '
import sys
from dataset.action_preprocessing import load_action_normalizer_stats, require_action_normalizer_stats
from train.common.config_loader import load_config

cfg = load_config(sys.argv[1])
data = dict(cfg.get("data", {}))
action_path = data.get("statistics_path")
state_path = data.get("state_statistics_path")
if not action_path or not state_path:
    raise ValueError("native44 Stage-2 requires data.statistics_path and data.state_statistics_path")
require_action_normalizer_stats(
    load_action_normalizer_stats(action_path),
    representation="dexjoco_native44",
    stats_path=action_path,
)
require_action_normalizer_stats(
    load_action_normalizer_stats(state_path),
    representation="absolute_d324",
    stats_path=state_path,
)
print(f"[normalizer] native44 action PASS: {action_path}")
print(f"[normalizer] D324 state PASS: {state_path}")
' "${CONFIG_PATH}"
    else
        NORMALIZER_CMD=(
            "${PYTHON_BIN}" -u scripts/prepare_v2_normalizers.py
            --config "${CONFIG_PATH}"
            --mode "${NORMALIZER_MODE}"
            --split "${NORMALIZER_SPLIT:-train}"
        )
        if [[ -n "${NORMALIZER_MAX_SAMPLES:-}" ]]; then
            NORMALIZER_CMD+=(--max-samples "${NORMALIZER_MAX_SAMPLES}")
        fi
        run_step "[1/6] 按 task 准备并校验 action/state D324 normalizer" "${NORMALIZER_CMD[@]}"
    fi
else
    echo "[1/6] RUN_NORMALIZER=0，跳过 normalizer 准备。"
fi

if enabled "${RUN_VJEPA_CACHE:-1}"; then
    mapfile -t VJEPA_ROLES < <("${PYTHON_BIN}" - "${CONFIG_PATH}" <<'PY'
import sys
from train.common.config_loader import load_config

roles = dict(load_config(sys.argv[1]).get("data", {}).get("role_temporal_sampling", {}))
for role in ("intent", "actor", "target"):
    if role in roles:
        print(role)
PY
    )
    if [[ "${#VJEPA_ROLES[@]}" -eq 0 ]]; then
        VJEPA_ROLES=("")
    fi
    for VJEPA_ROLE in "${VJEPA_ROLES[@]}"; do
        VJEPA_CMD=(
            "${PYTHON_BIN}" -u scripts/precompute_vjepa_features.py
            --config "${VJEPA_PRECOMPUTE_CONFIG}"
            --source-config "${CONFIG_PATH}"
            --use-source-settings
            --splits "${CACHE_SPLITS[@]}"
            --resume-from-missing
            # 高配 GPU 默认同时编码两个 episode；显存不足时可设 VJEPA_CACHE_BATCH_SIZE=1。
            --batch-size "${VJEPA_CACHE_BATCH_SIZE:-2}"
        )
        if [[ -n "${VJEPA_ROLE}" ]]; then
            VJEPA_CMD+=(--role "${VJEPA_ROLE}")
        fi
        run_step "[2/6] 检查并补齐离线 V-JEPA feature cache ${VJEPA_ROLE:+(${VJEPA_ROLE})}" "${VJEPA_CMD[@]}"
    done
else
    echo "[2/6] RUN_VJEPA_CACHE=0，跳过 V-JEPA cache。"
fi

if enabled "${RUN_STAGE1_LATENT_CACHE:-1}"; then
    CACHE_CHECK_CMD=(
        "${PYTHON_BIN}" -u scripts/ensure_stage1_latent_cache_stage2.py
        --config "${CONFIG_PATH}"
        --mode "${STAGE1_LATENT_CACHE_CHECK_MODE:-full}"
        --splits "${CACHE_SPLITS[@]}"
    )
    echo "=========================================================================="
    echo "[3/6] 检查并补齐 Stage-1 latent cache"
    echo "=========================================================================="
    if "${CACHE_CHECK_CMD[@]}"; then
        echo "[stage1-latent-cache] 已完整，无需预计算。"
    else
        CACHE_CHECK_RC=$?
        if [[ "${CACHE_CHECK_RC}" -ne 2 && "${CACHE_CHECK_RC}" -ne 3 ]]; then
            echo "Stage-1 latent cache 检查失败，退出码: ${CACHE_CHECK_RC}" >&2
            exit "${CACHE_CHECK_RC}"
        fi
        STAGE1_CACHE_FORCE_OVERWRITE=0
        if [[ "${CACHE_CHECK_RC}" -eq 3 ]]; then
            STAGE1_CACHE_FORCE_OVERWRITE=1
            echo "[stage1-latent-cache] 检测到 metadata/normalizer 不兼容，将覆盖重建缓存。"
        fi
        STAGE1_CACHE_BASE_BATCH="${STAGE1_LATENT_CACHE_BATCH_SIZE:-512}"
        STAGE1_CACHE_WINDOW_BATCH="${STAGE1_LATENT_CACHE_WINDOW_BATCH_SIZE:-${STAGE1_CACHE_BASE_BATCH}}"
        if "${PYTHON_BIN}" -c '
import sys
from train.common.config_loader import load_config

cfg = load_config(sys.argv[1])
mode = str(cfg.get("data", {}).get("actor_visual_precompute", "cached_vjepa")).lower()
policy_variant = str(cfg.get("experiment", {}).get("policy_variant", "latent_dit"))
# native_observation_latent_dit 的 window cache 只编码 Stage-1 target latent；
# Actor 的两帧 RGB/raw46 在 Stage-2 训练时在线使用，不参与这里的 ViT-L 编码。
needs_online_actor_encode = (
    mode == "online_vjepa_two_frames"
    and policy_variant != "native_observation_latent_dit"
)
raise SystemExit(0 if needs_online_actor_encode else 1)
' "${CONFIG_PATH}"; then
            # 两帧 Actor 分支在线运行 ViT-L/384；高配 GPU 默认使用 64 提高饱和度，
            # 显存不足时可设 STAGE1_LATENT_CACHE_WINDOW_BATCH_SIZE=8 回退。
            STAGE1_CACHE_WINDOW_BATCH="${STAGE1_LATENT_CACHE_WINDOW_BATCH_SIZE:-64}"
        fi
        PRECOMPUTE_CMD=(
            "${PYTHON_BIN}" -u scripts/precompute_stage1_latents_stage2.py
            --config "${CONFIG_PATH}"
            --splits "${CACHE_SPLITS[@]}"
            # Cache generation requires the frozen V-JEPA/Stage-1 encoders.
            # Fail loudly if CUDA is unavailable instead of silently spending
            # hours in the device=auto CPU fallback.
            --device "${STAGE1_LATENT_CACHE_DEVICE:-cuda}"
            --store_dtype "${STAGE1_LATENT_CACHE_STORE_DTYPE:-bfloat16}"
            --amp_dtype "${STAGE1_LATENT_CACHE_AMP_DTYPE:-bfloat16}"
            # 面向高配机器的默认吞吐参数；仍可用同名环境变量按需覆盖。
            --batch_size "${STAGE1_CACHE_BASE_BATCH}"
            --intent_batch_size "${STAGE1_LATENT_CACHE_INTENT_BATCH_SIZE:-32}"
            --window_batch_size "${STAGE1_CACHE_WINDOW_BATCH}"
            --encode_batch_size "${STAGE1_LATENT_CACHE_ENCODE_BATCH_SIZE:-512}"
            --loader_workers "${STAGE1_LATENT_CACHE_LOADER_WORKERS:-16}"
            # Decord already runs behind threaded sample loading. Keep each
            # FFmpeg reader single-threaded to avoid nested decoder contention.
            --video_decode_threads "${STAGE1_LATENT_CACHE_VIDEO_DECODE_THREADS:-1}"
            --prefetch_batches "${STAGE1_LATENT_CACHE_PREFETCH_BATCHES:-8}"
            --writer_workers "${STAGE1_LATENT_CACHE_WRITER_WORKERS:-16}"
            --max_pending_writes "${STAGE1_LATENT_CACHE_MAX_PENDING_WRITES:-4096}"
            --empty_cache_every "${STAGE1_LATENT_CACHE_EMPTY_CACHE_EVERY:-200}"
            --profile_every "${STAGE1_LATENT_CACHE_PROFILE_EVERY:-256}"
        )
        if enabled "${TRUST_LEGACY_STAGE1_CHECKPOINT_NORMALIZER:-0}"; then
            PRECOMPUTE_CMD+=(--trust_legacy_stage1_checkpoint_normalizer)
        fi
        if enabled "${STAGE1_LATENT_CACHE_NO_AMP:-0}"; then
            PRECOMPUTE_CMD+=(--no_amp)
        fi
        if [[ -n "${STAGE1_LATENT_CACHE_ROLES:-}" ]]; then
            read -r -a CACHE_ROLES <<< "${STAGE1_LATENT_CACHE_ROLES}"
            PRECOMPUTE_CMD+=(--roles "${CACHE_ROLES[@]}")
        fi
        if [[ -n "${STAGE1_LATENT_CACHE_WINDOW_STRIDE:-}" ]]; then
            PRECOMPUTE_CMD+=(--window_stride "${STAGE1_LATENT_CACHE_WINDOW_STRIDE}")
        fi
        if enabled "${STAGE1_LATENT_CACHE_PROFILE_CUDA_SYNC:-0}"; then
            PRECOMPUTE_CMD+=(--profile_cuda_sync)
        fi

        # 首次大规模预计算偶尔可能因为异步写盘收尾、单文件写入失败等原因，
        # 在完成后仍留下少量缺失项。旧逻辑的二次检查位于 set -e 环境中，
        # 返回 2 时会直接结束整个一键脚本；用户再次启动时才会 resume 补齐。
        # 这里显式处理返回码并自动 resume，缓存完整后继续后续训练步骤。
        STAGE1_CACHE_MAX_ATTEMPTS="${STAGE1_LATENT_CACHE_PRECOMPUTE_ATTEMPTS:-4}"
        if ! [[ "${STAGE1_CACHE_MAX_ATTEMPTS}" =~ ^[1-9][0-9]*$ ]]; then
            echo "STAGE1_LATENT_CACHE_PRECOMPUTE_ATTEMPTS 必须为正整数，当前值: ${STAGE1_CACHE_MAX_ATTEMPTS}" >&2
            exit 2
        fi

        STAGE1_CACHE_ATTEMPT=1
        while true; do
            RUN_PRECOMPUTE_CMD=("${PRECOMPUTE_CMD[@]}")
            if [[ "${STAGE1_CACHE_FORCE_OVERWRITE}" -eq 1 ]]; then
                RUN_PRECOMPUTE_CMD+=(--overwrite)
            fi
            run_step \
                "生成缺失的 Stage-1 latent cache（第 ${STAGE1_CACHE_ATTEMPT}/${STAGE1_CACHE_MAX_ATTEMPTS} 次）" \
                "${RUN_PRECOMPUTE_CMD[@]}"

            echo "=========================================================================="
            echo "预计算完成，重新完整校验 Stage-1 latent cache"
            echo "=========================================================================="
            if "${CACHE_CHECK_CMD[@]}"; then
                echo "[stage1-latent-cache] 预计算与完整性校验通过，继续执行后续训练流水线。"
                break
            else
                # 必须在 else 内立刻保存条件命令的状态；离开 if 复合语句后
                # 再读取 $? 会丢失 ensure 脚本返回的 2。
                CACHE_RECHECK_RC=$?
            fi

            if [[ "${CACHE_RECHECK_RC}" -ne 2 && "${CACHE_RECHECK_RC}" -ne 3 ]]; then
                echo "Stage-1 latent cache 二次校验异常，退出码: ${CACHE_RECHECK_RC}" >&2
                exit "${CACHE_RECHECK_RC}"
            fi
            if [[ "${CACHE_RECHECK_RC}" -eq 3 ]]; then
                STAGE1_CACHE_FORCE_OVERWRITE=1
            else
                STAGE1_CACHE_FORCE_OVERWRITE=0
            fi
            if [[ "${STAGE1_CACHE_ATTEMPT}" -ge "${STAGE1_CACHE_MAX_ATTEMPTS}" ]]; then
                echo "Stage-1 latent cache 在 ${STAGE1_CACHE_MAX_ATTEMPTS} 次预计算后仍不完整，停止启动训练。" >&2
                exit 2
            fi

            STAGE1_CACHE_ATTEMPT=$((STAGE1_CACHE_ATTEMPT + 1))
            echo "[stage1-latent-cache] 仍有缺失项，将自动 resume 补齐（下一次 ${STAGE1_CACHE_ATTEMPT}/${STAGE1_CACHE_MAX_ATTEMPTS}）。"
        done
    fi
else
    echo "[3/6] RUN_STAGE1_LATENT_CACHE=0，跳过 Stage-1 latent cache。"
fi

if enabled "${RUN_DATA_PREFLIGHT:-1}"; then
    run_step "[4/6] 真实训练数据、cache 与 collator smoke" \
        "${PYTHON_BIN}" -u scripts/preflight_v2_data.py \
        --config "${CONFIG_PATH}" \
        --splits "${PREFLIGHT_SPLIT_ARGS[@]}" \
        --batch-size "${PREFLIGHT_BATCH_SIZE:-1}" \
        --num-workers "${PREFLIGHT_NUM_WORKERS:-0}"
else
    echo "[4/6] RUN_DATA_PREFLIGHT=0，跳过数据 smoke。"
fi

if enabled "${RUN_MODEL_PREFLIGHT:-1}"; then
    MODEL_PREFLIGHT_CMD=(
        "${PYTHON_BIN}" -u -m train.train
        --config "${CONFIG_PATH}"
        --dry-run
    )
    if enabled "${TRUST_LEGACY_STAGE1_CHECKPOINT_NORMALIZER:-0}"; then
        MODEL_PREFLIGHT_CMD+=(--trust_legacy_stage1_checkpoint_normalizer)
    fi
    run_step "[5/6] 配置、模型与 Stage-1 checkpoint dry-run" "${MODEL_PREFLIGHT_CMD[@]}"
else
    echo "[5/6] RUN_MODEL_PREFLIGHT=0，跳过模型 dry-run。"
fi

if enabled "${START_TRAINING:-1}"; then
    echo "=========================================================================="
    echo "[6/6] 所有前置步骤通过，启动 Stage-2 正式训练"
    echo "=========================================================================="
    AUTO_STAGE1_LATENT_CACHE=0 CONFIG_PATH="${CONFIG_PATH}" bash scripts/run_train_v2_stage2.sh
else
    echo "[6/6] START_TRAINING=0，准备和校验已完成，不启动正式训练。"
fi
