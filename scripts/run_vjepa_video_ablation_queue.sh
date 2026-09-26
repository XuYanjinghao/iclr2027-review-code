#!/usr/bin/env bash
# Run the three selected V-JEPA 2.1 caches sequentially and resume safely.

set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
log_dir="${project_dir}/logs/vjepa_video_precompute"
queue_log="${log_dir}/selected_three_queue.log"
mkdir -p "${log_dir}"
cd "${project_dir}"

# Reduce allocator fragmentation across variable-length video batches.
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

configs=(
  "configs/vjepa_extraction/vjepa_video_precompute_2fps_8x8.yaml"
  "configs/vjepa_extraction/vjepa_video_precompute_2fps_12x12.yaml"
  "configs/vjepa_extraction/vjepa_video_precompute_4fps_8x8.yaml"
)

printf '[%s] queue_start configs=%s\n' \
  "$(date --iso-8601=seconds)" "${configs[*]}" | tee -a "${queue_log}"

for config in "${configs[@]}"; do
  run_name="$(basename "${config}" .yaml)"
  run_log="${log_dir}/${run_name}.log"
  printf '[%s] run_start config=%s\n' \
    "$(date --iso-8601=seconds)" "${config}" | tee -a "${queue_log}"
  conda run --no-capture-output -n dex_env \
    python -u scripts/precompute_vjepa_video_features.py \
    --config "${config}" 2>&1 | tee -a "${run_log}"
  printf '[%s] run_complete config=%s\n' \
    "$(date --iso-8601=seconds)" "${config}" | tee -a "${queue_log}"
done

printf '[%s] queue_complete\n' "$(date --iso-8601=seconds)" | tee -a "${queue_log}"
