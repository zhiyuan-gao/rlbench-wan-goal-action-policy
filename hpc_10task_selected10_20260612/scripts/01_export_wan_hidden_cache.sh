#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
load_config "${1:-}"
repo_cd

ACTION_DIR="${TRAIN_BASE}/action_cache_event_ordinary_absolute7_h3_n16"
OUT_DIR="${TRAIN_BASE}/wan_raw_hidden_block${WAN_BLOCK_INDEX}_event_start_ordinary_replan"
LOG_DIR="${TRAIN_BASE}/logs"
mkdir -p "${LOG_DIR}"
LOG_PATH="${LOG_DIR}/export_wan_block${WAN_BLOCK_INDEX}_10task.log"

ensure_file "${ACTION_DIR}/sample_index.jsonl"

extra_args=(--resume)
if [[ "${OVERWRITE_WAN_CACHE:-0}" == "1" ]]; then
  extra_args=(--overwrite)
fi

echo "Exporting 10-task Wan hidden cache"
echo "  ACTION_DIR=${ACTION_DIR}"
echo "  OUT_DIR=${OUT_DIR}"
echo "  WAN_EXPORT_GPU=${WAN_EXPORT_GPU}"

CUDA_VISIBLE_DEVICES="${WAN_EXPORT_GPU}" PYTHONUNBUFFERED=1 "${WAN_PYTHON}" \
  "${REPO_ROOT}/data/export_wan_hstack_raw_hidden_cache.py" \
  --action-dir "${ACTION_DIR}" \
  --out-dir "${OUT_DIR}" \
  --sample-kind adjusted_event \
  --sample-kind event_ordinary_frame \
  --sample-kind event_replan_keypoint \
  --base-model "${WAN_BASE_MODEL}" \
  --lora-dir "${WAN_LORA_DIR}" \
  --block-index "${WAN_BLOCK_INDEX}" \
  --num-inference-steps "${WAN_NUM_INFERENCE_STEPS}" \
  --guidance-scale "${WAN_GUIDANCE_SCALE}" \
  --lora-scale "${WAN_LORA_SCALE}" \
  --device-map "${WAN_DEVICE_MAP}" \
  --dtype "${WAN_DTYPE}" \
  --save-dtype "${WAN_SAVE_DTYPE}" \
  --prompt-field "${WAN_PROMPT_FIELD}" \
  --seed "${WAN_SEED:-0}" \
  --progress-every "${PROGRESS_EVERY:-50}" \
  "${extra_args[@]}" \
  2>&1 | tee "${LOG_PATH}"

"${WAN_PYTHON}" "${REPO_ROOT}/data/validate_video_latent_cache.py" \
  --latent-dir "${OUT_DIR}" \
  --action-dir "${ACTION_DIR}" \
  2>&1 | tee -a "${LOG_PATH}"

echo "Done: ${OUT_DIR}"
