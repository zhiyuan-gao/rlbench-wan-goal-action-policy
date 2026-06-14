#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
load_config "${1:-}"
repo_cd

METHODS="${METHODS:-main}"
SMOKE_STEPS="${SMOKE_STEPS:-5}"
SMOKE_GPU="${SMOKE_GPU:-0}"

for method in ${METHODS}; do
  method_settings "${method}"
  action_dir="${TRAIN_BASE}/${ACTION_CACHE_NAME}"
  feature_dir="${TRAIN_BASE}/event_ordinary_text_cache_n16"
  video_latent_dir="${TRAIN_BASE}/wan_raw_hidden_block${WAN_BLOCK_INDEX}_event_start_ordinary_replan"
  run_root="${RUN_ROOT}/runs/smoke_${METHOD_KEY}_$(date +%Y%m%d_%H%M%S)"

  echo "Smoke train: ${METHOD_TITLE}"
  ACTION_DIR="${action_dir}" \
  FEATURE_DIR="${feature_dir}" \
  VIDEO_LATENT_DIR="${video_latent_dir}" \
  RUN_ROOT="${run_root}" \
  MAX_STEPS="${SMOKE_STEPS}" \
  BATCH_SIZE="2" \
  SAVE_EVERY="${SMOKE_STEPS}" \
  LOG_EVERY="1" \
  EVAL_EVERY="0" \
  GPU="${SMOKE_GPU}" \
  NUM_GPUS="1" \
  NUM_WORKERS="0" \
  PREFETCH_FACTOR="2" \
  PERSISTENT_WORKERS="0" \
  PIN_MEMORY="1" \
  HEAD_TYPE="diffusion" \
  TASK_SAMPLING="row_uniform" \
  PROPRIO_MODE="${PROPRIO_MODE}" \
  ACTION_HORIZON="${ACTION_HORIZON}" \
  EXECUTE_HORIZON="${EXECUTE_HORIZON}" \
  VIDEO_HORIZON="${VIDEO_HORIZON}" \
  MAX_COND_TOKENS="${MAX_COND_TOKENS}" \
  VIDEO_ADAPTER="${VIDEO_ADAPTER}" \
  VIDEO_ADAPTER_TOKENS="${VIDEO_ADAPTER_TOKENS}" \
  VIDEO_ADAPTER_LAYERS="${VIDEO_ADAPTER_LAYERS}" \
  VIDEO_ADAPTER_HEADS="${VIDEO_ADAPTER_HEADS}" \
  VIDEO_ADAPTER_FF_MULT="${VIDEO_ADAPTER_FF_MULT}" \
  VIDEO_ADAPTER_FRAMES="${VIDEO_ADAPTER_FRAMES}" \
  VIDEO_ADAPTER_VPP_TEMPORAL="${VIDEO_ADAPTER_VPP_TEMPORAL}" \
  VIDEO_ADAPTER_COND_RANK="${VIDEO_ADAPTER_COND_RANK}" \
    bash "${REPO_ROOT}/scripts/train_selected10_wallwm_event_wan_vpp_h3.sh"
done
