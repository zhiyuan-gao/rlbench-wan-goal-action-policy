#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

GPU="${GPU:-0,1}"
NUM_GPUS="${NUM_GPUS:-2}"
SMOKE_STEPS="${SMOKE_STEPS:-5}"
BATCH_SIZE="${BATCH_SIZE:-8}"
LOG_EVERY="${LOG_EVERY:-1}"
SAVE_EVERY="${SAVE_EVERY:-0}"
EVAL_EVERY="${EVAL_EVERY:-0}"
DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE:-64}"
STAMP="${STAMP:-$(date '+%Y%m%d_%H%M%S')}"
SMOKE_ROOT="${SMOKE_ROOT:-/raid/home/than/vla_future_last_two_experiments_20260526/smoke_${STAMP}}"
LOG_DIR="${SMOKE_ROOT}/logs"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/smoke.log}"

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG_PATH}") 2>&1

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

run_smoke() {
  local name="$1"
  shift
  log "========== SMOKE START ${name} =========="
  "$@"
  log "========== SMOKE DONE ${name} =========="
}

log "Smoke testing future-last experiments"
log "GPU=${GPU} NUM_GPUS=${NUM_GPUS} SMOKE_STEPS=${SMOKE_STEPS} BATCH_SIZE=${BATCH_SIZE}"
log "SMOKE_ROOT=${SMOKE_ROOT}"

run_smoke "exp1_future_last_open_slide_turn" \
  env \
    TASKS="open_drawer slide_block_to_target turn_tap" \
    DATA_ROOT="${SMOKE_ROOT}/exp1_data" \
    RUN_ROOT="${SMOKE_ROOT}/exp1_future_last_open_slide_turn" \
    TRAIN_PER_TASK=3 \
    VAL_PER_TASK=1 \
    FUTURE_VIDEO_END=episode_last \
    VIDEO_HORIZON=15 \
    XYZ_BINS=100 \
    GPU="${GPU}" \
    NUM_GPUS="${NUM_GPUS}" \
    MAX_STEPS="${SMOKE_STEPS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    SAVE_EVERY="${SAVE_EVERY}" \
    LOG_EVERY="${LOG_EVERY}" \
    EVAL_EVERY="${EVAL_EVERY}" \
    DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE}" \
    TRAIN_DETACH=0 \
    FORCE_PREP=1 \
    bash "${SCRIPT_DIR}/run_stage1_tgm_future_last_patch_pooled.sh"

run_smoke "exp2_future_last_open_slide_push_restricted" \
  env \
    TASKS="open_drawer slide_block_to_target push_buttons" \
    DATA_ROOT="${SMOKE_ROOT}/exp2_data" \
    RUN_ROOT="${SMOKE_ROOT}/exp2_future_last_open_slide_push_restricted" \
    TRAIN_PER_TASK=3 \
    VAL_PER_TASK=1 \
    TRAIN_PER_TASK_OVERRIDES="push_buttons=9" \
    VAL_PER_TASK_OVERRIDES="push_buttons=3" \
    TASK_VARIATION_FILTERS="push_buttons:0-2" \
    FUTURE_VIDEO_END=episode_last \
    VIDEO_HORIZON=15 \
    XYZ_BINS=100 \
    GPU="${GPU}" \
    NUM_GPUS="${NUM_GPUS}" \
    MAX_STEPS="${SMOKE_STEPS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    SAVE_EVERY="${SAVE_EVERY}" \
    LOG_EVERY="${LOG_EVERY}" \
    EVAL_EVERY="${EVAL_EVERY}" \
    DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE}" \
    TRAIN_DETACH=0 \
    FORCE_PREP=1 \
    bash "${SCRIPT_DIR}/run_stage1_tgm_future_last_patch_pooled.sh"

log "All future-last smoke tests finished."
