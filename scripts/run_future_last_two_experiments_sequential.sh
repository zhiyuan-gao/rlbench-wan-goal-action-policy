#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

GPU="${GPU:-0,1}"
NUM_GPUS="${NUM_GPUS:-2}"
MAX_STEPS="${MAX_STEPS:-80000}"
BATCH_SIZE="${BATCH_SIZE:-24}"
SAVE_EVERY="${SAVE_EVERY:-5000}"
LOG_EVERY="${LOG_EVERY:-100}"
EVAL_EVERY="${EVAL_EVERY:-0}"
DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE:-64}"
STAMP="${STAMP:-$(date '+%Y%m%d_%H%M%S')}"

ORCH_ROOT="${ORCH_ROOT:-/raid/home/than/vla_future_last_two_experiments_20260526}"
FULL_RUN_ROOT="${FULL_RUN_ROOT:-${ORCH_ROOT}/full_${STAMP}}"
LOG_DIR="${ORCH_ROOT}/logs"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/sequential_${STAMP}.log}"

mkdir -p "${LOG_DIR}" "${FULL_RUN_ROOT}"
exec > >(tee -a "${LOG_PATH}") 2>&1

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

run_experiment() {
  local name="$1"
  shift
  log "========== START ${name} =========="
  "$@"
  log "========== DONE ${name} =========="
}

log "Sequential future-last experiments"
log "REPO_ROOT=${REPO_ROOT}"
log "GPU=${GPU} NUM_GPUS=${NUM_GPUS} MAX_STEPS=${MAX_STEPS} BATCH_SIZE=${BATCH_SIZE}"
log "FULL_RUN_ROOT=${FULL_RUN_ROOT}"

run_experiment "exp1_future_last_open_slide_turn" \
  env \
    TASKS="open_drawer slide_block_to_target turn_tap" \
    DATA_ROOT="${FULL_RUN_ROOT}/exp1_data" \
    RUN_ROOT="${FULL_RUN_ROOT}/exp1_future_last_open_slide_turn" \
    TRAIN_PER_TASK=100 \
    VAL_PER_TASK=25 \
    FUTURE_VIDEO_END=episode_last \
    VIDEO_HORIZON=15 \
    XYZ_BINS=100 \
    GPU="${GPU}" \
    NUM_GPUS="${NUM_GPUS}" \
    MAX_STEPS="${MAX_STEPS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    SAVE_EVERY="${SAVE_EVERY}" \
    LOG_EVERY="${LOG_EVERY}" \
    EVAL_EVERY="${EVAL_EVERY}" \
    DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE}" \
    TRAIN_DETACH=0 \
    bash "${SCRIPT_DIR}/run_stage1_tgm_future_last_patch_pooled.sh"

run_experiment "exp2_future_last_open_slide_push_restricted" \
  env \
    TASKS="open_drawer slide_block_to_target push_buttons" \
    DATA_ROOT="${FULL_RUN_ROOT}/exp2_data" \
    RUN_ROOT="${FULL_RUN_ROOT}/exp2_future_last_open_slide_push_restricted" \
    TRAIN_PER_TASK=100 \
    VAL_PER_TASK=25 \
    TRAIN_PER_TASK_OVERRIDES="push_buttons=72" \
    VAL_PER_TASK_OVERRIDES="push_buttons=24" \
    TASK_VARIATION_FILTERS="push_buttons:0-23" \
    FUTURE_VIDEO_END=episode_last \
    VIDEO_HORIZON=15 \
    XYZ_BINS=100 \
    GPU="${GPU}" \
    NUM_GPUS="${NUM_GPUS}" \
    MAX_STEPS="${MAX_STEPS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    SAVE_EVERY="${SAVE_EVERY}" \
    LOG_EVERY="${LOG_EVERY}" \
    EVAL_EVERY="${EVAL_EVERY}" \
    DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE}" \
    TRAIN_DETACH=0 \
    bash "${SCRIPT_DIR}/run_stage1_tgm_future_last_patch_pooled.sh"

log "Both future-last experiments finished."
