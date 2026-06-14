#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASKS="${TASKS:-open_drawer slide_block_to_target turn_tap}"
GPU="${GPU:-0,1}"
NUM_GPUS="${NUM_GPUS:-2}"
SMOKE_STEPS="${SMOKE_STEPS:-5}"
BATCH_SIZE="${BATCH_SIZE:-8}"
LOG_EVERY="${LOG_EVERY:-1}"
SAVE_EVERY="${SAVE_EVERY:-0}"
EVAL_EVERY="${EVAL_EVERY:-0}"
DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE:-64}"
STAMP="${STAMP:-$(date '+%Y%m%d_%H%M%S')}"
SMOKE_ROOT="${SMOKE_ROOT:-/raid/home/than/vla_open_slide_turn_three_experiments_20260525/smoke_${STAMP}}"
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

log "Smoke testing open/slide/turn experiments"
log "TASKS=${TASKS}"
log "GPU=${GPU} NUM_GPUS=${NUM_GPUS} SMOKE_STEPS=${SMOKE_STEPS} BATCH_SIZE=${BATCH_SIZE}"
log "SMOKE_ROOT=${SMOKE_ROOT}"

run_smoke "exp1_discrete_current_only" \
  env \
    TASKS="${TASKS}" \
    DATA_ROOT="/raid/home/than/vla_tgm_abs_bins_open_slide_turn_3tasks100val25_current_patch_20260525" \
    RUN_ROOT="${SMOKE_ROOT}/exp1_discrete_current_only" \
    GPU="${GPU}" \
    NUM_GPUS="${NUM_GPUS}" \
    MAX_STEPS="${SMOKE_STEPS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    SAVE_EVERY="${SAVE_EVERY}" \
    LOG_EVERY="${LOG_EVERY}" \
    EVAL_EVERY="${EVAL_EVERY}" \
    DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE}" \
    TRAIN_DETACH=0 \
    bash "${SCRIPT_DIR}/run_stage1_tgm_clean3tasks_current_patch.sh"

run_smoke "exp2_lift3d_continuous_keypoint_only" \
  env \
    TASKS="${TASKS}" \
    DATA_ROOT="/raid/home/than/vla_lift3d_open_slide_turn_keypoint_only_continuous_3tasks100val25_current_patch_20260525" \
    RUN_ROOT="${SMOKE_ROOT}/exp2_lift3d_continuous_keypoint_only" \
    GPU="${GPU}" \
    NUM_GPUS="${NUM_GPUS}" \
    MAX_STEPS="${SMOKE_STEPS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    SAVE_EVERY="${SAVE_EVERY}" \
    LOG_EVERY="${LOG_EVERY}" \
    EVAL_EVERY="${EVAL_EVERY}" \
    DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE}" \
    START_TRAIN=1 \
    bash "${SCRIPT_DIR}/run_lift3d_keypoint_only_continuous_baseline.sh"

run_smoke "exp3_discrete_current_plus_gt_last_frame_goal" \
  env \
    TASKS="${TASKS}" \
    DATA_ROOT="/raid/home/than/vla_tgm_abs_bins_open_slide_turn_3tasks100val25_current_goal_patch_20260525" \
    RUN_ROOT="${SMOKE_ROOT}/exp3_discrete_current_goal" \
    GPU="${GPU}" \
    NUM_GPUS="${NUM_GPUS}" \
    MAX_STEPS="${SMOKE_STEPS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    SAVE_EVERY="${SAVE_EVERY}" \
    LOG_EVERY="${LOG_EVERY}" \
    EVAL_EVERY="${EVAL_EVERY}" \
    DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE}" \
    TRAIN_DETACH=0 \
    GOAL_FRAME=last_frame \
    bash "${SCRIPT_DIR}/run_stage1_tgm_open_slide_turn_current_goal_patch.sh"

log "All smoke tests finished."
