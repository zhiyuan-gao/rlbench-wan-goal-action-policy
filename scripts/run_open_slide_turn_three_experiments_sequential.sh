#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TASKS="${TASKS:-open_drawer slide_block_to_target turn_tap}"
GPU="${GPU:-0,1}"
NUM_GPUS="${NUM_GPUS:-2}"
MAX_STEPS="${MAX_STEPS:-80000}"
BATCH_SIZE="${BATCH_SIZE:-24}"
SAVE_EVERY="${SAVE_EVERY:-5000}"
LOG_EVERY="${LOG_EVERY:-100}"
EVAL_EVERY="${EVAL_EVERY:-0}"
DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE:-64}"
STAMP="${STAMP:-$(date '+%Y%m%d_%H%M%S')}"

ORCH_ROOT="${ORCH_ROOT:-/raid/home/than/vla_open_slide_turn_three_experiments_20260525}"
FULL_RUN_ROOT="${FULL_RUN_ROOT:-${ORCH_ROOT}/full_${STAMP}}"
LOG_DIR="${ORCH_ROOT}/logs"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/sequential_${STAMP}.log}"

mkdir -p "${LOG_DIR}"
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

log "Sequential open/slide/turn experiments"
log "REPO_ROOT=${REPO_ROOT}"
log "TASKS=${TASKS}"
log "GPU=${GPU} NUM_GPUS=${NUM_GPUS} MAX_STEPS=${MAX_STEPS} BATCH_SIZE=${BATCH_SIZE}"
log "EVAL_EVERY=${EVAL_EVERY}"
log "FULL_RUN_ROOT=${FULL_RUN_ROOT}"

run_experiment "exp1_discrete_100bins_current_patch" \
  env \
    TASKS="${TASKS}" \
    DATA_ROOT="/raid/home/than/vla_tgm_abs_bins_open_slide_turn_3tasks100val25_current_patch_20260525" \
    RUN_ROOT="${FULL_RUN_ROOT}/exp1_discrete_current_only" \
    GPU="${GPU}" \
    NUM_GPUS="${NUM_GPUS}" \
    MAX_STEPS="${MAX_STEPS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    SAVE_EVERY="${SAVE_EVERY}" \
    LOG_EVERY="${LOG_EVERY}" \
    EVAL_EVERY="${EVAL_EVERY}" \
    DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE}" \
    TRAIN_DETACH=0 \
    bash "${SCRIPT_DIR}/run_stage1_tgm_clean3tasks_current_patch.sh"

run_experiment "exp2_lift3d_continuous_keypoint_only_current_patch" \
  env \
    TASKS="${TASKS}" \
    DATA_ROOT="/raid/home/than/vla_lift3d_open_slide_turn_keypoint_only_continuous_3tasks100val25_current_patch_20260525" \
    RUN_ROOT="${FULL_RUN_ROOT}/exp2_lift3d_continuous_keypoint_only" \
    GPU="${GPU}" \
    NUM_GPUS="${NUM_GPUS}" \
    MAX_STEPS="${MAX_STEPS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    SAVE_EVERY="${SAVE_EVERY}" \
    LOG_EVERY="${LOG_EVERY}" \
    EVAL_EVERY="${EVAL_EVERY}" \
    DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE}" \
    START_TRAIN=1 \
    bash "${SCRIPT_DIR}/run_lift3d_keypoint_only_continuous_baseline.sh"

run_experiment "exp3_discrete_100bins_current_plus_gt_last_frame_goal_patch" \
  env \
    TASKS="${TASKS}" \
    DATA_ROOT="/raid/home/than/vla_tgm_abs_bins_open_slide_turn_3tasks100val25_current_goal_patch_20260525" \
    RUN_ROOT="${FULL_RUN_ROOT}/exp3_discrete_current_goal" \
    GPU="${GPU}" \
    NUM_GPUS="${NUM_GPUS}" \
    MAX_STEPS="${MAX_STEPS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    SAVE_EVERY="${SAVE_EVERY}" \
    LOG_EVERY="${LOG_EVERY}" \
    EVAL_EVERY="${EVAL_EVERY}" \
    DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE}" \
    TRAIN_DETACH=0 \
    GOAL_FRAME=last_frame \
    bash "${SCRIPT_DIR}/run_stage1_tgm_open_slide_turn_current_goal_patch.sh"

log "All three experiments finished."
