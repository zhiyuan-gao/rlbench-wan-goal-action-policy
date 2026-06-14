#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TASKS="${TASKS:-open_drawer slide_block_to_target turn_tap}"
DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE:-64}"
GPU="${GPU:-0}"
LOG_ROOT="${LOG_ROOT:-/raid/home/than/vla_open_slide_turn_three_experiments_20260525/logs}"
mkdir -p "${LOG_ROOT}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/prepare_data.log}"
exec > >(tee -a "${LOG_PATH}") 2>&1

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

run_step() {
  local name="$1"
  shift
  log "========== PREP START ${name} =========="
  "$@"
  log "========== PREP DONE ${name} =========="
}

log "Preparing data for open/slide/turn experiments"
log "REPO_ROOT=${REPO_ROOT}"
log "TASKS=${TASKS}"

run_step "exp1_discrete_current_only" \
  env \
    TASKS="${TASKS}" \
    DATA_ROOT="/raid/home/than/vla_tgm_abs_bins_open_slide_turn_3tasks100val25_current_patch_20260525" \
    GPU="${GPU}" \
    DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE}" \
    PREP_ONLY=1 \
    bash "${SCRIPT_DIR}/run_stage1_tgm_clean3tasks_current_patch.sh"

run_step "exp2_lift3d_continuous_keypoint_only" \
  env \
    TASKS="${TASKS}" \
    DATA_ROOT="/raid/home/than/vla_lift3d_open_slide_turn_keypoint_only_continuous_3tasks100val25_current_patch_20260525" \
    GPU="${GPU}" \
    DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE}" \
    START_TRAIN=0 \
    bash "${SCRIPT_DIR}/run_lift3d_keypoint_only_continuous_baseline.sh"

run_step "exp3_discrete_current_plus_gt_last_frame_goal" \
  env \
    TASKS="${TASKS}" \
    DATA_ROOT="/raid/home/than/vla_tgm_abs_bins_open_slide_turn_3tasks100val25_current_goal_patch_20260525" \
    GPU="${GPU}" \
    DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE}" \
    GOAL_FRAME=last_frame \
    PREP_ONLY=1 \
    bash "${SCRIPT_DIR}/run_stage1_tgm_open_slide_turn_current_goal_patch.sh"

log "All data prep finished."
