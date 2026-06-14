#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAMP="${STAMP:-$(date '+%Y%m%d_%H%M%S')}"
SMOKE_ROOT="${SMOKE_ROOT:-/raid/home/than/vla_future_subgoal_keypoint_modes_smoke_${STAMP}}"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

run_smoke() {
  local name="$1"
  local mode="$2"
  log "========== SMOKE ${name} mode=${mode} =========="
  DATA_ROOT="${SMOKE_ROOT}/${name}_data" \
  RUN_ROOT="${SMOKE_ROOT}/${name}_run" \
  ACTION_TAG="absolute_rpy7_future_subgoal_${mode}_smoke" \
  KEYPOINT_MERGE_MODE="${mode}" \
  TASKS="open_drawer slide_block_to_target push_buttons" \
  TRAIN_PER_TASK=2 \
  VAL_PER_TASK=1 \
  SAMPLE_EVERY_N=10 \
  VIDEO_HORIZON=15 \
  ACTION_FORMAT=absolute_rpy7 \
  FORCE_PREP=1 \
  START_EVAL=0 \
  MAX_STEPS=2 \
  BATCH_SIZE=2 \
  NUM_GPUS=1 \
  GPU="${SMOKE_GPU:-0}" \
  EVAL_EVERY=0 \
  SAVE_EVERY=1 \
  LOG_EVERY=1 \
  DINOV2_BATCH_SIZE=16 \
  bash "${SCRIPT_DIR}/run_future_subgoal_rpy_diffusion.sh"
  log "========== DONE ${name} =========="
}

log "Future-subgoal keypoint-mode smoke root: ${SMOKE_ROOT}"
run_smoke "expA_unmerged" "none"
run_smoke "expB_gripper_merged" "gripper"
run_smoke "expC_short_contact_merged" "short_contact"
log "All future-subgoal keypoint-mode smoke tests finished."
