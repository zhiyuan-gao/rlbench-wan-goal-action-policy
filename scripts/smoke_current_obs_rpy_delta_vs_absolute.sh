#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAMP="$(date '+%Y%m%d_%H%M%S')"
SMOKE_ROOT="${SMOKE_ROOT:-/raid/home/than/vla_current_obs_rpy_diffusion_smoke_${STAMP}}"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

run_smoke() {
  local action_format="$1"
  log "Smoke action_format=${action_format}"
  ACTION_FORMAT="${action_format}" \
  DATA_ROOT="${SMOKE_ROOT}/${action_format}_data" \
  RUN_ROOT="${SMOKE_ROOT}/${action_format}_run" \
  TASKS="open_drawer slide_block_to_target push_buttons" \
  TRAIN_PER_TASK=2 \
  VAL_PER_TASK=1 \
  SAMPLE_EVERY_N=10 \
  MAX_STEPS=2 \
  BATCH_SIZE=2 \
  NUM_GPUS=1 \
  GPU=0 \
  EVAL_EVERY=0 \
  SAVE_EVERY=1 \
  LOG_EVERY=1 \
  DINOV2_BATCH_SIZE=16 \
  START_EVAL=0 \
  bash "${SCRIPT_DIR}/run_current_obs_rpy_diffusion.sh"
}

log "Smoke root: ${SMOKE_ROOT}"
run_smoke mole_delta_rpy7
run_smoke absolute_rpy7
log "Current-observation RPY delta-vs-absolute smoke tests finished."
