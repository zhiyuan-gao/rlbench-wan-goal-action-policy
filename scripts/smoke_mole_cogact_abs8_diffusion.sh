#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAMP="$(date '+%Y%m%d_%H%M%S')"
SMOKE_ROOT="${SMOKE_ROOT:-/raid/home/than/vla_mole_cogact_abs8_diffusion_smoke_${STAMP}}"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

run_smoke() {
  local name="$1"
  local latent_mode="$2"
  log "Smoke ${name} latent_mode=${latent_mode}"
  DATA_ROOT="${SMOKE_ROOT}/${name}_data" \
  RUN_ROOT="${SMOKE_ROOT}/${name}_run" \
  LATENT_MODE="${latent_mode}" \
  TASKS="open_drawer slide_block_to_target push_buttons" \
  TRAIN_PER_TASK=2 \
  VAL_PER_TASK=1 \
  MAX_STEPS=2 \
  BATCH_SIZE=2 \
  NUM_GPUS=1 \
  GPU=0 \
  EVAL_EVERY=0 \
  SAVE_EVERY=1 \
  LOG_EVERY=1 \
  DINOV2_BATCH_SIZE=16 \
  bash "${SCRIPT_DIR}/run_mole_cogact_abs8_diffusion.sh"
}

log "Smoke root: ${SMOKE_ROOT}"
run_smoke current_patch current_patch
run_smoke current_patch_future_pooled current_patch_future_pooled
log "All MoLe/CogACT diffusion smoke tests finished."
