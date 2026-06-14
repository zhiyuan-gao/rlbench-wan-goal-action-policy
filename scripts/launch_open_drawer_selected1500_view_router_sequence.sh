#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_open_drawer100}"
BLOCK_INDEX="${BLOCK_INDEX:-13}"
LOG_DIR="${BASE}/logs"
mkdir -p "${LOG_DIR}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/selected1500_block${BLOCK_INDEX}_view_router_sequence_$(date +%Y%m%d_%H%M%S).log}"

export BASE
export BLOCK_INDEX
export GPU="${GPU:-0,1}"
export NUM_GPUS="${NUM_GPUS:-2}"
export BATCH_SIZE="${BATCH_SIZE:-32}"
export MAX_STEPS="${MAX_STEPS:-20000}"
export SAVE_EVERY="${SAVE_EVERY:-5000}"
export LOG_EVERY="${LOG_EVERY:-100}"
export EVAL_EVERY="${EVAL_EVERY:-0}"
export NUM_WORKERS="${NUM_WORKERS:-4}"
export PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"
export PERSISTENT_WORKERS="${PERSISTENT_WORKERS:-1}"
export PIN_MEMORY="${PIN_MEMORY:-1}"
export METHOD="${METHOD:-view_router}"
export VIDEO_ADAPTER="${VIDEO_ADAPTER:-view_router}"
export WAN_NUM_INFERENCE_STEPS="${WAN_NUM_INFERENCE_STEPS:-1}"
export WAN_GUIDANCE_SCALE="${WAN_GUIDANCE_SCALE:-1.0}"
export WAN_LORA_SCALE="${WAN_LORA_SCALE:-1.0}"
export WAN_DEVICE_MAP="${WAN_DEVICE_MAP:-balanced}"
export WAN_DTYPE="${WAN_DTYPE:-bf16}"
export WAN_SAVE_DTYPE="${WAN_SAVE_DTYPE:-fp16}"
export PROGRESS_EVERY="${PROGRESS_EVERY:-10}"

log() {
  echo "[$(date '+%F %T %Z')] $*" | tee -a "${LOG_PATH}"
}

{
  log "selected1500 open_drawer block${BLOCK_INDEX} view-router sequence start"
  log "BASE=${BASE}"
  log "LOG_PATH=${LOG_PATH}"
  log "Step 1/5: export Wan hidden cache"
  bash "${REPO_ROOT}/scripts/export_open_drawer_wan_block_hidden_cache.sh"

  SMOKE_STAMP="$(date +%Y%m%d_%H%M%S)"
  log "Step 2/5: smoke test full-event view-router"
  RUN_ROOT="${BASE}/runs/smoke_view_router_block${BLOCK_INDEX}_full_event_${SMOKE_STAMP}" \
  METHOD=view_router \
  RUN_NAME="smoke_view_router_block${BLOCK_INDEX}_full_event_${SMOKE_STAMP}" \
  MAX_STEPS=5 \
  BATCH_SIZE=2 \
  SAVE_EVERY=5 \
  LOG_EVERY=1 \
  EVAL_EVERY=0 \
  GPU=0 \
  NUM_GPUS=1 \
  NUM_WORKERS=0 \
  PREFETCH_FACTOR=2 \
    bash "${REPO_ROOT}/scripts/train_open_drawer_block13_view_router.sh"

  log "Step 3/5: smoke test replan/adaptive view-router"
  RUN_ROOT="${BASE}/runs/smoke_view_router_block${BLOCK_INDEX}_replan_${SMOKE_STAMP}" \
  RUN_NAME="smoke_view_router_block${BLOCK_INDEX}_replan_${SMOKE_STAMP}" \
  MAX_STEPS=5 \
  BATCH_SIZE=2 \
  SAVE_EVERY=5 \
  LOG_EVERY=1 \
  EVAL_EVERY=0 \
  GPU=0 \
  NUM_GPUS=1 \
  NUM_WORKERS=0 \
  PREFETCH_FACTOR=2 \
    bash "${REPO_ROOT}/scripts/train_open_drawer_block13_view_router_replan.sh"

  log "Step 4/5: train full-event view-router"
  METHOD=view_router RUN_NAME="view_router_20k_block${BLOCK_INDEX}_full_event_b32_2gpu_prefetch2" \
    bash "${REPO_ROOT}/scripts/train_open_drawer_block13_view_router.sh"

  log "Step 5/5: train replan/adaptive view-router"
  RUN_NAME="view_router_20k_block${BLOCK_INDEX}_replan_b32_2gpu_prefetch2" \
    bash "${REPO_ROOT}/scripts/train_open_drawer_block13_view_router_replan.sh"

  log "selected1500 open_drawer block${BLOCK_INDEX} view-router sequence finished"
} 2>&1 | tee -a "${LOG_PATH}"
