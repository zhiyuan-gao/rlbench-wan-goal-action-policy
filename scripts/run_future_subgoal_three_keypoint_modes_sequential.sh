#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TASKS="${TASKS:-open_drawer slide_block_to_target push_buttons}"
GPU="${GPU:-0,1}"
NUM_GPUS="${NUM_GPUS:-2}"
MAX_STEPS="${MAX_STEPS:-80000}"
BATCH_SIZE="${BATCH_SIZE:-24}"
SAVE_EVERY="${SAVE_EVERY:-5000}"
LOG_EVERY="${LOG_EVERY:-100}"
EVAL_EVERY="${EVAL_EVERY:-0}"
DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE:-64}"
STAMP="${STAMP:-$(date '+%Y%m%d_%H%M%S')}"

ORCH_ROOT="${ORCH_ROOT:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260528/vla_future_subgoal_three_keypoint_modes_20260528}"
FULL_RUN_ROOT="${FULL_RUN_ROOT:-${ORCH_ROOT}/full_${STAMP}}"
MANIFEST="${MANIFEST:-${ORCH_ROOT}/manifests/open_slide_push_train100_val25_bridgekp.jsonl}"
LOG_DIR="${ORCH_ROOT}/logs"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/sequential_${STAMP}.log}"

mkdir -p "${LOG_DIR}" "$(dirname "${MANIFEST}")"
exec > >(tee -a "${LOG_PATH}") 2>&1

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

run_experiment() {
  local name="$1"
  local mode="$2"
  log "========== START ${name} mode=${mode} =========="
  DATA_ROOT="${FULL_RUN_ROOT}/${name}_data" \
  RUN_ROOT="${FULL_RUN_ROOT}/${name}_run" \
  MANIFEST="${MANIFEST}" \
  ACTION_TAG="absolute_rpy7_future_subgoal_${mode}" \
  KEYPOINT_MERGE_MODE="${mode}" \
  TASKS="${TASKS}" \
  ACTION_FORMAT=absolute_rpy7 \
  GPU="${GPU}" \
  NUM_GPUS="${NUM_GPUS}" \
  MAX_STEPS="${MAX_STEPS}" \
  BATCH_SIZE="${BATCH_SIZE}" \
  SAVE_EVERY="${SAVE_EVERY}" \
  LOG_EVERY="${LOG_EVERY}" \
  EVAL_EVERY="${EVAL_EVERY}" \
  DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE}" \
  START_EVAL="${START_EVAL:-0}" \
  bash "${SCRIPT_DIR}/run_future_subgoal_rpy_diffusion.sh"
  log "========== DONE ${name} =========="
}

log "Sequential future-subgoal keypoint-mode experiments"
log "REPO_ROOT=${REPO_ROOT}"
log "TASKS=${TASKS}"
log "GPU=${GPU} NUM_GPUS=${NUM_GPUS} MAX_STEPS=${MAX_STEPS} BATCH_SIZE=${BATCH_SIZE}"
log "EVAL_EVERY=${EVAL_EVERY} START_EVAL=${START_EVAL:-0}"
log "FULL_RUN_ROOT=${FULL_RUN_ROOT}"
log "MANIFEST=${MANIFEST}"

run_experiment "expA_unmerged" "none"
run_experiment "expB_gripper_merged" "gripper"
run_experiment "expC_short_contact_merged" "short_contact"

log "All future-subgoal keypoint-mode experiments finished."
