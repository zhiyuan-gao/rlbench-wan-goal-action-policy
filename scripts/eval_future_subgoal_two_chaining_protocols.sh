#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

FULL_RUN_ROOT="${FULL_RUN_ROOT:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260528/vla_future_subgoal_three_keypoint_modes_20260528/full_20260528_145821}"
TASKS="${TASKS:-open_drawer slide_block_to_target push_buttons}"
GPU="${GPU:-0}"
CHECKPOINT="${CHECKPOINT:-latest}"
MAX_EPISODES_PER_TASK="${MAX_EPISODES_PER_TASK:-25}"
MAX_POLICY_STEPS="${MAX_POLICY_STEPS:-25}"
SAMPLE_STEPS="${SAMPLE_STEPS:-20}"
STAGE_MAX_ATTEMPTS_PER_SUBGOAL="${STAGE_MAX_ATTEMPTS_PER_SUBGOAL:-2}"
STAGE_RETRY_XYZ_THRESHOLD="${STAGE_RETRY_XYZ_THRESHOLD:-0.02}"
STAGE_RETRY_GRIPPER_THRESHOLD="${STAGE_RETRY_GRIPPER_THRESHOLD:-0.25}"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

run_protocol() {
  local protocol="$1"
  shift
  log "========== START protocol ${protocol} =========="
  FULL_RUN_ROOT="${FULL_RUN_ROOT}" \
  TASKS="${TASKS}" \
  GPU="${GPU}" \
  CHECKPOINT="${CHECKPOINT}" \
  MAX_EPISODES_PER_TASK="${MAX_EPISODES_PER_TASK}" \
  MAX_POLICY_STEPS="${MAX_POLICY_STEPS}" \
  SAMPLE_STEPS="${SAMPLE_STEPS}" \
  EVAL_PROTOCOL_TAG="${protocol}" \
  EVAL_ROOT="${FULL_RUN_ROOT}/eval_online_policy_step_${protocol}" \
  env "$@" bash "${SCRIPT_DIR}/eval_future_subgoal_three_keypoint_modes.sh"
  log "========== DONE protocol ${protocol} =========="
}

log "Future-subgoal two chaining protocols"
log "FULL_RUN_ROOT=${FULL_RUN_ROOT}"
log "TASKS=${TASKS}"
log "MAX_EPISODES_PER_TASK=${MAX_EPISODES_PER_TASK} MAX_POLICY_STEPS=${MAX_POLICY_STEPS}"
log "GPU=${GPU} CHECKPOINT=${CHECKPOINT}"

run_protocol "strict_waypoint_count" \
  CONDITIONING_RECORD_SCHEDULER=sequential_eval_rows \
  STOP_AFTER_CONDITIONING_ROWS=1

run_protocol "stage_local_retry_attempts${STAGE_MAX_ATTEMPTS_PER_SUBGOAL}_xyz${STAGE_RETRY_XYZ_THRESHOLD}" \
  CONDITIONING_RECORD_SCHEDULER=stage_local_retry \
  STOP_AFTER_CONDITIONING_ROWS=0 \
  STAGE_MAX_ATTEMPTS_PER_SUBGOAL="${STAGE_MAX_ATTEMPTS_PER_SUBGOAL}" \
  STAGE_RETRY_XYZ_THRESHOLD="${STAGE_RETRY_XYZ_THRESHOLD}" \
  STAGE_RETRY_GRIPPER_THRESHOLD="${STAGE_RETRY_GRIPPER_THRESHOLD}"

log "All chaining protocol evals finished."
