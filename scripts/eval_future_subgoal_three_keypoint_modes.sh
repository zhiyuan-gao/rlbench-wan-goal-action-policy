#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TASKS="${TASKS:-open_drawer slide_block_to_target push_buttons}"
ACTION_FORMAT="${ACTION_FORMAT:-absolute_rpy7}"
GPU="${GPU:-0}"
CHECKPOINT="${CHECKPOINT:-latest}"
SPLIT="${SPLIT:-val}"
MAX_EPISODES_PER_TASK="${MAX_EPISODES_PER_TASK:-25}"
MAX_POLICY_STEPS="${MAX_POLICY_STEPS:-25}"
CONDITIONING_RECORD_SCHEDULER="${CONDITIONING_RECORD_SCHEDULER:-sequential_eval_rows}"
EVAL_PROTOCOL_TAG="${EVAL_PROTOCOL_TAG:-${CONDITIONING_RECORD_SCHEDULER}}"
STOP_AFTER_CONDITIONING_ROWS="${STOP_AFTER_CONDITIONING_ROWS:-0}"
STAGE_MAX_ATTEMPTS_PER_SUBGOAL="${STAGE_MAX_ATTEMPTS_PER_SUBGOAL:-2}"
STAGE_RETRY_XYZ_THRESHOLD="${STAGE_RETRY_XYZ_THRESHOLD:-0.02}"
STAGE_RETRY_GRIPPER_THRESHOLD="${STAGE_RETRY_GRIPPER_THRESHOLD:-0.25}"
STAGE_RETRY_CHECK_GRIPPER="${STAGE_RETRY_CHECK_GRIPPER:-1}"
SAMPLE_STEPS="${SAMPLE_STEPS:-20}"
DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE:-16}"
DINOV2_LOCAL_FILES_ONLY="${DINOV2_LOCAL_FILES_ONLY:-1}"
START_XVFB="${START_XVFB:-1}"

ORCH_ROOT="${ORCH_ROOT:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260528/vla_future_subgoal_three_keypoint_modes_20260528}"
FULL_RUN_ROOT="${FULL_RUN_ROOT:-${ORCH_ROOT}/full_20260528_145821}"
EVAL_ROOT="${EVAL_ROOT:-${FULL_RUN_ROOT}/eval_online_policy_step_${EVAL_PROTOCOL_TAG}}"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

run_eval() {
  local name="$1"
  local mode="$2"
  local data_root="${FULL_RUN_ROOT}/${name}_data"
  local run_root="${FULL_RUN_ROOT}/${name}_run"

  log "========== START eval ${name} mode=${mode} scheduler=${CONDITIONING_RECORD_SCHEDULER} =========="
  ACTION_FORMAT="${ACTION_FORMAT}" \
  ACTION_TAG="${ACTION_FORMAT}_future_subgoal_${mode}_${EVAL_PROTOCOL_TAG}" \
  TASKS="${TASKS}" \
  DATA_ROOT="${data_root}" \
  RUN_ROOT="${run_root}" \
  ACTION_DIR="${data_root}/action_cache_${ACTION_FORMAT}_key_replay_n10_future_subgoal_${mode}_h1" \
  FEATURE_DIR="${data_root}/key_replay_text_cache" \
  LATENT_DIR="${data_root}/key_replay_current_patch_future_subgoal_pooled_latents" \
  POLICY_DIR="${run_root}/policy_video" \
  EVAL_ROOT="${EVAL_ROOT}" \
  CHECKPOINT="${CHECKPOINT}" \
  SPLIT="${SPLIT}" \
  MAX_EPISODES_PER_TASK="${MAX_EPISODES_PER_TASK}" \
  MAX_POLICY_STEPS="${MAX_POLICY_STEPS}" \
  CONDITIONING_RECORD_SCHEDULER="${CONDITIONING_RECORD_SCHEDULER}" \
  STOP_AFTER_CONDITIONING_ROWS="${STOP_AFTER_CONDITIONING_ROWS}" \
  STAGE_MAX_ATTEMPTS_PER_SUBGOAL="${STAGE_MAX_ATTEMPTS_PER_SUBGOAL}" \
  STAGE_RETRY_XYZ_THRESHOLD="${STAGE_RETRY_XYZ_THRESHOLD}" \
  STAGE_RETRY_GRIPPER_THRESHOLD="${STAGE_RETRY_GRIPPER_THRESHOLD}" \
  STAGE_RETRY_CHECK_GRIPPER="${STAGE_RETRY_CHECK_GRIPPER}" \
  SAMPLE_STEPS="${SAMPLE_STEPS}" \
  GPU="${GPU}" \
  DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE}" \
  DINOV2_LOCAL_FILES_ONLY="${DINOV2_LOCAL_FILES_ONLY}" \
  START_XVFB="${START_XVFB}" \
  bash "${SCRIPT_DIR}/eval_future_gt_rpy_diffusion.sh"
  log "========== DONE eval ${name} =========="
}

mkdir -p "${EVAL_ROOT}"
log "Future-subgoal three-mode eval"
log "FULL_RUN_ROOT=${FULL_RUN_ROOT}"
log "EVAL_ROOT=${EVAL_ROOT}"
log "TASKS=${TASKS}"
log "CHECKPOINT=${CHECKPOINT} SPLIT=${SPLIT} MAX_EPISODES_PER_TASK=${MAX_EPISODES_PER_TASK}"
log "MAX_POLICY_STEPS=${MAX_POLICY_STEPS} SAMPLE_STEPS=${SAMPLE_STEPS} GPU=${GPU}"
log "EVAL_PROTOCOL_TAG=${EVAL_PROTOCOL_TAG} STOP_AFTER_CONDITIONING_ROWS=${STOP_AFTER_CONDITIONING_ROWS}"
log "STAGE_MAX_ATTEMPTS_PER_SUBGOAL=${STAGE_MAX_ATTEMPTS_PER_SUBGOAL} STAGE_RETRY_XYZ_THRESHOLD=${STAGE_RETRY_XYZ_THRESHOLD}"

run_eval "expA_unmerged" "none"
run_eval "expB_gripper_merged" "gripper"
run_eval "expC_short_contact_merged" "short_contact"

log "All future-subgoal keypoint-mode evals finished."
