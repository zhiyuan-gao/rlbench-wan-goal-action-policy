#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_meat100}"
EVAL_BASE="${EVAL_BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_meat_train100_val25_test25}"
BLOCK_INDEX="${BLOCK_INDEX:-13}"
CHECKPOINT="${CHECKPOINT:-latest}"
TASKS="${TASKS:-meat_off_grill}"
MAX_EPISODES="${MAX_EPISODES:-25}"
GPU="${GPU:-0,1}"
DISPLAY="${DISPLAY:-:142}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${BASE}/logs"
mkdir -p "${LOG_DIR}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/selected1500_meat_view_router_latest_eval_${STAMP}.log}"

TRAIN_FEATURE_DIR="${TRAIN_FEATURE_DIR:-${BASE}/event_ordinary_text_cache_n16}"
EVAL_FEATURE_DIR="${EVAL_FEATURE_DIR:-${EVAL_BASE}/event_ordinary_text_cache_n16}"

REPLAN_RUN_ROOT="${REPLAN_RUN_ROOT:-${BASE}/runs/view_router_20k_block${BLOCK_INDEX}_replan_adaptive_b32_2gpu_prefetch2}"
FULL_REMAINING_RUN_ROOT="${FULL_REMAINING_RUN_ROOT:-${BASE}/runs/view_router_20k_block${BLOCK_INDEX}_full_remaining_adaptive_exec_b32_2gpu_prefetch2}"

TRAIN_ADAPTIVE_ACTION_DIR="${TRAIN_ADAPTIVE_ACTION_DIR:-${BASE}/action_cache_adaptive_absolute_rpy7_h3_n16}"
EVAL_ADAPTIVE_ACTION_DIR="${EVAL_ADAPTIVE_ACTION_DIR:-${EVAL_BASE}/action_cache_adaptive_absolute_rpy7_h3_n16}"
TRAIN_FULL_REMAINING_ACTION_DIR="${TRAIN_FULL_REMAINING_ACTION_DIR:-${BASE}/action_cache_full_remaining_adaptive_exec_absolute_rpy7_h3_n16}"
EVAL_FULL_REMAINING_ACTION_DIR="${EVAL_FULL_REMAINING_ACTION_DIR:-${EVAL_BASE}/action_cache_full_remaining_adaptive_exec_absolute_rpy7_h3_n16}"

log() {
  echo "[$(date '+%F %T %Z')] $*" | tee -a "${LOG_PATH}"
}

run_eval() {
  local label="$1"
  local run_root="$2"
  local split="$3"
  local action_dir="$4"
  local feature_dir="$5"
  local execute_mask_key="$6"
  local out_dir="$7"

  log "Eval ${label} split=${split} checkpoint=${CHECKPOINT}"
  log "  run_root=${run_root}"
  log "  action_dir=${action_dir}"
  log "  feature_dir=${feature_dir}"
  log "  execute_mask_key=${execute_mask_key}"
  log "  out_dir=${out_dir}"

  BASE="${BASE}" \
  RUN_ROOT="${run_root}" \
  ACTION_DIR="${action_dir}" \
  FEATURE_DIR="${feature_dir}" \
  CHECKPOINT="${CHECKPOINT}" \
  TASKS="${TASKS}" \
  SPLIT="${split}" \
  MAX_EPISODES="${MAX_EPISODES}" \
  OUT_DIR="${out_dir}" \
  GPU="${GPU}" \
  DISPLAY="${DISPLAY}" \
  WAN_BLOCK_INDEX="${BLOCK_INDEX}" \
  INCLUDE_REPLAN_PLAN_STEPS=1 \
  EXECUTE_MASK_KEY="${execute_mask_key}" \
    bash "${REPO_ROOT}/scripts/eval_selected10_wan_vpp_online.sh"
}

{
  log "selected1500 meat_off_grill view-router latest eval sequence start"
  log "BASE=${BASE}"
  log "EVAL_BASE=${EVAL_BASE}"
  log "LOG_PATH=${LOG_PATH}"

  run_eval \
    "replan_adaptive" \
    "${REPLAN_RUN_ROOT}" \
    "train" \
    "${TRAIN_ADAPTIVE_ACTION_DIR}" \
    "${TRAIN_FEATURE_DIR}" \
    "action_mask" \
    "${REPLAN_RUN_ROOT}/eval_online_wan_flf_oracle_goal_replan_latest_${STAMP}_train25"

  run_eval \
    "replan_adaptive" \
    "${REPLAN_RUN_ROOT}" \
    "val" \
    "${EVAL_ADAPTIVE_ACTION_DIR}" \
    "${EVAL_FEATURE_DIR}" \
    "action_mask" \
    "${REPLAN_RUN_ROOT}/eval_online_wan_flf_oracle_goal_replan_latest_${STAMP}_val25"

  run_eval \
    "full_remaining_adaptive_exec" \
    "${FULL_REMAINING_RUN_ROOT}" \
    "train" \
    "${TRAIN_FULL_REMAINING_ACTION_DIR}" \
    "${TRAIN_FEATURE_DIR}" \
    "execute_mask" \
    "${FULL_REMAINING_RUN_ROOT}/eval_online_wan_flf_oracle_goal_full_remaining_adaptive_exec_latest_${STAMP}_train25"

  run_eval \
    "full_remaining_adaptive_exec" \
    "${FULL_REMAINING_RUN_ROOT}" \
    "val" \
    "${EVAL_FULL_REMAINING_ACTION_DIR}" \
    "${EVAL_FEATURE_DIR}" \
    "execute_mask" \
    "${FULL_REMAINING_RUN_ROOT}/eval_online_wan_flf_oracle_goal_full_remaining_adaptive_exec_latest_${STAMP}_val25"

  log "selected1500 meat_off_grill view-router latest eval sequence finished"
} 2>&1 | tee -a "${LOG_PATH}"
