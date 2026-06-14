#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_meat100}"
EVAL_BASE="${EVAL_BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_meat_train100_val25_test25}"
BLOCK_INDEX="${BLOCK_INDEX:-13}"
CHECKPOINT_STEPS="${CHECKPOINT_STEPS:-5000 10000 15000}"
TASKS="${TASKS:-meat_off_grill}"
MAX_EPISODES="${MAX_EPISODES:-25}"
GPU="${GPU:-0,1}"
DISPLAY="${DISPLAY:-:142}"
WAIT_SESSION="${WAIT_SESSION:-meat1500_vr_latest_eval}"
EVAL_TAG="${EVAL_TAG:-ckpt_eval_after_latest_$(date '+%Y%m%d_%H%M%S')}"
LOG_DIR="${BASE}/logs"
mkdir -p "${LOG_DIR}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/selected1500_meat_view_router_${EVAL_TAG}.log}"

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

wait_for_session() {
  local session="$1"
  if [[ -z "${session}" ]]; then
    return 0
  fi
  log "waiting for tmux session: ${session}"
  while tmux list-sessions -F '#S' 2>/dev/null | grep -qx "${session}"; do
    sleep 60
  done
  log "wait session finished: ${session}"
}

run_eval() {
  local label="$1"
  local run_root="$2"
  local checkpoint="$3"
  local split="$4"
  local action_dir="$5"
  local feature_dir="$6"
  local execute_mask_key="$7"
  local out_dir="$8"

  if [[ ! -f "${checkpoint}" ]]; then
    echo "Missing checkpoint for ${label}: ${checkpoint}" >&2
    exit 1
  fi

  log "Eval ${label} split=${split}"
  log "  checkpoint=${checkpoint}"
  log "  action_dir=${action_dir}"
  log "  feature_dir=${feature_dir}"
  log "  execute_mask_key=${execute_mask_key}"
  log "  out_dir=${out_dir}"

  BASE="${BASE}" \
  RUN_ROOT="${run_root}" \
  ACTION_DIR="${action_dir}" \
  FEATURE_DIR="${feature_dir}" \
  CHECKPOINT="${checkpoint}" \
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
  log "selected1500 meat_off_grill view-router checkpoint eval queue start"
  log "BASE=${BASE}"
  log "EVAL_BASE=${EVAL_BASE}"
  log "CHECKPOINT_STEPS=${CHECKPOINT_STEPS}"
  log "WAIT_SESSION=${WAIT_SESSION}"
  log "LOG_PATH=${LOG_PATH}"

  wait_for_session "${WAIT_SESSION}"

  for step in ${CHECKPOINT_STEPS}; do
    replan_ckpt="${REPLAN_RUN_ROOT}/policy_video/checkpoint_step_${step}.pt"
    full_remaining_ckpt="${FULL_REMAINING_RUN_ROOT}/policy_video/checkpoint_step_${step}.pt"

    run_eval \
      "replan_adaptive_ckpt${step}" \
      "${REPLAN_RUN_ROOT}" \
      "${replan_ckpt}" \
      "train" \
      "${TRAIN_ADAPTIVE_ACTION_DIR}" \
      "${TRAIN_FEATURE_DIR}" \
      "action_mask" \
      "${REPLAN_RUN_ROOT}/eval_online_wan_flf_oracle_goal_replan_ckpt${step}_${EVAL_TAG}_train25"

    run_eval \
      "replan_adaptive_ckpt${step}" \
      "${REPLAN_RUN_ROOT}" \
      "${replan_ckpt}" \
      "val" \
      "${EVAL_ADAPTIVE_ACTION_DIR}" \
      "${EVAL_FEATURE_DIR}" \
      "action_mask" \
      "${REPLAN_RUN_ROOT}/eval_online_wan_flf_oracle_goal_replan_ckpt${step}_${EVAL_TAG}_val25"

    run_eval \
      "full_remaining_adaptive_exec_ckpt${step}" \
      "${FULL_REMAINING_RUN_ROOT}" \
      "${full_remaining_ckpt}" \
      "train" \
      "${TRAIN_FULL_REMAINING_ACTION_DIR}" \
      "${TRAIN_FEATURE_DIR}" \
      "execute_mask" \
      "${FULL_REMAINING_RUN_ROOT}/eval_online_wan_flf_oracle_goal_full_remaining_adaptive_exec_ckpt${step}_${EVAL_TAG}_train25"

    run_eval \
      "full_remaining_adaptive_exec_ckpt${step}" \
      "${FULL_REMAINING_RUN_ROOT}" \
      "${full_remaining_ckpt}" \
      "val" \
      "${EVAL_FULL_REMAINING_ACTION_DIR}" \
      "${EVAL_FEATURE_DIR}" \
      "execute_mask" \
      "${FULL_REMAINING_RUN_ROOT}/eval_online_wan_flf_oracle_goal_full_remaining_adaptive_exec_ckpt${step}_${EVAL_TAG}_val25"
  done

  log "selected1500 meat_off_grill view-router checkpoint eval queue finished"
} 2>&1 | tee -a "${LOG_PATH}"
