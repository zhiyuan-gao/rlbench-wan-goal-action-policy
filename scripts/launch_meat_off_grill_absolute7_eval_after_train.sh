#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TRAIN_BASE_ROT="${TRAIN_BASE_ROT:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_meat100_rotvec}"
EVAL_BASE_ROT="${EVAL_BASE_ROT:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_meat_train100_val25_test25_rotvec}"
TRAIN_BASE_TEXT="${TRAIN_BASE_TEXT:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_meat100}"
EVAL_BASE_TEXT="${EVAL_BASE_TEXT:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_meat_train100_val25_test25}"

BLOCK_INDEX="${BLOCK_INDEX:-13}"
RUN_ROOT="${RUN_ROOT:-${TRAIN_BASE_ROT}/runs/view_router_20k_block${BLOCK_INDEX}_full_remaining_adaptive_exec_absolute7_b32_2gpu_prefetch2}"
POLICY_DIR="${POLICY_DIR:-${RUN_ROOT}/policy_video}"

CHECKPOINTS="${CHECKPOINTS:-5000 10000 15000 latest}"
TASKS="${TASKS:-meat_off_grill}"
MAX_EPISODES="${MAX_EPISODES:-25}"
GPU="${GPU:-0,1}"
DISPLAY="${DISPLAY:-:142}"
POLL_SECONDS="${POLL_SECONDS:-300}"
EVAL_TAG="${EVAL_TAG:-absolute7_eval_after_train_$(date '+%Y%m%d_%H%M%S')}"

TRAIN_ACTION_DIR="${TRAIN_ACTION_DIR:-${TRAIN_BASE_ROT}/action_cache_full_remaining_adaptive_exec_absolute7_h3_n16}"
EVAL_ACTION_DIR="${EVAL_ACTION_DIR:-${EVAL_BASE_ROT}/action_cache_full_remaining_adaptive_exec_absolute7_h3_n16}"
TRAIN_FEATURE_DIR="${TRAIN_FEATURE_DIR:-${TRAIN_BASE_TEXT}/event_ordinary_text_cache_n16}"
EVAL_FEATURE_DIR="${EVAL_FEATURE_DIR:-${EVAL_BASE_TEXT}/event_ordinary_text_cache_n16}"

LOG_DIR="${LOG_DIR:-${TRAIN_BASE_ROT}/logs}"
mkdir -p "${LOG_DIR}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/meat_absolute7_eval_after_train_${EVAL_TAG}.log}"

log() {
  echo "[$(date '+%F %T %Z')] $*" | tee -a "${LOG_PATH}"
}

training_active() {
  ps -eo pid=,args= \
    | grep -F "train_stage15_action_diffusion.py" \
    | grep -F "${POLICY_DIR}" \
    | grep -v grep >/dev/null 2>&1
}

checkpoint_path() {
  local ckpt="$1"
  case "${ckpt}" in
    latest)
      echo "latest"
      ;;
    last)
      echo "last"
      ;;
    checkpoint_step_*.pt)
      echo "${POLICY_DIR}/${ckpt}"
      ;;
    *)
      echo "${POLICY_DIR}/checkpoint_step_${ckpt}.pt"
      ;;
  esac
}

wait_for_training() {
  local seen_active=0
  log "waiting for training to finish"
  log "  policy_dir=${POLICY_DIR}"
  while true; do
    if training_active; then
      seen_active=1
      log "training is still active; polling again in ${POLL_SECONDS}s"
      sleep "${POLL_SECONDS}"
      continue
    fi

    if [[ -f "${POLICY_DIR}/last.pt" || -f "${POLICY_DIR}/latest.pt" ]]; then
      log "training appears finished"
      return 0
    fi

    if [[ "${seen_active}" == "1" ]]; then
      log "training process ended but neither last.pt nor latest.pt exists"
      return 1
    fi

    log "training process not seen yet and no final checkpoint exists; polling again in ${POLL_SECONDS}s"
    sleep "${POLL_SECONDS}"
  done
}

run_eval() {
  local ckpt_label="$1"
  local split="$2"
  local action_dir="$3"
  local feature_dir="$4"
  local checkpoint="$5"
  local out_dir="$6"

  if [[ "${checkpoint}" != "latest" && "${checkpoint}" != "last" && ! -f "${checkpoint}" ]]; then
    log "missing checkpoint for ${ckpt_label}: ${checkpoint}"
    return 1
  fi

  log "eval checkpoint=${ckpt_label} split=${split}"
  log "  checkpoint=${checkpoint}"
  log "  action_dir=${action_dir}"
  log "  feature_dir=${feature_dir}"
  log "  out_dir=${out_dir}"

  BASE="${TRAIN_BASE_ROT}" \
  RUN_ROOT="${RUN_ROOT}" \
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
  EXECUTE_MASK_KEY="execute_mask" \
    bash "${REPO_ROOT}/scripts/eval_selected10_wan_vpp_online.sh"
}

{
  log "meat_off_grill absolute7 eval-after-train queue start"
  log "RUN_ROOT=${RUN_ROOT}"
  log "CHECKPOINTS=${CHECKPOINTS}"
  log "TRAIN_ACTION_DIR=${TRAIN_ACTION_DIR}"
  log "EVAL_ACTION_DIR=${EVAL_ACTION_DIR}"
  log "TRAIN_FEATURE_DIR=${TRAIN_FEATURE_DIR}"
  log "EVAL_FEATURE_DIR=${EVAL_FEATURE_DIR}"

  wait_for_training

  for ckpt in ${CHECKPOINTS}; do
    checkpoint="$(checkpoint_path "${ckpt}")"
    ckpt_label="${ckpt}"
    if [[ "${ckpt}" == "latest" || "${ckpt}" == "last" ]]; then
      ckpt_label="${ckpt}"
    else
      ckpt_label="ckpt${ckpt}"
    fi

    run_eval \
      "${ckpt_label}" \
      "train" \
      "${TRAIN_ACTION_DIR}" \
      "${TRAIN_FEATURE_DIR}" \
      "${checkpoint}" \
      "${RUN_ROOT}/eval_online_wan_flf_oracle_goal_full_remaining_adaptive_exec_absolute7_${ckpt_label}_${EVAL_TAG}_train25"

    run_eval \
      "${ckpt_label}" \
      "val" \
      "${EVAL_ACTION_DIR}" \
      "${EVAL_FEATURE_DIR}" \
      "${checkpoint}" \
      "${RUN_ROOT}/eval_online_wan_flf_oracle_goal_full_remaining_adaptive_exec_absolute7_${ckpt_label}_${EVAL_TAG}_val25"
  done

  log "meat_off_grill absolute7 eval-after-train queue finished"
} 2>&1 | tee -a "${LOG_PATH}"
