#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

load_config() {
  local config_path="${1:-${PACKAGE_ROOT}/configs/config.sh}"
  if [[ ! -f "${config_path}" ]]; then
    echo "Missing config: ${config_path}" >&2
    echo "Copy configs/config.example.sh to configs/config.sh and edit paths." >&2
    exit 1
  fi
  # shellcheck source=/dev/null
  source "${config_path}"
  : "${REPO_ROOT:?}"
  : "${RAW_ROOT:?}"
  : "${MANIFEST:?}"
  : "${RUN_ROOT:?}"
  : "${TRAIN_BASE:?}"
  : "${EVAL_BASE:?}"
  : "${TASKS_STR:?}"
}

repo_cd() {
  cd "${REPO_ROOT}"
}

task_args() {
  local task
  for task in ${TASKS_STR}; do
    printf '%s\n' "--task"
    printf '%s\n' "${task}"
  done
}

task_count() {
  # shellcheck disable=SC2086
  set -- ${TASKS_STR}
  echo "$#"
}

method_settings() {
  local method="$1"
  case "${method}" in
    main|view_router_full_remaining|view_router_full_remaining_adaptive_exec)
      METHOD_KEY="view_router_full_remaining_adaptive_exec"
      METHOD_TITLE="view-router + full-remaining target / adaptive-exec"
      ACTION_CACHE_NAME="action_cache_full_remaining_adaptive_exec_absolute7_h3_n16"
      VIDEO_ADAPTER="view_router"
      RUN_NAME="view_router_block${WAN_BLOCK_INDEX}_full_remaining_adaptive_exec"
      INCLUDE_REPLAN_PLAN_STEPS="1"
      EXECUTE_MASK_KEY="execute_mask"
      ;;
    replan|view_router_replan|view_router_replan_adaptive)
      METHOD_KEY="view_router_replan_adaptive"
      METHOD_TITLE="view-router + replan/adaptive"
      ACTION_CACHE_NAME="action_cache_adaptive_absolute7_h3_n16"
      VIDEO_ADAPTER="view_router"
      RUN_NAME="view_router_block${WAN_BLOCK_INDEX}_replan_adaptive"
      INCLUDE_REPLAN_PLAN_STEPS="1"
      EXECUTE_MASK_KEY="action_mask"
      ;;
    full_event|no_replan|view_router_full_event)
      METHOD_KEY="view_router_full_event_no_replan"
      METHOD_TITLE="view-router + no-replan full-event"
      ACTION_CACHE_NAME="action_cache_event_ordinary_absolute7_h3_n16"
      VIDEO_ADAPTER="view_router"
      RUN_NAME="view_router_block${WAN_BLOCK_INDEX}_full_event_no_replan"
      INCLUDE_REPLAN_PLAN_STEPS="0"
      EXECUTE_MASK_KEY="action_mask"
      ;;
    generic_vpp|vpp_full_remaining|generic_vpp_full_remaining_adaptive_exec)
      METHOD_KEY="generic_vpp_full_remaining_adaptive_exec"
      METHOD_TITLE="Generic VPP-style adapter + full-remaining target / adaptive-exec"
      ACTION_CACHE_NAME="action_cache_full_remaining_adaptive_exec_absolute7_h3_n16"
      VIDEO_ADAPTER="vpp"
      RUN_NAME="generic_vpp_block${WAN_BLOCK_INDEX}_full_remaining_adaptive_exec"
      INCLUDE_REPLAN_PLAN_STEPS="1"
      EXECUTE_MASK_KEY="execute_mask"
      ;;
    *)
      echo "Unknown method: ${method}" >&2
      echo "Known: main, replan, full_event, generic_vpp" >&2
      exit 2
      ;;
  esac
}

checkpoint_arg() {
  local run_root="$1"
  local ckpt="$2"
  if [[ "${ckpt}" == "latest" || "${ckpt}" == "last" || "${ckpt}" == "best" ]]; then
    echo "${ckpt}"
  else
    echo "${run_root}/policy_video/checkpoint_step_${ckpt}.pt"
  fi
}

ensure_file() {
  local path="$1"
  if [[ ! -f "${path}" ]]; then
    echo "Missing file: ${path}" >&2
    exit 1
  fi
}
