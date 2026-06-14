#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_open_drawer100}"
EVAL_BASE="${EVAL_BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_open_drawer_train100_val25_test25}"
BLOCK_INDEX="${BLOCK_INDEX:-13}"
RUN_ROOT="${RUN_ROOT:-${BASE}/runs/view_router_20k_block${BLOCK_INDEX}_full_event_b32_2gpu_prefetch2}"
ACTION_DIR="${ACTION_DIR:-${BASE}/action_cache_event_ordinary_absolute_rpy7_h3_n16}"
FEATURE_DIR="${FEATURE_DIR:-${BASE}/event_ordinary_text_cache_n16}"
CHECKPOINT="${CHECKPOINT:-latest}"
TASKS="${TASKS:-open_drawer}"
MAX_EPISODES="${MAX_EPISODES:-25}"
GPU="${GPU:-0,1}"
DISPLAY="${DISPLAY:-:142}"

for split in train val; do
  split_action_dir="${ACTION_DIR}"
  split_feature_dir="${FEATURE_DIR}"
  if [[ "${split}" == "val" ]]; then
    split_action_dir="${VAL_ACTION_DIR:-${EVAL_BASE}/action_cache_event_ordinary_absolute_rpy7_h3_n16}"
    split_feature_dir="${VAL_FEATURE_DIR:-${EVAL_BASE}/event_ordinary_text_cache_n16}"
  fi
  OUT_DIR="${OUT_DIR_BASE:-${RUN_ROOT}/eval_online_wan_flf_oracle_goal}_${split}${MAX_EPISODES}"
  BASE="${BASE}" \
  RUN_ROOT="${RUN_ROOT}" \
  ACTION_DIR="${split_action_dir}" \
  FEATURE_DIR="${split_feature_dir}" \
  CHECKPOINT="${CHECKPOINT}" \
  TASKS="${TASKS}" \
  SPLIT="${split}" \
  MAX_EPISODES="${MAX_EPISODES}" \
  OUT_DIR="${OUT_DIR}" \
  GPU="${GPU}" \
  DISPLAY="${DISPLAY}" \
  WAN_BLOCK_INDEX="${BLOCK_INDEX}" \
  INCLUDE_REPLAN_PLAN_STEPS=0 \
    bash "${REPO_ROOT}/scripts/eval_selected10_wan_vpp_online.sh"
done
