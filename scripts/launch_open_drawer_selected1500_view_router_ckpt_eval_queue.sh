#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_open_drawer100}"
BLOCK_INDEX="${BLOCK_INDEX:-13}"
CHECKPOINT_STEPS="${CHECKPOINT_STEPS:-5000 10000 15000}"
MAX_EPISODES="${MAX_EPISODES:-25}"
GPU="${GPU:-0,1}"
DISPLAY="${DISPLAY:-:142}"
WAIT_SESSION="${WAIT_SESSION:-}"
EVAL_TAG="${EVAL_TAG:-ckpt_eval_$(date '+%Y%m%d_%H%M%S')}"
LOG="${LOG:-${BASE}/runs/open_drawer_selected1500_view_router_${EVAL_TAG}.log}"

FULL_RUN_ROOT="${FULL_RUN_ROOT:-${BASE}/runs/view_router_20k_block${BLOCK_INDEX}_full_event_b32_2gpu_prefetch2}"
REPLAN_RUN_ROOT="${REPLAN_RUN_ROOT:-${BASE}/runs/view_router_20k_block${BLOCK_INDEX}_replan_b32_2gpu_prefetch2}"

mkdir -p "$(dirname "${LOG}")"
exec > >(tee -a "${LOG}") 2>&1

wait_for_session() {
  local session="$1"
  if [[ -z "${session}" ]]; then
    return 0
  fi
  echo "[$(date '+%F %T %Z')] waiting for tmux session: ${session}"
  while tmux list-sessions -F '#S' 2>/dev/null | grep -qx "${session}"; do
    sleep 60
  done
  echo "[$(date '+%F %T %Z')] wait session finished: ${session}"
}

run_full_event_eval() {
  local step="$1"
  local ckpt="${FULL_RUN_ROOT}/policy_video/checkpoint_step_${step}.pt"
  local out_base="${FULL_RUN_ROOT}/eval_online_wan_flf_oracle_goal_ckpt${step}_${EVAL_TAG}"

  if [[ ! -f "${ckpt}" ]]; then
    echo "Missing full-event checkpoint: ${ckpt}" >&2
    exit 1
  fi

  echo "[$(date '+%F %T %Z')] full-event view_router checkpoint_step_${step} train25/val25 eval"
  echo "  checkpoint=${ckpt}"
  echo "  out_base=${out_base}_{train,val}${MAX_EPISODES}"
  BLOCK_INDEX="${BLOCK_INDEX}" \
  RUN_ROOT="${FULL_RUN_ROOT}" \
  CHECKPOINT="${ckpt}" \
  MAX_EPISODES="${MAX_EPISODES}" \
  GPU="${GPU}" \
  DISPLAY="${DISPLAY}" \
  OUT_DIR_BASE="${out_base}" \
    bash scripts/eval_open_drawer_wan_block_online_train25_val25.sh
  echo "[$(date '+%F %T %Z')] finished full-event view_router checkpoint_step_${step}"
}

run_replan_eval() {
  local step="$1"
  local ckpt="${REPLAN_RUN_ROOT}/policy_video/checkpoint_step_${step}.pt"
  local out_base="${REPLAN_RUN_ROOT}/eval_online_wan_flf_oracle_goal_replan_ckpt${step}_${EVAL_TAG}"

  if [[ ! -f "${ckpt}" ]]; then
    echo "Missing replan checkpoint: ${ckpt}" >&2
    exit 1
  fi

  echo "[$(date '+%F %T %Z')] replan/adaptive view_router checkpoint_step_${step} train25/val25 eval"
  echo "  checkpoint=${ckpt}"
  echo "  out_base=${out_base}_{train,val}${MAX_EPISODES}"
  BLOCK_INDEX="${BLOCK_INDEX}" \
  RUN_ROOT="${REPLAN_RUN_ROOT}" \
  CHECKPOINT="${ckpt}" \
  MAX_EPISODES="${MAX_EPISODES}" \
  GPU="${GPU}" \
  DISPLAY="${DISPLAY}" \
  OUT_DIR_BASE="${out_base}" \
    bash scripts/eval_open_drawer_wan_block_online_train25_val25_replan.sh
  echo "[$(date '+%F %T %Z')] finished replan/adaptive view_router checkpoint_step_${step}"
}

wait_for_session "${WAIT_SESSION}"

for step in ${CHECKPOINT_STEPS}; do
  run_full_event_eval "${step}"
  run_replan_eval "${step}"
done

echo "[$(date '+%F %T %Z')] open_drawer selected1500 view_router checkpoint eval queue finished"
