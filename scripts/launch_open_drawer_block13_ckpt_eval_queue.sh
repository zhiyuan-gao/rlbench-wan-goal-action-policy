#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_open_drawer100}"
BLOCK_INDEX="${BLOCK_INDEX:-13}"
CHECKPOINT_STEPS="${CHECKPOINT_STEPS:-5000 10000 15000 20000}"
MAX_EPISODES="${MAX_EPISODES:-25}"
GPU="${GPU:-0,1}"
DISPLAY="${DISPLAY:-:142}"
METHODS="${METHODS:-vpp view_router gcvf}"
WAIT_SESSION="${WAIT_SESSION:-}"
LOG="${LOG:-${BASE}/runs/open_drawer_block${BLOCK_INDEX}_ckpt_eval_queue_$(date '+%Y%m%d_%H%M%S').log}"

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
}

run_root_for_method() {
  local method="$1"
  case "${method}" in
    vpp|generic|generic_vpp)
      echo "${BASE}/runs/vpp_20k_block${BLOCK_INDEX}_full_event_b32_2gpu_prefetch2"
      ;;
    view_router|router)
      echo "${BASE}/runs/view_router_20k_block${BLOCK_INDEX}_full_event_b32_2gpu_prefetch2"
      ;;
    gcvf|gq_vpp|goal_query)
      echo "${BASE}/runs/gcvf_gq_vpp_20k_block${BLOCK_INDEX}_full_event_b32_2gpu_prefetch2"
      ;;
    *)
      echo "Unknown method=${method}" >&2
      return 2
      ;;
  esac
}

wait_for_session "${WAIT_SESSION}"

for method in ${METHODS}; do
  run_root="$(run_root_for_method "${method}")"
  for step in ${CHECKPOINT_STEPS}; do
    ckpt="${run_root}/policy_video/checkpoint_step_${step}.pt"
    out_base="${run_root}/eval_online_wan_flf_oracle_goal_ckpt${step}"
    if [[ ! -f "${ckpt}" ]]; then
      echo "Missing checkpoint: ${ckpt}" >&2
      exit 1
    fi
    echo "[$(date '+%F %T %Z')] eval open_drawer ${method} checkpoint_step_${step}"
    BLOCK_INDEX="${BLOCK_INDEX}" \
    RUN_ROOT="${run_root}" \
    CHECKPOINT="${ckpt}" \
    MAX_EPISODES="${MAX_EPISODES}" \
    GPU="${GPU}" \
    DISPLAY="${DISPLAY}" \
    OUT_DIR_BASE="${out_base}" \
      bash scripts/eval_open_drawer_wan_block_online_train25_val25.sh
    echo "[$(date '+%F %T %Z')] finished open_drawer ${method} checkpoint_step_${step}"
  done
done

echo "[$(date '+%F %T %Z')] open_drawer checkpoint eval queue finished"
