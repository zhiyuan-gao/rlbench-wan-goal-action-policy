#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_open_drawer100}"
BLOCK_INDEX="${BLOCK_INDEX:-13}"
CHECKPOINT="${CHECKPOINT:-latest}"
MAX_EPISODES="${MAX_EPISODES:-25}"
GPU="${GPU:-0,1}"
DISPLAY="${DISPLAY:-:142}"
METHODS="${METHODS:-vpp view_router gcvf}"
LOG="${LOG:-${BASE}/runs/open_drawer_block${BLOCK_INDEX}_latest_eval_sequence_$(date '+%Y%m%d_%H%M%S').log}"

mkdir -p "$(dirname "${LOG}")"
exec > >(tee -a "${LOG}") 2>&1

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
    gc_gate|gate|goal_gate)
      echo "${BASE}/runs/gc_gate_view_router_20k_block${BLOCK_INDEX}_full_event_b32_2gpu_prefetch2"
      ;;
    gc_bias|bias|attention_bias|attn_bias)
      echo "${BASE}/runs/gc_bias_view_router_20k_block${BLOCK_INDEX}_full_event_b32_2gpu_prefetch2"
      ;;
    *)
      echo "Unknown method=${method}" >&2
      return 2
      ;;
  esac
}

for method in ${METHODS}; do
  run_root="$(run_root_for_method "${method}")"
  echo "[$(date '+%F %T %Z')] eval open_drawer ${method} checkpoint=${CHECKPOINT}"
  BLOCK_INDEX="${BLOCK_INDEX}" \
  RUN_ROOT="${run_root}" \
  CHECKPOINT="${CHECKPOINT}" \
  MAX_EPISODES="${MAX_EPISODES}" \
  GPU="${GPU}" \
  DISPLAY="${DISPLAY}" \
    bash scripts/eval_open_drawer_wan_block_online_train25_val25.sh
  echo "[$(date '+%F %T %Z')] finished eval open_drawer ${method}"
done

echo "[$(date '+%F %T %Z')] open_drawer latest eval sequence finished"
