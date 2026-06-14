#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260604/selected10_wallwm_adaptive_h3_wan_n16_meat100}"
BLOCK_INDEX="${BLOCK_INDEX:-13}"
CHECKPOINT="${CHECKPOINT:-latest}"
MAX_EPISODES="${MAX_EPISODES:-25}"
GPU="${GPU:-0,1}"
DISPLAY="${DISPLAY:-:142}"

B_RUN_ROOT="${B_RUN_ROOT:-${BASE}/runs/B_vpp_continued_20k_block13_full_event_b32_2gpu_prefetch2}"
C_RUN_ROOT="${C_RUN_ROOT:-${BASE}/runs/C_gq_vpp_clean_20k_block13_full_event_b32_2gpu_prefetch2}"

run_eval() {
  local name="$1"
  local run_root="$2"
  echo "[$(date '+%F %T %Z')] Starting eval ${name}"
  echo "  run_root=${run_root}"
  BLOCK_INDEX="${BLOCK_INDEX}" \
  RUN_ROOT="${run_root}" \
  CHECKPOINT="${CHECKPOINT}" \
  MAX_EPISODES="${MAX_EPISODES}" \
  GPU="${GPU}" \
  DISPLAY="${DISPLAY}" \
    bash scripts/eval_meat100_wan_block_online_train25_val25.sh
  echo "[$(date '+%F %T %Z')] Finished eval ${name}"
}

run_eval "B_vpp_continued" "${B_RUN_ROOT}"
run_eval "C_gq_vpp" "${C_RUN_ROOT}"

echo "[$(date '+%F %T %Z')] B/C latest eval sequence finished."
