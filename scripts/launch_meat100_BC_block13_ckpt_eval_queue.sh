#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260604/selected10_wallwm_adaptive_h3_wan_n16_meat100}"
BLOCK_INDEX="${BLOCK_INDEX:-13}"
CHECKPOINT_STEPS="${CHECKPOINT_STEPS:-5000 10000 15000}"
MAX_EPISODES="${MAX_EPISODES:-25}"
GPU="${GPU:-0,1}"
DISPLAY="${DISPLAY:-:142}"
WAIT_SESSION="${WAIT_SESSION:-meat_BC_block13_eval_20260608}"

B_RUN_ROOT="${B_RUN_ROOT:-${BASE}/runs/B_vpp_continued_20k_block13_full_event_b32_2gpu_prefetch2}"
C_RUN_ROOT="${C_RUN_ROOT:-${BASE}/runs/C_gq_vpp_clean_20k_block13_full_event_b32_2gpu_prefetch2}"

wait_for_session() {
  local session="$1"
  echo "[$(date '+%F %T %Z')] Waiting for tmux session to finish: ${session}"
  while tmux list-sessions -F '#S' 2>/dev/null | grep -qx "${session}"; do
    sleep 60
  done
  echo "[$(date '+%F %T %Z')] Wait session finished: ${session}"
}

run_ckpt_eval() {
  local name="$1"
  local run_root="$2"
  local step="$3"
  local ckpt="${run_root}/policy_video/checkpoint_step_${step}.pt"
  local out_base="${run_root}/eval_online_wan_flf_oracle_goal_ckpt${step}"

  if [[ ! -f "${ckpt}" ]]; then
    echo "Missing checkpoint: ${ckpt}" >&2
    exit 1
  fi

  echo "[$(date '+%F %T %Z')] Starting eval ${name} checkpoint_step_${step}"
  echo "  checkpoint=${ckpt}"
  echo "  out_base=${out_base}_{train,val}${MAX_EPISODES}"

  BLOCK_INDEX="${BLOCK_INDEX}" \
  RUN_ROOT="${run_root}" \
  CHECKPOINT="${ckpt}" \
  MAX_EPISODES="${MAX_EPISODES}" \
  GPU="${GPU}" \
  DISPLAY="${DISPLAY}" \
  OUT_DIR_BASE="${out_base}" \
    bash scripts/eval_meat100_wan_block_online_train25_val25.sh

  echo "[$(date '+%F %T %Z')] Finished eval ${name} checkpoint_step_${step}"
}

wait_for_session "${WAIT_SESSION}"

for step in ${CHECKPOINT_STEPS}; do
  run_ckpt_eval "B_vpp_continued" "${B_RUN_ROOT}" "${step}"
done

for step in ${CHECKPOINT_STEPS}; do
  run_ckpt_eval "C_gq_vpp" "${C_RUN_ROOT}" "${step}"
done

echo "[$(date '+%F %T %Z')] B/C checkpoint eval queue finished."
