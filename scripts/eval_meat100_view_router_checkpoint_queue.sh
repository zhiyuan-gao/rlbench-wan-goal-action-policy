#!/usr/bin/env bash
set -euo pipefail

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260604/selected10_wallwm_adaptive_h3_wan_n16_meat100}"
REPO="${REPO:-/raid/home/than/zhiyuan/corl2026/rlbench_wan_vpp_action_policy_20260603}"
RUN_ROOT="${RUN_ROOT:-${BASE}/runs/view_router_20k_block13_full_event_b32_2gpu_prefetch2}"
GPU="${GPU:-0,1}"
MAX_EPISODES="${MAX_EPISODES:-25}"
WAIT_SESSION="${WAIT_SESSION:-wan_block13_view_router_eval}"
LOG="${LOG:-${RUN_ROOT}/logs/eval_checkpoint_steps_5000_10000_15000.log}"

mkdir -p "$(dirname "${LOG}")"
exec > >(tee -a "${LOG}") 2>&1

cd "${REPO}"

echo "[$(date '+%F %T %Z')] waiting for latest eval session: ${WAIT_SESSION}"
while tmux list-sessions -F '#S' 2>/dev/null | grep -qx "${WAIT_SESSION}"; do
  sleep 60
done

echo "[$(date '+%F %T %Z')] latest eval session finished; starting checkpoint-step evals"
for step in 5000 10000 15000; do
  ckpt="checkpoint_step_${step}.pt"
  out_base="${RUN_ROOT}/eval_online_wan_flf_oracle_goal_ckpt${step}"
  if [[ ! -f "${RUN_ROOT}/policy_video/${ckpt}" ]]; then
    echo "Missing checkpoint: ${RUN_ROOT}/policy_video/${ckpt}" >&2
    exit 1
  fi
  echo "[$(date '+%F %T %Z')] eval ${ckpt} -> ${out_base}_{train,val}${MAX_EPISODES}"
  BLOCK_INDEX=13 \
  RUN_ROOT="${RUN_ROOT}" \
  CHECKPOINT="${RUN_ROOT}/policy_video/${ckpt}" \
  MAX_EPISODES="${MAX_EPISODES}" \
  GPU="${GPU}" \
  OUT_DIR_BASE="${out_base}" \
    bash scripts/eval_meat100_wan_block_online_train25_val25.sh
  echo "[$(date '+%F %T %Z')] finished ${ckpt}"
done

echo "[$(date '+%F %T %Z')] all checkpoint-step evals finished"
