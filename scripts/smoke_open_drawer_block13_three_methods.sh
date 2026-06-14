#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_open_drawer100}"
BLOCK_INDEX="${BLOCK_INDEX:-13}"
METHODS="${METHODS:-vpp view_router gcvf}"
STAMP="${STAMP:-$(date '+%Y%m%d_%H%M%S')}"
SMOKE_ROOT="${SMOKE_ROOT:-${BASE}/runs/smoke_open_drawer_block${BLOCK_INDEX}_three_methods_${STAMP}}"
LOG="${LOG:-${SMOKE_ROOT}/smoke.log}"

mkdir -p "${SMOKE_ROOT}"
exec > >(tee -a "${LOG}") 2>&1

echo "[$(date '+%F %T %Z')] smoke root: ${SMOKE_ROOT}"

for method in ${METHODS}; do
  run_root="${SMOKE_ROOT}/${method}"
  echo "[$(date '+%F %T %Z')] smoke start method=${method}"
  BASE="${BASE}" \
  BLOCK_INDEX="${BLOCK_INDEX}" \
  METHOD="${method}" \
  RUN_ROOT="${run_root}" \
  MAX_STEPS=1 \
  SAVE_EVERY=1 \
  LOG_EVERY=1 \
  EVAL_EVERY=0 \
  BATCH_SIZE="${SMOKE_BATCH_SIZE:-2}" \
  NUM_WORKERS="${SMOKE_NUM_WORKERS:-0}" \
  PREFETCH_FACTOR=2 \
  PERSISTENT_WORKERS=0 \
  PIN_MEMORY=1 \
  GPU="${GPU:-0,1}" \
  NUM_GPUS="${NUM_GPUS:-2}" \
    bash scripts/train_open_drawer_wan_block13_h3.sh
  if [[ ! -f "${run_root}/policy_video/last.pt" ]]; then
    echo "Smoke did not produce last.pt for method=${method}: ${run_root}/policy_video/last.pt" >&2
    exit 1
  fi
  echo "[$(date '+%F %T %Z')] smoke ok method=${method}"
done

echo "[$(date '+%F %T %Z')] all open_drawer block${BLOCK_INDEX} method smokes passed"
