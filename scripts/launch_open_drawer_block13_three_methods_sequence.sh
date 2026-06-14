#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_open_drawer100}"
BLOCK_INDEX="${BLOCK_INDEX:-13}"
METHODS="${METHODS:-vpp view_router gcvf}"
LOG="${LOG:-${BASE}/runs/open_drawer_block${BLOCK_INDEX}_three_methods_sequence_$(date '+%Y%m%d_%H%M%S').log}"
WAIT_FOR_CACHE="${WAIT_FOR_CACHE:-1}"
POLL_SECONDS="${POLL_SECONDS:-60}"

mkdir -p "$(dirname "${LOG}")"
exec > >(tee -a "${LOG}") 2>&1

cache_dir="${VIDEO_LATENT_DIR:-${BASE}/wan_raw_hidden_block${BLOCK_INDEX}_event_start_ordinary_replan}"

if [[ "${WAIT_FOR_CACHE}" == "1" || "${WAIT_FOR_CACHE}" == "true" || "${WAIT_FOR_CACHE}" == "TRUE" ]]; then
  echo "[$(date '+%F %T %Z')] waiting for cache: ${cache_dir}/summary.json"
  while [[ ! -f "${cache_dir}/summary.json" ]]; do
    sleep "${POLL_SECONDS}"
  done
fi

if [[ ! -f "${cache_dir}/video_latents.npy" ]]; then
  echo "Missing cache: ${cache_dir}/video_latents.npy" >&2
  exit 1
fi

run_one() {
  local method="$1"
  echo "[$(date '+%F %T %Z')] starting open_drawer ${method}"
  BASE="${BASE}" \
  BLOCK_INDEX="${BLOCK_INDEX}" \
  METHOD="${method}" \
    bash scripts/train_open_drawer_wan_block13_h3.sh
  echo "[$(date '+%F %T %Z')] finished open_drawer ${method}"
}

for method in ${METHODS}; do
  run_one "${method}"
done

echo "[$(date '+%F %T %Z')] open_drawer block${BLOCK_INDEX} three-method sequence finished"
