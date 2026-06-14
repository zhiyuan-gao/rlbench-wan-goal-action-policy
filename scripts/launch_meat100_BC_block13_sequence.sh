#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260604/selected10_wallwm_adaptive_h3_wan_n16_meat100}"
BLOCK_INDEX="${BLOCK_INDEX:-13}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${BASE}/runs/vpp_20k_block13_full_event_b32_2gpu_prefetch2/policy_video/latest.pt}"

COMMON_ENV=(
  BASE="${BASE}"
  BLOCK_INDEX="${BLOCK_INDEX}"
  INIT_CHECKPOINT="${INIT_CHECKPOINT}"
  INIT_STRICT=0
  MAX_STEPS=20000
  SAVE_EVERY=5000
  LOG_EVERY=100
  EVAL_EVERY=0
  BATCH_SIZE=32
  NUM_WORKERS=4
  PREFETCH_FACTOR=2
  PERSISTENT_WORKERS=1
  PIN_MEMORY=1
  GPU=0,1
  NUM_GPUS=2
)

run_one() {
  local adapter="$1"
  local run_root="$2"

  echo "[$(date)] Starting ${adapter} training"
  echo "  run_root=${run_root}"
  echo "  init=${INIT_CHECKPOINT}"

  env \
    "${COMMON_ENV[@]}" \
    VIDEO_ADAPTER="${adapter}" \
    RUN_ROOT="${run_root}" \
    bash scripts/train_meat100_wan_block_ablation_h3.sh

  echo "[$(date)] Finished ${adapter} training"
}

B_RUN_ROOT="${B_RUN_ROOT:-${BASE}/runs/B_vpp_continued_20k_block13_full_event_b32_2gpu_prefetch2}"
C_RUN_ROOT="${C_RUN_ROOT:-${BASE}/runs/C_gq_vpp_clean_20k_block13_full_event_b32_2gpu_prefetch2}"

run_one "vpp" "${B_RUN_ROOT}"
run_one "gq_vpp" "${C_RUN_ROOT}"

echo "[$(date)] B/C sequence finished."
