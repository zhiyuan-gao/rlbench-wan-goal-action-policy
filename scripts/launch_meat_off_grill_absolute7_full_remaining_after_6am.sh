#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export TZ="${TZ:-Europe/Berlin}"

BASE_ROT="${BASE_ROT:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_meat100_rotvec}"
BASE_RPY="${BASE_RPY:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_meat100}"
TARGET_TIME="${TARGET_TIME:-today 06:00}"
GPU_IDLE_MEM_MB="${GPU_IDLE_MEM_MB:-8000}"

log() {
  echo "[$(date '+%F %T %Z')] $*"
}

target_epoch="$(date -d "${TARGET_TIME}" +%s)"
now_epoch="$(date +%s)"
if (( now_epoch >= target_epoch )); then
  target_epoch="$(date -d "tomorrow 06:00" +%s)"
fi

sleep_seconds=$((target_epoch - now_epoch))
log "scheduled absolute7 run; sleeping ${sleep_seconds}s until $(date -d "@${target_epoch}" '+%F %T %Z')"
sleep "${sleep_seconds}"

while true; do
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    log "nvidia-smi not found; skipping GPU idle check"
    break
  fi
  max_used="$(
    nvidia-smi --id=0,1 --query-gpu=memory.used --format=csv,noheader,nounits \
      | awk 'BEGIN{m=0} {if ($1+0>m) m=$1+0} END{print m}'
  )"
  log "max GPU memory used on GPU0/1 = ${max_used} MiB; threshold=${GPU_IDLE_MEM_MB} MiB"
  if (( max_used <= GPU_IDLE_MEM_MB )); then
    break
  fi
  sleep 300
done

log "starting meat_off_grill absolute7 view-router full-remaining/adaptive-exec training"
cd "${REPO_ROOT}"

BASE="${BASE_ROT}" \
ACTION_DIR="${BASE_ROT}/action_cache_full_remaining_adaptive_exec_absolute7_h3_n16" \
FEATURE_DIR="${BASE_RPY}/event_ordinary_text_cache_n16" \
VIDEO_LATENT_DIR="${BASE_RPY}/wan_raw_hidden_block13_event_start_ordinary_replan" \
RUN_NAME="view_router_20k_block13_full_remaining_adaptive_exec_absolute7_b32_2gpu_prefetch2" \
METHOD=view_router \
BLOCK_INDEX=13 \
PROPRIO_MODE=ee_rotvec \
MAX_STEPS=20000 \
BATCH_SIZE=32 \
GPU=0,1 \
NUM_GPUS=2 \
NUM_WORKERS=4 \
PREFETCH_FACTOR=2 \
PERSISTENT_WORKERS=1 \
PIN_MEMORY=1 \
bash "${REPO_ROOT}/scripts/train_meat_off_grill_block13_view_router_full_remaining_adaptive_exec.sh"
