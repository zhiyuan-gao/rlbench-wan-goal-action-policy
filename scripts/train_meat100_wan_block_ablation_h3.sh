#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260604/selected10_wallwm_adaptive_h3_wan_n16_meat100}"
BLOCK_INDEX="${BLOCK_INDEX:-27}"

export BASE
export ACTION_DIR="${ACTION_DIR:-${BASE}/action_cache_event_ordinary_absolute_rpy7_h3_n16}"
export FEATURE_DIR="${FEATURE_DIR:-${BASE}/event_ordinary_text_cache_n16}"
export VIDEO_LATENT_DIR="${VIDEO_LATENT_DIR:-${BASE}/wan_raw_hidden_block${BLOCK_INDEX}_event_start_ordinary_replan}"
export RUN_ROOT="${RUN_ROOT:-${BASE}/runs/vpp_20k_block${BLOCK_INDEX}_full_event_b32_2gpu_prefetch2}"

export MAX_STEPS="${MAX_STEPS:-20000}"
export BATCH_SIZE="${BATCH_SIZE:-32}"
export SAVE_EVERY="${SAVE_EVERY:-5000}"
export LOG_EVERY="${LOG_EVERY:-100}"
export EVAL_EVERY="${EVAL_EVERY:-0}"
export GPU="${GPU:-0,1}"
export NUM_GPUS="${NUM_GPUS:-2}"
export NUM_WORKERS="${NUM_WORKERS:-4}"
export PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"
export PERSISTENT_WORKERS="${PERSISTENT_WORKERS:-1}"
export PIN_MEMORY="${PIN_MEMORY:-1}"

export HEAD_TYPE="${HEAD_TYPE:-diffusion}"
export TASK_SAMPLING="${TASK_SAMPLING:-row_uniform}"
export PROPRIO_MODE="${PROPRIO_MODE:-ee_rotvec}"
export ACTION_HORIZON="${ACTION_HORIZON:-3}"
export EXECUTE_HORIZON="${EXECUTE_HORIZON:-3}"
export VIDEO_HORIZON="${VIDEO_HORIZON:-15}"
export MAX_COND_TOKENS="${MAX_COND_TOKENS:-320}"

export VIDEO_ADAPTER="${VIDEO_ADAPTER:-vpp}"
export VIDEO_ADAPTER_TOKENS="${VIDEO_ADAPTER_TOKENS:-256}"
export VIDEO_ADAPTER_LAYERS="${VIDEO_ADAPTER_LAYERS:-2}"
export VIDEO_ADAPTER_HEADS="${VIDEO_ADAPTER_HEADS:-8}"
export VIDEO_ADAPTER_FF_MULT="${VIDEO_ADAPTER_FF_MULT:-4}"
export VIDEO_ADAPTER_FRAMES="${VIDEO_ADAPTER_FRAMES:-6}"
export VIDEO_ADAPTER_VPP_TEMPORAL="${VIDEO_ADAPTER_VPP_TEMPORAL:-1}"

if [[ ! -f "${VIDEO_LATENT_DIR}/video_latents.npy" ]]; then
  echo "Missing block ${BLOCK_INDEX} Wan hidden cache: ${VIDEO_LATENT_DIR}/video_latents.npy" >&2
  echo "Run scripts/export_meat100_wan_block_hidden_cache.sh first." >&2
  exit 1
fi

exec bash "${REPO_ROOT}/scripts/train_selected10_wallwm_event_wan_vpp_h3.sh"
