#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260602/selected10_wallwm_adaptive_h3}"
ACTION_DIR="${ACTION_DIR:-${BASE}/action_cache_adaptive_absolute_rpy7_h3}"
FEATURE_DIR="${FEATURE_DIR:-${BASE}/event_ordinary_text_cache}"
VIDEO_LATENT_DIR="${VIDEO_LATENT_DIR:-${BASE}/wan_hidden_tokens_vpp_style_latents}"
RUN_ROOT="${RUN_ROOT:-${BASE}/runs/real_wan_vpp_adaptive_h3}"

ACTION_HORIZON="${ACTION_HORIZON:-3}"
EXECUTE_HORIZON="${EXECUTE_HORIZON:-3}"
VIDEO_HORIZON="${VIDEO_HORIZON:-15}"
MAX_STEPS="${MAX_STEPS:-50000}"
BATCH_SIZE="${BATCH_SIZE:-2}"
SAVE_EVERY="${SAVE_EVERY:-5000}"
LOG_EVERY="${LOG_EVERY:-100}"
EVAL_EVERY="${EVAL_EVERY:-0}"
GPU="${GPU:-0,1}"
NUM_GPUS="${NUM_GPUS:-2}"
HEAD_TYPE="${HEAD_TYPE:-diffusion}"
TASK_SAMPLING="${TASK_SAMPLING:-task_uniform}"
PROPRIO_MODE="${PROPRIO_MODE:-ee_rotvec}"
MAX_COND_TOKENS="${MAX_COND_TOKENS:-320}"
VIDEO_ADAPTER="${VIDEO_ADAPTER:-perceiver}"
VIDEO_ADAPTER_TOKENS="${VIDEO_ADAPTER_TOKENS:-256}"
VIDEO_ADAPTER_LAYERS="${VIDEO_ADAPTER_LAYERS:-2}"
VIDEO_ADAPTER_HEADS="${VIDEO_ADAPTER_HEADS:-8}"
VIDEO_ADAPTER_FF_MULT="${VIDEO_ADAPTER_FF_MULT:-4}"
VIDEO_ADAPTER_FRAMES="${VIDEO_ADAPTER_FRAMES:-6}"
VIDEO_ADAPTER_VPP_TEMPORAL="${VIDEO_ADAPTER_VPP_TEMPORAL:-1}"

if [[ ! -f "${ACTION_DIR}/stage1_actions_h${ACTION_HORIZON}_exec${EXECUTE_HORIZON}.npz" ]]; then
  echo "Missing H=3 action cache: ${ACTION_DIR}/stage1_actions_h${ACTION_HORIZON}_exec${EXECUTE_HORIZON}.npz" >&2
  exit 1
fi
if [[ ! -f "${FEATURE_DIR}/text_features.npy" ]]; then
  echo "Missing text cache: ${FEATURE_DIR}/text_features.npy" >&2
  exit 1
fi
if [[ ! -f "${VIDEO_LATENT_DIR}/video_latents.npy" ]]; then
  echo "Missing Wan hidden-token cache: ${VIDEO_LATENT_DIR}/video_latents.npy" >&2
  echo "Export Wan hidden tokens first, or set VIDEO_LATENT_DIR to an existing cache." >&2
  exit 1
fi

RUN_ROOT="${RUN_ROOT}" \
ACTION_DIR="${ACTION_DIR}" \
FEATURE_DIR="${FEATURE_DIR}" \
VIDEO_LATENT_DIR="${VIDEO_LATENT_DIR}" \
GPU="${GPU}" \
NUM_GPUS="${NUM_GPUS}" \
MAX_STEPS="${MAX_STEPS}" \
BATCH_SIZE="${BATCH_SIZE}" \
SAVE_EVERY="${SAVE_EVERY}" \
LOG_EVERY="${LOG_EVERY}" \
EVAL_EVERY="${EVAL_EVERY}" \
PROPRIO_MODE="${PROPRIO_MODE}" \
MAX_COND_TOKENS="${MAX_COND_TOKENS}" \
ACTION_HORIZON="${ACTION_HORIZON}" \
EXECUTE_HORIZON="${EXECUTE_HORIZON}" \
VIDEO_HORIZON="${VIDEO_HORIZON}" \
HEAD_TYPE="${HEAD_TYPE}" \
TASK_SAMPLING="${TASK_SAMPLING}" \
VIDEO_ADAPTER="${VIDEO_ADAPTER}" \
VIDEO_ADAPTER_TOKENS="${VIDEO_ADAPTER_TOKENS}" \
VIDEO_ADAPTER_LAYERS="${VIDEO_ADAPTER_LAYERS}" \
VIDEO_ADAPTER_HEADS="${VIDEO_ADAPTER_HEADS}" \
VIDEO_ADAPTER_FF_MULT="${VIDEO_ADAPTER_FF_MULT}" \
VIDEO_ADAPTER_FRAMES="${VIDEO_ADAPTER_FRAMES}" \
VIDEO_ADAPTER_VPP_TEMPORAL="${VIDEO_ADAPTER_VPP_TEMPORAL}" \
bash "${SCRIPT_DIR}/train_action_model.sh" "selected10_wallwm_adaptive_wan_vpp_h3"
