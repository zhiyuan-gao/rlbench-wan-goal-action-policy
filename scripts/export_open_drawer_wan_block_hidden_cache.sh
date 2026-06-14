#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_open_drawer100}"
ACTION_DIR="${ACTION_DIR:-${BASE}/action_cache_event_ordinary_absolute_rpy7_h3_n16}"
TASK="${TASK:-open_drawer}"
BLOCK_INDEX="${BLOCK_INDEX:-13}"
OUT_DIR="${OUT_DIR:-${BASE}/wan_raw_hidden_block${BLOCK_INDEX}_event_start_ordinary_replan}"
LOG_DIR="${LOG_DIR:-${BASE}/logs}"

WAN_PYTHON="${WAN_PYTHON:-/raid/home/than/miniforge3/envs/flux-kontext/bin/python}"
WAN_BASE_MODEL="${WAN_BASE_MODEL:-/raid/home/than/zhiyuan/finetrainers/pretrained_models/Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers}"
WAN_LORA_DIR="${WAN_LORA_DIR:-/raid/home/than/zhiyuan/corl2026/Rlbench_contact_LoRA}"
WAN_DEVICE_MAP="${WAN_DEVICE_MAP:-balanced}"
WAN_DTYPE="${WAN_DTYPE:-bf16}"
WAN_SAVE_DTYPE="${WAN_SAVE_DTYPE:-fp16}"
WAN_NUM_INFERENCE_STEPS="${WAN_NUM_INFERENCE_STEPS:-1}"
WAN_GUIDANCE_SCALE="${WAN_GUIDANCE_SCALE:-1.0}"
WAN_LORA_SCALE="${WAN_LORA_SCALE:-1.0}"
WAN_PROMPT_FIELD="${WAN_PROMPT_FIELD:-description}"
WAN_SEED="${WAN_SEED:-0}"
GPU="${GPU:-0,1}"
PROGRESS_EVERY="${PROGRESS_EVERY:-10}"
OVERWRITE="${OVERWRITE:-0}"

mkdir -p "${LOG_DIR}"
log_path="${LOG_DIR}/export_wan_block${BLOCK_INDEX}_event_start_ordinary_replan.log"

extra_args=(--resume)
if [[ "${OVERWRITE}" == "1" ]]; then
  extra_args=(--overwrite)
fi

echo "[$(date '+%F %T')] Exporting ${TASK} Wan hidden cache block=${BLOCK_INDEX}" | tee "${log_path}"
echo "ACTION_DIR=${ACTION_DIR}" | tee -a "${log_path}"
echo "OUT_DIR=${OUT_DIR}" | tee -a "${log_path}"

CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 "${WAN_PYTHON}" \
  "${REPO_ROOT}/data/export_wan_hstack_raw_hidden_cache.py" \
  --action-dir "${ACTION_DIR}" \
  --out-dir "${OUT_DIR}" \
  --task "${TASK}" \
  --sample-kind adjusted_event \
  --sample-kind event_ordinary_frame \
  --sample-kind event_replan_keypoint \
  --base-model "${WAN_BASE_MODEL}" \
  --lora-dir "${WAN_LORA_DIR}" \
  --block-index "${BLOCK_INDEX}" \
  --num-inference-steps "${WAN_NUM_INFERENCE_STEPS}" \
  --guidance-scale "${WAN_GUIDANCE_SCALE}" \
  --lora-scale "${WAN_LORA_SCALE}" \
  --device-map "${WAN_DEVICE_MAP}" \
  --dtype "${WAN_DTYPE}" \
  --save-dtype "${WAN_SAVE_DTYPE}" \
  --prompt-field "${WAN_PROMPT_FIELD}" \
  --seed "${WAN_SEED}" \
  --progress-every "${PROGRESS_EVERY}" \
  "${extra_args[@]}" \
  2>&1 | tee -a "${log_path}"

"${WAN_PYTHON}" "${REPO_ROOT}/data/validate_video_latent_cache.py" \
  --latent-dir "${OUT_DIR}" \
  --action-dir "${ACTION_DIR}" \
  2>&1 | tee -a "${log_path}"

echo "[$(date '+%F %T')] Finished ${TASK} Wan hidden cache block=${BLOCK_INDEX}" | tee -a "${log_path}"
