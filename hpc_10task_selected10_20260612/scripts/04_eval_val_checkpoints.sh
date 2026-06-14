#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
load_config "${1:-}"
repo_cd

METHODS="${METHODS:-main}"
CHECKPOINTS="${CHECKPOINTS:-${EVAL_CHECKPOINTS}}"
EPISODES_PER_TASK="${EPISODES_PER_TASK:-${VAL_EPISODES_PER_TASK}}"
TOTAL_EPISODES="$(( $(task_count) * EPISODES_PER_TASK ))"
EVAL_TAG="${EVAL_TAG:-val_eval_$(date +%Y%m%d_%H%M%S)}"

for method in ${METHODS}; do
  method_settings "${method}"
  train_action_dir="${TRAIN_BASE}/${ACTION_CACHE_NAME}"
  eval_action_dir="${EVAL_BASE}/${ACTION_CACHE_NAME}"
  train_feature_dir="${TRAIN_BASE}/event_ordinary_text_cache_n16"
  eval_feature_dir="${EVAL_BASE}/event_ordinary_text_cache_n16"
  run_root="${RUN_ROOT}/runs/${RUN_NAME}_b${BATCH_SIZE}x${NUM_GPUS}_steps${MAX_STEPS}"

  for ckpt in ${CHECKPOINTS}; do
    checkpoint="$(checkpoint_arg "${run_root}" "${ckpt}")"
    if [[ "${checkpoint}" != "latest" && "${checkpoint}" != "last" && "${checkpoint}" != "best" ]]; then
      ensure_file "${checkpoint}"
    fi
    out_dir="${run_root}/eval_${EVAL_TAG}_${METHOD_KEY}_ckpt${ckpt}_val${EPISODES_PER_TASK}per_task"
    echo "Eval val: ${METHOD_TITLE} ckpt=${ckpt}"
    BASE="${TRAIN_BASE}" \
    RUN_ROOT="${run_root}" \
    ACTION_DIR="${eval_action_dir}" \
    FEATURE_DIR="${eval_feature_dir}" \
    CHECKPOINT="${checkpoint}" \
    TASKS="${TASKS_STR}" \
    SPLIT="val" \
    MAX_EPISODES="${TOTAL_EPISODES}" \
    MAX_EPISODES_PER_TASK="${EPISODES_PER_TASK}" \
    OUT_DIR="${out_dir}" \
    GPU="${EVAL_GPU}" \
    DISPLAY="${DISPLAY}" \
    WAN_BLOCK_INDEX="${WAN_BLOCK_INDEX}" \
    WAN_PYTHON="${WAN_PYTHON}" \
    WAN_BASE_MODEL="${WAN_BASE_MODEL}" \
    WAN_LORA_DIR="${WAN_LORA_DIR}" \
    WAN_NUM_INFERENCE_STEPS="${WAN_NUM_INFERENCE_STEPS}" \
    WAN_GUIDANCE_SCALE="${WAN_GUIDANCE_SCALE}" \
    WAN_LORA_SCALE="${WAN_LORA_SCALE}" \
    WAN_DTYPE="${WAN_DTYPE}" \
    WAN_SAVE_DTYPE="${WAN_SAVE_DTYPE}" \
    WAN_DEVICE_MAP="${WAN_DEVICE_MAP}" \
    WAN_PROMPT_FIELD="${WAN_PROMPT_FIELD}" \
    SAMPLE_STEPS="${EVAL_SAMPLE_STEPS}" \
    INCLUDE_REPLAN_PLAN_STEPS="${INCLUDE_REPLAN_PLAN_STEPS}" \
    EXECUTE_MASK_KEY="${EXECUTE_MASK_KEY}" \
    RECORD_VIDEO="${RECORD_VIDEO}" \
    RECORD_VIDEO_HEADLESS="${RECORD_VIDEO_HEADLESS}" \
    RECORD_VIEW="${RECORD_VIEW}" \
      bash "${REPO_ROOT}/scripts/eval_selected10_wan_vpp_online.sh"
  done
done

python "${PACKAGE_ROOT}/tools/collect_eval_results.py" "${RUN_ROOT}/runs"
