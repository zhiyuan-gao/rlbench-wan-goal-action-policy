#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${REPO_ROOT}/data"

# This validation path intentionally does not use the trained video model.
# It uses GT future RGB frames as a stand-in and encodes them with DINOv2.
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

RGB_ROOT="${RGB_ROOT:-/raid/home/than/rlbench_rgb3_peract18_200eps_20260516}"
WORK_ROOT="${WORK_ROOT:-/raid/home/than/vla_gt_dinov2_terminal_goal_5tasks100}"
ACTION_DIR="${ACTION_DIR:-${WORK_ROOT}/action_cache_terminal_goal}"
FEATURE_DIR="${FEATURE_DIR:-${WORK_ROOT}/text_cache}"
VIDEO_LATENT_DIR="${VIDEO_LATENT_DIR:-${WORK_ROOT}/gt_dinov2_video_latents}"
RUN_ROOT="${RUN_ROOT:-${WORK_ROOT}/runs}"

TASKS="${TASKS:-open_drawer close_jar push_buttons meat_off_grill turn_tap}"
EXCLUDE_TASKS="${EXCLUDE_TASKS:-reach_and_drag}"
MAX_EPISODES_PER_TASK="${MAX_EPISODES_PER_TASK:-100}"
MAX_EPISODES="${MAX_EPISODES:-}"
VAL_RATIO="${VAL_RATIO:-0.1}"

ACTION_HORIZON="${ACTION_HORIZON:-16}"
EXECUTE_HORIZON="${EXECUTE_HORIZON:-8}"
VIDEO_HORIZON="${VIDEO_HORIZON:-15}"
ACTION_FORMAT="${ACTION_FORMAT:-absolute7}"
PROPRIO_MODE="${PROPRIO_MODE:-ee_rotvec}"
ANCHOR_MODE="${ANCHOR_MODE:-terminal}"

TEXT_DUMMY_DIM="${TEXT_DUMMY_DIM:-0}"
TEXT_MODEL="${TEXT_MODEL:-ViT-B-32}"
TEXT_PRETRAINED="${TEXT_PRETRAINED:-openai}"
TEXT_DEVICE="${TEXT_DEVICE:-cuda}"
TEXT_DTYPE="${TEXT_DTYPE:-float16}"

DINOV2_MODEL="${DINOV2_MODEL:-facebook/dinov2-base}"
DINOV2_CACHE_DIR="${DINOV2_CACHE_DIR:-}"
DINOV2_LOCAL_FILES_ONLY="${DINOV2_LOCAL_FILES_ONLY:-0}"
DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE:-64}"
DINO_DEVICE="${DINO_DEVICE:-cuda}"
DINO_DTYPE="${DINO_DTYPE:-float16}"

RUN_EXPORT="${RUN_EXPORT:-1}"
RUN_TRAIN="${RUN_TRAIN:-1}"
OVERWRITE_ACTION_CACHE="${OVERWRITE_ACTION_CACHE:-0}"
OVERWRITE_TEXT_CACHE="${OVERWRITE_TEXT_CACHE:-0}"
OVERWRITE_VIDEO_LATENTS="${OVERWRITE_VIDEO_LATENTS:-0}"

MAX_STEPS="${MAX_STEPS:-50000}"
BATCH_SIZE="${BATCH_SIZE:-128}"
EVAL_EVERY="${EVAL_EVERY:-2500}"
SAVE_EVERY="${SAVE_EVERY:-5000}"
GPU="${GPU:-0}"
MAX_COND_TOKENS="${MAX_COND_TOKENS:-64}"
D_MODEL="${D_MODEL:-512}"
COND_LAYERS="${COND_LAYERS:-4}"
ACTION_LAYERS="${ACTION_LAYERS:-8}"
NHEAD="${NHEAD:-8}"

log() {
  echo "[$(date '+%F %T')] $*"
}

if [[ ! -d "${RGB_ROOT}" ]]; then
  echo "RGB_ROOT not found: ${RGB_ROOT}" >&2
  exit 1
fi

mkdir -p "${WORK_ROOT}" "${RUN_ROOT}"

task_args=()
for task in ${TASKS}; do
  task_args+=(--task "${task}")
done

exclude_args=(--exclude-task)
if [[ -n "${EXCLUDE_TASKS}" ]]; then
  for task in ${EXCLUDE_TASKS}; do
    exclude_args+=("${task}")
  done
fi

limit_args=()
if [[ -n "${MAX_EPISODES}" ]]; then
  limit_args+=(--max-episodes "${MAX_EPISODES}")
fi
if [[ -n "${MAX_EPISODES_PER_TASK}" ]]; then
  limit_args+=(--max-episodes-per-task "${MAX_EPISODES_PER_TASK}")
fi

if [[ "${OVERWRITE_ACTION_CACHE}" == "1" ]]; then
  rm -rf "${ACTION_DIR}"
fi
if [[ "${OVERWRITE_TEXT_CACHE}" == "1" ]]; then
  rm -rf "${FEATURE_DIR}"
fi
if [[ "${OVERWRITE_VIDEO_LATENTS}" == "1" ]]; then
  rm -rf "${VIDEO_LATENT_DIR}"
fi

log "Validation setup"
log "RGB_ROOT=${RGB_ROOT}"
log "WORK_ROOT=${WORK_ROOT}"
log "TASKS=${TASKS}"
log "H_a=${ACTION_HORIZON} H_e=${EXECUTE_HORIZON} H_v=${VIDEO_HORIZON}"
log "ANCHOR_MODE=${ANCHOR_MODE} ACTION_FORMAT=${ACTION_FORMAT} PROPRIO_MODE=${PROPRIO_MODE}"
log "DINOV2_MODEL=${DINOV2_MODEL}"

if [[ ! -f "${ACTION_DIR}/stage1_actions_h${ACTION_HORIZON}_exec${EXECUTE_HORIZON}.npz" || ! -f "${ACTION_DIR}/sample_index.jsonl" ]]; then
  log "Building terminal-goal action cache"
  python "${DATA_DIR}/build_stage1_replanning_action_cache.py" \
    --root "${RGB_ROOT}" \
    --out-dir "${ACTION_DIR}" \
    "${task_args[@]}" \
    "${exclude_args[@]}" \
    "${limit_args[@]}" \
    --action-horizon "${ACTION_HORIZON}" \
    --execute-horizon "${EXECUTE_HORIZON}" \
    --video-horizon "${VIDEO_HORIZON}" \
    --anchor-mode "${ANCHOR_MODE}" \
    --action-format "${ACTION_FORMAT}" \
    --val-ratio "${VAL_RATIO}"
else
  log "Reusing action cache: ${ACTION_DIR}"
fi

if [[ ! -f "${ACTION_DIR}/current_proprio_state_${PROPRIO_MODE}.npy" ]]; then
  log "Building proprio cache"
  python "${DATA_DIR}/build_stage1_proprio_cache.py" \
    --action-dir "${ACTION_DIR}" \
    --mode "${PROPRIO_MODE}"
else
  log "Reusing proprio cache"
fi

if [[ ! -f "${FEATURE_DIR}/text_features.npy" || ! -f "${FEATURE_DIR}/text_indices.npy" ]]; then
  log "Building task text feature cache"
  text_args=(
    --sample-index "${ACTION_DIR}/sample_index.jsonl"
    --out-dir "${FEATURE_DIR}"
    --model "${TEXT_MODEL}"
    --pretrained "${TEXT_PRETRAINED}"
    --device "${TEXT_DEVICE}"
    --dtype "${TEXT_DTYPE}"
  )
  if [[ "${TEXT_DUMMY_DIM}" != "0" ]]; then
    text_args+=(--dummy-dim "${TEXT_DUMMY_DIM}")
  fi
  python "${DATA_DIR}/build_stage1_text_feature_cache.py" "${text_args[@]}"
else
  log "Reusing text feature cache: ${FEATURE_DIR}"
fi

if [[ "${RUN_EXPORT}" == "1" ]]; then
  if [[ ! -f "${VIDEO_LATENT_DIR}/video_latents.npy" ]]; then
    log "Exporting GT residual-frame DINOv2 latent cache"
    dinov2_args=(
      --action-dir "${ACTION_DIR}"
      --out-dir "${VIDEO_LATENT_DIR}"
      --source gt
      --encoder dinov2
      --dinov2-model "${DINOV2_MODEL}"
      --dinov2-batch-size "${DINOV2_BATCH_SIZE}"
      --device "${DINO_DEVICE}"
      --dtype "${DINO_DTYPE}"
      --num-frames "${VIDEO_HORIZON}"
      --num-views 3
      --overwrite
    )
    if [[ -n "${DINOV2_CACHE_DIR}" ]]; then
      dinov2_args+=(--dinov2-cache-dir "${DINOV2_CACHE_DIR}")
    fi
    if [[ "${DINOV2_LOCAL_FILES_ONLY}" == "1" ]]; then
      dinov2_args+=(--dinov2-local-files-only)
    fi
    python "${DATA_DIR}/export_video_latent_cache.py" "${dinov2_args[@]}"
  else
    log "Reusing video latent cache: ${VIDEO_LATENT_DIR}"
  fi
fi

if [[ -f "${VIDEO_LATENT_DIR}/video_latents.npy" ]]; then
  log "Validating video latent cache"
  python "${DATA_DIR}/validate_video_latent_cache.py" \
    --latent-dir "${VIDEO_LATENT_DIR}" \
    --action-dir "${ACTION_DIR}"
elif [[ "${RUN_TRAIN}" == "1" ]]; then
  echo "VIDEO_LATENT_DIR does not contain video_latents.npy: ${VIDEO_LATENT_DIR}" >&2
  echo "Set RUN_EXPORT=1 or provide an existing VIDEO_LATENT_DIR." >&2
  exit 1
else
  log "Skipping video latent validation because no cache exists and RUN_TRAIN=0"
fi

if [[ "${RUN_TRAIN}" == "1" ]]; then
  log "Training action policy on GT DINOv2 residual-frame tokens"
  ACTION_DIR="${ACTION_DIR}" \
  FEATURE_DIR="${FEATURE_DIR}" \
  VIDEO_LATENT_DIR="${VIDEO_LATENT_DIR}" \
  RUN_ROOT="${RUN_ROOT}" \
  PROPRIO_MODE="${PROPRIO_MODE}" \
  MAX_STEPS="${MAX_STEPS}" \
  BATCH_SIZE="${BATCH_SIZE}" \
  EVAL_EVERY="${EVAL_EVERY}" \
  SAVE_EVERY="${SAVE_EVERY}" \
  GPU="${GPU}" \
  MAX_COND_TOKENS="${MAX_COND_TOKENS}" \
  D_MODEL="${D_MODEL}" \
  COND_LAYERS="${COND_LAYERS}" \
  ACTION_LAYERS="${ACTION_LAYERS}" \
  NHEAD="${NHEAD}" \
  ACTION_HORIZON="${ACTION_HORIZON}" \
  EXECUTE_HORIZON="${EXECUTE_HORIZON}" \
  VIDEO_HORIZON="${VIDEO_HORIZON}" \
  bash "${REPO_ROOT}/scripts/train_action_model.sh" "gt_dinov2_terminal_goal"
fi

cat <<EOF

GT-DINOv2 terminal-goal validation assets:
  ACTION_DIR=${ACTION_DIR}
  FEATURE_DIR=${FEATURE_DIR}
  VIDEO_LATENT_DIR=${VIDEO_LATENT_DIR}
  RUN_ROOT=${RUN_ROOT}

This is a validation proxy only: GT future frames + frozen DINOv2 tokens.
EOF
