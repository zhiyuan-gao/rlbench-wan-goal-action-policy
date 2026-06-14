#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${REPO_ROOT}/data"

source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

RGB_ROOT="${RGB_ROOT:-/raid/home/than/rlbench_rgb3_peract18_200eps_20260516}"
EPISODE_MANIFEST="${EPISODE_MANIFEST:-/raid/home/than/zhiyuan/corl2026/action_model_repos/keypoint_probe/selected_5tasks100_keypoint_oracle_20260524.jsonl}"
KEYPOINT_SAMPLE_EVERY_N="${KEYPOINT_SAMPLE_EVERY_N:-10}"
LATENT_VARIANT="${LATENT_VARIANT:-pooled_all}"
WORK_ROOT="${WORK_ROOT:-/raid/home/than/vla_lift3d_waypoint_regression_3tasks100_augN${KEYPOINT_SAMPLE_EVERY_N}_${LATENT_VARIANT}_20260524}"
ACTION_DIR="${ACTION_DIR:-${WORK_ROOT}/action_cache_lift3d_waypoints_n${KEYPOINT_SAMPLE_EVERY_N}}"
FEATURE_DIR="${FEATURE_DIR:-${WORK_ROOT}/text_cache}"
VIDEO_LATENT_DIR="${VIDEO_LATENT_DIR:-${WORK_ROOT}/gt_dinov2_${LATENT_VARIANT}_latents}"
RUN_ROOT="${RUN_ROOT:-${WORK_ROOT}/runs}"
ORACLE_OUT_DIR="${ORACLE_OUT_DIR:-${WORK_ROOT}/gt_action_cache_oracle_rollout}"

TASKS="${TASKS:-slide_block_to_target stack_blocks open_drawer}"
MAX_EPISODES_PER_TASK="${MAX_EPISODES_PER_TASK:-100}"
VAL_RATIO="${VAL_RATIO:-0.1}"

ACTION_HORIZON="${ACTION_HORIZON:-1}"
EXECUTE_HORIZON="${EXECUTE_HORIZON:-1}"
VIDEO_HORIZON="${VIDEO_HORIZON:-15}"
ACTION_FORMAT="${ACTION_FORMAT:-lift3d_delta7}"
ANCHOR_MODE="${ANCHOR_MODE:-heuristic_keypoint}"
PROPRIO_MODE="${PROPRIO_MODE:-ee_rpy}"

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

RUN_CACHE="${RUN_CACHE:-1}"
RUN_ORACLE="${RUN_ORACLE:-1}"
RUN_EXPORT="${RUN_EXPORT:-1}"
RUN_TRAIN="${RUN_TRAIN:-1}"
OVERWRITE_ACTION_CACHE="${OVERWRITE_ACTION_CACHE:-0}"
OVERWRITE_TEXT_CACHE="${OVERWRITE_TEXT_CACHE:-0}"
OVERWRITE_VIDEO_LATENTS="${OVERWRITE_VIDEO_LATENTS:-0}"

MAX_STEPS="${MAX_STEPS:-50000}"
EVAL_EVERY="${EVAL_EVERY:-2500}"
SAVE_EVERY="${SAVE_EVERY:-5000}"
GPU="${GPU:-0,1}"
NUM_GPUS="${NUM_GPUS:-2}"
D_MODEL="${D_MODEL:-512}"
COND_LAYERS="${COND_LAYERS:-4}"
ACTION_LAYERS="${ACTION_LAYERS:-8}"
NHEAD="${NHEAD:-8}"
HEAD_TYPE="${HEAD_TYPE:-regression}"
GRIPPER_LOSS_WEIGHT="${GRIPPER_LOSS_WEIGHT:-0.2}"

ORACLE_MAX_EPISODES_PER_TASK="${ORACLE_MAX_EPISODES_PER_TASK:-5}"
ORACLE_ARM_MODE="${ORACLE_ARM_MODE:-planning}"
ORACLE_COLLISION_CHECKING="${ORACLE_COLLISION_CHECKING:-0}"

case "${LATENT_VARIANT}" in
  pooled_all)
    CURRENT_TOKEN_MODE="${CURRENT_TOKEN_MODE:-pooled}"
    RESIDUAL_TOKEN_MODE="${RESIDUAL_TOKEN_MODE:-pooled}"
    DEFAULT_BATCH_SIZE=96
    DEFAULT_MAX_COND_TOKENS=64
    ;;
  current_patch_future_pooled)
    CURRENT_TOKEN_MODE="${CURRENT_TOKEN_MODE:-patch}"
    RESIDUAL_TOKEN_MODE="${RESIDUAL_TOKEN_MODE:-pooled}"
    DEFAULT_BATCH_SIZE=24
    DEFAULT_MAX_COND_TOKENS=1024
    ;;
  current_patch_only)
    CURRENT_TOKEN_MODE="${CURRENT_TOKEN_MODE:-patch}"
    RESIDUAL_TOKEN_MODE="${RESIDUAL_TOKEN_MODE:-none}"
    DEFAULT_BATCH_SIZE=24
    DEFAULT_MAX_COND_TOKENS=1024
    ;;
  *)
    echo "Unknown LATENT_VARIANT=${LATENT_VARIANT}. Expected pooled_all, current_patch_future_pooled, or current_patch_only." >&2
    exit 1
    ;;
esac
BATCH_SIZE="${BATCH_SIZE:-${DEFAULT_BATCH_SIZE}}"
MAX_COND_TOKENS="${MAX_COND_TOKENS:-${DEFAULT_MAX_COND_TOKENS}}"

log() {
  echo "[$(date '+%F %T')] $*"
}

task_args=()
for task in ${TASKS}; do
  task_args+=(--task "${task}")
done

if [[ "${OVERWRITE_ACTION_CACHE}" == "1" ]]; then
  rm -rf "${ACTION_DIR}"
fi
if [[ "${OVERWRITE_TEXT_CACHE}" == "1" ]]; then
  rm -rf "${FEATURE_DIR}"
fi
if [[ "${OVERWRITE_VIDEO_LATENTS}" == "1" ]]; then
  rm -rf "${VIDEO_LATENT_DIR}"
fi

mkdir -p "${WORK_ROOT}" "${RUN_ROOT}"

log "LIFT3D-style keypoint multitask pipeline"
log "TASKS=${TASKS}"
log "RGB_ROOT=${RGB_ROOT}"
log "EPISODE_MANIFEST=${EPISODE_MANIFEST}"
log "WORK_ROOT=${WORK_ROOT}"
log "ACTION_FORMAT=${ACTION_FORMAT} ANCHOR_MODE=${ANCHOR_MODE} PROPRIO_MODE=${PROPRIO_MODE}"
log "H_a=${ACTION_HORIZON} H_e=${EXECUTE_HORIZON} H_v=${VIDEO_HORIZON} HEAD_TYPE=${HEAD_TYPE}"
log "KEYPOINT_SAMPLE_EVERY_N=${KEYPOINT_SAMPLE_EVERY_N}"
log "LATENT_VARIANT=${LATENT_VARIANT} CURRENT_TOKEN_MODE=${CURRENT_TOKEN_MODE} RESIDUAL_TOKEN_MODE=${RESIDUAL_TOKEN_MODE}"
log "BATCH_SIZE=${BATCH_SIZE} MAX_COND_TOKENS=${MAX_COND_TOKENS}"
log "GPU=${GPU} NUM_GPUS=${NUM_GPUS}"

if [[ "${RUN_CACHE}" == "1" ]]; then
  if [[ ! -f "${ACTION_DIR}/stage1_actions_h${ACTION_HORIZON}_exec${EXECUTE_HORIZON}.npz" || ! -f "${ACTION_DIR}/sample_index.jsonl" ]]; then
    log "Building action cache"
    python "${DATA_DIR}/build_stage1_replanning_action_cache.py" \
      --root "${RGB_ROOT}" \
      --out-dir "${ACTION_DIR}" \
      --episode-manifest "${EPISODE_MANIFEST}" \
      "${task_args[@]}" \
      --max-episodes-per-task "${MAX_EPISODES_PER_TASK}" \
      --action-horizon "${ACTION_HORIZON}" \
      --execute-horizon "${EXECUTE_HORIZON}" \
      --video-horizon "${VIDEO_HORIZON}" \
      --anchor-mode "${ANCHOR_MODE}" \
      --action-format "${ACTION_FORMAT}" \
      --keypoint-action-chunks \
      --keypoint-sample-every-n "${KEYPOINT_SAMPLE_EVERY_N}" \
      --residual-video-exclude-current \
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
fi

if [[ "${RUN_ORACLE}" == "1" ]]; then
  log "Running GT action-cache oracle rollout in rlbench env"
  oracle_collision_args=()
  if [[ "${ORACLE_COLLISION_CHECKING}" == "1" ]]; then
    oracle_collision_args+=(--collision-checking)
  fi
  set +u
  source /raid/home/than/CONDA_INIT.sh
  conda activate rlbench
  set -u
  python "${REPO_ROOT}/eval/gt_action_cache_rollout.py" \
    --action-dir "${ACTION_DIR}" \
    --out-dir "${ORACLE_OUT_DIR}" \
    --split val \
    "${task_args[@]}" \
    --max-episodes-per-task "${ORACLE_MAX_EPISODES_PER_TASK}" \
    --execute-horizon "${EXECUTE_HORIZON}" \
    --arm-mode "${ORACLE_ARM_MODE}" \
    --continue-after-invalid \
    "${oracle_collision_args[@]}"

  set +u
  conda activate "${VLA_CONDA_ENV:-vla-dinov2}"
  set -u
fi

if [[ "${RUN_EXPORT}" == "1" ]]; then
  if [[ ! -f "${VIDEO_LATENT_DIR}/video_latents.npy" ]]; then
    log "Exporting current-frame + GT residual-future DINOv2 latent cache"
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
      --current-token-mode "${CURRENT_TOKEN_MODE}"
      --residual-token-mode "${RESIDUAL_TOKEN_MODE}"
      --exclude-current-from-gt-residual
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

  log "Validating video latent cache"
  python "${DATA_DIR}/validate_video_latent_cache.py" \
    --latent-dir "${VIDEO_LATENT_DIR}" \
    --action-dir "${ACTION_DIR}"
fi

if [[ "${RUN_TRAIN}" == "1" ]]; then
  log "Training one multitask action policy"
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
  NUM_GPUS="${NUM_GPUS}" \
  MAX_COND_TOKENS="${MAX_COND_TOKENS}" \
  D_MODEL="${D_MODEL}" \
  COND_LAYERS="${COND_LAYERS}" \
  ACTION_LAYERS="${ACTION_LAYERS}" \
  NHEAD="${NHEAD}" \
  ACTION_HORIZON="${ACTION_HORIZON}" \
  EXECUTE_HORIZON="${EXECUTE_HORIZON}" \
  VIDEO_HORIZON="${VIDEO_HORIZON}" \
  HEAD_TYPE="${HEAD_TYPE}" \
  GRIPPER_LOSS_WEIGHT="${GRIPPER_LOSS_WEIGHT}" \
  bash "${REPO_ROOT}/scripts/train_action_model.sh" "lift3d_keypoint_3tasks100"
fi

cat <<EOF

Done / launched:
  ACTION_DIR=${ACTION_DIR}
  FEATURE_DIR=${FEATURE_DIR}
  VIDEO_LATENT_DIR=${VIDEO_LATENT_DIR}
  ORACLE_OUT_DIR=${ORACLE_OUT_DIR}
  RUN_ROOT=${RUN_ROOT}
EOF
