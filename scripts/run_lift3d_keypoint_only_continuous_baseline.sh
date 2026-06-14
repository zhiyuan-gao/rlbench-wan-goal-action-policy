#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${REPO_ROOT}/data"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

RAW_ROOT="${RAW_ROOT:-/raid/home/than/rlbench_rgb3_peract18_200eps_20260516}"
DATA_ROOT="${DATA_ROOT:-/raid/home/than/vla_lift3d_keypoint_only_continuous_3tasks100val25_current_patch_20260525}"
ACTION_DIR="${ACTION_DIR:-${DATA_ROOT}/action_cache_lift3d_delta7_keypoint_only_h1}"
FEATURE_DIR="${FEATURE_DIR:-${DATA_ROOT}/text_cache}"
VIDEO_LATENT_DIR="${VIDEO_LATENT_DIR:-${DATA_ROOT}/current_patch_latents}"
RUN_ROOT="${RUN_ROOT:-${DATA_ROOT}/runs/lift3d_keypoint_only_continuous_2gpu}"
MANIFEST="${MANIFEST:-${DATA_ROOT}/manifests/tasks_train100_val25_bridgekp.jsonl}"
LOG_PATH="${LOG_PATH:-${DATA_ROOT}/logs/pipeline.log}"

KEYPOINT_SOURCE="${KEYPOINT_SOURCE:-/raid/home/than/zhiyuan/corl2026/rlbench_vla_reference_code_20260524/repos/BridgeVLA/finetune/bridgevla/libs/peract/helpers/demo_loading_utils.py}"
KEYPOINT_CONDA_ENV="${KEYPOINT_CONDA_ENV:-rlbench}"

# Override TASKS after candidate screening chooses the replacement task.
TASKS="${TASKS:-open_drawer slide_block_to_target turn_tap}"
TRAIN_PER_TASK="${TRAIN_PER_TASK:-100}"
VAL_PER_TASK="${VAL_PER_TASK:-25}"
VIDEO_HORIZON="${VIDEO_HORIZON:-15}"
DINOV2_MODEL="${DINOV2_MODEL:-facebook/dinov2-base}"
DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE:-64}"
LATENT_DTYPE="${LATENT_DTYPE:-float16}"
TEXT_DTYPE="${TEXT_DTYPE:-float16}"

GPU="${GPU:-0,1}"
NUM_GPUS="${NUM_GPUS:-2}"
MAX_STEPS="${MAX_STEPS:-80000}"
BATCH_SIZE="${BATCH_SIZE:-24}"
SAVE_EVERY="${SAVE_EVERY:-5000}"
LOG_EVERY="${LOG_EVERY:-100}"
EVAL_EVERY="${EVAL_EVERY:-0}"
PROPRIO_MODE="${PROPRIO_MODE:-ee_rpy}"
MAX_COND_TOKENS="${MAX_COND_TOKENS:-1024}"
HEAD_TYPE="${HEAD_TYPE:-regression}"
GRIPPER_LOSS_WEIGHT="${GRIPPER_LOSS_WEIGHT:-0.2}"
FORCE_PREP="${FORCE_PREP:-0}"
START_TRAIN="${START_TRAIN:-1}"

mkdir -p "${DATA_ROOT}/manifests" "${DATA_ROOT}/logs"
exec > >(tee -a "${LOG_PATH}") 2>&1

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

task_args=()
for task in ${TASKS}; do
  task_args+=(--task "${task}")
done

log "LIFT3D-style continuous keypoint-only baseline pipeline"
log "DATA_ROOT=${DATA_ROOT}"
log "TASKS=${TASKS}"
log "TRAIN_PER_TASK=${TRAIN_PER_TASK} VAL_PER_TASK=${VAL_PER_TASK}"
log "ACTION_DIR=${ACTION_DIR}"
log "EVAL_EVERY=${EVAL_EVERY} START_TRAIN=${START_TRAIN}"

if [[ "${FORCE_PREP}" == "1" ]]; then
  rm -rf "${MANIFEST}" "${MANIFEST%.jsonl}.summary.json" "${ACTION_DIR}" "${FEATURE_DIR}" "${VIDEO_LATENT_DIR}"
fi

if [[ ! -f "${MANIFEST}" ]]; then
  log "Building episode manifest"
  conda run -n "${KEYPOINT_CONDA_ENV}" python "${DATA_DIR}/make_stage1_episode_manifest.py" \
    --data-root "${RAW_ROOT}" \
    --keypoint-source "${KEYPOINT_SOURCE}" \
    --out "${MANIFEST}" \
    "${task_args[@]}" \
    --train-per-task "${TRAIN_PER_TASK}" \
    --val-per-task "${VAL_PER_TASK}" \
    --allow-unknown-tasks \
    --default-clean-min-keypoint 10 \
    --default-min-clean-count 1
else
  log "Reusing manifest ${MANIFEST}"
fi

if [[ ! -f "${ACTION_DIR}/stage1_actions_h1_exec1.npz" ]]; then
  log "Building keypoint-only lift3d_delta7 action cache"
  python "${DATA_DIR}/build_stage1_replanning_action_cache.py" \
    --root "${RAW_ROOT}" \
    --out-dir "${ACTION_DIR}" \
    --episode-manifest "${MANIFEST}" \
    "${task_args[@]}" \
    --anchor-mode heuristic_keypoint \
    --action-format lift3d_delta7 \
    --keypoint-action-chunks \
    --keypoint-sample-every-n 0 \
    --action-horizon 1 \
    --execute-horizon 1 \
    --video-horizon "${VIDEO_HORIZON}" \
    --residual-video-exclude-current
else
  log "Reusing action cache ${ACTION_DIR}"
fi

if [[ ! -f "${ACTION_DIR}/current_proprio_state_${PROPRIO_MODE}.npy" ]]; then
  log "Building proprio cache mode=${PROPRIO_MODE}"
  python "${DATA_DIR}/build_stage1_proprio_cache.py" \
    --action-dir "${ACTION_DIR}" \
    --mode "${PROPRIO_MODE}"
fi

if [[ ! -f "${FEATURE_DIR}/text_features.npy" ]]; then
  log "Building text feature cache"
  python "${DATA_DIR}/build_stage1_text_feature_cache.py" \
    --sample-index "${ACTION_DIR}/sample_index.jsonl" \
    --out-dir "${FEATURE_DIR}" \
    --dtype "${TEXT_DTYPE}"
fi

if [[ ! -f "${VIDEO_LATENT_DIR}/video_latents.npy" ]]; then
  log "Exporting current multi-view DINO patch tokens"
  python "${DATA_DIR}/export_video_latent_cache.py" \
    --action-dir "${ACTION_DIR}" \
    --out-dir "${VIDEO_LATENT_DIR}" \
    --source gt \
    --num-frames "${VIDEO_HORIZON}" \
    --num-views 3 \
    --view-width 256 \
    --view-names front,left_shoulder,right_shoulder \
    --current-token-mode patch \
    --residual-token-mode none \
    --encoder dinov2 \
    --dinov2-model "${DINOV2_MODEL}" \
    --dinov2-batch-size "${DINOV2_BATCH_SIZE}" \
    --dtype "${LATENT_DTYPE}" \
    --overwrite
fi

if [[ "${START_TRAIN}" != "1" ]]; then
  log "START_TRAIN=${START_TRAIN}; data prep finished without launching training"
  exit 0
fi

log "Launching continuous regression training"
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
ACTION_HORIZON=1 \
EXECUTE_HORIZON=1 \
VIDEO_HORIZON="${VIDEO_HORIZON}" \
HEAD_TYPE="${HEAD_TYPE}" \
GRIPPER_LOSS_WEIGHT="${GRIPPER_LOSS_WEIGHT}" \
bash "${SCRIPT_DIR}/train_action_model.sh" lift3d_keypoint_only_continuous
