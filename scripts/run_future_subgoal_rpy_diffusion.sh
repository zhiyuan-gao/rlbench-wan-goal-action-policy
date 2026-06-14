#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${REPO_ROOT}/data"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

RAW_ROOT="${RAW_ROOT:-/raid/home/than/rlbench_rgb3_peract18_200eps_20260516}"
ACTION_FORMAT="${ACTION_FORMAT:-absolute_rpy7}"
KEYPOINT_MERGE_MODE="${KEYPOINT_MERGE_MODE:-none}"  # none | gripper | short_contact | gripper_and_short_contact
ACTION_KEYPOINT_SOURCE="${ACTION_KEYPOINT_SOURCE:-heuristic_keypoint}"  # heuristic_keypoint | metadata_keyframe | pnp_semantic_short
FUTURE_KEYPOINT_SOURCE="${FUTURE_KEYPOINT_SOURCE:-same_as_action}"  # same_as_action | heuristic_keypoint | metadata_keyframe | pnp_semantic_short
FUTURE_KEYPOINT_MERGE_MODE="${FUTURE_KEYPOINT_MERGE_MODE:-same_as_action}"
ACTION_TAG="${ACTION_TAG:-${ACTION_FORMAT}_future_subgoal_${KEYPOINT_MERGE_MODE}}"
TASKS="${TASKS:-open_drawer slide_block_to_target push_buttons}"
RUNS_ROOT="${RUNS_ROOT:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260528}"
DATA_ROOT="${DATA_ROOT:-${RUNS_ROOT}/vla_future_subgoal_rpy_diffusion_open_slide_push_${ACTION_FORMAT}_${KEYPOINT_MERGE_MODE}_20260528}"
RUN_ROOT="${RUN_ROOT:-${DATA_ROOT}/runs/current_obs_future_subgoal_${ACTION_FORMAT}_${KEYPOINT_MERGE_MODE}_task_uniform_2gpu}"
MANIFEST="${MANIFEST:-${DATA_ROOT}/manifests/open_slide_push_train100_val25_bridgekp.jsonl}"
ACTION_DIR="${ACTION_DIR:-${DATA_ROOT}/action_cache_${ACTION_FORMAT}_key_replay_n${SAMPLE_EVERY_N:-10}_future_subgoal_${KEYPOINT_MERGE_MODE}_h1}"
FEATURE_DIR="${FEATURE_DIR:-${DATA_ROOT}/key_replay_text_cache}"
LATENT_DIR="${LATENT_DIR:-${DATA_ROOT}/key_replay_current_patch_future_subgoal_pooled_latents}"
KEYPOINT_SOURCE="${KEYPOINT_SOURCE:-/raid/home/than/zhiyuan/corl2026/rlbench_vla_reference_code_20260524/repos/BridgeVLA/finetune/bridgevla/libs/peract/helpers/demo_loading_utils.py}"
KEYPOINT_CONDA_ENV="${KEYPOINT_CONDA_ENV:-rlbench}"

TRAIN_PER_TASK="${TRAIN_PER_TASK:-100}"
VAL_PER_TASK="${VAL_PER_TASK:-25}"
SAMPLE_EVERY_N="${SAMPLE_EVERY_N:-10}"
VIDEO_HORIZON="${VIDEO_HORIZON:-15}"
FUTURE_VIDEO_END="${FUTURE_VIDEO_END:-next_keypoint}"
EXCLUDE_CURRENT_FROM_GT_RESIDUAL="${EXCLUDE_CURRENT_FROM_GT_RESIDUAL:-1}"
SHORT_CONTACT_MAX_INTERVAL="${SHORT_CONTACT_MAX_INTERVAL:-18}"
SHORT_CONTACT_XY_THRESHOLD="${SHORT_CONTACT_XY_THRESHOLD:-0.03}"
SHORT_CONTACT_MIN_Z_DROP="${SHORT_CONTACT_MIN_Z_DROP:-0.04}"

DINOV2_MODEL="${DINOV2_MODEL:-facebook/dinov2-base}"
DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE:-64}"
DINOV2_CACHE_DIR="${DINOV2_CACHE_DIR:-}"
DINOV2_LOCAL_FILES_ONLY="${DINOV2_LOCAL_FILES_ONLY:-0}"
DINO_DEVICE="${DINO_DEVICE:-cuda}"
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
HEAD_TYPE="${HEAD_TYPE:-diffusion}"
TASK_SAMPLING="${TASK_SAMPLING:-task_uniform}"
FORCE_PREP="${FORCE_PREP:-0}"
PREP_ONLY="${PREP_ONLY:-0}"
START_TRAIN="${START_TRAIN:-1}"
START_EVAL="${START_EVAL:-0}"

mkdir -p "${DATA_ROOT}/manifests" "${DATA_ROOT}/logs"
LOG_PATH="${DATA_ROOT}/logs/run_${ACTION_TAG}.log"
exec > >(tee -a "${LOG_PATH}") 2>&1

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

task_args=()
for task in ${TASKS}; do
  task_args+=(--task "${task}")
done

dinov2_extra_args=()
if [[ -n "${DINOV2_CACHE_DIR}" ]]; then
  dinov2_extra_args+=(--dinov2-cache-dir "${DINOV2_CACHE_DIR}")
fi
if [[ "${DINOV2_LOCAL_FILES_ONLY}" == "1" ]]; then
  dinov2_extra_args+=(--dinov2-local-files-only)
fi

exclude_current_args=()
if [[ "${EXCLUDE_CURRENT_FROM_GT_RESIDUAL}" == "1" ]]; then
  exclude_current_args+=(--exclude-current-from-gt-residual)
fi

log "Future-subgoal GT RPY diffusion pipeline"
log "ACTION_FORMAT=${ACTION_FORMAT} ACTION_TAG=${ACTION_TAG}"
log "KEYPOINT_MERGE_MODE=${KEYPOINT_MERGE_MODE}"
log "ACTION_KEYPOINT_SOURCE=${ACTION_KEYPOINT_SOURCE}"
log "FUTURE_KEYPOINT_SOURCE=${FUTURE_KEYPOINT_SOURCE}"
log "FUTURE_KEYPOINT_MERGE_MODE=${FUTURE_KEYPOINT_MERGE_MODE}"
log "DATA_ROOT=${DATA_ROOT}"
log "TASKS=${TASKS}"
log "ACTION_DIR=${ACTION_DIR}"
log "LATENT_DIR=${LATENT_DIR}"
log "RUN_ROOT=${RUN_ROOT}"
log "GT future latent: residual frames sampled from (current_frame, ${FUTURE_VIDEO_END}]"
log "Action target remains one next waypoint/subgoal: action_horizon=1 execute_horizon=1"
log "HEAD_TYPE=${HEAD_TYPE} TASK_SAMPLING=${TASK_SAMPLING} MAX_STEPS=${MAX_STEPS} GPU=${GPU} NUM_GPUS=${NUM_GPUS}"

if [[ "${ACTION_FORMAT}" != "mole_delta_rpy7" && "${ACTION_FORMAT}" != "absolute_rpy7" ]]; then
  echo "Unsupported ACTION_FORMAT=${ACTION_FORMAT}; use mole_delta_rpy7 or absolute_rpy7." >&2
  exit 1
fi

if [[ "${FORCE_PREP}" == "1" ]]; then
  rm -rf "${ACTION_DIR}" "${FEATURE_DIR}" "${LATENT_DIR}"
fi

if [[ ! -f "${MANIFEST}" ]]; then
  log "Building episode manifest ${MANIFEST}"
  conda run -n "${KEYPOINT_CONDA_ENV}" python "${DATA_DIR}/make_stage1_episode_manifest.py" \
    --data-root "${RAW_ROOT}" \
    --keypoint-source "${KEYPOINT_SOURCE}" \
    --out "${MANIFEST}" \
    "${task_args[@]}" \
    --train-per-task "${TRAIN_PER_TASK}" \
    --val-per-task "${VAL_PER_TASK}"
else
  log "Reusing manifest ${MANIFEST}"
fi

if [[ ! -f "${ACTION_DIR}/summary.json" ]]; then
  log "Building action cache action_format=${ACTION_FORMAT} keypoint_merge_mode=${KEYPOINT_MERGE_MODE}"
  python "${DATA_DIR}/build_stage1_replanning_action_cache.py" \
    --root "${RAW_ROOT}" \
    --out-dir "${ACTION_DIR}" \
    --episode-manifest "${MANIFEST}" \
    "${task_args[@]}" \
    --anchor-mode heuristic_keypoint \
    --action-format "${ACTION_FORMAT}" \
    --keypoint-action-chunks \
    --keypoint-sample-every-n "${SAMPLE_EVERY_N}" \
    --action-keypoint-source "${ACTION_KEYPOINT_SOURCE}" \
    --future-keypoint-source "${FUTURE_KEYPOINT_SOURCE}" \
    --keypoint-merge-mode "${KEYPOINT_MERGE_MODE}" \
    --future-keypoint-merge-mode "${FUTURE_KEYPOINT_MERGE_MODE}" \
    --short-contact-max-interval "${SHORT_CONTACT_MAX_INTERVAL}" \
    --short-contact-xy-threshold "${SHORT_CONTACT_XY_THRESHOLD}" \
    --short-contact-min-z-drop "${SHORT_CONTACT_MIN_Z_DROP}" \
    --action-horizon 1 \
    --execute-horizon 1 \
    --video-horizon "${VIDEO_HORIZON}" \
    --future-video-end "${FUTURE_VIDEO_END}" \
    --residual-video-exclude-current
else
  log "Reusing action cache ${ACTION_DIR}"
fi

if [[ ! -f "${ACTION_DIR}/current_proprio_state_${PROPRIO_MODE}.npy" ]]; then
  log "Building proprio cache mode=${PROPRIO_MODE}"
  python "${DATA_DIR}/build_stage1_proprio_cache.py" \
    --action-dir "${ACTION_DIR}" \
    --mode "${PROPRIO_MODE}"
else
  log "Reusing proprio cache ${ACTION_DIR}/current_proprio_state_${PROPRIO_MODE}.npy"
fi

if [[ ! -f "${FEATURE_DIR}/text_features.npy" ]]; then
  log "Building text feature cache"
  python "${DATA_DIR}/build_stage1_text_feature_cache.py" \
    --sample-index "${ACTION_DIR}/sample_index.jsonl" \
    --out-dir "${FEATURE_DIR}" \
    --dtype "${TEXT_DTYPE}"
else
  log "Reusing text cache ${FEATURE_DIR}"
fi

if [[ ! -f "${LATENT_DIR}/video_latents.npy" ]]; then
  log "Exporting current patch + GT next-subgoal future pooled DINOv2 latents"
  python "${DATA_DIR}/export_video_latent_cache.py" \
    --action-dir "${ACTION_DIR}" \
    --out-dir "${LATENT_DIR}" \
    --source gt \
    --num-frames "${VIDEO_HORIZON}" \
    --num-views 3 \
    --view-width 256 \
    --view-names front,left_shoulder,right_shoulder \
    --current-token-mode patch \
    --residual-token-mode pooled \
    "${exclude_current_args[@]}" \
    --encoder dinov2 \
    --dinov2-model "${DINOV2_MODEL}" \
    --dinov2-batch-size "${DINOV2_BATCH_SIZE}" \
    --device "${DINO_DEVICE}" \
    "${dinov2_extra_args[@]}" \
    --dtype "${LATENT_DTYPE}" \
    --overwrite
else
  log "Reusing video latent cache ${LATENT_DIR}"
fi

if [[ "${PREP_ONLY}" == "1" || "${START_TRAIN}" != "1" ]]; then
  log "Data prep finished without launching training."
  exit 0
fi

log "Launching diffusion training"
RUN_ROOT="${RUN_ROOT}" \
ACTION_DIR="${ACTION_DIR}" \
FEATURE_DIR="${FEATURE_DIR}" \
VIDEO_LATENT_DIR="${LATENT_DIR}" \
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
TASK_SAMPLING="${TASK_SAMPLING}" \
bash "${SCRIPT_DIR}/train_action_model.sh" "future_subgoal_rpy_${ACTION_FORMAT}_${KEYPOINT_MERGE_MODE}"

if [[ "${START_EVAL}" == "1" ]]; then
  log "Training finished; launching current oracle-conditioned online eval with latest checkpoint"
  ACTION_FORMAT="${ACTION_FORMAT}" \
  ACTION_TAG="${ACTION_TAG}" \
  TASKS="${TASKS}" \
  DATA_ROOT="${DATA_ROOT}" \
  RUN_ROOT="${RUN_ROOT}" \
  ACTION_DIR="${ACTION_DIR}" \
  FEATURE_DIR="${FEATURE_DIR}" \
  LATENT_DIR="${LATENT_DIR}" \
  CHECKPOINT=latest \
  GPU="${GPU%%,*}" \
  bash "${SCRIPT_DIR}/eval_future_gt_rpy_diffusion.sh"
fi

log "Pipeline finished for ACTION_FORMAT=${ACTION_FORMAT} KEYPOINT_MERGE_MODE=${KEYPOINT_MERGE_MODE}"
