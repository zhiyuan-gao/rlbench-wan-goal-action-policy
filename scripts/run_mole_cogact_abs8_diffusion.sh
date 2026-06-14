#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${REPO_ROOT}/data"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

RAW_ROOT="${RAW_ROOT:-/raid/home/than/rlbench_rgb3_peract18_200eps_20260516}"
LATENT_MODE="${LATENT_MODE:-current_patch}"  # current_patch | current_patch_future_pooled
DATA_ROOT="${DATA_ROOT:-/raid/home/than/vla_mole_cogact_abs8_diffusion_open_slide_push_${LATENT_MODE}_20260527}"
RUN_ROOT="${RUN_ROOT:-${DATA_ROOT}/runs/mole_cogact_abs8_diffusion_2gpu}"
MANIFEST="${MANIFEST:-${DATA_ROOT}/manifests/open_slide_push_train100_val25_bridgekp.jsonl}"
KEYPOINT_SOURCE="${KEYPOINT_SOURCE:-/raid/home/than/zhiyuan/corl2026/rlbench_vla_reference_code_20260524/repos/BridgeVLA/finetune/bridgevla/libs/peract/helpers/demo_loading_utils.py}"
KEYPOINT_CONDA_ENV="${KEYPOINT_CONDA_ENV:-rlbench}"

TASKS="${TASKS:-open_drawer slide_block_to_target push_buttons}"
TRAIN_PER_TASK="${TRAIN_PER_TASK:-100}"
VAL_PER_TASK="${VAL_PER_TASK:-25}"
SAMPLE_EVERY_N="${SAMPLE_EVERY_N:-10}"
ORDINARY_SKIP_WITHIN_N="${ORDINARY_SKIP_WITHIN_N:-10}"
ORDINARY_MIN_XYZ_DELTA="${ORDINARY_MIN_XYZ_DELTA:-0.01}"
XYZ_BINS="${XYZ_BINS:-256}"
ROTATION_RESOLUTION="${ROTATION_RESOLUTION:-5}"
VIDEO_HORIZON="${VIDEO_HORIZON:-15}"
FUTURE_VIDEO_END="${FUTURE_VIDEO_END:-episode_last}"
EXCLUDE_CURRENT_FROM_GT_RESIDUAL="${EXCLUDE_CURRENT_FROM_GT_RESIDUAL:-1}"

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
PROPRIO_MODE="${PROPRIO_MODE:-ee_rotvec}"
MAX_COND_TOKENS="${MAX_COND_TOKENS:-1024}"
HEAD_TYPE="${HEAD_TYPE:-diffusion}"
FORCE_PREP="${FORCE_PREP:-0}"
PREP_ONLY="${PREP_ONLY:-0}"
START_TRAIN="${START_TRAIN:-1}"

case "${LATENT_MODE}" in
  current_patch)
    ACTION_ROOT="${ACTION_ROOT:-${DATA_ROOT}/action_cache_tgm_abs_bins_replay2_n10_minsal001}"
    KEY_LATENT_DIR="${KEY_LATENT_DIR:-${DATA_ROOT}/key_replay_current_patch_latents}"
    RESIDUAL_TOKEN_MODE="none"
    ;;
  current_patch_future_pooled)
    ACTION_ROOT="${ACTION_ROOT:-${DATA_ROOT}/action_cache_tgm_abs_bins_replay2_n10_minsal001_futurelast}"
    KEY_LATENT_DIR="${KEY_LATENT_DIR:-${DATA_ROOT}/key_replay_current_patch_future_pooled_latents}"
    RESIDUAL_TOKEN_MODE="pooled"
    ;;
  *)
    echo "Unknown LATENT_MODE=${LATENT_MODE}. Use current_patch or current_patch_future_pooled." >&2
    exit 1
    ;;
esac

KEY_ACTION_DIR="${ACTION_ROOT}/key_replay"
KEY_FEATURE_DIR="${KEY_FEATURE_DIR:-${DATA_ROOT}/key_replay_text_cache}"

mkdir -p "${DATA_ROOT}/manifests" "${DATA_ROOT}/logs"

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

log "MoLe/CogACT-style absolute8 diffusion pipeline"
log "DATA_ROOT=${DATA_ROOT}"
log "LATENT_MODE=${LATENT_MODE}"
log "TASKS=${TASKS}"
log "ACTION_ROOT=${ACTION_ROOT}"
log "KEY_LATENT_DIR=${KEY_LATENT_DIR}"
log "RUN_ROOT=${RUN_ROOT}"
log "HEAD_TYPE=${HEAD_TYPE} MAX_STEPS=${MAX_STEPS} GPU=${GPU} NUM_GPUS=${NUM_GPUS}"

if [[ "${FORCE_PREP}" == "1" ]]; then
  rm -rf "${ACTION_ROOT}" "${KEY_FEATURE_DIR}" "${KEY_LATENT_DIR}"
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

if [[ ! -f "${ACTION_ROOT}/summary.json" ]]; then
  log "Building TGM absolute pose cache; continuous action target is absolute8 pose."
  python "${DATA_DIR}/build_stage1_tgm_abs_bin_cache.py" \
    --root "${RAW_ROOT}" \
    --out-dir "${ACTION_ROOT}" \
    --episode-manifest "${MANIFEST}" \
    "${task_args[@]}" \
    --sample-every-n "${SAMPLE_EVERY_N}" \
    --ordinary-skip-within-n "${ORDINARY_SKIP_WITHIN_N}" \
    --ordinary-min-xyz-delta "${ORDINARY_MIN_XYZ_DELTA}" \
    --xyz-bins "${XYZ_BINS}" \
    --rotation-resolution "${ROTATION_RESOLUTION}" \
    --video-horizon "${VIDEO_HORIZON}" \
    --future-video-end "${FUTURE_VIDEO_END}"
else
  log "Reusing action cache ${ACTION_ROOT}"
fi

if [[ ! -f "${KEY_ACTION_DIR}/current_proprio_state_${PROPRIO_MODE}.npy" ]]; then
  log "Building proprio cache mode=${PROPRIO_MODE}"
  python "${DATA_DIR}/build_stage1_proprio_cache.py" \
    --action-dir "${KEY_ACTION_DIR}" \
    --mode "${PROPRIO_MODE}"
else
  log "Reusing proprio cache ${KEY_ACTION_DIR}/current_proprio_state_${PROPRIO_MODE}.npy"
fi

if [[ ! -f "${KEY_FEATURE_DIR}/text_features.npy" ]]; then
  log "Building text feature cache"
  python "${DATA_DIR}/build_stage1_text_feature_cache.py" \
    --sample-index "${KEY_ACTION_DIR}/sample_index.jsonl" \
    --out-dir "${KEY_FEATURE_DIR}" \
    --dtype "${TEXT_DTYPE}"
else
  log "Reusing text cache ${KEY_FEATURE_DIR}"
fi

if [[ ! -f "${KEY_LATENT_DIR}/video_latents.npy" ]]; then
  log "Exporting key replay DINOv2 latents mode=${LATENT_MODE}"
  python "${DATA_DIR}/export_video_latent_cache.py" \
    --action-dir "${KEY_ACTION_DIR}" \
    --out-dir "${KEY_LATENT_DIR}" \
    --source gt \
    --num-frames "${VIDEO_HORIZON}" \
    --num-views 3 \
    --view-width 256 \
    --view-names front,left_shoulder,right_shoulder \
    --current-token-mode patch \
    --residual-token-mode "${RESIDUAL_TOKEN_MODE}" \
    "${exclude_current_args[@]}" \
    --encoder dinov2 \
    --dinov2-model "${DINOV2_MODEL}" \
    --dinov2-batch-size "${DINOV2_BATCH_SIZE}" \
    --device "${DINO_DEVICE}" \
    "${dinov2_extra_args[@]}" \
    --dtype "${LATENT_DTYPE}" \
    --overwrite
else
  log "Reusing video latent cache ${KEY_LATENT_DIR}"
fi

if [[ "${PREP_ONLY}" == "1" || "${START_TRAIN}" != "1" ]]; then
  log "Data prep finished without launching training."
  exit 0
fi

log "Launching full-action diffusion training"
RUN_ROOT="${RUN_ROOT}" \
ACTION_DIR="${KEY_ACTION_DIR}" \
FEATURE_DIR="${KEY_FEATURE_DIR}" \
VIDEO_LATENT_DIR="${KEY_LATENT_DIR}" \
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
bash "${SCRIPT_DIR}/train_action_model.sh" "mole_cogact_abs8_diffusion_${LATENT_MODE}"
