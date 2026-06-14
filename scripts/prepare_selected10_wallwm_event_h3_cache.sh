#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${REPO_ROOT}/data"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260601/selected10_wallwm_event_h3}"
RAW_ROOT="${RAW_ROOT:-/raid/home/than/rlbench_rgb3_peract18_200eps_20260516}"
MANIFEST="${MANIFEST:-/raid/home/than/zhiyuan/corl2026/rlbench_hybrid_success_selected10_20260601/manifests/train100_val25_selected10_raw_heuristic_success_20260601.jsonl}"

ACTION_DIR="${ACTION_DIR:-${BASE}/action_cache_event_ordinary_absolute_rpy7_h3}"
FEATURE_DIR="${FEATURE_DIR:-${BASE}/event_ordinary_text_cache}"
LATENT_DIR="${LATENT_DIR:-${BASE}/event_ordinary_current_patch_future_pooled_latents}"

TASKS="${TASKS:-open_drawer turn_tap sweep_to_dustpan slide_block_to_target reach_and_drag meat_off_grill put_money_in_safe push_buttons stack_wine stack_cups}"
ACTION_HORIZON="${ACTION_HORIZON:-3}"
EXECUTE_HORIZON="${EXECUTE_HORIZON:-3}"
EVENT_SAMPLE_EVERY_N="${EVENT_SAMPLE_EVERY_N:-10}"
VIDEO_HORIZON="${VIDEO_HORIZON:-15}"
ACTION_FORMAT="${ACTION_FORMAT:-absolute_rpy7}"
PROPRIO_MODE="${PROPRIO_MODE:-ee_rotvec}"

DINOV2_MODEL="${DINOV2_MODEL:-facebook/dinov2-base}"
DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE:-64}"
DINO_ROW_BATCH_SIZE="${DINO_ROW_BATCH_SIZE:-32}"
LATENT_NUM_SHARDS="${LATENT_NUM_SHARDS:-1}"
DINOV2_CACHE_DIR="${DINOV2_CACHE_DIR:-}"
DINOV2_LOCAL_FILES_ONLY="${DINOV2_LOCAL_FILES_ONLY:-1}"
DINO_DEVICE="${DINO_DEVICE:-cuda}"
LATENT_DTYPE="${LATENT_DTYPE:-float16}"
TEXT_DTYPE="${TEXT_DTYPE:-float16}"
TEXT_MODEL="${TEXT_MODEL:-ViT-B-32}"
TEXT_PRETRAINED="${TEXT_PRETRAINED:-openai}"
TEXT_DEVICE="${TEXT_DEVICE:-cuda}"
TEXT_DUMMY_DIM="${TEXT_DUMMY_DIM:-0}"
FORCE_PREP="${FORCE_PREP:-0}"

mkdir -p "${BASE}/logs"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${BASE}/logs/prepare_cache.log"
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

text_extra_args=()
if [[ "${TEXT_DUMMY_DIM}" != "0" ]]; then
  text_extra_args+=(--dummy-dim "${TEXT_DUMMY_DIM}")
fi

if [[ "${FORCE_PREP}" == "1" ]]; then
  log "FORCE_PREP=1: removing existing selected10 H=3 cache outputs"
  rm -rf "${ACTION_DIR}" "${FEATURE_DIR}" "${LATENT_DIR}"
fi

log "Preparing selected10 WALL-WM-style event+ordinary cache"
log "BASE=${BASE}"
log "MANIFEST=${MANIFEST}"
log "ACTION_DIR=${ACTION_DIR}"
log "FEATURE_DIR=${FEATURE_DIR}"
log "LATENT_DIR=${LATENT_DIR}"
log "TASKS=${TASKS}"
log "H_a=${ACTION_HORIZON} H_e=${EXECUTE_HORIZON} event_sample_every_n=${EVENT_SAMPLE_EVERY_N}"

if [[ ! -f "${ACTION_DIR}/stage1_actions_h${ACTION_HORIZON}_exec${EXECUTE_HORIZON}.npz" || ! -f "${ACTION_DIR}/sample_index.jsonl" ]]; then
  log "Building event+ordinary action cache"
  python "${DATA_DIR}/build_stage1_replanning_action_cache.py" \
    --root "${RAW_ROOT}" \
    --out-dir "${ACTION_DIR}" \
    --episode-manifest "${MANIFEST}" \
    "${task_args[@]}" \
    --exclude-task \
    --event-action-chunks \
    --event-sample-every-n "${EVENT_SAMPLE_EVERY_N}" \
    --action-horizon "${ACTION_HORIZON}" \
    --execute-horizon "${EXECUTE_HORIZON}" \
    --video-horizon "${VIDEO_HORIZON}" \
    --residual-video-exclude-current \
    --action-format "${ACTION_FORMAT}" \
    --gripper-target-source manifest \
    --progress-every 50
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
    --model "${TEXT_MODEL}" \
    --pretrained "${TEXT_PRETRAINED}" \
    --device "${TEXT_DEVICE}" \
    --dtype "${TEXT_DTYPE}" \
    "${text_extra_args[@]}"
else
  log "Reusing text cache ${FEATURE_DIR}"
fi

if [[ ! -f "${LATENT_DIR}/video_latents.npy" ]]; then
  log "Exporting current patch + event-future pooled DINOv2 latents"
  if [[ "${LATENT_NUM_SHARDS}" -gt 1 ]]; then
    rm -rf "${LATENT_DIR}.shards"
    mkdir -p "${LATENT_DIR}.shards"
    shard_dirs=()
    shard_pids=()
    for shard_idx in $(seq 0 $((LATENT_NUM_SHARDS - 1))); do
      shard_dir="${LATENT_DIR}.shards/shard_${shard_idx}"
      shard_dirs+=("${shard_dir}")
      shard_device="${DINO_DEVICE}"
      if [[ "${DINO_DEVICE}" == "cuda" ]]; then
        shard_device="cuda:$((shard_idx % 2))"
      fi
      log "Launching latent shard ${shard_idx}/${LATENT_NUM_SHARDS} on ${shard_device}"
      python "${DATA_DIR}/export_video_latent_cache.py" \
        --action-dir "${ACTION_DIR}" \
        --out-dir "${shard_dir}" \
        --source gt \
        --num-frames "${VIDEO_HORIZON}" \
        --num-views 3 \
        --view-width 256 \
        --view-names front,left_shoulder,right_shoulder \
        --current-token-mode patch \
        --residual-token-mode pooled \
        --exclude-current-from-gt-residual \
        --encoder dinov2 \
        --dinov2-model "${DINOV2_MODEL}" \
        --dinov2-batch-size "${DINOV2_BATCH_SIZE}" \
        --row-batch-size "${DINO_ROW_BATCH_SIZE}" \
        --device "${shard_device}" \
        "${dinov2_extra_args[@]}" \
        --dtype "${LATENT_DTYPE}" \
        --num-shards "${LATENT_NUM_SHARDS}" \
        --shard-index "${shard_idx}" \
        --overwrite \
        > "${BASE}/logs/latent_shard_${shard_idx}.log" 2>&1 &
      shard_pids+=("$!")
    done
    for pid in "${shard_pids[@]}"; do
      wait "${pid}"
    done
    combine_args=()
    for shard_dir in "${shard_dirs[@]}"; do
      combine_args+=(--shard-dir "${shard_dir}")
    done
    python "${DATA_DIR}/combine_video_latent_shards.py" \
      --out-dir "${LATENT_DIR}" \
      "${combine_args[@]}" \
      --overwrite
  else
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
      --exclude-current-from-gt-residual \
      --encoder dinov2 \
      --dinov2-model "${DINOV2_MODEL}" \
      --dinov2-batch-size "${DINOV2_BATCH_SIZE}" \
      --row-batch-size "${DINO_ROW_BATCH_SIZE}" \
      --device "${DINO_DEVICE}" \
      "${dinov2_extra_args[@]}" \
      --dtype "${LATENT_DTYPE}" \
      --overwrite
  fi
else
  log "Reusing latent cache ${LATENT_DIR}"
fi

log "Selected10 cache prep complete"
log "ACTION_DIR=${ACTION_DIR}"
log "FEATURE_DIR=${FEATURE_DIR}"
log "VIDEO_LATENT_DIR=${LATENT_DIR}"
