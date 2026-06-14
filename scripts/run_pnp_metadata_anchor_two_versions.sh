#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

RAW_ROOT="${RAW_ROOT:-/raid/home/than/rlbench_rgb3_peract18_200eps_20260516}"
RUNS_ROOT="${RUNS_ROOT:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260528}"
BASE_ROOT="${BASE_ROOT:-${RUNS_ROOT}/vla_pnp_metadata_anchor_two_versions_20260529}"

TASKS="${TASKS:-meat_off_grill put_money_in_safe put_item_in_drawer}"
ACTION_FORMAT="${ACTION_FORMAT:-absolute_rpy7}"
TRAIN_PER_TASK="${TRAIN_PER_TASK:-100}"
VAL_PER_TASK="${VAL_PER_TASK:-25}"
SAMPLE_EVERY_N="${SAMPLE_EVERY_N:-10}"
VIDEO_HORIZON="${VIDEO_HORIZON:-15}"
FUTURE_VIDEO_END="${FUTURE_VIDEO_END:-next_keypoint}"
GPU="${GPU:-0,1}"
NUM_GPUS="${NUM_GPUS:-2}"
MAX_STEPS="${MAX_STEPS:-80000}"
BATCH_SIZE="${BATCH_SIZE:-24}"
SAVE_EVERY="${SAVE_EVERY:-5000}"
LOG_EVERY="${LOG_EVERY:-100}"
EVAL_EVERY="${EVAL_EVERY:-0}"
TASK_SAMPLING="${TASK_SAMPLING:-task_uniform}"
DINOV2_LOCAL_FILES_ONLY="${DINOV2_LOCAL_FILES_ONLY:-1}"
FORCE_PREP="${FORCE_PREP:-0}"
START_EVAL="${START_EVAL:-1}"
START_TRAIN="${START_TRAIN:-1}"
PREP_ONLY="${PREP_ONLY:-0}"

MANIFEST="${MANIFEST:-${BASE_ROOT}/manifests/pnp_train${TRAIN_PER_TASK}_val${VAL_PER_TASK}.jsonl}"
mkdir -p "${BASE_ROOT}/manifests" "${BASE_ROOT}/logs"

run_exp() {
  local exp_name="$1"
  local action_source="$2"
  local future_source="$3"
  local action_merge="$4"
  local future_merge="$5"
  local action_tag="$6"

  local data_root="${BASE_ROOT}/${exp_name}"
  local action_dir="${data_root}/action_cache_${action_tag}_n${SAMPLE_EVERY_N}_h1"
  local feature_dir="${data_root}/text_cache"
  local latent_dir="${data_root}/current_patch_future_subgoal_latents_${action_tag}"
  local run_root="${data_root}/runs/current_obs_future_subgoal_${action_tag}_task_uniform_2gpu"

  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting ${exp_name}"
  echo "  action_source=${action_source}"
  echo "  future_source=${future_source}"
  echo "  action_merge=${action_merge}"
  echo "  future_merge=${future_merge}"
  echo "  data_root=${data_root}"

  RAW_ROOT="${RAW_ROOT}" \
  TASKS="${TASKS}" \
  ACTION_FORMAT="${ACTION_FORMAT}" \
  ACTION_TAG="${action_tag}" \
  ACTION_KEYPOINT_SOURCE="${action_source}" \
  FUTURE_KEYPOINT_SOURCE="${future_source}" \
  KEYPOINT_MERGE_MODE="${action_merge}" \
  FUTURE_KEYPOINT_MERGE_MODE="${future_merge}" \
  DATA_ROOT="${data_root}" \
  MANIFEST="${MANIFEST}" \
  ACTION_DIR="${action_dir}" \
  FEATURE_DIR="${feature_dir}" \
  LATENT_DIR="${latent_dir}" \
  RUN_ROOT="${run_root}" \
  TRAIN_PER_TASK="${TRAIN_PER_TASK}" \
  VAL_PER_TASK="${VAL_PER_TASK}" \
  SAMPLE_EVERY_N="${SAMPLE_EVERY_N}" \
  VIDEO_HORIZON="${VIDEO_HORIZON}" \
  FUTURE_VIDEO_END="${FUTURE_VIDEO_END}" \
  GPU="${GPU}" \
  NUM_GPUS="${NUM_GPUS}" \
  MAX_STEPS="${MAX_STEPS}" \
  BATCH_SIZE="${BATCH_SIZE}" \
  SAVE_EVERY="${SAVE_EVERY}" \
  LOG_EVERY="${LOG_EVERY}" \
  EVAL_EVERY="${EVAL_EVERY}" \
  TASK_SAMPLING="${TASK_SAMPLING}" \
  DINOV2_LOCAL_FILES_ONLY="${DINOV2_LOCAL_FILES_ONLY}" \
  FORCE_PREP="${FORCE_PREP}" \
  START_EVAL="${START_EVAL}" \
  START_TRAIN="${START_TRAIN}" \
  PREP_ONLY="${PREP_ONLY}" \
  bash "${SCRIPT_DIR}/run_future_subgoal_rpy_diffusion.sh"

  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Finished ${exp_name}"
}

run_exp \
  "metadata_as_keypoints" \
  "metadata_keyframe" \
  "same_as_action" \
  "none" \
  "same_as_action" \
  "absolute_rpy7_pnp_metadata_as_keypoints"

run_exp \
  "metadata_long_future_pnp_semantic_short" \
  "pnp_semantic_short" \
  "metadata_keyframe" \
  "none" \
  "none" \
  "absolute_rpy7_pnp_metadata_long_future_pnp_semantic_short_action"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] All PnP metadata-anchor experiments finished."
