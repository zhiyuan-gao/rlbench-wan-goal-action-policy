#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TASKS="${TASKS:-open_drawer slide_block_to_target push_buttons}"
RUNS_ROOT="${RUNS_ROOT:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260528}"
STAMP="${STAMP:-$(date '+%Y%m%d_%H%M%S')}"
DATA_ROOT="${DATA_ROOT:-${RUNS_ROOT}/vla_macro_future_micro_action_open_slide_push_absolute_rpy7_20260529}"
RUN_ROOT="${RUN_ROOT:-${DATA_ROOT}/runs/macro_future_micro_action_absolute_rpy7_task_uniform_2gpu}"
MANIFEST="${MANIFEST:-${DATA_ROOT}/manifests/open_slide_push_train100_val25_bridgekp.jsonl}"

ACTION_FORMAT="${ACTION_FORMAT:-absolute_rpy7}"
KEYPOINT_MERGE_MODE="${KEYPOINT_MERGE_MODE:-none}"
FUTURE_KEYPOINT_MERGE_MODE="${FUTURE_KEYPOINT_MERGE_MODE:-gripper_and_short_contact}"
ACTION_TAG="${ACTION_TAG:-${ACTION_FORMAT}_macro_future_${FUTURE_KEYPOINT_MERGE_MODE}_micro_action_${KEYPOINT_MERGE_MODE}}"
SAMPLE_EVERY_N="${SAMPLE_EVERY_N:-10}"
ACTION_DIR="${ACTION_DIR:-${DATA_ROOT}/action_cache_${ACTION_FORMAT}_micro_${KEYPOINT_MERGE_MODE}_future_${FUTURE_KEYPOINT_MERGE_MODE}_n${SAMPLE_EVERY_N}_h1}"
FEATURE_DIR="${FEATURE_DIR:-${DATA_ROOT}/key_replay_text_cache}"
LATENT_DIR="${LATENT_DIR:-${DATA_ROOT}/key_replay_current_patch_macro_future_pooled_latents}"

GPU="${GPU:-0,1}"
NUM_GPUS="${NUM_GPUS:-2}"
MAX_STEPS="${MAX_STEPS:-80000}"
BATCH_SIZE="${BATCH_SIZE:-24}"
EVAL_EVERY="${EVAL_EVERY:-0}"
START_EVAL="${START_EVAL:-1}"

DATA_ROOT="${DATA_ROOT}" \
RUN_ROOT="${RUN_ROOT}" \
MANIFEST="${MANIFEST}" \
ACTION_DIR="${ACTION_DIR}" \
FEATURE_DIR="${FEATURE_DIR}" \
LATENT_DIR="${LATENT_DIR}" \
ACTION_FORMAT="${ACTION_FORMAT}" \
ACTION_TAG="${ACTION_TAG}" \
TASKS="${TASKS}" \
KEYPOINT_MERGE_MODE="${KEYPOINT_MERGE_MODE}" \
FUTURE_KEYPOINT_MERGE_MODE="${FUTURE_KEYPOINT_MERGE_MODE}" \
SAMPLE_EVERY_N="${SAMPLE_EVERY_N}" \
GPU="${GPU}" \
NUM_GPUS="${NUM_GPUS}" \
MAX_STEPS="${MAX_STEPS}" \
BATCH_SIZE="${BATCH_SIZE}" \
EVAL_EVERY="${EVAL_EVERY}" \
START_EVAL="${START_EVAL}" \
bash "${SCRIPT_DIR}/run_future_subgoal_rpy_diffusion.sh"
