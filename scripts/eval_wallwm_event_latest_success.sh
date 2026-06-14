#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260601/wallwm_event_v1_15tasks_absolute_rpy7_h4}"
ACTION_DIR="${ACTION_DIR:-${BASE}/action_cache_event_absolute_rpy7_h4}"
FEATURE_DIR="${FEATURE_DIR:-${BASE}/event_text_cache}"
LATENT_DIR="${LATENT_DIR:-${BASE}/event_current_patch_future_pooled_latents}"
POLICY_DIR="${POLICY_DIR:-${BASE}/runs/real_50k_event_future_pooled/policy_video}"
OUT_DIR="${OUT_DIR:-${BASE}/runs/real_50k_event_future_pooled/success_eval_latest_val_full}"

TASKS="${TASKS:-close_jar insert_onto_square_peg light_bulb_in meat_off_grill open_drawer place_shape_in_shape_sorter push_buttons put_groceries_in_cupboard put_money_in_safe reach_and_drag slide_block_to_target stack_blocks stack_cups sweep_to_dustpan turn_tap}"
SPLIT="${SPLIT:-val}"
MAX_EPISODES="${MAX_EPISODES:-}"
MAX_EPISODES_PER_TASK="${MAX_EPISODES_PER_TASK:-}"
EXECUTE_HORIZON="${EXECUTE_HORIZON:-4}"
SAMPLE_STEPS="${SAMPLE_STEPS:-20}"
GPU="${GPU:-0}"
DEVICE="${DEVICE:-cuda}"
ARM_MODE="${ARM_MODE:-planning}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
DISPLAY="${DISPLAY:-:141}"
DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE:-16}"
CONTINUE_AFTER_INVALID="${CONTINUE_AFTER_INVALID:-1}"
SAVE_STEP_LOGS="${SAVE_STEP_LOGS:-0}"
RECORD_VIDEO="${RECORD_VIDEO:-0}"
RECORD_VIEW="${RECORD_VIEW:-front}"
WRITE_EVERY="${WRITE_EVERY:-1}"

export COPPELIASIM_ROOT="${COPPELIASIM_ROOT:-/raid/home/than/CoppeliaSim}"
export LD_LIBRARY_PATH="${COPPELIASIM_ROOT}:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="${QT_QPA_PLATFORM_PLUGIN_PATH:-${COPPELIASIM_ROOT}}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
export PYTHONPATH="/raid/home/than/.local/lib/python3.10/site-packages:/raid/home/than/miniforge3/envs/vla-dinov2/lib/python3.10/site-packages:/raid/home/than/zhiyuan/RLBench:/raid/home/than/zhiyuan/PyRep:/raid/home/than/LIBERO:${PYTHONPATH:-}"

mkdir -p "${OUT_DIR}/logs"

if ! DISPLAY="${DISPLAY}" xdpyinfo >/dev/null 2>&1; then
  Xvfb "${DISPLAY}" -screen 0 1280x1024x24 -nolisten tcp > "${OUT_DIR}/logs/xvfb_${DISPLAY#:}.log" 2>&1 &
  XVFB_PID="$!"
  sleep 1
  if ! DISPLAY="${DISPLAY}" xdpyinfo >/dev/null 2>&1; then
    echo "Failed to start Xvfb on DISPLAY=${DISPLAY}" >&2
    exit 1
  fi
  trap 'kill "${XVFB_PID}" >/dev/null 2>&1 || true' EXIT
fi

task_args=()
for task in ${TASKS}; do
  task_args+=(--task "${task}")
done

limit_args=()
if [[ -n "${MAX_EPISODES}" ]]; then
  limit_args+=(--max-episodes "${MAX_EPISODES}")
fi
if [[ -n "${MAX_EPISODES_PER_TASK}" ]]; then
  limit_args+=(--max-episodes-per-task "${MAX_EPISODES_PER_TASK}")
fi

extra_args=()
if [[ "${CONTINUE_AFTER_INVALID}" == "1" ]]; then
  extra_args+=(--continue-after-invalid)
fi
if [[ "${SAVE_STEP_LOGS}" == "1" ]]; then
  extra_args+=(--save-step-logs)
fi
if [[ "${RECORD_VIDEO}" == "1" ]]; then
  extra_args+=(--record-video)
  for view in ${RECORD_VIEW}; do
    extra_args+=(--record-view "${view}")
  done
fi

CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 DISPLAY="${DISPLAY}" \
python "${REPO_ROOT}/eval/full_task_oracle_rollout.py" \
  --policy-dir "${POLICY_DIR}" \
  --checkpoint "${POLICY_DIR}/latest.pt" \
  --action-dir "${ACTION_DIR}" \
  --feature-dir "${FEATURE_DIR}" \
  --oracle-video-latent-dir "${LATENT_DIR}" \
  --out-dir "${OUT_DIR}" \
  --split "${SPLIT}" \
  "${task_args[@]}" \
  "${limit_args[@]}" \
  --execute-horizon "${EXECUTE_HORIZON}" \
  --sample-steps "${SAMPLE_STEPS}" \
  --device "${DEVICE}" \
  --arm-mode "${ARM_MODE}" \
  --delta-execution-mode relative \
  --image-size "${IMAGE_SIZE}" \
  --online-current-latents \
  --online-current-encoder dinov2 \
  --online-current-dinov2-model facebook/dinov2-base \
  --online-current-dinov2-local-files-only \
  --online-current-dinov2-batch-size "${DINOV2_BATCH_SIZE}" \
  --write-every "${WRITE_EVERY}" \
  "${extra_args[@]}"
