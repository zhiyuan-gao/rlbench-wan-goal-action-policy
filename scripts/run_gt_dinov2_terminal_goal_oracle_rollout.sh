#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

WORK_ROOT="${WORK_ROOT:-/raid/home/than/vla_gt_dinov2_terminal_goal_5tasks100}"
ACTION_DIR="${ACTION_DIR:-${WORK_ROOT}/action_cache_terminal_goal}"
FEATURE_DIR="${FEATURE_DIR:-${WORK_ROOT}/text_cache}"
VIDEO_LATENT_DIR="${VIDEO_LATENT_DIR:-${WORK_ROOT}/gt_dinov2_video_latents}"
RUN_ROOT="${RUN_ROOT:-${WORK_ROOT}/runs}"
POLICY_DIR="${POLICY_DIR:-${RUN_ROOT}/policy_video}"
OUT_DIR="${OUT_DIR:-${WORK_ROOT}/full_task_oracle_rollout}"

TASKS="${TASKS:-open_drawer close_jar push_buttons meat_off_grill turn_tap}"
SPLIT="${SPLIT:-val}"
MAX_EPISODES="${MAX_EPISODES:-}"
MAX_EPISODES_PER_TASK="${MAX_EPISODES_PER_TASK:-5}"
ACTION_SOURCE="${ACTION_SOURCE:-pred}"
TARGET_SOURCE="${TARGET_SOURCE:-cache_delta}"
CHECKPOINT="${CHECKPOINT:-best}"
EXECUTE_HORIZON="${EXECUTE_HORIZON:-8}"
SAMPLE_STEPS="${SAMPLE_STEPS:-20}"
DEVICE="${DEVICE:-cuda}"
GPU="${GPU:-0}"
ARM_MODE="${ARM_MODE:-ik}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
RECORD_VIDEO="${RECORD_VIDEO:-0}"
RECORD_VIEW="${RECORD_VIEW:-front}"
CONTINUE_AFTER_INVALID="${CONTINUE_AFTER_INVALID:-1}"
VERBOSE_ERRORS="${VERBOSE_ERRORS:-0}"

if [[ ! -d "${ACTION_DIR}" ]]; then
  echo "ACTION_DIR not found: ${ACTION_DIR}" >&2
  exit 1
fi
if [[ ! -d "${FEATURE_DIR}" ]]; then
  echo "FEATURE_DIR not found: ${FEATURE_DIR}" >&2
  exit 1
fi
if [[ ! -d "${VIDEO_LATENT_DIR}" && "${ACTION_SOURCE}" != "target" ]]; then
  echo "VIDEO_LATENT_DIR not found: ${VIDEO_LATENT_DIR}" >&2
  exit 1
fi
if [[ ! -d "${POLICY_DIR}" && "${ACTION_SOURCE}" != "target" ]]; then
  echo "POLICY_DIR not found: ${POLICY_DIR}" >&2
  exit 1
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

video_args=()
if [[ "${RECORD_VIDEO}" == "1" ]]; then
  video_args+=(--record-video)
  for view in ${RECORD_VIEW}; do
    video_args+=(--record-view "${view}")
  done
fi
if [[ "${CONTINUE_AFTER_INVALID}" == "1" ]]; then
  video_args+=(--continue-after-invalid)
fi
if [[ "${VERBOSE_ERRORS}" == "1" ]]; then
  video_args+=(--verbose-errors)
fi

mkdir -p "${OUT_DIR}"

CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 \
python "${REPO_ROOT}/eval/full_task_oracle_rollout.py" \
  --policy-dir "${POLICY_DIR}" \
  --checkpoint "${CHECKPOINT}" \
  --action-dir "${ACTION_DIR}" \
  --feature-dir "${FEATURE_DIR}" \
  --oracle-video-latent-dir "${VIDEO_LATENT_DIR}" \
  --out-dir "${OUT_DIR}" \
  --split "${SPLIT}" \
  "${task_args[@]}" \
  "${limit_args[@]}" \
  --action-source "${ACTION_SOURCE}" \
  --target-source "${TARGET_SOURCE}" \
  --execute-horizon "${EXECUTE_HORIZON}" \
  --sample-steps "${SAMPLE_STEPS}" \
  --device "${DEVICE}" \
  --arm-mode "${ARM_MODE}" \
  --image-size "${IMAGE_SIZE}" \
  "${video_args[@]}"

echo
echo "Rollout results:"
echo "  ${OUT_DIR}/summary.json"
echo "  ${OUT_DIR}/results.json"
