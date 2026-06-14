#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

export COPPELIASIM_ROOT="${COPPELIASIM_ROOT:-/raid/home/than/CoppeliaSim}"
export LD_LIBRARY_PATH="${COPPELIASIM_ROOT}:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="${QT_QPA_PLATFORM_PLUGIN_PATH:-${COPPELIASIM_ROOT}}"
export PYTHONPATH="/raid/home/than/.local/lib/python3.10/site-packages:/raid/home/than/miniforge3/envs/vla-dinov2/lib/python3.10/site-packages:/raid/home/than/zhiyuan/RLBench:/raid/home/than/zhiyuan/PyRep:/raid/home/than/LIBERO:${PYTHONPATH:-}"

ACTION_FORMAT="${ACTION_FORMAT:-absolute_rpy7}"  # absolute_rpy7 | mole_delta_rpy7
ACTION_TAG="${ACTION_TAG:-${ACTION_FORMAT}_futuregt}"
TASKS="${TASKS:-open_drawer slide_block_to_target push_buttons}"
RUNS_ROOT="${RUNS_ROOT:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260528}"
DATA_ROOT="${DATA_ROOT:-${RUNS_ROOT}/vla_future_gt_rpy_diffusion_open_slide_push_${ACTION_FORMAT}_20260528}"
RUN_ROOT="${RUN_ROOT:-${DATA_ROOT}/runs/current_obs_future_gt_rpy_${ACTION_FORMAT}_task_uniform_2gpu}"
ACTION_DIR="${ACTION_DIR:-${DATA_ROOT}/action_cache_${ACTION_FORMAT}_key_replay_n10_futurelast_h1}"
FEATURE_DIR="${FEATURE_DIR:-${DATA_ROOT}/key_replay_text_cache}"
LATENT_DIR="${LATENT_DIR:-${DATA_ROOT}/key_replay_current_patch_future_pooled_latents}"
POLICY_DIR="${POLICY_DIR:-${RUN_ROOT}/policy_video}"
EVAL_ROOT="${EVAL_ROOT:-${RUN_ROOT}/eval_online_policy_step}"
START_XVFB="${START_XVFB:-1}"
XVFB_DISPLAYS="${XVFB_DISPLAYS:-130 131 132 133 134 135 136 137 138 139}"

SPLIT="${SPLIT:-val}"
MAX_EPISODES_PER_TASK="${MAX_EPISODES_PER_TASK:-25}"
MAX_POLICY_STEPS="${MAX_POLICY_STEPS:-25}"
CHECKPOINT="${CHECKPOINT:-latest}"
GPU="${GPU:-0}"
DEVICE="${DEVICE:-cuda}"
ARM_MODE="${ARM_MODE:-planning}"
DELTA_EXECUTION_MODE="${DELTA_EXECUTION_MODE:-relative}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
CONTINUE_AFTER_INVALID="${CONTINUE_AFTER_INVALID:-1}"
SAVE_STEP_LOGS="${SAVE_STEP_LOGS:-0}"
RECORD_VIDEO="${RECORD_VIDEO:-0}"
RECORD_VIDEO_HEADLESS="${RECORD_VIDEO_HEADLESS:-1}"
RECORD_VIEW="${RECORD_VIEW:-front}"
DINOV2_LOCAL_FILES_ONLY="${DINOV2_LOCAL_FILES_ONLY:-1}"
DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE:-16}"
SAMPLE_STEPS="${SAMPLE_STEPS:-20}"
CONDITIONING_RECORD_SCHEDULER="${CONDITIONING_RECORD_SCHEDULER:-sequential_eval_rows}"
STOP_AFTER_CONDITIONING_ROWS="${STOP_AFTER_CONDITIONING_ROWS:-0}"
STAGE_MAX_ATTEMPTS_PER_SUBGOAL="${STAGE_MAX_ATTEMPTS_PER_SUBGOAL:-2}"
STAGE_RETRY_XYZ_THRESHOLD="${STAGE_RETRY_XYZ_THRESHOLD:-0.02}"
STAGE_RETRY_GRIPPER_THRESHOLD="${STAGE_RETRY_GRIPPER_THRESHOLD:-0.25}"
STAGE_RETRY_CHECK_GRIPPER="${STAGE_RETRY_CHECK_GRIPPER:-1}"

start_xvfb_if_needed() {
  if [[ "${START_XVFB}" != "1" || -n "${DISPLAY:-}" ]]; then
    export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
    return
  fi

  if ! command -v Xvfb >/dev/null 2>&1; then
    export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
    echo "Xvfb not found; using QT_QPA_PLATFORM=${QT_QPA_PLATFORM}" >&2
    return
  fi

  mkdir -p "${EVAL_ROOT}/logs"
  for display_num in ${XVFB_DISPLAYS}; do
    if ! pgrep -f "Xvfb :${display_num}( |$)" >/dev/null 2>&1; then
      Xvfb ":${display_num}" -screen 0 1280x1024x24 -nolisten tcp > "${EVAL_ROOT}/logs/xvfb_${display_num}.log" 2>&1 &
      xvfb_pid=$!
      trap 'kill ${xvfb_pid} >/dev/null 2>&1 || true' EXIT
      export DISPLAY=":${display_num}"
      export QT_QPA_PLATFORM=xcb
      echo "Started Xvfb on DISPLAY=${DISPLAY}"
      return
    fi
  done

  export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
  echo "No free Xvfb display found; using QT_QPA_PLATFORM=${QT_QPA_PLATFORM}" >&2
}

checkpoint_arg() {
  local policy_dir="$1"
  local requested="$2"
  if [[ "${requested}" == "latest" ]]; then
    if [[ -f "${policy_dir}/latest.pt" ]]; then
      echo "${policy_dir}/latest.pt"
    elif [[ -f "${policy_dir}/last.pt" ]]; then
      echo "last"
    else
      echo "No latest checkpoint found in ${policy_dir}" >&2
      return 1
    fi
  elif [[ "${requested}" == "auto" ]]; then
    if [[ -f "${policy_dir}/latest.pt" ]]; then
      echo "${policy_dir}/latest.pt"
    elif [[ -f "${policy_dir}/last.pt" ]]; then
      echo "last"
    elif [[ -f "${policy_dir}/best.pt" ]]; then
      echo "best"
    else
      echo "No checkpoint found in ${policy_dir}" >&2
      return 1
    fi
  else
    echo "${requested}"
  fi
}

task_args=()
for task in ${TASKS}; do
  task_args+=(--task "${task}")
done

limit_args=()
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
  if [[ "${RECORD_VIDEO_HEADLESS}" == "1" ]]; then
    extra_args+=(--record-video-headless)
  fi
  for view in ${RECORD_VIEW}; do
    extra_args+=(--record-view "${view}")
  done
fi
if [[ "${STOP_AFTER_CONDITIONING_ROWS}" == "1" ]]; then
  extra_args+=(--stop-after-conditioning-rows)
fi
if [[ "${STAGE_RETRY_CHECK_GRIPPER}" != "1" ]]; then
  extra_args+=(--no-stage-retry-check-gripper)
fi

dinov2_args=()
if [[ "${DINOV2_LOCAL_FILES_ONLY}" == "1" ]]; then
  dinov2_args+=(--online-current-dinov2-local-files-only)
fi

mkdir -p "${EVAL_ROOT}"
start_xvfb_if_needed
ckpt="$(checkpoint_arg "${POLICY_DIR}" "${CHECKPOINT}")"
label="$(basename "${ckpt}" .pt)"
out_dir="${EVAL_ROOT}/${ACTION_TAG}_${SPLIT}${MAX_EPISODES_PER_TASK}_${label}"

echo "Future-GT eval uses one predicted next waypoint per policy step: action_horizon=1 execute_horizon=1"

CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 \
python "${REPO_ROOT}/eval/online_policy_step_rollout.py" \
  --policy-dir "${POLICY_DIR}" \
  --checkpoint "${ckpt}" \
  --action-dir "${ACTION_DIR}" \
  --feature-dir "${FEATURE_DIR}" \
  --oracle-video-latent-dir "${LATENT_DIR}" \
  --out-dir "${out_dir}" \
  --split "${SPLIT}" \
  "${task_args[@]}" \
  "${limit_args[@]}" \
  --max-policy-steps "${MAX_POLICY_STEPS}" \
  --conditioning-record-scheduler "${CONDITIONING_RECORD_SCHEDULER}" \
  --stage-max-attempts-per-subgoal "${STAGE_MAX_ATTEMPTS_PER_SUBGOAL}" \
  --stage-retry-xyz-threshold "${STAGE_RETRY_XYZ_THRESHOLD}" \
  --stage-retry-gripper-threshold "${STAGE_RETRY_GRIPPER_THRESHOLD}" \
  --execute-horizon 1 \
  --sample-steps "${SAMPLE_STEPS}" \
  --device "${DEVICE}" \
  --arm-mode "${ARM_MODE}" \
  --delta-execution-mode "${DELTA_EXECUTION_MODE}" \
  --image-size "${IMAGE_SIZE}" \
  --online-current-latents \
  --online-current-encoder dinov2 \
  --online-current-dinov2-model facebook/dinov2-base \
  --online-current-dinov2-batch-size "${DINOV2_BATCH_SIZE}" \
  "${dinov2_args[@]}" \
  "${extra_args[@]}"

echo "summary: ${out_dir}/summary.json"
