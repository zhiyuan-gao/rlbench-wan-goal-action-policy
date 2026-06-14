#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

export COPPELIASIM_ROOT="${COPPELIASIM_ROOT:-/raid/home/than/CoppeliaSim}"
export LD_LIBRARY_PATH="${COPPELIASIM_ROOT}:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="${QT_QPA_PLATFORM_PLUGIN_PATH:-${COPPELIASIM_ROOT}}"
export PYTHONPATH="/raid/home/than/.local/lib/python3.10/site-packages:/raid/home/than/miniforge3/envs/vla-dinov2/lib/python3.10/site-packages:/raid/home/than/zhiyuan/RLBench:/raid/home/than/zhiyuan/PyRep:/raid/home/than/LIBERO:${PYTHONPATH:-}"

FULL_RUN_ROOT="${FULL_RUN_ROOT:-/raid/home/than/vla_open_slide_turn_three_experiments_20260525/full_20260525_154834}"
EVAL_ROOT="${EVAL_ROOT:-${FULL_RUN_ROOT}/eval_online_policy_step}"
START_XVFB="${START_XVFB:-1}"
XVFB_DISPLAYS="${XVFB_DISPLAYS:-100 101 102 103 104 105 90 91 92 93 94 95}"

DISCRETE_CURRENT_DATA_ROOT="${DISCRETE_CURRENT_DATA_ROOT:-/raid/home/than/vla_tgm_abs_bins_open_slide_turn_3tasks100val25_current_patch_20260525}"
CONTINUOUS_DATA_ROOT="${CONTINUOUS_DATA_ROOT:-/raid/home/than/vla_lift3d_open_slide_turn_keypoint_only_continuous_3tasks100val25_current_patch_20260525}"
DISCRETE_GOAL_DATA_ROOT="${DISCRETE_GOAL_DATA_ROOT:-/raid/home/than/vla_tgm_abs_bins_open_slide_turn_3tasks100val25_current_goal_patch_20260525}"

TASKS="${TASKS:-open_drawer slide_block_to_target turn_tap}"
EXPERIMENTS="${EXPERIMENTS:-exp1 exp2 exp3}"
SPLIT="${SPLIT:-val}"
MAX_EPISODES_PER_TASK="${MAX_EPISODES_PER_TASK:-25}"
MAX_POLICY_STEPS="${MAX_POLICY_STEPS:-25}"
CHECKPOINT="${CHECKPOINT:-auto}"
GPU="${GPU:-0}"
DEVICE="${DEVICE:-cuda}"
ARM_MODE="${ARM_MODE:-planning}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
CONTINUE_AFTER_INVALID="${CONTINUE_AFTER_INVALID:-1}"
SAVE_STEP_LOGS="${SAVE_STEP_LOGS:-0}"
RECORD_VIDEO="${RECORD_VIDEO:-0}"
RECORD_VIEW="${RECORD_VIEW:-front}"
DINOV2_LOCAL_FILES_ONLY="${DINOV2_LOCAL_FILES_ONLY:-1}"
DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE:-16}"
SAMPLE_STEPS="${SAMPLE_STEPS:-20}"
CONDITIONING_RECORD_SCHEDULER="${CONDITIONING_RECORD_SCHEDULER:-sequential_eval_rows}"

start_xvfb_if_needed() {
  if [[ "${START_XVFB}" != "1" || -n "${DISPLAY:-}" ]]; then
    export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
    return 0
  fi
  if ! command -v Xvfb >/dev/null 2>&1; then
    export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
    echo "Xvfb not found; using QT_QPA_PLATFORM=${QT_QPA_PLATFORM}" >&2
    return 0
  fi
  mkdir -p "${EVAL_ROOT}/logs"
  for display_num in ${XVFB_DISPLAYS}; do
    if ! pgrep -f "Xvfb :${display_num}( |$)" >/dev/null 2>&1; then
      Xvfb ":${display_num}" -screen 0 1280x1024x24 -nolisten tcp > "${EVAL_ROOT}/logs/xvfb_${display_num}.log" 2>&1 &
      xvfb_pid=$!
      trap "kill ${xvfb_pid} >/dev/null 2>&1 || true" EXIT
      export DISPLAY=":${display_num}"
      export QT_QPA_PLATFORM=xcb
      echo "Started Xvfb on DISPLAY=${DISPLAY}"
      sleep 2
      return 0
    fi
  done
  export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
  echo "No free Xvfb display found; using QT_QPA_PLATFORM=${QT_QPA_PLATFORM}" >&2
}

start_xvfb_if_needed

checkpoint_arg() {
  local policy_dir="$1"
  local requested="$2"
  if [[ "${requested}" == "auto" ]]; then
    if [[ -f "${policy_dir}/last.pt" ]]; then
      echo "last"
    elif [[ -f "${policy_dir}/latest.pt" ]]; then
      echo "${policy_dir}/latest.pt"
    elif [[ -f "${policy_dir}/best.pt" ]]; then
      echo "best"
    else
      echo "No checkpoint found in ${policy_dir}" >&2
      return 1
    fi
  elif [[ "${requested}" == "latest" ]]; then
    echo "${policy_dir}/latest.pt"
  else
    echo "${requested}"
  fi
}

checkpoint_label() {
  local checkpoint="$1"
  basename "${checkpoint}" .pt
}

common_limit_args=()
if [[ -n "${MAX_EPISODES_PER_TASK}" ]]; then
  common_limit_args+=(--max-episodes-per-task "${MAX_EPISODES_PER_TASK}")
fi

task_args=()
for task in ${TASKS}; do
  task_args+=(--task "${task}")
done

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
dinov2_args=()
if [[ "${DINOV2_LOCAL_FILES_ONLY}" == "1" ]]; then
  dinov2_args+=(--online-current-dinov2-local-files-only)
fi

mkdir -p "${EVAL_ROOT}"

run_discrete_eval() {
  local name="$1"
  local policy_dir="$2"
  local data_root="$3"
  local latent_dir="$4"
  local ckpt
  ckpt="$(checkpoint_arg "${policy_dir}" "${CHECKPOINT}")"
  local label
  label="$(checkpoint_label "${ckpt}")"
  local action_root="${data_root}/action_cache_tgm_abs_bins_replay2_n10_minsal001"
  local out_dir="${EVAL_ROOT}/${name}_${SPLIT}${MAX_EPISODES_PER_TASK}_${label}"

  echo "=== EVAL ${name} checkpoint=${ckpt} $(date) ==="
  CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 \
  python "${REPO_ROOT}/eval/stage1_tgm_abs_bin_online_rollout.py" \
    --policy-dir "${policy_dir}" \
    --checkpoint "${ckpt}" \
    --action-dir "${action_root}/key_replay" \
    --feature-dir "${data_root}/key_replay_text_cache" \
    --current-latent-dir "${latent_dir}" \
    --out-dir "${out_dir}" \
    --split "${SPLIT}" \
    "${task_args[@]}" \
    "${common_limit_args[@]}" \
    --max-policy-steps "${MAX_POLICY_STEPS}" \
    --conditioning-record-scheduler "${CONDITIONING_RECORD_SCHEDULER}" \
    --device "${DEVICE}" \
    --arm-mode "${ARM_MODE}" \
    --image-size "${IMAGE_SIZE}" \
    --online-current-dinov2-model facebook/dinov2-base \
    --online-current-dinov2-batch-size "${DINOV2_BATCH_SIZE}" \
    "${dinov2_args[@]}" \
    "${extra_args[@]}"
  echo "summary: ${out_dir}/summary.json"
}

run_continuous_eval() {
  local name="exp2_lift3d_continuous_keypoint_only"
  local policy_dir="${FULL_RUN_ROOT}/${name}/policy_video"
  local ckpt
  ckpt="$(checkpoint_arg "${policy_dir}" "${CHECKPOINT}")"
  local label
  label="$(checkpoint_label "${ckpt}")"
  local out_dir="${EVAL_ROOT}/${name}_${SPLIT}${MAX_EPISODES_PER_TASK}_${label}"

  echo "=== EVAL ${name} checkpoint=${ckpt} $(date) ==="
  CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 \
  python "${REPO_ROOT}/eval/online_policy_step_rollout.py" \
    --policy-dir "${policy_dir}" \
    --checkpoint "${ckpt}" \
    --action-dir "${CONTINUOUS_DATA_ROOT}/action_cache_lift3d_delta7_keypoint_only_h1" \
    --feature-dir "${CONTINUOUS_DATA_ROOT}/text_cache" \
    --oracle-video-latent-dir "${CONTINUOUS_DATA_ROOT}/current_patch_latents" \
    --out-dir "${out_dir}" \
    --split "${SPLIT}" \
    "${task_args[@]}" \
    "${common_limit_args[@]}" \
    --max-policy-steps "${MAX_POLICY_STEPS}" \
    --conditioning-record-scheduler "${CONDITIONING_RECORD_SCHEDULER}" \
    --execute-horizon 1 \
    --sample-steps "${SAMPLE_STEPS}" \
    --device "${DEVICE}" \
    --arm-mode "${ARM_MODE}" \
    --image-size "${IMAGE_SIZE}" \
    --online-current-latents \
    --online-current-encoder dinov2 \
    --online-current-dinov2-model facebook/dinov2-base \
    --online-current-dinov2-batch-size "${DINOV2_BATCH_SIZE}" \
    "${dinov2_args[@]}" \
    "${extra_args[@]}"
  echo "summary: ${out_dir}/summary.json"
}

for experiment in ${EXPERIMENTS}; do
  case "${experiment}" in
    exp1|discrete_current|exp1_discrete_current_only)
      run_discrete_eval \
        "exp1_discrete_current_only" \
        "${FULL_RUN_ROOT}/exp1_discrete_current_only/policy_discrete" \
        "${DISCRETE_CURRENT_DATA_ROOT}" \
        "${DISCRETE_CURRENT_DATA_ROOT}/key_replay_current_patch_latents"
      ;;
    exp2|continuous|exp2_lift3d_continuous_keypoint_only)
      run_continuous_eval
      ;;
    exp3|discrete_goal|exp3_discrete_current_goal)
      run_discrete_eval \
        "exp3_discrete_current_goal" \
        "${FULL_RUN_ROOT}/exp3_discrete_current_goal/policy_discrete" \
        "${DISCRETE_GOAL_DATA_ROOT}" \
        "${DISCRETE_GOAL_DATA_ROOT}/key_replay_current_goal_patch_latents"
      ;;
    *)
      echo "Unknown experiment '${experiment}'. Use exp1, exp2, exp3." >&2
      exit 1
      ;;
  esac
done

echo
echo "Eval outputs are under ${EVAL_ROOT}"
