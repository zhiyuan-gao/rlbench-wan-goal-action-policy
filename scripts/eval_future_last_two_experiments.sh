#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

export COPPELIASIM_ROOT="${COPPELIASIM_ROOT:-/raid/home/than/CoppeliaSim}"
export LD_LIBRARY_PATH="${COPPELIASIM_ROOT}:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="${QT_QPA_PLATFORM_PLUGIN_PATH:-${COPPELIASIM_ROOT}}"
export PYTHONPATH="/raid/home/than/.local/lib/python3.10/site-packages:/raid/home/than/miniforge3/envs/vla-dinov2/lib/python3.10/site-packages:/raid/home/than/zhiyuan/RLBench:/raid/home/than/zhiyuan/PyRep:/raid/home/than/LIBERO:${PYTHONPATH:-}"

FULL_RUN_ROOT="${FULL_RUN_ROOT:-/raid/home/than/vla_future_last_two_experiments_20260526/full_20260526_193709}"
EVAL_ROOT="${EVAL_ROOT:-${FULL_RUN_ROOT}/eval_online_policy_step}"
START_XVFB="${START_XVFB:-1}"
XVFB_DISPLAYS="${XVFB_DISPLAYS:-100 101 102 103 104 105 90 91 92 93 94 95}"

SPLIT="${SPLIT:-val}"
MAX_EPISODES_PER_TASK="${MAX_EPISODES_PER_TASK:-25}"
MAX_POLICY_STEPS="${MAX_POLICY_STEPS:-25}"
CHECKPOINT="${CHECKPOINT:-latest}"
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
CONDITIONING_RECORD_SCHEDULER="${CONDITIONING_RECORD_SCHEDULER:-sequential_eval_rows}"
EXPERIMENTS="${EXPERIMENTS:-exp1 exp2}"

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

checkpoint_arg() {
  local policy_dir="$1"
  local requested="$2"
  if [[ "${requested}" == "latest" ]]; then
    echo "${policy_dir}/latest.pt"
  elif [[ "${requested}" == "last" || "${requested}" == "best" ]]; then
    echo "${requested}"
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

checkpoint_label() {
  local checkpoint="$1"
  basename "${checkpoint}" .pt
}

run_eval() {
  local name="$1"
  local policy_dir="$2"
  local data_root="$3"
  shift 3
  local tasks=("$@")
  local action_root="${data_root}/action_cache_tgm_abs_bins_replay2_n10_minsal001_futurelast"
  local latent_dir="${data_root}/key_replay_current_patch_future_pooled_latents"
  local ckpt
  ckpt="$(checkpoint_arg "${policy_dir}" "${CHECKPOINT}")"
  local label
  label="$(checkpoint_label "${ckpt}")"
  local out_dir="${EVAL_ROOT}/${name}_${SPLIT}${MAX_EPISODES_PER_TASK}_${label}"
  local task_args=()
  for task in "${tasks[@]}"; do
    task_args+=(--task "${task}")
  done
  local limit_args=()
  if [[ -n "${MAX_EPISODES_PER_TASK}" ]]; then
    limit_args+=(--max-episodes-per-task "${MAX_EPISODES_PER_TASK}")
  fi
  local extra_args=()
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
  local dinov2_args=()
  if [[ "${DINOV2_LOCAL_FILES_ONLY}" == "1" ]]; then
    dinov2_args+=(--online-current-dinov2-local-files-only)
  fi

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
    "${limit_args[@]}" \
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

mkdir -p "${EVAL_ROOT}"
start_xvfb_if_needed

for experiment in ${EXPERIMENTS}; do
  case "${experiment}" in
    exp1|open_slide_turn)
      run_eval \
        "exp1_future_last_open_slide_turn" \
        "${FULL_RUN_ROOT}/exp1_future_last_open_slide_turn/policy_discrete" \
        "${FULL_RUN_ROOT}/exp1_data" \
        open_drawer slide_block_to_target turn_tap
      ;;
    exp2|open_slide_push_restricted)
      run_eval \
        "exp2_future_last_open_slide_push_restricted" \
        "${FULL_RUN_ROOT}/exp2_future_last_open_slide_push_restricted/policy_discrete" \
        "${FULL_RUN_ROOT}/exp2_data" \
        open_drawer slide_block_to_target push_buttons
      ;;
    *)
      echo "Unknown experiment '${experiment}'. Use exp1 or exp2." >&2
      exit 1
      ;;
  esac
done

echo
echo "Eval outputs are under ${EVAL_ROOT}"
