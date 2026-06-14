#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

export COPPELIASIM_ROOT="${COPPELIASIM_ROOT:-/raid/home/than/CoppeliaSim}"
export LD_LIBRARY_PATH="${COPPELIASIM_ROOT}:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="${QT_QPA_PLATFORM_PLUGIN_PATH:-${COPPELIASIM_ROOT}}"
export PYTHONPATH="/raid/home/than/.local/lib/python3.10/site-packages:/raid/home/than/miniforge3/envs/vla-dinov2/lib/python3.10/site-packages:/raid/home/than/zhiyuan/RLBench:/raid/home/than/zhiyuan/PyRep:/raid/home/than/LIBERO:${PYTHONPATH:-}"

LATENT_MODE="${LATENT_MODE:-current_patch}"  # current_patch | current_patch_future_pooled
DATA_ROOT="${DATA_ROOT:-/raid/home/than/vla_mole_cogact_abs8_diffusion_open_slide_push_${LATENT_MODE}_20260527}"
RUN_ROOT="${RUN_ROOT:-${DATA_ROOT}/runs/mole_cogact_abs8_diffusion_2gpu}"
EVAL_ROOT="${EVAL_ROOT:-${RUN_ROOT}/eval_online_policy_step}"
TASKS="${TASKS:-open_drawer slide_block_to_target push_buttons}"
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
RECORD_VIDEO_HEADLESS="${RECORD_VIDEO_HEADLESS:-1}"
RECORD_VIEW="${RECORD_VIEW:-front}"
DINOV2_LOCAL_FILES_ONLY="${DINOV2_LOCAL_FILES_ONLY:-1}"
DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE:-16}"
SAMPLE_STEPS="${SAMPLE_STEPS:-20}"
CONDITIONING_RECORD_SCHEDULER="${CONDITIONING_RECORD_SCHEDULER:-sequential_eval_rows}"

case "${LATENT_MODE}" in
  current_patch)
    ACTION_ROOT="${ACTION_ROOT:-${DATA_ROOT}/action_cache_tgm_abs_bins_replay2_n10_minsal001}"
    KEY_LATENT_DIR="${KEY_LATENT_DIR:-${DATA_ROOT}/key_replay_current_patch_latents}"
    ;;
  current_patch_future_pooled)
    ACTION_ROOT="${ACTION_ROOT:-${DATA_ROOT}/action_cache_tgm_abs_bins_replay2_n10_minsal001_futurelast}"
    KEY_LATENT_DIR="${KEY_LATENT_DIR:-${DATA_ROOT}/key_replay_current_patch_future_pooled_latents}"
    ;;
  *)
    echo "Unknown LATENT_MODE=${LATENT_MODE}." >&2
    exit 1
    ;;
esac

POLICY_DIR="${POLICY_DIR:-${RUN_ROOT}/policy_video}"
KEY_ACTION_DIR="${KEY_ACTION_DIR:-${ACTION_ROOT}/key_replay}"
KEY_FEATURE_DIR="${KEY_FEATURE_DIR:-${DATA_ROOT}/key_replay_text_cache}"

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

dinov2_args=()
if [[ "${DINOV2_LOCAL_FILES_ONLY}" == "1" ]]; then
  dinov2_args+=(--online-current-dinov2-local-files-only)
fi

mkdir -p "${EVAL_ROOT}"
ckpt="$(checkpoint_arg "${POLICY_DIR}" "${CHECKPOINT}")"
label="$(basename "${ckpt}" .pt)"
out_dir="${EVAL_ROOT}/${LATENT_MODE}_${SPLIT}${MAX_EPISODES_PER_TASK}_${label}"

CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 \
python "${REPO_ROOT}/eval/online_policy_step_rollout.py" \
  --policy-dir "${POLICY_DIR}" \
  --checkpoint "${ckpt}" \
  --action-dir "${KEY_ACTION_DIR}" \
  --feature-dir "${KEY_FEATURE_DIR}" \
  --oracle-video-latent-dir "${KEY_LATENT_DIR}" \
  --out-dir "${out_dir}" \
  --split "${SPLIT}" \
  "${task_args[@]}" \
  "${limit_args[@]}" \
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
