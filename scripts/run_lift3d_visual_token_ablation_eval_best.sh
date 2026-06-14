#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLA_CONDA_ENV="${EVAL_CONDA_ENV:-${VLA_CONDA_ENV:-vla-dinov2}}"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

export COPPELIASIM_ROOT="${COPPELIASIM_ROOT:-/raid/home/than/CoppeliaSim}"
export LD_LIBRARY_PATH="${COPPELIASIM_ROOT}:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
export QT_QPA_PLATFORM_PLUGIN_PATH="${QT_QPA_PLATFORM_PLUGIN_PATH:-${COPPELIASIM_ROOT}}"
export PYTHONPATH="/raid/home/than/.local/lib/python3.10/site-packages:/raid/home/than/miniforge3/envs/vla-dinov2/lib/python3.10/site-packages:/raid/home/than/zhiyuan/RLBench:/raid/home/than/zhiyuan/PyRep:/raid/home/than/LIBERO:${PYTHONPATH:-}"

BASE_WORK_ROOT="${BASE_WORK_ROOT:-/raid/home/than/vla_lift3d_waypoint_regression_3tasks100_visual_token_ablation_augN10_20260524}"
ACTION_DIR="${ACTION_DIR:-${BASE_WORK_ROOT}/action_cache_lift3d_waypoints_n10}"
FEATURE_DIR="${FEATURE_DIR:-${BASE_WORK_ROOT}/text_cache}"
VARIANTS="${VARIANTS:-pooled_all current_patch_future_pooled current_patch_only}"
TASKS="${TASKS:-slide_block_to_target stack_blocks open_drawer}"
CHECKPOINT="${CHECKPOINT:-best}"
SPLIT="${SPLIT:-val}"
MAX_EPISODES_PER_TASK="${MAX_EPISODES_PER_TASK:-5}"
EXECUTE_HORIZON="${EXECUTE_HORIZON:-1}"
SAMPLE_STEPS="${SAMPLE_STEPS:-20}"
GPU="${GPU:-0}"
DEVICE="${DEVICE:-cuda}"
ARM_MODE="${ARM_MODE:-planning}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
OUT_NAME="${OUT_NAME:-full_task_oracle_online_current_${CHECKPOINT}_val${MAX_EPISODES_PER_TASK}}"

task_args=()
for task in ${TASKS}; do
  task_args+=(--task "${task}")
done

for variant in ${VARIANTS}; do
  policy_dir="${BASE_WORK_ROOT}/${variant}/runs/policy_video"
  latent_dir="${BASE_WORK_ROOT}/${variant}/gt_dinov2_${variant}_latents"
  out_dir="${BASE_WORK_ROOT}/${variant}/${OUT_NAME}"

  echo "=== EVAL ${variant} $(date) ==="
  CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 \
  python "${REPO_ROOT}/eval/full_task_oracle_rollout.py" \
    --policy-dir "${policy_dir}" \
    --checkpoint "${CHECKPOINT}" \
    --action-dir "${ACTION_DIR}" \
    --feature-dir "${FEATURE_DIR}" \
    --oracle-video-latent-dir "${latent_dir}" \
    --out-dir "${out_dir}" \
    --split "${SPLIT}" \
    "${task_args[@]}" \
    --max-episodes-per-task "${MAX_EPISODES_PER_TASK}" \
    --action-source pred \
    --execute-horizon "${EXECUTE_HORIZON}" \
    --sample-steps "${SAMPLE_STEPS}" \
    --device "${DEVICE}" \
    --arm-mode "${ARM_MODE}" \
    --image-size "${IMAGE_SIZE}" \
    --continue-after-invalid \
    --online-current-latents \
    --online-current-encoder dinov2 \
    --online-current-dinov2-model facebook/dinov2-base \
    --online-current-dinov2-local-files-only \
    --online-current-dinov2-batch-size 16
done

echo
echo "Finished best-checkpoint eval for variants: ${VARIANTS}"
