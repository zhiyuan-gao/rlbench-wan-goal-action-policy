#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="${WORKSPACE:-/hkfs/work/workspace/scratch/jv8319-VLA}"
CONDA_INIT="${CONDA_INIT:-/home/hk-project-cvhciact/jv8319/anaconda3/etc/profile.d/conda.sh}"
RLBENCH_ENV="${RLBENCH_ENV:-$WORKSPACE/.envs/rlbench}"

POLICY_DIR="${POLICY_DIR:-$WORKSPACE/outputs/vla_400demo_video_policy/policy_video}"
ACTION_DIR="${ACTION_DIR:-$WORKSPACE/data/VLA/rlbench_400demo_video_policy_h16_exec16_v15/action_cache}"
FEATURE_DIR="${FEATURE_DIR:-$WORKSPACE/data/VLA/rlbench_400demo_video_policy_h16_exec16_v15/text_cache}"
VIDEO_LATENT_DIR="${VIDEO_LATENT_DIR:-$WORKSPACE/data/VLA/rlbench_400demo_video_policy_h16_exec16_v15/wan_gt_mp4_video_latent_cache_pixel}"
OUT_DIR="${OUT_DIR:-$WORKSPACE/outputs/vla_400demo_video_policy/full_task_oracle_eval}"

SPLIT="${SPLIT:-val}"
TASK="${TASK:-}"
MAX_EPISODES="${MAX_EPISODES:-}"
MAX_EPISODES_PER_TASK="${MAX_EPISODES_PER_TASK:-10}"
EXECUTE_HORIZON="${EXECUTE_HORIZON:-16}"
SAMPLE_STEPS="${SAMPLE_STEPS:-20}"
DEVICE="${DEVICE:-cuda}"
CHECKPOINT="${CHECKPOINT:-best}"
ACTION_SOURCE="${ACTION_SOURCE:-pred}"

source "$CONDA_INIT"
conda activate "$RLBENCH_ENV"
source "$WORKSPACE/workspace_env.sh"

# CoppeliaSim runs headless on cluster nodes. Without this, Qt may try to use an
# SSH DISPLAY and fail with the xcb plugin error.
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
unset DISPLAY

cd "$WORKSPACE/video-model-policy"

cmd=(
  python eval/full_task_oracle_rollout.py
  --policy-dir "$POLICY_DIR"
  --checkpoint "$CHECKPOINT"
  --action-dir "$ACTION_DIR"
  --feature-dir "$FEATURE_DIR"
  --oracle-video-latent-dir "$VIDEO_LATENT_DIR"
  --out-dir "$OUT_DIR"
  --split "$SPLIT"
  --execute-horizon "$EXECUTE_HORIZON"
  --sample-steps "$SAMPLE_STEPS"
  --device "$DEVICE"
  --action-source "$ACTION_SOURCE"
  --continue-after-invalid
  --write-every 1
)

if [[ -n "$TASK" ]]; then
  cmd+=(--task "$TASK")
fi
if [[ -n "$MAX_EPISODES" ]]; then
  cmd+=(--max-episodes "$MAX_EPISODES")
fi
if [[ -n "$MAX_EPISODES_PER_TASK" ]]; then
  cmd+=(--max-episodes-per-task "$MAX_EPISODES_PER_TASK")
fi

echo "Running oracle rollout eval:"
printf ' %q' "${cmd[@]}"
echo
exec "${cmd[@]}"
