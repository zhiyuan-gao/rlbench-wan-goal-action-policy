#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="${WORKSPACE:-/hkfs/work/workspace/scratch/jv8319-VLA}"
ALLOC_JOB_ID="${ALLOC_JOB_ID:?Set ALLOC_JOB_ID to your 2-node Slurm allocation id}"

VIDEO_LATENT_PROVIDER="${VIDEO_LATENT_PROVIDER:-$WORKSPACE/video-model-policy/eval/wan_online_video_latent_provider.py}"
METHOD_BRANCH="${METHOD_BRANCH:-motion_only}"
MOTION_LORA_DIR="${MOTION_LORA_DIR:-$WORKSPACE/outputs/sr_rlbench_subgoal_400demo_21f_motion_lora_retry/lora_weights/005000}"
HARD_INTERACTION_LORA_DIR="${HARD_INTERACTION_LORA_DIR:-}"
VISTA_LORA_DIR="${VISTA_LORA_DIR:-}"

NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-10}"
NUM_VIDEO_FRAMES="${NUM_VIDEO_FRAMES:-21}"
NUM_LATENT_FRAMES="${NUM_LATENT_FRAMES:-15}"
FIXED_LORA_SCALE="${FIXED_LORA_SCALE:-0.7}"
ENDPOINT_SOURCE="${ENDPOINT_SOURCE:-none}"
OUT_DIR="${OUT_DIR:-$WORKSPACE/outputs/vla_400demo_video_policy/full_task_wan_online_eval_2node8}"

provider_args=(
  "method_branch=$METHOD_BRANCH"
  "motion_lora_dir=$MOTION_LORA_DIR"
  "num_inference_steps=$NUM_INFERENCE_STEPS"
  "num_video_frames=$NUM_VIDEO_FRAMES"
  "num_latent_frames=$NUM_LATENT_FRAMES"
  "fixed_lora_scale=$FIXED_LORA_SCALE"
  "endpoint_source=$ENDPOINT_SOURCE"
)
if [[ -n "$HARD_INTERACTION_LORA_DIR" ]]; then
  provider_args+=("hard_interaction_lora_dir=$HARD_INTERACTION_LORA_DIR")
fi
if [[ -n "$VISTA_LORA_DIR" ]]; then
  provider_args+=("vista_lora_dir=$VISTA_LORA_DIR")
fi

PROVIDER_ARGS="${provider_args[*]}" \
VIDEO_LATENT_PROVIDER="$VIDEO_LATENT_PROVIDER" \
ALLOC_JOB_ID="$ALLOC_JOB_ID" \
OUT_DIR="$OUT_DIR" \
bash "$WORKSPACE/video-model-policy/scripts/run_400demo_video_model_rollout_eval_2node8.sh"
