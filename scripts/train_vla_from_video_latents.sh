#!/usr/bin/env bash
set -euo pipefail

# Train the video-conditioned action diffusion policy.
#
# This script builds/reuses:
#   action_cache:  low_dim_obs -> 16-step EE action chunks
#   text_cache:    task/subgoal text features
# then validates VIDEO_LATENT_DIR and trains:
#   video latent + task text + current EE pose rotvec/gripper -> action chunk
#
# Required for real training:
#   VIDEO_LATENT_DIR=/path/to/row_aligned_video_latent_cache
#
# The video latent cache must be aligned to:
#   $WORK_ROOT/action_cache/sample_index.jsonl

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE=${WORKSPACE:-/hkfs/work/workspace/scratch/jv8319-VLA}

DATASET=${DATASET:-local200}  # local200 | 400demo
if [[ "$DATASET" != "local200" && "$DATASET" != "400demo" ]]; then
  echo "Unsupported DATASET=$DATASET. Use local200 or 400demo." >&2
  exit 1
fi

if [[ "$DATASET" == "local200" ]]; then
  RGB_ROOT_DEFAULT="$WORKSPACE/data/rlbench_rgb3_keyframes_intervals_local200_20260510"
  NONIMAGE_ROOT_DEFAULT="$WORKSPACE/data/nonimage_metadata/rlbench_local200_nonimage_metadata_20260516/rlbench_rgb_mask_256_meta_only"
else
  RGB_ROOT_DEFAULT="$WORKSPACE/data/rlbench_rgb3_keyframes_intervals_400demo_20260510"
  NONIMAGE_ROOT_DEFAULT="$WORKSPACE/data/nonimage_metadata/rlbench_nonimage_metadata_400demo/rlbench_rgb_mask_256_400demo_meta_only"
fi

RGB_ROOT=${RGB_ROOT:-$RGB_ROOT_DEFAULT}
NONIMAGE_ROOT=${NONIMAGE_ROOT:-$NONIMAGE_ROOT_DEFAULT}
WORK_ROOT=${WORK_ROOT:-$WORKSPACE/data/VLA/rlbench_${DATASET}_video_policy_absolute7_h16_exec8_v15}
ACTION_DIR=${ACTION_DIR:-$WORK_ROOT/action_cache}
FEATURE_DIR=${FEATURE_DIR:-$WORK_ROOT/text_cache}
VIDEO_LATENT_DIR=${VIDEO_LATENT_DIR:-}
RUN_ROOT=${RUN_ROOT:-$WORKSPACE/outputs/vla_${DATASET}_video_policy}

ACTION_HORIZON=${ACTION_HORIZON:-16}
EXECUTE_HORIZON=${EXECUTE_HORIZON:-8}
VIDEO_HORIZON=${VIDEO_HORIZON:-15}
ACTION_FORMAT=${ACTION_FORMAT:-absolute7}
PROPRIO_MODE=${PROPRIO_MODE:-ee_rotvec}
VAL_RATIO=${VAL_RATIO:-0.1}
EXCLUDE_TASKS=${EXCLUDE_TASKS:-reach_and_drag}
TASKS=${TASKS:-}
MAX_EPISODES=${MAX_EPISODES:-}
MAX_EPISODES_PER_TASK=${MAX_EPISODES_PER_TASK:-}

TEXT_DUMMY_DIM=${TEXT_DUMMY_DIM:-0}
TEXT_MODEL=${TEXT_MODEL:-ViT-B-32}
TEXT_PRETRAINED=${TEXT_PRETRAINED:-openai}
TEXT_DEVICE=${TEXT_DEVICE:-cuda}
TEXT_DTYPE=${TEXT_DTYPE:-float16}

MAX_STEPS=${MAX_STEPS:-150000}
BATCH_SIZE=${BATCH_SIZE:-128}
EVAL_EVERY=${EVAL_EVERY:-5000}
SAVE_EVERY=${SAVE_EVERY:-10000}
GPU=${GPU:-0}
MAX_COND_TOKENS=${MAX_COND_TOKENS:-64}
D_MODEL=${D_MODEL:-512}
COND_LAYERS=${COND_LAYERS:-4}
ACTION_LAYERS=${ACTION_LAYERS:-8}
NHEAD=${NHEAD:-8}

if [[ -z "$VIDEO_LATENT_DIR" ]]; then
  echo "VIDEO_LATENT_DIR is required." >&2
  echo "It must contain row-aligned video_latents.npy for $ACTION_DIR/sample_index.jsonl." >&2
  exit 1
fi

if [[ ! -d "$RGB_ROOT" ]]; then
  echo "RGB_ROOT not found: $RGB_ROOT" >&2
  exit 1
fi
if [[ ! -d "$NONIMAGE_ROOT" ]]; then
  echo "NONIMAGE_ROOT not found: $NONIMAGE_ROOT" >&2
  exit 1
fi

mkdir -p "$WORK_ROOT" "$RUN_ROOT"

echo "=== VLA/action policy training preflight ==="
echo "Dataset: $DATASET"
echo "RGB root: $RGB_ROOT"
echo "Nonimage root: $NONIMAGE_ROOT"
echo "Work root: $WORK_ROOT"
echo "Action dir: $ACTION_DIR"
echo "Text feature dir: $FEATURE_DIR"
echo "Video latent dir: $VIDEO_LATENT_DIR"
echo "Run root: $RUN_ROOT"
echo "Horizons: H_a=$ACTION_HORIZON H_e=$EXECUTE_HORIZON H_v=$VIDEO_HORIZON"
echo "Action format: $ACTION_FORMAT"
echo "Proprio mode: $PROPRIO_MODE"

if [[ ! -f "$ACTION_DIR/stage1_actions_h${ACTION_HORIZON}_exec${EXECUTE_HORIZON}.npz" || ! -f "$ACTION_DIR/sample_index.jsonl" ]]; then
  echo "=== Building action cache ==="
  task_args=()
  if [[ -n "$TASKS" ]]; then
    for task in $TASKS; do
      task_args+=(--task "$task")
    done
  fi
  exclude_args=(--exclude-task)
  if [[ -n "$EXCLUDE_TASKS" ]]; then
    for task in $EXCLUDE_TASKS; do
      exclude_args+=("$task")
    done
  fi
  limit_args=()
  if [[ -n "$MAX_EPISODES" ]]; then
    limit_args+=(--max-episodes "$MAX_EPISODES")
  fi
  if [[ -n "$MAX_EPISODES_PER_TASK" ]]; then
    limit_args+=(--max-episodes-per-task "$MAX_EPISODES_PER_TASK")
  fi

  "$REPO_ROOT/data/merge_rlbench_nonimage_metadata.py" \
    --rgb-root "$RGB_ROOT" \
    --metadata-root "$NONIMAGE_ROOT" \
    "${task_args[@]}" \
    "${exclude_args[@]}" \
    "${limit_args[@]}" \
    --summary-path "$WORK_ROOT/merge_summary.json"

  "$REPO_ROOT/data/build_stage1_replanning_action_cache.py" \
    --root "$RGB_ROOT" \
    --out-dir "$ACTION_DIR" \
    "${task_args[@]}" \
    "${exclude_args[@]}" \
    "${limit_args[@]}" \
    --action-horizon "$ACTION_HORIZON" \
    --execute-horizon "$EXECUTE_HORIZON" \
    --video-horizon "$VIDEO_HORIZON" \
    --action-format "$ACTION_FORMAT" \
    --val-ratio "$VAL_RATIO"

  "$REPO_ROOT/data/build_stage1_proprio_cache.py" \
    --action-dir "$ACTION_DIR" \
    --mode "$PROPRIO_MODE"
else
  echo "=== Reusing existing action cache ==="
fi

if [[ ! -f "$FEATURE_DIR/text_features.npy" || ! -f "$FEATURE_DIR/text_indices.npy" ]]; then
  echo "=== Building text feature cache ==="
  text_args=(
    --sample-index "$ACTION_DIR/sample_index.jsonl"
    --out-dir "$FEATURE_DIR"
    --model "$TEXT_MODEL"
    --pretrained "$TEXT_PRETRAINED"
    --device "$TEXT_DEVICE"
    --dtype "$TEXT_DTYPE"
  )
  if [[ "$TEXT_DUMMY_DIM" != "0" ]]; then
    text_args+=(--dummy-dim "$TEXT_DUMMY_DIM")
  fi
  "$REPO_ROOT/data/build_stage1_text_feature_cache.py" "${text_args[@]}"
else
  echo "=== Reusing existing text feature cache ==="
fi

echo "=== Validating video latent cache ==="
"$REPO_ROOT/data/validate_video_latent_cache.py" \
  --latent-dir "$VIDEO_LATENT_DIR" \
  --action-dir "$ACTION_DIR"

echo "=== Launching action diffusion training ==="
ACTION_DIR="$ACTION_DIR" \
FEATURE_DIR="$FEATURE_DIR" \
VIDEO_LATENT_DIR="$VIDEO_LATENT_DIR" \
RUN_ROOT="$RUN_ROOT" \
PROPRIO_MODE="$PROPRIO_MODE" \
MAX_STEPS="$MAX_STEPS" \
BATCH_SIZE="$BATCH_SIZE" \
EVAL_EVERY="$EVAL_EVERY" \
SAVE_EVERY="$SAVE_EVERY" \
GPU="$GPU" \
MAX_COND_TOKENS="$MAX_COND_TOKENS" \
D_MODEL="$D_MODEL" \
COND_LAYERS="$COND_LAYERS" \
ACTION_LAYERS="$ACTION_LAYERS" \
NHEAD="$NHEAD" \
ACTION_HORIZON="$ACTION_HORIZON" \
EXECUTE_HORIZON="$EXECUTE_HORIZON" \
VIDEO_HORIZON="$VIDEO_HORIZON" \
bash "$REPO_ROOT/scripts/train_action_model.sh" "${RUN_NAME_SUFFIX:-${DATASET}_generated_video_latent}"

cat <<EOF

VLA/action policy training finished.

Action cache:
  $ACTION_DIR
Text cache:
  $FEATURE_DIR
Video latent cache:
  $VIDEO_LATENT_DIR
Policy run root:
  $RUN_ROOT
EOF
