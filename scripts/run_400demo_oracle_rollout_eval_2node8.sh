#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="${WORKSPACE:-/hkfs/work/workspace/scratch/jv8319-VLA}"
CONDA_INIT="${CONDA_INIT:-/home/hk-project-cvhciact/jv8319/anaconda3/etc/profile.d/conda.sh}"
RLBENCH_ENV="${RLBENCH_ENV:-$WORKSPACE/.envs/rlbench}"
ALLOC_JOB_ID="${ALLOC_JOB_ID:?Set ALLOC_JOB_ID to your 2-node Slurm allocation id}"

NUM_GPUS="${NUM_GPUS:-8}"
NODES="${NODES:-2}"
TASKS_PER_NODE="${TASKS_PER_NODE:-4}"

POLICY_DIR="${POLICY_DIR:-$WORKSPACE/outputs/vla_400demo_video_policy/policy_video}"
ACTION_DIR="${ACTION_DIR:-$WORKSPACE/data/VLA/rlbench_400demo_video_policy_h16_exec16_v15/action_cache}"
FEATURE_DIR="${FEATURE_DIR:-$WORKSPACE/data/VLA/rlbench_400demo_video_policy_h16_exec16_v15/text_cache}"
VIDEO_LATENT_DIR="${VIDEO_LATENT_DIR:-$WORKSPACE/data/VLA/rlbench_400demo_video_policy_h16_exec16_v15/wan_gt_mp4_video_latent_cache_pixel}"
OUT_DIR="${OUT_DIR:-$WORKSPACE/outputs/vla_400demo_video_policy/full_task_oracle_eval_2node8}"
SHARD_ROOT="${SHARD_ROOT:-$OUT_DIR/shards}"

SPLIT="${SPLIT:-val}"
MAX_EPISODES="${MAX_EPISODES:-}"
MAX_EPISODES_PER_TASK="${MAX_EPISODES_PER_TASK:-10}"
EXECUTE_HORIZON="${EXECUTE_HORIZON:-16}"
SAMPLE_STEPS="${SAMPLE_STEPS:-20}"
CHECKPOINT="${CHECKPOINT:-best}"
ACTION_SOURCE="${ACTION_SOURCE:-pred}"
TARGET_SOURCE="${TARGET_SOURCE:-cache_delta}"
ARM_ABSOLUTE_MODE="${ARM_ABSOLUTE_MODE:-0}"
DELTA_EXECUTION_MODE="${DELTA_EXECUTION_MODE:-relative}"
TASK="${TASK:-}"
RECORD_VIDEO="${RECORD_VIDEO:-0}"

mkdir -p "$SHARD_ROOT" "$OUT_DIR"

echo "=== Oracle rollout eval 2node8 ==="
echo "ALLOC_JOB_ID=$ALLOC_JOB_ID OUT_DIR=$OUT_DIR NUM_GPUS=$NUM_GPUS"
echo "MAX_EPISODES_PER_TASK=$MAX_EPISODES_PER_TASK SAMPLE_STEPS=$SAMPLE_STEPS"

srun --jobid "$ALLOC_JOB_ID" \
  --nodes "$NODES" \
  --ntasks "$NUM_GPUS" \
  --ntasks-per-node "$TASKS_PER_NODE" \
  --kill-on-bad-exit=0 \
  bash -lc '
    set -euo pipefail
    source "'"$CONDA_INIT"'"
    conda activate "'"$RLBENCH_ENV"'"
    source "'"$WORKSPACE"'/workspace_env.sh"
    export QT_QPA_PLATFORM=offscreen
    unset DISPLAY
    export CUDA_VISIBLE_DEVICES="${SLURM_LOCALID}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

    shard_dir="'"$SHARD_ROOT"'/shard_${SLURM_PROCID}"
    mkdir -p "$shard_dir"
    cd "'"$WORKSPACE"'/video-model-policy"

    cmd=(
      python eval/full_task_oracle_rollout.py
      --policy-dir "'"$POLICY_DIR"'"
      --checkpoint "'"$CHECKPOINT"'"
      --action-dir "'"$ACTION_DIR"'"
      --feature-dir "'"$FEATURE_DIR"'"
      --oracle-video-latent-dir "'"$VIDEO_LATENT_DIR"'"
      --out-dir "$shard_dir"
      --split "'"$SPLIT"'"
      --execute-horizon "'"$EXECUTE_HORIZON"'"
      --sample-steps "'"$SAMPLE_STEPS"'"
      --device cuda
      --action-source "'"$ACTION_SOURCE"'"
      --target-source "'"$TARGET_SOURCE"'"
      --delta-execution-mode "'"$DELTA_EXECUTION_MODE"'"
      --num-shards "'"$NUM_GPUS"'"
      --shard-index "${SLURM_PROCID}"
      --continue-after-invalid
      --write-every 1
    )
    if [[ -n "'"$MAX_EPISODES"'" ]]; then
      cmd+=(--max-episodes "'"$MAX_EPISODES"'")
    fi
    if [[ -n "'"$MAX_EPISODES_PER_TASK"'" ]]; then
      cmd+=(--max-episodes-per-task "'"$MAX_EPISODES_PER_TASK"'")
    fi
    if [[ -n "'"$TASK"'" ]]; then
      cmd+=(--task "'"$TASK"'")
    fi
    if [[ "'"$ARM_ABSOLUTE_MODE"'" == "1" ]]; then
      cmd+=(--arm-absolute-mode)
    fi
    if [[ "'"$RECORD_VIDEO"'" == "1" ]]; then
      cmd+=(--record-video)
    fi
    echo "Shard ${SLURM_PROCID}/${SLURM_NTASKS} on $(hostname -s), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    "${cmd[@]}" 2>&1 | tee "$shard_dir/run.log"
  '

source "$CONDA_INIT"
conda activate "$RLBENCH_ENV"
python "$WORKSPACE/video-model-policy/eval/merge_rollout_shards.py" \
  --shard-root "$SHARD_ROOT" \
  --out-dir "$OUT_DIR"

echo "Merged summary: $OUT_DIR/summary.json"
