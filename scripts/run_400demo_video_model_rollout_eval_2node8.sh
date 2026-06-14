#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="${WORKSPACE:-/hkfs/work/workspace/scratch/jv8319-VLA}"
CONDA_INIT="${CONDA_INIT:-/home/hk-project-cvhciact/jv8319/anaconda3/etc/profile.d/conda.sh}"
RLBENCH_ENV="${RLBENCH_ENV:-$WORKSPACE/.envs/rlbench}"
ALLOC_JOB_ID="${ALLOC_JOB_ID:?Set ALLOC_JOB_ID to your 2-node Slurm allocation id}"
VIDEO_LATENT_PROVIDER="${VIDEO_LATENT_PROVIDER:?Set VIDEO_LATENT_PROVIDER to a real provider .py file}"

NUM_GPUS="${NUM_GPUS:-8}"
NODES="${NODES:-2}"
TASKS_PER_NODE="${TASKS_PER_NODE:-4}"

POLICY_DIR="${POLICY_DIR:-$WORKSPACE/outputs/vla_400demo_video_policy/policy_video}"
ACTION_DIR="${ACTION_DIR:-$WORKSPACE/data/VLA/rlbench_400demo_video_policy_h16_exec16_v15/action_cache}"
FEATURE_DIR="${FEATURE_DIR:-$WORKSPACE/data/VLA/rlbench_400demo_video_policy_h16_exec16_v15/text_cache}"
OUT_DIR="${OUT_DIR:-$WORKSPACE/outputs/vla_400demo_video_policy/full_task_video_model_eval_2node8}"
SHARD_ROOT="${SHARD_ROOT:-$OUT_DIR/shards}"

SPLIT="${SPLIT:-val}"
MAX_EPISODES="${MAX_EPISODES:-}"
MAX_EPISODES_PER_TASK="${MAX_EPISODES_PER_TASK:-10}"
EXECUTE_HORIZON="${EXECUTE_HORIZON:-16}"
SAMPLE_STEPS="${SAMPLE_STEPS:-20}"
CHECKPOINT="${CHECKPOINT:-best}"
TASK="${TASK:-}"
RECORD_VIDEO="${RECORD_VIDEO:-0}"
PROVIDER_ARGS="${PROVIDER_ARGS:-}"
USE_XVFB="${USE_XVFB:-0}"
XVFB_BASE_DISPLAY="${XVFB_BASE_DISPLAY:-120}"
DELTA_EXECUTION_MODE="${DELTA_EXECUTION_MODE:-relative}"

mkdir -p "$SHARD_ROOT" "$OUT_DIR"

echo "=== Video-model rollout eval 2node8 ==="
echo "ALLOC_JOB_ID=$ALLOC_JOB_ID OUT_DIR=$OUT_DIR NUM_GPUS=$NUM_GPUS"
echo "VIDEO_LATENT_PROVIDER=$VIDEO_LATENT_PROVIDER"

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
    if [[ "'"$USE_XVFB"'" == "1" ]]; then
      export DISPLAY=":$(( "'"$XVFB_BASE_DISPLAY"'" + SLURM_PROCID ))"
      export QT_QPA_PLATFORM=xcb
      Xvfb "$DISPLAY" -screen 0 1280x1024x24 -nolisten tcp >/dev/null 2>&1 &
      xvfb_pid=$!
      trap "kill ${xvfb_pid} >/dev/null 2>&1 || true" EXIT
      sleep 1
    else
      export QT_QPA_PLATFORM=offscreen
      unset DISPLAY
    fi
    export CUDA_VISIBLE_DEVICES="${SLURM_LOCALID}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

    shard_dir="'"$SHARD_ROOT"'/shard_${SLURM_PROCID}"
    mkdir -p "$shard_dir"
    cd "'"$WORKSPACE"'/video-model-policy"

    cmd=(
      python eval/full_task_video_model_rollout.py
      --policy-dir "'"$POLICY_DIR"'"
      --checkpoint "'"$CHECKPOINT"'"
      --action-dir "'"$ACTION_DIR"'"
      --feature-dir "'"$FEATURE_DIR"'"
      --video-latent-provider "'"$VIDEO_LATENT_PROVIDER"'"
      --out-dir "$shard_dir"
      --split "'"$SPLIT"'"
      --execute-horizon "'"$EXECUTE_HORIZON"'"
      --sample-steps "'"$SAMPLE_STEPS"'"
      --device cuda
      --delta-execution-mode "'"$DELTA_EXECUTION_MODE"'"
      --num-shards "'"$NUM_GPUS"'"
      --shard-index "${SLURM_PROCID}"
      --continue-after-invalid
      --write-every 1
    )
    if [[ -n "'"$PROVIDER_ARGS"'" ]]; then
      for item in '"$PROVIDER_ARGS"'; do
        cmd+=(--provider-arg "$item")
      done
    fi
    if [[ -n "'"$MAX_EPISODES"'" ]]; then
      cmd+=(--max-episodes "'"$MAX_EPISODES"'")
    fi
    if [[ -n "'"$MAX_EPISODES_PER_TASK"'" ]]; then
      cmd+=(--max-episodes-per-task "'"$MAX_EPISODES_PER_TASK"'")
    fi
    if [[ -n "'"$TASK"'" ]]; then
      cmd+=(--task "'"$TASK"'")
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
