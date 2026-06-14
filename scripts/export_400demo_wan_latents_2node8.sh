#!/usr/bin/env bash
set -euo pipefail

# Export 400demo Wan-mp4 video latents for video-model-policy with 8 parallel shards.
# This is CPU/I/O/video-decode heavy. We use 8 Slurm tasks across 2 nodes to
# parallelize decoding. The output is a valid VIDEO_LATENT_DIR.

WORKSPACE=${WORKSPACE:-/hkfs/work/workspace/scratch/jv8319-VLA}
REPO_ROOT=${REPO_ROOT:-$WORKSPACE/video-model-policy}
PYTHON=${PYTHON:-python}

ALLOC_JOB_ID=${ALLOC_JOB_ID:-4029670}
NUM_NODES=${NUM_NODES:-2}
TASKS_PER_NODE=${TASKS_PER_NODE:-4}
NUM_SHARDS=$((NUM_NODES * TASKS_PER_NODE))

ACTION_DIR=${ACTION_DIR:-$WORKSPACE/data/VLA/rlbench_400demo_video_policy_h16_exec16_v15/action_cache}
WAN_DATASET_ROOT=${WAN_DATASET_ROOT:-$WORKSPACE/data/WAN/rlbench_subgoal_400demo_21f_stride16_gap16}
OUT_ROOT=${OUT_ROOT:-$WORKSPACE/data/VLA/rlbench_400demo_video_policy_h16_exec16_v15/wan_gt_mp4_video_latent_cache_pixel_sharded}
SHARD_ROOT=${SHARD_ROOT:-$OUT_ROOT/shards}
FINAL_DIR=${FINAL_DIR:-$WORKSPACE/data/VLA/rlbench_400demo_video_policy_h16_exec16_v15/wan_gt_mp4_video_latent_cache_pixel}
LOG_DIR=${LOG_DIR:-$OUT_ROOT/logs}

NUM_FRAMES=${NUM_FRAMES:-15}
NUM_VIEWS=${NUM_VIEWS:-3}
VIEW_WIDTH=${VIEW_WIDTH:-256}
ENCODER=${ENCODER:-pixel}
PIXEL_SIZE=${PIXEL_SIZE:-16}
DTYPE=${DTYPE:-float16}

mkdir -p "$SHARD_ROOT" "$LOG_DIR"

if [[ ! -f "$ACTION_DIR/sample_index.jsonl" ]]; then
  echo "Missing action cache sample_index: $ACTION_DIR/sample_index.jsonl" >&2
  echo "Build it first with EXECUTE_HORIZON=16." >&2
  exit 1
fi
if [[ ! -f "$WAN_DATASET_ROOT/samples.csv" ]]; then
  echo "Missing Wan samples.csv: $WAN_DATASET_ROOT/samples.csv" >&2
  exit 1
fi

echo "=== Exporting 400demo Wan video latents ==="
echo "Allocation: $ALLOC_JOB_ID"
echo "Launch: nodes=$NUM_NODES tasks_per_node=$TASKS_PER_NODE shards=$NUM_SHARDS"
echo "Action dir: $ACTION_DIR"
echo "Wan dataset root: $WAN_DATASET_ROOT"
echo "Shard root: $SHARD_ROOT"
echo "Final VIDEO_LATENT_DIR: $FINAL_DIR"
echo "Logs: $LOG_DIR"

srun \
  --jobid "$ALLOC_JOB_ID" \
  --nodes "$NUM_NODES" \
  --ntasks "$NUM_SHARDS" \
  --ntasks-per-node "$TASKS_PER_NODE" \
  --kill-on-bad-exit=1 \
  bash -lc "
    set -euo pipefail
    cd '$WORKSPACE'
    source '$WORKSPACE/workspace_env.sh'
    source \"\$(conda info --base)/etc/profile.d/conda.sh\"
    conda activate '$WORKSPACE/.envs/finetrainers-wan'
    shard=\${SLURM_PROCID}
    out_dir='$SHARD_ROOT'/shard_\$(printf '%02d' \"\$shard\")
    mkdir -p \"\$out_dir\"
    echo \"Starting shard \$shard/$NUM_SHARDS on \$(hostname -s)\"
    '$PYTHON' '$REPO_ROOT/data/export_video_latent_cache.py' \
      --action-dir '$ACTION_DIR' \
      --out-dir \"\$out_dir\" \
      --source wan_mp4 \
      --wan-dataset-root '$WAN_DATASET_ROOT' \
      --encoder '$ENCODER' \
      --pixel-size '$PIXEL_SIZE' \
      --dtype '$DTYPE' \
      --num-frames '$NUM_FRAMES' \
      --num-views '$NUM_VIEWS' \
      --view-width '$VIEW_WIDTH' \
      --drop-missing \
      --num-shards '$NUM_SHARDS' \
      --shard-index \"\$shard\" \
      --overwrite
  " 2>&1 | tee "$LOG_DIR/export_shards.log"

echo "=== Merging shards ==="
shard_dirs=()
for ((shard=0; shard<NUM_SHARDS; shard++)); do
  shard_dirs+=("$SHARD_ROOT/shard_$(printf '%02d' "$shard")")
done

"$PYTHON" "$REPO_ROOT/data/merge_video_latent_cache_shards.py" \
  --shard-dirs "${shard_dirs[@]}" \
  --out-dir "$FINAL_DIR" \
  --overwrite 2>&1 | tee "$LOG_DIR/merge.log"

echo "=== Validating final VIDEO_LATENT_DIR ==="
"$PYTHON" "$REPO_ROOT/data/validate_video_latent_cache.py" \
  --latent-dir "$FINAL_DIR" \
  --action-dir "$ACTION_DIR" 2>&1 | tee "$LOG_DIR/validate.log"

cat <<EOF

Export finished.

Use this for VLA training:
  VIDEO_LATENT_DIR=$FINAL_DIR

Logs:
  $LOG_DIR
EOF
