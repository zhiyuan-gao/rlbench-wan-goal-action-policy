#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAMP="${STAMP:-$(date '+%Y%m%d_%H%M%S')}"
SMOKE_ROOT="${SMOKE_ROOT:-/raid/home/than/vla_macro_future_micro_action_smoke_${STAMP}}"

DATA_ROOT="${SMOKE_ROOT}/data" \
RUN_ROOT="${SMOKE_ROOT}/run" \
MANIFEST="${SMOKE_ROOT}/manifests/open_slide_push_smoke.jsonl" \
TRAIN_PER_TASK=2 \
VAL_PER_TASK=1 \
MAX_STEPS=2 \
BATCH_SIZE=2 \
SAVE_EVERY=2 \
LOG_EVERY=1 \
EVAL_EVERY=0 \
DINOV2_BATCH_SIZE=8 \
GPU="${GPU:-0}" \
NUM_GPUS=1 \
START_EVAL=0 \
FORCE_PREP=1 \
bash "${SCRIPT_DIR}/run_macro_future_micro_action_rpy_diffusion.sh"

echo "SMOKE_ROOT=${SMOKE_ROOT}"
