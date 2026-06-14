#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${REPO_ROOT}/data"

source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

WORK_ROOT="${WORK_ROOT:-${PWD}/work/stage15_action_data_prepare_$(date +%Y%m%d_%H%M%S)}"
RGB_TAR="${RGB_TAR:-}"
NONIMAGE_TAR="${NONIMAGE_TAR:-}"
RGB_ROOT="${RGB_ROOT:-}"
NONIMAGE_ROOT="${NONIMAGE_ROOT:-}"
ACTION_DIR="${ACTION_DIR:-${WORK_ROOT}/action_cache}"
TEXT_DIR="${TEXT_DIR:-${WORK_ROOT}/text_cache}"
VIDEO_LATENT_DIR="${VIDEO_LATENT_DIR:-${WORK_ROOT}/dummy_video_latents}"

ACTION_HORIZON="${ACTION_HORIZON:-16}"
EXECUTE_HORIZON="${EXECUTE_HORIZON:-8}"
VIDEO_HORIZON="${VIDEO_HORIZON:-15}"
ACTION_FORMAT="${ACTION_FORMAT:-absolute7}"
PROPRIO_MODE="${PROPRIO_MODE:-ee_rotvec}"
VAL_RATIO="${VAL_RATIO:-0.1}"
TASKS="${TASKS:-}"
EXCLUDE_TASKS="${EXCLUDE_TASKS:-reach_and_drag}"
MAX_EPISODES="${MAX_EPISODES:-}"
MAX_EPISODES_PER_TASK="${MAX_EPISODES_PER_TASK:-}"
TEXT_DUMMY_DIM="${TEXT_DUMMY_DIM:-0}"
TEXT_MODEL="${TEXT_MODEL:-ViT-B-32}"
TEXT_PRETRAINED="${TEXT_PRETRAINED:-openai}"
TEXT_DEVICE="${TEXT_DEVICE:-cuda}"
TEXT_DTYPE="${TEXT_DTYPE:-float16}"
BUILD_DUMMY_VIDEO_LATENTS="${BUILD_DUMMY_VIDEO_LATENTS:-0}"
DUMMY_VIDEO_LATENT_DIM="${DUMMY_VIDEO_LATENT_DIM:-128}"
DUMMY_VIDEO_LATENT_TOKENS="${DUMMY_VIDEO_LATENT_TOKENS:-1}"

mkdir -p "${WORK_ROOT}"

log() {
  echo "[$(date '+%F %T')] $*"
}

infer_payload_root() {
  local search_root="$1"
  local kind="$2"
  python - "$search_root" "$kind" <<'PY'
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1]).resolve()
kind = sys.argv[2]
pattern = "**/variation*/episodes/episode*/metadata.json" if kind == "rgb" else "**/variation*/episodes/episode*/low_dim_obs.pkl"
matches = sorted(root.glob(pattern))
if not matches:
    raise SystemExit(f"No {kind} payload files found under {root}")
candidates = Counter()
for path in matches[:10000]:
    candidates[path.parents[4]] += 1
print(candidates.most_common(1)[0][0])
PY
}

extract_tar_if_needed() {
  local tar_path="$1"
  local extract_dir="$2"
  local label="$3"
  if [[ -z "${tar_path}" ]]; then
    return 0
  fi
  mkdir -p "${extract_dir}"
  if [[ -n "$(find "${extract_dir}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    log "Using existing ${label} extraction at ${extract_dir}"
    return 0
  fi
  log "Extracting ${label}: ${tar_path} -> ${extract_dir}"
  tar --zstd -xf "${tar_path}" -C "${extract_dir}"
}

task_args=()
if [[ -n "${TASKS}" ]]; then
  for task in ${TASKS}; do
    task_args+=(--task "${task}")
  done
fi

exclude_args=(--exclude-task)
if [[ -n "${EXCLUDE_TASKS}" ]]; then
  for task in ${EXCLUDE_TASKS}; do
    exclude_args+=("${task}")
  done
fi

limit_args=()
if [[ -n "${MAX_EPISODES}" ]]; then
  limit_args+=(--max-episodes "${MAX_EPISODES}")
fi
if [[ -n "${MAX_EPISODES_PER_TASK}" ]]; then
  limit_args+=(--max-episodes-per-task "${MAX_EPISODES_PER_TASK}")
fi

if [[ -z "${RGB_ROOT}" ]]; then
  if [[ -z "${RGB_TAR}" ]]; then
    echo "Either RGB_ROOT or RGB_TAR must be set." >&2
    exit 1
  fi
  RGB_EXTRACT_DIR="${WORK_ROOT}/extracted_rgb"
  extract_tar_if_needed "${RGB_TAR}" "${RGB_EXTRACT_DIR}" "RGB/keyframe"
  RGB_ROOT="$(infer_payload_root "${RGB_EXTRACT_DIR}" rgb)"
fi

if [[ -z "${NONIMAGE_ROOT}" ]]; then
  if [[ -z "${NONIMAGE_TAR}" ]]; then
    echo "Either NONIMAGE_ROOT or NONIMAGE_TAR must be set." >&2
    exit 1
  fi
  NONIMAGE_EXTRACT_DIR="${WORK_ROOT}/extracted_nonimage"
  extract_tar_if_needed "${NONIMAGE_TAR}" "${NONIMAGE_EXTRACT_DIR}" "nonimage metadata"
  NONIMAGE_ROOT="${NONIMAGE_EXTRACT_DIR}"
fi

log "RGB_ROOT=${RGB_ROOT}"
log "NONIMAGE_ROOT=${NONIMAGE_ROOT}"
log "ACTION_DIR=${ACTION_DIR}"
log "TEXT_DIR=${TEXT_DIR}"
log "H_a=${ACTION_HORIZON} H_e=${EXECUTE_HORIZON} H_v=${VIDEO_HORIZON} ACTION_FORMAT=${ACTION_FORMAT}"
log "TASKS=${TASKS:-ALL} EXCLUDE_TASKS=${EXCLUDE_TASKS:-NONE}"
log "MAX_EPISODES=${MAX_EPISODES:-NONE} MAX_EPISODES_PER_TASK=${MAX_EPISODES_PER_TASK:-NONE}"

log "Merging low_dim_obs.pkl into RGB/keyframe tree"
python "${DATA_DIR}/merge_rlbench_nonimage_metadata.py" \
  --rgb-root "${RGB_ROOT}" \
  --metadata-root "${NONIMAGE_ROOT}" \
  "${task_args[@]}" \
  "${exclude_args[@]}" \
  "${limit_args[@]}" \
  --summary-path "${WORK_ROOT}/merge_summary.json"

log "Building row-aligned interval action cache"
python "${DATA_DIR}/build_stage1_replanning_action_cache.py" \
  --root "${RGB_ROOT}" \
  --out-dir "${ACTION_DIR}" \
  "${task_args[@]}" \
  "${exclude_args[@]}" \
  "${limit_args[@]}" \
  --action-horizon "${ACTION_HORIZON}" \
  --execute-horizon "${EXECUTE_HORIZON}" \
  --video-horizon "${VIDEO_HORIZON}" \
  --action-format "${ACTION_FORMAT}" \
  --val-ratio "${VAL_RATIO}"

log "Building current proprio cache PROPRIO_MODE=${PROPRIO_MODE}"
python "${DATA_DIR}/build_stage1_proprio_cache.py" \
  --action-dir "${ACTION_DIR}" \
  --mode "${PROPRIO_MODE}"

text_args=(
  --sample-index "${ACTION_DIR}/sample_index.jsonl"
  --out-dir "${TEXT_DIR}"
  --model "${TEXT_MODEL}"
  --pretrained "${TEXT_PRETRAINED}"
  --device "${TEXT_DEVICE}"
  --dtype "${TEXT_DTYPE}"
)
if [[ "${TEXT_DUMMY_DIM}" != "0" ]]; then
  text_args+=(--dummy-dim "${TEXT_DUMMY_DIM}")
fi

log "Building task text feature cache"
python "${DATA_DIR}/build_stage1_text_feature_cache.py" "${text_args[@]}"

if [[ "${BUILD_DUMMY_VIDEO_LATENTS}" == "1" ]]; then
  log "Building dummy video latent cache for smoke tests only"
  python "${DATA_DIR}/build_dummy_video_latent_cache.py" \
    --action-dir "${ACTION_DIR}" \
    --out-dir "${VIDEO_LATENT_DIR}" \
    --latent-dim "${DUMMY_VIDEO_LATENT_DIM}" \
    --num-tokens "${DUMMY_VIDEO_LATENT_TOKENS}" \
    --action-horizon "${ACTION_HORIZON}" \
    --execute-horizon "${EXECUTE_HORIZON}"
fi

log "Done."
log "Use ACTION_DIR=${ACTION_DIR}"
log "Use FEATURE_DIR=${TEXT_DIR}"
if [[ "${BUILD_DUMMY_VIDEO_LATENTS}" == "1" ]]; then
  log "Dummy VIDEO_LATENT_DIR=${VIDEO_LATENT_DIR}"
else
  log "Export real video latents row-aligned to ${ACTION_DIR}/sample_index.jsonl before training."
fi
