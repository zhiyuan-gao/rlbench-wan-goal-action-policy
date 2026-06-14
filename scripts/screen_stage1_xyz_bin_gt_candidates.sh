#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${REPO_ROOT}/data"
EVAL_DIR="${REPO_ROOT}/eval"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

RAW_ROOT="${RAW_ROOT:-/raid/home/than/rlbench_rgb3_peract18_200eps_20260516}"
DATA_ROOT="${DATA_ROOT:-/raid/home/than/vla_stage1_candidate_screen_xyz100_20260525}"
MANIFEST="${MANIFEST:-${DATA_ROOT}/manifests/candidate_val_manifest.jsonl}"
ACTION_ROOT="${ACTION_ROOT:-${DATA_ROOT}/action_cache_tgm_abs_bins_candidates}"
OUT_DIR="${OUT_DIR:-${DATA_ROOT}/gt_xyz_bin_center_rollout}"
LOG_PATH="${LOG_PATH:-${DATA_ROOT}/logs/screen_xyz100.log}"

KEYPOINT_SOURCE="${KEYPOINT_SOURCE:-/raid/home/than/zhiyuan/corl2026/rlbench_vla_reference_code_20260524/repos/BridgeVLA/finetune/bridgevla/libs/peract/helpers/demo_loading_utils.py}"
KEYPOINT_CONDA_ENV="${KEYPOINT_CONDA_ENV:-rlbench}"
EVAL_CONDA_ENV="${EVAL_CONDA_ENV:-rlbench}"

CANDIDATE_TASKS="${CANDIDATE_TASKS:-open_drawer slide_block_to_target close_jar turn_tap put_item_in_drawer put_money_in_safe meat_off_grill place_cups stack_blocks stack_cups sweep_to_dustpan light_bulb_in}"
SCREEN_EPISODES_PER_TASK="${SCREEN_EPISODES_PER_TASK:-5}"
XYZ_BINS="${XYZ_BINS:-100}"
SAMPLE_EVERY_N="${SAMPLE_EVERY_N:-10}"
ORDINARY_SKIP_WITHIN_N="${ORDINARY_SKIP_WITHIN_N:-10}"
ORDINARY_MIN_XYZ_DELTA="${ORDINARY_MIN_XYZ_DELTA:-0.01}"
ROTATION_RESOLUTION="${ROTATION_RESOLUTION:-5}"
VIDEO_HORIZON="${VIDEO_HORIZON:-15}"
MAX_POLICY_STEPS="${MAX_POLICY_STEPS:-25}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
ARM_MODE="${ARM_MODE:-planning}"
FORCE_PREP="${FORCE_PREP:-0}"

mkdir -p "${DATA_ROOT}/manifests" "${DATA_ROOT}/logs" "${OUT_DIR}"
exec > >(tee -a "${LOG_PATH}") 2>&1

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

start_xvfb_if_needed() {
  if [[ "${START_XVFB:-1}" != "1" || -n "${DISPLAY:-}" ]]; then
    return 0
  fi
  if ! command -v Xvfb >/dev/null 2>&1; then
    log "Xvfb not found; continuing without setting DISPLAY"
    return 0
  fi
  for display_num in 90 91 92 93 94 95; do
    if ! pgrep -f "Xvfb :${display_num}( |$)" >/dev/null 2>&1; then
      Xvfb ":${display_num}" -screen 0 1024x768x24 > "${DATA_ROOT}/logs/xvfb_${display_num}.log" 2>&1 &
      export DISPLAY=":${display_num}"
      log "Started Xvfb on DISPLAY=${DISPLAY}"
      sleep 2
      return 0
    fi
  done
  log "No free Xvfb display found; continuing with DISPLAY unset"
}

task_args=()
for task in ${CANDIDATE_TASKS}; do
  task_args+=(--task "${task}")
done

log "Candidate xyz-bin GT screening start"
log "DATA_ROOT=${DATA_ROOT}"
log "CANDIDATE_TASKS=${CANDIDATE_TASKS}"
log "SCREEN_EPISODES_PER_TASK=${SCREEN_EPISODES_PER_TASK} XYZ_BINS=${XYZ_BINS} IMAGE_SIZE=${IMAGE_SIZE}"

if [[ "${FORCE_PREP}" == "1" ]]; then
  rm -rf "${MANIFEST}" "${MANIFEST%.jsonl}.summary.json" "${ACTION_ROOT}" "${OUT_DIR}"
  mkdir -p "${OUT_DIR}"
fi

if [[ ! -f "${MANIFEST}" ]]; then
  log "Building candidate episode manifest"
  conda run -n "${KEYPOINT_CONDA_ENV}" python "${DATA_DIR}/make_stage1_episode_manifest.py" \
    --data-root "${RAW_ROOT}" \
    --keypoint-source "${KEYPOINT_SOURCE}" \
    --out "${MANIFEST}" \
    "${task_args[@]}" \
    --train-per-task 0 \
    --val-per-task "${SCREEN_EPISODES_PER_TASK}" \
    --allow-unknown-tasks \
    --default-clean-min-keypoint 10 \
    --default-min-clean-count 1
else
  log "Reusing manifest ${MANIFEST}"
fi

if [[ ! -f "${ACTION_ROOT}/key_replay/stage1_actions_h1_exec1.npz" ]]; then
  log "Building absolute waypoint 100-bin action cache for screening"
  python "${DATA_DIR}/build_stage1_tgm_abs_bin_cache.py" \
    --root "${RAW_ROOT}" \
    --out-dir "${ACTION_ROOT}" \
    --episode-manifest "${MANIFEST}" \
    "${task_args[@]}" \
    --sample-every-n "${SAMPLE_EVERY_N}" \
    --ordinary-skip-within-n "${ORDINARY_SKIP_WITHIN_N}" \
    --ordinary-min-xyz-delta "${ORDINARY_MIN_XYZ_DELTA}" \
    --xyz-bins "${XYZ_BINS}" \
    --rotation-resolution "${ROTATION_RESOLUTION}" \
    --video-horizon "${VIDEO_HORIZON}"
else
  log "Reusing action cache ${ACTION_ROOT}"
fi

start_xvfb_if_needed

log "Running GT xyz-bin-center online rollout"
conda run -n "${EVAL_CONDA_ENV}" python "${EVAL_DIR}/stage1_gt_bin_center_oracle_rollout.py" \
  --action-dir "${ACTION_ROOT}/key_replay" \
  --out-dir "${OUT_DIR}" \
  --split val \
  "${task_args[@]}" \
  --max-episodes-per-task "${SCREEN_EPISODES_PER_TASK}" \
  --xyz-bins "${XYZ_BINS}" \
  --max-policy-steps "${MAX_POLICY_STEPS}" \
  --image-size "${IMAGE_SIZE}" \
  --arm-mode "${ARM_MODE}" \
  --save-step-logs

log "Screening finished. Summary: ${OUT_DIR}/summary_xyz${XYZ_BINS}.json"
