#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

KEYPOINT_SAMPLE_EVERY_N="${KEYPOINT_SAMPLE_EVERY_N:-10}"
BASE_WORK_ROOT="${BASE_WORK_ROOT:-/raid/home/than/vla_lift3d_waypoint_regression_3tasks100_visual_token_ablation_augN${KEYPOINT_SAMPLE_EVERY_N}_20260524}"
COMMON_ACTION_DIR="${COMMON_ACTION_DIR:-${BASE_WORK_ROOT}/action_cache_lift3d_waypoints_n${KEYPOINT_SAMPLE_EVERY_N}}"
COMMON_FEATURE_DIR="${COMMON_FEATURE_DIR:-${BASE_WORK_ROOT}/text_cache}"

VARIANTS="${VARIANTS:-pooled_all current_patch_future_pooled current_patch_only}"
RUN_ORACLE_ONCE="${RUN_ORACLE_ONCE:-1}"

mkdir -p "${BASE_WORK_ROOT}"

first=1
for variant in ${VARIANTS}; do
  work_root="${BASE_WORK_ROOT}/${variant}"
  run_oracle="${RUN_ORACLE:-0}"
  if [[ "${RUN_ORACLE_ONCE}" == "1" && "${first}" == "1" ]]; then
    run_oracle=1
  fi

  echo "[$(date '+%F %T')] Running visual-token variant: ${variant}"
  LATENT_VARIANT="${variant}" \
  WORK_ROOT="${work_root}" \
  ACTION_DIR="${COMMON_ACTION_DIR}" \
  FEATURE_DIR="${COMMON_FEATURE_DIR}" \
  VIDEO_LATENT_DIR="${work_root}/gt_dinov2_${variant}_latents" \
  RUN_ROOT="${work_root}/runs" \
  ORACLE_OUT_DIR="${BASE_WORK_ROOT}/gt_action_cache_oracle_rollout" \
  RUN_ORACLE="${run_oracle}" \
  KEYPOINT_SAMPLE_EVERY_N="${KEYPOINT_SAMPLE_EVERY_N}" \
  bash "${SCRIPT_DIR}/run_lift3d_keypoint_3task_pipeline.sh"

  first=0
done

cat <<EOF

Finished visual-token ablation pipeline:
  BASE_WORK_ROOT=${BASE_WORK_ROOT}
  COMMON_ACTION_DIR=${COMMON_ACTION_DIR}
  COMMON_FEATURE_DIR=${COMMON_FEATURE_DIR}
  VARIANTS=${VARIANTS}
EOF
