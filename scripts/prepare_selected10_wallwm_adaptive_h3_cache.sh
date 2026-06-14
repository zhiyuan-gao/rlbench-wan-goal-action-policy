#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${REPO_ROOT}/data"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

SRC_BASE="${SRC_BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260601/selected10_wallwm_event_h3}"
BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260602/selected10_wallwm_adaptive_h3}"

SOURCE_ACTION_DIR="${SOURCE_ACTION_DIR:-${SRC_BASE}/action_cache_event_ordinary_absolute_rpy7_h3}"
SOURCE_FEATURE_DIR="${SOURCE_FEATURE_DIR:-${SRC_BASE}/event_ordinary_text_cache}"
SOURCE_LATENT_DIR="${SOURCE_LATENT_DIR:-${SRC_BASE}/event_ordinary_current_patch_future_pooled_latents}"

ACTION_DIR="${ACTION_DIR:-${BASE}/action_cache_adaptive_absolute_rpy7_h3}"
FEATURE_DIR="${FEATURE_DIR:-${BASE}/event_ordinary_text_cache}"
LATENT_DIR="${LATENT_DIR:-${BASE}/event_ordinary_current_patch_future_pooled_latents}"
FORCE_PREP="${FORCE_PREP:-0}"

mkdir -p "${BASE}/logs"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${BASE}/logs/prepare_adaptive_cache.log"
}

if [[ "${FORCE_PREP}" == "1" ]]; then
  log "FORCE_PREP=1: removing adaptive cache outputs under ${BASE}"
  rm -rf "${ACTION_DIR}" "${FEATURE_DIR}" "${LATENT_DIR}"
fi

log "Preparing selected10 adaptive action cache"
log "SOURCE_ACTION_DIR=${SOURCE_ACTION_DIR}"
log "ACTION_DIR=${ACTION_DIR}"

if [[ ! -f "${ACTION_DIR}/stage1_actions_h3_exec3.npz" ]]; then
  python "${DATA_DIR}/build_adaptive_action_cache_from_event_cache.py" \
    --source-action-dir "${SOURCE_ACTION_DIR}" \
    --out-dir "${ACTION_DIR}"
else
  log "Reusing adaptive action cache ${ACTION_DIR}"
fi

if [[ ! -e "${FEATURE_DIR}" ]]; then
  log "Linking reusable text cache ${FEATURE_DIR} -> ${SOURCE_FEATURE_DIR}"
  ln -s "${SOURCE_FEATURE_DIR}" "${FEATURE_DIR}"
fi
if [[ ! -e "${LATENT_DIR}" ]]; then
  log "Linking reusable video latent cache ${LATENT_DIR} -> ${SOURCE_LATENT_DIR}"
  ln -s "${SOURCE_LATENT_DIR}" "${LATENT_DIR}"
fi

cat > "${BASE}/README.md" <<EOF
# Selected10 WALL-WM Adaptive H3 Cache

Created: $(date '+%F %T')

This cache keeps the source selected10 event+ordinary rows, current frames, and event-end future pooled latents.
Only the action targets/masks and adaptive eval plan metadata are changed.

Source action cache:
${SOURCE_ACTION_DIR}

Adaptive action cache:
${ACTION_DIR}

Reusable text cache symlink:
${FEATURE_DIR} -> ${SOURCE_FEATURE_DIR}

Reusable video latent cache symlink:
${LATENT_DIR} -> ${SOURCE_LATENT_DIR}

Rule document:
/raid/home/than/zhiyuan/corl2026/rlbench_hybrid_success_selected10_20260601/adaptive_chunk_rules_selected10_20260602.md
EOF

log "Selected10 adaptive cache prep complete"
log "BASE=${BASE}"
log "ACTION_DIR=${ACTION_DIR}"
log "FEATURE_DIR=${FEATURE_DIR}"
log "VIDEO_LATENT_DIR=${LATENT_DIR}"
