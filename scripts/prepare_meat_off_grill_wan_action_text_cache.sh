#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${REPO_ROOT}/data"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

RAW_ROOT="${RAW_ROOT:-/raid/home/than/zhiyuan/selected1500_dataset}"
MANIFEST="${MANIFEST:-/raid/home/than/zhiyuan/selected1500_dataset/manifests/selected10_event_fullinfo_train100_val25_test25_from_train450_stratified_20260606.jsonl}"

TRAIN_BASE="${TRAIN_BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_meat100}"
EVAL_BASE="${EVAL_BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_meat_train100_val25_test25}"

TASK="${TASK:-meat_off_grill}"
ACTION_HORIZON="${ACTION_HORIZON:-3}"
EXECUTE_HORIZON="${EXECUTE_HORIZON:-3}"
VIDEO_HORIZON="${VIDEO_HORIZON:-15}"
EVENT_SAMPLE_EVERY_N="${EVENT_SAMPLE_EVERY_N:-16}"
ACTION_FORMAT="${ACTION_FORMAT:-absolute_rpy7}"
PROPRIO_MODE="${PROPRIO_MODE:-ee_rotvec}"

TEXT_MODEL="${TEXT_MODEL:-ViT-B-32}"
TEXT_PRETRAINED="${TEXT_PRETRAINED:-openai}"
TEXT_DEVICE="${TEXT_DEVICE:-cuda}"
TEXT_DTYPE="${TEXT_DTYPE:-float16}"
TEXT_DUMMY_DIM="${TEXT_DUMMY_DIM:-0}"
FORCE_PREP="${FORCE_PREP:-0}"

log() {
  echo "[$(date '+%F %T')] $*"
}

build_one() {
  local base="$1"
  local max_episodes_per_task="$2"
  local action_dir="${base}/action_cache_event_ordinary_absolute_rpy7_h3_n16"
  local adaptive_action_dir="${base}/action_cache_adaptive_absolute_rpy7_h3_n16"
  local full_remaining_action_dir="${base}/action_cache_full_remaining_adaptive_exec_absolute_rpy7_h3_n16"
  local feature_dir="${base}/event_ordinary_text_cache_n16"
  local log_dir="${base}/logs"

  mkdir -p "${log_dir}"

  if [[ "${FORCE_PREP}" == "1" ]]; then
    log "FORCE_PREP=1: removing ${action_dir}, ${adaptive_action_dir}, ${full_remaining_action_dir}, and ${feature_dir}"
    rm -rf "${action_dir}" "${adaptive_action_dir}" "${full_remaining_action_dir}" "${feature_dir}"
  fi

  log "Preparing ${TASK} cache at ${base}"
  log "  max_episodes_per_task=${max_episodes_per_task:-none}"
  log "  action_dir=${action_dir}"
  log "  feature_dir=${feature_dir}"

  if [[ ! -f "${action_dir}/stage1_actions_h${ACTION_HORIZON}_exec${EXECUTE_HORIZON}.npz" || ! -f "${action_dir}/sample_index.jsonl" ]]; then
    max_args=()
    if [[ -n "${max_episodes_per_task}" ]]; then
      max_args+=(--max-episodes-per-task "${max_episodes_per_task}")
    fi

    python "${DATA_DIR}/build_stage1_replanning_action_cache.py" \
      --root "${RAW_ROOT}" \
      --out-dir "${action_dir}" \
      --episode-manifest "${MANIFEST}" \
      --task "${TASK}" \
      --exclude-task \
      "${max_args[@]}" \
      --event-action-chunks \
      --event-sample-every-n "${EVENT_SAMPLE_EVERY_N}" \
      --action-horizon "${ACTION_HORIZON}" \
      --execute-horizon "${EXECUTE_HORIZON}" \
      --video-horizon "${VIDEO_HORIZON}" \
      --residual-video-exclude-current \
      --action-format "${ACTION_FORMAT}" \
      --gripper-target-source manifest \
      --progress-every 25 \
      2>&1 | tee "${log_dir}/build_action_cache.log"
  else
    log "Reusing action cache ${action_dir}"
  fi

  if [[ ! -f "${action_dir}/current_proprio_state_${PROPRIO_MODE}.npy" ]]; then
    python "${DATA_DIR}/build_stage1_proprio_cache.py" \
      --action-dir "${action_dir}" \
      --mode "${PROPRIO_MODE}" \
      2>&1 | tee "${log_dir}/build_proprio_cache.log"
  else
    log "Reusing proprio cache ${action_dir}/current_proprio_state_${PROPRIO_MODE}.npy"
  fi

  if [[ ! -f "${adaptive_action_dir}/stage1_actions_h${ACTION_HORIZON}_exec${EXECUTE_HORIZON}.npz" || ! -f "${adaptive_action_dir}/sample_index.jsonl" ]]; then
    python "${DATA_DIR}/build_adaptive_action_cache_from_event_cache.py" \
      --source-action-dir "${action_dir}" \
      --out-dir "${adaptive_action_dir}" \
      --overwrite \
      2>&1 | tee "${log_dir}/build_adaptive_action_cache.log"
  else
    log "Reusing adaptive action cache ${adaptive_action_dir}"
  fi

  if [[ ! -f "${full_remaining_action_dir}/stage1_actions_h${ACTION_HORIZON}_exec${EXECUTE_HORIZON}.npz" || ! -f "${full_remaining_action_dir}/sample_index.jsonl" ]]; then
    python "${DATA_DIR}/build_full_remaining_adaptive_exec_action_cache.py" \
      --source-action-dir "${action_dir}" \
      --out-dir "${full_remaining_action_dir}" \
      --overwrite \
      2>&1 | tee "${log_dir}/build_full_remaining_adaptive_exec_action_cache.log"
  else
    log "Reusing full-remaining/adaptive-exec action cache ${full_remaining_action_dir}"
  fi

  if [[ ! -f "${feature_dir}/text_features.npy" ]]; then
    text_args=()
    if [[ "${TEXT_DUMMY_DIM}" != "0" ]]; then
      text_args+=(--dummy-dim "${TEXT_DUMMY_DIM}")
    fi
    python "${DATA_DIR}/build_stage1_text_feature_cache.py" \
      --sample-index "${action_dir}/sample_index.jsonl" \
      --out-dir "${feature_dir}" \
      --model "${TEXT_MODEL}" \
      --pretrained "${TEXT_PRETRAINED}" \
      --device "${TEXT_DEVICE}" \
      --dtype "${TEXT_DTYPE}" \
      "${text_args[@]}" \
      2>&1 | tee "${log_dir}/build_text_cache.log"
  else
    log "Reusing text cache ${feature_dir}"
  fi
}

build_one "${TRAIN_BASE}" "100"
build_one "${EVAL_BASE}" ""

cat > "${TRAIN_BASE}/README.md" <<EOF
# Meat Off Grill Wan-Latent Action Cache

Created: $(date '+%F %T')

Task: ${TASK}
Split: train100 only
Rows: adjusted event starts + event ordinary/replan rows, sampled with EVENT_SAMPLE_EVERY_N=${EVENT_SAMPLE_EVERY_N}

Full-event action cache:
${TRAIN_BASE}/action_cache_event_ordinary_absolute_rpy7_h3_n16

Adaptive/replan action cache:
${TRAIN_BASE}/action_cache_adaptive_absolute_rpy7_h3_n16

Full-remaining target + adaptive-exec action cache:
${TRAIN_BASE}/action_cache_full_remaining_adaptive_exec_absolute_rpy7_h3_n16

Text cache:
${TRAIN_BASE}/event_ordinary_text_cache_n16

Eval train100+val25+test25 companion cache:
${EVAL_BASE}
EOF

cat > "${EVAL_BASE}/README.md" <<EOF
# Meat Off Grill Wan-Latent Eval Cache

Created: $(date '+%F %T')

Task: ${TASK}
Split: train100 + val25 + test25 from ${MANIFEST}

Full-event action cache:
${EVAL_BASE}/action_cache_event_ordinary_absolute_rpy7_h3_n16

Adaptive/replan action cache:
${EVAL_BASE}/action_cache_adaptive_absolute_rpy7_h3_n16

Full-remaining target + adaptive-exec action cache:
${EVAL_BASE}/action_cache_full_remaining_adaptive_exec_absolute_rpy7_h3_n16

Text cache:
${EVAL_BASE}/event_ordinary_text_cache_n16
EOF

log "Meat off grill action/text cache prep complete"
log "TRAIN_BASE=${TRAIN_BASE}"
log "EVAL_BASE=${EVAL_BASE}"
