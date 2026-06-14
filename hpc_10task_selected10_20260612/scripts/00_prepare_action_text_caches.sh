#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
load_config "${1:-}"
repo_cd
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

DATA_DIR="${REPO_ROOT}/data"
FORCE_PREP="${FORCE_PREP:-0}"

build_one() {
  local base="$1"
  local max_episodes_per_task="$2"
  local action_dir="${base}/action_cache_event_ordinary_absolute7_h3_n16"
  local adaptive_action_dir="${base}/action_cache_adaptive_absolute7_h3_n16"
  local full_remaining_action_dir="${base}/action_cache_full_remaining_adaptive_exec_absolute7_h3_n16"
  local feature_dir="${base}/event_ordinary_text_cache_n16"
  local log_dir="${base}/logs"
  mkdir -p "${log_dir}"

  if [[ "${FORCE_PREP}" == "1" ]]; then
    rm -rf "${action_dir}" "${adaptive_action_dir}" "${full_remaining_action_dir}" "${feature_dir}"
  fi

  echo "Preparing action/text caches at ${base}"
  echo "  max_episodes_per_task=${max_episodes_per_task:-none}"
  mapfile -t task_arg_array < <(task_args)

  if [[ ! -f "${action_dir}/stage1_actions_h${ACTION_HORIZON}_exec${EXECUTE_HORIZON}.npz" ]]; then
    max_args=()
    if [[ -n "${max_episodes_per_task}" ]]; then
      max_args+=(--max-episodes-per-task "${max_episodes_per_task}")
    fi
    root_args=()
    if [[ -n "${RGB_ROOT_200:-}" ]]; then
      root_args+=(--rgb-root-200 "${RGB_ROOT_200}")
    fi
    if [[ -n "${RGB_ROOT_400:-}" ]]; then
      root_args+=(--rgb-root-400 "${RGB_ROOT_400}")
    fi
    if [[ -n "${LOWDIM_ROOT_200:-}" ]]; then
      root_args+=(--lowdim-root-200 "${LOWDIM_ROOT_200}")
    fi
    if [[ -n "${LOWDIM_ROOT_400:-}" ]]; then
      root_args+=(--lowdim-root-400 "${LOWDIM_ROOT_400}")
    fi
    python "${DATA_DIR}/build_stage1_replanning_action_cache.py" \
      --root "${RAW_ROOT}" \
      --out-dir "${action_dir}" \
      --episode-manifest "${MANIFEST}" \
      "${root_args[@]}" \
      "${task_arg_array[@]}" \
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
      --progress-every 100 \
      2>&1 | tee "${log_dir}/build_action_cache.log"
  else
    echo "Reusing ${action_dir}"
  fi

  if [[ ! -f "${action_dir}/current_proprio_state_${PROPRIO_MODE}.npy" ]]; then
    python "${DATA_DIR}/build_stage1_proprio_cache.py" \
      --action-dir "${action_dir}" \
      --mode "${PROPRIO_MODE}" \
      2>&1 | tee "${log_dir}/build_proprio_cache.log"
  fi

  if [[ ! -f "${adaptive_action_dir}/stage1_actions_h${ACTION_HORIZON}_exec${EXECUTE_HORIZON}.npz" ]]; then
    python "${DATA_DIR}/build_adaptive_action_cache_from_event_cache.py" \
      --source-action-dir "${action_dir}" \
      --out-dir "${adaptive_action_dir}" \
      --overwrite \
      2>&1 | tee "${log_dir}/build_adaptive_action_cache.log"
  else
    echo "Reusing ${adaptive_action_dir}"
  fi

  if [[ ! -f "${full_remaining_action_dir}/stage1_actions_h${ACTION_HORIZON}_exec${EXECUTE_HORIZON}.npz" ]]; then
    python "${DATA_DIR}/build_full_remaining_adaptive_exec_action_cache.py" \
      --source-action-dir "${action_dir}" \
      --out-dir "${full_remaining_action_dir}" \
      --overwrite \
      2>&1 | tee "${log_dir}/build_full_remaining_adaptive_exec_action_cache.log"
  else
    echo "Reusing ${full_remaining_action_dir}"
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
    echo "Reusing ${feature_dir}"
  fi
}

build_one "${TRAIN_BASE}" "100"
build_one "${EVAL_BASE}" ""

cat <<EOF
Done.
TRAIN_BASE=${TRAIN_BASE}
EVAL_BASE=${EVAL_BASE}
EOF
