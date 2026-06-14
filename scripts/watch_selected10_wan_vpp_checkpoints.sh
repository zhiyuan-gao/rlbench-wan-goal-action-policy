#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260604/selected10_wallwm_adaptive_h3_wan_n16_meat100}"
RUN_ROOT="${RUN_ROOT:-${BASE}/runs/vpp_20k_block20_merged_b32_2gpu_pipeopt}"
POLICY_DIR="${POLICY_DIR:-${RUN_ROOT}/policy_video}"
PYTHON_BIN="${PYTHON_BIN:-/raid/home/than/miniforge3/envs/vla-dinov2/bin/python}"
POLL_SECONDS="${POLL_SECONDS:-60}"
EXPECTED_MAX_STEP="${EXPECTED_MAX_STEP:-20000}"
LOG_PATH="${LOG_PATH:-${RUN_ROOT}/logs/checkpoint_snapshot_watcher.log}"

mkdir -p "$(dirname "${LOG_PATH}")"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] $*" | tee -a "${LOG_PATH}"
}

checkpoint_step() {
  local ckpt_path="$1"
  "${PYTHON_BIN}" - "$ckpt_path" <<'PY'
import sys
import torch

path = sys.argv[1]
try:
    ckpt = torch.load(path, map_location="cpu")
except Exception as exc:
    print(f"ERROR:{type(exc).__name__}:{exc}")
    raise SystemExit(2)
print(int(ckpt.get("step", -1)))
PY
}

snapshot_latest_once() {
  local latest_path="${POLICY_DIR}/latest.pt"
  if [[ ! -f "${latest_path}" ]]; then
    return 0
  fi
  local step
  if ! step="$(checkpoint_step "${latest_path}")"; then
    log "latest.pt is not readable yet; will retry"
    return 0
  fi
  if [[ "${step}" =~ ^ERROR: || "${step}" -lt 0 ]]; then
    log "latest.pt returned invalid step=${step}; will retry"
    return 0
  fi
  local out_path="${POLICY_DIR}/checkpoint_step_${step}.pt"
  if [[ ! -f "${out_path}" ]]; then
    cp -n "${latest_path}" "${out_path}"
    log "saved ${out_path}"
  fi
}

log "watching ${POLICY_DIR}"
while true; do
  snapshot_latest_once
  if [[ -f "${POLICY_DIR}/last.pt" ]]; then
    last_step="$(checkpoint_step "${POLICY_DIR}/last.pt" || echo -1)"
    if [[ "${last_step}" =~ ^[0-9]+$ && "${last_step}" -ge "${EXPECTED_MAX_STEP}" ]]; then
      out_path="${POLICY_DIR}/checkpoint_step_${last_step}.pt"
      if [[ ! -f "${out_path}" ]]; then
        cp -n "${POLICY_DIR}/last.pt" "${out_path}"
        log "saved final ${out_path}"
      fi
      log "last.pt reached step ${last_step}; watcher exiting"
      exit 0
    fi
  fi
  sleep "${POLL_SECONDS}"
done
