#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260602/selected10_wallwm_adaptive_h3}"

RUN_ROOT="${RUN_ROOT:-${BASE}/runs/real_wan_vpp_strict_videoformer_h3}" \
VIDEO_ADAPTER="${VIDEO_ADAPTER:-vpp}" \
VIDEO_ADAPTER_TOKENS="${VIDEO_ADAPTER_TOKENS:-256}" \
VIDEO_ADAPTER_LAYERS="${VIDEO_ADAPTER_LAYERS:-2}" \
VIDEO_ADAPTER_FRAMES="${VIDEO_ADAPTER_FRAMES:-6}" \
VIDEO_ADAPTER_VPP_TEMPORAL="${VIDEO_ADAPTER_VPP_TEMPORAL:-1}" \
bash "${SCRIPT_DIR}/train_selected10_wallwm_adaptive_wan_vpp_h3.sh"
