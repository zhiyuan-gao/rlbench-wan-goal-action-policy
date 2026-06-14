#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_open_drawer100}"
BLOCK_INDEX="${BLOCK_INDEX:-13}"

ACTION_DIR="${ACTION_DIR:-${BASE}/action_cache_adaptive_absolute_rpy7_h3_n16}" \
RUN_NAME="${RUN_NAME:-view_router_20k_block${BLOCK_INDEX}_replan_b32_2gpu_prefetch2}" \
METHOD=view_router \
BLOCK_INDEX="${BLOCK_INDEX}" \
BASE="${BASE}" \
exec bash "${SCRIPT_DIR}/train_open_drawer_wan_block13_h3.sh"
