#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260610/selected1500_wallwm_adaptive_h3_wan_n16_open_drawer100}"
BLOCK_INDEX="${BLOCK_INDEX:-13}"
METHOD="${METHOD:-vpp}"

case "${METHOD}" in
  vpp|generic|generic_vpp)
    VIDEO_ADAPTER="${VIDEO_ADAPTER:-vpp}"
    RUN_NAME="${RUN_NAME:-vpp_20k_block${BLOCK_INDEX}_full_event_b32_2gpu_prefetch2}"
    ;;
  view_router|router)
    VIDEO_ADAPTER="${VIDEO_ADAPTER:-view_router}"
    RUN_NAME="${RUN_NAME:-view_router_20k_block${BLOCK_INDEX}_full_event_b32_2gpu_prefetch2}"
    ;;
  gcvf|gq_vpp|goal_query)
    VIDEO_ADAPTER="${VIDEO_ADAPTER:-gq_vpp}"
    RUN_NAME="${RUN_NAME:-gcvf_gq_vpp_20k_block${BLOCK_INDEX}_full_event_b32_2gpu_prefetch2}"
    ;;
  gc_gate|gate|goal_gate)
    VIDEO_ADAPTER="${VIDEO_ADAPTER:-gc_gate_view_router}"
    RUN_NAME="${RUN_NAME:-gc_gate_view_router_20k_block${BLOCK_INDEX}_full_event_b32_2gpu_prefetch2}"
    ;;
  gc_bias|bias|attention_bias|attn_bias)
    VIDEO_ADAPTER="${VIDEO_ADAPTER:-gc_bias_view_router}"
    RUN_NAME="${RUN_NAME:-gc_bias_view_router_20k_block${BLOCK_INDEX}_full_event_b32_2gpu_prefetch2}"
    ;;
  *)
    echo "Unknown METHOD=${METHOD}; expected vpp, view_router, gcvf, gc_gate, or gc_bias." >&2
    exit 2
    ;;
esac

export BASE
export ACTION_DIR="${ACTION_DIR:-${BASE}/action_cache_event_ordinary_absolute_rpy7_h3_n16}"
export FEATURE_DIR="${FEATURE_DIR:-${BASE}/event_ordinary_text_cache_n16}"
export VIDEO_LATENT_DIR="${VIDEO_LATENT_DIR:-${BASE}/wan_raw_hidden_block${BLOCK_INDEX}_event_start_ordinary_replan}"
export RUN_ROOT="${RUN_ROOT:-${BASE}/runs/${RUN_NAME}}"

export MAX_STEPS="${MAX_STEPS:-20000}"
export BATCH_SIZE="${BATCH_SIZE:-32}"
export SAVE_EVERY="${SAVE_EVERY:-5000}"
export LOG_EVERY="${LOG_EVERY:-100}"
export EVAL_EVERY="${EVAL_EVERY:-0}"
export GPU="${GPU:-0,1}"
export NUM_GPUS="${NUM_GPUS:-2}"
export NUM_WORKERS="${NUM_WORKERS:-4}"
export PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"
export PERSISTENT_WORKERS="${PERSISTENT_WORKERS:-1}"
export PIN_MEMORY="${PIN_MEMORY:-1}"

export HEAD_TYPE="${HEAD_TYPE:-diffusion}"
export TASK_SAMPLING="${TASK_SAMPLING:-row_uniform}"
export PROPRIO_MODE="${PROPRIO_MODE:-ee_rotvec}"
export ACTION_HORIZON="${ACTION_HORIZON:-3}"
export EXECUTE_HORIZON="${EXECUTE_HORIZON:-3}"
export VIDEO_HORIZON="${VIDEO_HORIZON:-15}"
export MAX_COND_TOKENS="${MAX_COND_TOKENS:-320}"

export VIDEO_ADAPTER
export VIDEO_ADAPTER_TOKENS="${VIDEO_ADAPTER_TOKENS:-256}"
export VIDEO_ADAPTER_LAYERS="${VIDEO_ADAPTER_LAYERS:-2}"
export VIDEO_ADAPTER_HEADS="${VIDEO_ADAPTER_HEADS:-8}"
export VIDEO_ADAPTER_FF_MULT="${VIDEO_ADAPTER_FF_MULT:-4}"
export VIDEO_ADAPTER_FRAMES="${VIDEO_ADAPTER_FRAMES:-6}"
export VIDEO_ADAPTER_VPP_TEMPORAL="${VIDEO_ADAPTER_VPP_TEMPORAL:-1}"
export VIDEO_ADAPTER_COND_RANK="${VIDEO_ADAPTER_COND_RANK:-8}"

# Keep open_drawer comparisons clean by default: no warm start.
export INIT_CHECKPOINT="${INIT_CHECKPOINT:-}"
export INIT_STRICT="${INIT_STRICT:-0}"

if [[ ! -f "${ACTION_DIR}/stage1_actions_h${ACTION_HORIZON}_exec${EXECUTE_HORIZON}.npz" ]]; then
  echo "Missing open_drawer action cache: ${ACTION_DIR}/stage1_actions_h${ACTION_HORIZON}_exec${EXECUTE_HORIZON}.npz" >&2
  echo "Run scripts/prepare_open_drawer_wan_action_text_cache.sh first." >&2
  exit 1
fi
if [[ ! -f "${FEATURE_DIR}/text_features.npy" ]]; then
  echo "Missing open_drawer text cache: ${FEATURE_DIR}/text_features.npy" >&2
  echo "Run scripts/prepare_open_drawer_wan_action_text_cache.sh first." >&2
  exit 1
fi
if [[ ! -f "${VIDEO_LATENT_DIR}/video_latents.npy" ]]; then
  echo "Missing open_drawer Wan hidden-token cache: ${VIDEO_LATENT_DIR}/video_latents.npy" >&2
  echo "Run scripts/export_open_drawer_wan_block_hidden_cache.sh first." >&2
  exit 1
fi

echo "[$(date '+%F %T %Z')] open_drawer training"
echo "  method=${METHOD}"
echo "  video_adapter=${VIDEO_ADAPTER}"
echo "  block=${BLOCK_INDEX}"
echo "  run_root=${RUN_ROOT}"
echo "  action_dir=${ACTION_DIR}"
echo "  feature_dir=${FEATURE_DIR}"
echo "  video_latent_dir=${VIDEO_LATENT_DIR}"

exec bash "${REPO_ROOT}/scripts/train_selected10_wallwm_event_wan_vpp_h3.sh"
