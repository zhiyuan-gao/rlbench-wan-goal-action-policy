#!/usr/bin/env bash
set -euo pipefail

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260604/selected10_wallwm_adaptive_h3_wan_n16_meat100}"
REPO="${REPO:-/raid/home/than/zhiyuan/corl2026/rlbench_wan_vpp_action_policy_20260603}"
WAN_PYTHON="${WAN_PYTHON:-/raid/home/than/miniforge3/envs/flux-kontext/bin/python}"
BLOCK_INDEX="${BLOCK_INDEX:-27}"
GPU="${GPU:-0,1}"
OUT_DIR="${OUT_DIR:-${BASE}/wan_raw_hidden_block${BLOCK_INDEX}_event_start_ordinary_replan}"
RUN_LOG="${RUN_LOG:-${BASE}/logs/launch_block${BLOCK_INDEX}_full_event_tmux.log}"

mkdir -p "$(dirname "${RUN_LOG}")"
exec > >(tee -a "${RUN_LOG}") 2>&1

echo "[$(date '+%F %T')] block${BLOCK_INDEX} full-event/no-replan layer ablation start"
echo "BASE=${BASE}"
echo "REPO=${REPO}"
echo "OUT_DIR=${OUT_DIR}"
echo "GPU=${GPU}"

CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 "${WAN_PYTHON}" \
  "${REPO}/data/export_wan_hstack_raw_hidden_cache.py" \
  --action-dir "${BASE}/action_cache_adaptive_absolute_rpy7_h3_n16" \
  --out-dir "${OUT_DIR}" \
  --task meat_off_grill \
  --sample-kind adjusted_event \
  --sample-kind event_ordinary_frame \
  --sample-kind event_replan_keypoint \
  --block-index "${BLOCK_INDEX}" \
  --num-inference-steps 1 \
  --guidance-scale 1.0 \
  --lora-scale 1.0 \
  --device-map balanced \
  --dtype bf16 \
  --save-dtype fp16 \
  --prompt-field description \
  --seed 0 \
  --progress-every 10 \
  --resume

echo "[$(date '+%F %T')] block${BLOCK_INDEX} export finished; validating cache"
"${WAN_PYTHON}" "${REPO}/data/validate_video_latent_cache.py" \
  --latent-dir "${OUT_DIR}" \
  --action-dir "${BASE}/action_cache_adaptive_absolute_rpy7_h3_n16"

echo "[$(date '+%F %T')] block${BLOCK_INDEX} cache valid; starting full-event action training"
BLOCK_INDEX="${BLOCK_INDEX}" BASE="${BASE}" GPU="${GPU}" \
  bash "${REPO}/scripts/train_meat100_wan_block_ablation_h3.sh"

echo "[$(date '+%F %T')] block${BLOCK_INDEX} full-event/no-replan layer ablation finished"
