#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

BASE="${BASE:-/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260604/selected10_wallwm_adaptive_h3_wan_n16_meat100}"
RUN_ROOT="${RUN_ROOT:-${BASE}/runs/vpp_20k_block20_merged_b32_2gpu_pipeopt}"
POLICY_DIR="${POLICY_DIR:-${RUN_ROOT}/policy_video}"
ACTION_DIR="${ACTION_DIR:-${BASE}/action_cache_adaptive_absolute_rpy7_h3_n16}"
FEATURE_DIR="${FEATURE_DIR:-${BASE}/event_ordinary_text_cache_n16}"
VIDEO_LATENT_DIR="${VIDEO_LATENT_DIR:-${BASE}/wan_raw_hidden_block20_event_start_plus_ordinary}"
OUT_DIR="${OUT_DIR:-${RUN_ROOT}/eval_action_cache}"

CHECKPOINTS="${CHECKPOINTS:-checkpoint_step_5000.pt checkpoint_step_10000.pt checkpoint_step_15000.pt checkpoint_step_20000.pt last.pt latest.pt}"
SPLIT="${SPLIT:-train}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-2}"
GPU="${GPU:-0}"
DEVICE="${DEVICE:-cuda}"
SAMPLE_STEPS="${SAMPLE_STEPS:-20}"
NUM_NOISE_REPEATS="${NUM_NOISE_REPEATS:-1}"
NUM_ACTION_SAMPLES="${NUM_ACTION_SAMPLES:-1}"
SAMPLE_ACTION_METRICS="${SAMPLE_ACTION_METRICS:-1}"
LATENT_GPU_DTYPE="${LATENT_GPU_DTYPE:-amp}"

mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/json"

max_samples_args=()
if [[ -n "${MAX_SAMPLES}" ]]; then
  max_samples_args+=(--max-samples "${MAX_SAMPLES}")
fi

sample_metric_args=()
if [[ "${SAMPLE_ACTION_METRICS}" == "1" ]]; then
  sample_metric_args+=(--sample-action-metrics)
else
  sample_metric_args+=(--no-sample-action-metrics)
fi

echo "Offline Wan/VPP action-cache eval"
echo "POLICY_DIR=${POLICY_DIR}"
echo "ACTION_DIR=${ACTION_DIR}"
echo "VIDEO_LATENT_DIR=${VIDEO_LATENT_DIR}"
echo "SPLIT=${SPLIT} BATCH_SIZE=${BATCH_SIZE} CHECKPOINTS=${CHECKPOINTS}"

for ckpt in ${CHECKPOINTS}; do
  if [[ "${ckpt}" = /* ]]; then
    ckpt_path="${ckpt}"
    ckpt_name="$(basename "${ckpt}")"
  else
    ckpt_path="${POLICY_DIR}/${ckpt}"
    ckpt_name="${ckpt}"
  fi
  if [[ ! -f "${ckpt_path}" ]]; then
    echo "Skipping missing checkpoint: ${ckpt_path}"
    continue
  fi

  stem="${ckpt_name%.pt}"
  out_json="${OUT_DIR}/json/${stem}_${SPLIT}.json"
  log_path="${OUT_DIR}/logs/${stem}_${SPLIT}.log"
  echo "Evaluating ${ckpt_path}"
  CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 \
  python "${REPO_ROOT}/src/eval_stage15_action_diffusion_val.py" \
    --policy-dir "${POLICY_DIR}" \
    --checkpoint "${ckpt_path}" \
    --action-dir "${ACTION_DIR}" \
    --feature-dir "${FEATURE_DIR}" \
    --video-latent-dir "${VIDEO_LATENT_DIR}" \
    --split "${SPLIT}" \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --device "${DEVICE}" \
    --num-noise-repeats "${NUM_NOISE_REPEATS}" \
    --sample-steps "${SAMPLE_STEPS}" \
    --num-action-samples "${NUM_ACTION_SAMPLES}" \
    --latent-gpu-dtype "${LATENT_GPU_DTYPE}" \
    --amp \
    --amp-dtype bfloat16 \
    --out-json "${out_json}" \
    "${max_samples_args[@]}" \
    "${sample_metric_args[@]}" \
    > "${log_path}" 2>&1
  tail -n 40 "${log_path}"
done
