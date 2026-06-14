#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${REPO_ROOT}/data"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

RAW_ROOT="${RAW_ROOT:-/raid/home/than/rlbench_rgb3_peract18_200eps_20260516}"
DATA_ROOT="${DATA_ROOT:-/raid/home/than/vla_tgm_abs_bins_open_slide_turn_3tasks100val25_current_patch_20260525}"
ACTION_ROOT="${ACTION_ROOT:-${DATA_ROOT}/action_cache_tgm_abs_bins_replay2_n10_minsal001}"
RUN_ROOT="${RUN_ROOT:-${DATA_ROOT}/runs/stage1_tgm_abs_bin_policy_2gpu}"
MANIFEST="${MANIFEST:-${DATA_ROOT}/manifests/open_slide_turn_train100_val25_bridgekp.jsonl}"
KEYPOINT_SOURCE="${KEYPOINT_SOURCE:-/raid/home/than/zhiyuan/corl2026/rlbench_vla_reference_code_20260524/repos/BridgeVLA/finetune/bridgevla/libs/peract/helpers/demo_loading_utils.py}"
KEYPOINT_CONDA_ENV="${KEYPOINT_CONDA_ENV:-rlbench}"

TASKS="${TASKS:-open_drawer slide_block_to_target turn_tap}"
TRAIN_PER_TASK="${TRAIN_PER_TASK:-100}"
VAL_PER_TASK="${VAL_PER_TASK:-25}"
VAL_LOSS_EPISODES_PER_TASK="${VAL_LOSS_EPISODES_PER_TASK:-5}"
SAMPLE_EVERY_N="${SAMPLE_EVERY_N:-10}"
ORDINARY_SKIP_WITHIN_N="${ORDINARY_SKIP_WITHIN_N:-10}"
ORDINARY_MIN_XYZ_DELTA="${ORDINARY_MIN_XYZ_DELTA:-0.01}"
XYZ_BINS="${XYZ_BINS:-100}"
ROTATION_RESOLUTION="${ROTATION_RESOLUTION:-5}"
VIDEO_HORIZON="${VIDEO_HORIZON:-15}"
DINOV2_MODEL="${DINOV2_MODEL:-facebook/dinov2-base}"
DINOV2_BATCH_SIZE="${DINOV2_BATCH_SIZE:-64}"
LATENT_DTYPE="${LATENT_DTYPE:-float16}"
TEXT_DTYPE="${TEXT_DTYPE:-float16}"
GPU="${GPU:-0,1}"
NUM_GPUS="${NUM_GPUS:-2}"
MAX_STEPS="${MAX_STEPS:-80000}"
BATCH_SIZE="${BATCH_SIZE:-24}"
NUM_WORKERS="${NUM_WORKERS:-4}"
EVAL_EVERY="${EVAL_EVERY:-0}"
SAVE_EVERY="${SAVE_EVERY:-5000}"
LOG_EVERY="${LOG_EVERY:-100}"
TRAIN_DETACH="${TRAIN_DETACH:-0}"
FORCE_PREP="${FORCE_PREP:-0}"
PREP_ONLY="${PREP_ONLY:-0}"

KEY_ACTION_DIR="${ACTION_ROOT}/key_replay"
ORDINARY_ACTION_DIR="${ACTION_ROOT}/ordinary_replay"
KEY_FEATURE_DIR="${DATA_ROOT}/key_replay_text_cache"
ORDINARY_FEATURE_DIR="${DATA_ROOT}/ordinary_replay_text_cache"
KEY_LATENT_DIR="${DATA_ROOT}/key_replay_current_patch_latents"
ORDINARY_LATENT_DIR="${DATA_ROOT}/ordinary_replay_current_patch_latents"

mkdir -p "${DATA_ROOT}/manifests" "${DATA_ROOT}/logs"

task_args=()
for task in ${TASKS}; do
  task_args+=(--task "${task}")
done

if [[ "${FORCE_PREP}" == "1" ]]; then
  rm -rf "${ACTION_ROOT}" "${KEY_FEATURE_DIR}" "${ORDINARY_FEATURE_DIR}" "${KEY_LATENT_DIR}" "${ORDINARY_LATENT_DIR}"
fi

if [[ ! -f "${MANIFEST}" ]]; then
  conda run -n "${KEYPOINT_CONDA_ENV}" python "${DATA_DIR}/make_stage1_episode_manifest.py" \
    --data-root "${RAW_ROOT}" \
    --keypoint-source "${KEYPOINT_SOURCE}" \
    --out "${MANIFEST}" \
    "${task_args[@]}" \
    --train-per-task "${TRAIN_PER_TASK}" \
    --val-per-task "${VAL_PER_TASK}"
fi

if [[ ! -f "${ACTION_ROOT}/summary.json" ]]; then
  python "${DATA_DIR}/build_stage1_tgm_abs_bin_cache.py" \
    --root "${RAW_ROOT}" \
    --out-dir "${ACTION_ROOT}" \
    --episode-manifest "${MANIFEST}" \
    "${task_args[@]}" \
    --sample-every-n "${SAMPLE_EVERY_N}" \
    --ordinary-skip-within-n "${ORDINARY_SKIP_WITHIN_N}" \
    --ordinary-min-xyz-delta "${ORDINARY_MIN_XYZ_DELTA}" \
    --xyz-bins "${XYZ_BINS}" \
    --rotation-resolution "${ROTATION_RESOLUTION}" \
    --video-horizon "${VIDEO_HORIZON}"
fi

for replay_dir in "${KEY_ACTION_DIR}" "${ORDINARY_ACTION_DIR}"; do
  if [[ ! -f "${replay_dir}/current_proprio_state_ee_rotvec.npy" ]]; then
    python "${DATA_DIR}/build_stage1_proprio_cache.py" \
      --action-dir "${replay_dir}" \
      --mode ee_rotvec
  fi
done

if [[ ! -f "${KEY_FEATURE_DIR}/text_features.npy" ]]; then
  python "${DATA_DIR}/build_stage1_text_feature_cache.py" \
    --sample-index "${KEY_ACTION_DIR}/sample_index.jsonl" \
    --out-dir "${KEY_FEATURE_DIR}" \
    --dtype "${TEXT_DTYPE}"
fi
if [[ ! -f "${ORDINARY_FEATURE_DIR}/text_features.npy" ]]; then
  python "${DATA_DIR}/build_stage1_text_feature_cache.py" \
    --sample-index "${ORDINARY_ACTION_DIR}/sample_index.jsonl" \
    --out-dir "${ORDINARY_FEATURE_DIR}" \
    --dtype "${TEXT_DTYPE}"
fi

if [[ ! -f "${KEY_LATENT_DIR}/video_latents.npy" ]]; then
  python "${DATA_DIR}/export_video_latent_cache.py" \
    --action-dir "${KEY_ACTION_DIR}" \
    --out-dir "${KEY_LATENT_DIR}" \
    --source gt \
    --num-frames "${VIDEO_HORIZON}" \
    --num-views 3 \
    --view-width 256 \
    --view-names front,left_shoulder,right_shoulder \
    --current-token-mode patch \
    --residual-token-mode none \
    --encoder dinov2 \
    --dinov2-model "${DINOV2_MODEL}" \
    --dinov2-batch-size "${DINOV2_BATCH_SIZE}" \
    --dtype "${LATENT_DTYPE}" \
    --overwrite
fi
if [[ ! -f "${ORDINARY_LATENT_DIR}/video_latents.npy" ]]; then
  python "${DATA_DIR}/export_video_latent_cache.py" \
    --action-dir "${ORDINARY_ACTION_DIR}" \
    --out-dir "${ORDINARY_LATENT_DIR}" \
    --source gt \
    --num-frames "${VIDEO_HORIZON}" \
    --num-views 3 \
    --view-width 256 \
    --view-names front,left_shoulder,right_shoulder \
    --current-token-mode patch \
    --residual-token-mode none \
    --encoder dinov2 \
    --dinov2-model "${DINOV2_MODEL}" \
    --dinov2-batch-size "${DINOV2_BATCH_SIZE}" \
    --dtype "${LATENT_DTYPE}" \
    --overwrite
fi

if [[ "${PREP_ONLY}" == "1" ]]; then
  echo "PREP_ONLY=1; data prep finished for ${DATA_ROOT}"
  exit 0
fi

DATA_ROOT="${DATA_ROOT}" \
ACTION_ROOT="${ACTION_ROOT}" \
RUN_ROOT="${RUN_ROOT}" \
GPU="${GPU}" \
NUM_GPUS="${NUM_GPUS}" \
DETACH="${TRAIN_DETACH}" \
MAX_STEPS="${MAX_STEPS}" \
BATCH_SIZE="${BATCH_SIZE}" \
NUM_WORKERS="${NUM_WORKERS}" \
EVAL_EVERY="${EVAL_EVERY}" \
SAVE_EVERY="${SAVE_EVERY}" \
LOG_EVERY="${LOG_EVERY}" \
TRAIN_REPLAY_SAMPLING=paired \
MAX_VAL_EPISODES_PER_TASK="${VAL_LOSS_EPISODES_PER_TASK}" \
KEY_ACTION_DIR="${KEY_ACTION_DIR}" \
KEY_FEATURE_DIR="${KEY_FEATURE_DIR}" \
KEY_LATENT_DIR="${KEY_LATENT_DIR}" \
ORDINARY_ACTION_DIR="${ORDINARY_ACTION_DIR}" \
ORDINARY_FEATURE_DIR="${ORDINARY_FEATURE_DIR}" \
ORDINARY_LATENT_DIR="${ORDINARY_LATENT_DIR}" \
bash "${SCRIPT_DIR}/train_stage1_tgm_abs_bin_policy.sh"
