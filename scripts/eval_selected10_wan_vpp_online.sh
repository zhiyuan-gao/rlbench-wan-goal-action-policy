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
OUT_DIR="${OUT_DIR:-${RUN_ROOT}/eval_online_wan_flf_oracle_goal}"

CHECKPOINT="${CHECKPOINT:-latest}"
TASKS="${TASKS:-meat_off_grill}"
SPLIT="${SPLIT:-train}"
MAX_EPISODES="${MAX_EPISODES:-1}"
MAX_EPISODES_PER_TASK="${MAX_EPISODES_PER_TASK:-}"
EXECUTE_HORIZON="${EXECUTE_HORIZON:-3}"
EXECUTE_MASK_KEY="${EXECUTE_MASK_KEY:-action_mask}"
SAMPLE_STEPS="${SAMPLE_STEPS:-20}"
GPU="${GPU:-0,1}"
DEVICE="${DEVICE:-cuda}"
ARM_MODE="${ARM_MODE:-planning}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
DISPLAY="${DISPLAY:-:142}"
CONTINUE_AFTER_INVALID="${CONTINUE_AFTER_INVALID:-1}"
SAVE_STEP_LOGS="${SAVE_STEP_LOGS:-1}"
RECORD_VIDEO="${RECORD_VIDEO:-1}"
RECORD_VIDEO_HEADLESS="${RECORD_VIDEO_HEADLESS:-1}"
RECORD_VIEW="${RECORD_VIEW:-front left_shoulder right_shoulder}"
WRITE_EVERY="${WRITE_EVERY:-1}"
INCLUDE_REPLAN_PLAN_STEPS="${INCLUDE_REPLAN_PLAN_STEPS:-0}"

WAN_PYTHON="${WAN_PYTHON:-/raid/home/than/miniforge3/envs/flux-kontext/bin/python}"
WAN_BASE_MODEL="${WAN_BASE_MODEL:-/raid/home/than/zhiyuan/finetrainers/pretrained_models/Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers}"
WAN_LORA_DIR="${WAN_LORA_DIR:-/raid/home/than/zhiyuan/corl2026/Rlbench_contact_LoRA}"
WAN_BLOCK_INDEX="${WAN_BLOCK_INDEX:-20}"
WAN_NUM_INFERENCE_STEPS="${WAN_NUM_INFERENCE_STEPS:-1}"
WAN_GUIDANCE_SCALE="${WAN_GUIDANCE_SCALE:-1.0}"
WAN_LORA_SCALE="${WAN_LORA_SCALE:-1.0}"
WAN_DTYPE="${WAN_DTYPE:-bf16}"
WAN_SAVE_DTYPE="${WAN_SAVE_DTYPE:-fp16}"
WAN_DEVICE_MAP="${WAN_DEVICE_MAP:-balanced}"
WAN_PROMPT_FIELD="${WAN_PROMPT_FIELD:-description}"

export COPPELIASIM_ROOT="${COPPELIASIM_ROOT:-/raid/home/than/CoppeliaSim}"
export LD_LIBRARY_PATH="${COPPELIASIM_ROOT}:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="${QT_QPA_PLATFORM_PLUGIN_PATH:-${COPPELIASIM_ROOT}}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
export PYTHONPATH="/raid/home/than/.local/lib/python3.10/site-packages:/raid/home/than/miniforge3/envs/vla-dinov2/lib/python3.10/site-packages:/raid/home/than/zhiyuan/RLBench:/raid/home/than/zhiyuan/PyRep:/raid/home/than/LIBERO:${PYTHONPATH:-}"

mkdir -p "${OUT_DIR}/logs"

if ! DISPLAY="${DISPLAY}" xdpyinfo >/dev/null 2>&1; then
  Xvfb "${DISPLAY}" -screen 0 1280x1024x24 -nolisten tcp > "${OUT_DIR}/logs/xvfb_${DISPLAY#:}.log" 2>&1 &
  XVFB_PID="$!"
  sleep 1
  if ! DISPLAY="${DISPLAY}" xdpyinfo >/dev/null 2>&1; then
    echo "Failed to start Xvfb on DISPLAY=${DISPLAY}" >&2
    exit 1
  fi
  trap 'kill "${XVFB_PID}" >/dev/null 2>&1 || true' EXIT
fi

task_args=()
for task in ${TASKS}; do
  task_args+=(--task "${task}")
done

limit_args=()
if [[ -n "${MAX_EPISODES}" ]]; then
  limit_args+=(--max-episodes "${MAX_EPISODES}")
fi
if [[ -n "${MAX_EPISODES_PER_TASK}" ]]; then
  limit_args+=(--max-episodes-per-task "${MAX_EPISODES_PER_TASK}")
fi

extra_args=()
if [[ "${CONTINUE_AFTER_INVALID}" == "1" ]]; then
  extra_args+=(--continue-after-invalid)
fi
if [[ "${SAVE_STEP_LOGS}" == "1" ]]; then
  extra_args+=(--save-step-logs)
fi
if [[ "${RECORD_VIDEO}" == "1" ]]; then
  extra_args+=(--record-video)
  if [[ "${RECORD_VIDEO_HEADLESS}" == "1" ]]; then
    extra_args+=(--record-video-headless)
  fi
  for view in ${RECORD_VIEW}; do
    extra_args+=(--record-view "${view}")
  done
fi
if [[ "${INCLUDE_REPLAN_PLAN_STEPS}" == "1" ]]; then
  extra_args+=(--include-replan-plan-steps)
fi

provider_args=(
  --provider-arg "python=${WAN_PYTHON}"
  --provider-arg "base_model=${WAN_BASE_MODEL}"
  --provider-arg "lora_dir=${WAN_LORA_DIR}"
  --provider-arg "block_index=${WAN_BLOCK_INDEX}"
  --provider-arg "num_inference_steps=${WAN_NUM_INFERENCE_STEPS}"
  --provider-arg "guidance_scale=${WAN_GUIDANCE_SCALE}"
  --provider-arg "lora_scale=${WAN_LORA_SCALE}"
  --provider-arg "dtype=${WAN_DTYPE}"
  --provider-arg "save_dtype=${WAN_SAVE_DTYPE}"
  --provider-arg "device_map=${WAN_DEVICE_MAP}"
  --provider-arg "prompt_field=${WAN_PROMPT_FIELD}"
)

CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 DISPLAY="${DISPLAY}" \
python "${REPO_ROOT}/eval/full_task_video_model_rollout.py" \
  --policy-dir "${POLICY_DIR}" \
  --checkpoint "${CHECKPOINT}" \
  --action-dir "${ACTION_DIR}" \
  --feature-dir "${FEATURE_DIR}" \
  --out-dir "${OUT_DIR}" \
  --split "${SPLIT}" \
  "${task_args[@]}" \
  "${limit_args[@]}" \
  --execute-horizon "${EXECUTE_HORIZON}" \
  --execute-mask-key "${EXECUTE_MASK_KEY}" \
  --sample-steps "${SAMPLE_STEPS}" \
  --device "${DEVICE}" \
  --arm-mode "${ARM_MODE}" \
  --arm-absolute-mode \
  --delta-execution-mode relative \
  --image-size "${IMAGE_SIZE}" \
  --video-latent-provider "${REPO_ROOT}/eval/wan_online_video_latent_provider.py" \
  "${provider_args[@]}" \
  --write-every "${WRITE_EVERY}" \
  "${extra_args[@]}"
