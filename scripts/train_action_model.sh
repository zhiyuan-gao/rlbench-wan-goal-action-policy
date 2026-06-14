#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC_DIR="${REPO_ROOT}/src"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

STAMP="${1:-20260516_xattn150k}"
RUN_ROOT="${RUN_ROOT:-${PWD}/runs/stage15_action_runs_${STAMP}}"
LOG_DIR="${RUN_ROOT}/logs"
ACTION_DIR="${ACTION_DIR:-}"
FEATURE_DIR="${FEATURE_DIR:-}"

MAX_STEPS="${MAX_STEPS:-150000}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-4}"
EVAL_EVERY="${EVAL_EVERY:-5000}"
SAVE_EVERY="${SAVE_EVERY:-10000}"
LOG_EVERY="${LOG_EVERY:-100}"
D_MODEL="${D_MODEL:-512}"
COND_LAYERS="${COND_LAYERS:-4}"
ACTION_LAYERS="${ACTION_LAYERS:-8}"
NHEAD="${NHEAD:-8}"
PROPRIO_MODE="${PROPRIO_MODE:-ee_rotvec}"
VIDEO_LATENT_DIR="${VIDEO_LATENT_DIR:-}"
GPU="${GPU:-0}"
NUM_GPUS="${NUM_GPUS:-1}"
MAX_COND_TOKENS="${MAX_COND_TOKENS:-64}"
ACTION_HORIZON="${ACTION_HORIZON:-16}"
EXECUTE_HORIZON="${EXECUTE_HORIZON:-8}"
VIDEO_HORIZON="${VIDEO_HORIZON:-15}"
HEAD_TYPE="${HEAD_TYPE:-regression}"
TASK_SAMPLING="${TASK_SAMPLING:-row_uniform}"
GRIPPER_LOSS_WEIGHT="${GRIPPER_LOSS_WEIGHT:-0.2}"
VIDEO_ADAPTER="${VIDEO_ADAPTER:-identity}"
VIDEO_ADAPTER_TOKENS="${VIDEO_ADAPTER_TOKENS:-256}"
VIDEO_ADAPTER_LAYERS="${VIDEO_ADAPTER_LAYERS:-2}"
VIDEO_ADAPTER_HEADS="${VIDEO_ADAPTER_HEADS:-${NHEAD}}"
VIDEO_ADAPTER_FF_MULT="${VIDEO_ADAPTER_FF_MULT:-4}"
VIDEO_ADAPTER_FRAMES="${VIDEO_ADAPTER_FRAMES:-6}"
VIDEO_ADAPTER_VPP_TEMPORAL="${VIDEO_ADAPTER_VPP_TEMPORAL:-1}"
VIDEO_ADAPTER_COND_RANK="${VIDEO_ADAPTER_COND_RANK:-8}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-}"
INIT_STRICT="${INIT_STRICT:-0}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-1}"
PERSISTENT_WORKERS="${PERSISTENT_WORKERS:-1}"
PIN_MEMORY="${PIN_MEMORY:-1}"
LATENT_CPU_DTYPE="${LATENT_CPU_DTYPE:-auto}"
LATENT_GPU_DTYPE="${LATENT_GPU_DTYPE:-amp}"
if [[ -z "${ACTION_DIR}" ]]; then
  echo "ACTION_DIR is required" >&2
  exit 1
fi
if [[ -z "${FEATURE_DIR}" ]]; then
  echo "FEATURE_DIR is required" >&2
  exit 1
fi
if [[ -z "${VIDEO_LATENT_DIR}" ]]; then
  echo "VIDEO_LATENT_DIR is required" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}"

log() {
  echo "[$(date)] $*" | tee -a "${LOG_DIR}/stage15_pipeline.log"
}

variant_has_live_process() {
  local variant="$1"
  pgrep -f "train_stage15_action_diffusion.py.*--variant ${variant}.*${RUN_ROOT}" >/dev/null 2>&1
}

train_variant() {
  local variant="$1"
  local gpu="$2"
  local out_dir="${RUN_ROOT}/policy_${variant}"
  local log_path="${LOG_DIR}/train_${variant}.log"
  local -a input_args
  TRAIN_PID=""

  input_args=(
    --action-horizon "${ACTION_HORIZON}"
    --execute-horizon "${EXECUTE_HORIZON}"
    --video-horizon "${VIDEO_HORIZON}"
  )

  if [[ -f "${out_dir}/last.pt" ]]; then
    log "Skipping train variant=${variant}; last.pt already exists"
    return 0
  fi
  if variant_has_live_process "${variant}"; then
    log "Skipping launch for variant=${variant}; process already running"
    return 0
  fi

  mkdir -p "${out_dir}"
  log "Launching Stage 1.5 train variant=${variant} video_latent + task_text + ${PROPRIO_MODE} on physical GPU ${gpu}"
  local -a launch_cmd
	  local -a vpp_temporal_arg
	  local -a init_args
	  local -a persistent_workers_arg
  local -a pin_memory_arg
  if [[ "${NUM_GPUS}" -gt 1 ]]; then
    launch_cmd=(torchrun --standalone --nproc_per_node "${NUM_GPUS}" "${SRC_DIR}/train_stage15_action_diffusion.py")
  else
    launch_cmd=(python "${SRC_DIR}/train_stage15_action_diffusion.py")
  fi
	  if [[ "${VIDEO_ADAPTER_VPP_TEMPORAL}" == "1" || "${VIDEO_ADAPTER_VPP_TEMPORAL}" == "true" || "${VIDEO_ADAPTER_VPP_TEMPORAL}" == "TRUE" ]]; then
	    vpp_temporal_arg=(--video-adapter-vpp-temporal)
	  else
	    vpp_temporal_arg=(--no-video-adapter-vpp-temporal)
	  fi
	  init_args=()
	  if [[ -n "${INIT_CHECKPOINT}" ]]; then
	    init_args=(--init-checkpoint "${INIT_CHECKPOINT}")
	    if [[ "${INIT_STRICT}" == "1" || "${INIT_STRICT}" == "true" || "${INIT_STRICT}" == "TRUE" ]]; then
	      init_args+=(--init-strict)
	    else
	      init_args+=(--no-init-strict)
	    fi
	  fi
  if [[ "${PERSISTENT_WORKERS}" == "1" || "${PERSISTENT_WORKERS}" == "true" || "${PERSISTENT_WORKERS}" == "TRUE" ]]; then
    persistent_workers_arg=(--persistent-workers)
  else
    persistent_workers_arg=(--no-persistent-workers)
  fi
  if [[ "${PIN_MEMORY}" == "1" || "${PIN_MEMORY}" == "true" || "${PIN_MEMORY}" == "TRUE" ]]; then
    pin_memory_arg=(--pin-memory)
  else
    pin_memory_arg=(--no-pin-memory)
  fi
  CUDA_VISIBLE_DEVICES="${gpu}" PYTHONUNBUFFERED=1 \
    "${launch_cmd[@]}" \
      --action-dir "${ACTION_DIR}" \
      --feature-dir "${FEATURE_DIR}" \
      --out-dir "${out_dir}" \
      --variant "${variant}" \
      --device cuda \
      --batch-size "${BATCH_SIZE}" \
      --num-workers "${NUM_WORKERS}" \
      --max-steps "${MAX_STEPS}" \
      --lr 1e-4 \
      --warmup-steps 2000 \
      --min-lr-ratio 0.1 \
      --weight-decay 1e-4 \
      --diffusion-steps 100 \
      --head-type "${HEAD_TYPE}" \
      --task-sampling "${TASK_SAMPLING}" \
      --gripper-loss-weight "${GRIPPER_LOSS_WEIGHT}" \
      --d-model "${D_MODEL}" \
      --nhead "${NHEAD}" \
      --cond-layers "${COND_LAYERS}" \
      --action-layers "${ACTION_LAYERS}" \
      --dropout 0.1 \
      --proprio-mode "${PROPRIO_MODE}" \
      --video-latent-dir "${VIDEO_LATENT_DIR}" \
      --latent-cpu-dtype "${LATENT_CPU_DTYPE}" \
      --latent-gpu-dtype "${LATENT_GPU_DTYPE}" \
      --video-adapter "${VIDEO_ADAPTER}" \
      --video-adapter-tokens "${VIDEO_ADAPTER_TOKENS}" \
      --video-adapter-layers "${VIDEO_ADAPTER_LAYERS}" \
      --video-adapter-heads "${VIDEO_ADAPTER_HEADS}" \
	      --video-adapter-ff-mult "${VIDEO_ADAPTER_FF_MULT}" \
	      --video-adapter-frames "${VIDEO_ADAPTER_FRAMES}" \
	      --video-adapter-cond-rank "${VIDEO_ADAPTER_COND_RANK}" \
	      "${vpp_temporal_arg[@]}" \
	      "${init_args[@]}" \
	      --max-cond-tokens "${MAX_COND_TOKENS}" \
      "${input_args[@]}" \
      --log-every "${LOG_EVERY}" \
      --eval-every "${EVAL_EVERY}" \
      --save-every "${SAVE_EVERY}" \
      --prefetch-factor "${PREFETCH_FACTOR}" \
      "${persistent_workers_arg[@]}" \
      "${pin_memory_arg[@]}" \
      --amp \
      --amp-dtype bfloat16 \
      > "${log_path}" 2>&1 &
  TRAIN_PID="$!"
  log "variant=${variant} pid=${TRAIN_PID}"
}

wait_for_pid() {
  local name="$1"
  local pid="$2"
  if [[ "${pid}" =~ ^[0-9]+$ ]]; then
    wait "${pid}"
    log "Finished ${name}"
  fi
}

log "Stage 1.5 pipeline start"
log "RUN_ROOT=${RUN_ROOT}"
log "ACTION_DIR=${ACTION_DIR}"
log "FEATURE_DIR=${FEATURE_DIR}"
log "MAX_STEPS=${MAX_STEPS} BATCH_SIZE=${BATCH_SIZE} D_MODEL=${D_MODEL} ACTION_LAYERS=${ACTION_LAYERS} PROPRIO_MODE=${PROPRIO_MODE}"
log "H_A=${ACTION_HORIZON} H_E=${EXECUTE_HORIZON} H_V=${VIDEO_HORIZON} HEAD_TYPE=${HEAD_TYPE} TASK_SAMPLING=${TASK_SAMPLING}"
log "VIDEO_LATENT_DIR=${VIDEO_LATENT_DIR} MAX_COND_TOKENS=${MAX_COND_TOKENS} NUM_GPUS=${NUM_GPUS}"
log "VIDEO_ADAPTER=${VIDEO_ADAPTER} VIDEO_ADAPTER_TOKENS=${VIDEO_ADAPTER_TOKENS} VIDEO_ADAPTER_LAYERS=${VIDEO_ADAPTER_LAYERS} VIDEO_ADAPTER_HEADS=${VIDEO_ADAPTER_HEADS}"
log "VIDEO_ADAPTER_FRAMES=${VIDEO_ADAPTER_FRAMES} VIDEO_ADAPTER_VPP_TEMPORAL=${VIDEO_ADAPTER_VPP_TEMPORAL} VIDEO_ADAPTER_COND_RANK=${VIDEO_ADAPTER_COND_RANK}"
log "INIT_CHECKPOINT=${INIT_CHECKPOINT:-<none>} INIT_STRICT=${INIT_STRICT}"
log "NUM_WORKERS=${NUM_WORKERS} PREFETCH_FACTOR=${PREFETCH_FACTOR} PERSISTENT_WORKERS=${PERSISTENT_WORKERS} PIN_MEMORY=${PIN_MEMORY}"
log "LATENT_CPU_DTYPE=${LATENT_CPU_DTYPE} LATENT_GPU_DTYPE=${LATENT_GPU_DTYPE}"

TRAIN_PID=""
train_variant video "${GPU}"
video_pid="${TRAIN_PID}"

wait_for_pid video "${video_pid}"

log "Stage 1.5 video-latent training finished"
