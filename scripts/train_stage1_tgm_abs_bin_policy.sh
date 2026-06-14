#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC_DIR="${REPO_ROOT}/src"
source "${REPO_ROOT}/ACTIVATE_CORL_ACTION.sh"

DATA_ROOT="${DATA_ROOT:-/raid/home/than/vla_tgm_abs_bins_phase1_3tasks100_current_patch_20260525}"
ACTION_ROOT="${ACTION_ROOT:-${DATA_ROOT}/action_cache_tgm_abs_bins_replay2_n10}"
RUN_ROOT="${RUN_ROOT:-${DATA_ROOT}/runs/stage1_tgm_abs_bin_policy}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
OUT_DIR="${OUT_DIR:-${RUN_ROOT}/policy_discrete}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/train.log}"
PID_PATH="${PID_PATH:-${LOG_DIR}/train.pid}"
TMUX_SESSION="${TMUX_SESSION:-stage1_tgm_abs_bin_policy}"

GPU="${GPU:-0,1}"
NUM_GPUS="${NUM_GPUS:-2}"
DETACH="${DETACH:-0}"
MAX_STEPS="${MAX_STEPS:-80000}"
BATCH_SIZE="${BATCH_SIZE:-24}"
NUM_WORKERS="${NUM_WORKERS:-4}"
EVAL_EVERY="${EVAL_EVERY:-0}"
SAVE_EVERY="${SAVE_EVERY:-5000}"
LOG_EVERY="${LOG_EVERY:-100}"
LR="${LR:-1e-4}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
D_MODEL="${D_MODEL:-512}"
COND_LAYERS="${COND_LAYERS:-4}"
ACTION_LAYERS="${ACTION_LAYERS:-8}"
NHEAD="${NHEAD:-8}"
MAX_COND_TOKENS="${MAX_COND_TOKENS:-1024}"
PROPRIO_MODE="${PROPRIO_MODE:-ee_rotvec}"
TRAIN_REPLAY_SAMPLING="${TRAIN_REPLAY_SAMPLING:-paired}"
MAX_VAL_EPISODES_PER_TASK="${MAX_VAL_EPISODES_PER_TASK:-5}"
XYZ_LOSS_WEIGHT="${XYZ_LOSS_WEIGHT:-1.0}"
ROT_LOSS_WEIGHT="${ROT_LOSS_WEIGHT:-1.0}"
GRIPPER_LOSS_WEIGHT="${GRIPPER_LOSS_WEIGHT:-0.2}"

KEY_ACTION_DIR="${KEY_ACTION_DIR:-${ACTION_ROOT}/key_replay}"
KEY_FEATURE_DIR="${KEY_FEATURE_DIR:-${DATA_ROOT}/key_replay_text_cache}"
KEY_LATENT_DIR="${KEY_LATENT_DIR:-${DATA_ROOT}/key_replay_current_patch_latents}"
ORDINARY_ACTION_DIR="${ORDINARY_ACTION_DIR:-${ACTION_ROOT}/ordinary_replay}"
ORDINARY_FEATURE_DIR="${ORDINARY_FEATURE_DIR:-${DATA_ROOT}/ordinary_replay_text_cache}"
ORDINARY_LATENT_DIR="${ORDINARY_LATENT_DIR:-${DATA_ROOT}/ordinary_replay_current_patch_latents}"

mkdir -p "${LOG_DIR}" "${OUT_DIR}"

if [[ "${DETACH}" == "1" && -f "${PID_PATH}" ]]; then
  old_pid="$(cat "${PID_PATH}")"
  if [[ "${old_pid}" =~ ^[0-9]+$ ]] && kill -0 "${old_pid}" >/dev/null 2>&1; then
    echo "Training already appears to be running: pid=${old_pid}"
    exit 0
  fi
fi

launch_cmd=(
  python "${SRC_DIR}/train_stage1_tgm_abs_bin_policy.py"
    --replay "key_replay,${KEY_ACTION_DIR},${KEY_FEATURE_DIR},${KEY_LATENT_DIR}"
    --replay "ordinary_replay,${ORDINARY_ACTION_DIR},${ORDINARY_FEATURE_DIR},${ORDINARY_LATENT_DIR}"
    --out-dir "${OUT_DIR}"
    --device cuda
    --batch-size "${BATCH_SIZE}"
    --num-workers "${NUM_WORKERS}"
    --max-steps "${MAX_STEPS}"
    --lr "${LR}"
    --warmup-steps "${WARMUP_STEPS}"
    --d-model "${D_MODEL}"
    --nhead "${NHEAD}"
    --cond-layers "${COND_LAYERS}"
    --action-layers "${ACTION_LAYERS}"
    --max-cond-tokens "${MAX_COND_TOKENS}"
    --proprio-mode "${PROPRIO_MODE}"
    --train-replay-sampling "${TRAIN_REPLAY_SAMPLING}"
    --max-val-episodes-per-task "${MAX_VAL_EPISODES_PER_TASK}"
    --xyz-loss-weight "${XYZ_LOSS_WEIGHT}"
    --rot-loss-weight "${ROT_LOSS_WEIGHT}"
    --gripper-loss-weight "${GRIPPER_LOSS_WEIGHT}"
    --action-horizon 1
    --execute-horizon 1
    --log-every "${LOG_EVERY}"
    --eval-every "${EVAL_EVERY}"
    --save-every "${SAVE_EVERY}"
    --amp
    --amp-dtype bfloat16
)

echo "RUN_ROOT=${RUN_ROOT}"
echo "OUT_DIR=${OUT_DIR}"
echo "LOG_PATH=${LOG_PATH}"
echo "GPU=${GPU}"
echo "NUM_GPUS=${NUM_GPUS}"
echo "MAX_STEPS=${MAX_STEPS} BATCH_SIZE=${BATCH_SIZE} D_MODEL=${D_MODEL}"
echo "TRAIN_REPLAY_SAMPLING=${TRAIN_REPLAY_SAMPLING}"
echo "MAX_VAL_EPISODES_PER_TASK=${MAX_VAL_EPISODES_PER_TASK}"

if [[ "${NUM_GPUS}" -gt 1 ]]; then
  launch_cmd=(torchrun --standalone --nproc_per_node "${NUM_GPUS}" "${SRC_DIR}/train_stage1_tgm_abs_bin_policy.py" "${launch_cmd[@]:2}")
fi

if [[ "${DETACH}" == "1" ]]; then
  if tmux has-session -t "${TMUX_SESSION}" >/dev/null 2>&1; then
    echo "tmux session already exists: ${TMUX_SESSION}"
    exit 0
  fi
  tmux new-session -d -s "${TMUX_SESSION}" \
    "cd '${REPO_ROOT}' && env DATA_ROOT='${DATA_ROOT}' ACTION_ROOT='${ACTION_ROOT}' RUN_ROOT='${RUN_ROOT}' LOG_DIR='${LOG_DIR}' OUT_DIR='${OUT_DIR}' LOG_PATH='${LOG_PATH}' PID_PATH='${PID_PATH}' GPU='${GPU}' NUM_GPUS='${NUM_GPUS}' DETACH=0 MAX_STEPS='${MAX_STEPS}' BATCH_SIZE='${BATCH_SIZE}' NUM_WORKERS='${NUM_WORKERS}' EVAL_EVERY='${EVAL_EVERY}' SAVE_EVERY='${SAVE_EVERY}' LOG_EVERY='${LOG_EVERY}' LR='${LR}' WARMUP_STEPS='${WARMUP_STEPS}' D_MODEL='${D_MODEL}' COND_LAYERS='${COND_LAYERS}' ACTION_LAYERS='${ACTION_LAYERS}' NHEAD='${NHEAD}' MAX_COND_TOKENS='${MAX_COND_TOKENS}' PROPRIO_MODE='${PROPRIO_MODE}' TRAIN_REPLAY_SAMPLING='${TRAIN_REPLAY_SAMPLING}' MAX_VAL_EPISODES_PER_TASK='${MAX_VAL_EPISODES_PER_TASK}' XYZ_LOSS_WEIGHT='${XYZ_LOSS_WEIGHT}' ROT_LOSS_WEIGHT='${ROT_LOSS_WEIGHT}' GRIPPER_LOSS_WEIGHT='${GRIPPER_LOSS_WEIGHT}' KEY_ACTION_DIR='${KEY_ACTION_DIR}' KEY_FEATURE_DIR='${KEY_FEATURE_DIR}' KEY_LATENT_DIR='${KEY_LATENT_DIR}' ORDINARY_ACTION_DIR='${ORDINARY_ACTION_DIR}' ORDINARY_FEATURE_DIR='${ORDINARY_FEATURE_DIR}' ORDINARY_LATENT_DIR='${ORDINARY_LATENT_DIR}' bash '${BASH_SOURCE[0]}'"
  tmux list-panes -t "${TMUX_SESSION}" -F "#{pane_pid}" > "${PID_PATH}"
  echo "Launched tmux training session=${TMUX_SESSION} pane_pid=$(cat "${PID_PATH}")"
else
  CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 "${launch_cmd[@]}" 2>&1 | tee "${LOG_PATH}"
fi
