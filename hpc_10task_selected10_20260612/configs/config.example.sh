#!/usr/bin/env bash
# Copy this file to config.sh and edit paths before running on HPC.

set -euo pipefail

# Repository root containing data/, src/, eval/, scripts/.
export REPO_ROOT="/path/to/rlbench_wan_vpp_action_policy_20260603"

# Conda setup for the action-policy/RLBench side.
export CONDA_INIT="/path/to/conda.sh"
export VLA_CONDA_ENV="vla-dinov2"

# RLBench / CoppeliaSim setup for online eval.
# If RLBench and PyRep are installed in VLA_CONDA_ENV, PYTHONPATH may not need
# extra entries. Otherwise export their source paths here.
export COPPELIASIM_ROOT="/path/to/CoppeliaSim"
# export PYTHONPATH="/path/to/RLBench:/path/to/PyRep:${PYTHONPATH:-}"

# Selected10 dataset. The manifest should contain train100/val25/test25 rows.
export RAW_ROOT="/path/to/selected1500_dataset"
export MANIFEST="${RAW_ROOT}/manifests/selected10_event_fullinfo_train100_val25_test25_from_train450_stratified_20260606.jsonl"

# Selected10 raw data roots.
# Preferred: use one packaged selected1500 root with this layout:
#   ${RAW_ROOT}/local200/rgb3_keyframes_intervals
#   ${RAW_ROOT}/local200/nonimage_metadata
#   ${RAW_ROOT}/remote400/rgb3_keyframes_intervals
#   ${RAW_ROOT}/remote400/nonimage_metadata
#
# If the HPC keeps the original 200-demo and 400-demo roots separately, set the
# four variables below instead. They match the pi0.5 baseline raw data types.
export RGB_ROOT_200=""
export RGB_ROOT_400=""
export LOWDIM_ROOT_200=""
export LOWDIM_ROOT_400=""

# Output root for this 10-task experiment.
export RUN_ROOT="/path/to/outputs/selected10_wan_block13_10task"
export TRAIN_BASE="${RUN_ROOT}/train100"
export EVAL_BASE="${RUN_ROOT}/train100_val25_test25"

# Selected10 task list.
export TASKS_STR="meat_off_grill open_drawer push_buttons slide_block_to_target sweep_to_dustpan turn_tap stack_cups put_money_in_safe reach_and_drag stack_wine"

# Wan FLF video model environment and checkpoint.
export WAN_PYTHON="/path/to/miniforge3/envs/flux-kontext/bin/python"
export WAN_BASE_MODEL="/path/to/pretrained_models/Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers"
export WAN_LORA_DIR="/path/to/Rlbench_contact_LoRA"
export WAN_BLOCK_INDEX="13"
export WAN_DEVICE_MAP="balanced"
export WAN_DTYPE="bf16"
export WAN_SAVE_DTYPE="fp16"
export WAN_NUM_INFERENCE_STEPS="1"
export WAN_GUIDANCE_SCALE="1.0"
export WAN_LORA_SCALE="1.0"
export WAN_PROMPT_FIELD="description"

# GPU settings.
# For action training on 8xA100, this keeps global batch at 64, matching the
# 2xA40 single-task experiments that used BATCH_SIZE=32 per GPU.
export GPU="0,1,2,3,4,5,6,7"
export NUM_GPUS="8"
export BATCH_SIZE="8"

# Wan hidden cache export can use fewer GPUs if desired.
export WAN_EXPORT_GPU="0,1"

# Training schedule. 100k is a practical first 10-task run. If you want a closer
# per-task compute match to 20k single-task runs at global batch 64, try 200k.
export MAX_STEPS="100000"
export SAVE_EVERY="20000"
export LOG_EVERY="100"
export EVAL_EVERY="0"

# DataLoader / model settings.
export NUM_WORKERS="8"
export PREFETCH_FACTOR="2"
export PERSISTENT_WORKERS="1"
export PIN_MEMORY="1"
export ACTION_HORIZON="3"
export EXECUTE_HORIZON="3"
export VIDEO_HORIZON="15"
export EVENT_SAMPLE_EVERY_N="16"
export ACTION_FORMAT="absolute7"
export PROPRIO_MODE="ee_rotvec"
export MAX_COND_TOKENS="320"
export VIDEO_ADAPTER_TOKENS="256"
export VIDEO_ADAPTER_LAYERS="2"
export VIDEO_ADAPTER_HEADS="8"
export VIDEO_ADAPTER_FF_MULT="4"
export VIDEO_ADAPTER_FRAMES="6"
export VIDEO_ADAPTER_VPP_TEMPORAL="1"
export VIDEO_ADAPTER_COND_RANK="8"

# Text encoder for subtask/task text cache.
export TEXT_MODEL="ViT-B-32"
export TEXT_PRETRAINED="openai"
export TEXT_DEVICE="cuda"
export TEXT_DTYPE="float16"
export TEXT_DUMMY_DIM="0"

# Evaluation. Use per-task limits for 10-task eval.
export VAL_EPISODES_PER_TASK="25"
export TEST_EPISODES_PER_TASK="25"
export EVAL_CHECKPOINTS="20000 40000 60000 80000 100000 latest"
export EVAL_SAMPLE_STEPS="20"
export EVAL_GPU="0,1"
export DISPLAY=":142"

# Video recording during eval is expensive for 10 tasks. Turn it on only when
# inspecting failures.
export RECORD_VIDEO="0"
export RECORD_VIDEO_HEADLESS="1"
export RECORD_VIEW="front left_shoulder right_shoulder"
