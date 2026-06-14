# Selected10 10-Task HPC Quickstart

这个目录是 10-task HPC 实验入口。完整、权威说明在 repo 主目录的 `README.md`，包括数据格式、环境依赖、路径配置、训练参数含义和调参建议。本文件只保留从这个目录启动实验时最常用的命令，避免和主 README 维护两份不同说明。

所有命令默认从本目录执行：

```bash
cd /path/to/rlbench-wan-goal-action-policy/hpc_10task_selected10_20260612
```

## 配置

先复制配置模板：

```bash
cp configs/config.example.sh configs/config.sh
```

然后编辑 `configs/config.sh`。至少确认这些路径：

```bash
REPO_ROOT=/path/to/rlbench-wan-goal-action-policy
CONDA_INIT=/path/to/conda.sh
VLA_CONDA_ENV=vla-dinov2

RAW_ROOT=/path/to/selected1500_dataset
MANIFEST=${RAW_ROOT}/manifests/selected10_event_fullinfo_train100_val25_test25_from_train450_stratified_20260606.jsonl

RUN_ROOT=/path/to/outputs/selected10_wan_block13_10task

WAN_PYTHON=/path/to/wan_env/bin/python
WAN_BASE_MODEL=/path/to/Wan2.1-FLF2V-14B-720P-diffusers
WAN_LORA_DIR=/path/to/Rlbench_contact_LoRA

COPPELIASIM_ROOT=/path/to/CoppeliaSim
```

如果 selected10 数据已经打包成 `selected1500_dataset`，只需要设置 `RAW_ROOT` 和 `MANIFEST`。默认期待结构是：

```text
${RAW_ROOT}/local200/rgb3_keyframes_intervals
${RAW_ROOT}/local200/nonimage_metadata
${RAW_ROOT}/remote400/rgb3_keyframes_intervals
${RAW_ROOT}/remote400/nonimage_metadata
${RAW_ROOT}/manifests/selected10_event_fullinfo_train100_val25_test25_from_train450_stratified_20260606.jsonl
```

如果 HPC 上仍然是 200-demo 和 400-demo 原始数据分开存放，就在 `configs/config.sh` 里显式设置：

```bash
RGB_ROOT_200=/path/to/rgb_root_200
RGB_ROOT_400=/path/to/rgb_root_400
LOWDIM_ROOT_200=/path/to/lowdim_root_200
LOWDIM_ROOT_400=/path/to/lowdim_root_400
```

这四个显式 root 非空时会优先使用。RGB root 应包含 `{task}/variation*/episodes/episode*/<view>_rgb/*.png`，low-dim root 应包含 `{task}/variation*/episodes/episode*/low_dim_obs.pkl`。

## 默认实验设置

第一轮建议只跑主方法 `main`：

```text
main        view-router + full-remaining target / adaptive-exec
```

默认核心参数：

```text
Wan block      block13
action format  absolute7 = [abs_xyz_world, abs_rotvec_world, gripper_open]
proprio        ee_rotvec + gripper_open
action horizon H=3
adapter output [B, 256, 512]
```

8 张 A100 的默认训练设置：

```bash
GPU="0,1,2,3,4,5,6,7"
NUM_GPUS="8"
BATCH_SIZE="8"
MAX_STEPS="100000"
SAVE_EVERY="20000"
NUM_WORKERS="8"
PREFETCH_FACTOR="2"
```

`BATCH_SIZE=8` 是每卡 batch size，8 卡时 global batch 是 64。若 OOM，先降到 4；若 DataLoader worker 或共享盘不稳定，先把 `NUM_WORKERS` 从 8 降到 4 或 2。更完整的参数解释见主目录 `README.md`。

## 运行流程

1. 构造 action/text/proprio cache：

```bash
bash scripts/00_prepare_action_text_caches.sh configs/config.sh
```

2. 导出 Wan hidden-token cache：

```bash
bash scripts/01_export_wan_hidden_cache.sh configs/config.sh
```

默认输出：

```text
${TRAIN_BASE}/wan_raw_hidden_block13_event_start_ordinary_replan
```

3. Smoke test 主方法：

```bash
bash scripts/02_smoke_train_methods.sh configs/config.sh
```

4. 正式训练主方法：

```bash
bash scripts/03_train_methods_sequence.sh configs/config.sh
```

5. 跑 val25 checkpoint eval：

```bash
bash scripts/04_eval_val_checkpoints.sh configs/config.sh
```

6. 选定 val 最好的 checkpoint 后跑 test25：

```bash
METHOD=main CKPT=60000 bash scripts/05_eval_test_best.sh configs/config.sh
```

## 其它版本

主方法训练和 val25 正常后，再按需补跑：

```text
replan       view-router + replan/adaptive
full_event   view-router + no-replan full-event
generic_vpp  Generic VPP-style adapter + full-remaining/adaptive-exec
```

例如：

```bash
METHODS="replan full_event generic_vpp" bash scripts/02_smoke_train_methods.sh configs/config.sh
METHODS="replan full_event generic_vpp" bash scripts/03_train_methods_sequence.sh configs/config.sh
METHODS="replan full_event generic_vpp" bash scripts/04_eval_val_checkpoints.sh configs/config.sh
```

不要用 test25 反过来选择 checkpoint；test25 只在 val25 选好方法和 checkpoint 后跑。

## 输出

输出都在 `RUN_ROOT` 下：

```text
RUN_ROOT/
  train100/
  train100_val25_test25/
  runs/
    <method_name>_b<BATCH_SIZE>x<NUM_GPUS>_steps<MAX_STEPS>/
      policy_video/
      eval_<tag>_<method>_ckpt<checkpoint>_val25per_task/
      eval_<tag>_<method>_ckpt<checkpoint>_test25per_task/
```

`configs/config.sh` 不应提交到 git；里面通常包含 HPC 私有路径。
