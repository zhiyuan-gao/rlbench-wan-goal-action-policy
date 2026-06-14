# RLBench Selected10 Wan-Latent Action Policy

这个 repo 放的是 selected10 的 Wan hidden-token 动作模型代码，包括数据构造、Wan hidden-token cache 导出、action diffusion policy 训练和 RLBench online eval 脚本。

这份主目录 README 是权威说明，包含数据格式、路径配置、训练参数和完整运行流程。`hpc_10task_selected10_20260612/README.md` 只保留从 HPC 入口目录启动实验的速查说明；如果两边需要同步，以本文件为准。

HPC 上假定已经有：

- selected10 数据集
- train100 / val25 / test25 manifest
- Wan FLF base model
- RLBench 视频 LoRA checkpoint
- 可运行的 RLBench / PyRep / CoppeliaSim

动作模型训练需要的 action/text/proprio cache 和 Wan hidden-token cache 都在 HPC 上重新生成。

## 代码结构

```text
data/       构造 action cache、text cache、proprio cache、Wan hidden cache
src/        diffusion action policy 训练和推理代码
eval/       RLBench online rollout 和 Wan online hidden-token provider
scripts/    单任务和公共实验脚本
docs/       旧实验说明和接口文档
hpc_10task_selected10_20260612/
            10-task HPC 实验入口脚本和配置模板
```

10-task 实验主要从这个目录启动：

```text
hpc_10task_selected10_20260612
```

但它会调用 repo 根目录下的 `data/`、`src/`、`eval/` 和 `scripts/`，所以上传或 clone 时需要保留整个 repo。

## 当前主实验

第一轮 10-task 建议先跑主方法 `main`，完成训练后先做 val25 online eval。确认结果正常，再启动其它三个版本。

候选方法如下：

1. `main`
   - `view-router + full-remaining target / adaptive-exec`
   - 训练时预测当前状态到 event end 的完整 remaining action chunk
   - eval 时只执行 adaptive prefix

2. `replan`
   - `view-router + replan/adaptive`
   - 训练和 eval 都只使用 adaptive chunk

3. `full_event`
   - `view-router + no-replan full-event`
   - event 内不在中间 waypoint 重新规划

4. `generic_vpp`
   - `Generic VPP-style adapter + full-remaining target / adaptive-exec`
   - action protocol 和 `main` 相同，只替换 video adapter

默认设置：

```text
Wan block        block13
action format    absolute7
action horizon   H=3
proprio          ee_rotvec + gripper_open
video tokens     Wan hidden tokens
adapter output   [B, 256, 512]
```

动作格式是：

```text
[abs_x, abs_y, abs_z, rotvec_x, rotvec_y, rotvec_z, gripper_open]
```

状态 / proprio 是：

```text
[ee_x, ee_y, ee_z, rotvec_x, rotvec_y, rotvec_z, gripper_open]
```

## 路径配置

HPC 上的实际路径都通过 `configs/config.sh` 指定。训练和评估脚本会读取数据集、manifest、Wan base model、Wan LoRA checkpoint，并在 `RUN_ROOT` 下生成 action/text/proprio cache、Wan hidden-token cache、checkpoint 和 eval 结果。

主入口配置模板在：

```text
hpc_10task_selected10_20260612/configs/config.example.sh
```

复制成 `configs/config.sh` 后，至少要确认下面这些路径。

### 必须按 HPC 修改的路径

```bash
REPO_ROOT=/path/to/rlbench-wan-goal-action-policy
CONDA_INIT=/path/to/conda.sh
VLA_CONDA_ENV=vla-dinov2
```

`REPO_ROOT` 必须指向本 repo 根目录，也就是包含 `data/`、`src/`、`eval/`、`scripts/` 的目录。`CONDA_INIT` 是 HPC 上能初始化 conda 的脚本，`VLA_CONDA_ENV` 是 action-policy / RLBench 环境名。

```bash
RAW_ROOT=/path/to/selected1500_dataset
MANIFEST=${RAW_ROOT}/manifests/selected10_event_fullinfo_train100_val25_test25_from_train450_stratified_20260606.jsonl
```

`RAW_ROOT` 是 selected10 数据集根目录。`MANIFEST` 要指向 train100 / val25 / test25 manifest。当前默认 manifest 里每个任务是 `100 train + 25 val + 25 test`。

selected10 raw data 有两种提供方式。

方式 A，推荐：提供一个已经打包好的 `selected1500_dataset` 根目录：

```text
${RAW_ROOT}/local200/rgb3_keyframes_intervals
${RAW_ROOT}/local200/nonimage_metadata
${RAW_ROOT}/remote400/rgb3_keyframes_intervals
${RAW_ROOT}/remote400/nonimage_metadata
${RAW_ROOT}/manifests/selected10_event_fullinfo_train100_val25_test25_from_train450_stratified_20260606.jsonl
```

这种情况下只需要设置 `RAW_ROOT` 和 `MANIFEST`。代码会根据 manifest 里的 `source_bundle` / `source_dataset_id` 自动在 `local200` 或 `remote400` 下找 RGB 和 low-dim。

方式 B：如果 HPC 上仍然是 200-demo 和 400-demo 的原始根目录分开存放，就显式设置四个 raw roots：

```bash
RGB_ROOT_200=/path/to/rlbench_rgb3_keyframes_intervals_local200_20260510
RGB_ROOT_400=/path/to/rlbench_rgb3_keyframes_intervals_400demo
LOWDIM_ROOT_200=/path/to/rlbench_local200_nonimage_metadata_20260516
LOWDIM_ROOT_400=/path/to/rlbench_nonimage_metadata_400demo
```

这四个变量对应 pi0.5 baseline 里的 raw data 类型：

```text
RGB_ROOT_*:
  {task}/variation*/episodes/episode*/front_rgb/*.png
  {task}/variation*/episodes/episode*/left_shoulder_rgb/*.png
  {task}/variation*/episodes/episode*/right_shoulder_rgb/*.png

LOWDIM_ROOT_*:
  {task}/variation*/episodes/episode*/low_dim_obs.pkl
```

如果同时设置了 `RAW_ROOT` 和这四个显式 root，显式 root 优先；`RAW_ROOT` 仍然用于定位 manifest 或作为 fallback。

```bash
RUN_ROOT=/path/to/outputs/selected10_wan_block13_10task
TRAIN_BASE=${RUN_ROOT}/train100
EVAL_BASE=${RUN_ROOT}/train100_val25_test25
```

`RUN_ROOT` 要放在 HPC 的大容量高速盘或 scratch 上。10-task Wan raw hidden cache 可能是数百 GB，不建议放小 home 目录。

```bash
WAN_PYTHON=/path/to/wan_env/bin/python
WAN_BASE_MODEL=/path/to/Wan2.1-FLF2V-14B-720P-diffusers
WAN_LORA_DIR=/path/to/Rlbench_contact_LoRA
```

`WAN_PYTHON` 是 Wan / diffusers 环境里的 Python。`WAN_BASE_MODEL` 是 Wan FLF base model cache。`WAN_LORA_DIR` 是 RLBench 视频模型 LoRA checkpoint。

```bash
COPPELIASIM_ROOT=/path/to/CoppeliaSim
PYTHONPATH=/path/to/RLBench:/path/to/PyRep:${PYTHONPATH:-}
```

online eval 会启动 RLBench / PyRep / CoppeliaSim。如果 RLBench 和 PyRep 已经安装进 `VLA_CONDA_ENV`，`PYTHONPATH` 可以不用额外设置；如果是源码安装，就在 `config.sh` 里把 RLBench / PyRep 源码路径加进去。`COPPELIASIM_ROOT` 必须指向 HPC 上可用的 CoppeliaSim。

### HPC 上需要确认的训练参数

第一轮建议保持这些默认值：

```bash
GPU=0,1,2,3,4,5,6,7
NUM_GPUS=8
BATCH_SIZE=8
MAX_STEPS=100000
SAVE_EVERY=20000
NUM_WORKERS=8
PREFETCH_FACTOR=2
PERSISTENT_WORKERS=1
PIN_MEMORY=1
WAN_BLOCK_INDEX=13
ACTION_FORMAT=absolute7
PROPRIO_MODE=ee_rotvec
ACTION_HORIZON=3
EXECUTE_HORIZON=3
VIDEO_ADAPTER_TOKENS=256
```

这些值的含义和调整方式：

- `BATCH_SIZE=8` 是每张 GPU 的 batch size。8 张 GPU 时 global batch 是 64，和本机 2 张 A40 单任务实验的 global batch 一致。  
  如果 OOM，把 `BATCH_SIZE` 降到 4；如果显存明显空闲，并且训练速度主要受模型计算限制，可以再试 12 或 16，但第一轮不建议先改。

- `MAX_STEPS=100000` 是 10-task 第一轮主方法的折中训练长度。  
  如果主方法 val25 结果正常，再继续到 `200000`，会更接近“每个任务 20k step”的单任务训练量。

- `NUM_WORKERS=8` 在 8 卡 DDP 下是每个 rank 8 个 workers，总共 64 个 DataLoader workers。  
  如果出现 worker killed、RAM 压力、共享文件系统卡住，先改成 `NUM_WORKERS=4`；还不稳就改成 2。  
  如果 GPU 利用率低、CPU 和本地盘都很空，再试 12。

- `PREFETCH_FACTOR=2` 表示每个 worker 预取 2 个 batch。  
  一般保持 2。内存压力大时改成 1；不建议盲目调大，因为 Wan latent batch 很大，调大会增加 RAM 和 pinned memory 压力。

- `PERSISTENT_WORKERS=1` 和 `PIN_MEMORY=1` 对 GPU 训练通常更快。  
  如果 DataLoader 退出不干净或 worker 反复报错，可以临时把 `PERSISTENT_WORKERS=0`。

- `WAN_EXPORT_GPU=0,1` 和 `EVAL_GPU=0,1` 控制 Wan cache export / online eval 使用哪些 GPU。  
  Wan 14B 通常需要多卡 `device_map=balanced`。如果 export/eval OOM，把它改成更多 GPU，例如 `0,1,2,3`；如果 HPC 单卡显存足够，也可以只给一张卡，但第一轮建议保持 2 张。

- `EVAL_CHECKPOINTS="20000 40000 60000 80000 100000 latest"` 会让 val25 评估 6 个 checkpoint。  
  如果 10-task online eval 太慢，可以先改成 `"60000 100000 latest"`，确认趋势后再补其它 checkpoint。

不要随意改这些方法参数，除非是在做明确 ablation：

```bash
WAN_BLOCK_INDEX=13
ACTION_FORMAT=absolute7
PROPRIO_MODE=ee_rotvec
ACTION_HORIZON=3
EXECUTE_HORIZON=3
VIDEO_ADAPTER_TOKENS=256
VIDEO_ADAPTER_LAYERS=2
VIDEO_ADAPTER_HEADS=8
```

它们对应当前单任务实验里暂定的主设置。改这些会让结果和已有实验不直接可比。

## 环境依赖

建议准备两个 conda 环境，一个给 action-policy/RLBench，一个给 Wan。

### 1. Action / RLBench 环境

这个环境用于：

- 构造 action/text/proprio cache
- 训练 action diffusion policy
- 跑 RLBench online eval

需要安装：

- Python 3.10 左右
- PyTorch / torchvision
- RLBench
- PyRep
- CoppeliaSim
- 本 repo 的 Python 依赖

Python 依赖见 `requirements.txt`：

```text
accelerate
einops
imageio
imageio-ffmpeg
numpy
open_clip_torch
opencv-python
pillow
safetensors
scipy
tqdm
transformers
```

示例安装：

```bash
conda create -n vla-dinov2 python=3.10
conda activate vla-dinov2

# 按 HPC CUDA 版本安装 torch/torchvision，例如：
# conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia

pip install -r requirements.txt
```

RLBench / PyRep / CoppeliaSim 通常需要按服务器环境单独安装，并保证 eval 时 `PYTHONPATH` 能找到 RLBench 和 PyRep。

### 2. Wan / Video Model 环境

这个环境用于：

- 离线导出 Wan hidden-token cache
- online eval 时从当前 RLBench 图像调用 Wan

需要安装：

- finetrainers / Wan 相关代码
- diffusers / transformers / accelerate
- PyTorch
- Wan FLF base model 需要的依赖
- 本项目里的 Wan LoRA 加载依赖

`WAN_PYTHON` 示例：

```text
/path/to/miniforge3/envs/flux-kontext/bin/python
```

在配置里通过 `WAN_PYTHON` 指向这个 Python。action 环境不需要直接 import Wan；Wan worker 会作为子进程由 `WAN_PYTHON` 启动。

## HPC 运行流程

进入 10-task 包：

```bash
cd /path/to/rlbench-wan-goal-action-policy/hpc_10task_selected10_20260612
```

复制配置：

```bash
cp configs/config.example.sh configs/config.sh
```

编辑 `configs/config.sh`。至少要改这些：

```bash
REPO_ROOT=/path/to/rlbench-wan-goal-action-policy
CONDA_INIT=/path/to/conda.sh
VLA_CONDA_ENV=vla-dinov2

RAW_ROOT=/path/to/selected1500_dataset
MANIFEST=${RAW_ROOT}/manifests/selected10_event_fullinfo_train100_val25_test25_from_train450_stratified_20260606.jsonl
RUN_ROOT=/path/to/output/selected10_wan_block13_10task

WAN_PYTHON=/path/to/wan_env/bin/python
WAN_BASE_MODEL=/path/to/Wan2.1-FLF2V-14B-720P-diffusers
WAN_LORA_DIR=/path/to/Rlbench_contact_LoRA

COPPELIASIM_ROOT=/path/to/CoppeliaSim

GPU=0,1,2,3,4,5,6,7
NUM_GPUS=8
BATCH_SIZE=8
```

如果是 8 张 A100，`BATCH_SIZE=8` 会得到 global batch 64，和我们单任务实验的 global batch 对齐。`MAX_STEPS=100000` 是第一轮 10-task 的折中设置；如果想更接近每个任务 20k step 的训练量，可以改成 `200000`。

### 1. 构造 action/text/proprio cache

```bash
bash scripts/00_prepare_action_text_caches.sh configs/config.sh
```

这一步会在 `RUN_ROOT` 下生成：

```text
train100/
train100_val25_test25/
```

里面包括 action cache、text cache、proprio cache。数据来自 HPC 上的 `RAW_ROOT`、`MANIFEST`，以及可选的 `RGB_ROOT_200/400`、`LOWDIM_ROOT_200/400` 显式 raw roots。

### 2. 导出 Wan hidden-token cache

```bash
bash scripts/01_export_wan_hidden_cache.sh configs/config.sh
```

这一步会用 Wan base model + LoRA，对训练 rows 导出 block13 hidden tokens。默认输出类似：

```text
${RUN_ROOT}/train100/wan_raw_hidden_block13_event_start_ordinary_replan
```

10-task raw Wan hidden cache 可能达到数百 GB，请把 `RUN_ROOT` 放在 HPC 的大容量高速盘上。

### 3. Smoke test

正式训练前先确认主方法能启动：

```bash
bash scripts/02_smoke_train_methods.sh configs/config.sh
```

它只跑几步，用来检查路径、cache、adapter 配置和 DDP 启动。如果主方法训练和 val eval 都正常，再检查其它三个版本：

```bash
METHODS="replan full_event generic_vpp" bash scripts/02_smoke_train_methods.sh configs/config.sh
```

### 4. 正式训练

```bash
bash scripts/03_train_methods_sequence.sh configs/config.sh
```

默认只训练：

```text
main
```

确认 `main` 的训练和 val25 eval 正常之后，再启动其它三个版本：

```bash
METHODS="replan full_event generic_vpp" bash scripts/03_train_methods_sequence.sh configs/config.sh
```

### 5. Val25 选择 checkpoint

```bash
bash scripts/04_eval_val_checkpoints.sh configs/config.sh
```

默认会评估：

```text
20000 40000 60000 80000 100000 latest
```

默认只评估 `main`。每个 checkpoint 跑 selected10 的 val25，也就是 `10 * 25 = 250` episodes。

其它三个版本训练完成后再评估：

```bash
METHODS="replan full_event generic_vpp" bash scripts/04_eval_val_checkpoints.sh configs/config.sh
```

### 6. Test25 最终评估

先根据 val25 选择最好的方法和 checkpoint，然后只跑一次 test25：

```bash
METHOD=main CKPT=60000 bash scripts/05_eval_test_best.sh configs/config.sh
```

如果选择 latest：

```bash
METHOD=main CKPT=latest bash scripts/05_eval_test_best.sh configs/config.sh
```

不要用 test25 反过来选 checkpoint。

## 常见输出

所有实验输出都在 `RUN_ROOT` 下：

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

其中：

- `train100/`：训练 cache 和 Wan hidden cache
- `train100_val25_test25/`：eval 查 episode/text/action metadata 用的 cache
- `runs/<method...>/policy_video/`：action policy checkpoints
- `runs/<method...>/eval_*`：online rollout 结果

## 注意事项

- `configs/config.sh` 不建议提交，因为里面通常有本机/HPC 私有路径。
- Wan cache export 和 RLBench eval 都比较耗时，正式跑之前一定先 smoke test。
- 10-task eval 会启动 RLBench/CoppeliaSim，请确认 `DISPLAY`、CoppeliaSim 路径、RLBench/PyRep 版本在 HPC 上可用。
- 如果只想复现实验流程，优先使用 `hpc_10task_selected10_20260612` 下的脚本，不要从旧的单任务脚本开始改。
