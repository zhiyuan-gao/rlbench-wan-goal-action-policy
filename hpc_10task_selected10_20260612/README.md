# RLBench Selected10 Wan-Latent 10-Task HPC 实验包

这个文件夹用于在 HPC 上跑 selected10 的 10-task 动作模型实验。它不是完整复制一份 action-policy repo，而是复用现有 repo 里的核心代码：

- `data/`：构造 action/text/proprio cache，导出 Wan hidden tokens
- `src/`：训练 diffusion action policy
- `eval/`：在线 RLBench + Wan hidden-token rollout
- `scripts/eval_selected10_wan_vpp_online.sh` 等公共脚本

因此上传到 GitHub 时，建议把这个文件夹和 `rlbench_wan_vpp_action_policy_20260603` 代码一起上传，或者让 `config.sh` 里的 `REPO_ROOT` 指向已经 clone 好的 action-policy repo。

## 要跑的方法

建议先跑主方法 `main`，训练后立刻做 val25 online eval。确认结果正常之后，再跑其它三个版本。这样如果路径、cache、action format 或 rollout 逻辑还有问题，不会一次浪费四组训练时间。

候选方法如下：

1. **主方法：`main`**
   - `view-router + full-remaining target / adaptive-exec`
   - 训练时预测当前状态到 event end 的完整 remaining action chunk
   - rollout 时只执行 adaptive prefix，也就是 `execute_mask`

2. **protocol ablation：`replan`**
   - `view-router + replan/adaptive`
   - 训练和 rollout 都只使用 adaptive chunk

3. **protocol ablation：`full_event`**
   - `view-router + no-replan full-event`
   - 训练 cache 仍使用 event start、ordinary point 和 replan waypoint rows；每个 row 的 target 是当前点到 event end 的 remaining chunk
   - rollout 时不在 event 内中间 waypoint 重新决策，只在 event start 执行动作 chunk

4. **adapter baseline：`generic_vpp`**
   - `Generic VPP-style adapter + full-remaining target / adaptive-exec`
   - action protocol 和主方法相同，只把 video adapter 从 `view_router` 换成 VPP-style generic VideoFormer

这些版本的比较关系是：

- `main` vs `replan`：看 full-remaining target 是否优于只学 adaptive chunk。
- `main` vs `full_event`：看 event 内 adaptive execution 是否必要。
- `main` vs `generic_vpp`：看 view-router adapter 是否优于普通 VPP-style adapter。

## 前提假设

HPC 上需要已经准备好：

- selected10 数据集，格式和这台服务器上的 `selected1500_dataset` 类似。
- selected10 manifest，包含 train100 / val25 / test25。
- Wan FLF base model cache。
- RLBench 视频 LoRA checkpoint。
- RLBench / PyRep / CoppeliaSim 可用。
- 两个 Python/conda 环境：
  - action-policy / RLBench 环境，例如 `vla-dinov2`
  - Wan / diffusers 环境，例如 `flux-kontext`

这套脚本默认动作格式是 `absolute7`，也就是 `[abs_xyz_world, abs_rotvec_world, gripper_open]`。action horizon 是 `H=3`，Wan hidden block 默认是 `block13`。online eval 时，`absolute7` 的 rotvec 会在 rollout 代码里转换成 quaternion，然后作为 RLBench absolute pose action 执行。

## 配置路径

先复制配置模板：

```bash
cd /path/to/rlbench_wan_vpp_action_policy_20260603/hpc_10task_selected10_20260612
cp configs/config.example.sh configs/config.sh
```

然后编辑：

```bash
vim configs/config.sh
```

至少需要修改这些路径：

- `REPO_ROOT`：action-policy repo 根目录
- `CONDA_INIT`：HPC 上的 conda 初始化脚本
- `VLA_CONDA_ENV`：动作模型/RLBench 环境
- `RAW_ROOT`：selected10 数据集根目录
- `MANIFEST`：train100/val25/test25 manifest
- `RGB_ROOT_200` / `RGB_ROOT_400`：可选，如果 200-demo 和 400-demo RGB 根目录没有打包进 `RAW_ROOT`
- `LOWDIM_ROOT_200` / `LOWDIM_ROOT_400`：可选，如果 200-demo 和 400-demo low-dim metadata 根目录没有打包进 `RAW_ROOT`
- `RUN_ROOT`：所有 cache、checkpoint、eval 输出目录
- `WAN_PYTHON`：Wan 环境里的 Python
- `WAN_BASE_MODEL`：Wan FLF base model
- `WAN_LORA_DIR`：训练好的 RLBench Wan LoRA

selected10 数据可以按两种方式提供。

推荐方式是一个打包好的 `selected1500_dataset`：

```text
${RAW_ROOT}/local200/rgb3_keyframes_intervals
${RAW_ROOT}/local200/nonimage_metadata
${RAW_ROOT}/remote400/rgb3_keyframes_intervals
${RAW_ROOT}/remote400/nonimage_metadata
${RAW_ROOT}/manifests/selected10_event_fullinfo_train100_val25_test25_from_train450_stratified_20260606.jsonl
```

这种情况下只需要设置：

```bash
RAW_ROOT=/path/to/selected1500_dataset
MANIFEST=${RAW_ROOT}/manifests/selected10_event_fullinfo_train100_val25_test25_from_train450_stratified_20260606.jsonl
```

如果 HPC 上仍然保留 pi0.5 baseline 那种 200-demo / 400-demo 原始根目录，就显式设置：

```bash
RGB_ROOT_200=/path/to/rgb_root_200
RGB_ROOT_400=/path/to/rgb_root_400
LOWDIM_ROOT_200=/path/to/lowdim_root_200
LOWDIM_ROOT_400=/path/to/lowdim_root_400
```

其中 RGB root 应该包含：

```text
{task}/variation*/episodes/episode*/front_rgb/*.png
{task}/variation*/episodes/episode*/left_shoulder_rgb/*.png
{task}/variation*/episodes/episode*/right_shoulder_rgb/*.png
```

low-dim root 应该包含：

```text
{task}/variation*/episodes/episode*/low_dim_obs.pkl
```

如果显式 root 非空，cache 构造脚本会优先用它们；否则默认从 `RAW_ROOT/local200/...` 和 `RAW_ROOT/remote400/...` 推断。

如果 HPC 是 8 张 A100，默认配置是：

```bash
GPU="0,1,2,3,4,5,6,7"
NUM_GPUS="8"
BATCH_SIZE="8"
```

这会让 global batch 保持为 64，和我们在 2 张 A40 上单任务实验的 global batch 一致。默认 `MAX_STEPS=100000` 是一个折中起点；如果想更接近“每个任务 20k step”的训练量，可以把 `MAX_STEPS` 调到 `200000`。

## 运行流程

下面所有命令都从这个文件夹执行。

### 1. 构造 action/text/proprio cache

```bash
bash scripts/00_prepare_action_text_caches.sh configs/config.sh
```

它会生成两套 cache：

- `TRAIN_BASE`：每个任务 100 条 train demo，用于训练。
- `EVAL_BASE`：train100 + val25 + test25，用于 online eval 找到对应 episode/text/action metadata。

每套里会有三种 action cache：

- `action_cache_event_ordinary_absolute7_h3_n16`
- `action_cache_adaptive_absolute7_h3_n16`
- `action_cache_full_remaining_adaptive_exec_absolute7_h3_n16`

### 2. 导出 Wan hidden-token cache

```bash
bash scripts/01_export_wan_hidden_cache.sh configs/config.sh
```

这一步会对 `TRAIN_BASE/action_cache_event_ordinary...` 里的训练 rows 导出 Wan transformer `block13` hidden tokens。后续 action model 训练共用这份 Wan cache。

默认输出：

```text
${TRAIN_BASE}/wan_raw_hidden_block13_event_start_ordinary_replan
```

注意：10-task raw hidden cache 可能很大，数量级可能是数百 GB。请把 `RUN_ROOT` 放在 HPC 的大容量高速盘上，而不是很小的 home 目录。

### 3. Smoke test

正式训练前先跑主方法 smoke test：

```bash
bash scripts/02_smoke_train_methods.sh configs/config.sh
```

它会跑 5 step，确认 action cache、Wan cache、text cache、adapter 配置都能正常读入。主方法训练和 val eval 都正常之后，再检查其它三个版本：

```bash
METHODS="replan full_event generic_vpp" bash scripts/02_smoke_train_methods.sh configs/config.sh
```

### 4. 正式训练主方法

```bash
bash scripts/03_train_methods_sequence.sh configs/config.sh
```

默认只训练：

```text
main
```

主方法 val25 online eval 正常之后，再启动其它三个版本：

```bash
METHODS="replan full_event generic_vpp" bash scripts/03_train_methods_sequence.sh configs/config.sh
```

每个 run 会保存到：

```text
${RUN_ROOT}/runs/<method_name>_b<BATCH_SIZE>x<NUM_GPUS>_steps<MAX_STEPS>
```

### 5. 跑 val25 选择 checkpoint

训练完成后跑：

```bash
bash scripts/04_eval_val_checkpoints.sh configs/config.sh
```

默认会对 `EVAL_CHECKPOINTS` 里的 checkpoint 跑 `main` 的 val25。配置模板里默认：

```bash
EVAL_CHECKPOINTS="20000 40000 60000 80000 100000 latest"
```

10-task eval 会使用：

```bash
MAX_EPISODES_PER_TASK=25
```

也就是总共 `10 * 25 = 250` episodes。eval 结束后会自动调用：

```bash
tools/collect_eval_results.py
```

汇总各方法、各 checkpoint 的成功率。

其它三个版本训练完成后，再单独评估：

```bash
METHODS="replan full_event generic_vpp" bash scripts/04_eval_val_checkpoints.sh configs/config.sh
```

### 6. 用 val 最好的 checkpoint 跑 test25

手动选择 val 最好的方法和 checkpoint，然后跑 test。例子：

```bash
METHOD=main CKPT=60000 bash scripts/05_eval_test_best.sh configs/config.sh
```

如果要跑 latest：

```bash
METHOD=main CKPT=latest bash scripts/05_eval_test_best.sh configs/config.sh
```

不要用 test 结果反过来选择 checkpoint。test25 应该只在 val 选好之后跑。

## 方法名速查

脚本里的 `METHODS` / `METHOD` 可以使用：

```text
main          view-router + full-remaining/adaptive-exec
replan        view-router + replan/adaptive
full_event    view-router + no-replan full-event
generic_vpp   Generic VPP-style adapter + full-remaining/adaptive-exec
```

## 常见调整

如果想跑指定方法：

```bash
METHODS="generic_vpp" bash scripts/03_train_methods_sequence.sh configs/config.sh
```

如果想减少 eval 时间：

```bash
EVAL_CHECKPOINTS="40000 80000 latest" bash scripts/04_eval_val_checkpoints.sh configs/config.sh
```

如果想打开视频录制：

```bash
RECORD_VIDEO=1 bash scripts/04_eval_val_checkpoints.sh configs/config.sh
```

默认 `RECORD_VIDEO=0`，因为 10-task 全量 eval 的视频文件会很多。

## 结果解读建议

第一轮主要看：

1. `main` 是否稳定优于 `replan`。
2. `main` 是否优于或至少不弱于 `full_event`。
3. `main` 是否优于 `generic_vpp`。

如果 `full_event` 在 10-task 上特别强，可以再补跑：

```text
Generic VPP-style adapter + no-replan full-event
```

但第一轮不要一开始把版本铺得太开。先跑 `main`，确认 main 的训练曲线和 val25 online eval 正常，再顺序补其它版本。
