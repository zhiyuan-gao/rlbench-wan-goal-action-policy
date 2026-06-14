# RLBench Action Model Experiment Log, 2026-05-26

This note records the action-model experiments discussed and run in the
current debugging thread. These experiments are preliminary sanity checks for
the later video-model integration, not final paper experiments.

## Current Working Assumptions

- The old cache-row replay style eval is not enough for judging a deployable
  RLBench policy.
- The relevant eval should be online policy-step rollout:
  reset to one demo, build input from live `obs`, call policy, convert output to
  an RLBench action, call `task_env.step(action)`, and stop on success,
  terminal, invalid action, or `max_policy_steps`.
- `max_policy_steps=25` is an upper bound. Episodes should stop early on
  success or terminal.
- `InvalidActionError` count is per attempted policy action, not per episode.
  With 75 episodes and 25 max steps, hundreds of invalid actions are possible.
- Offline val loss has been a poor model-selection signal for these policies.
  Online success rate is the more useful checkpoint/eval metric.

## Protocol Implemented During This Round

- Added/used online policy-step eval for Stage-1 discrete policies.
- Added/used online policy-step eval for the continuous keypoint baseline.
- Standardized image-size handling to 256 for the current dataset path.
- Disabled val-loss computation during long training by allowing
  `--eval-every <= 0`.
- Added current+goal latent cache support for the discrete eval path.
- Used Xvfb / `QT_QPA_PLATFORM=xcb` for RLBench eval, because offscreen Qt
  caused CoppeliaSim OpenGL failures.

## Earlier Waypoint Regression / Visual Token Ablation

Directory:

```text
/raid/home/than/vla_lift3d_waypoint_regression_3tasks100_visual_token_ablation_augN10_20260524
```

Tasks:

```text
open_drawer, slide_block_to_target, stack_blocks
```

Setup:

- Continuous waypoint regression.
- Online policy-step eval with max 25 policy steps.
- Val eval was 5 episodes per task.
- Variants compared DINOv2 visual token forms.

Results:

| Variant | Overall | open_drawer | slide_block_to_target | stack_blocks | Invalid |
| --- | ---: | ---: | ---: | ---: | ---: |
| `current_patch_only` | 0/15 = 0.0% | 0/5 | 0/5 | 0/5 | 9 |
| `current_patch_future_pooled` | 1/15 = 6.7% | 0/5 | 1/5 | 0/5 | 5 |
| `pooled_all` | 0/15 = 0.0% | 0/5 | 0/5 | 0/5 | 13 |

Interpretation:

- This older continuous waypoint setup was not a reliable baseline.
- Adding oracle future pooled tokens helped only slightly in this old protocol.
- The failure here motivated moving toward a more RLBench-compatible
  Bridge/TGM-style absolute waypoint protocol.

## Stage-1 Discrete Abs-Bin, First 3-Task Run

Directory:

```text
/raid/home/than/vla_tgm_abs_bins_phase1_3tasks100_current_patch_20260525
```

Tasks:

```text
open_drawer, slide_block_to_target, stack_blocks
```

Setup:

- Current multi-view RGB DINOv2 patch tokens.
- Discrete absolute waypoint action.
- `xyz_bins=100`, `rot_bins=72`.
- Max training steps: 80000.
- Earlier eval initially used mixed/incomplete availability, then rerun with
  image size 256.

Latest 256 online eval:

| Overall | open_drawer | slide_block_to_target | stack_blocks | Invalid |
| ---: | ---: | ---: | ---: | ---: |
| 5/31 = 16.1% | 5/12 = 41.7% | 0/6 = 0.0% | 0/13 = 0.0% | 1 |

Interpretation:

- The model could learn some open_drawer behavior.
- `stack_blocks` was not a good early sanity-check task.
- This pushed us toward screening tasks by GT-bin-center rollout first.

## Clean 3-Task Discrete Run With Push Buttons

Directory:

```text
/raid/home/than/vla_tgm_abs_bins_clean3tasks100val25_current_patch_20260525
```

Tasks:

```text
open_drawer, push_buttons, slide_block_to_target
```

Setup:

- 100 train demos/task.
- 25 held-out val episodes/task.
- Current multi-view RGB DINOv2 patch tokens.
- Key replay + ordinary replay.
- Discrete absolute waypoint action.
- `xyz_bins=100`, `rot_bins=72`.
- Max training steps: 80000.
- Training still computed val loss in this run.

Online val results:

| Checkpoint | Overall | open_drawer | push_buttons | slide_block_to_target | Invalid |
| --- | ---: | ---: | ---: | ---: | ---: |
| `latest.pt` | 14/75 = 18.7% | 10/25 = 40.0% | 0/25 = 0.0% | 4/25 = 16.0% | 5 |
| `best.pt` by val loss | 1/75 = 1.3% | 1/25 = 4.0% | 0/25 = 0.0% | 0/25 = 0.0% | 0 |

Additional train-split probe:

| Probe | Result |
| --- | ---: |
| `latest.pt`, push_buttons train probe | 0/3 = 0.0% |

Interpretation:

- `best.pt` selected by val loss was not useful for online success.
- `push_buttons` was especially misleading: the policy could show low training
  loss but still fail RLBench rollout.
- This motivated GT-bin-center diagnostics and task replacement.

## GT-Bin-Center Diagnostics

These are not trained policies. They replay GT actions after replacing GT xyz
with bin centers, to test whether a bin setting is physically capable of
solving the task under RLBench planning.

### Open Drawer / Slide Block

Directory:

```text
/raid/home/than/vla_tgm_abs_bins_clean3tasks100val25_current_patch_20260525/runs/stage1_tgm_abs_bin_policy_2gpu/eval_gt_xyz_bin_center_open_slide_val25_bins100_256
```

| xyz bins | Overall | open_drawer | slide_block_to_target | Invalid |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 47/50 = 94.0% | 22/25 = 88.0% | 25/25 = 100.0% | 0 |
| 256 | 47/50 = 94.0% | 22/25 = 88.0% | 25/25 = 100.0% | 0 |

Interpretation:

- For open_drawer and slide_block_to_target, 100-bin quantization is already
  physically sufficient in GT-bin-center rollout.
- If learned slide_block performance is poor, the issue is not simply that
  100-bin GT centers cannot solve the task.

### Push Buttons

Directory:

```text
/raid/home/than/vla_tgm_abs_bins_clean3tasks100val25_current_patch_20260525/runs/stage1_tgm_abs_bin_policy_2gpu/eval_gt_xyz_bin_center_push_val25_bins224_256
```

| xyz bins | Overall | push_buttons | Invalid |
| ---: | ---: | ---: | ---: |
| 224 | 6/25 = 24.0% | 6/25 = 24.0% | 0 |
| 256 | 25/25 = 100.0% | 25/25 = 100.0% | 0 |

Interpretation:

- Push_buttons is very sensitive to xyz quantization/contact precision.
- It was removed from the immediate 100-bin policy sanity checks.
- A later push_buttons experiment should use a finer xyz representation,
  probably 256 bins or a residual/refinement head.

### Candidate Task Screening With 100 Bins

Directory:

```text
/raid/home/than/vla_stage1_candidate_screen_xyz100_20260525/gt_xyz_bin_center_rollout
```

GT 100-bin rollout over 12 candidate tasks:

| Task | Success |
| --- | ---: |
| close_jar | 0/5 = 0.0% |
| light_bulb_in | 2/5 = 40.0% |
| meat_off_grill | 5/5 = 100.0% |
| open_drawer | 4/5 = 80.0% |
| place_cups | 2/5 = 40.0% |
| put_item_in_drawer | 1/5 = 20.0% |
| put_money_in_safe | 5/5 = 100.0% |
| slide_block_to_target | 5/5 = 100.0% |
| stack_blocks | 4/5 = 80.0% |
| stack_cups | 5/5 = 100.0% |
| sweep_to_dustpan | 5/5 = 100.0% |
| turn_tap | 5/5 = 100.0% |

Overall:

```text
43/60 = 71.7%
```

Interpretation:

- `open_drawer`, `slide_block_to_target`, and `turn_tap` were selected for the
  next clean comparison.
- These are not all equally easy for learned policies, but GT 100-bin centers
  are at least capable of solving them.

## Formal 3-Experiment Comparison

Run root:

```text
/raid/home/than/vla_open_slide_turn_three_experiments_20260525/full_20260525_154834
```

Tasks:

```text
open_drawer, slide_block_to_target, turn_tap
```

Common eval:

- 25 held-out val episodes/task.
- Online policy-step rollout.
- `max_policy_steps=25`.
- `latest.pt` used for all three final evals.

### Exp1: Discrete Current-Only

Directories:

```text
policy: /raid/home/than/vla_open_slide_turn_three_experiments_20260525/full_20260525_154834/exp1_discrete_current_only/policy_discrete
eval:   /raid/home/than/vla_open_slide_turn_three_experiments_20260525/full_20260525_154834/eval_online_policy_step/exp1_discrete_current_only_val25_latest
```

Setup:

- Current multi-view RGB DINOv2 patch tokens.
- Views are encoded separately, not concatenated into one image.
- Discrete absolute waypoint.
- `xyz_bins=100`, `rot_bins=72`.
- Key replay + ordinary replay.
- Max training steps: 80000.
- `eval_every=0` during training.

Results:

| Overall | open_drawer | slide_block_to_target | turn_tap | Invalid |
| ---: | ---: | ---: | ---: | ---: |
| 30/75 = 40.0% | 8/25 = 32.0% | 3/25 = 12.0% | 19/25 = 76.0% | 208 |

Interpretation:

- This is the cleanest current baseline for the planned video-model policy.
- Turn_tap is the easiest of these three tasks.
- Slide_block remains poor even though GT 100-bin centers can solve it, so the
  problem is likely learned prediction/generalization/planning interaction,
  not just the GT 100-bin feasibility limit.

### Exp2: LIFT3D-Style Continuous Keypoint-Only

Directories:

```text
policy: /raid/home/than/vla_open_slide_turn_three_experiments_20260525/full_20260525_154834/exp2_lift3d_continuous_keypoint_only/policy_video
eval:   /raid/home/than/vla_open_slide_turn_three_experiments_20260525/full_20260525_154834/eval_online_policy_step/exp2_lift3d_continuous_keypoint_only_val25_latest
```

Setup:

- Current multi-view RGB DINOv2 patch tokens.
- Continuous 7D action target.
- Keypoint-only training rows.
- Horizon/chunk size effectively 1.
- Max requested training steps: 80000.
- Training reached a valid `latest.pt` at step 70000, then hit an NCCL
  watchdog timeout later. The step-70000 `latest.pt` was used for eval.

Results:

| Overall | open_drawer | slide_block_to_target | turn_tap | Invalid |
| ---: | ---: | ---: | ---: | ---: |
| 30/75 = 40.0% | 10/25 = 40.0% | 0/25 = 0.0% | 20/25 = 80.0% | 873 |

Interpretation:

- Overall success matched Exp1, mostly through open_drawer and turn_tap.
- It produced many more invalid actions than Exp1.
- Continuous keypoint regression did not help slide_block in this setting.

### Exp3: Discrete Current + GT Last-Frame Goal

Directories:

```text
policy: /raid/home/than/vla_open_slide_turn_three_experiments_20260525/full_20260525_154834/exp3_discrete_current_goal/policy_discrete
eval:   /raid/home/than/vla_open_slide_turn_three_experiments_20260525/full_20260525_154834/eval_online_policy_step/exp3_discrete_current_goal_val25_latest
```

Setup:

- Current multi-view RGB DINOv2 patch tokens.
- GT last-frame goal DINOv2 patch tokens.
- Discrete absolute waypoint.
- `xyz_bins=100`, `rot_bins=72`.
- Key replay + ordinary replay.
- Max training steps: 80000.
- `eval_every=0` during training.

Results:

| Overall | open_drawer | slide_block_to_target | turn_tap | Invalid |
| ---: | ---: | ---: | ---: | ---: |
| 18/75 = 24.0% | 6/25 = 24.0% | 1/25 = 4.0% | 11/25 = 44.0% | 0 |

Interpretation:

- Static terminal-goal image tokens hurt this baseline.
- This should not be read as evidence against the video-model route: the real
  method should provide residual process/future information, not just a final
  still image.
- The absence of invalid actions suggests the model is conservative/planner
  compatible, but less successful.

## Main Takeaways So Far

- The action/eval protocol is now much closer to RLBench policy-step rollout.
- Exp1 is the strongest discrete baseline to carry forward.
- Exp2 shows continuous actions are viable on easy tasks but unstable for
  planner compatibility.
- Exp3 shows that a static last-frame goal is not a good substitute for video.
- Slide_block_to_target is the key diagnostic task: GT 100-bin centers solve it,
  but learned policies do not.
- Push_buttons should not be used with coarse xyz bins as an early sanity task;
  it is contact-precision sensitive.
- `latest.pt` can be more meaningful than val-loss `best.pt`; future runs
  should prioritize online success over offline val loss.

## Planned Next Experiments

### Planned A: Current-Only Discrete With 256 xyz Bins

Status:

```text
completed, trained 2026-05-26 10:48-14:51 Europe/Berlin
```

Purpose:

- Test whether a finer xyz classification grid improves the clean discrete
  current-only baseline.
- Revisit `push_buttons`, because GT-bin-center diagnostics showed it is highly
  sensitive to xyz resolution.
- Skip `turn_tap` in this run because it is already strong enough in Exp1/Exp2
  and gives less diagnostic value.
- Compare primarily against the earlier 100-bin clean3 run, which used
  `open_drawer`, `push_buttons`, and `slide_block_to_target`.

Setup:

```text
tasks: open_drawer, slide_block_to_target, push_buttons
train: 100 demos/task
val:   25 held-out episodes/task
input: current multi-view RGB DINOv2 patch tokens
action: absolute xyz bin + discretized rotation + gripper
xyz_bins: 256
rot_bins: 72
replay: key replay + ordinary replay
eval: online policy-step rollout, 25 max policy steps
```

Run root:

```text
/raid/home/than/vla_tgm_abs_bins_open_slide_push_3tasks100val25_current_patch_xyz256_20260526
```

Training command/session:

```text
tmux session: stage1_open_slide_push_xyz256
policy dir:   /raid/home/than/vla_tgm_abs_bins_open_slide_push_3tasks100val25_current_patch_xyz256_20260526/runs/stage1_tgm_abs_bin_policy_2gpu/policy_discrete
train log:    /raid/home/than/vla_tgm_abs_bins_open_slide_push_3tasks100val25_current_patch_xyz256_20260526/runs/stage1_tgm_abs_bin_policy_2gpu/logs/train.log
run log:      /raid/home/than/vla_tgm_abs_bins_open_slide_push_3tasks100val25_current_patch_xyz256_20260526/logs/run_stage1_open_slide_push_xyz256.log
```

Initial sanity:

```text
action cache tasks: open_drawer, push_buttons, slide_block_to_target
key replay rows:    1119 total, 896 train, 223 val
ordinary rows:      2645 total, 2122 train, 523 val
xyz_bins:           256
rot resolution:     5 degrees
training:           2-GPU torchrun, max_steps=80000, batch_size=24
```

Eval:

```text
checkpoint: latest.pt at step 80000
eval mode:  online policy-step rollout
split:      val
episodes:   25/task
```

Serial all-task eval:

```text
out dir: /raid/home/than/vla_tgm_abs_bins_open_slide_push_3tasks100val25_current_patch_xyz256_20260526/runs/stage1_tgm_abs_bin_policy_2gpu/eval_online_val25_latest
```

| Overall | open_drawer | slide_block_to_target | push_buttons | Invalid |
| ---: | ---: | ---: | ---: | ---: |
| 8/75 = 10.7% | 7/25 = 28.0% | 0/25 = 0.0% | 1/25 = 4.0% | 51 |

Task-only cross-check evals:

```text
slide out dir: /raid/home/than/vla_tgm_abs_bins_open_slide_push_3tasks100val25_current_patch_xyz256_20260526/runs/stage1_tgm_abs_bin_policy_2gpu/eval_online_val25_latest_slide_block_to_target
push out dir:  /raid/home/than/vla_tgm_abs_bins_open_slide_push_3tasks100val25_current_patch_xyz256_20260526/runs/stage1_tgm_abs_bin_policy_2gpu/eval_online_val25_latest_push_buttons
```

| Eval | Result | Invalid |
| --- | ---: | ---: |
| slide_block_to_target only | 3/25 = 12.0% | 33 |
| push_buttons only | 0/25 = 0.0% | 0 |

Immediate interpretation:

- Increasing xyz bins from 100 to 256 did not improve the learned current-only
  policy.
- Open_drawer stayed roughly in the same range as the 100-bin Exp1
  `open_drawer` result, but slightly lower: 7/25 vs 8/25.
- Slide_block_to_target did not improve relative to the 100-bin Exp1 result.
  Serial eval got 0/25; task-only eval got 3/25, matching the old 100-bin Exp1
  slide result but not exceeding it.
- Push_buttons remained essentially unsolved, even though GT 256-bin-center
  rollout can solve push_buttons. Therefore the main failure is not only xyz
  quantization resolution; the policy is not predicting the right contact
  waypoint reliably from current RGB/proprio.
- The 256-way xyz heads may be harder to learn from the same 100 demos/task
  despite lower quantization error.

Expected value:

- Tests whether 256-bin training can recover push_buttons, where coarse/finer
  GT-bin-center rollouts differed sharply.
- Also checks whether open_drawer and slide_block_to_target remain stable under
  the harder 256-way xyz classification heads.
- Especially useful before deciding the action representation for the later
  video-model policy.

Important caveat:

- For open_drawer and slide_block_to_target, GT 100-bin centers already work.
  Therefore 256 bins may not fix slide_block by itself.
- More bins also make classification harder with the same amount of data.
- This run is not a direct apples-to-apples repeat of the formal
  open/slide/turn Exp1; it is an apples-to-apples comparison with the earlier
  open/push/slide 100-bin clean3 run.

### Planned B: Oracle Video-Style Future Tokens

Status:

```text
not yet run in the current discrete Exp1 protocol
```

Purpose:

- Test whether process/future visual information helps before plugging in a
  real video model.
- This is an oracle sanity check, not a deployable setting.

Preferred setup:

```text
tasks: open_drawer, slide_block_to_target, push_buttons
input: current multi-view DINOv2 patch tokens
extra condition: GT residual future DINOv2 pooled tokens
action: same as current-only discrete run, preferably with xyz_bins=256
eval: online policy-step rollout, 25 max policy steps
```

Reasoning:

- This isolates whether residual future/process information is useful.
- It is a better stand-in for the video-model route than Exp3's static
  last-frame goal.

### Planned C: Real Video-Model Integration

Status:

```text
not yet run
```

Intended direction:

- Use video-model hidden tokens generated from current observation toward a
  goal/anchor.
- Feed those tokens into the action policy adapter.
- Keep the action protocol close to the clean Exp1 family unless the 256-bin
  experiment strongly argues otherwise.

Open choice:

- Use `xyz_bins=100` if Exp1-256 does not improve or is harder to learn.
- Use `xyz_bins=256` if it improves online success without destabilizing
  training.

### Later Optional: Push Buttons With Finer Action Representation

Status:

```text
deferred
```

Reason:

- GT diagnostic showed strong sensitivity to xyz resolution.
- Push_buttons should be revisited only with 256 bins or an xyz residual /
  refinement representation.

## Files And Scripts Touched In This Round

Key scripts/modules:

```text
data/make_stage1_episode_manifest.py
data/build_stage1_replanning_action_cache.py
data/export_current_goal_latent_cache.py
src/train_stage1_tgm_abs_bin_policy.py
src/train_stage15_action_diffusion.py
eval/full_task_rollout_common.py
scripts/run_stage1_tgm_clean3tasks_current_patch.sh
scripts/run_lift3d_keypoint_only_continuous_baseline.sh
scripts/run_stage1_tgm_open_slide_turn_current_goal_patch.sh
scripts/prepare_open_slide_turn_three_experiments_data.sh
scripts/smoke_open_slide_turn_three_experiments.sh
scripts/run_open_slide_turn_three_experiments_sequential.sh
scripts/eval_open_slide_turn_three_experiments.sh
```

Most important run roots:

```text
/raid/home/than/vla_open_slide_turn_three_experiments_20260525/full_20260525_154834
/raid/home/than/vla_tgm_abs_bins_clean3tasks100val25_current_patch_20260525
/raid/home/than/vla_stage1_candidate_screen_xyz100_20260525
/raid/home/than/vla_lift3d_waypoint_regression_3tasks100_visual_token_ablation_augN10_20260524
```

## Future-Last Oracle Latent Runs

Date:

```text
2026-05-26
```

Purpose:

- Test whether oracle future/process visual latents help before connecting the
  real video model.
- Keep the Stage-1 action protocol fixed: absolute waypoint xyz bins,
  discrete rotation, gripper, key replay + ordinary replay, online rollout
  later.

Shared setup:

```text
future latent: (current_frame, episode_last_frame]
video horizon: H=15
current tokens: multi-view DINOv2 patch tokens
future tokens: multi-view DINOv2 pooled tokens
xyz_bins: 100
rot_bins: 72
max_steps: 80000
batch_size: 24
GPUs: 2
```

Scripts added:

```text
scripts/run_stage1_tgm_future_last_patch_pooled.sh
scripts/smoke_future_last_two_experiments.sh
scripts/run_future_last_two_experiments_sequential.sh
```

Smoke test:

```text
root: /raid/home/than/vla_future_last_two_experiments_20260526/smoke_20260526_193255
status: passed
```

Formal run:

```text
tmux session: future_last_two_exp_20260526_193709
root: /raid/home/than/vla_future_last_two_experiments_20260526/full_20260526_193709
log:  /raid/home/than/vla_future_last_two_experiments_20260526/logs/sequential_20260526_193709.log
status: finished at 2026-05-27 04:33:52 CEST
```

Experiment 1:

```text
tasks: open_drawer, slide_block_to_target, turn_tap
train: 100 episodes/task
val: 25 held-out episodes/task
```

Experiment 2:

```text
tasks: open_drawer, slide_block_to_target, push_buttons
open/slide train: 100 episodes/task
open/slide val: 25 held-out episodes/task
push_buttons variations: variation0-23
push_buttons train: 72 episodes = 24 variations * 3
push_buttons val: 24 episodes = 24 variations * 1
```

Eval:

```text
tmux session: future_last_eval_20260527_055620
eval root: /raid/home/than/vla_future_last_two_experiments_20260526/full_20260526_193709/eval_online_policy_step_20260527_055620
log:       /raid/home/than/vla_future_last_two_experiments_20260526/logs/eval_20260527_055620.log
checkpoint: latest.pt
split: val
max episodes/task: 25
status: finished
```

Eval results:

```text
Exp1 future-last open/slide/turn:
overall: 29/75 = 38.7%
open_drawer: 8/25 = 32.0%, invalid=36
slide_block_to_target: 3/25 = 12.0%, invalid=0
turn_tap: 18/25 = 72.0%, invalid=0

Exp2 future-last open/slide/push-restricted:
overall: 7/74 = 9.5%
open_drawer: 4/25 = 16.0%, invalid=0
slide_block_to_target: 3/25 = 12.0%, invalid=25
push_buttons restricted: 0/24 = 0.0%, invalid=0
```

## Recording Push Buttons Failure MP4s

Date: 2026-05-27

Goal: record a few failed trained-policy `push_buttons` rollouts for visual
inspection. These are policy rollouts only, not GT/oracle action rollouts.

Important CoppeliaSim/OpenGL note:

- Do not use normal UI recording on this server. Launching CoppeliaSim with
  `headless=False` caused a signal-11 crash inside OpenGL initialization.
- `QT_QPA_PLATFORM=offscreen` also crashed in the OpenGL3 renderer.
- Working setup was: Xvfb + `QT_QPA_PLATFORM=xcb` + keep RLBench headless while
  writing observation RGB frames to mp4.
- A `--record-video-headless` flag was added for this. It keeps
  `Environment(..., headless=True)` even when `--record-video` is set.

Code touched:

```text
eval/full_task_rollout_common.py
eval/stage1_tgm_abs_bin_online_rollout.py
```

Command pattern:

```bash
cd /raid/home/than/zhiyuan/corl2026/vla_train_eval_scripts_v2/video-model-policy
source ACTIVATE_CORL_ACTION.sh

export COPPELIASIM_ROOT=/raid/home/than/CoppeliaSim
export LD_LIBRARY_PATH="${COPPELIASIM_ROOT}:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="${COPPELIASIM_ROOT}"
export PYTHONPATH="/raid/home/than/.local/lib/python3.10/site-packages:/raid/home/than/miniforge3/envs/vla-dinov2/lib/python3.10/site-packages:/raid/home/than/zhiyuan/RLBench:/raid/home/than/zhiyuan/PyRep:/raid/home/than/LIBERO:${PYTHONPATH:-}"
export QT_QPA_PLATFORM=xcb

Xvfb :130 -screen 0 1280x1024x24 -nolisten tcp >/tmp/codex_xvfb_push_fail_headless_130.log 2>&1 &
export DISPLAY=:130

OUT_DIR=/raid/home/than/vla_tgm_abs_bins_open_slide_push_3tasks100val25_current_patch_xyz256_20260526/runs/stage1_tgm_abs_bin_policy_2gpu/failure_videos_push_xyz256_latest_xvfb_headless_20260527

CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
python eval/stage1_tgm_abs_bin_online_rollout.py \
  --policy-dir /raid/home/than/vla_tgm_abs_bins_open_slide_push_3tasks100val25_current_patch_xyz256_20260526/runs/stage1_tgm_abs_bin_policy_2gpu/policy_discrete \
  --checkpoint /raid/home/than/vla_tgm_abs_bins_open_slide_push_3tasks100val25_current_patch_xyz256_20260526/runs/stage1_tgm_abs_bin_policy_2gpu/policy_discrete/latest.pt \
  --action-dir /raid/home/than/vla_tgm_abs_bins_open_slide_push_3tasks100val25_current_patch_xyz256_20260526/action_cache_tgm_abs_bins_replay2_n10_minsal001/key_replay \
  --feature-dir /raid/home/than/vla_tgm_abs_bins_open_slide_push_3tasks100val25_current_patch_xyz256_20260526/key_replay_text_cache \
  --current-latent-dir /raid/home/than/vla_tgm_abs_bins_open_slide_push_3tasks100val25_current_patch_xyz256_20260526/key_replay_current_patch_latents \
  --out-dir "${OUT_DIR}" \
  --split val \
  --task push_buttons \
  --episode-contains push_buttons/variation0/episodes/episode2 \
  --episode-contains push_buttons/variation4/episodes/episode2 \
  --episode-contains push_buttons/variation2/episodes/episode2 \
  --max-policy-steps 25 \
  --conditioning-record-scheduler sequential_eval_rows \
  --device cuda \
  --arm-mode planning \
  --image-size 256 \
  --online-current-dinov2-model facebook/dinov2-base \
  --online-current-dinov2-batch-size 16 \
  --online-current-dinov2-local-files-only \
  --record-video \
  --record-video-headless \
  --record-view front \
  --record-view left_shoulder \
  --record-view right_shoulder \
  --save-step-logs \
  --continue-after-invalid \
  --write-every 1
```

Recorded episodes:

```text
variation0/episode2: 1-button instruction, failed, 25 steps, invalid=0
variation2/episode2: 3-button instruction, failed, 25 steps, invalid=0
variation4/episode2: 2-button instruction, failed, 25 steps, invalid=0
```

Output:

```text
/raid/home/than/vla_tgm_abs_bins_open_slide_push_3tasks100val25_current_patch_xyz256_20260526/runs/stage1_tgm_abs_bin_policy_2gpu/failure_videos_push_xyz256_latest_xvfb_headless_20260527
```

Videos:

```text
videos/push_buttons__variation0__episode2__stage1_tgm_abs_bin_online_current.mp4
videos/push_buttons__variation2__episode2__stage1_tgm_abs_bin_online_current.mp4
videos/push_buttons__variation4__episode2__stage1_tgm_abs_bin_online_current.mp4
```
