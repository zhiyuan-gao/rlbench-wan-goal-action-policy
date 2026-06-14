# GT DINOv2 Terminal-Goal Validation

This is a small validation path, not the main RA-L method.

It tests whether the action-policy stack can use future visual tokens before
the real video-model latent exporter is plugged in:

```text
GT residual future RGB frames -> frozen DINOv2 pooled tokens
task text + current EE rotvec pose/gripper + DINOv2 tokens -> action chunk
```

The high-level anchor is terminal-goal only. For each selected episode the
action cache creates one planning segment from frame 0 to the final keyframe /
last frame. During training, current times are sampled every `H_e` frames within
that segment, and each row stores `H_v` uniformly sampled residual frames from
the current time to the terminal goal frame.

Default input token count is:

```text
3 views * 15 residual frames = 45 DINOv2 tokens
1 task-text token
1 current-proprio token
total = 47 condition tokens
```

## Create Environment

```bash
cd /raid/home/than/zhiyuan/corl2026/vla_train_eval_scripts_v2/video-model-policy
bash scripts/create_vla_dinov2_env.sh
```

## Build Caches and Train

```bash
cd /raid/home/than/zhiyuan/corl2026/vla_train_eval_scripts_v2/video-model-policy
bash scripts/run_gt_dinov2_terminal_goal_validation.sh
```

Useful overrides:

```bash
TASKS="open_drawer close_jar" \
MAX_EPISODES_PER_TASK=10 \
MAX_STEPS=5000 \
bash scripts/run_gt_dinov2_terminal_goal_validation.sh
```

To only build caches and skip training:

```bash
RUN_TRAIN=0 bash scripts/run_gt_dinov2_terminal_goal_validation.sh
```

## Full-Task Oracle Rollout

After training, run RLBench full-task rollout with cached GT-DINOv2 latents:

```bash
bash scripts/run_gt_dinov2_terminal_goal_oracle_rollout.sh
```

This requires a working RLBench/PyRep/CoppeliaSim environment. The offline
cache-building and training path does not require importing RLBench.
