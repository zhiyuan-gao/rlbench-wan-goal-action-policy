# Absolute7 Rotvec Action Change Record

Date: 2026-05-21

## Goal

Change the new video-model policy pipeline to use a 7D absolute end-effector
pose action:

```text
[abs_x, abs_y, abs_z, abs_rotvec_x, abs_rotvec_y, abs_rotvec_z, gripper_open]
```

Also remove Euler angles from the default proprio input by switching the current
end-effector proprio token to the same absolute rotvec representation:

```text
[ee_x, ee_y, ee_z, ee_rotvec_x, ee_rotvec_y, ee_rotvec_z, gripper_open]
```

## Rationale

For an absolute action target, the policy still needs the current robot state as
conditioning. The updated default keeps proprio, but represents orientation with
absolute rotation vector instead of Euler RPY. This avoids mixing action targets
in rotvec form with proprio in Euler form.

## Action Format Changes

- Added `absolute7` to `data/build_stage1_replanning_action_cache.py`.
- `absolute7` stores absolute gripper position and absolute gripper orientation
  as a rotation vector converted from the demo quaternion.
- Kept existing `delta7` and `absolute8` formats for compatibility.
- The generated NPZ now stores `action_format` so rollout/training can
  distinguish `absolute7` from legacy `delta7`, since both are 7D.

## Proprio Changes

- Added `ee_rotvec` and `ee_rotvec_joints` to
  `data/build_stage1_proprio_cache.py`.
- Changed default proprio cache mode to `ee_rotvec`.
- Updated training default `--proprio-mode` to `ee_rotvec`.
- Updated inference to build proprio according to checkpoint `proprio_mode`
  instead of always using EE RPY.
- Kept `ee_6d_gripper` as a legacy alias for `ee_rpy`.

## Rollout Changes

- Added `absolute7` handling in `eval/full_task_rollout_common.py`.
- During RLBench execution, `absolute7` is converted to RLBench's expected
  absolute pose command:

```text
[abs_x, abs_y, abs_z, abs_qx, abs_qy, abs_qz, abs_qw, gripper_open]
```

- `absolute7` sets the arm action mode to absolute mode, same as `absolute8`.

## Script Defaults

- `data/prepare_stage15_action_data_from_raw.sh`
  - `ACTION_FORMAT=absolute7`
  - `PROPRIO_MODE=ee_rotvec`
- `scripts/train_vla_from_video_latents.sh`
  - `ACTION_FORMAT=absolute7`
  - `PROPRIO_MODE=ee_rotvec`
  - default work root includes `absolute7`
- `scripts/train_action_model.sh`
  - `PROPRIO_MODE=ee_rotvec`

## Files Changed

- `data/build_stage1_replanning_action_cache.py`
- `data/build_stage1_proprio_cache.py`
- `src/train_stage15_action_diffusion.py`
- `src/action_model_inference.py`
- `eval/full_task_rollout_common.py`
- `data/prepare_stage15_action_data_from_raw.sh`
- `scripts/train_vla_from_video_latents.sh`
- `scripts/train_action_model.sh`
- `README.md`

## Verification

Syntax check:

```bash
python3 -m py_compile \
  data/build_stage1_replanning_action_cache.py \
  data/build_stage1_proprio_cache.py \
  src/train_stage15_action_diffusion.py \
  src/action_model_inference.py \
  eval/full_task_rollout_common.py
```

Smoke cache build:

```text
action_format: absolute7
action shape: (44, 4, 7)
proprio shape: (44, 7)
proprio labels:
[ee_x, ee_y, ee_z, ee_rotvec_x, ee_rotvec_y, ee_rotvec_z, gripper_open]
```

Rollout conversion smoke test:

```text
absolute7 input shape: (7,)
RLBench command shape: (8,)
converted quaternion norm: 1.0
```

## Notes

- `absolute7` and `delta7` both have 7 dimensions, so downstream code should
  read `action_format` from the NPZ or `summary.json`; action dimension alone is
  not enough to infer semantics.
- Existing `delta7` checkpoints and caches remain compatible, but new runs
  should rebuild action and proprio caches with `absolute7` and `ee_rotvec`.
