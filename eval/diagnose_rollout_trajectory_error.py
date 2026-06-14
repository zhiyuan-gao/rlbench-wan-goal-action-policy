#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from action_model_inference import ActionPolicyRunner
from full_task_rollout_common import (
    CachedVideoLatentProvider,
    action_array,
    infer_policy_action_format,
    load_action_cache,
    load_demo,
    make_action_mode,
    make_obs_config,
    model_action_to_rlbench,
    read_records,
    selected_episode_rows,
)


def normalize_quat(q):
    q = np.asarray(q, dtype=np.float64)
    return q / np.clip(np.linalg.norm(q), 1e-12, None)


def rotvec_to_quat(rotvec):
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-8:
        return normalize_quat(np.asarray([0.5 * rotvec[0], 0.5 * rotvec[1], 0.5 * rotvec[2], 1.0]))
    axis = rotvec / angle
    return normalize_quat(np.concatenate([axis * math.sin(0.5 * angle), [math.cos(0.5 * angle)]]))


def quat_angle(q1, q2):
    q1 = normalize_quat(q1)
    q2 = normalize_quat(q2)
    dot = abs(float(np.dot(q1, q2)))
    return float(2.0 * math.acos(max(min(dot, 1.0), -1.0)))


def action7_to_pose(action):
    action = np.asarray(action, dtype=np.float64)
    return np.concatenate([action[:3], rotvec_to_quat(action[3:6])])


def pose_error(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return {
        "pos_m": float(np.linalg.norm(a[:3] - b[:3])),
        "rot_rad": quat_angle(a[3:7], b[3:7]),
        "rot_deg": float(math.degrees(quat_angle(a[3:7], b[3:7]))),
    }


def obs_pose(obs):
    return np.asarray(obs.gripper_pose, dtype=np.float64)


def demo_pose(demo_obs, idx):
    idx = int(np.clip(idx, 0, len(demo_obs) - 1))
    return np.asarray(demo_obs[idx].gripper_pose, dtype=np.float64)


def summarize(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0}
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "max": float(arr.max()),
        "final": float(arr[-1]),
    }


def run_one(args, rows):
    from rlbench.backend.exceptions import InvalidActionError
    from rlbench.environment import Environment
    from rlbench.utils import name_to_task_class

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    action_dir = Path(args.action_dir).resolve()
    feature_dir = Path(args.feature_dir).resolve()
    _, action_npz = load_action_cache(action_dir)
    latent_provider = CachedVideoLatentProvider(args.oracle_video_latent_dir)
    policy = ActionPolicyRunner(
        args.policy_dir,
        checkpoint=args.checkpoint,
        action_dir=action_dir,
        feature_dir=feature_dir,
        sample_steps=args.sample_steps,
        device=args.device,
        amp=args.amp,
        amp_dtype=args.amp_dtype,
        seed=args.seed,
    )
    action_format = infer_policy_action_format(policy)
    arm_absolute_mode = action_format in ("absolute7", "absolute8")
    obs_config = make_obs_config([], args.image_size)
    env = Environment(
        make_action_mode(
            args.arm_mode,
            args.collision_checking,
            absolute_mode=arm_absolute_mode,
            gripper_open_threshold=args.gripper_exec_open_threshold,
        ),
        dataset_root="",
        obs_config=obs_config,
        headless=True,
        static_positions=False,
        arm_max_velocity=args.arm_max_velocity,
        arm_max_acceleration=args.arm_max_acceleration,
    )

    first = rows[0]
    demo = load_demo(first["episode_dir"])
    demo_obs = getattr(demo, "_observations", demo)
    step_logs = []
    chunk_logs = []
    success = False
    terminate = False
    invalid_actions = 0
    executed_actions = 0
    error = None
    last_reward = 0.0

    try:
        env.launch()
        task_env = env.get_task(name_to_task_class(first["task"]))
        _, obs = task_env.reset_to_demo(demo)
        scheduled_step = 0
        for record in rows:
            row_idx = int(record["row_idx"])
            if not latent_provider.has_row(row_idx):
                continue
            mask = np.asarray(action_npz["action_mask"][row_idx], dtype=np.float32)
            valid_count = int((mask > 0.5).sum())
            execute_count = min(args.execute_horizon, valid_count)
            if execute_count <= 0:
                continue
            current_idx = int(record["current_frame_idx"])
            chunk_start_error = pose_error(obs_pose(obs), demo_pose(demo_obs, current_idx))
            latent_output = latent_provider.get(obs, record)
            pred_chunk = policy.sample_action_chunk(row_idx, obs, latent_output)
            gt_chunk = np.asarray(action_array(action_npz)[row_idx], dtype=np.float32)
            chunk_record = {
                "row_idx": row_idx,
                "sample_id": record.get("sample_id", ""),
                "current_frame_idx": current_idx,
                "subgoal_frame_idx": int(record["subgoal_frame_idx"]),
                "start_actual_vs_gt": chunk_start_error,
                "steps": [],
            }
            for action_step in range(execute_count):
                scheduled_step += 1
                expected_idx = current_idx + action_step + 1
                expected_pose = demo_pose(demo_obs, expected_idx)
                pred_pose = action7_to_pose(pred_chunk[action_step])
                gt_target_pose = action7_to_pose(gt_chunk[action_step])
                log_item = {
                    "scheduled_step": scheduled_step,
                    "executed_step_before": executed_actions,
                    "row_idx": row_idx,
                    "sample_id": record.get("sample_id", ""),
                    "action_step": int(action_step),
                    "expected_frame_idx": int(expected_idx),
                    "pred_target_vs_gt": pose_error(pred_pose, gt_target_pose),
                    "actual_before_vs_gt_current": pose_error(obs_pose(obs), demo_pose(demo_obs, current_idx + action_step)),
                    "pred_gripper_open": float(pred_chunk[action_step, -1]),
                    "gt_gripper_open": float(gt_chunk[action_step, -1]),
                }
                rlbench_action = model_action_to_rlbench(
                    pred_chunk[action_step],
                    action_format,
                    args.max_translation,
                    args.max_rotation_deg,
                    obs=obs,
                    delta_execution_mode=args.delta_execution_mode,
                )
                try:
                    obs, reward, terminate = task_env.step(rlbench_action)
                    last_reward = float(reward)
                    executed_actions += 1
                    success = bool(reward >= 1.0)
                    actual_pose = obs_pose(obs)
                    log_item.update(
                        {
                            "status": "ok",
                            "executed_step_after": executed_actions,
                            "reward": float(reward),
                            "terminate": bool(terminate),
                            "actual_vs_gt": pose_error(actual_pose, expected_pose),
                            "actual_vs_pred_target": pose_error(actual_pose, pred_pose),
                        }
                    )
                except InvalidActionError as exc:
                    invalid_actions += 1
                    error = f"{type(exc).__name__}: {exc}"
                    log_item.update(
                        {
                            "status": "invalid_action",
                            "executed_step_after": executed_actions,
                            "reward": last_reward,
                            "terminate": bool(terminate),
                            "error": error,
                            "actual_vs_gt": pose_error(obs_pose(obs), expected_pose),
                            "actual_vs_pred_target": pose_error(obs_pose(obs), pred_pose),
                        }
                    )
                    if not args.continue_after_invalid:
                        raise
                step_logs.append(log_item)
                chunk_record["steps"].append(log_item)
                if success or terminate:
                    break
            chunk_logs.append(chunk_record)
            if success or terminate:
                break
    except Exception as exc:
        if error is None:
            error = f"{type(exc).__name__}: {exc}"
        if args.verbose_errors:
            traceback.print_exc()
    finally:
        try:
            env.shutdown()
        except Exception:
            pass

    ok_steps = [x for x in step_logs if x.get("status") == "ok"]
    summary = {
        "task": first["task"],
        "variation": first["variation"],
        "episode": first["episode"],
        "episode_dir": first["episode_dir"],
        "seed": int(args.seed),
        "success": bool(success),
        "terminate": bool(terminate),
        "last_reward": float(last_reward),
        "executed_actions": int(executed_actions),
        "invalid_actions": int(invalid_actions),
        "num_plan_rows": int(len(rows)),
        "num_chunks_executed": int(len(chunk_logs)),
        "error": error,
        "actual_vs_gt_pos_m": summarize([x["actual_vs_gt"]["pos_m"] for x in ok_steps]),
        "actual_vs_gt_rot_deg": summarize([x["actual_vs_gt"]["rot_deg"] for x in ok_steps]),
        "pred_target_vs_gt_pos_m": summarize([x["pred_target_vs_gt"]["pos_m"] for x in step_logs]),
        "pred_target_vs_gt_rot_deg": summarize([x["pred_target_vs_gt"]["rot_deg"] for x in step_logs]),
        "actual_vs_pred_target_pos_m": summarize([x["actual_vs_pred_target"]["pos_m"] for x in step_logs]),
        "actual_vs_pred_target_rot_deg": summarize([x["actual_vs_pred_target"]["rot_deg"] for x in step_logs]),
        "files": {
            "step_errors": str(out_dir / "step_errors.jsonl"),
            "chunk_errors": str(out_dir / "chunk_errors.json"),
            "summary": str(out_dir / "summary.json"),
        },
    }
    with (out_dir / "step_errors.jsonl").open("w", encoding="utf-8") as f:
        for item in step_logs:
            f.write(json.dumps(item, sort_keys=True) + "\n")
    (out_dir / "chunk_errors.json").write_text(json.dumps(chunk_logs, indent=2, sort_keys=True) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-dir", required=True)
    parser.add_argument("--checkpoint", default="best")
    parser.add_argument("--action-dir", required=True)
    parser.add_argument("--feature-dir", required=True)
    parser.add_argument("--oracle-video-latent-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--task", action="append", default=None)
    parser.add_argument("--episode-contains", action="append", default=None)
    parser.add_argument("--execute-horizon", type=int, default=8)
    parser.add_argument("--sample-steps", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp-dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arm-mode", choices=("ik", "planning"), default="ik")
    parser.add_argument("--collision-checking", action="store_true")
    parser.add_argument("--gripper-exec-open-threshold", type=float, default=0.95)
    parser.add_argument("--arm-max-velocity", type=float, default=1.0)
    parser.add_argument("--arm-max-acceleration", type=float, default=4.0)
    parser.add_argument("--max-translation", type=float, default=None)
    parser.add_argument("--max-rotation-deg", type=float, default=None)
    parser.add_argument("--delta-execution-mode", choices=("relative", "absolute_from_obs"), default="relative")
    parser.add_argument("--continue-after-invalid", action="store_true")
    parser.add_argument("--verbose-errors", action="store_true")
    parser.add_argument("--image-size", type=int, default=256)
    args = parser.parse_args()

    records = read_records(Path(args.action_dir) / "sample_index.jsonl")
    episode_items = selected_episode_rows(
        records,
        args.split,
        args.task,
        args.episode_contains,
        max_episodes=1,
        max_episodes_per_task=None,
    )
    if len(episode_items) != 1:
        raise RuntimeError(f"Expected exactly one episode, got {len(episode_items)}")
    _, rows = episode_items[0]
    run_one(args, rows)


if __name__ == "__main__":
    main()
