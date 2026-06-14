#!/usr/bin/env python3

import argparse
import json
import pickle
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


VIEW_TO_ATTR = {
    "front": "front_rgb",
    "left_shoulder": "left_shoulder_rgb",
    "right_shoulder": "right_shoulder_rgb",
    "overhead": "overhead_rgb",
    "wrist": "wrist_rgb",
}


def read_records(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_demo(episode_dir):
    with (Path(episode_dir) / "low_dim_obs.pkl").open("rb") as f:
        return pickle.load(f)


def load_action_cache(action_dir):
    files = sorted(Path(action_dir).glob("stage1_actions_h*_exec*.npz"))
    if not files:
        raise FileNotFoundError(f"No stage1_actions_h*_exec*.npz in {action_dir}")
    return files[0], np.load(files[0], mmap_mode="r")


def action_array(action_npz):
    return action_npz["action"] if "action" in action_npz else action_npz["action_7d"]


def camera_config(enabled, image_size):
    from rlbench.observation_config import CameraConfig

    return CameraConfig(
        rgb=enabled,
        depth=False,
        point_cloud=False,
        mask=False,
        image_size=(image_size, image_size),
    )


def make_obs_config(enabled_views, image_size):
    from rlbench.observation_config import ObservationConfig

    views = set(enabled_views)
    return ObservationConfig(
        left_shoulder_camera=camera_config("left_shoulder" in views, image_size),
        right_shoulder_camera=camera_config("right_shoulder" in views, image_size),
        overhead_camera=camera_config("overhead" in views, image_size),
        wrist_camera=camera_config("wrist" in views, image_size),
        front_camera=camera_config("front" in views, image_size),
        joint_velocities=True,
        joint_positions=True,
        joint_forces=False,
        gripper_open=True,
        gripper_pose=True,
        gripper_matrix=False,
        gripper_joint_positions=True,
        gripper_touch_forces=False,
        task_low_dim_state=True,
    )


def make_action_mode(arm_mode, collision_checking, absolute_mode=False, gripper_open_threshold=0.95):
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import (
        EndEffectorPoseViaIK,
        EndEffectorPoseViaPlanning,
        assert_action_shape,
    )
    from rlbench.backend.exceptions import InvalidActionError
    from rlbench.action_modes.gripper_action_modes import Discrete

    class DiscreteWithOpenThreshold(Discrete):
        def __init__(self, open_threshold):
            super().__init__()
            self._open_threshold = float(open_threshold)

        def action(self, scene, action):
            assert_action_shape(action, self.action_shape(scene.robot))
            if 0.0 > action[0] > 1.0:
                raise InvalidActionError("Gripper action expected to be within 0 and 1.")
            current_ee = 1.0 if all(
                x > self._open_threshold for x in scene.robot.gripper.get_open_amount()
            ) else 0.0
            action = float(action[0] > 0.5)
            if current_ee != action:
                if not self._detach_before_open:
                    self._actuate(action, scene)
                if action == 0.0 and self._attach_grasped_objects:
                    for g_obj in scene.task.get_graspable_objects():
                        scene.robot.gripper.grasp(g_obj)
                else:
                    scene.robot.gripper.release()
                if self._detach_before_open:
                    self._actuate(action, scene)
                if action == 1.0:
                    for _ in range(10):
                        scene.pyrep.step()
                        scene.task.step()

    if arm_mode == "planning":
        arm = EndEffectorPoseViaPlanning(absolute_mode=absolute_mode, collision_checking=collision_checking)
    elif arm_mode == "ik":
        arm = EndEffectorPoseViaIK(absolute_mode=absolute_mode, collision_checking=collision_checking)
    else:
        raise ValueError(f"Unknown arm mode: {arm_mode}")
    return MoveArmThenGripper(arm, DiscreteWithOpenThreshold(gripper_open_threshold))


def summarize_results(results):
    per_task = {}
    for result in results:
        task = result["task"]
        item = per_task.setdefault(
            task,
            {
                "episodes": 0,
                "successes": 0,
                "invalid_actions": 0,
                "executed_actions": 0,
                "skipped_plan_rows": 0,
            },
        )
        item["episodes"] += 1
        item["successes"] += int(result["success"])
        item["invalid_actions"] += int(result["invalid_actions"])
        item["executed_actions"] += int(result["executed_actions"])
    for item in per_task.values():
        item["success_rate"] = item["successes"] / max(item["episodes"], 1)
    successes = sum(int(r["success"]) for r in results)
    return {
        "episodes": len(results),
        "successes": int(successes),
        "success_rate": successes / max(len(results), 1),
        "invalid_actions": int(sum(r["invalid_actions"] for r in results)),
        "executed_actions": int(sum(r["executed_actions"] for r in results)),
        "skipped_plan_rows": int(sum(r.get("skipped_plan_rows", 0) for r in results)),
        "per_task": dict(sorted(per_task.items())),
    }


def selected_stage1_episode_rows(
    records,
    split,
    tasks,
    episode_contains,
    max_episodes,
    max_episodes_per_task,
    num_shards=1,
    shard_index=0,
):
    tasks = set(tasks or [])
    episode_contains = episode_contains or []
    grouped = defaultdict(list)
    selected = []
    per_task = defaultdict(int)
    for record in records:
        if split and record.get("split") != split:
            continue
        if tasks and record.get("task") not in tasks:
            continue
        if episode_contains and not any(token in record.get("episode_dir", "") for token in episode_contains):
            continue
        if not bool(record.get("is_eval_plan_step", True)):
            continue
        grouped[record["episode_dir"]].append(record)
    for episode_dir, rows in grouped.items():
        task = rows[0]["task"]
        if max_episodes is not None and len(selected) >= max_episodes:
            break
        if max_episodes_per_task is not None and per_task[task] >= max_episodes_per_task:
            continue
        rows = sorted(
            rows,
            key=lambda r: (
                int(r.get("keypoint_idx", 0)),
                int(r.get("current_frame_idx", 0)),
                int(r.get("target_frame_idx", r.get("next_keypoint_frame_idx", 0))),
                int(r.get("row_idx", 0)),
            ),
        )
        selected.append((episode_dir, rows))
        per_task[task] += 1
    if not selected:
        raise RuntimeError("No evaluation episodes matched the requested filters.")
    num_shards = max(int(num_shards), 1)
    shard_index = int(shard_index)
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"shard_index={shard_index} must be in [0, {num_shards})")
    if num_shards > 1:
        selected = [item for idx, item in enumerate(selected) if idx % num_shards == shard_index]
    if not selected:
        raise RuntimeError(f"No evaluation episodes matched shard {shard_index}/{num_shards}.")
    return selected


def _demo_observations(demo):
    return getattr(demo, "_observations", demo)


def _quat_angle(q1, q2):
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)
    q1 = q1 / np.clip(np.linalg.norm(q1), 1e-12, None)
    q2 = q2 / np.clip(np.linalg.norm(q2), 1e-12, None)
    dot = abs(float(np.dot(q1, q2)))
    return 2.0 * np.arccos(np.clip(dot, -1.0, 1.0))


def choose_conditioning_record_idx(rows, policy_step, obs, demo, args, previous_idx):
    if args.conditioning_record_scheduler == "sequential_eval_rows":
        return min(int(policy_step), len(rows) - 1)

    observations = _demo_observations(demo)
    start = max(int(previous_idx), 0) if args.monotonic_nearest_record else 0
    best_idx = start
    best_dist = float("inf")
    live_pose = np.asarray(obs.gripper_pose, dtype=np.float64)
    for idx in range(start, len(rows)):
        frame_idx = int(rows[idx]["current_frame_idx"])
        if frame_idx < 0 or frame_idx >= len(observations):
            continue
        demo_pose = np.asarray(observations[frame_idx].gripper_pose, dtype=np.float64)
        pos_dist = float(np.linalg.norm(live_pose[:3] - demo_pose[:3]))
        rot_dist = _quat_angle(live_pose[3:7], demo_pose[3:7])
        dist = pos_dist + float(args.nearest_rotation_weight) * rot_dist
        if dist < best_dist:
            best_dist = dist
            best_idx = idx
    return best_idx


def xyz_to_bin_center(xyz, scene_bounds, num_bins):
    xyz = np.asarray(xyz, dtype=np.float64)
    bounds = np.asarray(scene_bounds, dtype=np.float64)
    mins = bounds[:3]
    maxs = bounds[3:]
    res = (maxs - mins) / float(num_bins)
    bins = np.floor((xyz - mins) / np.maximum(res, 1e-12)).astype(np.int64)
    bins = np.clip(bins, 0, int(num_bins) - 1)
    center = mins + (bins.astype(np.float64) + 0.5) * res
    center = np.clip(center, mins, maxs)
    return bins, center.astype(np.float32), res.astype(np.float32)


def run_episode(task_env, action_npz, rows, args, invalid_action_error, xyz_bins, scene_bounds):
    first = rows[0]
    demo = load_demo(first["episode_dir"])
    descriptions, obs = task_env.reset_to_demo(demo)

    success = False
    terminate = False
    last_reward = 0.0
    executed_actions = 0
    invalid_actions = 0
    error = None
    step_logs = []
    previous_record_idx = 0

    try:
        for policy_step in range(args.max_policy_steps):
            record_idx = choose_conditioning_record_idx(
                rows,
                policy_step,
                obs,
                demo,
                args,
                previous_record_idx,
            )
            previous_record_idx = record_idx
            record = rows[record_idx]
            row_idx = int(record["row_idx"])
            target_action = np.asarray(action_array(action_npz)[row_idx, 0], dtype=np.float64)
            xyz_bin, xyz_center, bin_size = xyz_to_bin_center(target_action[:3], scene_bounds, xyz_bins)

            action = target_action.copy()
            action[:3] = xyz_center.astype(np.float64)
            if args.z_offset:
                action[2] += float(args.z_offset)

            log_item = {
                "policy_step": int(policy_step),
                "conditioning_record_idx": int(record_idx),
                "row_idx": row_idx,
                "sample_id": record["sample_id"],
                "current_frame_idx": int(record["current_frame_idx"]),
                "target_frame_idx": int(record["target_frame_idx"]),
                "target_xyz": target_action[:3].astype(float).tolist(),
                "xyz_bin": xyz_bin.astype(int).tolist(),
                "xyz_center": xyz_center.astype(float).tolist(),
                "xyz_error": (xyz_center.astype(np.float64) - target_action[:3]).astype(float).tolist(),
                "xyz_l2_error_m": float(np.linalg.norm(xyz_center.astype(np.float64) - target_action[:3])),
                "bin_size_m": bin_size.astype(float).tolist(),
                "action": action.astype(float).tolist(),
                "target_action": target_action.astype(float).tolist(),
            }

            try:
                obs, reward, terminate = task_env.step(action.astype(np.float64))
                last_reward = float(reward)
                executed_actions += 1
                success = bool(reward >= 1.0)
                log_item.update(
                    {
                        "status": "ok",
                        "reward": float(reward),
                        "terminate": bool(terminate),
                    }
                )
            except invalid_action_error as exc:
                invalid_actions += 1
                terminate = True
                error = f"{type(exc).__name__}: {exc}"
                log_item.update(
                    {
                        "status": "invalid_action",
                        "reward": float(last_reward),
                        "terminate": bool(terminate),
                        "error": error,
                    }
                )
                step_logs.append(log_item)
                if not args.continue_after_invalid:
                    break
                continue
            except Exception as exc:
                terminate = True
                error = f"{type(exc).__name__}: {exc}"
                if args.verbose_errors:
                    traceback.print_exc()
                log_item.update(
                    {
                        "status": "error",
                        "reward": float(last_reward),
                        "terminate": bool(terminate),
                        "error": error,
                    }
                )
                step_logs.append(log_item)
                break

            step_logs.append(log_item)
            if success or terminate:
                break
    except Exception as exc:
        terminate = True
        if error is None:
            error = f"{type(exc).__name__}: {exc}"
        if args.verbose_errors:
            traceback.print_exc()

    return {
        "task": first["task"],
        "variation": first["variation"],
        "episode": first["episode"],
        "episode_dir": first["episode_dir"],
        "descriptions": descriptions,
        "eval_mode": "stage1_gt_xyz_bin_center_oracle",
        "action_source": "gt_xyz_bin_center",
        "target_source": "cache_key_replay_absolute8",
        "conditioning_record_scheduler": args.conditioning_record_scheduler,
        "arm_mode": args.arm_mode,
        "arm_absolute_mode": True,
        "action_format": "absolute8",
        "xyz_bins": int(xyz_bins),
        "z_offset": float(args.z_offset),
        "success": bool(success),
        "terminate": bool(terminate),
        "last_reward": float(last_reward),
        "executed_actions": int(executed_actions),
        "invalid_actions": int(invalid_actions),
        "num_plan_rows": int(len(rows)),
        "max_policy_steps": int(args.max_policy_steps),
        "error": error,
        "step_logs": step_logs if args.save_step_logs else [],
    }


def summarize_quantization(results, xyz_bins, scene_bounds):
    values = []
    axis_values = []
    for result in results:
        for item in result.get("step_logs", []):
            if item.get("status") not in ("ok", "invalid_action"):
                continue
            if "xyz_l2_error_m" in item:
                values.append(float(item["xyz_l2_error_m"]))
            if "xyz_error" in item:
                axis_values.append(np.asarray(item["xyz_error"], dtype=np.float64))
    bounds = np.asarray(scene_bounds, dtype=np.float64)
    bin_size = (bounds[3:] - bounds[:3]) / float(xyz_bins)

    out = {
        "xyz_bins": int(xyz_bins),
        "bin_size_m": bin_size.astype(float).tolist(),
        "half_bin_m": (0.5 * bin_size).astype(float).tolist(),
    }
    if values:
        arr = np.asarray(values, dtype=np.float64)
        out.update(
            {
                "xyz_l2_error_mean_m": float(arr.mean()),
                "xyz_l2_error_median_m": float(np.median(arr)),
                "xyz_l2_error_p90_m": float(np.percentile(arr, 90)),
                "xyz_l2_error_max_m": float(arr.max()),
            }
        )
    if axis_values:
        axes = np.stack(axis_values, axis=0)
        out["xyz_abs_axis_error_mean_m"] = np.abs(axes).mean(axis=0).astype(float).tolist()
        out["xyz_abs_axis_error_max_m"] = np.abs(axes).max(axis=0).astype(float).tolist()
    return out


def per_task_summary(results):
    grouped = defaultdict(list)
    for result in results:
        grouped[result["task"]].append(result)
    return {task: summarize_results(items) for task, items in sorted(grouped.items())}


def main():
    parser = argparse.ArgumentParser(
        description="Roll out GT absolute waypoints after quantizing xyz to bin centers."
    )
    parser.add_argument("--action-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--task", action="append", default=None)
    parser.add_argument("--episode-contains", action="append", default=None)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--max-episodes-per-task", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--xyz-bins", type=int, action="append", required=True)
    parser.add_argument("--scene-bounds", type=float, nargs=6, default=None)
    parser.add_argument("--z-offset", type=float, default=0.0)
    parser.add_argument("--max-policy-steps", type=int, default=25)
    parser.add_argument(
        "--conditioning-record-scheduler",
        choices=("sequential_eval_rows", "nearest_eval_row"),
        default="sequential_eval_rows",
    )
    parser.add_argument("--monotonic-nearest-record", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--nearest-rotation-weight", type=float, default=0.02)
    parser.add_argument("--continue-after-invalid", action="store_true")
    parser.add_argument("--verbose-errors", action="store_true")
    parser.add_argument("--arm-mode", choices=("ik", "planning"), default="planning")
    parser.add_argument("--collision-checking", action="store_true")
    parser.add_argument("--gripper-exec-open-threshold", type=float, default=0.95)
    parser.add_argument("--arm-max-velocity", type=float, default=1.0)
    parser.add_argument("--arm-max-acceleration", type=float, default=4.0)
    parser.add_argument("--obs-view", action="append", default=[])
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--save-step-logs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--write-every", type=int, default=1)
    args = parser.parse_args()

    from rlbench.backend.exceptions import InvalidActionError
    from rlbench.environment import Environment
    from rlbench.utils import name_to_task_class

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    action_dir = Path(args.action_dir).resolve()
    action_file, action_npz = load_action_cache(action_dir)
    records = read_records(action_dir / "sample_index.jsonl")
    episode_items = selected_stage1_episode_rows(
        records,
        args.split,
        args.task,
        args.episode_contains,
        args.max_episodes,
        args.max_episodes_per_task,
        args.num_shards,
        args.shard_index,
    )

    if args.scene_bounds is not None:
        scene_bounds = np.asarray(args.scene_bounds, dtype=np.float32)
    elif "scene_bounds" in action_npz:
        scene_bounds = np.asarray(action_npz["scene_bounds"], dtype=np.float32)
    else:
        scene_bounds = np.asarray([-0.3, -0.5, 0.6, 0.7, 0.5, 1.6], dtype=np.float32)

    env = Environment(
        make_action_mode(
            args.arm_mode,
            args.collision_checking,
            absolute_mode=True,
            gripper_open_threshold=args.gripper_exec_open_threshold,
        ),
        dataset_root="",
        obs_config=make_obs_config(set(args.obs_view), args.image_size),
        headless=True,
        static_positions=False,
        arm_max_velocity=args.arm_max_velocity,
        arm_max_acceleration=args.arm_max_acceleration,
    )

    all_summaries = {}
    current_task = None
    task_env = None
    try:
        env.launch()
        for xyz_bins in args.xyz_bins:
            results = []
            current_task = None
            task_env = None
            for episode_i, (_, rows) in enumerate(episode_items, start=1):
                task_name = rows[0]["task"]
                if current_task != task_name:
                    task_env = env.get_task(name_to_task_class(task_name))
                    current_task = task_name
                result = run_episode(
                    task_env,
                    action_npz,
                    rows,
                    args,
                    InvalidActionError,
                    xyz_bins,
                    scene_bounds,
                )
                results.append(result)
                status = "SUCCESS" if result["success"] else "FAIL"
                print(
                    f"xyz_bins={xyz_bins} episode={episode_i}/{len(episode_items)} "
                    f"task={task_name} {rows[0]['variation']}/{rows[0]['episode']} {status} "
                    f"steps={result['executed_actions']} invalid={result['invalid_actions']} error={result['error']}",
                    flush=True,
                )
                if args.write_every and episode_i % args.write_every == 0:
                    write_json(out_dir / f"results_xyz{xyz_bins}.json", results)
            summary = summarize_results(results)
            summary.update(
                {
                    "eval_mode": "stage1_gt_xyz_bin_center_oracle",
                    "action_file": str(Path(action_file).resolve()),
                    "action_dir": str(action_dir),
                    "split": args.split,
                    "tasks": args.task,
                    "episodes": len(results),
                    "scene_bounds": scene_bounds.astype(float).tolist(),
                    "max_policy_steps": int(args.max_policy_steps),
                    "arm_mode": args.arm_mode,
                    "gripper_exec_open_threshold": float(args.gripper_exec_open_threshold),
                    "arm_absolute_mode": True,
                    "collision_checking": bool(args.collision_checking),
                    "z_offset": float(args.z_offset),
                    "quantization": summarize_quantization(results, xyz_bins, scene_bounds),
                    "per_task": per_task_summary(results),
                }
            )
            write_json(out_dir / f"results_xyz{xyz_bins}.json", results)
            write_json(out_dir / f"summary_xyz{xyz_bins}.json", summary)
            all_summaries[str(xyz_bins)] = summary
            print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    finally:
        env.shutdown()

    write_json(out_dir / "summary.json", all_summaries)


if __name__ == "__main__":
    main()
