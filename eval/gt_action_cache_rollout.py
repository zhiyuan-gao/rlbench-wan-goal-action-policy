#!/usr/bin/env python3

import argparse
import json
import math
import pickle
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np


def normalize_quat(q):
    q = np.asarray(q, dtype=np.float64)
    return q / np.clip(np.linalg.norm(q), 1e-12, None)


def rpy_to_quat(rpy):
    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return normalize_quat(
        [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ]
    )


def rotvec_to_quat(rotvec):
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-8:
        quat = np.asarray([0.5 * rotvec[0], 0.5 * rotvec[1], 0.5 * rotvec[2], 1.0])
    else:
        axis = rotvec / angle
        quat = np.concatenate([axis * math.sin(0.5 * angle), [math.cos(0.5 * angle)]])
    return normalize_quat(quat)


def quat_mul(q1, q2):
    q1 = normalize_quat(q1)
    q2 = normalize_quat(q2)
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return normalize_quat(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ]
    )


def read_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_action_cache(action_dir):
    action_files = sorted(Path(action_dir).glob("stage1_actions_h*_exec*.npz"))
    if not action_files:
        raise FileNotFoundError(f"No stage1_actions_h*_exec*.npz in {action_dir}")
    data = np.load(action_files[0], mmap_mode="r")
    actions = data["action"] if "action" in data else data["action_7d"]
    if "action_format" in data:
        value = data["action_format"]
        action_format = str(value.item() if getattr(value, "shape", ()) == () else value)
    elif actions.shape[-1] == 8:
        action_format = "absolute8"
    else:
        action_format = "delta7"
    return action_files[0], data, actions, action_format


def selected_episode_rows(records, split, tasks, max_episodes, max_episodes_per_task):
    tasks = set(tasks or [])
    grouped = defaultdict(list)
    for record in records:
        if split and record.get("split") != split:
            continue
        if tasks and record.get("task") not in tasks:
            continue
        if not bool(record.get("is_eval_plan_step", True)):
            continue
        grouped[record["episode_dir"]].append(record)

    selected = []
    per_task = defaultdict(int)
    for episode_dir, rows in grouped.items():
        task = rows[0]["task"]
        if max_episodes is not None and len(selected) >= max_episodes:
            break
        if max_episodes_per_task is not None and per_task[task] >= max_episodes_per_task:
            continue
        rows = sorted(
            rows,
            key=lambda r: (
                int(r["segment_idx"]),
                int(r["current_frame_idx"]),
                int(r["subgoal_frame_idx"]),
            ),
        )
        selected.append((episode_dir, rows))
        per_task[task] += 1
    if not selected:
        raise RuntimeError("No rollout episodes matched the requested filters.")
    return selected


def load_demo(episode_dir):
    with (Path(episode_dir) / "low_dim_obs.pkl").open("rb") as f:
        return pickle.load(f)


def action_to_rlbench(action, action_format, obs):
    action = np.asarray(action, dtype=np.float64)
    if action_format == "absolute8":
        return action
    if action_format == "absolute7":
        return np.concatenate([action[:3], rotvec_to_quat(action[3:6]), [float(action[6])]])
    if action_format == "absolute_rpy7":
        return np.concatenate([action[:3], rpy_to_quat(action[3:6]), [float(action[6])]])
    if action_format == "delta7":
        current_pose = np.asarray(obs.gripper_pose, dtype=np.float64)
        target_pos = current_pose[:3] + action[:3]
        target_quat = quat_mul(rotvec_to_quat(action[3:6]), current_pose[3:7])
        return np.concatenate([target_pos, target_quat, [float(action[6])]])
    if action_format == "mole_delta_rpy7":
        current_pose = np.asarray(obs.gripper_pose, dtype=np.float64)
        target_pos = current_pose[:3] + action[:3]
        target_quat = quat_mul(rpy_to_quat(action[3:6]), current_pose[3:7])
        return np.concatenate([target_pos, target_quat, [float(action[6])]])
    if action_format == "lift3d_delta7":
        current_pose = np.asarray(obs.gripper_pose, dtype=np.float64)
        target_pos = current_pose[:3] + action[:3]
        target_quat = rpy_to_quat(action[3:6])
        return np.concatenate([target_pos, target_quat, [float(action[6])]])
    raise ValueError(f"Unsupported action_format={action_format}")


def make_obs_config(image_size, record_views):
    from rlbench.observation_config import CameraConfig, ObservationConfig

    def camera(enabled):
        return CameraConfig(
            rgb=enabled,
            depth=False,
            point_cloud=False,
            mask=False,
            image_size=(image_size, image_size),
        )

    views = set(record_views or [])
    return ObservationConfig(
        left_shoulder_camera=camera("left_shoulder" in views),
        right_shoulder_camera=camera("right_shoulder" in views),
        overhead_camera=camera("overhead" in views),
        wrist_camera=camera("wrist" in views),
        front_camera=camera("front" in views),
        joint_positions=True,
        joint_velocities=True,
        gripper_open=True,
        gripper_pose=True,
        gripper_joint_positions=True,
        task_low_dim_state=True,
    )


def make_action_mode(arm_mode, collision_checking, gripper_open_threshold=0.95):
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
        arm = EndEffectorPoseViaPlanning(absolute_mode=True, collision_checking=collision_checking)
    elif arm_mode == "ik":
        arm = EndEffectorPoseViaIK(absolute_mode=True, collision_checking=collision_checking)
    else:
        raise ValueError(f"Unknown arm_mode={arm_mode}")
    return MoveArmThenGripper(arm, DiscreteWithOpenThreshold(gripper_open_threshold))


def run_episode(task_env, rows, actions, masks, action_format, args, invalid_action_error):
    demo = load_demo(rows[0]["episode_dir"])
    _, obs = task_env.reset_to_demo(demo)
    success = False
    terminate = False
    invalid_actions = 0
    executed_actions = 0
    step_logs = []
    error = None

    try:
        for record in rows:
            row_idx = int(record["row_idx"])
            valid_count = int((masks[row_idx] > 0.5).sum())
            execute_count = min(args.execute_horizon, valid_count)
            for action_step in range(execute_count):
                rlbench_action = action_to_rlbench(actions[row_idx, action_step], action_format, obs)
                try:
                    obs, reward, terminate = task_env.step(rlbench_action)
                    executed_actions += 1
                    success = bool(reward >= 1.0)
                    if args.save_step_logs:
                        step_logs.append(
                            {
                                "row_idx": row_idx,
                                "sample_id": record["sample_id"],
                                "action_step": int(action_step),
                                "reward": float(reward),
                                "terminate": bool(terminate),
                            }
                        )
                except invalid_action_error as exc:
                    invalid_actions += 1
                    error = f"{type(exc).__name__}: {exc}"
                    if not args.continue_after_invalid:
                        raise
                if success or terminate:
                    break
            if success or terminate:
                break
    except Exception as exc:
        if error is None:
            error = f"{type(exc).__name__}: {exc}"
        if args.verbose_errors:
            traceback.print_exc()

    return {
        "task": rows[0]["task"],
        "variation": rows[0]["variation"],
        "episode": rows[0]["episode"],
        "episode_dir": rows[0]["episode_dir"],
        "action_format": action_format,
        "success": bool(success),
        "terminate": bool(terminate),
        "executed_actions": int(executed_actions),
        "invalid_actions": int(invalid_actions),
        "num_plan_rows": int(len(rows)),
        "error": error,
        "step_logs": step_logs,
    }


def summarize(results):
    per_task = defaultdict(lambda: {"episodes": 0, "successes": 0, "invalid_actions": 0, "executed_actions": 0})
    for result in results:
        item = per_task[result["task"]]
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
        "per_task": dict(sorted(per_task.items())),
        "invalid_actions": int(sum(r["invalid_actions"] for r in results)),
        "executed_actions": int(sum(r["executed_actions"] for r in results)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--action-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--task", action="append", default=None)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--max-episodes-per-task", type=int, default=5)
    parser.add_argument("--execute-horizon", type=int, default=8)
    parser.add_argument("--arm-mode", choices=("ik", "planning"), default="planning")
    parser.add_argument("--collision-checking", action="store_true")
    parser.add_argument("--gripper-exec-open-threshold", type=float, default=0.95)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--obs-view", action="append", choices=("front", "left_shoulder", "right_shoulder", "overhead", "wrist"), default=[])
    parser.add_argument("--continue-after-invalid", action="store_true")
    parser.add_argument("--verbose-errors", action="store_true")
    parser.add_argument("--save-step-logs", action="store_true")
    parser.add_argument("--write-every", type=int, default=1)
    args = parser.parse_args()

    from rlbench.backend.exceptions import InvalidActionError
    from rlbench.environment import Environment
    from rlbench.utils import name_to_task_class

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    action_dir = Path(args.action_dir).resolve()
    records = read_jsonl(action_dir / "sample_index.jsonl")
    action_file, action_npz, actions, action_format = load_action_cache(action_dir)
    masks = action_npz["action_mask"]
    episode_items = selected_episode_rows(
        records,
        args.split,
        args.task,
        args.max_episodes,
        args.max_episodes_per_task,
    )

    env = Environment(
        make_action_mode(
            args.arm_mode,
            args.collision_checking,
            gripper_open_threshold=args.gripper_exec_open_threshold,
        ),
        dataset_root="",
        obs_config=make_obs_config(args.image_size, args.obs_view),
        headless=True,
        static_positions=False,
    )
    results = []
    current_task = None
    task_env = None
    try:
        env.launch()
        for episode_i, (_, rows) in enumerate(episode_items, start=1):
            task_name = rows[0]["task"]
            if current_task != task_name:
                task_env = env.get_task(name_to_task_class(task_name))
                current_task = task_name
            result = run_episode(task_env, rows, actions, masks, action_format, args, InvalidActionError)
            results.append(result)
            print(
                f"episode={episode_i}/{len(episode_items)} task={task_name} "
                f"{rows[0]['variation']}/{rows[0]['episode']} success={result['success']} "
                f"actions={result['executed_actions']} invalid={result['invalid_actions']} error={result['error']}",
                flush=True,
            )
            if args.write_every and episode_i % args.write_every == 0:
                write_json(out_dir / "results.json", results)
                write_json(out_dir / "summary.json", summarize(results))
    finally:
        env.shutdown()

    summary = summarize(results)
    summary.update(
        {
            "action_dir": str(action_dir),
            "action_file": str(Path(action_file).resolve()),
            "action_format": action_format,
            "split": args.split,
            "execute_horizon": int(args.execute_horizon),
            "arm_mode": args.arm_mode,
            "gripper_exec_open_threshold": float(args.gripper_exec_open_threshold),
            "arm_absolute_mode": True,
            "collision_checking": bool(args.collision_checking),
        }
    )
    write_json(out_dir / "results.json", results)
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
