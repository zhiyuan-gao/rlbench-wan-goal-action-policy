#!/usr/bin/env python3

import argparse
import json
import traceback
from pathlib import Path

import numpy as np

from full_task_rollout_common import (
    ActionPolicyRunner,
    CachedVideoLatentProvider,
    OnlineCurrentFrameCachedResidualProvider,
    action_array,
    add_common_rollout_args,
    demo_absolute_action_chunk,
    infer_policy_action_format,
    infer_target_action_format,
    load_action_cache,
    load_demo,
    make_action_mode,
    make_obs_config,
    model_action_to_rlbench,
    obs_gripper_open_095,
    observation_frame,
    read_records,
    selected_episode_rows,
    summarize_results,
    write_json,
)


class UnusedLatentProvider:
    def get(self, obs, record):
        raise RuntimeError("Latent provider should not be called when --action-source target is used.")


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

    if args.conditioning_record_scheduler != "nearest_eval_row":
        raise ValueError(f"Unknown conditioning scheduler: {args.conditioning_record_scheduler}")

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


def _stage_target_reached(action_format, rlbench_action, obs_after, args):
    action_format = str(action_format)
    absolute_target = (
        action_format in ("absolute7", "absolute8", "absolute_rpy7", "lift3d_delta7")
        or args.delta_execution_mode == "absolute_from_obs"
    )
    if not absolute_target:
        return False, None, None
    if obs_after is None or not hasattr(obs_after, "gripper_pose"):
        return False, None, None

    target_xyz = np.asarray(rlbench_action[:3], dtype=np.float64)
    live_xyz = np.asarray(obs_after.gripper_pose[:3], dtype=np.float64)
    xyz_dist = float(np.linalg.norm(live_xyz - target_xyz))

    gripper_ok = True
    gripper_error = None
    if args.stage_retry_check_gripper and hasattr(obs_after, "gripper_open"):
        target_gripper = 1.0 if float(rlbench_action[-1]) >= 0.5 else 0.0
        live_gripper = obs_gripper_open_095(obs_after)
        gripper_error = float(abs(live_gripper - target_gripper))
        gripper_ok = bool(gripper_error <= float(args.stage_retry_gripper_threshold))

    reached = bool(xyz_dist <= float(args.stage_retry_xyz_threshold) and gripper_ok)
    return reached, xyz_dist, gripper_error


def run_online_episode(task_env, policy, latent_provider, action_npz, episode_rows, args, out_dir, invalid_action_error):
    first = episode_rows[0]
    demo = load_demo(first["episode_dir"])
    descriptions, obs = task_env.reset_to_demo(demo)
    instruction = descriptions[0] if descriptions else first.get("task_instruction", "")

    writer = None
    mp4_path = None
    if args.record_video:
        import imageio.v2 as imageio

        safe_id = f"{first['task']}__{first['variation']}__{first['episode']}__{args.eval_mode}"
        mp4_path = out_dir / "videos" / f"{safe_id}.mp4"
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(str(mp4_path), fps=args.video_fps)
        frame = observation_frame(obs, args.record_view)
        if frame is not None:
            writer.append_data(frame)

    success = False
    terminate = False
    last_reward = 0.0
    executed_actions = 0
    invalid_actions = 0
    skipped_conditioning_rows = 0
    error = None
    step_logs = []
    previous_record_idx = 0
    stage_record_idx = 0
    stage_attempts = 0
    action_format = infer_policy_action_format(policy) if args.action_source == "pred" else infer_target_action_format(action_npz, args)

    try:
        for policy_step in range(args.max_policy_steps):
            if args.stop_after_conditioning_rows and policy_step >= len(episode_rows):
                break

            if args.conditioning_record_scheduler == "stage_local_retry":
                if stage_record_idx >= len(episode_rows):
                    break
                record_idx = int(stage_record_idx)
            else:
                record_idx = choose_conditioning_record_idx(
                    episode_rows,
                    policy_step,
                    obs,
                    demo,
                    args,
                    previous_record_idx,
                )
                previous_record_idx = record_idx
            record = episode_rows[record_idx]
            row_idx = int(record["row_idx"])

            if args.action_source != "target" and hasattr(latent_provider, "has_row") and not latent_provider.has_row(row_idx):
                skipped_conditioning_rows += 1
                error = f"Missing oracle latent for row_idx={row_idx}"
                if not args.continue_after_invalid:
                    break
                continue

            if args.action_source == "target":
                if args.target_source == "demo_absolute":
                    action_chunk, target_mask = demo_absolute_action_chunk(demo, record, 1)
                    if target_mask[0] <= 0.5:
                        skipped_conditioning_rows += 1
                        continue
                    action = action_chunk[0]
                else:
                    action = np.asarray(action_array(action_npz)[row_idx, 0], dtype=np.float32)
                action_format = infer_target_action_format(action_npz, args)
            else:
                latent_output = latent_provider.get(obs, record)
                action_chunk = policy.sample_action_chunk(row_idx, obs, latent_output)
                action = np.asarray(action_chunk[0], dtype=np.float32)
                action_format = infer_policy_action_format(policy)

            rlbench_action = model_action_to_rlbench(
                action,
                action_format,
                args.max_translation,
                args.max_rotation_deg,
                obs=obs,
                delta_execution_mode=args.delta_execution_mode,
            )

            log_item = None
            if args.save_step_logs:
                log_item = {
                    "policy_step": int(policy_step),
                    "conditioning_record_idx": int(record_idx),
                    "row_idx": int(row_idx),
                    "sample_id": record["sample_id"],
                    "current_frame_idx": int(record["current_frame_idx"]),
                    "next_keypoint_frame_idx": int(record.get("next_keypoint_frame_idx", -1)),
                    "instruction": instruction,
                    "action": np.asarray(action, dtype=np.float32).tolist(),
                    "rlbench_action": np.asarray(rlbench_action, dtype=np.float64).tolist(),
                }
                if args.conditioning_record_scheduler == "stage_local_retry":
                    log_item["stage_record_idx"] = int(stage_record_idx)
                    log_item["stage_attempts_before_step"] = int(stage_attempts)
                if args.action_source != "target" and args.target_source == "cache_delta":
                    target_action = np.asarray(action_array(action_npz)[row_idx, 0], dtype=np.float32)
                    action_error = np.asarray(action, dtype=np.float32) - target_action
                    log_item["target_action"] = target_action.tolist()
                    log_item["action_error"] = action_error.tolist()
                    log_item["xyz_l2_error"] = float(np.linalg.norm(action_error[:3]))
                    log_item["rpy_l2_error"] = float(np.linalg.norm(action_error[3:6])) if action_error.shape[0] >= 6 else None
                    log_item["gripper_abs_error"] = float(abs(action_error[-1]))

            try:
                obs, reward, terminate = task_env.step(rlbench_action)
                last_reward = float(reward)
                executed_actions += 1
                success = bool(reward >= 1.0)
            except invalid_action_error as exc:
                invalid_actions += 1
                terminate = True
                error = f"{type(exc).__name__}: {exc}"
                if args.conditioning_record_scheduler == "stage_local_retry":
                    stage_attempts += 1
                    if stage_attempts >= int(args.stage_max_attempts_per_subgoal):
                        stage_record_idx += 1
                        stage_attempts = 0
                if log_item is not None:
                    log_item.update(
                        {
                            "status": "invalid_action",
                            "reward": float(last_reward),
                            "terminate": bool(terminate),
                            "error": error,
                        }
                    )
                    if args.conditioning_record_scheduler == "stage_local_retry":
                        log_item["stage_record_idx_after_step"] = int(stage_record_idx)
                        log_item["stage_attempts_after_step"] = int(stage_attempts)
                    step_logs.append(log_item)
                if not args.continue_after_invalid:
                    break
                continue
            except Exception as exc:
                terminate = True
                error = f"{type(exc).__name__}: {exc}"
                if args.verbose_errors:
                    traceback.print_exc()
                if log_item is not None:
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

            if writer is not None:
                frame = observation_frame(obs, args.record_view)
                if frame is not None:
                    writer.append_data(frame)
            if log_item is not None:
                if args.conditioning_record_scheduler == "stage_local_retry":
                    reached, xyz_dist, gripper_error = _stage_target_reached(
                        action_format,
                        rlbench_action,
                        obs,
                        args,
                    )
                    log_item["stage_target_reached"] = bool(reached)
                    log_item["stage_target_xyz_dist"] = xyz_dist
                    log_item["stage_target_gripper_error"] = gripper_error
                log_item.update(
                    {
                        "status": "ok",
                        "reward": float(reward),
                        "terminate": bool(terminate),
                    }
                )
                step_logs.append(log_item)
            if args.conditioning_record_scheduler == "stage_local_retry" and not (success or terminate):
                reached, _, _ = _stage_target_reached(action_format, rlbench_action, obs, args)
                stage_attempts += 1
                if reached or stage_attempts >= int(args.stage_max_attempts_per_subgoal):
                    stage_record_idx += 1
                    stage_attempts = 0
            if success or terminate:
                break
    finally:
        if writer is not None:
            writer.close()

    return {
        "task": first["task"],
        "variation": first["variation"],
        "episode": first["episode"],
        "episode_dir": first["episode_dir"],
        "descriptions": descriptions,
        "eval_mode": args.eval_mode,
        "action_source": args.action_source,
        "target_source": args.target_source,
        "conditioning_record_scheduler": args.conditioning_record_scheduler,
        "stop_after_conditioning_rows": bool(args.stop_after_conditioning_rows),
        "stage_max_attempts_per_subgoal": int(args.stage_max_attempts_per_subgoal),
        "stage_retry_xyz_threshold": float(args.stage_retry_xyz_threshold),
        "stage_retry_gripper_threshold": float(args.stage_retry_gripper_threshold),
        "stage_retry_check_gripper": bool(args.stage_retry_check_gripper),
        "oracle_conditioning": True,
        "arm_mode": args.arm_mode,
        "arm_absolute_mode": bool(
            args.arm_absolute_mode or action_format in ("absolute7", "absolute8", "absolute_rpy7", "lift3d_delta7")
        ),
        "action_format": action_format,
        "success": bool(success),
        "terminate": bool(terminate),
        "last_reward": float(last_reward),
        "executed_actions": int(executed_actions),
        "invalid_actions": int(invalid_actions),
        "skipped_plan_rows": int(skipped_conditioning_rows),
        "num_plan_rows": int(len(episode_rows)),
        "max_policy_steps": int(args.max_policy_steps),
        "error": error,
        "video_path": str(mp4_path) if mp4_path is not None else None,
        "step_logs": step_logs,
    }


def run_online_policy_step_rollout(args, latent_provider):
    from rlbench.backend.exceptions import InvalidActionError
    from rlbench.environment import Environment
    from rlbench.utils import name_to_task_class

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    action_dir = Path(args.action_dir).resolve()
    feature_dir = Path(args.feature_dir).resolve()
    records = read_records(action_dir / "sample_index.jsonl")
    action_file, action_npz = load_action_cache(action_dir)
    episode_items = selected_episode_rows(
        records,
        args.split,
        args.task,
        args.episode_contains,
        args.max_episodes,
        args.max_episodes_per_task,
        args.num_shards,
        args.shard_index,
    )

    policy = None
    if args.action_source == "pred":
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

    action_format = infer_policy_action_format(policy) if policy is not None else infer_target_action_format(action_npz, args)
    arm_absolute_mode = bool(
        args.arm_absolute_mode
        or action_format in ("absolute7", "absolute8", "absolute_rpy7", "lift3d_delta7")
        or args.delta_execution_mode == "absolute_from_obs"
    )

    enabled_views = set(args.obs_view)
    if hasattr(latent_provider, "required_obs_views"):
        enabled_views.update(getattr(latent_provider, "required_obs_views"))
    if args.record_video:
        enabled_views.update(args.record_view)
    obs_config = make_obs_config(enabled_views, args.image_size)
    env = Environment(
        make_action_mode(
            args.arm_mode,
            args.collision_checking,
            absolute_mode=arm_absolute_mode,
            gripper_open_threshold=args.gripper_exec_open_threshold,
        ),
        dataset_root="",
        obs_config=obs_config,
        headless=(not bool(args.record_video)) or bool(args.record_video_headless),
        static_positions=False,
        arm_max_velocity=args.arm_max_velocity,
        arm_max_acceleration=args.arm_max_acceleration,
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
            result = run_online_episode(
                task_env,
                policy,
                latent_provider,
                action_npz,
                rows,
                args,
                out_dir,
                InvalidActionError,
            )
            results.append(result)
            status = "SUCCESS" if result["success"] else "FAIL"
            print(
                f"episode={episode_i}/{len(episode_items)} task={task_name} "
                f"{rows[0]['variation']}/{rows[0]['episode']} {status} "
                f"policy_steps={result['executed_actions']} invalid={result['invalid_actions']} error={result['error']}",
                flush=True,
            )
            if args.write_every and episode_i % args.write_every == 0:
                write_json(out_dir / "results.json", results)
                write_json(out_dir / "summary.json", summarize_results(results))
    finally:
        env.shutdown()

    summary = summarize_results(results)
    summary.update(
        {
            "eval_mode": args.eval_mode,
            "online_policy_step_eval": True,
            "oracle_conditioning": True,
        "conditioning_record_scheduler": args.conditioning_record_scheduler,
        "stop_after_conditioning_rows": bool(args.stop_after_conditioning_rows),
        "stage_max_attempts_per_subgoal": int(args.stage_max_attempts_per_subgoal),
        "stage_retry_xyz_threshold": float(args.stage_retry_xyz_threshold),
        "stage_retry_gripper_threshold": float(args.stage_retry_gripper_threshold),
        "stage_retry_check_gripper": bool(args.stage_retry_check_gripper),
        "max_policy_steps": int(args.max_policy_steps),
            "action_source": args.action_source,
            "target_source": args.target_source,
            "policy_dir": str(Path(args.policy_dir).resolve()) if args.policy_dir else None,
            "checkpoint": args.checkpoint,
            "action_dir": str(action_dir),
            "feature_dir": str(feature_dir),
            "action_file": str(Path(action_file).resolve()),
            "split": args.split,
            "num_shards": int(args.num_shards),
            "shard_index": int(args.shard_index),
            "sample_steps": int(args.sample_steps),
            "arm_mode": args.arm_mode,
            "arm_absolute_mode": bool(arm_absolute_mode),
            "action_format": action_format,
            "delta_execution_mode": args.delta_execution_mode,
            "max_translation": args.max_translation,
            "max_rotation_deg": args.max_rotation_deg,
            "record_video": bool(args.record_video),
        }
    )
    write_json(out_dir / "results.json", results)
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Online RLBench policy-step rollout. The environment is stepped from live observations "
            "for a fixed policy budget, while the current diagnostic mode may still use cached GT "
            "future-video latents as oracle conditioning."
        )
    )
    add_common_rollout_args(parser)
    parser.add_argument("--max-policy-steps", type=int, default=25)
    parser.add_argument(
        "--conditioning-record-scheduler",
        choices=("sequential_eval_rows", "nearest_eval_row", "stage_local_retry"),
        default="sequential_eval_rows",
        help=(
            "How to pick the cache row used only for oracle text/future-latent conditioning at each "
            "online policy step. This does not change the outer online step loop."
        ),
    )
    parser.add_argument(
        "--stop-after-conditioning-rows",
        action="store_true",
        help="Stop the episode after each eval-plan row has been used once.",
    )
    parser.add_argument(
        "--stage-max-attempts-per-subgoal",
        type=int,
        default=2,
        help="For stage_local_retry, maximum policy attempts before advancing to the next subgoal row.",
    )
    parser.add_argument("--stage-retry-xyz-threshold", type=float, default=0.02)
    parser.add_argument("--stage-retry-gripper-threshold", type=float, default=0.25)
    parser.add_argument("--stage-retry-check-gripper", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--monotonic-nearest-record", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--nearest-rotation-weight", type=float, default=0.02)
    parser.add_argument(
        "--oracle-video-latent-dir",
        default=None,
        help="Cached GT residual-video latent directory. If omitted, use checkpoint config video_latent_dir.",
    )
    parser.add_argument(
        "--online-current-latents",
        action="store_true",
        help=(
            "Replace cached current-frame latent prefix with latents encoded from the live RLBench "
            "observation, while keeping cached GT residual-future latent tokens."
        ),
    )
    parser.add_argument("--online-current-encoder", choices=("dinov2", "pixel"), default="dinov2")
    parser.add_argument("--online-current-dinov2-model", default="facebook/dinov2-base")
    parser.add_argument("--online-current-dinov2-cache-dir", default=None)
    parser.add_argument("--online-current-dinov2-local-files-only", action="store_true")
    parser.add_argument("--online-current-dinov2-batch-size", type=int, default=16)
    parser.add_argument("--online-current-pixel-size", type=int, default=16)
    args = parser.parse_args()
    args.eval_mode = "online_policy_step_oracle_conditioning"

    latent_dir = args.oracle_video_latent_dir
    if latent_dir is None:
        config_path = Path(args.policy_dir) / "config.json"
        if not config_path.exists() and args.action_source != "target":
            raise FileNotFoundError(
                "Need --oracle-video-latent-dir when policy config.json is not available."
            )
        if config_path.exists():
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            latent_dir = cfg.get("video_latent_dir")
    if not latent_dir and args.action_source != "target":
        raise ValueError("--oracle-video-latent-dir is required for online oracle-conditioning rollout.")

    if latent_dir and args.online_current_latents:
        provider = OnlineCurrentFrameCachedResidualProvider(
            latent_dir,
            encoder=args.online_current_encoder,
            dinov2_model=args.online_current_dinov2_model,
            dinov2_cache_dir=args.online_current_dinov2_cache_dir,
            dinov2_local_files_only=args.online_current_dinov2_local_files_only,
            dinov2_batch_size=args.online_current_dinov2_batch_size,
            pixel_size=args.online_current_pixel_size,
            device=args.device,
        )
    else:
        provider = CachedVideoLatentProvider(latent_dir) if latent_dir else UnusedLatentProvider()
    run_online_policy_step_rollout(args, provider)


if __name__ == "__main__":
    main()
