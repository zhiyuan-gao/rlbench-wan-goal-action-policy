#!/usr/bin/env python3

import argparse
import json
import math
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from action_model_utils import torch_load
from full_task_rollout_common import (
    OnlineCurrentFrameCachedResidualProvider,
    action_array,
    load_action_cache,
    load_demo,
    make_action_mode,
    make_obs_config,
    read_records,
    summarize_results,
    write_json,
)
from online_policy_step_rollout import choose_conditioning_record_idx
from stage1_tgm_abs_bin_online_rollout import (
    Stage1TGMAbsBinPolicyRunner,
    bins_to_quat,
    bins_to_xyz,
    selected_stage1_episode_rows,
)
from train_stage1_tgm_abs_bin_policy import (
    ReplayConfig,
    Stage1ReplayDataset,
    Stage1TGMAbsBinPolicy,
    collate_stage1,
)
from train_stage15_action_diffusion import normalize_proprio_mode


def checkpoint_path(policy_dir, checkpoint):
    policy_dir = Path(policy_dir).resolve()
    if checkpoint in ("best", "last", "latest"):
        path = policy_dir / f"{checkpoint}.pt"
    else:
        path = Path(checkpoint).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def normalize_quat(q):
    q = np.asarray(q, dtype=np.float64)
    return q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None)


def quat_angle_rad(q1, q2):
    q1 = normalize_quat(q1)
    q2 = normalize_quat(q2)
    dot = np.abs(np.sum(q1 * q2, axis=-1))
    return 2.0 * np.arccos(np.clip(dot, -1.0, 1.0))


def rpy_to_quat_array(rpy):
    rpy = np.asarray(rpy, dtype=np.float64)
    roll = rpy[..., 0]
    pitch = rpy[..., 1]
    yaw = rpy[..., 2]
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    quat = np.stack(
        [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ],
        axis=-1,
    )
    return normalize_quat(quat).astype(np.float32)


def bins_to_quat_array(rot_bins, rotation_resolution):
    rot_bins = np.asarray(rot_bins, dtype=np.float64)
    rpy_deg = rot_bins * float(rotation_resolution) - 180.0
    return rpy_to_quat_array(np.deg2rad(rpy_deg))


def pose_error(pred, target):
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    return {
        "xyz_l2_m": float(np.linalg.norm(pred[:3] - target[:3])),
        "rot_deg": float(math.degrees(float(quat_angle_rad(pred[3:7], target[3:7])))),
        "gripper_abs": float(abs(float(pred[-1]) - float(target[-1]))),
    }


def build_model(checkpoint, device):
    cfg = dict(checkpoint["config"])
    model = Stage1TGMAbsBinPolicy(
        text_dim=int(cfg["text_dim"]),
        proprio_dim=int(cfg["proprio_dim"]),
        latent_dim=int(cfg["latent_dim"]),
        xyz_bins=int(cfg["xyz_bins"]),
        rot_bins=int(cfg["rot_bins"]),
        d_model=int(cfg["d_model"]),
        nhead=int(cfg["nhead"]),
        cond_layers=int(cfg["cond_layers"]),
        action_layers=int(cfg["action_layers"]),
        dropout=float(cfg.get("dropout", 0.1)),
        max_cond_tokens=int(cfg.get("max_cond_tokens", 1024)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, cfg


def move_batch(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def init_cache_sums():
    sums = defaultdict(float)
    sums["pred_xyz_l2_values"] = []
    sums["pred_rot_deg_values"] = []
    return sums


def finish_cache_sums(sums):
    n = max(int(sums["rows"]), 1)
    out = {
        "rows": int(sums["rows"]),
        "loss": sums["loss_sum"] / n,
        "xyz_loss": sums["xyz_loss_sum"] / n,
        "rot_loss": sums["rot_loss_sum"] / n,
        "gripper_loss": sums["gripper_loss_sum"] / n,
        "xyz_axis_acc": sums["xyz_axis_correct"] / max(sums["rows"] * 3.0, 1.0),
        "xyz_all_acc": sums["xyz_all_correct"] / n,
        "rot_axis_acc": sums["rot_axis_correct"] / max(sums["rows"] * 3.0, 1.0),
        "rot_all_acc": sums["rot_all_correct"] / n,
        "gripper_acc": sums["gripper_correct"] / n,
        "all_heads_acc": sums["all_heads_correct"] / n,
        "pred_xyz_l2_mean_m": sums["pred_xyz_l2_sum"] / n,
        "pred_xyz_l2_median_m": float(np.median(sums["pred_xyz_l2_values"])) if sums["pred_xyz_l2_values"] else None,
        "pred_rot_mean_deg": sums["pred_rot_deg_sum"] / n,
        "pred_rot_median_deg": float(np.median(sums["pred_rot_deg_values"])) if sums["pred_rot_deg_values"] else None,
        "pred_gripper_abs_mean": sums["pred_gripper_abs_sum"] / n,
        "target_quant_xyz_l2_mean_m": sums["target_quant_xyz_l2_sum"] / n,
        "target_quant_rot_mean_deg": sums["target_quant_rot_deg_sum"] / n,
    }
    return out


def cache_diagnostics(args, checkpoint, cfg, model, device):
    replay_cfgs = cfg.get("replay")
    if not replay_cfgs:
        raise ValueError("Checkpoint config does not contain replay metadata.")

    out = {}
    scene_bounds = np.asarray(cfg["scene_bounds"], dtype=np.float32)
    xyz_bins = int(cfg["xyz_bins"])
    rotation_resolution = int(cfg["rotation_resolution"])
    rot_bins = int(cfg["rot_bins"])

    for replay_id, replay in enumerate(replay_cfgs):
        replay_conf = ReplayConfig(
            name=str(replay["name"]),
            action_dir=Path(replay["action_dir"]).resolve(),
            feature_dir=Path(replay["feature_dir"]).resolve(),
            video_latent_dir=Path(replay["video_latent_dir"]).resolve(),
        )
        dataset = Stage1ReplayDataset(
            replay_conf,
            replay_id=replay_id,
            split=args.split,
            proprio_mode=normalize_proprio_mode(cfg.get("proprio_mode", "ee_rotvec")),
            action_horizon=1,
            execute_horizon=1,
            max_samples=args.max_cache_samples_per_replay,
        )
        loader = DataLoader(
            dataset,
            batch_size=args.cache_batch_size,
            shuffle=False,
            num_workers=args.cache_num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_stage1,
        )
        action_npz = np.load(dataset.action_file, mmap_mode="r")
        actions = action_array(action_npz)[:, 0, :]
        records = read_records(replay_conf.action_dir / "sample_index.jsonl")
        sums = init_cache_sums()
        worst = []

        with torch.inference_mode():
            for batch in loader:
                row_idx = batch["row_idx"].cpu().numpy().astype(np.int64)
                target_pose = np.asarray(actions[row_idx], dtype=np.float64)
                moved = move_batch(batch, device)
                out_logits = model(
                    text_token=moved["text_token"],
                    proprio_state=moved["proprio_state"],
                    latent_tokens=moved["latent_tokens"],
                    latent_type_ids=moved["latent_type_ids"],
                    latent_view_ids=moved["latent_view_ids"],
                    latent_time_ids=moved["latent_time_ids"],
                )

                xyz_target = moved["target_xyz_bin"].long()
                rot_target = moved["target_rot_bin"].long()
                gripper_target = moved["target_gripper"].float()
                xyz_loss = sum(
                    F.cross_entropy(out_logits["xyz_logits"][:, axis], xyz_target[:, axis])
                    for axis in range(3)
                ) / 3.0
                rot_loss = sum(
                    F.cross_entropy(out_logits["rot_logits"][:, axis], rot_target[:, axis])
                    for axis in range(3)
                ) / 3.0
                gripper_loss = F.binary_cross_entropy_with_logits(
                    out_logits["gripper_logit"], gripper_target
                )
                loss = xyz_loss + rot_loss + gripper_loss

                xyz_pred_bin = out_logits["xyz_logits"].argmax(dim=-1).cpu().numpy()
                rot_pred_bin = out_logits["rot_logits"].argmax(dim=-1).cpu().numpy()
                grip_pred = (torch.sigmoid(out_logits["gripper_logit"]) >= 0.5).cpu().numpy().astype(np.int64)
                xyz_target_np = batch["target_xyz_bin"].numpy().astype(np.int64)
                rot_target_np = batch["target_rot_bin"].numpy().astype(np.int64)
                grip_target_np = batch["target_gripper"].numpy().astype(np.int64)

                batch_n = len(row_idx)
                sums["rows"] += batch_n
                sums["loss_sum"] += float(loss.cpu()) * batch_n
                sums["xyz_loss_sum"] += float(xyz_loss.cpu()) * batch_n
                sums["rot_loss_sum"] += float(rot_loss.cpu()) * batch_n
                sums["gripper_loss_sum"] += float(gripper_loss.cpu()) * batch_n
                sums["xyz_axis_correct"] += int((xyz_pred_bin == xyz_target_np).sum())
                sums["xyz_all_correct"] += int((xyz_pred_bin == xyz_target_np).all(axis=1).sum())
                sums["rot_axis_correct"] += int((rot_pred_bin == rot_target_np).sum())
                sums["rot_all_correct"] += int((rot_pred_bin == rot_target_np).all(axis=1).sum())
                sums["gripper_correct"] += int((grip_pred == grip_target_np).sum())
                sums["all_heads_correct"] += int(
                    (
                        (xyz_pred_bin == xyz_target_np).all(axis=1)
                        & (rot_pred_bin == rot_target_np).all(axis=1)
                        & (grip_pred == grip_target_np)
                    ).sum()
                )

                pred_xyz = bins_to_xyz(xyz_pred_bin, scene_bounds, xyz_bins)
                pred_quat = bins_to_quat_array(rot_pred_bin, rotation_resolution)
                target_quant_xyz = bins_to_xyz(xyz_target_np, scene_bounds, xyz_bins)
                target_quant_quat = bins_to_quat_array(rot_target_np, rotation_resolution)
                pred_xyz_l2 = np.linalg.norm(pred_xyz - target_pose[:, :3], axis=1)
                pred_rot_deg = np.rad2deg(quat_angle_rad(pred_quat, target_pose[:, 3:7]))
                grip_abs = np.abs(grip_pred.astype(np.float64) - target_pose[:, -1])
                quant_xyz_l2 = np.linalg.norm(target_quant_xyz - target_pose[:, :3], axis=1)
                quant_rot_deg = np.rad2deg(quat_angle_rad(target_quant_quat, target_pose[:, 3:7]))

                sums["pred_xyz_l2_sum"] += float(pred_xyz_l2.sum())
                sums["pred_rot_deg_sum"] += float(pred_rot_deg.sum())
                sums["pred_gripper_abs_sum"] += float(grip_abs.sum())
                sums["target_quant_xyz_l2_sum"] += float(quant_xyz_l2.sum())
                sums["target_quant_rot_deg_sum"] += float(quant_rot_deg.sum())
                sums["pred_xyz_l2_values"].extend(float(x) for x in pred_xyz_l2)
                sums["pred_rot_deg_values"].extend(float(x) for x in pred_rot_deg)

                for local_i, err in enumerate(pred_xyz_l2):
                    if len(worst) < args.num_worst_rows or err > worst[0][0]:
                        ridx = int(row_idx[local_i])
                        record = records[ridx]
                        item = (
                            float(err),
                            {
                                "row_idx": ridx,
                                "task": record.get("task"),
                                "variation": record.get("variation"),
                                "episode": record.get("episode"),
                                "sample_kind": record.get("sample_kind"),
                                "current_frame_idx": int(record.get("current_frame_idx", -1)),
                                "target_frame_idx": int(record.get("target_frame_idx", -1)),
                                "pred_xyz_l2_m": float(pred_xyz_l2[local_i]),
                                "pred_rot_deg": float(pred_rot_deg[local_i]),
                                "pred_gripper_abs": float(grip_abs[local_i]),
                                "pred_xyz_bin": xyz_pred_bin[local_i].astype(int).tolist(),
                                "target_xyz_bin": xyz_target_np[local_i].astype(int).tolist(),
                                "pred_rot_bin": rot_pred_bin[local_i].astype(int).tolist(),
                                "target_rot_bin": rot_target_np[local_i].astype(int).tolist(),
                            },
                        )
                        worst.append(item)
                        worst = sorted(worst, key=lambda x: x[0])[-args.num_worst_rows :]

        replay_out = finish_cache_sums(sums)
        replay_out.update(
            {
                "name": replay_conf.name,
                "action_dir": str(replay_conf.action_dir),
                "feature_dir": str(replay_conf.feature_dir),
                "video_latent_dir": str(replay_conf.video_latent_dir),
                "split": args.split,
                "xyz_bins": xyz_bins,
                "rot_bins": rot_bins,
                "rotation_resolution": rotation_resolution,
                "worst_by_xyz_l2": [item for _, item in sorted(worst, key=lambda x: x[0], reverse=True)],
            }
        )
        out[replay_conf.name] = replay_out
        print(
            f"[cache] {replay_conf.name} rows={replay_out['rows']} "
            f"loss={replay_out['loss']:.6f} xyz_all={replay_out['xyz_all_acc']:.4f} "
            f"rot_all={replay_out['rot_all_acc']:.4f} grip={replay_out['gripper_acc']:.4f} "
            f"xyz_l2={replay_out['pred_xyz_l2_mean_m']:.4f}m rot={replay_out['pred_rot_mean_deg']:.2f}deg",
            flush=True,
        )
    return out


def nearest_waypoint_error(action, waypoint_actions, rows):
    best_i = 0
    best_score = float("inf")
    best_err = None
    for i, target in enumerate(waypoint_actions):
        err = pose_error(action, target)
        score = err["xyz_l2_m"] + 0.002 * err["rot_deg"]
        if score < best_score:
            best_i = i
            best_score = score
            best_err = err
    return {
        "nearest_record_idx": int(best_i),
        "nearest_row_idx": int(rows[best_i]["row_idx"]),
        "nearest_current_frame_idx": int(rows[best_i]["current_frame_idx"]),
        "nearest_target_frame_idx": int(rows[best_i]["target_frame_idx"]),
        **{f"nearest_{key}": value for key, value in best_err.items()},
    }


def live_demo_pose_error(obs, demo, rows, record_idx, rotation_weight):
    observations = getattr(demo, "_observations", demo)
    live_pose = np.asarray(obs.gripper_pose, dtype=np.float64)
    chosen_frame = int(rows[record_idx]["current_frame_idx"])
    chosen_pose = np.asarray(observations[chosen_frame].gripper_pose, dtype=np.float64)
    chosen = pose_error(live_pose, np.concatenate([chosen_pose, [float(obs.gripper_open)]]))

    best_i = 0
    best_score = float("inf")
    best_err = None
    for i, row in enumerate(rows):
        frame_idx = int(row["current_frame_idx"])
        demo_pose = np.asarray(observations[frame_idx].gripper_pose, dtype=np.float64)
        err = pose_error(live_pose, np.concatenate([demo_pose, [float(obs.gripper_open)]]))
        score = err["xyz_l2_m"] + float(rotation_weight) * math.radians(err["rot_deg"])
        if score < best_score:
            best_score = score
            best_i = i
            best_err = err
    return {
        "live_to_chosen_current_xyz_l2_m": chosen["xyz_l2_m"],
        "live_to_chosen_current_rot_deg": chosen["rot_deg"],
        "nearest_current_record_idx": int(best_i),
        "nearest_current_row_idx": int(rows[best_i]["row_idx"]),
        "nearest_current_frame_idx_by_pose": int(rows[best_i]["current_frame_idx"]),
        "live_to_nearest_current_xyz_l2_m": best_err["xyz_l2_m"],
        "live_to_nearest_current_rot_deg": best_err["rot_deg"],
    }


def run_one_online_episode(task_env, policy, latent_provider, action_npz, rows, args, invalid_action_error, mode):
    first = rows[0]
    demo = load_demo(first["episode_dir"])
    descriptions, obs = task_env.reset_to_demo(demo)
    waypoint_actions = np.asarray([action_array(action_npz)[int(r["row_idx"]), 0] for r in rows], dtype=np.float64)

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

            if mode == "oracle":
                action = target_action.astype(np.float32)
            else:
                latent_output = latent_provider.get(obs, record)
                action = np.asarray(policy.sample_action_chunk(row_idx, obs, latent_output)[0], dtype=np.float32)

            chosen_err = pose_error(action, target_action)
            log_item = {
                "policy_step": int(policy_step),
                "mode": mode,
                "conditioning_record_idx": int(record_idx),
                "row_idx": row_idx,
                "sample_id": record["sample_id"],
                "current_frame_idx": int(record["current_frame_idx"]),
                "target_frame_idx": int(record["target_frame_idx"]),
                "next_keypoint_frame_idx": int(record.get("next_keypoint_frame_idx", -1)),
                "action": np.asarray(action, dtype=np.float32).tolist(),
                "target_action": np.asarray(target_action, dtype=np.float32).tolist(),
                **{f"chosen_{key}": value for key, value in chosen_err.items()},
                **nearest_waypoint_error(action, waypoint_actions, rows),
                **live_demo_pose_error(obs, demo, rows, record_idx, args.nearest_rotation_weight),
            }

            try:
                obs, reward, terminate = task_env.step(np.asarray(action, dtype=np.float64))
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
        "eval_mode": f"stage1_diagnostic_{mode}",
        "action_source": mode,
        "target_source": "cache_key_replay_absolute8",
        "conditioning_record_scheduler": args.conditioning_record_scheduler,
        "arm_mode": args.arm_mode,
        "arm_absolute_mode": True,
        "action_format": "absolute8",
        "success": bool(success),
        "terminate": bool(terminate),
        "last_reward": float(last_reward),
        "executed_actions": int(executed_actions),
        "invalid_actions": int(invalid_actions),
        "skipped_plan_rows": 0,
        "num_plan_rows": int(len(rows)),
        "max_policy_steps": int(args.max_policy_steps),
        "error": error,
        "step_logs": step_logs,
    }


def summarize_step_metrics(results):
    step_values = defaultdict(list)
    first_values = defaultdict(list)
    metric_keys = (
        "chosen_xyz_l2_m",
        "chosen_rot_deg",
        "chosen_gripper_abs",
        "nearest_xyz_l2_m",
        "nearest_rot_deg",
        "nearest_gripper_abs",
        "live_to_chosen_current_xyz_l2_m",
        "live_to_nearest_current_xyz_l2_m",
    )
    for result in results:
        for step_i, item in enumerate(result.get("step_logs", [])):
            if item.get("status") not in ("ok", "invalid_action"):
                continue
            for key in metric_keys:
                if key in item and item[key] is not None:
                    step_values[key].append(float(item[key]))
                    if step_i == 0:
                        first_values[key].append(float(item[key]))

    def stats(values):
        if not values:
            return None
        arr = np.asarray(values, dtype=np.float64)
        return {
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "p90": float(np.percentile(arr, 90)),
            "max": float(arr.max()),
        }

    return {
        "all_steps": {key: stats(values) for key, values in sorted(step_values.items())},
        "first_step": {key: stats(values) for key, values in sorted(first_values.items())},
    }


def online_diagnostics(args, checkpoint_arg):
    from rlbench.backend.exceptions import InvalidActionError
    from rlbench.environment import Environment
    from rlbench.utils import name_to_task_class

    out_dir = Path(args.out_dir).resolve()
    action_dir = Path(args.action_dir).resolve()
    records = read_records(action_dir / "sample_index.jsonl")
    action_file, action_npz = load_action_cache(action_dir)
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

    policy = Stage1TGMAbsBinPolicyRunner(
        args.policy_dir,
        checkpoint=checkpoint_arg,
        action_dir=action_dir,
        feature_dir=args.feature_dir,
        device=args.device,
        amp=args.amp,
        amp_dtype=args.amp_dtype,
        seed=args.seed,
    )
    provider = OnlineCurrentFrameCachedResidualProvider(
        args.current_latent_dir,
        encoder="dinov2",
        dinov2_model=args.online_current_dinov2_model,
        dinov2_cache_dir=args.online_current_dinov2_cache_dir,
        dinov2_local_files_only=args.online_current_dinov2_local_files_only,
        dinov2_batch_size=args.online_current_dinov2_batch_size,
        device=args.device,
    )

    enabled_views = set(args.obs_view)
    enabled_views.update(getattr(provider, "required_obs_views", ()))
    obs_config = make_obs_config(enabled_views, args.image_size)
    env = Environment(
        make_action_mode(
            args.arm_mode,
            args.collision_checking,
            absolute_mode=True,
            gripper_open_threshold=args.gripper_exec_open_threshold,
        ),
        dataset_root="",
        obs_config=obs_config,
        headless=True,
        static_positions=False,
        arm_max_velocity=args.arm_max_velocity,
        arm_max_acceleration=args.arm_max_acceleration,
    )

    pred_results = []
    oracle_results = []
    current_task = None
    task_env = None
    try:
        env.launch()
        for episode_i, (_, rows) in enumerate(episode_items, start=1):
            task_name = rows[0]["task"]
            if current_task != task_name:
                task_env = env.get_task(name_to_task_class(task_name))
                current_task = task_name

            if args.run_online_pred:
                pred = run_one_online_episode(
                    task_env,
                    policy,
                    provider,
                    action_npz,
                    rows,
                    args,
                    InvalidActionError,
                    mode="pred",
                )
                pred_results.append(pred)
                status = "SUCCESS" if pred["success"] else "FAIL"
                print(
                    f"[pred] episode={episode_i}/{len(episode_items)} task={task_name} "
                    f"{rows[0]['variation']}/{rows[0]['episode']} {status} "
                    f"steps={pred['executed_actions']} invalid={pred['invalid_actions']} error={pred['error']}",
                    flush=True,
                )
                write_json(out_dir / "online_pred_results.json", pred_results)
                pred_summary = summarize_results(pred_results)
                pred_summary["step_metrics"] = summarize_step_metrics(pred_results)
                write_json(out_dir / "online_pred_summary.json", pred_summary)

            if args.run_online_oracle:
                oracle = run_one_online_episode(
                    task_env,
                    policy,
                    provider,
                    action_npz,
                    rows,
                    args,
                    InvalidActionError,
                    mode="oracle",
                )
                oracle_results.append(oracle)
                status = "SUCCESS" if oracle["success"] else "FAIL"
                print(
                    f"[oracle] episode={episode_i}/{len(episode_items)} task={task_name} "
                    f"{rows[0]['variation']}/{rows[0]['episode']} {status} "
                    f"steps={oracle['executed_actions']} invalid={oracle['invalid_actions']} error={oracle['error']}",
                    flush=True,
                )
                write_json(out_dir / "online_oracle_results.json", oracle_results)
                oracle_summary = summarize_results(oracle_results)
                oracle_summary["step_metrics"] = summarize_step_metrics(oracle_results)
                write_json(out_dir / "online_oracle_summary.json", oracle_summary)
    finally:
        env.shutdown()

    out = {
        "action_file": str(Path(action_file).resolve()),
        "episodes": len(episode_items),
        "split": args.split,
        "checkpoint": checkpoint_arg,
    }
    if pred_results:
        out["pred"] = summarize_results(pred_results)
        out["pred"]["step_metrics"] = summarize_step_metrics(pred_results)
    if oracle_results:
        out["oracle"] = summarize_results(oracle_results)
        out["oracle"]["step_metrics"] = summarize_step_metrics(oracle_results)
    return out


def parse_args():
    parser = argparse.ArgumentParser(description="Stage-1 discrete action policy diagnostics.")
    parser.add_argument("--policy-dir", required=True)
    parser.add_argument("--checkpoint", default="latest")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--task", action="append", default=None)
    parser.add_argument("--episode-contains", action="append", default=None)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--max-episodes-per-task", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp-dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--run-cache-diagnostics", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-cache-samples-per-replay", type=int, default=None)
    parser.add_argument("--cache-batch-size", type=int, default=64)
    parser.add_argument("--cache-num-workers", type=int, default=2)
    parser.add_argument("--num-worst-rows", type=int, default=10)

    parser.add_argument("--run-online-pred", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-online-oracle", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--action-dir", default=None)
    parser.add_argument("--feature-dir", default=None)
    parser.add_argument("--current-latent-dir", default=None)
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
    parser.add_argument("--obs-view", choices=("front", "left_shoulder", "right_shoulder", "overhead", "wrist"), action="append", default=[])
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--online-current-dinov2-model", default="facebook/dinov2-base")
    parser.add_argument("--online-current-dinov2-cache-dir", default=None)
    parser.add_argument("--online-current-dinov2-local-files-only", action="store_true")
    parser.add_argument("--online-current-dinov2-batch-size", type=int, default=16)
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = checkpoint_path(args.policy_dir, args.checkpoint)
    checkpoint = torch_load(ckpt_path, map_location="cpu")
    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    model, cfg = build_model(checkpoint, device)

    if args.action_dir is None or args.feature_dir is None or args.current_latent_dir is None:
        replays = {item["name"]: item for item in cfg.get("replay", [])}
        key = replays.get("key_replay")
        if key is None:
            raise ValueError("Need --action-dir/--feature-dir/--current-latent-dir because key_replay is absent.")
        args.action_dir = args.action_dir or key["action_dir"]
        args.feature_dir = args.feature_dir or key["feature_dir"]
        args.current_latent_dir = args.current_latent_dir or key["video_latent_dir"]

    checkpoint_arg_for_runner = str(ckpt_path)
    summary = {
        "policy_dir": str(Path(args.policy_dir).resolve()),
        "checkpoint": str(ckpt_path),
        "checkpoint_step": int(checkpoint.get("step", -1)),
        "split": args.split,
        "out_dir": str(out_dir),
    }

    if args.run_cache_diagnostics:
        cache_out = cache_diagnostics(args, checkpoint, cfg, model, device)
        write_json(out_dir / "cache_metrics.json", cache_out)
        summary["cache"] = cache_out

    if args.run_online_pred or args.run_online_oracle:
        online_out = online_diagnostics(args, checkpoint_arg_for_runner)
        write_json(out_dir / "online_summary.json", online_out)
        summary["online"] = online_out

    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
