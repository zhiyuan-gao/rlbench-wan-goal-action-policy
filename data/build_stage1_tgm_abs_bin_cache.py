#!/usr/bin/env python3

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from build_stage1_replanning_action_cache import (
    VIEWS,
    clean_keypoints_for_episode,
    episode_task_instruction,
    image_path,
    gripper_action_targets,
    load_observations,
    normalize_quat,
    quat_to_rpy,
    read_episode_manifest,
    residual_future_video_indices,
    split_for_episode,
)


DEFAULT_SCENE_BOUNDS = (-0.3, -0.5, 0.6, 0.7, 0.5, 1.6)
DEFAULT_COLLISION_HEURISTIC = {
    "open_drawer": 0,
    "turn_tap": 0,
    "place_wine_at_rack_location": 0,
    "slide_block_to_color_target": 1,
    "slide_block_to_target": 1,
}


def positive_real_quat(q):
    q = normalize_quat(q)
    return np.where(q[..., 3:4] < 0.0, -q, q)


def quat_to_discrete_euler(q, rotation_resolution):
    rpy_deg = np.rad2deg(quat_to_rpy(q))
    euler = rpy_deg + 180.0
    euler = np.clip(euler, 0.0, 360.0)
    bins = np.rint(euler / float(rotation_resolution)).astype(np.int64)
    num_bins = int(round(360.0 / float(rotation_resolution)))
    bins[bins == num_bins] = 0
    return bins


def xyz_to_bins(xyz, scene_bounds, num_bins):
    xyz = np.asarray(xyz, dtype=np.float64)
    bounds = np.asarray(scene_bounds, dtype=np.float64)
    mins = bounds[:3]
    maxs = bounds[3:]
    ranges = maxs - mins
    res = ranges / (float(num_bins) + 1e-12)
    bins = np.floor((xyz - mins) / (res + 1e-12)).astype(np.int64)
    return np.clip(bins, 0, int(num_bins) - 1)


def collision_for_task(task, default_value):
    return int(DEFAULT_COLLISION_HEURISTIC.get(task, default_value))


def action_for_target(ee_pose, gripper_open, target_frame, scene_bounds, xyz_bins, rotation_resolution):
    target_frame = int(target_frame)
    quat = positive_real_quat(ee_pose[target_frame, 3:7])
    pose = np.concatenate(
        [
            ee_pose[target_frame, :3],
            quat,
            [float(gripper_open[target_frame])],
        ]
    ).astype(np.float32)
    return {
        "pose": pose,
        "xyz_bin": xyz_to_bins(pose[:3], scene_bounds, xyz_bins).astype(np.int64),
        "rot_bin": quat_to_discrete_euler(quat, rotation_resolution).astype(np.int64),
        "gripper": int(round(float(gripper_open[target_frame]))),
    }


def split_counts(records):
    counts = Counter(record["split"] for record in records)
    return {key: int(counts.get(key, 0)) for key in ("train", "val")}


def select_metadata_paths(args, root, include_tasks):
    clean_keypoints_by_episode = {}
    split_by_episode = {}
    manifest_info_by_episode = {}
    if args.episode_manifest:
        manifest_rows = read_episode_manifest(
            args.episode_manifest,
            include_tasks,
            args.max_episodes,
            args.max_episodes_per_task,
        )
        meta_paths = []
        for row in manifest_rows:
            ep_dir = Path(row["episode_dir"]).resolve()
            if not ep_dir.exists():
                rel = Path(row["task"]) / row["variation"] / "episodes" / row["episode"]
                ep_dir = root / rel
            meta_path = ep_dir / "metadata.json"
            if not meta_path.exists():
                raise FileNotFoundError(meta_path)
            meta_paths.append(meta_path)
            manifest_info_by_episode[str(ep_dir.resolve())] = dict(row)
            clean_keypoints_by_episode[str(ep_dir.resolve())] = list(
                row.get("clean_keypoints") or row.get("keypoints") or []
            )
            split = row.get("split")
            if split is not None:
                if split not in ("train", "val"):
                    raise ValueError(f"{ep_dir}: manifest split must be train/val, got {split!r}")
                split_by_episode[str(ep_dir.resolve())] = split
        return meta_paths, clean_keypoints_by_episode, split_by_episode, manifest_info_by_episode

    meta_paths = []
    for task_dir in sorted(root.iterdir()):
        if not task_dir.is_dir() or (include_tasks and task_dir.name not in include_tasks):
            continue
        task_count = 0
        for meta_path in sorted(task_dir.glob("variation*/episodes/episode*/metadata.json")):
            if args.max_episodes is not None and len(meta_paths) >= args.max_episodes:
                break
            if args.max_episodes_per_task is not None and task_count >= args.max_episodes_per_task:
                break
            meta_paths.append(meta_path)
            task_count += 1
        if args.max_episodes is not None and len(meta_paths) >= args.max_episodes:
            break
    return meta_paths, clean_keypoints_by_episode, split_by_episode, manifest_info_by_episode


def base_record(
    row_idx,
    replay_name,
    task,
    task_id,
    variation,
    episode,
    ep_dir,
    num_frames,
    split,
    task_instruction,
    current_frame,
    target_frame,
    source_keypoint_frame,
    keypoint_idx,
    sample_kind,
    video_horizon,
    future_video_end_frame=None,
):
    if future_video_end_frame is None:
        future_video_end_frame = target_frame
    future_video_end_frame = int(future_video_end_frame)
    video_idx = residual_future_video_indices(current_frame, future_video_end_frame, video_horizon)
    sample_id = (
        f"{task}__{variation}__{episode}__{replay_name}"
        f"__k{int(keypoint_idx):02d}__t{int(current_frame):04d}_to_{int(target_frame):04d}"
    )
    return {
        "row_idx": int(row_idx),
        "sample_id": sample_id,
        "split": split,
        "task": task,
        "task_id": int(task_id),
        "variation": variation,
        "episode": episode,
        "episode_dir": str(ep_dir),
        "num_frames": int(num_frames),
        "replay_name": replay_name,
        "sample_kind": sample_kind,
        "current_frame_idx": int(current_frame),
        "target_frame_idx": int(target_frame),
        "next_keypoint_frame_idx": int(target_frame),
        "future_video_end_frame_idx": int(future_video_end_frame),
        "source_keypoint_frame_idx": int(source_keypoint_frame),
        "keypoint_idx": int(keypoint_idx),
        "is_eval_plan_step": bool(replay_name == "key_replay"),
        "use_for_training": True,
        "task_instruction": task_instruction,
        "task_embedding_text": task_instruction,
        "current_image_paths": [str(image_path(ep_dir, view, current_frame)) for view in VIEWS],
        "subgoal_image_paths": [str(image_path(ep_dir, view, target_frame)) for view in VIEWS],
        "residual_video_frame_indices": video_idx.tolist(),
        "residual_video_image_paths": [
            [str(image_path(ep_dir, view, frame_idx)) for frame_idx in video_idx]
            for view in VIEWS
        ],
        "valid_action_steps": 1,
    }


def append_sample(
    replay,
    record,
    target,
    ignore_collision,
    split_id,
    task_id,
):
    row_idx = len(replay["records"])
    record = dict(record)
    record["row_idx"] = row_idx
    record["sample_id"] = record["sample_id"].replace("__t", f"__r{row_idx:06d}__t", 1)
    record["ignore_collision"] = int(ignore_collision)
    record["target_xyz_bin"] = target["xyz_bin"].astype(int).tolist()
    record["target_rot_bin"] = target["rot_bin"].astype(int).tolist()
    record["target_gripper"] = int(target["gripper"])
    replay["records"].append(record)
    replay["actions"].append(target["pose"][None, :])
    replay["masks"].append(np.asarray([1.0], dtype=np.float32))
    replay["xyz_bins"].append(target["xyz_bin"])
    replay["rot_bins"].append(target["rot_bin"])
    replay["grippers"].append(target["gripper"])
    replay["ignore_collisions"].append(int(ignore_collision))
    replay["splits"].append(int(split_id))
    replay["task_ids"].append(int(task_id))
    replay["current_frames"].append(int(record["current_frame_idx"]))
    replay["target_frames"].append(int(record["target_frame_idx"]))


def make_replay():
    return {
        "records": [],
        "actions": [],
        "masks": [],
        "xyz_bins": [],
        "rot_bins": [],
        "grippers": [],
        "ignore_collisions": [],
        "splits": [],
        "task_ids": [],
        "current_frames": [],
        "target_frames": [],
    }


def write_replay(out_dir, replay_name, replay, args, root, task_to_id, scene_bounds):
    replay_dir = out_dir / replay_name
    replay_dir.mkdir(parents=True, exist_ok=True)
    records = replay["records"]
    if not records:
        raise RuntimeError(f"{replay_name} produced no samples.")

    actions = np.asarray(replay["actions"], dtype=np.float32)
    masks = np.asarray(replay["masks"], dtype=np.float32)
    xyz_bins = np.asarray(replay["xyz_bins"], dtype=np.int64)
    rot_bins = np.asarray(replay["rot_bins"], dtype=np.int64)
    grippers = np.asarray(replay["grippers"], dtype=np.int64)
    ignore_collisions = np.asarray(replay["ignore_collisions"], dtype=np.int64)
    splits = np.asarray(replay["splits"], dtype=np.int8)
    task_ids = np.asarray(replay["task_ids"], dtype=np.int16)
    current_frames = np.asarray(replay["current_frames"], dtype=np.int32)
    target_frames = np.asarray(replay["target_frames"], dtype=np.int32)
    scene_bounds_np = np.asarray(scene_bounds, dtype=np.float32)

    sample_index = replay_dir / "sample_index.jsonl"
    with sample_index.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")

    npz_path = replay_dir / "stage1_actions_h1_exec1.npz"
    np.savez_compressed(
        npz_path,
        action=actions,
        action_7d=actions,
        action_mask=masks,
        split=splits,
        task_id=task_ids,
        target_xyz_bin=xyz_bins,
        target_rot_bin=rot_bins,
        target_gripper=grippers,
        ignore_collision=ignore_collisions,
        current_frame_idx=current_frames,
        target_frame_idx=target_frames,
        scene_bounds=scene_bounds_np,
        xyz_num_bins=np.asarray(args.xyz_bins, dtype=np.int64),
        rotation_resolution=np.asarray(args.rotation_resolution, dtype=np.int64),
        action_format=np.asarray("tgm_abs_pose_bins_v1"),
    )

    valid = actions[masks > 0.5]
    summary = {
        "root": str(root),
        "replay_name": replay_name,
        "tasks": sorted(task_to_id),
        "task_to_id": task_to_id,
        "num_samples": len(records),
        "split_counts": split_counts(records),
        "sample_kind_counts": dict(sorted(Counter(record["sample_kind"] for record in records).items())),
        "action_format": "tgm_abs_pose_bins_v1",
        "action_definition": "action = [abs_x, abs_y, abs_z, abs_qx, abs_qy, abs_qz, abs_qw, gripper_open]",
        "target_definition": "xyz per-axis bins + discrete Euler xyz bins + gripper class; collision is heuristic only",
        "gripper_target_source": args.gripper_target_source,
        "xyz_bins": int(args.xyz_bins),
        "rotation_resolution": int(args.rotation_resolution),
        "rotation_bins": int(round(360.0 / float(args.rotation_resolution))),
        "scene_bounds": list(scene_bounds),
        "collision_heuristic": DEFAULT_COLLISION_HEURISTIC,
        "default_ignore_collision": int(args.default_ignore_collision),
        "ordinary_skip_within_n": int(args.ordinary_skip_within_n),
        "ordinary_min_xyz_delta": float(args.ordinary_min_xyz_delta),
        "sample_every_n": int(args.sample_every_n),
        "video_horizon": int(args.video_horizon),
        "future_video_end": args.future_video_end,
        "gripper_target_source": args.gripper_target_source,
        "action": {
            "shape": list(actions.shape),
            "finite": bool(np.isfinite(actions).all()),
            "mean_valid_all": valid.mean(axis=0).tolist(),
            "std_valid_all": valid.std(axis=0).tolist(),
            "min_valid_all": valid.min(axis=0).tolist(),
            "max_valid_all": valid.max(axis=0).tolist(),
        },
        "files": {
            "sample_index": str(sample_index),
            "actions_npz": str(npz_path),
        },
    }
    (replay_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def build_cache(args):
    root = Path(args.root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    include_tasks = set(args.task or [])
    task_dirs = sorted(p for p in root.iterdir() if p.is_dir() and (not include_tasks or p.name in include_tasks))
    task_to_id = {p.name: i for i, p in enumerate(task_dirs)}
    if not task_to_id:
        raise RuntimeError(f"No task directories selected under {root}")

    scene_bounds = tuple(float(x) for x in args.scene_bounds)
    future_video_uses_episode_last = args.future_video_end == "episode_last"
    (
        meta_paths,
        clean_keypoints_by_episode,
        split_by_episode,
        manifest_info_by_episode,
    ) = select_metadata_paths(args, root, include_tasks)
    if not meta_paths:
        raise RuntimeError(f"No metadata.json files selected under {root}")

    replays = {
        "key_replay": make_replay(),
        "ordinary_replay": make_replay(),
    }
    skipped = Counter()
    per_task_episodes = Counter()

    for episode_counter, meta_path in enumerate(meta_paths, start=1):
        ep_dir = meta_path.parent
        task, variation, _, episode = ep_dir.relative_to(root).parts
        if task not in task_to_id:
            continue
        per_task_episodes[task] += 1

        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        low_dim_path = ep_dir / "low_dim_obs.pkl"
        if not low_dim_path.exists():
            if args.skip_missing_low_dim:
                skipped["missing_low_dim"] += 1
                continue
            raise FileNotFoundError(low_dim_path)
        observations = load_observations(low_dim_path)
        ee_pose = np.asarray([obs.gripper_pose for obs in observations], dtype=np.float64)
        ee_pose[:, 3:7] = positive_real_quat(ee_pose[:, 3:7])
        episode_key = str(ep_dir.resolve())
        manifest_info = manifest_info_by_episode.get(episode_key, {})
        gripper_target_source = args.gripper_target_source
        if gripper_target_source == "manifest":
            gripper_target_source = manifest_info.get("gripper_target_source", "obs_state_095")
        gripper_open = gripper_action_targets(observations, gripper_target_source)

        num_frames = int(metadata["num_frames"])
        if len(observations) != num_frames:
            raise ValueError(f"{ep_dir}: low_dim length {len(observations)} != num_frames {num_frames}")

        keypoints = clean_keypoints_for_episode(clean_keypoints_by_episode.get(str(ep_dir.resolve())), num_frames)
        points = [0] + keypoints
        points = sorted(set(int(x) for x in points if 0 <= int(x) < num_frames))
        if len(points) < 2:
            skipped["too_few_keypoints"] += 1
            continue

        split = split_by_episode.get(episode_key)
        if split is None:
            split = split_for_episode(task, variation, episode, args.val_ratio)
        split_id = 0 if split == "train" else 1
        task_instruction = episode_task_instruction(metadata, task)
        ignore_collision = collision_for_task(task, args.default_ignore_collision)

        for point_idx in range(len(points) - 1):
            current = int(points[point_idx])
            target_frame = int(points[point_idx + 1])
            if target_frame <= current:
                skipped["non_forward_key_pair"] += 1
                continue
            target = action_for_target(
                ee_pose,
                gripper_open,
                target_frame,
                scene_bounds,
                args.xyz_bins,
                args.rotation_resolution,
            )
            xyz_delta = float(np.linalg.norm(ee_pose[target_frame, :3] - ee_pose[current, :3]))
            record = base_record(
                row_idx=0,
                replay_name="key_replay",
                task=task,
                task_id=task_to_id[task],
                variation=variation,
                episode=episode,
                ep_dir=ep_dir,
                num_frames=num_frames,
                split=split,
                task_instruction=task_instruction,
                current_frame=current,
                target_frame=target_frame,
                source_keypoint_frame=current,
                keypoint_idx=point_idx,
                sample_kind="keypoint_to_keypoint" if point_idx > 0 else "reset_to_keypoint",
                video_horizon=args.video_horizon,
                future_video_end_frame=num_frames - 1 if future_video_uses_episode_last else target_frame,
            )
            record["motion_saliency_xyz_delta"] = xyz_delta
            append_sample(replays["key_replay"], record, target, ignore_collision, split_id, task_to_id[task])

        next_keypoint_idx = 1
        start = max(int(args.sample_every_n), 1)
        for current in range(start, num_frames - 1):
            if current % int(args.sample_every_n) != 0:
                continue
            while next_keypoint_idx < len(points) and current >= int(points[next_keypoint_idx]):
                next_keypoint_idx += 1
            if next_keypoint_idx >= len(points):
                break
            target_frame = int(points[next_keypoint_idx])
            if target_frame - current <= int(args.ordinary_skip_within_n):
                skipped["ordinary_too_close_to_keypoint"] += 1
                continue
            xyz_delta = float(np.linalg.norm(ee_pose[target_frame, :3] - ee_pose[current, :3]))
            if xyz_delta < float(args.ordinary_min_xyz_delta):
                skipped["ordinary_low_xyz_delta"] += 1
                continue
            source_keypoint = int(points[next_keypoint_idx - 1])
            target = action_for_target(
                ee_pose,
                gripper_open,
                target_frame,
                scene_bounds,
                args.xyz_bins,
                args.rotation_resolution,
            )
            record = base_record(
                row_idx=0,
                replay_name="ordinary_replay",
                task=task,
                task_id=task_to_id[task],
                variation=variation,
                episode=episode,
                ep_dir=ep_dir,
                num_frames=num_frames,
                split=split,
                task_instruction=task_instruction,
                current_frame=current,
                target_frame=target_frame,
                source_keypoint_frame=source_keypoint,
                keypoint_idx=next_keypoint_idx - 1,
                sample_kind="ordinary_to_next_keypoint",
                video_horizon=args.video_horizon,
                future_video_end_frame=num_frames - 1 if future_video_uses_episode_last else target_frame,
            )
            record["motion_saliency_xyz_delta"] = xyz_delta
            append_sample(replays["ordinary_replay"], record, target, ignore_collision, split_id, task_to_id[task])

        if episode_counter % args.progress_every == 0:
            print(
                "processed_episodes="
                f"{episode_counter}/{len(meta_paths)} "
                f"key={len(replays['key_replay']['records'])} "
                f"ordinary={len(replays['ordinary_replay']['records'])}",
                flush=True,
            )

    replay_summaries = {
        name: write_replay(out_dir, name, replay, args, root, task_to_id, scene_bounds)
        for name, replay in replays.items()
    }
    summary = {
        "root": str(root),
        "out_dir": str(out_dir),
        "included_tasks": sorted(include_tasks),
        "tasks": sorted(task_to_id),
        "task_to_id": task_to_id,
        "future_video_end": args.future_video_end,
        "num_episodes": len(meta_paths),
        "per_task_episodes": dict(sorted((k, int(v)) for k, v in per_task_episodes.items())),
        "skipped": dict(sorted((k, int(v)) for k, v in skipped.items())),
        "replays": replay_summaries,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--task", action="append", default=None)
    parser.add_argument("--episode-manifest", default=None)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--max-episodes-per-task", type=int, default=None)
    parser.add_argument("--skip-missing-low-dim", action="store_true")
    parser.add_argument("--sample-every-n", type=int, default=10)
    parser.add_argument("--ordinary-skip-within-n", type=int, default=10)
    parser.add_argument(
        "--ordinary-min-xyz-delta",
        type=float,
        default=0.01,
        help="Drop ordinary->keypoint samples whose target-current EE xyz distance is below this many meters.",
    )
    parser.add_argument("--xyz-bins", type=int, default=100)
    parser.add_argument("--rotation-resolution", type=int, default=5)
    parser.add_argument("--scene-bounds", type=float, nargs=6, default=list(DEFAULT_SCENE_BOUNDS))
    parser.add_argument("--default-ignore-collision", type=int, choices=(0, 1), default=0)
    parser.add_argument("--video-horizon", type=int, default=15)
    parser.add_argument(
        "--future-video-end",
        choices=("target_keypoint", "episode_last"),
        default="target_keypoint",
        help=(
            "End frame used to sample residual future video tokens. Action targets still "
            "point to the next keypoint; this only changes residual_video_image_paths."
        ),
    )
    parser.add_argument(
        "--gripper-target-source",
        choices=("obs_state", "obs_state_095", "action_command", "manifest"),
        default="obs_state_095",
        help=(
            "Signal used for the gripper component of cached action targets. "
            "manifest reads gripper_target_source from each episode-manifest row, "
            "which is useful for task-wise hybrid replay protocols."
        ),
    )
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()
    if args.sample_every_n <= 0:
        raise ValueError("--sample-every-n must be positive")
    if args.xyz_bins <= 1:
        raise ValueError("--xyz-bins must be > 1")
    if 360 % int(args.rotation_resolution) != 0:
        raise ValueError("--rotation-resolution must divide 360")
    build_cache(args)


if __name__ == "__main__":
    main()
