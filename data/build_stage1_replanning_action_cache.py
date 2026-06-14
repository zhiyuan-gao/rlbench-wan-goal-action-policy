#!/usr/bin/env python3

import argparse
import hashlib
import json
import pickle
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np


VIEWS = ("front_rgb", "left_shoulder_rgb", "right_shoulder_rgb")
SELECTED1500_RGB_SUBDIRS = {
    "all200": ("local200", "rgb3_keyframes_intervals"),
    "local200": ("local200", "rgb3_keyframes_intervals"),
    "all400": ("remote400", "rgb3_keyframes_intervals"),
    "remote400": ("remote400", "rgb3_keyframes_intervals"),
}
SELECTED1500_LOWDIM_SUBDIRS = {
    "all200": ("local200", "nonimage_metadata"),
    "local200": ("local200", "nonimage_metadata"),
    "all400": ("remote400", "nonimage_metadata"),
    "remote400": ("remote400", "nonimage_metadata"),
}


class DummyRlbenchObject:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.state = state


class LooseUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("rlbench") or module.startswith("pyrep"):
            return DummyRlbenchObject
        return super().find_class(module, name)


def load_observations(path):
    with path.open("rb") as f:
        demo = LooseUnpickler(f).load()
    if not hasattr(demo, "_observations"):
        raise ValueError(f"{path} does not contain a Demo-like object")
    return demo._observations


def gripper_action_target(obs, source="obs_state_095"):
    if source == "obs_state":
        return float(obs.gripper_open)
    if source == "obs_state_095":
        joint_positions = getattr(obs, "gripper_joint_positions", None)
        if joint_positions is None:
            return float(obs.gripper_open)
        joint_positions = np.asarray(joint_positions, dtype=np.float32)
        if joint_positions.size == 0:
            return float(obs.gripper_open)
        open_amount = float(joint_positions[0]) / 0.04
        return 1.0 if open_amount > 0.95 else 0.0
    if source == "action_command":
        action = getattr(obs, "misc", {}).get("joint_position_action")
        if action is not None:
            return float(np.asarray(action, dtype=np.float32)[-1])
        return float(obs.gripper_open)
    raise ValueError(f"Unknown gripper target source: {source}")


def gripper_action_targets(observations, source="obs_state_095"):
    return np.asarray([gripper_action_target(obs, source) for obs in observations], dtype=np.float32)


def normalize_quat(q):
    q = np.asarray(q, dtype=np.float64)
    return q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None)


def quat_inv(q):
    q = normalize_quat(q)
    out = q.copy()
    out[..., :3] *= -1.0
    return out


def quat_mul(q1, q2):
    q1 = normalize_quat(q1)
    q2 = normalize_quat(q2)
    x1, y1, z1, w1 = np.moveaxis(q1, -1, 0)
    x2, y2, z2, w2 = np.moveaxis(q2, -1, 0)
    return np.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        axis=-1,
    )


def quat_to_rotvec(q):
    q = normalize_quat(q)
    q = np.where(q[..., 3:4] < 0.0, -q, q)
    xyz = q[..., :3]
    w = np.clip(q[..., 3], -1.0, 1.0)
    sin_half = np.linalg.norm(xyz, axis=-1)
    angle = 2.0 * np.arctan2(sin_half, w)
    scale = np.full_like(angle, 2.0)
    np.divide(angle, sin_half, out=scale, where=sin_half > 1e-8)
    return xyz * scale[..., None]


def quat_to_rpy(q):
    q = normalize_quat(q)
    x, y, z, w = np.moveaxis(q, -1, 0)
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch_arg = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(pitch_arg)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.stack([roll, pitch, yaw], axis=-1)


def split_for_episode(task, variation, episode, val_ratio):
    key = f"{task}/{variation}/{episode}".encode("utf-8")
    value = int(hashlib.md5(key).hexdigest(), 16) / float(2**128)
    return "val" if value < val_ratio else "train"


def residual_video_indices(t, end, horizon):
    indices = np.rint(np.linspace(t, end, horizon)).astype(np.int64)
    return np.clip(indices, t, end)


def residual_future_video_indices(t, end, horizon):
    if end <= t:
        return np.full((horizon,), int(end), dtype=np.int64)
    indices = np.rint(np.linspace(t, end, horizon + 1)).astype(np.int64)[1:]
    return np.clip(indices, min(t + 1, end), end)


def episode_task_instruction(metadata, task):
    descriptions = metadata.get("variation_descriptions") or []
    if descriptions:
        return str(descriptions[0]).strip()
    intervals = metadata.get("keyframe_intervals") or []
    for interval in intervals:
        text = str(interval.get("task_instruction", "")).strip()
        if text:
            return text
    return str(task).replace("_", " ")


def episode_goal_frame(metadata, num_frames):
    keyframes = metadata.get("keyframe_indices") or []
    max_frame = max(int(num_frames) - 1, 0)
    if keyframes:
        return min(max(int(keyframes[-1]), 0), max_frame)
    return max_frame


def metadata_keypoints_for_episode(metadata, num_frames):
    max_frame = max(int(num_frames) - 1, 0)
    keypoints = []
    for keypoint in metadata.get("keyframe_indices") or []:
        keypoint = int(keypoint)
        if keypoint <= 0:
            continue
        keypoints.append(min(max(keypoint, 0), max_frame))
    if not keypoints:
        keypoints.append(episode_goal_frame(metadata, num_frames))
    return sorted(set(keypoints))


def iter_anchor_segments(metadata, num_frames, anchor_mode, task):
    if anchor_mode == "keyframe":
        for interval in metadata.get("keyframe_intervals", []):
            yield {
                "segment_idx": int(interval["segment_idx"]),
                "start": int(interval["start_frame_idx"]),
                "end": int(interval["end_frame_idx"]),
                "start_label": interval.get("start_label", ""),
                "end_label": interval.get("end_label", ""),
                "description": interval.get("description", ""),
                "task_instruction": interval.get("task_instruction", ""),
                "task_embedding_text": (
                    f"{interval.get('task_instruction', '').strip()} "
                    f"[SUBTASK] {interval.get('description', '').strip()}"
                ).strip(),
                "anchor_mode": "keyframe",
            }
        return

    if anchor_mode != "terminal":
        raise ValueError(f"Unknown anchor_mode={anchor_mode}")

    task_instruction = episode_task_instruction(metadata, task)
    end = episode_goal_frame(metadata, num_frames)
    yield {
        "segment_idx": 1,
        "start": 0,
        "end": end,
        "start_label": "first_frame",
        "end_label": "last_frame",
        "description": "Complete the task and reach the terminal goal state.",
        "task_instruction": task_instruction,
        "task_embedding_text": task_instruction,
        "anchor_mode": "terminal",
    }


def iter_heuristic_keypoint_segments(metadata, num_frames, task, clean_keypoints):
    task_instruction = episode_task_instruction(metadata, task)
    max_frame = max(int(num_frames) - 1, 0)
    keypoints = []
    for keypoint in clean_keypoints or []:
        keypoint = int(keypoint)
        if keypoint <= 0:
            continue
        keypoints.append(min(max(keypoint, 0), max_frame))
    keypoints = sorted(set(keypoints))
    prev = 0
    segment_idx = 1
    for keypoint in keypoints:
        if keypoint <= prev:
            continue
        yield {
            "segment_idx": segment_idx,
            "start": prev,
            "end": keypoint,
            "start_label": "heuristic_keypoint_start" if prev > 0 else "first_frame",
            "end_label": "heuristic_keypoint",
            "description": "Reach the next heuristic keypoint.",
            "task_instruction": task_instruction,
            "task_embedding_text": task_instruction,
            "anchor_mode": "heuristic_keypoint",
        }
        prev = keypoint
        segment_idx += 1


def make_action_chunk(ee_pose, gripper_open, t, end, horizon):
    action = np.zeros((horizon, 7), dtype=np.float32)
    mask = np.zeros((horizon,), dtype=np.float32)
    for i in range(horizon):
        src = t + i
        dst = src + 1
        if dst > end or dst >= len(ee_pose):
            continue
        p_delta = ee_pose[dst, :3] - ee_pose[src, :3]
        q_delta = quat_mul(ee_pose[dst, 3:7], quat_inv(ee_pose[src, 3:7]))
        r_delta = quat_to_rotvec(q_delta)
        action[i, :3] = p_delta.astype(np.float32)
        action[i, 3:6] = r_delta.astype(np.float32)
        action[i, 6] = float(gripper_open[dst])
        mask[i] = 1.0
    return action, mask


def make_lift3d_delta_action_chunk(ee_pose, gripper_open, t, end, horizon):
    action = np.zeros((horizon, 7), dtype=np.float32)
    mask = np.zeros((horizon,), dtype=np.float32)
    target_rpy = quat_to_rpy(ee_pose[:, 3:7])
    for i in range(horizon):
        src = t + i
        dst = src + 1
        if dst > end or dst >= len(ee_pose):
            continue
        action[i, :3] = (ee_pose[dst, :3] - ee_pose[src, :3]).astype(np.float32)
        action[i, 3:6] = target_rpy[dst].astype(np.float32)
        action[i, 6] = float(gripper_open[dst])
        mask[i] = 1.0
    return action, mask


def make_delta_rpy_action_chunk(ee_pose, gripper_open, t, end, horizon):
    action = np.zeros((horizon, 7), dtype=np.float32)
    mask = np.zeros((horizon,), dtype=np.float32)
    for i in range(horizon):
        src = t + i
        dst = src + 1
        if dst > end or dst >= len(ee_pose):
            continue
        q_delta = quat_mul(ee_pose[dst, 3:7], quat_inv(ee_pose[src, 3:7]))
        action[i, :3] = (ee_pose[dst, :3] - ee_pose[src, :3]).astype(np.float32)
        action[i, 3:6] = quat_to_rpy(q_delta).astype(np.float32)
        action[i, 6] = float(gripper_open[dst])
        mask[i] = 1.0
    return action, mask


def make_lift3d_keypoint_action_chunk(ee_pose, gripper_open, points, point_start_idx, horizon):
    action = np.zeros((horizon, 7), dtype=np.float32)
    mask = np.zeros((horizon,), dtype=np.float32)
    target_rpy = quat_to_rpy(ee_pose[:, 3:7])
    dst_points = []
    for i in range(horizon):
        src_point_idx = point_start_idx + i
        dst_point_idx = src_point_idx + 1
        if dst_point_idx >= len(points):
            continue
        src = int(points[src_point_idx])
        dst = int(points[dst_point_idx])
        action[i, :3] = (ee_pose[dst, :3] - ee_pose[src, :3]).astype(np.float32)
        action[i, 3:6] = target_rpy[dst].astype(np.float32)
        action[i, 6] = float(gripper_open[dst])
        mask[i] = 1.0
        dst_points.append(dst)
    return action, mask, dst_points


def make_delta_rpy_keypoint_action_chunk(ee_pose, gripper_open, points, point_start_idx, horizon):
    action = np.zeros((horizon, 7), dtype=np.float32)
    mask = np.zeros((horizon,), dtype=np.float32)
    dst_points = []
    for i in range(horizon):
        src_point_idx = point_start_idx + i
        dst_point_idx = src_point_idx + 1
        if dst_point_idx >= len(points):
            continue
        src = int(points[src_point_idx])
        dst = int(points[dst_point_idx])
        if src >= len(ee_pose) or dst >= len(ee_pose):
            continue
        q_delta = quat_mul(ee_pose[dst, 3:7], quat_inv(ee_pose[src, 3:7]))
        action[i, :3] = (ee_pose[dst, :3] - ee_pose[src, :3]).astype(np.float32)
        action[i, 3:6] = quat_to_rpy(q_delta).astype(np.float32)
        action[i, 6] = float(gripper_open[dst])
        mask[i] = 1.0
        dst_points.append(dst)
    return action, mask, dst_points


def make_lift3d_current_to_keypoint_action_chunk(ee_pose, gripper_open, current, points, next_point_idx, horizon):
    action = np.zeros((horizon, 7), dtype=np.float32)
    mask = np.zeros((horizon,), dtype=np.float32)
    target_rpy = quat_to_rpy(ee_pose[:, 3:7])
    dst_points = []
    for i in range(horizon):
        dst_point_idx = next_point_idx + i
        if dst_point_idx >= len(points):
            continue
        dst = int(points[dst_point_idx])
        src = int(current) if i == 0 else int(points[dst_point_idx - 1])
        if dst <= src or src >= len(ee_pose) or dst >= len(ee_pose):
            continue
        action[i, :3] = (ee_pose[dst, :3] - ee_pose[src, :3]).astype(np.float32)
        action[i, 3:6] = target_rpy[dst].astype(np.float32)
        action[i, 6] = float(gripper_open[dst])
        mask[i] = 1.0
        dst_points.append(dst)
    return action, mask, dst_points


def make_delta_rpy_current_to_keypoint_action_chunk(ee_pose, gripper_open, current, points, next_point_idx, horizon):
    action = np.zeros((horizon, 7), dtype=np.float32)
    mask = np.zeros((horizon,), dtype=np.float32)
    dst_points = []
    for i in range(horizon):
        dst_point_idx = next_point_idx + i
        if dst_point_idx >= len(points):
            continue
        dst = int(points[dst_point_idx])
        src = int(current) if i == 0 else int(points[dst_point_idx - 1])
        if dst <= src or src >= len(ee_pose) or dst >= len(ee_pose):
            continue
        q_delta = quat_mul(ee_pose[dst, 3:7], quat_inv(ee_pose[src, 3:7]))
        action[i, :3] = (ee_pose[dst, :3] - ee_pose[src, :3]).astype(np.float32)
        action[i, 3:6] = quat_to_rpy(q_delta).astype(np.float32)
        action[i, 6] = float(gripper_open[dst])
        mask[i] = 1.0
        dst_points.append(dst)
    return action, mask, dst_points


def make_absolute_rpy_keypoint_action_chunk(ee_pose, gripper_open, points, point_start_idx, horizon):
    action = np.zeros((horizon, 7), dtype=np.float32)
    mask = np.zeros((horizon,), dtype=np.float32)
    target_rpy = quat_to_rpy(ee_pose[:, 3:7])
    dst_points = []
    for i in range(horizon):
        dst_point_idx = point_start_idx + i + 1
        if dst_point_idx >= len(points):
            continue
        dst = int(points[dst_point_idx])
        if dst >= len(ee_pose):
            continue
        action[i, :3] = ee_pose[dst, :3].astype(np.float32)
        action[i, 3:6] = target_rpy[dst].astype(np.float32)
        action[i, 6] = float(gripper_open[dst])
        mask[i] = 1.0
        dst_points.append(dst)
    return action, mask, dst_points


def make_absolute_rotvec_keypoint_action_chunk(ee_pose, gripper_open, points, point_start_idx, horizon):
    action = np.zeros((horizon, 7), dtype=np.float32)
    mask = np.zeros((horizon,), dtype=np.float32)
    dst_points = []
    for i in range(horizon):
        dst_point_idx = point_start_idx + i + 1
        if dst_point_idx >= len(points):
            continue
        dst = int(points[dst_point_idx])
        if dst >= len(ee_pose):
            continue
        action[i, :3] = ee_pose[dst, :3].astype(np.float32)
        action[i, 3:6] = quat_to_rotvec(ee_pose[dst, 3:7]).astype(np.float32)
        action[i, 6] = float(gripper_open[dst])
        mask[i] = 1.0
        dst_points.append(dst)
    return action, mask, dst_points


def make_absolute_rpy_current_to_keypoint_action_chunk(ee_pose, gripper_open, current, points, next_point_idx, horizon):
    action = np.zeros((horizon, 7), dtype=np.float32)
    mask = np.zeros((horizon,), dtype=np.float32)
    target_rpy = quat_to_rpy(ee_pose[:, 3:7])
    dst_points = []
    for i in range(horizon):
        dst_point_idx = next_point_idx + i
        if dst_point_idx >= len(points):
            continue
        dst = int(points[dst_point_idx])
        src = int(current) if i == 0 else int(points[dst_point_idx - 1])
        if dst <= src or dst >= len(ee_pose):
            continue
        action[i, :3] = ee_pose[dst, :3].astype(np.float32)
        action[i, 3:6] = target_rpy[dst].astype(np.float32)
        action[i, 6] = float(gripper_open[dst])
        mask[i] = 1.0
        dst_points.append(dst)
    return action, mask, dst_points


def make_absolute_rotvec_current_to_keypoint_action_chunk(ee_pose, gripper_open, current, points, next_point_idx, horizon):
    action = np.zeros((horizon, 7), dtype=np.float32)
    mask = np.zeros((horizon,), dtype=np.float32)
    dst_points = []
    for i in range(horizon):
        dst_point_idx = next_point_idx + i
        if dst_point_idx >= len(points):
            continue
        dst = int(points[dst_point_idx])
        src = int(current) if i == 0 else int(points[dst_point_idx - 1])
        if dst <= src or dst >= len(ee_pose):
            continue
        action[i, :3] = ee_pose[dst, :3].astype(np.float32)
        action[i, 3:6] = quat_to_rotvec(ee_pose[dst, 3:7]).astype(np.float32)
        action[i, 6] = float(gripper_open[dst])
        mask[i] = 1.0
        dst_points.append(dst)
    return action, mask, dst_points


def keypoint_current_samples(segment_start, next_keypoint, sample_every_n):
    segment_start = int(segment_start)
    next_keypoint = int(next_keypoint)
    if sample_every_n is None or int(sample_every_n) <= 0:
        return [segment_start]
    samples = list(range(segment_start, next_keypoint, int(sample_every_n)))
    if not samples or samples[0] != segment_start:
        samples.insert(0, segment_start)
    return sorted(set(int(x) for x in samples if segment_start <= int(x) < next_keypoint))


def demo_global_keypoint_samples(points, num_frames, sample_every_n):
    points = [int(x) for x in points]
    if len(points) < 2:
        return []
    samples = {}

    def add_current(current, source):
        current = int(current)
        for next_point_idx in range(1, len(points)):
            if current < points[next_point_idx]:
                segment_start = points[next_point_idx - 1]
                is_eval = current == segment_start
                use_for_training = source == "global"
                old = samples.get(current)
                if old is None:
                    samples[current] = (next_point_idx - 1, is_eval, use_for_training)
                else:
                    old_point_i, old_is_eval, old_use_for_training = old
                    samples[current] = (
                        old_point_i,
                        bool(old_is_eval or is_eval),
                        bool(old_use_for_training or use_for_training),
                    )
                return

    if sample_every_n is None or int(sample_every_n) <= 0:
        for current in points[:-1]:
            add_current(current, "global")
    else:
        for current in range(0, max(int(num_frames) - 1, 0), int(sample_every_n)):
            add_current(current, "global")
        for current in points[:-1]:
            add_current(current, "rollout")

    return [
        (current, point_i, is_eval, use_for_training)
        for current, (point_i, is_eval, use_for_training) in sorted(samples.items())
    ]


def make_absolute_action_chunk(ee_pose, gripper_open, t, end, horizon):
    action = np.zeros((horizon, 8), dtype=np.float32)
    mask = np.zeros((horizon,), dtype=np.float32)
    for i in range(horizon):
        dst = t + i + 1
        if dst > end or dst >= len(ee_pose):
            continue
        action[i, :7] = ee_pose[dst].astype(np.float32)
        action[i, 7] = float(gripper_open[dst])
        mask[i] = 1.0
    return action, mask


def make_absolute_rotvec_action_chunk(ee_pose, gripper_open, t, end, horizon):
    action = np.zeros((horizon, 7), dtype=np.float32)
    mask = np.zeros((horizon,), dtype=np.float32)
    for i in range(horizon):
        dst = t + i + 1
        if dst > end or dst >= len(ee_pose):
            continue
        action[i, :3] = ee_pose[dst, :3].astype(np.float32)
        action[i, 3:6] = quat_to_rotvec(ee_pose[dst, 3:7]).astype(np.float32)
        action[i, 6] = float(gripper_open[dst])
        mask[i] = 1.0
    return action, mask


def make_absolute_rpy_action_chunk(ee_pose, gripper_open, t, end, horizon):
    action = np.zeros((horizon, 7), dtype=np.float32)
    mask = np.zeros((horizon,), dtype=np.float32)
    target_rpy = quat_to_rpy(ee_pose[:, 3:7])
    for i in range(horizon):
        dst = t + i + 1
        if dst > end or dst >= len(ee_pose):
            continue
        action[i, :3] = ee_pose[dst, :3].astype(np.float32)
        action[i, 3:6] = target_rpy[dst].astype(np.float32)
        action[i, 6] = float(gripper_open[dst])
        mask[i] = 1.0
    return action, mask


def image_path(ep_dir, view, frame_idx):
    return ep_dir / view / f"{int(frame_idx)}.png"


def optional_resolved_path(value):
    if value is None:
        return None
    value = str(value).strip()
    if not value:
        return None
    return Path(value).resolve()


def selected1500_bundle_roots(root, args):
    """Return source-bundle -> (rgb_root, lowdim_root) for selected1500-style layouts."""
    root = Path(root).resolve()
    explicit_rgb = {
        "all200": optional_resolved_path(args.rgb_root_200),
        "local200": optional_resolved_path(args.rgb_root_200),
        "all400": optional_resolved_path(args.rgb_root_400),
        "remote400": optional_resolved_path(args.rgb_root_400),
    }
    explicit_lowdim = {
        "all200": optional_resolved_path(args.lowdim_root_200),
        "local200": optional_resolved_path(args.lowdim_root_200),
        "all400": optional_resolved_path(args.lowdim_root_400),
        "remote400": optional_resolved_path(args.lowdim_root_400),
    }
    roots = {}
    for bundle, subdirs in SELECTED1500_RGB_SUBDIRS.items():
        rgb_root = explicit_rgb.get(bundle)
        if rgb_root is None:
            candidate = root.joinpath(*subdirs)
            rgb_root = candidate.resolve() if candidate.exists() else None
        lowdim_root = explicit_lowdim.get(bundle)
        if lowdim_root is None:
            candidate = root.joinpath(*SELECTED1500_LOWDIM_SUBDIRS[bundle])
            lowdim_root = candidate.resolve() if candidate.exists() else None
        if rgb_root is not None:
            roots[bundle] = (rgb_root, lowdim_root)
    return roots


def task_names_from_roots(root, args, include_tasks, exclude_tasks):
    selected_roots = selected1500_bundle_roots(root, args)
    scan_roots = sorted({pair[0] for pair in selected_roots.values() if pair[0] is not None})
    if not scan_roots:
        scan_roots = [Path(root).resolve()]
    task_names = sorted(
        {
            p.name
            for scan_root in scan_roots
            if scan_root.exists()
            for p in scan_root.iterdir()
            if p.is_dir()
            and p.name not in exclude_tasks
            and (not include_tasks or p.name in include_tasks)
        }
    )
    if not task_names:
        raise RuntimeError(f"No task directories selected under {root}")
    return task_names, selected_roots


def manifest_bundle(row):
    bundle = str(row.get("source_bundle") or row.get("source_dataset_id") or "").strip()
    if bundle in ("all200", "local200"):
        return "all200"
    if bundle in ("all400", "remote400"):
        return "all400"
    return bundle


def episode_dirs_from_manifest_row(row, root, selected_roots):
    episode_dir_value = row.get("episode_dir")
    ep_dir = Path(episode_dir_value).resolve() if episode_dir_value else None
    if ep_dir is not None and ep_dir.exists():
        return ep_dir, ep_dir

    rel = Path(row["task"]) / row["variation"] / "episodes" / row["episode"]
    bundle = manifest_bundle(row)
    if bundle in selected_roots:
        rgb_root, lowdim_root = selected_roots[bundle]
        rgb_ep_dir = rgb_root / rel
        lowdim_ep_dir = (lowdim_root / rel) if lowdim_root is not None else rgb_ep_dir
        return rgb_ep_dir.resolve(), lowdim_ep_dir.resolve()
    ep_dir = Path(root).resolve() / rel
    return ep_dir.resolve(), ep_dir.resolve()


def infer_episode_identity(ep_dir, root, selected_roots, manifest_info):
    if manifest_info:
        return str(manifest_info["task"]), str(manifest_info["variation"]), str(manifest_info["episode"])
    roots = [Path(root).resolve()] + [pair[0] for pair in selected_roots.values() if pair[0] is not None]
    for base in roots:
        try:
            parts = ep_dir.relative_to(base).parts
        except ValueError:
            continue
        if len(parts) >= 4 and parts[-2] == "episodes":
            return parts[-4], parts[-3], parts[-1]
    raise ValueError(f"Cannot infer task/variation/episode for {ep_dir}")


def clean_keypoints_for_episode(clean_keypoints, num_frames):
    max_frame = max(int(num_frames) - 1, 0)
    keypoints = []
    for keypoint in clean_keypoints or []:
        keypoint = int(keypoint)
        if keypoint <= 0:
            continue
        keypoints.append(min(max(keypoint, 0), max_frame))
    return sorted(set(keypoints))


def source_keypoints_for_episode(source, metadata, clean_keypoints, num_frames):
    if source == "heuristic_keypoint":
        return clean_keypoints_for_episode(clean_keypoints, num_frames)
    if source == "metadata_keyframe":
        return metadata_keypoints_for_episode(metadata, num_frames)
    if source == "pnp_semantic_short":
        heuristic = clean_keypoints_for_episode(clean_keypoints, num_frames)
        task = str(metadata.get("task", ""))
        if task == "meat_off_grill" and len(heuristic) >= 5:
            # grasp, post-grasp lift/clear, final release
            return [heuristic[i] for i in (1, 2, 4)]
        if task == "put_money_in_safe" and len(heuristic) >= 5:
            # grasp, carry/intermediate, pre-release placement, release
            return [heuristic[i] for i in (1, 2, 3, 4)]
        if task == "put_item_in_drawer" and len(heuristic) >= 9:
            # grasp drawer handle, drawer open, grasp block, place pose, final release
            return [heuristic[i] for i in (1, 2, 5, 7, 8)]
        return heuristic
    raise ValueError(f"Unknown keypoint source: {source}")


def event_grouping_keypoints_for_episode(task, clean_keypoints, num_frames):
    keypoints = clean_keypoints_for_episode(clean_keypoints, num_frames)
    if task == "reach_and_drag":
        return [point for point in keypoints if point > 10]
    return keypoints


def metadata_keyframe_boundaries(metadata, num_frames):
    max_frame = max(int(num_frames) - 1, 0)
    keyframes = []
    for keyframe in metadata.get("keyframe_indices") or []:
        keyframe = min(max(int(keyframe), 0), max_frame)
        keyframes.append(keyframe)
    if not keyframes:
        keyframes = [0, episode_goal_frame(metadata, num_frames)]
    if keyframes[0] != 0:
        keyframes.insert(0, 0)
    return sorted(set(keyframes))


def adjusted_event_boundaries(task, metadata, clean_keypoints, num_frames, manifest_info=None):
    """Return event boundaries plus the source rule used to create them."""
    manifest_info = manifest_info or {}
    manifest_boundaries = manifest_info.get("event_keyframes_adjusted")
    if manifest_boundaries:
        max_frame = max(int(num_frames) - 1, 0)
        boundaries = sorted(set(min(max(int(x), 0), max_frame) for x in manifest_boundaries))
        if boundaries and boundaries[0] != 0:
            boundaries.insert(0, 0)
        if len(boundaries) >= 2:
            keypoints = clean_keypoints_for_episode(
                manifest_info.get("event_all_grouping_keypoints")
                or manifest_info.get("clean_keypoints")
                or manifest_info.get("keypoints")
                or clean_keypoints,
                num_frames,
            )
            return boundaries, "manifest_event_keyframes_adjusted", keypoints

    keypoints = event_grouping_keypoints_for_episode(task, clean_keypoints, num_frames)
    source = "metadata_original"
    if task == "push_buttons" and len(keypoints) in (2, 4, 6):
        source = "heuristic_repartition_push_buttons_2wp_per_button"
        return [0] + [keypoints[i] for i in range(1, len(keypoints), 2)], source, keypoints
    if task == "turn_tap" and len(keypoints) == 2:
        source = "heuristic_repartition_turn_tap_1wp_1wp"
        return [0, keypoints[0], keypoints[-1]], source, keypoints
    if task == "put_groceries_in_cupboard" and len(keypoints) >= 5:
        source = "heuristic_repartition_put_groceries_2wp_then_rest"
        return [0, keypoints[1], keypoints[-1]], source, keypoints
    if task == "reach_and_drag" and len(keypoints) == 6:
        source = "heuristic_repartition_reach_drag_2_3_1"
        return [0, keypoints[1], keypoints[4], keypoints[-1]], source, keypoints
    return metadata_keyframe_boundaries(metadata, num_frames), source, keypoints


def event_description_for_idx(metadata, event_idx, manifest_info=None):
    manifest_info = manifest_info or {}
    event_idx = int(event_idx)
    manifest_descriptions = manifest_info.get("event_descriptions") or []
    manifest_task_instructions = manifest_info.get("event_task_instructions") or []
    if 0 <= event_idx < max(len(manifest_descriptions), len(manifest_task_instructions)):
        return {
            "description": str(manifest_descriptions[event_idx]).strip()
            if event_idx < len(manifest_descriptions)
            else "",
            "task_instruction": str(manifest_task_instructions[event_idx]).strip()
            if event_idx < len(manifest_task_instructions)
            else "",
            "start_label": "",
            "end_label": "",
        }
    intervals = metadata.get("keyframe_intervals") or []
    if 0 <= event_idx < len(intervals):
        interval = intervals[event_idx]
        return {
            "description": interval.get("description", ""),
            "task_instruction": interval.get("task_instruction", ""),
            "start_label": interval.get("start_label", ""),
            "end_label": interval.get("end_label", ""),
        }
    return {
        "description": "",
        "task_instruction": "",
        "start_label": "",
        "end_label": "",
    }


def keypoints_in_event(keypoints, start, end):
    start = int(start)
    end = int(end)
    return [int(point) for point in keypoints if start < int(point) <= end]


def event_training_current_samples(event_start, event_points, sample_every_n):
    """Return extra current frames inside an event that still have future waypoint targets."""
    event_start = int(event_start)
    event_points = [int(point) for point in event_points]
    if not event_points:
        return []
    final_action_point = int(event_points[-1])
    samples = {}

    # If evaluation executes only part of an event, the next policy call can land
    # exactly on an intermediate waypoint. Train those replan states explicitly.
    for point in event_points[:-1]:
        if event_start < int(point) < final_action_point:
            samples[int(point)] = "event_replan_keypoint"

    if sample_every_n is not None and int(sample_every_n) > 0:
        every_n = int(sample_every_n)
        for current in range(event_start + 1, final_action_point):
            if current % every_n == 0:
                samples.setdefault(int(current), "event_ordinary_frame")

    return sorted(samples.items())


def repeat_last_padding(action, mask):
    valid = int(mask.sum())
    if valid <= 0 or valid >= len(mask):
        return action
    action[valid:] = action[valid - 1]
    return action


def make_lift3d_event_keypoint_action_chunk(ee_pose, gripper_open, current, dst_points, horizon):
    action = np.zeros((horizon, 7), dtype=np.float32)
    mask = np.zeros((horizon,), dtype=np.float32)
    target_rpy = quat_to_rpy(ee_pose[:, 3:7])
    used_points = []
    prev = int(current)
    for i, dst in enumerate(dst_points[:horizon]):
        dst = int(dst)
        if dst <= prev or dst >= len(ee_pose):
            prev = max(prev, dst)
            continue
        action[i, :3] = (ee_pose[dst, :3] - ee_pose[prev, :3]).astype(np.float32)
        action[i, 3:6] = target_rpy[dst].astype(np.float32)
        action[i, 6] = float(gripper_open[dst])
        mask[i] = 1.0
        used_points.append(dst)
        prev = dst
    return repeat_last_padding(action, mask), mask, used_points


def make_delta_rpy_event_keypoint_action_chunk(ee_pose, gripper_open, current, dst_points, horizon):
    action = np.zeros((horizon, 7), dtype=np.float32)
    mask = np.zeros((horizon,), dtype=np.float32)
    used_points = []
    prev = int(current)
    for i, dst in enumerate(dst_points[:horizon]):
        dst = int(dst)
        if dst <= prev or dst >= len(ee_pose):
            prev = max(prev, dst)
            continue
        q_delta = quat_mul(ee_pose[dst, 3:7], quat_inv(ee_pose[prev, 3:7]))
        action[i, :3] = (ee_pose[dst, :3] - ee_pose[prev, :3]).astype(np.float32)
        action[i, 3:6] = quat_to_rpy(q_delta).astype(np.float32)
        action[i, 6] = float(gripper_open[dst])
        mask[i] = 1.0
        used_points.append(dst)
        prev = dst
    return repeat_last_padding(action, mask), mask, used_points


def make_absolute_rpy_event_keypoint_action_chunk(ee_pose, gripper_open, current, dst_points, horizon):
    action = np.zeros((horizon, 7), dtype=np.float32)
    mask = np.zeros((horizon,), dtype=np.float32)
    target_rpy = quat_to_rpy(ee_pose[:, 3:7])
    used_points = []
    prev = int(current)
    for i, dst in enumerate(dst_points[:horizon]):
        dst = int(dst)
        if dst <= prev or dst >= len(ee_pose):
            prev = max(prev, dst)
            continue
        action[i, :3] = ee_pose[dst, :3].astype(np.float32)
        action[i, 3:6] = target_rpy[dst].astype(np.float32)
        action[i, 6] = float(gripper_open[dst])
        mask[i] = 1.0
        used_points.append(dst)
        prev = dst
    return repeat_last_padding(action, mask), mask, used_points


def make_absolute_rotvec_event_keypoint_action_chunk(ee_pose, gripper_open, current, dst_points, horizon):
    action = np.zeros((horizon, 7), dtype=np.float32)
    mask = np.zeros((horizon,), dtype=np.float32)
    used_points = []
    prev = int(current)
    for i, dst in enumerate(dst_points[:horizon]):
        dst = int(dst)
        if dst <= prev or dst >= len(ee_pose):
            prev = max(prev, dst)
            continue
        action[i, :3] = ee_pose[dst, :3].astype(np.float32)
        action[i, 3:6] = quat_to_rotvec(ee_pose[dst, 3:7]).astype(np.float32)
        action[i, 6] = float(gripper_open[dst])
        mask[i] = 1.0
        used_points.append(dst)
        prev = dst
    return repeat_last_padding(action, mask), mask, used_points


def process_keypoint_points(
    points,
    ee_pose,
    gripper_open,
    mode,
    short_contact_max_interval,
    short_contact_xy_threshold,
    short_contact_min_z_drop,
):
    points = [int(x) for x in points]
    if mode == "none" or len(points) <= 2:
        return points, []

    removed = []
    remove_indices = set()
    for idx in range(1, len(points) - 1):
        src = points[idx]
        dst = points[idx + 1]
        if dst <= src:
            continue
        reasons = []
        src_grip = float(gripper_open[src])
        dst_grip = float(gripper_open[dst])
        gripper_changed = int(round(src_grip)) != int(round(dst_grip))
        if mode in ("gripper", "gripper_and_short_contact") and gripper_changed:
            reasons.append("gripper_change")

        if mode in ("short_contact", "gripper_and_short_contact"):
            delta_xyz = np.asarray(ee_pose[dst, :3] - ee_pose[src, :3], dtype=np.float64)
            xy_delta = float(np.linalg.norm(delta_xyz[:2]))
            z_drop = float(-delta_xyz[2])
            gripper_same = not gripper_changed
            is_short = (dst - src) <= int(short_contact_max_interval)
            is_contact = (
                gripper_same
                and is_short
                and xy_delta <= float(short_contact_xy_threshold)
                and z_drop >= float(short_contact_min_z_drop)
            )
            if is_contact:
                reasons.append("short_contact_z_down")

        if reasons:
            remove_indices.add(idx)
            removed.append(
                {
                    "removed_frame_idx": int(src),
                    "merge_target_frame_idx": int(dst),
                    "interval_length": int(dst - src),
                    "reasons": reasons,
                }
            )

    processed = [point for idx, point in enumerate(points) if idx not in remove_indices]
    if len(processed) < 2:
        return points, []
    return processed, removed


def first_point_after(current, points):
    current = int(current)
    for point in points:
        point = int(point)
        if point > current:
            return point
    return None


def read_episode_manifest(path, include_tasks, max_episodes, max_episodes_per_task):
    manifest_path = Path(path).resolve()
    rows = []
    per_task = defaultdict(int)
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            task = row.get("task")
            if include_tasks and task not in include_tasks:
                continue
            if max_episodes is not None and len(rows) >= max_episodes:
                break
            if max_episodes_per_task is not None and per_task[task] >= max_episodes_per_task:
                continue
            rows.append(row)
            per_task[task] += 1
    if not rows:
        raise RuntimeError(f"No rows selected from episode manifest: {manifest_path}")
    return rows


def build_cache(args):
    root = Path(args.root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    exclude_tasks = set(args.exclude_task)
    include_tasks = set(args.task or [])
    task_names, selected_roots = task_names_from_roots(root, args, include_tasks, exclude_tasks)
    task_to_id = {name: i for i, name in enumerate(task_names)}

    records = []
    actions = []
    masks = []
    splits = []
    task_ids = []
    interval_lengths = []
    current_frame_indices = []
    subgoal_frame_indices = []
    video_frame_indices = []
    use_for_training_flags = []
    future_interval_lengths = []
    unique_future_frame_counts = []
    duplicate_future_frame_counts = []
    keypoint_merge_stats = Counter()
    future_keypoint_merge_stats = Counter()
    keypoint_count_before = []
    keypoint_count_after = []
    future_keypoint_count_after = []
    event_boundary_source_stats = Counter()
    event_waypoint_count_stats = Counter()
    event_remaining_waypoint_count_stats = Counter()
    event_training_current_source_stats = Counter()

    clean_keypoints_by_episode = {}
    split_by_episode = {}
    manifest_info_by_episode = {}
    low_dim_path_by_episode = {}
    if args.episode_manifest:
        manifest_rows = read_episode_manifest(
            args.episode_manifest,
            include_tasks,
            args.max_episodes,
            args.max_episodes_per_task,
        )
        meta_paths = []
        for row in manifest_rows:
            ep_dir, lowdim_ep_dir = episode_dirs_from_manifest_row(row, root, selected_roots)
            meta_path = ep_dir / "metadata.json"
            if not meta_path.exists():
                raise FileNotFoundError(meta_path)
            meta_paths.append(meta_path)
            episode_key = str(ep_dir.resolve())
            manifest_info_by_episode[episode_key] = dict(row)
            clean_keypoints_by_episode[episode_key] = list(
                row.get("event_all_grouping_keypoints")
                or row.get("clean_keypoints")
                or row.get("keypoints")
                or row.get("raw_keypoints")
                or []
            )
            low_dim_path_by_episode[episode_key] = lowdim_ep_dir / "low_dim_obs.pkl"
            split = None if args.ignore_manifest_split else row.get("split")
            if split is not None:
                if split not in ("train", "val", "test"):
                    raise ValueError(f"{ep_dir}: manifest split must be train/val/test, got {split!r}")
                split_by_episode[episode_key] = split
    else:
        meta_paths = []
        scan_roots = sorted({pair[0] for pair in selected_roots.values() if pair[0] is not None}) or [root]
        lowdim_root_by_rgb_root = {
            pair[0]: pair[1]
            for pair in selected_roots.values()
            if pair[0] is not None and pair[1] is not None
        }
        for scan_root in scan_roots:
            task_dirs = [
                scan_root / task_name
                for task_name in task_names
                if (scan_root / task_name).is_dir()
            ]
            for task_dir in task_dirs:
                task_count = 0
                for meta_path in sorted(task_dir.glob("variation*/episodes/episode*/metadata.json")):
                    if args.max_episodes is not None and len(meta_paths) >= args.max_episodes:
                        break
                    if args.max_episodes_per_task is not None and task_count >= args.max_episodes_per_task:
                        break
                    meta_paths.append(meta_path)
                    rgb_root = scan_root.resolve()
                    lowdim_root = lowdim_root_by_rgb_root.get(rgb_root)
                    if lowdim_root is not None:
                        rel = meta_path.parent.relative_to(rgb_root)
                        low_dim_path_by_episode[str(meta_path.parent.resolve())] = lowdim_root / rel / "low_dim_obs.pkl"
                    task_count += 1
                if args.max_episodes is not None and len(meta_paths) >= args.max_episodes:
                    break
            if args.max_episodes is not None and len(meta_paths) >= args.max_episodes:
                break
    if not meta_paths:
        raise RuntimeError(f"No metadata.json files selected under {root}")

    for episode_counter, meta_path in enumerate(meta_paths, start=1):
        ep_dir = meta_path.parent
        episode_key = str(ep_dir.resolve())
        manifest_info = manifest_info_by_episode.get(episode_key, {})
        task, variation, episode = infer_episode_identity(ep_dir, root, selected_roots, manifest_info)

        metadata = json.loads(meta_path.read_text())
        low_dim_path = low_dim_path_by_episode.get(episode_key, ep_dir / "low_dim_obs.pkl")
        if not low_dim_path.exists():
            if args.skip_missing_low_dim:
                print(f"skip_missing_low_dim={low_dim_path}", flush=True)
                continue
            raise FileNotFoundError(low_dim_path)
        observations = load_observations(low_dim_path)
        ee_pose = np.asarray([obs.gripper_pose for obs in observations], dtype=np.float64)
        ee_pose[:, 3:7] = normalize_quat(ee_pose[:, 3:7])
        gripper_target_source = args.gripper_target_source
        if gripper_target_source == "manifest":
            gripper_target_source = manifest_info.get("gripper_target_source", "obs_state_095")
        gripper_open = gripper_action_targets(observations, gripper_target_source)

        num_frames = int(metadata["num_frames"])
        if len(observations) != num_frames:
            raise ValueError(f"{ep_dir}: low_dim length {len(observations)} != num_frames {num_frames}")

        split = split_by_episode.get(episode_key)
        if split is None:
            split = split_for_episode(task, variation, episode, args.val_ratio)
        split_id = 0 if split == "train" else 1

        if args.event_action_chunks:
            if args.keypoint_action_chunks:
                raise ValueError("--event-action-chunks and --keypoint-action-chunks are mutually exclusive")
            if args.action_format not in ("lift3d_delta7", "mole_delta_rpy7", "absolute7", "absolute_rpy7"):
                raise ValueError(
                    "--event-action-chunks currently supports --action-format "
                    "lift3d_delta7, mole_delta_rpy7, absolute7, or absolute_rpy7"
                )
            clean_keypoints = clean_keypoints_by_episode.get(str(ep_dir.resolve()))
            action_keypoints = clean_keypoints_for_episode(clean_keypoints, num_frames)
            event_boundaries, boundary_source, event_grouping_keypoints = adjusted_event_boundaries(
                task,
                metadata,
                clean_keypoints,
                num_frames,
                manifest_info,
            )
            original_metadata_keyframes = metadata_keyframe_boundaries(metadata, num_frames)
            if len(event_boundaries) < 2:
                raise ValueError(f"{ep_dir}: event boundaries must contain at least start and end")
            if any(int(a) >= int(b) for a, b in zip(event_boundaries[:-1], event_boundaries[1:])):
                raise ValueError(f"{ep_dir}: event boundaries are not strictly increasing: {event_boundaries}")
            keypoint_count_before.append(len(action_keypoints))
            keypoint_count_after.append(len(event_grouping_keypoints))
            future_keypoint_count_after.append(len(event_grouping_keypoints))
            event_boundary_source_stats[boundary_source] += 1
            task_instruction_default = episode_task_instruction(metadata, task)

            for event_i, (event_start, event_end) in enumerate(zip(event_boundaries[:-1], event_boundaries[1:])):
                event_start = int(event_start)
                event_end = int(event_end)
                event_points = keypoints_in_event(event_grouping_keypoints, event_start, event_end)
                if not event_points:
                    raise ValueError(
                        f"{ep_dir}: adjusted event {event_i + 1} has no heuristic waypoints; "
                        f"boundaries={event_boundaries} keypoints={event_grouping_keypoints}"
                    )
                if len(event_points) > int(args.action_horizon):
                    raise ValueError(
                        f"{ep_dir}: adjusted event {event_i + 1} has {len(event_points)} waypoints, "
                        f"exceeding action_horizon={args.action_horizon}; event_points={event_points}"
                    )

                if args.action_format == "lift3d_delta7":
                    action, mask, dst_points = make_lift3d_event_keypoint_action_chunk(
                        ee_pose,
                        gripper_open,
                        event_start,
                        event_points,
                        args.action_horizon,
                    )
                elif args.action_format == "mole_delta_rpy7":
                    action, mask, dst_points = make_delta_rpy_event_keypoint_action_chunk(
                        ee_pose,
                        gripper_open,
                        event_start,
                        event_points,
                        args.action_horizon,
                    )
                elif args.action_format == "absolute_rpy7":
                    action, mask, dst_points = make_absolute_rpy_event_keypoint_action_chunk(
                        ee_pose,
                        gripper_open,
                        event_start,
                        event_points,
                        args.action_horizon,
                    )
                else:
                    action, mask, dst_points = make_absolute_rotvec_event_keypoint_action_chunk(
                        ee_pose,
                        gripper_open,
                        event_start,
                        event_points,
                        args.action_horizon,
                    )
                if int(mask.sum()) != len(event_points):
                    raise ValueError(
                        f"{ep_dir}: event action builder used {int(mask.sum())} waypoints, "
                        f"expected {len(event_points)}; start={event_start} event_points={event_points}"
                    )

                video_idx = (
                    residual_future_video_indices(event_start, event_end, args.video_horizon)
                    if args.residual_video_exclude_current
                    else residual_video_indices(event_start, event_end, args.video_horizon)
                )
                unique_future_frames = int(np.unique(video_idx).size)
                duplicate_future_frames = int(len(video_idx) - unique_future_frames)
                future_interval_length = int(event_end - event_start)
                desc_info = event_description_for_idx(metadata, event_i, manifest_info)
                task_instruction = (desc_info.get("task_instruction") or task_instruction_default).strip()
                event_description = str(desc_info.get("description") or "").strip()
                task_embedding_text = (
                    f"{task_instruction} [EVENT] {event_description}".strip()
                    if event_description
                    else task_instruction
                )
                sample_id = (
                    f"{task}__{variation}__{episode}__event{event_i + 1:02d}"
                    f"__t{event_start:04d}_to_{event_end:04d}"
                )
                row_idx = len(records)
                event_waypoint_count_stats[len(event_points)] += 1
                event_remaining_waypoint_count_stats[int(mask.sum())] += 1
                event_training_current_source_stats["adjusted_event"] += 1
                record = {
                    "row_idx": row_idx,
                    "sample_id": sample_id,
                    "split": split,
                    "task": task,
                    "task_id": task_to_id[task],
                    "variation": variation,
                    "episode": episode,
                    "episode_dir": str(ep_dir),
                    "low_dim_obs_path": str(low_dim_path),
                    "num_frames": num_frames,
                    "segment_idx": int(event_i + 1),
                    "event_idx": int(event_i),
                    "event_count": int(len(event_boundaries) - 1),
                    "interval_start_frame_idx": event_start,
                    "current_frame_idx": event_start,
                    "subgoal_frame_idx": event_end,
                    "future_video_end_frame_idx": event_end,
                    "next_keypoint_frame_idx": int(event_points[0]),
                    "action_target_frame_idx": int(event_points[-1]),
                    "future_conditioning_frame_idx": event_end,
                    "future_keypoint_frame_indices": [int(x) for x in dst_points],
                    "action_target_keypoint_frame_indices": [int(x) for x in dst_points],
                    "future_conditioning_keypoint_frame_indices": [int(event_end)],
                    "event_heuristic_waypoints": [int(x) for x in event_points],
                    "event_remaining_heuristic_waypoints": [int(x) for x in dst_points],
                    "event_all_grouping_keypoints": [int(x) for x in event_grouping_keypoints],
                    "event_waypoint_count": int(len(event_points)),
                    "event_remaining_waypoint_count": int(mask.sum()),
                    "metadata_keyframes_original": [int(x) for x in original_metadata_keyframes],
                    "event_keyframes_adjusted": [int(x) for x in event_boundaries],
                    "event_boundary_source": boundary_source,
                    "sample_kind": "adjusted_event",
                    "is_eval_plan_step": True,
                    "use_for_training": True,
                    "interval_length": future_interval_length,
                    "action_interval_length": int(event_points[-1] - event_start),
                    "remaining_length": future_interval_length,
                    "action_remaining_length": int(event_points[-1] - event_start),
                    "future_video_remaining_length": future_interval_length,
                    "unique_future_frame_count": unique_future_frames,
                    "duplicate_future_frame_count": duplicate_future_frames,
                    "keypoint_merge_mode": "none",
                    "action_keypoint_merge_mode": "none",
                    "future_keypoint_merge_mode": "none",
                    "action_keypoint_source": "heuristic_keypoint",
                    "future_keypoint_source": "adjusted_event_boundary",
                    "original_keypoint_frame_indices": [int(x) for x in action_keypoints],
                    "original_action_keypoint_frame_indices": [int(x) for x in action_keypoints],
                    "original_future_keypoint_frame_indices": [int(x) for x in original_metadata_keyframes[1:]],
                    "processed_keypoint_frame_indices": [int(x) for x in event_grouping_keypoints],
                    "processed_action_keypoint_frame_indices": [int(x) for x in event_grouping_keypoints],
                    "processed_future_keypoint_frame_indices": [int(x) for x in event_boundaries[1:]],
                    "keypoint_merge_events": [],
                    "action_keypoint_merge_events": [],
                    "future_keypoint_merge_events": [],
                    "anchor_mode": "adjusted_event",
                    "start_label": desc_info.get("start_label", ""),
                    "end_label": desc_info.get("end_label", ""),
                    "description": event_description,
                    "task_instruction": task_instruction,
                    "task_embedding_text": task_embedding_text,
                    "current_image_paths": [str(image_path(ep_dir, view, event_start)) for view in VIEWS],
                    "subgoal_image_paths": [str(image_path(ep_dir, view, event_end)) for view in VIEWS],
                    "residual_video_frame_indices": video_idx.tolist(),
                    "residual_video_image_paths": [
                        [str(image_path(ep_dir, view, frame_idx)) for frame_idx in video_idx]
                        for view in VIEWS
                    ],
                    "valid_action_steps": int(mask.sum()),
                }
                records.append(record)
                actions.append(action)
                masks.append(mask)
                splits.append(split_id)
                task_ids.append(task_to_id[task])
                interval_lengths.append(future_interval_length)
                current_frame_indices.append(event_start)
                subgoal_frame_indices.append(event_end)
                video_frame_indices.append(video_idx.astype(np.int32))
                use_for_training_flags.append(True)
                future_interval_lengths.append(future_interval_length)
                unique_future_frame_counts.append(unique_future_frames)
                duplicate_future_frame_counts.append(duplicate_future_frames)

                for current, current_source in event_training_current_samples(
                    event_start,
                    event_points,
                    args.event_sample_every_n,
                ):
                    current = int(current)
                    remaining_points = [int(point) for point in event_points if int(point) > current]
                    if not remaining_points:
                        continue
                    if len(remaining_points) > int(args.action_horizon):
                        raise ValueError(
                            f"{ep_dir}: ordinary event current {current} has {len(remaining_points)} remaining "
                            f"waypoints, exceeding action_horizon={args.action_horizon}; "
                            f"remaining_points={remaining_points}"
                        )

                    if args.action_format == "lift3d_delta7":
                        action, mask, dst_points = make_lift3d_event_keypoint_action_chunk(
                            ee_pose,
                            gripper_open,
                            current,
                            remaining_points,
                            args.action_horizon,
                        )
                    elif args.action_format == "mole_delta_rpy7":
                        action, mask, dst_points = make_delta_rpy_event_keypoint_action_chunk(
                            ee_pose,
                            gripper_open,
                            current,
                            remaining_points,
                            args.action_horizon,
                        )
                    elif args.action_format == "absolute_rpy7":
                        action, mask, dst_points = make_absolute_rpy_event_keypoint_action_chunk(
                            ee_pose,
                            gripper_open,
                            current,
                            remaining_points,
                            args.action_horizon,
                        )
                    else:
                        action, mask, dst_points = make_absolute_rotvec_event_keypoint_action_chunk(
                            ee_pose,
                            gripper_open,
                            current,
                            remaining_points,
                            args.action_horizon,
                        )
                    if int(mask.sum()) != len(remaining_points):
                        raise ValueError(
                            f"{ep_dir}: ordinary event action builder used {int(mask.sum())} waypoints, "
                            f"expected {len(remaining_points)}; current={current} "
                            f"remaining_points={remaining_points}"
                        )

                    video_idx = (
                        residual_future_video_indices(current, event_end, args.video_horizon)
                        if args.residual_video_exclude_current
                        else residual_video_indices(current, event_end, args.video_horizon)
                    )
                    unique_future_frames = int(np.unique(video_idx).size)
                    duplicate_future_frames = int(len(video_idx) - unique_future_frames)
                    future_interval_length = int(event_end - current)
                    sample_id = (
                        f"{task}__{variation}__{episode}__event{event_i + 1:02d}"
                        f"__ordinary_t{current:04d}_to_{event_end:04d}"
                    )
                    row_idx = len(records)
                    event_remaining_waypoint_count_stats[int(mask.sum())] += 1
                    event_training_current_source_stats[current_source] += 1
                    record = {
                        "row_idx": row_idx,
                        "sample_id": sample_id,
                        "split": split,
                        "task": task,
                        "task_id": task_to_id[task],
                        "variation": variation,
                        "episode": episode,
                        "episode_dir": str(ep_dir),
                        "low_dim_obs_path": str(low_dim_path),
                        "num_frames": num_frames,
                        "segment_idx": int(event_i + 1),
                        "event_idx": int(event_i),
                        "event_count": int(len(event_boundaries) - 1),
                        "interval_start_frame_idx": event_start,
                        "current_frame_idx": current,
                        "subgoal_frame_idx": event_end,
                        "future_video_end_frame_idx": event_end,
                        "next_keypoint_frame_idx": int(remaining_points[0]),
                        "action_target_frame_idx": int(remaining_points[-1]),
                        "future_conditioning_frame_idx": event_end,
                        "future_keypoint_frame_indices": [int(x) for x in dst_points],
                        "action_target_keypoint_frame_indices": [int(x) for x in dst_points],
                        "future_conditioning_keypoint_frame_indices": [int(event_end)],
                        "event_heuristic_waypoints": [int(x) for x in event_points],
                        "event_remaining_heuristic_waypoints": [int(x) for x in dst_points],
                        "event_all_grouping_keypoints": [int(x) for x in event_grouping_keypoints],
                        "event_waypoint_count": int(len(event_points)),
                        "event_remaining_waypoint_count": int(mask.sum()),
                        "metadata_keyframes_original": [int(x) for x in original_metadata_keyframes],
                        "event_keyframes_adjusted": [int(x) for x in event_boundaries],
                        "event_boundary_source": boundary_source,
                        "sample_kind": current_source,
                        "is_eval_plan_step": False,
                        "use_for_training": True,
                        "interval_length": int(event_end - event_start),
                        "action_interval_length": int(remaining_points[-1] - event_start),
                        "remaining_length": future_interval_length,
                        "action_remaining_length": int(remaining_points[-1] - current),
                        "future_video_remaining_length": future_interval_length,
                        "unique_future_frame_count": unique_future_frames,
                        "duplicate_future_frame_count": duplicate_future_frames,
                        "keypoint_merge_mode": "none",
                        "action_keypoint_merge_mode": "none",
                        "future_keypoint_merge_mode": "none",
                        "action_keypoint_source": "heuristic_keypoint",
                        "future_keypoint_source": "adjusted_event_boundary",
                        "original_keypoint_frame_indices": [int(x) for x in action_keypoints],
                        "original_action_keypoint_frame_indices": [int(x) for x in action_keypoints],
                        "original_future_keypoint_frame_indices": [int(x) for x in original_metadata_keyframes[1:]],
                        "processed_keypoint_frame_indices": [int(x) for x in event_grouping_keypoints],
                        "processed_action_keypoint_frame_indices": [int(x) for x in event_grouping_keypoints],
                        "processed_future_keypoint_frame_indices": [int(x) for x in event_boundaries[1:]],
                        "keypoint_merge_events": [],
                        "action_keypoint_merge_events": [],
                        "future_keypoint_merge_events": [],
                        "anchor_mode": "adjusted_event",
                        "start_label": current_source,
                        "end_label": desc_info.get("end_label", ""),
                        "description": event_description,
                        "task_instruction": task_instruction,
                        "task_embedding_text": task_embedding_text,
                        "current_image_paths": [str(image_path(ep_dir, view, current)) for view in VIEWS],
                        "subgoal_image_paths": [str(image_path(ep_dir, view, event_end)) for view in VIEWS],
                        "residual_video_frame_indices": video_idx.tolist(),
                        "residual_video_image_paths": [
                            [str(image_path(ep_dir, view, frame_idx)) for frame_idx in video_idx]
                            for view in VIEWS
                        ],
                        "valid_action_steps": int(mask.sum()),
                    }
                    records.append(record)
                    actions.append(action)
                    masks.append(mask)
                    splits.append(split_id)
                    task_ids.append(task_to_id[task])
                    interval_lengths.append(int(event_end - event_start))
                    current_frame_indices.append(current)
                    subgoal_frame_indices.append(event_end)
                    video_frame_indices.append(video_idx.astype(np.int32))
                    use_for_training_flags.append(True)
                    future_interval_lengths.append(future_interval_length)
                    unique_future_frame_counts.append(unique_future_frames)
                    duplicate_future_frame_counts.append(duplicate_future_frames)

            if episode_counter % args.progress_every == 0:
                print(f"processed_episodes={episode_counter}/{len(meta_paths)} samples={len(records)}", flush=True)
            continue

        if args.keypoint_action_chunks:
            if args.anchor_mode != "heuristic_keypoint":
                raise ValueError("--keypoint-action-chunks requires --anchor-mode heuristic_keypoint")
            if args.action_format not in ("lift3d_delta7", "mole_delta_rpy7", "absolute7", "absolute_rpy7"):
                raise ValueError(
                    "--keypoint-action-chunks currently supports --action-format "
                    "lift3d_delta7, mole_delta_rpy7, absolute7, or absolute_rpy7"
                )
            clean_keypoints = clean_keypoints_by_episode.get(str(ep_dir.resolve()))
            action_keypoints = source_keypoints_for_episode(
                args.action_keypoint_source,
                metadata,
                clean_keypoints,
                num_frames,
            )
            original_points = [0] + action_keypoints
            action_points, merge_events = process_keypoint_points(
                original_points,
                ee_pose,
                gripper_open,
                args.keypoint_merge_mode,
                args.short_contact_max_interval,
                args.short_contact_xy_threshold,
                args.short_contact_min_z_drop,
            )
            future_keypoint_merge_mode = (
                args.keypoint_merge_mode
                if args.future_keypoint_merge_mode == "same_as_action"
                else args.future_keypoint_merge_mode
            )
            future_keypoint_source = (
                args.action_keypoint_source
                if args.future_keypoint_source == "same_as_action"
                else args.future_keypoint_source
            )
            if (
                future_keypoint_source == args.action_keypoint_source
                and future_keypoint_merge_mode == args.keypoint_merge_mode
            ):
                future_points = action_points
                future_merge_events = merge_events
                future_original_points = original_points
            else:
                future_keypoints = source_keypoints_for_episode(
                    future_keypoint_source,
                    metadata,
                    clean_keypoints,
                    num_frames,
                )
                future_original_points = [0] + future_keypoints
                future_points, future_merge_events = process_keypoint_points(
                    future_original_points,
                    ee_pose,
                    gripper_open,
                    future_keypoint_merge_mode,
                    args.short_contact_max_interval,
                    args.short_contact_xy_threshold,
                    args.short_contact_min_z_drop,
                )
            keypoint_count_before.append(max(len(original_points) - 1, 0))
            keypoint_count_after.append(max(len(action_points) - 1, 0))
            future_keypoint_count_after.append(max(len(future_points) - 1, 0))
            for event in merge_events:
                keypoint_merge_stats["removed_total"] += 1
                for reason in event["reasons"]:
                    keypoint_merge_stats[reason] += 1
            for event in future_merge_events:
                future_keypoint_merge_stats["removed_total"] += 1
                for reason in event["reasons"]:
                    future_keypoint_merge_stats[reason] += 1
            if len(action_points) < 2:
                continue
            terminal_keypoint_frame = int(action_points[-1])
            future_terminal_keypoint_frame = int(future_points[-1]) if len(future_points) >= 2 else terminal_keypoint_frame
            task_instruction = episode_task_instruction(metadata, task)
            for current, point_i, is_eval_plan_step, use_for_training in demo_global_keypoint_samples(
                action_points,
                num_frames,
                args.keypoint_sample_every_n,
            ):
                segment_start = int(action_points[point_i])
                next_keypoint = int(action_points[point_i + 1])
                next_future_keypoint = first_point_after(current, future_points)
                if next_future_keypoint is None:
                    next_future_keypoint = future_terminal_keypoint_frame
                if args.future_video_end == "episode_last":
                    future_video_end_frame = int(num_frames) - 1
                    record_subgoal_frame = future_terminal_keypoint_frame
                    end_label = "episode_last"
                elif args.future_video_end == "terminal_keypoint":
                    future_video_end_frame = future_terminal_keypoint_frame
                    record_subgoal_frame = future_terminal_keypoint_frame
                    end_label = "terminal_future_heuristic_keypoint"
                else:
                    future_video_end_frame = int(next_future_keypoint)
                    record_subgoal_frame = int(next_future_keypoint)
                    end_label = "next_future_heuristic_keypoint"
                if args.keypoint_sample_every_n is None or int(args.keypoint_sample_every_n) <= 0:
                    if args.action_format == "lift3d_delta7":
                        action, mask, dst_points = make_lift3d_keypoint_action_chunk(
                            ee_pose,
                            gripper_open,
                            action_points,
                            point_i,
                            args.action_horizon,
                        )
                    elif args.action_format == "mole_delta_rpy7":
                        action, mask, dst_points = make_delta_rpy_keypoint_action_chunk(
                            ee_pose,
                            gripper_open,
                            action_points,
                            point_i,
                            args.action_horizon,
                        )
                    elif args.action_format == "absolute_rpy7":
                        action, mask, dst_points = make_absolute_rpy_keypoint_action_chunk(
                            ee_pose,
                            gripper_open,
                            action_points,
                            point_i,
                            args.action_horizon,
                        )
                    else:
                        action, mask, dst_points = make_absolute_rotvec_keypoint_action_chunk(
                            ee_pose,
                            gripper_open,
                            action_points,
                            point_i,
                            args.action_horizon,
                        )
                else:
                    if args.action_format == "lift3d_delta7":
                        action, mask, dst_points = make_lift3d_current_to_keypoint_action_chunk(
                            ee_pose,
                            gripper_open,
                            current,
                            action_points,
                            point_i + 1,
                            args.action_horizon,
                        )
                    elif args.action_format == "mole_delta_rpy7":
                        action, mask, dst_points = make_delta_rpy_current_to_keypoint_action_chunk(
                            ee_pose,
                            gripper_open,
                            current,
                            action_points,
                            point_i + 1,
                            args.action_horizon,
                        )
                    elif args.action_format == "absolute_rpy7":
                        action, mask, dst_points = make_absolute_rpy_current_to_keypoint_action_chunk(
                            ee_pose,
                            gripper_open,
                            current,
                            action_points,
                            point_i + 1,
                            args.action_horizon,
                        )
                    else:
                        action, mask, dst_points = make_absolute_rotvec_current_to_keypoint_action_chunk(
                            ee_pose,
                            gripper_open,
                            current,
                            action_points,
                            point_i + 1,
                            args.action_horizon,
                        )
                if mask.sum() <= 0:
                    continue
                video_idx = (
                    residual_future_video_indices(current, future_video_end_frame, args.video_horizon)
                    if args.residual_video_exclude_current
                    else residual_video_indices(current, future_video_end_frame, args.video_horizon)
                )
                unique_future_frames = int(np.unique(video_idx).size)
                duplicate_future_frames = int(len(video_idx) - unique_future_frames)
                future_interval_length = int(future_video_end_frame - current)
                sample_id = (
                    f"{task}__{variation}__{episode}__keypoint{point_i:02d}"
                    f"__t{current:04d}_to_{future_video_end_frame:04d}"
                )
                row_idx = len(records)
                record = {
                    "row_idx": row_idx,
                    "sample_id": sample_id,
                    "split": split,
                    "task": task,
                    "task_id": task_to_id[task],
                    "variation": variation,
                    "episode": episode,
                    "episode_dir": str(ep_dir),
                    "low_dim_obs_path": str(low_dim_path),
                    "num_frames": num_frames,
                    "segment_idx": int(point_i + 1),
                    "interval_start_frame_idx": segment_start,
                    "current_frame_idx": current,
                    "subgoal_frame_idx": record_subgoal_frame,
                    "future_video_end_frame_idx": future_video_end_frame,
                    "next_keypoint_frame_idx": next_keypoint,
                    "action_target_frame_idx": next_keypoint,
                    "future_conditioning_frame_idx": record_subgoal_frame,
                    "future_keypoint_frame_indices": [int(x) for x in dst_points],
                    "action_target_keypoint_frame_indices": [int(x) for x in dst_points],
                    "future_conditioning_keypoint_frame_indices": [int(record_subgoal_frame)],
                    "sample_kind": "keypoint_start" if is_eval_plan_step else "ordinary_frame",
                    "is_eval_plan_step": bool(is_eval_plan_step),
                    "use_for_training": bool(use_for_training),
                    "interval_length": record_subgoal_frame - segment_start,
                    "action_interval_length": next_keypoint - segment_start,
                    "remaining_length": record_subgoal_frame - current,
                    "action_remaining_length": next_keypoint - current,
                    "future_video_remaining_length": future_interval_length,
                    "unique_future_frame_count": unique_future_frames,
                    "duplicate_future_frame_count": duplicate_future_frames,
                    "keypoint_merge_mode": args.keypoint_merge_mode,
                    "action_keypoint_merge_mode": args.keypoint_merge_mode,
                    "future_keypoint_merge_mode": future_keypoint_merge_mode,
                    "action_keypoint_source": args.action_keypoint_source,
                    "future_keypoint_source": future_keypoint_source,
                    "original_keypoint_frame_indices": [int(x) for x in original_points[1:]],
                    "original_action_keypoint_frame_indices": [int(x) for x in original_points[1:]],
                    "original_future_keypoint_frame_indices": [
                        int(x) for x in future_original_points[1:]
                    ],
                    "processed_keypoint_frame_indices": [int(x) for x in action_points[1:]],
                    "processed_action_keypoint_frame_indices": [int(x) for x in action_points[1:]],
                    "processed_future_keypoint_frame_indices": [int(x) for x in future_points[1:]],
                    "keypoint_merge_events": merge_events,
                    "action_keypoint_merge_events": merge_events,
                    "future_keypoint_merge_events": future_merge_events,
                    "anchor_mode": "heuristic_keypoint",
                    "start_label": "ordinary_frame" if not is_eval_plan_step else (
                        "heuristic_keypoint_start" if point_i > 0 else "first_frame"
                    ),
                    "end_label": end_label,
                    "description": (
                        "Reach the next action keypoint through a subgoal-conditioned future."
                        if args.future_video_end == "next_keypoint"
                        else "Reach the terminal goal through heuristic keypoint actions."
                    ),
                    "task_instruction": task_instruction,
                    "task_embedding_text": task_instruction,
                    "current_image_paths": [str(image_path(ep_dir, view, current)) for view in VIEWS],
                    "subgoal_image_paths": [
                        str(image_path(ep_dir, view, record_subgoal_frame)) for view in VIEWS
                    ],
                    "residual_video_frame_indices": video_idx.tolist(),
                    "residual_video_image_paths": [
                        [str(image_path(ep_dir, view, frame_idx)) for frame_idx in video_idx]
                        for view in VIEWS
                    ],
                    "valid_action_steps": int(mask.sum()),
                }
                records.append(record)
                actions.append(action)
                masks.append(mask)
                splits.append(split_id)
                task_ids.append(task_to_id[task])
                interval_lengths.append(record_subgoal_frame - segment_start)
                current_frame_indices.append(current)
                subgoal_frame_indices.append(record_subgoal_frame)
                video_frame_indices.append(video_idx.astype(np.int32))
                use_for_training_flags.append(bool(use_for_training))
                future_interval_lengths.append(future_interval_length)
                unique_future_frame_counts.append(unique_future_frames)
                duplicate_future_frame_counts.append(duplicate_future_frames)

            if episode_counter % args.progress_every == 0:
                print(f"processed_episodes={episode_counter}/{len(meta_paths)} samples={len(records)}", flush=True)
            continue

        if args.anchor_mode == "heuristic_keypoint":
            interval_iter = iter_heuristic_keypoint_segments(
                metadata,
                num_frames,
                task,
                clean_keypoints_by_episode.get(str(ep_dir.resolve())),
            )
        else:
            interval_iter = iter_anchor_segments(metadata, num_frames, args.anchor_mode, task)

        for interval in interval_iter:
            start = int(interval["start"])
            end = int(interval["end"])
            if end <= start:
                continue
            for t in range(start, end, args.execute_horizon):
                video_idx = (
                    residual_future_video_indices(t, end, args.video_horizon)
                    if args.residual_video_exclude_current
                    else residual_video_indices(t, end, args.video_horizon)
                )
                unique_future_frames = int(np.unique(video_idx).size)
                duplicate_future_frames = int(len(video_idx) - unique_future_frames)
                future_interval_length = int(end - t)
                if args.action_format == "absolute8":
                    action, mask = make_absolute_action_chunk(ee_pose, gripper_open, t, end, args.action_horizon)
                elif args.action_format == "absolute7":
                    action, mask = make_absolute_rotvec_action_chunk(
                        ee_pose, gripper_open, t, end, args.action_horizon
                    )
                elif args.action_format == "absolute_rpy7":
                    action, mask = make_absolute_rpy_action_chunk(
                        ee_pose, gripper_open, t, end, args.action_horizon
                    )
                elif args.action_format == "lift3d_delta7":
                    action, mask = make_lift3d_delta_action_chunk(
                        ee_pose, gripper_open, t, end, args.action_horizon
                    )
                elif args.action_format == "mole_delta_rpy7":
                    action, mask = make_delta_rpy_action_chunk(
                        ee_pose, gripper_open, t, end, args.action_horizon
                    )
                else:
                    action, mask = make_action_chunk(ee_pose, gripper_open, t, end, args.action_horizon)
                if mask.sum() <= 0:
                    continue

                sample_id = (
                    f"{task}__{variation}__{episode}__seg{int(interval['segment_idx']):02d}"
                    f"__t{t:04d}_to_{end:04d}"
                )
                row_idx = len(records)
                record = {
                    "row_idx": row_idx,
                    "sample_id": sample_id,
                    "split": split,
                    "task": task,
                    "task_id": task_to_id[task],
                "variation": variation,
                "episode": episode,
                "episode_dir": str(ep_dir),
                "low_dim_obs_path": str(low_dim_path),
                "num_frames": num_frames,
                    "segment_idx": int(interval["segment_idx"]),
                    "interval_start_frame_idx": start,
                    "current_frame_idx": t,
                    "subgoal_frame_idx": end,
                    "sample_kind": "replanning_step",
                    "is_eval_plan_step": True,
                    "use_for_training": True,
                    "interval_length": end - start,
                    "remaining_length": end - t,
                    "future_video_remaining_length": future_interval_length,
                    "unique_future_frame_count": unique_future_frames,
                    "duplicate_future_frame_count": duplicate_future_frames,
                    "keypoint_merge_mode": "none",
                    "anchor_mode": interval["anchor_mode"],
                    "start_label": interval.get("start_label", ""),
                    "end_label": interval.get("end_label", ""),
                    "description": interval.get("description", ""),
                    "task_instruction": interval.get("task_instruction", ""),
                    "task_embedding_text": interval.get("task_embedding_text", "").strip(),
                    "current_image_paths": [str(image_path(ep_dir, view, t)) for view in VIEWS],
                    "subgoal_image_paths": [str(image_path(ep_dir, view, end)) for view in VIEWS],
                    "residual_video_frame_indices": video_idx.tolist(),
                    "residual_video_image_paths": [
                        [str(image_path(ep_dir, view, frame_idx)) for frame_idx in video_idx]
                        for view in VIEWS
                    ],
                    "valid_action_steps": int(mask.sum()),
                }
                records.append(record)
                actions.append(action)
                masks.append(mask)
                splits.append(split_id)
                task_ids.append(task_to_id[task])
                interval_lengths.append(end - start)
                current_frame_indices.append(t)
                subgoal_frame_indices.append(end)
                video_frame_indices.append(video_idx.astype(np.int32))
                use_for_training_flags.append(True)
                future_interval_lengths.append(future_interval_length)
                unique_future_frame_counts.append(unique_future_frames)
                duplicate_future_frame_counts.append(duplicate_future_frames)

        if episode_counter % args.progress_every == 0:
            print(f"processed_episodes={episode_counter}/{len(meta_paths)} samples={len(records)}", flush=True)

    if not records:
        raise RuntimeError("No action samples were produced. Check selected tasks, episodes, and keyframe intervals.")

    actions = np.asarray(actions, dtype=np.float32)
    masks = np.asarray(masks, dtype=np.float32)
    splits = np.asarray(splits, dtype=np.int8)
    task_ids = np.asarray(task_ids, dtype=np.int16)
    interval_lengths = np.asarray(interval_lengths, dtype=np.int32)
    current_frame_indices = np.asarray(current_frame_indices, dtype=np.int32)
    subgoal_frame_indices = np.asarray(subgoal_frame_indices, dtype=np.int32)
    video_frame_indices = np.asarray(video_frame_indices, dtype=np.int32)
    use_for_training_flags = np.asarray(use_for_training_flags, dtype=np.bool_)
    future_interval_lengths = np.asarray(future_interval_lengths, dtype=np.int32)
    unique_future_frame_counts = np.asarray(unique_future_frame_counts, dtype=np.int32)
    duplicate_future_frame_counts = np.asarray(duplicate_future_frame_counts, dtype=np.int32)
    keypoint_count_before = np.asarray(keypoint_count_before, dtype=np.int32)
    keypoint_count_after = np.asarray(keypoint_count_after, dtype=np.int32)
    future_keypoint_count_after = np.asarray(future_keypoint_count_after, dtype=np.int32)

    index_path = out_dir / "sample_index.jsonl"
    with index_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")

    npz_path = out_dir / f"stage1_actions_h{args.action_horizon}_exec{args.execute_horizon}.npz"
    np.savez_compressed(
        npz_path,
        action=actions,
        action_7d=actions,
        action_mask=masks,
        split=splits,
        task_id=task_ids,
        action_format=np.asarray(args.action_format),
        interval_length=interval_lengths,
        current_frame_idx=current_frame_indices,
        subgoal_frame_idx=subgoal_frame_indices,
        residual_video_frame_indices=video_frame_indices,
        future_interval_length=future_interval_lengths,
        unique_future_frame_count=unique_future_frame_counts,
        duplicate_future_frame_count=duplicate_future_frame_counts,
        use_for_training=use_for_training_flags,
    )

    train_mask = splits == 0
    valid_action_values = actions[masks > 0.5]
    train_action_values = actions[train_mask][masks[train_mask] > 0.5]
    summary = {
        "root": str(root),
        "excluded_tasks": sorted(exclude_tasks),
        "included_tasks": sorted(include_tasks),
        "tasks": sorted(task_to_id),
        "task_to_id": task_to_id,
        "num_episodes": len(meta_paths),
        "num_samples": len(records),
        "num_eval_plan_samples": int(sum(bool(record.get("is_eval_plan_step", True)) for record in records)),
        "num_training_samples": int(use_for_training_flags.sum()),
        "sample_kind_counts": dict(sorted(Counter(record.get("sample_kind", "unknown") for record in records).items())),
        "action_horizon": args.action_horizon,
        "execute_horizon": args.execute_horizon,
        "video_horizon": args.video_horizon,
        "anchor_mode": args.anchor_mode,
        "action_format": args.action_format,
        "action_definition": {
            "absolute8": "action = [abs_x, abs_y, abs_z, abs_qx, abs_qy, abs_qz, abs_qw, gripper_open]",
            "absolute7": "action = [abs_x, abs_y, abs_z, abs_rotvec_x, abs_rotvec_y, abs_rotvec_z, gripper_open]",
            "absolute_rpy7": "action = [abs_x, abs_y, abs_z, abs_roll, abs_pitch, abs_yaw, gripper_open]",
            "delta7": "action = [delta_xyz_world, delta_rotvec_world, gripper_open]",
            "mole_delta_rpy7": "action = [delta_xyz_world, delta_roll, delta_pitch, delta_yaw, gripper_open]",
            "lift3d_delta7": "action = [delta_xyz_world, target_roll, target_pitch, target_yaw, gripper_open]",
        }[args.action_format],
        "action_7d_definition": (
            "legacy key action_7d stores absolute8 values for compatibility; prefer action"
            if args.action_format == "absolute8"
            else {
                "absolute7": "action_7d = [abs_xyz_world, abs_rotvec_world, gripper_open]",
                "absolute_rpy7": "action_7d = [abs_xyz_world, abs_rpy_world, gripper_open]",
                "delta7": "action_7d = [delta_xyz_world, delta_rotvec_world, gripper_open]",
                "mole_delta_rpy7": "action_7d = [delta_xyz_world, delta_rpy_world, gripper_open]",
                "lift3d_delta7": "action_7d = [delta_xyz_world, target_rpy_world, gripper_open]",
            }[args.action_format]
        ),
        "time_sampling": (
            "adjusted-event rows plus optional event ordinary rows: event-start rows target all "
            "heuristic waypoints inside the event; ordinary rows target the remaining event waypoints "
            "after current_frame_idx; all chunks are padded to action_horizon with repeat-last"
            if args.event_action_chunks
            else f"heuristic keypoint rows sample current_frame_idx demo-globally every {args.keypoint_sample_every_n} "
            "raw frames and target the next keypoint; keypoint-start rows are also kept for rollout"
            if args.keypoint_action_chunks and args.keypoint_sample_every_n and args.keypoint_sample_every_n > 0
            else "keypoint-only: current_frame_idx is each heuristic keypoint start"
            if args.keypoint_action_chunks
            else "current_frame_idx = anchor_start_frame_idx + n * execute_horizon"
        ),
        "keypoint_action_chunks": bool(args.keypoint_action_chunks),
        "event_action_chunks": bool(args.event_action_chunks),
        "event_boundary_source_stats": dict(sorted(event_boundary_source_stats.items())),
        "event_waypoint_count_stats": {
            str(k): int(v) for k, v in sorted(event_waypoint_count_stats.items())
        },
        "event_remaining_waypoint_count_stats": {
            str(k): int(v) for k, v in sorted(event_remaining_waypoint_count_stats.items())
        },
        "event_training_current_source_stats": dict(sorted(event_training_current_source_stats.items())),
        "keypoint_sample_every_n": args.keypoint_sample_every_n,
        "event_sample_every_n": args.event_sample_every_n,
        "action_keypoint_source": args.action_keypoint_source,
        "future_keypoint_source": args.future_keypoint_source,
        "keypoint_merge_mode": args.keypoint_merge_mode,
        "future_keypoint_merge_mode": args.future_keypoint_merge_mode,
        "keypoint_merge_thresholds": {
            "short_contact_max_interval": int(args.short_contact_max_interval),
            "short_contact_xy_threshold": float(args.short_contact_xy_threshold),
            "short_contact_min_z_drop": float(args.short_contact_min_z_drop),
        },
        "keypoint_merge_stats": dict(sorted(keypoint_merge_stats.items())),
        "future_keypoint_merge_stats": dict(sorted(future_keypoint_merge_stats.items())),
        "keypoint_count_before": {
            "min": int(keypoint_count_before.min()) if keypoint_count_before.size else None,
            "max": int(keypoint_count_before.max()) if keypoint_count_before.size else None,
            "mean": float(keypoint_count_before.mean()) if keypoint_count_before.size else None,
        },
        "action_keypoint_count_after": {
            "min": int(keypoint_count_after.min()) if keypoint_count_after.size else None,
            "max": int(keypoint_count_after.max()) if keypoint_count_after.size else None,
            "mean": float(keypoint_count_after.mean()) if keypoint_count_after.size else None,
        },
        "keypoint_count_after": {
            "min": int(keypoint_count_after.min()) if keypoint_count_after.size else None,
            "max": int(keypoint_count_after.max()) if keypoint_count_after.size else None,
            "mean": float(keypoint_count_after.mean()) if keypoint_count_after.size else None,
        },
        "future_keypoint_count_after": {
            "min": int(future_keypoint_count_after.min()) if future_keypoint_count_after.size else None,
            "max": int(future_keypoint_count_after.max()) if future_keypoint_count_after.size else None,
            "mean": float(future_keypoint_count_after.mean()) if future_keypoint_count_after.size else None,
        },
        "residual_video_exclude_current": bool(args.residual_video_exclude_current),
        "future_video_end": args.future_video_end,
        "gripper_target_source": args.gripper_target_source,
        "ignore_manifest_split": bool(args.ignore_manifest_split),
        "val_ratio": float(args.val_ratio),
        "split_counts": {
            "train": int(np.sum(splits == 0)),
            "val": int(np.sum(splits == 1)),
        },
        "valid_action_steps": {
            "min": int(masks.sum(axis=1).min()),
            "max": int(masks.sum(axis=1).max()),
            "mean": float(masks.sum(axis=1).mean()),
        },
        "interval_length": {
            "min": int(interval_lengths.min()),
            "max": int(interval_lengths.max()),
            "mean": float(interval_lengths.mean()),
        },
        "future_interval_length": {
            "min": int(future_interval_lengths.min()),
            "max": int(future_interval_lengths.max()),
            "mean": float(future_interval_lengths.mean()),
        },
        "unique_future_frame_count": {
            "min": int(unique_future_frame_counts.min()),
            "max": int(unique_future_frame_counts.max()),
            "mean": float(unique_future_frame_counts.mean()),
        },
        "duplicate_future_frame_count": {
            "min": int(duplicate_future_frame_counts.min()),
            "max": int(duplicate_future_frame_counts.max()),
            "mean": float(duplicate_future_frame_counts.mean()),
        },
        "action": {
            "shape": list(actions.shape),
            "finite": bool(np.isfinite(actions).all()),
            "mean_valid_all": valid_action_values.mean(axis=0).tolist(),
            "std_valid_all": valid_action_values.std(axis=0).tolist(),
            "mean_valid_train": train_action_values.mean(axis=0).tolist(),
            "std_valid_train": train_action_values.std(axis=0).tolist(),
            "min_valid_all": valid_action_values.min(axis=0).tolist(),
            "max_valid_all": valid_action_values.max(axis=0).tolist(),
        },
        "files": {
            "sample_index": str(index_path),
            "actions_npz": str(npz_path),
        },
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument(
        "--rgb-root-200",
        default=None,
        help="Optional selected1500 all200/local200 RGB root. Defaults to ROOT/local200/rgb3_keyframes_intervals.",
    )
    parser.add_argument(
        "--rgb-root-400",
        default=None,
        help="Optional selected1500 all400/remote400 RGB root. Defaults to ROOT/remote400/rgb3_keyframes_intervals.",
    )
    parser.add_argument(
        "--lowdim-root-200",
        default=None,
        help="Optional selected1500 all200/local200 lowdim root. Defaults to ROOT/local200/nonimage_metadata.",
    )
    parser.add_argument(
        "--lowdim-root-400",
        default=None,
        help="Optional selected1500 all400/remote400 lowdim root. Defaults to ROOT/remote400/nonimage_metadata.",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--task", action="append", default=None, help="Task to include. Repeat for multiple tasks.")
    parser.add_argument("--exclude-task", nargs="*", default=["reach_and_drag"])
    parser.add_argument("--max-episodes", type=int, default=None, help="Global episode cap for light smoke tests.")
    parser.add_argument("--max-episodes-per-task", type=int, default=None)
    parser.add_argument("--skip-missing-low-dim", action="store_true")
    parser.add_argument(
        "--episode-manifest",
        default=None,
        help="Optional JSONL with episode_dir and clean_keypoints; used by --anchor-mode heuristic_keypoint.",
    )
    parser.add_argument(
        "--ignore-manifest-split",
        action="store_true",
        help="Ignore split values from --episode-manifest and assign train/val by --val-ratio hash.",
    )
    parser.add_argument(
        "--keypoint-action-chunks",
        action="store_true",
        help=(
            "For heuristic keypoints, create one row per current keypoint and train chunks of future "
            "keypoint-to-keypoint actions instead of raw-frame chunks."
        ),
    )
    parser.add_argument(
        "--event-action-chunks",
        action="store_true",
        help=(
            "Create one row per adjusted semantic event. Event boundaries use metadata keyframes by default "
            "with task-specific heuristic-waypoint repartition rules for push_buttons, turn_tap, "
            "put_groceries_in_cupboard, and reach_and_drag."
        ),
    )
    parser.add_argument(
        "--keypoint-sample-every-n",
        type=int,
        default=None,
        help=(
            "With --keypoint-action-chunks, sample ordinary current frames demo-globally every N raw frames "
            "(i %% N == 0). The action target is the next keypoint. Keypoint-start rows are also kept for "
            "rollout. Omit or set <=0 to keep the old keypoint-only sampling."
        ),
    )
    parser.add_argument(
        "--event-sample-every-n",
        type=int,
        default=None,
        help=(
            "With --event-action-chunks, add ordinary current-frame rows every N raw frames inside each "
            "event. Intermediate event waypoints are also added as replan states when they have remaining "
            "waypoints. Omit or set <=0 for event-start rows only."
        ),
    )
    parser.add_argument("--action-horizon", type=int, default=16)
    parser.add_argument("--execute-horizon", type=int, default=8)
    parser.add_argument("--video-horizon", type=int, default=15)
    parser.add_argument(
        "--residual-video-exclude-current",
        action="store_true",
        help=(
            "Store H_v future-only residual video frame indices. This samples H_v+1 points from "
            "[current_frame_idx, subgoal_frame_idx] and drops the current point, so current visual "
            "tokens can be supplied separately while the residual video still has fixed H_v length."
        ),
    )
    parser.add_argument(
        "--future-video-end",
        choices=("terminal_keypoint", "episode_last", "next_keypoint"),
        default="terminal_keypoint",
        help=(
            "End frame for residual future-video tokens. Action targets are unchanged: with "
            "--keypoint-action-chunks they still point to the next heuristic keypoint. "
            "episode_last makes the visual future cover (current_frame, last_frame]; "
            "next_keypoint makes it cover (current_frame, immediate next heuristic keypoint]."
        ),
    )
    parser.add_argument(
        "--keypoint-merge-mode",
        choices=("none", "gripper", "short_contact", "gripper_and_short_contact"),
        default="none",
        help=(
            "Optionally remove intermediate heuristic keypoints before building keypoint-action chunks. "
            "gripper merges gripper open/close intervals into the previous interval; short_contact merges "
            "short mostly-vertical contact/press intervals into the previous interval."
        ),
    )
    parser.add_argument(
        "--action-keypoint-source",
        choices=("heuristic_keypoint", "metadata_keyframe", "pnp_semantic_short"),
        default="heuristic_keypoint",
        help=(
            "Keypoint sequence used for action targets when --keypoint-action-chunks is set. "
            "heuristic_keypoint uses the manifest clean_keypoints; metadata_keyframe uses "
            "metadata.json keyframe_indices excluding frame 0; pnp_semantic_short uses a "
            "task-specific lightly merged heuristic sequence for the first PnP task set."
        ),
    )
    parser.add_argument(
        "--future-keypoint-source",
        choices=("same_as_action", "heuristic_keypoint", "metadata_keyframe", "pnp_semantic_short"),
        default="same_as_action",
        help=(
            "Keypoint sequence used only for future-video conditioning endpoints. "
            "same_as_action preserves the old behavior. metadata_keyframe enables metadata "
            "anchors as long future endpoints while action targets can remain heuristic."
        ),
    )
    parser.add_argument(
        "--future-keypoint-merge-mode",
        choices=("same_as_action", "none", "gripper", "short_contact", "gripper_and_short_contact"),
        default="same_as_action",
        help=(
            "Merge mode for the keypoint sequence used only to choose future-video conditioning endpoints. "
            "Use same_as_action for the old behavior. A different value enables macro-future/micro-action "
            "caches, where action targets follow --keypoint-merge-mode but residual future frames end at "
            "the next keypoint from this future-only merged sequence."
        ),
    )
    parser.add_argument("--short-contact-max-interval", type=int, default=18)
    parser.add_argument("--short-contact-xy-threshold", type=float, default=0.03)
    parser.add_argument("--short-contact-min-z-drop", type=float, default=0.04)
    parser.add_argument(
        "--anchor-mode",
        choices=("keyframe", "terminal", "heuristic_keypoint"),
        default="keyframe",
        help=(
            "keyframe uses metadata keyframe_intervals; terminal uses one segment per episode "
            "from first frame to the final keyframe / last frame."
        ),
    )
    parser.add_argument(
        "--action-format",
        choices=("delta7", "absolute7", "absolute8", "absolute_rpy7", "lift3d_delta7", "mole_delta_rpy7"),
        default="absolute7",
        help=(
            "delta7 is the old EE delta target; absolute7 stores absolute xyz+rotvec+gripper; "
            "absolute8 stores absolute xyz+quaternion+gripper; absolute_rpy7 stores absolute xyz+RPY+gripper; "
            "lift3d_delta7 stores delta xyz plus absolute target RPY plus gripper; "
            "mole_delta_rpy7 stores delta xyz plus delta RPY plus gripper."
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
    parser.add_argument("--progress-every", type=int, default=200)
    args = parser.parse_args()
    build_cache(args)


if __name__ == "__main__":
    main()
