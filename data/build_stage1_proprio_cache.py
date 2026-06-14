#!/usr/bin/env python3

import argparse
import json
import pickle
from pathlib import Path

import numpy as np


PROPRIO_MODES = ("ee_rpy", "ee_6d_gripper", "ee_rotvec", "joints", "ee_rpy_joints", "ee_rotvec_joints")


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
    with Path(path).open("rb") as f:
        demo = LooseUnpickler(f).load()
    if not hasattr(demo, "_observations"):
        raise ValueError(f"{path} does not contain a Demo-like object")
    return demo._observations


def read_records(index_path):
    with Path(index_path).open("r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def normalize_quat(q):
    q = np.asarray(q, dtype=np.float64)
    return q / np.clip(np.linalg.norm(q), 1e-12, None)


def quat_to_rpy(q):
    x, y, z, w = normalize_quat(q)
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch_arg = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(pitch_arg)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.asarray([roll, pitch, yaw], dtype=np.float32)


def quat_to_rotvec(q):
    q = normalize_quat(q)
    if q[3] < 0.0:
        q = -q
    xyz = q[:3]
    w = np.clip(q[3], -1.0, 1.0)
    sin_half = np.linalg.norm(xyz)
    angle = 2.0 * np.arctan2(sin_half, w)
    if sin_half <= 1e-8:
        return (2.0 * xyz).astype(np.float32)
    return (xyz * (angle / sin_half)).astype(np.float32)


def get_state_parts(observations, frame_idx):
    obs = observations[int(frame_idx)]
    ee_pose = np.asarray(obs.gripper_pose, dtype=np.float32)
    if ee_pose.shape != (7,):
        raise ValueError(f"Expected EE pose shape (7,), got shape {ee_pose.shape}")
    ee_rpy = np.concatenate([ee_pose[:3], quat_to_rpy(ee_pose[3:7])], axis=0).astype(np.float32)
    ee_rotvec = np.concatenate([ee_pose[:3], quat_to_rotvec(ee_pose[3:7])], axis=0).astype(np.float32)
    joint_positions = np.asarray(obs.joint_positions, dtype=np.float32)
    if joint_positions.shape != (7,):
        raise ValueError(f"Expected 7 arm joint positions, got shape {joint_positions.shape}")
    gripper_joint_positions = getattr(obs, "gripper_joint_positions", None)
    if gripper_joint_positions is None:
        gripper_value = float(obs.gripper_open)
    else:
        gripper_joint_positions = np.asarray(gripper_joint_positions, dtype=np.float32)
        gripper_value = (
            float(obs.gripper_open)
            if gripper_joint_positions.size == 0
            else float(float(gripper_joint_positions[0]) / 0.04 > 0.95)
        )
    gripper_open = np.asarray([gripper_value], dtype=np.float32)
    return ee_rpy, ee_rotvec, gripper_open, joint_positions


def state_labels(mode):
    ee_labels = ["ee_x", "ee_y", "ee_z", "ee_roll", "ee_pitch", "ee_yaw"]
    ee_rotvec_labels = ["ee_x", "ee_y", "ee_z", "ee_rotvec_x", "ee_rotvec_y", "ee_rotvec_z"]
    joint_labels = [f"joint_{i}" for i in range(7)]
    if mode == "ee_rpy":
        return ee_labels + ["gripper_open"]
    if mode == "ee_6d_gripper":
        return ee_labels + ["gripper_open"]
    if mode == "ee_rotvec":
        return ee_rotvec_labels + ["gripper_open"]
    if mode == "joints":
        return joint_labels + ["gripper_open"]
    if mode == "ee_rpy_joints":
        return ee_labels + ["gripper_open"] + joint_labels
    if mode == "ee_rotvec_joints":
        return ee_rotvec_labels + ["gripper_open"] + joint_labels
    raise ValueError(f"Unknown proprio mode: {mode}")


def make_state(observations, frame_idx, mode):
    ee_rpy, ee_rotvec, gripper_open, joint_positions = get_state_parts(observations, frame_idx)
    if mode == "ee_rpy":
        return np.concatenate([ee_rpy, gripper_open], axis=0)
    if mode == "ee_6d_gripper":
        return np.concatenate([ee_rpy, gripper_open], axis=0)
    if mode == "ee_rotvec":
        return np.concatenate([ee_rotvec, gripper_open], axis=0)
    if mode == "joints":
        return np.concatenate([joint_positions, gripper_open], axis=0)
    if mode == "ee_rpy_joints":
        return np.concatenate([ee_rpy, gripper_open, joint_positions], axis=0)
    if mode == "ee_rotvec_joints":
        return np.concatenate([ee_rotvec, gripper_open, joint_positions], axis=0)
    raise ValueError(f"Unknown proprio mode: {mode}")


def build_cache(args):
    action_dir = Path(args.action_dir).resolve()
    index_path = action_dir / "sample_index.jsonl"
    action_files = sorted(action_dir.glob("stage1_actions_h*_exec*.npz"))
    if not action_files:
        raise FileNotFoundError(f"No stage1_actions_h*_exec*.npz in {action_dir}")
    action_npz = np.load(action_files[0])
    splits = action_npz["split"]
    num_rows = len(splits)

    labels = state_labels(args.mode)
    states = np.zeros((num_rows, len(labels)), dtype=np.float32)
    episode_cache = {}
    records_seen = 0
    for record in read_records(index_path):
        row_idx = int(record["row_idx"])
        episode_dir = record["episode_dir"]
        low_dim_obs_path = record.get("low_dim_obs_path")
        cache_key = str(low_dim_obs_path or episode_dir)
        if cache_key not in episode_cache:
            if len(episode_cache) >= args.max_cached_episodes:
                episode_cache.clear()
            if low_dim_obs_path:
                episode_cache[cache_key] = load_observations(low_dim_obs_path)
            else:
                episode_cache[cache_key] = load_observations(Path(episode_dir) / "low_dim_obs.pkl")
        states[row_idx] = make_state(episode_cache[cache_key], int(record["current_frame_idx"]), args.mode)
        records_seen += 1
        if args.progress_every and records_seen % args.progress_every == 0:
            print(f"processed_rows={records_seen}/{num_rows}", flush=True)

    if records_seen != num_rows:
        raise RuntimeError(f"Read {records_seen} records from {index_path}, expected {num_rows}")
    if not np.isfinite(states).all():
        raise RuntimeError("Non-finite values found in proprio state cache.")

    train = states[splits == 0]
    mean = train.mean(axis=0).astype(np.float32)
    std = np.maximum(train.std(axis=0).astype(np.float32), 1e-4)

    state_path = action_dir / f"current_proprio_state_{args.mode}.npy"
    stats_path = action_dir / f"current_proprio_state_{args.mode}_stats.npz"
    summary_path = action_dir / f"current_proprio_state_{args.mode}_summary.json"
    np.save(state_path, states)
    np.savez(stats_path, mean=mean, std=std)

    summary = {
        "action_dir": str(action_dir),
        "mode": args.mode,
        "num_rows": int(num_rows),
        "state_path": str(state_path),
        "stats_path": str(stats_path),
        "definition": "current_proprio_state at current_frame_idx",
        "labels": labels,
        "shape": list(states.shape),
        "mean_train": mean.tolist(),
        "std_train": std.tolist(),
        "min_all": states.min(axis=0).tolist(),
        "max_all": states.max(axis=0).tolist(),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--action-dir", required=True)
    parser.add_argument("--mode", choices=PROPRIO_MODES, default="ee_rotvec")
    parser.add_argument("--max-cached-episodes", type=int, default=64)
    parser.add_argument("--progress-every", type=int, default=5000)
    args = parser.parse_args()
    if args.mode == "ee_6d_gripper":
        args.mode = "ee_rpy"
    build_cache(args)


if __name__ == "__main__":
    main()
