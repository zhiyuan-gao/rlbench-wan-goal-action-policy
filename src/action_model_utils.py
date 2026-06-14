import json
import math
from pathlib import Path

import numpy as np
import torch


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def torch_load(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def choose_checkpoint(policy_dir, checkpoint):
    policy_dir = Path(policy_dir)
    if checkpoint in ("best", "last", "latest"):
        path = policy_dir / f"{checkpoint}.pt"
    else:
        path = Path(checkpoint)
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def normalize_quat(q):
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


def rotvec_to_quat(rotvec):
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    half = 0.5 * angle
    scale = np.empty_like(angle)
    small = angle < 1e-8
    scale[small] = 0.5
    scale[~small] = np.sin(half[~small]) / angle[~small]
    xyz = rotvec * scale
    w = np.cos(half)
    return normalize_quat(np.concatenate([xyz, w], axis=-1))


def cumulative_rot_quat(rotvec_seq):
    step_quat = rotvec_to_quat(rotvec_seq)
    batch, horizon = step_quat.shape[:2]
    out = np.zeros((batch, horizon, 4), dtype=np.float64)
    cur = np.zeros((batch, 4), dtype=np.float64)
    cur[:, 3] = 1.0
    for i in range(horizon):
        cur = quat_mul(step_quat[:, i], cur)
        out[:, i] = cur
    return out


def quat_angle_rad(q):
    q = normalize_quat(q)
    w = np.clip(np.abs(q[..., 3]), -1.0, 1.0)
    return 2.0 * np.arccos(w)


class MetricAccumulator:
    def __init__(self, execute_horizon, xyz_success_threshold, rot_success_threshold_deg):
        self.execute_horizon = execute_horizon
        self.xyz_success_threshold = xyz_success_threshold
        self.rot_success_threshold_rad = math.radians(rot_success_threshold_deg)
        self.valid_steps = 0
        self.action_sq_sum = 0.0
        self.action_dim_count = 0
        self.xyz_l2_sum = 0.0
        self.rot_l2_sum = 0.0
        self.gripper_abs_sum = 0.0
        self.gripper_correct = 0
        self.endpoint_count = 0
        self.endpoint_xyz_sum = 0.0
        self.endpoint_rot_sum = 0.0
        self.endpoint_gripper_correct = 0
        self.proxy_success = 0
        self.full_endpoint_count = 0
        self.full_endpoint_xyz_sum = 0.0
        self.full_endpoint_rot_sum = 0.0

    def update(self, pred, target, mask):
        valid = mask > 0.5
        if not np.any(valid):
            return
        diff = pred - target
        self.valid_steps += int(valid.sum())
        self.action_sq_sum += float(np.square(diff[valid]).sum())
        self.action_dim_count += int(valid.sum() * pred.shape[-1])
        self.xyz_l2_sum += float(np.linalg.norm(diff[..., :3], axis=-1)[valid].sum())
        self.rot_l2_sum += float(np.linalg.norm(diff[..., 3:6], axis=-1)[valid].sum())
        self.gripper_abs_sum += float(np.abs(diff[..., 6])[valid].sum())
        self.gripper_correct += int(((pred[..., 6] >= 0.5) == (target[..., 6] >= 0.5))[valid].sum())

        valid_counts = valid.sum(axis=1).astype(np.int64)
        keep = valid_counts > 0
        if not np.any(keep):
            return

        pred_xyz_cum = np.cumsum(pred[..., :3], axis=1)
        target_xyz_cum = np.cumsum(target[..., :3], axis=1)
        pred_rot_cum = cumulative_rot_quat(pred[..., 3:6])
        target_rot_cum = cumulative_rot_quat(target[..., 3:6])

        exec_idx = np.minimum(valid_counts, self.execute_horizon) - 1
        row = np.arange(len(valid_counts))
        keep_rows = row[keep]
        exec_idx_keep = exec_idx[keep]
        exec_xyz = np.linalg.norm(
            pred_xyz_cum[keep_rows, exec_idx_keep] - target_xyz_cum[keep_rows, exec_idx_keep],
            axis=-1,
        )
        exec_rot = quat_angle_rad(
            quat_mul(pred_rot_cum[keep_rows, exec_idx_keep], quat_inv(target_rot_cum[keep_rows, exec_idx_keep]))
        )
        exec_gripper = (pred[keep_rows, exec_idx_keep, 6] >= 0.5) == (target[keep_rows, exec_idx_keep, 6] >= 0.5)
        proxy_success = (
            (exec_xyz < self.xyz_success_threshold)
            & (exec_rot < self.rot_success_threshold_rad)
            & exec_gripper
        )

        self.endpoint_count += int(len(exec_xyz))
        self.endpoint_xyz_sum += float(exec_xyz.sum())
        self.endpoint_rot_sum += float(exec_rot.sum())
        self.endpoint_gripper_correct += int(exec_gripper.sum())
        self.proxy_success += int(proxy_success.sum())

        full_idx = valid_counts[keep] - 1
        full_xyz = np.linalg.norm(
            pred_xyz_cum[keep_rows, full_idx] - target_xyz_cum[keep_rows, full_idx],
            axis=-1,
        )
        full_rot = quat_angle_rad(
            quat_mul(pred_rot_cum[keep_rows, full_idx], quat_inv(target_rot_cum[keep_rows, full_idx]))
        )
        self.full_endpoint_count += int(len(full_xyz))
        self.full_endpoint_xyz_sum += float(full_xyz.sum())
        self.full_endpoint_rot_sum += float(full_rot.sum())

    def as_dict(self):
        out = {
            "valid_steps": self.valid_steps,
            "samples_with_endpoint": self.endpoint_count,
        }
        if self.action_dim_count:
            out.update(
                {
                    "action_mse": self.action_sq_sum / self.action_dim_count,
                    "xyz_l2_mean_m": self.xyz_l2_sum / self.valid_steps,
                    "rotvec_l2_mean_rad": self.rot_l2_sum / self.valid_steps,
                    "rotvec_l2_mean_deg": math.degrees(self.rot_l2_sum / self.valid_steps),
                    "gripper_abs_mean": self.gripper_abs_sum / self.valid_steps,
                    "gripper_accuracy": self.gripper_correct / self.valid_steps,
                }
            )
        if self.endpoint_count:
            out.update(
                {
                    "exec_endpoint_xyz_l2_mean_m": self.endpoint_xyz_sum / self.endpoint_count,
                    "exec_endpoint_rot_mean_rad": self.endpoint_rot_sum / self.endpoint_count,
                    "exec_endpoint_rot_mean_deg": math.degrees(self.endpoint_rot_sum / self.endpoint_count),
                    "exec_endpoint_gripper_accuracy": self.endpoint_gripper_correct / self.endpoint_count,
                    "exec_proxy_success_rate": self.proxy_success / self.endpoint_count,
                }
            )
        if self.full_endpoint_count:
            out.update(
                {
                    "chunk_endpoint_xyz_l2_mean_m": self.full_endpoint_xyz_sum / self.full_endpoint_count,
                    "chunk_endpoint_rot_mean_rad": self.full_endpoint_rot_sum / self.full_endpoint_count,
                    "chunk_endpoint_rot_mean_deg": math.degrees(self.full_endpoint_rot_sum / self.full_endpoint_count),
                }
            )
        return out
