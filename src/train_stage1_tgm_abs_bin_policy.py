#!/usr/bin/env python3

import argparse
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

from train_stage15_action_diffusion import (
    CrossAttentionBlock,
    normalize_proprio_mode,
    proprio_labels,
)


@dataclass(frozen=True)
class ReplayConfig:
    name: str
    action_dir: Path
    feature_dir: Path
    video_latent_dir: Path


def parse_replay(value):
    parts = value.split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            "--replay must be name,action_dir,feature_dir,video_latent_dir"
        )
    name, action_dir, feature_dir, video_latent_dir = [x.strip() for x in parts]
    if not name:
        raise argparse.ArgumentTypeError("Replay name must be non-empty")
    return ReplayConfig(
        name=name,
        action_dir=Path(action_dir).resolve(),
        feature_dir=Path(feature_dir).resolve(),
        video_latent_dir=Path(video_latent_dir).resolve(),
    )


def parse_action_file_horizons(path):
    match = re.search(r"stage1_actions_h(\d+)_exec(\d+)\.npz$", path.name)
    if not match:
        return None, None
    return int(match.group(1)), int(match.group(2))


def select_action_file(action_dir, action_horizon=None, execute_horizon=None):
    action_files = sorted(action_dir.glob("stage1_actions_h*_exec*.npz"))
    if not action_files:
        raise FileNotFoundError(f"No stage1_actions_h*_exec*.npz in {action_dir}")
    if action_horizon is None and execute_horizon is None:
        return action_files[0]
    matches = []
    for path in action_files:
        h_a, h_e = parse_action_file_horizons(path)
        if action_horizon is not None and h_a != int(action_horizon):
            continue
        if execute_horizon is not None and h_e != int(execute_horizon):
            continue
        matches.append(path)
    if not matches:
        wanted = (
            f"H_a={action_horizon if action_horizon is not None else '*'}, "
            f"H_e={execute_horizon if execute_horizon is not None else '*'}"
        )
        raise FileNotFoundError(f"No action cache matching {wanted} in {action_dir}")
    return matches[0]


def read_records_by_row(index_path, expected_rows):
    records = [None] * int(expected_rows)
    with Path(index_path).open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            row_idx = int(record["row_idx"])
            if row_idx < 0 or row_idx >= expected_rows:
                raise ValueError(f"{index_path}: row_idx={row_idx} is outside [0, {expected_rows})")
            records[row_idx] = record
    missing = [idx for idx, record in enumerate(records) if record is None]
    if missing:
        preview = ", ".join(str(x) for x in missing[:10])
        raise ValueError(f"{index_path}: missing row records: {preview}")
    return records


class Stage1ReplayDataset(Dataset):
    def __init__(
        self,
        replay,
        replay_id,
        split,
        proprio_mode="ee_rotvec",
        action_horizon=None,
        execute_horizon=None,
        max_samples=None,
        max_episodes_per_task=None,
    ):
        self.replay = replay
        self.replay_id = int(replay_id)
        self.split = split
        self.proprio_mode = normalize_proprio_mode(proprio_mode)
        self.action_file = select_action_file(replay.action_dir, action_horizon, execute_horizon)

        data = np.load(self.action_file, mmap_mode="r")
        required = ("target_xyz_bin", "target_rot_bin", "target_gripper", "split")
        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(f"{self.action_file} is missing required arrays: {missing}")

        split_id = 0 if split == "train" else 1
        indices = np.flatnonzero(data["split"] == split_id).astype(np.int64)
        self.episode_counts_by_task = {}
        if max_episodes_per_task is not None:
            records_by_row = read_records_by_row(replay.action_dir / "sample_index.jsonl", len(data["split"]))
            indices, episode_counts = self._filter_indices_by_episode(
                indices,
                records_by_row,
                int(max_episodes_per_task),
            )
            self.episode_counts_by_task = episode_counts
        if max_samples is not None:
            indices = indices[: int(max_samples)]
        if len(indices) == 0:
            raise ValueError(f"{replay.name} has no rows for split={split}")
        self.indices = indices

        self.target_xyz_bin = data["target_xyz_bin"]
        self.target_rot_bin = data["target_rot_bin"]
        self.target_gripper = data["target_gripper"]
        self.task_id = data["task_id"] if "task_id" in data else None
        self.ignore_collision = data["ignore_collision"] if "ignore_collision" in data else None

        self.scene_bounds = np.asarray(data["scene_bounds"], dtype=np.float32) if "scene_bounds" in data else None
        self.xyz_bins = int(data["xyz_num_bins"]) if "xyz_num_bins" in data else int(self.target_xyz_bin.max()) + 1
        rotation_resolution = int(data["rotation_resolution"]) if "rotation_resolution" in data else 5
        self.rotation_resolution = rotation_resolution
        self.rot_bins = int(round(360.0 / float(rotation_resolution)))

        self.text_features = np.load(replay.feature_dir / "text_features.npy", mmap_mode="r")
        self.text_idx = np.load(replay.feature_dir / "text_indices.npy", mmap_mode="r")
        if len(self.text_idx) != len(data["split"]):
            raise ValueError(
                f"{replay.feature_dir}/text_indices.npy rows={len(self.text_idx)} "
                f"do not match action rows={len(data['split'])}"
            )

        proprio_path = replay.action_dir / f"current_proprio_state_{self.proprio_mode}.npy"
        proprio_stats_path = replay.action_dir / f"current_proprio_state_{self.proprio_mode}_stats.npz"
        if not proprio_path.exists() or not proprio_stats_path.exists():
            raise FileNotFoundError(
                f"Missing proprio cache for {replay.name}: {proprio_path} / {proprio_stats_path}"
            )
        self.proprio_state = np.load(proprio_path, mmap_mode="r")
        stats = np.load(proprio_stats_path)
        self.proprio_mean = stats["mean"].astype(np.float32)
        self.proprio_std = np.maximum(stats["std"].astype(np.float32), 1e-4)
        if len(self.proprio_state) != len(data["split"]):
            raise ValueError(
                f"{proprio_path} rows={len(self.proprio_state)} do not match action rows={len(data['split'])}"
            )

        latent_path = replay.video_latent_dir / "video_latents.npy"
        if not latent_path.exists():
            raise FileNotFoundError(latent_path)
        self.video_latents = np.load(latent_path, mmap_mode="r")
        if self.video_latents.ndim != 3:
            raise ValueError(f"{latent_path} must have shape [N,L,D], got {self.video_latents.shape}")
        if len(self.video_latents) != len(data["split"]):
            raise ValueError(
                f"{latent_path} rows={len(self.video_latents)} do not match action rows={len(data['split'])}"
            )
        self.video_latent_type_ids = self._load_latent_ids("video_latent_type_ids.npy")
        self.video_latent_view_ids = self._load_latent_ids("video_latent_view_ids.npy")
        self.video_latent_time_ids = self._load_latent_ids("video_latent_time_ids.npy")

    @staticmethod
    def _filter_indices_by_episode(indices, records_by_row, max_episodes_per_task):
        if max_episodes_per_task <= 0:
            return indices, {}
        selected_by_task = {}
        kept = []
        for row_idx in indices:
            record = records_by_row[int(row_idx)]
            task = str(record["task"])
            episode_key = (str(record["variation"]), str(record["episode"]))
            selected = selected_by_task.setdefault(task, [])
            if episode_key not in selected:
                if len(selected) >= max_episodes_per_task:
                    continue
                selected.append(episode_key)
            kept.append(int(row_idx))
        counts = {task: len(episodes) for task, episodes in selected_by_task.items()}
        return np.asarray(kept, dtype=np.int64), counts

    def _load_latent_ids(self, filename):
        path = self.replay.video_latent_dir / filename
        if not path.exists():
            raise FileNotFoundError(path)
        ids = np.load(path, mmap_mode="r")
        if ids.ndim == 1 and ids.shape[0] != self.video_latents.shape[1]:
            raise ValueError(f"{path} length must match token count {self.video_latents.shape[1]}")
        if ids.ndim == 2 and ids.shape[1] != self.video_latents.shape[1]:
            raise ValueError(f"{path} second dimension must match token count {self.video_latents.shape[1]}")
        if ids.ndim not in (1, 2):
            raise ValueError(f"{path} must have shape [L] or [N,L]")
        return ids

    def _ids_for_row(self, ids, row_idx):
        if ids.ndim == 1:
            return ids.astype(np.int64)
        return ids[row_idx].astype(np.int64)

    def __len__(self):
        return int(len(self.indices))

    def __getitem__(self, item):
        row_idx = int(self.indices[int(item)])
        latent_tokens = self.video_latents[row_idx].astype(np.float32)
        proprio = ((self.proprio_state[row_idx] - self.proprio_mean) / self.proprio_std).astype(np.float32)
        task_id = -1 if self.task_id is None else int(self.task_id[row_idx])
        ignore_collision = -1 if self.ignore_collision is None else int(self.ignore_collision[row_idx])
        return {
            "row_idx": np.asarray(row_idx, dtype=np.int64),
            "replay_id": np.asarray(self.replay_id, dtype=np.int64),
            "task_id": np.asarray(task_id, dtype=np.int64),
            "ignore_collision": np.asarray(ignore_collision, dtype=np.int64),
            "target_xyz_bin": self.target_xyz_bin[row_idx].astype(np.int64),
            "target_rot_bin": self.target_rot_bin[row_idx].astype(np.int64),
            "target_gripper": np.asarray(int(self.target_gripper[row_idx]), dtype=np.float32),
            "text_token": self.text_features[self.text_idx[row_idx]].astype(np.float32),
            "proprio_state": proprio,
            "latent_tokens": latent_tokens,
            "latent_type_ids": self._ids_for_row(self.video_latent_type_ids, row_idx),
            "latent_view_ids": self._ids_for_row(self.video_latent_view_ids, row_idx),
            "latent_time_ids": self._ids_for_row(self.video_latent_time_ids, row_idx),
        }


class MixedReplayDataset(Dataset):
    def __init__(self, datasets, sampling="balanced"):
        if not datasets:
            raise ValueError("At least one replay dataset is required")
        self.datasets = list(datasets)
        self.sampling = sampling
        if sampling not in ("balanced", "proportional"):
            raise ValueError(f"Unknown replay sampling: {sampling}")
        if sampling == "proportional":
            offsets = [0]
            for dataset in self.datasets:
                offsets.append(offsets[-1] + len(dataset))
            self.offsets = offsets
            self.length = offsets[-1]
        else:
            self.max_len = max(len(dataset) for dataset in self.datasets)
            self.length = self.max_len * len(self.datasets)

    def __len__(self):
        return int(self.length)

    def __getitem__(self, item):
        item = int(item)
        if self.sampling == "proportional":
            dataset_id = int(np.searchsorted(self.offsets, item, side="right") - 1)
            local_idx = item - self.offsets[dataset_id]
            return self.datasets[dataset_id][local_idx]
        dataset_id = item % len(self.datasets)
        local_idx = (item // len(self.datasets)) % len(self.datasets[dataset_id])
        return self.datasets[dataset_id][local_idx]


class ReplayPairDataset(Dataset):
    def __init__(self, datasets):
        if len(datasets) < 2:
            raise ValueError("ReplayPairDataset needs at least two replay datasets")
        self.datasets = list(datasets)
        self.length = max(len(dataset) for dataset in self.datasets)

    def __len__(self):
        return int(self.length)

    def __getitem__(self, item):
        item = int(item)
        return tuple(dataset[item % len(dataset)] for dataset in self.datasets)


def collate_stage1(batch):
    if batch and isinstance(batch[0], (tuple, list)):
        batch = [sample for group in batch for sample in group]
    return {
        "row_idx": torch.from_numpy(np.stack([b["row_idx"] for b in batch])),
        "replay_id": torch.from_numpy(np.stack([b["replay_id"] for b in batch])),
        "task_id": torch.from_numpy(np.stack([b["task_id"] for b in batch])),
        "ignore_collision": torch.from_numpy(np.stack([b["ignore_collision"] for b in batch])),
        "target_xyz_bin": torch.from_numpy(np.stack([b["target_xyz_bin"] for b in batch])),
        "target_rot_bin": torch.from_numpy(np.stack([b["target_rot_bin"] for b in batch])),
        "target_gripper": torch.from_numpy(np.stack([b["target_gripper"] for b in batch])),
        "text_token": torch.from_numpy(np.stack([b["text_token"] for b in batch])),
        "proprio_state": torch.from_numpy(np.stack([b["proprio_state"] for b in batch])),
        "latent_tokens": torch.from_numpy(np.stack([b["latent_tokens"] for b in batch])),
        "latent_type_ids": torch.from_numpy(np.stack([b["latent_type_ids"] for b in batch])),
        "latent_view_ids": torch.from_numpy(np.stack([b["latent_view_ids"] for b in batch])),
        "latent_time_ids": torch.from_numpy(np.stack([b["latent_time_ids"] for b in batch])),
    }


class Stage1TGMAbsBinPolicy(nn.Module):
    def __init__(
        self,
        text_dim,
        proprio_dim,
        latent_dim,
        xyz_bins,
        rot_bins,
        d_model=512,
        nhead=8,
        cond_layers=4,
        action_layers=8,
        dropout=0.1,
        max_cond_tokens=1024,
        num_types=5,
        num_views=4,
        max_time_id=17,
    ):
        super().__init__()
        self.xyz_bins = int(xyz_bins)
        self.rot_bins = int(rot_bins)
        self.latent_proj = nn.Linear(latent_dim, d_model)
        self.text_proj = nn.Linear(text_dim, d_model)
        self.proprio_proj = nn.Linear(proprio_dim, d_model)
        self.type_embed = nn.Embedding(num_types, d_model)
        self.view_embed = nn.Embedding(num_views, d_model)
        self.time_embed = nn.Embedding(max_time_id, d_model)
        self.cond_pos = nn.Parameter(torch.zeros(1, max_cond_tokens, d_model))
        self.action_query = nn.Parameter(torch.zeros(1, 1, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.cond_encoder = nn.TransformerEncoder(encoder_layer, num_layers=cond_layers)
        self.action_blocks = nn.ModuleList(
            [CrossAttentionBlock(d_model, nhead, dropout) for _ in range(action_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.xyz_heads = nn.ModuleList([nn.Linear(d_model, xyz_bins) for _ in range(3)])
        self.rot_heads = nn.ModuleList([nn.Linear(d_model, rot_bins) for _ in range(3)])
        self.gripper_head = nn.Linear(d_model, 1)

        nn.init.normal_(self.cond_pos, std=0.02)
        nn.init.normal_(self.action_query, std=0.02)

    def encode_condition(
        self,
        text_token,
        proprio_state,
        latent_tokens,
        latent_type_ids,
        latent_view_ids,
        latent_time_ids,
    ):
        batch = latent_tokens.shape[0]
        latent_cond = (
            self.latent_proj(latent_tokens)
            + self.type_embed(latent_type_ids)
            + self.view_embed(latent_view_ids)
            + self.time_embed(latent_time_ids)
        )
        text_type = torch.full((batch, 1), 3, device=latent_tokens.device, dtype=torch.long)
        text_view = torch.full((batch, 1), 3, device=latent_tokens.device, dtype=torch.long)
        text_time = torch.full((batch, 1), 16, device=latent_tokens.device, dtype=torch.long)
        text_cond = (
            self.text_proj(text_token).unsqueeze(1)
            + self.type_embed(text_type)
            + self.view_embed(text_view)
            + self.time_embed(text_time)
        )
        proprio_type = torch.full((batch, 1), 4, device=latent_tokens.device, dtype=torch.long)
        proprio_view = torch.full((batch, 1), 3, device=latent_tokens.device, dtype=torch.long)
        proprio_time = torch.zeros((batch, 1), device=latent_tokens.device, dtype=torch.long)
        proprio_cond = (
            self.proprio_proj(proprio_state).unsqueeze(1)
            + self.type_embed(proprio_type)
            + self.view_embed(proprio_view)
            + self.time_embed(proprio_time)
        )
        cond = torch.cat([latent_cond, text_cond, proprio_cond], dim=1)
        if cond.shape[1] > self.cond_pos.shape[1]:
            raise ValueError(
                f"Condition has {cond.shape[1]} tokens, but max_cond_tokens={self.cond_pos.shape[1]}"
            )
        cond = cond + self.cond_pos[:, : cond.shape[1]]
        return self.cond_encoder(cond)

    def forward(
        self,
        text_token,
        proprio_state,
        latent_tokens,
        latent_type_ids,
        latent_view_ids,
        latent_time_ids,
    ):
        cond = self.encode_condition(
            text_token,
            proprio_state,
            latent_tokens,
            latent_type_ids,
            latent_view_ids,
            latent_time_ids,
        )
        action = self.action_query.expand(cond.shape[0], -1, -1)
        for block in self.action_blocks:
            action = block(action, cond)
        token = self.final_norm(action[:, 0])
        xyz_logits = torch.stack([head(token) for head in self.xyz_heads], dim=1)
        rot_logits = torch.stack([head(token) for head in self.rot_heads], dim=1)
        gripper_logit = self.gripper_head(token).squeeze(-1)
        return {
            "xyz_logits": xyz_logits,
            "rot_logits": rot_logits,
            "gripper_logit": gripper_logit,
        }


def make_lr_scheduler(optimizer, max_steps, warmup_steps, min_lr_ratio):
    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-8, float(step + 1) / float(warmup_steps))
        if max_steps is None:
            return 1.0
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def move_batch(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def forward_loss(model, batch, args):
    out = model(
        text_token=batch["text_token"],
        proprio_state=batch["proprio_state"],
        latent_tokens=batch["latent_tokens"],
        latent_type_ids=batch["latent_type_ids"],
        latent_view_ids=batch["latent_view_ids"],
        latent_time_ids=batch["latent_time_ids"],
    )
    xyz_target = batch["target_xyz_bin"].long()
    rot_target = batch["target_rot_bin"].long()
    gripper_target = batch["target_gripper"].float()

    xyz_loss = sum(
        F.cross_entropy(out["xyz_logits"][:, axis], xyz_target[:, axis])
        for axis in range(3)
    ) / 3.0
    rot_loss = sum(
        F.cross_entropy(out["rot_logits"][:, axis], rot_target[:, axis])
        for axis in range(3)
    ) / 3.0
    grip_loss = F.binary_cross_entropy_with_logits(out["gripper_logit"], gripper_target)
    loss = (
        args.xyz_loss_weight * xyz_loss
        + args.rot_loss_weight * rot_loss
        + args.gripper_loss_weight * grip_loss
    )
    return loss, out, {
        "xyz_loss": float(xyz_loss.detach().cpu()),
        "rot_loss": float(rot_loss.detach().cpu()),
        "gripper_loss": float(grip_loss.detach().cpu()),
    }


def batch_metrics(out, batch):
    xyz_pred = out["xyz_logits"].argmax(dim=-1)
    rot_pred = out["rot_logits"].argmax(dim=-1)
    grip_pred = (torch.sigmoid(out["gripper_logit"]) >= 0.5).long()
    xyz_target = batch["target_xyz_bin"].long()
    rot_target = batch["target_rot_bin"].long()
    grip_target = batch["target_gripper"].long()
    return {
        "xyz_axis_acc": (xyz_pred == xyz_target).float().mean(),
        "xyz_all_acc": (xyz_pred == xyz_target).all(dim=1).float().mean(),
        "rot_axis_acc": (rot_pred == rot_target).float().mean(),
        "rot_all_acc": (rot_pred == rot_target).all(dim=1).float().mean(),
        "gripper_acc": (grip_pred == grip_target).float().mean(),
    }


def save_checkpoint(path, model, config, step, val_metrics, optimizer=None, scheduler=None):
    payload = {
        "model": model.state_dict(),
        "config": config,
        "step": int(step),
        "val_metrics": val_metrics,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    torch.save(payload, path)


def dataset_metadata(datasets):
    first = datasets[0]
    for dataset in datasets[1:]:
        if dataset.xyz_bins != first.xyz_bins:
            raise ValueError(f"xyz_bins mismatch: {dataset.replay.name}={dataset.xyz_bins}, expected {first.xyz_bins}")
        if dataset.rot_bins != first.rot_bins:
            raise ValueError(f"rot_bins mismatch: {dataset.replay.name}={dataset.rot_bins}, expected {first.rot_bins}")
        if dataset.rotation_resolution != first.rotation_resolution:
            raise ValueError(
                f"rotation_resolution mismatch: {dataset.replay.name}={dataset.rotation_resolution}, "
                f"expected {first.rotation_resolution}"
            )
        if dataset.video_latents.shape[1:] != first.video_latents.shape[1:]:
            raise ValueError(
                f"latent shape mismatch: {dataset.replay.name}={dataset.video_latents.shape[1:]}, "
                f"expected {first.video_latents.shape[1:]}"
            )
        if dataset.text_features.shape[-1] != first.text_features.shape[-1]:
            raise ValueError("text feature dimension mismatch across replays")
        if dataset.proprio_state.shape[-1] != first.proprio_state.shape[-1]:
            raise ValueError("proprio dimension mismatch across replays")
    return {
        "xyz_bins": int(first.xyz_bins),
        "rot_bins": int(first.rot_bins),
        "rotation_resolution": int(first.rotation_resolution),
        "scene_bounds": first.scene_bounds.tolist() if first.scene_bounds is not None else None,
        "latent_tokens": int(first.video_latents.shape[1]),
        "latent_dim": int(first.video_latents.shape[2]),
        "text_dim": int(first.text_features.shape[-1]),
        "proprio_dim": int(first.proprio_state.shape[-1]),
    }


def train(args):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if distributed and torch.cuda.is_available() and args.device == "cuda":
        torch.cuda.set_device(local_rank)
    if distributed and not dist.is_initialized():
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    rank = dist.get_rank() if distributed else 0
    is_main = rank == 0

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    if distributed and torch.cuda.is_available() and args.device == "cuda":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    def distributed_barrier():
        if not distributed:
            return
        if device.type == "cuda":
            dist.barrier(device_ids=[local_rank])
        else:
            dist.barrier()

    out_dir = Path(args.out_dir).resolve()
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    distributed_barrier()
    proprio_mode = normalize_proprio_mode(args.proprio_mode)

    train_replays = [
        Stage1ReplayDataset(
            replay,
            replay_id=i,
            split="train",
            proprio_mode=proprio_mode,
            action_horizon=args.action_horizon,
            execute_horizon=args.execute_horizon,
            max_samples=args.max_train_samples_per_replay,
        )
        for i, replay in enumerate(args.replay)
    ]
    val_replays = []
    if args.eval_every > 0:
        val_replays = [
            Stage1ReplayDataset(
                replay,
                replay_id=i,
                split="val",
                proprio_mode=proprio_mode,
                action_horizon=args.action_horizon,
                execute_horizon=args.execute_horizon,
                max_samples=args.max_val_samples_per_replay,
                max_episodes_per_task=args.max_val_episodes_per_task,
            )
            for i, replay in enumerate(args.replay)
        ]
    meta = dataset_metadata(train_replays + val_replays)
    if args.train_replay_sampling == "paired":
        train_set = ReplayPairDataset(train_replays)
        train_batch_size = max(1, args.batch_size // len(train_replays))
    else:
        train_set = MixedReplayDataset(train_replays, sampling=args.train_replay_sampling)
        train_batch_size = args.batch_size
    val_set = MixedReplayDataset(val_replays, sampling="proportional") if val_replays else None
    train_sampler = (
        DistributedSampler(train_set, num_replicas=world_size, rank=rank, shuffle=True)
        if distributed
        else None
    )
    val_sampler = (
        DistributedSampler(val_set, num_replicas=world_size, rank=rank, shuffle=False)
        if distributed and val_set is not None
        else None
    )

    train_loader = DataLoader(
        train_set,
        batch_size=train_batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_stage1,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    val_loader = (
        DataLoader(
            val_set,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=val_sampler,
            num_workers=args.num_workers,
            collate_fn=collate_stage1,
            pin_memory=device.type == "cuda",
        )
        if val_set is not None
        else None
    )

    model = Stage1TGMAbsBinPolicy(
        text_dim=meta["text_dim"],
        proprio_dim=meta["proprio_dim"],
        latent_dim=meta["latent_dim"],
        xyz_bins=meta["xyz_bins"],
        rot_bins=meta["rot_bins"],
        d_model=args.d_model,
        nhead=args.nhead,
        cond_layers=args.cond_layers,
        action_layers=args.action_layers,
        dropout=args.dropout,
        max_cond_tokens=max(args.max_cond_tokens, meta["latent_tokens"] + 2),
    ).to(device)
    if distributed:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = make_lr_scheduler(optimizer, args.max_steps, args.warmup_steps, args.min_lr_ratio)
    amp_enabled = args.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and args.amp_dtype == "float16")

    config = vars(args).copy()
    config["replay"] = [
        {
            "name": replay.name,
            "action_dir": str(replay.action_dir),
            "feature_dir": str(replay.feature_dir),
            "video_latent_dir": str(replay.video_latent_dir),
        }
        for replay in args.replay
    ]
    config.update(
        {
            "model_type": "stage1_tgm_abs_bin_policy",
            "proprio_mode": proprio_mode,
            "proprio_labels": proprio_labels(proprio_mode),
            "train_replay_sampling": args.train_replay_sampling,
            "train_samples_by_replay": {d.replay.name: len(d) for d in train_replays},
            "val_samples_by_replay": {d.replay.name: len(d) for d in val_replays},
            "val_episode_counts_by_replay": {d.replay.name: d.episode_counts_by_task for d in val_replays},
            "effective_train_samples": len(train_set),
            "val_samples": len(val_set) if val_set is not None else 0,
            "requested_batch_size": int(args.batch_size),
            "train_loader_batch_size": int(train_batch_size),
            **meta,
        }
    )
    config["distributed"] = {
        "enabled": bool(distributed),
        "world_size": int(world_size),
        "rank": int(rank),
    }
    if is_main:
        (out_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")

    @torch.inference_mode()
    def run_eval():
        model.eval()
        metric_names = (
            "loss",
            "xyz_loss",
            "rot_loss",
            "gripper_loss",
            "xyz_axis_acc",
            "xyz_all_acc",
            "rot_axis_acc",
            "rot_all_acc",
            "gripper_acc",
        )
        total_sums = torch.zeros((len(metric_names),), dtype=torch.float64, device=device)
        total_count = torch.zeros((1,), dtype=torch.float64, device=device)
        replay_sums = torch.zeros((len(args.replay), 5), dtype=torch.float64, device=device)
        replay_counts = torch.zeros((len(args.replay),), dtype=torch.float64, device=device)
        for batch in val_loader:
            batch = move_batch(batch, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                loss, out, loss_parts = forward_loss(model, batch, args)
            metrics = batch_metrics(out, batch)
            batch_size = int(batch["target_gripper"].shape[0])
            values = {
                "loss": float(loss.detach().cpu()),
                "xyz_loss": loss_parts["xyz_loss"],
                "rot_loss": loss_parts["rot_loss"],
                "gripper_loss": loss_parts["gripper_loss"],
                **{key: float(value.detach().cpu()) for key, value in metrics.items()},
            }
            for metric_idx, name in enumerate(metric_names):
                total_sums[metric_idx] += values[name] * batch_size
            total_count[0] += batch_size

            xyz_pred = out["xyz_logits"].argmax(dim=-1)
            rot_pred = out["rot_logits"].argmax(dim=-1)
            grip_pred = (torch.sigmoid(out["gripper_logit"]) >= 0.5).long()
            xyz_target = batch["target_xyz_bin"].long()
            rot_target = batch["target_rot_bin"].long()
            grip_target = batch["target_gripper"].long()
            for replay_id in batch["replay_id"].unique():
                rid = int(replay_id.item())
                mask = batch["replay_id"] == replay_id
                count = int(mask.sum().item())
                replay_counts[rid] += count
                replay_sums[rid, 0] += float((xyz_pred[mask] == xyz_target[mask]).float().mean()) * count
                replay_sums[rid, 1] += float((xyz_pred[mask] == xyz_target[mask]).all(dim=1).float().mean()) * count
                replay_sums[rid, 2] += float((rot_pred[mask] == rot_target[mask]).float().mean()) * count
                replay_sums[rid, 3] += float((rot_pred[mask] == rot_target[mask]).all(dim=1).float().mean()) * count
                replay_sums[rid, 4] += float((grip_pred[mask] == grip_target[mask]).float().mean()) * count

        if distributed:
            dist.all_reduce(total_sums, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_count, op=dist.ReduceOp.SUM)
            dist.all_reduce(replay_sums, op=dist.ReduceOp.SUM)
            dist.all_reduce(replay_counts, op=dist.ReduceOp.SUM)
        denom = float(total_count.item()) if total_count.item() > 0 else 1.0
        averaged = {
            name: float(total_sums[metric_idx].item() / denom)
            for metric_idx, name in enumerate(metric_names)
        }
        replay_metrics = {}
        for replay_id, replay in enumerate(args.replay):
            count = float(replay_counts[replay_id].item())
            denom_replay = max(count, 1.0)
            replay_metrics[replay.name] = {
                "count": int(count),
                "xyz_axis_acc": float(replay_sums[replay_id, 0].item() / denom_replay),
                "xyz_all_acc": float(replay_sums[replay_id, 1].item() / denom_replay),
                "rot_axis_acc": float(replay_sums[replay_id, 2].item() / denom_replay),
                "rot_all_acc": float(replay_sums[replay_id, 3].item() / denom_replay),
                "gripper_acc": float(replay_sums[replay_id, 4].item() / denom_replay),
            }
        averaged["by_replay"] = replay_metrics
        model.train()
        return averaged

    step = 0
    epoch = 0
    best_val = float("inf")
    model.train()
    while True:
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        for batch in train_loader:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                loss, out, loss_parts = forward_loss(model, batch, args)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            lr_scheduler.step()

            step += 1
            if is_main and step % args.log_every == 0:
                metrics = batch_metrics(out, batch)
                lr = optimizer.param_groups[0]["lr"]
                print(
                    " ".join(
                        [
                            f"step={step}",
                            f"train_loss={float(loss.detach().cpu()):.6f}",
                            f"xyz_loss={loss_parts['xyz_loss']:.6f}",
                            f"rot_loss={loss_parts['rot_loss']:.6f}",
                            f"grip_loss={loss_parts['gripper_loss']:.6f}",
                            f"xyz_all_acc={float(metrics['xyz_all_acc'].detach().cpu()):.4f}",
                            f"rot_all_acc={float(metrics['rot_all_acc'].detach().cpu()):.4f}",
                            f"grip_acc={float(metrics['gripper_acc'].detach().cpu()):.4f}",
                            f"lr={lr:.8f}",
                        ]
                    ),
                    flush=True,
                )
            if args.eval_every > 0 and step % args.eval_every == 0:
                val_metrics = run_eval()
                if is_main:
                    print(
                        " ".join(
                            [
                                f"step={step}",
                                f"val_loss={val_metrics['loss']:.6f}",
                                f"val_xyz_all_acc={val_metrics['xyz_all_acc']:.4f}",
                                f"val_rot_all_acc={val_metrics['rot_all_acc']:.4f}",
                                f"val_grip_acc={val_metrics['gripper_acc']:.4f}",
                            ]
                        ),
                        flush=True,
                    )
                    raw_model = model.module if isinstance(model, DDP) else model
                    save_checkpoint(out_dir / "latest.pt", raw_model, config, step, val_metrics, optimizer, lr_scheduler)
                    if val_metrics["loss"] < best_val:
                        best_val = val_metrics["loss"]
                        save_checkpoint(out_dir / "best.pt", raw_model, config, step, val_metrics)
                distributed_barrier()
            if is_main and args.save_every and step % args.save_every == 0:
                raw_model = model.module if isinstance(model, DDP) else model
                loss_for_save = best_val if math.isfinite(best_val) else float("nan")
                save_checkpoint(out_dir / "latest.pt", raw_model, config, step, {"loss": loss_for_save}, optimizer, lr_scheduler)
            if args.max_steps is not None and step >= args.max_steps:
                break
        if args.max_steps is not None and step >= args.max_steps:
            break
        epoch += 1
    final_metrics = run_eval() if args.eval_every > 0 else {"loss": float("nan")}
    if is_main:
        raw_model = model.module if isinstance(model, DDP) else model
        save_checkpoint(out_dir / "last.pt", raw_model, config, step, final_metrics)
        print(
            json.dumps(
                {
                    "finished": True,
                    "step": int(step),
                    "final_val": final_metrics,
                    "out_dir": str(out_dir),
                },
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )
    distributed_barrier()
    if distributed:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--replay",
        action="append",
        type=parse_replay,
        required=True,
        help="Replay spec: name,action_dir,feature_dir,video_latent_dir. Pass once per replay.",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=80000)
    parser.add_argument("--max-train-samples-per-replay", type=int, default=None)
    parser.add_argument("--max-val-samples-per-replay", type=int, default=None)
    parser.add_argument("--train-replay-sampling", choices=("balanced", "proportional", "paired"), default="balanced")
    parser.add_argument(
        "--max-val-episodes-per-task",
        type=int,
        default=None,
        help="For val_loss, keep all rows from at most this many held-out episodes per task in each replay.",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--xyz-loss-weight", type=float, default=1.0)
    parser.add_argument("--rot-loss-weight", type=float, default=1.0)
    parser.add_argument("--gripper-loss-weight", type=float, default=0.2)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--cond-layers", type=int, default=4)
    parser.add_argument("--action-layers", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--proprio-mode",
        choices=("ee_rpy", "ee_6d_gripper", "ee_rotvec", "joints", "ee_rpy_joints", "ee_rotvec_joints"),
        default="ee_rotvec",
    )
    parser.add_argument("--action-horizon", type=int, default=1)
    parser.add_argument("--execute-horizon", type=int, default=1)
    parser.add_argument("--max-cond-tokens", type=int, default=1024)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=1000, help="Run val loss every N steps. Set <=0 to disable val-loss eval.")
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp-dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
