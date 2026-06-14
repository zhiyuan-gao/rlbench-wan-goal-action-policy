#!/usr/bin/env python3

import argparse
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP


def normalize_proprio_mode(mode):
    return "ee_rpy" if mode == "ee_6d_gripper" else mode


def normalize_action_format_name(action_format):
    action_format = str(action_format)
    if action_format == "tgm_abs_pose_bins_v1":
        return "absolute8"
    return action_format


def proprio_labels(mode):
    mode = normalize_proprio_mode(mode)
    ee_rpy_labels = ["ee_x", "ee_y", "ee_z", "ee_roll", "ee_pitch", "ee_yaw"]
    ee_rotvec_labels = ["ee_x", "ee_y", "ee_z", "ee_rotvec_x", "ee_rotvec_y", "ee_rotvec_z"]
    joint_labels = [f"joint_{i}" for i in range(7)]
    if mode == "ee_rpy":
        return ee_rpy_labels + ["gripper_open"]
    if mode == "ee_rotvec":
        return ee_rotvec_labels + ["gripper_open"]
    if mode == "joints":
        return joint_labels + ["gripper_open"]
    if mode == "ee_rpy_joints":
        return ee_rpy_labels + ["gripper_open"] + joint_labels
    if mode == "ee_rotvec_joints":
        return ee_rotvec_labels + ["gripper_open"] + joint_labels
    raise ValueError(f"Unknown proprio mode: {mode}")


def resolve_numpy_dtype(name):
    if name in (None, "auto", ""):
        return None
    if name == "float16":
        return np.float16
    if name == "float32":
        return np.float32
    raise ValueError(f"Unknown numpy dtype: {name}")


def resolve_torch_dtype(name, amp_enabled=False, amp_dtype=torch.bfloat16):
    if name in (None, "auto", ""):
        return None
    if name == "amp":
        return amp_dtype if amp_enabled else torch.float32
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float32":
        return torch.float32
    raise ValueError(f"Unknown torch dtype: {name}")


def sinusoidal_embedding(timesteps, dim):
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=timesteps.device, dtype=torch.float32)
        / max(half - 1, 1)
    )
    args = timesteps.float()[:, None] * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class Stage15Dataset(Dataset):
    def __init__(
        self,
        action_dir,
        feature_dir,
        split,
        variant,
        max_samples=None,
        proprio_mode="ee_rotvec",
        video_token_source="latent",
        video_latent_dir=None,
        action_horizon=None,
        execute_horizon=None,
        video_horizon=None,
        condition_video_token_count=None,
        latent_cpu_dtype="auto",
    ):
        self.action_dir = Path(action_dir)
        self.feature_dir = Path(feature_dir)
        self.variant = variant
        self.video_token_source = video_token_source
        self.video_latent_dir = Path(video_latent_dir).resolve() if video_latent_dir else None
        self.latent_cpu_dtype = resolve_numpy_dtype(latent_cpu_dtype)
        if self.variant != "video":
            raise ValueError("Stage15Dataset is now fixed to the video-latent policy; use --variant video.")
        self.proprio_mode = normalize_proprio_mode(proprio_mode)
        self.use_proprio = True
        if self.video_token_source != "latent":
            raise ValueError("Only video_token_source='latent' is supported in the video-model action policy.")

        self.action_summary = self._load_action_summary()
        self.action_file = self._select_action_file(action_horizon, execute_horizon)
        data = np.load(self.action_file)
        all_splits = data["split"]
        split_id = 0 if split == "train" else 1
        indices = np.flatnonzero(all_splits == split_id)
        if "use_for_training" in data:
            use_for_training = np.asarray(data["use_for_training"], dtype=np.bool_)
            indices = indices[use_for_training[indices]]
        if max_samples is not None:
            indices = indices[:max_samples]
        self.indices = indices.astype(np.int64)

        self.actions = data["action"] if "action" in data else data["action_7d"]
        self.action_mask = data["action_mask"]
        self.task_ids = data["task_id"] if "task_id" in data else np.zeros((len(self.actions),), dtype=np.int16)
        npz_action_format = None
        if "action_format" in data:
            value = data["action_format"]
            npz_action_format = str(value.item() if getattr(value, "shape", ()) == () else value)
        self.action_format = normalize_action_format_name(self.action_summary.get(
            "action_format",
            npz_action_format or ("absolute8" if int(self.actions.shape[-1]) == 8 else "delta7"),
        ))
        self.image_dim = 1
        self.text_features = np.load(self.feature_dir / "text_features.npy", mmap_mode="r")
        self.text_idx = np.load(self.feature_dir / "text_indices.npy", mmap_mode="r")
        self.action_horizon = int(self.actions.shape[1])
        self.execute_horizon = self._summary_int("execute_horizon", execute_horizon)
        self.video_horizon = self._infer_video_horizon(video_horizon, data)
        if action_horizon is not None and self.action_horizon != int(action_horizon):
            raise ValueError(f"Action cache H_a={self.action_horizon}, expected H_a={action_horizon}")
        self.video_latents = None
        self.video_latent_row_to_local = None
        self.video_latent_type_ids = None
        self.video_latent_view_ids = None
        self.video_latent_time_ids = None
        self.video_latent_available_rows = None
        self.video_latent_dim = 0
        self.video_latent_token_count = 0
        self._load_video_latent_cache()
        self.condition_video_token_count = (
            int(condition_video_token_count)
            if condition_video_token_count is not None
            else int(self.video_latent_token_count)
        )
        if self.condition_video_token_count <= 0:
            raise ValueError("condition_video_token_count must be positive.")
        self._filter_indices_to_video_latents()
        self.proprio_state = None
        self.proprio_mean = None
        self.proprio_std = None
        proprio_path = self.action_dir / f"current_proprio_state_{self.proprio_mode}.npy"
        stats_path = self.action_dir / f"current_proprio_state_{self.proprio_mode}_stats.npz"
        if not proprio_path.exists() or not stats_path.exists():
            raise FileNotFoundError(
                f"Missing proprio cache. Expected {proprio_path} and {stats_path}; "
                f"run build_stage1_proprio_cache.py --mode {self.proprio_mode} first."
            )
        self.proprio_state = np.load(proprio_path, mmap_mode="r")
        stats = np.load(stats_path)
        self.proprio_mean = stats["mean"].astype(np.float32)
        self.proprio_std = np.maximum(stats["std"].astype(np.float32), 1e-4)
        if len(self.proprio_state) != len(self.actions):
            raise ValueError(
                f"Proprio rows {len(self.proprio_state)} do not match action rows {len(self.actions)}"
            )

        self.condition_token_count = self._condition_token_count()
        if self.condition_token_count <= 0:
            raise ValueError("At least one condition input must be enabled.")

    def _load_action_summary(self):
        summary_path = self.action_dir / "summary.json"
        if not summary_path.exists():
            return {}
        with summary_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _parse_action_file_horizons(path):
        match = re.search(r"stage1_actions_h(\d+)_exec(\d+)\.npz$", path.name)
        if not match:
            return None, None
        return int(match.group(1)), int(match.group(2))

    def _select_action_file(self, action_horizon, execute_horizon):
        action_files = sorted(self.action_dir.glob("stage1_actions_h*_exec*.npz"))
        if not action_files:
            raise FileNotFoundError(f"No stage1_actions_h*_exec*.npz in {self.action_dir}")
        if action_horizon is None and execute_horizon is None:
            return action_files[0]
        matches = []
        for path in action_files:
            h_a, h_e = self._parse_action_file_horizons(path)
            if action_horizon is not None and h_a != int(action_horizon):
                continue
            if execute_horizon is not None and h_e != int(execute_horizon):
                continue
            matches.append(path)
        if not matches:
            wanted = f"H_a={action_horizon if action_horizon is not None else '*'}, H_e={execute_horizon if execute_horizon is not None else '*'}"
            raise FileNotFoundError(f"No action cache matching {wanted} in {self.action_dir}")
        return matches[0]

    def _summary_int(self, key, expected):
        value = self.action_summary.get(key)
        if value is None:
            return None if expected is None else int(expected)
        value = int(value)
        if expected is not None and value != int(expected):
            raise ValueError(f"Action cache {key}={value}, expected {key}={expected}")
        return value

    def _infer_video_horizon(self, expected, action_data):
        if "residual_video_frame_indices" in action_data:
            inferred = int(action_data["residual_video_frame_indices"].shape[1])
        else:
            inferred = None
        summary_value = self.action_summary.get("video_horizon")
        if inferred is None and summary_value is not None:
            inferred = int(summary_value)
        if inferred is None:
            inferred = int(expected) if expected is not None else 15
        if summary_value is not None and int(summary_value) != inferred:
            raise ValueError(f"summary video_horizon={summary_value}, but action cache implies H_v={inferred}")
        if expected is not None and inferred != int(expected):
            raise ValueError(f"Action cache H_v={inferred}, expected H_v={expected}")
        return inferred

    def _load_video_latent_cache(self):
        if self.video_latent_dir is None:
            raise ValueError("--video-latent-dir is required")
        latent_path = self.video_latent_dir / "video_latents.npy"
        if not latent_path.exists():
            raise FileNotFoundError(latent_path)
        self.video_latents = np.load(latent_path, mmap_mode="r")
        if self.video_latents.ndim == 2:
            self.video_latent_token_count = 1
            self.video_latent_dim = int(self.video_latents.shape[-1])
        elif self.video_latents.ndim == 3:
            self.video_latent_token_count = int(self.video_latents.shape[1])
            self.video_latent_dim = int(self.video_latents.shape[-1])
        else:
            raise ValueError(f"{latent_path} must have shape [N,D] or [N,L,D], got {self.video_latents.shape}")

        row_idx_path = self.video_latent_dir / "row_idx.npy"
        if row_idx_path.exists():
            row_idx = np.load(row_idx_path)
            if len(row_idx) != len(self.video_latents):
                raise ValueError(f"{row_idx_path} length does not match video_latents rows")
            self.video_latent_row_to_local = {int(row): int(i) for i, row in enumerate(row_idx)}
            self.video_latent_available_rows = set(self.video_latent_row_to_local)
        elif len(self.video_latents) != len(self.actions):
            raise ValueError(
                f"{latent_path} has {len(self.video_latents)} rows, but action cache has {len(self.actions)} rows. "
                "Either export full row-aligned latents or include row_idx.npy."
            )

        self.video_latent_type_ids = self._maybe_load_latent_ids("video_latent_type_ids.npy")
        self.video_latent_view_ids = self._maybe_load_latent_ids("video_latent_view_ids.npy")
        self.video_latent_time_ids = self._maybe_load_latent_ids("video_latent_time_ids.npy")

    def _filter_indices_to_video_latents(self):
        if self.video_latent_available_rows is None:
            return
        before = len(self.indices)
        self.indices = np.asarray(
            [int(idx) for idx in self.indices if int(idx) in self.video_latent_available_rows],
            dtype=np.int64,
        )
        if len(self.indices) == 0:
            raise ValueError(
                f"No {self.variant} split rows have video latents. "
                f"Original split rows={before}, latent rows={len(self.video_latent_available_rows)}."
            )
        print(
            f"Filtered split rows to video-latent subset: {len(self.indices)}/{before}",
            flush=True,
        )

    def _maybe_load_latent_ids(self, filename):
        path = self.video_latent_dir / filename
        if not path.exists():
            return None
        ids = np.load(path, mmap_mode="r")
        if ids.ndim == 1 and len(ids) != self.video_latent_token_count:
            raise ValueError(f"{path} length must match latent token count {self.video_latent_token_count}")
        if ids.ndim == 2 and ids.shape[-1] != self.video_latent_token_count:
            raise ValueError(f"{path} second dimension must match latent token count {self.video_latent_token_count}")
        if ids.ndim not in (1, 2):
            raise ValueError(f"{path} must have shape [L] or [N,L]")
        return ids

    def _condition_token_count(self):
        return self.condition_video_token_count + 1 + 1

    def _video_latent_local_idx(self, row_idx):
        if self.video_latent_row_to_local is None:
            return int(row_idx)
        try:
            return self.video_latent_row_to_local[int(row_idx)]
        except KeyError as exc:
            raise KeyError(f"Missing video latent for row_idx={row_idx}") from exc

    @staticmethod
    def _default_latent_time_ids(num_tokens):
        if num_tokens == 1:
            return np.asarray([15], dtype=np.int64)
        return np.rint(np.linspace(0, 15, num_tokens)).astype(np.int64)

    def _latent_ids_for_row(self, ids, local_idx, default_value=None, default_array=None):
        if ids is None:
            if default_array is not None:
                return default_array.astype(np.int64)
            return np.full((self.video_latent_token_count,), default_value, dtype=np.int64)
        if ids.ndim == 1:
            return ids.astype(np.int64)
        return ids[local_idx].astype(np.int64)

    def _video_latent_item(self, row_idx):
        local_idx = self._video_latent_local_idx(row_idx)
        tokens = self.video_latents[local_idx]
        if tokens.ndim == 1:
            tokens = tokens[None, :]
        if self.latent_cpu_dtype is not None:
            tokens = tokens.astype(self.latent_cpu_dtype, copy=False)
        elif not np.issubdtype(tokens.dtype, np.floating):
            tokens = tokens.astype(np.float32, copy=False)
        type_ids = self._latent_ids_for_row(self.video_latent_type_ids, local_idx, default_value=2)
        view_ids = self._latent_ids_for_row(self.video_latent_view_ids, local_idx, default_value=3)
        time_ids = self._latent_ids_for_row(
            self.video_latent_time_ids,
            local_idx,
            default_array=self._default_latent_time_ids(tokens.shape[0]),
        )
        return tokens, type_ids, view_ids, time_ids

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        idx = int(self.indices[item])
        latent_tokens, latent_type_ids, latent_view_ids, latent_time_ids = self._video_latent_item(idx)

        return {
            "row_idx": np.asarray(idx, dtype=np.int64),
            "action": self.actions[idx].astype(np.float32),
            "mask": self.action_mask[idx].astype(np.float32),
            "image_tokens": np.zeros((0, self.image_dim), dtype=np.float32),
            "image_type_ids": np.zeros((0,), dtype=np.int64),
            "image_view_ids": np.zeros((0,), dtype=np.int64),
            "image_time_ids": np.zeros((0,), dtype=np.int64),
            "text_token": self.text_features[self.text_idx[idx]].astype(np.float32),
            "proprio_state": ((self.proprio_state[idx] - self.proprio_mean) / self.proprio_std).astype(np.float32),
            "latent_tokens": latent_tokens,
            "latent_type_ids": latent_type_ids,
            "latent_view_ids": latent_view_ids,
            "latent_time_ids": latent_time_ids,
        }


def collate_stage15(batch):
    out = {
        "row_idx": torch.from_numpy(np.stack([b["row_idx"] for b in batch])),
        "action": torch.from_numpy(np.stack([b["action"] for b in batch])),
        "mask": torch.from_numpy(np.stack([b["mask"] for b in batch])),
        "image_tokens": torch.from_numpy(np.stack([b["image_tokens"] for b in batch])),
        "image_type_ids": torch.from_numpy(np.stack([b["image_type_ids"] for b in batch])),
        "image_view_ids": torch.from_numpy(np.stack([b["image_view_ids"] for b in batch])),
        "image_time_ids": torch.from_numpy(np.stack([b["image_time_ids"] for b in batch])),
        "text_token": torch.from_numpy(np.stack([b["text_token"] for b in batch])),
    }
    if "proprio_state" in batch[0]:
        out["proprio_state"] = torch.from_numpy(np.stack([b["proprio_state"] for b in batch]))
    if "latent_tokens" in batch[0]:
        out["latent_tokens"] = torch.from_numpy(np.stack([b["latent_tokens"] for b in batch]))
        out["latent_type_ids"] = torch.from_numpy(np.stack([b["latent_type_ids"] for b in batch]))
        out["latent_view_ids"] = torch.from_numpy(np.stack([b["latent_view_ids"] for b in batch]))
        out["latent_time_ids"] = torch.from_numpy(np.stack([b["latent_time_ids"] for b in batch]))
    return out


class TaskUniformSampler(Sampler):
    def __init__(self, dataset, num_replicas=1, rank=0, seed=0, num_samples=None):
        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        self.num_samples = int(num_samples) if num_samples is not None else int(math.ceil(len(dataset) / self.num_replicas))

        raw_task_ids = np.asarray(dataset.task_ids[dataset.indices], dtype=np.int64)
        self.task_to_positions = []
        for task_id in sorted(set(int(x) for x in raw_task_ids.tolist())):
            positions = np.flatnonzero(raw_task_ids == task_id).astype(np.int64)
            if len(positions) > 0:
                self.task_to_positions.append(torch.from_numpy(positions))
        if not self.task_to_positions:
            raise ValueError("TaskUniformSampler found no non-empty tasks.")

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch * 1009 + self.rank * 9176)
        num_tasks = len(self.task_to_positions)
        for _ in range(self.num_samples):
            task_idx = int(torch.randint(num_tasks, (1,), generator=generator).item())
            positions = self.task_to_positions[task_idx]
            pos_idx = int(torch.randint(len(positions), (1,), generator=generator).item())
            yield int(positions[pos_idx].item())

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = int(epoch)


class DDPMNoiseScheduler:
    def __init__(self, steps, device):
        beta = torch.linspace(1e-4, 2e-2, steps, device=device)
        alpha = 1.0 - beta
        alpha_bar = torch.cumprod(alpha, dim=0)
        self.steps = steps
        self.sqrt_alpha_bar = torch.sqrt(alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)

    def add_noise(self, x0, noise, t):
        shape = (x0.shape[0],) + (1,) * (x0.ndim - 1)
        a = self.sqrt_alpha_bar[t].reshape(shape)
        b = self.sqrt_one_minus_alpha_bar[t].reshape(shape)
        return a * x0 + b * noise


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model, nhead, dropout):
        super().__init__()
        self.self_norm = nn.LayerNorm(d_model)
        self.cross_norm = nn.LayerNorm(d_model)
        self.ff_norm = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, action_tokens, cond_tokens):
        x = action_tokens
        y = self.self_norm(x)
        attn, _ = self.self_attn(y, y, y, need_weights=False)
        x = x + self.dropout(attn)
        y = self.cross_norm(x)
        attn, _ = self.cross_attn(y, cond_tokens, cond_tokens, need_weights=False)
        x = x + self.dropout(attn)
        x = x + self.dropout(self.ff(self.ff_norm(x)))
        return x


class PerceiverAdapterBlock(nn.Module):
    def __init__(self, d_model, nhead, dropout, ff_mult=4):
        super().__init__()
        self.cross_norm = nn.LayerNorm(d_model)
        self.memory_norm = nn.LayerNorm(d_model)
        self.self_norm = nn.LayerNorm(d_model)
        self.ff_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, query_tokens, memory_tokens):
        q = query_tokens
        query = self.cross_norm(q)
        memory = self.memory_norm(memory_tokens)
        attn, _ = self.cross_attn(query, memory, memory, need_weights=False)
        q = q + self.dropout(attn)

        query = self.self_norm(q)
        attn, _ = self.self_attn(query, query, query, need_weights=False)
        q = q + self.dropout(attn)
        q = q + self.dropout(self.ff(self.ff_norm(q)))
        return q


class PerceiverVideoAdapter(nn.Module):
    def __init__(
        self,
        input_dim,
        d_model,
        num_queries,
        nhead,
        num_layers,
        dropout,
        num_types,
        num_views,
        max_time_id,
        ff_mult=4,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.type_embed = nn.Embedding(num_types, d_model)
        self.view_embed = nn.Embedding(num_views, d_model)
        self.time_embed = nn.Embedding(max_time_id, d_model)
        self.query_tokens = nn.Parameter(torch.zeros(1, num_queries, d_model))
        self.query_pos = nn.Parameter(torch.zeros(1, num_queries, d_model))
        self.layers = nn.ModuleList(
            [PerceiverAdapterBlock(d_model, nhead, dropout, ff_mult=ff_mult) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(d_model)

        nn.init.normal_(self.query_tokens, std=0.02)
        nn.init.normal_(self.query_pos, std=0.02)

    def forward(self, tokens, type_ids, view_ids, time_ids, text_context=None, proprio_context=None):
        del text_context, proprio_context
        if tokens is None:
            raise ValueError("PerceiverVideoAdapter requires latent_tokens.")
        memory = (
            self.input_proj(tokens)
            + self.type_embed(type_ids)
            + self.view_embed(view_ids)
            + self.time_embed(time_ids)
        )
        queries = self.query_tokens + self.query_pos
        queries = queries.expand(tokens.shape[0], -1, -1)
        for layer in self.layers:
            queries = layer(queries, memory)
        return self.out_norm(queries)


class VPPVideoFormerBlock(nn.Module):
    def __init__(self, d_model, nhead, dropout, ff_mult=4, use_temporal=True):
        super().__init__()
        self.use_temporal = bool(use_temporal)
        self.latent_norm = nn.LayerNorm(d_model)
        self.memory_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        if self.use_temporal:
            self.temporal_norm = nn.LayerNorm(d_model)
            self.temporal_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ff_norm = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, frame_memory, frame_latents, batch_size, num_frames):
        latents = frame_latents
        query = self.latent_norm(latents)
        memory = torch.cat([self.memory_norm(frame_memory), query], dim=1)
        attn, _ = self.cross_attn(query, memory, memory, need_weights=False)
        latents = latents + self.dropout(attn)

        if self.use_temporal:
            _, queries_per_frame, dim = latents.shape
            temporal = latents.reshape(batch_size, num_frames, queries_per_frame, dim)
            temporal = temporal.permute(0, 2, 1, 3).reshape(batch_size * queries_per_frame, num_frames, dim)
            y = self.temporal_norm(temporal)
            attn, _ = self.temporal_attn(y, y, y, need_weights=False)
            temporal = temporal + self.dropout(attn)
            latents = (
                temporal.reshape(batch_size, queries_per_frame, num_frames, dim)
                .permute(0, 2, 1, 3)
                .reshape(batch_size * num_frames, queries_per_frame, dim)
            )

        latents = latents + self.dropout(self.ff(self.ff_norm(latents)))
        return latents


class VPPVideoFormerAdapter(nn.Module):
    def __init__(
        self,
        input_dim,
        d_model,
        num_queries,
        nhead,
        num_layers,
        dropout,
        num_frames,
        use_temporal=True,
        ff_mult=4,
    ):
        super().__init__()
        if num_frames <= 0:
            raise ValueError("VPPVideoFormerAdapter requires num_frames > 0.")
        self.num_frames = int(num_frames)
        self.num_queries = int(num_queries)
        self.queries_per_frame = int(math.ceil(float(num_queries) / float(num_frames)))
        self.input_proj = nn.Linear(input_dim, d_model)
        self.time_pos_emb = nn.Parameter(torch.zeros(self.num_frames, 1, d_model))
        self.frame_latents = nn.Parameter(torch.zeros(self.num_frames, self.queries_per_frame, d_model))
        self.layers = nn.ModuleList(
            [
                VPPVideoFormerBlock(
                    d_model=d_model,
                    nhead=nhead,
                    dropout=dropout,
                    ff_mult=ff_mult,
                    use_temporal=use_temporal,
                )
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)

        nn.init.normal_(self.time_pos_emb, std=0.02)
        nn.init.normal_(self.frame_latents, std=0.02)

    def _time_values(self, time_ids):
        unique = torch.unique(time_ids[0]).sort().values
        if unique.numel() != self.num_frames:
            raise ValueError(
                f"VPP adapter expected {self.num_frames} latent time ids, got {unique.numel()}. "
                "Check video_latent_time_ids.npy or set --video-adapter-frames."
            )
        if not bool(torch.isin(time_ids, unique).all().item()):
            raise ValueError("VPP adapter found time ids outside the first row's latent time ids.")
        return unique

    def _group_by_time(self, projected_tokens, time_ids):
        batch_size, _, dim = projected_tokens.shape
        time_values = self._time_values(time_ids)
        frame_tokens = []
        expected_count = None
        for time_value in time_values:
            per_batch = []
            counts = []
            for batch_idx in range(batch_size):
                mask = time_ids[batch_idx] == time_value
                count = int(mask.sum().item())
                counts.append(count)
                per_batch.append(projected_tokens[batch_idx, mask])
            if min(counts) <= 0 or len(set(counts)) != 1:
                raise ValueError(
                    f"VPP adapter requires equal token counts for each batch row at time_id={int(time_value.item())}; "
                    f"got counts={counts}."
                )
            if expected_count is None:
                expected_count = counts[0]
            elif counts[0] != expected_count:
                raise ValueError(
                    "VPP adapter requires equal token counts for all latent times; "
                    f"expected {expected_count}, got {counts[0]} at time_id={int(time_value.item())}."
                )
            frame_tokens.append(torch.stack(per_batch, dim=0))
        return torch.stack(frame_tokens, dim=1).reshape(batch_size, self.num_frames, expected_count, dim)

    def forward(self, tokens, type_ids, view_ids, time_ids, text_context=None, proprio_context=None):
        del text_context, proprio_context
        del type_ids, view_ids
        if tokens is None:
            raise ValueError("VPPVideoFormerAdapter requires latent_tokens.")
        frame_memory = self._group_by_time(self.input_proj(tokens), time_ids)
        frame_memory = frame_memory + self.time_pos_emb.unsqueeze(0)

        batch_size, num_frames, tokens_per_frame, dim = frame_memory.shape
        frame_memory = frame_memory.reshape(batch_size * num_frames, tokens_per_frame, dim)
        latents = self.frame_latents.unsqueeze(0).expand(batch_size, -1, -1, -1)
        latents = latents.reshape(batch_size * num_frames, self.queries_per_frame, dim)
        for layer in self.layers:
            latents = layer(frame_memory, latents, batch_size=batch_size, num_frames=num_frames)
        latents = latents.reshape(batch_size, num_frames * self.queries_per_frame, dim)
        return self.out_norm(latents[:, : self.num_queries])


class GoalConditionedVPPVideoFormerAdapter(VPPVideoFormerAdapter):
    def __init__(
        self,
        input_dim,
        d_model,
        num_queries,
        nhead,
        num_layers,
        dropout,
        num_frames,
        use_temporal=True,
        ff_mult=4,
        cond_rank=8,
    ):
        super().__init__(
            input_dim=input_dim,
            d_model=d_model,
            num_queries=num_queries,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
            num_frames=num_frames,
            use_temporal=use_temporal,
            ff_mult=ff_mult,
        )
        self.cond_rank = int(cond_rank)
        if self.cond_rank <= 0:
            raise ValueError("GoalConditionedVPPVideoFormerAdapter requires cond_rank > 0.")
        self.cond_norm = nn.LayerNorm(d_model)
        self.cond_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.cond_rank),
        )
        self.query_basis = nn.Parameter(
            torch.empty(self.cond_rank, self.num_frames, self.queries_per_frame, d_model)
        )
        nn.init.normal_(self.query_basis, std=0.02)
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)

    def _condition_vector(self, batch_size, device, dtype, text_context=None, proprio_context=None):
        cond = None
        if text_context is not None:
            cond = text_context
        if proprio_context is not None:
            cond = proprio_context if cond is None else cond + proprio_context
        if cond is None:
            cond = torch.zeros(batch_size, self.frame_latents.shape[-1], device=device, dtype=dtype)
        return cond.to(device=device, dtype=dtype)

    def forward(self, tokens, type_ids, view_ids, time_ids, text_context=None, proprio_context=None):
        del type_ids, view_ids
        if tokens is None:
            raise ValueError("GoalConditionedVPPVideoFormerAdapter requires latent_tokens.")
        frame_memory = self._group_by_time(self.input_proj(tokens), time_ids)
        frame_memory = frame_memory + self.time_pos_emb.unsqueeze(0)

        batch_size, num_frames, tokens_per_frame, dim = frame_memory.shape
        frame_memory = frame_memory.reshape(batch_size * num_frames, tokens_per_frame, dim)

        cond = self._condition_vector(
            batch_size,
            device=frame_memory.device,
            dtype=frame_memory.dtype,
            text_context=text_context,
            proprio_context=proprio_context,
        )
        coeff = self.cond_mlp(self.cond_norm(cond))
        query_shift = torch.einsum("br,rfqd->bfqd", coeff, self.query_basis.to(dtype=coeff.dtype))
        latents = self.frame_latents.unsqueeze(0).expand(batch_size, -1, -1, -1) + query_shift
        latents = latents.reshape(batch_size * num_frames, self.queries_per_frame, dim)
        for layer in self.layers:
            latents = layer(frame_memory, latents, batch_size=batch_size, num_frames=num_frames)
        latents = latents.reshape(batch_size, num_frames * self.queries_per_frame, dim)
        return self.out_norm(latents[:, : self.num_queries])


class ViewAwareRouterBlock(nn.Module):
    def __init__(self, d_model, nhead, dropout, ff_mult=4, use_temporal=True):
        super().__init__()
        self.use_temporal = bool(use_temporal)
        self.latent_norm = nn.LayerNorm(d_model)
        self.memory_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.view_norm = nn.LayerNorm(d_model)
        self.view_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        if self.use_temporal:
            self.temporal_norm = nn.LayerNorm(d_model)
            self.temporal_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ff_norm = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, group_memory, group_latents, group_bias=None):
        batch_size, num_frames, num_views, queries_per_group, dim = group_latents.shape
        tokens_per_group = group_memory.shape[3]

        latents = group_latents.reshape(batch_size * num_frames * num_views, queries_per_group, dim)
        memory = group_memory.reshape(batch_size * num_frames * num_views, tokens_per_group, dim)
        query = self.latent_norm(latents)
        memory = torch.cat([self.memory_norm(memory), query], dim=1)
        attn_mask = None
        if group_bias is not None:
            bias = group_bias.reshape(batch_size * num_frames * num_views, tokens_per_group)
            query_bias = torch.zeros(
                bias.shape[0],
                queries_per_group,
                device=bias.device,
                dtype=bias.dtype,
            )
            bias = torch.cat([bias, query_bias], dim=1).to(device=query.device, dtype=query.dtype)
            attn_mask = bias[:, None, :].expand(-1, queries_per_group, -1)
            attn_mask = attn_mask.repeat_interleave(self.cross_attn.num_heads, dim=0)
        attn, _ = self.cross_attn(query, memory, memory, attn_mask=attn_mask, need_weights=False)
        latents = latents + self.dropout(attn)

        view_tokens = latents.reshape(batch_size, num_frames, num_views, queries_per_group, dim)
        view_tokens = (
            view_tokens.permute(0, 1, 3, 2, 4)
            .reshape(batch_size * num_frames * queries_per_group, num_views, dim)
        )
        y = self.view_norm(view_tokens)
        attn, _ = self.view_attn(y, y, y, need_weights=False)
        view_tokens = view_tokens + self.dropout(attn)
        latents = (
            view_tokens.reshape(batch_size, num_frames, queries_per_group, num_views, dim)
            .permute(0, 1, 3, 2, 4)
        )

        if self.use_temporal:
            temporal_tokens = (
                latents.permute(0, 2, 3, 1, 4)
                .reshape(batch_size * num_views * queries_per_group, num_frames, dim)
            )
            y = self.temporal_norm(temporal_tokens)
            attn, _ = self.temporal_attn(y, y, y, need_weights=False)
            temporal_tokens = temporal_tokens + self.dropout(attn)
            latents = (
                temporal_tokens.reshape(batch_size, num_views, queries_per_group, num_frames, dim)
                .permute(0, 3, 1, 2, 4)
            )

        latents = latents + self.dropout(self.ff(self.ff_norm(latents)))
        return latents


class ViewAwareRouterVideoAdapter(nn.Module):
    def __init__(
        self,
        input_dim,
        d_model,
        num_queries,
        nhead,
        num_layers,
        dropout,
        num_frames,
        num_views,
        use_temporal=True,
        ff_mult=4,
    ):
        super().__init__()
        if num_frames <= 0:
            raise ValueError("ViewAwareRouterVideoAdapter requires num_frames > 0.")
        self.num_frames = int(num_frames)
        self.num_latent_views = max(1, int(num_views) - 1)
        self.num_queries = int(num_queries)
        num_groups = self.num_frames * self.num_latent_views
        self.queries_per_group = int(math.ceil(float(num_queries) / float(num_groups)))
        self.input_proj = nn.Linear(input_dim, d_model)
        self.time_pos_emb = nn.Parameter(torch.zeros(self.num_frames, 1, 1, d_model))
        self.view_pos_emb = nn.Parameter(torch.zeros(1, self.num_latent_views, 1, d_model))
        self.group_latents = nn.Parameter(
            torch.zeros(self.num_frames, self.num_latent_views, self.queries_per_group, d_model)
        )
        self.layers = nn.ModuleList(
            [
                ViewAwareRouterBlock(
                    d_model=d_model,
                    nhead=nhead,
                    dropout=dropout,
                    ff_mult=ff_mult,
                    use_temporal=use_temporal,
                )
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)

        nn.init.normal_(self.time_pos_emb, std=0.02)
        nn.init.normal_(self.view_pos_emb, std=0.02)
        nn.init.normal_(self.group_latents, std=0.02)

    def _axis_values(self, ids, expected_count, name):
        unique = torch.unique(ids[0]).sort().values
        if unique.numel() != expected_count:
            raise ValueError(
                f"View-aware router expected {expected_count} latent {name} ids, got {unique.numel()}."
            )
        if not bool(torch.isin(ids, unique).all().item()):
            raise ValueError(f"View-aware router found {name} ids outside the first row's ids.")
        return unique

    def _group_by_time_view(self, projected_tokens, time_ids, view_ids):
        batch_size, _, dim = projected_tokens.shape
        time_values = self._axis_values(time_ids, self.num_frames, "time")
        view_values = self._axis_values(view_ids, self.num_latent_views, "view")
        group_tokens = []
        expected_count = None
        for time_value in time_values:
            per_time = []
            for view_value in view_values:
                per_batch = []
                counts = []
                for batch_idx in range(batch_size):
                    mask = (time_ids[batch_idx] == time_value) & (view_ids[batch_idx] == view_value)
                    count = int(mask.sum().item())
                    counts.append(count)
                    per_batch.append(projected_tokens[batch_idx, mask])
                if min(counts) <= 0 or len(set(counts)) != 1:
                    raise ValueError(
                        "View-aware router requires equal token counts for each batch row at "
                        f"time_id={int(time_value.item())}, view_id={int(view_value.item())}; got counts={counts}."
                    )
                if expected_count is None:
                    expected_count = counts[0]
                elif counts[0] != expected_count:
                    raise ValueError(
                        "View-aware router requires equal token counts for all time/view groups; "
                        f"expected {expected_count}, got {counts[0]}."
                    )
                per_time.append(torch.stack(per_batch, dim=0))
            group_tokens.append(torch.stack(per_time, dim=1))
        return torch.stack(group_tokens, dim=1).reshape(
            batch_size, self.num_frames, self.num_latent_views, expected_count, dim
        )

    def forward(self, tokens, type_ids, view_ids, time_ids, text_context=None, proprio_context=None):
        del text_context, proprio_context
        del type_ids
        if tokens is None:
            raise ValueError("ViewAwareRouterVideoAdapter requires latent_tokens.")
        group_memory = self._group_by_time_view(self.input_proj(tokens), time_ids, view_ids)
        group_memory = group_memory + self.time_pos_emb.unsqueeze(0) + self.view_pos_emb.unsqueeze(0)

        batch_size = group_memory.shape[0]
        latents = self.group_latents.unsqueeze(0).expand(batch_size, -1, -1, -1, -1)
        for layer in self.layers:
            latents = layer(group_memory, latents)
        latents = latents.reshape(batch_size, self.num_frames * self.num_latent_views * self.queries_per_group, -1)
        return self.out_norm(latents[:, : self.num_queries])


class GoalCausalViewRouterMixin:
    def _condition_vector(self, batch_size, device, dtype, text_context=None, proprio_context=None):
        dim = self.group_latents.shape[-1]
        if text_context is not None:
            text = text_context.to(device=device, dtype=dtype)
        else:
            text = torch.zeros(batch_size, dim, device=device, dtype=dtype)
        if proprio_context is not None:
            proprio = proprio_context.to(device=device, dtype=dtype)
        else:
            proprio = torch.zeros(batch_size, dim, device=device, dtype=dtype)
        return torch.cat([text, proprio], dim=-1)

    def _condition_shift(self, batch_size, group_memory, text_context=None, proprio_context=None):
        cond = self._condition_vector(
            batch_size,
            device=group_memory.device,
            dtype=group_memory.dtype,
            text_context=text_context,
            proprio_context=proprio_context,
        )
        return self.cond_proj(self.cond_norm(cond)).view(batch_size, 1, 1, 1, -1)


class GoalCausalGateViewRouterVideoAdapter(GoalCausalViewRouterMixin, ViewAwareRouterVideoAdapter):
    def __init__(
        self,
        input_dim,
        d_model,
        num_queries,
        nhead,
        num_layers,
        dropout,
        num_frames,
        num_views,
        use_temporal=True,
        ff_mult=4,
        gate_init_bias=2.0,
    ):
        super().__init__(
            input_dim=input_dim,
            d_model=d_model,
            num_queries=num_queries,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
            num_frames=num_frames,
            num_views=num_views,
            use_temporal=use_temporal,
            ff_mult=ff_mult,
        )
        self.cond_norm = nn.LayerNorm(d_model * 2)
        self.cond_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.gate_norm = nn.LayerNorm(d_model)
        self.gate_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.gate_logit_bias = nn.Parameter(torch.tensor(float(gate_init_bias)))
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def forward(self, tokens, type_ids, view_ids, time_ids, text_context=None, proprio_context=None):
        del type_ids
        if tokens is None:
            raise ValueError("GoalCausalGateViewRouterVideoAdapter requires latent_tokens.")
        group_memory = self._group_by_time_view(self.input_proj(tokens), time_ids, view_ids)
        group_memory = group_memory + self.time_pos_emb.unsqueeze(0) + self.view_pos_emb.unsqueeze(0)

        batch_size = group_memory.shape[0]
        cond_shift = self._condition_shift(
            batch_size,
            group_memory,
            text_context=text_context,
            proprio_context=proprio_context,
        )
        gate_logits = self.gate_mlp(self.gate_norm(group_memory + cond_shift)).squeeze(-1)
        gate = torch.sigmoid(gate_logits + self.gate_logit_bias.to(dtype=gate_logits.dtype))
        group_memory = group_memory * gate.unsqueeze(-1)

        latents = self.group_latents.unsqueeze(0).expand(batch_size, -1, -1, -1, -1)
        for layer in self.layers:
            latents = layer(group_memory, latents)
        latents = latents.reshape(batch_size, self.num_frames * self.num_latent_views * self.queries_per_group, -1)
        return self.out_norm(latents[:, : self.num_queries])


class GoalCausalBiasViewRouterVideoAdapter(GoalCausalViewRouterMixin, ViewAwareRouterVideoAdapter):
    def __init__(
        self,
        input_dim,
        d_model,
        num_queries,
        nhead,
        num_layers,
        dropout,
        num_frames,
        num_views,
        use_temporal=True,
        ff_mult=4,
    ):
        super().__init__(
            input_dim=input_dim,
            d_model=d_model,
            num_queries=num_queries,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
            num_frames=num_frames,
            num_views=num_views,
            use_temporal=use_temporal,
            ff_mult=ff_mult,
        )
        self.cond_norm = nn.LayerNorm(d_model * 2)
        self.cond_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.bias_token_norm = nn.LayerNorm(d_model)
        self.bias_token_proj = nn.Linear(d_model, d_model)
        self.bias_query_norm = nn.LayerNorm(d_model)
        self.bias_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, tokens, type_ids, view_ids, time_ids, text_context=None, proprio_context=None):
        del type_ids
        if tokens is None:
            raise ValueError("GoalCausalBiasViewRouterVideoAdapter requires latent_tokens.")
        group_memory = self._group_by_time_view(self.input_proj(tokens), time_ids, view_ids)
        group_memory = group_memory + self.time_pos_emb.unsqueeze(0) + self.view_pos_emb.unsqueeze(0)

        batch_size = group_memory.shape[0]
        cond_shift = self._condition_shift(
            batch_size,
            group_memory,
            text_context=text_context,
            proprio_context=proprio_context,
        )
        token_key = self.bias_token_proj(self.bias_token_norm(group_memory))
        goal_query = self.bias_query_norm(cond_shift.squeeze(1).squeeze(1).squeeze(1))
        goal_query = goal_query.view(batch_size, 1, 1, 1, -1)
        group_bias = (token_key * goal_query).sum(dim=-1) * (token_key.shape[-1] ** -0.5)
        group_bias = group_bias * self.bias_scale.to(dtype=group_bias.dtype)

        latents = self.group_latents.unsqueeze(0).expand(batch_size, -1, -1, -1, -1)
        for layer in self.layers:
            latents = layer(group_memory, latents, group_bias=group_bias)
        latents = latents.reshape(batch_size, self.num_frames * self.num_latent_views * self.queries_per_group, -1)
        return self.out_norm(latents[:, : self.num_queries])


class Stage15ActionDiffusionModel(nn.Module):
    def __init__(
        self,
        image_dim,
        text_dim,
        action_dim=7,
        horizon=16,
        d_model=512,
        nhead=8,
        cond_layers=4,
        action_layers=8,
        dropout=0.1,
        max_cond_tokens=64,
        num_types=4,
        num_views=4,
        max_time_id=17,
        proprio_dim=0,
        latent_dim=0,
        use_text=True,
        video_adapter="identity",
        video_adapter_tokens=256,
        video_adapter_layers=2,
        video_adapter_heads=None,
        video_adapter_ff_mult=4,
        video_adapter_frames=6,
        video_adapter_vpp_temporal=True,
        video_adapter_cond_rank=8,
    ):
        super().__init__()
        self.horizon = horizon
        self.use_text = bool(use_text)
        self.video_adapter = str(video_adapter)
        self.action_proj = nn.Linear(action_dim, d_model)
        self.image_proj = nn.Linear(image_dim, d_model)
        self.text_proj = nn.Linear(text_dim, d_model) if self.use_text else None
        self.proprio_proj = nn.Linear(proprio_dim, d_model) if proprio_dim > 0 else None
        self.latent_proj = None
        self.latent_adapter = None
        if latent_dim > 0:
            if self.video_adapter == "identity":
                self.latent_proj = nn.Linear(latent_dim, d_model)
            elif self.video_adapter == "perceiver":
                adapter_heads = int(video_adapter_heads) if video_adapter_heads is not None else int(nhead)
                self.latent_adapter = PerceiverVideoAdapter(
                    input_dim=latent_dim,
                    d_model=d_model,
                    num_queries=int(video_adapter_tokens),
                    nhead=adapter_heads,
                    num_layers=int(video_adapter_layers),
                    dropout=dropout,
                    num_types=num_types,
                    num_views=num_views,
                    max_time_id=max_time_id,
                    ff_mult=int(video_adapter_ff_mult),
                )
            elif self.video_adapter == "vpp":
                adapter_heads = int(video_adapter_heads) if video_adapter_heads is not None else int(nhead)
                self.latent_adapter = VPPVideoFormerAdapter(
                    input_dim=latent_dim,
                    d_model=d_model,
                    num_queries=int(video_adapter_tokens),
                    nhead=adapter_heads,
                    num_layers=int(video_adapter_layers),
                    dropout=dropout,
                    num_frames=int(video_adapter_frames),
                    use_temporal=bool(video_adapter_vpp_temporal),
                    ff_mult=int(video_adapter_ff_mult),
                )
            elif self.video_adapter == "gq_vpp":
                adapter_heads = int(video_adapter_heads) if video_adapter_heads is not None else int(nhead)
                self.latent_adapter = GoalConditionedVPPVideoFormerAdapter(
                    input_dim=latent_dim,
                    d_model=d_model,
                    num_queries=int(video_adapter_tokens),
                    nhead=adapter_heads,
                    num_layers=int(video_adapter_layers),
                    dropout=dropout,
                    num_frames=int(video_adapter_frames),
                    use_temporal=bool(video_adapter_vpp_temporal),
                    ff_mult=int(video_adapter_ff_mult),
                    cond_rank=int(video_adapter_cond_rank),
                )
            elif self.video_adapter == "view_router":
                adapter_heads = int(video_adapter_heads) if video_adapter_heads is not None else int(nhead)
                self.latent_adapter = ViewAwareRouterVideoAdapter(
                    input_dim=latent_dim,
                    d_model=d_model,
                    num_queries=int(video_adapter_tokens),
                    nhead=adapter_heads,
                    num_layers=int(video_adapter_layers),
                    dropout=dropout,
                    num_frames=int(video_adapter_frames),
                    num_views=num_views,
                    use_temporal=bool(video_adapter_vpp_temporal),
                    ff_mult=int(video_adapter_ff_mult),
                )
            elif self.video_adapter == "gc_gate_view_router":
                adapter_heads = int(video_adapter_heads) if video_adapter_heads is not None else int(nhead)
                self.latent_adapter = GoalCausalGateViewRouterVideoAdapter(
                    input_dim=latent_dim,
                    d_model=d_model,
                    num_queries=int(video_adapter_tokens),
                    nhead=adapter_heads,
                    num_layers=int(video_adapter_layers),
                    dropout=dropout,
                    num_frames=int(video_adapter_frames),
                    num_views=num_views,
                    use_temporal=bool(video_adapter_vpp_temporal),
                    ff_mult=int(video_adapter_ff_mult),
                )
            elif self.video_adapter == "gc_bias_view_router":
                adapter_heads = int(video_adapter_heads) if video_adapter_heads is not None else int(nhead)
                self.latent_adapter = GoalCausalBiasViewRouterVideoAdapter(
                    input_dim=latent_dim,
                    d_model=d_model,
                    num_queries=int(video_adapter_tokens),
                    nhead=adapter_heads,
                    num_layers=int(video_adapter_layers),
                    dropout=dropout,
                    num_frames=int(video_adapter_frames),
                    num_views=num_views,
                    use_temporal=bool(video_adapter_vpp_temporal),
                    ff_mult=int(video_adapter_ff_mult),
                )
            else:
                raise ValueError(f"Unknown video_adapter={video_adapter!r}")
        self.type_embed = nn.Embedding(num_types, d_model)
        self.view_embed = nn.Embedding(num_views, d_model)
        self.time_embed = nn.Embedding(max_time_id, d_model)
        self.action_pos = nn.Parameter(torch.zeros(1, horizon, d_model))
        self.cond_pos = nn.Parameter(torch.zeros(1, max_cond_tokens, d_model))
        self.time_mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.regression_query = nn.Parameter(torch.zeros(1, horizon, d_model))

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
        self.out = nn.Linear(d_model, action_dim)

        nn.init.normal_(self.action_pos, std=0.02)
        nn.init.normal_(self.cond_pos, std=0.02)
        nn.init.normal_(self.regression_query, std=0.02)

    def encode_condition(
        self,
        image_tokens,
        text_token,
        image_type_ids,
        image_view_ids,
        image_time_ids,
        proprio_state=None,
        latent_tokens=None,
        latent_type_ids=None,
        latent_view_ids=None,
        latent_time_ids=None,
    ):
        image_cond = (
            self.image_proj(image_tokens)
            + self.type_embed(image_type_ids)
            + self.view_embed(image_view_ids)
            + self.time_embed(image_time_ids)
        )
        batch = image_tokens.shape[0]
        cond_chunks = [image_cond]
        text_context = None
        proprio_context = None
        if self.use_text:
            if text_token is None:
                raise ValueError("Model was created with use_text=True but no text_token was provided.")
            text_context = self.text_proj(text_token)
            text_type = torch.full((batch, 1), 3, device=image_tokens.device, dtype=torch.long)
            text_view = torch.full((batch, 1), 3, device=image_tokens.device, dtype=torch.long)
            text_time = torch.full((batch, 1), 16, device=image_tokens.device, dtype=torch.long)
            text_cond = (
                text_context.unsqueeze(1)
                + self.type_embed(text_type)
                + self.view_embed(text_view)
                + self.time_embed(text_time)
            )
            cond_chunks.append(text_cond)
        if self.proprio_proj is not None:
            if proprio_state is None:
                raise ValueError("Model was created with proprio_dim > 0 but no proprio_state was provided.")
            proprio_context = self.proprio_proj(proprio_state)
        if self.latent_proj is not None or self.latent_adapter is not None:
            if latent_tokens is None:
                raise ValueError("Model was created with latent_dim > 0 but no latent_tokens were provided.")
            if self.latent_adapter is not None:
                latent_cond = self.latent_adapter(
                    latent_tokens,
                    latent_type_ids,
                    latent_view_ids,
                    latent_time_ids,
                    text_context=text_context,
                    proprio_context=proprio_context,
                )
            else:
                latent_cond = (
                    self.latent_proj(latent_tokens)
                    + self.type_embed(latent_type_ids)
                    + self.view_embed(latent_view_ids)
                    + self.time_embed(latent_time_ids)
                )
            cond_chunks.append(latent_cond)
        if self.proprio_proj is not None:
            proprio_type = torch.full((batch, 1), 4, device=image_tokens.device, dtype=torch.long)
            proprio_view = torch.full((batch, 1), 3, device=image_tokens.device, dtype=torch.long)
            proprio_time = torch.zeros((batch, 1), device=image_tokens.device, dtype=torch.long)
            proprio_cond = (
                proprio_context.unsqueeze(1)
                + self.type_embed(proprio_type)
                + self.view_embed(proprio_view)
                + self.time_embed(proprio_time)
            )
            cond_chunks.append(proprio_cond)
        cond = torch.cat(cond_chunks, dim=1)
        if cond.shape[1] <= 0:
            raise ValueError("No condition tokens were provided.")
        if cond.shape[1] > self.cond_pos.shape[1]:
            raise ValueError(
                f"Condition has {cond.shape[1]} tokens, but max_cond_tokens={self.cond_pos.shape[1]}. "
                "Increase --max-cond-tokens."
            )
        cond = cond + self.cond_pos[:, : cond.shape[1]]
        return self.cond_encoder(cond)

    def forward(
        self,
        noisy_action,
        diffusion_t,
        image_tokens,
        text_token,
        image_type_ids,
        image_view_ids,
        image_time_ids,
        proprio_state=None,
        latent_tokens=None,
        latent_type_ids=None,
        latent_view_ids=None,
        latent_time_ids=None,
    ):
        cond = self.encode_condition(
            image_tokens,
            text_token,
            image_type_ids,
            image_view_ids,
            image_time_ids,
            proprio_state,
            latent_tokens,
            latent_type_ids,
            latent_view_ids,
            latent_time_ids,
        )
        t_emb = self.time_mlp(sinusoidal_embedding(diffusion_t, cond.shape[-1])).unsqueeze(1)
        action = self.action_proj(noisy_action) + self.action_pos[:, : noisy_action.shape[1]] + t_emb
        for block in self.action_blocks:
            action = block(action, cond)
        return self.out(self.final_norm(action))

    def predict_actions(
        self,
        image_tokens,
        text_token,
        image_type_ids,
        image_view_ids,
        image_time_ids,
        proprio_state=None,
        latent_tokens=None,
        latent_type_ids=None,
        latent_view_ids=None,
        latent_time_ids=None,
    ):
        cond = self.encode_condition(
            image_tokens,
            text_token,
            image_type_ids,
            image_view_ids,
            image_time_ids,
            proprio_state,
            latent_tokens,
            latent_type_ids,
            latent_view_ids,
            latent_time_ids,
        )
        action = self.regression_query[:, : self.horizon] + self.action_pos[:, : self.horizon]
        action = action.expand(cond.shape[0], -1, -1)
        for block in self.action_blocks:
            action = block(action, cond)
        return self.out(self.final_norm(action))


def compute_action_stats(dataset):
    actions = dataset.actions[dataset.indices]
    masks = dataset.action_mask[dataset.indices] > 0.5
    valid = actions[masks]
    mean = valid.mean(axis=0).astype(np.float32)
    std = valid.std(axis=0).astype(np.float32)
    std = np.maximum(std, 1e-4)
    return mean, std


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


def save_checkpoint(path, model, config, action_mean, action_std, step, val_loss, optimizer=None, scheduler=None):
    payload = {
        "model": model.state_dict(),
        "config": config,
        "action_mean": action_mean,
        "action_std": action_std,
        "step": step,
        "val_loss": val_loss,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    torch.save(payload, path)


def load_init_checkpoint(model, checkpoint_path, strict=False):
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    payload = torch.load(checkpoint_path, map_location="cpu")
    state = payload.get("model", payload)
    try:
        missing, unexpected = model.load_state_dict(state, strict=bool(strict))
    except RuntimeError:
        if strict:
            raise
        current = model.state_dict()
        compatible = {}
        skipped = []
        for key, value in state.items():
            if key in current and tuple(current[key].shape) == tuple(value.shape):
                compatible[key] = value
            else:
                skipped.append(key)
        missing, unexpected = model.load_state_dict(compatible, strict=False)
        return {
            "path": str(checkpoint_path),
            "strict": bool(strict),
            "loaded_keys": len(compatible),
            "missing_keys": list(missing),
            "unexpected_keys": list(unexpected),
            "skipped_incompatible_keys": skipped,
        }
    return {
        "path": str(checkpoint_path),
        "strict": bool(strict),
        "loaded_keys": len(state),
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
        "skipped_incompatible_keys": [],
    }


def train(args):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if distributed and not dist.is_initialized():
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    rank = dist.get_rank() if distributed else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = rank == 0
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    if distributed and torch.cuda.is_available() and args.device == "cuda":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir).resolve()
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if distributed:
        dist.barrier()

    proprio_mode = normalize_proprio_mode(args.proprio_mode)
    use_proprio = True
    learned_video_adapters = (
        "perceiver",
        "vpp",
        "gq_vpp",
        "view_router",
        "gc_gate_view_router",
        "gc_bias_view_router",
    )
    structured_video_adapters = (
        "vpp",
        "gq_vpp",
        "view_router",
        "gc_gate_view_router",
        "gc_bias_view_router",
    )
    if args.video_adapter in learned_video_adapters:
        if args.video_adapter_tokens <= 0:
            raise ValueError("--video-adapter-tokens must be positive for learned video adapters.")
        adapter_heads = args.video_adapter_heads if args.video_adapter_heads is not None else args.nhead
        if args.d_model % int(adapter_heads) != 0:
            raise ValueError(
                f"d_model={args.d_model} must be divisible by video_adapter_heads={adapter_heads}."
            )
    if args.video_adapter in structured_video_adapters and args.video_adapter_frames <= 0:
        raise ValueError("--video-adapter-frames must be positive for structured video adapters.")
    condition_video_token_count = (
        args.video_adapter_tokens if args.video_adapter in learned_video_adapters else None
    )

    train_set = Stage15Dataset(
        args.action_dir,
        args.feature_dir,
        "train",
        args.variant,
        args.max_train_samples,
        proprio_mode=proprio_mode,
        video_token_source="latent",
        video_latent_dir=args.video_latent_dir,
        action_horizon=args.action_horizon,
        execute_horizon=args.execute_horizon,
        video_horizon=args.video_horizon,
        condition_video_token_count=condition_video_token_count,
        latent_cpu_dtype=args.latent_cpu_dtype,
    )
    val_set = None
    if args.eval_every > 0:
        val_set = Stage15Dataset(
            args.action_dir,
            args.feature_dir,
            "val",
            args.variant,
            args.max_val_samples,
            proprio_mode=proprio_mode,
            video_token_source="latent",
            video_latent_dir=args.video_latent_dir,
            action_horizon=args.action_horizon,
            execute_horizon=args.execute_horizon,
            video_horizon=args.video_horizon,
            condition_video_token_count=condition_video_token_count,
            latent_cpu_dtype=args.latent_cpu_dtype,
        )
    action_mean, action_std = compute_action_stats(train_set)

    if args.task_sampling == "task_uniform":
        train_sampler = TaskUniformSampler(train_set, num_replicas=world_size, rank=rank, seed=args.seed)
    else:
        train_sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank, shuffle=True) if distributed else None
    val_sampler = (
        DistributedSampler(val_set, num_replicas=world_size, rank=rank, shuffle=False)
        if distributed and val_set is not None
        else None
    )

    loader_kwargs = {
        "num_workers": args.num_workers,
        "collate_fn": collate_stage15,
        "pin_memory": bool(args.pin_memory) and torch.cuda.is_available() and device.type == "cuda",
    }
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
        loader_kwargs["persistent_workers"] = bool(args.persistent_workers)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        drop_last=True,
        **loader_kwargs,
    )
    val_loader = None
    if val_set is not None:
        val_loader = DataLoader(
            val_set,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=val_sampler,
            **loader_kwargs,
        )

    image_dim = train_set.image_dim
    text_dim = train_set.text_features.shape[-1]
    proprio_dim = int(train_set.proprio_state.shape[-1]) if use_proprio else 0
    latent_dim = int(train_set.video_latent_dim)
    max_cond_tokens = max(args.max_cond_tokens, train_set.condition_token_count)
    horizon = train_set.actions.shape[1]
    action_dim = train_set.actions.shape[2]
    model = Stage15ActionDiffusionModel(
        image_dim=image_dim,
        text_dim=text_dim,
        action_dim=action_dim,
        horizon=horizon,
        d_model=args.d_model,
        nhead=args.nhead,
        cond_layers=args.cond_layers,
        action_layers=args.action_layers,
        dropout=args.dropout,
        max_cond_tokens=max_cond_tokens,
        num_types=5 if use_proprio else 4,
        proprio_dim=proprio_dim,
        latent_dim=latent_dim,
        use_text=True,
        video_adapter=args.video_adapter,
        video_adapter_tokens=args.video_adapter_tokens,
        video_adapter_layers=args.video_adapter_layers,
        video_adapter_heads=args.video_adapter_heads,
        video_adapter_ff_mult=args.video_adapter_ff_mult,
        video_adapter_frames=args.video_adapter_frames,
        video_adapter_vpp_temporal=args.video_adapter_vpp_temporal,
        video_adapter_cond_rank=args.video_adapter_cond_rank,
    ).to(device)
    init_summary = None
    if args.init_checkpoint:
        init_summary = load_init_checkpoint(model, args.init_checkpoint, strict=args.init_strict)
        if is_main:
            print(
                "init_checkpoint="
                f"{init_summary['path']} loaded_keys={init_summary['loaded_keys']} "
                f"missing={len(init_summary['missing_keys'])} "
                f"unexpected={len(init_summary['unexpected_keys'])} "
                f"skipped={len(init_summary['skipped_incompatible_keys'])}",
                flush=True,
            )
    if distributed:
        model = DDP(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            find_unused_parameters=True,
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = make_lr_scheduler(optimizer, args.max_steps, args.warmup_steps, args.min_lr_ratio)
    noise_scheduler = DDPMNoiseScheduler(args.diffusion_steps, device) if args.head_type == "diffusion" else None
    mean = torch.tensor(action_mean, device=device).view(1, 1, -1)
    std = torch.tensor(action_std, device=device).view(1, 1, -1)

    amp_enabled = args.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
    latent_gpu_dtype = resolve_torch_dtype(args.latent_gpu_dtype, amp_enabled=amp_enabled, amp_dtype=amp_dtype)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and args.amp_dtype == "float16")

    step = 0
    best_val = float("inf")
    config = vars(args).copy()
    config.update(
        {
            "model_type": "stage1.5_cross_attention",
            "head_type": args.head_type,
            "task_sampling": args.task_sampling,
            "image_dim": int(image_dim),
            "text_dim": int(text_dim),
            "proprio_dim": int(proprio_dim),
            "use_proprio": bool(use_proprio),
            "proprio_mode": proprio_mode,
            "latent_dim": int(latent_dim),
            "video_token_source": "latent",
            "video_latent_dir": str(Path(args.video_latent_dir).resolve()) if args.video_latent_dir else None,
            "video_latent_tokens": int(train_set.video_latent_token_count),
            "video_condition_tokens": int(train_set.condition_video_token_count),
            "video_adapter": args.video_adapter,
            "video_adapter_tokens": int(args.video_adapter_tokens),
            "video_adapter_layers": int(args.video_adapter_layers),
            "video_adapter_heads": int(args.video_adapter_heads) if args.video_adapter_heads is not None else int(args.nhead),
            "video_adapter_ff_mult": int(args.video_adapter_ff_mult),
            "video_adapter_frames": int(args.video_adapter_frames),
            "video_adapter_vpp_temporal": bool(args.video_adapter_vpp_temporal),
            "video_adapter_cond_rank": int(args.video_adapter_cond_rank),
            "init_checkpoint": str(Path(args.init_checkpoint).resolve()) if args.init_checkpoint else None,
            "init_strict": bool(args.init_strict),
            "init_summary": init_summary,
            "latent_cpu_dtype": args.latent_cpu_dtype,
            "latent_gpu_dtype": args.latent_gpu_dtype,
            "prefetch_factor": int(args.prefetch_factor),
            "persistent_workers": bool(args.persistent_workers),
            "pin_memory": bool(args.pin_memory),
            "max_cond_tokens": int(max_cond_tokens),
            "H_a": int(train_set.action_horizon),
            "H_e": int(train_set.execute_horizon) if train_set.execute_horizon is not None else None,
            "H_v": int(train_set.video_horizon),
            "action_horizon": int(train_set.action_horizon),
            "execute_horizon": int(train_set.execute_horizon) if train_set.execute_horizon is not None else None,
            "video_horizon": int(train_set.video_horizon),
            "horizon": int(horizon),
            "action_dim": int(action_dim),
            "action_format": train_set.action_format,
            "train_samples": len(train_set),
            "val_samples": len(val_set) if val_set is not None else 0,
            "action_mean": action_mean.tolist(),
            "action_std": action_std.tolist(),
            "condition_tokens": {
                "actual": int(train_set.condition_token_count),
                "video_latent_raw": int(train_set.video_latent_token_count),
                "video_latent_condition": int(train_set.condition_video_token_count),
                "task_text": 1,
                "proprio": 1,
            },
            "input_config": {
                "condition": f"video_latent_{args.video_adapter} + task_text + current_{proprio_mode}_gripper",
                "task_text": True,
                "proprio_mode": proprio_mode,
                "proprio_labels": proprio_labels(proprio_mode),
                "video_token_source": "latent",
                "video_adapter": args.video_adapter,
            },
        }
    )
    if is_main:
        (out_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")

    def forward_loss(batch):
        action = batch["action"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        image_tokens = batch["image_tokens"].to(device, non_blocking=True)
        text_token = batch["text_token"].to(device, non_blocking=True)
        image_type_ids = batch["image_type_ids"].to(device, non_blocking=True)
        image_view_ids = batch["image_view_ids"].to(device, non_blocking=True)
        image_time_ids = batch["image_time_ids"].to(device, non_blocking=True)
        proprio_state = batch.get("proprio_state")
        if proprio_state is not None:
            proprio_state = proprio_state.to(device, non_blocking=True)
        latent_tokens = batch.get("latent_tokens")
        latent_type_ids = batch.get("latent_type_ids")
        latent_view_ids = batch.get("latent_view_ids")
        latent_time_ids = batch.get("latent_time_ids")
        if latent_tokens is not None:
            if latent_gpu_dtype is None:
                latent_tokens = latent_tokens.to(device, non_blocking=True)
            else:
                latent_tokens = latent_tokens.to(device=device, dtype=latent_gpu_dtype, non_blocking=True)
            latent_type_ids = latent_type_ids.to(device, non_blocking=True)
            latent_view_ids = latent_view_ids.to(device, non_blocking=True)
            latent_time_ids = latent_time_ids.to(device, non_blocking=True)

        action_norm = (action - mean) / std
        if args.head_type == "diffusion":
            noise = torch.randn_like(action_norm)
            t = torch.randint(0, args.diffusion_steps, (action.shape[0],), device=device)
            noisy = noise_scheduler.add_noise(action_norm, noise, t)
            pred = model(
                noisy,
                t,
                image_tokens,
                text_token,
                image_type_ids,
                image_view_ids,
                image_time_ids,
                proprio_state,
                latent_tokens=latent_tokens,
                latent_type_ids=latent_type_ids,
                latent_view_ids=latent_view_ids,
                latent_time_ids=latent_time_ids,
            )
            loss = ((pred - noise) ** 2).mean(dim=-1)
            return (loss * mask).sum() / mask.sum().clamp_min(1.0)

        pred = model.module.predict_actions(
            image_tokens,
            text_token,
            image_type_ids,
            image_view_ids,
            image_time_ids,
            proprio_state,
            latent_tokens=latent_tokens,
            latent_type_ids=latent_type_ids,
            latent_view_ids=latent_view_ids,
            latent_time_ids=latent_time_ids,
        ) if isinstance(model, DDP) else model.predict_actions(
            image_tokens,
            text_token,
            image_type_ids,
            image_view_ids,
            image_time_ids,
            proprio_state,
            latent_tokens=latent_tokens,
            latent_type_ids=latent_type_ids,
            latent_view_ids=latent_view_ids,
            latent_time_ids=latent_time_ids,
        )
        if action.shape[-1] > 1:
            cont_loss = F.smooth_l1_loss(pred[..., :-1], action_norm[..., :-1], reduction="none").mean(dim=-1)
        else:
            cont_loss = torch.zeros_like(mask)
        grip_target = action[..., -1].clamp(0.0, 1.0)
        grip_loss = F.binary_cross_entropy_with_logits(pred[..., -1], grip_target, reduction="none")
        loss = cont_loss + args.gripper_loss_weight * grip_loss
        return (loss * mask).sum() / mask.sum().clamp_min(1.0)

    @torch.inference_mode()
    def run_eval():
        if val_loader is None:
            return float("nan")
        model.eval()
        losses = []
        for batch in val_loader:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                loss = forward_loss(batch)
            losses.append(float(loss.detach().cpu()))
        local_sum = torch.tensor([sum(losses), len(losses)], dtype=torch.float64, device=device)
        if distributed:
            dist.all_reduce(local_sum, op=dist.ReduceOp.SUM)
        model.train()
        return float(local_sum[0].item() / max(local_sum[1].item(), 1.0))

    model.train()
    epoch = 0
    while True:
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                loss = forward_loss(batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            lr_scheduler.step()

            step += 1
            if is_main and step % args.log_every == 0:
                lr = optimizer.param_groups[0]["lr"]
                print(f"step={step} train_loss={float(loss.detach().cpu()):.6f} lr={lr:.8f}", flush=True)
            if args.eval_every > 0 and step % args.eval_every == 0:
                val_loss = run_eval()
                if is_main:
                    print(f"step={step} val_loss={val_loss:.6f}", flush=True)
                    raw_model = model.module if distributed else model
                    save_checkpoint(out_dir / "latest.pt", raw_model, config, action_mean, action_std, step, val_loss, optimizer, lr_scheduler)
                    if val_loss < best_val:
                        best_val = val_loss
                        save_checkpoint(out_dir / "best.pt", raw_model, config, action_mean, action_std, step, val_loss)
                if distributed:
                    dist.barrier()
            if is_main and args.save_every and step % args.save_every == 0:
                raw_model = model.module if distributed else model
                loss_for_save = best_val if math.isfinite(best_val) else float("nan")
                step_checkpoint = out_dir / f"checkpoint_step_{step}.pt"
                if not step_checkpoint.exists():
                    save_checkpoint(
                        step_checkpoint,
                        raw_model,
                        config,
                        action_mean,
                        action_std,
                        step,
                        loss_for_save,
                        optimizer,
                        lr_scheduler,
                    )
                save_checkpoint(out_dir / "latest.pt", raw_model, config, action_mean, action_std, step, loss_for_save, optimizer, lr_scheduler)
            if args.max_steps is not None and step >= args.max_steps:
                break
        if args.max_steps is not None and step >= args.max_steps:
            break
        epoch += 1

    if is_main:
        raw_model = model.module if distributed else model
        final_val_loss = best_val if math.isfinite(best_val) else float("nan")
        save_checkpoint(out_dir / "last.pt", raw_model, config, action_mean, action_std, step, final_val_loss)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--action-dir", required=True)
    parser.add_argument("--feature-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--variant", choices=("video",), default="video")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=150000)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--diffusion-steps", type=int, default=100)
    parser.add_argument("--head-type", choices=("regression", "diffusion"), default="regression")
    parser.add_argument("--task-sampling", choices=("row_uniform", "task_uniform"), default="row_uniform")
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
    parser.add_argument("--video-latent-dir", default=None)
    parser.add_argument(
        "--latent-cpu-dtype",
        choices=("auto", "float16", "float32"),
        default="auto",
        help="Dtype used after reading video_latents.npy. auto preserves floating cache dtype.",
    )
    parser.add_argument(
        "--latent-gpu-dtype",
        choices=("auto", "amp", "float16", "bfloat16", "float32"),
        default="amp",
        help="Dtype for latent tokens after moving to GPU. amp uses --amp-dtype when AMP is enabled.",
    )
    parser.add_argument(
        "--video-adapter",
        choices=(
            "identity",
            "perceiver",
            "vpp",
            "gq_vpp",
            "view_router",
            "gc_gate_view_router",
            "gc_bias_view_router",
        ),
        default="identity",
    )
    parser.add_argument("--video-adapter-tokens", type=int, default=256)
    parser.add_argument("--video-adapter-layers", type=int, default=2)
    parser.add_argument("--video-adapter-heads", type=int, default=None)
    parser.add_argument("--video-adapter-ff-mult", type=int, default=4)
    parser.add_argument("--video-adapter-frames", type=int, default=6)
    parser.add_argument("--video-adapter-vpp-temporal", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--video-adapter-cond-rank", type=int, default=8)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--init-strict", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--action-horizon", type=int, default=None, help="Expected H_a; validates/selects the action cache.")
    parser.add_argument("--execute-horizon", type=int, default=None, help="Expected H_e; validates/selects the action cache.")
    parser.add_argument("--video-horizon", type=int, default=None, help="Expected H_v; validates the residual video frame cache.")
    parser.add_argument("--max-cond-tokens", type=int, default=64)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=5000, help="Run val loss every N steps. Set <=0 to disable val-loss eval.")
    parser.add_argument("--save-every", type=int, default=10000)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp-dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--prefetch-factor", type=int, default=1)
    parser.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
