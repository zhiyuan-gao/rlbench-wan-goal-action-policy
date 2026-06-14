#!/usr/bin/env python3

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from action_model_inference import as_latent_dict, obs_to_proprio
from action_model_utils import choose_checkpoint, torch_load
from full_task_rollout_common import (
    OnlineCurrentFrameCachedResidualProvider,
    add_common_rollout_args,
    load_action_cache,
    make_action_mode,
    make_obs_config,
    read_records,
    rpy_to_quat,
    summarize_results,
    write_json,
)
from online_policy_step_rollout import run_online_episode
from train_stage1_tgm_abs_bin_policy import Stage1TGMAbsBinPolicy
from train_stage15_action_diffusion import normalize_proprio_mode


def bins_to_xyz(xyz_bins, scene_bounds, num_bins):
    xyz_bins = np.asarray(xyz_bins, dtype=np.float64)
    bounds = np.asarray(scene_bounds, dtype=np.float64)
    mins = bounds[:3]
    maxs = bounds[3:]
    res = (maxs - mins) / float(num_bins)
    xyz = mins + (xyz_bins + 0.5) * res
    return np.clip(xyz, mins, maxs).astype(np.float32)


def bins_to_quat(rot_bins, rotation_resolution):
    rot_bins = np.asarray(rot_bins, dtype=np.float64)
    rpy_deg = rot_bins * float(rotation_resolution) - 180.0
    return rpy_to_quat(np.deg2rad(rpy_deg)).astype(np.float32)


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


class Stage1TGMAbsBinPolicyRunner:
    def __init__(
        self,
        policy_dir,
        checkpoint="best",
        action_dir=None,
        feature_dir=None,
        proprio_stats_action_dir=None,
        device="cuda",
        amp=True,
        amp_dtype="bfloat16",
        seed=0,
    ):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.device = torch.device(device if device == "cuda" and torch.cuda.is_available() else "cpu")
        self.checkpoint_path = choose_checkpoint(policy_dir, checkpoint)
        self.checkpoint = torch_load(self.checkpoint_path, map_location="cpu")
        self.cfg = dict(self.checkpoint["config"])
        self.cfg["action_format"] = "absolute8"
        self.action_dir = Path(action_dir).resolve()
        self.proprio_stats_action_dir = (
            Path(proprio_stats_action_dir).resolve()
            if proprio_stats_action_dir
            else self.action_dir
        )
        self.feature_dir = Path(feature_dir).resolve()
        self.amp_enabled = amp and self.device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if amp_dtype == "bfloat16" else torch.float16

        self.scene_bounds = np.asarray(self.cfg["scene_bounds"], dtype=np.float32)
        self.xyz_bins = int(self.cfg["xyz_bins"])
        self.rot_bins = int(self.cfg["rot_bins"])
        self.rotation_resolution = int(self.cfg["rotation_resolution"])

        self.model = Stage1TGMAbsBinPolicy(
            text_dim=int(self.cfg["text_dim"]),
            proprio_dim=int(self.cfg["proprio_dim"]),
            latent_dim=int(self.cfg["latent_dim"]),
            xyz_bins=self.xyz_bins,
            rot_bins=self.rot_bins,
            d_model=int(self.cfg["d_model"]),
            nhead=int(self.cfg["nhead"]),
            cond_layers=int(self.cfg["cond_layers"]),
            action_layers=int(self.cfg["action_layers"]),
            dropout=float(self.cfg.get("dropout", 0.1)),
            max_cond_tokens=int(self.cfg.get("max_cond_tokens", 1024)),
        ).to(self.device)
        self.model.load_state_dict(self.checkpoint["model"])
        self.model.eval()

        self.text_features = np.load(self.feature_dir / "text_features.npy", mmap_mode="r")
        self.text_indices = np.load(self.feature_dir / "text_indices.npy", mmap_mode="r")
        self.proprio_mode = normalize_proprio_mode(self.cfg.get("proprio_mode", "ee_rotvec"))
        stats_path = self.proprio_stats_action_dir / f"current_proprio_state_{self.proprio_mode}_stats.npz"
        if not stats_path.exists():
            raise FileNotFoundError(stats_path)
        stats = np.load(stats_path)
        self.proprio_mean = stats["mean"].astype(np.float32)
        self.proprio_std = np.maximum(stats["std"].astype(np.float32), 1e-4)

    def _text_token(self, row_idx):
        text_idx = int(self.text_indices[int(row_idx)])
        return np.asarray(self.text_features[text_idx], dtype=np.float32)

    def _proprio_state(self, obs):
        state = obs_to_proprio(obs, self.proprio_mode)
        return ((state - self.proprio_mean) / self.proprio_std).astype(np.float32)

    def _make_batch(self, row_idx, obs, latent_output):
        latent = as_latent_dict(latent_output)
        tokens = np.asarray(latent["tokens"], dtype=np.float32)
        if tokens.ndim == 1:
            tokens = tokens[None, :]
        if tokens.ndim != 2:
            raise ValueError(f"Latent tokens must have shape [D] or [L,D], got {tokens.shape}")
        if tokens.shape[-1] != int(self.cfg["latent_dim"]):
            raise ValueError(f"Latent dim {tokens.shape[-1]} does not match checkpoint latent_dim={self.cfg['latent_dim']}")
        num_tokens = tokens.shape[0]
        type_ids = np.asarray(latent.get("type_ids", np.ones((num_tokens,), dtype=np.int64)), dtype=np.int64)
        view_ids = np.asarray(latent.get("view_ids", np.full((num_tokens,), 3, dtype=np.int64)), dtype=np.int64)
        time_ids = np.asarray(latent.get("time_ids", np.zeros((num_tokens,), dtype=np.int64)), dtype=np.int64)
        return {
            "text_token": torch.from_numpy(self._text_token(row_idx)[None]),
            "proprio_state": torch.from_numpy(self._proprio_state(obs)[None]),
            "latent_tokens": torch.from_numpy(tokens[None]),
            "latent_type_ids": torch.from_numpy(type_ids[None]),
            "latent_view_ids": torch.from_numpy(view_ids[None]),
            "latent_time_ids": torch.from_numpy(time_ids[None]),
        }

    @torch.inference_mode()
    def sample_action_chunk(self, row_idx, obs, latent_output):
        batch = {
            key: value.to(self.device, non_blocking=True)
            for key, value in self._make_batch(row_idx, obs, latent_output).items()
        }
        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_enabled):
            out = self.model(
                text_token=batch["text_token"],
                proprio_state=batch["proprio_state"],
                latent_tokens=batch["latent_tokens"],
                latent_type_ids=batch["latent_type_ids"],
                latent_view_ids=batch["latent_view_ids"],
                latent_time_ids=batch["latent_time_ids"],
            )
        xyz_bin = out["xyz_logits"].argmax(dim=-1)[0].detach().cpu().numpy()
        rot_bin = out["rot_logits"].argmax(dim=-1)[0].detach().cpu().numpy()
        gripper = float(torch.sigmoid(out["gripper_logit"])[0].detach().cpu().item() >= 0.5)
        xyz = bins_to_xyz(xyz_bin, self.scene_bounds, self.xyz_bins)
        quat = bins_to_quat(rot_bin, self.rotation_resolution)
        action = np.concatenate([xyz, quat, [gripper]]).astype(np.float32)
        return action[None, :]


def run_stage1_rollout(args, latent_provider):
    from rlbench.backend.exceptions import InvalidActionError
    from rlbench.environment import Environment
    from rlbench.utils import name_to_task_class

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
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
        checkpoint=args.checkpoint,
        action_dir=action_dir,
        feature_dir=args.feature_dir,
        proprio_stats_action_dir=args.proprio_stats_action_dir,
        device=args.device,
        amp=args.amp,
        amp_dtype=args.amp_dtype,
        seed=args.seed,
    )

    enabled_views = set(args.obs_view)
    enabled_views.update(getattr(latent_provider, "required_obs_views", ()))
    if args.record_video:
        enabled_views.update(args.record_view)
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
            "stage1_tgm_abs_bin_eval": True,
            "online_current_latents": True,
            "max_policy_steps": int(args.max_policy_steps),
            "policy_dir": str(Path(args.policy_dir).resolve()),
            "checkpoint": args.checkpoint,
            "action_dir": str(action_dir),
            "feature_dir": str(Path(args.feature_dir).resolve()),
            "current_latent_dir": str(Path(args.current_latent_dir).resolve()),
            "action_file": str(Path(action_file).resolve()),
            "split": args.split,
            "arm_mode": args.arm_mode,
            "arm_absolute_mode": True,
            "action_format": "absolute8",
            "record_video": bool(args.record_video),
        }
    )
    write_json(out_dir / "results.json", results)
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Stage-1 TGM/Bridge-style online RLBench rollout for discrete absolute waypoint policy."
    )
    add_common_rollout_args(parser)
    parser.set_defaults(image_size=256)
    parser.add_argument("--max-policy-steps", type=int, default=25)
    parser.add_argument(
        "--conditioning-record-scheduler",
        choices=("sequential_eval_rows", "nearest_eval_row", "stage_local_retry"),
        default="sequential_eval_rows",
    )
    parser.add_argument(
        "--stop-after-conditioning-rows",
        action="store_true",
        help="Stop the episode after each eval-plan row has been used once.",
    )
    parser.add_argument("--stage-max-attempts-per-subgoal", type=int, default=2)
    parser.add_argument("--stage-retry-xyz-threshold", type=float, default=0.02)
    parser.add_argument("--stage-retry-gripper-threshold", type=float, default=0.25)
    parser.add_argument("--stage-retry-check-gripper", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--monotonic-nearest-record", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--nearest-rotation-weight", type=float, default=0.02)
    parser.add_argument("--current-latent-dir", required=True)
    parser.add_argument(
        "--proprio-stats-action-dir",
        default=None,
        help="Action cache directory containing the proprio normalization stats used during training.",
    )
    parser.add_argument("--online-current-dinov2-model", default="facebook/dinov2-base")
    parser.add_argument("--online-current-dinov2-cache-dir", default=None)
    parser.add_argument("--online-current-dinov2-local-files-only", action="store_true")
    parser.add_argument("--online-current-dinov2-batch-size", type=int, default=16)
    args = parser.parse_args()
    args.eval_mode = "stage1_tgm_abs_bin_online_current"
    args.action_source = "pred"
    args.target_source = "cache_delta"

    provider = OnlineCurrentFrameCachedResidualProvider(
        args.current_latent_dir,
        encoder="dinov2",
        dinov2_model=args.online_current_dinov2_model,
        dinov2_cache_dir=args.online_current_dinov2_cache_dir,
        dinov2_local_files_only=args.online_current_dinov2_local_files_only,
        dinov2_batch_size=args.online_current_dinov2_batch_size,
        device=args.device,
    )
    run_stage1_rollout(args, provider)


if __name__ == "__main__":
    main()
