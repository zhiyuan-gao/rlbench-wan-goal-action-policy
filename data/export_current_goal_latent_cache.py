#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from PIL import Image

from export_video_latent_cache import DinoV2Encoder, read_jsonl, load_current_view_frames


VIEW_DIRS = {
    "front": "front_rgb",
    "left_shoulder": "left_shoulder_rgb",
    "right_shoulder": "right_shoulder_rgb",
    "overhead": "overhead_rgb",
    "wrist": "wrist_rgb",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export current RGB patch tokens plus GT goal-image patch tokens for an action cache."
    )
    parser.add_argument("--action-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--goal-frame",
        choices=("last_frame", "final_keypoint", "record_subgoal"),
        default="last_frame",
        help="Which GT image to use as the goal condition.",
    )
    parser.add_argument("--num-views", type=int, default=3)
    parser.add_argument("--view-names", type=str, default="front,left_shoulder,right_shoulder")
    parser.add_argument("--dinov2-model", type=str, default="facebook/dinov2-base")
    parser.add_argument("--dinov2-cache-dir", type=Path, default=None)
    parser.add_argument("--dinov2-local-files-only", action="store_true")
    parser.add_argument("--dinov2-batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_metadata(episode_dir: Path, cache: Dict[Path, dict]) -> dict:
    episode_dir = episode_dir.resolve()
    if episode_dir not in cache:
        path = episode_dir / "metadata.json"
        cache[episode_dir] = json.loads(path.read_text(encoding="utf-8"))
    return cache[episode_dir]


def goal_frame_idx(record: dict, goal_frame: str, metadata_cache: Dict[Path, dict]) -> int:
    if goal_frame == "record_subgoal":
        return int(record["subgoal_frame_idx"])
    episode_dir = Path(record["episode_dir"]).resolve()
    metadata = load_metadata(episode_dir, metadata_cache)
    num_frames = int(record.get("num_frames") or metadata["num_frames"])
    if goal_frame == "last_frame":
        return max(num_frames - 1, 0)
    keyframes = metadata.get("keyframe_indices") or []
    if keyframes:
        return min(max(int(keyframes[-1]), 0), max(num_frames - 1, 0))
    return max(num_frames - 1, 0)


def load_goal_view_frames(record: dict, view_names: Sequence[str], goal_frame: str, metadata_cache: Dict[Path, dict]) -> List[np.ndarray]:
    if goal_frame == "record_subgoal" and record.get("subgoal_image_paths"):
        paths = record["subgoal_image_paths"]
        if len(paths) < len(view_names):
            raise ValueError(f"Record row_idx={record.get('row_idx')} has too few subgoal images.")
        return [np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8) for path in paths[: len(view_names)]]

    frame_idx = goal_frame_idx(record, goal_frame, metadata_cache)
    episode_dir = Path(record["episode_dir"])
    frames = []
    for view_name in view_names:
        view_dir = VIEW_DIRS.get(view_name)
        if view_dir is None:
            raise ValueError(f"Unknown view name {view_name!r}; known views: {sorted(VIEW_DIRS)}")
        path = episode_dir / view_dir / f"{frame_idx}.png"
        frames.append(np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8))
    return frames


def write_token_ids(out_dir: Path, num_views: int, patches_per_view: int, view_names: Sequence[str], goal_frame: str) -> None:
    current_count = num_views * patches_per_view
    goal_count = num_views * patches_per_view
    type_ids = np.concatenate(
        [
            np.full((current_count,), 1, dtype=np.int64),
            np.full((goal_count,), 2, dtype=np.int64),
        ]
    )
    view_ids_one = np.concatenate(
        [np.full((patches_per_view,), view_idx, dtype=np.int64) for view_idx in range(num_views)]
    )
    view_ids = np.concatenate([view_ids_one, view_ids_one])
    time_ids = np.concatenate(
        [
            np.zeros((current_count,), dtype=np.int64),
            np.full((goal_count,), 15, dtype=np.int64),
        ]
    )
    np.save(out_dir / "video_latent_type_ids.npy", type_ids)
    np.save(out_dir / "video_latent_view_ids.npy", view_ids)
    np.save(out_dir / "video_latent_time_ids.npy", time_ids)
    (out_dir / "token_schema.json").write_text(
        json.dumps(
            {
                "schema": "current_patch_plus_goal_patch_latents_v1",
                "token_order": "current patch tokens view-major, then goal patch tokens view-major",
                "current_type_id": 1,
                "goal_type_id": 2,
                "goal_frame": goal_frame,
                "view_names": list(view_names),
                "num_views": int(num_views),
                "patches_per_view": int(patches_per_view),
                "num_current_tokens": int(current_count),
                "num_goal_tokens": int(goal_count),
                "num_tokens": int(current_count + goal_count),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    action_dir = args.action_dir.resolve()
    out_dir = args.out_dir.resolve()
    sample_index = action_dir / "sample_index.jsonl"
    if not sample_index.exists():
        raise FileNotFoundError(sample_index)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{out_dir} already exists and is non-empty. Pass --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    view_names = [x.strip() for x in args.view_names.split(",") if x.strip()]
    if len(view_names) != args.num_views:
        raise ValueError(f"--view-names has {len(view_names)} entries but --num-views={args.num_views}")

    action_files = sorted(action_dir.glob("stage1_actions_h*_exec*.npz"))
    if not action_files:
        raise FileNotFoundError(f"No stage1_actions_h*_exec*.npz in {action_dir}")
    action_rows = int(np.load(action_files[0], mmap_mode="r")["split"].shape[0])
    records = read_jsonl(sample_index, args.max_rows)
    if len(records) != action_rows:
        raise ValueError(
            f"This exporter writes full row-aligned latents; sample rows={len(records)} action rows={action_rows}"
        )

    encoder = DinoV2Encoder(
        args.dinov2_model,
        args.device,
        args.dinov2_cache_dir,
        args.dinov2_local_files_only,
        args.dinov2_batch_size,
    )
    probe_current = encoder.encode_many_patch_tokens(load_current_view_frames(records[0], args.num_views))
    if probe_current.ndim != 3 or probe_current.shape[0] != args.num_views:
        raise ValueError(f"Patch probe returned shape {probe_current.shape}; expected [num_views, patches, dim].")
    patches_per_view = int(probe_current.shape[1])
    latent_dim = int(probe_current.shape[2])
    if latent_dim != int(encoder.dim):
        raise ValueError(f"Patch dim {latent_dim} does not match encoder dim {encoder.dim}.")

    np_dtype = np.float16 if args.dtype == "float16" else np.float32
    num_tokens = int(args.num_views * patches_per_view * 2)
    latents = np.lib.format.open_memmap(
        out_dir / "video_latents.npy",
        mode="w+",
        dtype=np_dtype,
        shape=(len(records), num_tokens, latent_dim),
    )

    metadata_cache: Dict[Path, dict] = {}
    encoded_rows = []
    for row_i, record in enumerate(records):
        current_tokens = encoder.encode_many_patch_tokens(load_current_view_frames(record, args.num_views))
        goal_tokens = encoder.encode_many_patch_tokens(
            load_goal_view_frames(record, view_names, args.goal_frame, metadata_cache)
        )
        if current_tokens.shape != (args.num_views, patches_per_view, latent_dim):
            raise ValueError(f"Current token shape changed at row {row_i}: {current_tokens.shape}")
        if goal_tokens.shape != (args.num_views, patches_per_view, latent_dim):
            raise ValueError(f"Goal token shape changed at row {row_i}: {goal_tokens.shape}")
        row_tokens = np.concatenate(
            [
                current_tokens.reshape(args.num_views * patches_per_view, latent_dim),
                goal_tokens.reshape(args.num_views * patches_per_view, latent_dim),
            ],
            axis=0,
        )
        latents[row_i] = row_tokens.astype(np_dtype)
        encoded_rows.append(
            {
                "row_idx": int(record["row_idx"]),
                "sample_id": record.get("sample_id", ""),
                "goal_frame_idx": int(goal_frame_idx(record, args.goal_frame, metadata_cache)),
            }
        )
        if (row_i + 1) % 100 == 0:
            print(f"encoded_rows={row_i + 1}/{len(records)}", flush=True)

    latents.flush()
    write_token_ids(out_dir, args.num_views, patches_per_view, view_names, args.goal_frame)
    summary = {
        "action_dir": action_dir.as_posix(),
        "sample_index": sample_index.as_posix(),
        "out_dir": out_dir.as_posix(),
        "encoder": "dinov2",
        "dinov2_model": args.dinov2_model,
        "goal_frame": args.goal_frame,
        "latent_dim": int(latent_dim),
        "dtype": args.dtype,
        "num_rows": len(records),
        "num_views": int(args.num_views),
        "patches_per_view": int(patches_per_view),
        "num_tokens": int(num_tokens),
        "num_current_tokens": int(args.num_views * patches_per_view),
        "num_goal_tokens": int(args.num_views * patches_per_view),
        "view_names": view_names,
        "files": {
            "video_latents": (out_dir / "video_latents.npy").as_posix(),
            "video_latent_type_ids": (out_dir / "video_latent_type_ids.npy").as_posix(),
            "video_latent_view_ids": (out_dir / "video_latent_view_ids.npy").as_posix(),
            "video_latent_time_ids": (out_dir / "video_latent_time_ids.npy").as_posix(),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with (out_dir / "encoded_rows.jsonl").open("w", encoding="utf-8") as f:
        for item in encoded_rows:
            f.write(json.dumps(item, ensure_ascii=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
