#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import imageio.v2 as imageio
import numpy as np
from PIL import Image


VIEW_NAMES_3 = ("front", "left_shoulder", "right_shoulder")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export VIDEO_LATENT_DIR for video-model-policy. The cache is row-aligned "
            "to action_cache/sample_index.jsonl and contains per-view, per-time tokens."
        )
    )
    parser.add_argument("--action-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--source", choices=("gt", "generated", "wan_mp4"), required=True)
    parser.add_argument("--generated-dir", type=Path, default=None, help="Directory containing row_000000.mp4 files.")
    parser.add_argument("--review-dir", type=Path, default=None, help="Inference review dir with manifest.csv and videos/.")
    parser.add_argument("--wan-dataset-root", type=Path, default=None, help="Wan dataset root containing samples.csv and videos/.")
    parser.add_argument("--num-frames", type=int, default=15)
    parser.add_argument("--num-views", type=int, default=3)
    parser.add_argument("--view-width", type=int, default=256)
    parser.add_argument("--view-names", type=str, default="front,left_shoulder,right_shoulder")
    parser.add_argument(
        "--include-current-frames",
        action="store_true",
        help="Prepend one current-observation token per view before the residual-video tokens.",
    )
    parser.add_argument(
        "--current-token-mode",
        choices=("none", "pooled", "patch"),
        default="none",
        help="How to encode current RGB frames. 'patch' is supported for DINOv2 only.",
    )
    parser.add_argument(
        "--residual-token-mode",
        choices=("none", "pooled"),
        default="pooled",
        help="How to encode residual future frames.",
    )
    parser.add_argument(
        "--exclude-current-from-gt-residual",
        action="store_true",
        help=(
            "For --source gt, filter current_frame_idx out of residual_video_image_paths before sampling "
            "--num-frames future tokens. This is useful when current tokens are provided separately."
        ),
    )
    parser.add_argument("--encoder", choices=("pixel", "dinov2"), default="pixel")
    parser.add_argument("--pixel-size", type=int, default=16, help="For --encoder pixel, resize each view to SxS.")
    parser.add_argument("--dinov2-model", type=str, default="facebook/dinov2-small")
    parser.add_argument("--dinov2-cache-dir", type=Path, default=None)
    parser.add_argument("--dinov2-local-files-only", action="store_true")
    parser.add_argument("--dinov2-batch-size", type=int, default=64)
    parser.add_argument(
        "--row-batch-size",
        type=int,
        default=1,
        help=(
            "For GT caches, encode multiple action rows together to reduce DINOv2 call overhead. "
            "The output format is unchanged."
        ),
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument(
        "--drop-missing",
        action="store_true",
        help="Drop rows without source videos and write row_idx.npy for the retained subset.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path, max_rows: Optional[int] = None) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if max_rows is not None and len(rows) >= max_rows:
                break
    if not rows:
        raise ValueError(f"No records found in {path}")
    return rows


def uniform_indices(length: int, count: int) -> np.ndarray:
    if length <= 0:
        raise ValueError("Cannot sample from an empty sequence")
    if count <= 0:
        raise ValueError("--num-frames must be positive")
    return np.rint(np.linspace(0, length - 1, count)).astype(np.int64)


def action_key(record: dict) -> Tuple[str, str, str, int, int, int]:
    return (
        str(record["task"]),
        str(record["variation"]),
        str(record["episode"]),
        int(record["segment_idx"]),
        int(record["current_frame_idx"]),
        int(record["subgoal_frame_idx"]),
    )


VIDEO_NAME_RE = re.compile(
    r"^rlbench__(?P<task>.+)__(?P<variation>variation\d+)__(?P<episode>episode\d+)"
    r"__seg(?P<seg>\d+)__cur(?P<cur>\d+)__goal(?P<goal>\d+)\.mp4$"
)


def parse_video_key(path: str | Path) -> Optional[Tuple[str, str, str, int, int, int]]:
    name = Path(path).name
    match = VIDEO_NAME_RE.match(name)
    if not match:
        return None
    return (
        match.group("task"),
        match.group("variation"),
        match.group("episode"),
        int(match.group("seg")),
        int(match.group("cur")),
        int(match.group("goal")),
    )


def load_generated_manifest(review_dir: Path) -> Dict[Tuple[str, str, str, int, int, int], Path]:
    manifest = review_dir / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(manifest)
    mapping: Dict[Tuple[str, str, str, int, int, int], Path] = {}
    with manifest.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("status", "ok") != "ok":
                continue
            rel = row.get("generated_relpath") or ""
            src = row.get("source_relpath") or row.get("ground_truth_video") or ""
            key = parse_video_key(src)
            if key is None:
                key = parse_video_key(row.get("ground_truth_video") or "")
            if key is None or not rel:
                continue
            mapping[key] = review_dir / rel
    return mapping


def load_wan_samples(wan_dataset_root: Path) -> Dict[Tuple[str, str, str, int, int, int], Path]:
    samples_csv = wan_dataset_root / "samples.csv"
    if not samples_csv.exists():
        raise FileNotFoundError(samples_csv)
    mapping: Dict[Tuple[str, str, str, int, int, int], Path] = {}
    with samples_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("status", "ok") != "ok":
                continue
            key = (
                row["task"],
                row["variation"],
                row["episode"],
                int(row["segment_idx"]),
                int(row["current_frame"]),
                int(row["subgoal_frame"]),
            )
            path = wan_dataset_root / row["video_relpath"]
            if path.exists():
                mapping[key] = path
    return mapping


def generated_video_for_row(record: dict, generated_dir: Optional[Path], review_map: Dict) -> Optional[Path]:
    row_idx = int(record["row_idx"])
    if generated_dir is not None:
        for name in (f"row_{row_idx:06d}.mp4", f"sample_{row_idx:06d}.mp4", f"sample_{row_idx:03d}.mp4"):
            path = generated_dir / name
            if path.exists():
                return path
    key = action_key(record)
    path = review_map.get(key)
    if path is not None and path.exists():
        return path
    return None


def decode_video(path: Path) -> List[np.ndarray]:
    try:
        reader = imageio.get_reader(path.as_posix())
        frames = []
        try:
            for frame in reader:
                frames.append(np.asarray(frame)[..., :3].astype(np.uint8))
        finally:
            reader.close()
        if frames:
            return frames
    except Exception:
        pass
    try:
        import cv2

        cap = cv2.VideoCapture(path.as_posix())
        frames = []
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.uint8))
        cap.release()
        if frames:
            return frames
    except Exception as exc:
        raise RuntimeError(f"Failed to decode video: {path}") from exc
    raise RuntimeError(f"Failed to decode video: {path}")


def split_hstack_views(frame: np.ndarray, num_views: int, view_width: int) -> List[np.ndarray]:
    if frame.ndim != 3:
        raise ValueError(f"Expected HWC frame, got {frame.shape}")
    expected = num_views * view_width
    if frame.shape[1] < expected:
        raise ValueError(f"Frame width {frame.shape[1]} < expected {expected}")
    return [frame[:, i * view_width : (i + 1) * view_width] for i in range(num_views)]


def load_current_view_frames(record: dict, num_views: int) -> List[np.ndarray]:
    paths = record.get("current_image_paths")
    if not paths:
        raise ValueError(f"Record row_idx={record.get('row_idx')} has no current_image_paths")
    if len(paths) < num_views:
        raise ValueError(f"Record row_idx={record.get('row_idx')} has {len(paths)} current images, need {num_views}")
    frames = []
    for path in paths[:num_views]:
        image = Image.open(path).convert("RGB")
        frames.append(np.asarray(image, dtype=np.uint8))
    return frames


def load_gt_view_frames(record: dict, num_frames: int, exclude_current: bool = False) -> List[List[np.ndarray]]:
    paths_by_view = record.get("residual_video_image_paths")
    if not paths_by_view:
        raise ValueError(f"Record row_idx={record.get('row_idx')} has no residual_video_image_paths")
    frame_indices = record.get("residual_video_frame_indices") or []
    keep_positions = None
    if exclude_current and frame_indices:
        current = int(record["current_frame_idx"])
        keep_positions = [i for i, frame_idx in enumerate(frame_indices) if int(frame_idx) > current]
        if not keep_positions:
            keep_positions = [len(frame_indices) - 1]
    out = []
    for paths in paths_by_view:
        if keep_positions is not None:
            paths = [paths[i] for i in keep_positions]
        idx = uniform_indices(len(paths), num_frames)
        frames = []
        for i in idx:
            image = Image.open(paths[int(i)]).convert("RGB")
            frames.append(np.asarray(image, dtype=np.uint8))
        out.append(frames)
    return out


def load_generated_view_frames(path: Path, num_frames: int, num_views: int, view_width: int) -> List[List[np.ndarray]]:
    frames = decode_video(path)
    idx = uniform_indices(len(frames), num_frames)
    view_frames: List[List[np.ndarray]] = [[] for _ in range(num_views)]
    for i in idx:
        for view_idx, view_frame in enumerate(split_hstack_views(frames[int(i)], num_views, view_width)):
            view_frames[view_idx].append(view_frame)
    return view_frames


class PixelEncoder:
    def __init__(self, size: int):
        self.size = int(size)
        self.dim = self.size * self.size * 3

    def encode(self, frame: np.ndarray) -> np.ndarray:
        image = Image.fromarray(frame.astype(np.uint8)).resize((self.size, self.size), Image.BICUBIC)
        arr = np.asarray(image, dtype=np.float32) / 255.0
        return (arr.reshape(-1) * 2.0 - 1.0).astype(np.float32)

    def encode_many(self, frames: Sequence[np.ndarray]) -> np.ndarray:
        return np.stack([self.encode(frame) for frame in frames], axis=0).astype(np.float32)

    def encode_many_patch_tokens(self, frames: Sequence[np.ndarray]) -> np.ndarray:
        raise NotImplementedError("PixelEncoder does not support patch tokens.")


class DinoV2Encoder:
    def __init__(self, model_name: str, device: str, cache_dir: Optional[Path], local_files_only: bool, batch_size: int):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.torch = torch
        self.device = device
        self.batch_size = int(batch_size)
        kwargs = {
            "local_files_only": bool(local_files_only),
        }
        if cache_dir is not None:
            kwargs["cache_dir"] = cache_dir.as_posix()
        self.processor = AutoImageProcessor.from_pretrained(model_name, **kwargs)
        self.model = AutoModel.from_pretrained(model_name, **kwargs).eval().to(device)
        self.dim = int(self.model.config.hidden_size)

    def encode(self, frame: np.ndarray) -> np.ndarray:
        image = Image.fromarray(frame.astype(np.uint8))
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.inference_mode():
            output = self.model(**inputs)
            hidden = output.last_hidden_state[0]
            if hidden.shape[0] > 1:
                token = hidden[1:].mean(dim=0)
            else:
                token = hidden[0]
        token = token.float().detach().cpu().numpy().astype(np.float32)
        token /= max(float(np.linalg.norm(token)), 1e-12)
        return token

    def encode_many(self, frames: Sequence[np.ndarray]) -> np.ndarray:
        if not frames:
            return np.zeros((0, self.dim), dtype=np.float32)
        all_tokens = []
        images = [Image.fromarray(frame.astype(np.uint8)).convert("RGB") for frame in frames]
        batch_size = max(int(self.batch_size), 1)
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            inputs = self.processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with self.torch.inference_mode():
                output = self.model(**inputs)
                hidden = output.last_hidden_state
                if hidden.shape[1] > 1:
                    tokens = hidden[:, 1:].mean(dim=1)
                else:
                    tokens = hidden[:, 0]
            tokens = tokens.float()
            tokens = tokens / self.torch.clamp(tokens.norm(dim=-1, keepdim=True), min=1e-12)
            all_tokens.append(tokens.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(all_tokens, axis=0)

    def encode_many_patch_tokens(self, frames: Sequence[np.ndarray]) -> np.ndarray:
        if not frames:
            return np.zeros((0, 0, self.dim), dtype=np.float32)
        all_tokens = []
        images = [Image.fromarray(frame.astype(np.uint8)).convert("RGB") for frame in frames]
        batch_size = max(int(self.batch_size), 1)
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            inputs = self.processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with self.torch.inference_mode():
                output = self.model(**inputs)
                hidden = output.last_hidden_state
                tokens = hidden[:, 1:] if hidden.shape[1] > 1 else hidden[:, :1]
            tokens = tokens.float()
            tokens = tokens / self.torch.clamp(tokens.norm(dim=-1, keepdim=True), min=1e-12)
            all_tokens.append(tokens.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(all_tokens, axis=0)


def make_encoder(args: argparse.Namespace):
    if args.encoder == "pixel":
        return PixelEncoder(args.pixel_size)
    return DinoV2Encoder(
        args.dinov2_model,
        args.device,
        args.dinov2_cache_dir,
        args.dinov2_local_files_only,
        args.dinov2_batch_size,
    )


def write_ids(
    out_dir: Path,
    num_views: int,
    num_frames: int,
    view_names: Sequence[str],
    current_token_mode: str = "none",
    residual_token_mode: str = "pooled",
    current_tokens_per_view: int = 0,
) -> None:
    type_chunks = []
    view_chunks = []
    time_chunks = []
    time_ids_one = np.rint(np.linspace(0, 15, num_frames)).astype(np.int64)

    if current_token_mode != "none":
        if current_tokens_per_view <= 0:
            raise ValueError("current_tokens_per_view must be positive when current tokens are enabled.")
        type_chunks.append(np.full((num_views * current_tokens_per_view,), 1, dtype=np.int64))
        view_chunks.append(
            np.concatenate(
                [np.full((current_tokens_per_view,), i, dtype=np.int64) for i in range(num_views)]
            )
        )
        time_chunks.append(np.zeros((num_views * current_tokens_per_view,), dtype=np.int64))

    if residual_token_mode == "pooled":
        type_chunks.append(np.full((num_views * num_frames,), 2, dtype=np.int64))
        view_chunks.append(np.concatenate([np.full((num_frames,), i, dtype=np.int64) for i in range(num_views)]))
        time_chunks.append(np.concatenate([time_ids_one.copy() for _ in range(num_views)]))

    if not type_chunks:
        raise ValueError("At least one of current-token-mode or residual-token-mode must produce tokens.")
    type_ids = np.concatenate(type_chunks)
    view_ids = np.concatenate(view_chunks)
    time_ids = np.concatenate(time_chunks)
    np.save(out_dir / "video_latent_type_ids.npy", type_ids)
    np.save(out_dir / "video_latent_view_ids.npy", view_ids)
    np.save(out_dir / "video_latent_time_ids.npy", time_ids)
    schema = (
        "current_patch_plus_residual_pooled_latents_v1"
        if current_token_mode == "patch" and residual_token_mode == "pooled"
        else "current_patch_only_latents_v1"
        if current_token_mode == "patch" and residual_token_mode == "none"
        else "current_pooled_plus_residual_pooled_latents_v1"
        if current_token_mode == "pooled" and residual_token_mode == "pooled"
        else "per_view_time_video_latents_v1"
    )
    (out_dir / "token_schema.json").write_text(
        json.dumps(
            {
                "schema": schema,
                "token_order": (
                    "current view-major tokens first, then residual view-major: all times for view0, then view1, ..."
                    if current_token_mode != "none" and residual_token_mode != "none"
                    else "current view-major tokens only"
                    if current_token_mode != "none"
                    else "residual view-major: all times for view0, then view1, ..."
                ),
                "current_token_mode": current_token_mode,
                "residual_token_mode": residual_token_mode,
                "current_type_id": 1 if current_token_mode != "none" else None,
                "residual_type_id": 2 if residual_token_mode != "none" else None,
                "view_names": list(view_names),
                "num_views": num_views,
                "num_frames": num_frames,
                "include_current_frames": bool(current_token_mode != "none"),
                "current_tokens_per_view": int(current_tokens_per_view),
                "num_current_tokens": int(num_views * current_tokens_per_view),
                "num_residual_tokens": int(num_views * num_frames if residual_token_mode == "pooled" else 0),
                "time_ids_per_view": time_ids_one.tolist(),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.include_current_frames and args.current_token_mode == "none":
        args.current_token_mode = "pooled"
    if args.current_token_mode == "patch" and args.encoder != "dinov2":
        raise ValueError("--current-token-mode patch requires --encoder dinov2.")
    if args.current_token_mode == "none" and args.residual_token_mode == "none":
        raise ValueError("At least one of --current-token-mode or --residual-token-mode must be enabled.")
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

    records = read_jsonl(sample_index, args.max_rows)
    if args.num_shards <= 0:
        raise ValueError("--num-shards must be positive")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must be in [0, num_shards)")
    action_files = sorted(action_dir.glob("stage1_actions_h*_exec*.npz"))
    if not action_files:
        raise FileNotFoundError(f"No stage1_actions_h*_exec*.npz in {action_dir}")
    action_rows = int(np.load(action_files[0], mmap_mode="r")["action_7d"].shape[0])
    review_map: Dict[Tuple[str, str, str, int, int, int], Path] = {}
    if args.review_dir is not None:
        review_map = load_generated_manifest(args.review_dir.resolve())
    wan_map: Dict[Tuple[str, str, str, int, int, int], Path] = {}
    if args.wan_dataset_root is not None:
        wan_map = load_wan_samples(args.wan_dataset_root.resolve())

    if args.drop_missing:
        kept = []
        missing_preview = []
        for record in records:
            keep = True
            if args.source == "wan_mp4":
                keep = action_key(record) in wan_map
            elif args.source == "generated":
                keep = generated_video_for_row(record, args.generated_dir, review_map) is not None
            if keep:
                kept.append(record)
            elif len(missing_preview) < 20:
                missing_preview.append(int(record["row_idx"]))
        print(
            json.dumps(
                {
                    "drop_missing": True,
                    "rows_before": len(records),
                    "rows_after": len(kept),
                    "missing_preview": missing_preview,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        records = kept
        if not records:
            raise ValueError("No rows remain after --drop-missing.")

    if args.num_shards > 1:
        before_shard = len(records)
        records = [record for i, record in enumerate(records) if i % args.num_shards == args.shard_index]
        print(
            json.dumps(
                {
                    "num_shards": args.num_shards,
                    "shard_index": args.shard_index,
                    "rows_before_shard": before_shard,
                    "rows_after_shard": len(records),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if not records:
            raise ValueError(f"Shard {args.shard_index}/{args.num_shards} has no rows.")

    encoder = make_encoder(args)
    np_dtype = np.float16 if args.dtype == "float16" else np.float32
    current_tokens_per_view = 0
    if args.current_token_mode == "pooled":
        current_tokens_per_view = 1
    elif args.current_token_mode == "patch":
        probe_frames = load_current_view_frames(records[0], args.num_views)
        probe_tokens = encoder.encode_many_patch_tokens(probe_frames)
        if probe_tokens.ndim != 3 or probe_tokens.shape[0] != args.num_views:
            raise ValueError(f"Patch probe returned shape {probe_tokens.shape}; expected [num_views, patches, dim].")
        current_tokens_per_view = int(probe_tokens.shape[1])
        if int(probe_tokens.shape[-1]) != int(encoder.dim):
            raise ValueError(f"Patch dim {probe_tokens.shape[-1]} does not match encoder dim {encoder.dim}.")
    num_current_tokens = args.num_views * current_tokens_per_view
    num_residual_tokens = args.num_views * args.num_frames if args.residual_token_mode == "pooled" else 0
    num_tokens = num_current_tokens + num_residual_tokens
    latents = np.lib.format.open_memmap(
        out_dir / "video_latents.npy",
        mode="w+",
        dtype=np_dtype,
        shape=(len(records), num_tokens, encoder.dim),
    )
    row_idx = np.asarray([int(r["row_idx"]) for r in records], dtype=np.int64)
    is_full_row_aligned = (
        len(records) == action_rows
        and int(max(row_idx)) + 1 == action_rows
        and np.array_equal(row_idx, np.arange(action_rows))
    )
    if not is_full_row_aligned:
        np.save(out_dir / "row_idx.npy", row_idx)

    encoded_rows = []
    missing_rows = []
    row_batch_size = max(int(args.row_batch_size), 1)
    use_gt_row_batch = row_batch_size > 1 and args.source == "gt"

    if use_gt_row_batch:
        next_report = 100
        for batch_start in range(0, len(records), row_batch_size):
            batch_records = records[batch_start : batch_start + row_batch_size]
            batch_size = len(batch_records)
            batch_token_chunks = []
            source_paths = ["current_image_paths"] * batch_size

            if args.current_token_mode != "none":
                flat_current_frames = []
                for record in batch_records:
                    flat_current_frames.extend(load_current_view_frames(record, args.num_views))
                if args.current_token_mode == "pooled":
                    current_tokens = encoder.encode_many(flat_current_frames)
                    current_tokens = current_tokens.reshape(batch_size, args.num_views, encoder.dim)
                else:
                    current_tokens = encoder.encode_many_patch_tokens(flat_current_frames)
                    if current_tokens.shape[1] != current_tokens_per_view:
                        raise ValueError(
                            f"Current patch token count changed from {current_tokens_per_view} "
                            f"to {current_tokens.shape[1]}."
                        )
                    current_tokens = current_tokens.reshape(
                        batch_size,
                        args.num_views * current_tokens_per_view,
                        encoder.dim,
                    )
                batch_token_chunks.append(current_tokens)

            if args.residual_token_mode == "pooled":
                flat_residual_frames = []
                source_paths = []
                for record in batch_records:
                    view_frames = load_gt_view_frames(
                        record,
                        args.num_frames,
                        exclude_current=args.exclude_current_from_gt_residual,
                    )
                    for view_idx in range(args.num_views):
                        if len(view_frames[view_idx]) != args.num_frames:
                            raise ValueError(
                                f"Expected {args.num_frames} frames for view {view_idx}, "
                                f"got {len(view_frames[view_idx])}"
                            )
                        for frame in view_frames[view_idx]:
                            flat_residual_frames.append(frame)
                    source_paths.append("gt_residual_video_image_paths")
                residual_tokens = encoder.encode_many(flat_residual_frames)
                residual_tokens = residual_tokens.reshape(batch_size, num_residual_tokens, encoder.dim)
                batch_token_chunks.append(residual_tokens)

            batch_tokens = np.concatenate(batch_token_chunks, axis=1).astype(np_dtype)
            if batch_tokens.shape != (batch_size, num_tokens, encoder.dim):
                raise ValueError(
                    f"Encoded batch shape {batch_tokens.shape}, expected {(batch_size, num_tokens, encoder.dim)}"
                )
            latents[batch_start : batch_start + batch_size] = batch_tokens
            for record, source_path in zip(batch_records, source_paths):
                encoded_rows.append(
                    {
                        "row_idx": int(record["row_idx"]),
                        "sample_id": record.get("sample_id", ""),
                        "source": source_path,
                    }
                )
            while len(encoded_rows) >= next_report:
                print(f"encoded_rows={next_report}/{len(records)}", flush=True)
                next_report += 100
    else:
        for local_i, record in enumerate(records):
            current_frames = load_current_view_frames(record, args.num_views) if args.current_token_mode != "none" else []
            view_frames = None
            source_path = None
            if args.residual_token_mode == "none":
                source_path = "current_image_paths"
            elif args.source == "gt":
                view_frames = load_gt_view_frames(
                    record,
                    args.num_frames,
                    exclude_current=args.exclude_current_from_gt_residual,
                )
                source_path = "gt_residual_video_image_paths"
            elif args.source == "wan_mp4":
                video_path = wan_map.get(action_key(record))
                if video_path is None:
                    missing_rows.append(int(record["row_idx"]))
                    if args.allow_missing:
                        latents[local_i] = 0
                        continue
                    raise FileNotFoundError(f"Missing Wan mp4 for row_idx={record['row_idx']} key={action_key(record)}")
                view_frames = load_generated_view_frames(video_path, args.num_frames, args.num_views, args.view_width)
                source_path = video_path.as_posix()
            else:
                video_path = generated_video_for_row(record, args.generated_dir, review_map)
                if video_path is None:
                    missing_rows.append(int(record["row_idx"]))
                    if args.allow_missing:
                        latents[local_i] = 0
                        continue
                    preview = f"row_idx={record['row_idx']} key={action_key(record)}"
                    raise FileNotFoundError(f"Missing generated video for {preview}")
                view_frames = load_generated_view_frames(video_path, args.num_frames, args.num_views, args.view_width)
                source_path = video_path.as_posix()

            token_chunks = []
            if args.current_token_mode == "pooled":
                token_chunks.append(encoder.encode_many(current_frames))
            elif args.current_token_mode == "patch":
                current_tokens = encoder.encode_many_patch_tokens(current_frames)
                if current_tokens.shape[1] != current_tokens_per_view:
                    raise ValueError(
                        f"Current patch token count changed from {current_tokens_per_view} to {current_tokens.shape[1]}."
                    )
                token_chunks.append(current_tokens.reshape(args.num_views * current_tokens_per_view, encoder.dim))

            if args.residual_token_mode == "pooled":
                flat_frames = []
                for view_idx in range(args.num_views):
                    if len(view_frames[view_idx]) != args.num_frames:
                        raise ValueError(
                            f"Expected {args.num_frames} frames for view {view_idx}, got {len(view_frames[view_idx])}"
                        )
                    for frame in view_frames[view_idx]:
                        flat_frames.append(frame)
                token_chunks.append(encoder.encode_many(flat_frames))

            row_tokens = np.concatenate(token_chunks, axis=0).astype(np_dtype)
            if row_tokens.shape != (num_tokens, encoder.dim):
                raise ValueError(f"Encoded row shape {row_tokens.shape}, expected {(num_tokens, encoder.dim)}")
            latents[local_i] = row_tokens
            encoded_rows.append(
                {
                    "row_idx": int(record["row_idx"]),
                    "sample_id": record.get("sample_id", ""),
                    "source": source_path,
                }
            )
            if (local_i + 1) % 100 == 0:
                print(f"encoded_rows={local_i + 1}/{len(records)}", flush=True)

    latents.flush()
    write_ids(
        out_dir,
        args.num_views,
        args.num_frames,
        view_names,
        current_token_mode=args.current_token_mode,
        residual_token_mode=args.residual_token_mode,
        current_tokens_per_view=current_tokens_per_view,
    )

    summary = {
        "action_dir": action_dir.as_posix(),
        "sample_index": sample_index.as_posix(),
        "out_dir": out_dir.as_posix(),
        "source": args.source,
        "generated_dir": args.generated_dir.as_posix() if args.generated_dir else None,
        "review_dir": args.review_dir.as_posix() if args.review_dir else None,
        "wan_dataset_root": args.wan_dataset_root.as_posix() if args.wan_dataset_root else None,
        "encoder": args.encoder,
        "dinov2_model": args.dinov2_model if args.encoder == "dinov2" else None,
        "dinov2_local_files_only": bool(args.dinov2_local_files_only) if args.encoder == "dinov2" else None,
        "latent_dim": int(encoder.dim),
        "dtype": args.dtype,
        "num_rows": len(records),
        "row_batch_size": int(row_batch_size),
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "action_rows": action_rows,
        "row_aligned_full_cache": bool(is_full_row_aligned),
        "num_encoded_rows": len(encoded_rows),
        "num_missing_rows": len(missing_rows),
        "missing_rows_preview": missing_rows[:20],
        "num_views": args.num_views,
        "num_frames": args.num_frames,
        "include_current_frames": bool(args.current_token_mode != "none"),
        "current_token_mode": args.current_token_mode,
        "residual_token_mode": args.residual_token_mode,
        "exclude_current_from_gt_residual": bool(args.exclude_current_from_gt_residual),
        "current_tokens_per_view": int(current_tokens_per_view),
        "num_current_tokens": int(num_current_tokens),
        "num_residual_tokens": int(num_residual_tokens),
        "num_tokens": num_tokens,
        "view_names": view_names,
        "files": {
            "video_latents": (out_dir / "video_latents.npy").as_posix(),
            "row_idx": (out_dir / "row_idx.npy").as_posix() if (out_dir / "row_idx.npy").exists() else None,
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
