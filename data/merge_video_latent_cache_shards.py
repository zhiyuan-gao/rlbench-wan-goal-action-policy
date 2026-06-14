#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


ID_FILES = (
    "video_latent_type_ids.npy",
    "video_latent_view_ids.npy",
    "video_latent_time_ids.npy",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge sharded VIDEO_LATENT_DIR exports.")
    parser.add_argument("--shard-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def main() -> None:
    args = parse_args()
    shard_dirs = [p.resolve() for p in args.shard_dirs]
    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{out_dir} already exists and is non-empty. Pass --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    first = shard_dirs[0]
    first_latents = np.load(require_file(first / "video_latents.npy"), mmap_mode="r")
    if first_latents.ndim != 3:
        raise ValueError(f"Expected [N,L,D] latents, got {first_latents.shape}")
    token_count = int(first_latents.shape[1])
    latent_dim = int(first_latents.shape[2])
    dtype = first_latents.dtype

    id_arrays = {}
    for name in ID_FILES:
        arr = np.load(require_file(first / name))
        id_arrays[name] = arr

    rows = []
    total = 0
    for shard_dir in shard_dirs:
        lat = np.load(require_file(shard_dir / "video_latents.npy"), mmap_mode="r")
        if lat.ndim != 3 or lat.shape[1:] != (token_count, latent_dim):
            raise ValueError(f"{shard_dir}: shape {lat.shape} incompatible with (*,{token_count},{latent_dim})")
        if lat.dtype != dtype:
            raise ValueError(f"{shard_dir}: dtype {lat.dtype} != {dtype}")
        row_idx_path = require_file(shard_dir / "row_idx.npy")
        row_idx = np.load(row_idx_path)
        if row_idx.ndim != 1 or len(row_idx) != len(lat):
            raise ValueError(f"{row_idx_path} shape {row_idx.shape} incompatible with latents rows {len(lat)}")
        for name, ref in id_arrays.items():
            arr = np.load(require_file(shard_dir / name))
            if not np.array_equal(arr, ref):
                raise ValueError(f"{shard_dir}/{name} does not match first shard")
        rows.append((shard_dir, lat, row_idx))
        total += len(lat)

    merged_row_idx = np.concatenate([row_idx for _, _, row_idx in rows], axis=0)
    order = np.argsort(merged_row_idx, kind="stable")
    if len(np.unique(merged_row_idx)) != len(merged_row_idx):
        raise ValueError("Duplicate row_idx found across shards")

    out_latents = np.lib.format.open_memmap(
        out_dir / "video_latents.npy",
        mode="w+",
        dtype=dtype,
        shape=(total, token_count, latent_dim),
    )
    out_row_idx = merged_row_idx[order].astype(np.int64)

    # Build a compact index from global concat order -> (shard, local row), then write sorted by row_idx.
    concat_offsets = []
    start = 0
    for shard_i, (_, lat, _) in enumerate(rows):
        concat_offsets.append((start, start + len(lat), shard_i))
        start += len(lat)
    for out_i, concat_i in enumerate(order):
        for start, end, shard_i in concat_offsets:
            if start <= concat_i < end:
                local_i = concat_i - start
                out_latents[out_i] = rows[shard_i][1][local_i]
                break
        if (out_i + 1) % 5000 == 0:
            print(f"merged_rows={out_i + 1}/{total}", flush=True)
    out_latents.flush()
    np.save(out_dir / "row_idx.npy", out_row_idx)

    for name, arr in id_arrays.items():
        np.save(out_dir / name, arr)
    if (first / "token_schema.json").exists():
        shutil.copy2(first / "token_schema.json", out_dir / "token_schema.json")

    summaries = []
    for shard_dir, lat, row_idx in rows:
        summary_path = shard_dir / "summary.json"
        summaries.append(
            {
                "shard_dir": shard_dir.as_posix(),
                "rows": int(len(lat)),
                "row_min": int(row_idx.min()),
                "row_max": int(row_idx.max()),
                "summary": json.loads(summary_path.read_text()) if summary_path.exists() else None,
            }
        )
    summary = {
        "out_dir": out_dir.as_posix(),
        "num_shards": len(shard_dirs),
        "num_rows": int(total),
        "num_tokens": token_count,
        "latent_dim": latent_dim,
        "dtype": str(dtype),
        "row_min": int(out_row_idx.min()),
        "row_max": int(out_row_idx.max()),
        "files": {
            "video_latents": (out_dir / "video_latents.npy").as_posix(),
            "row_idx": (out_dir / "row_idx.npy").as_posix(),
            **{name: (out_dir / name).as_posix() for name in ID_FILES},
        },
        "shards": summaries,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
