#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


TOKEN_METADATA_FILES = (
    "video_latent_type_ids.npy",
    "video_latent_view_ids.npy",
    "video_latent_time_ids.npy",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge multiple row-subset Wan latent caches into one row-indexed cache."
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, action="append", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    cache_dirs = [path.resolve() for path in args.cache_dir]
    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"{out_dir} exists and is non-empty; pass --overwrite")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = [read_json(path / "summary.json") for path in cache_dirs]
    first_latents = np.load(cache_dirs[0] / "video_latents.npy", mmap_mode="r")
    dtype = first_latents.dtype
    token_shape = tuple(int(x) for x in first_latents.shape[1:])

    for cache_dir in cache_dirs:
        latent_path = cache_dir / "video_latents.npy"
        row_idx_path = cache_dir / "row_idx.npy"
        if not latent_path.exists():
            raise FileNotFoundError(latent_path)
        if not row_idx_path.exists():
            raise FileNotFoundError(row_idx_path)
        latents = np.load(latent_path, mmap_mode="r")
        if latents.dtype != dtype:
            raise ValueError(f"{latent_path}: dtype {latents.dtype} != {dtype}")
        if tuple(int(x) for x in latents.shape[1:]) != token_shape:
            raise ValueError(f"{latent_path}: token shape {latents.shape[1:]} != {token_shape}")
        row_idx = np.load(row_idx_path)
        if len(row_idx) != len(latents):
            raise ValueError(f"{cache_dir}: row_idx length {len(row_idx)} != latent rows {len(latents)}")

    for name in TOKEN_METADATA_FILES:
        first = np.load(cache_dirs[0] / name)
        for cache_dir in cache_dirs[1:]:
            other = np.load(cache_dir / name)
            if not np.array_equal(first, other):
                raise ValueError(f"Token metadata mismatch for {name}: {cache_dir}")
        np.save(out_dir / name, first)

    first_schema_path = cache_dirs[0] / "token_schema.json"
    if first_schema_path.exists():
        first_schema = read_json(first_schema_path)
        for cache_dir in cache_dirs[1:]:
            schema_path = cache_dir / "token_schema.json"
            if not schema_path.exists():
                raise FileNotFoundError(schema_path)
            if read_json(schema_path) != first_schema:
                raise ValueError(f"token_schema.json mismatch: {schema_path}")
        shutil.copyfile(first_schema_path, out_dir / "token_schema.json")

    entries: list[tuple[int, int, Path]] = []
    seen: set[int] = set()
    for cache_dir in cache_dirs:
        row_idx = np.load(cache_dir / "row_idx.npy")
        for local_idx, row in enumerate(row_idx.tolist()):
            row = int(row)
            if row in seen:
                raise ValueError(f"Duplicate row_idx={row}")
            seen.add(row)
            entries.append((row, int(local_idx), cache_dir))
    entries.sort(key=lambda item: item[0])

    merged = np.lib.format.open_memmap(
        out_dir / "video_latents.npy",
        mode="w+",
        dtype=dtype,
        shape=(len(entries), token_shape[0], token_shape[1]),
    )
    merged_row_idx = np.asarray([row for row, _, _ in entries], dtype=np.int64)
    np.save(out_dir / "row_idx.npy", merged_row_idx)

    open_cache = {}
    for dst_idx, (_row, src_local_idx, cache_dir) in enumerate(entries):
        if cache_dir not in open_cache:
            open_cache[cache_dir] = np.load(cache_dir / "video_latents.npy", mmap_mode="r")
        merged[dst_idx] = open_cache[cache_dir][src_local_idx]
    merged.flush()

    selected_by_row = {}
    encoded_by_row = {}
    for cache_dir in cache_dirs:
        for row in read_jsonl(cache_dir / "selected_rows.jsonl"):
            selected_by_row[int(row["row_idx"])] = row
        for row in read_jsonl(cache_dir / "encoded_rows.jsonl"):
            encoded_by_row[int(row["row_idx"])] = row

    selected_rows = []
    encoded_rows = []
    row_to_local = {int(row): int(i) for i, row in enumerate(merged_row_idx.tolist())}
    for row_idx in merged_row_idx.tolist():
        row_idx = int(row_idx)
        selected = dict(selected_by_row.get(row_idx, {"row_idx": row_idx}))
        selected["local_idx"] = row_to_local[row_idx]
        selected_rows.append(selected)
        if row_idx in encoded_by_row:
            encoded = dict(encoded_by_row[row_idx])
            encoded["local_idx"] = row_to_local[row_idx]
            encoded_rows.append(encoded)
    write_jsonl(out_dir / "selected_rows.jsonl", selected_rows)
    write_jsonl(out_dir / "encoded_rows.jsonl", encoded_rows)

    summary = {
        "out_dir": str(out_dir),
        "merged_from": [str(path) for path in cache_dirs],
        "source_summaries": summaries,
        "num_selected_rows": int(len(entries)),
        "num_encoded_rows": int(len(encoded_rows)),
        "row_idx_min": int(merged_row_idx.min()),
        "row_idx_max": int(merged_row_idx.max()),
        "latent_shape": [int(len(entries)), int(token_shape[0]), int(token_shape[1])],
        "num_tokens": int(token_shape[0]),
        "latent_dim": int(token_shape[1]),
        "dtype": "float16" if dtype == np.dtype(np.float16) else str(dtype),
        "row_aligned_full_cache": False,
        "files": {
            "video_latents": str(out_dir / "video_latents.npy"),
            "row_idx": str(out_dir / "row_idx.npy"),
            "encoded_rows": str(out_dir / "encoded_rows.jsonl"),
            "selected_rows": str(out_dir / "selected_rows.jsonl"),
            "video_latent_type_ids": str(out_dir / "video_latent_type_ids.npy"),
            "video_latent_view_ids": str(out_dir / "video_latent_view_ids.npy"),
            "video_latent_time_ids": str(out_dir / "video_latent_time_ids.npy"),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
