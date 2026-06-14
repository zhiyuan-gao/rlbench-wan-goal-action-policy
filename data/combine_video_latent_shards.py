#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--shard-dir", type=Path, action="append", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    shard_dirs = [path.resolve() for path in args.shard_dir]
    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"{out_dir} exists and is non-empty; pass --overwrite")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = [read_json(path / "summary.json") for path in shard_dirs]
    action_rows = int(summaries[0]["action_rows"])
    num_tokens = int(summaries[0]["num_tokens"])
    latent_dim = int(summaries[0]["latent_dim"])
    dtype = np.float16 if summaries[0].get("dtype") == "float16" else np.float32

    for summary in summaries[1:]:
        for key, expected in (
            ("action_rows", action_rows),
            ("num_tokens", num_tokens),
            ("latent_dim", latent_dim),
        ):
            if int(summary[key]) != int(expected):
                raise ValueError(f"Shard summary mismatch for {key}: {summary[key]} != {expected}")
        if summary.get("dtype") != summaries[0].get("dtype"):
            raise ValueError(f"Shard dtype mismatch: {summary.get('dtype')} != {summaries[0].get('dtype')}")

    for name in ("video_latent_type_ids.npy", "video_latent_view_ids.npy", "video_latent_time_ids.npy"):
        first = np.load(shard_dirs[0] / name)
        for shard_dir in shard_dirs[1:]:
            other = np.load(shard_dir / name)
            if not np.array_equal(first, other):
                raise ValueError(f"Shard token metadata mismatch for {name}")
        np.save(out_dir / name, first)

    schema_path = shard_dirs[0] / "token_schema.json"
    if schema_path.exists():
        first_schema = read_json(schema_path)
        for shard_dir in shard_dirs[1:]:
            other_schema_path = shard_dir / "token_schema.json"
            if not other_schema_path.exists():
                raise FileNotFoundError(other_schema_path)
            other_schema = read_json(other_schema_path)
            if other_schema != first_schema:
                raise ValueError(f"Shard token schema mismatch: {other_schema_path}")
        shutil.copyfile(schema_path, out_dir / "token_schema.json")

    latents = np.lib.format.open_memmap(
        out_dir / "video_latents.npy",
        mode="w+",
        dtype=dtype,
        shape=(action_rows, num_tokens, latent_dim),
    )
    filled = np.zeros((action_rows,), dtype=np.bool_)
    encoded_rows = []
    for shard_dir in shard_dirs:
        shard_latents = np.load(shard_dir / "video_latents.npy", mmap_mode="r")
        row_idx_path = shard_dir / "row_idx.npy"
        if row_idx_path.exists():
            row_idx = np.load(row_idx_path)
        else:
            row_idx = np.arange(shard_latents.shape[0], dtype=np.int64)
        if shard_latents.shape[0] != row_idx.shape[0]:
            raise ValueError(f"{shard_dir}: latent rows and row_idx length differ")
        if np.any(filled[row_idx]):
            repeated = row_idx[filled[row_idx]][:10].astype(int).tolist()
            raise ValueError(f"Repeated row_idx across shards: {repeated}")
        latents[row_idx] = shard_latents
        filled[row_idx] = True
        encoded_path = shard_dir / "encoded_rows.jsonl"
        if encoded_path.exists():
            with encoded_path.open("r", encoding="utf-8") as f:
                encoded_rows.extend(json.loads(line) for line in f if line.strip())
    latents.flush()

    missing = np.flatnonzero(~filled)
    if len(missing):
        preview = ", ".join(str(int(x)) for x in missing[:20])
        raise RuntimeError(f"Combined latent cache is missing {len(missing)} rows; preview: {preview}")

    encoded_rows.sort(key=lambda row: int(row["row_idx"]))
    with (out_dir / "encoded_rows.jsonl").open("w", encoding="utf-8") as f:
        for row in encoded_rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    summary = dict(summaries[0])
    summary.update(
        {
            "out_dir": str(out_dir),
            "combined_from_shards": [str(path) for path in shard_dirs],
            "num_rows": int(action_rows),
            "num_encoded_rows": int(len(encoded_rows)),
            "row_aligned_full_cache": True,
            "files": {
                "video_latents": str(out_dir / "video_latents.npy"),
                "row_idx": None,
                "video_latent_type_ids": str(out_dir / "video_latent_type_ids.npy"),
                "video_latent_view_ids": str(out_dir / "video_latent_view_ids.npy"),
                "video_latent_time_ids": str(out_dir / "video_latent_time_ids.npy"),
            },
        }
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
