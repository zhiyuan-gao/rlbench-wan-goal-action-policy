#!/usr/bin/env python3

import argparse
import json
import re
from pathlib import Path

import numpy as np


def find_action_file(action_dir, action_horizon=None, execute_horizon=None):
    action_dir = Path(action_dir)
    files = sorted(action_dir.glob("stage1_actions_h*_exec*.npz"))
    if not files:
        raise FileNotFoundError(f"No stage1_actions_h*_exec*.npz in {action_dir}")
    if action_horizon is None and execute_horizon is None:
        return files[0]
    for path in files:
        match = re.search(r"stage1_actions_h(\d+)_exec(\d+)\.npz$", path.name)
        if not match:
            continue
        h_a, h_e = int(match.group(1)), int(match.group(2))
        if action_horizon is not None and h_a != int(action_horizon):
            continue
        if execute_horizon is not None and h_e != int(execute_horizon):
            continue
        return path
    raise FileNotFoundError(f"No action cache matching H_a={action_horizon}, H_e={execute_horizon} in {action_dir}")


def read_action_summary(action_dir):
    path = Path(action_dir) / "summary.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def make_latents(num_rows, num_tokens, latent_dim, dtype, seed, out_path):
    shape = (num_rows, latent_dim) if num_tokens == 1 else (num_rows, num_tokens, latent_dim)
    memmap = np.lib.format.open_memmap(out_path, mode="w+", dtype=dtype, shape=shape)
    rng = np.random.default_rng(seed)
    batch_size = 4096
    for start in range(0, num_rows, batch_size):
        end = min(start + batch_size, num_rows)
        if num_tokens == 1:
            values = rng.standard_normal((end - start, latent_dim)).astype(np.float32)
            values /= np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)
        else:
            values = rng.standard_normal((end - start, num_tokens, latent_dim)).astype(np.float32)
            values /= np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)
        memmap[start:end] = values.astype(dtype)
    memmap.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--action-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--num-tokens", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--action-horizon", type=int, default=None)
    parser.add_argument("--execute-horizon", type=int, default=None)
    args = parser.parse_args()

    if args.latent_dim <= 0:
        raise ValueError("--latent-dim must be positive")
    if args.num_tokens <= 0:
        raise ValueError("--num-tokens must be positive")

    action_file = find_action_file(args.action_dir, args.action_horizon, args.execute_horizon)
    action_npz = np.load(action_file, mmap_mode="r")
    action_key = "action" if "action" in action_npz else "action_7d"
    action_rows = int(action_npz[action_key].shape[0])
    num_rows = action_rows if args.max_rows is None else min(action_rows, int(args.max_rows))
    dtype = np.float16 if args.dtype == "float16" else np.float32

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    make_latents(num_rows, args.num_tokens, args.latent_dim, dtype, args.seed, out_dir / "video_latents.npy")

    if num_rows != action_rows:
        np.save(out_dir / "row_idx.npy", np.arange(num_rows, dtype=np.int64))

    type_ids = np.full((args.num_tokens,), 2, dtype=np.int64)
    view_ids = np.full((args.num_tokens,), 3, dtype=np.int64)
    if args.num_tokens == 1:
        time_ids = np.asarray([15], dtype=np.int64)
    else:
        time_ids = np.rint(np.linspace(0, 15, args.num_tokens)).astype(np.int64)
    np.save(out_dir / "video_latent_type_ids.npy", type_ids)
    np.save(out_dir / "video_latent_view_ids.npy", view_ids)
    np.save(out_dir / "video_latent_time_ids.npy", time_ids)

    action_summary = read_action_summary(args.action_dir)
    summary = {
        "kind": "dummy_video_latents_for_pipeline_smoke_test",
        "action_dir": str(Path(args.action_dir).resolve()),
        "action_file": str(action_file.resolve()),
        "action_rows": action_rows,
        "num_rows": num_rows,
        "num_tokens": args.num_tokens,
        "latent_dim": args.latent_dim,
        "dtype": args.dtype,
        "seed": args.seed,
        "row_aligned": bool(num_rows == action_rows),
        "video_horizon_from_action_cache": action_summary.get("video_horizon"),
        "files": {
            "video_latents": str(out_dir / "video_latents.npy"),
            "row_idx": str(out_dir / "row_idx.npy") if num_rows != action_rows else None,
            "video_latent_type_ids": str(out_dir / "video_latent_type_ids.npy"),
            "video_latent_view_ids": str(out_dir / "video_latent_view_ids.npy"),
            "video_latent_time_ids": str(out_dir / "video_latent_time_ids.npy"),
        },
        "note": "Use this only to validate dataloading/training code. Replace with real video-model latents for experiments.",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
