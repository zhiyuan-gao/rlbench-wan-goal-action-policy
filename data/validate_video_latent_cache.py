#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import numpy as np


def find_action_file(action_dir):
    files = sorted(Path(action_dir).glob("stage1_actions_h*_exec*.npz"))
    if not files:
        raise FileNotFoundError(f"No stage1 action npz found in {action_dir}")
    return files[0]


def validate_id_file(path, num_rows, num_tokens):
    if not path.exists():
        return {"present": False}
    ids = np.load(path, mmap_mode="r")
    if ids.ndim == 1:
        if ids.shape[0] != num_tokens:
            raise ValueError(f"{path} shape {ids.shape} does not match token count {num_tokens}")
    elif ids.ndim == 2:
        if ids.shape != (num_rows, num_tokens):
            raise ValueError(f"{path} shape {ids.shape} must be {(num_rows, num_tokens)}")
    else:
        raise ValueError(f"{path} must have shape [L] or [N,L], got {ids.shape}")
    return {
        "present": True,
        "shape": list(ids.shape),
        "dtype": str(ids.dtype),
        "min": int(np.asarray(ids).min()),
        "max": int(np.asarray(ids).max()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent-dir", required=True)
    parser.add_argument("--action-dir", required=True)
    args = parser.parse_args()

    latent_dir = Path(args.latent_dir).resolve()
    latent_path = latent_dir / "video_latents.npy"
    if not latent_path.exists():
        raise FileNotFoundError(latent_path)

    action_file = find_action_file(args.action_dir)
    action_npz = np.load(action_file)
    action_key = "action" if "action" in action_npz else "action_7d"
    action_rows = int(action_npz[action_key].shape[0])

    latents = np.load(latent_path, mmap_mode="r")
    if latents.ndim == 2:
        num_rows, latent_dim = int(latents.shape[0]), int(latents.shape[1])
        num_tokens = 1
    elif latents.ndim == 3:
        num_rows, num_tokens, latent_dim = map(int, latents.shape)
    else:
        raise ValueError(f"{latent_path} must have shape [N,D] or [N,L,D], got {latents.shape}")

    row_idx_path = latent_dir / "row_idx.npy"
    row_idx_info = {"present": False}
    if row_idx_path.exists():
        row_idx = np.load(row_idx_path)
        if row_idx.ndim != 1 or len(row_idx) != num_rows:
            raise ValueError(f"{row_idx_path} must have shape [{num_rows}], got {row_idx.shape}")
        if row_idx.min() < 0 or row_idx.max() >= action_rows:
            raise ValueError(f"{row_idx_path} contains row ids outside [0, {action_rows})")
        unique_rows = int(len(np.unique(row_idx)))
        if unique_rows != num_rows:
            raise ValueError(f"{row_idx_path} contains duplicate rows: unique={unique_rows}, rows={num_rows}")
        row_idx_info = {
            "present": True,
            "shape": list(row_idx.shape),
            "min": int(row_idx.min()),
            "max": int(row_idx.max()),
            "coverage": float(num_rows / action_rows),
        }
    elif num_rows != action_rows:
        raise ValueError(
            f"{latent_path} has {num_rows} rows but action cache has {action_rows}; "
            "add row_idx.npy for subset/reordered latents."
        )

    summary = {
        "latent_dir": str(latent_dir),
        "action_file": str(action_file.resolve()),
        "action_rows": action_rows,
        "video_latents": {
            "shape": list(latents.shape),
            "dtype": str(latents.dtype),
            "num_rows": num_rows,
            "num_tokens": num_tokens,
            "latent_dim": latent_dim,
        },
        "row_idx": row_idx_info,
        "metadata": {
            "video_latent_type_ids": validate_id_file(latent_dir / "video_latent_type_ids.npy", num_rows, num_tokens),
            "video_latent_view_ids": validate_id_file(latent_dir / "video_latent_view_ids.npy", num_rows, num_tokens),
            "video_latent_time_ids": validate_id_file(latent_dir / "video_latent_time_ids.npy", num_rows, num_tokens),
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
