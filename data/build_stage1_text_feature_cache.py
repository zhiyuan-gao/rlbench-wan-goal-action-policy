#!/usr/bin/env python3

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read_records(path, max_samples=None):
    records = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
            if max_samples is not None and len(records) >= max_samples:
                break
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def unique_texts_and_indices(records):
    text_to_idx = {}
    texts = []
    max_row = -1
    for record in records:
        max_row = max(max_row, int(record["row_idx"]))
    text_indices = np.full((max_row + 1,), -1, dtype=np.int64)

    for record in records:
        row_idx = int(record["row_idx"])
        text = record.get("task_embedding_text", "").strip()
        if not text:
            text = record.get("task_instruction", "").strip()
        if not text:
            text = record.get("description", "").strip()
        if not text:
            text = record.get("task", "")
        if text not in text_to_idx:
            text_to_idx[text] = len(texts)
            texts.append(text)
        text_indices[row_idx] = text_to_idx[text]

    missing = np.flatnonzero(text_indices < 0)
    if len(missing):
        preview = ", ".join(str(int(x)) for x in missing[:10])
        raise ValueError(f"sample_index rows are not contiguous; missing text rows: {preview}")
    return texts, text_indices


def stable_seed(text, seed):
    digest = hashlib.sha256(f"{seed}:{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def write_dummy_text_features(texts, out_path, dim, dtype, seed):
    memmap = np.lib.format.open_memmap(
        out_path,
        mode="w+",
        dtype=dtype,
        shape=(len(texts), dim),
    )
    for i, text in enumerate(texts):
        rng = np.random.default_rng(stable_seed(text, seed))
        vec = rng.standard_normal(dim).astype(np.float32)
        vec /= max(float(np.linalg.norm(vec)), 1e-12)
        memmap[i] = vec.astype(dtype)
    memmap.flush()
    return int(dim)


def load_open_clip(model_name, pretrained, device):
    import open_clip
    import torch

    model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)
    model = model.to(device)
    model.eval()
    return model, tokenizer, torch


def write_open_clip_text_features(texts, out_path, model_name, pretrained, device, batch_size, dtype):
    model, tokenizer, torch = load_open_clip(model_name, pretrained, device)
    memmap = None
    feature_dim = None
    np_dtype = np.float16 if dtype == "float16" else np.float32
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            tokens = tokenizer(batch).to(device)
            feats = model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            feats_np = feats.detach().cpu().numpy().astype(np_dtype)
            if memmap is None:
                feature_dim = int(feats_np.shape[-1])
                memmap = np.lib.format.open_memmap(
                    out_path,
                    mode="w+",
                    dtype=np_dtype,
                    shape=(len(texts), feature_dim),
                )
            memmap[start : start + len(batch)] = feats_np
    if memmap is None:
        raise ValueError("No texts to encode")
    memmap.flush()
    return int(feature_dim)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-index", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="openai")
    parser.add_argument("--text-batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--dummy-dim",
        type=int,
        default=0,
        help="If >0, write deterministic fake text features with this dimension instead of loading OpenCLIP.",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    records = read_records(args.sample_index, args.max_samples)
    texts, text_indices = unique_texts_and_indices(records)

    np.save(out_dir / "text_indices.npy", text_indices)
    with (out_dir / "texts.jsonl").open("w", encoding="utf-8") as f:
        for idx, text in enumerate(texts):
            f.write(json.dumps({"text_idx": idx, "text": text}, ensure_ascii=True) + "\n")

    np_dtype = np.float16 if args.dtype == "float16" else np.float32
    if args.dummy_dim > 0:
        text_dim = write_dummy_text_features(
            texts,
            out_dir / "text_features.npy",
            args.dummy_dim,
            np_dtype,
            args.seed,
        )
        encoder = "dummy_deterministic"
        device = "none"
    else:
        import torch

        device = args.device
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        text_dim = write_open_clip_text_features(
            texts,
            out_dir / "text_features.npy",
            args.model,
            args.pretrained,
            device,
            args.text_batch_size,
            args.dtype,
        )
        encoder = "open_clip"

    summary = {
        "sample_index": str(Path(args.sample_index).resolve()),
        "out_dir": str(out_dir),
        "num_records": len(records),
        "num_rows": int(text_indices.shape[0]),
        "num_unique_texts": len(texts),
        "text_indices_shape": list(text_indices.shape),
        "text_features_shape": [len(texts), int(text_dim)],
        "text_feature_path": str(out_dir / "text_features.npy"),
        "text_indices_path": str(out_dir / "text_indices.npy"),
        "texts_path": str(out_dir / "texts.jsonl"),
        "encoder": encoder,
        "model": args.model if encoder == "open_clip" else None,
        "pretrained": args.pretrained if encoder == "open_clip" else None,
        "device": device,
        "dtype": args.dtype,
        "dummy_dim": args.dummy_dim,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
