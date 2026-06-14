#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


DEFAULT_ACTION_DIR = Path(
    "/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260602/"
    "selected10_wallwm_adaptive_h3/action_cache_adaptive_absolute_rpy7_h3"
)
DEFAULT_BASE_MODEL = Path(
    "/raid/home/than/zhiyuan/finetrainers/pretrained_models/"
    "Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers"
)
DEFAULT_LORA_DIR = Path("/raid/home/than/zhiyuan/corl2026/Rlbench_contact_LoRA")
DEFAULT_OUT_DIR = Path(
    "/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260602/"
    "selected10_wallwm_adaptive_h3/wan_raw_hidden_smoke"
)
VIEW_NAMES = ("front", "left_shoulder", "right_shoulder")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Smoke-test extraction of raw Wan transformer hidden tokens for one "
            "RLBench hstack three-view first/last-frame sample."
        )
    )
    parser.add_argument("--action-dir", type=Path, default=DEFAULT_ACTION_DIR)
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--lora-dir", type=Path, default=DEFAULT_LORA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--block-index", type=int, default=20)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--view-width", type=int, default=256)
    parser.add_argument("--num-views", type=int, default=3)
    parser.add_argument("--num-frames", type=int, default=21)
    parser.add_argument("--num-inference-steps", type=int, default=1)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device-map", type=str, default="balanced")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--save-dtype", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--prompt-field", choices=("description", "task_embedding_text", "task_instruction"), default="description")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_jsonl_row(path: Path, row_index: int) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            record = json.loads(line)
            if int(record.get("row_idx", line_idx)) == int(row_index):
                return record
    raise ValueError(f"Could not find row_idx={row_index} in {path}")


def load_hstack(paths: list[str], height: int, view_width: int, num_views: int) -> Image.Image:
    if len(paths) < num_views:
        raise ValueError(f"Need {num_views} image paths, got {len(paths)}")
    canvas = Image.new("RGB", (view_width * num_views, height))
    for view_idx, path in enumerate(paths[:num_views]):
        image = Image.open(path).convert("RGB").resize((view_width, height), Image.BICUBIC)
        canvas.paste(image, (view_idx * view_width, 0))
    return canvas


def torch_dtype(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    raise ValueError(name)


def file_size(path: Path) -> dict[str, float | int]:
    size = path.stat().st_size
    return {
        "bytes": int(size),
        "mib": float(size / 1024**2),
        "gib": float(size / 1024**3),
    }


def main() -> None:
    args = parse_args()
    sample_index = args.action_dir / "sample_index.jsonl"
    if not sample_index.exists():
        raise FileNotFoundError(sample_index)
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{args.out_dir} is non-empty; pass --overwrite")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    record = read_jsonl_row(sample_index, args.row)
    prompt = str(record.get(args.prompt_field) or record.get("description") or record.get("task_embedding_text") or "")
    first_image = load_hstack(record["current_image_paths"], args.height, args.view_width, args.num_views)
    last_image = load_hstack(record["subgoal_image_paths"], args.height, args.view_width, args.num_views)
    first_image.save(args.out_dir / "input_first_hstack.png")
    last_image.save(args.out_dir / "input_last_hstack.png")

    from diffusers import WanImageToVideoPipeline

    dtype = torch_dtype(args.dtype)
    print(
        json.dumps(
            {
                "event": "load_pipeline_start",
                "base_model": args.base_model.as_posix(),
                "lora_dir": args.lora_dir.as_posix(),
                "dtype": str(dtype),
                "device_map": args.device_map,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    load_start = time.perf_counter()
    pipe = WanImageToVideoPipeline.from_pretrained(
        args.base_model.as_posix(),
        torch_dtype=dtype,
        device_map=args.device_map,
    )
    pipe.load_lora_weights(args.lora_dir.as_posix(), weight_name="pytorch_lora_weights.safetensors")
    pipe.set_progress_bar_config(disable=False)
    load_seconds = time.perf_counter() - load_start

    block = pipe.transformer.blocks[int(args.block_index)]
    captures: list[dict[str, Any]] = []

    def hook_fn(_module, _inputs, output):
        tensor = output[0] if isinstance(output, tuple) else output
        if len(captures) > 0:
            return
        saved = tensor.detach().to(torch.float16 if args.save_dtype == "fp16" else torch.float32).cpu()
        captures.append(
            {
                "tensor": saved,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "device": str(tensor.device),
            }
        )

    handle = block.register_forward_hook(hook_fn)
    infer_start = time.perf_counter()
    generator_device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=generator_device).manual_seed(int(args.seed) + int(record.get("row_idx", 0)))
    try:
        with torch.no_grad():
            _ = pipe(
                image=first_image,
                last_image=last_image,
                prompt=prompt,
                height=args.height,
                width=args.view_width * args.num_views,
                num_frames=args.num_frames,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                generator=generator,
                output_type="latent",
                return_dict=True,
                attention_kwargs={"scale": float(args.lora_scale)},
            )
    finally:
        handle.remove()
    infer_seconds = time.perf_counter() - infer_start

    if not captures:
        raise RuntimeError(f"No hidden states were captured from block {args.block_index}")
    captured = captures[0]
    tensor = captured.pop("tensor")
    if tensor.ndim != 3:
        raise ValueError(f"Expected captured hidden states [B,L,D], got {tuple(tensor.shape)}")
    tokens = tensor[0].numpy()
    output_npy = args.out_dir / f"row{int(record.get('row_idx', args.row)):06d}_block{args.block_index:02d}_raw_tokens_{args.save_dtype}.npy"
    np.save(output_npy, tokens)

    patch_size = list(pipe.transformer.config.patch_size)
    latent_channels = int(pipe.transformer.config.out_channels)
    # Wan VAE temporal compression maps 21 RGB frames to 6 latent frames for this model.
    # The exact latent tensor shape is recoverable from the token count and patch geometry.
    seq_len = int(tokens.shape[0])
    latent_height_patched = args.height // 8 // patch_size[1]
    latent_width_patched = (args.view_width * args.num_views) // 8 // patch_size[2]
    inferred_latent_frames = seq_len // max(latent_height_patched * latent_width_patched, 1)
    metadata = {
        "row_idx": int(record.get("row_idx", args.row)),
        "sample_id": record.get("sample_id"),
        "task": record.get("task"),
        "variation": record.get("variation"),
        "episode": record.get("episode"),
        "segment_idx": record.get("segment_idx"),
        "prompt_field": args.prompt_field,
        "prompt": prompt,
        "view_names": list(VIEW_NAMES[: args.num_views]),
        "image_mode": "hstack_three_views",
        "width": int(args.view_width * args.num_views),
        "height": int(args.height),
        "num_frames_rgb": int(args.num_frames),
        "num_inference_steps": int(args.num_inference_steps),
        "guidance_scale": float(args.guidance_scale),
        "lora_scale": float(args.lora_scale),
        "seed": int(args.seed),
        "block_index": int(args.block_index),
        "captured_block_output": captured,
        "saved_tokens_shape": list(tokens.shape),
        "saved_tokens_dtype": str(tokens.dtype),
        "saved_tokens_file": output_npy.as_posix(),
        "saved_tokens_file_size": file_size(output_npy),
        "patch_size": patch_size,
        "transformer_inner_dim": int(pipe.transformer.config.num_attention_heads * pipe.transformer.config.attention_head_dim),
        "transformer_out_channels": latent_channels,
        "inferred_token_grid": {
            "latent_frames": int(inferred_latent_frames),
            "latent_patch_height": int(latent_height_patched),
            "latent_patch_width": int(latent_width_patched),
            "tokens": int(inferred_latent_frames * latent_height_patched * latent_width_patched),
        },
        "timing_seconds": {
            "load_pipeline": float(load_seconds),
            "inference": float(infer_seconds),
        },
    }
    metadata_path = args.out_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
