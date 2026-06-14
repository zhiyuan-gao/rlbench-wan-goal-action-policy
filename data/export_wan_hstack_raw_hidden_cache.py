#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


DEFAULT_BASE_MODEL = Path(
    "/raid/home/than/zhiyuan/finetrainers/pretrained_models/"
    "Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers"
)
DEFAULT_LORA_DIR = Path("/raid/home/than/zhiyuan/corl2026/Rlbench_contact_LoRA")
VIEW_NAMES = ("front", "left_shoulder", "right_shoulder")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export raw Wan transformer hidden tokens for RLBench hstack three-view "
            "first/last-image samples."
        )
    )
    parser.add_argument("--action-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--lora-dir", type=Path, default=DEFAULT_LORA_DIR)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument(
        "--sample-kind",
        action="append",
        default=None,
        help="Sample kind to export. Repeat to include multiple kinds. Default: event_ordinary_frame.",
    )
    parser.add_argument("--max-rows", type=int, default=None)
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
    parser.add_argument(
        "--prompt-field",
        choices=("description", "task_embedding_text", "task_instruction"),
        default="description",
    )
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def torch_dtype(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    raise ValueError(name)


def numpy_dtype(name: str) -> np.dtype:
    if name == "fp16":
        return np.dtype(np.float16)
    if name == "fp32":
        return np.dtype(np.float32)
    raise ValueError(name)


def read_records(sample_index: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with sample_index.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"No records in {sample_index}")
    return records


def select_records(
    records: list[dict[str, Any]],
    task: str | None,
    sample_kinds: set[str],
    max_rows: int | None,
) -> list[dict[str, Any]]:
    selected = []
    for record in records:
        if task is not None and record.get("task") != task:
            continue
        if str(record.get("sample_kind", "")) not in sample_kinds:
            continue
        selected.append(record)
        if max_rows is not None and len(selected) >= max_rows:
            break
    if not selected:
        raise ValueError(f"No records selected for task={task!r}, sample_kinds={sorted(sample_kinds)}")
    return selected


def load_hstack(paths: list[str], height: int, view_width: int, num_views: int) -> Image.Image:
    if len(paths) < num_views:
        raise ValueError(f"Need {num_views} image paths, got {len(paths)}")
    canvas = Image.new("RGB", (view_width * num_views, height))
    for view_idx, path in enumerate(paths[:num_views]):
        image = Image.open(path).convert("RGB").resize((view_width, height), Image.BICUBIC)
        canvas.paste(image, (view_idx * view_width, 0))
    return canvas


def prompt_for(record: dict[str, Any], prompt_field: str) -> str:
    return str(
        record.get(prompt_field)
        or record.get("description")
        or record.get("task_embedding_text")
        or record.get("task_instruction")
        or ""
    )


def encoded_row_indices(path: Path) -> set[int]:
    if not path.exists():
        return set()
    done = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            done.add(int(row["local_idx"]))
    return done


def make_token_ids(
    latent_frames: int,
    patch_height: int,
    patch_width: int,
    num_views: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if patch_width % num_views != 0:
        raise ValueError(f"patch_width={patch_width} is not divisible by num_views={num_views}")
    view_patch_width = patch_width // num_views
    type_ids = np.full((latent_frames, patch_height, patch_width), 2, dtype=np.int64)
    time_ids = np.broadcast_to(
        np.arange(latent_frames, dtype=np.int64)[:, None, None],
        (latent_frames, patch_height, patch_width),
    ).copy()
    width_ids = np.arange(patch_width, dtype=np.int64)
    view_ids_1d = np.minimum(width_ids // view_patch_width, num_views - 1)
    view_ids = np.broadcast_to(
        view_ids_1d[None, None, :],
        (latent_frames, patch_height, patch_width),
    ).copy()
    return type_ids.reshape(-1), view_ids.reshape(-1), time_ids.reshape(-1)


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    sample_index = args.action_dir / "sample_index.jsonl"
    if not sample_index.exists():
        raise FileNotFoundError(sample_index)

    sample_kinds = set(args.sample_kind or ["event_ordinary_frame"])
    records = read_records(sample_index)
    selected = select_records(records, args.task, sample_kinds, args.max_rows)
    row_idx = np.asarray([int(record["row_idx"]) for record in selected], dtype=np.int64)

    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        if args.overwrite:
            shutil.rmtree(out_dir)
        elif not args.resume:
            raise FileExistsError(f"{out_dir} is non-empty; pass --overwrite or --resume")
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "row_idx.npy", row_idx)
    with (out_dir / "selected_rows.jsonl").open("w", encoding="utf-8") as f:
        for local_idx, record in enumerate(selected):
            f.write(
                json.dumps(
                    {
                        "local_idx": local_idx,
                        "row_idx": int(record["row_idx"]),
                        "task": record.get("task"),
                        "variation": record.get("variation"),
                        "episode": record.get("episode"),
                        "segment_idx": record.get("segment_idx"),
                        "event_idx": record.get("event_idx"),
                        "sample_kind": record.get("sample_kind"),
                        "current_frame_idx": record.get("current_frame_idx"),
                        "subgoal_frame_idx": record.get("subgoal_frame_idx"),
                        "prompt": prompt_for(record, args.prompt_field),
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )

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
                "num_selected_rows": len(selected),
                "row_idx_min": int(row_idx.min()),
                "row_idx_max": int(row_idx.max()),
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
    pipe.set_progress_bar_config(disable=True)
    load_seconds = time.perf_counter() - load_start

    block = pipe.transformer.blocks[int(args.block_index)]
    captures: list[torch.Tensor] = []

    def hook_fn(_module, _inputs, output):
        if captures:
            return
        tensor = output[0] if isinstance(output, tuple) else output
        captures.append(tensor.detach().to(torch.float16 if args.save_dtype == "fp16" else torch.float32).cpu())

    handle = block.register_forward_hook(hook_fn)
    encoded_path = out_dir / "encoded_rows.jsonl"
    completed_local = encoded_row_indices(encoded_path) if args.resume else set()
    latent_path = out_dir / "video_latents.npy"
    latents = None
    token_shape = None
    token_grid = None
    per_row_seconds: list[float] = []
    run_start = time.perf_counter()

    try:
        for local_idx, record in enumerate(selected):
            if local_idx in completed_local:
                continue
            first_image = load_hstack(record["current_image_paths"], args.height, args.view_width, args.num_views)
            last_image = load_hstack(record["subgoal_image_paths"], args.height, args.view_width, args.num_views)
            prompt = prompt_for(record, args.prompt_field)
            captures.clear()
            infer_start = time.perf_counter()
            generator_device = "cuda" if torch.cuda.is_available() else "cpu"
            generator = torch.Generator(device=generator_device).manual_seed(
                int(args.seed) + int(record.get("row_idx", 0))
            )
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
            infer_seconds = time.perf_counter() - infer_start
            if not captures:
                raise RuntimeError(f"No hidden states captured for row_idx={record.get('row_idx')}")
            tensor = captures[0]
            if tensor.ndim != 3 or tensor.shape[0] != 1:
                raise ValueError(f"Expected captured hidden states [1,L,D], got {tuple(tensor.shape)}")
            tokens = tensor[0].numpy()

            if latents is None:
                if latent_path.exists() and args.resume:
                    latents = np.load(latent_path, mmap_mode="r+")
                    token_shape = tuple(int(x) for x in latents.shape[1:])
                    if token_shape != tuple(tokens.shape):
                        raise ValueError(f"Existing latent shape {token_shape} != captured {tuple(tokens.shape)}")
                else:
                    latents = np.lib.format.open_memmap(
                        latent_path,
                        mode="w+",
                        dtype=numpy_dtype(args.save_dtype),
                        shape=(len(selected), int(tokens.shape[0]), int(tokens.shape[1])),
                    )
                    token_shape = tuple(int(x) for x in tokens.shape)

                patch_size = list(pipe.transformer.config.patch_size)
                patch_height = args.height // 8 // int(patch_size[1])
                patch_width = (args.view_width * args.num_views) // 8 // int(patch_size[2])
                latent_frames = int(token_shape[0]) // max(patch_height * patch_width, 1)
                if latent_frames * patch_height * patch_width != int(token_shape[0]):
                    raise ValueError(
                        f"Cannot infer token grid from L={token_shape[0]}, "
                        f"patch_height={patch_height}, patch_width={patch_width}"
                    )
                type_ids, view_ids, time_ids = make_token_ids(
                    latent_frames,
                    patch_height,
                    patch_width,
                    args.num_views,
                )
                np.save(out_dir / "video_latent_type_ids.npy", type_ids)
                np.save(out_dir / "video_latent_view_ids.npy", view_ids)
                np.save(out_dir / "video_latent_time_ids.npy", time_ids)
                token_grid = {
                    "latent_frames": int(latent_frames),
                    "latent_patch_height": int(patch_height),
                    "latent_patch_width": int(patch_width),
                    "tokens": int(latent_frames * patch_height * patch_width),
                    "view_patch_width": int(patch_width // args.num_views),
                }
                write_json(
                    out_dir / "token_schema.json",
                    {
                        "format": "wan_hstack_raw_transformer_hidden",
                        "shape": ["N", "T_lat*H_patch*W_patch", "D"],
                        "token_order_assumption": "time-major, then patch height, then hstack patch width",
                        "image_mode": "hstack_three_views",
                        "view_names": list(VIEW_NAMES[: args.num_views]),
                        "token_grid": token_grid,
                        "source_rgb_size": {
                            "height": int(args.height),
                            "view_width": int(args.view_width),
                            "hstack_width": int(args.view_width * args.num_views),
                            "num_frames": int(args.num_frames),
                        },
                    },
                )

            latents[local_idx] = tokens.astype(numpy_dtype(args.save_dtype), copy=False)
            latents.flush()
            per_row_seconds.append(float(infer_seconds))
            with encoded_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "local_idx": int(local_idx),
                            "row_idx": int(record["row_idx"]),
                            "sample_id": record.get("sample_id"),
                            "task": record.get("task"),
                            "episode": record.get("episode"),
                            "sample_kind": record.get("sample_kind"),
                            "current_frame_idx": int(record.get("current_frame_idx", -1)),
                            "subgoal_frame_idx": int(record.get("subgoal_frame_idx", -1)),
                            "seconds": float(infer_seconds),
                        },
                        ensure_ascii=True,
                    )
                    + "\n"
                )
            if args.progress_every and (
                (local_idx + 1) % args.progress_every == 0 or local_idx + 1 == len(selected)
            ):
                done = len(encoded_row_indices(encoded_path))
                print(
                    json.dumps(
                        {
                            "event": "progress",
                            "done": int(done),
                            "total": int(len(selected)),
                            "last_row_idx": int(record["row_idx"]),
                            "last_seconds": float(infer_seconds),
                            "elapsed_seconds": float(time.perf_counter() - run_start),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
    finally:
        handle.remove()

    if latents is None:
        latents = np.load(latent_path, mmap_mode="r")
        token_shape = tuple(int(x) for x in latents.shape[1:])

    encoded_count = len(encoded_row_indices(encoded_path))
    summary = {
        "action_dir": str(args.action_dir.resolve()),
        "sample_index": str(sample_index.resolve()),
        "out_dir": str(out_dir),
        "task_filter": args.task,
        "sample_kinds": sorted(sample_kinds),
        "num_selected_rows": int(len(selected)),
        "num_encoded_rows": int(encoded_count),
        "row_aligned_full_cache": False,
        "dtype": "float16" if args.save_dtype == "fp16" else "float32",
        "latent_shape": [int(len(selected)), int(token_shape[0]), int(token_shape[1])],
        "num_tokens": int(token_shape[0]),
        "latent_dim": int(token_shape[1]),
        "block_index": int(args.block_index),
        "prompt_field": args.prompt_field,
        "num_inference_steps": int(args.num_inference_steps),
        "guidance_scale": float(args.guidance_scale),
        "lora_scale": float(args.lora_scale),
        "seed": int(args.seed),
        "load_pipeline_seconds": float(load_seconds),
        "mean_row_seconds_this_run": float(np.mean(per_row_seconds)) if per_row_seconds else None,
        "files": {
            "video_latents": str(latent_path),
            "row_idx": str(out_dir / "row_idx.npy"),
            "encoded_rows": str(encoded_path),
            "selected_rows": str(out_dir / "selected_rows.jsonl"),
            "video_latent_type_ids": str(out_dir / "video_latent_type_ids.npy"),
            "video_latent_view_ids": str(out_dir / "video_latent_view_ids.npy"),
            "video_latent_time_ids": str(out_dir / "video_latent_time_ids.npy"),
        },
    }
    if token_grid is not None:
        summary["token_grid"] = token_grid
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
