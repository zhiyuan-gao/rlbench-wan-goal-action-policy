#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

WORKSPACE = Path("/hkfs/work/workspace/scratch/jv8319-VLA")
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from sr_multilora_wan.src.lora_routing.multi_lora_loader import (
    LoraSpec,
    StepScaleCallback,
    load_lora_specs,
    set_adapter_scales,
)
from sr_multilora_wan.src.lora_routing.timestep_schedule import get_lora_scales


DEFAULT_MODEL = "Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Persistent Wan worker for online VLA rollout video latents.")
    parser.add_argument("--pretrained_model_name_or_path", default=DEFAULT_MODEL)
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--method_branch", choices=["base", "motion_only", "stage_routed", "vista_lora"], default="motion_only")
    parser.add_argument("--motion_lora_dir", type=Path, default=None)
    parser.add_argument("--hard_interaction_lora_dir", type=Path, default=None)
    parser.add_argument("--vista_lora_dir", type=Path, default=None)
    parser.add_argument("--fixed_lora_scale", type=float, default=0.7)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num_video_frames", type=int, default=21)
    parser.add_argument("--num_latent_frames", type=int, default=15)
    parser.add_argument("--num_inference_steps", type=int, default=10)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--view_width", type=int, default=256)
    parser.add_argument("--num_views", type=int, default=3)
    parser.add_argument("--pixel_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--endpoint_source",
        choices=["none", "current", "record_gt"],
        default="none",
        help="record_gt is a debugging oracle endpoint and must not be used for deployed non-oracle evaluation.",
    )
    parser.add_argument("--disable_model_cpu_offload", action="store_true")
    return parser.parse_args()


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def uniform_indices(length: int, count: int) -> np.ndarray:
    if length <= 0:
        raise ValueError("Cannot sample an empty frame sequence")
    return np.rint(np.linspace(0, length - 1, count)).astype(np.int64)


def resize_view(frame: np.ndarray, size: int) -> Image.Image:
    return Image.fromarray(frame.astype(np.uint8)).convert("RGB").resize((size, size), Image.BICUBIC)


def pack_views(views: np.ndarray, view_width: int, height: int) -> Image.Image:
    if views.ndim != 4 or views.shape[-1] != 3:
        raise ValueError(f"Expected views with shape [V,H,W,3], got {views.shape}")
    images = [resize_view(views[i], height) for i in range(views.shape[0])]
    canvas = Image.new("RGB", (view_width * len(images), height))
    for i, image in enumerate(images):
        if image.size != (view_width, height):
            image = image.resize((view_width, height), Image.BICUBIC)
        canvas.paste(image, (i * view_width, 0))
    return canvas


def load_record_gt_endpoint(record: Dict, view_width: int, height: int) -> Optional[Image.Image]:
    paths = record.get("subgoal_image_paths")
    if not paths:
        return None
    frames = []
    for path in paths:
        frames.append(np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8))
    return pack_views(np.stack(frames, axis=0), view_width=view_width, height=height)


def pixel_encode(frame: np.ndarray, pixel_size: int) -> np.ndarray:
    image = Image.fromarray(frame.astype(np.uint8)).convert("RGB").resize((pixel_size, pixel_size), Image.BICUBIC)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return (arr.reshape(-1) * 2.0 - 1.0).astype(np.float32)


def frames_to_tokens(frames: List[Image.Image], num_views: int, view_width: int, num_latent_frames: int, pixel_size: int) -> np.ndarray:
    idx = uniform_indices(len(frames), num_latent_frames)
    tokens = []
    for view_idx in range(num_views):
        x0 = view_idx * view_width
        x1 = (view_idx + 1) * view_width
        for frame_idx in idx:
            arr = np.asarray(frames[int(frame_idx)].convert("RGB"), dtype=np.uint8)
            if arr.shape[1] < x1:
                raise ValueError(f"Generated frame width {arr.shape[1]} < required {x1}")
            tokens.append(pixel_encode(arr[:, x0:x1, :], pixel_size=pixel_size))
    return np.asarray(tokens, dtype=np.float32)


def build_lora_specs(args: argparse.Namespace) -> List[LoraSpec]:
    if args.method_branch == "base":
        return []
    if args.method_branch == "motion_only":
        if args.motion_lora_dir is None:
            raise ValueError("--motion_lora_dir is required for motion_only")
        return [LoraSpec("motion_lora", args.motion_lora_dir)]
    if args.method_branch == "vista_lora":
        if args.vista_lora_dir is None:
            raise ValueError("--vista_lora_dir is required for vista_lora")
        return [LoraSpec("vista_lora", args.vista_lora_dir)]
    if args.method_branch == "stage_routed":
        specs = []
        if args.motion_lora_dir is not None:
            specs.append(LoraSpec("motion_lora", args.motion_lora_dir))
        if args.hard_interaction_lora_dir is not None:
            specs.append(LoraSpec("hard_interaction_lora", args.hard_interaction_lora_dir))
        if not specs:
            raise ValueError("stage_routed requires at least --motion_lora_dir or --hard_interaction_lora_dir")
        return specs
    raise ValueError(f"Unsupported method_branch={args.method_branch}")


def build_pipeline(args: argparse.Namespace):
    from finetrainers.models.wan import WanModelSpecification

    model_spec = WanModelSpecification(
        pretrained_model_name_or_path=args.pretrained_model_name_or_path,
        cache_dir=args.cache_dir,
    )
    transformer = model_spec.load_diffusion_models()["transformer"]
    pipeline = model_spec.load_pipeline(
        transformer=transformer,
        enable_slicing=True,
        enable_tiling=True,
        enable_model_cpu_offload=False,
        training=False,
    )
    loaded_names = load_lora_specs(pipeline, build_lora_specs(args))
    pipeline.set_progress_bar_config(disable=True)
    if args.disable_model_cpu_offload:
        pipeline = pipeline.to(args.device)
    else:
        pipeline.enable_model_cpu_offload()
    return pipeline, loaded_names


def handle_request(args: argparse.Namespace, pipeline, loaded_names: List[str], payload: Dict) -> Dict:
    import torch

    data = np.load(payload["input_npz"], allow_pickle=True)
    views = np.asarray(data["views"], dtype=np.uint8)
    record = json.loads(str(data["record_json"].item()))
    prompt = str(payload.get("prompt") or record.get("task_embedding_text") or record.get("task_instruction") or "")
    output_npy = Path(payload["output_npy"])

    current = pack_views(views, view_width=args.view_width, height=args.height)
    last_image = None
    if args.endpoint_source == "current":
        last_image = current
    elif args.endpoint_source == "record_gt":
        last_image = load_record_gt_endpoint(record, view_width=args.view_width, height=args.height)
    if last_image is None and "FLF2V" in str(args.pretrained_model_name_or_path).upper():
        # Wan FLF2V checkpoints expect first-frame and last-frame image tokens.
        # Supplying only `image` gives half the expected CLIP tokens and fails in
        # WanImageEmbedding.view(-1, 2 * seq_len, embed_dim). Use the current
        # frame as a conservative fallback; real endpoint-conditioned evaluation
        # should pass --endpoint_source record_gt or a retrieved/generated target.
        last_image = current

    if loaded_names:
        if args.method_branch == "stage_routed":
            callback = StepScaleCallback(
                pipeline,
                loaded_names=loaded_names,
                num_steps=args.num_inference_steps,
                scale_fn=lambda step, total: get_lora_scales(
                    step,
                    total,
                    method_branch="stage_routed",
                    fixed_lora_scale=args.fixed_lora_scale,
                ),
            )
            callback.apply_for_step(0)
        else:
            set_adapter_scales(
                pipeline,
                loaded_names,
                get_lora_scales(0, args.num_inference_steps, args.method_branch, args.fixed_lora_scale),
            )
            callback = None
    else:
        callback = None

    generator = torch.Generator(device=args.device).manual_seed(args.seed + int(record.get("row_idx", 0)))
    kwargs = {
        "prompt": prompt,
        "image": current,
        "height": args.height,
        "width": args.view_width * args.num_views,
        "num_frames": args.num_video_frames,
        "num_inference_steps": args.num_inference_steps,
        "generator": generator,
        "return_dict": True,
        "output_type": "pil",
    }
    if last_image is not None:
        kwargs["last_image"] = last_image
    if callback is not None:
        kwargs["callback_on_step_end"] = callback
        kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]

    # Use no_grad instead of inference_mode because PEFT's set_adapters toggles
    # requires_grad between online requests / callback steps. Inference tensors
    # cannot later participate in that adapter state change.
    with torch.no_grad():
        frames = pipeline(**kwargs).frames[0]
    tokens = frames_to_tokens(
        frames,
        num_views=args.num_views,
        view_width=args.view_width,
        num_latent_frames=args.num_latent_frames,
        pixel_size=args.pixel_size,
    )
    output_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_npy, tokens.astype(np.float32))
    return {"ok": True, "tokens_path": output_npy.as_posix(), "num_tokens": int(tokens.shape[0]), "latent_dim": int(tokens.shape[1])}


def main() -> None:
    args = parse_args()
    log("Loading Wan online latent worker pipeline...")
    pipeline, loaded_names = build_pipeline(args)
    log(f"Wan online latent worker ready. loaded_loras={loaded_names}")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            if payload.get("command") == "shutdown":
                print(json.dumps({"ok": True, "shutdown": True}), flush=True)
                return
            result = handle_request(args, pipeline, loaded_names, payload)
        except Exception as exc:
            result = {"ok": False, "error": repr(exc), "traceback": traceback.format_exc()}
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
