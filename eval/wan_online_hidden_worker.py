#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image


VIEW_NAMES = ("front", "left_shoulder", "right_shoulder")


def torch_dtype(name):
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    raise ValueError(name)


def numpy_dtype(name):
    if name == "fp16":
        return np.float16
    if name == "fp32":
        return np.float32
    raise ValueError(name)


def load_hstack_from_arrays(frames, height, view_width, num_views):
    canvas = Image.new("RGB", (view_width * num_views, height))
    for view_idx, frame in enumerate(frames[:num_views]):
        image = Image.fromarray(np.asarray(frame, dtype=np.uint8)[..., :3]).convert("RGB")
        image = image.resize((view_width, height), Image.BICUBIC)
        canvas.paste(image, (view_idx * view_width, 0))
    return canvas


def load_hstack_from_paths(paths, height, view_width, num_views):
    if len(paths) < num_views:
        raise ValueError(f"Need {num_views} goal image paths, got {len(paths)}")
    canvas = Image.new("RGB", (view_width * num_views, height))
    for view_idx, path in enumerate(paths[:num_views]):
        image = Image.open(path).convert("RGB").resize((view_width, height), Image.BICUBIC)
        canvas.paste(image, (view_idx * view_width, 0))
    return canvas


def prompt_for(record, prompt_field):
    return str(
        record.get(prompt_field)
        or record.get("description")
        or record.get("task_embedding_text")
        or record.get("task_instruction")
        or ""
    )


def make_token_ids(latent_frames, patch_height, patch_width, num_views):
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--lora-dir", type=Path, required=True)
    parser.add_argument("--block-index", type=int, default=20)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--view-width", type=int, default=256)
    parser.add_argument("--num-views", type=int, default=3)
    parser.add_argument("--num-frames", type=int, default=21)
    parser.add_argument("--num-inference-steps", type=int, default=1)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--save-dtype", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--device-map", default="balanced")
    parser.add_argument("--prompt-field", default="description")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


class WanHiddenWorker:
    def __init__(self, args):
        from diffusers import WanImageToVideoPipeline

        self.args = args
        self.save_dtype = numpy_dtype(args.save_dtype)
        self.captures = []
        self.pipe = WanImageToVideoPipeline.from_pretrained(
            args.base_model.as_posix(),
            torch_dtype=torch_dtype(args.dtype),
            device_map=args.device_map,
        )
        self.pipe.load_lora_weights(args.lora_dir.as_posix(), weight_name="pytorch_lora_weights.safetensors")
        self.pipe.set_progress_bar_config(disable=True)
        block = self.pipe.transformer.blocks[int(args.block_index)]
        self.handle = block.register_forward_hook(self._hook)
        self.type_ids = None
        self.view_ids = None
        self.time_ids = None

    def _hook(self, _module, _inputs, output):
        if self.captures:
            return
        tensor = output[0] if isinstance(output, tuple) else output
        target_dtype = torch.float16 if self.args.save_dtype == "fp16" else torch.float32
        self.captures.append(tensor.detach().to(target_dtype).cpu())

    def _ensure_token_ids(self, token_count):
        if self.type_ids is not None:
            return
        patch_size = list(self.pipe.transformer.config.patch_size)
        patch_height = self.args.height // 8 // int(patch_size[1])
        patch_width = (self.args.view_width * self.args.num_views) // 8 // int(patch_size[2])
        latent_frames = int(token_count) // max(patch_height * patch_width, 1)
        if latent_frames * patch_height * patch_width != int(token_count):
            raise ValueError(
                f"Cannot infer token grid from L={token_count}, "
                f"patch_height={patch_height}, patch_width={patch_width}"
            )
        self.type_ids, self.view_ids, self.time_ids = make_token_ids(
            latent_frames,
            patch_height,
            patch_width,
            self.args.num_views,
        )

    def handle_request(self, payload):
        data = np.load(payload["input_npz"], allow_pickle=False)
        current_views = data["current_views"]
        record = json.loads(str(data["record_json"]))
        first_image = load_hstack_from_arrays(
            current_views,
            self.args.height,
            self.args.view_width,
            self.args.num_views,
        )
        last_image = load_hstack_from_paths(
            record["subgoal_image_paths"],
            self.args.height,
            self.args.view_width,
            self.args.num_views,
        )
        prompt = prompt_for(record, self.args.prompt_field)
        row_idx = int(payload.get("row_idx", record.get("row_idx", 0)))
        generator_device = "cuda" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(device=generator_device).manual_seed(int(self.args.seed) + row_idx)
        self.captures.clear()
        with torch.no_grad():
            _ = self.pipe(
                image=first_image,
                last_image=last_image,
                prompt=prompt,
                height=self.args.height,
                width=self.args.view_width * self.args.num_views,
                num_frames=self.args.num_frames,
                num_inference_steps=self.args.num_inference_steps,
                guidance_scale=self.args.guidance_scale,
                generator=generator,
                output_type="latent",
                return_dict=True,
                attention_kwargs={"scale": float(self.args.lora_scale)},
            )
        if not self.captures:
            raise RuntimeError(f"No hidden states captured for row_idx={row_idx}")
        tensor = self.captures[0]
        if tensor.ndim != 3 or tensor.shape[0] != 1:
            raise ValueError(f"Expected hidden states [1,L,D], got {tuple(tensor.shape)}")
        tokens = tensor[0].numpy().astype(self.save_dtype, copy=False)
        self._ensure_token_ids(tokens.shape[0])
        output_npy = Path(payload["output_npy"])
        output_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_npy, tokens)
        return {
            "ok": True,
            "tokens_path": output_npy.as_posix(),
            "shape": [int(tokens.shape[0]), int(tokens.shape[1])],
            "dtype": str(tokens.dtype),
            "type_ids": self.type_ids.tolist(),
            "view_ids": self.view_ids.tolist(),
            "time_ids": self.time_ids.tolist(),
        }

    def close(self):
        self.handle.remove()


def main():
    args = parse_args()
    worker = WanHiddenWorker(args)
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            payload = json.loads(line)
            if payload.get("command") == "shutdown":
                print(json.dumps({"ok": True, "event": "shutdown"}), flush=True)
                break
            try:
                result = worker.handle_request(payload)
            except Exception as exc:
                result = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            print(json.dumps(result), flush=True)
    finally:
        worker.close()


if __name__ == "__main__":
    main()
