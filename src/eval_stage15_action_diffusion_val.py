#!/usr/bin/env python3

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from action_model_inference import DDIMActionSampler, build_model
from action_model_utils import torch_load
from train_stage15_action_diffusion import (
    DDPMNoiseScheduler,
    Stage15Dataset,
    collate_stage15,
    normalize_proprio_mode,
    resolve_torch_dtype,
)


def resolve_checkpoint(policy_dir, checkpoint):
    checkpoint = str(checkpoint)
    policy_dir = Path(policy_dir)
    if checkpoint in ("best", "last", "latest"):
        path = policy_dir / f"{checkpoint}.pt"
    else:
        path = Path(checkpoint)
    if not path.exists():
        raise FileNotFoundError(path)
    return path.resolve()


def tensor_batch(batch, device, latent_gpu_dtype=None):
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            if key == "latent_tokens" and latent_gpu_dtype is not None:
                out[key] = value.to(device=device, dtype=latent_gpu_dtype, non_blocking=True)
            else:
                out[key] = value.to(device, non_blocking=True)
        else:
            out[key] = value
    return out


def model_forward(
    model,
    noisy_action,
    diffusion_t,
    batch,
):
    return model(
        noisy_action,
        diffusion_t,
        batch["image_tokens"],
        batch["text_token"],
        batch["image_type_ids"],
        batch["image_view_ids"],
        batch["image_time_ids"],
        batch.get("proprio_state"),
        latent_tokens=batch.get("latent_tokens"),
        latent_type_ids=batch.get("latent_type_ids"),
        latent_view_ids=batch.get("latent_view_ids"),
        latent_time_ids=batch.get("latent_time_ids"),
    )


@torch.inference_mode()
def eval_noise_loss(model, loader, checkpoint, args, device, amp_enabled, amp_dtype, latent_gpu_dtype):
    head_type = checkpoint["config"].get("head_type", "diffusion")
    mean = torch.as_tensor(checkpoint["action_mean"], dtype=torch.float32, device=device).view(1, 1, -1)
    std = torch.as_tensor(checkpoint["action_std"], dtype=torch.float32, device=device).view(1, 1, -1)
    noise_scheduler = DDPMNoiseScheduler(int(checkpoint["config"].get("diffusion_steps", args.diffusion_steps)), device)

    weighted_loss_sum = 0.0
    weighted_count = 0.0
    batch_loss_sum = 0.0
    batch_count = 0
    generator = torch.Generator(device=device)

    for repeat in range(args.num_noise_repeats):
        generator.manual_seed(args.seed + repeat * 1009)
        for batch in loader:
            batch = tensor_batch(batch, device, latent_gpu_dtype=latent_gpu_dtype)
            action = batch["action"]
            mask = batch["mask"]
            action_norm = (action - mean) / std
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                if head_type == "diffusion":
                    noise = torch.randn(action_norm.shape, generator=generator, device=device, dtype=action_norm.dtype)
                    t = torch.randint(
                        0,
                        int(checkpoint["config"].get("diffusion_steps", args.diffusion_steps)),
                        (action.shape[0],),
                        generator=generator,
                        device=device,
                    )
                    noisy = noise_scheduler.add_noise(action_norm, noise, t)
                    pred = model_forward(model, noisy, t, batch)
                    per_step = ((pred.float() - noise.float()) ** 2).mean(dim=-1)
                else:
                    pred = model.predict_actions(
                        batch["image_tokens"],
                        batch["text_token"],
                        batch["image_type_ids"],
                        batch["image_view_ids"],
                        batch["image_time_ids"],
                        batch.get("proprio_state"),
                        latent_tokens=batch.get("latent_tokens"),
                        latent_type_ids=batch.get("latent_type_ids"),
                        latent_view_ids=batch.get("latent_view_ids"),
                        latent_time_ids=batch.get("latent_time_ids"),
                    )
                    if action.shape[-1] > 1:
                        cont_loss = F.smooth_l1_loss(pred[..., :-1], action_norm[..., :-1], reduction="none").mean(dim=-1)
                    else:
                        cont_loss = torch.zeros_like(mask)
                    grip_target = action[..., -1].clamp(0.0, 1.0)
                    grip_loss = F.binary_cross_entropy_with_logits(pred[..., -1], grip_target, reduction="none")
                    per_step = cont_loss + float(args.gripper_loss_weight) * grip_loss

            valid = mask.sum().clamp_min(1.0)
            loss = (per_step * mask).sum() / valid
            weighted_loss_sum += float((per_step * mask).sum().detach().cpu())
            weighted_count += float(mask.sum().detach().cpu())
            batch_loss_sum += float(loss.detach().cpu())
            batch_count += 1

    return {
        "noise_repeats": int(args.num_noise_repeats),
        "masked_loss": weighted_loss_sum / max(weighted_count, 1.0),
        "train_compatible_batch_mean_loss": batch_loss_sum / max(batch_count, 1),
        "valid_action_steps": weighted_count / max(args.num_noise_repeats, 1),
    }


def masked_sum(values, mask):
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(-1)
    return (values * mask).sum()


@torch.inference_mode()
def eval_sample_metrics(model, loader, checkpoint, args, device, amp_enabled, amp_dtype, latent_gpu_dtype):
    head_type = checkpoint["config"].get("head_type", "diffusion")
    mean = torch.as_tensor(checkpoint["action_mean"], dtype=torch.float32, device=device).view(1, 1, -1)
    std = torch.as_tensor(checkpoint["action_std"], dtype=torch.float32, device=device).view(1, 1, -1)
    sampler = DDIMActionSampler(int(checkpoint["config"].get("diffusion_steps", args.diffusion_steps)), args.sample_steps, device)

    action_abs_sum = 0.0
    action_sq_sum = 0.0
    pos_abs_sum = 0.0
    rot_abs_sum = 0.0
    grip_correct = 0.0
    grip_count = 0.0
    valid_steps = 0.0
    rows = 0
    generator = torch.Generator(device=device)

    for sample_idx in range(args.num_action_samples):
        generator.manual_seed(args.seed + 7919 * sample_idx)
        for batch in loader:
            batch = tensor_batch(batch, device, latent_gpu_dtype=latent_gpu_dtype)
            action = batch["action"]
            mask = batch["mask"]
            if head_type == "diffusion":
                if sample_idx > 0:
                    torch.manual_seed(args.seed + 7919 * sample_idx)
                pred = sampler.sample(
                    model,
                    action.shape,
                    batch,
                    device,
                    mean,
                    std,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                )
            else:
                pred_norm = model.predict_actions(
                    batch["image_tokens"],
                    batch["text_token"],
                    batch["image_type_ids"],
                    batch["image_view_ids"],
                    batch["image_time_ids"],
                    batch.get("proprio_state"),
                    latent_tokens=batch.get("latent_tokens"),
                    latent_type_ids=batch.get("latent_type_ids"),
                    latent_view_ids=batch.get("latent_view_ids"),
                    latent_time_ids=batch.get("latent_time_ids"),
                )
                pred = pred_norm * std + mean

            err = pred.float() - action.float()
            abs_err = err.abs()
            sq_err = err.pow(2)
            step_count = float(mask.sum().detach().cpu())
            valid_steps += step_count
            rows += int(action.shape[0])
            action_abs_sum += float(masked_sum(abs_err, mask).detach().cpu())
            action_sq_sum += float(masked_sum(sq_err, mask).detach().cpu())
            if action.shape[-1] >= 3:
                pos_abs_sum += float(masked_sum(abs_err[..., :3], mask).detach().cpu())
            if action.shape[-1] >= 6:
                rot_abs_sum += float(masked_sum(abs_err[..., 3:6], mask).detach().cpu())
            if action.shape[-1] >= 1:
                pred_grip = (pred[..., -1] >= 0.5).float()
                tgt_grip = (action[..., -1] >= 0.5).float()
                grip_correct += float(((pred_grip == tgt_grip).float() * mask).sum().detach().cpu())
                grip_count += step_count

    action_dim = int(getattr(loader.dataset, "actions", np.empty((0, 0, checkpoint["config"]["action_dim"]))).shape[-1])
    denom = max(valid_steps * action_dim, 1.0)
    return {
        "num_action_samples": int(args.num_action_samples),
        "sample_steps": int(args.sample_steps),
        "rows_evaluated_including_samples": int(rows),
        "valid_action_steps_including_samples": float(valid_steps),
        "action_mae": action_abs_sum / denom,
        "action_rmse": float(np.sqrt(action_sq_sum / denom)),
        "position_mae": pos_abs_sum / max(valid_steps * min(action_dim, 3), 1.0),
        "rotation_rpy_mae": rot_abs_sum / max(valid_steps * 3, 1.0) if action_dim >= 6 else None,
        "gripper_accuracy": grip_correct / max(grip_count, 1.0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-dir", required=True)
    parser.add_argument("--checkpoint", required=True, help="best, last, latest, or a checkpoint path.")
    parser.add_argument("--action-dir", default=None)
    parser.add_argument("--feature-dir", default=None)
    parser.add_argument("--video-latent-dir", default=None)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--diffusion-steps", type=int, default=100)
    parser.add_argument("--num-noise-repeats", type=int, default=1)
    parser.add_argument("--sample-action-metrics", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sample-steps", type=int, default=20)
    parser.add_argument("--num-action-samples", type=int, default=1)
    parser.add_argument("--gripper-loss-weight", type=float, default=0.2)
    parser.add_argument(
        "--latent-gpu-dtype",
        choices=("auto", "amp", "float16", "bfloat16", "float32"),
        default="amp",
        help="Dtype for latent tokens after moving to GPU. Default matches the current Wan action training path.",
    )
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp-dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    ckpt_path = resolve_checkpoint(args.policy_dir, args.checkpoint)
    checkpoint = torch_load(ckpt_path, map_location="cpu")
    cfg = checkpoint["config"]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    amp_enabled = bool(args.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
    latent_gpu_dtype = resolve_torch_dtype(args.latent_gpu_dtype, amp_enabled=amp_enabled, amp_dtype=amp_dtype)

    action_dir = Path(args.action_dir or cfg["action_dir"]).resolve()
    feature_dir = Path(args.feature_dir or cfg["feature_dir"]).resolve()
    video_latent_dir = Path(args.video_latent_dir or cfg["video_latent_dir"]).resolve()
    proprio_mode = normalize_proprio_mode(cfg.get("proprio_mode", "ee_rotvec"))
    condition_video_token_count = (
        int(cfg.get("video_adapter_tokens", cfg.get("video_condition_tokens", 256)))
        if cfg.get("video_adapter", "identity")
        in ("perceiver", "vpp", "gq_vpp", "view_router", "gc_gate_view_router", "gc_bias_view_router")
        else None
    )

    dataset = Stage15Dataset(
        action_dir,
        feature_dir,
        args.split,
        cfg.get("variant", "video"),
        max_samples=args.max_samples,
        proprio_mode=proprio_mode,
        video_token_source="latent",
        video_latent_dir=video_latent_dir,
        action_horizon=cfg.get("action_horizon", cfg.get("H_a")),
        execute_horizon=cfg.get("execute_horizon", cfg.get("H_e")),
        video_horizon=cfg.get("video_horizon", cfg.get("H_v")),
        condition_video_token_count=condition_video_token_count,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_stage15,
        pin_memory=torch.cuda.is_available() and device.type == "cuda",
    )

    model = build_model(checkpoint, device)
    start = time.time()
    noise_metrics = eval_noise_loss(model, loader, checkpoint, args, device, amp_enabled, amp_dtype, latent_gpu_dtype)
    sample_metrics = (
        eval_sample_metrics(model, loader, checkpoint, args, device, amp_enabled, amp_dtype, latent_gpu_dtype)
        if args.sample_action_metrics
        else None
    )
    elapsed = time.time() - start
    result = {
        "checkpoint": str(ckpt_path),
        "checkpoint_name": args.checkpoint,
        "checkpoint_step": int(checkpoint.get("step", -1)),
        "checkpoint_recorded_val_loss": float(checkpoint.get("val_loss", float("nan"))),
        "split": args.split,
        "num_rows": int(len(dataset)),
        "action_horizon": int(dataset.action_horizon),
        "execute_horizon": int(dataset.execute_horizon) if dataset.execute_horizon is not None else None,
        "video_horizon": int(dataset.video_horizon),
        "head_type": cfg.get("head_type", "diffusion"),
        "elapsed_sec": elapsed,
        "noise_loss": noise_metrics,
        "sample_metrics": sample_metrics,
    }

    text = json.dumps(result, indent=2, sort_keys=True)
    print(text, flush=True)
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
