#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

from full_task_rollout_common import (
    CachedVideoLatentProvider,
    OnlineCurrentFrameCachedResidualProvider,
    add_common_rollout_args,
    run_full_task_rollout,
)


class UnusedLatentProvider:
    def get(self, obs, record):
        raise RuntimeError("Latent provider should not be called when --action-source target is used.")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Full-task RLBench rollout with oracle interval schedule and cached GT/video latents. "
            "This evaluates whether the action policy can complete full tasks when high-level intervals are given."
        )
    )
    add_common_rollout_args(parser)
    parser.add_argument(
        "--oracle-video-latent-dir",
        default=None,
        help="Cached GT residual-video latent directory. If omitted, use checkpoint config video_latent_dir.",
    )
    parser.add_argument(
        "--online-current-latents",
        action="store_true",
        help=(
            "Replace the cached current-frame latent prefix with latents encoded from the live RLBench "
            "observation, while keeping the cached GT residual-future latent tokens."
        ),
    )
    parser.add_argument("--online-current-encoder", choices=("dinov2", "pixel"), default="dinov2")
    parser.add_argument("--online-current-dinov2-model", default="facebook/dinov2-base")
    parser.add_argument("--online-current-dinov2-cache-dir", default=None)
    parser.add_argument("--online-current-dinov2-local-files-only", action="store_true")
    parser.add_argument("--online-current-dinov2-batch-size", type=int, default=16)
    parser.add_argument("--online-current-pixel-size", type=int, default=16)
    args = parser.parse_args()
    args.eval_mode = "oracle_cached_video_latent"

    latent_dir = args.oracle_video_latent_dir
    if latent_dir is None:
        config_path = Path(args.policy_dir) / "config.json"
        if not config_path.exists() and args.action_source != "target":
            raise FileNotFoundError(
                "Need --oracle-video-latent-dir when policy config.json is not available."
            )
        if config_path.exists():
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            latent_dir = cfg.get("video_latent_dir")
    if not latent_dir and args.action_source != "target":
        raise ValueError("--oracle-video-latent-dir is required for oracle full-task rollout.")

    if latent_dir and args.online_current_latents:
        provider = OnlineCurrentFrameCachedResidualProvider(
            latent_dir,
            encoder=args.online_current_encoder,
            dinov2_model=args.online_current_dinov2_model,
            dinov2_cache_dir=args.online_current_dinov2_cache_dir,
            dinov2_local_files_only=args.online_current_dinov2_local_files_only,
            dinov2_batch_size=args.online_current_dinov2_batch_size,
            pixel_size=args.online_current_pixel_size,
            device=args.device,
        )
    else:
        provider = CachedVideoLatentProvider(latent_dir) if latent_dir else UnusedLatentProvider()
    run_full_task_rollout(args, provider)


if __name__ == "__main__":
    main()
