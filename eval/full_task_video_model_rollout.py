#!/usr/bin/env python3

import argparse

from full_task_rollout_common import (
    ExternalVideoLatentProvider,
    add_common_rollout_args,
    parse_provider_args,
    run_full_task_rollout,
)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Full-task RLBench rollout with oracle interval schedule and live video-model latents. "
            "The video latent provider receives the current simulator observation and must not use GT future frames."
        )
    )
    add_common_rollout_args(parser)
    parser.add_argument(
        "--video-latent-provider",
        required=True,
        help="Path to a Python module defining create_provider(args) or VideoLatentProvider.",
    )
    parser.add_argument(
        "--provider-arg",
        action="append",
        default=None,
        help="Extra provider argument in key=value format. Repeat as needed.",
    )
    parser.set_defaults(obs_view=["front", "left_shoulder", "right_shoulder"])
    args = parser.parse_args()
    args.eval_mode = "live_video_model_latent"

    provider = ExternalVideoLatentProvider(
        args.video_latent_provider,
        parse_provider_args(args.provider_arg),
        args.obs_view,
    )
    run_full_task_rollout(args, provider)


if __name__ == "__main__":
    main()
