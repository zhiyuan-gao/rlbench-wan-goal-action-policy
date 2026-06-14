# RLBench Wan-VPP Action Policy

This directory is the isolated action-policy workspace for the RLBench selected10
Wan hidden-token / VPP-style experiment.

It was copied from:

```text
/raid/home/than/zhiyuan/corl2026/vla_train_eval_scripts_v2/video-model-policy
```

The old directory should remain the DINO / future-pooled action-model baseline.
New Wan video-model integration code should be developed here to avoid mixing the
two experiment families.

## Main Entry

Strict VPP-style adapter:

```bash
cd /raid/home/than/zhiyuan/corl2026/rlbench_wan_vpp_action_policy_20260603
VIDEO_LATENT_DIR=/path/to/wan_hidden_token_cache \
bash scripts/train_selected10_wallwm_adaptive_wan_vpp_strict_h3.sh
```

Easy VPP-style adapter:

```bash
cd /raid/home/than/zhiyuan/corl2026/rlbench_wan_vpp_action_policy_20260603
VIDEO_LATENT_DIR=/path/to/wan_hidden_token_cache \
bash scripts/train_selected10_wallwm_adaptive_wan_vpp_easy_h3.sh
```

The Wan hidden-token cache is expected to contain:

```text
video_latents.npy
row_idx.npy                       # optional
video_latent_type_ids.npy          # optional
video_latent_view_ids.npy          # optional
video_latent_time_ids.npy          # optional
```

## Adapter Variants

`VIDEO_ADAPTER=perceiver` is the easier-to-run version. It flattens all Wan
hidden tokens to `[B, L, D]`, adds type/view/time embeddings, and uses global
learned queries to resample them to 256 condition tokens.

`VIDEO_ADAPTER=vpp` is the stricter VPP-style version. It groups flattened Wan
tokens by latent time id, treats all view patch tokens at the same latent time as
one frame-token set `[B, T_lat, view * patch, D]`, then runs per-time learned
queries plus temporal attention. This path requires correct
`video_latent_time_ids.npy`. For Wan FLF 21-frame videos, the default
`VIDEO_ADAPTER_FRAMES=6` assumes VAE-compressed latent time steps.

`VIDEO_ADAPTER=view_router` is the view-aware router version. It groups flattened
Wan tokens by both latent time id and view id, producing
`[B, T_lat, V, patch, D]`. Each `(time, view)` group is independently resampled
with learned queries, then the adapter applies attention across views and latent
time before returning the same fixed-size condition token budget as the VPP
adapter. This path requires both `video_latent_time_ids.npy` and
`video_latent_view_ids.npy`.
