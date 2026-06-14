import math
from pathlib import Path

import numpy as np
import torch

from action_model_utils import choose_checkpoint, torch_load
from train_stage15_action_diffusion import Stage15ActionDiffusionModel


def sinusoidal_ddim_schedule(train_steps, sample_steps):
    if sample_steps >= train_steps:
        timesteps = np.arange(train_steps, dtype=np.int64)
    else:
        timesteps = np.linspace(0, train_steps - 1, sample_steps, dtype=np.int64)
        timesteps = np.unique(timesteps)
    return list(reversed(timesteps.tolist()))


class DDIMActionSampler:
    def __init__(self, train_steps, sample_steps, device):
        beta = torch.linspace(1e-4, 2e-2, train_steps, device=device)
        alpha = 1.0 - beta
        self.alpha_bar = torch.cumprod(alpha, dim=0)
        self.timesteps = sinusoidal_ddim_schedule(train_steps, sample_steps)

    @torch.inference_mode()
    def sample(self, model, shape, batch, device, mean, std, amp_enabled=False, amp_dtype=torch.bfloat16):
        x = torch.randn(shape, device=device)
        image_tokens = batch["image_tokens"].to(device, non_blocking=True)
        text_token = batch["text_token"].to(device, non_blocking=True)
        image_type_ids = batch["image_type_ids"].to(device, non_blocking=True)
        image_view_ids = batch["image_view_ids"].to(device, non_blocking=True)
        image_time_ids = batch["image_time_ids"].to(device, non_blocking=True)
        proprio_state = batch["proprio_state"].to(device, non_blocking=True)
        latent_tokens = batch["latent_tokens"].to(device, non_blocking=True)
        latent_type_ids = batch["latent_type_ids"].to(device, non_blocking=True)
        latent_view_ids = batch["latent_view_ids"].to(device, non_blocking=True)
        latent_time_ids = batch["latent_time_ids"].to(device, non_blocking=True)

        for i, t in enumerate(self.timesteps):
            t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                eps = model(
                    x,
                    t_batch,
                    image_tokens,
                    text_token,
                    image_type_ids,
                    image_view_ids,
                    image_time_ids,
                    proprio_state,
                    latent_tokens=latent_tokens,
                    latent_type_ids=latent_type_ids,
                    latent_view_ids=latent_view_ids,
                    latent_time_ids=latent_time_ids,
                )
            a_t = self.alpha_bar[t].view(1, 1, 1)
            pred_x0 = (x - torch.sqrt(1.0 - a_t) * eps.float()) / torch.sqrt(a_t).clamp_min(1e-12)
            if i + 1 < len(self.timesteps):
                prev_t = self.timesteps[i + 1]
                a_prev = self.alpha_bar[prev_t].view(1, 1, 1)
            else:
                a_prev = torch.ones((1, 1, 1), device=device)
            x = torch.sqrt(a_prev) * pred_x0 + torch.sqrt(1.0 - a_prev) * eps.float()
        return x * std + mean


def build_model(checkpoint, device):
    cfg = checkpoint["config"]
    proprio_dim = int(cfg.get("proprio_dim", 0))
    latent_dim = int(cfg.get("latent_dim", 0))
    model = Stage15ActionDiffusionModel(
        image_dim=int(cfg["image_dim"]),
        text_dim=int(cfg["text_dim"]),
        action_dim=int(cfg["action_dim"]),
        horizon=int(cfg["horizon"]),
        d_model=int(cfg["d_model"]),
        nhead=int(cfg["nhead"]),
        cond_layers=int(cfg["cond_layers"]),
        action_layers=int(cfg["action_layers"]),
        dropout=float(cfg["dropout"]),
        max_cond_tokens=int(cfg.get("max_cond_tokens", 64)),
        num_types=5 if proprio_dim > 0 else 4,
        proprio_dim=proprio_dim,
        latent_dim=latent_dim,
        use_text=True,
        video_adapter=cfg.get("video_adapter", "identity"),
        video_adapter_tokens=int(cfg.get("video_adapter_tokens", cfg.get("video_condition_tokens", 256))),
        video_adapter_layers=int(cfg.get("video_adapter_layers", 2)),
        video_adapter_heads=int(cfg.get("video_adapter_heads", cfg.get("nhead", 8))),
        video_adapter_ff_mult=int(cfg.get("video_adapter_ff_mult", 4)),
        video_adapter_frames=int(cfg.get("video_adapter_frames", 6)),
        video_adapter_vpp_temporal=bool(cfg.get("video_adapter_vpp_temporal", True)),
        video_adapter_cond_rank=int(cfg.get("video_adapter_cond_rank", 8)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def normalize_quat(q):
    q = np.asarray(q, dtype=np.float64)
    return q / np.clip(np.linalg.norm(q), 1e-12, None)


def normalize_proprio_mode(mode):
    return "ee_rpy" if mode == "ee_6d_gripper" else mode


def quat_to_rpy(q):
    x, y, z, w = normalize_quat(q)
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch_arg = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(pitch_arg)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.asarray([roll, pitch, yaw], dtype=np.float32)


def quat_to_rotvec(q):
    q = normalize_quat(q)
    if q[3] < 0.0:
        q = -q
    xyz = q[:3]
    w = np.clip(q[3], -1.0, 1.0)
    sin_half = np.linalg.norm(xyz)
    angle = 2.0 * np.arctan2(sin_half, w)
    if sin_half <= 1e-8:
        return (2.0 * xyz).astype(np.float32)
    return (xyz * (angle / sin_half)).astype(np.float32)


def obs_to_proprio(obs, mode):
    mode = normalize_proprio_mode(mode)
    ee_pose = np.asarray(obs.gripper_pose, dtype=np.float32)
    if ee_pose.shape != (7,):
        raise ValueError(f"Expected obs.gripper_pose shape (7,), got {ee_pose.shape}")
    gripper_joint_positions = getattr(obs, "gripper_joint_positions", None)
    if gripper_joint_positions is None:
        gripper_value = float(obs.gripper_open)
    else:
        gripper_joint_positions = np.asarray(gripper_joint_positions, dtype=np.float32)
        gripper_value = (
            float(obs.gripper_open)
            if gripper_joint_positions.size == 0
            else float(float(gripper_joint_positions[0]) / 0.04 > 0.95)
        )
    gripper_open = np.asarray([gripper_value], dtype=np.float32)
    ee_rpy = np.concatenate([ee_pose[:3], quat_to_rpy(ee_pose[3:7])], axis=0).astype(np.float32)
    ee_rotvec = np.concatenate([ee_pose[:3], quat_to_rotvec(ee_pose[3:7])], axis=0).astype(np.float32)
    if mode == "ee_rpy":
        return np.concatenate([ee_rpy, gripper_open], axis=0)
    if mode == "ee_rotvec":
        return np.concatenate([ee_rotvec, gripper_open], axis=0)
    joint_positions = np.asarray(obs.joint_positions, dtype=np.float32)
    if joint_positions.shape != (7,):
        raise ValueError(f"Expected obs.joint_positions shape (7,), got {joint_positions.shape}")
    if mode == "joints":
        return np.concatenate([joint_positions, gripper_open], axis=0)
    if mode == "ee_rpy_joints":
        return np.concatenate([ee_rpy, gripper_open, joint_positions], axis=0)
    if mode == "ee_rotvec_joints":
        return np.concatenate([ee_rotvec, gripper_open, joint_positions], axis=0)
    raise ValueError(f"Unknown proprio mode: {mode}")


def default_latent_time_ids(num_tokens):
    if num_tokens == 1:
        return np.asarray([15], dtype=np.int64)
    return np.rint(np.linspace(0, 15, num_tokens)).astype(np.int64)


def as_latent_dict(latent_output):
    if isinstance(latent_output, dict):
        tokens = latent_output.get("tokens", latent_output.get("latent", latent_output.get("latents")))
        if tokens is None:
            raise ValueError("Latent provider dict must contain 'tokens', 'latent', or 'latents'.")
        out = dict(latent_output)
        out["tokens"] = tokens
        return out
    return {"tokens": latent_output}


class ActionPolicyRunner:
    def __init__(
        self,
        policy_dir,
        checkpoint="best",
        action_dir=None,
        feature_dir=None,
        sample_steps=20,
        device="cuda",
        amp=True,
        amp_dtype="bfloat16",
        seed=0,
    ):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.device = torch.device(device if device == "cuda" and torch.cuda.is_available() else "cpu")
        self.checkpoint_path = choose_checkpoint(policy_dir, checkpoint)
        self.checkpoint = torch_load(self.checkpoint_path, map_location="cpu")
        self.cfg = self.checkpoint["config"]
        self.action_dir = Path(action_dir or self.cfg["action_dir"]).resolve()
        self.feature_dir = Path(feature_dir or self.cfg["feature_dir"]).resolve()
        self.model = build_model(self.checkpoint, self.device)
        self.head_type = self.cfg.get("head_type", "diffusion")
        self.sampler = (
            DDIMActionSampler(int(self.cfg["diffusion_steps"]), sample_steps, self.device)
            if self.head_type == "diffusion"
            else None
        )
        self.mean = torch.as_tensor(self.checkpoint["action_mean"], dtype=torch.float32, device=self.device).view(1, 1, -1)
        self.std = torch.as_tensor(self.checkpoint["action_std"], dtype=torch.float32, device=self.device).view(1, 1, -1)
        self.amp_enabled = amp and self.device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if amp_dtype == "bfloat16" else torch.float16
        self.horizon = int(self.cfg.get("H_a", self.cfg.get("action_horizon", self.cfg["horizon"])))
        self.execute_horizon = int(self.cfg.get("H_e", self.cfg.get("execute_horizon", 8)))
        self.video_horizon = int(self.cfg.get("H_v", self.cfg.get("video_horizon", 15)))
        self.latent_dim = int(self.cfg.get("latent_dim", 0))

        self.text_features = np.load(self.feature_dir / "text_features.npy", mmap_mode="r")
        self.text_indices = np.load(self.feature_dir / "text_indices.npy", mmap_mode="r")
        proprio_mode = normalize_proprio_mode(self.cfg.get("proprio_mode", "ee_rotvec"))
        self.proprio_mode = proprio_mode
        stats_path = self.action_dir / f"current_proprio_state_{proprio_mode}_stats.npz"
        if not stats_path.exists():
            raise FileNotFoundError(stats_path)
        stats = np.load(stats_path)
        self.proprio_mean = stats["mean"].astype(np.float32)
        self.proprio_std = np.maximum(stats["std"].astype(np.float32), 1e-4)

    def _text_token(self, row_idx):
        text_idx = int(self.text_indices[int(row_idx)])
        return np.asarray(self.text_features[text_idx], dtype=np.float32)

    def _proprio_state(self, obs):
        state = obs_to_proprio(obs, self.proprio_mode)
        return ((state - self.proprio_mean) / self.proprio_std).astype(np.float32)

    def _make_batch(self, row_idx, obs, latent_output):
        latent = as_latent_dict(latent_output)
        tokens = np.asarray(latent["tokens"])
        if not np.issubdtype(tokens.dtype, np.floating):
            tokens = tokens.astype(np.float32, copy=False)
        if tokens.ndim == 1:
            tokens = tokens[None, :]
        if tokens.ndim != 2:
            raise ValueError(f"Latent tokens must have shape [D] or [L,D], got {tokens.shape}")
        if self.latent_dim and tokens.shape[-1] != self.latent_dim:
            raise ValueError(f"Latent dim {tokens.shape[-1]} does not match checkpoint latent_dim={self.latent_dim}")
        num_tokens = tokens.shape[0]

        type_ids = np.asarray(latent.get("type_ids", np.full((num_tokens,), 2)), dtype=np.int64)
        view_ids = np.asarray(latent.get("view_ids", np.full((num_tokens,), 3)), dtype=np.int64)
        time_ids = np.asarray(latent.get("time_ids", default_latent_time_ids(num_tokens)), dtype=np.int64)
        if type_ids.shape != (num_tokens,) or view_ids.shape != (num_tokens,) or time_ids.shape != (num_tokens,):
            raise ValueError("Latent id arrays must all have shape [L].")

        return {
            "image_tokens": torch.zeros((1, 0, 1), dtype=torch.float32),
            "image_type_ids": torch.zeros((1, 0), dtype=torch.long),
            "image_view_ids": torch.zeros((1, 0), dtype=torch.long),
            "image_time_ids": torch.zeros((1, 0), dtype=torch.long),
            "text_token": torch.from_numpy(self._text_token(row_idx)[None]),
            "proprio_state": torch.from_numpy(self._proprio_state(obs)[None]),
            "latent_tokens": torch.from_numpy(tokens[None]),
            "latent_type_ids": torch.from_numpy(type_ids[None]),
            "latent_view_ids": torch.from_numpy(view_ids[None]),
            "latent_time_ids": torch.from_numpy(time_ids[None]),
        }

    @torch.inference_mode()
    def sample_action_chunk(self, row_idx, obs, latent_output):
        batch = self._make_batch(row_idx, obs, latent_output)
        if self.head_type == "regression":
            image_tokens = batch["image_tokens"].to(self.device, non_blocking=True)
            text_token = batch["text_token"].to(self.device, non_blocking=True)
            image_type_ids = batch["image_type_ids"].to(self.device, non_blocking=True)
            image_view_ids = batch["image_view_ids"].to(self.device, non_blocking=True)
            image_time_ids = batch["image_time_ids"].to(self.device, non_blocking=True)
            proprio_state = batch["proprio_state"].to(self.device, non_blocking=True)
            latent_tokens = batch["latent_tokens"].to(self.device, non_blocking=True)
            latent_type_ids = batch["latent_type_ids"].to(self.device, non_blocking=True)
            latent_view_ids = batch["latent_view_ids"].to(self.device, non_blocking=True)
            latent_time_ids = batch["latent_time_ids"].to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_enabled):
                pred_norm = self.model.predict_actions(
                    image_tokens,
                    text_token,
                    image_type_ids,
                    image_view_ids,
                    image_time_ids,
                    proprio_state,
                    latent_tokens=latent_tokens,
                    latent_type_ids=latent_type_ids,
                    latent_view_ids=latent_view_ids,
                    latent_time_ids=latent_time_ids,
                )
            pred = pred_norm.float().clone()
            if pred.shape[-1] > 1:
                pred[..., :-1] = pred[..., :-1] * self.std[..., :-1] + self.mean[..., :-1]
            pred[..., -1] = torch.sigmoid(pred[..., -1])
        else:
            pred = self.sampler.sample(
                self.model,
                (1, self.horizon, int(self.cfg["action_dim"])),
                batch,
                self.device,
                self.mean,
                self.std,
                amp_enabled=self.amp_enabled,
                amp_dtype=self.amp_dtype,
            )
            pred[..., -1] = (pred[..., -1] >= 0.5).to(pred.dtype)
        return pred[0].detach().cpu().numpy().astype(np.float32)
