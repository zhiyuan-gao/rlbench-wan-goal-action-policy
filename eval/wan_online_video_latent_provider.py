#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKER = REPO_ROOT / "eval" / "wan_online_hidden_worker.py"
DEFAULT_PYTHON = Path("/raid/home/than/miniforge3/envs/flux-kontext/bin/python")
DEFAULT_BASE_MODEL = Path(
    "/raid/home/than/zhiyuan/finetrainers/pretrained_models/"
    "Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers"
)
DEFAULT_LORA_DIR = Path("/raid/home/than/zhiyuan/corl2026/Rlbench_contact_LoRA")
DEFAULT_TMP_ROOT = Path(
    "/raid/home/than/zhiyuan/corl2026/rlbench_action_model_runs_20260604/"
    "selected10_wallwm_adaptive_h3_wan_n16_meat100/tmp/wan_online_hidden_provider"
)
VIEW_NAMES = ("front", "left_shoulder", "right_shoulder")


def _get(args, key, default=None):
    value = args.get(key, default)
    return default if value is None or value == "" else value


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _as_path(value):
    return None if value is None else Path(value).expanduser().resolve()


class VideoLatentProvider:
    """Live RLBench current images -> Wan FLF hidden tokens.

    The RLBench process usually runs in the action-policy environment, while Wan
    is available in the finetrainers/flux environment. This provider keeps a
    persistent subprocess worker alive, so Wan is loaded once and every policy
    step sends only the live current RGB views plus the oracle event-goal image
    paths from sample_index.jsonl.
    """

    required_obs_views = VIEW_NAMES

    def __init__(self, **kwargs):
        self.args = dict(kwargs)
        self.python = _as_path(_get(self.args, "python", DEFAULT_PYTHON))
        self.worker = _as_path(_get(self.args, "worker", DEFAULT_WORKER))
        self.tmp_root = _as_path(_get(self.args, "tmp_root", DEFAULT_TMP_ROOT))
        self.base_model = _as_path(_get(self.args, "base_model", DEFAULT_BASE_MODEL))
        self.lora_dir = _as_path(_get(self.args, "lora_dir", DEFAULT_LORA_DIR))
        self.tmp_root.mkdir(parents=True, exist_ok=True)

        self.height = int(_get(self.args, "height", 256))
        self.view_width = int(_get(self.args, "view_width", 256))
        self.num_views = int(_get(self.args, "num_views", 3))
        self.num_frames = int(_get(self.args, "num_frames", 21))
        self.num_inference_steps = int(_get(self.args, "num_inference_steps", 1))
        self.guidance_scale = float(_get(self.args, "guidance_scale", 1.0))
        self.lora_scale = float(_get(self.args, "lora_scale", 1.0))
        self.block_index = int(_get(self.args, "block_index", 20))
        self.dtype = str(_get(self.args, "dtype", "bf16"))
        self.save_dtype = str(_get(self.args, "save_dtype", "fp16"))
        self.device_map = str(_get(self.args, "device_map", "balanced"))
        self.prompt_field = str(_get(self.args, "prompt_field", "description"))
        self.seed = int(_get(self.args, "seed", 0))
        self.cleanup = _as_bool(_get(self.args, "cleanup", "1"), default=True)

        self.request_count = 0
        self.proc: Optional[subprocess.Popen] = None

    def _worker_cmd(self):
        return [
            str(self.python),
            str(self.worker),
            "--base-model",
            str(self.base_model),
            "--lora-dir",
            str(self.lora_dir),
            "--block-index",
            str(self.block_index),
            "--height",
            str(self.height),
            "--view-width",
            str(self.view_width),
            "--num-views",
            str(self.num_views),
            "--num-frames",
            str(self.num_frames),
            "--num-inference-steps",
            str(self.num_inference_steps),
            "--guidance-scale",
            str(self.guidance_scale),
            "--lora-scale",
            str(self.lora_scale),
            "--dtype",
            self.dtype,
            "--save-dtype",
            self.save_dtype,
            "--device-map",
            self.device_map,
            "--prompt-field",
            self.prompt_field,
            "--seed",
            str(self.seed),
        ]

    def _start_worker(self):
        if not self.python.exists():
            raise FileNotFoundError(f"Wan worker python not found: {self.python}")
        if not self.worker.exists():
            raise FileNotFoundError(f"Wan worker script not found: {self.worker}")
        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        # The RLBench process needs a custom PYTHONPATH for PyRep/RLBench, but
        # the Wan worker runs in a different conda env. Inheriting that path can
        # make the worker import binary packages (e.g. NumPy) from the wrong env.
        env.pop("PYTHONPATH", None)
        self.proc = subprocess.Popen(
            self._worker_cmd(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            env=env,
        )

    def _request_paths(self, row_idx):
        stamp = f"{int(time.time() * 1000)}_{os.getpid()}_{self.request_count:06d}_row{int(row_idx):06d}"
        input_npz = self.tmp_root / f"{stamp}.npz"
        output_npy = self.tmp_root / f"{stamp}_tokens.npy"
        return input_npz, output_npy

    def _write_request(self, input_npz, images, record):
        views = []
        for name in VIEW_NAMES[: self.num_views]:
            if name not in images:
                raise KeyError(f"Missing required live RLBench view {name}; available={sorted(images)}")
            frame = np.asarray(images[name])
            if frame.dtype != np.uint8:
                if np.nanmax(frame) <= 1.0:
                    frame = frame * 255.0
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            views.append(frame[..., :3])
        np.savez_compressed(
            input_npz,
            current_views=np.stack(views, axis=0),
            record_json=json.dumps(record),
        )

    def has_row(self, row_idx):
        return True

    def encode(self, obs, images, record):
        if self.proc is None:
            self._start_worker()
        elif self.proc.poll() is not None:
            raise RuntimeError(f"Wan online hidden worker exited early; returncode={self.proc.returncode}")

        row_idx = int(record.get("row_idx", self.request_count))
        input_npz, output_npy = self._request_paths(row_idx)
        self._write_request(input_npz, images, record)

        payload = {
            "input_npz": input_npz.as_posix(),
            "output_npy": output_npy.as_posix(),
            "row_idx": int(row_idx),
        }
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Wan online hidden worker exited without response; returncode={self.proc.poll()}")
        result = json.loads(line)
        if not result.get("ok"):
            raise RuntimeError(f"Wan online hidden worker failed: {result.get('error')}\n{result.get('traceback', '')}")

        tokens = np.load(result["tokens_path"], mmap_mode=None)
        self.request_count += 1
        if self.cleanup:
            for path in (input_npz, Path(result["tokens_path"])):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
        return {
            "tokens": tokens,
            "type_ids": np.asarray(result["type_ids"], dtype=np.int64),
            "view_ids": np.asarray(result["view_ids"], dtype=np.int64),
            "time_ids": np.asarray(result["time_ids"], dtype=np.int64),
        }

    def close(self):
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                self.proc.stdin.write(json.dumps({"command": "shutdown"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
        finally:
            self.proc = None

    def __del__(self):
        self.close()


def create_provider(args):
    return VideoLatentProvider(**args)
