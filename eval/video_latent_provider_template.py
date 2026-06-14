import numpy as np


class VideoLatentProvider:
    """Template for live video-model rollout.

    The evaluator calls:

        provider.encode(obs=obs, images=images, record=record)

    `obs` is the current RLBench observation, `images` is a dict keyed by camera
    view, and `record` is the current oracle interval row from sample_index.jsonl.
    Do not read future GT frames in this provider if you want the video-model
    full-task evaluation.
    """

    def __init__(self, checkpoint=None, latent_dim=512, num_tokens=1, **kwargs):
        self.checkpoint = checkpoint
        self.latent_dim = int(latent_dim)
        self.num_tokens = int(num_tokens)
        # Load your video model here.

    def encode(self, obs, images, record):
        # Replace this stub with video-model inference.
        tokens = np.zeros((self.num_tokens, self.latent_dim), dtype=np.float32)
        return {
            "tokens": tokens,
            "type_ids": np.full((self.num_tokens,), 2, dtype=np.int64),
            "view_ids": np.full((self.num_tokens,), 3, dtype=np.int64),
            "time_ids": np.rint(np.linspace(0, 15, self.num_tokens)).astype(np.int64),
        }


def create_provider(args):
    return VideoLatentProvider(**args)
