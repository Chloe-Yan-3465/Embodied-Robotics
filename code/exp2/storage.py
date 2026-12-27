from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


def save_episode(path: Path, images: np.ndarray, actions: np.ndarray, seed: int, task: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if images.dtype != np.uint8 or images.ndim != 5:
        raise ValueError(f"images must be uint8 [T,V,H,W,C], got {images.dtype} {images.shape}")
    if actions.dtype != np.float32 or actions.shape != (len(images), 7):
        raise ValueError(f"actions must be float32 [T,7], got {actions.dtype} {actions.shape}")
    np.savez_compressed(path, images=images, actions=actions, seed=np.int64(seed), task=np.asarray(task))


def write_manifest(
    split_dir: Path, task: str, camera_names: tuple[str, ...], image_size: int, scenario: str
) -> None:
    episodes = sorted(split_dir.glob("episode_*.npz"))
    lengths = []
    for path in episodes:
        with np.load(path, allow_pickle=False) as episode:
            lengths.append(int(len(episode["actions"])))
    manifest = {
        "format": "exp2-visual-bc-v1",
        "task": task,
        "scenario": scenario,
        "cameras": list(camera_names),
        "image_size": image_size,
        "episodes": len(episodes),
        "transitions": int(sum(lengths)),
        "episode_lengths": lengths,
    }
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


class EpisodeDataset(Dataset):
    """Lazy per-episode dataset with frame stacking built at read time."""

    def __init__(self, split_dir: str | Path, frame_stack: int = 1, cache_episodes: int = 1):
        self.split_dir = Path(split_dir)
        self.frame_stack = int(frame_stack)
        if self.frame_stack < 1:
            raise ValueError("frame_stack must be at least 1")
        self.paths = sorted(self.split_dir.glob("episode_*.npz"))
        if not self.paths:
            raise FileNotFoundError(f"No episode_*.npz files found in {self.split_dir}")
        self.lengths = []
        for path in self.paths:
            with np.load(path, allow_pickle=False) as episode:
                images = episode["images"]
                actions = episode["actions"]
                if images.ndim != 5 or images.shape[-1] != 3 or len(images) != len(actions):
                    raise ValueError(f"Invalid aligned episode file: {path}")
                self.lengths.append(len(actions))
        self.offsets = np.cumsum([0, *self.lengths])
        self.cache_episodes = max(1, int(cache_episodes))
        self._cache: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def __len__(self):
        return int(self.offsets[-1])

    def _load_episode(self, episode_idx: int):
        cached = self._cache.pop(episode_idx, None)
        if cached is None:
            with np.load(self.paths[episode_idx], allow_pickle=False) as episode:
                cached = (episode["images"].copy(), episode["actions"].astype(np.float32, copy=True))
        self._cache[episode_idx] = cached
        while len(self._cache) > self.cache_episodes:
            self._cache.popitem(last=False)
        return cached

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode_idx = int(np.searchsorted(self.offsets, index, side="right") - 1)
        step_idx = int(index - self.offsets[episode_idx])
        images, actions = self._load_episode(episode_idx)
        frame_indices = np.maximum(np.arange(step_idx - self.frame_stack + 1, step_idx + 1), 0)
        frames = images[frame_indices]
        frames = frames.transpose(1, 0, 4, 2, 3)
        views, stack, channels, height, width = frames.shape
        frames = frames.reshape(views, stack * channels, height, width)
        image_tensor = torch.from_numpy(frames.copy()).float().div_(255.0)
        action_tensor = torch.from_numpy(actions[step_idx].copy())
        return image_tensor, action_tensor


class EpisodeBatchSampler(Sampler[list[int]]):
    """Shuffle episodes and steps while keeping each batch inside one compressed file."""

    def __init__(self, dataset: EpisodeDataset, batch_size: int, shuffle: bool, seed: int = 0):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.generator = torch.Generator().manual_seed(seed)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")

    def __len__(self):
        return sum((length + self.batch_size - 1) // self.batch_size for length in self.dataset.lengths)

    def __iter__(self):
        episode_order = torch.arange(len(self.dataset.lengths))
        if self.shuffle:
            episode_order = episode_order[torch.randperm(len(episode_order), generator=self.generator)]
        for episode_idx_tensor in episode_order:
            episode_idx = int(episode_idx_tensor)
            start = int(self.dataset.offsets[episode_idx])
            length = self.dataset.lengths[episode_idx]
            indices = torch.arange(start, start + length)
            if self.shuffle:
                indices = indices[torch.randperm(length, generator=self.generator)]
            for offset in range(0, length, self.batch_size):
                yield indices[offset : offset + self.batch_size].tolist()
