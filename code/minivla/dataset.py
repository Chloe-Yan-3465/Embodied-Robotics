from __future__ import annotations

import bisect
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .normalization import NormalizationStats


@dataclass(frozen=True)
class EpisodeRef:
    path: str
    demo_key: str
    length: int
    suite: str
    task: str
    instruction: str

    @property
    def episode_id(self) -> str:
        return f"{self.suite}/{Path(self.path).name}:{self.demo_key}"


def instruction_from_filename(path: str | Path) -> str:
    stem = Path(path).stem
    if stem.endswith("_demo"):
        stem = stem[: -len("_demo")]
    return stem.replace("_", " ")


def _demo_sort_key(name: str) -> tuple[int, str]:
    try:
        return int(name.rsplit("_", 1)[-1]), name
    except ValueError:
        return 0, name


def discover_episodes(data_root: str | Path) -> tuple[list[EpisodeRef], dict[str, int]]:
    """Scan metadata only; no RGB arrays are read while constructing the index."""
    root = Path(data_root)
    files = sorted(root.glob("libero-*/*.hdf5"))
    if not files:
        raise FileNotFoundError(f"No LIBERO HDF5 files found below {root}")
    episodes: list[EpisodeRef] = []
    total_frames = 0
    for path in files:
        instruction = instruction_from_filename(path)
        with h5py.File(path, "r") as handle:
            if "data" not in handle:
                raise KeyError(f"Missing /data group in {path}")
            for demo_key in sorted(handle["data"].keys(), key=_demo_sort_key):
                length = int(handle["data"][demo_key]["actions"].shape[0])
                episodes.append(
                    EpisodeRef(
                        path=str(path.resolve()),
                        demo_key=demo_key,
                        length=length,
                        suite=path.parent.name,
                        task=path.stem,
                        instruction=instruction,
                    )
                )
                total_frames += length
    return episodes, {
        "files": len(files),
        "demos": len(episodes),
        "frames": total_frames,
    }


def split_episodes(
    episodes: Sequence[EpisodeRef], val_ratio: float, seed: int
) -> tuple[list[EpisodeRef], list[EpisodeRef]]:
    """Reproducibly split whole episodes, stratified by individual task."""
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1)")
    by_task: dict[str, list[EpisodeRef]] = defaultdict(list)
    for episode in episodes:
        by_task[episode.task].append(episode)
    rng = random.Random(seed)
    train: list[EpisodeRef] = []
    val: list[EpisodeRef] = []
    for task in sorted(by_task):
        group = list(by_task[task])
        rng.shuffle(group)
        count = int(round(len(group) * val_ratio))
        if val_ratio > 0 and count == 0:
            count = 1
        val.extend(group[:count])
        train.extend(group[count:])
    return train, val


def apply_libero_image_orientation(
    image: np.ndarray, *, rotate_180: bool
) -> np.ndarray:
    """Apply the explicitly configured LIBERO HDF5 camera convention."""
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"Expected an HWC RGB image, got shape {array.shape}")
    if rotate_180:
        array = array[::-1, ::-1, :]
    return np.ascontiguousarray(array)


class LiberoHDF5Dataset(Dataset[dict[str, object]]):
    """Lazy HDF5 dataset with process-local, reusable read handles.

    The compact cumulative-offset index represents every (episode, timestep)
    without allocating 200k Python tuples. Handles are opened on first access in
    each DataLoader worker and are explicitly removed when the dataset is pickled
    by Windows' spawn multiprocessing.
    """

    def __init__(
        self,
        episodes: Sequence[EpisodeRef],
        tokenizer: object,
        stats: NormalizationStats,
        *,
        action_horizon: int = 16,
        max_text_length: int = 32,
        image_mean: Sequence[float] = (0.485, 0.456, 0.406),
        image_std: Sequence[float] = (0.229, 0.224, 0.225),
        libero_rotate_180: bool = False,
    ) -> None:
        if not episodes:
            raise ValueError("Dataset needs at least one episode")
        self.episodes = list(episodes)
        self.stats = stats
        self.action_horizon = action_horizon
        self.max_text_length = max_text_length
        self.libero_rotate_180 = libero_rotate_180
        self.image_mean = torch.tensor(image_mean, dtype=torch.float32).view(3, 1, 1)
        self.image_std = torch.tensor(image_std, dtype=torch.float32).view(3, 1, 1)
        self._offsets = [0]
        self._task_ranges: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for episode in self.episodes:
            start = self._offsets[-1]
            self._task_ranges[episode.task].append((start, episode.length))
            self._offsets.append(start + episode.length)
        self._token_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for instruction in sorted({ep.instruction for ep in self.episodes}):
            tokens = tokenizer(
                instruction,
                max_length=max_text_length,
                padding="max_length",
                truncation=True,
                return_attention_mask=True,
            )
            self._token_cache[instruction] = (
                np.asarray(tokens["input_ids"], dtype=np.int64),
                np.asarray(tokens["attention_mask"], dtype=np.int64),
            )
        self._handles: dict[str, h5py.File] = {}
        self._handle_pid = os.getpid()

    @property
    def task_ranges(self) -> dict[str, list[tuple[int, int]]]:
        return dict(self._task_ranges)

    def __len__(self) -> int:
        return self._offsets[-1]

    def _locate(self, index: int) -> tuple[EpisodeRef, int]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        episode_index = bisect.bisect_right(self._offsets, index) - 1
        return self.episodes[episode_index], index - self._offsets[episode_index]

    def _file(self, path: str) -> h5py.File:
        pid = os.getpid()
        if pid != self._handle_pid:
            self.close()
            self._handle_pid = pid
        if path not in self._handles:
            self._handles[path] = h5py.File(path, "r")
        return self._handles[path]

    def _image(self, value: np.ndarray) -> torch.Tensor:
        oriented = apply_libero_image_orientation(
            value, rotate_180=self.libero_rotate_180
        )
        image = torch.from_numpy(oriented).permute(2, 0, 1).float()
        image = image.div_(255.0)
        return (image - self.image_mean) / self.image_std

    def __getitem__(self, index: int) -> dict[str, object]:
        episode, timestep = self._locate(index)
        demo = self._file(episode.path)["data"][episode.demo_key]
        obs = demo["obs"]
        state_array = np.concatenate(
            [obs["joint_states"][timestep], obs["gripper_states"][timestep]], axis=0
        ).astype(np.float32, copy=False)
        state = self.stats.normalize_state(torch.from_numpy(state_array.copy()))

        stop = min(timestep + self.action_horizon, episode.length)
        valid = stop - timestep
        actions_np = np.asarray(demo["actions"][timestep:stop], dtype=np.float32)
        if valid < self.action_horizon:
            final_action = np.asarray(demo["actions"][episode.length - 1], dtype=np.float32)
            padding = np.repeat(final_action[None, :], self.action_horizon - valid, axis=0)
            actions_np = np.concatenate([actions_np, padding], axis=0)
        actions = self.stats.normalize_action(torch.from_numpy(actions_np.copy()))
        action_mask = torch.arange(self.action_horizon) < valid
        input_ids, attention_mask = self._token_cache[episode.instruction]
        return {
            "base_rgb": self._image(obs["agentview_rgb"][timestep]),
            "wrist_rgb": self._image(obs["eye_in_hand_rgb"][timestep]),
            "state": state,
            "input_ids": torch.from_numpy(input_ids.copy()),
            "attention_mask": torch.from_numpy(attention_mask.copy()),
            "actions": actions,
            "action_mask": action_mask,
            "instruction": episode.instruction,
            "episode_id": episode.episode_id,
            "timestep": timestep,
        }

    def close(self) -> None:
        for handle in getattr(self, "_handles", {}).values():
            try:
                handle.close()
            except Exception:
                pass
        self._handles = {}

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["_handles"] = {}
        state["_handle_pid"] = -1
        return state

    def __del__(self) -> None:
        self.close()


class HierarchicalSampler(Sampler[int]):
    """Draw uniformly from task, then episode, then timestep."""

    def __init__(self, dataset: LiberoHDF5Dataset, seed: int, num_samples: int | None = None):
        self.ranges = dataset.task_ranges
        self.tasks = sorted(self.ranges)
        self.seed = seed
        self.epoch = 0
        self.num_samples = len(dataset) if num_samples is None else num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        rng = random.Random(self.seed + self.epoch)
        for _ in range(self.num_samples):
            task = rng.choice(self.tasks)
            start, length = rng.choice(self.ranges[task])
            yield start + rng.randrange(length)
