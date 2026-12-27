"""Raw pilot HDF5 -> Mini-VLA training samples; never edits the HDF5 file."""

from __future__ import annotations

import bisect
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from minivla.normalization import NormalizationStats


# These are the released LiberoHDF5Dataset image defaults. There is no shared
# image-normalization helper in the released Mini-VLA source.
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
ACTION_HORIZON = 16
MAX_TEXT_LENGTH = 32


@dataclass(frozen=True)
class PilotEpisode:
    episode_id: str
    length: int  # Number of executed actions, not observation frames.
    suite: str
    instruction: str


class DownstreamPilotDataset(Dataset[dict[str, object]]):
    """One anchor for every real action index, with masked final-action padding."""

    def __init__(
        self,
        hdf5_path: str | Path,
        *,
        tokenizer: object,
        stats: NormalizationStats,
        episode_ids: Sequence[str] | None = None,
        action_horizon: int = ACTION_HORIZON,
    ) -> None:
        if action_horizon <= 0:
            raise ValueError("action_horizon must be positive")
        self.action_horizon = int(action_horizon)
        self.hdf5_path = str(Path(hdf5_path).resolve())
        self.stats = stats
        self.image_mean = torch.tensor(IMAGE_MEAN, dtype=torch.float32).view(3, 1, 1)
        self.image_std = torch.tensor(IMAGE_STD, dtype=torch.float32).view(3, 1, 1)
        self.episodes: list[PilotEpisode] = []
        requested = None if episode_ids is None else tuple(episode_ids)
        if requested is not None and len(set(requested)) != len(requested):
            raise ValueError("episode_ids contains duplicates")
        with h5py.File(self.hdf5_path, "r") as handle:
            groups = handle["episodes"]
            keys = tuple(sorted(groups)) if requested is None else requested
            for episode_id in keys:
                if episode_id not in groups:
                    raise KeyError(f"Unknown pilot episode: {episode_id}")
                group = groups[episode_id]
                length = int(group["action"].shape[0])
                if length < 1 or group["state"].shape[0] != length + 1:
                    raise ValueError(f"Invalid action/observation length: {episode_id}")
                self.episodes.append(
                    PilotEpisode(
                        episode_id=episode_id,
                        length=length,
                        suite=str(group.attrs["suite"]),
                        instruction=str(group.attrs["language"]),
                    )
                )
        if not self.episodes:
            raise ValueError("Dataset requires at least one episode")
        self._offsets = [0]
        for episode in self.episodes:
            self._offsets.append(self._offsets[-1] + episode.length)
        self._tokens: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for instruction in sorted({episode.instruction for episode in self.episodes}):
            tokens = tokenizer(
                instruction,
                max_length=MAX_TEXT_LENGTH,
                padding="max_length",
                truncation=True,
                return_attention_mask=True,
            )
            input_ids = np.asarray(tokens["input_ids"], dtype=np.int64)
            attention_mask = np.asarray(tokens["attention_mask"], dtype=np.int64)
            if input_ids.shape != (MAX_TEXT_LENGTH,) or attention_mask.shape != (
                MAX_TEXT_LENGTH,
            ):
                raise ValueError("Tokenizer did not return 32-token padded inputs")
            self._tokens[instruction] = (input_ids, attention_mask)
        self._handle: h5py.File | None = None
        self._handle_pid = -1

    def __len__(self) -> int:
        return self._offsets[-1]

    def locate(self, index: int) -> tuple[PilotEpisode, int]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        episode_index = bisect.bisect_right(self._offsets, index) - 1
        return self.episodes[episode_index], index - self._offsets[episode_index]

    def anchor_index(self, episode_id: str, timestep: int) -> int:
        for index, episode in enumerate(self.episodes):
            if episode.episode_id == episode_id:
                if not 0 <= timestep < episode.length:
                    raise IndexError(
                        f"{episode_id}: action anchor {timestep} outside [0,{episode.length - 1}]"
                    )
                return self._offsets[index] + timestep
        raise KeyError(episode_id)

    def _file(self) -> h5py.File:
        pid = os.getpid()
        if self._handle is None or self._handle_pid != pid:
            self.close()
            self._handle = h5py.File(self.hdf5_path, "r")
            self._handle_pid = pid
        return self._handle

    def _image(self, raw: np.ndarray) -> torch.Tensor:
        image = np.asarray(raw)
        if image.dtype != np.uint8 or image.shape != (128, 128, 3):
            raise ValueError(f"Expected raw uint8 HWC RGB [128,128,3], got {image.shape}")
        # Native downstream MuJoCo orientation: deliberately NO rotate180.
        chw = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()
        return (chw.div_(255.0) - self.image_mean) / self.image_std

    def __getitem__(self, index: int) -> dict[str, object]:
        episode, timestep = self.locate(index)
        group = self._file()["episodes"][episode.episode_id]
        stop = min(timestep + self.action_horizon, episode.length)
        valid = stop - timestep
        if valid < 1:
            raise RuntimeError("Terminal observation cannot be an action anchor")
        action = np.asarray(group["action"][timestep:stop], dtype=np.float32)
        if valid < self.action_horizon:
            final_real_action = np.asarray(group["action"][episode.length - 1], dtype=np.float32)
            padding = np.repeat(final_real_action[None, :], self.action_horizon - valid, axis=0)
            action = np.concatenate((action, padding), axis=0)
        if action.shape != (self.action_horizon, 7):
            raise RuntimeError("Malformed action chunk")
        state = np.asarray(group["state"][timestep], dtype=np.float32)
        input_ids, attention_mask = self._tokens[episode.instruction]
        return {
            "base_rgb": self._image(group["base_rgb"][timestep]),
            "wrist_rgb": self._image(group["wrist_rgb"][timestep]),
            "state": self.stats.normalize_state(torch.from_numpy(state.copy())),
            "input_ids": torch.from_numpy(input_ids.copy()),
            "attention_mask": torch.from_numpy(attention_mask.copy()),
            "actions": self.stats.normalize_action(torch.from_numpy(action.copy())),
            "action_mask": torch.arange(self.action_horizon) < valid,
            "instruction": episode.instruction,
            "episode_id": episode.episode_id,
            "timestep": timestep,
        }

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle is not None:
            handle.close()
        self._handle = None
        self._handle_pid = -1

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["_handle"] = None
        state["_handle_pid"] = -1
        return state

    def __del__(self) -> None:
        self.close()
