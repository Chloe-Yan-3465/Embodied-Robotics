from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch.utils.data import Dataset


ABLATION_CONDITIONS = (
    "full",
    "no_base_camera",
    "no_wrist_camera",
    "no_vision",
    "shuffled_vision",
    "no_language",
    "shuffled_language",
    "no_state",
    "raw_orientation_mismatch",
)


def build_cross_task_index_map(
    task_ranges: Mapping[str, Sequence[tuple[int, int]]], *, seed: int
) -> tuple[int, ...]:
    """Map every index to a deterministic source from a different task."""
    if len(task_ranges) < 2:
        raise ValueError("Cross-task shuffling needs at least two tasks")
    rng = random.Random(seed)
    tasks = sorted(task_ranges)
    rng.shuffle(tasks)
    indices_by_task = {
        task: [
            index
            for start, length in task_ranges[task]
            for index in range(start, start + length)
        ]
        for task in tasks
    }
    if any(not indices for indices in indices_by_task.values()):
        raise ValueError("Every task needs at least one index")
    dataset_size = max(
        index for indices in indices_by_task.values() for index in indices
    ) + 1
    mapping = [-1] * dataset_size
    for task_position, target_task in enumerate(tasks):
        source_task = tasks[(task_position + 1) % len(tasks)]
        source_indices = indices_by_task[source_task]
        offset = rng.randrange(len(source_indices))
        for local_position, target_index in enumerate(indices_by_task[target_task]):
            mapping[target_index] = source_indices[
                (local_position + offset) % len(source_indices)
            ]
    if any(index < 0 for index in mapping):
        raise ValueError("Task ranges do not cover a compact dataset index")
    return tuple(mapping)


class ModalityAblationDataset(Dataset[dict[str, Any]]):
    """Evaluation-only view that changes observations while preserving targets."""

    def __init__(
        self,
        dataset: Dataset[dict[str, Any]],
        *,
        condition: str,
        shuffled_indices: Sequence[int] | None = None,
        empty_input_ids: torch.Tensor | None = None,
        empty_attention_mask: torch.Tensor | None = None,
    ) -> None:
        if condition not in ABLATION_CONDITIONS:
            raise ValueError(f"Unknown modality condition: {condition!r}")
        if condition in {"shuffled_vision", "shuffled_language"}:
            if shuffled_indices is None or len(shuffled_indices) != len(dataset):
                raise ValueError("Shuffled conditions require one source index per sample")
        if condition == "no_language" and (
            empty_input_ids is None or empty_attention_mask is None
        ):
            raise ValueError("No-language evaluation needs valid empty-text tokens")
        self.dataset = dataset
        self.condition = condition
        self.shuffled_indices = (
            None if shuffled_indices is None else tuple(shuffled_indices)
        )
        self.empty_input_ids = empty_input_ids
        self.empty_attention_mask = empty_attention_mask

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = dict(self.dataset[index])
        if self.condition == "no_base_camera":
            sample["base_rgb"] = torch.zeros_like(sample["base_rgb"])
        elif self.condition == "no_wrist_camera":
            sample["wrist_rgb"] = torch.zeros_like(sample["wrist_rgb"])
        elif self.condition == "no_vision":
            sample["base_rgb"] = torch.zeros_like(sample["base_rgb"])
            sample["wrist_rgb"] = torch.zeros_like(sample["wrist_rgb"])
        elif self.condition == "shuffled_vision":
            assert self.shuffled_indices is not None
            source = self.dataset[self.shuffled_indices[index]]
            sample["base_rgb"] = source["base_rgb"]
            sample["wrist_rgb"] = source["wrist_rgb"]
        elif self.condition == "no_language":
            assert self.empty_input_ids is not None
            assert self.empty_attention_mask is not None
            sample["input_ids"] = self.empty_input_ids.clone()
            sample["attention_mask"] = self.empty_attention_mask.clone()
        elif self.condition == "shuffled_language":
            assert self.shuffled_indices is not None
            source = self.dataset[self.shuffled_indices[index]]
            sample["input_ids"] = source["input_ids"]
            sample["attention_mask"] = source["attention_mask"]
        elif self.condition == "no_state":
            sample["state"] = torch.zeros_like(sample["state"])
        elif self.condition == "raw_orientation_mismatch":
            sample["base_rgb"] = torch.flip(sample["base_rgb"], dims=(-2, -1))
            sample["wrist_rgb"] = torch.flip(sample["wrist_rgb"], dims=(-2, -1))
        return sample


def summarize_suites(
    *,
    per_task: Mapping[str, float],
    per_task_counts: Mapping[str, int],
    task_to_suite: Mapping[str, str],
) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[str]] = {}
    for task in per_task:
        grouped.setdefault(task_to_suite[task], []).append(task)
    result: dict[str, dict[str, float | int]] = {}
    for suite, tasks in sorted(grouped.items()):
        sample_count = sum(per_task_counts[task] for task in tasks)
        result[suite] = {
            "tasks": len(tasks),
            "samples": sample_count,
            "macro": sum(per_task[task] for task in tasks) / len(tasks),
            "micro": sum(
                per_task[task] * per_task_counts[task] for task in tasks
            )
            / sample_count,
        }
    return result
