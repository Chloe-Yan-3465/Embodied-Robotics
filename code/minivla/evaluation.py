from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset

from .config import TrainConfig
from .dataset import LiberoHDF5Dataset, discover_episodes, split_episodes
from .language import load_local_tokenizer
from .normalization import NormalizationStats
from .validation import ValidationMetrics, ValidationPlan


@dataclass
class HeldOutData:
    dataset: LiberoHDF5Dataset
    corpus_summary: dict[str, int]
    train_episodes: int
    validation_episodes: int

    def close(self) -> None:
        self.dataset.close()


def build_held_out_data(
    config: TrainConfig, stats: NormalizationStats | None = None
) -> HeldOutData:
    """Reconstruct the training run's deterministic episode-level holdout."""
    if stats is None:
        stats = NormalizationStats.from_json(config.stats_path)
    tokenizer = load_local_tokenizer(config.bert_path)
    episodes, summary = discover_episodes(config.data_root)
    train_episodes, validation_episodes = split_episodes(
        episodes, config.val_ratio, config.seed
    )
    dataset = LiberoHDF5Dataset(
        validation_episodes,
        tokenizer,
        stats,
        action_horizon=config.action_horizon,
        max_text_length=config.max_text_length,
        libero_rotate_180=config.libero_rotate_180,
    )
    return HeldOutData(
        dataset=dataset,
        corpus_summary=summary,
        train_episodes=len(train_episodes),
        validation_episodes=len(validation_episodes),
    )


def build_plan_loader(
    dataset: LiberoHDF5Dataset,
    plan: ValidationPlan,
    *,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> DataLoader[Any]:
    return DataLoader(
        Subset(dataset, plan.indices),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )


def validation_metrics_to_dict(metrics: ValidationMetrics) -> dict[str, Any]:
    return {
        "sample_count": metrics.sample_count,
        "macro": metrics.macro,
        "micro": metrics.micro,
        "continuous": metrics.continuous,
        "gripper": metrics.gripper,
        "per_dimension": list(metrics.per_dimension),
        "per_task": metrics.per_task,
        "per_task_counts": metrics.per_task_counts,
    }


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)
