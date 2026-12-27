from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class TrainConfig:
    data_root: str = "data/libero"
    bert_path: str = "assets/pretrained/bert-mini"
    resnet_path: str = "assets/pretrained/resnet-18"
    stats_path: str = "data/libero/libero_stats.json"
    image_size: int = 128
    max_text_length: int = 32
    d_model: int = 256
    obs_layers: int = 4
    action_layers: int = 6
    num_heads: int = 4
    ffn_ratio: int = 4
    dropout: float = 0.1
    vision_feature_stage: int = 3
    state_dim: int = 9
    action_dim: int = 7
    action_horizon: int = 16
    flow_time_sampling: str = "noisy_beta"
    libero_rotate_180: bool = False
    batch_size: int = 8
    num_workers: int = 4
    gradient_accumulation_steps: int = 4
    sampling_strategy: str = "hierarchical"
    backbone_lr: float = 1e-5
    new_module_lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_steps: int = 100000
    epochs: int = 100
    mixed_precision: bool = True
    grad_clip_norm: float = 1.0
    val_ratio: float = 0.05
    val_batches: int = 50
    val_samples_per_task: int = 32
    seed: int = 42
    validation_seed: int = 2026
    validation_flow_input_mode: str = "dataset_index"
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    log_interval: int = 20
    val_interval: int = 1000
    early_stopping_patience: int = 0
    save_interval: int = 5000
    num_flow_steps: int = 5
    freeze_vision: bool = False
    freeze_language: bool = False

    def validate(self) -> None:
        if self.d_model % self.num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        if self.action_horizon <= 0 or self.action_dim != 7 or self.state_dim != 9:
            raise ValueError("Mini-VLA requires horizon > 0, action_dim=7, state_dim=9")
        if not 0.0 < self.val_ratio < 1.0:
            raise ValueError("val_ratio must be in (0, 1)")
        if self.sampling_strategy not in {"hierarchical", "timesteps"}:
            raise ValueError("sampling_strategy must be hierarchical or timesteps")
        if self.flow_time_sampling not in {
            "uniform",
            "noisy_beta",
            "noisy_beta_flat",
            "low_t_focus",
        }:
            raise ValueError(
                "flow_time_sampling must be uniform, noisy_beta, noisy_beta_flat "
                "or low_t_focus"
            )
        if self.validation_flow_input_mode not in {
            "dataset_index",
            "historical_plan_order",
        }:
            raise ValueError(
                "validation_flow_input_mode must be dataset_index or "
                "historical_plan_order"
            )
        for name in (
            "batch_size",
            "gradient_accumulation_steps",
            "max_steps",
            "epochs",
            "log_interval",
            "val_interval",
            "val_samples_per_task",
            "save_interval",
            "num_flow_steps",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.num_workers < 0 or self.val_batches <= 0:
            raise ValueError("num_workers must be nonnegative and val_batches positive")
        if self.validation_seed < 0:
            raise ValueError("validation_seed must be nonnegative")
        if self.early_stopping_patience < 0:
            raise ValueError("early_stopping_patience must be nonnegative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> TrainConfig:
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        values = yaml.safe_load(handle) or {}
    allowed = {field.name for field in fields(TrainConfig)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    config = TrainConfig(**values)
    root = path.parent.parent
    for name in (
        "data_root",
        "bert_path",
        "resnet_path",
        "stats_path",
        "checkpoint_dir",
        "log_dir",
    ):
        value = Path(getattr(config, name))
        if not value.is_absolute():
            setattr(config, name, str((root / value).resolve()))
    config.validate()
    return config
