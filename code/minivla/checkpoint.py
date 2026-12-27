from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .normalization import NormalizationStats


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scheduler: Any | None,
    step: int,
    epoch: int,
    config: dict[str, Any],
    stats: NormalizationStats,
    best_val_macro: float | None = None,
    early_stopping_bad_validations: int = 0,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": None if optimizer is None else optimizer.state_dict(),
        "scheduler_state_dict": None if scheduler is None else scheduler.state_dict(),
        "step": step,
        "epoch": epoch,
        "model_config": dict(config),
        "normalization_stats": stats.to_dict(),
        "language_model_path": config.get("bert_path"),
        "vision_model_path": config.get("resnet_path"),
        "best_val_macro": best_val_macro,
        "early_stopping_bad_validations": early_stopping_bad_validations,
    }
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint


def restore_best_val_macro(checkpoint: dict[str, Any]) -> float:
    """Read best metric while remaining compatible with older checkpoints."""
    value = checkpoint.get("best_val_macro")
    if value is None:
        return float("inf")
    value = float(value)
    return value if math.isfinite(value) else float("inf")


def save_best_checkpoint_if_improved(
    path: str | Path,
    *,
    current_val_macro: float,
    best_val_macro: float,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scheduler: Any | None,
    step: int,
    epoch: int,
    config: dict[str, Any],
    stats: NormalizationStats,
    early_stopping_bad_validations: int = 0,
) -> tuple[float, bool]:
    """Atomically overwrite best.pt only for a finite strict improvement."""
    if not math.isfinite(current_val_macro) or current_val_macro >= best_val_macro:
        return best_val_macro, False
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        step=step,
        epoch=epoch,
        config=config,
        stats=stats,
        best_val_macro=current_val_macro,
        early_stopping_bad_validations=early_stopping_bad_validations,
    )
    return current_val_macro, True


def read_checkpoint_metadata(
    path: str | Path, map_location: str | torch.device = "cpu"
) -> tuple[dict[str, Any], NormalizationStats]:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    return checkpoint["model_config"], NormalizationStats.from_dict(
        checkpoint["normalization_stats"]
    )


def export_finetuning_checkpoint(
    source: str | Path,
    destination: str | Path,
    *,
    selection_metric: dict[str, Any],
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export model/config/stats metadata without optimizer or scheduler state."""
    source_path = Path(source).resolve()
    destination_path = Path(destination).resolve()
    if destination_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite {destination_path}; pass overwrite=True explicitly"
        )
    checkpoint = torch.load(source_path, map_location="cpu", weights_only=False)
    required = {
        "model_state_dict",
        "model_config",
        "normalization_stats",
        "step",
        "language_model_path",
        "vision_model_path",
    }
    missing = required - set(checkpoint)
    if missing:
        raise KeyError(f"Source checkpoint is missing fields: {sorted(missing)}")
    payload = {
        "format": "mini-vla-finetuning-base",
        "format_version": 1,
        "model_state_dict": checkpoint["model_state_dict"],
        "model_config": checkpoint["model_config"],
        "normalization_stats": checkpoint["normalization_stats"],
        "language_model_path": checkpoint["language_model_path"],
        "vision_model_path": checkpoint["vision_model_path"],
        "step": int(checkpoint["step"]),
        "epoch": int(checkpoint.get("epoch", 0)),
        "pretraining_step": int(checkpoint["step"]),
        "pretraining_epoch": int(checkpoint.get("epoch", 0)),
        "source_checkpoint": str(source_path),
        "selection_metric": dict(selection_metric),
        "image_preprocessing": {
            "libero_agentview_rgb": (
                "rotate180"
                if checkpoint["model_config"].get("libero_rotate_180", False)
                else "raw"
            ),
            "libero_eye_in_hand_rgb": (
                "rotate180"
                if checkpoint["model_config"].get("libero_rotate_180", False)
                else "raw"
            ),
            "libero_rotate_180": bool(
                checkpoint["model_config"].get("libero_rotate_180", False)
            ),
            "operation": (
                "np.ascontiguousarray(image[::-1, ::-1, :])"
                if checkpoint["model_config"].get("libero_rotate_180", False)
                else None
            ),
            "application_point": "before CHW tensor conversion and ImageNet normalization",
        },
        "flow_matching": {
            "time_sampling": checkpoint["model_config"].get(
                "flow_time_sampling", "noisy_beta"
            ),
            "time_sampling_parameters": (
                {"beta_alpha": 1.5, "beta_beta": 1.0}
                if checkpoint["model_config"].get(
                    "flow_time_sampling", "noisy_beta"
                )
                == "noisy_beta"
                else {}
            ),
            "time_transformation": (
                "u=torch.rand; z=u**(1/1.5); t=1-z"
                if checkpoint["model_config"].get(
                    "flow_time_sampling", "noisy_beta"
                )
                == "noisy_beta"
                else "t=torch.rand"
            ),
            "interpolation": "x_t=(1-t)*epsilon+t*clean_action",
            "velocity_target": "clean_action-epsilon",
        },
    }
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination_path.with_suffix(destination_path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination_path)
    return payload
