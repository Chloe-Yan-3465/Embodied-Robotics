from __future__ import annotations

import math
import os
import random
from typing import Any

import numpy as np
import torch
from torch import nn


def force_offline_mode() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def tensor_batch_to_device(
    batch: dict[str, Any], device: torch.device
) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def build_optimizer(
    model: Any,
    *,
    backbone_lr: float,
    new_module_lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    backbone = [parameter for parameter in model.backbone_parameters() if parameter.requires_grad]
    new = [parameter for parameter in model.new_module_parameters() if parameter.requires_grad]
    if not backbone and not new:
        raise ValueError("No trainable parameters")
    groups = []
    if backbone:
        groups.append({"params": backbone, "lr": backbone_lr, "name": "pretrained_backbones"})
    if new:
        groups.append({"params": new, "lr": new_module_lr, "name": "new_modules"})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer, *, warmup_steps: int, max_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    def scale(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(step, 1) / warmup_steps
        progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def module_has_gradient(module: nn.Module) -> bool:
    return any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in module.parameters()
        if parameter.requires_grad
    )
