from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    """Period-based continuous embedding scaled for Flow time in [0, 1]."""

    def __init__(
        self,
        dim: int,
        min_period: float = 0.004,
        max_period: float = 4.0,
    ) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError("Time embedding dimension must be positive")
        if min_period <= 0 or max_period < min_period:
            raise ValueError("Expected 0 < min_period <= max_period")
        self.dim = dim
        self.min_period = min_period
        self.max_period = max_period
        half = dim // 2
        if half:
            fraction = torch.linspace(0.0, 1.0, half, dtype=torch.float32)
            periods = min_period * (max_period / min_period) ** fraction
        else:
            periods = torch.empty(0, dtype=torch.float32)
        # As a buffer, periods follow the module to CUDA once; forward creates no
        # CPU tensors on a CUDA path. It is derived configuration, not checkpoint state.
        self.register_buffer("periods", periods, persistent=False)

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        time = time.reshape(-1)
        if not torch.is_floating_point(time):
            time = time.float()
        periods = self.periods.to(device=time.device, dtype=time.dtype)
        angles = (2.0 * math.pi) * time[:, None] / periods[None, :]
        embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if self.dim % 2:
            padding = torch.zeros(
                time.shape[0], 1, device=time.device, dtype=time.dtype
            )
            embedding = torch.cat([embedding, padding], dim=-1)
        return embedding


class TimeConditioner(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.sinusoidal = SinusoidalTimeEmbedding(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.sinusoidal(time))


def modulate(normalized: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Apply sample-wise adaptive LayerNorm shift and scale."""
    return normalized * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
