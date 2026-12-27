from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


class NormalizationStats:
    """State/action statistics kept as CPU tensors and moved on demand."""

    def __init__(
        self,
        action_mean: torch.Tensor,
        action_std: torch.Tensor,
        state_mean: torch.Tensor,
        state_std: torch.Tensor,
    ) -> None:
        self.action_mean = torch.as_tensor(action_mean, dtype=torch.float32).cpu()
        self.action_std = torch.as_tensor(action_std, dtype=torch.float32).cpu()
        self.state_mean = torch.as_tensor(state_mean, dtype=torch.float32).cpu()
        self.state_std = torch.as_tensor(state_std, dtype=torch.float32).cpu()
        if self.action_mean.shape != (7,) or self.state_mean.shape != (9,):
            raise ValueError("Expected 7D action and 9D state statistics")
        if torch.any(self.action_std[:6] <= 0) or torch.any(self.state_std <= 0):
            raise ValueError("Normalization standard deviations must be positive")

    @classmethod
    def from_json(cls, path: str | Path) -> "NormalizationStats":
        with Path(path).open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        return cls(
            action_mean=torch.tensor(raw["action"]["mean"]),
            action_std=torch.tensor(raw["action"]["std"]),
            state_mean=torch.tensor(raw["state"]["mean"]),
            state_std=torch.tensor(raw["state"]["std"]),
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "NormalizationStats":
        return cls(
            torch.tensor(raw["action_mean"]),
            torch.tensor(raw["action_std"]),
            torch.tensor(raw["state_mean"]),
            torch.tensor(raw["state_std"]),
        )

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "action_mean": self.action_mean.tolist(),
            "action_std": self.action_std.tolist(),
            "state_mean": self.state_mean.tolist(),
            "state_std": self.state_std.tolist(),
        }

    @staticmethod
    def _on(tensor: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        return tensor.to(device=reference.device, dtype=reference.dtype)

    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        mean = self._on(self.state_mean, state)
        std = self._on(self.state_std, state)
        return (state - mean) / std

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        result = action.clone()
        mean = self._on(self.action_mean[:6], action)
        std = self._on(self.action_std[:6], action)
        result[..., :6] = (action[..., :6] - mean) / std
        result[..., 6] = action[..., 6]  # Binary gripper is deliberately unchanged.
        return result

    def inverse_action(
        self, action: torch.Tensor, *, threshold_gripper: bool = False
    ) -> torch.Tensor:
        result = action.clone()
        mean = self._on(self.action_mean[:6], action)
        std = self._on(self.action_std[:6], action)
        result[..., :6] = action[..., :6] * std + mean
        if threshold_gripper:
            result[..., 6] = torch.where(
                action[..., 6] >= 0,
                torch.ones_like(action[..., 6]),
                -torch.ones_like(action[..., 6]),
            )
        else:
            result[..., 6] = action[..., 6]
        return result
