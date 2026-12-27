from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from transformers import ResNetModel  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()


class SpatialResNetEncoder(nn.Module):
    """Local pretrained ResNet18 returning projected spatial tokens.

    `feature_stage=3` means the third 1-indexed residual stage. For a 128x128
    input this is [B, 256, 8, 8], i.e. 64 tokens rather than the final 16.
    """

    def __init__(
        self,
        path: str | Path,
        d_model: int = 256,
        image_size: int = 128,
        feature_stage: int = 3,
    ) -> None:
        super().__init__()
        self.backbone = ResNetModel.from_pretrained(str(path), local_files_only=True)
        if feature_stage < 1 or feature_stage > len(self.backbone.config.hidden_sizes):
            raise ValueError("feature_stage is a 1-indexed ResNet residual stage")
        self.feature_stage = feature_stage
        channels = int(self.backbone.config.hidden_sizes[feature_stage - 1])
        self.projection = nn.Linear(channels, d_model)
        with torch.no_grad():
            was_training = self.backbone.training
            self.backbone.eval()
            probe = torch.zeros(1, 3, image_size, image_size)
            outputs = self.backbone(
                pixel_values=probe, output_hidden_states=True, return_dict=True
            )
            feature = outputs.hidden_states[feature_stage]
            if was_training:
                self.backbone.train()
        self.grid_size = (int(feature.shape[-2]), int(feature.shape[-1]))
        self.spatial_position = nn.Parameter(
            torch.zeros(1, self.grid_size[0], self.grid_size[1], d_model)
        )
        nn.init.trunc_normal_(self.spatial_position, std=0.02)

    @property
    def num_tokens(self) -> int:
        return self.grid_size[0] * self.grid_size[1]

    def _position(self, height: int, width: int) -> torch.Tensor:
        position = self.spatial_position
        if (height, width) != self.grid_size:
            position = F.interpolate(
                position.permute(0, 3, 1, 2),
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            ).permute(0, 2, 3, 1)
        return position.reshape(1, height * width, -1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(
            pixel_values=pixel_values, output_hidden_states=True, return_dict=True
        )
        feature = outputs.hidden_states[self.feature_stage]
        batch, channels, height, width = feature.shape
        tokens = feature.reshape(batch, channels, height * width).transpose(1, 2)
        return self.projection(tokens) + self._position(height, width).to(tokens.dtype)
