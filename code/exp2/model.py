from __future__ import annotations

import torch
from torch import nn


class VisualBCPolicy(nn.Module):
    """Small shared CNN plus MLP for deterministic one-step action prediction."""

    def __init__(self, num_views: int = 2, frame_stack: int = 1, action_dim: int = 7):
        super().__init__()
        self.num_views = int(num_views)
        self.frame_stack = int(frame_stack)
        input_channels = 3 * self.frame_stack
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(512, 192),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(192 * self.num_views, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, action_dim),
            nn.Tanh(),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 5:
            raise ValueError(f"Expected images [B,V,C,H,W], got {tuple(images.shape)}")
        batch, views, channels, height, width = images.shape
        expected_channels = 3 * self.frame_stack
        if views != self.num_views or channels != expected_channels:
            raise ValueError(
                f"Expected {self.num_views} views and {expected_channels} channels, got {views} and {channels}"
            )
        features = self.encoder(images.reshape(batch * views, channels, height, width))
        return self.head(features.reshape(batch, views * features.shape[-1]))


def checkpoint_payload(model, optimizer, epoch, best_val_loss, task, cameras, image_size, frame_stack, scenario):
    return {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "task": task,
        "scenario": scenario,
        "cameras": list(cameras),
        "image_size": int(image_size),
        "frame_stack": int(frame_stack),
        "num_views": len(cameras),
        "action_dim": 7,
        "algorithm": "deterministic_visual_bc_mse",
        "policy_inputs": "rgb_only",
    }
