from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn

from .flow_action_transformer import FlowActionTransformer
from .flow_inference import euler_integrate_flow
from .flow_matching import masked_velocity_mse, sample_flow_matching_path
from .normalization import NormalizationStats
from .observation_encoder import ObservationEncoder


class MiniVLA(nn.Module):
    """Strict observation-encoder / flow-action-decoder Mini-VLA policy."""

    def __init__(
        self,
        *,
        bert_path: str | Path,
        resnet_path: str | Path,
        stats: NormalizationStats,
        d_model: int = 256,
        state_dim: int = 9,
        action_dim: int = 7,
        action_horizon: int = 16,
        flow_time_sampling: str = "noisy_beta",
        image_size: int = 128,
        max_text_length: int = 32,
        obs_layers: int = 4,
        action_layers: int = 6,
        num_heads: int = 4,
        ffn_ratio: int = 4,
        dropout: float = 0.1,
        vision_feature_stage: int = 3,
        freeze_vision: bool = False,
        freeze_language: bool = False,
    ) -> None:
        super().__init__()
        self.stats = stats
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        if flow_time_sampling not in {"uniform", "noisy_beta", "noisy_beta_flat"}:
            raise ValueError("flow_time_sampling must be uniform, noisy_beta or noisy_beta_flat")
        self.flow_time_sampling = flow_time_sampling
        self.observation_encoder = ObservationEncoder(
            bert_path=bert_path,
            resnet_path=resnet_path,
            d_model=d_model,
            state_dim=state_dim,
            image_size=image_size,
            max_text_length=max_text_length,
            num_layers=obs_layers,
            num_heads=num_heads,
            ffn_ratio=ffn_ratio,
            dropout=dropout,
            vision_feature_stage=vision_feature_stage,
        )
        self.flow_action_transformer = FlowActionTransformer(
            action_dim=action_dim,
            action_horizon=action_horizon,
            d_model=d_model,
            num_layers=action_layers,
            num_heads=num_heads,
            ffn_ratio=ffn_ratio,
            dropout=dropout,
        )
        if freeze_vision:
            for parameter in self.vision_backbone_parameters():
                parameter.requires_grad_(False)
        if freeze_language:
            for parameter in self.language_backbone_parameters():
                parameter.requires_grad_(False)

    @classmethod
    def from_config(cls, config: Any, stats: NormalizationStats) -> "MiniVLA":
        names = {
            "bert_path",
            "resnet_path",
            "d_model",
            "state_dim",
            "action_dim",
            "action_horizon",
            "flow_time_sampling",
            "image_size",
            "max_text_length",
            "obs_layers",
            "action_layers",
            "num_heads",
            "ffn_ratio",
            "dropout",
            "vision_feature_stage",
            "freeze_vision",
            "freeze_language",
        }
        values = config.to_dict() if hasattr(config, "to_dict") else dict(config)
        # Omitted optional fields retain constructor defaults, allowing checkpoints
        # written before a new training-recipe option was introduced to load.
        return cls(
            stats=stats,
            **{name: values[name] for name in names if name in values},
        )

    def vision_backbone_parameters(self) -> Iterable[nn.Parameter]:
        yield from self.observation_encoder.base_vision.backbone.parameters()
        yield from self.observation_encoder.wrist_vision.backbone.parameters()

    def language_backbone_parameters(self) -> Iterable[nn.Parameter]:
        yield from self.observation_encoder.language.bert.parameters()

    def backbone_parameters(self) -> Iterable[nn.Parameter]:
        yield from self.vision_backbone_parameters()
        yield from self.language_backbone_parameters()

    def new_module_parameters(self) -> Iterable[nn.Parameter]:
        backbone_ids = {id(parameter) for parameter in self.backbone_parameters()}
        for parameter in self.parameters():
            if id(parameter) not in backbone_ids:
                yield parameter

    def encode_observation(
        self,
        base_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # This API accepts observations only. Clean and noisy actions cannot enter.
        return self.observation_encoder(
            base_rgb, wrist_rgb, input_ids, attention_mask, state
        )

    def velocity_field(
        self,
        noisy_actions: torch.Tensor,
        flow_time: torch.Tensor,
        observation_memory: torch.Tensor,
        observation_padding_mask: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.flow_action_transformer(
            noisy_actions,
            flow_time,
            observation_memory,
            observation_padding_mask=observation_padding_mask,
            action_mask=action_mask,
        )

    def forward(
        self,
        *,
        base_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        state: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        noisy_actions: torch.Tensor,
        flow_time: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        memory, memory_padding = self.encode_observation(
            base_rgb, wrist_rgb, input_ids, attention_mask, state
        )
        return self.velocity_field(
            noisy_actions, flow_time, memory, memory_padding, action_mask
        )

    def flow_matching_loss(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Clean actions are used only to construct the supervised Flow Matching
        # path and target. They are never passed into encode_observation.
        path = sample_flow_matching_path(
            batch["actions"],
            batch["action_mask"],
            time_sampling=self.flow_time_sampling,
        )
        prediction = self(
            base_rgb=batch["base_rgb"],
            wrist_rgb=batch["wrist_rgb"],
            state=batch["state"],
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            noisy_actions=path.noisy_actions,
            flow_time=path.flow_time,
            action_mask=batch["action_mask"],
        )
        loss = masked_velocity_mse(
            prediction, path.target_velocity, batch["action_mask"]
        )
        return loss, {
            "velocity": prediction,
            "target_velocity": path.target_velocity,
            "flow_time": path.flow_time,
            "noisy_actions": path.noisy_actions,
        }

    @torch.no_grad()
    def sample_actions(
        self,
        *,
        base_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        state: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_flow_steps: int = 5,
        threshold_gripper: bool = True,
        initial_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if num_flow_steps <= 0:
            raise ValueError("num_flow_steps must be positive")
        memory, memory_padding = self.encode_observation(
            base_rgb, wrist_rgb, input_ids, attention_mask, state
        )
        batch = base_rgb.shape[0]
        if initial_noise is None:
            x = torch.randn(
                batch,
                self.action_horizon,
                self.action_dim,
                device=base_rgb.device,
                dtype=base_rgb.dtype,
            )
        else:
            x = initial_noise
        action_mask = torch.ones(
            batch, self.action_horizon, dtype=torch.bool, device=x.device
        )
        integration = euler_integrate_flow(
            x,
            lambda actions, flow_time: self.velocity_field(
                actions, flow_time, memory, memory_padding, action_mask
            ),
            num_steps=num_flow_steps,
        )
        return self.stats.inverse_action(
            integration.final, threshold_gripper=threshold_gripper
        )


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return total, trainable
