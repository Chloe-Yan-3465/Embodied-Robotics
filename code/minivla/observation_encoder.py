from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from .language import LanguageEncoder
from .vision import SpatialResNetEncoder


@dataclass(frozen=True)
class ObservationLayout:
    base_tokens: int
    wrist_tokens: int
    language_tokens: int
    state_tokens: int = 1

    @property
    def total_tokens(self) -> int:
        return self.base_tokens + self.wrist_tokens + self.language_tokens + self.state_tokens


class ObservationEncoder(nn.Module):
    """Encoder for observations only: two cameras, language, and current state.

    There is deliberately no action argument or action embedding in this module.
    Action tokens belong exclusively to FlowActionTransformer.
    """

    BASE, WRIST, LANGUAGE, STATE = range(4)

    def __init__(
        self,
        *,
        bert_path: str | Path,
        resnet_path: str | Path,
        d_model: int = 256,
        state_dim: int = 9,
        image_size: int = 128,
        max_text_length: int = 32,
        num_layers: int = 4,
        num_heads: int = 4,
        ffn_ratio: int = 4,
        dropout: float = 0.1,
        vision_feature_stage: int = 3,
    ) -> None:
        super().__init__()
        # Loading the same local checkpoint twice produces independent parameters.
        self.base_vision = SpatialResNetEncoder(
            resnet_path, d_model, image_size, vision_feature_stage
        )
        self.wrist_vision = SpatialResNetEncoder(
            resnet_path, d_model, image_size, vision_feature_stage
        )
        self.language = LanguageEncoder(bert_path, d_model)
        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.modality_embedding = nn.Embedding(4, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * ffn_ratio,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=num_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )
        self.layout = ObservationLayout(
            base_tokens=self.base_vision.num_tokens,
            wrist_tokens=self.wrist_vision.num_tokens,
            language_tokens=max_text_length,
        )

    def _add_type(self, tokens: torch.Tensor, type_id: int) -> torch.Tensor:
        ids = torch.full(
            (tokens.shape[0], tokens.shape[1]),
            type_id,
            dtype=torch.long,
            device=tokens.device,
        )
        return tokens + self.modality_embedding(ids)

    def forward(
        self,
        base_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base = self._add_type(self.base_vision(base_rgb), self.BASE)
        wrist = self._add_type(self.wrist_vision(wrist_rgb), self.WRIST)
        language = self._add_type(
            self.language(input_ids, attention_mask), self.LANGUAGE
        )
        state_token = self._add_type(self.state_mlp(state).unsqueeze(1), self.STATE)
        memory_input = torch.cat([base, wrist, language, state_token], dim=1)

        batch = base.shape[0]
        visible = torch.zeros(
            batch, base.shape[1] + wrist.shape[1], dtype=torch.bool, device=base.device
        )
        language_padding = ~attention_mask.bool()
        state_visible = torch.zeros(batch, 1, dtype=torch.bool, device=base.device)
        padding_mask = torch.cat([visible, language_padding, state_visible], dim=1)
        memory = self.transformer(memory_input, src_key_padding_mask=padding_mask)
        # Padded language memory is also zeroed before it reaches cross-attention.
        memory = memory.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return memory, padding_mask
