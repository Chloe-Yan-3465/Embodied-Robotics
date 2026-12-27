from __future__ import annotations

import torch
from torch import nn

from .adaln import TimeConditioner, modulate


class AdaLNZeroActionBlock(nn.Module):
    """Bidirectional action block with observation cross-attention and AdaLN-Zero."""

    def __init__(
        self, d_model: int, num_heads: int, ffn_ratio: int = 4, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.norm_self = nn.LayerNorm(d_model, elementwise_affine=False)
        self.norm_cross = nn.LayerNorm(d_model, elementwise_affine=False)
        self.norm_ffn = nn.LayerNorm(d_model, elementwise_affine=False)
        self.self_attention = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attention = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_ratio, d_model),
        )
        self.dropout = nn.Dropout(dropout)
        # Three branches x (shift, scale, gate). Zero initialization is the
        # defining AdaLN-Zero behavior: every conditioned residual starts at zero.
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 9 * d_model))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    @staticmethod
    def _zero_padding(x: torch.Tensor, padding_mask: torch.Tensor | None) -> torch.Tensor:
        if padding_mask is None:
            return x
        return x.masked_fill(padding_mask.unsqueeze(-1), 0.0)

    def forward(
        self,
        x: torch.Tensor,
        condition: torch.Tensor,
        observation_memory: torch.Tensor,
        *,
        action_padding_mask: torch.Tensor | None,
        observation_padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        (
            self_shift,
            self_scale,
            self_gate,
            cross_shift,
            cross_scale,
            cross_gate,
            ffn_shift,
            ffn_scale,
            ffn_gate,
        ) = self.modulation(condition).chunk(9, dim=-1)

        query = modulate(self.norm_self(x), self_shift, self_scale)
        # No attn_mask is passed: action-token self-attention is fully
        # bidirectional. key_padding_mask removes padded horizon keys.
        residual = self.self_attention(
            query,
            query,
            query,
            key_padding_mask=action_padding_mask,
            need_weights=False,
        )[0]
        x = x + self_gate.unsqueeze(1) * self.dropout(residual)
        x = self._zero_padding(x, action_padding_mask)

        query = modulate(self.norm_cross(x), cross_shift, cross_scale)
        residual = self.cross_attention(
            query,
            observation_memory,
            observation_memory,
            key_padding_mask=observation_padding_mask,
            need_weights=False,
        )[0]
        x = x + cross_gate.unsqueeze(1) * self.dropout(residual)
        x = self._zero_padding(x, action_padding_mask)

        residual = self.ffn(modulate(self.norm_ffn(x), ffn_shift, ffn_scale))
        x = x + ffn_gate.unsqueeze(1) * self.dropout(residual)
        return self._zero_padding(x, action_padding_mask)


class FlowActionTransformer(nn.Module):
    """Velocity field over noisy action tokens conditioned on observation memory."""

    def __init__(
        self,
        *,
        action_dim: int = 7,
        action_horizon: int = 16,
        d_model: int = 256,
        num_layers: int = 6,
        num_heads: int = 4,
        ffn_ratio: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.action_embedding = nn.Linear(action_dim, d_model)
        self.horizon_position = nn.Parameter(torch.zeros(1, action_horizon, d_model))
        nn.init.trunc_normal_(self.horizon_position, std=0.02)
        self.time_conditioner = TimeConditioner(d_model)
        self.blocks = nn.ModuleList(
            [
                AdaLNZeroActionBlock(d_model, num_heads, ffn_ratio, dropout)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.velocity_projection = nn.Linear(d_model, action_dim)
        # A fresh policy predicts an exactly zero vector field. This complements
        # the per-block AdaLN-Zero modulation initialization above.
        nn.init.zeros_(self.velocity_projection.weight)
        nn.init.zeros_(self.velocity_projection.bias)

    def forward(
        self,
        noisy_actions: torch.Tensor,
        flow_time: torch.Tensor,
        observation_memory: torch.Tensor,
        *,
        observation_padding_mask: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if noisy_actions.ndim != 3 or noisy_actions.shape[-1] != self.action_dim:
            raise ValueError("noisy_actions must have shape [B, H, action_dim]")
        if noisy_actions.shape[1] != self.action_horizon:
            raise ValueError(f"Expected action horizon {self.action_horizon}")
        action_padding_mask = None if action_mask is None else ~action_mask.bool()
        x = self.action_embedding(noisy_actions) + self.horizon_position
        if action_padding_mask is not None:
            x = x.masked_fill(action_padding_mask.unsqueeze(-1), 0.0)
        condition = self.time_conditioner(flow_time)
        for block in self.blocks:
            x = block(
                x,
                condition,
                observation_memory,
                action_padding_mask=action_padding_mask,
                observation_padding_mask=observation_padding_mask,
            )
        velocity = self.velocity_projection(self.final_norm(x))
        if action_padding_mask is not None:
            velocity = velocity.masked_fill(action_padding_mask.unsqueeze(-1), 0.0)
        return velocity
