"""Strictly restore the accepted base using packaged local backbone assets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from minivla.language import load_local_tokenizer
from minivla.model import MiniVLA, count_parameters
from minivla.normalization import NormalizationStats


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "minivla_base.pt"
BERT_ASSETS = PROJECT_ROOT / "assets" / "pretrained" / "bert-mini"
RESNET_ASSETS = PROJECT_ROOT / "assets" / "pretrained" / "resnet-18"


def load_base_payload(path: str | Path = BASE_CHECKPOINT) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "mini-vla-finetuning-base":
        raise ValueError("Expected accepted Mini-VLA fine-tuning base export")
    if payload["model_config"]["state_dim"] != 9:
        raise ValueError("Expected the frozen 9D state")
    if payload["model_config"]["action_dim"] != 7:
        raise ValueError("Expected the frozen 7D action")
    if payload["model_config"]["action_horizon"] != 16:
        raise ValueError("Expected the frozen H=16 action horizon")
    return payload


def load_pretrained_model(
    *,
    device: str | torch.device = "cpu",
    payload: dict[str, Any] | None = None,
    stats: NormalizationStats | None = None,
    stats_path: str | Path | None = None,
    action_horizon: int | None = None,
) -> tuple[MiniVLA, object, NormalizationStats, dict[str, Any]]:
    if payload is None:
        payload = load_base_payload()
    if stats is not None and stats_path is not None:
        raise ValueError("Pass either stats or stats_path, not both")
    if stats_path is not None:
        stats = NormalizationStats.from_dict(
            json.loads(Path(stats_path).read_text(encoding="utf-8"))
        )
    if stats is None:
        stats = NormalizationStats.from_dict(payload["normalization_stats"])
    config = dict(payload["model_config"])
    # Exported historical absolute paths point to the teacher repository.
    # Only the construction paths change; strict state_dict loading restores
    # every accepted pretrained model parameter from the immutable base export.
    config["bert_path"] = str(BERT_ASSETS)
    config["resnet_path"] = str(RESNET_ASSETS)
    config["freeze_vision"] = False
    config["freeze_language"] = False
    base_horizon = int(config.get("action_horizon", 16))
    horizon_changed = action_horizon is not None and int(action_horizon) != base_horizon
    if action_horizon is not None:
        config["action_horizon"] = int(action_horizon)
    tokenizer = load_local_tokenizer(BERT_ASSETS)
    model = MiniVLA.from_config(config, stats)
    state = dict(payload["model_state_dict"])
    if horizon_changed:
        # The horizon embedding is the only parameter whose shape depends on the
        # chunk length; resample it so every other pretrained weight still loads.
        key = "flow_action_transformer.horizon_position"
        old = state[key]
        resized = torch.nn.functional.interpolate(
            old.transpose(1, 2), size=int(action_horizon), mode="linear", align_corners=False
        ).transpose(1, 2)
        state[key] = resized.contiguous()
    model.load_state_dict(state, strict=True)
    expected_parameters = 47_315_079 + (int(action_horizon) - base_horizon) * int(config["d_model"]) if horizon_changed else 47_315_079
    actual_parameters, _ = count_parameters(model)
    if actual_parameters != expected_parameters:
        raise RuntimeError(
            f"Frozen parameter count changed: {actual_parameters} != {expected_parameters}"
        )
    model.to(device)
    return model, tokenizer, stats, payload
