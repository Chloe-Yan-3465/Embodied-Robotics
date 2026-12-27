"""Compact, offline Vision-Language-Action policy with Flow Matching."""

from .config import TrainConfig, load_config
from .model import MiniVLA
from .normalization import NormalizationStats

__all__ = ["MiniVLA", "NormalizationStats", "TrainConfig", "load_config"]
