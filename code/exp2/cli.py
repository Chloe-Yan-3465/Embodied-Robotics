from __future__ import annotations

import argparse
import random

import numpy as np
import torch

from exp2.tasks import TASK_NAMES


def task_argument(parser: argparse.ArgumentParser):
    parser.add_argument("--task", choices=TASK_NAMES, required=True)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false")
    return device
