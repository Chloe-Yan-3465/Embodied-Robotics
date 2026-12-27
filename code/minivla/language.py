from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import nn

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from transformers import BertModel, BertTokenizerFast  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()


def load_local_tokenizer(path: str | Path) -> BertTokenizerFast:
    return BertTokenizerFast.from_pretrained(str(path), local_files_only=True)


class LanguageEncoder(nn.Module):
    def __init__(self, path: str | Path, d_model: int = 256) -> None:
        super().__init__()
        self.bert = BertModel.from_pretrained(str(path), local_files_only=True)
        hidden_size = int(self.bert.config.hidden_size)
        self.projection = (
            nn.Identity() if hidden_size == d_model else nn.Linear(hidden_size, d_model)
        )
        self.hidden_size = hidden_size

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return self.projection(output.last_hidden_state)
