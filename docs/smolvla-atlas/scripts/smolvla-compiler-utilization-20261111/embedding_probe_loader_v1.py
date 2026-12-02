"""Probe: SmolVLA-shaped runtime-token embedding (49280 x 960 F32 table, 48 i64 tokens)."""

import torch
from torch import nn


def get_model_and_inputs():
    torch.manual_seed(5)
    model = nn.Embedding(49280, 960).eval()
    tokens = torch.randint(0, 49280, (1, 48), dtype=torch.int64)
    tokens[0, :3] = torch.tensor([0, 49279, 49279])
    return model, (tokens,)
