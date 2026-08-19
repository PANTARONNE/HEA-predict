"""Three-anchor pooling and scalar energy head."""
from __future__ import annotations

import torch
import torch.nn as nn


def pool_anchors(node_emb: torch.Tensor, anchor_index: torch.Tensor, mode: str) -> torch.Tensor:
    anchors = node_emb[anchor_index]
    if mode == "sum":
        return anchors.sum(dim=1)
    if mode == "mean":
        return anchors.mean(dim=1)
    if mode == "sum_max":
        return torch.cat((anchors.sum(dim=1), anchors.max(dim=1).values), dim=-1)
    raise ValueError(f"unknown pool mode {mode}")


class EnergyHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, activation: str, dropout: float):
        super().__init__()
        act = {"silu": nn.SiLU(), "gelu": nn.GELU()}[activation]
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            act,
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values).squeeze(-1)

