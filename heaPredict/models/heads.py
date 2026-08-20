"""Site pooling over 3 anchor atoms + prediction heads (MODEL_DESIGN 7.2).

Pooling is permutation-invariant over the 3 anchors:
    z_s = concat( sum_a x_a , max_a x_a )   (sum_max)
Energy head is a single MLP -> scalar (finite-label regression only).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def pool_anchors(node_emb: torch.Tensor, anchor_index: torch.Tensor,
                 mode: str = "sum_max") -> torch.Tensor:
    """node_emb: [N_total, H]; anchor_index: [M, 3] node indices (global).

    Returns site representation z: [M, H] (sum/mean) or [M, 2H] (sum_max).
    """
    a = node_emb[anchor_index]  # [M, 3, H]
    if mode == "sum":
        return a.sum(dim=1)
    if mode == "mean":
        return a.mean(dim=1)
    if mode == "sum_max":
        return torch.cat([a.sum(dim=1), a.max(dim=1).values], dim=-1)
    raise ValueError(f"unknown pool mode {mode}")


class EnergyHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, activation: str = "silu",
                 dropout: float = 0.1):
        super().__init__()
        act = {"silu": nn.SiLU(), "gelu": nn.GELU()}[activation]
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            act,
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)  # [M]
