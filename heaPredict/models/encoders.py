"""Shared node and edge feature encoders."""
from __future__ import annotations

import torch
import torch.nn as nn

def _act(name: str) -> nn.Module:
    return {"silu": nn.SiLU(), "gelu": nn.GELU()}[name]


class FeatureEncoder(nn.Module):
    """Project arbitrary node or edge features into the shared hidden space."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, activation: str = "silu"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            _act(activation),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # learnable mask token, used to replace masked blocks during SSL
        self.mask_token = nn.Parameter(torch.zeros(input_dim))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: [B, 50]. mask: optional bool [B]; masked rows replaced by mask_token."""
        if mask is not None and mask.any():
            x = x.clone()
            x[mask] = self.mask_token.to(x.dtype)
        return self.net(x)


class NodeEncoder(FeatureEncoder):
    pass


class EdgeEncoder(FeatureEncoder):
    pass
