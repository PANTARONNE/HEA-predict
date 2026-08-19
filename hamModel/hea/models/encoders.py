"""Node and edge encoders: flatten Hamiltonian block -> MLP embedding.

Input is the flattened (avg, spin) block = 2*5*5 = 50 dims (MODEL_DESIGN 5.1).
A learnable [MASK] embedding is provided for masked-Hamiltonian pretraining.
"""
from __future__ import annotations

import torch
import torch.nn as nn

IN_DIM = 2 * 5 * 5  # 50


def _act(name: str) -> nn.Module:
    return {"silu": nn.SiLU(), "gelu": nn.GELU()}[name]


class BlockEncoder(nn.Module):
    """Flatten(50) -> Linear -> LayerNorm -> act -> Linear."""

    def __init__(self, hidden_dim: int = 64, activation: str = "silu"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(IN_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            _act(activation),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # learnable mask token, used to replace masked blocks during SSL
        self.mask_token = nn.Parameter(torch.zeros(IN_DIM))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: [B, 50]. mask: optional bool [B]; masked rows replaced by mask_token."""
        if mask is not None and mask.any():
            x = x.clone()
            x[mask] = self.mask_token.to(x.dtype)
        return self.net(x)


class NodeEncoder(BlockEncoder):
    pass


class EdgeEncoder(BlockEncoder):
    pass
