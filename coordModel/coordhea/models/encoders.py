"""Input MLPs with the same topology as the Hamiltonian block encoders."""
from __future__ import annotations

import torch
import torch.nn as nn


def _activation(name: str) -> nn.Module:
    return {"silu": nn.SiLU(), "gelu": nn.GELU()}[name]


class FeatureEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, activation: str = "silu"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            _activation(activation),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # Kept for exact encoder parameter parity with the Hamiltonian model.
        # It is unused by the supervised coordinate baseline, but can support
        # a later masked-feature SSL extension without changing the backbone.
        self.mask_token = nn.Parameter(torch.zeros(input_dim))

    def forward(self, values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is not None and mask.any():
            values = values.clone()
            values[mask] = self.mask_token.to(values.dtype)
        return self.net(values)


class NodeEncoder(FeatureEncoder):
    pass


class EdgeEncoder(FeatureEncoder):
    pass
