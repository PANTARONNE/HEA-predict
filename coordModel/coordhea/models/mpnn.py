"""Residual edge-aware MPNN matching the Hamiltonian model backbone."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_scatter import scatter


def _activation(name: str) -> nn.Module:
    return {"silu": nn.SiLU(), "gelu": nn.GELU()}[name]


def _normalization(name: str, dim: int) -> nn.Module:
    if name == "layernorm":
        return nn.LayerNorm(dim)
    if name == "none":
        return nn.Identity()
    return nn.LayerNorm(dim)


class MPNNLayer(nn.Module):
    def __init__(self, hidden_dim: int, activation: str, aggr: str, dropout: float, norm: str):
        super().__init__()
        self.aggr = aggr
        self.msg = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            _activation(activation),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.upd = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            _activation(activation),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = _normalization(norm, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr):
        src, dst = edge_index[0], edge_index[1]
        message = self.msg(torch.cat([x[src], x[dst], edge_attr], dim=-1))
        aggregated = scatter(message, dst, dim=0, dim_size=x.size(0), reduce=self.aggr)
        update = self.upd(torch.cat([x, aggregated], dim=-1))
        return self.norm(x + self.dropout(update))


class MPNNBackbone(nn.Module):
    def __init__(self, hidden_dim=64, n_layers=3, activation="silu", aggr="sum", dropout=0.1, norm="layernorm"):
        super().__init__()
        self.layers = nn.ModuleList(
            [MPNNLayer(hidden_dim, activation, aggr, dropout, norm) for _ in range(n_layers)]
        )

    def forward(self, x, edge_index, edge_attr):
        for layer in self.layers:
            x = layer(x, edge_index, edge_attr)
        return x

