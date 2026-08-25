"""Residual edge-aware MPNN backbone (MODEL_DESIGN section 6).

Layer l:
    m_ij = phi_m(x_i, x_j, e_ij)
    m_i  = sum_{j in N(i)} m_ij
    x_i  = x_i + phi_u(x_i, m_i)
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_scatter import scatter

from .base import BaseMPNN


def _act(name: str) -> nn.Module:
    return {"silu": nn.SiLU(), "gelu": nn.GELU()}[name]


def _norm(name: str, dim: int) -> nn.Module:
    if name == "layernorm":
        return nn.LayerNorm(dim)
    if name == "none":
        return nn.Identity()
    # graphnorm falls back to layernorm here for simplicity
    return nn.LayerNorm(dim)


class MPNNLayer(nn.Module):
    def __init__(self, hidden_dim: int, activation: str, aggr: str,
                 dropout: float, norm: str):
        super().__init__()
        self.aggr = aggr
        self.msg = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            _act(activation),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.upd = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            _act(activation),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = _norm(norm, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr):
        src, dst = edge_index[0], edge_index[1]
        m_ij = self.msg(torch.cat([x[src], x[dst], edge_attr], dim=-1))
        m_i = scatter(m_ij, dst, dim=0, dim_size=x.size(0), reduce=self.aggr)
        upd = self.upd(torch.cat([x, m_i], dim=-1))
        x = x + self.dropout(upd)
        return self.norm(x)


class ResidualMPNN(BaseMPNN):
    def __init__(self, hidden_dim=64, n_layers=3, activation="silu",
                 aggr="sum", dropout=0.1, norm="layernorm"):
        super().__init__()
        self.layers = nn.ModuleList([
            MPNNLayer(hidden_dim, activation, aggr, dropout, norm)
            for _ in range(n_layers)
        ])

    def forward(self, x, edge_index, edge_attr, return_edge_embeddings=False, **kwargs):
        for layer in self.layers:
            x = layer(x, edge_index, edge_attr)
        if return_edge_embeddings:
            return x, edge_attr
        return x
