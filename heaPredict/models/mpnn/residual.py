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
from .layers import ResidualShell, final_norm, mlp


class MPNNLayer(nn.Module):
    def __init__(self, hidden_dim: int, activation: str, aggr: str,
                 dropout: float, norm: str, norm_position: str = "post"):
        super().__init__()
        self.aggr = aggr
        self.msg = mlp(3 * hidden_dim, hidden_dim, hidden_dim, activation)
        self.upd = mlp(2 * hidden_dim, hidden_dim, hidden_dim, activation)
        self.shell = ResidualShell(hidden_dim, dropout, norm, norm_position)

    def forward(self, x, edge_index, edge_attr):
        src, dst = edge_index[0], edge_index[1]
        h = self.shell.input(x)
        m_ij = self.msg(torch.cat([h[src], h[dst], edge_attr], dim=-1))
        m_i = scatter(m_ij, dst, dim=0, dim_size=x.size(0), reduce=self.aggr)
        upd = self.upd(torch.cat([h, m_i], dim=-1))
        return self.shell.output(x, upd)


class ResidualMPNN(BaseMPNN):
    def __init__(self, hidden_dim=64, n_layers=3, activation="silu",
                 aggr="sum", dropout=0.1, norm="layernorm",
                 norm_position="post"):
        super().__init__()
        self.layers = nn.ModuleList([
            MPNNLayer(hidden_dim, activation, aggr, dropout, norm, norm_position)
            for _ in range(n_layers)
        ])
        self.final_norm = final_norm(hidden_dim, norm, norm_position)

    def forward(self, x, edge_index, edge_attr, return_edge_embeddings=False, **kwargs):
        for layer in self.layers:
            x = layer(x, edge_index, edge_attr)
        x = self.final_norm(x)
        if return_edge_embeddings:
            return x, edge_attr
        return x
