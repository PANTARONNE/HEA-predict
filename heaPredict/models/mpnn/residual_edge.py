"""Residual MPNN with contextual edge updates at every message-passing layer."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_scatter import scatter

from .base import BaseMPNN
from .residual import _act, _norm


class EdgeUpdatingMPNNLayer(nn.Module):
    """Update directed edges first, then use them to update destination nodes."""

    def __init__(self, hidden_dim: int, activation: str, aggr: str,
                 dropout: float, norm: str, use_edge_shift: bool):
        super().__init__()
        self.aggr = aggr
        self.use_edge_shift = use_edge_shift
        edge_input_dim = (4 if use_edge_shift else 3) * hidden_dim
        self.edge_upd = nn.Sequential(
            nn.Linear(edge_input_dim, hidden_dim),
            _act(activation),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.msg = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            _act(activation),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.node_upd = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            _act(activation),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_norm = _norm(norm, hidden_dim)
        self.node_norm = _norm(norm, hidden_dim)
        self.edge_dropout = nn.Dropout(dropout)
        self.node_dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr, shift_attr=None):
        src, dst = edge_index[0], edge_index[1]
        edge_inputs = [edge_attr, x[src], x[dst]]
        if self.use_edge_shift:
            if shift_attr is None:
                raise ValueError("edge_shift embeddings are required when use_edge_shift=True")
            edge_inputs.append(shift_attr)
        edge_update = self.edge_upd(torch.cat(edge_inputs, dim=-1))
        edge_attr = self.edge_norm(edge_attr + self.edge_dropout(edge_update))

        message = self.msg(torch.cat([x[src], x[dst], edge_attr], dim=-1))
        aggregated = scatter(
            message, dst, dim=0, dim_size=x.size(0), reduce=self.aggr
        )
        node_update = self.node_upd(torch.cat([x, aggregated], dim=-1))
        x = self.node_norm(x + self.node_dropout(node_update))
        return x, edge_attr


class ResidualEdgeMPNN(BaseMPNN):
    """Residual node/edge network that returns contextual directed-edge states."""

    updates_edges = True

    def __init__(self, hidden_dim=64, n_layers=3, activation="silu",
                 aggr="sum", dropout=0.1, norm="layernorm",
                 use_edge_shift=True):
        super().__init__()
        self.use_edge_shift = bool(use_edge_shift)
        self.shift_encoder = None
        if self.use_edge_shift:
            self.shift_encoder = nn.Sequential(
                nn.Linear(3, hidden_dim),
                _act(activation),
                nn.Linear(hidden_dim, hidden_dim),
            )
        self.layers = nn.ModuleList([
            EdgeUpdatingMPNNLayer(
                hidden_dim, activation, aggr, dropout, norm, self.use_edge_shift
            )
            for _ in range(n_layers)
        ])

    def forward(self, x, edge_index, edge_attr, edge_shift=None,
                return_edge_embeddings=False, **kwargs):
        shift_attr = None
        if self.use_edge_shift:
            if edge_shift is None:
                raise ValueError("ResidualEdgeMPNN requires edge_shift")
            if edge_shift.ndim != 2 or edge_shift.size(-1) != 3:
                raise ValueError(
                    f"edge_shift must have shape [E, 3], got {tuple(edge_shift.shape)}"
                )
            shift_attr = self.shift_encoder(edge_shift.to(dtype=edge_attr.dtype))

        for layer in self.layers:
            x, edge_attr = layer(x, edge_index, edge_attr, shift_attr)
        if return_edge_embeddings:
            return x, edge_attr
        return x
