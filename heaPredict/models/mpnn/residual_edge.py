"""Residual MPNN with contextual edge updates at every message-passing layer."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_scatter import scatter

from .base import BaseMPNN
from .layers import (
    EdgeUpdateBlock,
    ResidualShell,
    ShiftEncoder,
    final_norm,
    mlp,
)


class EdgeUpdatingMPNNLayer(nn.Module):
    """Update directed edges first, then use them to update destination nodes."""

    def __init__(self, hidden_dim: int, activation: str, aggr: str,
                 dropout: float, norm: str, use_edge_shift: bool,
                 norm_position: str = "post"):
        super().__init__()
        self.aggr = aggr
        self.edge_block = EdgeUpdateBlock(
            hidden_dim, activation, dropout, norm, use_edge_shift, norm_position
        )
        self.msg = mlp(3 * hidden_dim, hidden_dim, hidden_dim, activation)
        self.node_upd = mlp(2 * hidden_dim, hidden_dim, hidden_dim, activation)
        self.node_shell = ResidualShell(hidden_dim, dropout, norm, norm_position)

    def forward(self, x, edge_index, edge_attr, shift_attr=None):
        src, dst = edge_index[0], edge_index[1]
        edge_attr = self.edge_block(edge_attr, x, edge_index, shift_attr)

        h = self.node_shell.input(x)
        message = self.msg(torch.cat([h[src], h[dst], edge_attr], dim=-1))
        aggregated = scatter(
            message, dst, dim=0, dim_size=x.size(0), reduce=self.aggr
        )
        node_update = self.node_upd(torch.cat([h, aggregated], dim=-1))
        return self.node_shell.output(x, node_update), edge_attr


class ResidualEdgeMPNN(BaseMPNN):
    """Residual node/edge network that returns contextual directed-edge states."""

    def __init__(self, hidden_dim=64, n_layers=3, activation="silu",
                 aggr="sum", dropout=0.1, norm="layernorm",
                 use_edge_shift=True, norm_position="post"):
        super().__init__()
        self.updates_edges = True
        self.use_edge_shift = bool(use_edge_shift)
        self.required_data_fields = BaseMPNN.required_data_fields + (
            ("edge_shift",) if self.use_edge_shift else ()
        )
        self.shift_encoder = None
        if self.use_edge_shift:
            self.shift_encoder = ShiftEncoder(hidden_dim, activation)
        self.layers = nn.ModuleList([
            EdgeUpdatingMPNNLayer(
                hidden_dim, activation, aggr, dropout, norm,
                self.use_edge_shift, norm_position,
            )
            for _ in range(n_layers)
        ])
        self.final_norm = final_norm(hidden_dim, norm, norm_position)
        self.final_edge_norm = final_norm(hidden_dim, norm, norm_position)

    def forward(self, x, edge_index, edge_attr, edge_shift=None,
                return_edge_embeddings=False, **kwargs):
        shift_attr = None
        if self.use_edge_shift:
            if edge_shift is None:
                raise ValueError("ResidualEdgeMPNN requires edge_shift")
            shift_attr = self.shift_encoder(edge_shift, edge_attr.dtype)

        for layer in self.layers:
            x, edge_attr = layer(x, edge_index, edge_attr, shift_attr)
        x = self.final_norm(x)
        edge_attr = self.final_edge_norm(edge_attr)
        if return_edge_embeddings:
            return x, edge_attr
        return x
