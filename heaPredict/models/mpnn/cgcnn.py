"""CGCNN-style gated convolution (Xie & Grossman 2018).

    z_ij = [x_i, x_j, e_ij]
    x_i <- x_i + sum_j sigmoid(W_g z_ij) * softplus(W_f z_ij)

The sigmoid gate is the reason this is the first crystal baseline to try here:
the multiplicative factor lets a layer suppress a bond outright, which the
existing concat-MLP can only approximate. Kept edge strengths span 600x
(p1 = 0.0011 eV, p99 = 0.6080 eV) and 11.7% of kept edges are below 1% of the
maximum, yet a plain sum weighs each of a node's ~11 neighbours equally.
A learned per-layer gate is the model-side form of the continuous edge gating
MODEL_DESIGN 5.2 lists as an alternative to a hard tau_H threshold.
"""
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
)


class CGCNNLayer(nn.Module):
    def __init__(self, hidden_dim: int, activation: str, aggr: str,
                 dropout: float, norm: str, edge_update: bool,
                 use_edge_shift: bool, norm_position: str = "post"):
        super().__init__()
        self.aggr = aggr
        self.edge_block = (
            EdgeUpdateBlock(
                hidden_dim, activation, dropout, norm, use_edge_shift, norm_position
            )
            if edge_update else None
        )
        # One projection produces both halves of the gated message.
        self.filter_gate = nn.Linear(3 * hidden_dim, 2 * hidden_dim)
        self.shell = ResidualShell(hidden_dim, dropout, norm, norm_position)
        self.hidden_dim = hidden_dim

    def forward(self, x, edge_index, edge_attr, shift_attr=None):
        if self.edge_block is not None:
            edge_attr = self.edge_block(edge_attr, x, edge_index, shift_attr)
        src, dst = edge_index[0], edge_index[1]
        h = self.shell.input(x)
        gate, core = self.filter_gate(
            torch.cat([h[src], h[dst], edge_attr], dim=-1)
        ).chunk(2, dim=-1)
        message = torch.sigmoid(gate) * nn.functional.softplus(core)
        update = scatter(
            message, dst, dim=0, dim_size=x.size(0), reduce=self.aggr
        )
        return self.shell.output(x, update), edge_attr


class CGCNNMPNN(BaseMPNN):
    def __init__(self, hidden_dim=64, n_layers=3, activation="silu",
                 aggr="sum", dropout=0.1, norm="layernorm",
                 edge_update=False, use_edge_shift=True, norm_position="post"):
        super().__init__()
        self.updates_edges = bool(edge_update)
        self.use_edge_shift = bool(use_edge_shift) and self.updates_edges
        self.required_data_fields = BaseMPNN.required_data_fields + (
            ("edge_shift",) if self.use_edge_shift else ()
        )
        self.shift_encoder = (
            ShiftEncoder(hidden_dim, activation) if self.use_edge_shift else None
        )
        self.layers = nn.ModuleList([
            CGCNNLayer(hidden_dim, activation, aggr, dropout, norm,
                       self.updates_edges, self.use_edge_shift, norm_position)
            for _ in range(n_layers)
        ])
        self.final_norm = final_norm(hidden_dim, norm, norm_position)
        self.final_edge_norm = final_norm(hidden_dim, norm, norm_position)

    def forward(self, x, edge_index, edge_attr, edge_shift=None,
                return_edge_embeddings=False, **kwargs):
        shift_attr = None
        if self.use_edge_shift:
            if edge_shift is None:
                raise ValueError("CGCNNMPNN with edge updates requires edge_shift")
            shift_attr = self.shift_encoder(edge_shift, edge_attr.dtype)

        for layer in self.layers:
            x, edge_attr = layer(x, edge_index, edge_attr, shift_attr)
        x = self.final_norm(x)
        if self.updates_edges:
            edge_attr = self.final_edge_norm(edge_attr)
        if return_edge_embeddings:
            return x, edge_attr
        return x
