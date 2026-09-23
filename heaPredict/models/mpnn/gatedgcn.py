"""GatedGCN / ALIGNN's edge-gated graph convolution (Bresson & Laurent 2017).

    eta_ij = A x_i + B x_j + C e_ij          (explicit edge state, updated each layer)
    x_i   <- x_i + sum_j [ sigma(eta_ij) / (sum_k sigma(eta_ik) + eps) ] * V x_j

This is the convolution ALIGNN is built from; ALIGNN's angular gain comes from
an extra line graph, which this project does not construct. Two properties make
it the strongest a-priori candidate here:

  - the gate is *normalized* over each node's incoming edges, so it both
    selects among bonds (600x strength spread) and removes the degree leak
    that a plain sum carries (measured in-degree 6..12, a 2x spread);
  - the edge state is intrinsic to the mechanism rather than bolted on, so the
    bond embeddings the site readout consumes are contextual by construction.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_scatter import scatter

from .base import BaseMPNN
from .layers import ResidualShell, ShiftEncoder, final_norm

EPS = 1e-6


class GatedGCNLayer(nn.Module):
    def __init__(self, hidden_dim: int, activation: str, dropout: float,
                 norm: str, use_edge_shift: bool, norm_position: str = "post"):
        super().__init__()
        self.use_edge_shift = use_edge_shift
        self.src_proj = nn.Linear(hidden_dim, hidden_dim)   # A
        self.dst_proj = nn.Linear(hidden_dim, hidden_dim)   # B
        self.edge_proj = nn.Linear(hidden_dim, hidden_dim)  # C
        self.value = nn.Linear(hidden_dim, hidden_dim)      # V
        self.shift_proj = (
            nn.Linear(hidden_dim, hidden_dim) if use_edge_shift else None
        )
        self.node_shell = ResidualShell(hidden_dim, dropout, norm, norm_position)
        self.edge_shell = ResidualShell(hidden_dim, dropout, norm, norm_position)

    def forward(self, x, edge_index, edge_attr, shift_attr=None):
        src, dst = edge_index[0], edge_index[1]
        h = self.node_shell.input(x)
        e_in = self.edge_shell.input(edge_attr)

        eta = self.src_proj(h)[src] + self.dst_proj(h)[dst] + self.edge_proj(e_in)
        if self.use_edge_shift:
            if shift_attr is None:
                raise ValueError("GatedGCN with use_edge_shift=True needs edge_shift")
            eta = eta + self.shift_proj(shift_attr)
        edge_attr = self.edge_shell.output(edge_attr, eta)

        gate = torch.sigmoid(eta)
        weighted = gate * self.value(h)[src]
        numerator = scatter(
            weighted, dst, dim=0, dim_size=x.size(0), reduce="sum"
        )
        denominator = scatter(
            gate, dst, dim=0, dim_size=x.size(0), reduce="sum"
        )
        update = numerator / (denominator + EPS)
        return self.node_shell.output(x, update), edge_attr


class GatedGCNMPNN(BaseMPNN):
    """Edge-gated convolution. Always maintains contextual edge states.

    ``edge_update`` is accepted for interface symmetry but cannot be disabled:
    the edge state is what forms the gate, so switching it off would not be a
    node-only variant of this mechanism, it would be a different mechanism.
    """

    def __init__(self, hidden_dim=64, n_layers=3, activation="silu",
                 aggr="sum", dropout=0.1, norm="layernorm",
                 edge_update=True, use_edge_shift=True, norm_position="post"):
        super().__init__()
        if not edge_update:
            raise ValueError(
                "gatedgcn cannot run with edge_update=false: its gate is the "
                "edge state. Use cgcnn or pna for a node-only gated mechanism."
            )
        self.updates_edges = True
        self.use_edge_shift = bool(use_edge_shift)
        self.required_data_fields = BaseMPNN.required_data_fields + (
            ("edge_shift",) if self.use_edge_shift else ()
        )
        self.shift_encoder = (
            ShiftEncoder(hidden_dim, activation) if self.use_edge_shift else None
        )
        self.layers = nn.ModuleList([
            GatedGCNLayer(hidden_dim, activation, dropout, norm,
                          self.use_edge_shift, norm_position)
            for _ in range(n_layers)
        ])
        self.final_norm = final_norm(hidden_dim, norm, norm_position)
        self.final_edge_norm = final_norm(hidden_dim, norm, norm_position)

    def forward(self, x, edge_index, edge_attr, edge_shift=None,
                return_edge_embeddings=False, **kwargs):
        shift_attr = None
        if self.use_edge_shift:
            if edge_shift is None:
                raise ValueError("GatedGCNMPNN requires edge_shift")
            shift_attr = self.shift_encoder(edge_shift, edge_attr.dtype)

        for layer in self.layers:
            x, edge_attr = layer(x, edge_index, edge_attr, shift_attr)
        x = self.final_norm(x)
        edge_attr = self.final_edge_norm(edge_attr)
        if return_edge_embeddings:
            return x, edge_attr
        return x
