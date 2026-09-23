"""EGNN: E(n)-equivariant graph network (Satorras et al. 2021).

    m_ij = phi_e(x_i, x_j, ||v_ij||^2, e_ij)
    v_i <- v_i + (1/|N(i)|) sum_j v_ij * phi_v(m_ij)      (equivariant channel)
    x_i <- x_i + phi_x(x_i, sum_j m_ij, ||v_i||)          (invariant channel)

This is the comparison's NEGATIVE CONTROL, included to turn an argument into a
measurement. Every slab in this dataset shares one crystal orientation -- the
a axis is always along +x and the a-b angle is 60.000 +- 0.000 degrees, with
only the lattice constant varying by +-2.5% -- so there is no rotational
variation for equivariance to absorb, and the d-orbital basis is already given
in a fixed global Cartesian frame. Equivariance is therefore expected to buy
nothing here, consistent with published findings that E(3) models do not beat
CGCNN on magnetization.

If it does win, that expectation was wrong and the geometry axis deserves far
more attention than this plan gives it.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_scatter import scatter

from .base import BaseMPNN
from .layers import ResidualShell, final_norm, mlp

EPS = 1e-8


class EGNNLayer(nn.Module):
    def __init__(self, hidden_dim: int, activation: str, dropout: float,
                 norm: str, norm_position: str = "post"):
        super().__init__()
        # +2: squared displacement length and the running vector's norm.
        self.msg = mlp(2 * hidden_dim + 1 + hidden_dim, hidden_dim,
                       hidden_dim, activation)
        self.vec_gate = nn.Linear(hidden_dim, 1)
        self.upd = mlp(2 * hidden_dim + 1, hidden_dim, hidden_dim, activation)
        self.shell = ResidualShell(hidden_dim, dropout, norm, norm_position)

    def forward(self, x, edge_index, edge_attr, vec, edge_vec, degree):
        src, dst = edge_index[0], edge_index[1]
        h = self.shell.input(x)
        sq_dist = (edge_vec * edge_vec).sum(-1, keepdim=True)
        message = self.msg(
            torch.cat([h[src], h[dst], sq_dist, edge_attr], dim=-1)
        )

        # Equivariant channel: a scalar gate times the displacement vector, so
        # the update rotates with the input. Mean-normalized for stability.
        weighted_vec = edge_vec * self.vec_gate(message)
        vec = vec + scatter(
            weighted_vec, dst, dim=0, dim_size=x.size(0), reduce="sum"
        ) / degree.clamp(min=1.0)

        # Invariant channel: reads only the vector's length.
        aggregated = scatter(
            message, dst, dim=0, dim_size=x.size(0), reduce="sum"
        )
        vec_norm = vec.norm(dim=-1, keepdim=True)
        update = self.upd(torch.cat([h, aggregated, vec_norm], dim=-1))
        return self.shell.output(x, update), vec


class EGNNMPNN(BaseMPNN):
    """Equivariant control. Requires graph.edge_geometry='rbf' for edge_vec."""

    required_data_fields = ("edge_index", "edge_attr", "edge_vec")

    def __init__(self, hidden_dim=64, n_layers=3, activation="silu",
                 aggr="sum", dropout=0.1, norm="layernorm",
                 edge_update=False, norm_position="post", **kwargs):
        super().__init__()
        if edge_update:
            raise ValueError(
                "egnn does not support edge_update: its edge channel is the "
                "equivariant vector, not a learned edge state. It is a "
                "node-only (Track N) control."
            )
        self.updates_edges = False
        self.layers = nn.ModuleList([
            EGNNLayer(hidden_dim, activation, dropout, norm, norm_position)
            for _ in range(n_layers)
        ])
        self.final_norm = final_norm(hidden_dim, norm, norm_position)

    def forward(self, x, edge_index, edge_attr, edge_vec=None,
                return_edge_embeddings=False, **kwargs):
        if edge_vec is None:
            raise ValueError(
                "egnn requires edge_vec; set graph.edge_geometry='rbf' so the "
                "dataset attaches displacement vectors"
            )
        if edge_vec.ndim != 2 or edge_vec.size(-1) != 3:
            raise ValueError(
                f"edge_vec must have shape [E, 3], got {tuple(edge_vec.shape)}"
            )
        edge_vec = edge_vec.to(dtype=x.dtype)

        ones = torch.ones(edge_index.size(1), device=x.device, dtype=x.dtype)
        degree = scatter(
            ones, edge_index[1], dim=0, dim_size=x.size(0), reduce="sum"
        ).unsqueeze(-1)
        # Vector channel starts at zero, so the first layer's equivariant
        # update is built purely from the displacement geometry.
        vec = torch.zeros(x.size(0), 3, device=x.device, dtype=x.dtype)

        for layer in self.layers:
            x, vec = layer(x, edge_index, edge_attr, vec, edge_vec, degree)
        x = self.final_norm(x)
        if return_edge_embeddings:
            return x, edge_attr
        return x
