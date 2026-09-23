"""MEGNet-style three-level update (Chen et al. 2019).

Each layer updates edges, then nodes, then a per-graph global state u, and
broadcasts u back down:

    e_ij <- phi_e(e_ij, x_i, x_j, u)
    x_i  <- phi_x(x_i, mean_j e_ij, u)
    u    <- phi_u(u, mean_e e, mean_i x)

The global state is what earns MEGNet a place in this comparison. 32% of the
label variance sits *between* slabs (slab-mean std 0.413 eV vs within-slab
0.596 eV), which is exactly the whole-graph composition effect u is designed to
carry -- the other candidates can only reach it indirectly through a graph
whose diameter is 2.

After the last layer, residual fusion broadcasts the final u into both node
and edge outputs. This gives the last global update a loss path even at L=1.
The pooling and fusion are strictly per-graph via ``batch``: a u that mixed
slabs would leak one slab's composition into another's prediction.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_scatter import scatter

from .base import BaseMPNN
from .layers import ResidualShell, ShiftEncoder, final_norm, mlp


class MEGNetLayer(nn.Module):
    def __init__(self, hidden_dim: int, activation: str, aggr: str,
                 dropout: float, norm: str, use_edge_shift: bool,
                 norm_position: str = "post"):
        super().__init__()
        self.aggr = aggr
        self.use_edge_shift = use_edge_shift
        edge_in = (5 if use_edge_shift else 4) * hidden_dim
        self.edge_net = mlp(edge_in, hidden_dim, hidden_dim, activation)
        self.node_net = mlp(3 * hidden_dim, hidden_dim, hidden_dim, activation)
        self.global_net = mlp(3 * hidden_dim, hidden_dim, hidden_dim, activation)
        self.edge_shell = ResidualShell(hidden_dim, dropout, norm, norm_position)
        self.node_shell = ResidualShell(hidden_dim, dropout, norm, norm_position)
        self.global_shell = ResidualShell(hidden_dim, dropout, norm, norm_position)

    def forward(self, x, edge_index, edge_attr, u, batch, edge_batch,
                n_graphs, shift_attr=None):
        src, dst = edge_index[0], edge_index[1]
        h = self.node_shell.input(x)
        e_in = self.edge_shell.input(edge_attr)
        u_in = self.global_shell.input(u)

        # --- edges: see both endpoints and their graph's global state ---
        edge_inputs = [e_in, h[src], h[dst], u_in[edge_batch]]
        if self.use_edge_shift:
            if shift_attr is None:
                raise ValueError("MEGNet with use_edge_shift=True needs edge_shift")
            edge_inputs.append(shift_attr)
        edge_attr = self.edge_shell.output(
            edge_attr, self.edge_net(torch.cat(edge_inputs, dim=-1))
        )

        # --- nodes: aggregate incident edges, plus the global state ---
        pooled_edges = scatter(
            edge_attr, dst, dim=0, dim_size=x.size(0), reduce=self.aggr
        )
        x = self.node_shell.output(
            x, self.node_net(torch.cat([h, pooled_edges, u_in[batch]], dim=-1))
        )

        # --- global: mean-pool per graph so u is scale-free in graph size ---
        edge_summary = scatter(
            edge_attr, edge_batch, dim=0, dim_size=n_graphs, reduce="mean"
        )
        node_summary = scatter(
            x, batch, dim=0, dim_size=n_graphs, reduce="mean"
        )
        u = self.global_shell.output(
            u, self.global_net(torch.cat([u_in, edge_summary, node_summary], dim=-1))
        )
        return x, edge_attr, u


class MEGNetMPNN(BaseMPNN):
    optional_data_fields = ("batch",)

    def __init__(self, hidden_dim=64, n_layers=3, activation="silu",
                 aggr="sum", dropout=0.1, norm="layernorm",
                 edge_update=True, use_edge_shift=True, norm_position="post"):
        super().__init__()
        if not edge_update:
            raise ValueError(
                "megnet cannot run with edge_update=false: the edge update is "
                "the first of its three levels."
            )
        self.updates_edges = True
        self.use_edge_shift = bool(use_edge_shift)
        self.required_data_fields = BaseMPNN.required_data_fields + (
            ("edge_shift",) if self.use_edge_shift else ()
        )
        self.hidden_dim = hidden_dim
        self.shift_encoder = (
            ShiftEncoder(hidden_dim, activation) if self.use_edge_shift else None
        )
        # Learned initial global state, shared across graphs before any pooling.
        self.global_init = nn.Parameter(torch.zeros(hidden_dim))
        self.layers = nn.ModuleList([
            MEGNetLayer(hidden_dim, activation, aggr, dropout, norm,
                        self.use_edge_shift, norm_position)
            for _ in range(n_layers)
        ])
        self.final_norm = final_norm(hidden_dim, norm, norm_position)
        self.final_edge_norm = final_norm(hidden_dim, norm, norm_position)
        self.final_global_norm = final_norm(hidden_dim, norm, norm_position)
        self.node_fusion = mlp(2 * hidden_dim, hidden_dim, hidden_dim, activation)
        self.edge_fusion = mlp(2 * hidden_dim, hidden_dim, hidden_dim, activation)
        self.node_fusion_shell = ResidualShell(hidden_dim, dropout, norm, norm_position)
        self.edge_fusion_shell = ResidualShell(hidden_dim, dropout, norm, norm_position)

    def forward(self, x, edge_index, edge_attr, edge_shift=None, batch=None,
                return_edge_embeddings=False, **kwargs):
        if batch is None:
            # A single unbatched graph: every node belongs to graph 0.
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        if batch.ndim != 1 or batch.numel() != x.size(0):
            raise ValueError("batch must have one graph index per node, shape [N]")
        if batch.dtype not in (torch.int32, torch.int64):
            raise ValueError("batch graph indices must be integers")
        if batch.device != x.device:
            raise ValueError("batch and node embeddings must be on the same device")
        if (batch < 0).any():
            raise ValueError("batch graph indices must be nonnegative")
        batch = batch.to(dtype=torch.long)
        n_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
        # Both endpoints of an edge are in the same graph, so either works.
        edge_batch = batch[edge_index[0]]
        if not torch.equal(edge_batch, batch[edge_index[1]]):
            raise ValueError("edge_index connects nodes from different graphs in batch")

        shift_attr = None
        if self.use_edge_shift:
            if edge_shift is None:
                raise ValueError("MEGNetMPNN requires edge_shift")
            shift_attr = self.shift_encoder(edge_shift, edge_attr.dtype)

        u = self.global_init.to(x.dtype).expand(n_graphs, self.hidden_dim)
        for layer in self.layers:
            x, edge_attr, u = layer(
                x, edge_index, edge_attr, u, batch, edge_batch,
                n_graphs, shift_attr,
            )
        u = self.final_global_norm(u)
        x = self.node_fusion_shell.output(x, self.node_fusion(torch.cat([
            self.node_fusion_shell.input(x), u[batch],
        ], dim=-1)))
        edge_attr = self.edge_fusion_shell.output(edge_attr, self.edge_fusion(torch.cat([
            self.edge_fusion_shell.input(edge_attr), u[edge_batch],
        ], dim=-1)))
        x = self.final_norm(x)
        edge_attr = self.final_edge_norm(edge_attr)
        if return_edge_embeddings:
            return x, edge_attr
        return x
