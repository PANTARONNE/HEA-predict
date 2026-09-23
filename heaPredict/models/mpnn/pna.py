"""PNA: principal neighbourhood aggregation (Corso et al. 2020).

Concatenates several aggregators, each scaled by node degree:

    m_i = concat_{a in aggregators} concat_{s in scalers} s(d_i) * a_j(m_ij)
    x_i <- x_i + phi_u(x_i, W m_i)

Two measured properties of this data motivate it:

  - ``max`` and ``min`` are *selective* operators. Adsorption energy tracks the
    local d-band width, which in a tight-binding picture is set by the few
    strongest hoppings rather than a linear sum over ~11 neighbours. A sum can
    approximate selection only with a wide network in a specific nonlinear
    regime -- not learnable from 1361 labels.
  - the degree scalers address the in-degree spread (6..12) explicitly instead
    of leaving it inside the message magnitude.

This is the heaviest candidate (multi-aggregator concat), so its parameter
count must be reported alongside its accuracy.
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
    mlp,
    node_degree,
)

AGGREGATORS = ("mean", "max", "min", "std")
SCALERS = ("identity", "amplification", "attenuation")
EPS = 1e-5


def _aggregate(message: torch.Tensor, dst: torch.Tensor, n_nodes: int,
               aggregators: tuple[str, ...]) -> torch.Tensor:
    """Apply each aggregator and concatenate along the feature dimension."""
    outs = []
    for name in aggregators:
        if name == "std":
            # var = E[m^2] - E[m]^2, clamped since it can go slightly negative.
            mean = scatter(message, dst, dim=0, dim_size=n_nodes, reduce="mean")
            mean_sq = scatter(
                message * message, dst, dim=0, dim_size=n_nodes, reduce="mean"
            )
            outs.append(torch.sqrt((mean_sq - mean * mean).clamp(min=EPS)))
        elif name in {"mean", "max", "min", "sum"}:
            outs.append(
                scatter(message, dst, dim=0, dim_size=n_nodes, reduce=name)
            )
        else:
            raise ValueError(f"unknown PNA aggregator {name!r}")
    return torch.cat(outs, dim=-1)


def _scale(aggregated: torch.Tensor, degree: torch.Tensor,
           avg_log_degree: float, scalers: tuple[str, ...]) -> torch.Tensor:
    """Multiply by degree-dependent factors and concatenate."""
    if tuple(scalers) == ("identity",):
        return aggregated
    log_degree = torch.log(degree + 1.0)
    outs = []
    for name in scalers:
        if name == "identity":
            outs.append(aggregated)
        elif name == "amplification":
            outs.append(aggregated * (log_degree / avg_log_degree))
        elif name == "attenuation":
            outs.append(aggregated * (avg_log_degree / (log_degree + EPS)))
        else:
            raise ValueError(f"unknown PNA scaler {name!r}")
    return torch.cat(outs, dim=-1)


class PNALayer(nn.Module):
    def __init__(self, hidden_dim: int, activation: str, dropout: float,
                 norm: str, edge_update: bool, use_edge_shift: bool,
                 aggregators: tuple[str, ...], scalers: tuple[str, ...],
                 avg_log_degree: float, norm_position: str = "post"):
        super().__init__()
        self.aggregators = aggregators
        self.scalers = scalers
        self.avg_log_degree = avg_log_degree
        self.edge_block = (
            EdgeUpdateBlock(
                hidden_dim, activation, dropout, norm, use_edge_shift, norm_position
            )
            if edge_update else None
        )
        self.msg = mlp(3 * hidden_dim, hidden_dim, hidden_dim, activation)
        combined = hidden_dim * len(aggregators) * len(scalers)
        # Project the wide multi-aggregator vector back down before the update,
        # so hidden_dim (and therefore the site readout width) is unchanged.
        self.combine = nn.Linear(combined, hidden_dim)
        self.upd = mlp(2 * hidden_dim, hidden_dim, hidden_dim, activation)
        self.shell = ResidualShell(hidden_dim, dropout, norm, norm_position)

    def forward(self, x, edge_index, edge_attr, degree, shift_attr=None):
        if self.edge_block is not None:
            edge_attr = self.edge_block(edge_attr, x, edge_index, shift_attr)
        src, dst = edge_index[0], edge_index[1]
        h = self.shell.input(x)
        message = self.msg(torch.cat([h[src], h[dst], edge_attr], dim=-1))
        aggregated = _aggregate(message, dst, x.size(0), self.aggregators)
        scaled = _scale(aggregated, degree, self.avg_log_degree, self.scalers)
        update = self.upd(torch.cat([h, self.combine(scaled)], dim=-1))
        return self.shell.output(x, update), edge_attr


class PNAMPNN(BaseMPNN):
    def __init__(self, hidden_dim=64, n_layers=3, activation="silu",
                 aggr="sum", dropout=0.1, norm="layernorm",
                 edge_update=False, use_edge_shift=True, norm_position="post",
                 aggregators=AGGREGATORS, scalers=SCALERS,
                 avg_degree=11.0):
        super().__init__()
        self.updates_edges = bool(edge_update)
        self.use_edge_shift = bool(use_edge_shift) and self.updates_edges
        self.required_data_fields = BaseMPNN.required_data_fields + (
            ("edge_shift",) if self.use_edge_shift else ()
        )
        self.shift_encoder = (
            ShiftEncoder(hidden_dim, activation) if self.use_edge_shift else None
        )
        if avg_degree <= 0:
            raise ValueError(f"avg_degree must be positive, got {avg_degree}")
        # Reference degree for the scalers. Default 11 is the measured median
        # post-cutoff in-degree on this dataset.
        avg_log_degree = float(torch.log(torch.tensor(avg_degree + 1.0)))
        self.layers = nn.ModuleList([
            PNALayer(hidden_dim, activation, dropout, norm, self.updates_edges,
                     self.use_edge_shift, tuple(aggregators), tuple(scalers),
                     avg_log_degree, norm_position)
            for _ in range(n_layers)
        ])
        self.final_norm = final_norm(hidden_dim, norm, norm_position)
        self.final_edge_norm = final_norm(hidden_dim, norm, norm_position)

    def forward(self, x, edge_index, edge_attr, edge_shift=None,
                return_edge_embeddings=False, **kwargs):
        shift_attr = None
        if self.use_edge_shift:
            if edge_shift is None:
                raise ValueError("PNAMPNN with edge updates requires edge_shift")
            shift_attr = self.shift_encoder(edge_shift, edge_attr.dtype)

        degree = node_degree(edge_index, x.size(0), dtype=x.dtype)
        for layer in self.layers:
            x, edge_attr = layer(x, edge_index, edge_attr, degree, shift_attr)
        x = self.final_norm(x)
        if self.updates_edges:
            edge_attr = self.final_edge_norm(edge_attr)
        if return_edge_embeddings:
            return x, edge_attr
        return x
