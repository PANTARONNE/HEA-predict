"""Building blocks shared by every message-passing implementation.

Keeping the residual shell, normalization and edge-update block in one place is
what makes the architecture comparison fair: candidates then differ only in how
they form and aggregate messages, not in their training-stability plumbing.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_scatter import scatter


def _act(name: str) -> nn.Module:
    try:
        return {"silu": nn.SiLU(), "gelu": nn.GELU()}[name]
    except KeyError as exc:
        raise ValueError(f"unknown activation {name!r}; use silu or gelu") from exc


def _norm(name: str, dim: int) -> nn.Module:
    """LayerNorm, Identity, or an explicit error.

    'graphnorm' used to fall through to LayerNorm silently, which meant a
    config could ask for one normalization and quietly get another. A real
    GraphNorm needs `batch` in the MPNN, so it is rejected until implemented.
    """
    if name == "layernorm":
        return nn.LayerNorm(dim)
    if name == "none":
        return nn.Identity()
    raise ValueError(f"unknown norm {name!r}; use layernorm or none")


def mlp(in_dim: int, hidden_dim: int, out_dim: int, activation: str) -> nn.Sequential:
    """The two-layer message/update MLP used throughout."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        _act(activation),
        nn.Linear(hidden_dim, out_dim),
    )


def node_degree(edge_index: torch.Tensor, num_nodes: int,
                dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """In-degree per node as [N, 1], counting the messages each node receives.

    Used by PNA's degree scalers. Measured in-degree here spans 6..12, a 2x
    spread that a plain sum aggregation would leak into message magnitude.
    """
    ones = torch.ones(edge_index.size(1), device=edge_index.device, dtype=dtype)
    degree = scatter(ones, edge_index[1], dim=0, dim_size=num_nodes, reduce="sum")
    return degree.unsqueeze(-1)


class ResidualShell(nn.Module):
    """Residual + dropout + normalization, in pre-norm or post-norm order.

    post (the original, and the default):  x_out = Norm(x + Dropout(f(x)))
    pre:                                   x_out = x + Dropout(f(Norm(x)))

    Post-norm has no clean identity path -- a layer that learns f = 0 still
    returns Norm(x) != x -- so a network cannot neutralize surplus depth. That
    matters on this data: the graph diameter is 2, so a third layer adds no
    reach, and 68% of the label variance is *within* a slab, which uniform
    over-mixing destroys. Pre-norm keeps a bypass, at the cost of needing a
    final norm after the last layer (see ``final_norm``).
    """

    def __init__(self, hidden_dim: int, dropout: float, norm: str,
                 norm_position: str = "post"):
        super().__init__()
        if norm_position not in {"post", "pre"}:
            raise ValueError(
                f"unknown norm_position {norm_position!r}; use post or pre"
            )
        self.norm_position = norm_position
        self.norm = _norm(norm, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def input(self, x: torch.Tensor) -> torch.Tensor:
        """The tensor the layer body should read (normalized iff pre-norm)."""
        return self.norm(x) if self.norm_position == "pre" else x

    def output(self, x: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        """Combine the residual stream with this layer's update."""
        residual = x + self.dropout(update)
        return residual if self.norm_position == "pre" else self.norm(residual)


def final_norm(hidden_dim: int, norm: str, norm_position: str) -> nn.Module:
    """Closing normalization, required by pre-norm and a no-op for post-norm."""
    return _norm(norm, hidden_dim) if norm_position == "pre" else nn.Identity()


class EdgeUpdateBlock(nn.Module):
    """Contextual directed-edge update: e_ij <- e_ij + phi(e_ij, x_i, x_j[, R]).

    Shared by every architecture that opts into ``edge_update``, so the
    Hamiltonian bond states the site readout consumes are formed identically
    across candidates and only the node-side mechanism varies.
    """

    def __init__(self, hidden_dim: int, activation: str, dropout: float,
                 norm: str, use_edge_shift: bool, norm_position: str = "post"):
        super().__init__()
        self.use_edge_shift = use_edge_shift
        in_dim = (4 if use_edge_shift else 3) * hidden_dim
        self.net = mlp(in_dim, hidden_dim, hidden_dim, activation)
        self.shell = ResidualShell(hidden_dim, dropout, norm, norm_position)

    def forward(self, edge_attr: torch.Tensor, x: torch.Tensor,
                edge_index: torch.Tensor,
                shift_attr: torch.Tensor | None = None) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        e_in = self.shell.input(edge_attr)
        inputs = [e_in, x[src], x[dst]]
        if self.use_edge_shift:
            if shift_attr is None:
                raise ValueError(
                    "edge_shift embeddings are required when use_edge_shift=True"
                )
            inputs.append(shift_attr)
        return self.shell.output(edge_attr, self.net(torch.cat(inputs, dim=-1)))


class ShiftEncoder(nn.Module):
    """Encode integer periodic image vectors R into the hidden space."""

    def __init__(self, hidden_dim: int, activation: str):
        super().__init__()
        self.net = mlp(3, hidden_dim, hidden_dim, activation)

    def forward(self, edge_shift: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if edge_shift.ndim != 2 or edge_shift.size(-1) != 3:
            raise ValueError(
                f"edge_shift must have shape [E, 3], got {tuple(edge_shift.shape)}"
            )
        return self.net(edge_shift.to(dtype=dtype))


class GeometryEncoder(nn.Module):
    """Encode Gaussian RBF distance features into the hidden space.

    GraphBackbone builds this for Hamiltonian ``graph.edge_geometry='rbf'``
    and adds its output to the electronic edge embeddings before the MPNN.
    """

    def __init__(self, n_rbf: int, hidden_dim: int, activation: str):
        super().__init__()
        self.n_rbf = n_rbf
        self.net = mlp(n_rbf, hidden_dim, hidden_dim, activation)

    def forward(self, edge_geom: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if edge_geom.ndim != 2 or edge_geom.size(-1) != self.n_rbf:
            raise ValueError(
                f"edge_geom must have shape [E, {self.n_rbf}], got "
                f"{tuple(edge_geom.shape)}"
            )
        return self.net(edge_geom.to(dtype=dtype))
