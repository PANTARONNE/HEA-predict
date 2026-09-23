"""Site pooling over 2 or 3 anchor atoms + prediction heads (MODEL_DESIGN 7.2).

Pooling is permutation-invariant over valid anchors (up to 3):
    z_s = concat( sum_a x_a , max_a x_a )   (sum_max)

Optionally the three anchor-anchor bonds are read out as well, so the head
sees the hopping blocks H_ij that set the local d-band width and not only the
onsite blocks. Invariance is preserved at all three levels:
  - within a bond: s_p = (e_{u->v} + e_{v->u}) / 2 is direction-symmetric,
    mirroring H_ij(R) = H_ji(-R)^T;
  - across the three bonds: sum/max over p, like the anchor pooling;
  - the bond term is concatenated, so anchor permutations leave z_s unchanged.

Energy head is a single MLP -> scalar (finite-label regression only).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _pool_valid(values: torch.Tensor, mode: str,
                mask: torch.Tensor | None = None) -> torch.Tensor:
    """Pool a fixed-width set, excluding padded entries from every reduction."""
    if mask is not None:
        if mask.shape != values.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("site mask must be boolean with shape [M, 3]")
        valid = mask.unsqueeze(-1)
        summed = values.masked_fill(~valid, 0.0).sum(dim=1)
        if mode == "sum":
            return summed
        if mode == "mean":
            return summed / mask.sum(dim=1, keepdim=True).clamp(min=1)
        if mode == "sum_max":
            maximum = values.masked_fill(~valid, -torch.inf).max(dim=1).values
            return torch.cat([summed, maximum], dim=-1)
    else:
        if mode == "sum":
            return values.sum(dim=1)
        if mode == "mean":
            return values.mean(dim=1)
        if mode == "sum_max":
            return torch.cat([values.sum(dim=1), values.max(dim=1).values], dim=-1)
    raise ValueError(f"unknown pool mode {mode}")


def pool_anchors(node_emb: torch.Tensor, anchor_index: torch.Tensor,
                 mode: str = "sum_max", mask: torch.Tensor | None = None) -> torch.Tensor:
    """node_emb: [N_total, H]; anchor_index: [M, 3] node indices (global).

    Returns site representation z: [M, H] (sum/mean) or [M, 2H] (sum_max).
    ``mask`` excludes padded slots; None preserves the three-anchor behavior.
    """
    a = node_emb[anchor_index]  # [M, 3, H]
    return _pool_valid(a, mode, mask)


def pool_anchor_bonds(edge_emb: torch.Tensor, pair_edge_index: torch.Tensor,
                      mode: str = "sym_sum", mask: torch.Tensor | None = None) -> torch.Tensor:
    """edge_emb: [E_total, H]; pair_edge_index: [M, 3, 2] directed edge ids.

    The last dim holds (forward, reverse) ids of the same physical bond.
    Returns bond representation [M, 2H] (sum and max over the 3 bonds).
    """
    if mode != "sym_sum":
        raise ValueError(f"unknown site edge readout mode {mode}")
    bonds = edge_emb[pair_edge_index]              # [M, 3, 2, H]
    s = 0.5 * bonds.sum(dim=2)                     # [M, 3, H] direction-symmetric
    return _pool_valid(s, "sum_max", mask)


def site_readout_dim(hidden_dim: int, pool_mode: str, edge_mode: str) -> int:
    """Width of the vector produced by pool_site for the given modes."""
    dim = hidden_dim * (2 if pool_mode == "sum_max" else 1)
    if edge_mode != "none":
        dim += 2 * hidden_dim
    return dim


def pool_site(node_emb: torch.Tensor, edge_emb: torch.Tensor,
              anchor_index: torch.Tensor, pair_edge_index: torch.Tensor | None,
              pool_mode: str = "sum_max", edge_mode: str = "none",
              anchor_mask: torch.Tensor | None = None,
              pair_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Full site representation: anchor pooling, optionally plus bond pooling."""
    z = pool_anchors(node_emb, anchor_index, pool_mode, anchor_mask)
    if edge_mode == "none":
        return z
    if pair_edge_index is None:
        raise ValueError(
            "site edge readout requires site_pair_edge_index on the batch"
        )
    return torch.cat([z, pool_anchor_bonds(edge_emb, pair_edge_index, edge_mode, pair_mask)], dim=-1)


class EnergyHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, activation: str = "silu",
                 dropout: float = 0.1):
        super().__init__()
        act = {"silu": nn.SiLU(), "gelu": nn.GELU()}[activation]
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            act,
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)  # [M]
