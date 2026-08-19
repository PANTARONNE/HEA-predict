"""Masked Hamiltonian Modeling: masking utilities (MODEL_DESIGN 8.5.3).

Masking rules:
  - Select a fraction rho of edges and nodes.
  - Masked EDGES must be masked together with their Hermitian partner
    (i,j,R) <-> (j,i,-R) to preserve periodic Hermitian symmetry.
  - BERT-style corruption among masked entries: 80% -> [MASK], 10% -> random
    other block, 10% -> keep original. Reconstruction target is always the
    original (standardized) block; loss is computed only on masked entries.
"""
from __future__ import annotations

import numpy as np
import torch


def _edge_pair_groups(edge_index: torch.Tensor, edge_shift: torch.Tensor):
    """Group edge ids by undirected Hermitian key min((i,j,R),(j,i,-R))."""
    src = edge_index[0].tolist()
    dst = edge_index[1].tolist()
    sh = edge_shift.tolist()
    groups: dict = {}
    for e in range(len(src)):
        i, j = src[e], dst[e]
        R = tuple(sh[e])
        negR = tuple(-x for x in R)
        key = min((i, j, R), (j, i, negR))
        groups.setdefault(key, []).append(e)
    return list(groups.values())


def make_masks(data, mask_ratio: float, generator: torch.Generator | None = None):
    """Return (node_mask, edge_mask) boolean tensors marking masked entries.

    Edge masking is applied per Hermitian pair-group so partners share a fate.
    """
    device = data.x.device
    N = data.x.size(0)
    E = data.edge_attr.size(0)

    # nodes
    node_rand = torch.rand(N, generator=generator, device="cpu")
    node_mask = (node_rand < mask_ratio).to(device)

    # edges: decide per group
    edge_mask = torch.zeros(E, dtype=torch.bool)
    groups = _edge_pair_groups(data.edge_index.cpu(), data.edge_shift.cpu())
    grp_rand = torch.rand(len(groups), generator=generator, device="cpu")
    for gi, es in enumerate(groups):
        if grp_rand[gi] < mask_ratio:
            for e in es:
                edge_mask[e] = True
    edge_mask = edge_mask.to(device)
    return node_mask, edge_mask


def corrupt_inputs(x: torch.Tensor, mask: torch.Tensor, cfg: dict,
                   generator: torch.Generator | None = None):
    """Return (input_replacement_mask, x_maybe_random).

    Produces, for masked positions, the BERT-style split:
      - keep the original target x unchanged (returned separately by caller);
      - `apply_mask_token`: positions to replace by the encoder's [MASK];
      - `x_corrupt`: a copy of x where 'random' positions are shuffled to other
        rows' blocks (10%). 'keep' positions (10%) are left as-is.

    The encoder replaces `apply_mask_token` rows with its learnable token, so
    here we only handle the random-block substitution and signal which rows
    get the [MASK] token.
    """
    idx = torch.nonzero(mask, as_tuple=False).view(-1)
    if idx.numel() == 0:
        return torch.zeros_like(mask), x

    r = torch.rand(idx.numel(), generator=generator, device="cpu").to(x.device)
    p_mask = cfg["corrupt_mask"]
    p_rand = cfg["corrupt_random"]
    apply_mask_token = torch.zeros_like(mask)
    x_corrupt = x.clone()

    is_mask = r < p_mask
    is_rand = (r >= p_mask) & (r < p_mask + p_rand)
    apply_mask_token[idx[is_mask]] = True

    rand_positions = idx[is_rand]
    if rand_positions.numel() > 0:
        donor = torch.randint(0, x.size(0), (rand_positions.numel(),),
                              generator=generator, device="cpu").to(x.device)
        x_corrupt[rand_positions] = x[donor]
    return apply_mask_token, x_corrupt
