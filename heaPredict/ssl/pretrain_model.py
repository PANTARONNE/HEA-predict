"""SSL model: backbone + reconstruction decoders + spin-swap consistency.

MHM decoders (MODEL_DESIGN 8.5.3):
  - edge decoder: predict masked H_ij block (50 dims) from (x_i, x_j).
  - node decoder: predict masked onsite block; onsite is Hermitian, so we
    predict the upper triangle per 5x5 channel and symmetrize on reconstruction.

Spin-swap consistency (8.5.4): swapping up/down maps avg->avg, spin->-spin.
We build a swapped view and penalize the difference in node embeddings.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..models.backbone import GraphBackbone
from .masking import make_masks, corrupt_inputs

IN_DIM = 2 * 5 * 5  # (avg, spin) x 5 x 5


def _act(name: str) -> nn.Module:
    return {"silu": nn.SiLU(), "gelu": nn.GELU()}[name]


class SSLModel(nn.Module):
    def __init__(self, cfg: dict, backbone: GraphBackbone | None = None):
        super().__init__()
        self.cfg = cfg
        if cfg["variant"] != "hamiltonian":
            raise ValueError("Hamiltonian SSL requires variant='hamiltonian'")
        self.backbone = backbone if backbone is not None else GraphBackbone(cfg)
        h = self.backbone.hidden_dim
        act = cfg["model"]["activation"]
        dh = cfg["ssl"]["decoder_hidden"]
        # edge decoder: [x_i | x_j] -> 50
        self.edge_dec = nn.Sequential(
            nn.Linear(2 * h, dh), _act(act), nn.Linear(dh, IN_DIM)
        )
        # node decoder: x_i -> 50 (onsite block reconstruction)
        self.node_dec = nn.Sequential(
            nn.Linear(h, dh), _act(act), nn.Linear(dh, IN_DIM)
        )

    def _swap_spin(self, x_flat: torch.Tensor) -> torch.Tensor:
        """Flip sign of the spin channel of a flattened (avg,spin,5,5) tensor."""
        v = x_flat.view(-1, 2, 5, 5).clone()
        v[:, 1] = -v[:, 1]   # spin channel -> -spin
        return v.view(-1, IN_DIM)

    def forward_mhm(self, data, generator=None):
        """One MHM forward pass. Returns dict of losses (edge, node)."""
        node_mask, edge_mask = make_masks(data, self.cfg["ssl"]["mask_ratio"], generator)

        # targets are the ORIGINAL (standardized) blocks
        node_target = data.x[node_mask]
        edge_target = data.edge_attr[edge_mask]

        # BERT-style corruption of the masked inputs
        node_apply_tok, x_corrupt = corrupt_inputs(
            data.x, node_mask, self.cfg["ssl"], generator)
        edge_apply_tok, e_corrupt = corrupt_inputs(
            data.edge_attr, edge_mask, self.cfg["ssl"], generator)

        # temporarily swap in corrupted features
        data_x_bak, data_e_bak = data.x, data.edge_attr
        data.x, data.edge_attr = x_corrupt, e_corrupt
        x0 = self.backbone.node_encoder(data.x, mask=node_apply_tok)
        e = self.backbone.edge_encoder(data.edge_attr, mask=edge_apply_tok)
        x = self.backbone.mpnn(x0, data.edge_index, e)
        data.x, data.edge_attr = data_x_bak, data_e_bak

        losses = {}
        if edge_mask.any():
            src, dst = data.edge_index[0], data.edge_index[1]
            pred_e = self.edge_dec(torch.cat([x[src], x[dst]], dim=-1))[edge_mask]
            losses["mhm_edge"] = nn.functional.mse_loss(pred_e, edge_target)
        else:
            losses["mhm_edge"] = x.sum() * 0.0
        if node_mask.any():
            pred_n = self.node_dec(x)[node_mask]
            pred_n = _symmetrize(pred_n)
            losses["mhm_node"] = nn.functional.mse_loss(pred_n, _symmetrize(node_target))
        else:
            losses["mhm_node"] = x.sum() * 0.0
        return losses

    def forward_spin_consistency(self, data):
        """L_spin: node embeddings should be invariant to global up/down swap."""
        x_orig = self.backbone(data)
        x_bak, e_bak = data.x, data.edge_attr
        data.x = self._swap_spin(data.x)
        data.edge_attr = self._swap_spin(data.edge_attr)
        x_swap = self.backbone(data)
        data.x, data.edge_attr = x_bak, e_bak
        return nn.functional.mse_loss(x_orig, x_swap)


def _symmetrize(flat: torch.Tensor) -> torch.Tensor:
    """Symmetrize each 5x5 channel of a flattened (K,2,5,5) tensor: (M+M^T)/2."""
    v = flat.view(-1, 2, 5, 5)
    v = 0.5 * (v + v.transpose(-1, -2))
    return v.reshape(flat.shape)
