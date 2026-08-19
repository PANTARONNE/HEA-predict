"""Full models: shared backbone + task-specific heads.

Backbone (transferable across pretrain/finetune):
    NodeEncoder, EdgeEncoder, MPNNBackbone.

HEAEnergyModel: backbone + anchor pooling + single energy regression head.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .encoders import NodeEncoder, EdgeEncoder
from .mpnn import MPNNBackbone
from .heads import EnergyHead, pool_anchors


class Backbone(nn.Module):
    """Encoders + message passing. Produces node embeddings [N, H]."""

    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg["model"]
        h = m["hidden_dim"]
        self.node_encoder = NodeEncoder(h, m["activation"])
        self.edge_encoder = EdgeEncoder(h, m["activation"])
        self.mpnn = MPNNBackbone(
            hidden_dim=h,
            n_layers=m["n_mpnn_layers"],
            activation=m["activation"],
            aggr=m["aggr"],
            dropout=m["dropout"],
            norm=m["norm"],
        )
        self.hidden_dim = h

    def encode(self, data, node_mask=None, edge_mask=None):
        """Return (x0, e) initial embeddings; masks used during SSL."""
        x0 = self.node_encoder(data.x, mask=node_mask)
        e = self.edge_encoder(data.edge_attr, mask=edge_mask)
        return x0, e

    def forward(self, data, node_mask=None, edge_mask=None):
        x0, e = self.encode(data, node_mask, edge_mask)
        x = self.mpnn(x0, data.edge_index, e)
        return x


class HEAEnergyModel(nn.Module):
    """Backbone + anchor pooling + energy regression head."""

    def __init__(self, cfg: dict, backbone: Backbone | None = None):
        super().__init__()
        self.cfg = cfg
        self.backbone = backbone if backbone is not None else Backbone(cfg)
        m = cfg["model"]
        self.pool_mode = m["pool"]
        pooled_dim = self.backbone.hidden_dim * (2 if self.pool_mode == "sum_max" else 1)
        self.head = EnergyHead(pooled_dim, m["hidden_dim"], m["activation"], m["dropout"])

    def forward(self, data) -> torch.Tensor:
        x = self.backbone(data)                          # [N_total, H]
        # site_anchor_index is already offset into the batched node space by
        # PyG's __inc__ rule (see SlabData.__inc__).
        anchor = data.site_anchor_index                  # [M_total, 3]
        z = pool_anchors(x, anchor, self.pool_mode)      # [M_total, .]
        return self.head(z)                              # [M_total]
