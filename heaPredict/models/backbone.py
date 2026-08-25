"""Shared graph backbone and adsorption-energy model."""
from __future__ import annotations

import torch
import torch.nn as nn

from .encoders import NodeEncoder, EdgeEncoder
from .mpnn import build_mpnn
from .heads import EnergyHead, pool_anchors


def feature_dimensions(cfg: dict) -> tuple[int, int]:
    variant = cfg["variant"]
    if variant == "hamiltonian":
        return 50, 50
    if variant == "coordinate":
        graph_cfg = cfg["graph"]
        return int(graph_cfg["node_feature_dim"]), int(graph_cfg["n_rbf"])
    raise ValueError(f"unknown model variant {variant!r}")


class GraphBackbone(nn.Module):
    """Encoders + message passing. Produces node embeddings [N, H]."""

    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg["model"]
        h = int(m["hidden_dim"])
        node_dim, edge_dim = feature_dimensions(cfg)
        self.node_encoder = NodeEncoder(node_dim, h, m["activation"])
        self.edge_encoder = EdgeEncoder(edge_dim, h, m["activation"])
        mpnn_cfg = {"activation": m["activation"], **m["mpnn"]}
        self.mpnn = build_mpnn(mpnn_cfg, h)
        self.hidden_dim = h

    def encode(self, data, node_mask=None, edge_mask=None):
        """Return (x0, e) initial embeddings; masks used during SSL."""
        x0 = self.node_encoder(data.x, mask=node_mask)
        e = self.edge_encoder(data.edge_attr, mask=edge_mask)
        return x0, e

    def forward_states(self, data, node_mask=None, edge_mask=None):
        """Return final node and edge embeddings from the selected MPNN."""
        x0, e = self.encode(data, node_mask, edge_mask)
        return self.mpnn(
            x0,
            data.edge_index,
            e,
            edge_shift=getattr(data, "edge_shift", None),
            return_edge_embeddings=True,
        )

    def forward(self, data, node_mask=None, edge_mask=None):
        x, _ = self.forward_states(data, node_mask, edge_mask)
        return x


class EnergyModel(nn.Module):
    """Backbone + anchor pooling + energy regression head."""

    def __init__(self, cfg: dict, backbone: GraphBackbone | None = None):
        super().__init__()
        self.cfg = cfg
        self.backbone = backbone if backbone is not None else GraphBackbone(cfg)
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
