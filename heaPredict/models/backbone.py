"""Shared graph backbone and adsorption-energy model."""
from __future__ import annotations

import torch
import torch.nn as nn

from .encoders import NodeEncoder, EdgeEncoder
from .mpnn import build_mpnn
from .heads import EnergyHead, pool_site, site_readout_dim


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
    """Backbone + site pooling (anchors, optionally bonds) + regression head."""

    def __init__(self, cfg: dict, backbone: GraphBackbone | None = None):
        super().__init__()
        self.cfg = cfg
        self.backbone = backbone if backbone is not None else GraphBackbone(cfg)
        m = cfg["model"]
        self.pool_mode = m["pool"]
        # 'none' keeps the onsite-only readout; 'sym_sum' also reads the three
        # anchor-anchor bonds. Allowed on the node-only MPNN too, where the
        # bond states are the encoded H_ij blocks without context -- that is a
        # deliberate ablation, not a mistake.
        self.site_edge_readout = m.get("site_edge_readout", "none")
        pooled_dim = site_readout_dim(
            self.backbone.hidden_dim, self.pool_mode, self.site_edge_readout
        )
        self.head = EnergyHead(pooled_dim, m["hidden_dim"], m["activation"], m["dropout"])

    def forward(self, data) -> torch.Tensor:
        x, e = self.backbone.forward_states(data)        # [N_total, H], [E_total, H]
        # site_anchor_index / site_pair_edge_index are already offset into the
        # batched node / edge space by PyG's __inc__ rule (see SlabData).
        z = pool_site(
            x,
            e,
            data.site_anchor_index,                      # [M_total, 3]
            getattr(data, "site_pair_edge_index", None), # [M_total, 3, 2]
            self.pool_mode,
            self.site_edge_readout,
        )
        return self.head(z)                              # [M_total]
