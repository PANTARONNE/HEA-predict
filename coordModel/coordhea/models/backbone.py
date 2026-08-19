"""Coordinate baseline backbone and adsorption-energy model."""
from __future__ import annotations

import torch.nn as nn

from .encoders import EdgeEncoder, NodeEncoder
from .heads import EnergyHead, pool_anchors
from .mpnn import MPNNBackbone


class CoordBackbone(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        model_cfg = cfg["model"]
        graph_cfg = cfg["graph"]
        hidden = int(model_cfg["hidden_dim"])
        self.node_encoder = NodeEncoder(
            int(graph_cfg.get("node_feature_dim", 50)), hidden, model_cfg["activation"]
        )
        self.edge_encoder = EdgeEncoder(int(graph_cfg["n_rbf"]), hidden, model_cfg["activation"])
        self.mpnn = MPNNBackbone(
            hidden_dim=hidden,
            n_layers=int(model_cfg["n_mpnn_layers"]),
            activation=model_cfg["activation"],
            aggr=model_cfg["aggr"],
            dropout=float(model_cfg["dropout"]),
            norm=model_cfg["norm"],
        )
        self.hidden_dim = hidden

    def forward(self, data):
        nodes = self.node_encoder(data.x)
        edges = self.edge_encoder(data.edge_attr)
        return self.mpnn(nodes, data.edge_index, edges)


class CoordEnergyModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.backbone = CoordBackbone(cfg)
        model_cfg = cfg["model"]
        self.pool_mode = model_cfg["pool"]
        pooled_dim = self.backbone.hidden_dim * (2 if self.pool_mode == "sum_max" else 1)
        self.head = EnergyHead(
            pooled_dim,
            self.backbone.hidden_dim,
            model_cfg["activation"],
            float(model_cfg["dropout"]),
        )

    def forward(self, data):
        node_emb = self.backbone(data)
        site_emb = pool_anchors(node_emb, data.site_anchor_index, self.pool_mode)
        return self.head(site_emb)

