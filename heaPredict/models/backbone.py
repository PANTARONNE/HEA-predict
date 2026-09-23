"""Shared graph backbone and adsorption-energy model."""
from __future__ import annotations

import copy
import re

import torch
import torch.nn as nn

from .encoders import NodeEncoder, EdgeEncoder
from .mpnn import build_mpnn
from .mpnn.layers import GeometryEncoder
from .heads import EnergyHead, pool_site, site_readout_dim


# Submodule renames from the shared-layers refactor. The forward computation is
# bitwise unchanged, so checkpoints written before it stay loadable: only the
# parameter paths moved. Longest prefixes first, since some are nested.
_LEGACY_KEY_RULES = (
    # (regex on the legacy path, replacement). Each is anchored on a fragment
    # that only the OLD layout produces, so applying the migration to a
    # current-format state dict is a no-op.
    (re.compile(r"^mpnn\.shift_encoder\.(\d+)\."), r"mpnn.shift_encoder.net.\1."),
    (re.compile(r"^(mpnn\.layers\.\d+)\.edge_upd\."), r"\1.edge_block.net."),
    (re.compile(r"^(mpnn\.layers\.\d+)\.edge_norm\."), r"\1.edge_block.shell.norm."),
    (re.compile(r"^(mpnn\.layers\.\d+)\.node_norm\."), r"\1.node_shell.norm."),
    # Node-only 'residual': MPNNLayer.norm became MPNNLayer.shell.norm.
    (re.compile(r"^(mpnn\.layers\.\d+)\.norm\."), r"\1.shell.norm."),
)


def migrate_backbone_state_dict(state: dict, prefix: str = "") -> dict:
    """Rename legacy keys beneath this backbone without changing tensors.

    ``prefix`` is empty for a standalone backbone and usually ``backbone.``
    inside EnergyModel/SSLModel. Refuse ambiguous mixed old/new checkpoints
    rather than silently overwriting one of their parameters.
    """
    migrated = copy.copy(state)
    for original_key, value in state.items():
        if not original_key.startswith(prefix):
            continue
        key = original_key[len(prefix):]
        for pattern, replacement in _LEGACY_KEY_RULES:
            key = pattern.sub(replacement, key)
        key = prefix + key
        if key == original_key:
            continue
        if key in migrated:
            raise RuntimeError(
                f"checkpoint key collision: {original_key!r} maps to {key!r}, "
                "which is already present"
            )
        del migrated[original_key]
        migrated[key] = value
    return migrated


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
        self.geometry_encoder = None
        # Coordinate edge_attr already contains RBF features. Only Hamiltonian
        # graphs have a separate, optional distance branch.
        if cfg["variant"] == "hamiltonian":
            graph_cfg = cfg.get("graph", {})
            geometry = graph_cfg.get("edge_geometry", "none")
            if geometry not in {"none", "rbf"}:
                raise ValueError(f"unknown graph.edge_geometry {geometry!r}")
            if geometry == "rbf":
                self.geometry_encoder = GeometryEncoder(
                    int(graph_cfg.get("geometry_n_rbf", 50)), h, m["activation"]
                )

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # This entry point runs during recursive parent-model loads too;
        # overriding load_state_dict alone only covers standalone backbones.
        migrated = migrate_backbone_state_dict(state_dict, prefix)
        state_dict.clear()
        state_dict.update(migrated)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def encode(self, data, node_mask=None, edge_mask=None, *,
               node_features=None, edge_features=None):
        """Encode electronic inputs (possibly corrupted by SSL) and geometry.

        Masks/corruption affect only Hamiltonian features. Distances remain
        visible while reconstructing masked blocks, and never enter their
        per-matrix-element standardization or reconstruction targets.
        """
        x0 = self.node_encoder(
            data.x if node_features is None else node_features, mask=node_mask
        )
        e = self.edge_encoder(
            data.edge_attr if edge_features is None else edge_features, mask=edge_mask
        )
        if self.geometry_encoder is not None:
            edge_geom = getattr(data, "edge_geom", None)
            if edge_geom is None:
                raise ValueError("graph.edge_geometry='rbf' requires data.edge_geom")
            expected_shape = (e.size(0), self.geometry_encoder.n_rbf)
            if tuple(edge_geom.shape) != expected_shape:
                raise ValueError(
                    f"edge_geom must have shape {expected_shape}, "
                    f"got {tuple(edge_geom.shape)}"
                )
            e = e + self.geometry_encoder(edge_geom, e.dtype)
        return x0, e

    def mpnn_inputs(self, data) -> dict:
        """Collect the batch attributes the selected MPNN declares it needs.

        ``edge_index`` and ``edge_attr`` are passed positionally, so only the
        extra fields end up here. A declared field that the batch does not
        carry fails loudly: silently passing None would let, say, a geometry
        config that was never enabled degrade into a different model.
        """
        extras = {}
        for field in self.mpnn.required_data_fields:
            if field in ("edge_index", "edge_attr"):
                continue
            value = getattr(data, field, None)
            if value is None:
                raise ValueError(
                    f"{type(self.mpnn).__name__} requires batch field "
                    f"{field!r}, which this dataset does not provide"
                    + (
                        "; set graph.edge_geometry='rbf'"
                        if field in ("edge_geom", "edge_vec") else ""
                    )
                )
            extras[field] = value
        for field in self.mpnn.optional_data_fields:
            if field in ("edge_index", "edge_attr") or field in extras:
                continue
            value = getattr(data, field, None)
            if value is not None:
                extras[field] = value
            elif field == "batch":
                # MEGNet can infer single-graph membership, but silently
                # collapsing a known batch would mix slab compositions.
                ptr = getattr(data, "ptr", None)
                if ((ptr is not None and ptr.numel() > 2)
                        or getattr(data, "num_graphs", 1) > 1):
                    raise ValueError(
                        "multi-graph input requires batch node membership"
                    )
        return extras

    def forward_states(self, data, node_mask=None, edge_mask=None):
        """Return final node and edge embeddings from the selected MPNN."""
        x0, e = self.encode(data, node_mask, edge_mask)
        return self.mpnn(
            x0,
            data.edge_index,
            e,
            return_edge_embeddings=True,
            **self.mpnn_inputs(data),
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
            anchor_mask=getattr(data, "site_anchor_mask", None),
            pair_mask=getattr(data, "site_pair_mask", None),
        )
        return self.head(z)                              # [M_total]
