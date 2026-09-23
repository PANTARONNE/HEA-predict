"""PyG Dataset: SlabRecord -> graph tensors -> torch_geometric.data.Data.

Each slab is one graph sample. Sites (with finite labels) are attached as
per-graph attributes: site_anchor_index [M, 3] and y [M]. During pooling the
model pools the 2 or 3 valid anchor nodes, excluding masked padding.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data, Dataset

from .reader import read_slab
from ...graph.hamiltonian import build_graph


class SlabData(Data):
    """Data subclass controlling batch-time index incrementing.

    - edge_index increments by num_nodes (default behaviour, kept).
    - site_anchor_index also refers to node indices, so it must increment by
      num_nodes too. PyG's name-based rule already increments any attr whose
      key contains 'index'; we make that explicit and correct here.
    - site_pair_edge_index refers to EDGE ids, so it must increment by
      num_edges. The name-based rule would wrongly offset it by num_nodes.
    - edge_shift / y / y_raw / num_sites concatenate without incrementing.
    """

    def __inc__(self, key, value, *args, **kwargs):
        if key == "site_anchor_index":
            return self.num_nodes
        if key == "site_pair_edge_index":
            return self.num_edges
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key in ("site_anchor_index", "site_pair_edge_index"):
            return 0  # [M, ...] -> concat along sites
        return super().__cat_dim__(key, value, *args, **kwargs)


def graph_to_data(g: dict, slab_id: str, standardizer=None) -> Data:
    """Convert a build_graph() dict into a PyG Data object (optionally normalized)."""
    node_x = g["node_x"]
    edge_x = g["edge_x"]
    energy = g["energy"]
    if standardizer is not None:
        node_x = standardizer.transform_node(node_x)
        edge_x = standardizer.transform_edge(edge_x)
        y = standardizer.transform_energy(energy)
    else:
        y = energy

    N = node_x.shape[0]
    data = SlabData(
        x=torch.from_numpy(node_x.reshape(N, -1).astype(np.float32)),  # [N, 2*5*5=50]
        edge_index=torch.from_numpy(g["edge_index"]),
        edge_attr=torch.from_numpy(edge_x.reshape(edge_x.shape[0], -1).astype(np.float32)),
    )
    data.num_nodes = N
    data.edge_shift = torch.from_numpy(g["edge_shift"])
    if g.get("edge_geom") is not None:
        # [E, n_rbf] bounded RBF features; left in native scale like the
        # coordinate variant, so they never share the per-matrix-element
        # Hamiltonian statistics.
        data.edge_geom = torch.from_numpy(g["edge_geom"].astype(np.float32))
        data.edge_distance = torch.from_numpy(
            g["edge_distance"].astype(np.float32)
        )
        # Raw displacement vectors, needed only by equivariant architectures.
        data.edge_vec = torch.from_numpy(g["edge_vec"].astype(np.float32))
    data.site_anchor_index = torch.from_numpy(g["site_anchor_index"])   # [M, 3]
    data.site_anchor_mask = torch.from_numpy(g.get(
        "site_anchor_mask", np.ones(g["site_anchor_index"].shape, dtype=bool)
    ))
    data.site_pair_mask = torch.from_numpy(g.get(
        "site_pair_mask", np.ones(g["site_anchor_index"].shape, dtype=bool)
    ))
    data.site_pair_edge_index = torch.from_numpy(
        g["site_pair_edge_index"]
    )                                                                   # [M, 3, 2]
    data.y = torch.from_numpy(y.astype(np.float32))                     # [M] normalized
    data.y_raw = torch.from_numpy(energy.astype(np.float32))            # [M] eV
    data.num_sites = torch.tensor([g["site_anchor_index"].shape[0]], dtype=torch.long)
    data.slab_id = slab_id
    return data


class SlabDataset(Dataset):
    """In-memory-ish dataset over a list of slab directories.

    Records are read and graph-built once at construction; normalization is
    applied lazily at __getitem__ so the same dataset can be re-normalized with
    a different (fold-specific) Standardizer.
    """

    def __init__(self, slab_dirs, cfg: dict, standardizer=None, tau_H: float = 0.0):
        super().__init__()
        self.cfg = cfg
        self.standardizer = standardizer
        gcfg = cfg["graph"]
        dcfg = cfg["data"]
        self.records = []
        self.slab_ids: list[str] = []
        self.graphs: list[dict] = []
        for d in slab_dirs:
            rec = read_slab(
                d,
                adsorbate=dcfg["adsorbate"],
                energy_key=dcfg["energy_key"],
                drop_nonfinite_labels=dcfg["drop_nonfinite_labels"],
                allow_missing_site_metadata=not dcfg["require_site_metadata"],
            )
            g = build_graph(
                rec,
                spin_repr=gcfg["spin_repr"],
                tau_H=tau_H,
                k_min=gcfg["k_min"],
                k_max=gcfg["k_max"],
                keep_reverse_pairs=gcfg["keep_reverse_pairs"],
                edge_geometry=gcfg.get("edge_geometry", "none"),
                geometry_rbf_cutoff=float(gcfg.get("geometry_rbf_cutoff", 7.5)),
                geometry_n_rbf=int(gcfg.get("geometry_n_rbf", 50)),
                geometry_smooth_cutoff=bool(
                    gcfg.get("geometry_smooth_cutoff", True)
                ),
            )
            self.records.append(rec)
            self.slab_ids.append(rec.slab_id)
            self.graphs.append(g)

    def set_standardizer(self, standardizer):
        self.standardizer = standardizer

    def len(self) -> int:
        return len(self.graphs)

    def get(self, idx: int) -> Data:
        return graph_to_data(self.graphs[idx], self.slab_ids[idx], self.standardizer)
