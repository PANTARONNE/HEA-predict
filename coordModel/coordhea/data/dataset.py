"""PyG dataset for element-and-distance coordinate graphs."""
from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data, Dataset

from hamModel.hea.data.slab_reader import read_slab as read_hamiltonian_slab
from hamModel.hea.graph.build import build_topology as build_hamiltonian_topology
from hamModel.hea.graph.build import resolve_tau_from_quantile

from .slab_reader import read_slab
from ..graph.build import build_graph


class CoordSlabData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == "site_anchor_index":
            return self.num_nodes
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key == "site_anchor_index":
            return 0
        return super().__cat_dim__(key, value, *args, **kwargs)


def graph_to_data(graph: dict, slab_id: str, standardizer=None) -> CoordSlabData:
    node_x = graph["node_x"]
    edge_x = graph["edge_x"]
    energy = graph["energy"]
    if standardizer is not None:
        node_x = standardizer.transform_node(node_x)
        edge_x = standardizer.transform_edge(edge_x)
        target = standardizer.transform_energy(energy)
    else:
        target = energy

    data = CoordSlabData(
        x=torch.from_numpy(node_x.astype("float32")),
        edge_index=torch.from_numpy(graph["edge_index"]),
        edge_attr=torch.from_numpy(edge_x.astype("float32")),
    )
    data.num_nodes = node_x.shape[0]
    data.edge_shift = torch.from_numpy(graph["edge_shift"])
    data.edge_distance = torch.from_numpy(graph["edge_distance"])
    data.site_anchor_index = torch.from_numpy(graph["site_anchor_index"])
    data.y = torch.from_numpy(target.astype("float32"))
    data.y_raw = torch.from_numpy(energy.astype("float32"))
    data.num_sites = torch.tensor([graph["site_anchor_index"].shape[0]], dtype=torch.long)
    data.slab_id = slab_id
    return data


def _validate_hamiltonian_alignment(coord_record, ham_record) -> None:
    """Fail closed if a Hamiltonian topology cannot index the coordinate record."""
    prefix = coord_record.slab_id
    if coord_record.slab_id != ham_record.slab_id:
        raise ValueError(f"slab ID mismatch: coord={prefix}, ham={ham_record.slab_id}")
    if coord_record.atom_ids != ham_record.surface_atom_ids:
        raise ValueError(f"{prefix}: coordinate and Hamiltonian node ID order differs")
    if coord_record.site_ids != ham_record.site_ids:
        raise ValueError(f"{prefix}: coordinate and Hamiltonian site order differs")
    if not np.array_equal(coord_record.site_anchor_index, ham_record.site_anchor_index):
        raise ValueError(f"{prefix}: coordinate and Hamiltonian anchor indices differ")
    if not np.allclose(coord_record.energy, ham_record.energy, rtol=0.0, atol=0.0, equal_nan=True):
        raise ValueError(f"{prefix}: coordinate and Hamiltonian labels differ")


def uses_hamiltonian_topology(cfg: dict) -> bool:
    return cfg["graph"].get("topology_source", "distance") == "hamiltonian"


def resolve_topology_tau(slab_dirs, cfg: dict) -> float:
    """Resolve Ham's train-only cutoff threshold for a shared-topology split."""
    if not uses_hamiltonian_topology(cfg):
        return 0.0
    quantile = float(cfg["graph"].get("tau_H_quantile", 0.0))
    if quantile <= 0.0:
        return 0.0
    data_cfg = cfg["data"]
    records = [
        read_hamiltonian_slab(
            directory,
            adsorbate=data_cfg["adsorbate"],
            energy_key=data_cfg["energy_key"],
            drop_nonfinite_labels=data_cfg["drop_nonfinite_labels"],
        )
        for directory in slab_dirs
    ]
    return resolve_tau_from_quantile(records, quantile)


class CoordSlabDataset(Dataset):
    def __init__(self, slab_dirs, cfg: dict, standardizer=None, tau_H: float = 0.0):
        super().__init__()
        self.cfg = cfg
        self.standardizer = standardizer
        data_cfg = cfg["data"]
        graph_cfg = cfg["graph"]
        topology_source = graph_cfg.get("topology_source", "distance")
        if topology_source not in {"distance", "hamiltonian"}:
            raise ValueError(f"unknown graph.topology_source {topology_source!r}")
        if topology_source == "hamiltonian" and int(data_cfg.get("n_surface_layers", 1)) != 1:
            raise ValueError("Hamiltonian topology requires data.n_surface_layers=1")
        self.records = []
        self.graphs = []
        self.slab_ids = []
        for directory in slab_dirs:
            record = read_slab(
                directory,
                adsorbate=data_cfg["adsorbate"],
                energy_key=data_cfg["energy_key"],
                drop_nonfinite_labels=data_cfg["drop_nonfinite_labels"],
                n_surface_layers=data_cfg.get("n_surface_layers", 1),
            )
            topology = None
            if topology_source == "hamiltonian":
                ham_record = read_hamiltonian_slab(
                    directory,
                    adsorbate=data_cfg["adsorbate"],
                    energy_key=data_cfg["energy_key"],
                    drop_nonfinite_labels=data_cfg["drop_nonfinite_labels"],
                )
                _validate_hamiltonian_alignment(record, ham_record)
                topology = build_hamiltonian_topology(
                    ham_record,
                    tau_H=tau_H,
                    k_min=int(graph_cfg["k_min"]),
                    k_max=int(graph_cfg["k_max"]),
                    keep_reverse_pairs=bool(graph_cfg.get("keep_reverse_pairs", True)),
                )
            self.records.append(record)
            graph = build_graph(record, cfg, topology=topology)
            graph["tau_H"] = float(tau_H) if topology is not None else None
            self.graphs.append(graph)
            self.slab_ids.append(record.slab_id)

    def set_standardizer(self, standardizer) -> None:
        self.standardizer = standardizer

    def len(self) -> int:
        return len(self.graphs)

    def get(self, index: int) -> CoordSlabData:
        return graph_to_data(self.graphs[index], self.slab_ids[index], self.standardizer)
