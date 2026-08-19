"""PyG dataset for element-and-distance coordinate graphs."""
from __future__ import annotations

import torch
from torch_geometric.data import Data, Dataset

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


class CoordSlabDataset(Dataset):
    def __init__(self, slab_dirs, cfg: dict, standardizer=None):
        super().__init__()
        self.cfg = cfg
        self.standardizer = standardizer
        data_cfg = cfg["data"]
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
            self.records.append(record)
            self.graphs.append(build_graph(record, cfg))
            self.slab_ids.append(record.slab_id)

    def set_standardizer(self, standardizer) -> None:
        self.standardizer = standardizer

    def len(self) -> int:
        return len(self.graphs)

    def get(self, index: int) -> CoordSlabData:
        return graph_to_data(self.graphs[index], self.slab_ids[index], self.standardizer)

