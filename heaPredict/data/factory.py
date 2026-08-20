"""Variant-aware construction used by the shared training runners."""
from __future__ import annotations

from .coordinate.dataset import (
    CoordSlabDataset,
    resolve_topology_tau,
    uses_hamiltonian_topology,
)
from .coordinate.normalize import CoordStandardizer
from .coordinate.reader import discover_slabs as discover_coordinate_slabs
from .hamiltonian.dataset import SlabDataset
from .hamiltonian.normalize import Standardizer
from .hamiltonian.reader import (
    discover_slabs as discover_hamiltonian_slabs,
    read_slab as read_hamiltonian_slab,
)
from ..graph.hamiltonian import resolve_tau_from_quantile


def variant_name(cfg: dict) -> str:
    variant = cfg["variant"]
    if variant == "hamiltonian":
        return variant
    if variant == "coordinate":
        topology = cfg["graph"].get("topology_source", "distance")
        return "coordinate_ham_graph" if topology == "hamiltonian" else "coordinate"
    raise ValueError(f"unknown model variant {variant!r}")


def discover_slabs(cfg: dict):
    data_cfg = cfg["data"]
    if cfg["variant"] == "hamiltonian":
        return discover_hamiltonian_slabs(
            data_cfg["root"], data_cfg["require_site_metadata"]
        )
    if cfg["variant"] == "coordinate":
        return discover_coordinate_slabs(
            data_cfg["root"],
            data_cfg["require_site_metadata"],
            require_hamiltonian=uses_hamiltonian_topology(cfg),
        )
    raise ValueError(f"unknown model variant {cfg['variant']!r}")


def resolve_graph_threshold(slab_dirs, cfg: dict) -> float:
    if cfg["variant"] == "coordinate":
        return resolve_topology_tau(slab_dirs, cfg)
    data_cfg = cfg["data"]
    records = [
        read_hamiltonian_slab(
            directory,
            data_cfg["adsorbate"],
            data_cfg["energy_key"],
            data_cfg["drop_nonfinite_labels"],
        )
        for directory in slab_dirs
    ]
    return resolve_tau_from_quantile(records, cfg["graph"]["tau_H_quantile"])


def build_dataset(slab_dirs, cfg: dict, tau_H: float):
    if cfg["variant"] == "hamiltonian":
        return SlabDataset(slab_dirs, cfg, tau_H=tau_H)
    if cfg["variant"] == "coordinate":
        return CoordSlabDataset(slab_dirs, cfg, tau_H=tau_H)
    raise ValueError(f"unknown model variant {cfg['variant']!r}")


def fit_standardizer(graphs: list[dict], cfg: dict):
    if cfg["variant"] == "hamiltonian":
        return Standardizer.fit(graphs, eps=float(cfg["normalize"]["eps"]))
    if cfg["variant"] == "coordinate":
        return CoordStandardizer.fit(graphs, cfg["normalize"])
    raise ValueError(f"unknown model variant {cfg['variant']!r}")
