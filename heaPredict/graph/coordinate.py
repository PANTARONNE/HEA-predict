"""Periodic distance graph and Gaussian radial-basis features."""
from __future__ import annotations

import math

import numpy as np

from ..data.coordinate.reader import CoordSlabRecord, ELEMENTS
from .geometry import gaussian_rbf, periodic_edge_displacements

__all__ = [
    "build_graph",
    "gaussian_rbf",
    "periodic_displacement",
    "periodic_edge_displacements",
]


def periodic_displacement(
    frac_src: np.ndarray,
    frac_dst: np.ndarray,
    cell: np.ndarray,
    pbc: tuple[bool, bool, bool] = (True, True, False),
) -> tuple[np.ndarray, np.ndarray]:
    """Return minimum-image Cartesian displacement dst-src and image shift."""
    delta = np.asarray(frac_dst, dtype=np.float64) - np.asarray(frac_src, dtype=np.float64)
    shift = np.zeros(3, dtype=np.int64)
    for axis, periodic in enumerate(pbc):
        if periodic:
            shift[axis] = -int(np.rint(delta[axis]))
    return (delta + shift) @ np.asarray(cell, dtype=np.float64), shift


def _select_undirected_edges(
    pair_distances: list[tuple[float, int, int, np.ndarray]],
    n_nodes: int,
    cutoff: float,
    k_min: int,
    k_max: int,
) -> list[tuple[float, int, int, np.ndarray]]:
    if not 0 <= k_min <= k_max < n_nodes:
        raise ValueError(
            f"expected 0 <= k_min <= k_max < n_nodes, got "
            f"{k_min}, {k_max}, {n_nodes}"
        )
    ordered = sorted(pair_distances, key=lambda row: row[0])
    kept = {index for index, row in enumerate(ordered) if row[0] <= cutoff}

    def degrees() -> np.ndarray:
        result = np.zeros(n_nodes, dtype=np.int64)
        for index in kept:
            _, i, j, _ = ordered[index]
            result[i] += 1
            result[j] += 1
        return result

    # Fill short nodes with their nearest missing pairs.
    while True:
        degree = degrees()
        short = np.where(degree < k_min)[0]
        if short.size == 0:
            break
        changed = False
        for node in short:
            for index, (_, i, j, _) in enumerate(ordered):
                if index not in kept and (i == node or j == node):
                    kept.add(index)
                    changed = True
                    break
        if not changed:
            raise RuntimeError("could not satisfy k_min")

    # Drop the longest removable pairs until all degrees respect k_max.
    while True:
        degree = degrees()
        over = np.where(degree > k_max)[0]
        if over.size == 0:
            break
        changed = False
        for index in sorted(kept, key=lambda idx: ordered[idx][0], reverse=True):
            _, i, j, _ = ordered[index]
            if (degree[i] > k_max or degree[j] > k_max) and degree[i] > k_min and degree[j] > k_min:
                kept.remove(index)
                changed = True
                break
        if not changed:
            raise RuntimeError("could not satisfy k_max without violating k_min")
    return [ordered[index] for index in sorted(kept)]


def build_graph(record: CoordSlabRecord, cfg: dict, topology: dict | None = None) -> dict:
    """Build coordinate features on a distance or externally supplied topology."""
    gcfg = cfg["graph"]
    if topology is None:
        topology_source = "distance"
        cutoff = float(gcfg["distance_cutoff"])
        k_min = int(gcfg["k_min"])
        k_max = min(int(gcfg["k_max"]), record.n_nodes - 1)
        pbc = tuple(bool(x) for x in gcfg.get("pbc", [True, True, False]))

        pairs: list[tuple[float, int, int, np.ndarray]] = []
        for i in range(record.n_nodes):
            for j in range(i + 1, record.n_nodes):
                displacement, shift = periodic_displacement(
                    record.fractional_positions[i],
                    record.fractional_positions[j],
                    record.cell,
                    pbc,
                )
                distance = float(np.linalg.norm(displacement))
                if not math.isfinite(distance) or distance <= 1e-8:
                    raise ValueError(
                        f"{record.slab_id}: invalid pair distance {distance} for {i}, {j}"
                    )
                pairs.append((distance, i, j, shift))
        kept = _select_undirected_edges(pairs, record.n_nodes, cutoff, k_min, k_max)

        directed_edges: list[tuple[int, int]] = []
        directed_shifts: list[np.ndarray] = []
        distances: list[float] = []
        for distance, i, j, shift in kept:
            directed_edges.extend(((i, j), (j, i)))
            directed_shifts.extend((shift, -shift))
            distances.extend((distance, distance))
        edge_index_array = np.asarray(directed_edges, dtype=np.int64).T
        edge_shift_array = np.asarray(directed_shifts, dtype=np.int64)
        distance_array = np.asarray(distances, dtype=np.float32)
        n_undirected_edges = len(kept)
    else:
        topology_source = "hamiltonian"
        edge_index_array = np.asarray(topology["edge_index"], dtype=np.int64)
        edge_shift_array = np.asarray(topology["edge_shift"], dtype=np.int64)
        displacements = periodic_edge_displacements(
            record.fractional_positions,
            record.cell,
            edge_index_array,
            edge_shift_array,
        )
        distance_array = np.linalg.norm(displacements, axis=1).astype(np.float32)
        if not np.isfinite(distance_array).all() or (distance_array <= 1e-8).any():
            raise ValueError(f"{record.slab_id}: external topology has an invalid edge distance")
        n_undirected_edges = len(distance_array) // 2

    feature_dim = int(gcfg.get("node_feature_dim", 50))
    if feature_dim < len(ELEMENTS):
        raise ValueError(
            f"node_feature_dim={feature_dim} is smaller than element vocabulary {len(ELEMENTS)}"
        )
    node_x = np.zeros((record.n_nodes, feature_dim), dtype=np.float32)
    element_to_index = {element: index for index, element in enumerate(ELEMENTS)}
    for node, element in enumerate(record.elements):
        node_x[node, element_to_index[element]] = 1.0

    rbf_cutoff = float(gcfg.get("distance_rbf_cutoff", gcfg["distance_cutoff"]))

    return {
        "node_x": node_x,
        "edge_index": edge_index_array,
        "edge_shift": edge_shift_array,
        "edge_distance": distance_array,
        "edge_x": gaussian_rbf(
            distance_array,
            cutoff=rbf_cutoff,
            n_rbf=int(gcfg["n_rbf"]),
            smooth_cutoff=bool(gcfg.get("smooth_cutoff", True)),
        ),
        "site_anchor_index": record.site_anchor_index.copy(),
        "energy": record.energy.astype(np.float32),
        "elements": list(record.elements),
        "n_undirected_edges": n_undirected_edges,
        "topology_source": topology_source,
    }
