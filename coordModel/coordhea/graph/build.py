"""Periodic distance graph and Gaussian radial-basis features."""
from __future__ import annotations

import math

import numpy as np

from ..data.slab_reader import CoordSlabRecord, ELEMENTS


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


def gaussian_rbf(
    distances: np.ndarray,
    cutoff: float,
    n_rbf: int = 50,
    smooth_cutoff: bool = True,
) -> np.ndarray:
    if cutoff <= 0 or n_rbf < 2:
        raise ValueError(f"cutoff must be positive and n_rbf >= 2, got {cutoff}, {n_rbf}")
    distances = np.asarray(distances, dtype=np.float64).reshape(-1, 1)
    centers = np.linspace(0.0, cutoff, n_rbf, dtype=np.float64).reshape(1, -1)
    spacing = cutoff / (n_rbf - 1)
    features = np.exp(-0.5 * ((distances - centers) / spacing) ** 2)
    if smooth_cutoff:
        envelope = 0.5 * (np.cos(np.pi * np.clip(distances, 0.0, cutoff) / cutoff) + 1.0)
        features *= envelope
    return features.astype(np.float32)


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


def build_graph(record: CoordSlabRecord, cfg: dict) -> dict:
    gcfg = cfg["graph"]
    cutoff = float(gcfg["distance_cutoff"])
    k_min = int(gcfg["k_min"])
    k_max = min(int(gcfg["k_max"]), record.n_nodes - 1)
    pbc = tuple(bool(x) for x in gcfg.get("pbc", [True, True, False]))

    pairs: list[tuple[float, int, int, np.ndarray]] = []
    for i in range(record.n_nodes):
        for j in range(i + 1, record.n_nodes):
            displacement, shift = periodic_displacement(
                record.fractional_positions[i], record.fractional_positions[j], record.cell, pbc
            )
            distance = float(np.linalg.norm(displacement))
            if not math.isfinite(distance) or distance <= 1e-8:
                raise ValueError(f"{record.slab_id}: invalid pair distance {distance} for {i}, {j}")
            pairs.append((distance, i, j, shift))
    kept = _select_undirected_edges(pairs, record.n_nodes, cutoff, k_min, k_max)

    edge_index: list[tuple[int, int]] = []
    edge_shift: list[np.ndarray] = []
    distances: list[float] = []
    for distance, i, j, shift in kept:
        edge_index.extend(((i, j), (j, i)))
        edge_shift.extend((shift, -shift))
        distances.extend((distance, distance))
    edge_index_array = np.asarray(edge_index, dtype=np.int64).T
    distance_array = np.asarray(distances, dtype=np.float32)

    feature_dim = int(gcfg.get("node_feature_dim", 50))
    if feature_dim < len(ELEMENTS):
        raise ValueError(
            f"node_feature_dim={feature_dim} is smaller than element vocabulary {len(ELEMENTS)}"
        )
    node_x = np.zeros((record.n_nodes, feature_dim), dtype=np.float32)
    element_to_index = {element: index for index, element in enumerate(ELEMENTS)}
    for node, element in enumerate(record.elements):
        node_x[node, element_to_index[element]] = 1.0

    return {
        "node_x": node_x,
        "edge_index": edge_index_array,
        "edge_shift": np.asarray(edge_shift, dtype=np.int64),
        "edge_distance": distance_array,
        "edge_x": gaussian_rbf(
            distance_array,
            cutoff=cutoff,
            n_rbf=int(gcfg["n_rbf"]),
            smooth_cutoff=bool(gcfg.get("smooth_cutoff", True)),
        ),
        "site_anchor_index": record.site_anchor_index.copy(),
        "energy": record.energy.astype(np.float32),
        "elements": list(record.elements),
        "n_undirected_edges": len(kept),
    }

