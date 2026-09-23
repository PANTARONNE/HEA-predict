"""Periodic geometry helpers shared by the coordinate and Hamiltonian graphs.

These live in their own module because ``graph.coordinate`` pulls in
``data.coordinate``, whose package __init__ imports a dataset that in turn
imports ``graph.hamiltonian`` -- importing them from ``graph.coordinate``
directly would close that cycle.
"""
from __future__ import annotations

import numpy as np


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


def periodic_edge_displacements(
    fractional_positions: np.ndarray,
    cell: np.ndarray,
    edge_index: np.ndarray,
    edge_shift: np.ndarray,
) -> np.ndarray:
    """Return Cartesian displacements for explicit periodic edges (i, j, R)."""
    fractional_positions = np.asarray(fractional_positions, dtype=np.float64)
    cell = np.asarray(cell, dtype=np.float64)
    edge_index = np.asarray(edge_index, dtype=np.int64)
    edge_shift = np.asarray(edge_shift, dtype=np.int64)
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"edge_index must have shape [2, E], got {edge_index.shape}")
    if edge_shift.shape != (edge_index.shape[1], 3):
        raise ValueError(
            f"edge_shift must have shape [E, 3], got {edge_shift.shape} "
            f"for E={edge_index.shape[1]}"
        )
    if edge_index.size and (
        edge_index.min() < 0 or edge_index.max() >= fractional_positions.shape[0]
    ):
        raise ValueError("edge_index contains a node outside fractional_positions")
    src, dst = edge_index
    delta = fractional_positions[dst] - fractional_positions[src] + edge_shift
    return delta @ cell
