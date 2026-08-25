"""Feature and target standardization using TRAIN-fold statistics only.

Node/edge Hamiltonian blocks are standardized per matrix-element-channel:
    H_std[c, m, n] = (H[c, m, n] - mu[c, m, n]) / (sigma[c, m, n] + eps)
Node blocks and edge blocks get separate statistics. Energy labels are
standardized by a scalar mean/std. All stats are fit on training slabs only
and saved with the checkpoint (MODEL_DESIGN 4.4).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Standardizer:
    node_mu: np.ndarray   # [2, 5, 5]
    node_sd: np.ndarray
    edge_mu: np.ndarray   # [2, 5, 5]
    edge_sd: np.ndarray
    energy_mu: float
    energy_sd: float
    eps: float = 1e-6

    # ---- fitting ----
    @classmethod
    def fit(cls, graphs: list[dict], eps: float = 1e-6) -> "Standardizer":
        node_stack = np.concatenate([g["node_x"] for g in graphs], axis=0)  # [sumN,2,5,5]
        edge_stack = np.concatenate(
            [g["edge_x"] for g in graphs if g["edge_x"].shape[0] > 0], axis=0
        )
        energies = np.concatenate([g["energy"] for g in graphs], axis=0)
        energies = energies[np.isfinite(energies)]
        if energies.size == 0:
            # Energy normalization is unused during SSL. Neutral defaults keep
            # fully unlabeled pretraining corpora valid and serializable.
            energy_mu, energy_sd = 0.0, 1.0
        else:
            energy_mu = float(energies.mean())
            energy_sd = float(energies.std())
        return cls(
            node_mu=node_stack.mean(0),
            node_sd=node_stack.std(0),
            edge_mu=edge_stack.mean(0),
            edge_sd=edge_stack.std(0),
            energy_mu=energy_mu,
            energy_sd=energy_sd,
            eps=eps,
        )

    # ---- transforms ----
    def transform_node(self, x: np.ndarray) -> np.ndarray:
        return (x - self.node_mu) / (self.node_sd + self.eps)

    def transform_edge(self, x: np.ndarray) -> np.ndarray:
        if x.shape[0] == 0:
            return x
        return (x - self.edge_mu) / (self.edge_sd + self.eps)

    def transform_energy(self, e: np.ndarray) -> np.ndarray:
        return (e - self.energy_mu) / (self.energy_sd + self.eps)

    def inverse_energy(self, e):
        return e * (self.energy_sd + self.eps) + self.energy_mu

    # ---- (de)serialization ----
    def state_dict(self) -> dict:
        return {
            "node_mu": self.node_mu, "node_sd": self.node_sd,
            "edge_mu": self.edge_mu, "edge_sd": self.edge_sd,
            "energy_mu": self.energy_mu, "energy_sd": self.energy_sd,
            "eps": self.eps,
        }

    @classmethod
    def from_state_dict(cls, d: dict) -> "Standardizer":
        return cls(**d)
