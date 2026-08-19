"""Train-split feature and target normalization for coordinate graphs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CoordStandardizer:
    node_mu: np.ndarray
    node_sd: np.ndarray
    edge_mu: np.ndarray
    edge_sd: np.ndarray
    energy_mu: float
    energy_sd: float
    eps: float = 1e-6

    @classmethod
    def fit(cls, graphs: list[dict], cfg: dict) -> "CoordStandardizer":
        eps = float(cfg.get("eps", 1e-6))
        nodes = np.concatenate([graph["node_x"] for graph in graphs], axis=0)
        edges = np.concatenate([graph["edge_x"] for graph in graphs], axis=0)
        energies = np.concatenate([graph["energy"] for graph in graphs], axis=0)
        energies = energies[np.isfinite(energies)]
        if energies.size == 0:
            raise ValueError("training split contains no finite energy labels")

        node_mu = nodes.mean(0) if cfg.get("standardize_node", False) else np.zeros(nodes.shape[1])
        node_sd = nodes.std(0) if cfg.get("standardize_node", False) else np.ones(nodes.shape[1])
        edge_mu = edges.mean(0) if cfg.get("standardize_edge", False) else np.zeros(edges.shape[1])
        edge_sd = edges.std(0) if cfg.get("standardize_edge", False) else np.ones(edges.shape[1])
        return cls(
            node_mu=np.asarray(node_mu, dtype=np.float32),
            node_sd=np.asarray(node_sd, dtype=np.float32),
            edge_mu=np.asarray(edge_mu, dtype=np.float32),
            edge_sd=np.asarray(edge_sd, dtype=np.float32),
            energy_mu=float(energies.mean()),
            energy_sd=float(energies.std()),
            eps=eps,
        )

    def transform_node(self, values: np.ndarray) -> np.ndarray:
        return (values - self.node_mu) / (self.node_sd + self.eps)

    def transform_edge(self, values: np.ndarray) -> np.ndarray:
        return (values - self.edge_mu) / (self.edge_sd + self.eps)

    def transform_energy(self, values: np.ndarray) -> np.ndarray:
        return (values - self.energy_mu) / (self.energy_sd + self.eps)

    def inverse_energy(self, values):
        return values * (self.energy_sd + self.eps) + self.energy_mu

    def state_dict(self) -> dict:
        return {
            "node_mu": self.node_mu,
            "node_sd": self.node_sd,
            "edge_mu": self.edge_mu,
            "edge_sd": self.edge_sd,
            "energy_mu": self.energy_mu,
            "energy_sd": self.energy_sd,
            "eps": self.eps,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "CoordStandardizer":
        return cls(**state)

