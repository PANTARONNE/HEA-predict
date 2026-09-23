"""Interface implemented by pluggable message-passing networks."""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class BaseMPNN(nn.Module, ABC):
    """A node-level MPNN operating on encoded node and edge features.

    ``required_data_fields`` declares which batch attributes beyond node and
    edge features the implementation requires for its current configuration.
    ``optional_data_fields`` names inputs with a defined missing-value behavior;
    GraphBackbone forwards those only when present. An omitted ``batch`` means
    a single graph, never permission to merge a known multi-graph batch.

    ``updates_edges`` is a class default that edge-capable implementations
    overwrite per instance, since whether edges are contextualized is a
    configuration choice rather than a property of the mechanism.
    """

    required_data_fields: tuple[str, ...] = ("edge_index", "edge_attr")
    optional_data_fields: tuple[str, ...] = ()
    updates_edges: bool = False

    @abstractmethod
    def forward(
        self,
        node_embeddings: torch.Tensor,
        edge_index: torch.Tensor,
        edge_embeddings: torch.Tensor,
        return_edge_embeddings: bool = False,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return node embeddings and, when requested, final edge embeddings."""
