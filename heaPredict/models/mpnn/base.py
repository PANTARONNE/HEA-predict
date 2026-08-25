"""Interface implemented by pluggable message-passing networks."""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class BaseMPNN(nn.Module, ABC):
    """A node-level MPNN operating on encoded node and edge features."""

    required_data_fields: tuple[str, ...] = ("edge_index", "edge_attr")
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
