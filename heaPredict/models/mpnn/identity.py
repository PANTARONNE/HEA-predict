"""No message passing: the control group for the architecture comparison.

The head sees only each anchor's own encoded onsite block, with no information
from its neighbours. Without this row a win by any message-passing model is
unattributable -- it could be the encoder and the site readout doing the work.
Carries no trainable parameters, so ``num_layers`` is accepted and ignored.
"""
from __future__ import annotations

import torch

from .base import BaseMPNN


class IdentityMPNN(BaseMPNN):
    def __init__(self, **kwargs):
        super().__init__()
        self.updates_edges = False

    def forward(self, x, edge_index, edge_attr, return_edge_embeddings=False, **kwargs):
        if return_edge_embeddings:
            return x, edge_attr
        return x
