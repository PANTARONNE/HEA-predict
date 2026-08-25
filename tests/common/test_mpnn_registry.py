from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from heaPredict.models.mpnn import (
    ResidualEdgeMPNN,
    ResidualMPNN,
    available_mpnn,
    build_mpnn,
)


def test_residual_mpnn_is_registered_and_shape_preserving():
    assert "residual" in available_mpnn()
    model = build_mpnn(
        {
            "type": "residual",
            "num_layers": 2,
            "aggregation": "sum",
            "activation": "silu",
            "dropout": 0.0,
            "norm": "layernorm",
        },
        hidden_dim=8,
    )
    assert isinstance(model, ResidualMPNN)
    nodes = torch.randn(3, 8)
    edges = torch.tensor([[0, 1, 2], [1, 2, 0]])
    edge_features = torch.randn(3, 8)
    assert model(nodes, edges, edge_features).shape == nodes.shape


def test_unknown_mpnn_reports_available_choices():
    with pytest.raises(ValueError, match="available: residual, residual_edge"):
        build_mpnn({"type": "missing"}, hidden_dim=8)


def test_residual_edge_mpnn_updates_edges_and_uses_periodic_shift():
    model = build_mpnn(
        {
            "type": "residual_edge",
            "num_layers": 2,
            "aggregation": "sum",
            "activation": "silu",
            "dropout": 0.0,
            "norm": "layernorm",
            "use_edge_shift": True,
        },
        hidden_dim=8,
    )
    assert isinstance(model, ResidualEdgeMPNN)
    nodes = torch.randn(2, 8)
    edges = torch.tensor([[0, 0], [1, 1]])
    edge_features = torch.randn(1, 8).repeat(2, 1)
    edge_shift = torch.tensor([[0, 0, 0], [1, 0, 0]])
    final_nodes, final_edges = model(
        nodes,
        edges,
        edge_features,
        edge_shift=edge_shift,
        return_edge_embeddings=True,
    )
    assert final_nodes.shape == nodes.shape
    assert final_edges.shape == edge_features.shape
    assert not torch.allclose(final_edges, edge_features)
    assert not torch.allclose(final_edges[0], final_edges[1])
