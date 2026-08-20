from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from heaPredict.models.mpnn import ResidualMPNN, available_mpnn, build_mpnn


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
    with pytest.raises(ValueError, match="available: residual"):
        build_mpnn({"type": "missing"}, hidden_dim=8)
