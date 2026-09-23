from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from heaPredict.models.mpnn import (
    ResidualEdgeMPNN,
    ResidualMPNN,
    available_mpnn,
    build_mpnn,
)

HIDDEN = 8
# Architectures whose mechanism cannot run without contextual edge states.
EDGE_ONLY = {"gatedgcn", "megnet"}
# Architectures that carry no trainable parameters, so nothing can change.
PARAMETERLESS = {"no_mp"}
# Architectures that serve both tracks from one implementation via the
# edge_update flag. The legacy 'residual' / 'residual_edge' pair predates the
# flag and encodes the same choice in the type name instead; they keep separate
# names because checkpoints record mpnn_type and validate it on load.
DUAL_MODE = {"cgcnn", "pna"}


def _inputs(n_nodes: int = 5, n_edges: int = 6):
    generator = torch.Generator().manual_seed(1)
    nodes = torch.randn(n_nodes, HIDDEN, generator=generator)
    edges = torch.tensor([[0, 1, 2, 3, 4, 0], [1, 2, 3, 4, 0, 2]])
    edge_features = torch.randn(n_edges, HIDDEN, generator=generator)
    shift = torch.zeros(n_edges, 3, dtype=torch.long)
    shift[1, 0] = 1
    extras = {
        "edge_shift": shift,
        "edge_vec": torch.randn(n_edges, 3, generator=generator),
        "batch": torch.zeros(n_nodes, dtype=torch.long),
    }
    return nodes, edges, edge_features, extras


def _build(name: str, *, edge_update: bool | None = None, **overrides):
    cfg = {
        "type": name,
        "num_layers": 2,
        "aggregation": "sum",
        "activation": "silu",
        "dropout": 0.0,
        "norm": "layernorm",
        **overrides,
    }
    if edge_update is not None:
        cfg["edge_update"] = edge_update
    return build_mpnn(cfg, hidden_dim=HIDDEN)


def _declared_inputs(model, extras: dict) -> dict:
    return {
        field: extras[field]
        for field in model.required_data_fields + model.optional_data_fields
        if field not in ("edge_index", "edge_attr") and field in extras
    }


def test_residual_mpnn_is_registered_and_shape_preserving():
    assert "residual" in available_mpnn()
    model = _build("residual")
    assert isinstance(model, ResidualMPNN)
    nodes, edges, edge_features, _ = _inputs()
    assert model(nodes, edges, edge_features).shape == nodes.shape


def test_unknown_mpnn_reports_available_choices():
    with pytest.raises(ValueError) as excinfo:
        build_mpnn({"type": "missing"}, hidden_dim=HIDDEN)
    message = str(excinfo.value)
    assert "available:" in message
    # Listing every name would make this test a changelog; spot-check instead.
    for name in ("residual", "residual_edge"):
        assert name in message


@pytest.mark.parametrize("name", available_mpnn())
def test_every_registered_mpnn_preserves_node_shape(name):
    model = _build(name)
    model.eval()
    nodes, edges, edge_features, extras = _inputs()
    kwargs = _declared_inputs(model, extras)
    with torch.no_grad():
        out = model(nodes, edges, edge_features, **kwargs)
        node_out, edge_out = model(
            nodes, edges, edge_features, return_edge_embeddings=True, **kwargs
        )
    assert out.shape == nodes.shape
    assert node_out.shape == nodes.shape
    assert edge_out.shape == edge_features.shape
    assert torch.isfinite(node_out).all()


@pytest.mark.parametrize("name", available_mpnn())
def test_updates_edges_matches_whether_edges_actually_change(name):
    """The flag gates sym_sum readout and the SSL edge decoder, so it must be
    an honest report of whether edge states are contextualized."""
    model = _build(name)
    model.eval()
    nodes, edges, edge_features, extras = _inputs()
    with torch.no_grad():
        _, edge_out = model(
            nodes,
            edges,
            edge_features,
            return_edge_embeddings=True,
            **_declared_inputs(model, extras),
        )
    changed = not torch.equal(edge_out, edge_features)
    assert changed == model.updates_edges


@pytest.mark.parametrize("name", sorted(DUAL_MODE))
def test_edge_update_flag_switches_edge_contextualization(name):
    """Track N and Track E forms of the same mechanism differ only in this flag."""
    assert _build(name, edge_update=False).updates_edges is False
    assert _build(name, edge_update=True).updates_edges is True


def test_legacy_pair_encodes_edge_updates_in_the_type_name():
    assert _build("residual").updates_edges is False
    assert _build("residual_edge").updates_edges is True


@pytest.mark.parametrize("name", sorted(EDGE_ONLY))
def test_edge_only_architectures_reject_node_only_mode(name):
    with pytest.raises(ValueError, match="edge_update"):
        _build(name, edge_update=False)


def test_egnn_rejects_edge_update_and_requires_geometry():
    with pytest.raises(ValueError, match="edge_update"):
        _build("egnn", edge_update=True)
    model = _build("egnn")
    nodes, edges, edge_features, _ = _inputs()
    with pytest.raises(ValueError, match="edge_vec"):
        model(nodes, edges, edge_features)


def test_no_mp_is_a_parameterless_passthrough():
    model = _build("no_mp")
    assert sum(p.numel() for p in model.parameters()) == 0
    nodes, edges, edge_features, _ = _inputs()
    node_out, edge_out = model(
        nodes, edges, edge_features, return_edge_embeddings=True
    )
    assert torch.equal(node_out, nodes)
    assert torch.equal(edge_out, edge_features)


def test_residual_edge_mpnn_updates_edges_and_uses_periodic_shift():
    model = _build("residual_edge", use_edge_shift=True)
    assert isinstance(model, ResidualEdgeMPNN)
    nodes = torch.randn(2, HIDDEN)
    edges = torch.tensor([[0, 0], [1, 1]])
    edge_features = torch.randn(1, HIDDEN).repeat(2, 1)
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


@pytest.mark.parametrize("name", available_mpnn())
def test_pre_norm_runs_and_differs_from_post_norm(name):
    nodes, edges, edge_features, extras = _inputs()
    outputs = {}
    for position in ("post", "pre"):
        torch.manual_seed(0)
        model = _build(name, norm_position=position)
        model.eval()
        with torch.no_grad():
            outputs[position] = model(
                nodes, edges, edge_features, **_declared_inputs(model, extras)
            )
        assert torch.isfinite(outputs[position]).all()
    if name in PARAMETERLESS:
        return  # nothing to normalize, so the two orders coincide
    assert not torch.equal(outputs["post"], outputs["pre"])


def test_unknown_norm_is_rejected_instead_of_silently_downgraded():
    """'graphnorm' used to fall through to LayerNorm without warning."""
    with pytest.raises(ValueError, match="graphnorm"):
        _build("residual", norm="graphnorm")


def test_megnet_global_state_does_not_leak_between_graphs():
    """The global state is pooled per graph; mixing slabs would leak one
    slab's composition into another's prediction."""
    torch.manual_seed(0)
    model = _build("megnet")
    model.eval()
    generator = torch.Generator().manual_seed(3)
    nodes_a = torch.randn(3, HIDDEN, generator=generator)
    nodes_b = torch.randn(3, HIDDEN, generator=generator)
    edges = torch.tensor([[0, 1, 2], [1, 2, 0]])
    edges_a = torch.randn(3, HIDDEN, generator=generator)
    edges_b = torch.randn(3, HIDDEN, generator=generator)
    shift = torch.zeros(3, 3, dtype=torch.long)

    with torch.no_grad():
        alone = model(
            nodes_a, edges, edges_a,
            edge_shift=shift, batch=torch.zeros(3, dtype=torch.long),
        )
        batched = model(
            torch.cat([nodes_a, nodes_b]),
            torch.cat([edges, edges + 3], dim=1),
            torch.cat([edges_a, edges_b]),
            edge_shift=torch.cat([shift, shift]),
            batch=torch.tensor([0, 0, 0, 1, 1, 1]),
        )
    assert torch.allclose(alone, batched[:3], atol=1e-5)
    assert not torch.allclose(batched[:3], batched[3:], atol=1e-4)
