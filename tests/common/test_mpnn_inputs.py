"""Model input contracts and MEGNet's final global readout."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch

from heaPredict.data.hamiltonian.dataset import SlabData
from heaPredict.models.backbone import EnergyModel
from heaPredict.models.mpnn import build_mpnn
from heaPredict.ssl.pretrain_model import SSLModel
from heaPredict.utils.config import load_config


ROOT = Path(__file__).resolve().parents[2]
SHIFT_ARCHITECTURES = ["residual_edge", "gatedgcn", "megnet", "cgcnn", "pna"]


def _cfg(name="megnet", *, use_edge_shift=False, layers=1, position="post"):
    cfg = load_config(ROOT / "configs/hamiltonian/pretrain_holdout_edge_p123.yaml")
    cfg["model"].update(hidden_dim=8, dropout=0.0, site_edge_readout="sym_sum")
    cfg["model"]["mpnn"].update(
        type=name, use_edge_shift=use_edge_shift, edge_update=True,
        num_layers=layers, norm_position=position, dropout=0.0,
    )
    cfg["ssl"].update(mask_ratio=1.0, decoder_hidden=8, edge_decoder_input="edge")
    return cfg


def _graph(seed=0):
    gen = torch.Generator().manual_seed(seed)
    return SlabData(
        x=torch.randn(3, 50, generator=gen),
        edge_attr=torch.randn(6, 50, generator=gen),
        edge_index=torch.tensor([[0, 1, 0, 2, 1, 2], [1, 0, 2, 0, 2, 1]]),
        edge_shift=torch.zeros(6, 3, dtype=torch.long),
        site_anchor_index=torch.tensor([[0, 1, 2]]),
        site_pair_edge_index=torch.tensor([[[0, 1], [2, 3], [4, 5]]]),
        y=torch.tensor([0.7]),
    )


@pytest.mark.parametrize("name", SHIFT_ARCHITECTURES)
def test_disabled_shift_is_optional_and_does_not_affect_energy(name):
    torch.manual_seed(0)
    model = EnergyModel(_cfg(name)).eval()
    assert "edge_shift" not in model.backbone.mpnn.required_data_fields
    data = _graph()
    with torch.no_grad():
        expected = model(data)
        data.edge_shift = torch.ones_like(data.edge_shift) * 10
        assert torch.equal(expected, model(data))
        del data.edge_shift
        assert torch.equal(expected, model(data))


@pytest.mark.parametrize("name", SHIFT_ARCHITECTURES)
def test_enabled_shift_is_required_and_forwarded(name):
    model = EnergyModel(_cfg(name, use_edge_shift=True)).eval()
    data = _graph()
    assert "edge_shift" in model.backbone.mpnn.required_data_fields
    # Compare the backbone's forwarding with the direct MPNN input contract.
    with torch.no_grad():
        x, e = model.backbone.encode(data)
        direct = model.backbone.mpnn(x, data.edge_index, e,
                                      edge_shift=data.edge_shift)
        assert torch.equal(model.backbone(data), direct)
    del data.edge_shift
    with pytest.raises(ValueError, match="edge_shift"):
        model(data)


@pytest.mark.parametrize("name", ["cgcnn", "pna"])
def test_node_only_mode_does_not_require_shift_even_if_config_enables_it(name):
    cfg = _cfg(name, use_edge_shift=True)
    cfg["model"]["mpnn"]["edge_update"] = False
    cfg["model"]["site_edge_readout"] = "none"
    model = EnergyModel(cfg)
    data = _graph()
    del data.edge_shift
    assert "edge_shift" not in model.backbone.mpnn.required_data_fields
    assert torch.isfinite(model(data)).all()


@pytest.mark.parametrize("position", ["post", "pre"])
def test_megnet_unbatched_matches_explicit_single_graph(position):
    model = EnergyModel(_cfg(position=position)).eval()
    data = _graph()
    del data.edge_shift
    with torch.no_grad():
        implicit = model(data)
        data.batch = torch.zeros(data.num_nodes, dtype=torch.long)
        assert torch.equal(implicit, model(data))


@pytest.mark.parametrize("metadata", ["ptr", "num_graphs", "pyg_batch"])
def test_known_multi_graph_input_requires_membership(metadata):
    model = EnergyModel(_cfg())
    data = _graph()
    if metadata == "ptr":
        data.ptr = torch.tensor([0, 1, 3])
    elif metadata == "num_graphs":
        data.num_graphs = 2
    else:
        data = Batch.from_data_list([data, _graph(1)])
        del data.batch
    with pytest.raises(ValueError, match="multi-graph.*batch"):
        model(data)


@pytest.mark.parametrize("membership,match", [
    (torch.tensor([0, 0]), "shape"),
    (torch.zeros(3, 1, dtype=torch.long), "shape"),
    (torch.zeros(3), "integers"),
    (torch.tensor([0, -1, 0]), "nonnegative"),
    (torch.tensor([0, 1, 0]), "different graphs"),
])
def test_megnet_rejects_invalid_membership(membership, match):
    model = EnergyModel(_cfg())
    data = _graph()
    data.batch = membership
    with pytest.raises(ValueError, match=match):
        model(data)


@pytest.mark.parametrize("position", ["post", "pre"])
@pytest.mark.parametrize("layers", [1, 3])
def test_megnet_backbone_preserves_graph_isolation(position, layers):
    torch.manual_seed(2)
    model = EnergyModel(_cfg(position=position, layers=layers)).eval()
    a, b = _graph(0), _graph(1)
    combined = Batch.from_data_list([a, b])
    changed_b = b.clone()
    changed_b.x = torch.flip(b.x, dims=[1]) * 3
    changed_b.edge_attr = torch.flip(b.edge_attr, dims=[1]) * 2
    with torch.no_grad():
        alone = model(a)
        batched = model(combined)
        altered = model(Batch.from_data_list([a, changed_b]))
    assert torch.allclose(alone, batched[:1], atol=1e-6, rtol=1e-5)
    assert torch.equal(batched[:1], altered[:1])
    assert not torch.equal(batched[1:], altered[1:])


def _assert_trained(parameters):
    parameters = list(parameters)
    assert parameters
    for name, parameter in parameters:
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    assert sum(p.grad.abs().sum().item() for _, p in parameters) > 0


@pytest.mark.parametrize("position", ["post", "pre"])
@pytest.mark.parametrize("layers", [1, 3])
def test_energy_loss_trains_final_global_update_and_both_fusions(position, layers):
    torch.manual_seed(3)
    model = EnergyModel(_cfg(position=position, layers=layers)).eval()
    data = _graph()
    torch.nn.functional.mse_loss(model(data), data.y).backward()
    mpnn = model.backbone.mpnn
    _assert_trained((n, p) for n, p in mpnn.named_parameters() if "global" in n)
    _assert_trained((n, p) for n, p in mpnn.named_parameters() if "fusion" in n)


@pytest.mark.parametrize("position", ["post", "pre"])
def test_edge_only_mhm_loss_trains_single_layer_global_update(position):
    torch.manual_seed(4)
    model = SSLModel(_cfg(position=position)).eval()
    loss = model.forward_mhm(_graph(), generator=torch.Generator().manual_seed(0))
    loss["mhm_edge"].backward()
    mpnn = model.backbone.mpnn
    _assert_trained((n, p) for n, p in mpnn.named_parameters() if "global" in n)
    _assert_trained((n, p) for n, p in mpnn.named_parameters() if "edge_fusion" in n)


@pytest.mark.parametrize("position", ["post", "pre"])
def test_single_layer_global_readout_reaches_disconnected_nodes(position):
    torch.manual_seed(5)
    model = EnergyModel(_cfg(position=position)).eval()
    data = _graph()
    # An isolated fourth atom is in this slab but outside all anchor
    # neighborhoods. Only graph-level pooling can bring it into this site's
    # prediction in a single layer.
    data.x = torch.cat([data.x, torch.randn(1, 50)])
    changed = data.clone()
    changed.x[-1] = torch.flip(data.x[-1], dims=[0]) * 3
    with torch.no_grad():
        reference = model(data)
        assert not torch.equal(reference, model(changed))
        # If the isolated atom belongs to another graph, it must not affect
        # the anchors' prediction.
        data.batch = changed.batch = torch.tensor([0, 0, 0, 1])
        assert torch.equal(model(data), model(changed))


def test_new_megnet_roundtrip_and_old_weights_fail_strictly():
    cfg = _cfg()
    model = EnergyModel(cfg).eval()
    target = EnergyModel(cfg).eval()
    target.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        assert torch.equal(model(_graph()), target(_graph()))
    before_fusion = {k: v for k, v in model.state_dict().items() if "fusion" not in k}
    with pytest.raises(RuntimeError, match="fusion"):
        target.load_state_dict(before_fusion, strict=True)


def test_egnn_still_requires_displacement_vectors():
    cfg = _cfg("egnn")
    cfg["model"]["mpnn"]["edge_update"] = False
    cfg["model"]["site_edge_readout"] = "none"
    with pytest.raises(ValueError, match="edge_vec"):
        EnergyModel(cfg)(_graph())


def test_megnet_parameter_count_includes_final_fusion():
    model = build_mpnn({"type": "megnet", "num_layers": 3}, hidden_dim=64)
    assert sum(p.numel() for p in model.parameters()) == 203904
