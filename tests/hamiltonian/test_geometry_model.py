"""Geometry must affect predictions and SSL, not just exist on the dataset."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
from torch_geometric.loader import DataLoader

from heaPredict.data.hamiltonian.dataset import SlabDataset
from heaPredict.data.hamiltonian.normalize import Standardizer
from heaPredict.data.hamiltonian.reader import discover_slabs
from heaPredict.models.backbone import EnergyModel, GraphBackbone
from heaPredict.ssl.pretrain_model import SSLModel
from heaPredict.utils.config import load_config


ROOT = Path(__file__).resolve().parents[2]
ARCHITECTURES = [
    ("residual", False), ("residual_edge", True),
    ("cgcnn", False), ("cgcnn", True), ("gatedgcn", True),
    ("megnet", True), ("pna", False), ("pna", True), ("egnn", False),
]


@pytest.fixture(scope="module")
def geometry_batch():
    cfg = load_config(ROOT / "configs/hamiltonian/pretrain_holdout_edge_p123.yaml")
    cfg["graph"].update(edge_geometry="rbf", geometry_n_rbf=12)
    cfg["model"].update(hidden_dim=16, dropout=0.0)
    cfg["model"]["mpnn"].update(num_layers=2, dropout=0.0)
    cfg["ssl"].update(mask_ratio=0.5, decoder_hidden=16)
    dirs = discover_slabs(ROOT / "datasets/HamN_p1", True)[:2]
    ds = SlabDataset(dirs, cfg, tau_H=0.0)
    std = Standardizer.fit(ds.graphs)
    ds.set_standardizer(std)
    batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False)))
    assert batch.edge_geom.shape == (batch.edge_attr.size(0), 12)
    return cfg, batch, std


def _architecture_cfg(base, name, updates_edges):
    cfg = copy.deepcopy(base)
    cfg["model"]["mpnn"].update(type=name, edge_update=updates_edges)
    cfg["model"]["site_edge_readout"] = "sym_sum" if updates_edges else "none"
    cfg["ssl"].update(
        edge_decoder_input="edge_nodes" if updates_edges else "nodes",
        lambda_spin_edge=1.0 if updates_edges else 0.0,
    )
    return cfg


def _assert_geometry_gradients(model):
    grads = [p.grad for p in model.backbone.geometry_encoder.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum().item() for g in grads) > 0


@pytest.mark.parametrize("name,updates_edges", ARCHITECTURES)
def test_geometry_changes_site_predictions_and_receives_gradients(
    geometry_batch, name, updates_edges,
):
    base, original, _ = geometry_batch
    cfg = _architecture_cfg(base, name, updates_edges)
    torch.manual_seed(0)
    model = EnergyModel(cfg).eval()
    batch = original.clone()
    batch.edge_geom.requires_grad_(True)
    predictions = model(batch)
    changed = original.clone()
    # Change only RBF: EGNN must consume the common distance branch too,
    # independently of its extra edge_vec input.
    changed.edge_geom = changed.edge_geom.roll(3, dims=1)
    with torch.no_grad():
        assert not torch.equal(predictions, model(changed))
    torch.nn.functional.mse_loss(predictions, batch.y).backward()
    _assert_geometry_gradients(model)
    assert torch.isfinite(batch.edge_geom.grad).all()
    assert batch.edge_geom.grad.abs().sum() > 0


@pytest.mark.parametrize("name,updates_edges", ARCHITECTURES)
def test_mhm_trains_geometry_branch(geometry_batch, name, updates_edges):
    base, batch, std = geometry_batch
    cfg = _architecture_cfg(base, name, updates_edges)
    torch.manual_seed(1)
    model = SSLModel(cfg, standardizer=std).eval()
    losses = model.forward_mhm(batch, generator=torch.Generator().manual_seed(2))
    assert all(torch.isfinite(loss) for loss in losses.values())
    (losses["mhm_node"] + losses["mhm_edge"]).backward()
    _assert_geometry_gradients(model)


def test_mhm_masks_electronic_inputs_but_keeps_geometry(geometry_batch):
    base, batch, std = geometry_batch
    cfg = copy.deepcopy(base)
    cfg["ssl"].update(mask_ratio=1.0, corrupt_mask=1.0,
                      corrupt_random=0.0, corrupt_keep=0.0)
    model = SSLModel(cfg, standardizer=std).eval()
    captured = []
    handle = model.backbone.mpnn.register_forward_pre_hook(
        lambda module, args: captured.append((args[0].detach().clone(),
                                              args[2].detach().clone()))
    )
    try:
        model.forward_mhm(batch, generator=torch.Generator().manual_seed(0))
        changed_h = batch.clone()
        changed_h.x = changed_h.x + 20
        changed_h.edge_attr = changed_h.edge_attr - 20
        model.forward_mhm(changed_h, generator=torch.Generator().manual_seed(0))
        changed_g = batch.clone()
        changed_g.edge_geom = changed_g.edge_geom.roll(3, dims=1)
        model.forward_mhm(changed_g, generator=torch.Generator().manual_seed(0))
    finally:
        handle.remove()
    # With every H block masked, different targets cannot leak into inputs.
    assert torch.equal(captured[0][0], captured[1][0])
    assert torch.equal(captured[0][1], captured[1][1])
    assert not torch.equal(captured[0][1], captured[2][1])


def test_corrupted_inputs_replace_original_h_without_mutating_batch(geometry_batch):
    cfg, original, _ = geometry_batch
    batch = original.clone()
    batch.x.requires_grad_(True)
    batch.edge_attr.requires_grad_(True)
    backbone = GraphBackbone(cfg).eval()
    node_values = (batch.x.detach() + 5).requires_grad_(True)
    edge_values = (batch.edge_attr.detach() - 5).requires_grad_(True)
    x_before, e_before = batch.x.clone(), batch.edge_attr.clone()
    nodes, edges = backbone.encode(
        batch, node_features=node_values, edge_features=edge_values,
    )
    (nodes.square().sum() + edges.square().sum()).backward()
    assert batch.x.grad is None
    assert batch.edge_attr.grad is None
    assert node_values.grad is not None and node_values.grad.abs().sum() > 0
    assert edge_values.grad is not None and edge_values.grad.abs().sum() > 0
    assert torch.equal(batch.x, x_before)
    assert torch.equal(batch.edge_attr, e_before)


def test_spin_consistency_uses_geometry_without_swapping_it(geometry_batch):
    cfg, batch, std = geometry_batch
    model = SSLModel(cfg, standardizer=std).eval()
    geometry_seen = []
    hook = model.backbone.geometry_encoder.register_forward_pre_hook(
        lambda module, args: geometry_seen.append(args[0].detach().clone())
    )
    try:
        losses = model.forward_spin_consistency(batch)
        (losses["spin_node"] + losses["spin_edge"]).backward()
    finally:
        hook.remove()
    assert len(geometry_seen) == 2
    assert all(torch.equal(g, batch.edge_geom) for g in geometry_seen)
    _assert_geometry_gradients(model)


@pytest.mark.parametrize("defect", ["missing", "width", "edge_count"])
def test_enabled_geometry_rejects_invalid_inputs(geometry_batch, defect):
    cfg, original, _ = geometry_batch
    model = EnergyModel(cfg)
    batch = original.clone()
    if defect == "missing":
        del batch.edge_geom
    elif defect == "width":
        batch.edge_geom = batch.edge_geom[:, :-1]
    else:
        batch.edge_geom = batch.edge_geom[:-1]
    with pytest.raises(ValueError, match="edge_geom"):
        model(batch)


def test_none_ignores_geometry_and_old_weights_cannot_fill_new_branch(geometry_batch):
    cfg, batch, _ = geometry_batch
    plain_cfg = copy.deepcopy(cfg)
    plain_cfg["graph"]["edge_geometry"] = "none"
    plain = EnergyModel(plain_cfg).eval()
    assert plain.backbone.geometry_encoder is None
    without_geometry = batch.clone()
    del without_geometry.edge_geom
    with torch.no_grad():
        assert torch.equal(plain(batch), plain(without_geometry))
    with pytest.raises(RuntimeError, match="geometry_encoder"):
        EnergyModel(cfg).load_state_dict(plain.state_dict(), strict=True)


def test_coordinate_does_not_add_a_second_distance_encoder():
    cfg = load_config(ROOT / "configs/coordinate/base.yaml")
    backbone = GraphBackbone(cfg)
    assert backbone.geometry_encoder is None
    assert backbone.edge_encoder.net[0].in_features == cfg["graph"]["n_rbf"]
