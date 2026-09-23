"""Recursive checkpoint migration and default-path regression tests."""
from __future__ import annotations

import copy
import re
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Data

from heaPredict.models.backbone import (
    EnergyModel, GraphBackbone, migrate_backbone_state_dict,
)
from heaPredict.models.heads import pool_site
from heaPredict.ssl.pretrain_model import SSLModel
from heaPredict.utils.config import apply_overrides, load_config


ROOT = Path(__file__).resolve().parents[2]


def _cfg(name):
    cfg = load_config(ROOT / "configs/hamiltonian/pretrain_holdout_edge_p123.yaml")
    cfg["model"]["hidden_dim"] = 8
    cfg["model"]["mpnn"].update(type=name, num_layers=2, dropout=0.0)
    cfg["model"]["dropout"] = 0.0
    if name == "residual":
        cfg["ssl"].update(edge_decoder_input="nodes", lambda_spin_edge=0.0)
    return cfg


def _data():
    generator = torch.Generator().manual_seed(17)
    return Data(
        x=torch.randn(3, 50, generator=generator),
        edge_attr=torch.randn(6, 50, generator=generator),
        edge_index=torch.tensor([[0, 1, 0, 2, 1, 2], [1, 0, 2, 0, 2, 1]]),
        edge_shift=torch.zeros(6, 3, dtype=torch.long),
        site_anchor_index=torch.tensor([[0, 1, 2]]),
        site_pair_edge_index=torch.tensor([[[0, 1], [2, 3], [4, 5]]]),
    )


def _legacy(state):
    """Construct pre-refactor names without needing external checkpoint files."""
    old = {}
    for key, value in state.items():
        key = key.replace(".edge_block.net.", ".edge_upd.")
        key = key.replace(".edge_block.shell.norm.", ".edge_norm.")
        key = key.replace(".node_shell.norm.", ".node_norm.")
        key = key.replace("mpnn.shift_encoder.net.", "mpnn.shift_encoder.")
        key = re.sub(r"(mpnn\.layers\.\d+)\.shell\.norm\.", r"\1.norm.", key)
        old[key] = value.clone()
    return old


@pytest.mark.parametrize("name", ["residual", "residual_edge"])
@pytest.mark.parametrize("container", [GraphBackbone, EnergyModel, SSLModel])
def test_legacy_weights_load_recursively_and_preserve_predictions(name, container):
    torch.manual_seed(0)
    cfg = _cfg(name)
    source = container(cfg).eval()
    legacy = _legacy(source.state_dict())
    original_keys = set(legacy)
    assert original_keys != set(source.state_dict())
    target = container(cfg).eval()
    target.load_state_dict(legacy, strict=True)
    assert set(legacy) == original_keys, "loading must not mutate the caller's dict"
    for key, value in source.state_dict().items():
        assert torch.equal(target.state_dict()[key], value), key

    data = _data()
    with torch.no_grad():
        expected = source.backbone(data) if container is SSLModel else source(data)
        actual = target.backbone(data) if container is SSLModel else target(data)
    assert torch.equal(actual, expected)
    target.load_state_dict(target.state_dict(), strict=True)


def test_migration_is_prefix_scoped_idempotent_and_rejects_collisions():
    source = EnergyModel(_cfg("residual_edge"))
    legacy = _legacy(source.state_dict())
    migrated = migrate_backbone_state_dict(legacy, prefix="backbone.")
    assert set(migrated) == set(source.state_dict())
    assert set(migrate_backbone_state_dict(migrated, "backbone.")) == set(migrated)
    key = "backbone.mpnn.layers.0.edge_block.net.0.weight"
    legacy[key] = migrated[key]
    with pytest.raises(RuntimeError, match="collision"):
        source.load_state_dict(legacy, strict=True)


@pytest.mark.parametrize("defect", ["missing", "unexpected", "shape"])
def test_migration_keeps_strict_validation(defect):
    model = EnergyModel(_cfg("residual_edge"))
    state = _legacy(model.state_dict())
    key = "backbone.mpnn.layers.0.edge_upd.0.weight"
    if defect == "missing":
        del state[key]
    elif defect == "unexpected":
        state["backbone.mpnn.unknown.weight"] = torch.zeros(1)
    else:
        state[key] = torch.zeros(1)
    with pytest.raises(RuntimeError):
        model.load_state_dict(state, strict=True)


@pytest.mark.parametrize("name", ["residual", "residual_edge"])
def test_none_and_default_post_preserve_original_forward(name):
    cfg = _cfg(name)
    torch.manual_seed(10)
    model = EnergyModel(cfg).eval()
    legacy_cfg = copy.deepcopy(cfg)
    del legacy_cfg["graph"]["edge_geometry"]
    del legacy_cfg["model"]["mpnn"]["norm_position"]
    torch.manual_seed(10)
    implicit_defaults = EnergyModel(legacy_cfg).eval()
    assert model.backbone.geometry_encoder is None
    assert set(model.state_dict()) == set(implicit_defaults.state_dict())
    data = _data()
    with torch.no_grad():
        # The pre-geometry path: encode only H, then MPNN, pooling and head.
        backbone = model.backbone
        nodes, edges = backbone.mpnn(
            backbone.node_encoder(data.x), data.edge_index,
            backbone.edge_encoder(data.edge_attr),
            return_edge_embeddings=True, **backbone.mpnn_inputs(data),
        )
        expected = model.head(pool_site(
            nodes, edges, data.site_anchor_index, data.site_pair_edge_index,
            model.pool_mode, model.site_edge_readout,
        ))
        assert torch.equal(model(data), expected)
        assert torch.equal(model(data), implicit_defaults(data))


def test_real_pre_override_constructs_final_norm_and_preserves_cfg(tmp_path):
    cfg = load_config(ROOT / "configs/hamiltonian/train_holdout_pair.yaml")
    apply_overrides(cfg, ["model.mpnn.norm_position=pre"])
    model = EnergyModel(cfg)
    assert isinstance(model.backbone.mpnn.final_norm, torch.nn.LayerNorm)
    assert isinstance(model.backbone.mpnn.final_edge_norm, torch.nn.LayerNorm)
    assert all(layer.node_shell.norm_position == "pre"
               for layer in model.backbone.mpnn.layers)
    path = tmp_path / "pre.pt"
    torch.save({"cfg": cfg, "model": model.state_dict()}, path)
    state = torch.load(path, weights_only=False)
    assert state["cfg"]["model"]["mpnn"]["norm_position"] == "pre"
    EnergyModel(state["cfg"]).load_state_dict(state["model"], strict=True)


def test_historical_full_energy_checkpoint_loads_strictly():
    path = ROOT / "runs/hamiltonian/holdout_20260826_181939/seed0.pt"
    if not path.exists():
        pytest.skip("historical supervised checkpoint is not available")
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert any(".edge_upd." in key for key in state["model"])
    model = EnergyModel(state["cfg"]).eval()
    model.load_state_dict(state["model"], strict=True)
    reference = EnergyModel(state["cfg"]).eval()
    reference.backbone.load_state_dict({
        key.removeprefix("backbone."): value
        for key, value in state["model"].items() if key.startswith("backbone.")
    }, strict=True)
    reference.head.load_state_dict({
        key.removeprefix("head."): value
        for key, value in state["model"].items() if key.startswith("head.")
    }, strict=True)
    with torch.no_grad():
        assert torch.equal(model(_data()), reference(_data()))
