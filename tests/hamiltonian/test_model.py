"""Model forward, SSL masking, and small-subset overfit tests.

Run with: pytest tests/hamiltonian/test_model.py -q
The overfit test is the key correctness gate (MODEL_DESIGN 17): the model must
be able to overfit a tiny subset, proving the data/mask/gradient path is wired.
"""
from __future__ import annotations

import itertools
import re
from pathlib import Path

import numpy as np
import torch
import pytest
from torch_geometric.loader import DataLoader

from heaPredict.data.hamiltonian.dataset import SlabDataset
from heaPredict.data.hamiltonian.normalize import Standardizer
from heaPredict.data.hamiltonian.reader import discover_slabs, read_slab
from heaPredict.graph.hamiltonian import ANCHOR_PAIRS
from heaPredict.models.backbone import EnergyModel
from heaPredict.models.heads import pool_site
from heaPredict.ssl.pretrain_model import SSLModel, _hermitian_pair_loss
from heaPredict.ssl.masking import _edge_pair_groups, corrupt_edge_pairs
from heaPredict.utils.config import load_config

CFG = load_config(Path(__file__).resolve().parents[2] / "configs" / "hamiltonian" / "train_cv.yaml")
CFG["graph"]["tau_H_quantile"] = 0.0  # keep all edges for tests
ROOT = Path(__file__).resolve().parents[2] / "datasets" / "HamN_p1"


def _small_dataset(n=3):
    dirs = discover_slabs(ROOT, True)[:n]
    ds = SlabDataset(dirs, CFG, tau_H=0.0)
    std = Standardizer.fit(ds.graphs, eps=1e-6)
    ds.set_standardizer(std)
    return ds, std


def _pair_readout_cfg():
    cfg = load_config(
        Path(__file__).resolve().parents[2]
        / "configs" / "hamiltonian" / "train_holdout_pair.yaml"
    )
    cfg["graph"]["tau_H_quantile"] = 0.0
    return cfg


def test_batch_anchor_indexing():
    """Anchor indices must offset correctly across a multi-graph batch."""
    ds, std = _small_dataset(3)
    loader = DataLoader(ds, batch_size=3, shuffle=False)
    batch = next(iter(loader))
    assert batch.site_anchor_index.max() < batch.x.size(0)
    # per-graph site counts sum to total sites
    assert int(batch.num_sites.sum()) == batch.site_anchor_index.size(0)


def test_batch_pair_edge_indexing_offsets_by_edges_not_nodes():
    """site_pair_edge_index names EDGE ids; PyG's name rule would use nodes."""
    ds, _ = _small_dataset(3)
    batch = next(iter(DataLoader(ds, batch_size=3, shuffle=False)))
    pair_index = batch.site_pair_edge_index
    assert pair_index.shape == (batch.site_anchor_index.size(0), 3, 2)
    assert pair_index.max() < batch.edge_attr.size(0)

    # the first site of the second graph must land on that graph's edge block
    edge_offset = ds[0].edge_index.size(1)
    first_site_of_graph1 = int(ds[0].site_anchor_index.size(0))
    assert torch.equal(
        pair_index[first_site_of_graph1],
        ds[1].site_pair_edge_index[0] + edge_offset,
    )


def test_pair_readout_is_invariant_to_anchor_permutation():
    """The gate for the bond readout: all 6 anchor orderings give one answer."""
    torch.manual_seed(0)
    hidden = 8
    node_emb = torch.randn(3, hidden)
    # complete directed graph on 3 nodes, so every ordering resolves
    ordered_pairs = [(u, v) for u in range(3) for v in range(3) if u != v]
    edge_id = {pair: e for e, pair in enumerate(ordered_pairs)}
    edge_emb = torch.randn(len(ordered_pairs), hidden)

    reference = None
    for permutation in itertools.permutations(range(3)):
        anchors = torch.tensor([list(permutation)])
        pair_index = torch.tensor([[
            [edge_id[(permutation[a], permutation[b])],
             edge_id[(permutation[b], permutation[a])]]
            for a, b in ANCHOR_PAIRS
        ]])
        z = pool_site(node_emb, edge_emb, anchors, pair_index,
                      "sum_max", "sym_sum")
        assert z.shape == (1, 4 * hidden)
        if reference is None:
            reference = z
        else:
            assert torch.allclose(z, reference, atol=1e-6), permutation


def test_pair_readout_is_invariant_to_bond_direction():
    """s_p must be symmetric in (forward, reverse); the two states differ."""
    torch.manual_seed(0)
    node_emb, edge_emb = torch.randn(3, 8), torch.randn(2, 8)
    anchors = torch.tensor([[0, 1, 2]])
    forward = torch.tensor([[[0, 1], [0, 1], [0, 1]]])
    reverse = torch.tensor([[[1, 0], [1, 0], [1, 0]]])
    assert not torch.allclose(edge_emb[0], edge_emb[1])
    assert torch.allclose(
        pool_site(node_emb, edge_emb, anchors, forward, "sum_max", "sym_sum"),
        pool_site(node_emb, edge_emb, anchors, reverse, "sum_max", "sym_sum"),
    )


def test_pair_readout_widens_head_and_feeds_gradient_to_edges():
    ds, _ = _small_dataset(2)
    batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False)))
    hidden = CFG["model"]["hidden_dim"]

    assert EnergyModel(CFG).head.net[0].in_features == 2 * hidden

    model = EnergyModel(_pair_readout_cfg())
    assert model.head.net[0].in_features == 4 * hidden
    out = model(batch)
    assert out.shape == batch.y.shape
    assert torch.isfinite(out).all()

    out.sum().backward()
    edge_encoder_grad = model.backbone.edge_encoder.net[0].weight.grad
    assert edge_encoder_grad is not None
    assert edge_encoder_grad.abs().sum() > 0


def test_pair_readout_reports_missing_pair_index():
    ds, _ = _small_dataset(1)
    batch = next(iter(DataLoader(ds, batch_size=1, shuffle=False)))
    del batch.site_pair_edge_index

    with pytest.raises(ValueError, match="site_pair_edge_index"):
        EnergyModel(_pair_readout_cfg())(batch)


def test_energy_model_forward():
    ds, std = _small_dataset(2)
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    batch = next(iter(loader))
    model = EnergyModel(CFG)
    out = model(batch)
    assert out.shape == batch.y.shape
    assert torch.isfinite(out).all()


def test_edge_pair_groups_symmetry():
    rec = read_slab(discover_slabs(ROOT, True)[0])
    ds = SlabDataset([discover_slabs(ROOT, True)[0]], CFG, tau_H=0.0)
    d = ds[0]
    groups = _edge_pair_groups(d.edge_index, d.edge_shift)
    # each undirected key should have 1 or 2 members; onsite excluded (none here)
    assert all(1 <= len(g) <= 2 for g in groups)


def test_ssl_masks_and_forward():
    ds, std = _small_dataset(2)
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    batch = next(iter(loader))
    scfg = load_config(
        Path(__file__).resolve().parents[2]
        / "configs" / "hamiltonian" / "pretrain_cv_edge.yaml"
    )
    model = SSLModel(scfg, standardizer=std)
    gen = torch.Generator().manual_seed(0)
    losses = model.forward_mhm(batch, generator=gen)
    assert set(losses) == {"mhm_edge", "mhm_node", "hermitian"}
    assert all(torch.isfinite(loss) for loss in losses.values())
    sum(losses.values()).backward()
    edge_update_gradients = [
        parameter.grad
        for name, parameter in model.backbone.mpnn.named_parameters()
        if "edge_block" in name
    ]
    assert edge_update_gradients
    assert all(gradient is not None for gradient in edge_update_gradients)
    spin = model.forward_spin_consistency(batch)
    assert set(spin) == {"spin_node", "spin_edge"}
    assert all(torch.isfinite(loss) for loss in spin.values())


def _pretrain_cfg(name: str):
    return load_config(
        Path(__file__).resolve().parents[2] / "configs" / "hamiltonian" / name
    )


def test_spin_edge_consistency_is_active_and_differentiable():
    """The edge term must be a real constraint, not a constant zero."""
    ds, std = _small_dataset(2)
    batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False)))
    model = SSLModel(_pretrain_cfg("pretrain_cv_edge.yaml"), standardizer=std)
    model.eval()  # dropout would otherwise make both views differ by noise

    spin = model.forward_spin_consistency(batch)
    assert spin["spin_edge"].item() > 0.0, "untrained edge states must not match"

    spin["spin_edge"].backward()
    edge_update_gradients = [
        parameter.grad
        for name, parameter in model.backbone.mpnn.named_parameters()
        if "edge_block" in name
    ]
    assert edge_update_gradients
    assert all(gradient is not None for gradient in edge_update_gradients)


def test_spin_edge_consistency_off_without_edge_updates():
    """The node-only track keeps its original loss: edge term is exactly zero."""
    ds, std = _small_dataset(2)
    batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False)))
    cfg = _pretrain_cfg("pretrain_cv.yaml")
    assert cfg["ssl"]["lambda_spin_edge"] == 0.0
    assert cfg["model"]["mpnn"]["type"] == "residual"

    spin = SSLModel(cfg, standardizer=std).forward_spin_consistency(batch)
    assert spin["spin_edge"].item() == 0.0


def test_spin_edge_weight_rejects_non_edge_updating_mpnn():
    _, std = _small_dataset(1)
    cfg = _pretrain_cfg("pretrain_cv.yaml")
    cfg["ssl"]["lambda_spin_edge"] = 1.0

    with pytest.raises(ValueError, match="contextual edge updates"):
        SSLModel(cfg, standardizer=std)


def test_pairwise_corruption_masks_both_directions_together():
    edge_values = torch.randn(4, 50)
    edge_mask = torch.tensor([True, True, True, True])
    groups = [[0, 1], [2, 3]]
    cfg = {"corrupt_mask": 1.0, "corrupt_random": 0.0, "corrupt_keep": 0.0}
    apply_token, corrupted = corrupt_edge_pairs(
        edge_values,
        edge_mask,
        groups,
        cfg,
        generator=torch.Generator().manual_seed(0),
        strict_reverse_pairs=True,
    )
    assert apply_token.tolist() == [True, True, True, True]
    assert torch.equal(corrupted, edge_values)


def test_hermitian_pair_loss_detects_reverse_edge_inconsistency():
    forward = torch.randn(2, 5, 5)
    predictions = torch.stack([forward, forward.transpose(-1, -2)]).reshape(2, 50)
    pair_index = torch.tensor([[0], [1]])
    assert _hermitian_pair_loss(predictions, pair_index).item() == pytest.approx(0.0)
    predictions[1, 0] += 1.0
    assert _hermitian_pair_loss(predictions, pair_index).item() > 0.0


def _overfit_mae(cfg, dataset, standardizer, epochs=400):
    loader = DataLoader(dataset, batch_size=2, shuffle=True)
    torch.manual_seed(0)
    model = EnergyModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    for _ in range(epochs):
        for batch in loader:
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(batch), batch.y)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        batch = next(iter(DataLoader(dataset, batch_size=2, shuffle=False)))
        pred_eV = standardizer.inverse_energy(model(batch).numpy())
        true_eV = batch.y_raw.numpy()
    return np.abs(pred_eV - true_eV).mean(), true_eV.std()


def test_overfit_tiny_subset():
    """The gate test: overfit 2 slabs, train MAE should drop well below label std."""
    ds, std = _small_dataset(2)
    mae, label_std = _overfit_mae(CFG, ds, std)
    assert mae < 0.3 * label_std, f"overfit MAE {mae:.4f} vs label std {label_std:.4f}"


# Every candidate that carries parameters must clear the same gate; 'no_mp' is
# excluded by design, since a model with no message passing is not expected to
# fit the site-to-site variation that carries 68% of the label variance.
@pytest.mark.parametrize(
    "mpnn_type,edge_update",
    [
        ("cgcnn", True),
        ("gatedgcn", True),
        ("megnet", True),
        ("pna", True),
        ("cgcnn", False),
        ("pna", False),
    ],
)
def test_new_architectures_can_overfit_tiny_subset(mpnn_type, edge_update):
    cfg = _pair_readout_cfg() if edge_update else load_config(
        Path(__file__).resolve().parents[2]
        / "configs" / "hamiltonian" / "train_cv.yaml"
    )
    cfg["graph"]["tau_H_quantile"] = 0.0
    cfg["model"]["mpnn"] = {
        **cfg["model"]["mpnn"],
        "type": mpnn_type,
        "edge_update": edge_update,
    }
    ds = SlabDataset(discover_slabs(ROOT, True)[:2], cfg, tau_H=0.0)
    std = Standardizer.fit(ds.graphs, eps=1e-6)
    ds.set_standardizer(std)
    mae, label_std = _overfit_mae(cfg, ds, std)
    assert mae < 0.3 * label_std, (
        f"{mpnn_type} (edge_update={edge_update}) overfit MAE {mae:.4f} "
        f"vs label std {label_std:.4f}"
    )


def test_no_mp_forward_runs_without_parameters():
    """The control group must still produce finite site predictions."""
    cfg = load_config(
        Path(__file__).resolve().parents[2]
        / "configs" / "hamiltonian" / "train_cv.yaml"
    )
    cfg["graph"]["tau_H_quantile"] = 0.0
    cfg["model"]["mpnn"] = {**cfg["model"]["mpnn"], "type": "no_mp"}
    ds, _ = _small_dataset(2)
    model = EnergyModel(cfg)
    assert sum(p.numel() for p in model.backbone.mpnn.parameters()) == 0
    batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False)))
    out = model(batch)
    assert out.shape == batch.y.shape
    assert torch.isfinite(out).all()


# ---- checkpoint compatibility across the shared-layers refactor ----

_EDGE_COMP = Path(__file__).resolve().parents[2] / "runs" / "hamiltonian" / "edge_comp"


@pytest.mark.parametrize(
    "ckpt_name,config_name",
    [
        ("pretrain0.pt", "train_holdout.yaml"),            # legacy residual layout
        ("pretrain_edge.pt", "train_holdout_pair.yaml"),   # legacy residual_edge layout
    ],
)
def test_legacy_checkpoints_still_load_strictly(ckpt_name, config_name):
    """The refactor renamed submodules but not the math; historical backbones
    must load with strict=True so no parameter is silently left random."""
    path = _EDGE_COMP / ckpt_name
    if not path.exists():
        pytest.skip(f"{path} not available")
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = load_config(
        Path(__file__).resolve().parents[2] / "configs" / "hamiltonian" / config_name
    )
    cfg["model"]["mpnn"]["num_layers"] = state["cfg"]["model"]["mpnn"]["num_layers"]
    model = EnergyModel(cfg)
    # legacy names must be present so this test actually exercises migration
    assert any(".edge_upd." in k or re.search(r"layers\.\d+\.norm\.", k)
               for k in state["backbone"]), "checkpoint is not in the legacy layout"
    model.backbone.load_state_dict(state["backbone"], strict=True)
    # idempotent: re-saving and re-loading in the new layout is a no-op
    model.backbone.load_state_dict(model.backbone.state_dict(), strict=True)
