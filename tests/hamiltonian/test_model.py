"""Model forward, SSL masking, and small-subset overfit tests.

Run with: pytest tests/hamiltonian/test_model.py -q
The overfit test is the key correctness gate (MODEL_DESIGN 17): the model must
be able to overfit a tiny subset, proving the data/mask/gradient path is wired.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import pytest
from torch_geometric.loader import DataLoader

from heaPredict.data.hamiltonian.dataset import SlabDataset
from heaPredict.data.hamiltonian.normalize import Standardizer
from heaPredict.data.hamiltonian.reader import discover_slabs, read_slab
from heaPredict.models.backbone import EnergyModel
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


def test_batch_anchor_indexing():
    """Anchor indices must offset correctly across a multi-graph batch."""
    ds, std = _small_dataset(3)
    loader = DataLoader(ds, batch_size=3, shuffle=False)
    batch = next(iter(loader))
    assert batch.site_anchor_index.max() < batch.x.size(0)
    # per-graph site counts sum to total sites
    assert int(batch.num_sites.sum()) == batch.site_anchor_index.size(0)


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
        if "edge_upd" in name
    ]
    assert edge_update_gradients
    assert all(gradient is not None for gradient in edge_update_gradients)
    lspin = model.forward_spin_consistency(batch)
    assert torch.isfinite(lspin)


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


def test_overfit_tiny_subset():
    """The gate test: overfit 2 slabs, train MAE should drop well below label std."""
    ds, std = _small_dataset(2)
    loader = DataLoader(ds, batch_size=2, shuffle=True)
    torch.manual_seed(0)
    model = EnergyModel(CFG)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    for _ in range(400):
        for batch in loader:
            opt.zero_grad()
            pred = model(batch)
            loss = torch.nn.functional.mse_loss(pred, batch.y)
            loss.backward()
            opt.step()
    # evaluate in eV
    model.eval()
    with torch.no_grad():
        batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False)))
        pred_eV = std.inverse_energy(model(batch).numpy())
        true_eV = batch.y_raw.numpy()
    mae = np.abs(pred_eV - true_eV).mean()
    label_std = true_eV.std()
    assert mae < 0.3 * label_std, f"overfit MAE {mae:.4f} vs label std {label_std:.4f}"
