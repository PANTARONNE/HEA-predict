"""Model forward, SSL masking, and small-subset overfit tests.

Run with: pytest hamModel/tests/test_model.py -q
The overfit test is the key correctness gate (MODEL_DESIGN 17): the model must
be able to overfit a tiny subset, proving the data/mask/gradient path is wired.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import pytest
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hamModel.hea.utils.config import load_config
from hamModel.hea.data.slab_reader import discover_slabs, read_slab
from hamModel.hea.data.dataset import SlabDataset
from hamModel.hea.data.normalize import Standardizer
from hamModel.hea.graph.build import resolve_tau_from_quantile
from hamModel.hea.models.backbone import HEAEnergyModel
from hamModel.hea.ssl.pretrain_model import SSLModel
from hamModel.hea.ssl.masking import make_masks, _edge_pair_groups

CFG = load_config(Path(__file__).resolve().parents[1] / "configs" / "finetune.yaml")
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
    model = HEAEnergyModel(CFG)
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
    scfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "pretrain.yaml")
    model = SSLModel(scfg)
    gen = torch.Generator().manual_seed(0)
    losses = model.forward_mhm(batch, generator=gen)
    assert "mhm_edge" in losses and "mhm_node" in losses
    lspin = model.forward_spin_consistency(batch)
    assert torch.isfinite(lspin)


def test_overfit_tiny_subset():
    """The gate test: overfit 2 slabs, train MAE should drop well below label std."""
    ds, std = _small_dataset(2)
    loader = DataLoader(ds, batch_size=2, shuffle=True)
    torch.manual_seed(0)
    model = HEAEnergyModel(CFG)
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
