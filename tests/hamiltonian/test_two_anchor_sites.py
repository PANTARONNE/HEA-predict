"""Two-anchor sites retain their labels without duplicating atoms or bonds."""
from __future__ import annotations

import copy
import itertools
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.loader import DataLoader

from heaPredict.data.hamiltonian.dataset import SlabDataset, graph_to_data
from heaPredict.data.hamiltonian.normalize import Standardizer
from heaPredict.data.hamiltonian.reader import read_slab
from heaPredict.graph.hamiltonian import build_graph
from heaPredict.models.backbone import EnergyModel
from heaPredict.models.heads import pool_anchors, pool_site
from heaPredict.ssl.pretrain_model import SSLModel
from heaPredict.utils.config import load_config


ROOT = Path(__file__).resolve().parents[2]
SLAB = ROOT / "datasets/HamN_p123/Co13Cu21Ga14Ni11Sn5"


def test_reported_two_anchor_site_keeps_label_and_only_one_protected_bond():
    record = read_slab(SLAB)
    site = record.site_ids.index("site_0011")
    assert record.site_anchor_mask[site].tolist() == [True, True, False]
    assert record.energy[site] == pytest.approx(0.164404009999997)
    graph = build_graph(record, tau_H=1e6, k_min=0, k_max=1)
    assert graph["site_pair_mask"][site].tolist() == [True, False, False]
    pair = graph["site_pair_edge_index"][site, 0]
    u, v = record.site_anchor_index[site, :2]
    assert graph["edge_index"][:, pair[0]].tolist() == [u, v]
    assert graph["edge_index"][:, pair[1]].tolist() == [v, u]


@pytest.mark.parametrize("mode,expected", [
    ("sum", [-6., -8.]), ("mean", [-3., -4.]),
    ("sum_max", [-6., -8., -2., -3.]),
])
def test_padding_never_contributes_to_anchor_pooling(mode, expected):
    nodes = torch.tensor([[-2., -5.], [-4., -3.], [100., 100.]], requires_grad=True)
    mask = torch.tensor([[True, True, False]])
    result = pool_anchors(nodes, torch.tensor([[0, 1, 2]]), mode, mask)
    assert torch.equal(result, torch.tensor([expected]))
    result.sum().backward()
    assert torch.equal(nodes.grad[2], torch.zeros(2))


def test_two_anchor_and_bond_readout_is_permutation_invariant():
    nodes = torch.tensor([[-2., -5.], [-4., -3.], [100., 100.]])
    edges = torch.tensor([[-2., -4.], [-4., -6.], [100., 100.]])
    pair_slots = ((0, 1), (0, 2), (1, 2))
    reference = torch.tensor([[-6., -8., -2., -3., -3., -5., -3., -5.]])
    for order in itertools.permutations(range(3)):
        anchor_mask = torch.tensor([[i != 2 for i in order]])
        pair_mask = torch.tensor([[order[a] != 2 and order[b] != 2
                                   for a, b in pair_slots]])
        pairs = torch.full((1, 3, 2), 2, dtype=torch.long)
        valid = pair_mask[0].nonzero().item()
        a, b = pair_slots[valid]
        pairs[0, valid] = torch.tensor([0, 1] if order[a] == 0 else [1, 0])
        result = pool_site(nodes, edges, torch.tensor([order]), pairs,
                           "sum_max", "sym_sum", anchor_mask, pair_mask)
        assert torch.equal(result, reference)


@pytest.mark.parametrize("mode", ["sum", "mean", "sum_max"])
def test_all_three_valid_preserves_previous_readout(mode):
    torch.manual_seed(0)
    nodes, edges = torch.randn(3, 8), torch.randn(6, 8)
    anchors = torch.tensor([[0, 1, 2]])
    pairs = torch.tensor([[[0, 1], [2, 3], [4, 5]]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    assert torch.equal(
        pool_site(nodes, edges, anchors, pairs, mode, "sym_sum"),
        pool_site(nodes, edges, anchors, pairs, mode, "sym_sum", mask, mask),
    )


def test_mixed_sites_batch_offsets_masks_and_full_training_paths():
    cfg = load_config(ROOT / "configs/hamiltonian/pretrain_holdout_edge_p123.yaml")
    cfg["model"].update(hidden_dim=8, dropout=0.0, site_edge_readout="sym_sum")
    cfg["model"]["mpnn"].update(num_layers=1, dropout=0.0)
    dataset = SlabDataset([SLAB, SLAB], cfg)
    std = Standardizer.fit(dataset.graphs)
    dataset.set_standardizer(std)
    batch = next(iter(DataLoader(dataset, batch_size=2)))
    m, n, e = dataset[0].num_sites.item(), dataset[0].num_nodes, dataset[0].num_edges
    assert torch.equal(batch.site_anchor_mask[m:], batch.site_anchor_mask[:m])
    assert torch.equal(batch.site_pair_mask[m:], batch.site_pair_mask[:m])
    assert torch.equal(batch.site_anchor_index[m:], batch.site_anchor_index[:m] + n)
    assert torch.equal(batch.site_pair_edge_index[m:], batch.site_pair_edge_index[:m] + e)
    model = EnergyModel(cfg).eval()
    with torch.no_grad():
        expected = model(dataset[0])
        actual = model(batch)
    assert torch.allclose(actual[:m], expected, atol=1e-6)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss = torch.nn.functional.mse_loss(model(batch), batch.y)
    loss.backward()
    assert torch.isfinite(loss)
    optimizer.step()
    ssl = SSLModel(cfg, standardizer=std)
    losses = ssl.forward_mhm(batch, generator=torch.Generator().manual_seed(0))
    losses.update(ssl.forward_spin_consistency(batch))
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()


def test_missing_real_two_anchor_bond_is_still_rejected():
    rec = read_slab(SLAB)
    site = rec.site_ids.index("site_0011")
    graph = build_graph(rec)
    u, v = rec.site_anchor_index[site, :2]
    broken = copy.deepcopy(rec)
    keep = ~(((broken.edge_index[0] == u) & (broken.edge_index[1] == v))
             | ((broken.edge_index[0] == v) & (broken.edge_index[1] == u)))
    broken.edge_index = broken.edge_index[:, keep]
    broken.edge_shift = broken.edge_shift[keep]
    broken.edge_h = broken.edge_h[keep]
    with pytest.raises(ValueError, match="anchor bond"):
        build_graph(broken)
