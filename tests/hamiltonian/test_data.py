"""Hamiltonian data and graph correctness tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from heaPredict.data.hamiltonian.reader import read_slab, discover_slabs
from heaPredict.data.hamiltonian.normalize import Standardizer
from heaPredict.graph.hamiltonian import (
    spin_transform, edge_strength, hamiltonian_cutoff, build_graph, build_topology, _pair_key,
)

ROOT = Path(__file__).resolve().parents[2] / "datasets" / "HamN_p1"
PRETRAIN_ROOT = Path(__file__).resolve().parents[2] / "datasets" / "Ham_p1"


def _first_slab():
    dirs = discover_slabs(ROOT, require_site_metadata=True)
    assert dirs, "no slabs discovered"
    return dirs[0]


def test_discover_drops_missing_metadata():
    dirs = discover_slabs(ROOT, require_site_metadata=True)
    names = {d.name for d in dirs}
    assert "Co11Fe14Ni16Sn6Zn17" not in names  # missing fcc_sites.jsonl


def test_read_slab_shapes_and_finite_labels():
    rec = read_slab(_first_slab())
    assert rec.node_h.shape[1:] == (2, 5, 5)
    assert rec.edge_h.shape[1:] == (2, 5, 5)
    assert rec.edge_index.shape[0] == 2
    assert rec.site_anchor_index.shape[1] == 3
    # all kept labels finite
    assert np.isfinite(rec.energy).all()
    # anchors are valid node indices
    assert rec.site_anchor_index.max() < rec.n_nodes
    assert rec.site_anchor_index.min() >= 0


def test_read_slab_can_explicitly_allow_missing_site_metadata():
    directories = discover_slabs(PRETRAIN_ROOT, require_site_metadata=False)
    directory = next(
        d for d in directories if not (d / "metadata" / "fcc_sites.jsonl").exists()
    )

    with pytest.raises(FileNotFoundError, match="missing fcc_sites.jsonl"):
        read_slab(directory)

    rec = read_slab(directory, allow_missing_site_metadata=True)
    assert rec.n_nodes > 0
    assert rec.n_sites == 0
    assert rec.site_anchor_index.shape == (0, 3)
    assert rec.energy.shape == (0,)


def test_standardizer_accepts_fully_unlabeled_graphs():
    graph = {
        "node_x": np.ones((2, 2, 5, 5), dtype=np.float32),
        "edge_x": np.ones((2, 2, 5, 5), dtype=np.float32),
        "energy": np.empty((0,), dtype=np.float32),
    }
    standardizer = Standardizer.fit([graph])
    assert standardizer.energy_mu == 0.0
    assert standardizer.energy_sd == 1.0


def test_spin_transform_roundtrip():
    rec = read_slab(_first_slab())
    t = spin_transform(rec.node_h)  # [N,2,5,5] avg,spin
    up = t[:, 0] + t[:, 1]
    dn = t[:, 0] - t[:, 1]
    assert np.allclose(up, rec.node_h[:, 0], atol=1e-6)
    assert np.allclose(dn, rec.node_h[:, 1], atol=1e-6)


def test_reverse_edge_pairs_kept_together():
    rec = read_slab(_first_slab())
    mask = hamiltonian_cutoff(rec.edge_index, rec.edge_shift, rec.edge_h,
                              tau_H=float(np.median(edge_strength(rec.edge_h))),
                              k_min=3, k_max=12, keep_reverse_pairs=True)
    keys = _pair_key(rec.edge_index, rec.edge_shift)
    by_key: dict = {}
    for e, k in enumerate(keys):
        by_key.setdefault(k, []).append(e)
    for k, es in by_key.items():
        vals = {bool(mask[e]) for e in es}
        assert len(vals) == 1, f"pair {k} split across cutoff"


def test_kmin_no_isolated_nodes():
    rec = read_slab(_first_slab())
    g = build_graph(rec, tau_H=1e9, k_min=3, k_max=12)  # huge tau forces k_min fill
    src = g["edge_index"][0]
    deg = np.bincount(src, minlength=rec.n_nodes)
    assert (deg >= 1).all(), "some node has no out-edge despite k_min"


def test_shared_topology_is_exactly_the_one_used_by_build_graph():
    rec = read_slab(_first_slab())
    topology = build_topology(rec, tau_H=0.0, k_min=3, k_max=12)
    graph = build_graph(rec, tau_H=0.0, k_min=3, k_max=12)
    assert np.array_equal(topology["edge_index"], graph["edge_index"])
    assert np.array_equal(topology["edge_shift"], graph["edge_shift"])
    assert topology["n_edges_kept"] == graph["n_edges_kept"]
