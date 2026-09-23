"""Hamiltonian data and graph correctness tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from heaPredict.data.hamiltonian.reader import read_slab, discover_slabs
from heaPredict.data.hamiltonian.normalize import Standardizer
from heaPredict.graph.hamiltonian import (
    ANCHOR_PAIRS, spin_transform, edge_strength, hamiltonian_cutoff, build_graph,
    build_topology, _pair_key,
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


def test_pair_shifts_are_integral_and_bond_consistent():
    """Derived shifts must reproduce real (u, v, R) bonds in the raw edge list."""
    rec = read_slab(_first_slab())
    assert rec.site_pair_shift.shape == (rec.n_sites, 3, 3)
    assert np.issubdtype(rec.site_pair_shift.dtype, np.integer)
    assert (rec.site_pair_shift[:, :, 2] == 0).all(), "slabs wrap in-plane only"

    raw = {
        (int(rec.edge_index[0, e]), int(rec.edge_index[1, e]),
         tuple(int(x) for x in rec.edge_shift[e]))
        for e in range(rec.edge_index.shape[1])
    }
    for anchors, shifts in zip(rec.site_anchor_index, rec.site_pair_shift):
        for p, (a, b) in enumerate(ANCHOR_PAIRS):
            u, v = int(anchors[a]), int(anchors[b])
            R = tuple(int(x) for x in shifts[p])
            assert (u, v, R) in raw
            assert (v, u, tuple(-x for x in R)) in raw


def test_pair_shifts_pick_the_nearest_periodic_image():
    """Hexagonal cells break component-wise rounding; bonds must stay compact."""
    rec = read_slab(_first_slab())
    z = np.load(
        _first_slab() / "openmx_slab" / "hamiltonian_d_surface.npz", allow_pickle=True
    )
    cell = np.asarray(z["cell"], dtype=np.float64)
    surface = np.asarray(z["surface_global_indices"]).astype(int)
    frac = (np.asarray(z["positions"], dtype=np.float64) @ np.linalg.inv(cell))[surface]

    lengths = []
    for anchors, shifts in zip(rec.site_anchor_index, rec.site_pair_shift):
        for p, (a, b) in enumerate(ANCHOR_PAIRS):
            u, v = int(anchors[a]), int(anchors[b])
            lengths.append(
                np.linalg.norm((frac[v] + shifts[p] - frac[u]) @ cell)
            )
    lengths = np.asarray(lengths)
    # a genuine fcc hollow is three mutual nearest neighbours (~2.7 A here)
    assert np.median(lengths) < 3.0
    assert rec.meta["max_anchor_bond_A"] == pytest.approx(lengths.max())


def test_site_pair_edge_index_points_at_the_right_bonds():
    rec = read_slab(_first_slab())
    g = build_graph(rec, tau_H=0.0, k_min=3, k_max=12)
    pair_index = g["site_pair_edge_index"]
    assert pair_index.shape == (rec.n_sites, 3, 2)
    assert pair_index.max() < g["edge_index"].shape[1]

    for m, (anchors, shifts) in enumerate(
        zip(rec.site_anchor_index, rec.site_pair_shift)
    ):
        for p, (a, b) in enumerate(ANCHOR_PAIRS):
            forward, reverse = pair_index[m, p]
            u, v = int(anchors[a]), int(anchors[b])
            R = shifts[p]
            assert tuple(g["edge_index"][:, forward]) == (u, v)
            assert np.array_equal(g["edge_shift"][forward], R)
            # the reverse id must be the Hermitian partner (j, i, -R)
            assert tuple(g["edge_index"][:, reverse]) == (v, u)
            assert np.array_equal(g["edge_shift"][reverse], -R)


def test_anchor_bonds_survive_an_aggressive_cutoff():
    """Protection must hold under a tau_H that would otherwise drop everything."""
    rec = read_slab(_first_slab())
    strict = build_graph(rec, tau_H=1e9, k_min=3, k_max=3)
    # would raise inside site_pair_edge_index if any anchor bond were dropped
    assert strict["site_pair_edge_index"].shape == (rec.n_sites, 3, 2)

    # without protection the same cutoff keeps strictly fewer edges, i.e. the
    # protection is doing real work rather than being a no-op here
    unprotected = build_topology(rec, tau_H=1e9, k_min=3, k_max=3,
                                 protect_anchor_pairs=False)
    assert unprotected["n_edges_kept"] < strict["n_edges_kept"]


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
    assert rec.site_pair_shift.shape == (0, 3, 3)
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


# ---- optional edge geometry (graph.edge_geometry) ----

def _sitless_slab():
    """A pretraining-only slab with no metadata/fcc_sites.jsonl."""
    for d in discover_slabs(PRETRAIN_ROOT, require_site_metadata=False):
        if not (d / "metadata" / "fcc_sites.jsonl").exists():
            return d
    pytest.skip("no site-less slab available in the SSL corpus")


def test_geometry_is_read_even_without_site_metadata():
    """SSL-only slabs must still carry cell and positions; otherwise the
    geometry axis silently disappears from pretraining, where >90% of the
    Ham_p123 corpus has no site metadata."""
    rec = read_slab(_sitless_slab(), allow_missing_site_metadata=True)
    assert rec.n_sites == 0
    assert rec.cell.shape == (3, 3) and np.abs(rec.cell).sum() > 0
    assert rec.fractional_positions.shape == (rec.n_nodes, 3)
    g = build_graph(rec, tau_H=0.0, k_min=3, k_max=12, edge_geometry="rbf",
                    geometry_rbf_cutoff=7.5, geometry_n_rbf=50)
    assert g["edge_geom"].shape == (g["edge_index"].shape[1], 50)
    assert g["edge_vec"].shape == (g["edge_index"].shape[1], 3)
    assert g["edge_geom"].any(), "RBF features are all zero"


def test_geometry_default_is_off_and_distances_are_physical():
    rec = read_slab(_first_slab())
    g_off = build_graph(rec, tau_H=0.0, k_min=3, k_max=12)
    assert g_off["edge_geom"] is None and g_off["edge_vec"] is None
    g_on = build_graph(rec, tau_H=0.0, k_min=3, k_max=12, edge_geometry="rbf")
    d = g_on["edge_distance"]
    assert np.isfinite(d).all()
    # FCC(111) nearest neighbours sit around 2.5 A; kept edges never exceed
    # the 7.5 A RBF support measured on this dataset.
    assert 2.0 < d.min() < 3.2
    assert d.max() < 7.5
    assert np.allclose(np.linalg.norm(g_on["edge_vec"], axis=1), d, atol=1e-5)
    with pytest.raises(ValueError, match="edge_geometry"):
        build_graph(rec, tau_H=0.0, k_min=3, k_max=12, edge_geometry="angles")


def test_geometry_respects_hermitian_pair_symmetry():
    """(i,j,R) and (j,i,-R) are the same physical bond: equal length, opposite vector."""
    rec = read_slab(_first_slab())
    g = build_graph(rec, tau_H=0.0, k_min=3, k_max=12, edge_geometry="rbf")
    keys = _pair_key(g["edge_index"], g["edge_shift"])
    by_key: dict = {}
    for e, k in enumerate(keys):
        by_key.setdefault(k, []).append(e)
    for es in by_key.values():
        if len(es) == 2:
            a, b = es
            assert np.isclose(g["edge_distance"][a], g["edge_distance"][b], atol=1e-5)
            assert np.allclose(g["edge_vec"][a], -g["edge_vec"][b], atol=1e-5)
