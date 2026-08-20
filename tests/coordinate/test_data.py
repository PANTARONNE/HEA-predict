from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from heaPredict.data.hamiltonian.reader import (
    discover_slabs as discover_hamiltonian_slabs,
    read_slab as read_hamiltonian_slab,
)
from heaPredict.data.splits import slab_grouped_kfold
from heaPredict.graph.hamiltonian import build_topology as build_hamiltonian_topology
from heaPredict.utils.config import load_config
from heaPredict.data.coordinate.dataset import CoordSlabDataset
from heaPredict.data.coordinate.reader import discover_slabs, read_slab
from heaPredict.graph.coordinate import (
    build_graph,
    periodic_displacement,
    periodic_edge_displacements,
)


ROOT = Path(__file__).resolve().parents[2] / "datasets" / "HamN_p1"
CFG = load_config(Path(__file__).resolve().parents[2] / "configs" / "coordinate" / "train_cv.yaml")
HAM_GRAPH_CFG = load_config(
    Path(__file__).resolve().parents[2] / "configs" / "coordinate" / "train_cv_ham_graph.yaml"
)


def _first_directory():
    directories = discover_slabs(ROOT, True)
    assert directories
    return directories[0]


def test_coordinate_and_hamiltonian_eligible_slabs_match():
    coordinate_ids = [path.name for path in discover_slabs(ROOT, True)]
    hamiltonian_ids = [path.name for path in discover_hamiltonian_slabs(ROOT, True)]
    assert coordinate_ids == hamiltonian_ids
    assert len(coordinate_ids) == 43


def test_cv_membership_exactly_matches_current_pipeline():
    ids = [path.name for path in discover_slabs(ROOT, True)]
    coordinate_splits = slab_grouped_kfold(ids, CFG["split"]["n_folds"], CFG["seed"])
    hamiltonian_splits = slab_grouped_kfold(ids, 5, 42)
    assert coordinate_splits == hamiltonian_splits


def test_reader_uses_clean_coordinate_files_without_npz(monkeypatch):
    def forbidden_npz(*args, **kwargs):
        raise AssertionError("coordinate reader must not call numpy.load")

    monkeypatch.setattr(np, "load", forbidden_npz)
    record = read_slab(_first_directory())
    assert record.n_nodes == 16
    assert record.positions.shape == (16, 3)
    assert np.isfinite(record.energy).all()
    assert record.site_anchor_index.min() >= 0
    assert record.site_anchor_index.max() < 16
    assert record.meta["structure_source"] == "structures/01_relaxed_slab.cif"


def test_additional_surface_layer_is_configurable():
    record = read_slab(_first_directory(), n_surface_layers=2)
    assert record.n_nodes == 32
    assert record.meta["n_surface_layers"] == 2
    assert record.site_anchor_index.max() < 16


def test_periodic_minimum_image_wraps_xy_but_not_z():
    cell = np.diag([10.0, 10.0, 20.0])
    displacement, shift = periodic_displacement(
        np.array([0.95, 0.1, 0.9]),
        np.array([0.05, 0.1, 0.1]),
        cell,
        (True, True, False),
    )
    assert np.allclose(displacement, [1.0, 0.0, -16.0])
    assert shift.tolist() == [1, 0, 0]


def test_graph_has_element_and_distance_features_with_reverse_pairs():
    record = read_slab(_first_directory())
    graph = build_graph(record, CFG)
    assert graph["node_x"].shape == (16, 50)
    assert np.allclose(graph["node_x"].sum(axis=1), 1.0)
    assert graph["edge_x"].shape[1] == 50
    assert graph["edge_index"].shape[1] == graph["edge_x"].shape[0]
    assert np.isfinite(graph["edge_x"]).all()
    assert (graph["edge_distance"] <= CFG["graph"]["distance_cutoff"] + 1e-6).all()

    edges = {
        (int(i), int(j), tuple(int(x) for x in shift))
        for (i, j), shift in zip(graph["edge_index"].T, graph["edge_shift"])
    }
    for i, j, shift in edges:
        assert (j, i, tuple(-x for x in shift)) in edges
    degree = np.bincount(graph["edge_index"][0], minlength=record.n_nodes)
    assert (degree >= CFG["graph"]["k_min"]).all()
    assert (degree <= CFG["graph"]["k_max"]).all()


def test_distances_are_translation_invariant():
    record = read_slab(_first_directory())
    translated = copy.deepcopy(record)
    translated.fractional_positions = record.fractional_positions + np.array([0.37, -0.22, 0.11])
    original_graph = build_graph(record, CFG)
    translated_graph = build_graph(translated, CFG)
    assert np.array_equal(original_graph["edge_index"], translated_graph["edge_index"])
    assert np.array_equal(original_graph["edge_shift"], translated_graph["edge_shift"])
    assert np.allclose(original_graph["edge_distance"], translated_graph["edge_distance"])
    assert np.allclose(original_graph["edge_x"], translated_graph["edge_x"])


def test_hamiltonian_topology_coordinate_graph_matches_exactly_for_all_slabs():
    directories = discover_slabs(ROOT, True, require_hamiltonian=True)
    dataset = CoordSlabDataset(directories, HAM_GRAPH_CFG, tau_H=0.0)
    assert len(dataset.graphs) == len(directories) == 43
    for directory, graph in zip(directories, dataset.graphs):
        ham_record = read_hamiltonian_slab(directory)
        topology = build_hamiltonian_topology(
            ham_record,
            tau_H=0.0,
            k_min=HAM_GRAPH_CFG["graph"]["k_min"],
            k_max=HAM_GRAPH_CFG["graph"]["k_max"],
            keep_reverse_pairs=HAM_GRAPH_CFG["graph"]["keep_reverse_pairs"],
        )
        assert graph["topology_source"] == "hamiltonian"
        assert graph["tau_H"] == 0.0
        assert np.array_equal(graph["edge_index"], topology["edge_index"])
        assert np.array_equal(graph["edge_shift"], topology["edge_shift"])
        assert graph["node_x"].shape[1] == 50
        assert graph["edge_x"].shape == (topology["edge_index"].shape[1], 50)
        assert graph["edge_distance"].max() < HAM_GRAPH_CFG["graph"]["distance_rbf_cutoff"]
        assert (graph["edge_x"].sum(axis=1) > 0.0).all()


def test_explicit_hamiltonian_image_shift_controls_coordinate_edge_distance():
    directory = _first_directory()
    coord_record = read_slab(directory)
    ham_record = read_hamiltonian_slab(directory)
    topology = build_hamiltonian_topology(ham_record, tau_H=0.0, k_min=3, k_max=12)
    graph = build_graph(coord_record, HAM_GRAPH_CFG, topology=topology)
    displacement = periodic_edge_displacements(
        coord_record.fractional_positions,
        coord_record.cell,
        topology["edge_index"],
        topology["edge_shift"],
    )
    assert np.allclose(graph["edge_distance"], np.linalg.norm(displacement, axis=1))
    assert graph["edge_distance"].max() < HAM_GRAPH_CFG["graph"]["distance_rbf_cutoff"]

    index_pairs = [tuple(pair) for pair in graph["edge_index"].T.tolist()]
    assert len(set(index_pairs)) < len(index_pairs), "periodic image edges were collapsed"
