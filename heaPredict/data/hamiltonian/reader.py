"""Read one slab's preprocessed OpenMX output + site metadata + labels.

The npz produced upstream already contains energy-aligned graph tensors:
    node_h_aligned  [N, 2, 5, 5]   onsite (i,i,R=0) blocks, spin dim = up/down
    edge_index      [2, E]         directed graph edges (unit-cell node indices)
    edge_shift      [E, 3]         integer cell translation R per edge
    edge_h_aligned  [E, 2, 5, 5]   H_ij(R), spin dim = up/down
    positions       [N_full, 3]    all-atom coords (surface subset via indices)
    surface_atom_ids[N]            atom_id strings, index-aligned with node_h
    ...plus metadata scalars (units, orbital order, fermi energy, qc_status).

Site anchors: fcc_sites.jsonl gives each site's `top_atom_ids` (2 or 3 atom_id
strings), which map directly into surface_atom_ids -> node index in [0, N).
A hollow triangle may wrap across the periodic boundary, so each of its three
bonds also needs a cell translation. `site_pair_shift[m, p]` is the in-plane
integer translation of the closest periodic image for bond p of site m, in
`ANCHOR_PAIRS` order and in the same convention as npz `edge_shift`: an edge
(i, j, R) couples atom i in the home cell to atom j translated by R.
Two-anchor sites use only the (0, 1) bond; the third anchor and remaining bond
slots are padding and excluded via explicit masks throughout the readout.

Two things this derivation must NOT do. It cannot use the site's own
`frac_x`/`frac_y`, which disagree with `positions` for roughly half the sites.
And it cannot round fractional differences component-wise, because the surface
cell is hexagonal and its metric tensor is not diagonal; candidate images are
scored by true Cartesian distance instead. Bonds are resolved independently
per pair rather than through per-anchor translations, because a few upstream
triangles are not compact and admit no consistent single-triangle gauge.
Labels: adsorbates/N/site_XXXX/adsorption_energy.json -> adsorption_energy_eV.
Non-finite / null energies are dropped (documented in MODEL_DESIGN.md 9.1).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ...graph.hamiltonian import ANCHOR_PAIRS

ORBITAL_ORDER = ("dxy", "dyz", "dz2", "dxz", "dx2-y2")


@dataclass
class SlabRecord:
    slab_id: str
    node_h: np.ndarray            # [N, 2, 5, 5] up/down
    edge_index: np.ndarray        # [2, E]
    edge_shift: np.ndarray        # [E, 3]
    edge_h: np.ndarray            # [E, 2, 5, 5] up/down
    surface_atom_ids: list[str]   # node IDs, index-aligned with node_h
    site_anchor_index: np.ndarray  # [M, 3], padded slots excluded by site_anchor_mask
    site_pair_shift: np.ndarray   # [M, 3, 3] cell translation per bond (ANCHOR_PAIRS)
    energy: np.ndarray            # [M] finite eV labels
    # Geometry is read for EVERY slab, including SSL-only ones without site
    # metadata, so the optional edge-distance features are available during
    # pretraining as well as finetuning.
    cell: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    fractional_positions: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3))
    )
    site_ids: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    site_anchor_mask: np.ndarray | None = None  # [M, 3]; None means all three valid

    @property
    def n_nodes(self) -> int:
        return self.node_h.shape[0]

    @property
    def n_sites(self) -> int:
        return self.site_anchor_index.shape[0]


def _is_finite_number(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


_IN_PLANE_IMAGES = np.array(
    [[dx, dy, 0.0] for dx in (-1, 0, 1) for dy in (-1, 0, 1)], dtype=np.float64
)


def _minimum_image_shift(frac_delta: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """In-plane integer n minimising the Cartesian length of (frac_delta + n).

    Component-wise rounding is only correct for an orthogonal cell; these
    surface cells are hexagonal, so candidates around the rounded guess are
    scored by true Cartesian distance instead.
    """
    guess = -np.round(frac_delta)
    guess[2] = 0.0
    candidates = guess + _IN_PLANE_IMAGES
    lengths = np.linalg.norm((frac_delta + candidates) @ cell, axis=1)
    return candidates[int(np.argmin(lengths))]


def _derive_pair_shifts(nodes: list[int], surface_frac: np.ndarray,
                        cell: np.ndarray, edge_keys: set,
                        slab_id: str, site_id: str) -> tuple[np.ndarray, float]:
    """Cell translations of valid site bonds, padded to [3, 3] integers.

    Every resulting bond must exist in the Hamiltonian edge list together with
    its Hermitian partner, which is what turns the geometric derivation into a
    checked fact rather than a silent assumption.

    Also returns the longest bond in Angstrom, for QC: a genuine fcc hollow has
    three mutual nearest neighbours, so a large value means the upstream site
    metadata does not describe a compact triangle.
    """
    shifts = np.zeros((3, 3), dtype=np.int64)
    longest = 0.0
    for p, (a, b) in enumerate(ANCHOR_PAIRS):
        if b >= len(nodes):
            continue  # two-anchor sites have only the (0, 1) bond
        u, v = nodes[a], nodes[b]
        offset = _minimum_image_shift(surface_frac[v] - surface_frac[u], cell)
        R = tuple(int(x) for x in offset)
        negR = tuple(-x for x in R)
        if (u, v, R) not in edge_keys or (v, u, negR) not in edge_keys:
            raise ValueError(
                f"{slab_id}/{site_id}: anchor bond ({u}, {v}, R={R}) is "
                "absent from the Hamiltonian edge list"
            )
        shifts[p] = offset.astype(np.int64)
        separation = (surface_frac[v] + offset - surface_frac[u]) @ cell
        longest = max(longest, float(np.linalg.norm(separation)))
    return shifts, longest


def _load_sites(
    slab_dir: Path, allow_missing_site_metadata: bool = False
) -> list[dict]:
    fp = slab_dir / "metadata" / "fcc_sites.jsonl"
    if not fp.exists():
        if allow_missing_site_metadata:
            return []
        raise FileNotFoundError(f"missing fcc_sites.jsonl: {fp}")
    sites = []
    with open(fp, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                sites.append(json.loads(line))
    return sites


def _load_energy(slab_dir: Path, adsorbate: str, site_id: str, key: str):
    fp = slab_dir / "adsorbates" / adsorbate / site_id / "adsorption_energy.json"
    if not fp.exists():
        return None
    with open(fp, "r", encoding="utf-8") as f:
        d = json.load(f)
    return d.get(key, None)


def read_slab(
    slab_dir: str | Path,
    adsorbate: str = "N",
    energy_key: str = "adsorption_energy_eV",
    drop_nonfinite_labels: bool = True,
    allow_missing_site_metadata: bool = False,
) -> SlabRecord:
    """Read one slab into a SlabRecord.

    Sites with non-finite labels are dropped. Self-supervised pretraining can
    explicitly allow missing site metadata; such slabs retain their complete
    Hamiltonian graph and carry empty site/energy arrays.
    """
    slab_dir = Path(slab_dir)
    slab_id = slab_dir.name
    npz_path = slab_dir / "openmx_slab" / "hamiltonian_d_surface.npz"
    z = np.load(npz_path, allow_pickle=True)

    # sanity: orbital order and units
    orb = tuple(str(x) for x in z["orbital_order"])
    if orb != ORBITAL_ORDER:
        raise ValueError(f"{slab_id}: orbital order {orb} != {ORBITAL_ORDER}")
    if str(z["energy_unit"]) != "eV":
        raise ValueError(f"{slab_id}: energy_unit {z['energy_unit']} != eV")

    node_h = np.asarray(z["node_h_aligned"], dtype=np.float64)
    edge_index = np.asarray(z["edge_index"], dtype=np.int64)
    edge_shift = np.asarray(z["edge_shift"], dtype=np.int64)
    edge_h = np.asarray(z["edge_h_aligned"], dtype=np.float64)
    surface_ids = [str(s) for s in z["surface_atom_ids"]]
    id_to_node = {sid: i for i, sid in enumerate(surface_ids)}

    sites = _load_sites(
        slab_dir, allow_missing_site_metadata=allow_missing_site_metadata
    )
    # Geometry is derived unconditionally: SSL-only slabs have no
    # metadata/fcc_sites.jsonl but still need cell and fractional positions for
    # the optional edge-distance features.
    cell = np.asarray(z["cell"], dtype=np.float64)
    positions = np.asarray(z["positions"], dtype=np.float64)
    surface_global = np.asarray(z["surface_global_indices"]).astype(int)
    surface_frac = (positions @ np.linalg.inv(cell))[surface_global]  # [N, 3]
    edge_keys = None
    if sites:
        edge_keys = {
            (int(edge_index[0, e]), int(edge_index[1, e]),
             tuple(int(x) for x in edge_shift[e]))
            for e in range(edge_index.shape[1])
        }
    anchors, pair_shifts, energies, kept_site_ids = [], [], [], []
    anchor_masks = []
    longest_anchor_bond = 0.0
    for s in sites:
        site_id = s["site_id"]
        top_ids = s["top_atom_ids"]
        if len(top_ids) not in (2, 3):
            raise ValueError(f"{slab_id}/{site_id}: expected 2 or 3 anchors, got {len(top_ids)}")
        try:
            idx = [id_to_node[a] for a in top_ids]
        except KeyError as e:
            raise ValueError(f"{slab_id}/{site_id}: anchor {e} not in surface_atom_ids")
        if len(set(idx)) != len(idx):
            raise ValueError(f"{slab_id}/{site_id}: anchors not distinct: {idx}")
        shifts, bond_length = _derive_pair_shifts(
            idx, surface_frac, cell, edge_keys, slab_id, site_id
        )
        longest_anchor_bond = max(longest_anchor_bond, bond_length)

        e = _load_energy(slab_dir, adsorbate, site_id, energy_key)
        if drop_nonfinite_labels and not _is_finite_number(e):
            continue
        # Keep fixed shapes for mixed-site batches and existing readout widths.
        # Padding uses a valid node index, but never contributes to pooling.
        anchor_masks.append([True] * len(idx) + [False] * (3 - len(idx)))
        anchors.append(idx + [idx[0]] * (3 - len(idx)))
        pair_shifts.append(shifts)
        energies.append(float(e) if _is_finite_number(e) else float("nan"))
        kept_site_ids.append(site_id)

    meta = {
        "energy_reference": str(z["energy_reference"]),
        "fermi_energy_Ha": float(z["fermi_energy_Ha"]),
        "qc_status": str(z["qc_status"]),
        "max_hermitian_error_eV": float(z["max_hermitian_error_eV"]),
        "n_dropped_sites": len(sites) - len(kept_site_ids),
        # QC: a genuine fcc hollow has three mutual nearest neighbours (~2.7 A
        # here), so a large value flags site metadata that is not a compact
        # triangle. Reported, not enforced -- the graph is still well defined.
        "max_anchor_bond_A": longest_anchor_bond,
    }
    return SlabRecord(
        slab_id=slab_id,
        node_h=node_h,
        edge_index=edge_index,
        edge_shift=edge_shift,
        edge_h=edge_h,
        surface_atom_ids=surface_ids,
        site_anchor_index=np.asarray(anchors, dtype=np.int64).reshape(-1, 3),
        site_pair_shift=np.asarray(pair_shifts, dtype=np.int64).reshape(-1, 3, 3),
        energy=np.asarray(energies, dtype=np.float64).reshape(-1),
        cell=cell,
        fractional_positions=surface_frac,
        site_ids=kept_site_ids,
        meta=meta,
        site_anchor_mask=np.asarray(anchor_masks, dtype=bool).reshape(-1, 3),
    )


def discover_slabs(root: str | Path, require_site_metadata: bool = True) -> list[Path]:
    """List slab directories under root that have the required files."""
    root = Path(root)
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if not (d / "openmx_slab" / "hamiltonian_d_surface.npz").exists():
            continue
        if require_site_metadata and not (d / "metadata" / "fcc_sites.jsonl").exists():
            continue
        out.append(d)
    return out
