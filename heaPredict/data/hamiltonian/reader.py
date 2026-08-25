"""Read one slab's preprocessed OpenMX output + site metadata + labels.

The npz produced upstream already contains energy-aligned graph tensors:
    node_h_aligned  [N, 2, 5, 5]   onsite (i,i,R=0) blocks, spin dim = up/down
    edge_index      [2, E]         directed graph edges (unit-cell node indices)
    edge_shift      [E, 3]         integer cell translation R per edge
    edge_h_aligned  [E, 2, 5, 5]   H_ij(R), spin dim = up/down
    positions       [N_full, 3]    all-atom coords (surface subset via indices)
    surface_atom_ids[N]            atom_id strings, index-aligned with node_h
    ...plus metadata scalars (units, orbital order, fermi energy, qc_status).

Site anchors: fcc_sites.jsonl gives each site's `top_atom_ids` (3 atom_id
strings), which map directly into surface_atom_ids -> node index in [0, N).
Labels: adsorbates/N/site_XXXX/adsorption_energy.json -> adsorption_energy_eV.
Non-finite / null energies are dropped (documented in MODEL_DESIGN.md 9.1).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ORBITAL_ORDER = ("dxy", "dyz", "dz2", "dxz", "dx2-y2")


@dataclass
class SlabRecord:
    slab_id: str
    node_h: np.ndarray            # [N, 2, 5, 5] up/down
    edge_index: np.ndarray        # [2, E]
    edge_shift: np.ndarray        # [E, 3]
    edge_h: np.ndarray            # [E, 2, 5, 5] up/down
    surface_atom_ids: list[str]   # node IDs, index-aligned with node_h
    site_anchor_index: np.ndarray  # [M, 3] node indices in [0, N)
    energy: np.ndarray            # [M] finite eV labels
    site_ids: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return self.node_h.shape[0]

    @property
    def n_sites(self) -> int:
        return self.site_anchor_index.shape[0]


def _is_finite_number(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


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
    anchors, energies, kept_site_ids = [], [], []
    for s in sites:
        site_id = s["site_id"]
        top_ids = s["top_atom_ids"]
        if len(top_ids) != 3:
            raise ValueError(f"{slab_id}/{site_id}: expected 3 anchors, got {len(top_ids)}")
        try:
            idx = [id_to_node[a] for a in top_ids]
        except KeyError as e:
            raise ValueError(f"{slab_id}/{site_id}: anchor {e} not in surface_atom_ids")
        if len(set(idx)) != 3:
            raise ValueError(f"{slab_id}/{site_id}: anchors not distinct: {idx}")

        e = _load_energy(slab_dir, adsorbate, site_id, energy_key)
        if drop_nonfinite_labels and not _is_finite_number(e):
            continue
        anchors.append(idx)
        energies.append(float(e) if _is_finite_number(e) else float("nan"))
        kept_site_ids.append(site_id)

    meta = {
        "energy_reference": str(z["energy_reference"]),
        "fermi_energy_Ha": float(z["fermi_energy_Ha"]),
        "qc_status": str(z["qc_status"]),
        "max_hermitian_error_eV": float(z["max_hermitian_error_eV"]),
        "n_dropped_sites": len(sites) - len(kept_site_ids),
    }
    return SlabRecord(
        slab_id=slab_id,
        node_h=node_h,
        edge_index=edge_index,
        edge_shift=edge_shift,
        edge_h=edge_h,
        surface_atom_ids=surface_ids,
        site_anchor_index=np.asarray(anchors, dtype=np.int64).reshape(-1, 3),
        energy=np.asarray(energies, dtype=np.float64).reshape(-1),
        site_ids=kept_site_ids,
        meta=meta,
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
