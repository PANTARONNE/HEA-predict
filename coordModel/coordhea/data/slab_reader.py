"""Read clean relaxed structures, surface metadata, anchors and labels.

This module deliberately never opens the Hamiltonian NPZ. Model inputs come
only from element identities and coordinates in the relaxed clean-slab CIF.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path

import numpy as np

from .cif_reader import read_cif


ELEMENTS = ("Co", "Cu", "Fe", "Ga", "Mo", "Ni", "Sn", "W", "Zn")


@dataclass
class CoordSlabRecord:
    slab_id: str
    elements: list[str]
    positions: np.ndarray
    fractional_positions: np.ndarray
    cell: np.ndarray
    site_anchor_index: np.ndarray
    energy: np.ndarray
    site_ids: list[str] = field(default_factory=list)
    atom_ids: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return len(self.elements)

    @property
    def n_sites(self) -> int:
        return self.site_anchor_index.shape[0]


def _jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def _load_energy(slab_dir: Path, adsorbate: str, site_id: str, key: str):
    path = slab_dir / "adsorbates" / adsorbate / site_id / "adsorption_energy.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle).get(key)


def _select_atoms(top_rows: list[dict], structure, n_surface_layers: int) -> tuple[list[int], list[str]]:
    if n_surface_layers < 1:
        raise ValueError(f"n_surface_layers must be >= 1, got {n_surface_layers}")
    top_indices = [int(row["relaxed_ase_index"]) for row in top_rows]
    if len(top_indices) != len(set(top_indices)):
        raise ValueError("top_atoms.jsonl contains duplicate relaxed_ase_index values")
    if any(index < 0 or index >= len(structure.symbols) for index in top_indices):
        raise ValueError("top_atoms.jsonl contains an out-of-range relaxed_ase_index")

    # The generated slabs contain 16 atoms per crystallographic layer. Keep
    # the metadata-defined top layer first so anchor indices remain stable;
    # optional lower layers follow in descending z order.
    target = len(top_indices) * n_surface_layers
    if target > len(structure.symbols):
        raise ValueError(
            f"requested {n_surface_layers} surface layers ({target} atoms), "
            f"but CIF contains only {len(structure.symbols)} atoms"
        )
    top_set = set(top_indices)
    remaining = [i for i in np.argsort(-structure.positions[:, 2]) if int(i) not in top_set]
    selected = top_indices + [int(i) for i in remaining[: target - len(top_indices)]]
    atom_ids = [row["atom_id"] for row in top_rows] + [f"cif_atom_{i}" for i in selected[len(top_rows):]]
    return selected, atom_ids


def read_slab(
    slab_dir: str | Path,
    adsorbate: str = "N",
    energy_key: str = "adsorption_energy_eV",
    drop_nonfinite_labels: bool = True,
    n_surface_layers: int = 1,
) -> CoordSlabRecord:
    slab_dir = Path(slab_dir)
    structure = read_cif(slab_dir / "structures" / "01_relaxed_slab.cif")
    top_rows = _jsonl(slab_dir / "metadata" / "top_atoms.jsonl")
    site_rows = _jsonl(slab_dir / "metadata" / "fcc_sites.jsonl")
    selected, atom_ids = _select_atoms(top_rows, structure, n_surface_layers)

    elements = [structure.symbols[i] for i in selected]
    unknown = sorted(set(elements) - set(ELEMENTS))
    if unknown:
        raise ValueError(f"{slab_dir.name}: unsupported elements {unknown}")
    for node, row in enumerate(top_rows):
        cif_symbol = elements[node]
        if cif_symbol != row["element"]:
            raise ValueError(
                f"{slab_dir.name}/{row['atom_id']}: element mismatch "
                f"CIF={cif_symbol}, metadata={row['element']}"
            )

    id_to_node = {atom_id: i for i, atom_id in enumerate(atom_ids)}
    anchors: list[list[int]] = []
    energies: list[float] = []
    site_ids: list[str] = []
    for site in site_rows:
        top_ids = site["top_atom_ids"]
        if len(top_ids) != 3 or len(set(top_ids)) != 3:
            raise ValueError(f"{slab_dir.name}/{site['site_id']}: invalid three-anchor definition")
        try:
            anchor = [id_to_node[atom_id] for atom_id in top_ids]
        except KeyError as exc:
            raise ValueError(
                f"{slab_dir.name}/{site['site_id']}: unknown top atom {exc}"
            ) from exc
        value = _load_energy(slab_dir, adsorbate, site["site_id"], energy_key)
        if drop_nonfinite_labels and not _is_finite_number(value):
            continue
        anchors.append(anchor)
        energies.append(float(value) if _is_finite_number(value) else float("nan"))
        site_ids.append(site["site_id"])

    return CoordSlabRecord(
        slab_id=slab_dir.name,
        elements=elements,
        positions=structure.positions[selected].copy(),
        fractional_positions=structure.fractional_positions[selected].copy(),
        cell=structure.cell.copy(),
        site_anchor_index=np.asarray(anchors, dtype=np.int64).reshape(-1, 3),
        energy=np.asarray(energies, dtype=np.float64),
        site_ids=site_ids,
        atom_ids=atom_ids,
        meta={
            "n_surface_layers": int(n_surface_layers),
            "n_top_atoms": len(top_rows),
            "n_dropped_sites": len(site_rows) - len(site_ids),
            "structure_source": "structures/01_relaxed_slab.cif",
        },
    )


def discover_slabs(
    root: str | Path,
    require_site_metadata: bool = True,
    require_hamiltonian: bool = False,
) -> list[Path]:
    root = Path(root)
    required = [
        Path("structures/01_relaxed_slab.cif"),
        Path("metadata/top_atoms.jsonl"),
    ]
    if require_site_metadata:
        required.append(Path("metadata/fcc_sites.jsonl"))
    if require_hamiltonian:
        required.append(Path("openmx_slab/hamiltonian_d_surface.npz"))
    return [
        directory
        for directory in sorted(path for path in root.iterdir() if path.is_dir())
        if all((directory / relative).exists() for relative in required)
    ]
