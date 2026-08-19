"""Small CIF reader for the P1 structures shipped with this project.

Only cell parameters, element symbols and fractional atom coordinates are
needed. Keeping this parser local avoids adding ASE/pymatgen solely for the
coordinate baseline.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import shlex

import numpy as np


@dataclass(frozen=True)
class CifStructure:
    cell: np.ndarray
    symbols: list[str]
    fractional_positions: np.ndarray
    positions: np.ndarray


def _number(value: str) -> float:
    """Parse a CIF number, ignoring an optional uncertainty suffix."""
    return float(value.split("(", 1)[0])


def _cell_from_parameters(values: dict[str, float]) -> np.ndarray:
    a, b, c = (values[f"_cell_length_{axis}"] for axis in "abc")
    alpha = math.radians(values["_cell_angle_alpha"])
    beta = math.radians(values["_cell_angle_beta"])
    gamma = math.radians(values["_cell_angle_gamma"])
    sin_gamma = math.sin(gamma)
    if abs(sin_gamma) < 1e-12:
        raise ValueError("invalid CIF cell: sin(gamma) is zero")

    cell = np.zeros((3, 3), dtype=np.float64)
    cell[0] = (a, 0.0, 0.0)
    cell[1] = (b * math.cos(gamma), b * sin_gamma, 0.0)
    cx = c * math.cos(beta)
    cy = c * (math.cos(alpha) - math.cos(beta) * math.cos(gamma)) / sin_gamma
    cz2 = c * c - cx * cx - cy * cy
    cell[2] = (cx, cy, math.sqrt(max(cz2, 0.0)))
    return cell


def read_cif(path: str | Path) -> CifStructure:
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()

    cell_values: dict[str, float] = {}
    required_cell = {
        "_cell_length_a", "_cell_length_b", "_cell_length_c",
        "_cell_angle_alpha", "_cell_angle_beta", "_cell_angle_gamma",
    }
    for raw in lines:
        parts = shlex.split(raw, comments=True)
        if len(parts) >= 2 and parts[0] in required_cell:
            cell_values[parts[0]] = _number(parts[1])
    missing = required_cell - set(cell_values)
    if missing:
        raise ValueError(f"{path}: missing CIF cell fields {sorted(missing)}")

    atom_headers: list[str] | None = None
    atom_rows: list[list[str]] = []
    i = 0
    while i < len(lines):
        if lines[i].strip().lower() != "loop_":
            i += 1
            continue
        i += 1
        headers: list[str] = []
        while i < len(lines) and lines[i].strip().startswith("_"):
            headers.append(lines[i].strip().split()[0])
            i += 1
        if "_atom_site_fract_x" not in headers:
            continue
        atom_headers = headers
        while i < len(lines):
            stripped = lines[i].strip()
            if not stripped or stripped.lower() == "loop_" or stripped.startswith("_"):
                break
            row = shlex.split(stripped, comments=True)
            if row:
                atom_rows.append(row)
            i += 1
        break

    if atom_headers is None or not atom_rows:
        raise ValueError(f"{path}: atom-site fractional-coordinate loop not found")
    symbol_key = (
        "_atom_site_type_symbol"
        if "_atom_site_type_symbol" in atom_headers
        else "_atom_site_label"
    )
    required_atom = {symbol_key, "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z"}
    missing = required_atom - set(atom_headers)
    if missing:
        raise ValueError(f"{path}: missing CIF atom fields {sorted(missing)}")
    if any(len(row) < len(atom_headers) for row in atom_rows):
        raise ValueError(f"{path}: malformed atom row")

    column = {name: atom_headers.index(name) for name in required_atom}
    symbols = [row[column[symbol_key]] for row in atom_rows]
    frac = np.asarray(
        [[_number(row[column[f"_atom_site_fract_{axis}"]]) for axis in "xyz"] for row in atom_rows],
        dtype=np.float64,
    )
    cell = _cell_from_parameters(cell_values)
    return CifStructure(cell, symbols, frac, frac @ cell)

