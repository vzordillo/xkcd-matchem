# Copyright 2026 xkcd-matchem contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Validation and lineage helpers for persistent AtomsData site identities."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
import math
from typing import Any

import numpy as np

from xkcd_matchem.core import exceptions
from xkcd_matchem.core import geometry
from xkcd_matchem.data import elements


def parse_site_ids_array(raw: Any, n_atoms: int) -> np.ndarray:
    """Validates a 1D non-negative unique ``int64`` site-ID array."""
    try:
        arr = np.asarray(raw)
    except (TypeError, ValueError) as exc:
        raise exceptions.StructureError(
            "site_ids could not be converted to an integer array."
        ) from exc
    if arr.dtype == np.bool_:
        raise exceptions.StructureError(
            "site_ids must contain non-negative integers, not booleans."
        )
    if n_atoms == 0 and arr.size == 0:
        return np.zeros((0,), dtype=np.int64)
    if arr.shape != (n_atoms,):
        raise exceptions.StructureError(
            f"Expected site_ids shape ({n_atoms},), got {arr.shape}."
        )
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)) or not np.all(np.floor(arr) == arr):
            raise exceptions.StructureError(
                "site_ids must contain exact integer values."
            )
    elif not np.issubdtype(arr.dtype, np.integer):
        raise exceptions.StructureError(
            f"site_ids must have integer dtype, got {arr.dtype}."
        )
    sids = np.asarray(arr, dtype=np.int64)
    if sids.size and bool(np.any(sids < 0)):
        raise exceptions.StructureError(
            "site_ids must contain non-negative integers (>= 0)."
        )
    if len(np.unique(sids)) != n_atoms:
        raise exceptions.StructureError(
            "site_ids must contain unique site identifiers."
        )
    return sids


def normalize_site_ids(
    site_ids: np.ndarray | None,
    metadata: dict[str, Any],
    n_atoms: int,
) -> np.ndarray:
    """Resolves and mirrors validated ``site_ids`` onto ``metadata``."""
    if site_ids is not None:
        resolved = parse_site_ids_array(site_ids, n_atoms)
    elif "site_ids" in metadata and metadata["site_ids"] is not None:
        raw_meta = metadata["site_ids"]
        if isinstance(raw_meta, (Sequence, np.ndarray)) and (
            len(raw_meta) == n_atoms
        ):
            resolved = parse_site_ids_array(raw_meta, n_atoms)
        else:
            resolved = np.arange(n_atoms, dtype=np.int64)
    else:
        resolved = np.arange(n_atoms, dtype=np.int64)
    metadata["site_ids"] = resolved.tolist()
    return resolved


def normalize_selective_dynamics(
    selective_dynamics: np.ndarray | None,
    metadata: dict[str, Any],
    n_atoms: int,
) -> np.ndarray | None:
    """Resolves and validates optional ``(N, 3)`` boolean move masks."""
    cand: Any = selective_dynamics
    if cand is None and "selective_dynamics" in metadata:
        raw_meta = metadata["selective_dynamics"]
        if raw_meta is None:
            metadata.pop("selective_dynamics", None)
            return None
        meta_arr = np.asarray(raw_meta)
        if meta_arr.ndim >= 1 and meta_arr.shape[0] == n_atoms:
            cand = meta_arr
        else:
            metadata.pop("selective_dynamics", None)
            return None
    if cand is None:
        return None
    arr = np.asarray(cand)
    if n_atoms == 0 and arr.size == 0:
        arr_bool = np.zeros((0, 3), dtype=bool)
        metadata["selective_dynamics"] = []
        return arr_bool
    if arr.shape != (n_atoms, 3):
        raise exceptions.StructureError(
            f"Expected selective_dynamics shape ({n_atoms}, 3), got "
            f"{arr.shape}."
        )
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise exceptions.StructureError(
            "selective_dynamics contains NaN or infinite values."
        )
    if not (
        arr.dtype == np.bool_
        or np.issubdtype(arr.dtype, np.integer)
        or np.issubdtype(arr.dtype, np.floating)
    ):
        raise exceptions.StructureError(
            f"Unsupported selective_dynamics dtype: {arr.dtype}."
        )
    arr_bool = np.asarray(arr, dtype=bool)
    metadata["selective_dynamics"] = arr_bool.tolist()
    return arr_bool


def validate_site_species(
    raw_species: Sequence[Mapping[str, float]],
    n_atoms: int,
) -> tuple[list[dict[str, float]], list[str], np.ndarray]:
    """Validates co-occupied site species and computes majority symbols/occs."""
    if isinstance(raw_species, (str, bytes)) or len(raw_species) != n_atoms:
        raise exceptions.StructureError(
            f"Expected site_species of length {n_atoms}, got "
            f"{len(raw_species) if hasattr(raw_species, '__len__') else 'bad'}."
        )
    normalized: list[dict[str, float]] = []
    majority_symbols: list[str] = []
    total_occs = np.zeros(n_atoms, dtype=np.float64)
    for idx, entry in enumerate(raw_species):
        if not isinstance(entry, Mapping) or not entry:
            raise exceptions.StructureError(
                f"site_species[{idx}] must be a non-empty element->occupancy "
                "mapping."
            )
        merged: dict[str, float] = {}
        for raw_sym, raw_weight in entry.items():
            canon_sym = elements.get_element(str(raw_sym)).symbol
            weight = float(raw_weight)
            if not math.isfinite(weight) or weight <= 0.0:
                raise exceptions.StructureError(
                    f"Occupancy weight for {canon_sym!r} at site {idx} must "
                    f"be finite and > 0, got {raw_weight!r}."
                )
            merged[canon_sym] = merged.get(canon_sym, 0.0) + weight
        tot = float(sum(merged.values()))
        if tot > 1.0 + 1e-6:
            raise exceptions.StructureError(
                f"Total site occupancy at site {idx} exceeds 1.0 ({tot:.6f})."
            )
        ordered_items = sorted(
            merged.items(),
            key=lambda kv: (-round(kv[1], 12), kv[0]),
        )
        normalized.append(dict(ordered_items))
        majority_symbols.append(ordered_items[0][0])
        total_occs[idx] = min(tot, 1.0)
    return normalized, majority_symbols, total_occs


def coerce_cell_matrix(cell: Any) -> np.ndarray | None:
    """Coerces ``None``, ``(3, 3)``, ``(3,)``, or ``(6,)`` cell specs."""
    if cell is None:
        return None
    arr = np.asarray(cell, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise exceptions.StructureError(
            "Cell matrix contains NaN or infinite values."
        )
    mat: np.ndarray
    if arr.shape == (3, 3):
        mat = np.asarray(arr.copy(), dtype=np.float64)
    elif arr.shape == (3,):
        if np.any(arr <= 0.0):
            raise exceptions.StructureError(
                "Orthogonal cell lengths must be strictly positive."
            )
        mat = np.asarray(np.diag(arr), dtype=np.float64)
    elif arr.shape == (6,):
        mat = geometry.cell_vectors_from_parameters(
            float(arr[0]),
            float(arr[1]),
            float(arr[2]),
            float(arr[3]),
            float(arr[4]),
            float(arr[5]),
        )
    else:
        raise exceptions.StructureError(
            f"Expected cell shape (3, 3), (3,), or (6,), got {arr.shape}."
        )
    if abs(float(np.linalg.det(mat))) < 1e-12:
        raise exceptions.StructureError(
            "Unit cell matrix is singular (zero volume)."
        )
    return mat


def remap_supercell_bonds(
    bonds: Sequence[Any],
    grid_ijk: np.ndarray,
    n_base: int,
    rep: tuple[int, int, int],
    bond_cls: Any,
) -> list[Any]:
    """Replicates and re-indexes periodic ``Bond`` records across supercells."""
    if not bonds:
        return []
    na, nb, nc = rep
    n_cells = len(grid_ijk)
    base_offsets = np.arange(n_cells, dtype=np.int64) * n_base
    rep_vec = np.array([na, nb, nc], dtype=np.int64)
    new_bonds: list[Any] = []
    for bond in bonds:
        shifted_ijk = grid_ijk + np.array(bond.shift, dtype=np.int64)
        s_quo = np.floor_divide(shifted_ijk, rep_vec)
        rem = np.mod(shifted_ijk, rep_vec)
        dst_offsets = ((rem[:, 0] * nb + rem[:, 1]) * nc + rem[:, 2]) * n_base
        for cell_k in range(n_cells):
            sq = s_quo[cell_k]
            new_bonds.append(
                bond_cls(
                    i=int(base_offsets[cell_k]) + bond.i,
                    j=int(dst_offsets[cell_k]) + bond.j,
                    order=bond.order,
                    shift=(int(sq[0]), int(sq[1]), int(sq[2])),
                    stereo=bond.stereo,
                )
            )
    return new_bonds
