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
"""Crystallographic supercell, slab, strain, doping, and disorder builders."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
import copy
import dataclasses
import math
import numbers
from typing import Any

import numpy as np

from xkcd_matchem.core import _slab_supercell
from xkcd_matchem.core import exceptions
from xkcd_matchem.core import structure
from xkcd_matchem.data import elements


__all__ = [
    "DisorderRealizationReport",
    "DopingReport",
    "SlabTermination",
    "apply_strain",
    "build_slab",
    "dope_sublattice",
    "enumerate_slab_terminations",
    "make_supercell",
    "realize_disordered_supercell",
    "set_cell",
    "substitute_sites",
    "transform_sites",
]

SlabTermination = _slab_supercell.SlabTermination
_UNSET: Any = object()


@dataclasses.dataclass(frozen=True)
class DopingReport:
    """Quantitative summary of a deterministic sublattice alloy doping step."""

    target_symbol: str
    dopant_symbol: str
    requested_fraction: float
    achieved_fraction: float
    substituted_count: int
    sublattice_size: int
    substituted_site_ids: tuple[int, ...]
    formula: str
    recommended_supercell_factor: int | None


@dataclasses.dataclass(frozen=True)
class DisorderRealizationReport:
    """Summary of collapsing fractional site disorder onto a supercell."""

    supercell_matrix: tuple[tuple[int, int, int], ...]
    supercell_factor: int
    initial_site_count: int
    final_atom_count: int
    removed_vacancy_count: int
    target_counts: dict[str, float]
    achieved_counts: dict[str, int]
    target_composition: dict[str, float]
    achieved_composition: dict[str, float]
    denominator_error: float
    formula: str
    notes: tuple[str, ...]


def get_site_ids(atoms: structure.AtomsData) -> np.ndarray:
    """Returns canonical ``int64`` ``site_ids`` for ``atoms``."""
    n_atoms = len(atoms)
    attr_val = getattr(atoms, "site_ids", None)
    if attr_val is not None:
        arr = np.asarray(attr_val, dtype=np.int64)
        if arr.shape == (n_atoms,):
            return np.array(arr, dtype=np.int64, copy=True)
    raw = atoms.metadata.get("site_ids")
    if raw is not None and len(raw) == n_atoms:
        return np.array(raw, dtype=np.int64, copy=True)
    return np.arange(n_atoms, dtype=np.int64)


def get_selective_dynamics(atoms: structure.AtomsData) -> np.ndarray | None:
    """Returns ``(N, 3)`` boolean ``selective_dynamics`` flags if present."""
    n_atoms = len(atoms)
    for src in (
        getattr(atoms, "selective_dynamics", None),
        atoms.metadata.get("selective_dynamics"),
    ):
        if src is not None and len(src) == n_atoms:
            arr = np.asarray(src, dtype=bool)
            if arr.shape == (n_atoms, 3):
                return np.array(arr, dtype=bool, copy=True)
    return None


def get_site_species(
    atoms: structure.AtomsData,
) -> list[dict[str, float]] | None:
    """Returns per-site co-occupied species dictionaries if present."""
    raw = getattr(atoms, "site_species", None) or atoms.metadata.get(
        "site_species"
    )
    if raw is None or len(raw) != len(atoms):
        return None
    return [
        {elements.get_element(s).symbol: float(w) for s, w in entry.items()}
        for entry in raw
    ]


def has_partial_occupancy(atoms: structure.AtomsData) -> bool:
    """Returns True when ``atoms`` has co-occupied or fractional sites."""
    prop = getattr(atoms, "has_partial_occupancy", None)
    if isinstance(prop, bool):
        return prop
    sp_list = get_site_species(atoms)
    if sp_list is not None and any(
        len(sp) > 1 or sum(sp.values()) < 1.0 - 1e-6 for sp in sp_list
    ):
        return True
    return bool(
        atoms.occupancies is not None
        and np.any(atoms.occupancies < 1.0 - 1e-6)
    )


def resolve_site_index(
    atoms: structure.AtomsData,
    identifier: int,
    *,
    by_index: bool = False,
) -> int:
    """Resolves a ``site_id`` (or positional index) into ``0..N-1``."""
    if isinstance(identifier, bool) or not isinstance(
        identifier, numbers.Integral
    ):
        raise exceptions.StructureError(
            f"Site identifier must be an integer, got {identifier!r}."
        )
    target, n_atoms = int(identifier), len(atoms)
    if by_index:
        if not 0 <= target < n_atoms:
            raise exceptions.StructureError(
                f"Atom index {target} out of range for {n_atoms} atoms."
            )
        return target
    matches = np.flatnonzero(get_site_ids(atoms) == target)
    if matches.size == 0:
        raise exceptions.StructureError(
            f"site_id {target} not found in structure."
        )
    return int(matches[0])


def _pick_array(
    override: Any,
    cur: np.ndarray | None,
    same_len: bool,
) -> np.ndarray | None:
    """Selects overridden per-atom array or clones ``cur`` if length matches."""
    if override is not _UNSET:
        return None if override is None else np.asarray(override)
    return (
        np.array(cur, copy=True)
        if (same_len and cur is not None)
        else None
    )


def _sync_lineage_metadata(
    atoms: structure.AtomsData,
    n_out: int,
    same_len: bool,
    meta: dict[str, Any],
    site_ids: Any,
    selective_dynamics: Any,
    site_species: Any,
) -> dict[str, Any]:
    """Synchronizes M2 lineage fields into ``meta`` and constructor kwargs."""
    if site_ids is _UNSET:
        sids = get_site_ids(atoms) if same_len else np.arange(n_out)
    elif site_ids is None:
        sids = np.arange(n_out, dtype=np.int64)
    else:
        sids = np.asarray(site_ids, dtype=np.int64)
    sids = np.asarray(sids, dtype=np.int64)
    if sids.shape != (n_out,):
        raise exceptions.StructureError(
            f"Expected site_ids ({n_out},), got {sids.shape}."
        )
    meta["site_ids"] = sids.tolist()

    sd_raw = (
        (get_selective_dynamics(atoms) if same_len else None)
        if selective_dynamics is _UNSET
        else selective_dynamics
    )
    sd_arr = None if sd_raw is None else np.asarray(sd_raw, dtype=bool)
    if sd_arr is not None:
        if sd_arr.shape != (n_out, 3):
            raise exceptions.StructureError(
                f"Expected selective_dynamics ({n_out}, 3), got {sd_arr.shape}."
            )
        meta["selective_dynamics"] = sd_arr.tolist()
    else:
        meta.pop("selective_dynamics", None)

    sp_raw = (
        (get_site_species(atoms) if same_len else None)
        if site_species is _UNSET
        else site_species
    )
    if sp_raw is not None:
        if len(sp_raw) != n_out:
            raise exceptions.StructureError("site_species length mismatch.")
        meta["site_species"] = [
            {elements.get_element(k).symbol: float(v) for k, v in sp.items()}
            for sp in sp_raw
        ]
    else:
        meta.pop("site_species", None)

    f_names = {f.name for f in dataclasses.fields(structure.AtomsData)}
    extra: dict[str, Any] = {}
    if "site_ids" in f_names:
        extra["site_ids"] = sids
    if "selective_dynamics" in f_names:
        extra["selective_dynamics"] = sd_arr
    return extra


def _clone_atoms(
    atoms: structure.AtomsData,
    *,
    symbols: list[str] | Any = _UNSET,
    positions: np.ndarray | Any = _UNSET,
    cell: np.ndarray | None | Any = _UNSET,
    pbc: tuple[bool, bool, bool] | Any = _UNSET,
    bonds: list[structure.Bond] | Any = _UNSET,
    charges: np.ndarray | None | Any = _UNSET,
    velocities: np.ndarray | None | Any = _UNSET,
    forces: np.ndarray | None | Any = _UNSET,
    energies: dict[str, float] | Any = _UNSET,
    atom_labels: list[str] | None | Any = _UNSET,
    metadata: dict[str, Any] | Any = _UNSET,
    occupancies: np.ndarray | None | Any = _UNSET,
    magnetic_moments: np.ndarray | None | Any = _UNSET,
    site_ids: np.ndarray | Sequence[int] | None | Any = _UNSET,
    selective_dynamics: np.ndarray | None | Any = _UNSET,
    site_species: Sequence[dict[str, float]] | None | Any = _UNSET,
) -> structure.AtomsData:
    """Clones ``AtomsData`` while syncing M2 lineage fields and metadata."""
    out_syms = list(atoms.symbols) if symbols is _UNSET else list(symbols)
    same_len = len(out_syms) == len(atoms)
    out_pos = (
        atoms.positions.copy()
        if positions is _UNSET
        else np.asarray(positions, dtype=np.float64)
    )
    out_cell = (
        (None if atoms.cell is None else atoms.cell.copy())
        if cell is _UNSET
        else (None if cell is None else np.asarray(cell, dtype=np.float64))
    )
    out_lbl = (
        (
            list(atoms.atom_labels)
            if (same_len and atoms.atom_labels is not None)
            else None
        )
        if atom_labels is _UNSET
        else (None if atom_labels is None else list(atom_labels))
    )
    meta = copy.deepcopy(atoms.metadata if metadata is _UNSET else metadata)
    out_occ = _pick_array(occupancies, atoms.occupancies, same_len)
    if out_occ is None:
        meta.pop("occupancies", None)
    extra = _sync_lineage_metadata(
        atoms,
        len(out_syms),
        same_len,
        meta,
        site_ids,
        selective_dynamics,
        site_species,
    )
    return structure.AtomsData(
        symbols=out_syms,
        positions=out_pos,
        cell=out_cell,
        pbc=atoms.pbc if pbc is _UNSET else pbc,
        bonds=(
            (list(atoms.bonds) if same_len else [])
            if bonds is _UNSET
            else list(bonds)
        ),
        charges=_pick_array(charges, atoms.charges, same_len),
        velocities=_pick_array(velocities, atoms.velocities, same_len),
        forces=_pick_array(forces, atoms.forces, same_len),
        energies=dict(atoms.energies if energies is _UNSET else energies),
        atom_labels=out_lbl,
        metadata=meta,
        occupancies=out_occ,
        magnetic_moments=_pick_array(
            magnetic_moments, atoms.magnetic_moments, same_len
        ),
        **extra,
    )


clone_atoms = _clone_atoms
UNSET = _UNSET


def subset_per_atom_fields(
    atoms: structure.AtomsData,
    indices: Sequence[int] | np.ndarray,
    *,
    rot_matrix: np.ndarray | None = None,
) -> dict[str, Any]:
    """Slices optional per-atom arrays with optional 3D vector rotation."""
    idx = np.asarray(indices, dtype=np.int64)
    vel = None if atoms.velocities is None else atoms.velocities[idx]
    frc = None if atoms.forces is None else atoms.forces[idx]
    mag = (
        None if atoms.magnetic_moments is None else atoms.magnetic_moments[idx]
    )
    if rot_matrix is not None:
        vel = None if vel is None else vel @ rot_matrix.T
        frc = None if frc is None else frc @ rot_matrix.T
        if mag is not None and mag.ndim == 2:
            mag = mag @ rot_matrix.T
    sd_cur, sp_cur = get_selective_dynamics(atoms), get_site_species(atoms)
    return {
        "charges": None if atoms.charges is None else atoms.charges[idx],
        "velocities": vel,
        "forces": frc,
        "occupancies": (
            None if atoms.occupancies is None else atoms.occupancies[idx]
        ),
        "magnetic_moments": mag,
        "atom_labels": (
            None
            if atoms.atom_labels is None
            else [atoms.atom_labels[int(i)] for i in idx]
        ),
        "selective_dynamics": None if sd_cur is None else sd_cur[idx],
        "site_species": (
            None if sp_cur is None else [dict(sp_cur[int(i)]) for i in idx]
        ),
    }


def set_cell(
    atoms: structure.AtomsData,
    cell: Any,
    *,
    scale_atoms: bool = True,
) -> structure.AtomsData:
    """Updates the unit cell, preserving fractional or Cartesian coordinates."""
    new_cell = _slab_supercell.coerce_cell_matrix(cell)
    if scale_atoms:
        if atoms.cell is None:
            raise exceptions.StructureError(
                "Cannot scale_atoms=True when the structure has no unit cell."
            )
        new_pos = atoms.fractional_positions() @ new_cell
        kept_bonds = list(atoms.bonds)
    else:
        new_pos = atoms.positions.copy()
        kept_bonds = [b for b in atoms.bonds if b.shift == (0, 0, 0)]
    return _clone_atoms(
        atoms, positions=new_pos, cell=new_cell, bonds=kept_bonds
    )


def make_supercell(
    atoms: structure.AtomsData,
    matrix: Any,
) -> structure.AtomsData:
    """Constructs a general ``3x3`` integer supercell ``C' = P @ C``."""
    if atoms.cell is None or abs(float(np.linalg.det(atoms.cell))) < 1e-12:
        raise exceptions.StructureError(
            "Supercell construction requires a non-singular unit cell."
        )
    p_mat = _slab_supercell.coerce_supercell_matrix(matrix)
    det_p = int(round(float(np.linalg.det(p_mat.astype(np.float64)))))
    cosets = _slab_supercell.enumerate_supercell_cosets(p_mat)
    n_base = len(atoms)
    parent_sids = get_site_ids(atoms)
    adj_p = _slab_supercell.integer_adjugate_3x3(p_mat)

    if n_base > 0:
        u_grid = (
            atoms.fractional_positions()[None, :, :]
            + cosets[:, None, :].astype(np.float64)
        ) @ (adj_p.astype(np.float64) / float(det_p))
        eps = min(1e-9, 0.01 / float(det_p))
        m_grid = np.zeros((det_p, n_base, 3), dtype=np.int64)
        for ax in range(3):
            pure_id = (
                p_mat[ax, ax] == 1
                and np.count_nonzero(p_mat[ax]) == 1
                and np.count_nonzero(p_mat[:, ax]) == 1
            )
            if atoms.pbc[ax] or not pure_id:
                m_grid[:, :, ax] = np.floor(u_grid[:, :, ax] + eps).astype(
                    np.int64
                )
        t_eff_grid = cosets[:, None, :] - (m_grid @ p_mat)
        new_pos = (
            atoms.positions[None, :, :]
            + (t_eff_grid.astype(np.float64) @ atoms.cell)
        ).reshape(det_p * n_base, 3)
        t_flat = t_eff_grid.reshape(det_p * n_base, 3)
        src_idx = np.tile(np.arange(n_base, dtype=np.int64), det_p)
    else:
        t_eff_grid = np.zeros((det_p, 0, 3), dtype=np.int64)
        new_pos = np.zeros((0, 3), dtype=np.float64)
        t_flat = np.zeros((0, 3), dtype=np.int64)
        src_idx = np.zeros(0, dtype=np.int64)

    new_bonds = _slab_supercell.propagate_supercell_bonds(
        atoms.bonds, n_base, det_p, p_mat, adj_p, t_eff_grid, cosets
    )
    meta = copy.deepcopy(atoms.metadata)
    meta["parent_site_ids"] = [int(parent_sids[int(i)]) for i in src_idx]
    meta["supercell_ijk"] = [
        (int(r[0]), int(r[1]), int(r[2])) for r in t_flat
    ]
    meta["supercell_matrix"] = [[int(v) for v in r] for r in p_mat.tolist()]
    return _clone_atoms(
        atoms,
        symbols=[atoms.symbols[int(i)] for i in src_idx],
        positions=new_pos,
        cell=p_mat.astype(np.float64) @ atoms.cell,
        pbc=atoms.pbc,
        bonds=new_bonds,
        energies={},
        metadata=meta,
        site_ids=np.arange(det_p * n_base, dtype=np.int64),
        **subset_per_atom_fields(atoms, src_idx),
    )


def _oriented_bulk(
    atoms: structure.AtomsData,
    hkl: tuple[int, int, int],
    *,
    orthogonalize: bool = False,
) -> tuple[structure.AtomsData, np.ndarray, np.ndarray, float]:
    """Builds the oriented bulk cell and surface basis for ``(hkl)``."""
    if atoms.cell is None or abs(float(np.linalg.det(atoms.cell))) < 1e-12:
        raise exceptions.StructureError(
            "Slab construction requires a non-singular 3D bulk unit cell."
        )
    p_mat = _slab_supercell.oriented_hkl_matrix(
        atoms.cell, hkl, orthogonalize=orthogonalize
    )
    oriented = make_supercell(atoms, p_mat)
    if oriented.cell is None:
        raise exceptions.StructureError("Oriented bulk cell is missing.")
    rot_frame = _slab_supercell.surface_rotation_frame(oriented.cell)
    rot_cell = oriented.cell @ rot_frame.T
    d_period = float(rot_cell[2, 2])
    if d_period <= 1e-8:
        raise exceptions.StructureError("Degenerate out-of-plane slab period.")
    return oriented, rot_frame, rot_cell, d_period


def enumerate_slab_terminations(
    atoms: structure.AtomsData,
    hkl: tuple[int, int, int],
    *,
    tol: float = 0.15,
) -> list[SlabTermination]:
    """Enumerates distinct ``(hkl)`` cleavage terminations within one period."""
    if tol <= 0.0 or not math.isfinite(tol):
        raise exceptions.StructureError("Layer clustering tol must be > 0.")
    oriented, _, _, d_period = _oriented_bulk(atoms, hkl)
    planes = _slab_supercell.cluster_oriented_layers(oriented, d_period, tol)
    return _slab_supercell.build_terminations_from_planes(
        oriented, hkl, planes, d_period, atoms.formula(reduce_formula=True)
    )


def _tile_slab_inplane(
    slab: structure.AtomsData,
    min_len: float,
    slab_meta: dict[str, Any],
) -> structure.AtomsData:
    """Replicates a slab laterally when ``min_inplane_length > 0``."""
    if min_len <= 0.0 or slab.cell is None:
        return slab
    len_a = max(float(np.linalg.norm(slab.cell[0])), 1e-9)
    len_b = max(float(np.linalg.norm(slab.cell[1])), 1e-9)
    rep_a = max(1, int(math.ceil(min_len / len_a)))
    rep_b = max(1, int(math.ceil(min_len / len_b)))
    if rep_a == 1 and rep_b == 1:
        return slab
    tiled = make_supercell(slab, (rep_a, rep_b, 1))
    tiled.metadata.update(slab_meta)
    return tiled


def _empty_slab(
    atoms: structure.AtomsData,
    rot_cell: np.ndarray,
    hkl_tup: tuple[int, int, int],
    n_layers: int,
    vacuum: float,
) -> structure.AtomsData:
    """Returns an empty 2D slab box when the input cell has zero atoms."""
    empty_cell = np.vstack(
        [
            [rot_cell[0, 0], 0.0, 0.0],
            [rot_cell[1, 0], rot_cell[1, 1], 0.0],
            [0.0, 0.0, max(vacuum, 1.0)],
        ]
    )
    meta = copy.deepcopy(atoms.metadata)
    meta.update(
        {
            "hkl": hkl_tup,
            "layers": n_layers,
            "vacuum": vacuum,
            "polar_surface_warning": False,
        }
    )
    return _clone_atoms(
        atoms,
        symbols=[],
        positions=np.zeros((0, 3), dtype=np.float64),
        cell=empty_cell,
        pbc=(True, True, False),
        bonds=[],
        metadata=meta,
        site_ids=np.zeros(0, dtype=np.int64),
    )


def build_slab(
    atoms: structure.AtomsData,
    hkl: tuple[int, int, int],
    layers: int = 4,
    vacuum: float = 12.0,
    *,
    shift: float = 0.0,
    min_inplane_length: float = 0.0,
    orthogonalize: bool = False,
    center: bool = True,
) -> structure.AtomsData:
    """Cleaves an ``(hkl)`` surface slab with vacuum and ``(T, T, F)`` PBC."""
    if isinstance(layers, bool) or int(layers) < 1:
        raise exceptions.StructureError("Slab layers count must be >= 1.")
    if vacuum < 0.0 or not math.isfinite(vacuum):
        raise exceptions.StructureError("Slab vacuum must be >= 0.0 Angstrom.")
    if not math.isfinite(shift) or not (
        math.isfinite(min_inplane_length) and min_inplane_length >= 0.0
    ):
        raise exceptions.StructureError("Invalid shift or min_inplane_length.")

    hkl_tup = (int(hkl[0]), int(hkl[1]), int(hkl[2]))
    oriented, rot_frame, rot_cell, d_period = _oriented_bulk(
        atoms, hkl_tup, orthogonalize=orthogonalize
    )
    planes = _slab_supercell.cluster_oriented_layers(oriented, d_period, 0.15)
    cut = float(shift) % 1.0
    if not planes:
        return _empty_slab(atoms, rot_cell, hkl_tup, int(layers), float(vacuum))

    pos_arr, slab_cell, src_idx, layer_ids = _slab_supercell.stack_slab_planes(
        oriented, rot_cell, planes, int(layers), cut, float(vacuum), center
    )
    per_atom = subset_per_atom_fields(oriented, src_idx, rot_matrix=rot_frame)
    slab_syms = [oriented.symbols[i] for i in src_idx]
    polar_warn = _slab_supercell.diagnose_slab_polarity(
        slab_syms,
        per_atom["charges"],
        pos_arr[:, 2],
        layer_ids,
        atoms.formula(reduce_formula=True),
    )
    or_parents = oriented.metadata.get(
        "parent_site_ids", get_site_ids(oriented).tolist()
    )
    slab_meta = {
        "hkl": hkl_tup,
        "layers": int(layers),
        "vacuum": float(vacuum),
        "polar_surface_warning": bool(polar_warn),
    }
    meta = copy.deepcopy(atoms.metadata)
    meta.pop("supercell_ijk", None)
    meta.pop("supercell_matrix", None)
    meta.update(
        {
            **slab_meta,
            "parent_site_ids": [int(or_parents[i]) for i in src_idx],
            "slab_shift": float(cut),
            "slab_layer_indices": layer_ids,
        }
    )
    slab = _clone_atoms(
        oriented,
        symbols=slab_syms,
        positions=pos_arr,
        cell=slab_cell,
        pbc=(True, True, False),
        bonds=[],
        energies={},
        metadata=meta,
        site_ids=np.arange(len(slab_syms), dtype=np.int64),
        **per_atom,
    )
    return _tile_slab_inplane(slab, float(min_inplane_length), slab_meta)


def apply_strain(
    atoms: structure.AtomsData,
    strain: Any,
    *,
    mode: str = "engineering",
) -> structure.AtomsData:
    """Applies a homogeneous 3D strain tensor to cell and fractional coords."""
    if atoms.cell is None:
        raise exceptions.StructureError("Cannot apply_strain without a cell.")
    eps = _slab_supercell.coerce_strain_tensor(strain)
    mode_key = mode.strip().lower()
    if mode_key == "engineering":
        def_grad = np.eye(3, dtype=np.float64) + eps
    elif mode_key == "lagrangian":
        right_cg = np.eye(3, dtype=np.float64) + (eps + eps.T)
        eigvals, eigvecs = np.linalg.eigh(right_cg)
        if float(np.min(eigvals)) <= 1e-12:
            raise exceptions.StructureError(
                "Lagrangian strain exceeds compression limit."
            )
        def_grad = (eigvecs * np.sqrt(eigvals)[None, :]) @ eigvecs.T
    else:
        raise exceptions.StructureError(
            f"Unknown strain mode {mode!r}; use 'engineering' or 'lagrangian'."
        )
    if float(np.linalg.det(def_grad)) <= 1e-12:
        raise exceptions.StructureError("Applied strain collapses cell volume.")
    strained = set_cell(atoms, atoms.cell @ def_grad.T, scale_atoms=True)
    strained.metadata["applied_strain_mode"] = mode_key
    return strained


def transform_sites(
    atoms: structure.AtomsData,
    *,
    site_ids: Sequence[int] | None = None,
    indices: Sequence[int] | None = None,
    translation: Sequence[float] | None = None,
    rotation_deg: float = 0.0,
    axis: Sequence[float] = (0.0, 0.0, 1.0),
    pivot: str | Sequence[float] = "com",
) -> structure.AtomsData:
    """Applies rigid rotation and/or Cartesian translation to selected sites."""
    if site_ids is not None and indices is not None:
        raise exceptions.StructureError(
            "Specify at most one of 'site_ids' or 'indices'."
        )
    n_atoms = len(atoms)
    if site_ids is not None:
        sel = np.array(
            sorted({resolve_site_index(atoms, s) for s in site_ids}),
            dtype=np.int64,
        )
    elif indices is not None:
        sel = np.array(
            sorted(
                {resolve_site_index(atoms, i, by_index=True) for i in indices}
            ),
            dtype=np.int64,
        )
    else:
        sel = np.arange(n_atoms, dtype=np.int64)

    new_pos = atoms.positions.copy()
    moved = False
    if not math.isfinite(rotation_deg):
        raise exceptions.StructureError("rotation_deg must be finite.")
    if abs(float(rotation_deg)) > 0.0:
        axis_arr = np.asarray(axis, dtype=np.float64)
        if axis_arr.shape != (3,):
            raise exceptions.StructureError("Axis must have shape (3,).")
        rot_mat = _slab_supercell.rodrigues_rotation(
            axis_arr, float(rotation_deg)
        )
        piv_vec = _slab_supercell.resolve_pivot_point(atoms, sel, pivot)
        if sel.size > 0:
            new_pos[sel] = piv_vec + (new_pos[sel] - piv_vec) @ rot_mat.T
            moved = True

    if translation is not None:
        t_arr = np.asarray(translation, dtype=np.float64)
        if t_arr.shape != (3,) or not np.all(np.isfinite(t_arr)):
            raise exceptions.StructureError("Translation must be finite (3,).")
        if sel.size > 0 and float(np.linalg.norm(t_arr)) > 0.0:
            new_pos[sel] = new_pos[sel] + t_arr
            moved = True

    kept_bonds = [] if (moved and 0 < sel.size < n_atoms) else list(atoms.bonds)
    return _clone_atoms(atoms, positions=new_pos, bonds=kept_bonds)


def _resolve_substitutions(
    atoms: structure.AtomsData,
    targets: Any,
    new_symbol: str | None,
    by_index: bool,
) -> list[tuple[int, str]]:
    """Resolves substitution targets into ``(atom_index, canonical_symbol)``."""
    edits: list[tuple[int, str]] = []
    if isinstance(targets, Mapping):
        if new_symbol is not None:
            raise exceptions.StructureError(
                "Do not pass 'new_symbol' when 'targets' is a mapping."
            )
        for key, val_sym in targets.items():
            canon_new = elements.get_element(val_sym).symbol
            if isinstance(key, str):
                canon_old = elements.get_element(key).symbol
                edits.extend(
                    (i, canon_new)
                    for i, sym in enumerate(atoms.symbols)
                    if sym == canon_old
                )
            else:
                idx = resolve_site_index(atoms, key, by_index=by_index)
                edits.append((idx, canon_new))
        return edits
    if new_symbol is None:
        raise exceptions.StructureError("'new_symbol' is required.")
    canon_new = elements.get_element(new_symbol).symbol
    if isinstance(targets, str):
        canon_old = elements.get_element(targets).symbol
        return [
            (i, canon_new)
            for i, sym in enumerate(atoms.symbols)
            if sym == canon_old
        ]
    if isinstance(targets, numbers.Integral) and not isinstance(targets, bool):
        items = [int(targets)]
    elif isinstance(targets, (Sequence, set, np.ndarray)):
        items = list(targets)
    else:
        raise exceptions.StructureError(f"Invalid targets: {targets!r}.")
    return [
        (resolve_site_index(atoms, item, by_index=by_index), canon_new)
        for item in items
    ]


def substitute_sites(
    atoms: structure.AtomsData,
    targets: Any,
    new_symbol: str | None = None,
    *,
    by_index: bool = False,
) -> structure.AtomsData:
    """Replaces species by ``site_ids``, indices, symbol, or mapping."""
    edits = _resolve_substitutions(atoms, targets, new_symbol, by_index)
    new_syms = list(atoms.symbols)
    sp_cur = get_site_species(atoms)
    occ_cur = None if atoms.occupancies is None else atoms.occupancies.copy()
    for idx, sym_new in edits:
        new_syms[idx] = sym_new
        if sp_cur is not None:
            sp_cur[idx] = {sym_new: 1.0}
        if occ_cur is not None:
            occ_cur[idx] = 1.0
    return _clone_atoms(
        atoms,
        symbols=new_syms,
        bonds=[],
        occupancies=occ_cur,
        site_species=sp_cur if sp_cur is not None else _UNSET,
    )


def dope_sublattice(
    atoms: structure.AtomsData,
    target_symbol: str,
    dopant_symbol: str,
    fraction: float,
    *,
    seed: int | None = 0,
) -> tuple[structure.AtomsData, DopingReport]:
    """Deterministically substitutes a seeded fraction of a sublattice."""
    target = elements.get_element(target_symbol).symbol
    dopant = elements.get_element(dopant_symbol).symbol
    if not math.isfinite(fraction) or not 0.0 <= float(fraction) <= 1.0:
        raise exceptions.StructureError("Doping fraction must be in [0, 1].")
    sub_idx = [i for i, sym in enumerate(atoms.symbols) if sym == target]
    if not sub_idx:
        raise exceptions.StructureError(f"Sublattice {target!r} not found.")
    n_sub = len(sub_idx)
    k_sub = int(min(n_sub, max(0, round(float(fraction) * n_sub))))
    rng = np.random.default_rng(seed)
    chosen: np.ndarray
    if k_sub == 0:
        chosen = np.zeros(0, dtype=np.int64)
    elif k_sub == n_sub:
        chosen = np.arange(n_sub, dtype=np.int64)
    else:
        chosen = np.sort(rng.choice(n_sub, size=k_sub, replace=False))

    sids = get_site_ids(atoms)
    chosen_sids = tuple(int(sids[sub_idx[int(p)]]) for p in chosen)
    doped = (
        substitute_sites(atoms, chosen_sids, dopant)
        if k_sub > 0
        else _clone_atoms(atoms, bonds=[])
    )
    achieved = float(k_sub) / float(n_sub)
    rec_mult: int | None = None
    if abs(achieved - float(fraction)) > 0.01:
        rec_mult = 128
        for mult in range(2, 129):
            cand = round(float(fraction) * mult * n_sub) / float(mult * n_sub)
            if abs(cand - float(fraction)) <= 0.01:
                rec_mult = mult
                break
    report = DopingReport(
        target_symbol=target,
        dopant_symbol=dopant,
        requested_fraction=float(fraction),
        achieved_fraction=achieved,
        substituted_count=k_sub,
        sublattice_size=n_sub,
        substituted_site_ids=chosen_sids,
        formula=doped.formula(),
        recommended_supercell_factor=rec_mult,
    )
    doped.metadata["doping_report"] = dataclasses.asdict(report)
    return doped, report


def _extract_site_distributions(
    expanded: structure.AtomsData,
) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Extracts per-site species weight maps and target supercell counts."""
    sp_exp, occ_exp = get_site_species(expanded), expanded.occupancies
    site_dists: list[dict[str, float]] = []
    target_counts: dict[str, float] = {}
    for idx, sym in enumerate(expanded.symbols):
        if sp_exp is not None:
            dist = {k: float(v) for k, v in sp_exp[idx].items() if v > 1e-12}
        elif occ_exp is not None:
            w_val = float(occ_exp[idx])
            dist = {sym: w_val} if w_val > 1e-12 else {}
        else:
            dist = {sym: 1.0}
        if sum(dist.values()) > 1.0 + 1e-5:
            raise exceptions.StructureError(f"Site {idx} occupancy > 1.0.")
        site_dists.append(dist)
        for sp_sym, w_val in dist.items():
            target_counts[sp_sym] = target_counts.get(sp_sym, 0.0) + w_val
    return site_dists, target_counts


def realize_disordered_supercell(
    atoms: structure.AtomsData,
    supercell: Any = (2, 2, 2),
    *,
    seed: int = 0,
) -> tuple[structure.AtomsData, DisorderRealizationReport]:
    """Expands a disordered crystal into a deterministic ordered supercell."""
    p_mat = _slab_supercell.coerce_supercell_matrix(supercell)
    det_p = int(round(float(np.linalg.det(p_mat.astype(np.float64)))))
    expanded = make_supercell(atoms, p_mat)
    n_init = len(expanded)
    site_dists, target_counts = _extract_site_distributions(expanded)
    assigned, denom_err, notes = _slab_supercell.assign_disordered_sublattices(
        site_dists, seed
    )

    keep = [i for i, sym in enumerate(assigned) if sym is not None]
    kept_syms = [str(assigned[i]) for i in keep]
    n_final = len(keep)
    per_atom = subset_per_atom_fields(expanded, keep)
    per_atom["occupancies"] = np.ones(n_final, dtype=np.float64)
    per_atom["site_species"] = None

    meta = copy.deepcopy(expanded.metadata)
    exp_sids = get_site_ids(expanded)
    meta["realized_from_site_ids"] = [int(exp_sids[i]) for i in keep]
    for key in ("parent_site_ids", "supercell_ijk"):
        if key in meta and len(meta[key]) == n_init:
            meta[key] = [meta[key][i] for i in keep]

    realized = _clone_atoms(
        expanded,
        symbols=kept_syms,
        positions=(
            expanded.positions[keep]
            if n_final > 0
            else np.zeros((0, 3), dtype=np.float64)
        ),
        bonds=[],
        metadata=meta,
        site_ids=np.arange(n_final, dtype=np.int64),
        **per_atom,
    )
    all_syms = sorted(set(target_counts) | set(kept_syms))
    ach_counts = {s: kept_syms.count(s) for s in all_syms}
    tot_t = sum(target_counts.values())
    report = DisorderRealizationReport(
        supercell_matrix=tuple(
            (int(r[0]), int(r[1]), int(r[2])) for r in p_mat.tolist()
        ),
        supercell_factor=det_p,
        initial_site_count=n_init,
        final_atom_count=n_final,
        removed_vacancy_count=n_init - n_final,
        target_counts={k: float(v) for k, v in sorted(target_counts.items())},
        achieved_counts=ach_counts,
        target_composition=(
            {s: float(v / tot_t) for s, v in sorted(target_counts.items())}
            if tot_t > 0.0
            else {}
        ),
        achieved_composition=(
            {s: float(c / n_final) for s, c in sorted(ach_counts.items())}
            if n_final > 0
            else {}
        ),
        denominator_error=float(denom_err),
        formula=realized.formula(),
        notes=tuple(notes or ["No fractional disorder present."]),
    )
    realized.metadata["disorder_realization"] = dataclasses.asdict(report)
    return realized, report
