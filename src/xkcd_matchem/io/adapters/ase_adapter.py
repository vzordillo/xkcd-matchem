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
"""Lazy adapter converting between ASE Atoms and xkcd-matchem AtomsData."""

from __future__ import annotations

import contextlib
import copy
import pathlib
from typing import Any

import numpy as np

from xkcd_matchem.core import exceptions
from xkcd_matchem.core import structure
from xkcd_matchem.io import fidelity


def _require_ase() -> tuple[Any, Any]:
    """Lazily imports ``ase`` and ``ase.io``."""
    try:
        import ase
        from ase import io as ase_io
    except ImportError as exc:
        raise exceptions.OptionalDependencyError(
            "ASE adapter requires 'ase'. Install via: "
            "pip install 'xkcd-matchem[ase]'"
        ) from exc
    return ase, ase_io


def _require_ase_write_modules() -> tuple[Any, Any, Any]:
    """Lazily imports ``ase``, single-point calculator, and constraints."""
    ase, _ = _require_ase()
    try:
        from ase import constraints as ase_constraints
        from ase.calculators import singlepoint as ase_singlepoint
    except ImportError as exc:
        raise exceptions.OptionalDependencyError(
            "ASE adapter requires 'ase'. Install via: "
            "pip install 'xkcd-matchem[ase]'"
        ) from exc
    return ase, ase_singlepoint, ase_constraints


def _extract_ase_selective_dynamics(
    ase_atoms: Any,
    arrays: dict[str, Any],
    n_atoms: int,
) -> np.ndarray | None:
    """Reconstructs ``(N, 3)`` selective dynamics from ASE constraints."""
    sel: np.ndarray | None = None
    for arr_key in ("selective_dynamics", "move_mask"):
        if arr_key in arrays:
            raw = np.asarray(arrays[arr_key], dtype=bool)
            if raw.shape == (n_atoms, 3):
                sel = raw.copy()
                break

    constraints = getattr(ase_atoms, "constraints", None) or ()
    for constraint in constraints:
        cls_name = constraint.__class__.__name__
        if (
            cls_name == "FixCartesian"
            and hasattr(constraint, "get_indices")
            and hasattr(constraint, "mask")
        ):
            if sel is None:
                sel = np.ones((n_atoms, 3), dtype=bool)
            idx_arr = np.asarray(constraint.get_indices(), dtype=np.int64)
            fix_mask = np.asarray(constraint.mask, dtype=bool)
            if idx_arr.size and fix_mask.shape == (3,):
                sel[idx_arr, :] &= ~fix_mask[None, :]
        elif hasattr(constraint, "get_indices") and cls_name != "FixCartesian":
            if sel is None:
                sel = np.ones((n_atoms, 3), dtype=bool)
            idx_arr = np.asarray(constraint.get_indices(), dtype=np.int64)
            if idx_arr.size:
                sel[idx_arr, :] = False
    return sel


def _extract_ase_calc_results(
    ase_atoms: Any,
    info: dict[str, Any],
) -> tuple[dict[str, float], np.ndarray | None]:
    """Extracts energies and forces from an attached ASE calculator."""
    energies: dict[str, float] = {}
    stored_energies = info.pop("xkcd_energies", None)
    if isinstance(stored_energies, dict):
        for key, val in stored_energies.items():
            with contextlib.suppress(TypeError, ValueError):
                energies[str(key)] = float(val)

    forces: np.ndarray | None = None
    if getattr(ase_atoms, "calc", None) is not None:
        with contextlib.suppress(Exception):
            energies["total"] = float(ase_atoms.get_potential_energy())
        with contextlib.suppress(Exception):
            try:
                forces = np.array(
                    ase_atoms.get_forces(apply_constraint=False),
                    dtype=np.float64,
                )
            except TypeError:
                forces = np.array(ase_atoms.get_forces(), dtype=np.float64)
    return energies, forces


def from_ase(ase_atoms: Any) -> structure.AtomsData:
    """Converts an ``ase.Atoms`` instance into ``AtomsData``."""
    symbols = list(ase_atoms.get_chemical_symbols())
    n_atoms = len(symbols)
    positions = np.array(ase_atoms.get_positions(), dtype=np.float64)
    pbc = tuple(bool(x) for x in ase_atoms.get_pbc())
    cell_arr = np.array(ase_atoms.get_cell().array, dtype=np.float64)
    has_cell = bool(np.any(np.abs(cell_arr) > 1e-8))

    arrays: dict[str, Any] = dict(getattr(ase_atoms, "arrays", None) or {})
    info: dict[str, Any] = copy.deepcopy(
        dict(getattr(ase_atoms, "info", None) or {})
    )

    charges: np.ndarray | None = None
    if "initial_charges" in arrays and hasattr(
        ase_atoms, "get_initial_charges"
    ):
        charges = np.array(ase_atoms.get_initial_charges(), dtype=np.float64)
    elif "charges" in arrays:
        charges = np.array(arrays["charges"], dtype=np.float64)

    magmoms: np.ndarray | None = None
    if "initial_magmoms" in arrays and hasattr(
        ase_atoms, "get_initial_magnetic_moments"
    ):
        magmoms = np.array(
            ase_atoms.get_initial_magnetic_moments(), dtype=np.float64
        )
    elif "magmoms" in arrays:
        magmoms = np.array(arrays["magmoms"], dtype=np.float64)

    velocities: np.ndarray | None = None
    if "momenta" in arrays and hasattr(ase_atoms, "get_velocities"):
        velocities = np.array(ase_atoms.get_velocities(), dtype=np.float64)
    elif "velocities" in arrays:
        velocities = np.array(arrays["velocities"], dtype=np.float64)

    occupancies: np.ndarray | None = None
    for occ_key in ("occupancy", "occupancies", "xkcd_occupancies"):
        if occ_key in arrays:
            occupancies = np.array(arrays[occ_key], dtype=np.float64)
            break

    site_ids: np.ndarray | None = None
    for sid_key in ("site_id", "site_ids"):
        if sid_key in arrays:
            site_ids = np.array(arrays[sid_key], dtype=np.int64)
            break

    atom_labels: list[str] | None = None
    for lbl_key in ("atom_labels", "labels"):
        if lbl_key in arrays:
            atom_labels = [str(item) for item in arrays[lbl_key]]
            break

    raw_sp = info.get("site_species")
    site_species: list[dict[str, float]] | None = None
    if isinstance(raw_sp, (list, tuple)) and len(raw_sp) == n_atoms:
        site_species = [
            {str(k): float(v) for k, v in sp_map.items()} for sp_map in raw_sp
        ]

    sel = _extract_ase_selective_dynamics(ase_atoms, arrays, n_atoms)
    energies, forces = _extract_ase_calc_results(ase_atoms, info)

    return fidelity.build_atoms_data(
        symbols=symbols,
        positions=positions,
        cell=cell_arr if has_cell else None,
        pbc=(pbc[0], pbc[1], pbc[2]),
        charges=charges,
        velocities=velocities,
        forces=forces,
        energies=energies,
        atom_labels=atom_labels,
        metadata=info,
        occupancies=occupancies,
        magnetic_moments=magmoms,
        site_ids=site_ids,
        selective_dynamics=sel,
        site_species=site_species,
    )


def _attach_ase_constraints(
    ase_atoms: Any,
    sel: np.ndarray,
    ase_constraints: Any,
) -> None:
    """Attaches ``FixAtoms`` and ``FixCartesian`` constraints from ``sel``."""
    ase_atoms.new_array("selective_dynamics", np.asarray(sel, dtype=bool))
    constraints_list: list[Any] = []
    fixed_all = [
        idx for idx, row in enumerate(sel) if not bool(np.any(row))
    ]
    if fixed_all:
        constraints_list.append(ase_constraints.FixAtoms(indices=fixed_all))
    for idx, row in enumerate(sel):
        if bool(np.any(row)) and not bool(np.all(row)):
            fix_mask = (~row).tolist()
            constraints_list.append(
                ase_constraints.FixCartesian(idx, mask=fix_mask)
            )
    if constraints_list:
        ase_atoms.set_constraint(constraints_list)


def to_ase(atoms: structure.AtomsData) -> Any:
    """Converts ``AtomsData`` into an ``ase.Atoms`` instance losslessly."""
    ase, ase_singlepoint, ase_constraints = _require_ase_write_modules()

    cell = (
        atoms.cell
        if atoms.cell is not None
        else np.zeros((3, 3), dtype=np.float64)
    )
    ase_atoms = ase.Atoms(
        symbols=atoms.symbols,
        positions=atoms.positions,
        cell=cell,
        pbc=atoms.pbc,
    )
    if atoms.charges is not None:
        ase_atoms.set_initial_charges(
            np.asarray(atoms.charges, dtype=np.float64)
        )
    if atoms.magnetic_moments is not None:
        ase_atoms.set_initial_magnetic_moments(
            np.asarray(atoms.magnetic_moments, dtype=np.float64)
        )
    if atoms.velocities is not None:
        ase_atoms.set_velocities(
            np.asarray(atoms.velocities, dtype=np.float64)
        )
    if atoms.occupancies is not None:
        ase_atoms.new_array(
            "occupancy", np.asarray(atoms.occupancies, dtype=np.float64)
        )
    sids = fidelity.get_site_ids(atoms)
    if sids is not None:
        ase_atoms.new_array("site_id", np.asarray(sids, dtype=np.int64))
    if atoms.atom_labels is not None:
        ase_atoms.new_array(
            "atom_labels", np.asarray(atoms.atom_labels, dtype=str)
        )

    info = copy.deepcopy(atoms.metadata)
    site_sp = fidelity.get_site_species(atoms)
    if site_sp is not None:
        info["site_species"] = copy.deepcopy(site_sp)
    if any(k != "total" for k in atoms.energies):
        info["xkcd_energies"] = dict(atoms.energies)
    ase_atoms.info.update(info)

    sel = fidelity.get_selective_dynamics(atoms)
    if sel is not None:
        _attach_ase_constraints(ase_atoms, sel, ase_constraints)

    calc_results: dict[str, Any] = {}
    if atoms.forces is not None:
        calc_results["forces"] = np.asarray(
            atoms.forces, dtype=np.float64
        ).copy()
    if "total" in atoms.energies:
        calc_results["energy"] = float(atoms.energies["total"])
    if calc_results:
        ase_atoms.calc = ase_singlepoint.SinglePointCalculator(
            ase_atoms, **calc_results
        )
    return ase_atoms


def read_via_ase(
    path: str | pathlib.Path,
    index: int | str = -1,
) -> structure.AtomsData:
    """Reads any ASE-supported file format using ``ase.io.read``."""
    _, ase_io = _require_ase()
    loaded = ase_io.read(str(path), index=index)
    return from_ase(loaded)
