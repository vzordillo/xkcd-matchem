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
"""Explicit opt-in ASE / MLIP structural relaxation wrapper."""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
import copy
import dataclasses
import importlib
import importlib.metadata
import math
from typing import Any

import numpy as np

from xkcd_matchem.core import builders
from xkcd_matchem.core import exceptions
from xkcd_matchem.core import structure


__all__ = [
    "RelaxationReport",
    "relax_structure",
]


@dataclasses.dataclass(frozen=True)
class RelaxationReport:
    """Provenance and convergence summary of an opt-in structural relaxation."""

    calculator_name: str
    calculator_version: str
    optimizer: str
    fmax: float
    max_steps: int
    steps_taken: int
    converged: bool
    relax_cell: bool
    fixed_site_ids: tuple[int, ...]
    initial_energy_ev: float
    final_energy_ev: float
    max_force_ev_a: float
    rmsd_a: float
    warnings: tuple[str, ...]


def _load_ase_modules(relax_cell: bool) -> tuple[Any, Any, Any, Any]:
    """Lazily loads ``ase`` modules or raises ``OptionalDependencyError``."""
    try:
        ase_mod = importlib.import_module("ase")
        ase_constraints = importlib.import_module("ase.constraints")
        ase_optimize = importlib.import_module("ase.optimize")
        ase_filters: Any = None
        if relax_cell:
            with contextlib.suppress(ImportError):
                ase_filters = importlib.import_module("ase.filters")
    except ImportError as exc:
        raise exceptions.OptionalDependencyError(
            "Structural relaxation requires 'ase'. Install via: "
            "pip install 'xkcd-matchem[ase]'"
        ) from exc
    return ase_mod, ase_constraints, ase_optimize, ase_filters


def _detect_calculator_version(calculator: Any, ase_mod: Any) -> str:
    """Extracts the calculator or host package semantic version string."""
    direct = getattr(calculator, "version", None)
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    top_pkg = type(calculator).__module__.split(".")[0]
    if top_pkg:
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            return str(importlib.metadata.version(top_pkg))
        with contextlib.suppress(ImportError):
            pkg_mod = importlib.import_module(top_pkg)
            ver = getattr(pkg_mod, "__version__", None)
            if isinstance(ver, str) and ver.strip():
                return ver.strip()
    return str(getattr(ase_mod, "__version__", "unknown"))


def _build_ase_constraints(
    atoms: structure.AtomsData,
    fix_site_ids: Sequence[int] | None,
    ase_constraints: Any,
) -> tuple[list[Any], tuple[int, ...], list[str]]:
    """Constructs ASE ``FixAtoms`` / axis constraints from IDs and dynamics."""
    sids = builders.get_site_ids(atoms)
    fixed_idx: set[int] = set()
    if fix_site_ids is not None:
        for sid in fix_site_ids:
            fixed_idx.add(builders.resolve_site_index(atoms, sid))

    constraints: list[Any] = []
    warn_msgs: list[str] = []
    sd_arr = builders.get_selective_dynamics(atoms)
    partial_count = 0
    if sd_arr is not None:
        for idx, row in enumerate(sd_arr):
            if idx in fixed_idx:
                continue
            n_free = int(np.count_nonzero(row))
            if n_free == 0:
                fixed_idx.add(idx)
            elif n_free == 1 and hasattr(ase_constraints, "FixedLine"):
                free_ax = int(np.flatnonzero(row)[0])
                vec = (
                    atoms.cell[free_ax]
                    if atoms.cell is not None
                    else np.eye(3, dtype=np.float64)[free_ax]
                )
                constraints.append(
                    ase_constraints.FixedLine(indices=[idx], direction=vec)
                )
                partial_count += 1
            elif n_free == 2 and hasattr(ase_constraints, "FixedPlane"):
                frozen_ax = int(np.flatnonzero(~row)[0])
                normal = (
                    np.linalg.inv(atoms.cell).T[frozen_ax]
                    if atoms.cell is not None
                    else np.eye(3, dtype=np.float64)[frozen_ax]
                )
                constraints.append(
                    ase_constraints.FixedPlane(indices=[idx], direction=normal)
                )
                partial_count += 1

    sorted_fixed = sorted(fixed_idx)
    if sorted_fixed:
        constraints.insert(0, ase_constraints.FixAtoms(indices=sorted_fixed))
    if partial_count > 0:
        warn_msgs.append(
            f"Applied {partial_count} directional selective_dynamics "
            "constraint(s) via ASE FixedLine/FixedPlane."
        )
    fixed_sids = tuple(int(sids[i]) for i in sorted_fixed)
    return constraints, fixed_sids, warn_msgs


def _to_ase_atoms(
    atoms: structure.AtomsData,
    ase_mod: Any,
    constraints: Sequence[Any],
) -> Any:
    """Converts ``AtomsData`` into an ``ase.Atoms`` object for optimization."""
    cell = (
        atoms.cell
        if atoms.cell is not None
        else np.zeros((3, 3), dtype=np.float64)
    )
    ase_atoms = ase_mod.Atoms(
        symbols=list(atoms.symbols),
        positions=np.array(atoms.positions, dtype=np.float64, copy=True),
        cell=cell,
        pbc=atoms.pbc,
    )
    if atoms.charges is not None:
        ase_atoms.set_initial_charges(atoms.charges.copy())
    if atoms.magnetic_moments is not None:
        ase_atoms.set_initial_magnetic_moments(atoms.magnetic_moments.copy())
    if constraints:
        ase_atoms.set_constraint(list(constraints))
    return ase_atoms


def _validate_relax_inputs(
    atoms: structure.AtomsData,
    calculator: Any,
    optimizer: str,
    fmax: float,
    steps: int,
    relax_cell: bool,
) -> str:
    """Validates relaxation hyperparameters and returns canonical optimizer."""
    if calculator is None:
        raise ValueError(
            "relax_structure requires an explicit non-None calculator; "
            "xkcd-matchem never silently selects an implicit force field."
        )
    if not math.isfinite(fmax) or fmax <= 0.0:
        raise ValueError("fmax must be a positive finite force threshold.")
    if isinstance(steps, bool) or int(steps) < 0:
        raise ValueError("steps must be a non-negative integer.")
    opt_key = optimizer.strip().upper()
    if opt_key not in ("BFGS", "LBFGS", "FIRE"):
        raise ValueError(
            f"Unsupported optimizer {optimizer!r}; choose 'BFGS', 'LBFGS', "
            "or 'FIRE'."
        )
    if builders.has_partial_occupancy(atoms):
        raise exceptions.StructureError(
            "Cannot relax a structure with unresolved partial occupancies; "
            "run realize_disordered_supercell() first."
        )
    if relax_cell and (atoms.cell is None or not any(atoms.pbc)):
        raise exceptions.StructureError(
            "relax_cell=True requires a periodic structure with a unit cell."
        )
    return opt_key


def _wrap_relax_target(
    ase_atoms: Any,
    relax_cell: bool,
    ase_filters: Any,
    ase_constraints: Any,
) -> Any:
    """Wraps ``ase_atoms`` in a cell filter when ``relax_cell=True``."""
    if not relax_cell:
        return ase_atoms
    filt_cls = (
        getattr(ase_filters, "FrechetCellFilter", None)
        or getattr(ase_filters, "ExpCellFilter", None)
        or getattr(ase_constraints, "ExpCellFilter", None)
    )
    if filt_cls is None:
        raise exceptions.StructureError(
            "Installed ASE version lacks FrechetCellFilter/ExpCellFilter."
        )
    return filt_cls(ase_atoms)


def relax_structure(
    atoms: structure.AtomsData,
    *,
    calculator: Any,
    optimizer: str = "BFGS",
    fmax: float = 0.05,
    steps: int = 200,
    fix_site_ids: Sequence[int] | None = None,
    relax_cell: bool = False,
) -> tuple[structure.AtomsData, RelaxationReport]:
    """Performs explicit opt-in geometry/cell relaxation with an ASE calculator.

    Args:
      atoms: Input ``AtomsData`` structure (must not have unresolved partial
        occupancies).
      calculator: Explicit non-``None`` ASE-compatible calculator instance
        (e.g. ``EMT()``, ``MACECalculator(...)``, ``CHGNetCalculator(...)``).
      optimizer: Optimizer class name (``"BFGS"``, ``"LBFGS"``, or ``"FIRE"``).
      fmax: Maximum residual force threshold in ``eV/A`` (``> 0``).
      steps: Maximum number of optimizer steps (``>= 0``).
      fix_site_ids: Optional canonical ``site_ids`` to freeze during relaxation.
      relax_cell: Optimizes unit-cell vectors alongside atomic positions via
        ``FrechetCellFilter`` / ``ExpCellFilter`` when ``True``.

    Returns:
      Tuple ``(relaxed_atoms, RelaxationReport)`` preserving ``site_ids`` and
      recording relaxed ``forces`` and ``energies["total"]``.
    """
    opt_key = _validate_relax_inputs(
        atoms, calculator, optimizer, fmax, steps, relax_cell
    )
    ase_mod, ase_constraints, ase_optimize, ase_filters = _load_ase_modules(
        relax_cell
    )
    constraints, fixed_sids, warn_msgs = _build_ase_constraints(
        atoms, fix_site_ids, ase_constraints
    )
    ase_atoms = _to_ase_atoms(atoms, ase_mod, constraints)
    ase_atoms.calc = calculator
    init_energy = float(ase_atoms.get_potential_energy())

    opt = getattr(ase_optimize, opt_key)(
        _wrap_relax_target(
            ase_atoms, relax_cell, ase_filters, ase_constraints
        ),
        logfile=None,
    )
    converged = bool(opt.run(fmax=float(fmax), steps=int(steps)))

    final_energy = float(ase_atoms.get_potential_energy())
    final_forces = np.asarray(
        ase_atoms.get_forces(apply_constraint=True), dtype=np.float64
    )
    final_pos = np.asarray(ase_atoms.get_positions(), dtype=np.float64)
    max_force = (
        float(np.max(np.linalg.norm(final_forces, axis=1)))
        if len(final_forces) > 0
        else 0.0
    )
    if max_force <= float(fmax):
        converged = True
    if not converged:
        warn_msgs.append(
            f"Relaxation did not converge in {int(steps)} step(s) "
            f"(max_force={max_force:.4f} eV/A > fmax={float(fmax):.4f} eV/A)."
        )

    report = RelaxationReport(
        calculator_name=type(calculator).__name__,
        calculator_version=_detect_calculator_version(calculator, ase_mod),
        optimizer=opt_key,
        fmax=float(fmax),
        max_steps=int(steps),
        steps_taken=int(getattr(opt, "nsteps", 0)),
        converged=converged,
        relax_cell=bool(relax_cell),
        fixed_site_ids=fixed_sids,
        initial_energy_ev=init_energy,
        final_energy_ev=final_energy,
        max_force_ev_a=max_force,
        rmsd_a=(
            float(
                np.sqrt(
                    np.mean(np.sum((final_pos - atoms.positions) ** 2, axis=1))
                )
            )
            if len(final_pos) > 0
            else 0.0
        ),
        warnings=tuple(warn_msgs),
    )

    meta = copy.deepcopy(atoms.metadata)
    meta["relaxation_report"] = dataclasses.asdict(report)
    relaxed = builders.clone_atoms(
        atoms,
        positions=final_pos,
        cell=(
            np.asarray(ase_atoms.get_cell().array, dtype=np.float64)
            if (atoms.cell is not None or relax_cell)
            else None
        ),
        bonds=[],
        forces=final_forces,
        energies={**atoms.energies, "total": final_energy},
        metadata=meta,
    )
    return relaxed, report
