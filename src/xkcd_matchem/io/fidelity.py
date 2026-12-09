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
"""Structure export fidelity diagnostics, metadata-loss warnings, and saving."""

from __future__ import annotations

import collections
import dataclasses
import pathlib
from typing import Any
import warnings

import numpy as np

from xkcd_matchem.core import exceptions
from xkcd_matchem.core import structure
from xkcd_matchem.io import registry


__all__ = [
    "ExportFidelityReport",
    "ExportWarning",
    "assess_export_fidelity",
    "save_structure",
]


class ExportWarning(UserWarning):
    """Warning emitted when exporting a structure drops or reorders data."""


@dataclasses.dataclass(frozen=True)
class ExportFidelityReport:
    """Diagnostic summary of preserved, dropped, and reordered fields on export.

    Attributes:
      target_format: Normalized export format name (e.g. ``"cif"``,
        ``"poscar"``, ``"xyz"``, ``"extxyz"``).
      preserved_fields: Populated ``AtomsData`` fields retained by the export.
      dropped_fields: Populated ``AtomsData`` fields lost or altered on export.
      reordered_sites: True when the writer permutes site indices (e.g. VASP
        species grouping).
      site_permutation: Index tuple mapping new file order back to input site
        indices when ``reordered_sites`` is True, otherwise ``None``.
      has_unresolved_disorder: True when the structure has partial occupancies
        or co-occupied multi-element crystallographic sites.
      warnings: Human-readable descriptions of every fidelity limitation.
    """

    target_format: str
    preserved_fields: tuple[str, ...]
    dropped_fields: tuple[str, ...]
    reordered_sites: bool
    site_permutation: tuple[int, ...] | None
    has_unresolved_disorder: bool
    warnings: tuple[str, ...]


_SUPPORTED_EXPORT_FORMATS: frozenset[str] = frozenset(
    {"ase", "cif", "extxyz", "poscar", "pymatgen", "vasp", "xyz"}
)
_STRICT_ORDERED_FORMATS: frozenset[str] = frozenset(
    {"extxyz", "poscar", "vasp", "xyz"}
)


def get_site_ids(atoms: structure.AtomsData) -> np.ndarray | None:
    """Extracts persistent ``int64`` site IDs from ``AtomsData`` or metadata."""
    raw = getattr(atoms, "site_ids", None)
    if raw is None:
        raw = atoms.metadata.get("site_ids")
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=np.int64)
    if arr.shape != (len(atoms),):
        return None
    return arr


def get_selective_dynamics(atoms: structure.AtomsData) -> np.ndarray | None:
    """Extracts ``(N, 3)`` boolean ``selective_dynamics`` flags if populated."""
    raw = getattr(atoms, "selective_dynamics", None)
    if raw is None:
        raw = atoms.metadata.get("selective_dynamics")
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=bool)
    if arr.shape != (len(atoms), 3):
        return None
    return arr


def get_site_species(
    atoms: structure.AtomsData,
) -> list[dict[str, float]] | None:
    """Extracts per-site species occupancy maps from ``AtomsData`` if set."""
    prop = getattr(atoms, "site_species", None)
    raw = prop if prop is not None else atoms.metadata.get("site_species")
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != len(atoms):
        return None
    return [
        {str(sym): float(weight) for sym, weight in entry.items()}
        for entry in raw
    ]


def has_unresolved_disorder(atoms: structure.AtomsData) -> bool:
    """Returns True if ``atoms`` has partial occupancy or co-occupied sites."""
    if bool(getattr(atoms, "has_partial_occupancy", False)):
        return True
    if atoms.occupancies is not None:
        occ = np.asarray(atoms.occupancies, dtype=np.float64)
        if occ.size and bool(np.any(occ < 1.0 - 1e-6)):
            return True
    site_sp = get_site_species(atoms)
    if site_sp is not None:
        for sp_map in site_sp:
            if len(sp_map) > 1 or sum(sp_map.values()) < 1.0 - 1e-6:
                return True
    return False


def build_atoms_data(
    *,
    symbols: list[str],
    positions: np.ndarray,
    cell: np.ndarray | None = None,
    pbc: tuple[bool, bool, bool] = (False, False, False),
    charges: np.ndarray | None = None,
    velocities: np.ndarray | None = None,
    forces: np.ndarray | None = None,
    energies: dict[str, float] | None = None,
    atom_labels: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    occupancies: np.ndarray | None = None,
    magnetic_moments: np.ndarray | None = None,
    site_ids: np.ndarray | None = None,
    selective_dynamics: np.ndarray | None = None,
    site_species: list[dict[str, float]] | None = None,
) -> structure.AtomsData:
    """Constructs ``AtomsData`` compatibly across M2 lineage fields."""
    meta = dict(metadata) if metadata is not None else {}
    if site_ids is not None:
        sids_arr = np.asarray(site_ids, dtype=np.int64)
        meta["site_ids"] = sids_arr.tolist()
    else:
        sids_arr = None
    if selective_dynamics is not None:
        sel_arr = np.asarray(selective_dynamics, dtype=bool)
        meta["selective_dynamics"] = sel_arr.tolist()
    else:
        sel_arr = None
    if site_species is not None:
        meta["site_species"] = [dict(sp) for sp in site_species]

    field_names = {f.name for f in dataclasses.fields(structure.AtomsData)}
    extra_kwargs: dict[str, Any] = {}
    if sids_arr is not None and "site_ids" in field_names:
        extra_kwargs["site_ids"] = sids_arr
    if sel_arr is not None and "selective_dynamics" in field_names:
        extra_kwargs["selective_dynamics"] = sel_arr

    return structure.AtomsData(
        symbols=symbols,
        positions=positions,
        cell=cell,
        pbc=pbc,
        charges=charges,
        velocities=velocities,
        forces=forces,
        energies=dict(energies) if energies is not None else {},
        atom_labels=atom_labels,
        metadata=meta,
        occupancies=occupancies,
        magnetic_moments=magnetic_moments,
        **extra_kwargs,
    )


def poscar_species_permutation(symbols: list[str]) -> tuple[int, ...]:
    """Computes the VASP species-grouped site index permutation."""
    grouped: collections.OrderedDict[str, list[int]] = collections.OrderedDict()
    for idx, sym in enumerate(symbols):
        grouped.setdefault(sym, []).append(idx)
    return tuple(idx for indices in grouped.values() for idx in indices)


def _normalize_export_format(target_format: str) -> str:
    """Validates and normalizes an export format identifier."""
    norm = target_format.strip().lower().lstrip(".")
    if norm == "contcar":
        norm = "poscar"
    if norm not in _SUPPORTED_EXPORT_FORMATS:
        supported = ", ".join(sorted(_SUPPORTED_EXPORT_FORMATS))
        raise exceptions.UnsupportedFormatError(
            f"Unsupported export format {target_format!r}. "
            f"Supported: {supported}"
        )
    return norm


def _detect_export_format(path: pathlib.Path, fmt: str | None) -> str:
    """Resolves the export format from explicit ``fmt`` or ``path`` name."""
    if fmt is not None:
        return _normalize_export_format(fmt)
    suffix = path.suffix.lower()
    upper_name = path.name.upper()
    if suffix == ".cif":
        return "cif"
    if (
        suffix in (".poscar", ".contcar", ".vasp")
        or upper_name in ("POSCAR", "CONTCAR")
        or upper_name.startswith(("POSCAR", "CONTCAR"))
    ):
        return "poscar"
    if suffix == ".extxyz":
        return "extxyz"
    if suffix == ".xyz":
        return "xyz"
    raise exceptions.UnsupportedFormatError(
        f"Cannot auto-detect structure export format for path: {path}"
    )


def _enforce_export_guards(
    atoms: structure.AtomsData,
    norm_fmt: str,
    disorder: bool,
    *,
    allow_disorder: bool,
) -> list[str]:
    """Enforces schematic-mode and unresolved-disorder export safety guards."""
    notes: list[str] = []
    is_schematic = atoms.metadata.get("representation_mode") == "schematic"
    if is_schematic and norm_fmt in _STRICT_ORDERED_FORMATS:
        if not allow_disorder:
            raise exceptions.StructureError(
                f"Cannot export schematic defect structure "
                f"(representation_mode='schematic') to {norm_fmt!r} as "
                "physical DFT/MD coordinates. Rebuild with mode='atomistic' "
                "or pass allow_disorder=True to override."
            )
        notes.append(
            f"Schematic defect representation exported to {norm_fmt!r} with "
            "allow_disorder=True; coordinates are illustrative and non-physical"
            " for direct DFT/MD calculations."
        )
    elif is_schematic and norm_fmt == "cif":
        notes.append(
            "Schematic representation_mode metadata is not encoded in CIF."
        )

    if (
        disorder
        and norm_fmt in _STRICT_ORDERED_FORMATS
        and not allow_disorder
    ):
        raise exceptions.StructureError(
            f"Structure contains partial occupancies or co-occupied "
            f"site_species that {norm_fmt!r} cannot represent as explicit "
            "ordered atoms. Run realize_disordered_supercell(...) first, "
            "export to 'cif', or pass allow_disorder=True to collapse "
            "sites to majority species."
        )
    return notes


def _evaluate_field_fidelity(
    atoms: structure.AtomsData,
    norm_fmt: str,
    reordered: bool,
) -> tuple[list[str], list[str], list[str]]:
    """Classifies populated ``AtomsData`` fields into preserved vs dropped."""
    preserved: list[str] = ["symbols", "positions"]
    dropped: list[str] = []
    warn_msgs: list[str] = []
    is_vasp = norm_fmt in {"poscar", "vasp"}

    if atoms.metadata.get("representation_mode") == "schematic":
        dropped.append("representation_mode")

    if atoms.cell is not None:
        if norm_fmt == "xyz":
            dropped.append("cell")
            warn_msgs.append(
                "Unit cell matrix dropped in plain XYZ export "
                "(use .extxyz, .cif, or POSCAR)."
            )
        else:
            preserved.append("cell")
    elif is_vasp:
        warn_msgs.append("POSCAR export requires a non-None unit cell.")

    has_non_3d_pbc = atoms.cell is not None and atoms.pbc != (True, True, True)
    if norm_fmt in {"extxyz", "ase", "pymatgen"}:
        if atoms.cell is not None or any(atoms.pbc):
            preserved.append("pbc")
    elif norm_fmt == "xyz":
        if any(atoms.pbc):
            dropped.append("pbc")
            warn_msgs.append(
                f"Periodic boundary flags pbc={atoms.pbc} dropped in plain XYZ."
            )
    elif has_non_3d_pbc:
        dropped.append("pbc")
        warn_msgs.append(
            f"Partial/non-3D periodicity pbc={atoms.pbc} cannot be encoded in "
            f"{norm_fmt.upper()} (implicitly treated as 3D periodic)."
        )
    elif atoms.cell is not None:
        preserved.append("pbc")

    if atoms.bonds:
        dropped.append("bonds")
        warn_msgs.append(
            f"Explicit chemical bonds ({len(atoms.bonds)}) dropped in "
            f"{norm_fmt.upper()} export."
        )

    _check_optional_arrays(atoms, norm_fmt, preserved, dropped, warn_msgs)
    _check_disorder_and_lineage(
        atoms, norm_fmt, reordered, preserved, dropped, warn_msgs
    )
    return preserved, dropped, warn_msgs


def _check_optional_arrays(
    atoms: structure.AtomsData,
    norm_fmt: str,
    preserved: list[str],
    dropped: list[str],
    warn_msgs: list[str],
) -> None:
    """Checks charges, velocities, forces, energies, magmoms, and labels."""
    rich_array_fmts = {"extxyz", "ase", "pymatgen"}
    array_specs: tuple[tuple[str, bool, set[str], str], ...] = (
        (
            "charges",
            atoms.charges is not None,
            rich_array_fmts,
            "Atomic charges",
        ),
        (
            "velocities",
            atoms.velocities is not None,
            rich_array_fmts,
            "Atomic velocities",
        ),
        ("forces", atoms.forces is not None, rich_array_fmts, "Atomic forces"),
        (
            "energies",
            bool(atoms.energies),
            {"extxyz", "ase"},
            "Scalar energies",
        ),
        (
            "atom_labels",
            atoms.atom_labels is not None,
            {"cif", "extxyz", "ase", "pymatgen"},
            "Per-atom labels",
        ),
        (
            "magnetic_moments",
            atoms.magnetic_moments is not None,
            rich_array_fmts,
            "Magnetic moments",
        ),
        (
            "selective_dynamics",
            get_selective_dynamics(atoms) is not None,
            {"poscar", "vasp", "extxyz", "ase", "pymatgen"},
            "Selective dynamics constraints",
        ),
    )
    for field_name, is_present, supported_fmts, label in array_specs:
        if not is_present:
            continue
        if norm_fmt in supported_fmts:
            preserved.append(field_name)
        else:
            dropped.append(field_name)
            warn_msgs.append(f"{label} dropped in {norm_fmt.upper()} export.")


def _check_disorder_and_lineage(
    atoms: structure.AtomsData,
    norm_fmt: str,
    reordered: bool,
    preserved: list[str],
    dropped: list[str],
    warn_msgs: list[str],
) -> None:
    """Checks occupancies, co-occupied site_species, and persistent site_ids."""
    if atoms.occupancies is not None:
        occ = np.asarray(atoms.occupancies, dtype=np.float64)
        has_partial = occ.size > 0 and bool(np.any(np.abs(occ - 1.0) > 1e-6))
        if norm_fmt in {"cif", "extxyz", "ase", "pymatgen"}:
            preserved.append("occupancies")
        elif has_partial:
            dropped.append("occupancies")
            warn_msgs.append(
                f"Partial site occupancies dropped in {norm_fmt.upper()} "
                "(sites written with unit occupancy)."
            )

    site_sp = get_site_species(atoms)
    if site_sp is not None:
        has_coocc = any(len(sp) > 1 for sp in site_sp)
        has_vac = any(sum(sp.values()) < 1.0 - 1e-6 for sp in site_sp)
        if norm_fmt in {"cif", "ase", "pymatgen"}:
            preserved.append("site_species")
        elif has_coocc or (has_vac and norm_fmt in {"poscar", "vasp", "xyz"}):
            dropped.append("site_species")
            warn_msgs.append(
                f"Co-occupied site_species collapsed to majority element "
                f"symbols in {norm_fmt.upper()} export."
            )

    sids = get_site_ids(atoms)
    if sids is not None:
        is_sequential = np.array_equal(
            sids, np.arange(len(atoms), dtype=np.int64)
        )
        if norm_fmt in {"extxyz", "ase", "pymatgen"}:
            preserved.append("site_ids")
        elif not is_sequential or (reordered and len(atoms) > 0):
            dropped.append("site_ids")
            warn_msgs.append(
                f"Persistent site_ids lineage not preserved in "
                f"{norm_fmt.upper()} export."
            )


def assess_export_fidelity(
    atoms: structure.AtomsData,
    target_format: str,
    *,
    allow_disorder: bool = False,
) -> ExportFidelityReport:
    """Assesses field preservation, drops, reordering, and disorder blocks.

    Args:
      atoms: Structure to evaluate before export.
      target_format: Target format key (``"cif"``, ``"poscar"``/``"vasp"``,
        ``"xyz"``, ``"extxyz"``, ``"ase"``, or ``"pymatgen"``).
      allow_disorder: Permits collapsing co-occupied/partial-occupancy sites
        and schematic defect views into ordered export formats when True.

    Returns:
      Frozen ``ExportFidelityReport`` describing exact export fidelity.

    Raises:
      StructureError: If ``atoms`` is a schematic defect illustration or has
        unresolved partial occupancy/co-occupied disorder when exporting to an
        ordered DFT/MD format with ``allow_disorder=False``.
      UnsupportedFormatError: If ``target_format`` is unrecognized.
    """
    norm_fmt = _normalize_export_format(target_format)
    disorder = has_unresolved_disorder(atoms)
    guard_warnings = _enforce_export_guards(
        atoms, norm_fmt, disorder, allow_disorder=allow_disorder
    )

    reordered = False
    site_perm: tuple[int, ...] | None = None
    if norm_fmt in {"poscar", "vasp"}:
        perm = poscar_species_permutation(atoms.symbols)
        if perm != tuple(range(len(atoms))):
            reordered = True
            site_perm = perm

    preserved, dropped, field_warnings = _evaluate_field_fidelity(
        atoms, norm_fmt, reordered
    )
    all_warnings = list(guard_warnings)
    if reordered:
        all_warnings.append(
            "POSCAR groups sites by chemical species, permuting atom indices."
        )
    all_warnings.extend(field_warnings)

    return ExportFidelityReport(
        target_format=norm_fmt,
        preserved_fields=tuple(preserved),
        dropped_fields=tuple(dropped),
        reordered_sites=reordered,
        site_permutation=site_perm,
        has_unresolved_disorder=disorder,
        warnings=tuple(all_warnings),
    )


def save_structure(
    atoms: structure.AtomsData,
    path: str | pathlib.Path,
    *,
    fmt: str | None = None,
    allow_disorder: bool = False,
    warn_on_loss: bool = True,
) -> ExportFidelityReport:
    """Exports ``atoms`` to CIF, POSCAR, XYZ, or extXYZ with fidelity checks.

    Args:
      atoms: Atomic or crystal structure to save.
      path: Destination file path.
      fmt: Optional format override (``"cif"``, ``"poscar"``/``"vasp"``,
        ``"extxyz"``, or ``"xyz"``). Auto-detected from ``path`` when ``None``.
      allow_disorder: Allows lossy majority-species export of disordered or
        schematic structures to ordered formats when True.
      warn_on_loss: Emits ``ExportWarning`` when ``report.warnings`` is
        non-empty.

    Returns:
      ``ExportFidelityReport`` summarizing preserved and dropped data.
    """
    out = pathlib.Path(path)
    norm_fmt = _detect_export_format(out, fmt)
    if norm_fmt in {"ase", "pymatgen"}:
        raise exceptions.UnsupportedFormatError(
            f"Adapter target {norm_fmt!r} does not write directly to a file."
        )
    report = assess_export_fidelity(
        atoms, norm_fmt, allow_disorder=allow_disorder
    )
    if warn_on_loss and report.warnings:
        warnings.warn(
            "; ".join(report.warnings),
            ExportWarning,
            stacklevel=2,
        )

    if norm_fmt == "cif":
        cif_writer = registry.get_format("cif").writer
        if cif_writer is None:
            raise exceptions.UnsupportedFormatError("CIF writer unavailable.")
        cif_writer(atoms, out)
    elif norm_fmt in {"poscar", "vasp"}:
        vasp_writer = registry.get_format("vasp").writer
        if vasp_writer is None:
            raise exceptions.UnsupportedFormatError("VASP writer unavailable.")
        vasp_writer(
            atoms,
            out,
            allow_disorder=allow_disorder,
            warn_on_loss=False,
        )
    elif norm_fmt == "extxyz":
        xyz_writer = registry.get_format("xyz").writer
        if xyz_writer is None:
            raise exceptions.UnsupportedFormatError("XYZ writer unavailable.")
        xyz_writer(atoms, out, extended=True)
    elif norm_fmt == "xyz":
        xyz_writer = registry.get_format("xyz").writer
        if xyz_writer is None:
            raise exceptions.UnsupportedFormatError("XYZ writer unavailable.")
        xyz_writer(atoms, out, extended=False)
    return report
