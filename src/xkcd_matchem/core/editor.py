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
"""Deterministic structure editing session, undo/redo history, and codegen."""

from __future__ import annotations

import collections
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import json
from typing import Any

import numpy as np

from xkcd_matchem.core import _editor_codegen
from xkcd_matchem.core import builders
from xkcd_matchem.core import defects
from xkcd_matchem.core import exceptions
from xkcd_matchem.core import geometry
from xkcd_matchem.core import structure
from xkcd_matchem.core import symmetry
from xkcd_matchem.data import elements


SCHEMA_VERSION = "1.0"

__all__ = [
    "SCHEMA_VERSION",
    "EditOperation",
    "SessionDiffSummary",
    "StructureSession",
    "add_atom",
    "apply_edit_operation",
    "atoms_from_dict",
    "atoms_to_dict",
    "remove_sites",
    "set_positions",
    "set_selective_dynamics",
]

atoms_to_dict = _editor_codegen.atoms_to_dict
atoms_from_dict = _editor_codegen.atoms_from_dict


def _next_available_site_id(atoms: structure.AtomsData) -> int:
    """Returns ``max(site_ids) + 1`` or ``0`` when ``atoms`` is empty."""
    sids = builders.get_site_ids(atoms)
    return 0 if sids.size == 0 else int(np.max(sids)) + 1


def _append_optional_1d(
    existing: np.ndarray | None,
    n_old: int,
    new_val: float | None,
    default_fill: float,
) -> np.ndarray | None:
    """Appends one scalar entry to an optional ``(N,)`` array if active."""
    if existing is None and new_val is None:
        return None
    base = (
        np.full(n_old, default_fill, dtype=np.float64)
        if existing is None
        else existing.astype(np.float64, copy=True)
    )
    val = default_fill if new_val is None else float(new_val)
    return np.append(base, val)


def _append_magmom(
    existing: np.ndarray | None,
    n_old: int,
    new_mag: float | Sequence[float] | None,
) -> np.ndarray | None:
    """Appends a scalar or 3-vector magnetic moment preserving array rank."""
    if existing is None and new_mag is None:
        return None
    is_vec = (existing is not None and existing.ndim == 2) or isinstance(
        new_mag, (list, tuple, np.ndarray)
    )
    if not is_vec:
        scalar_val = 0.0 if new_mag is None else float(new_mag)  # type: ignore[arg-type]
        base = (
            np.zeros(n_old, dtype=np.float64)
            if existing is None
            else existing.astype(np.float64, copy=True)
        )
        return np.append(base, scalar_val)
    if existing is None:
        base_v = np.zeros((n_old, 3), dtype=np.float64)
    elif existing.ndim == 1:
        base_v = np.column_stack(
            [
                np.zeros(n_old, dtype=np.float64),
                np.zeros(n_old, dtype=np.float64),
                existing,
            ]
        )
    else:
        base_v = existing.astype(np.float64, copy=True)
    vec: np.ndarray
    if new_mag is None:
        vec = np.zeros(3, dtype=np.float64)
    elif isinstance(new_mag, (int, float)):
        vec = np.array([0.0, 0.0, float(new_mag)], dtype=np.float64)
    else:
        vec = np.asarray(new_mag, dtype=np.float64)
        if vec.shape != (3,):
            raise exceptions.StructureError(
                "Vector magnetic_moment must have length 3."
            )
    return np.vstack([base_v, vec[None, :]])


def add_atom(  # pylint: disable=too-many-arguments
    atoms: structure.AtomsData,
    symbol: str,
    position: Sequence[float] | np.ndarray,
    *,
    fractional: bool = False,
    site_id: int | None = None,
    charge: float | None = None,
    magnetic_moment: float | Sequence[float] | None = None,
    occupancy: float = 1.0,
    label: str | None = None,
    selective_dynamics: Sequence[bool] | None = None,
) -> structure.AtomsData:
    """Returns a new ``AtomsData`` with one appended atom and preserved IDs."""
    canon_sym = elements.get_element(symbol).symbol
    vec = np.asarray(position, dtype=np.float64)
    if vec.shape != (3,) or not np.all(np.isfinite(vec)):
        raise exceptions.StructureError(
            "Atom position must be a finite 3-element vector."
        )
    if fractional:
        if atoms.cell is None:
            raise exceptions.StructureError(
                "Cannot add atom in fractional coordinates without a cell."
            )
        cart_vec = vec @ atoms.cell
    else:
        cart_vec = vec
    old_sids = builders.get_site_ids(atoms)
    resolved_id = (
        _next_available_site_id(atoms) if site_id is None else int(site_id)
    )
    if resolved_id < 0 or resolved_id in set(old_sids.tolist()):
        raise exceptions.StructureError(
            f"site_id {resolved_id} is negative or already in use."
        )
    n_old = len(atoms)
    new_pos = (
        cart_vec[None, :]
        if n_old == 0
        else np.vstack([atoms.positions, cart_vec[None, :]])
    )
    new_occ = (
        None
        if (atoms.occupancies is None and abs(float(occupancy) - 1.0) < 1e-12)
        else _append_optional_1d(atoms.occupancies, n_old, occupancy, 1.0)
    )
    new_sd: np.ndarray | None = None
    if atoms.selective_dynamics is not None or selective_dynamics is not None:
        base_sd = (
            np.ones((n_old, 3), dtype=bool)
            if atoms.selective_dynamics is None
            else atoms.selective_dynamics.copy()
        )
        row_sd = (
            np.ones(3, dtype=bool)
            if selective_dynamics is None
            else np.asarray(selective_dynamics, dtype=bool)
        )
        if row_sd.shape != (3,):
            raise exceptions.StructureError(
                "selective_dynamics for add_atom must have 3 booleans."
            )
        new_sd = np.vstack([base_sd, row_sd[None, :]])
    new_labels: list[str] | None = None
    if atoms.atom_labels is not None or label is not None:
        base_lbl = (
            list(atoms.symbols)
            if atoms.atom_labels is None
            else list(atoms.atom_labels)
        )
        base_lbl.append(canon_sym if label is None else str(label))
        new_labels = base_lbl
    old_sp = atoms.site_species
    new_sp: list[dict[str, float]] | None = None
    if old_sp is not None:
        new_sp = [dict(sp) for sp in old_sp] + [{canon_sym: float(occupancy)}]
    return builders.clone_atoms(
        atoms,
        symbols=[*atoms.symbols, canon_sym],
        positions=new_pos,
        bonds=list(atoms.bonds),
        charges=_append_optional_1d(atoms.charges, n_old, charge, 0.0),
        velocities=(
            None
            if atoms.velocities is None
            else np.vstack([atoms.velocities, np.zeros((1, 3))])
        ),
        forces=(
            None
            if atoms.forces is None
            else np.vstack([atoms.forces, np.zeros((1, 3))])
        ),
        energies={},
        atom_labels=new_labels,
        occupancies=new_occ,
        magnetic_moments=_append_magmom(
            atoms.magnetic_moments, n_old, magnetic_moment
        ),
        site_ids=np.append(old_sids, resolved_id),
        selective_dynamics=new_sd,
        site_species=new_sp,
    )


def remove_sites(
    atoms: structure.AtomsData,
    targets: int | Sequence[int],
    *,
    by_index: bool = False,
) -> structure.AtomsData:
    """Removes one or more sites by ``site_id`` (or 0-based index)."""
    raw_list = (
        [targets]
        if isinstance(targets, (int, np.integer))
        and not isinstance(targets, bool)
        else list(targets)  # type: ignore[arg-type]
    )
    if not raw_list:
        raise exceptions.StructureError("remove_sites requires >= 1 target.")
    drop_indices = {
        builders.resolve_site_index(atoms, int(t), by_index=by_index)
        for t in raw_list
    }
    keep = [idx for idx in range(len(atoms)) if idx not in drop_indices]
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep)}
    remapped_bonds = [
        structure.Bond(
            i=old_to_new[b.i],
            j=old_to_new[b.j],
            order=b.order,
            shift=b.shift,
            stereo=b.stereo,
        )
        for b in atoms.bonds
        if b.i in old_to_new and b.j in old_to_new
    ]
    sub = builders.subset_per_atom_fields(atoms, keep)
    return builders.clone_atoms(
        atoms,
        symbols=[atoms.symbols[i] for i in keep],
        positions=atoms.positions[keep],
        bonds=remapped_bonds,
        energies={},
        **sub,
    )


def set_positions(
    atoms: structure.AtomsData,
    positions: Sequence[Sequence[float]] | np.ndarray,
    *,
    site_ids: Sequence[int] | None = None,
    indices: Sequence[int] | None = None,
    fractional: bool = False,
) -> structure.AtomsData:
    """Updates all or selected atomic coordinates (Cartesian or fractional)."""
    if site_ids is not None and indices is not None:
        raise exceptions.StructureError(
            "Pass at most one of 'site_ids' or 'indices' to set_positions."
        )
    arr = np.asarray(positions, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or not np.all(np.isfinite(arr)):
        raise exceptions.StructureError(
            "positions must be a finite array of shape (M, 3)."
        )
    if fractional:
        if atoms.cell is None:
            raise exceptions.StructureError(
                "Cannot set fractional positions without a unit cell."
            )
        cart_in = arr @ atoms.cell
    else:
        cart_in = arr
    new_pos = atoms.positions.copy()
    if site_ids is not None:
        sel = [
            builders.resolve_site_index(atoms, int(sid), by_index=False)
            for sid in site_ids
        ]
    elif indices is not None:
        sel = [
            builders.resolve_site_index(atoms, int(idx), by_index=True)
            for idx in indices
        ]
    else:
        if len(cart_in) != len(atoms):
            raise exceptions.StructureError(
                f"Expected ({len(atoms)}, 3) positions, got {cart_in.shape}."
            )
        sel = list(range(len(atoms)))
    if len(cart_in) != len(sel):
        raise exceptions.StructureError(
            f"Target selection has {len(sel)} sites, got {len(cart_in)} rows."
        )
    new_pos[sel] = cart_in
    return builders.clone_atoms(atoms, positions=new_pos, energies={})


def set_selective_dynamics(
    atoms: structure.AtomsData,
    mask: Sequence[bool] | Sequence[Sequence[bool]] | np.ndarray,
    *,
    site_ids: Sequence[int] | None = None,
    indices: Sequence[int] | None = None,
) -> structure.AtomsData:
    """Updates VASP/relaxation ``(Tx, Ty, Tz)`` selective-dynamics flags."""
    if site_ids is not None and indices is not None:
        raise exceptions.StructureError(
            "Pass at most one of 'site_ids' or 'indices' to "
            "set_selective_dynamics."
        )
    n_atoms = len(atoms)
    base_sd = (
        np.ones((n_atoms, 3), dtype=bool)
        if atoms.selective_dynamics is None
        else atoms.selective_dynamics.copy()
    )
    arr = np.asarray(mask, dtype=bool)
    if site_ids is not None:
        sel = [
            builders.resolve_site_index(atoms, int(sid), by_index=False)
            for sid in site_ids
        ]
    elif indices is not None:
        sel = [
            builders.resolve_site_index(atoms, int(idx), by_index=True)
            for idx in indices
        ]
    else:
        sel = list(range(n_atoms))
    if arr.shape == (3,) or (arr.ndim == 2 and arr.shape == (len(sel), 3)):
        if sel:
            base_sd[sel] = arr
    else:
        raise exceptions.StructureError(
            f"Selective dynamics mask shape {arr.shape} incompatible with "
            f"{len(sel)} selected sites."
        )
    return builders.clone_atoms(
        atoms,
        selective_dynamics=base_sd,
        bonds=list(atoms.bonds),
    )


@dataclasses.dataclass(frozen=True)
class EditOperation:
    """Immutable, JSON-serializable record of one structure editing command.

    Attributes:
      op: Canonical operation identifier (e.g. ``"make_supercell"``).
      params: JSON-compatible dictionary of resolved operation parameters.
      summary: Human-readable one-line summary for undo/redo logs.
    """

    op: str
    params: dict[str, Any]
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serializes the edit operation into a JSON-compatible dictionary."""
        return {
            "op": self.op,
            "params": _editor_codegen.to_json_safe(self.params),
            "summary": self.summary,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> EditOperation:
        """Reconstructs an ``EditOperation`` from ``to_dict()`` output."""
        if "op" not in payload or "params" not in payload:
            raise exceptions.StructureError(
                "Serialized EditOperation requires 'op' and 'params'."
            )
        return cls(
            op=str(payload["op"]),
            params=dict(_editor_codegen.to_json_safe(payload["params"])),
            summary=str(payload.get("summary", "")),
        )


@dataclasses.dataclass(frozen=True)
class SessionDiffSummary:
    """Pristine-vs-current comparison summary for ``StructureSession``."""

    pristine_formula: str
    current_formula: str
    delta_formula: str
    pristine_atom_count: int
    current_atom_count: int
    delta_atom_count: int
    pristine_volume: float
    current_volume: float
    delta_volume: float
    stoichiometry_delta: dict[str, int]
    added_site_ids: tuple[int, ...]
    removed_site_ids: tuple[int, ...]
    modified_site_ids: tuple[int, ...]
    operation_count: int

    def to_dict(self) -> dict[str, Any]:
        """Converts the diff summary into a JSON-serializable dictionary."""
        return _editor_codegen.to_json_safe(dataclasses.asdict(self))  # type: ignore[no-any-return]

    def __getitem__(self, key: str) -> Any:
        """Supports dictionary-style lookup alongside attribute access."""
        return self.to_dict()[key]


def _op_dope_sublattice(
    atoms: structure.AtomsData,
    p: Mapping[str, Any],
) -> tuple[structure.AtomsData, builders.DopingReport]:
    """Executes ``dope_sublattice`` with optional explicit site-ID replay."""
    target = str(p["target_symbol"])
    dopant = str(p["dopant_symbol"])
    frac = float(p["fraction"])
    seed = p.get("seed", 0)
    if "substituted_site_ids" not in p:
        return builders.dope_sublattice(atoms, target, dopant, frac, seed=seed)
    sub_ids = [int(x) for x in p["substituted_site_ids"]]
    cand_atoms, cand_rep = builders.dope_sublattice(
        atoms, target, dopant, frac, seed=seed
    )
    if list(cand_rep.substituted_site_ids) == sub_ids:
        return cand_atoms, cand_rep
    replayed = (
        builders.substitute_sites(atoms, sub_ids, dopant)
        if sub_ids
        else atoms.copy()
    )
    t_sym = elements.get_element(target).symbol
    d_sym = elements.get_element(dopant).symbol
    n_sub = sum(1 for s in atoms.symbols if s == t_sym)
    ach = (len(sub_ids) / n_sub) if n_sub > 0 else 0.0
    rec_factor = cand_rep.recommended_supercell_factor
    rep = builders.DopingReport(
        target_symbol=t_sym,
        dopant_symbol=d_sym,
        requested_fraction=frac,
        achieved_fraction=ach,
        substituted_count=len(sub_ids),
        sublattice_size=n_sub,
        substituted_site_ids=tuple(sub_ids),
        formula=replayed.formula(),
        recommended_supercell_factor=rec_factor,
    )
    return replayed, rep


_OP_HANDLERS: dict[
    str,
    Callable[
        [structure.AtomsData, Mapping[str, Any]],
        tuple[structure.AtomsData, Any],
    ],
] = {
    "add_atom": lambda a, p: (
        add_atom(
            a,
            p["symbol"],
            p["position"],
            fractional=bool(p.get("fractional", False)),
            site_id=p.get("site_id"),
            charge=p.get("charge"),
            magnetic_moment=p.get("magnetic_moment"),
            occupancy=float(p.get("occupancy", 1.0)),
            label=p.get("label"),
            selective_dynamics=p.get("selective_dynamics"),
        ),
        None,
    ),
    "remove_sites": lambda a, p: (
        remove_sites(
            a, p["targets"], by_index=bool(p.get("by_index", False))
        ),
        None,
    ),
    "set_positions": lambda a, p: (
        set_positions(
            a,
            p["positions"],
            site_ids=p.get("site_ids"),
            indices=p.get("indices"),
            fractional=bool(p.get("fractional", False)),
        ),
        None,
    ),
    "set_selective_dynamics": lambda a, p: (
        set_selective_dynamics(
            a,
            p["mask"]
            if "mask" in p
            else p.get("selective_dynamics", [True, True, True]),
            site_ids=(
                [int(p["site_id"])]
                if "site_id" in p and p.get("site_ids") is None
                else p.get("site_ids")
            ),
            indices=p.get("indices"),
        ),
        None,
    ),
    "substitute_sites": lambda a, p: (
        builders.substitute_sites(
            a,
            p["targets"],
            p.get("new_symbol"),
            by_index=bool(p.get("by_index", False)),
        ),
        None,
    ),
    "dope_sublattice": _op_dope_sublattice,
    "realize_disordered_supercell": lambda a, p: (
        builders.realize_disordered_supercell(
            a,
            supercell=p.get("supercell", (2, 2, 2)),
            seed=int(p.get("seed", 0)),
        )
    ),
    "set_cell": lambda a, p: (
        builders.set_cell(
            a, p["cell"], scale_atoms=bool(p.get("scale_atoms", True))
        ),
        None,
    ),
    "make_supercell": lambda a, p: (
        builders.make_supercell(a, p["matrix"]),
        None,
    ),
    "build_slab": lambda a, p: (
        builders.build_slab(
            a,
            (int(p["hkl"][0]), int(p["hkl"][1]), int(p["hkl"][2])),
            layers=int(p.get("layers", 4)),
            vacuum=float(p.get("vacuum", 12.0)),
            shift=float(p.get("shift", 0.0)),
            min_inplane_length=float(p.get("min_inplane_length", 0.0)),
            orthogonalize=bool(p.get("orthogonalize", False)),
            center=bool(p.get("center", True)),
        ),
        None,
    ),
    "apply_strain": lambda a, p: (
        builders.apply_strain(
            a, p["strain"], mode=str(p.get("mode", "engineering"))
        ),
        None,
    ),
    "transform_sites": lambda a, p: (
        builders.transform_sites(
            a,
            site_ids=p.get("site_ids"),
            indices=p.get("indices"),
            translation=p.get("translation"),
            rotation_deg=float(p.get("rotation_deg", 0.0)),
            axis=p.get("axis", (0.0, 0.0, 1.0)),
            pivot=p.get("pivot", "com"),
        ),
        None,
    ),
    "create_vacancy": lambda a, p: (
        defects.create_vacancy(
            a, int(p["site_id"]), by_index=bool(p.get("by_index", False))
        ),
        None,
    ),
    "create_antisite": lambda a, p: (
        defects.create_antisite(
            a,
            int(p["site_id"]),
            p.get("new_symbol"),
            swap_site_id=(
                None
                if p.get("swap_site_id") is None
                else int(p["swap_site_id"])
            ),
            by_index=bool(p.get("by_index", False)),
        ),
        None,
    ),
    "create_interstitial": lambda a, p: (
        defects.create_interstitial(
            a,
            str(p["symbol"]),
            position=p.get("position", "voronoi"),
            fractional=bool(p.get("fractional", True)),
            rank=int(p.get("rank", 0)),
        ),
        None,
    ),
    "create_defect_complex": lambda a, p: (
        defects.create_defect_complex(a, p["steps"]),
        None,
    ),
    "create_stacking_fault": lambda a, p: (
        defects.create_stacking_fault(
            a,
            (int(p["hkl"][0]), int(p["hkl"][1]), int(p["hkl"][2])),
            (float(p["fault_shift"][0]), float(p["fault_shift"][1])),
            layers=int(p.get("layers", 6)),
            vacuum=float(p.get("vacuum", 12.0)),
            mode=str(p.get("mode", "atomistic")),
        ),
        None,
    ),
    "build_coherent_interface": lambda a, p: (
        defects.build_coherent_interface(
            a,
            atoms_from_dict(p["top_slab"]),
            interface_gap=float(p.get("interface_gap", 2.2)),
            vacuum=float(p.get("vacuum", 12.0)),
            strain_top=bool(p.get("strain_top", True)),
            mode=str(p.get("mode", "atomistic")),
        ),
        None,
    ),
    "build_mirror_twin_boundary": lambda a, p: (
        defects.build_mirror_twin_boundary(
            a,
            (int(p["hkl"][0]), int(p["hkl"][1]), int(p["hkl"][2])),
            layers_per_grain=int(p.get("layers_per_grain", 4)),
            merge_tol=float(p.get("merge_tol", 0.5)),
            mode=str(p.get("mode", "atomistic")),
        ),
        None,
    ),
    "apply_dislocation_field": lambda a, p: (
        defects.apply_dislocation_field(
            a,
            p["burgers_vector"],
            line_direction=p.get("line_direction", (0.0, 0.0, 1.0)),
            core_point=p.get("core_point"),
            kind=str(p.get("kind", "screw")),
            poisson_ratio=float(p.get("poisson_ratio", 0.3)),
            mode=str(p.get("mode", "atomistic")),
        ),
        None,
    ),
    "niggli_reduce": lambda a, p: (
        symmetry.niggli_reduce(a, eps=float(p.get("eps", 1e-5))),
        None,
    ),
    "find_primitive_cell": lambda a, p: (
        symmetry.find_primitive_cell(a, symprec=float(p.get("symprec", 1e-3))),
        None,
    ),
    "standardize_cell": lambda a, p: (
        symmetry.standardize_cell(
            a,
            to_primitive=bool(p.get("to_primitive", False)),
            symprec=float(p.get("symprec", 1e-3)),
        ),
        None,
    ),
    "wrap_positions": lambda a, p: (
        a.wrap_positions(tol=float(p.get("tol", 1e-9))),
        None,
    ),
    "center_in_cell": lambda a, p: (
        a.center_in_cell(
            axes=tuple(int(ax) for ax in p.get("axes", (0, 1, 2)))
        ),
        None,
    ),
}


def apply_edit_operation(
    atoms: structure.AtomsData,
    operation: EditOperation,
) -> tuple[structure.AtomsData, Any]:
    """Deterministically executes ``operation`` on ``atoms``."""
    handler = _OP_HANDLERS.get(operation.op)
    if handler is None:
        raise exceptions.StructureError(
            f"Unsupported EditOperation {operation.op!r}."
        )
    return handler(atoms, operation.params)


def _format_stoich_delta(delta: Mapping[str, int]) -> str:
    """Formats signed element count delta into a compact readable string."""
    if not delta:
        return "0"
    parts = [
        f"{'+' if cnt > 0 else ''}{cnt} {sym}"
        for sym, cnt in sorted(delta.items())
    ]
    return ", ".join(parts)


class StructureSession:  # pylint: disable=too-many-public-methods
    """Stateful undo/redo structure editor with JSON & Python codegen parity."""

    def __init__(self, atoms: structure.AtomsData) -> None:
        """Initializes an editing session from an unedited structure."""
        if not isinstance(atoms, structure.AtomsData):
            raise exceptions.StructureError(
                "StructureSession requires an AtomsData instance."
            )
        self._pristine = atoms.copy()
        self._snapshots: list[structure.AtomsData] = [atoms.copy()]
        self._history: list[EditOperation] = []
        self._redo_ops: list[EditOperation] = []
        self._redo_snapshots: list[structure.AtomsData] = []
        self._last_report: Any = None

    @property
    def pristine_atoms(self) -> structure.AtomsData:
        """Returns an immutable copy of the initial unedited structure."""
        return self._pristine.copy()

    @property
    def current_atoms(self) -> structure.AtomsData:
        """Returns a copy of the active edited structure."""
        return self._snapshots[-1].copy()

    @property
    def history(self) -> tuple[EditOperation, ...]:
        """Returns chronological tuple of applied ``EditOperation`` records."""
        return tuple(self._history)

    @property
    def redo_stack(self) -> tuple[EditOperation, ...]:
        """Returns tuple of undone ``EditOperation`` records for redo."""
        return tuple(reversed(self._redo_ops))

    @property
    def can_undo(self) -> bool:
        """Returns True when at least one operation can be undone."""
        return bool(self._history)

    @property
    def can_redo(self) -> bool:
        """Returns True when at least one undone operation can be redone."""
        return bool(self._redo_ops)

    @property
    def last_report(self) -> Any:
        """Returns the latest doping or disorder realization report."""
        return self._last_report

    def _record(
        self,
        op: EditOperation,
        new_atoms: structure.AtomsData,
        report: Any = None,
    ) -> structure.AtomsData:
        """Appends ``op`` and ``new_atoms`` while clearing the redo stack."""
        self._history.append(op)
        self._snapshots.append(new_atoms.copy())
        self._redo_ops.clear()
        self._redo_snapshots.clear()
        self._last_report = report
        return new_atoms.copy()

    def apply_operation(self, operation: EditOperation) -> structure.AtomsData:
        """Executes a pre-constructed ``EditOperation`` and records it."""
        next_atoms, report = apply_edit_operation(
            self._snapshots[-1], operation
        )
        params = dict(operation.params)
        if operation.op == "dope_sublattice" and isinstance(
            report, builders.DopingReport
        ):
            params.setdefault(
                "substituted_site_ids", list(report.substituted_site_ids)
            )
            _, py_rep = builders.dope_sublattice(
                self._snapshots[-1],
                params["target_symbol"],
                params["dopant_symbol"],
                float(params["fraction"]),
                seed=params.get("seed", 0),
            )
            params["deterministic_python_seed"] = (
                list(py_rep.substituted_site_ids)
                == list(report.substituted_site_ids)
            )
            params["doping_report"] = dataclasses.asdict(report)
        norm_op = EditOperation(
            op=operation.op,
            params=_editor_codegen.to_json_safe(params),
            summary=operation.summary or operation.op,
        )
        return self._record(norm_op, next_atoms, report=report)

    def undo(self) -> structure.AtomsData:
        """Reverts the most recent edit operation and returns current atoms."""
        if not self._history:
            raise exceptions.StructureError("Nothing to undo in session.")
        op = self._history.pop()
        snap = self._snapshots.pop()
        self._redo_ops.append(op)
        self._redo_snapshots.append(snap)
        return self.current_atoms

    def redo(self) -> structure.AtomsData:
        """Re-applies the most recently undone edit operation."""
        if not self._redo_ops:
            raise exceptions.StructureError("Nothing to redo in session.")
        op = self._redo_ops.pop()
        snap = self._redo_snapshots.pop()
        self._history.append(op)
        self._snapshots.append(snap)
        return self.current_atoms

    def reset(self) -> structure.AtomsData:
        """Resets the session back to ``pristine_atoms``, clearing history."""
        self._snapshots = [self._pristine.copy()]
        self._history.clear()
        self._redo_ops.clear()
        self._redo_snapshots.clear()
        self._last_report = None
        return self.current_atoms

    def add_atom(  # pylint: disable=too-many-arguments
        self,
        symbol: str,
        position: Sequence[float] | np.ndarray,
        *,
        fractional: bool = False,
        site_id: int | None = None,
        charge: float | None = None,
        magnetic_moment: float | Sequence[float] | None = None,
        occupancy: float = 1.0,
        label: str | None = None,
        selective_dynamics: Sequence[bool] | None = None,
    ) -> structure.AtomsData:
        """Appends one atom with persistent ``site_id`` to ``current_atoms``."""
        resolved_id = (
            _next_available_site_id(self._snapshots[-1])
            if site_id is None
            else int(site_id)
        )
        op = EditOperation(
            op="add_atom",
            params={
                "symbol": elements.get_element(symbol).symbol,
                "position": [float(v) for v in position],
                "fractional": bool(fractional),
                "site_id": resolved_id,
                "charge": None if charge is None else float(charge),
                "magnetic_moment": _editor_codegen.to_json_safe(
                    magnetic_moment
                ),
                "occupancy": float(occupancy),
                "label": label,
                "selective_dynamics": (
                    None
                    if selective_dynamics is None
                    else [bool(b) for b in selective_dynamics]
                ),
            },
            summary=f"Add {symbol} (site_id={resolved_id})",
        )
        return self.apply_operation(op)

    def remove_sites(
        self,
        targets: int | Sequence[int],
        *,
        by_index: bool = False,
    ) -> structure.AtomsData:
        """Removes one or more sites while preserving remaining ``site_ids``."""
        cur = self._snapshots[-1]
        raw_list = (
            [targets]
            if isinstance(targets, (int, np.integer))
            and not isinstance(targets, bool)
            else list(targets)  # type: ignore[arg-type]
        )
        sids = builders.get_site_ids(cur)
        canon_ids = [
            int(
                sids[
                    builders.resolve_site_index(cur, int(t), by_index=by_index)
                ]
            )
            for t in raw_list
        ]
        op = EditOperation(
            op="remove_sites",
            params={"targets": canon_ids, "by_index": False},
            summary=f"Remove sites {canon_ids}",
        )
        return self.apply_operation(op)

    def set_positions(
        self,
        positions: Sequence[Sequence[float]] | np.ndarray,
        *,
        site_ids: Sequence[int] | None = None,
        indices: Sequence[int] | None = None,
        fractional: bool = False,
    ) -> structure.AtomsData:
        """Updates all or selected site positions."""
        op = EditOperation(
            op="set_positions",
            params={
                "positions": _editor_codegen.to_json_safe(
                    np.asarray(positions, dtype=np.float64)
                ),
                "site_ids": (
                    None if site_ids is None else [int(x) for x in site_ids]
                ),
                "indices": (
                    None if indices is None else [int(x) for x in indices]
                ),
                "fractional": bool(fractional),
            },
            summary="Update atomic positions",
        )
        return self.apply_operation(op)

    def set_selective_dynamics(
        self,
        mask: Sequence[bool] | Sequence[Sequence[bool]] | np.ndarray,
        *,
        site_ids: Sequence[int] | None = None,
        indices: Sequence[int] | None = None,
    ) -> structure.AtomsData:
        """Updates ``(Tx, Ty, Tz)`` selective-dynamics flags on sites."""
        op = EditOperation(
            op="set_selective_dynamics",
            params={
                "mask": _editor_codegen.to_json_safe(
                    np.asarray(mask, dtype=bool)
                ),
                "site_ids": (
                    None if site_ids is None else [int(x) for x in site_ids]
                ),
                "indices": (
                    None if indices is None else [int(x) for x in indices]
                ),
            },
            summary="Update selective dynamics flags",
        )
        return self.apply_operation(op)

    def substitute_sites(
        self,
        targets: Any,
        new_symbol: str | None = None,
        *,
        by_index: bool = False,
    ) -> structure.AtomsData:
        """Substitutes chemical species by site ID, index, symbol, or map."""
        op = EditOperation(
            op="substitute_sites",
            params={
                "targets": _editor_codegen.to_json_safe(targets),
                "new_symbol": new_symbol,
                "by_index": bool(by_index),
            },
            summary=f"Substitute {targets!r} -> {new_symbol!r}",
        )
        return self.apply_operation(op)

    def dope_sublattice(
        self,
        target_symbol: str,
        dopant_symbol: str,
        fraction: float,
        *,
        seed: int | None = 0,
    ) -> tuple[structure.AtomsData, builders.DopingReport]:
        """Deterministically dopes a sublattice and records selected IDs."""
        next_atoms, report = builders.dope_sublattice(
            self._snapshots[-1],
            target_symbol,
            dopant_symbol,
            fraction,
            seed=seed,
        )
        op = EditOperation(
            op="dope_sublattice",
            params=_editor_codegen.to_json_safe(
                {
                    "target_symbol": report.target_symbol,
                    "dopant_symbol": report.dopant_symbol,
                    "fraction": float(fraction),
                    "seed": seed,
                    "substituted_site_ids": list(report.substituted_site_ids),
                    "deterministic_python_seed": True,
                    "doping_report": dataclasses.asdict(report),
                }
            ),
            summary=(
                f"Dope {report.target_symbol}->{report.dopant_symbol} "
                f"({report.achieved_fraction:.3f})"
            ),
        )
        recorded = self._record(op, next_atoms, report=report)
        return recorded, report

    def realize_disordered_supercell(
        self,
        supercell: Any = (2, 2, 2),
        *,
        seed: int = 0,
    ) -> tuple[structure.AtomsData, builders.DisorderRealizationReport]:
        """Expands partial occupancies into an explicit ordered supercell."""
        next_atoms, report = builders.realize_disordered_supercell(
            self._snapshots[-1], supercell=supercell, seed=seed
        )
        op = EditOperation(
            op="realize_disordered_supercell",
            params=_editor_codegen.to_json_safe(
                {
                    "supercell": supercell,
                    "seed": int(seed),
                    "disorder_report": dataclasses.asdict(report),
                }
            ),
            summary=f"Realize disordered supercell ({report.formula})",
        )
        recorded = self._record(op, next_atoms, report=report)
        return recorded, report

    def set_cell(
        self,
        cell: Any,
        *,
        scale_atoms: bool = True,
    ) -> structure.AtomsData:
        """Updates the unit-cell matrix preserving fractional or Cart coords."""
        op = EditOperation(
            op="set_cell",
            params={
                "cell": _editor_codegen.to_json_safe(
                    np.asarray(cell, dtype=np.float64)
                ),
                "scale_atoms": bool(scale_atoms),
            },
            summary=f"Set cell (scale_atoms={scale_atoms})",
        )
        return self.apply_operation(op)

    def make_supercell(self, matrix: Any) -> structure.AtomsData:
        """Builds a diagonal or general 3x3 integer supercell."""
        op = EditOperation(
            op="make_supercell",
            params={"matrix": _editor_codegen.to_json_safe(matrix)},
            summary=f"Make supercell {matrix!r}",
        )
        return self.apply_operation(op)

    def build_slab(  # pylint: disable=too-many-arguments
        self,
        hkl: tuple[int, int, int],
        layers: int = 4,
        vacuum: float = 12.0,
        *,
        shift: float = 0.0,
        min_inplane_length: float = 0.0,
        orthogonalize: bool = False,
        center: bool = True,
    ) -> structure.AtomsData:
        """Constructs an ``(hkl)`` surface slab with vacuum."""
        hkl_t = (int(hkl[0]), int(hkl[1]), int(hkl[2]))
        op = EditOperation(
            op="build_slab",
            params={
                "hkl": list(hkl_t),
                "layers": int(layers),
                "vacuum": float(vacuum),
                "shift": float(shift),
                "min_inplane_length": float(min_inplane_length),
                "orthogonalize": bool(orthogonalize),
                "center": bool(center),
            },
            summary=f"Build ({hkl_t[0]} {hkl_t[1]} {hkl_t[2]}) slab",
        )
        return self.apply_operation(op)

    def apply_strain(
        self,
        strain: Any,
        *,
        mode: str = "engineering",
    ) -> structure.AtomsData:
        """Applies an engineering or Green-Lagrange strain tensor/Voigt vec."""
        op = EditOperation(
            op="apply_strain",
            params={
                "strain": _editor_codegen.to_json_safe(strain),
                "mode": str(mode),
            },
            summary=f"Apply {mode} strain",
        )
        return self.apply_operation(op)

    def transform_sites(  # pylint: disable=too-many-arguments
        self,
        *,
        site_ids: Sequence[int] | None = None,
        indices: Sequence[int] | None = None,
        translation: Sequence[float] | None = None,
        rotation_deg: float = 0.0,
        axis: Sequence[float] = (0.0, 0.0, 1.0),
        pivot: str | Sequence[float] = "com",
    ) -> structure.AtomsData:
        """Translates and/or rotates selected or all atomic sites."""
        op = EditOperation(
            op="transform_sites",
            params=_editor_codegen.to_json_safe(
                {
                    "site_ids": (
                        None if site_ids is None else [int(x) for x in site_ids]
                    ),
                    "indices": (
                        None if indices is None else [int(x) for x in indices]
                    ),
                    "translation": (
                        None
                        if translation is None
                        else [float(x) for x in translation]
                    ),
                    "rotation_deg": float(rotation_deg),
                    "axis": [float(x) for x in axis],
                    "pivot": (
                        pivot
                        if isinstance(pivot, str)
                        else [float(x) for x in pivot]
                    ),
                }
            ),
            summary="Rigid site transform",
        )
        return self.apply_operation(op)

    def create_vacancy(
        self,
        site_id: int,
        *,
        by_index: bool = False,
    ) -> structure.AtomsData:
        """Creates a point vacancy at ``site_id``."""
        cur = self._snapshots[-1]
        idx = builders.resolve_site_index(cur, int(site_id), by_index=by_index)
        canon_id = int(builders.get_site_ids(cur)[idx])
        op = EditOperation(
            op="create_vacancy",
            params={"site_id": canon_id, "by_index": False},
            summary=f"Create vacancy (site_id={canon_id})",
        )
        return self.apply_operation(op)

    def create_antisite(
        self,
        site_id: int,
        new_symbol: str | None = None,
        *,
        swap_site_id: int | None = None,
        by_index: bool = False,
    ) -> structure.AtomsData:
        """Creates a single antisite substitution or two-site antisite swap."""
        cur = self._snapshots[-1]
        sids = builders.get_site_ids(cur)
        r_idx = builders.resolve_site_index(
            cur, int(site_id), by_index=by_index
        )
        cid = int(sids[r_idx])
        cswap = (
            None
            if swap_site_id is None
            else int(
                sids[
                    builders.resolve_site_index(
                        cur, int(swap_site_id), by_index=by_index
                    )
                ]
            )
        )
        op = EditOperation(
            op="create_antisite",
            params={
                "site_id": cid,
                "new_symbol": new_symbol,
                "swap_site_id": cswap,
                "by_index": False,
            },
            summary=f"Create antisite at site_id={cid}",
        )
        return self.apply_operation(op)

    def create_interstitial(
        self,
        symbol: str,
        position: Sequence[float] | str = "voronoi",
        *,
        fractional: bool = True,
        rank: int = 0,
    ) -> structure.AtomsData:
        """Inserts an interstitial atom at an explicit or Voronoi void site."""
        pos_param = (
            position
            if isinstance(position, str)
            else [float(x) for x in position]
        )
        op = EditOperation(
            op="create_interstitial",
            params={
                "symbol": elements.get_element(symbol).symbol,
                "position": pos_param,
                "fractional": bool(fractional),
                "rank": int(rank),
            },
            summary=f"Insert {symbol} interstitial",
        )
        return self.apply_operation(op)

    def create_defect_complex(
        self,
        steps: Sequence[dict[str, Any]],
    ) -> structure.AtomsData:
        """Creates a multi-site defect complex by persistent ``site_id``."""
        op = EditOperation(
            op="create_defect_complex",
            params={"steps": _editor_codegen.to_json_safe(list(steps))},
            summary=f"Create defect complex ({len(steps)} steps)",
        )
        return self.apply_operation(op)

    def create_stacking_fault(  # pylint: disable=too-many-arguments
        self,
        hkl: tuple[int, int, int],
        fault_shift: tuple[float, float],
        *,
        layers: int = 6,
        vacuum: float = 12.0,
        mode: str = "atomistic",
    ) -> structure.AtomsData:
        """Builds a generalized stacking-fault slab configuration."""
        op = EditOperation(
            op="create_stacking_fault",
            params={
                "hkl": [int(hkl[0]), int(hkl[1]), int(hkl[2])],
                "fault_shift": [float(fault_shift[0]), float(fault_shift[1])],
                "layers": int(layers),
                "vacuum": float(vacuum),
                "mode": str(mode),
            },
            summary=f"Create {hkl} stacking fault ({mode})",
        )
        return self.apply_operation(op)

    def build_coherent_interface(
        self,
        top_slab: structure.AtomsData,
        *,
        interface_gap: float = 2.2,
        vacuum: float = 12.0,
        strain_top: bool = True,
        mode: str = "atomistic",
    ) -> structure.AtomsData:
        """Stacks ``top_slab`` coherently onto ``current_atoms``."""
        op = EditOperation(
            op="build_coherent_interface",
            params={
                "top_slab": atoms_to_dict(top_slab),
                "interface_gap": float(interface_gap),
                "vacuum": float(vacuum),
                "strain_top": bool(strain_top),
                "mode": str(mode),
            },
            summary=f"Build coherent interface with {top_slab.formula()}",
        )
        return self.apply_operation(op)

    def build_mirror_twin_boundary(
        self,
        hkl: tuple[int, int, int],
        *,
        layers_per_grain: int = 4,
        merge_tol: float = 0.5,
        mode: str = "atomistic",
    ) -> structure.AtomsData:
        """Constructs a symmetric mirror-twin grain boundary across ``hkl``."""
        op = EditOperation(
            op="build_mirror_twin_boundary",
            params={
                "hkl": [int(hkl[0]), int(hkl[1]), int(hkl[2])],
                "layers_per_grain": int(layers_per_grain),
                "merge_tol": float(merge_tol),
                "mode": str(mode),
            },
            summary=f"Build {hkl} mirror twin boundary",
        )
        return self.apply_operation(op)

    def apply_dislocation_field(  # pylint: disable=too-many-arguments
        self,
        burgers_vector: Sequence[float],
        *,
        line_direction: Sequence[float] = (0.0, 0.0, 1.0),
        core_point: Sequence[float] | None = None,
        kind: str = "screw",
        poisson_ratio: float = 0.30,
        mode: str = "atomistic",
    ) -> structure.AtomsData:
        """Applies an isotropic Volterra screw/edge dislocation field."""
        op = EditOperation(
            op="apply_dislocation_field",
            params={
                "burgers_vector": [float(x) for x in burgers_vector],
                "line_direction": [float(x) for x in line_direction],
                "core_point": (
                    None
                    if core_point is None
                    else [float(x) for x in core_point]
                ),
                "kind": str(kind),
                "poisson_ratio": float(poisson_ratio),
                "mode": str(mode),
            },
            summary=f"Apply {kind} dislocation field ({mode})",
        )
        return self.apply_operation(op)

    def niggli_reduce(self, *, eps: float = 1e-5) -> structure.AtomsData:
        """Performs Krivy-Gruber Niggli lattice reduction."""
        return self.apply_operation(
            EditOperation(
                op="niggli_reduce",
                params={"eps": float(eps)},
                summary="Niggli cell reduction",
            )
        )

    def find_primitive_cell(
        self,
        *,
        symprec: float = 1e-3,
    ) -> structure.AtomsData:
        """Reduces ``current_atoms`` to its crystallographic primitive cell."""
        return self.apply_operation(
            EditOperation(
                op="find_primitive_cell",
                params={"symprec": float(symprec)},
                summary="Find primitive cell",
            )
        )

    def standardize_cell(
        self,
        *,
        to_primitive: bool = False,
        symprec: float = 1e-3,
    ) -> structure.AtomsData:
        """Standardizes ``current_atoms`` to conventional or primitive cell."""
        return self.apply_operation(
            EditOperation(
                op="standardize_cell",
                params={
                    "to_primitive": bool(to_primitive),
                    "symprec": float(symprec),
                },
                summary=f"Standardize cell (to_primitive={to_primitive})",
            )
        )

    def wrap_positions(self, *, tol: float = 1e-9) -> structure.AtomsData:
        """Wraps periodic fractional coordinates into ``[0, 1)``."""
        return self.apply_operation(
            EditOperation(
                op="wrap_positions",
                params={"tol": float(tol)},
                summary="Wrap periodic positions",
            )
        )

    def center_in_cell(
        self,
        *,
        axes: tuple[int, ...] = (0, 1, 2),
    ) -> structure.AtomsData:
        """Centers ``current_atoms`` placing the widest void on cell faces."""
        return self.apply_operation(
            EditOperation(
                op="center_in_cell",
                params={"axes": [int(a) for a in axes]},
                summary="Center in cell",
            )
        )

    def validate(
        self,
        *,
        clash_scale: float = 0.70,
        min_self_image_distance: float = 8.0,
    ) -> defects.StructureValidationReport:
        """Runs MIC geometric validation compared against ``pristine_atoms``."""
        return defects.validate_structure(
            self._snapshots[-1],
            clash_scale=clash_scale,
            min_self_image_distance=min_self_image_distance,
            reference=self._pristine,
        )

    def diff_summary(self) -> SessionDiffSummary:
        """Computes formula, count, volume, and ``site_id`` diff vs pristine."""
        base = self._pristine
        cur = self._snapshots[-1]
        c_base = collections.Counter(base.symbols)
        c_cur = collections.Counter(cur.symbols)
        all_syms = sorted(set(c_base) | set(c_cur))
        stoich_delta = {
            sym: c_cur[sym] - c_base[sym]
            for sym in all_syms
            if c_cur[sym] - c_base[sym] != 0
        }
        base_ids = builders.get_site_ids(base)
        cur_ids = builders.get_site_ids(cur)
        base_map = {int(sid): idx for idx, sid in enumerate(base_ids.tolist())}
        cur_map = {int(sid): idx for idx, sid in enumerate(cur_ids.tolist())}
        base_set = set(base_map)
        cur_set = set(cur_map)
        added = tuple(sorted(cur_set - base_set))
        removed = tuple(sorted(base_set - cur_set))
        modified_list: list[int] = []
        same_cell = (
            base.cell is not None
            and cur.cell is not None
            and np.allclose(base.cell, cur.cell, atol=1e-9)
        )
        for sid in sorted(base_set & cur_set):
            i0 = base_map[sid]
            i1 = cur_map[sid]
            if base.symbols[i0] != cur.symbols[i1]:
                modified_list.append(sid)
                continue
            disp = cur.positions[i1] - base.positions[i0]
            if same_cell and cur.cell is not None and any(cur.pbc):
                disp = geometry.minimum_image_vector(disp, cur.cell, cur.pbc)
            if float(np.linalg.norm(disp)) > 1e-7:
                modified_list.append(sid)
        v0 = base.volume()
        v1 = cur.volume()
        f0 = base.formula()
        f1 = cur.formula()
        delta_str = _format_stoich_delta(stoich_delta)
        return SessionDiffSummary(
            pristine_formula=f0,
            current_formula=f1,
            delta_formula=f"{f0} -> {f1} ({delta_str})",
            pristine_atom_count=len(base),
            current_atom_count=len(cur),
            delta_atom_count=len(cur) - len(base),
            pristine_volume=v0,
            current_volume=v1,
            delta_volume=v1 - v0,
            stoichiometry_delta=stoich_delta,
            added_site_ids=added,
            removed_site_ids=removed,
            modified_site_ids=tuple(modified_list),
            operation_count=len(self._history),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serializes ``pristine_atoms``, ``history``, and ``redo_stack``."""
        return {
            "schema_version": SCHEMA_VERSION,
            "pristine_atoms": atoms_to_dict(self._pristine),
            "current_atoms": atoms_to_dict(self._snapshots[-1]),
            "operations": [op.to_dict() for op in self._history],
            "redo_operations": [op.to_dict() for op in self.redo_stack],
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Serializes the session to a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> StructureSession:
        """Restores ``StructureSession`` by replaying serialized operations."""
        ver = str(payload.get("schema_version", ""))
        if ver != SCHEMA_VERSION:
            raise exceptions.StructureError(
                f"Unsupported StructureSession schema_version {ver!r}; "
                f"expected {SCHEMA_VERSION!r}."
            )
        if "pristine_atoms" not in payload:
            raise exceptions.StructureError(
                "Serialized StructureSession requires 'pristine_atoms'."
            )
        pristine = atoms_from_dict(payload["pristine_atoms"])
        session = cls(pristine)
        ops = [
            EditOperation.from_dict(item)
            for item in payload.get("operations", [])
        ]
        redo_ops = [
            EditOperation.from_dict(item)
            for item in payload.get("redo_operations", [])
        ]
        for op in ops:
            session.apply_operation(op)
        if redo_ops:
            for rop in redo_ops:
                session.apply_operation(rop)
            for _ in redo_ops:
                session.undo()
        return session

    @classmethod
    def from_json(cls, text: str) -> StructureSession:
        """Restores a ``StructureSession`` from a JSON string."""
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise exceptions.ParseError(
                f"Invalid StructureSession JSON: {exc}"
            ) from exc
        if not isinstance(raw, Mapping):
            raise exceptions.ParseError(
                "StructureSession JSON root must be an object."
            )
        return cls.from_dict(raw)

    def to_python_code(
        self,
        *,
        var_name: str = "atoms",
        source_expr: str | None = None,
    ) -> str:
        """Generates PEP-8 (``<= 80`` col) code matching within ``1e-12 A``."""
        ops = [(op.op, op.params) for op in self._history]
        return _editor_codegen.generate_session_python_code(
            self._pristine,
            ops,
            var_name=var_name,
            source_expr=source_expr,
        )
