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
"""Compact crystallographic, periodic-table, and editor payload serializers."""

from __future__ import annotations

from typing import Any

from xkcd_matchem.core import _editor_codegen
from xkcd_matchem.core import structure
from xkcd_matchem.data import _spacegroups_table
from xkcd_matchem.data import elements


__all__ = [
    "build_periodic_table_payload",
    "build_spacegroup_payload",
    "serialize_editor_fields",
]

_RESERVED_METADATA_KEYS: frozenset[str] = frozenset(
    {"occupancies", "selective_dynamics", "site_ids", "site_species"}
)

_FAMILY_CATEGORY_MAP: dict[str, str] = {
    "Alkali_Earth": "alkali_metal",
    "Alkaline_Earth": "alkaline_earth",
    "Transition": "transition_metal",
    "Other_Metal": "post_transition_metal",
    "Metalloids": "metalloid",
    "Non-Metal": "nonmetal",
    "Halogen": "halogen",
    "Noblegas": "noble_gas",
    "Rare_Earth": "lanthanide",
}


def build_spacegroup_payload() -> dict[str, Any]:
    """Builds a compact JSON-serializable table of all 230 ITA space groups.

    Encodes ITA numbers ``1..230`` as ``[order, centering, generators]``, all 24
    Origin-Choice-1 generator overrides, normalized Hermann-Mauguin lookup keys,
    and canonical symbols/point groups in under 22 KB of JSON.

    Returns:
      JSON-serializable dictionary of crystallographic symmetry tables.
    """
    specs: dict[str, list[Any]] = {
        str(num): [int(order), str(centering), list(gens)]
        for num, (
            order,
            centering,
            gens,
        ) in _spacegroups_table.SPACE_GROUP_SPECS.items()
    }
    origin1: dict[str, list[Any]] = {
        str(num): [int(order), str(centering), list(gens)]
        for num, (
            order,
            centering,
            gens,
        ) in _spacegroups_table.ORIGIN_1_SPECS.items()
    }
    hm_symbols: list[str | None] = [None] + [
        _spacegroups_table.SPACE_GROUP_META[num][0] for num in range(1, 231)
    ]
    point_groups: list[str | None] = [None] + [
        _spacegroups_table.SPACE_GROUP_META[num][2] for num in range(1, 231)
    ]
    return {
        "specs": specs,
        "origin1": origin1,
        "hm_to_it": {
            str(sym): int(num)
            for sym, num in _spacegroups_table.HM_TO_IT.items()
        },
        "hm_symbols": hm_symbols,
        "point_groups": point_groups,
    }


def _resolve_iupac_grid_position(
    rec: elements.ElementRecord,
) -> tuple[int, int]:
    """Returns 1-based ``(row, col)`` in the 18-column IUPAC periodic table."""
    z_num = rec.atomic_number
    if 57 <= z_num <= 71:
        return 8, 3 + (z_num - 57)
    if 89 <= z_num <= 103:
        return 9, 3 + (z_num - 89)
    return int(rec.period), int(rec.group)


def _resolve_element_category(rec: elements.ElementRecord) -> str:
    """Normalizes ``ElementRecord`` block/family into a semantic category."""
    z_num = rec.atomic_number
    if 57 <= z_num <= 71:
        return "lanthanide"
    if 89 <= z_num <= 103:
        return "actinide"
    return _FAMILY_CATEGORY_MAP.get(rec.family, "other")


def build_periodic_table_payload() -> list[dict[str, Any]]:
    """Builds compact 118-element IUPAC periodic-table metadata for Studio.

    Places Lanthanides (``Z = 57..71``) on ``row = 8`` and Actinides
    (``Z = 89..103``) on ``row = 9`` across columns ``1..18``.

    Returns:
      List of 118 JSON-serializable element metadata dictionaries ordered by
      atomic number ``z``.
    """
    rows: list[dict[str, Any]] = []
    for z_num in range(1, 119):
        rec = elements.ELEMENTS_BY_Z[z_num]
        grid_row, grid_col = _resolve_iupac_grid_position(rec)
        rows.append(
            {
                "z": int(z_num),
                "symbol": rec.symbol,
                "name": rec.name,
                "row": grid_row,
                "col": grid_col,
                "category": _resolve_element_category(rec),
                "mass": round(float(rec.atomic_mass), 6),
                "cov": round(float(rec.covalent_radius), 4),
                "vdw": round(float(rec.vdw_radius), 4),
                "en": (
                    round(float(rec.electronegativity), 3)
                    if rec.electronegativity is not None
                    else None
                ),
            }
        )
    return rows


def serialize_editor_fields(atoms: structure.AtomsData) -> dict[str, Any]:
    """Serializes ``AtomsData`` editing lineage and per-site arrays in float64.

    Preserves full IEEE-754 ``float64`` precision across ``site_ids``,
    ``occupancies``, ``site_species``, ``selective_dynamics``, ``atom_labels``,
    ``charges``, ``magnetic_moments``, ``velocities``, ``forces``,
    ``energies``, and ``metadata``.

    Args:
      atoms: Input ``AtomsData`` structure.

    Returns:
      JSON-serializable dictionary of editor fields ready to merge onto a
      serialized Studio scene structure.
    """
    n_atoms = len(atoms)
    site_ids = (
        list(range(n_atoms))
        if atoms.site_ids is None
        else [int(x) for x in atoms.site_ids.tolist()]
    )
    site_sp = atoms.site_species
    clean_meta: dict[str, Any] = {
        str(key): _editor_codegen.to_json_safe(val)
        for key, val in atoms.metadata.items()
        if key not in _RESERVED_METADATA_KEYS
    }
    return {
        "site_ids": site_ids,
        "occupancies": (
            None
            if atoms.occupancies is None
            else [float(x) for x in atoms.occupancies.tolist()]
        ),
        "site_species": (
            None
            if site_sp is None
            else [
                {str(sym): float(weight) for sym, weight in sp.items()}
                for sp in site_sp
            ]
        ),
        "selective_dynamics": (
            None
            if atoms.selective_dynamics is None
            else [
                [bool(flag) for flag in row]
                for row in atoms.selective_dynamics.tolist()
            ]
        ),
        "atom_labels": (
            None
            if atoms.atom_labels is None
            else [str(lbl) for lbl in atoms.atom_labels]
        ),
        "charges": (
            None
            if atoms.charges is None
            else [float(x) for x in atoms.charges.tolist()]
        ),
        "magnetic_moments": (
            None
            if atoms.magnetic_moments is None
            else _editor_codegen.to_json_safe(atoms.magnetic_moments)
        ),
        "velocities": (
            None
            if atoms.velocities is None
            else [[float(c) for c in row] for row in atoms.velocities.tolist()]
        ),
        "forces": (
            None
            if atoms.forces is None
            else [[float(c) for c in row] for row in atoms.forces.tolist()]
        ),
        "energies": {str(k): float(v) for k, v in atoms.energies.items()},
        "metadata": clean_meta,
    }
