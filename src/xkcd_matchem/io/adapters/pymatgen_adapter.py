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
"""Lazy adapter converting pymatgen Structure and Molecule objects."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from xkcd_matchem.core import exceptions
from xkcd_matchem.core import structure
from xkcd_matchem.data import elements
from xkcd_matchem.io import fidelity


def _require_pymatgen() -> Any:
    """Lazily imports ``pymatgen.core.structure``."""
    try:
        from pymatgen.core import structure as pmg_structure
    except ImportError as exc:
        raise exceptions.OptionalDependencyError(
            "Pymatgen adapter requires 'pymatgen'. Install via: "
            "pip install 'xkcd-matchem[pymatgen]'"
        ) from exc
    return pmg_structure


def _extract_element_symbol(specie_obj: Any) -> str:
    """Extracts a normalized chemical symbol from a pymatgen Element/Species."""
    raw = str(getattr(specie_obj, "symbol", specie_obj)).strip()
    letters = re.sub(r"[^A-Za-z]", "", raw)
    if len(letters) >= 2:
        cand2 = letters[:2].capitalize()
        if cand2 in elements.ELEMENTS_BY_SYMBOL:
            return cand2
    if letters:
        cand1 = letters[0].upper()
        if cand1 in elements.ELEMENTS_BY_SYMBOL:
            return cand1
    raise exceptions.ParseError(
        f"Cannot extract element symbol from pymatgen specie {specie_obj!r}."
    )


def _extract_site_composition(
    site: Any,
) -> tuple[str, float, dict[str, float], bool]:
    """Returns ``(majority_symbol, total_occ, species_dict, is_disordered)``."""
    species_map = getattr(site, "species", None)
    if species_map is not None:
        items = (
            list(species_map.items())
            if hasattr(species_map, "items")
            else [(sp, species_map[sp]) for sp in species_map]
        )
        if items:
            sp_dict: dict[str, float] = {}
            for sp_obj, weight in items:
                sym = _extract_element_symbol(sp_obj)
                w_val = float(weight)
                if w_val > 0.0:
                    sp_dict[sym] = sp_dict.get(sym, 0.0) + w_val
            if sp_dict:
                tot_occ = min(sum(sp_dict.values()), 1.0)
                maj_sym = max(sp_dict.items(), key=lambda kv: kv[1])[0]
                disordered = len(sp_dict) > 1 or abs(tot_occ - 1.0) > 1e-6
                return maj_sym, tot_occ, sp_dict, disordered

    specie = getattr(site, "specie", None)
    if specie is not None:
        sym = _extract_element_symbol(specie)
        return sym, 1.0, {sym: 1.0}, False

    raise exceptions.ParseError(f"Cannot extract element from site {site!r}.")


def _collect_pmg_site_properties(
    pmg_obj: Any,
    sites: list[Any],
) -> dict[str, list[Any]]:
    """Extracts site properties dictionary from Structure/Molecule or sites."""
    raw_props = getattr(pmg_obj, "site_properties", None)
    if isinstance(raw_props, dict) and raw_props:
        return {str(k): list(v) for k, v in raw_props.items()}
    if not sites:
        return {}
    first_props = getattr(sites[0], "properties", None)
    if not isinstance(first_props, dict) or not first_props:
        return {}
    collected: dict[str, list[Any]] = {}
    for key in first_props:
        if all(
            isinstance(getattr(s, "properties", None), dict)
            and key in s.properties
            for s in sites
        ):
            collected[str(key)] = [s.properties[key] for s in sites]
    return collected


def from_pymatgen(pmg_obj: Any) -> structure.AtomsData:
    """Converts a pymatgen ``Structure`` or ``Molecule`` into ``AtomsData``."""
    sites = list(pmg_obj)
    symbols: list[str] = []
    occ_list: list[float] = []
    sp_list: list[dict[str, float]] = []
    any_disorder = False
    for site in sites:
        maj_sym, tot_occ, sp_dict, is_dis = _extract_site_composition(site)
        symbols.append(maj_sym)
        occ_list.append(tot_occ)
        sp_list.append(sp_dict)
        if is_dis:
            any_disorder = True

    positions = np.array(pmg_obj.cart_coords, dtype=np.float64)
    lattice = getattr(pmg_obj, "lattice", None)
    cell: np.ndarray | None = None
    pbc = (False, False, False)
    if lattice is not None:
        cell = np.array(lattice.matrix, dtype=np.float64)
        raw_pbc = getattr(lattice, "pbc", (True, True, True))
        pbc = (bool(raw_pbc[0]), bool(raw_pbc[1]), bool(raw_pbc[2]))

    sprops = _collect_pmg_site_properties(pmg_obj, sites)
    charges = (
        np.asarray(
            sprops.get("charge", sprops.get("charges")), dtype=np.float64
        )
        if ("charge" in sprops or "charges" in sprops)
        else None
    )
    magmoms = (
        np.asarray(
            sprops.get("magmom", sprops.get("magnetic_moments")),
            dtype=np.float64,
        )
        if ("magmom" in sprops or "magnetic_moments" in sprops)
        else None
    )
    sel = (
        np.asarray(sprops["selective_dynamics"], dtype=bool)
        if "selective_dynamics" in sprops
        else None
    )
    site_ids = (
        np.asarray(
            sprops.get("site_id", sprops.get("site_ids")), dtype=np.int64
        )
        if ("site_id" in sprops or "site_ids" in sprops)
        else None
    )
    velocities = (
        np.asarray(sprops["velocities"], dtype=np.float64)
        if "velocities" in sprops
        else None
    )
    forces = (
        np.asarray(sprops["forces"], dtype=np.float64)
        if "forces" in sprops
        else None
    )
    atom_labels: list[str] | None = None
    for lbl_key in ("atom_label", "atom_labels", "label"):
        if lbl_key in sprops:
            atom_labels = [str(item) for item in sprops[lbl_key]]
            break

    occupancies: np.ndarray | None = None
    if any_disorder:
        occupancies = np.asarray(occ_list, dtype=np.float64)
    elif "occupancy" in sprops or "occupancies" in sprops:
        occupancies = np.asarray(
            sprops.get("occupancy", sprops.get("occupancies")),
            dtype=np.float64,
        )

    return fidelity.build_atoms_data(
        symbols=symbols,
        positions=positions,
        cell=cell,
        pbc=pbc,
        charges=charges,
        velocities=velocities,
        forces=forces,
        atom_labels=atom_labels,
        occupancies=occupancies,
        magnetic_moments=magmoms,
        site_ids=site_ids,
        selective_dynamics=sel,
        site_species=sp_list if any_disorder else None,
    )


def _build_pmg_site_properties(
    atoms: structure.AtomsData,
) -> dict[str, list[Any]]:
    """Packages populated ``AtomsData`` per-site arrays for pymatgen."""
    site_props: dict[str, list[Any]] = {}
    if atoms.charges is not None:
        site_props["charge"] = [float(x) for x in atoms.charges]
    if atoms.magnetic_moments is not None:
        if atoms.magnetic_moments.ndim == 1:
            site_props["magmom"] = [float(x) for x in atoms.magnetic_moments]
        else:
            site_props["magmom"] = [
                [float(val) for val in row] for row in atoms.magnetic_moments
            ]
    sel = fidelity.get_selective_dynamics(atoms)
    if sel is not None:
        site_props["selective_dynamics"] = [
            [bool(val) for val in row] for row in sel
        ]
    sids = fidelity.get_site_ids(atoms)
    if sids is not None:
        site_props["site_id"] = [int(x) for x in sids]
    if atoms.velocities is not None:
        site_props["velocities"] = [
            [float(val) for val in row] for row in atoms.velocities
        ]
    if atoms.forces is not None:
        site_props["forces"] = [
            [float(val) for val in row] for row in atoms.forces
        ]
    if atoms.atom_labels is not None:
        site_props["atom_label"] = list(atoms.atom_labels)
    if (
        atoms.occupancies is not None
        and fidelity.get_site_species(atoms) is None
    ):
        occ = np.asarray(atoms.occupancies, dtype=np.float64)
        if not bool(np.any(np.abs(occ - 1.0) > 1e-6)):
            site_props["occupancy"] = [float(x) for x in occ]
    return site_props


def to_pymatgen(atoms: structure.AtomsData) -> Any:
    """Converts ``AtomsData`` into pymatgen ``Structure`` or ``Molecule``."""
    pmg_structure = _require_pymatgen()
    site_sp = fidelity.get_site_species(atoms)
    species_arg: list[Any]
    if site_sp is not None:
        species_arg = [dict(sp_map) for sp_map in site_sp]
    elif atoms.occupancies is not None and bool(
        np.any(np.abs(atoms.occupancies - 1.0) > 1e-6)
    ):
        species_arg = [
            {sym: float(occ)}
            for sym, occ in zip(atoms.symbols, atoms.occupancies, strict=True)
        ]
    else:
        species_arg = list(atoms.symbols)

    site_props = _build_pmg_site_properties(atoms)
    props_kwarg = site_props if site_props else None

    if atoms.cell is not None:
        lattice = pmg_structure.Lattice(atoms.cell, pbc=atoms.pbc)
        return pmg_structure.Structure(
            lattice=lattice,
            species=species_arg,
            coords=atoms.positions,
            coords_are_cartesian=True,
            site_properties=props_kwarg,
        )
    return pmg_structure.Molecule(
        species=species_arg,
        coords=atoms.positions,
        site_properties=props_kwarg,
    )
