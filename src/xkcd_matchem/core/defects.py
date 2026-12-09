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
"""Crystallographic MIC validation and point/planar/extended defect builders."""

from __future__ import annotations

import collections
from collections.abc import Sequence
import contextlib
import copy
import dataclasses
import math
from typing import Any
import warnings

import numpy as np
from scipy import spatial

from xkcd_matchem.core import builders
from xkcd_matchem.core import exceptions
from xkcd_matchem.core import geometry
from xkcd_matchem.core import neighbors
from xkcd_matchem.core import structure
from xkcd_matchem.data import elements


__all__ = [
    "InterstitialCandidate",
    "StructureValidationReport",
    "apply_dislocation_field",
    "build_coherent_interface",
    "build_mirror_twin_boundary",
    "create_antisite",
    "create_defect_complex",
    "create_interstitial",
    "create_stacking_fault",
    "create_vacancy",
    "find_interstitial_sites",
    "validate_structure",
]

_VALIDATION_DISCLAIMER = (
    "Geometric and crystallographic validation verifies interatomic distances, "
    "periodic self-image separation, and occupancy completeness only; it does "
    "NOT imply DFT electronic convergence, phonon dynamical stability, or "
    "thermodynamic convex-hull stability."
)


@dataclasses.dataclass(frozen=True)
class StructureValidationReport:
    """Geometric and crystallographic sanity report for an ``AtomsData`` model.

    Note:
      Passing geometric validation does NOT prove thermodynamic, electronic,
      or phonon dynamical stability.
    """

    is_geometrically_valid: bool
    atom_count: int
    formula: str
    volume: float | None
    min_distance: float | None
    clashing_pairs: tuple[tuple[int, int, float], ...]
    duplicate_pairs: tuple[tuple[int, int, float], ...]
    wigner_seitz_diameter: float | None
    periodic_image_warning: bool
    has_partial_occupancy: bool
    representation_mode: str
    stoichiometry_delta: dict[str, int] | None
    warnings: tuple[str, ...]
    disclaimer: str = _VALIDATION_DISCLAIMER


@dataclasses.dataclass(frozen=True)
class InterstitialCandidate:
    """Ranked crystallographic interstitial void candidate."""

    rank: int
    position: tuple[float, float, float]
    fractional_position: tuple[float, float, float] | None
    void_radius: float
    nearest_distance: float
    coordination_number: int
    geometry: str

    @property
    def local_geometry(self) -> str:
        """Alias returning local coordination geometry label."""
        return self.geometry


def _validate_mode(mode: str) -> str:
    """Validates ``'atomistic'`` or ``'schematic'`` defect representation."""
    key = mode.strip().lower()
    if key not in ("atomistic", "schematic"):
        raise exceptions.StructureError(
            f"Unknown representation mode {mode!r}; expected 'atomistic' or "
            "'schematic'."
        )
    return key


def _fallback_min_distance(atoms: structure.AtomsData) -> float | None:
    """Computes exact minimum pair/image distance when neighbor search empty."""
    n_atoms = len(atoms)
    best = float("inf")
    if atoms.is_periodic and atoms.cell is not None and n_atoms >= 1:
        best = min(
            best, 2.0 * geometry.max_min_image_radius(atoms.cell, atoms.pbc)
        )
    if n_atoms < 2:
        return None if not math.isfinite(best) else float(best)
    for i_idx in range(n_atoms - 1):
        diffs = atoms.positions[i_idx + 1 :] - atoms.positions[i_idx]
        if atoms.is_periodic and atoms.cell is not None:
            diffs = geometry.minimum_image_vector(diffs, atoms.cell, atoms.pbc)
        d_min = float(np.min(np.linalg.norm(diffs, axis=1)))
        best = min(best, d_min)
    return None if not math.isfinite(best) else float(best)


def _scan_pair_clashes(
    atoms: structure.AtomsData,
    clash_scale: float,
) -> tuple[
    float | None,
    tuple[tuple[int, int, float], ...],
    tuple[tuple[int, int, float], ...],
]:
    """Scans neighbors for duplicates and covalent clashes."""
    n_atoms = len(atoms)
    if n_atoms == 0:
        return None, (), ()
    radii = np.array(
        [elements.get_covalent_radius(s) for s in atoms.symbols],
        dtype=np.float64,
    )
    max_cov = float(np.max(radii))
    search_cut = max(6.0, 2.0 * max_cov * float(clash_scale) + 0.5)
    hits = neighbors.find_periodic_neighbors(
        atoms,
        max_cutoff=search_cut,
        min_cutoff=0.0,
        use_pbc=atoms.is_periodic,
        symmetric=False,
    )
    if not hits:
        return _fallback_min_distance(atoms), (), ()

    min_dist = min(float(h.distance) for h in hits)
    pair_min: dict[tuple[int, int], float] = {}
    for hit in hits:
        p_key = (min(hit.i, hit.j), max(hit.i, hit.j))
        prev = pair_min.get(p_key)
        if prev is None or hit.distance < prev:
            pair_min[p_key] = float(hit.distance)

    clashes: list[tuple[int, int, float]] = []
    dups: list[tuple[int, int, float]] = []
    for (i_idx, j_idx), dist in sorted(pair_min.items()):
        thresh = float(clash_scale) * float(radii[i_idx] + radii[j_idx])
        if dist < 1e-3:
            dups.append((i_idx, j_idx, dist))
            clashes.append((i_idx, j_idx, dist))
        elif dist < thresh:
            clashes.append((i_idx, j_idx, dist))
    return float(min_dist), tuple(clashes), tuple(dups)


def validate_structure(
    atoms: structure.AtomsData,
    *,
    clash_scale: float = 0.70,
    min_self_image_distance: float = 8.0,
    reference: structure.AtomsData | None = None,
) -> StructureValidationReport:
    """Validates nonorthogonal MIC clashes, self-image size, and disorder."""
    if clash_scale <= 0.0 or not math.isfinite(clash_scale):
        raise exceptions.StructureError("clash_scale must be positive.")
    if min_self_image_distance <= 0.0 or not math.isfinite(
        min_self_image_distance
    ):
        raise exceptions.StructureError(
            "min_self_image_distance must be positive."
        )

    min_dist, clashes, dups = _scan_pair_clashes(atoms, clash_scale)
    vol = atoms.volume() if atoms.cell is not None else None
    ws_diam: float | None = None
    pbc_warn = False
    if atoms.is_periodic and atoms.cell is not None:
        ws_diam = 2.0 * geometry.max_min_image_radius(atoms.cell, atoms.pbc)
        pbc_warn = bool(ws_diam < float(min_self_image_distance))

    partial_occ = builders.has_partial_occupancy(atoms)
    rep_mode = str(atoms.metadata.get("representation_mode", "atomistic"))

    stoich_delta: dict[str, int] | None = None
    if reference is not None:
        c_cur = collections.Counter(atoms.symbols)
        c_ref = collections.Counter(reference.symbols)
        stoich_delta = {
            sym: int(c_cur[sym] - c_ref[sym])
            for sym in sorted(set(c_cur) | set(c_ref))
            if c_cur[sym] != c_ref[sym]
        }

    warn_msgs: list[str] = []
    if dups:
        warn_msgs.append(
            f"Detected {len(dups)} duplicate/overlapping site pair(s) "
            "(< 1e-3 A)."
        )
    if clashes:
        warn_msgs.append(
            f"Detected {len(clashes)} covalent clash pair(s) below "
            f"{clash_scale:.2f} * (r_cov_i + r_cov_j)."
        )
    if pbc_warn and ws_diam is not None:
        warn_msgs.append(
            f"Wigner-Seitz self-image diameter ({ws_diam:.2f} A) is below "
            f"{min_self_image_distance:.2f} A."
        )
    if partial_occ:
        warn_msgs.append(
            "Structure has unresolved partial occupancies or site disorder; "
            "run realize_disordered_supercell() before DFT/MD export."
        )
    if atoms.metadata.get("polar_surface_warning"):
        warn_msgs.append(
            "Slab carries an out-of-plane Tasker dipole or polar termination."
        )
    if rep_mode == "schematic":
        warn_msgs.append(
            "Structure is in 'schematic' mode and should not be used directly "
            "as physical DFT/MD coordinates."
        )
    for extra_w in atoms.metadata.get("defect_warnings", ()):
        warn_msgs.append(str(extra_w))

    return StructureValidationReport(
        is_geometrically_valid=(len(clashes) == 0 and len(dups) == 0),
        atom_count=len(atoms),
        formula=atoms.formula(),
        volume=vol,
        min_distance=min_dist,
        clashing_pairs=clashes,
        duplicate_pairs=dups,
        wigner_seitz_diameter=ws_diam,
        periodic_image_warning=pbc_warn,
        has_partial_occupancy=partial_occ,
        representation_mode=rep_mode,
        stoichiometry_delta=stoich_delta,
        warnings=tuple(warn_msgs),
        disclaimer=_VALIDATION_DISCLAIMER,
    )


def _record_defect_meta(
    meta: dict[str, Any],
    info: dict[str, Any],
) -> None:
    """Records defect provenance in ``metadata['defect_info']`` and history."""
    history = list(meta.get("defect_history", []))
    history.append(info)
    meta["defect_history"] = history
    meta["defect_info"] = info


def create_vacancy(
    atoms: structure.AtomsData,
    site_id: int,
    *,
    by_index: bool = False,
) -> structure.AtomsData:
    """Removes a site by ``site_id`` or index, preserving ``site_ids``."""
    idx = builders.resolve_site_index(atoms, site_id, by_index=by_index)
    sids = builders.get_site_ids(atoms)
    removed_sid = int(sids[idx])
    removed_sym = atoms.symbols[idx]
    removed_pos = tuple(float(v) for v in atoms.positions[idx])

    keep = [i for i in range(len(atoms)) if i != idx]
    per_atom = builders.subset_per_atom_fields(atoms, keep)
    meta = copy.deepcopy(atoms.metadata)
    _record_defect_meta(
        meta,
        {
            "kind": "vacancy",
            "site_id": removed_sid,
            "removed_symbol": removed_sym,
            "removed_position": removed_pos,
        },
    )
    return builders.clone_atoms(
        atoms,
        symbols=[atoms.symbols[i] for i in keep],
        positions=(
            atoms.positions[keep]
            if keep
            else np.zeros((0, 3), dtype=np.float64)
        ),
        bonds=[],
        metadata=meta,
        site_ids=sids[keep],
        **per_atom,
    )


def create_antisite(
    atoms: structure.AtomsData,
    site_id: int,
    new_symbol: str | None = None,
    *,
    swap_site_id: int | None = None,
    by_index: bool = False,
) -> structure.AtomsData:
    """Creates a single antisite substitution or two-site antisite exchange."""
    if (new_symbol is None) == (swap_site_id is None):
        raise exceptions.StructureError(
            "Specify exactly one of 'new_symbol' or 'swap_site_id'."
        )
    idx_a = builders.resolve_site_index(atoms, site_id, by_index=by_index)
    sids = builders.get_site_ids(atoms)
    sid_a = int(sids[idx_a])
    new_syms = list(atoms.symbols)
    sp_cur = builders.get_site_species(atoms)
    occ_cur = None if atoms.occupancies is None else atoms.occupancies.copy()
    meta = copy.deepcopy(atoms.metadata)

    if new_symbol is not None:
        canon = elements.get_element(new_symbol).symbol
        old_sym = new_syms[idx_a]
        new_syms[idx_a] = canon
        if sp_cur is not None:
            sp_cur[idx_a] = {canon: 1.0}
        if occ_cur is not None:
            occ_cur[idx_a] = 1.0
        _record_defect_meta(
            meta,
            {
                "kind": "antisite",
                "site_id": sid_a,
                "old_symbol": old_sym,
                "new_symbol": canon,
            },
        )
    elif swap_site_id is not None:
        idx_b = builders.resolve_site_index(
            atoms, swap_site_id, by_index=by_index
        )
        if idx_a == idx_b:
            raise exceptions.StructureError(
                "Antisite exchange requires two distinct sites."
            )
        sid_b = int(sids[idx_b])
        sym_a, sym_b = new_syms[idx_a], new_syms[idx_b]
        new_syms[idx_a], new_syms[idx_b] = sym_b, sym_a
        if sp_cur is not None:
            sp_cur[idx_a], sp_cur[idx_b] = sp_cur[idx_b], sp_cur[idx_a]
        if occ_cur is not None:
            occ_cur[idx_a], occ_cur[idx_b] = occ_cur[idx_b], occ_cur[idx_a]
        _record_defect_meta(
            meta,
            {
                "kind": "antisite_pair",
                "site_ids": (sid_a, sid_b),
                "swapped_symbols": (sym_a, sym_b),
            },
        )

    return builders.clone_atoms(
        atoms,
        symbols=new_syms,
        bonds=[],
        metadata=meta,
        occupancies=occ_cur,
        site_ids=sids,
        site_species=sp_cur if sp_cur is not None else builders.UNSET,
    )


def _tiled_host_cloud(
    atoms: structure.AtomsData,
) -> tuple[np.ndarray, np.ndarray]:
    """Tiles host coordinates and covalent radii across periodic shells."""
    radii = np.array(
        [elements.get_covalent_radius(s) for s in atoms.symbols],
        dtype=np.float64,
    )
    if atoms.cell is None or not any(atoms.pbc):
        return np.array(atoms.positions, dtype=np.float64, copy=True), radii
    wrapped = atoms.wrap_positions()
    ranges = [
        range(-1, 3) if atoms.pbc[ax] else range(1) for ax in range(3)
    ]
    g0, g1, g2 = np.meshgrid(
        np.array(list(ranges[0]), dtype=np.float64),
        np.array(list(ranges[1]), dtype=np.float64),
        np.array(list(ranges[2]), dtype=np.float64),
        indexing="ij",
    )
    shifts = np.column_stack([g0.ravel(), g1.ravel(), g2.ravel()]) @ atoms.cell
    pts = (wrapped.positions[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    r_tiled = np.tile(radii, len(shifts))
    return pts, r_tiled


def _classify_void_coordination(unit_vecs: np.ndarray) -> str:
    """Classifies first-shell unit neighbor vectors around an interstitial."""
    cn = len(unit_vecs)
    if cn == 4:
        if float(np.linalg.norm(np.sum(unit_vecs, axis=0))) > 0.35:
            return "general"
        dots = unit_vecs @ unit_vecs.T
        off = dots[np.triu_indices(4, k=1)]
        if float(np.max(np.abs(off - (-1.0 / 3.0)))) < 0.22:
            return "tetrahedral"
    elif cn == 6:
        if float(np.linalg.norm(np.sum(unit_vecs, axis=0))) > 0.40:
            return "general"
        dots = unit_vecs @ unit_vecs.T
        off = np.sort(dots[np.triu_indices(6, k=1)])
        if float(np.max(off[:3])) < -0.85 and float(
            np.max(np.abs(off[3:]))
        ) < 0.35:
            return "octahedral"
    return "general"


def _filter_void_candidates(
    atoms: structure.AtomsData,
    raw: np.ndarray,
) -> np.ndarray:
    """Wraps and filters candidate void positions inside the host region."""
    if atoms.cell is not None:
        frac = raw @ np.linalg.inv(atoms.cell)
        keep = np.ones(len(raw), dtype=bool)
        frac_host = atoms.wrap_positions().fractional_positions()
        for ax in range(3):
            if atoms.pbc[ax]:
                keep &= (frac[:, ax] >= -0.15) & (frac[:, ax] <= 1.15)
                w_ax = np.mod(frac[:, ax], 1.0)
                w_ax[np.isclose(w_ax, 1.0, rtol=0.0, atol=1e-9)] = 0.0
                w_ax[np.isclose(w_ax, 0.0, rtol=0.0, atol=1e-9)] = 0.0
                frac[:, ax] = w_ax
            else:
                lo_h = float(np.min(frac_host[:, ax])) - 0.02
                hi_h = float(np.max(frac_host[:, ax])) + 0.02
                keep &= (frac[:, ax] >= lo_h) & (frac[:, ax] <= hi_h)
        return np.asarray(frac[keep] @ atoms.cell, dtype=np.float64)
    lo_b = np.min(atoms.positions, axis=0) - 0.2
    hi_b = np.max(atoms.positions, axis=0) + 0.2
    keep = np.all((raw >= lo_b[None, :]) & (raw <= hi_b[None, :]), axis=1)
    return np.asarray(raw[keep], dtype=np.float64)


def _candidate_void_points(
    atoms: structure.AtomsData,
    cloud_pts: np.ndarray,
    grid_spacing: float,
) -> np.ndarray:
    """Generates candidate void positions from 3D Voronoi vertices and grid."""
    cands: list[np.ndarray] = []
    if len(cloud_pts) >= 4:
        with contextlib.suppress(spatial.QhullError):
            cands.append(spatial.Voronoi(cloud_pts).vertices)

    if atoms.cell is not None:
        lengths = np.linalg.norm(atoms.cell, axis=1)
        counts = [
            max(4, min(28, int(math.ceil(float(lengths[ax]) / grid_spacing))))
            for ax in range(3)
        ]
        f_axes: list[np.ndarray] = []
        frac_at = atoms.wrap_positions().fractional_positions()
        for ax in range(3):
            if atoms.pbc[ax]:
                f_axes.append(
                    np.linspace(0.0, 1.0, counts[ax], endpoint=False)
                )
            else:
                lo, hi = float(np.min(frac_at[:, ax])), float(
                    np.max(frac_at[:, ax])
                )
                f_axes.append(np.linspace(lo, hi, max(3, counts[ax] // 2)))
        grids = np.meshgrid(f_axes[0], f_axes[1], f_axes[2], indexing="ij")
        f_grid = np.column_stack([g.ravel() for g in grids])
        cands.append(f_grid @ atoms.cell)
    else:
        lo_v = np.min(atoms.positions, axis=0)
        hi_v = np.max(atoms.positions, axis=0)
        axes = [
            np.linspace(
                float(lo_v[a]),
                float(hi_v[a]),
                max(
                    3,
                    min(
                        24,
                        int(math.ceil((hi_v[a] - lo_v[a]) / grid_spacing)),
                    ),
                ),
            )
            for a in range(3)
        ]
        grids = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        cands.append(np.column_stack([g.ravel() for g in grids]))

    return _filter_void_candidates(atoms, np.vstack(cands))


def _make_void_candidate(
    rank: int,
    pt: np.ndarray,
    clearance: float,
    d_row: np.ndarray,
    i_row: np.ndarray,
    cloud_pts: np.ndarray,
    cell_inv: np.ndarray | None,
) -> InterstitialCandidate:
    """Builds one ``InterstitialCandidate`` from nearest-neighbor distances."""
    d_min = float(d_row[0])
    shell_mask = d_row <= d_min * 1.12
    shell_vecs = cloud_pts[i_row[shell_mask]] - pt[None, :]
    norms = np.maximum(np.linalg.norm(shell_vecs, axis=1), 1e-12)
    geom_tag = _classify_void_coordination(shell_vecs / norms[:, None])
    f_tup: tuple[float, float, float] | None = None
    if cell_inv is not None:
        f_pt = pt @ cell_inv
        f_tup = (float(f_pt[0]), float(f_pt[1]), float(f_pt[2]))
    return InterstitialCandidate(
        rank=rank,
        position=(float(pt[0]), float(pt[1]), float(pt[2])),
        fractional_position=f_tup,
        void_radius=round(clearance, 10),
        nearest_distance=round(d_min, 10),
        coordination_number=int(np.count_nonzero(shell_mask)),
        geometry=geom_tag,
    )


def find_interstitial_sites(
    atoms: structure.AtomsData,
    *,
    max_sites: int = 8,
    grid_spacing: float = 0.45,
) -> list[InterstitialCandidate]:
    """Finds and classifies largest interstitial voids via periodic Voronoi."""
    if len(atoms) == 0:
        raise exceptions.StructureError(
            "Cannot locate interstitial voids in an empty structure."
        )
    if max_sites < 1:
        raise exceptions.StructureError("max_sites must be >= 1.")
    if grid_spacing <= 0.05 or not math.isfinite(grid_spacing):
        raise exceptions.StructureError("grid_spacing must be > 0.05 Angstrom.")

    cloud_pts, cloud_radii = _tiled_host_cloud(atoms)
    cand_pts = _candidate_void_points(atoms, cloud_pts, float(grid_spacing))
    if len(cand_pts) == 0:
        return []

    k_query = min(len(cloud_pts), 24)
    dists, nn_idx = spatial.cKDTree(cloud_pts).query(cand_pts, k=k_query)
    if k_query == 1:
        dists, nn_idx = dists[:, None], nn_idx[:, None]
    clearances = np.min(dists - cloud_radii[nn_idx], axis=1)

    valid_idx = np.flatnonzero((dists[:, 0] >= 0.65) & (dists[:, 0] <= 6.0))
    if valid_idx.size == 0:
        return []
    order = valid_idx[
        np.lexsort((-dists[valid_idx, 0], -clearances[valid_idx]))
    ]

    cell_inv = None if atoms.cell is None else np.linalg.inv(atoms.cell)
    selected_pts: list[np.ndarray] = []
    results: list[InterstitialCandidate] = []
    for c_i in order:
        pt = cand_pts[int(c_i)]
        min_sep = max(0.25, 0.42 * float(dists[int(c_i), 0]))
        if selected_pts:
            diffs = np.vstack(selected_pts) - pt[None, :]
            if atoms.is_periodic and atoms.cell is not None:
                diffs = geometry.minimum_image_vector(
                    diffs, atoms.cell, atoms.pbc
                )
            if float(np.min(np.linalg.norm(diffs, axis=1))) < min_sep:
                continue
        selected_pts.append(pt)
        results.append(
            _make_void_candidate(
                len(results),
                pt,
                float(clearances[int(c_i)]),
                dists[int(c_i)],
                nn_idx[int(c_i)],
                cloud_pts,
                cell_inv,
            )
        )
        if len(results) >= int(max_sites):
            break
    return results


def _append_atom_fields(
    atoms: structure.AtomsData,
    canon_sym: str,
) -> dict[str, Any]:
    """Extends populated optional per-atom arrays by one interstitial slot."""
    chg = (
        None
        if atoms.charges is None
        else np.append(atoms.charges, 0.0)
    )
    vel = (
        None
        if atoms.velocities is None
        else np.vstack([atoms.velocities, np.zeros((1, 3), dtype=np.float64)])
    )
    frc = (
        None
        if atoms.forces is None
        else np.vstack([atoms.forces, np.zeros((1, 3), dtype=np.float64)])
    )
    occ = (
        None
        if atoms.occupancies is None
        else np.append(atoms.occupancies, 1.0)
    )
    mag = None
    if atoms.magnetic_moments is not None:
        mag = (
            np.append(atoms.magnetic_moments, 0.0)
            if atoms.magnetic_moments.ndim == 1
            else np.vstack([atoms.magnetic_moments, np.zeros((1, 3))])
        )
    lbl = (
        None
        if atoms.atom_labels is None
        else [*atoms.atom_labels, canon_sym]
    )
    sd_cur = builders.get_selective_dynamics(atoms)
    sd_out = (
        None
        if sd_cur is None
        else np.vstack([sd_cur, np.ones((1, 3), dtype=bool)])
    )
    sp_cur = builders.get_site_species(atoms)
    sp_out = None if sp_cur is None else [*sp_cur, {canon_sym: 1.0}]
    return {
        "charges": chg,
        "velocities": vel,
        "forces": frc,
        "occupancies": occ,
        "magnetic_moments": mag,
        "atom_labels": lbl,
        "selective_dynamics": sd_out,
        "site_species": sp_out,
    }


def create_interstitial(
    atoms: structure.AtomsData,
    symbol: str,
    position: Sequence[float] | str = "voronoi",
    *,
    fractional: bool = True,
    rank: int = 0,
) -> structure.AtomsData:
    """Inserts an interstitial atom at an explicit or Voronoi void site."""
    canon_sym = elements.get_element(symbol).symbol
    if rank < 0:
        raise exceptions.StructureError("Interstitial rank must be >= 0.")
    geom_info = "manual"
    if isinstance(position, str):
        key = position.strip().lower()
        cands = find_interstitial_sites(atoms, max_sites=max(16, rank + 8))
        if key in ("octahedral", "tetrahedral"):
            cands = [c for c in cands if c.geometry == key]
        elif key not in ("voronoi", "auto"):
            raise exceptions.StructureError(
                f"Unknown interstitial position mode {position!r}."
            )
        if rank >= len(cands):
            raise exceptions.StructureError(
                f"Requested interstitial rank {rank} unavailable "
                f"(found {len(cands)} candidate(s))."
            )
        cart_pt = np.array(cands[rank].position, dtype=np.float64)
        geom_info = cands[rank].geometry
    else:
        raw_pt = np.asarray(position, dtype=np.float64)
        if raw_pt.shape != (3,) or not np.all(np.isfinite(raw_pt)):
            raise exceptions.StructureError(
                "Interstitial position must be a finite 3-vector."
            )
        if fractional:
            if atoms.cell is None:
                raise exceptions.StructureError(
                    "fractional=True requires a unit cell."
                )
            cart_pt = raw_pt @ atoms.cell
        else:
            cart_pt = raw_pt

    sids = builders.get_site_ids(atoms)
    next_sid = int(np.max(sids)) + 1 if sids.size > 0 else 0
    new_sids = np.append(sids, next_sid).astype(np.int64)
    new_pos = (
        np.vstack([atoms.positions, cart_pt[None, :]])
        if len(atoms) > 0
        else cart_pt[None, :]
    )
    meta = copy.deepcopy(atoms.metadata)
    _record_defect_meta(
        meta,
        {
            "kind": "interstitial",
            "site_id": next_sid,
            "symbol": canon_sym,
            "position": (
                float(cart_pt[0]),
                float(cart_pt[1]),
                float(cart_pt[2]),
            ),
            "geometry": geom_info,
        },
    )
    return builders.clone_atoms(
        atoms,
        symbols=[*atoms.symbols, canon_sym],
        positions=new_pos,
        bonds=[],
        metadata=meta,
        site_ids=new_sids,
        **_append_atom_fields(atoms, canon_sym),
    )


def create_defect_complex(
    atoms: structure.AtomsData,
    steps: Sequence[dict[str, Any]],
) -> structure.AtomsData:
    """Composes vacancies, antisites, and interstitials by ``site_id``."""
    if not steps:
        raise exceptions.StructureError("Defect complex steps cannot be empty.")
    cur = builders.clone_atoms(atoms)
    step_records: list[dict[str, Any]] = []
    for step in steps:
        kind = str(step.get("kind", step.get("type", ""))).strip().lower()
        by_idx = bool(step.get("by_index", False))
        if kind == "vacancy":
            if "site_id" not in step:
                raise exceptions.StructureError(
                    "Vacancy step requires 'site_id'."
                )
            cur = create_vacancy(cur, int(step["site_id"]), by_index=by_idx)
        elif kind == "antisite":
            if "site_id" not in step:
                raise exceptions.StructureError(
                    "Antisite step requires 'site_id'."
                )
            new_sym = step.get("new_symbol", step.get("symbol"))
            swap_id = step.get("swap_site_id")
            cur = create_antisite(
                cur,
                int(step["site_id"]),
                None if new_sym is None else str(new_sym),
                swap_site_id=None if swap_id is None else int(swap_id),
                by_index=by_idx,
            )
        elif kind == "interstitial":
            if "symbol" not in step:
                raise exceptions.StructureError(
                    "Interstitial step requires 'symbol'."
                )
            cur = create_interstitial(
                cur,
                str(step["symbol"]),
                step.get("position", "voronoi"),
                fractional=bool(step.get("fractional", True)),
                rank=int(step.get("rank", 0)),
            )
        else:
            raise exceptions.StructureError(
                f"Unknown defect step kind {kind!r}; expected 'vacancy', "
                "'antisite', or 'interstitial'."
            )
        step_records.append(dict(cur.metadata.get("defect_info", {})))
    cur.metadata["defect_info"] = {"kind": "complex", "steps": step_records}
    return cur


def create_stacking_fault(
    atoms: structure.AtomsData,
    hkl: tuple[int, int, int],
    fault_shift: tuple[float, float],
    *,
    layers: int = 6,
    vacuum: float = 12.0,
    mode: str = "atomistic",
) -> structure.AtomsData:
    """Builds a generalized ``(hkl)`` stacking-fault slab across mid-z."""
    rep_mode = _validate_mode(mode)
    if layers < 2:
        raise exceptions.StructureError("Stacking fault requires layers >= 2.")
    if len(fault_shift) != 2 or not all(
        math.isfinite(float(v)) for v in fault_shift
    ):
        raise exceptions.StructureError(
            "fault_shift must be a finite 2-tuple (du, dv)."
        )
    slab = builders.build_slab(
        atoms, hkl, layers=layers, vacuum=vacuum, center=True
    )
    if slab.cell is None or len(slab) == 0:
        slab.metadata["representation_mode"] = rep_mode
        return slab

    layer_ids = slab.metadata.get("slab_layer_indices")
    if layer_ids is not None and len(layer_ids) == len(slab):
        split_lid = int(layers) // 2
        lower_z = [
            float(slab.positions[i, 2])
            for i, lid in enumerate(layer_ids)
            if lid < split_lid
        ]
        upper_z = [
            float(slab.positions[i, 2])
            for i, lid in enumerate(layer_ids)
            if lid >= split_lid
        ]
        z_cut = (
            0.5 * (max(lower_z) + min(upper_z))
            if (lower_z and upper_z)
            else float(np.median(slab.positions[:, 2]))
        )
        upper_mask = np.array([lid >= split_lid for lid in layer_ids])
    else:
        z_cut = float(np.median(slab.positions[:, 2]))
        upper_mask = slab.positions[:, 2] > z_cut

    du, dv = float(fault_shift[0]), float(fault_shift[1])
    delta_xy = du * slab.cell[0] + dv * slab.cell[1]
    new_pos = slab.positions.copy()
    new_pos[upper_mask] += delta_xy
    if rep_mode == "schematic":
        new_pos[upper_mask, 2] += 0.35

    faulted = builders.clone_atoms(
        slab, positions=new_pos, bonds=[]
    ).wrap_positions()
    faulted.metadata["representation_mode"] = rep_mode
    _record_defect_meta(
        faulted.metadata,
        {
            "kind": "stacking_fault",
            "hkl": (int(hkl[0]), int(hkl[1]), int(hkl[2])),
            "fault_shift": (du, dv),
            "fault_plane_z": float(z_cut),
            "layers": int(layers),
        },
    )
    return faulted


def _orient_slab_xy(slab: structure.AtomsData) -> structure.AtomsData:
    """Rotates a 2D slab so ``a || x`` and ``a x b || +z`` if needed."""
    if slab.cell is None or abs(float(np.linalg.det(slab.cell))) < 1e-12:
        raise exceptions.StructureError("Interface slab requires a valid cell.")
    if (
        abs(float(slab.cell[0, 1])) < 1e-9
        and abs(float(slab.cell[0, 2])) < 1e-9
        and abs(float(slab.cell[1, 2])) < 1e-9
        and float(slab.cell[0, 0]) > 0.0
        and float(slab.cell[1, 1]) > 0.0
    ):
        return slab
    v1, v2, v3 = slab.cell[0], slab.cell[1], slab.cell[2]
    e_x = v1 / float(np.linalg.norm(v1))
    e_z = np.cross(v1, v2)
    e_z /= float(np.linalg.norm(e_z))
    if float(np.dot(e_z, v3)) < 0.0:
        e_z = -e_z
    rot = np.vstack([e_x, np.cross(e_z, e_x), e_z])
    idx = np.arange(len(slab), dtype=np.int64)
    return builders.clone_atoms(
        slab,
        positions=slab.positions @ rot.T,
        cell=slab.cell @ rot.T,
        bonds=[],
        **builders.subset_per_atom_fields(slab, idx, rot_matrix=rot),
    )


def _stack_bilayer_positions(
    bot_pos: np.ndarray,
    top_pos: np.ndarray,
    gap_eff: float,
    vacuum: float,
) -> tuple[np.ndarray, float, float]:
    """Centers stacked ``bottom`` and ``top`` slabs separated by ``gap_eff``."""
    b_out = np.array(bot_pos, dtype=np.float64, copy=True)
    t_out = np.array(top_pos, dtype=np.float64, copy=True)
    zb_lo = float(np.min(b_out[:, 2])) if len(b_out) else 0.0
    zb_hi = float(np.max(b_out[:, 2])) if len(b_out) else 0.0
    zt_lo = float(np.min(t_out[:, 2])) if len(t_out) else 0.0
    zt_hi = float(np.max(t_out[:, 2])) if len(t_out) else 0.0
    t_bot = zb_hi - zb_lo
    b_out[:, 2] -= zb_lo
    t_out[:, 2] += (t_bot + gap_eff) - zt_lo
    t_tot = t_bot + gap_eff + (zt_hi - zt_lo)
    c_len = max(t_tot + vacuum, 1.0)
    z_shift = 0.5 * (c_len - t_tot)
    b_out[:, 2] += z_shift
    t_out[:, 2] += z_shift
    all_pos = (
        np.vstack([b_out, t_out])
        if (len(b_out) + len(t_out)) > 0
        else np.zeros((0, 3), dtype=np.float64)
    )
    return all_pos, c_len, float(z_shift + t_bot + 0.5 * gap_eff)


def build_coherent_interface(
    bottom_slab: structure.AtomsData,
    top_slab: structure.AtomsData,
    *,
    interface_gap: float = 2.2,
    vacuum: float = 12.0,
    strain_top: bool = True,
    mode: str = "atomistic",
) -> structure.AtomsData:
    """Stacks two slabs coherently, recording ``(exx, eyy, exy)`` mismatch."""
    rep_mode = _validate_mode(mode)
    if interface_gap <= 0.0 or not math.isfinite(interface_gap):
        raise exceptions.StructureError("interface_gap must be > 0 Angstrom.")
    if vacuum < 0.0 or not math.isfinite(vacuum):
        raise exceptions.StructureError("vacuum must be >= 0 Angstrom.")

    bot, top = _orient_slab_xy(bottom_slab), _orient_slab_xy(top_slab)
    if bot.cell is None or top.cell is None:
        raise exceptions.StructureError("Interface slabs require unit cells.")

    ab_bot, ab_top = bot.cell[:2, :2], top.cell[:2, :2]
    f_2d = (np.linalg.inv(ab_top) @ ab_bot).T
    eps_2d = 0.5 * (f_2d + f_2d.T) - np.eye(2, dtype=np.float64)
    mismatch = (
        float(eps_2d[0, 0]),
        float(eps_2d[1, 1]),
        float(eps_2d[0, 1]),
    )
    top_xy = (
        (top.positions[:, :2] @ np.linalg.inv(ab_top)) @ ab_bot
        if strain_top
        else top.positions[:, :2].copy()
    )
    gap_eff = float(interface_gap) + (0.6 if rep_mode == "schematic" else 0.0)
    all_pos, c_len, iface_z = _stack_bilayer_positions(
        bot.positions,
        np.column_stack([top_xy, top.positions[:, 2]]),
        gap_eff,
        float(vacuum),
    )
    out_cell = np.vstack(
        [
            [ab_bot[0, 0], ab_bot[0, 1], 0.0],
            [ab_bot[1, 0], ab_bot[1, 1], 0.0],
            [0.0, 0.0, c_len],
        ]
    )
    meta: dict[str, Any] = {
        "representation_mode": rep_mode,
        "epitaxial_mismatch": mismatch,
        "interface_plane_z": iface_z,
        "vacuum": float(vacuum),
    }
    max_mis = max(abs(v) for v in mismatch)
    if max_mis > 0.05:
        msg = (
            f"Coherent epitaxial mismatch ({max_mis:.1%}) exceeds 5.0%; "
            "consider a commensurate supercell match."
        )
        meta["defect_warnings"] = [msg]
        warnings.warn(msg, UserWarning, stacklevel=2)
    _record_defect_meta(
        meta,
        {
            "kind": "coherent_interface",
            "epitaxial_mismatch": mismatch,
            "strain_top": bool(strain_top),
            "interface_gap": float(interface_gap),
        },
    )
    lbls = ["substrate"] * len(bot) + ["film"] * len(top)
    return builders.clone_atoms(
        bot,
        symbols=[*bot.symbols, *top.symbols],
        positions=all_pos,
        cell=out_cell,
        pbc=(True, True, False),
        bonds=[],
        charges=None,
        velocities=None,
        forces=None,
        energies={},
        atom_labels=lbls if rep_mode == "schematic" else None,
        metadata=meta,
        occupancies=None,
        magnetic_moments=None,
        site_ids=np.arange(len(bot) + len(top), dtype=np.int64),
        selective_dynamics=None,
        site_species=None,
    ).wrap_positions()


def build_mirror_twin_boundary(
    atoms: structure.AtomsData,
    hkl: tuple[int, int, int],
    *,
    layers_per_grain: int = 4,
    merge_tol: float = 0.5,
    mode: str = "atomistic",
) -> structure.AtomsData:
    """Builds a symmetric mirror twin bicrystal across an ``(hkl)`` plane."""
    rep_mode = _validate_mode(mode)
    if layers_per_grain < 2:
        raise exceptions.StructureError("layers_per_grain must be >= 2.")
    if merge_tol < 0.0 or not math.isfinite(merge_tol):
        raise exceptions.StructureError("merge_tol must be >= 0.0 Angstrom.")

    grain_a = builders.build_slab(
        atoms, hkl, layers=layers_per_grain, vacuum=0.0, center=False
    )
    if grain_a.cell is None or len(grain_a) == 0:
        grain_a.metadata["representation_mode"] = rep_mode
        return grain_a

    pos_a = grain_a.positions.copy()
    z_twin = float(np.max(pos_a[:, 2]))
    pos_b = pos_a.copy()
    pos_b[:, 2] = 2.0 * z_twin - pos_b[:, 2]

    keep_b: list[int] = []
    for j_idx in range(len(grain_a)):
        diffs = pos_a - pos_b[j_idx][None, :]
        diffs_mic = geometry.minimum_image_vector(
            diffs, grain_a.cell, (True, True, False)
        )
        if float(np.min(np.linalg.norm(diffs_mic, axis=1))) > float(merge_tol):
            keep_b.append(j_idx)

    comb_pos = (
        np.vstack([pos_a, pos_b[keep_b]]) if keep_b else pos_a
    )
    comb_syms = [*grain_a.symbols, *(grain_a.symbols[j] for j in keep_b)]
    z_min, z_max = float(np.min(comb_pos[:, 2])), float(np.max(comb_pos[:, 2]))
    vac = 12.0
    c_len = max((z_max - z_min) + vac, 1.0)
    z_off = 0.5 * c_len - 0.5 * (z_min + z_max)
    comb_pos[:, 2] += z_off
    out_cell = grain_a.cell.copy()
    out_cell[2] = np.array([0.0, 0.0, c_len], dtype=np.float64)

    src_all = [*range(len(grain_a)), *keep_b]
    per_atom = builders.subset_per_atom_fields(grain_a, src_all)
    if rep_mode == "schematic":
        per_atom["atom_labels"] = [
            "twin_plane"
            if abs(float(p[2]) - (z_twin + z_off)) <= max(merge_tol, 0.15)
            else ("grain_A" if float(p[2]) < (z_twin + z_off) else "grain_B")
            for p in comb_pos
        ]

    meta = copy.deepcopy(grain_a.metadata)
    meta["representation_mode"] = rep_mode
    meta["vacuum"] = vac
    meta["twin_plane_z"] = float(z_twin + z_off)
    _record_defect_meta(
        meta,
        {
            "kind": "mirror_twin_boundary",
            "hkl": (int(hkl[0]), int(hkl[1]), int(hkl[2])),
            "layers_per_grain": int(layers_per_grain),
            "merged_twin_sites": len(grain_a) - len(keep_b),
        },
    )
    return builders.clone_atoms(
        grain_a,
        symbols=comb_syms,
        positions=comb_pos,
        cell=out_cell,
        pbc=(True, True, False),
        bonds=[],
        metadata=meta,
        site_ids=np.arange(len(comb_syms), dtype=np.int64),
        **per_atom,
    )


def _dislocation_basis(
    burgers_vector: Sequence[float],
    line_direction: Sequence[float],
    kind_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Resolves orthonormal Volterra frame ``(e_1, e_2, t_hat)`` and b parts."""
    b_vec = np.asarray(burgers_vector, dtype=np.float64)
    l_vec = np.asarray(line_direction, dtype=np.float64)
    if (
        b_vec.shape != (3,)
        or l_vec.shape != (3,)
        or not (np.all(np.isfinite(b_vec)) and np.all(np.isfinite(l_vec)))
    ):
        raise exceptions.StructureError(
            "burgers_vector and line_direction must be finite 3-vectors."
        )
    b_norm, l_norm = float(np.linalg.norm(b_vec)), float(np.linalg.norm(l_vec))
    if b_norm < 1e-12 or l_norm < 1e-12:
        raise exceptions.StructureError(
            "burgers_vector and line_direction must be non-zero."
        )
    t_hat = l_vec / l_norm
    b_screw = float(np.dot(b_vec, t_hat))
    b_edge_vec = b_vec - b_screw * t_hat
    b_edge = float(np.linalg.norm(b_edge_vec))
    if kind_key == "screw" and abs(b_screw) < 1e-8:
        raise exceptions.StructureError(
            "Screw dislocation burgers_vector cannot be orthogonal to line."
        )
    if kind_key == "edge" and b_edge < 1e-8:
        raise exceptions.StructureError(
            "Edge dislocation burgers_vector cannot be parallel to line."
        )
    if b_edge > 1e-10:
        e_1 = b_edge_vec / b_edge
    else:
        trial = (
            np.array([1.0, 0.0, 0.0])
            if abs(float(t_hat[0])) < 0.85
            else np.array([0.0, 1.0, 0.0])
        )
        e_1 = trial - float(np.dot(trial, t_hat)) * t_hat
        e_1 /= float(np.linalg.norm(e_1))
    return b_vec, e_1, np.cross(t_hat, e_1), t_hat, b_screw, b_edge


def _volterra_displacement(
    positions: np.ndarray,
    r_0: np.ndarray,
    basis: tuple[np.ndarray, np.ndarray, np.ndarray],
    b_parts: tuple[float, float],
    kind_key: str,
    nu_val: float,
    amp: float,
) -> np.ndarray:
    """Evaluates analytical screw/edge isotropic Volterra displacements."""
    e_1, e_2, t_hat = basis
    b_screw, b_edge = b_parts
    rel = positions - r_0[None, :]
    x_1, x_2 = rel @ e_1, rel @ e_2
    if np.any(x_1 * x_1 + x_2 * x_2 < 1e-12):
        x_1, x_2 = x_1 + 1e-4, x_2 + 1e-4
    r_sq = np.maximum(x_1 * x_1 + x_2 * x_2, 1e-8)
    theta = np.arctan2(x_2, x_1)

    n_pts = len(positions)
    u_1 = np.zeros(n_pts, dtype=np.float64)
    u_2 = np.zeros(n_pts, dtype=np.float64)
    u_3 = (
        (amp * b_screw / (2.0 * math.pi)) * theta
        if kind_key in ("screw", "mixed")
        else np.zeros(n_pts, dtype=np.float64)
    )
    if kind_key in ("edge", "mixed"):
        pref = amp * b_edge / (2.0 * math.pi)
        u_1 = pref * (theta + (x_1 * x_2) / (2.0 * (1.0 - nu_val) * r_sq))
        u_2 = -pref * (
            ((1.0 - 2.0 * nu_val) / (4.0 * (1.0 - nu_val))) * np.log(r_sq)
            + (x_1 * x_1 - x_2 * x_2) / (4.0 * (1.0 - nu_val) * r_sq)
        )
    return np.asarray(
        u_1[:, None] * e_1[None, :]
        + u_2[:, None] * e_2[None, :]
        + u_3[:, None] * t_hat[None, :],
        dtype=np.float64,
    )


def apply_dislocation_field(
    atoms: structure.AtomsData,
    burgers_vector: Sequence[float],
    *,
    line_direction: Sequence[float] = (0.0, 0.0, 1.0),
    core_point: Sequence[float] | None = None,
    kind: str = "screw",
    poisson_ratio: float = 0.30,
    mode: str = "atomistic",
) -> structure.AtomsData:
    """Applies an isotropic Volterra dislocation displacement field."""
    rep_mode = _validate_mode(mode)
    kind_key = kind.strip().lower()
    if kind_key not in ("screw", "edge", "mixed"):
        raise exceptions.StructureError(
            f"Unknown dislocation kind {kind!r}; expected 'screw', 'edge', "
            "or 'mixed'."
        )
    if not math.isfinite(poisson_ratio) or not -1.0 < poisson_ratio < 0.5:
        raise exceptions.StructureError(
            "Isotropic poisson_ratio must lie strictly within (-1.0, 0.5)."
        )
    b_vec, e_1, e_2, t_hat, b_screw, b_edge = _dislocation_basis(
        burgers_vector, line_direction, kind_key
    )
    if core_point is None:
        r_0 = (
            np.mean(atoms.positions, axis=0)
            if len(atoms) > 0
            else np.zeros(3, dtype=np.float64)
        )
    else:
        r_0 = np.asarray(core_point, dtype=np.float64)
        if r_0.shape != (3,) or not np.all(np.isfinite(r_0)):
            raise exceptions.StructureError("core_point must be finite (3,).")

    disp = _volterra_displacement(
        atoms.positions,
        r_0,
        (e_1, e_2, t_hat),
        (b_screw, b_edge),
        kind_key,
        float(poisson_ratio),
        1.6 if rep_mode == "schematic" else 1.0,
    )
    new_pbc = list(atoms.pbc)
    def_warns = list(atoms.metadata.get("defect_warnings", []))
    if atoms.cell is not None and any(atoms.pbc):
        disabled = [
            ax
            for ax in range(3)
            if atoms.pbc[ax]
            and float(
                np.linalg.norm(
                    atoms.cell[ax]
                    - float(np.dot(atoms.cell[ax], t_hat)) * t_hat
                )
            )
            > 1e-6
        ]
        for ax in disabled:
            new_pbc[ax] = False
        if disabled:
            def_warns.append(
                "Disabled lateral PBC along axes "
                f"{tuple(disabled)} due to single-dislocation Volterra "
                "branch-cut discontinuity."
            )

    meta = copy.deepcopy(atoms.metadata)
    meta["representation_mode"] = rep_mode
    if def_warns:
        meta["defect_warnings"] = def_warns
    _record_defect_meta(
        meta,
        {
            "kind": f"{kind_key}_dislocation",
            "burgers_vector": tuple(float(v) for v in b_vec),
            "line_direction": tuple(float(v) for v in t_hat),
            "poisson_ratio": float(poisson_ratio),
        },
    )
    return builders.clone_atoms(
        atoms,
        positions=atoms.positions + disp,
        pbc=(bool(new_pbc[0]), bool(new_pbc[1]), bool(new_pbc[2])),
        bonds=[],
        metadata=meta,
    )
