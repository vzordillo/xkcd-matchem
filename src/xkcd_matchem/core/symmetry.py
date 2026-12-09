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
"""Pure-NumPy crystallographic symmetry analysis and cell standardization."""

from __future__ import annotations

import collections
from collections.abc import Sequence
import dataclasses
import functools
import itertools
import math
from typing import Any

import numpy as np

from xkcd_matchem.core import exceptions
from xkcd_matchem.core import geometry
from xkcd_matchem.core import structure
from xkcd_matchem.data import spacegroups


@dataclasses.dataclass(frozen=True)
class SymmetryDataset:
    """Crystallographic symmetry classification and site-equivalence orbits.

    Attributes:
      crystal_system: Lowercase crystal system (``"triclinic"`` to ``"cubic"``).
      point_group: Crystallographic point-group Hermann-Mauguin symbol.
      centering: Lattice centering letter (``"P"``, ``"A"``, ``"B"``, ``"C"``,
        ``"I"``, ``"F"``, or ``"R"``).
      space_group_number: International Tables number (``1..230``) or ``None``.
      space_group_symbol: Canonical Hermann-Mauguin symbol or ``None``.
      rotations: Integer fractional rotation matrices ``(N_ops, 3, 3)``.
      translations: Fractional translation vectors ``(N_ops, 3)`` in ``[0, 1)``.
      equivalent_atoms: Canonical orbit representative indices ``(N_atoms,)``.
      site_multiplicities: Symmetry orbit sizes per atom ``(N_atoms,)``.
      wyckoff_multiplicities: Multiplicity + orbit letter tags per atom.
    """

    crystal_system: str
    point_group: str
    centering: str
    space_group_number: int | None
    space_group_symbol: str | None
    rotations: np.ndarray
    translations: np.ndarray
    equivalent_atoms: np.ndarray
    site_multiplicities: np.ndarray
    wyckoff_multiplicities: list[str]


_CENTERING_PRIMITIVE_COLS: dict[str, np.ndarray] = {
    "P": np.eye(3, dtype=np.float64),
    "A": np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.5, -0.5], [0.0, 0.5, 0.5]],
        dtype=np.float64,
    ),
    "B": np.array(
        [[0.5, 0.0, -0.5], [0.0, 1.0, 0.0], [0.5, 0.0, 0.5]],
        dtype=np.float64,
    ),
    "C": np.array(
        [[0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    ),
    "I": np.array(
        [[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 0.5]],
        dtype=np.float64,
    ),
    "F": np.array(
        [[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
        dtype=np.float64,
    ),
    "R": np.array(
        [
            [2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0],
            [1.0 / 3.0, 1.0 / 3.0, -2.0 / 3.0],
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        ],
        dtype=np.float64,
    ),
}


def _require_valid_cell(
    atoms: structure.AtomsData,
    tol_param: float,
) -> np.ndarray:
    """Validates positive tolerance and returns non-singular ``(3, 3)`` cell."""
    if not math.isfinite(tol_param) or tol_param <= 0.0:
        raise exceptions.StructureError(
            f"Symmetry tolerance must be finite and > 0, got {tol_param!r}."
        )
    if atoms.cell is None:
        raise exceptions.StructureError(
            "Crystallographic symmetry analysis requires a 3D unit cell."
        )
    cell = np.asarray(atoms.cell, dtype=np.float64)
    if cell.shape != (3, 3) or abs(float(np.linalg.det(cell))) < 1e-12:
        raise exceptions.StructureError(
            "Unit cell matrix is singular (zero volume)."
        )
    return cell


def _clean_frac(frac: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Wraps fractional coordinates into ``[0, 1)`` snapping boundary noise."""
    out = np.asarray(np.mod(frac, 1.0), dtype=np.float64)
    out[np.isclose(out, 1.0, rtol=0.0, atol=tol)] = 0.0
    out[np.isclose(out, 0.0, rtol=0.0, atol=tol)] = 0.0
    return out


def _niggli_metrics(
    cell: np.ndarray,
) -> tuple[float, float, float, float, float, float]:
    """Computes Krivy-Gruber metric invariants ``(A, B, C, xi, eta, zeta)``."""
    gram = cell @ cell.T
    return (
        float(gram[0, 0]),
        float(gram[1, 1]),
        float(gram[2, 2]),
        float(2.0 * gram[1, 2]),
        float(2.0 * gram[0, 2]),
        float(2.0 * gram[0, 1]),
    )


def _niggli_sign_step(
    xi: float,
    eta: float,
    zeta: float,
    eps_g: float,
) -> tuple[int, int, int]:
    """Computes unimodular row-sign multipliers for Krivy-Gruber Steps 3 & 4."""
    signs = [
        1 if val > eps_g else (-1 if val < -eps_g else 0)
        for val in (xi, eta, zeta)
    ]
    l_s, m_s, n_s = signs[0], signs[1], signs[2]
    if l_s * m_s * n_s == 1:
        return (
            -1 if l_s == -1 else 1,
            -1 if m_s == -1 else 1,
            -1 if n_s == -1 else 1,
        )
    mult = [1, 1, 1]
    zero_idx: int | None = None
    for idx, s_val in enumerate(signs):
        if s_val == 1:
            mult[idx] = -1
        elif s_val == 0:
            zero_idx = idx
    if mult[0] * mult[1] * mult[2] == -1 and zero_idx is not None:
        mult[zero_idx] = -1
    return (mult[0], mult[1], mult[2])


def _niggli_matrix_with_transform(
    cell: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduces a ``(3, 3)`` row lattice matrix via Krivy-Gruber algorithm."""
    red_lll, u_mat = geometry.lll_reduce_with_transform(cell)
    if float(np.linalg.det(red_lll)) < 0.0:
        u_mat[0] = -u_mat[0]
    vol = abs(float(np.linalg.det(cell)))
    eps_g = float(eps) * math.pow(vol, 2.0 / 3.0)

    def _lt(x: float, y: float) -> bool:
        return bool(x < y - eps_g)

    def _gt(x: float, y: float) -> bool:
        return bool(x > y + eps_g)

    def _eq(x: float, y: float) -> bool:
        return bool(abs(x - y) <= eps_g)

    for _ in range(250):
        cur = u_mat.astype(np.float64) @ cell
        a_m, b_m, c_m, xi, eta, zeta = _niggli_metrics(cur)
        if _gt(a_m, b_m) or (_eq(a_m, b_m) and _gt(abs(xi), abs(eta))):
            u_mat = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]]) @ u_mat
            continue
        if _gt(b_m, c_m) or (_eq(b_m, c_m) and _gt(abs(eta), abs(zeta))):
            u_mat = np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]]) @ u_mat
            continue
        s0, s1, s2 = _niggli_sign_step(xi, eta, zeta, eps_g)
        if (s0, s1, s2) != (1, 1, 1):
            u_mat = np.diag([s0, s1, s2]) @ u_mat
            cur = u_mat.astype(np.float64) @ cell
            a_m, b_m, c_m, xi, eta, zeta = _niggli_metrics(cur)
        if (
            _gt(abs(xi), b_m)
            or (_eq(xi, b_m) and _lt(2.0 * eta, zeta))
            or (_eq(xi, -b_m) and _lt(zeta, 0.0))
        ):
            sgn = 1 if xi >= 0.0 else -1
            u_mat[2] -= sgn * u_mat[1]
            continue
        if (
            _gt(abs(eta), a_m)
            or (_eq(eta, a_m) and _lt(2.0 * xi, zeta))
            or (_eq(eta, -a_m) and _lt(zeta, 0.0))
        ):
            sgn = 1 if eta >= 0.0 else -1
            u_mat[2] -= sgn * u_mat[0]
            continue
        if (
            _gt(abs(zeta), a_m)
            or (_eq(zeta, a_m) and _lt(2.0 * xi, eta))
            or (_eq(zeta, -a_m) and _lt(eta, 0.0))
        ):
            sgn = 1 if zeta >= 0.0 else -1
            u_mat[1] -= sgn * u_mat[0]
            continue
        sum_all = xi + eta + zeta + a_m + b_m
        if _lt(sum_all, 0.0) or (
            _eq(sum_all, 0.0) and _gt(2.0 * (a_m + eta) + zeta, 0.0)
        ):
            u_mat[2] += u_mat[0] + u_mat[1]
            continue
        break
    niggli_cell = u_mat.astype(np.float64) @ cell
    return niggli_cell, u_mat


def niggli_reduce(
    atoms: structure.AtomsData,
    *,
    eps: float = 1e-5,
) -> structure.AtomsData:
    """Reduces a periodic unit cell to its canonical Krivy-Gruber Niggli cell.

    Args:
      atoms: Input crystal structure with a non-singular ``(3, 3)`` unit cell.
      eps: Dimensionless metric tolerance scaled by ``V^(2/3)``.

    Returns:
      Copy of ``atoms`` with Niggli-reduced cell and wrapped atomic positions.
    """
    cell = _require_valid_cell(atoms, eps)
    niggli_cell, _ = _niggli_matrix_with_transform(cell, eps=eps)
    out = atoms.copy()
    out.cell = niggli_cell
    if len(out) > 0:
        frac = _clean_frac(atoms.positions @ np.linalg.inv(niggli_cell))
        out.positions = frac @ niggli_cell
    return out


def _site_signatures(
    atoms: structure.AtomsData,
) -> list[tuple[tuple[str, float], ...]]:
    """Builds hashable chemical/occupancy signatures for every site."""
    n_atoms = len(atoms)
    sp_list = atoms.site_species
    if sp_list is not None:
        return [
            tuple(sorted((sym, round(float(w), 4)) for sym, w in sp.items()))
            for sp in sp_list
        ]
    if atoms.occupancies is not None:
        return [
            ((atoms.symbols[i], round(float(atoms.occupancies[i]), 4)),)
            for i in range(n_atoms)
        ]
    return [((sym, 1.0),) for sym in atoms.symbols]


class _VoxelMatcher:
    """Fast O(N) periodic coordinate matcher in a Niggli-reduced basis."""

    def __init__(
        self,
        frac_niggli: np.ndarray,
        niggli_cell: np.ndarray,
        signatures: Sequence[tuple[tuple[str, float], ...]],
        symprec: float,
    ) -> None:
        self.frac = _clean_frac(frac_niggli)
        self.cell = niggli_cell
        self.sigs = list(signatures)
        self.symprec = symprec
        self.symprec_sq = symprec * symprec
        self.n_atoms = len(self.sigs)
        inv_cell = np.linalg.inv(niggli_cell)
        col_norms = np.linalg.norm(inv_cell, axis=0)
        divs = np.floor(1.0 / np.maximum(2.5 * symprec * col_norms, 1e-6))
        self.grid = np.clip(divs.astype(np.int64), 1, 32)
        self.buckets: dict[tuple[Any, int, int, int], list[int]] = {}
        if self.n_atoms > 0:
            ijk = (
                np.floor(self.frac * self.grid[None, :]).astype(np.int64)
                % self.grid[None, :]
            )
            for idx in range(self.n_atoms):
                key = (
                    self.sigs[idx],
                    int(ijk[idx, 0]),
                    int(ijk[idx, 1]),
                    int(ijk[idx, 2]),
                )
                self.buckets.setdefault(key, []).append(idx)

    def match_mapping(
        self,
        rot_n: np.ndarray,
        trans_n: np.ndarray,
        probe_indices: Sequence[int] | None = None,
    ) -> np.ndarray | None:
        """Returns mapped index array ``perm`` if ``(rot_n, trans_n)`` holds."""
        if self.n_atoms == 0:
            return np.zeros((0,), dtype=np.int64)
        if probe_indices is not None:
            for p_idx in probe_indices:
                mapped_p = _clean_frac(rot_n @ self.frac[p_idx] + trans_n)
                if self._find_single(mapped_p, self.sigs[p_idx]) < 0:
                    return None
        mapped = _clean_frac(self.frac @ rot_n.T + trans_n[None, :])
        perm = np.empty(self.n_atoms, dtype=np.int64)
        used = np.zeros(self.n_atoms, dtype=bool)
        for idx in range(self.n_atoms):
            hit = self._find_single(mapped[idx], self.sigs[idx])
            if hit < 0 or used[hit]:
                return None
            used[hit] = True
            perm[idx] = hit
        return perm

    def _find_single(
        self,
        f_pt: np.ndarray,
        sig: tuple[tuple[str, float], ...],
    ) -> int:
        """Finds unique matching site within ``symprec`` via 27-voxel lookup."""
        gx, gy, gz = (
            int(self.grid[0]),
            int(self.grid[1]),
            int(self.grid[2]),
        )
        bx = int(math.floor(float(f_pt[0]) * gx)) % gx
        by = int(math.floor(float(f_pt[1]) * gy)) % gy
        bz = int(math.floor(float(f_pt[2]) * gz)) % gz
        rx = range(gx) if gx <= 3 else ((bx - 1) % gx, bx, (bx + 1) % gx)
        ry = range(gy) if gy <= 3 else ((by - 1) % gy, by, (by + 1) % gy)
        rz = range(gz) if gz <= 3 else ((bz - 1) % gz, bz, (bz + 1) % gz)
        best_idx = -1
        best_d2 = self.symprec_sq
        for ix in rx:
            for iy in ry:
                for iz in rz:
                    cand_list = self.buckets.get((sig, ix, iy, iz))
                    if not cand_list:
                        continue
                    for c_idx in cand_list:
                        df = f_pt - self.frac[c_idx]
                        df -= np.round(df)
                        dv = df @ self.cell
                        d2 = float(np.dot(dv, dv))
                        if d2 <= best_d2:
                            best_d2 = d2
                            best_idx = c_idx
        return best_idx


def _find_pure_translations(
    matcher: _VoxelMatcher,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Finds all pure lattice translations ``(t_list, perm_list)`` in Niggli."""
    if matcher.n_atoms <= 1:
        return [np.zeros(3, dtype=np.float64)], [
            np.arange(matcher.n_atoms, dtype=np.int64)
        ]
    by_sig: dict[tuple[tuple[str, float], ...], list[int]] = {}
    for idx, sig in enumerate(matcher.sigs):
        by_sig.setdefault(sig, []).append(idx)
    rarest = min(by_sig.values(), key=len)
    anchor = rarest[0]
    probe = [
        rarest[k]
        for k in np.linspace(
            0, len(rarest) - 1, min(8, len(rarest)), dtype=int
        )
    ]
    ident = np.eye(3, dtype=np.float64)
    trans_out: list[np.ndarray] = [np.zeros(3, dtype=np.float64)]
    perms_out: list[np.ndarray] = [np.arange(matcher.n_atoms, dtype=np.int64)]
    for cand_j in rarest[1:]:
        t_cand = _clean_frac(matcher.frac[cand_j] - matcher.frac[anchor])
        perm = matcher.match_mapping(ident, t_cand, probe_indices=probe)
        if perm is not None:
            # Refine translation by averaging periodic displacements across N
            df = matcher.frac[perm] - matcher.frac - t_cand[None, :]
            df -= np.round(df)
            t_refined = _clean_frac(t_cand + np.mean(df, axis=0))
            trans_out.append(t_refined)
            perms_out.append(perm)
    return trans_out, perms_out


def find_primitive_cell(
    atoms: structure.AtomsData,
    *,
    symprec: float = 1e-3,
) -> structure.AtomsData:
    """Reduces a centered or supercell crystal to its smallest primitive cell.

    Args:
      atoms: Input periodic crystal structure.
      symprec: Cartesian symmetry tolerance in Angstrom.

    Returns:
      Niggli-reduced primitive ``AtomsData`` preserving canonical ``site_ids``.
    """
    cell = _require_valid_cell(atoms, symprec)
    niggli_cell, _ = _niggli_matrix_with_transform(cell)
    if len(atoms) <= 1:
        return niggli_reduce(atoms)
    frac_n = _clean_frac(atoms.positions @ np.linalg.inv(niggli_cell))
    sigs = _site_signatures(atoms)
    matcher = _VoxelMatcher(frac_n, niggli_cell, sigs, symprec)
    pure_trans, _ = _find_pure_translations(matcher)
    k_mult = len(pure_trans)
    if k_mult <= 1 or len(atoms) % k_mult != 0:
        return niggli_reduce(atoms)

    prim_cell = _select_sublattice_basis(niggli_cell, pure_trans, symprec)
    if prim_cell is None:
        return niggli_reduce(atoms)
    prim_cell, _ = _niggli_matrix_with_transform(prim_cell)
    return _collapse_atoms_onto_cell(atoms, prim_cell, k_mult, symprec)


def _select_sublattice_basis(
    niggli_cell: np.ndarray,
    pure_trans: Sequence[np.ndarray],
    symprec: float,
) -> np.ndarray | None:
    """Selects 3 shortest sublattice vectors spanning volume ``V_0 / K``."""
    vol_target = abs(float(np.linalg.det(niggli_cell))) / len(pure_trans)
    shifts = np.array(
        list(itertools.product((-1, 0, 1), repeat=3)), dtype=np.float64
    )
    cand_vecs: list[np.ndarray] = []
    for t_vec in pure_trans:
        pts = (t_vec[None, :] + shifts) @ niggli_cell
        norms = np.linalg.norm(pts, axis=1)
        for pt, nrm in zip(pts, norms, strict=True):
            if nrm > max(symprec * 2.0, 1e-4):
                cand_vecs.append(pt)
    cand_vecs.sort(key=lambda v: float(np.dot(v, v)))
    # Deduplicate candidate Cartesian vectors within symprec
    uniq: list[np.ndarray] = []
    for vec in cand_vecs:
        if not any(
            float(np.linalg.norm(vec - u_v)) <= symprec * 2.0 for u_v in uniq
        ):
            uniq.append(vec)
        if len(uniq) >= 48:
            break
    if len(uniq) < 3:
        return None
    p0 = uniq[0]
    p1: np.ndarray | None = None
    p1_idx = 0
    for idx in range(1, len(uniq)):
        if float(np.linalg.norm(np.cross(p0, uniq[idx]))) > 1e-4:
            p1 = uniq[idx]
            p1_idx = idx
            break
    if p1 is None:
        return None
    cross_01 = np.cross(p0, p1)
    for idx in range(p1_idx + 1, len(uniq)):
        det_val = float(np.dot(cross_01, uniq[idx]))
        if abs(abs(det_val) - vol_target) <= 0.02 * vol_target:
            p2 = uniq[idx] if det_val > 0.0 else -uniq[idx]
            return np.vstack([p0, p1, p2])
    return None


def _collapse_atoms_onto_cell(
    atoms: structure.AtomsData,
    prim_cell: np.ndarray,
    k_mult: int,
    symprec: float,
) -> structure.AtomsData:
    """Merges translationally equivalent sites into ``prim_cell``."""
    frac_p = _clean_frac(atoms.positions @ np.linalg.inv(prim_cell))
    sigs = _site_signatures(atoms)
    n_atoms = len(atoms)
    assigned = np.zeros(n_atoms, dtype=bool)
    clusters: list[list[int]] = []
    tol_sq = (2.5 * symprec) ** 2
    for i_idx in range(n_atoms):
        if assigned[i_idx]:
            continue
        group = [i_idx]
        assigned[i_idx] = True
        for j_idx in range(i_idx + 1, n_atoms):
            if assigned[j_idx] or sigs[j_idx] != sigs[i_idx]:
                continue
            df = frac_p[j_idx] - frac_p[i_idx]
            df -= np.round(df)
            dv = df @ prim_cell
            if float(np.dot(dv, dv)) <= tol_sq:
                assigned[j_idx] = True
                group.append(j_idx)
        clusters.append(group)
    if len(clusters) * k_mult != n_atoms:
        return niggli_reduce(atoms)

    base_sids = (
        np.arange(n_atoms, dtype=np.int64)
        if atoms.site_ids is None
        else atoms.site_ids
    )
    rep_indices: list[int] = []
    avg_fracs: list[np.ndarray] = []
    for grp in clusters:
        rep = min(grp, key=lambda idx: int(base_sids[idx]))
        rep_indices.append(rep)
        f0 = frac_p[rep]
        rel = frac_p[grp] - f0[None, :]
        rel -= np.round(rel)
        avg_fracs.append(_clean_frac(f0 + np.mean(rel, axis=0)))

    order = np.argsort([int(base_sids[r]) for r in rep_indices])
    reps = [rep_indices[int(k)] for k in order]
    frac_out = np.vstack([avg_fracs[int(k)] for k in order])
    return _slice_atoms_with_cell(atoms, reps, frac_out @ prim_cell, prim_cell)


def _slice_atoms_with_cell(
    atoms: structure.AtomsData,
    indices: list[int],
    positions: np.ndarray,
    cell: np.ndarray,
    *,
    reset_site_ids: bool = False,
) -> structure.AtomsData:
    """Builds a derived ``AtomsData`` subset preserving per-site arrays."""
    meta = {
        k: v
        for k, v in atoms.metadata.items()
        if k
        not in (
            "site_ids",
            "selective_dynamics",
            "site_species",
            "occupancies",
            "source_indices",
            "is_boundary_image",
            "canonical_site_ids",
        )
    }
    raw_sp = atoms.site_species
    if raw_sp is not None:
        meta["site_species"] = [dict(raw_sp[i]) for i in indices]
    base_sids = (
        np.arange(len(atoms), dtype=np.int64)
        if atoms.site_ids is None
        else atoms.site_ids
    )
    sids_out = (
        np.arange(len(indices), dtype=np.int64)
        if reset_site_ids
        else base_sids[indices].copy()
    )
    return structure.AtomsData(
        symbols=[atoms.symbols[i] for i in indices],
        positions=positions,
        cell=cell.copy(),
        pbc=atoms.pbc,
        charges=(
            atoms.charges[indices].copy() if atoms.charges is not None else None
        ),
        velocities=(
            atoms.velocities[indices].copy()
            if atoms.velocities is not None
            else None
        ),
        forces=(
            atoms.forces[indices].copy() if atoms.forces is not None else None
        ),
        atom_labels=(
            [atoms.atom_labels[i] for i in indices]
            if atoms.atom_labels is not None
            else None
        ),
        metadata=meta,
        occupancies=(
            atoms.occupancies[indices].copy()
            if atoms.occupancies is not None
            else None
        ),
        magnetic_moments=(
            atoms.magnetic_moments[indices].copy()
            if atoms.magnetic_moments is not None
            else None
        ),
        site_ids=sids_out,
        selective_dynamics=(
            atoms.selective_dynamics[indices].copy()
            if atoms.selective_dynamics is not None
            else None
        ),
    )


def _rotational_order(rot_int: np.ndarray) -> int:
    """Returns proper rotational order in ``{1, 2, 3, 4, 6}`` or ``0``."""
    det = int(round(float(np.linalg.det(rot_int))))
    if det not in (-1, 1):
        return 0
    r_prop = rot_int if det == 1 else -rot_int
    cur = np.eye(3, dtype=np.int64)
    for order in range(1, 7):
        cur = cur @ r_prop
        if np.array_equal(cur, np.eye(3, dtype=np.int64)):
            return order if order in (1, 2, 3, 4, 6) else 0
    return 0


def _candidate_lattice_rotations(
    niggli_cell: np.ndarray,
    symprec: float,
) -> list[np.ndarray]:
    """Enumerates unimodular integer rotations preserving Niggli metric ``G``.

    Note: ``f' = R @ f`` corresponds to ``R.T @ G @ R == G``, so columns of
    ``R`` are integer vectors whose Cartesian norms/dots match ``G``.
    """
    gram = niggli_cell @ niggli_cell.T
    g_inv = np.linalg.inv(gram)
    lengths = np.sqrt(np.diag(gram))
    l_max = float(np.max(lengths)) + 2.0 * symprec
    bounds = [
        min(3, int(math.ceil(l_max * math.sqrt(float(dg)) + 1e-6)))
        for dg in np.maximum(np.diag(g_inv), 0.0)
    ]
    grid = np.array(
        list(
            itertools.product(
                *(range(-b, b + 1) for b in bounds)
            )
        ),
        dtype=np.int64,
    )
    cart_vecs = grid.astype(np.float64) @ niggli_cell
    norms = np.linalg.norm(cart_vecs, axis=1)
    len_tol = max(2.0 * symprec, 1e-3 * float(np.min(lengths)))

    col_pools: list[np.ndarray] = [
        grid[np.abs(norms - lengths[col_j]) <= len_tol] for col_j in range(3)
    ]
    candidates: list[np.ndarray] = []
    for c0 in col_pools[0]:
        v0 = c0.astype(np.float64) @ niggli_cell
        for c1 in col_pools[1]:
            v1 = c1.astype(np.float64) @ niggli_cell
            dot_tol_01 = len_tol * (lengths[0] + lengths[1])
            if abs(float(np.dot(v0, v1)) - float(gram[0, 1])) > dot_tol_01:
                continue
            for c2 in col_pools[2]:
                v2 = c2.astype(np.float64) @ niggli_cell
                if (
                    abs(float(np.dot(v0, v2)) - float(gram[0, 2]))
                    > len_tol * (lengths[0] + lengths[2])
                    or abs(float(np.dot(v1, v2)) - float(gram[1, 2]))
                    > len_tol * (lengths[1] + lengths[2])
                ):
                    continue
                rmat = np.column_stack([c0, c1, c2])
                if _rotational_order(rmat) > 0:
                    candidates.append(rmat)
    return candidates


def _coset_anchor_targets(
    sigs: Sequence[tuple[tuple[str, float], ...]],
    pure_perms: Sequence[np.ndarray],
) -> tuple[int, list[int], list[int]]:
    """Selects anchor site, coset representatives, and probe indices."""
    by_sig: dict[tuple[tuple[str, float], ...], list[int]] = {}
    for idx, sig in enumerate(sigs):
        by_sig.setdefault(sig, []).append(idx)
    rarest = min(by_sig.values(), key=len)
    orbit_visited: set[int] = set()
    coset_targets: list[int] = []
    for cand_j in rarest:
        if cand_j not in orbit_visited:
            coset_targets.append(cand_j)
            for p_perm in pure_perms:
                orbit_visited.add(int(p_perm[cand_j]))
    probe = [
        rarest[k]
        for k in np.linspace(
            0, len(rarest) - 1, min(8, len(rarest)), dtype=int
        )
    ]
    return rarest[0], coset_targets, probe


def _discover_niggli_operations(
    niggli_cell: np.ndarray,
    frac_n: np.ndarray,
    sigs: Sequence[tuple[tuple[str, float], ...]],
    symprec: float,
) -> tuple[
    list[tuple[np.ndarray, np.ndarray]],
    list[np.ndarray],
    list[np.ndarray],
]:
    """Finds ``(R_N, t_N)`` operations, atom permutations, and pure shifts."""
    cand_rots = _candidate_lattice_rotations(niggli_cell, symprec)
    if len(frac_n) == 0:
        z_t = np.zeros(3, dtype=np.float64)
        return (
            [(r, z_t.copy()) for r in cand_rots],
            [np.zeros((0,), dtype=np.int64) for _ in cand_rots],
            [z_t],
        )

    matcher = _VoxelMatcher(frac_n, niggli_cell, sigs, symprec)
    pure_trans, pure_perms = _find_pure_translations(matcher)
    anchor, coset_targets, probe = _coset_anchor_targets(sigs, pure_perms)
    ops_out: list[tuple[np.ndarray, np.ndarray]] = []
    perms_out: list[np.ndarray] = []
    for r_mat in cand_rots:
        if np.array_equal(r_mat, np.eye(3, dtype=np.int64)):
            for t_p, p_p in zip(pure_trans, pure_perms, strict=True):
                ops_out.append((r_mat.copy(), t_p.copy()))
                perms_out.append(p_p)
            continue
        r_f = r_mat.astype(np.float64)
        rot_anchor = r_f @ matcher.frac[anchor]
        for cand_j in coset_targets:
            t_try = _clean_frac(matcher.frac[cand_j] - rot_anchor)
            perm0 = matcher.match_mapping(r_f, t_try, probe_indices=probe)
            if perm0 is not None:
                df = (
                    matcher.frac[perm0]
                    - (matcher.frac @ r_f.T + t_try[None, :])
                )
                df -= np.round(df)
                t0 = _clean_frac(t_try + np.mean(df, axis=0))
                for t_p, p_p in zip(pure_trans, pure_perms, strict=True):
                    ops_out.append((r_mat.copy(), _clean_frac(t0 + t_p)))
                    perms_out.append(p_p[perm0])
                break
    return ops_out, perms_out, pure_trans


@functools.lru_cache(maxsize=1)
def _point_group_signature_table() -> dict[
    tuple[tuple[tuple[int, int], int], ...], tuple[str, str]
]:
    """Maps ``(det, trace)`` histograms to ``(point_group, crystal_system)``."""
    table: dict[tuple[tuple[tuple[int, int], int], ...], tuple[str, str]] = {}
    for sg_num in range(1, 231):
        info = spacegroups.get_space_group_info(sg_num)
        ops = spacegroups.space_group_operations(sg_num)
        distinct: dict[tuple[int, ...], np.ndarray] = {}
        for r_mat, _ in ops:
            rk = tuple(int(round(v)) for v in r_mat.ravel())
            distinct[rk] = r_mat
        hist = tuple(
            sorted(
                collections.Counter(
                    (
                        int(round(float(np.linalg.det(r)))),
                        int(round(float(np.trace(r)))),
                    )
                    for r in distinct.values()
                ).items()
            )
        )
        table[hist] = (info.point_group, info.crystal_system)
    return table


def _classify_point_group(
    rotations: Sequence[np.ndarray],
) -> tuple[str, str]:
    """Determines ``(point_group, crystal_system)`` from rotation matrices."""
    distinct: dict[tuple[int, ...], np.ndarray] = {}
    for r_mat in rotations:
        rk = tuple(int(v) for v in r_mat.ravel())
        distinct[rk] = r_mat
    hist = tuple(
        sorted(
            collections.Counter(
                (
                    int(round(float(np.linalg.det(r)))),
                    int(round(float(np.trace(r)))),
                )
                for r in distinct.values()
            ).items()
        )
    )
    return _point_group_signature_table().get(hist, ("1", "triclinic"))


def _smith_normal_form_int(
    mat_in: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes integer Smith Normal Form ``D = U @ A @ V`` for small ``A``."""
    a_mat = np.array(mat_in, dtype=np.int64, copy=True)
    m_rows, n_cols = a_mat.shape
    u_mat = np.eye(m_rows, dtype=np.int64)
    v_mat = np.eye(n_cols, dtype=np.int64)
    limit = min(m_rows, n_cols)
    for k in range(limit):
        for _ in range(200):
            sub = np.abs(a_mat[k:, k:])
            nz = np.argwhere(sub > 0)
            if len(nz) == 0:
                return a_mat, u_mat, v_mat
            vals = [int(sub[r, c]) for r, c in nz]
            best = nz[int(np.argmin(vals))]
            pr, pc = k + int(best[0]), k + int(best[1])
            if pr != k:
                a_mat[[k, pr]] = a_mat[[pr, k]]
                u_mat[[k, pr]] = u_mat[[pr, k]]
            if pc != k:
                a_mat[:, [k, pc]] = a_mat[:, [pc, k]]
                v_mat[:, [k, pc]] = v_mat[:, [pc, k]]
            if a_mat[k, k] < 0:
                a_mat[k] = -a_mat[k]
                u_mat[k] = -u_mat[k]
            piv = int(a_mat[k, k])
            changed = False
            for r in range(k + 1, m_rows):
                if a_mat[r, k] != 0:
                    q = int(a_mat[r, k] // piv)
                    a_mat[r] -= q * a_mat[k]
                    u_mat[r] -= q * u_mat[k]
                    if a_mat[r, k] != 0:
                        changed = True
            for c in range(k + 1, n_cols):
                if a_mat[k, c] != 0:
                    q = int(a_mat[k, c] // piv)
                    a_mat[:, c] -= q * a_mat[:, k]
                    v_mat[:, c] -= q * v_mat[:, k]
                    if a_mat[k, c] != 0:
                        changed = True
            if changed:
                continue
            rem = a_mat[k + 1 :, k + 1 :] % piv
            bad = np.argwhere(rem != 0)
            if len(bad) > 0:
                br = k + 1 + int(bad[0, 0])
                a_mat[k] += a_mat[br]
                u_mat[k] += u_mat[br]
                continue
            break
    return a_mat, u_mat, v_mat


def _detect_centering_letter(pure_trans: Sequence[np.ndarray]) -> str | None:
    """Identifies standard centering symbol from pure translations in cell."""
    got = {
        tuple(int(round(float(v) * 12.0)) % 12 for v in _clean_frac(t))
        for t in pure_trans
    }
    for letter, vecs in spacegroups.CENTERING_VECTORS.items():
        ref = {
            tuple(int(round(float(v) * 12.0)) % 12 for v in cvec)
            for cvec in vecs
        }
        if got == ref:
            return letter
    return None


def _solve_snf_shift(
    a_stack: np.ndarray,
    rhs_vec: np.ndarray,
    b_col: np.ndarray,
    tol: float,
) -> np.ndarray | None:
    """Solves ``A @ u = rhs (mod 1)`` via integer Smith Normal Form."""
    d_mat, u_mat, v_mat = _smith_normal_form_int(a_stack)
    c_vec = u_mat.astype(np.float64) @ rhs_vec
    y_sol = np.zeros(3, dtype=np.float64)
    for row_i, c_val in enumerate(c_vec):
        d_val = int(d_mat[row_i, row_i]) if row_i < 3 else 0
        rem = float(c_val) - round(float(c_val))
        if d_val == 0:
            if abs(rem) > tol:
                return None
        else:
            y_sol[row_i] = rem / d_val
    return _clean_frac(b_col @ (v_mat.astype(np.float64) @ y_sol))


def _match_ops_to_ita_setting(
    ops: Sequence[tuple[np.ndarray, np.ndarray]],
    ita_ops: Sequence[tuple[np.ndarray, np.ndarray]],
    centering: str,
    gen_strings: Sequence[str],
    tol: float = 2e-2,
) -> np.ndarray | None:
    """Returns origin shift ``s`` mapping ``ops`` onto ``ita_ops``, or None."""
    if len(ops) != len(ita_ops):
        return None
    by_rot: dict[tuple[int, ...], list[np.ndarray]] = {}
    for r_m, t_v in ops:
        rk = tuple(int(round(float(v))) for v in r_m.ravel())
        by_rot.setdefault(rk, []).append(t_v)
    ita_rots = {
        tuple(int(round(float(v))) for v in r_m.ravel()) for r_m, _ in ita_ops
    }
    if set(by_rot) != ita_rots:
        return None
    if _verify_shifted_ops(ops, ita_ops, np.zeros(3), tol):
        return np.zeros(3, dtype=np.float64)

    b_col = _CENTERING_PRIMITIVE_COLS[centering]
    b_inv = np.linalg.inv(b_col)
    a_blocks: list[np.ndarray] = []
    rhs_blocks: list[np.ndarray] = []
    for gen_s in gen_strings:
        parsed = spacegroups.parse_symop_string(gen_s)
        if parsed is None:
            continue
        r_ita, tau_ita = parsed
        rk = tuple(int(round(float(v))) for v in r_ita.ravel())
        if rk != (1, 0, 0, 0, 1, 0, 0, 0, 1):
            r_tilde = np.round(b_inv @ r_ita @ b_col).astype(np.int64)
            a_blocks.append(np.eye(3, dtype=np.int64) - r_tilde)
            rhs_blocks.append(b_inv @ (by_rot[rk][0] - tau_ita))

    if not a_blocks:
        return np.zeros(3, dtype=np.float64)
    shift = _solve_snf_shift(
        np.vstack(a_blocks), np.concatenate(rhs_blocks), b_col, tol
    )
    if shift is not None and _verify_shifted_ops(ops, ita_ops, shift, tol):
        return shift
    return None


def _verify_shifted_ops(
    ops: Sequence[tuple[np.ndarray, np.ndarray]],
    ita_ops: Sequence[tuple[np.ndarray, np.ndarray]],
    shift: np.ndarray,
    tol: float,
) -> bool:
    """Checks ``t_obs - (I - R) @ shift == tau_ita (mod 1)`` for all ops."""
    ita_by_rot: dict[tuple[int, ...], list[np.ndarray]] = {}
    for r_m, tau in ita_ops:
        rk = tuple(int(round(float(v))) for v in r_m.ravel())
        ita_by_rot.setdefault(rk, []).append(tau)
    ident = np.eye(3, dtype=np.float64)
    for r_m, t_obs in ops:
        rk = tuple(int(round(float(v))) for v in r_m.ravel())
        taus = ita_by_rot.get(rk)
        if not taus:
            return False
        t_shifted = t_obs - (ident - r_m.astype(np.float64)) @ shift
        if not any(
            float(np.max(np.abs(t_shifted - tau - np.round(t_shifted - tau))))
            <= tol
            for tau in taus
        ):
            return False
    return True


def _primitive_axis_vector(
    rot_int: np.ndarray,
    order: int,
) -> np.ndarray | None:
    """Extracts shortest primitive integer vector along rotation axis."""
    det = int(round(float(np.linalg.det(rot_int))))
    r_prop = rot_int if det == 1 else -rot_int
    acc = np.zeros((3, 3), dtype=np.int64)
    cur = np.eye(3, dtype=np.int64)
    for _ in range(order):
        acc += cur
        cur = cur @ r_prop
    for col_j in range(3):
        vec = acc[:, col_j]
        if np.any(vec != 0):
            divisor = math.gcd(
                int(abs(vec[0])), int(abs(vec[1])), int(abs(vec[2]))
            )
            out = vec // max(divisor, 1)
            for val in out:
                if val != 0:
                    if val < 0:
                        out = -out
                    break
            return out
    return None


def _short_perp_vectors(
    prim_cell: np.ndarray,
    axis_m: np.ndarray,
    bound: int = 2,
) -> list[np.ndarray]:
    """Lists primitive integer vectors orthogonal to ``axis_m @ prim_cell``."""
    axis_cart = axis_m.astype(np.float64) @ prim_cell
    axis_norm = max(float(np.linalg.norm(axis_cart)), 1e-12)
    out: list[tuple[float, np.ndarray]] = []
    for m_tup in itertools.product(range(-bound, bound + 1), repeat=3):
        if m_tup == (0, 0, 0):
            continue
        if math.gcd(abs(m_tup[0]), abs(m_tup[1]), abs(m_tup[2])) != 1:
            continue
        m_arr = np.array(m_tup, dtype=np.int64)
        v_cart = m_arr.astype(np.float64) @ prim_cell
        v_norm = float(np.linalg.norm(v_cart))
        if abs(float(np.dot(v_cart, axis_cart))) <= 1e-2 * v_norm * axis_norm:
            out.append((v_norm, m_arr))
    out.sort(key=lambda item: item[0])
    return [item[1] for item in out]


def _orient_positive(p_mat: np.ndarray) -> np.ndarray:
    """Flips last row if needed so ``det(p_mat) > 0``."""
    out = np.array(p_mat, dtype=np.int64, copy=True)
    if float(np.linalg.det(out.astype(np.float64))) < 0.0:
        out[2] = -out[2]
    return out


def _tetragonal_transforms(
    prim_cell: np.ndarray,
    mc: np.ndarray,
) -> list[np.ndarray]:
    """Builds candidate ``P`` transforms for tetragonal primitive cells."""
    out: list[np.ndarray] = []
    perp = _short_perp_vectors(prim_cell, mc)
    for idx, ma in enumerate(perp[:8]):
        va = ma.astype(np.float64) @ prim_cell
        na = float(np.linalg.norm(va))
        for mb in perp[idx + 1 : 16]:
            vb = mb.astype(np.float64) @ prim_cell
            if (
                abs(float(np.linalg.norm(vb)) - na) <= 1e-2 * na
                and abs(float(np.dot(va, vb))) <= 1e-2 * na * na
            ):
                p_cand = _orient_positive(np.vstack([ma, mb, mc]))
                if int(round(abs(float(np.linalg.det(p_cand))))) in (1, 2):
                    out.append(p_cand)
                    out.append(_orient_positive(np.vstack([mb, ma, -mc])))
    return out


def _hexagonal_transforms(
    prim_cell: np.ndarray,
    prim_rots: Sequence[np.ndarray],
    mc: np.ndarray,
) -> list[np.ndarray]:
    """Builds candidate ``P`` transforms for hexagonal/trigonal cells."""
    r3_list = [
        r
        for r in prim_rots
        if _rotational_order(r) == 3
        and int(round(float(np.linalg.det(r)))) == 1
    ]
    perp = _short_perp_vectors(prim_cell, mc)
    if not (perp and r3_list):
        return []
    ma = perp[0]
    mb = r3_list[0] @ ma
    if float(np.dot(ma @ prim_cell, mb @ prim_cell)) > 0.0:
        mb = -mb
    p1 = _orient_positive(np.vstack([ma, mb, mc]))
    if int(round(abs(float(np.linalg.det(p1))))) not in (1, 3):
        return []
    return [
        p1,
        _orient_positive(np.vstack([-ma, -mb, mc])),
        _orient_positive(np.vstack([mb, ma, -mc])),
    ]


def _monoclinic_transforms(
    prim_cell: np.ndarray,
    mb: np.ndarray,
) -> list[np.ndarray]:
    """Builds unique-axis-b ``P`` transforms for monoclinic cells."""
    out: list[np.ndarray] = []
    perp = _short_perp_vectors(prim_cell, mb)
    limit = min(6, len(perp))
    for i_a in range(limit):
        for i_c in range(limit):
            if i_a == i_c:
                continue
            p_cand = np.vstack([perp[i_a], mb, perp[i_c]])
            det = int(round(float(np.linalg.det(p_cand))))
            if abs(det) in (1, 2):
                if det < 0:
                    p_cand = np.vstack([perp[i_a], -mb, perp[i_c]])
                va = p_cand[0].astype(np.float64) @ prim_cell
                vc = p_cand[2].astype(np.float64) @ prim_cell
                if float(np.dot(va, vc)) <= 1e-4:
                    out.append(p_cand)
    return out


def _candidate_conventional_transforms(
    prim_cell: np.ndarray,
    prim_rots: Sequence[np.ndarray],
    crystal_system: str,
) -> list[np.ndarray]:
    """Builds candidate integer matrices ``P`` (``C_conv = P @ C_prim``)."""
    axes_by_order: dict[int, list[np.ndarray]] = {2: [], 3: [], 4: [], 6: []}
    for r_mat in prim_rots:
        order = _rotational_order(r_mat)
        if order in axes_by_order:
            ax_v = _primitive_axis_vector(r_mat, order)
            if ax_v is not None and not any(
                np.array_equal(ax_v, prev) or np.array_equal(-ax_v, prev)
                for prev in axes_by_order[order]
            ):
                axes_by_order[order].append(ax_v)

    out: list[np.ndarray] = []
    if crystal_system == "triclinic":
        out.append(np.eye(3, dtype=np.int64))
    elif crystal_system == "cubic":
        ax3 = (
            axes_by_order[4]
            if len(axes_by_order[4]) == 3
            else [
                ax
                for ax in axes_by_order[2]
                if sum(
                    abs(float(np.dot(ax @ prim_cell, other @ prim_cell))) < 1e-2
                    for other in axes_by_order[2]
                )
                >= 2
            ][:3]
        )
        if len(ax3) == 3:
            base = _orient_positive(np.vstack(ax3))
            out.append(base)
            out.append(
                _orient_positive(np.vstack([base[1], base[0], -base[2]]))
            )
    elif crystal_system == "tetragonal" and axes_by_order[4]:
        out.extend(_tetragonal_transforms(prim_cell, axes_by_order[4][0]))
    elif crystal_system in ("hexagonal", "trigonal"):
        c_list = axes_by_order[6] or axes_by_order[3]
        if c_list:
            out.extend(_hexagonal_transforms(prim_cell, prim_rots, c_list[0]))
    elif crystal_system == "orthorhombic" and len(axes_by_order[2]) >= 3:
        for perm in itertools.permutations(axes_by_order[2][:3]):
            p_cand = _orient_positive(np.vstack(perm))
            out.append(p_cand)
            out.append(
                _orient_positive(np.vstack([-p_cand[0], -p_cand[1], p_cand[2]]))
            )
    elif crystal_system == "monoclinic" and axes_by_order[2]:
        out.extend(_monoclinic_transforms(prim_cell, axes_by_order[2][0]))
    return out or [np.eye(3, dtype=np.int64)]


def _expand_prim_ops_to_conv(
    prim_ops: Sequence[tuple[np.ndarray, np.ndarray]],
    p_mat: np.ndarray,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str | None]:
    """Transforms primitive ``(R_p, t_p)`` pairs into ``C_conv = P @ C_p``."""
    det_p = int(round(abs(float(np.linalg.det(p_mat.astype(np.float64))))))
    if det_p not in (1, 2, 3, 4):
        return [], None
    p_inv_t = np.linalg.inv(p_mat.astype(np.float64)).T
    p_t = p_mat.astype(np.float64).T

    # Find the det_p lattice centering vectors inside C_conv:
    c_vecs: list[np.ndarray] = [np.zeros(3, dtype=np.float64)]
    if det_p > 1:
        for m_tup in itertools.product(range(-det_p, det_p + 1), repeat=3):
            f_conv = _clean_frac(p_inv_t @ np.array(m_tup, dtype=np.float64))
            if not any(
                float(np.max(np.abs(f_conv - prev - np.round(f_conv - prev))))
                < 1e-5
                for prev in c_vecs
            ):
                c_vecs.append(f_conv)
            if len(c_vecs) == det_p:
                break
    centering = _detect_centering_letter(c_vecs)
    if centering is None:
        return [], None

    conv_ops: list[tuple[np.ndarray, np.ndarray]] = []
    for r_p, t_p in prim_ops:
        r_c_float = p_inv_t @ r_p.astype(np.float64) @ p_t
        r_c_int = np.round(r_c_float).astype(np.int64)
        if float(np.max(np.abs(r_c_float - r_c_int))) > 1e-4:
            return [], None
        t_c0 = p_inv_t @ t_p
        for c_shift in c_vecs:
            conv_ops.append((r_c_int, _clean_frac(t_c0 + c_shift)))
    return conv_ops, centering


@functools.lru_cache(maxsize=1)
def _ita_numbers_by_pg_and_centering() -> dict[
    tuple[str, str], tuple[int, ...]
]:
    """Groups ITA numbers ``1..230`` by ``(point_group, centering)``."""
    grouped: dict[tuple[str, str], list[int]] = {}
    for sg_num in range(1, 231):
        info = spacegroups.get_space_group_info(sg_num)
        grouped.setdefault((info.point_group, info.centering), []).append(
            sg_num
        )
    return {k: tuple(v) for k, v in grouped.items()}


def _identify_ita_space_group(
    prim_cell: np.ndarray,
    prim_ops: Sequence[tuple[np.ndarray, np.ndarray]],
    point_group: str,
    crystal_system: str,
    direct_ops: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    direct_centering: str | None = None,
) -> tuple[int | None, str | None, str, np.ndarray, np.ndarray]:
    """Matches ITA number, symbol, centering, ``P_conv``, and origin shift."""
    pg_map = _ita_numbers_by_pg_and_centering()

    if direct_ops is not None and direct_centering is not None:
        hit = _try_match_candidates(
            direct_ops,
            direct_centering,
            pg_map.get((point_group, direct_centering), ()),
        )
        if hit is not None:
            sg_num, shift = hit
            hm_sym = spacegroups.get_space_group_info(sg_num).hm_symbol
            return (
                sg_num,
                hm_sym,
                direct_centering,
                np.eye(3, dtype=np.int64),
                shift,
            )

    prim_rots = [r for r, _ in prim_ops]
    for p_mat in _candidate_conventional_transforms(
        prim_cell, prim_rots, crystal_system
    ):
        conv_ops, centering = _expand_prim_ops_to_conv(prim_ops, p_mat)
        if centering is None or not conv_ops:
            continue
        cands = pg_map.get((point_group, centering), ())
        hit = _try_match_candidates(conv_ops, centering, cands)
        if hit is not None:
            sg_num, shift = hit
            hm_sym = spacegroups.get_space_group_info(sg_num).hm_symbol
            return sg_num, hm_sym, centering, p_mat, shift

    fallback_c = direct_centering if direct_centering is not None else "P"
    return (
        None,
        None,
        fallback_c,
        np.eye(3, dtype=np.int64),
        np.zeros(3, dtype=np.float64),
    )


def _try_match_candidates(
    conv_ops: Sequence[tuple[np.ndarray, np.ndarray]],
    centering: str,
    candidate_numbers: Sequence[int],
) -> tuple[int, np.ndarray] | None:
    """Checks candidate ITA space groups (both origin choices when present)."""
    for sg_num in candidate_numbers:
        _, _, gens2 = spacegroups.SPACE_GROUP_SPECS[sg_num]
        ita2 = spacegroups.space_group_operations(sg_num)
        shift = _match_ops_to_ita_setting(conv_ops, ita2, centering, gens2)
        if shift is not None:
            return sg_num, shift
        if sg_num in spacegroups.TWO_ORIGIN_GROUPS:
            _, _, gens1 = spacegroups.ORIGIN_1_SPECS[sg_num]
            ita1 = spacegroups.space_group_operations(sg_num, origin_choice=1)
            shift1 = _match_ops_to_ita_setting(conv_ops, ita1, centering, gens1)
            if shift1 is not None:
                return sg_num, shift1
    return None


def _orbit_letter(rank: int) -> str:
    """Formats 0-based Wyckoff/orbit rank as ``'a'..'z', 'aa'..``."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    if rank < 26:
        return letters[rank]
    return letters[(rank // 26) - 1] + letters[rank % 26]


def _compute_site_orbits(
    n_atoms: int,
    perms: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Computes ``(equivalent_atoms, site_multiplicities, wyckoff_tags)``."""
    if n_atoms == 0:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            [],
        )
    parent = list(range(n_atoms))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for perm in perms:
        for idx in range(n_atoms):
            ra, rb = _find(idx), _find(int(perm[idx]))
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

    equiv = np.array([_find(i) for i in range(n_atoms)], dtype=np.int64)
    orbit_members: dict[int, list[int]] = {}
    for idx, rep in enumerate(equiv.tolist()):
        orbit_members.setdefault(rep, []).append(idx)
    mults = np.array(
        [len(orbit_members[int(rep)]) for rep in equiv], dtype=np.int64
    )
    sorted_reps = sorted(
        orbit_members, key=lambda rep: (len(orbit_members[rep]), rep)
    )
    rep_to_tag = {
        rep: f"{len(orbit_members[rep])}{_orbit_letter(rank)}"
        for rank, rep in enumerate(sorted_reps)
    }
    wyckoff = [rep_to_tag[int(rep)] for rep in equiv]
    return equiv, mults, wyckoff


def _transform_niggli_ops_to_input(
    ops_n: Sequence[tuple[np.ndarray, np.ndarray]],
    u_mat: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Maps Niggli-frame ``(R_N, t_N)`` operations back to input cell."""
    u_t = u_mat.astype(np.float64).T
    u_inv_t = np.round(np.linalg.inv(u_mat.astype(np.float64)).T).astype(
        np.float64
    )
    ops_input: list[tuple[np.ndarray, np.ndarray]] = []
    for r_n, t_n in ops_n:
        r_in = np.round(u_t @ r_n.astype(np.float64) @ u_inv_t).astype(
            np.int64
        )
        ops_input.append((r_in, _clean_frac(u_t @ t_n)))
    return ops_input


def analyze_symmetry(
    atoms: structure.AtomsData,
    *,
    symprec: float = 1e-3,
) -> SymmetryDataset:
    """Analyzes crystallographic symmetry, orbits, and ITA space group.

    Args:
      atoms: Input periodic crystal structure.
      symprec: Cartesian symmetry tolerance in Angstrom.

    Returns:
      Populated ``SymmetryDataset`` in the coordinate frame of ``atoms``.
    """
    cell = _require_valid_cell(atoms, symprec)
    niggli_cell, u_mat = _niggli_matrix_with_transform(cell)
    frac_n = (
        _clean_frac(atoms.positions @ np.linalg.inv(niggli_cell))
        if len(atoms) > 0
        else np.zeros((0, 3), dtype=np.float64)
    )
    ops_n, perms, pure_n = _discover_niggli_operations(
        niggli_cell, frac_n, _site_signatures(atoms), symprec
    )
    ops_input = _transform_niggli_ops_to_input(ops_n, u_mat)
    rot_in_list = [r_in for r_in, _ in ops_input]
    trans_in_list = [t_in for _, t_in in ops_input]
    pure_in = [_clean_frac(u_mat.astype(np.float64).T @ t_p) for t_p in pure_n]
    direct_c = _detect_centering_letter(pure_in)
    point_group, crystal_system = _classify_point_group(rot_in_list)

    if len(pure_n) == 1:
        prim_cell = niggli_cell
        prim_ops = ops_n
    else:
        prim_atoms = find_primitive_cell(atoms, symprec=symprec)
        prim_cell = np.asarray(prim_atoms.cell, dtype=np.float64)
        p_frac = (
            _clean_frac(prim_atoms.positions @ np.linalg.inv(prim_cell))
            if len(prim_atoms) > 0
            else np.zeros((0, 3), dtype=np.float64)
        )
        prim_ops, _, _ = _discover_niggli_operations(
            prim_cell, p_frac, _site_signatures(prim_atoms), symprec
        )

    sg_num, sg_sym, centering, _, _ = _identify_ita_space_group(
        prim_cell,
        prim_ops,
        point_group,
        crystal_system,
        direct_ops=ops_input if direct_c is not None else None,
        direct_centering=direct_c,
    )
    equiv, mults, wyckoff = _compute_site_orbits(len(atoms), perms)
    return SymmetryDataset(
        crystal_system=crystal_system,
        point_group=point_group,
        centering=centering,
        space_group_number=sg_num,
        space_group_symbol=sg_sym,
        rotations=np.asarray(rot_in_list, dtype=np.int64),
        translations=np.asarray(trans_in_list, dtype=np.float64),
        equivalent_atoms=equiv,
        site_multiplicities=mults,
        wyckoff_multiplicities=wyckoff,
    )


def _idealized_cell_from_matrix(
    cell: np.ndarray,
    crystal_system: str | None = None,
) -> np.ndarray:
    """Re-orients a cell matrix into standard ``+x/xy`` Cartesian frame."""
    lengths = np.linalg.norm(cell, axis=1)
    a_l, b_l, c_l = float(lengths[0]), float(lengths[1]), float(lengths[2])
    cos_al = float(np.dot(cell[1], cell[2])) / max(b_l * c_l, 1e-12)
    cos_be = float(np.dot(cell[0], cell[2])) / max(a_l * c_l, 1e-12)
    cos_ga = float(np.dot(cell[0], cell[1])) / max(a_l * b_l, 1e-12)
    alpha = math.degrees(math.acos(max(-1.0, min(1.0, cos_al))))
    beta = math.degrees(math.acos(max(-1.0, min(1.0, cos_be))))
    gamma = math.degrees(math.acos(max(-1.0, min(1.0, cos_ga))))

    if crystal_system == "cubic":
        avg = (a_l + b_l + c_l) / 3.0
        a_l = b_l = c_l = avg
        alpha = beta = gamma = 90.0
    elif crystal_system == "tetragonal":
        a_l = b_l = 0.5 * (a_l + b_l)
        alpha = beta = gamma = 90.0
    elif crystal_system == "orthorhombic":
        alpha = beta = gamma = 90.0
    elif crystal_system in ("hexagonal", "trigonal"):
        a_l = b_l = 0.5 * (a_l + b_l)
        alpha = beta = 90.0
        gamma = 120.0
    elif crystal_system == "monoclinic":
        alpha = gamma = 90.0
    return geometry.cell_vectors_from_parameters(
        a_l, b_l, c_l, alpha, beta, gamma
    )


def standardize_cell(
    atoms: structure.AtomsData,
    *,
    to_primitive: bool = False,
    symprec: float = 1e-3,
) -> structure.AtomsData:
    """Standardizes a crystal into its conventional or primitive ITA cell.

    Args:
      atoms: Input periodic crystal structure.
      to_primitive: Returns the standardized Niggli primitive cell when ``True``
        and the crystallographic conventional cell when ``False``.
      symprec: Cartesian symmetry tolerance in Angstrom.

    Returns:
      Standardized ``AtomsData`` in canonical crystallographic orientation.
    """
    _require_valid_cell(atoms, symprec)
    prim = find_primitive_cell(atoms, symprec=symprec)
    prim_cell = np.asarray(prim.cell, dtype=np.float64)
    if to_primitive:
        std_prim_cell = _idealized_cell_from_matrix(prim_cell)
        frac = (
            _clean_frac(prim.positions @ np.linalg.inv(prim_cell))
            if len(prim) > 0
            else np.zeros((0, 3), dtype=np.float64)
        )
        return _slice_atoms_with_cell(
            prim,
            list(range(len(prim))),
            frac @ std_prim_cell,
            std_prim_cell,
        )

    p_frac = (
        _clean_frac(prim.positions @ np.linalg.inv(prim_cell))
        if len(prim) > 0
        else np.zeros((0, 3), dtype=np.float64)
    )
    prim_ops, _, _ = _discover_niggli_operations(
        prim_cell, p_frac, _site_signatures(prim), symprec
    )
    pg, cs = _classify_point_group([r for r, _ in prim_ops])
    _, _, centering, p_mat, shift = _identify_ita_space_group(
        prim_cell, prim_ops, pg, cs
    )
    raw_conv_cell = p_mat.astype(np.float64) @ prim_cell
    std_conv_cell = _idealized_cell_from_matrix(raw_conv_cell, cs)
    if len(prim) == 0:
        return _slice_atoms_with_cell(
            prim, [], np.zeros((0, 3), dtype=np.float64), std_conv_cell
        )

    p_inv_t = np.linalg.inv(p_mat.astype(np.float64)).T
    c_vecs = [
        np.asarray(cvec, dtype=np.float64)
        for cvec in spacegroups.CENTERING_VECTORS.get(
            centering, ((0.0, 0.0, 0.0),)
        )
    ]
    det_p = int(round(abs(float(np.linalg.det(p_mat.astype(np.float64))))))
    if len(c_vecs) != det_p:
        c_vecs = [np.zeros(3, dtype=np.float64)]
        for m_tup in itertools.product(range(-det_p, det_p + 1), repeat=3):
            fc = _clean_frac(p_inv_t @ np.array(m_tup, dtype=np.float64))
            if not any(
                float(np.max(np.abs(fc - prev - np.round(fc - prev)))) < 1e-5
                for prev in c_vecs
            ):
                c_vecs.append(fc)
            if len(c_vecs) == det_p:
                break

    src_idx: list[int] = []
    conv_fracs: list[np.ndarray] = []
    for idx in range(len(prim)):
        f_base = p_inv_t @ p_frac[idx] - shift
        for c_shift in c_vecs:
            src_idx.append(idx)
            conv_fracs.append(_clean_frac(f_base + c_shift))
    frac_arr = np.vstack(conv_fracs)
    return _slice_atoms_with_cell(
        prim,
        src_idx,
        frac_arr @ std_conv_cell,
        std_conv_cell,
        reset_site_ids=len(c_vecs) > 1,
    )
