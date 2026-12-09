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
"""Private crystallographic supercell, slab, strain, and rotation math."""

from __future__ import annotations

import collections
from collections.abc import Sequence
import dataclasses
import math
from typing import Any

import numpy as np

from xkcd_matchem.core import exceptions
from xkcd_matchem.core import geometry
from xkcd_matchem.core import structure
from xkcd_matchem.data import elements


@dataclasses.dataclass(frozen=True)
class SlabTermination:
    """Cleavage plane termination descriptor for an ``(hkl)`` crystal surface.

    Attributes:
      index: Zero-based termination index along the surface normal period.
      hkl: Miller indices ``(h, k, l)`` of the cleaved plane family.
      shift: Fractional shift in ``[0, 1)`` placing the cleavage cut directly
        below this atomic plane.
      layer_symbols: Sorted unique chemical symbols in the terminating plane.
      formula: Hill chemical formula of the terminating atomic plane.
      interplanar_gap: Cartesian spacing in Angstrom below this plane.
      is_polar_layer: True when the plane composition differs from bulk
        stoichiometry or carries non-zero net layer charge.
    """

    index: int
    hkl: tuple[int, int, int]
    shift: float
    layer_symbols: tuple[str, ...]
    formula: str
    interplanar_gap: float
    is_polar_layer: bool


def coerce_cell_matrix(cell: Any) -> np.ndarray:
    """Coerces a ``(3, 3)`` matrix, ``(a, b, c)``, or 6-parameter cell."""
    arr = np.asarray(cell, dtype=np.float64)
    if arr.shape == (3, 3):
        if not np.all(np.isfinite(arr)):
            raise exceptions.StructureError("Cell matrix must be finite.")
        if abs(float(np.linalg.det(arr))) < 1e-12:
            raise exceptions.StructureError("Cell matrix is singular.")
        return np.array(arr, dtype=np.float64, copy=True)
    if arr.shape == (3,):
        return geometry.cell_vectors_from_parameters(
            float(arr[0]), float(arr[1]), float(arr[2]), 90.0, 90.0, 90.0
        )
    if arr.shape == (6,):
        vals = [float(v) for v in arr]
        return geometry.cell_vectors_from_parameters(
            vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]
        )
    raise exceptions.StructureError(
        f"Expected cell shape (3, 3), (3,), or (6,), got {arr.shape}."
    )


def coerce_supercell_matrix(matrix: Any) -> np.ndarray:
    """Coerces scalar, 3-tuple, or ``(3, 3)`` integer supercell matrix."""
    if isinstance(matrix, bool):
        raise exceptions.StructureError("Boolean is not a supercell matrix.")
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.diag([float(arr)] * 3)
    elif arr.shape == (3,):
        arr = np.diag(arr)
    elif arr.shape != (3, 3):
        raise exceptions.StructureError(
            f"Invalid supercell matrix shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)) or not np.allclose(
        arr, np.round(arr), rtol=0.0, atol=1e-8
    ):
        raise exceptions.StructureError(
            "Supercell transformation matrix entries must be finite integers."
        )
    p_mat = np.round(arr).astype(np.int64)
    det_val = int(round(float(np.linalg.det(p_mat.astype(np.float64)))))
    if det_val == 0:
        raise exceptions.StructureError(
            "Supercell transformation matrix is singular (det == 0)."
        )
    if det_val < 0:
        p_mat = p_mat.copy()
        p_mat[2] = -p_mat[2]
    return p_mat


def integer_adjugate_3x3(mat: np.ndarray) -> np.ndarray:
    """Computes the exact ``(3, 3)`` integer adjugate matrix ``adj(P)``."""
    m = mat.astype(np.int64)
    cof = np.array(
        [
            [
                m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1],
                -(m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0]),
                m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0],
            ],
            [
                -(m[0, 1] * m[2, 2] - m[0, 2] * m[2, 1]),
                m[0, 0] * m[2, 2] - m[0, 2] * m[2, 0],
                -(m[0, 0] * m[2, 1] - m[0, 1] * m[2, 0]),
            ],
            [
                m[0, 1] * m[1, 2] - m[0, 2] * m[1, 1],
                -(m[0, 0] * m[1, 2] - m[0, 2] * m[1, 0]),
                m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0],
            ],
        ],
        dtype=np.int64,
    )
    return np.array(cof.T, dtype=np.int64, copy=True)


def hermite_normal_form_3x3(mat: np.ndarray) -> np.ndarray:
    """Computes upper-triangular row Hermite Normal Form of non-singular P."""
    h_mat = mat.astype(np.int64).copy()
    for col in range(3):
        while True:
            nz_rows = [r for r in range(col, 3) if h_mat[r, col] != 0]
            if not nz_rows:
                raise exceptions.StructureError("Singular matrix in HNF.")
            _, piv = min((abs(int(h_mat[r, col])), r) for r in nz_rows)
            if piv != col:
                h_mat[[col, piv]] = h_mat[[piv, col]]
            if h_mat[col, col] < 0:
                h_mat[col] = -h_mat[col]
            others = [r for r in range(col + 1, 3) if h_mat[r, col] != 0]
            if not others:
                break
            for row in others:
                h_mat[row] -= int(h_mat[row, col] // h_mat[col, col]) * h_mat[
                    col
                ]
        for above in range(col):
            h_mat[above] -= int(h_mat[above, col] // h_mat[col, col]) * h_mat[
                col
            ]
    return np.asarray(h_mat, dtype=np.int64)


def enumerate_supercell_cosets(p_mat: np.ndarray) -> np.ndarray:
    """Enumerates exact ``det(P)`` integer parent lattice translations."""
    hnf = hermite_normal_form_3x3(p_mat)
    g0, g1, g2 = np.meshgrid(
        np.arange(int(hnf[0, 0]), dtype=np.int64),
        np.arange(int(hnf[1, 1]), dtype=np.int64),
        np.arange(int(hnf[2, 2]), dtype=np.int64),
        indexing="ij",
    )
    return np.column_stack([g0.ravel(), g1.ravel(), g2.ravel()])


def propagate_supercell_bonds(
    bonds: Sequence[structure.Bond],
    n_base: int,
    det_p: int,
    p_mat: np.ndarray,
    adj_p: np.ndarray,
    t_eff_grid: np.ndarray,
    cosets: np.ndarray,
) -> list[structure.Bond]:
    """Maps explicit periodic bonds across a general 3x3 supercell."""
    if not bonds:
        return []
    coset_lookup = {
        tuple(int(v) for v in np.mod(row @ adj_p, det_p)): idx
        for idx, row in enumerate(cosets)
    }
    out_bonds: list[structure.Bond] = []
    for bond in bonds:
        b_shift = np.array(bond.shift, dtype=np.int64)
        for c_idx in range(det_p):
            t_target = t_eff_grid[c_idx, bond.i] + b_shift
            key = tuple(int(v) for v in np.mod(t_target @ adj_p, det_p))
            c_dst = coset_lookup[key]
            delta_t = t_target - t_eff_grid[c_dst, bond.j]
            s_quo = (delta_t @ adj_p) // det_p
            if np.array_equal(s_quo @ p_mat, delta_t):
                out_bonds.append(
                    structure.Bond(
                        i=int(c_idx * n_base + bond.i),
                        j=int(c_dst * n_base + bond.j),
                        order=bond.order,
                        shift=(int(s_quo[0]), int(s_quo[1]), int(s_quo[2])),
                        stereo=bond.stereo,
                    )
                )
    return out_bonds


def _ext_gcd(a_val: int, b_val: int) -> tuple[int, int, int]:
    """Extended Euclidean algorithm returning ``(g, x, y)`` with ax + by = g."""
    old_r, r_cur = a_val, b_val
    old_s, s_cur = 1, 0
    old_t, t_cur = 0, 1
    while r_cur != 0:
        quo = old_r // r_cur
        old_r, r_cur = r_cur, old_r - quo * r_cur
        old_s, s_cur = s_cur, old_s - quo * s_cur
        old_t, t_cur = t_cur, old_t - quo * t_cur
    return (-old_r, -old_s, -old_t) if old_r < 0 else (old_r, old_s, old_t)


def _orthogonalize_inplane_2d(
    p1: np.ndarray,
    p2: np.ndarray,
    cell: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Finds a small-area nearly orthogonal 2D integer super-basis if skewed."""
    v1, v2 = p1.astype(np.float64) @ cell, p2.astype(np.float64) @ cell
    cos_cur = abs(
        float(np.dot(v1, v2))
        / max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-12)
    )
    if cos_cur < 1e-3:
        return p1, p2
    best_pair = (p1, p2)
    best_key = (100, cos_cur, float(np.linalg.norm(v1) + np.linalg.norm(v2)))
    rng = range(-3, 4)
    for u00 in rng:
        for u01 in rng:
            if u00 == 0 and u01 == 0:
                continue
            w1 = (u00 * p1 + u01 * p2).astype(np.float64) @ cell
            n1 = float(np.linalg.norm(w1))
            if n1 < 1e-9:
                continue
            for u10 in rng:
                for u11 in rng:
                    det2 = u00 * u11 - u01 * u10
                    if not 1 <= det2 <= 6:
                        continue
                    w2 = (u10 * p1 + u11 * p2).astype(np.float64) @ cell
                    n2 = float(np.linalg.norm(w2))
                    if n2 < 1e-9:
                        continue
                    cos_w = abs(float(np.dot(w1, w2)) / (n1 * n2))
                    cand = (det2, round(cos_w, 6), n1 + n2)
                    if cos_w < 1e-2 and cand < best_key:
                        best_key = cand
                        best_pair = (u00 * p1 + u01 * p2, u10 * p1 + u11 * p2)
    return best_pair


def oriented_hkl_matrix(
    cell: np.ndarray,
    hkl: tuple[int, int, int],
    *,
    orthogonalize: bool = False,
) -> np.ndarray:
    """Builds a right-handed integer basis ``[p1; p2; p3]`` for ``(hkl)``."""
    if len(hkl) != 3 or any(isinstance(v, bool) for v in hkl):
        raise exceptions.StructureError(f"Invalid Miller indices: {hkl!r}.")
    h_in, k_in, l_in = int(hkl[0]), int(hkl[1]), int(hkl[2])
    if h_in == 0 and k_in == 0 and l_in == 0:
        raise exceptions.StructureError("Miller indices cannot all be zero.")
    div = math.gcd(math.gcd(abs(h_in), abs(k_in)), abs(l_in))
    h0, k0, l0 = h_in // div, k_in // div, l_in // div

    if h0 == 0 and k0 == 0:
        p1 = np.array([1, 0, 0] if l0 > 0 else [0, 1, 0], dtype=np.int64)
        p2 = np.array([0, 1, 0] if l0 > 0 else [1, 0, 0], dtype=np.int64)
        p3 = np.array([0, 0, 1 if l0 > 0 else -1], dtype=np.int64)
    else:
        d_hk, u_hk, v_hk = _ext_gcd(h0, k0)
        _, w_dl, z_dl = _ext_gcd(d_hk, l0)
        p1 = np.array([-k0 // d_hk, h0 // d_hk, 0], dtype=np.int64)
        p2 = np.array([-l0 * u_hk, -l0 * v_hk, d_hk], dtype=np.int64)
        p3 = np.array([w_dl * u_hk, w_dl * v_hk, z_dl], dtype=np.int64)

    _, u_red = geometry.lll_reduce_with_transform(
        np.vstack([p1, p2]).astype(np.float64) @ cell
    )
    p12 = u_red @ np.vstack([p1, p2])
    if int(round(float(np.linalg.det(u_red.astype(np.float64))))) < 0:
        p12 = p12[[1, 0]]
    p1, p2 = p12[0], p12[1]
    if orthogonalize:
        p1, p2 = _orthogonalize_inplane_2d(p1, p2, cell)

    v12 = np.vstack([p1, p2]).astype(np.float64) @ cell
    v3 = p3.astype(np.float64) @ cell
    proj = np.round((v3 @ v12.T) @ np.linalg.inv(v12 @ v12.T)).astype(np.int64)
    p3 = p3 - proj[0] * p1 - proj[1] * p2
    p_mat = np.vstack([p1, p2, p3])
    if float(np.linalg.det(p_mat.astype(np.float64) @ cell)) < 0.0:
        p_mat[[0, 1]] = p_mat[[1, 0]]
    return p_mat


def surface_rotation_frame(oriented_cell: np.ndarray) -> np.ndarray:
    """Returns orthonormal basis ``[e_x; e_y; e_z]`` with v1||x, v1 x v2||z."""
    v1, v2, v3 = oriented_cell[0], oriented_cell[1], oriented_cell[2]
    n1 = float(np.linalg.norm(v1))
    cross12 = np.cross(v1, v2)
    nc = float(np.linalg.norm(cross12))
    if n1 < 1e-12 or nc < 1e-12:
        raise exceptions.StructureError("Degenerate in-plane slab vectors.")
    e_x = v1 / n1
    e_z = cross12 / nc
    if float(np.dot(e_z, v3)) < 0.0:
        e_z = -e_z
    e_y = np.cross(e_z, e_x)
    return np.vstack([e_x, e_y / float(np.linalg.norm(e_y)), e_z])


def _hill_formula(symbols: list[str], *, reduce_gcd: bool) -> str:
    """Computes Hill chemical formula for ``symbols``."""
    if not symbols:
        return ""
    counts = collections.Counter(symbols)
    div = math.gcd(*counts.values()) if reduce_gcd else 1
    scaled = {k: v // div for k, v in counts.items()}
    if "C" in scaled:
        ordered = ["C"] + (["H"] if "H" in scaled else [])
        ordered.extend(sorted(k for k in scaled if k not in ("C", "H")))
    else:
        ordered = sorted(scaled)
    return "".join(f"{s}{scaled[s]}" if scaled[s] > 1 else s for s in ordered)


def cluster_oriented_layers(
    oriented_atoms: structure.AtomsData,
    d_period: float,
    tol: float,
) -> list[tuple[float, list[int], np.ndarray]]:
    """Clusters atoms in one oriented bulk period into distinct z-planes."""
    if len(oriented_atoms) == 0:
        return []
    s3 = np.mod(oriented_atoms.fractional_positions()[:, 2], 1.0)
    s3[
        np.isclose(s3, 1.0, rtol=0.0, atol=1e-9)
        | np.isclose(s3, 0.0, rtol=0.0, atol=1e-9)
    ] = 0.0
    frac_tol = max(float(tol) / max(d_period, 1e-6), 1e-5)

    order = sorted(
        range(len(s3)),
        key=lambda i: (int(math.floor(float(s3[i]) * 1e9 + 0.5)), i),
    )
    groups: list[list[tuple[int, float]]] = []
    for idx in order:
        val = float(s3[idx])
        if not groups or (val - groups[-1][-1][1]) > frac_tol:
            groups.append([(int(idx), val)])
        else:
            groups[-1].append((int(idx), val))

    if len(groups) > 1 and (groups[0][0][1] + 1.0 - groups[-1][-1][1]) <= (
        frac_tol
    ):
        groups[-1].extend((idx, val + 1.0) for idx, val in groups[0])
        groups.pop(0)

    planes: list[tuple[float, list[int], np.ndarray]] = []
    for grp in groups:
        indices = [item[0] for item in grp]
        vals = np.array([item[1] for item in grp], dtype=np.float64)
        mean_val = float(np.mean(vals))
        mean_w = mean_val % 1.0
        if abs(mean_w - 1.0) < 1e-9:
            mean_w = 0.0
        planes.append((mean_w, indices, vals - mean_val))
    planes.sort(key=lambda item: item[0])
    return planes


def build_terminations_from_planes(
    oriented_atoms: structure.AtomsData,
    hkl: tuple[int, int, int],
    planes: list[tuple[float, list[int], np.ndarray]],
    d_period: float,
    bulk_reduced_formula: str,
) -> list[SlabTermination]:
    """Constructs ``SlabTermination`` records from clustered bulk planes."""
    n_planes = len(planes)
    hkl_tup = (int(hkl[0]), int(hkl[1]), int(hkl[2]))
    terms: list[SlabTermination] = []
    for m_idx, (mean_s, indices, _) in enumerate(planes):
        prev_s = planes[(m_idx - 1) % n_planes][0]
        gap_frac = (mean_s - prev_s) % 1.0 if n_planes > 1 else 1.0
        if gap_frac <= 1e-9:
            gap_frac = 1.0
        shift_val = 0.0 if n_planes == 1 else (mean_s - 0.5 * gap_frac) % 1.0
        if abs(shift_val - 1.0) < 1e-9 or abs(shift_val) < 1e-9:
            shift_val = 0.0
        p_syms = [oriented_atoms.symbols[i] for i in indices]
        q_pol = bool(
            oriented_atoms.charges is not None
            and abs(float(np.sum(oriented_atoms.charges[indices]))) > 1e-3
        )
        is_pol = q_pol or (
            _hill_formula(p_syms, reduce_gcd=True) != bulk_reduced_formula
        )
        terms.append(
            SlabTermination(
                index=m_idx,
                hkl=hkl_tup,
                shift=float(shift_val),
                layer_symbols=tuple(sorted(set(p_syms))),
                formula=_hill_formula(p_syms, reduce_gcd=False),
                interplanar_gap=float(gap_frac * d_period),
                is_polar_layer=bool(is_pol),
            )
        )
    return terms


def _wrap_inplane_xy(
    r_3d: np.ndarray,
    ab_2d: np.ndarray,
    ab_2d_inv: np.ndarray,
) -> np.ndarray:
    """Wraps 2D lateral coordinates into ``[0, 1)`` of ``ab_2d``."""
    uv = np.mod(r_3d[:2] @ ab_2d_inv, 1.0)
    uv[np.isclose(uv, 1.0, rtol=0.0, atol=1e-9)] = 0.0
    uv[np.isclose(uv, 0.0, rtol=0.0, atol=1e-9)] = 0.0
    xy_w = uv @ ab_2d
    return np.array([xy_w[0], xy_w[1], r_3d[2]], dtype=np.float64)


def stack_slab_planes(
    oriented: structure.AtomsData,
    rot_cell: np.ndarray,
    planes: list[tuple[float, list[int], np.ndarray]],
    n_layers: int,
    cut: float,
    vacuum: float,
    center: bool,
) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    """Stacks ``n_layers`` atomic planes and builds the slab box."""
    a_slab = np.array([rot_cell[0, 0], 0.0, 0.0], dtype=np.float64)
    b_slab = np.array([rot_cell[1, 0], rot_cell[1, 1], 0.0], dtype=np.float64)
    cands = sorted(
        (float(n_rep) + mean_s, indices, deltas)
        for n_rep in range(-1, (n_layers // len(planes)) + 4)
        for mean_s, indices, deltas in planes
        if float(n_rep) + mean_s >= cut - 1e-7
    )
    frac_or = np.mod(oriented.fractional_positions(), 1.0)
    ab_2d = np.vstack([a_slab[:2], b_slab[:2]])
    ab_2d_inv = np.linalg.inv(ab_2d)

    src_indices: list[int] = []
    pos_list: list[np.ndarray] = []
    layer_ids: list[int] = []
    for lid, (s_tilde, indices, deltas) in enumerate(cands[:n_layers]):
        for atom_i, d_s in zip(indices, deltas, strict=True):
            r_3d = (
                frac_or[atom_i, 0] * a_slab
                + frac_or[atom_i, 1] * b_slab
                + (s_tilde + float(d_s)) * rot_cell[2]
            )
            pos_list.append(_wrap_inplane_xy(r_3d, ab_2d, ab_2d_inv))
            src_indices.append(atom_i)
            layer_ids.append(lid)

    pos_arr = np.vstack(pos_list)
    z_min, z_max = float(np.min(pos_arr[:, 2])), float(np.max(pos_arr[:, 2]))
    c_len = max((z_max - z_min) + float(vacuum), 1.0)
    pos_arr[:, 2] += (
        (0.5 * c_len - 0.5 * (z_min + z_max)) if center else -z_min
    )
    return (
        pos_arr,
        np.vstack([a_slab, b_slab, np.array([0.0, 0.0, c_len])]),
        src_indices,
        layer_ids,
    )


def diagnose_slab_polarity(
    slab_symbols: list[str],
    slab_charges: np.ndarray | None,
    slab_z: np.ndarray,
    layer_ids: list[int],
    bulk_reduced_formula: str,
) -> bool:
    """Evaluates Tasker out-of-plane charge or compositional polarity."""
    if not slab_symbols:
        return False
    if slab_charges is not None and slab_charges.size > 0:
        z_mid = 0.5 * float(np.min(slab_z) + np.max(slab_z))
        if (
            abs(float(np.sum(slab_charges))) > 1e-3
            or abs(float(np.sum(slab_charges * (slab_z - z_mid)))) > 1e-2
        ):
            return True
    if len(set(slab_symbols)) <= 1:
        return False
    if _hill_formula(slab_symbols, reduce_gcd=True) != bulk_reduced_formula:
        return True
    min_l, max_l = min(layer_ids), max(layer_ids)
    pairs = list(zip(slab_symbols, layer_ids, strict=True))
    bot = [sym for sym, l_i in pairs if l_i == min_l]
    top = [sym for sym, l_i in pairs if l_i == max_l]
    return _hill_formula(bot, reduce_gcd=True) != _hill_formula(
        top, reduce_gcd=True
    )


def coerce_strain_tensor(strain: Any) -> np.ndarray:
    """Coerces a ``(3, 3)`` matrix or 6-element Voigt vector to ``(3, 3)``."""
    arr = np.asarray(strain, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise exceptions.StructureError("Strain tensor must be finite.")
    if arr.shape == (3, 3):
        return np.array(arr, dtype=np.float64, copy=True)
    if arr.shape == (6,):
        exx, eyy, ezz, gyz, gxz, gxy = (float(v) for v in arr)
        return np.array(
            [
                [exx, 0.5 * gxy, 0.5 * gxz],
                [0.5 * gxy, eyy, 0.5 * gyz],
                [0.5 * gxz, 0.5 * gyz, ezz],
            ],
            dtype=np.float64,
        )
    raise exceptions.StructureError(
        f"Expected (3, 3) or (6,) Voigt strain, got shape {arr.shape}."
    )


def rodrigues_rotation(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    """Builds a right-handed 3D Rodrigues rotation matrix."""
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12 or not np.all(np.isfinite(axis)):
        raise exceptions.StructureError("Rotation axis must be non-zero.")
    u_x, u_y, u_z = (float(v) / norm for v in axis)
    theta = math.radians(float(angle_deg))
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    one_m = 1.0 - cos_t
    return np.array(
        [
            [
                cos_t + u_x * u_x * one_m,
                u_x * u_y * one_m - u_z * sin_t,
                u_x * u_z * one_m + u_y * sin_t,
            ],
            [
                u_y * u_x * one_m + u_z * sin_t,
                cos_t + u_y * u_y * one_m,
                u_y * u_z * one_m - u_x * sin_t,
            ],
            [
                u_z * u_x * one_m - u_y * sin_t,
                u_z * u_y * one_m + u_x * sin_t,
                cos_t + u_z * u_z * one_m,
            ],
        ],
        dtype=np.float64,
    )


def resolve_pivot_point(
    atoms: structure.AtomsData,
    sel_indices: np.ndarray,
    pivot: str | Sequence[float],
) -> np.ndarray:
    """Resolves ``'com'``, ``'centroid'``, ``'origin'``, or 3D point pivot."""
    if isinstance(pivot, str):
        key = pivot.strip().lower()
        if key == "origin" or sel_indices.size == 0:
            if key not in ("origin", "centroid", "center", "com"):
                raise exceptions.StructureError(f"Unknown pivot {pivot!r}.")
            return np.zeros(3, dtype=np.float64)
        sub_pos = atoms.positions[sel_indices]
        if key in ("centroid", "center"):
            return np.asarray(np.mean(sub_pos, axis=0), dtype=np.float64)
        if key == "com":
            masses = np.array(
                [
                    elements.get_atomic_mass(atoms.symbols[int(i)])
                    for i in sel_indices
                ],
                dtype=np.float64,
            )
            tot_m = float(np.sum(masses))
            return np.asarray(
                np.mean(sub_pos, axis=0)
                if tot_m <= 0.0
                else (masses[:, None] * sub_pos).sum(axis=0) / tot_m,
                dtype=np.float64,
            )
        raise exceptions.StructureError(f"Unknown pivot preset {pivot!r}.")
    piv_arr = np.asarray(pivot, dtype=np.float64)
    if piv_arr.shape != (3,) or not np.all(np.isfinite(piv_arr)):
        raise exceptions.StructureError("Pivot must be a finite 3-vector.")
    return piv_arr


def largest_remainder_counts(
    weights: Sequence[float],
    total_sites: int,
) -> list[int]:
    """Allocates exact integer counts summing to ``total_sites``."""
    expected = [w * float(total_sites) for w in weights]
    floors = [int(math.floor(val + 1e-12)) for val in expected]
    deficit = total_sites - sum(floors)
    if deficit > 0:
        order = sorted(
            range(len(weights)),
            key=lambda idx: (-(expected[idx] - floors[idx]), idx),
        )
        for idx in order[:deficit]:
            floors[idx] += 1
    elif deficit < 0:
        order = sorted(
            range(len(weights)),
            key=lambda idx: (expected[idx] - floors[idx], idx),
        )
        for idx in order[: abs(deficit)]:
            floors[idx] = max(0, floors[idx] - 1)
    return floors


def assign_disordered_sublattices(
    site_dists: list[dict[str, float]],
    seed: int,
) -> tuple[list[str | None], float, list[str]]:
    """Assigns deterministic species or ``None`` vacancies per sublattice."""
    groups: dict[tuple[tuple[str, float], ...], list[int]] = {}
    for idx, dist in enumerate(site_dists):
        sig = tuple(sorted((sym, round(w, 8)) for sym, w in dist.items()))
        groups.setdefault(sig, []).append(idx)

    rng = np.random.default_rng(seed)
    assigned: list[str | None] = [None] * len(site_dists)
    denom_err = 0.0
    notes: list[str] = []
    for sig in sorted(groups):
        g_idx = groups[sig]
        n_grp = len(g_idx)
        names = [item[0] for item in sig]
        weights = [site_dists[g_idx[0]][name] for name in names]
        vac_w = max(0.0, 1.0 - min(1.0, sum(weights)))
        if len(names) == 1 and vac_w <= 1e-8:
            for i_pos in g_idx:
                assigned[i_pos] = names[0]
            continue
        labels: list[str | None] = list(names) + (
            [None] if vac_w > 1e-8 else []
        )
        probs = list(weights) + ([vac_w] if vac_w > 1e-8 else [])
        p_sum = sum(probs)
        probs = [p / p_sum for p in probs] if p_sum > 0.0 else [1.0]
        if p_sum <= 0.0:
            labels = [None]
        counts = largest_remainder_counts(probs, n_grp)
        for prob, cnt in zip(probs, counts, strict=True):
            denom_err = max(denom_err, abs((float(cnt) / float(n_grp)) - prob))
        perm = rng.permutation(np.array(g_idx, dtype=np.int64))
        cur = 0
        for lbl, cnt in zip(labels, counts, strict=True):
            for p_i in perm[cur : cur + cnt]:
                assigned[int(p_i)] = lbl
            cur += cnt
        desc = "+".join(
            f"{l_s or 'Vac'}:{c}/{n_grp}"
            for l_s, c in zip(labels, counts, strict=True)
        )
        notes.append(f"Realized sublattice ({n_grp} sites) -> {desc}.")
    return assigned, denom_err, notes
