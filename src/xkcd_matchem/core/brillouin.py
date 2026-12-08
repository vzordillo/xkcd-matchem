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
"""Pure-NumPy/SciPy 3D first Brillouin zone and 14-Bravais k-path solver.

Constructs the exact Wigner-Seitz first Brillouin zone polyhedron in reciprocal
space via LLL-reduced Bragg-plane half-space intersection and classifies any
3D crystal lattice into all **14 3D Bravais lattices** (24 metric variants:
``CUB``, ``FCC``, ``BCC``, ``TET``, ``BCT1``/``BCT2``, ``ORC``,
``ORCF1``/``ORCF2``/``ORCF3``, ``ORCI``, ``ORCC``, ``HEX``, ``RHL1``/``RHL2``,
``MCL``, ``MCLC1``..``MCLC5``, and ``TRI1a``/``TRI1b``/``TRI2a``/``TRI2b``)
following Setyawan & Curtarolo, *Comput. Mater. Sci.* **49**, 299-312 (2010).
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import importlib
import itertools
import math
from typing import Any

import numpy as np
from scipy import spatial

from xkcd_matchem.core import exceptions
from xkcd_matchem.core import geometry
from xkcd_matchem.core import structure
from xkcd_matchem.core import symmetry
from xkcd_matchem.data import elements


_T_FCC = 0.5 * np.array(
    [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64
)
_T_BCC = 0.5 * np.array(
    [[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]], dtype=np.float64
)
_T_ORCC = np.array(
    [[0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
)
_T_MCLC = np.array(
    [[0.5, 0.5, 0.0], [-0.5, 0.5, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
)

_BRAVAIS_TO_SYSTEM: dict[str, str] = {
    "CUB": "cubic",
    "FCC": "fcc",
    "BCC": "bcc",
    "TET": "tetragonal",
    "BCT": "bct",
    "ORC": "orthorhombic",
    "ORCF": "orcf",
    "ORCI": "orci",
    "ORCC": "orcc",
    "HEX": "hexagonal",
    "RHL": "rhombohedral",
    "MCL": "monoclinic",
    "MCLC": "mclc",
    "TRI": "general",
}

_PEARSON_TO_BRAVAIS: dict[str, str] = {
    "cP": "CUB",
    "cF": "FCC",
    "cI": "BCC",
    "tP": "TET",
    "tI": "BCT",
    "oP": "ORC",
    "oF": "ORCF",
    "oI": "ORCI",
    "oS": "ORCC",
    "oC": "ORCC",
    "oA": "ORCC",
    "hP": "HEX",
    "hR": "RHL",
    "mP": "MCL",
    "mS": "MCLC",
    "mC": "MCLC",
    "aP": "TRI",
}


@dataclasses.dataclass(frozen=True)
class BrillouinFacet:
    """One planar Bragg-plane facet bounding the first Brillouin zone.

    Attributes:
      hkl: Reciprocal-lattice Miller vector ``(h, k, l)``.
      normal: Outward unit normal vector ``(3,)``.
      distance: Orthogonal distance ``||G|| / 2`` from Gamma in A^-1.
      vertices: Ordered CCW 3D corner coordinates ``(M, 3)`` in A^-1.
      area: Polygon facet area in A^-2.
    """

    hkl: tuple[int, int, int]
    normal: np.ndarray
    distance: float
    vertices: np.ndarray
    area: float


@dataclasses.dataclass(frozen=True)
class BrillouinZone:
    """Converged first Brillouin zone polyhedron and high-symmetry path.

    Attributes:
      vertices: Unique BZ polyhedron corners ``(V, 3)`` in A^-1.
      facets: Bounding Bragg-plane facets ordered by area.
      reciprocal_cell: Reciprocal basis matrix ``B = 2*pi*(A_p^-1)^T`` (3x3).
      lattice_system: Lowercase Bravais/system identifier preserving backward
        compatibility (``"cubic"``, ``"fcc"``, ``"bcc"``, ``"tetragonal"``,
        ``"bct"``, ``"orthorhombic"``, ``"orcf"``, ``"orci"``, ``"orcc"``,
        ``"hexagonal"``, ``"rhombohedral"``, ``"monoclinic"``, ``"mclc"``, or
        ``"general"`` for triclinic ``TRI``).
      high_symmetry_points: Mapping of point names to Cartesian ``k`` (A^-1).
      default_path: Canonical ordered k-point label tour.
      volume: Exact convex-hull Brillouin zone volume in A^-3.
      expected_volume: Analytical ``(2*pi)^3 / |det(A_p)|`` volume in A^-3.
      volume_error_rel: Relative error ``|V - V_expected| / V_expected``.
      classification_method: Path classifier (``"heuristic"`` or
        ``"seekpath"``).
      bravais_lattice: Canonical 14-Bravais Setyawan-Curtarolo code (``"CUB"``,
        ``"FCC"``, ``"BCC"``, ``"TET"``, ``"BCT"``, ``"ORC"``, ``"ORCF"``,
        ``"ORCI"``, ``"ORCC"``, ``"HEX"``, ``"RHL"``, ``"MCL"``, ``"MCLC"``,
        or ``"TRI"``).
      bravais_variant: Specific metric sub-variant (e.g. ``"BCT1"``,
        ``"BCT2"``, ``"ORCF1"``, ``"ORCF2"``, ``"ORCF3"``, ``"RHL1"``,
        ``"RHL2"``, ``"MCLC1"``..``"MCLC5"``, ``"TRI1a"``..``"TRI2b"``).
    """

    vertices: np.ndarray
    facets: tuple[BrillouinFacet, ...]
    reciprocal_cell: np.ndarray
    lattice_system: str
    high_symmetry_points: dict[str, np.ndarray]
    default_path: tuple[str, ...]
    volume: float = 0.0
    expected_volume: float = 0.0
    volume_error_rel: float = 0.0
    classification_method: str = "heuristic"
    bravais_lattice: str = ""
    bravais_variant: str = ""


def _has_translation(
    frac: np.ndarray,
    symbols: Sequence[str],
    shift: tuple[float, float, float],
) -> bool:
    """Returns True if fractional coordinates are invariant under ``shift``."""
    if len(frac) < 2:
        return False
    sh = np.asarray(shift, dtype=np.float64)
    by_sym: dict[str, list[int]] = {}
    for idx, sym in enumerate(symbols):
        by_sym.setdefault(sym, []).append(idx)
    for indices in by_sym.values():
        sub = frac[indices]
        shifted = sub[:, None, :] + sh[None, None, :] - sub[None, :, :]
        diffs = np.mod(shifted + 0.5, 1.0) - 0.5
        max_err = np.max(np.abs(diffs), axis=2)
        if not np.all(np.any(max_err < 1e-3, axis=1)):
            return False
    return True


def _reduce_conventional_cell(atoms: structure.AtomsData) -> np.ndarray:
    """Reduces F/I/C/A/B/R conventional cells to primitive lattice vectors."""
    if atoms.cell is None:
        raise exceptions.StructureError("Crystal cell is missing.")
    cell = np.asarray(atoms.cell, dtype=np.float64)
    if len(atoms) < 2 or not all(atoms.pbc):
        return cell
    frac = atoms.fractional_positions()
    f_shifts = ((0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0))
    r_obv = (
        (2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        (1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0),
    )
    r_rev = (
        (1.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0),
        (2.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0),
    )
    candidates: tuple[
        tuple[tuple[tuple[float, float, float], ...], np.ndarray], ...
    ] = (
        (f_shifts, _T_FCC),
        (((0.5, 0.5, 0.5),), _T_BCC),
        (
            ((0.5, 0.5, 0.0),),
            np.array([[0.5, 0.5, 0.0], [-0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]),
        ),
        (
            ((0.0, 0.5, 0.5),),
            np.array([[1.0, 0.0, 0.0], [0.0, 0.5, -0.5], [0.0, 0.5, 0.5]]),
        ),
        (
            ((0.5, 0.0, 0.5),),
            np.array([[0.5, 0.0, -0.5], [0.0, 1.0, 0.0], [0.5, 0.0, 0.5]]),
        ),
        (
            r_obv,
            np.array([[2, 1, 1], [-1, 1, 1], [-1, -2, 1]], dtype=np.float64)
            / 3.0,
        ),
        (
            r_rev,
            np.array([[1, -1, 1], [1, 2, 1], [-2, -1, 1]], dtype=np.float64)
            / 3.0,
        ),
    )
    for shifts, t_mat in candidates:
        if all(_has_translation(frac, atoms.symbols, s) for s in shifts):
            return np.asarray(t_mat @ cell, dtype=np.float64)
    return cell


def _lll_reduce_rows(basis: np.ndarray) -> np.ndarray:
    """Applies 3D LLL lattice basis reduction while preserving lattice span."""
    return geometry.lll_reduce_cell(basis)


def _load_seekpath_module(backend_key: str) -> Any | None:
    """Resolves optional ``seekpath`` module according to ``backend_key``."""
    if backend_key not in ("heuristic", "seekpath", "auto"):
        raise exceptions.StructureError(
            f"Unsupported Brillouin zone backend {backend_key!r}; "
            "expected 'heuristic', 'seekpath', or 'auto'."
        )
    if backend_key == "heuristic":
        return None
    try:
        return importlib.import_module("seekpath")
    except ImportError as exc:
        if backend_key == "seekpath":
            raise exceptions.OptionalDependencyError(
                "Brillouin zone backend='seekpath' requires the optional "
                "'seekpath' package (pip install seekpath)."
            ) from exc
        return None


def _classify_with_seekpath(
    source: structure.AtomsData | np.ndarray | Sequence[Sequence[float]],
    raw_cell: np.ndarray,
    use_primitive: bool,
    sk_mod: Any,
) -> tuple[
    np.ndarray,
    np.ndarray,
    str,
    str,
    str,
    dict[str, np.ndarray],
    tuple[str, ...],
]:
    """Standardizes primitive cell and k-path via SeeK-path."""
    if isinstance(source, structure.AtomsData) and len(source) > 0:
        frac_pos = source.fractional_positions().tolist()
        numbers = [
            elements.get_element(sym).atomic_number for sym in source.symbols
        ]
    else:
        frac_pos = [[0.0, 0.0, 0.0]]
        numbers = [1]
    sk_res = sk_mod.get_path((raw_cell.tolist(), frac_pos, numbers))
    prim = (
        np.asarray(sk_res["primitive_lattice"], dtype=np.float64)
        if use_primitive and "primitive_lattice" in sk_res
        else raw_cell
    )
    recip = 2.0 * math.pi * np.linalg.inv(prim).T
    raw_bravais = str(sk_res.get("bravais_lattice", "general"))
    bravais_code = _PEARSON_TO_BRAVAIS.get(raw_bravais, raw_bravais.upper())
    variant_code = str(sk_res.get("bravais_lattice_extended", bravais_code))
    sys_name = _BRAVAIS_TO_SYSTEM.get(bravais_code, raw_bravais.lower())
    sym_pts: dict[str, np.ndarray] = {}
    for raw_lbl, frac_k in sk_res.get("point_coords", {}).items():
        lbl = "G" if raw_lbl == "GAMMA" else str(raw_lbl)
        sym_pts[lbl] = np.asarray(
            np.asarray(frac_k, dtype=np.float64) @ recip, dtype=np.float64
        )
    if "G" not in sym_pts:
        sym_pts["G"] = np.zeros(3, dtype=np.float64)
    walk: list[str] = []
    for seg in sk_res.get("path", ()):
        u_lbl = "G" if seg[0] == "GAMMA" else str(seg[0])
        v_lbl = "G" if seg[1] == "GAMMA" else str(seg[1])
        if not walk:
            walk.extend([u_lbl, v_lbl])
        elif walk[-1] == u_lbl:
            walk.append(v_lbl)
        else:
            walk.extend([u_lbl, v_lbl])
    path = tuple(walk) if walk else ("G",)
    return prim, recip, sys_name, bravais_code, variant_code, sym_pts, path


def _niggli_reduce_matrix(cell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reduces a ``(3, 3)`` basis via public ``symmetry.niggli_reduce``."""
    dummy = structure.AtomsData(
        symbols=["H"],
        positions=np.zeros((1, 3), dtype=np.float64),
        cell=cell,
        pbc=(True, True, True),
    )
    red_atoms = symmetry.niggli_reduce(dummy)
    niggli_cell = np.asarray(red_atoms.cell, dtype=np.float64)
    u_mat = np.round(niggli_cell @ np.linalg.inv(cell)).astype(np.int64)
    return niggli_cell, u_mat


def _rot_order(rot_int: np.ndarray) -> int:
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


def _prim_axis_vector(rot_int: np.ndarray, order: int) -> np.ndarray | None:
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
            div = math.gcd(
                int(abs(vec[0])), int(abs(vec[1])), int(abs(vec[2]))
            )
            out = vec // max(div, 1)
            for val in out:
                if val != 0:
                    if val < 0:
                        out = -out
                    break
            return out
    return None


def _perp_lattice_vectors(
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


def _is_half_lattice_sum(vec_sum: np.ndarray) -> bool:
    """Returns True when ``vec_sum / 2`` is an integer lattice vector."""
    return bool(np.all(np.mod(np.abs(vec_sum), 2) == 0))


def _axes_by_order(
    lat_rots: Sequence[np.ndarray],
) -> dict[int, list[np.ndarray]]:
    """Extracts unique primitive rotation-axis integer vectors by order."""
    axes_map: dict[int, list[np.ndarray]] = {2: [], 3: [], 4: [], 6: []}
    for r_mat in lat_rots:
        order = _rot_order(r_mat)
        if order in axes_map:
            ax_v = _prim_axis_vector(r_mat, order)
            if ax_v is not None and not any(
                np.array_equal(ax_v, prev) or np.array_equal(-ax_v, prev)
                for prev in axes_map[order]
            ):
                axes_map[order].append(ax_v)
    return axes_map


_ScBravaisSpec = tuple[
    str,
    str,
    np.ndarray,
    dict[str, tuple[float, float, float]],
    tuple[str, ...],
]


def _orient_pos_float(mat: np.ndarray) -> np.ndarray:
    """Ensures ``det(mat) > 0`` by flipping the last row sign when negative."""
    out = np.array(mat, dtype=np.float64, copy=True)
    if float(np.linalg.det(out)) < 0.0:
        out[2] = -out[2]
    return out


def _sc_cubic(
    niggli_cell: np.ndarray,
    axes_4: Sequence[np.ndarray],
) -> _ScBravaisSpec:
    """Builds Setyawan-Curtarolo primitive transform & k-points for cubic."""
    p_conv = _orient_pos_float(np.vstack(axes_4[:3]))
    det_p = int(round(abs(float(np.linalg.det(p_conv)))))
    if det_p == 4:
        m_mat = _T_FCC @ p_conv
        pts = {
            "G": (0.0, 0.0, 0.0),
            "K": (0.375, 0.375, 0.75),
            "L": (0.5, 0.5, 0.5),
            "U": (0.625, 0.25, 0.625),
            "W": (0.5, 0.25, 0.75),
            "X": (0.5, 0.0, 0.5),
        }
        fcc_path: tuple[str, ...] = ("G", "X", "W", "K", "G", "L")
        return "FCC", "FCC", m_mat @ niggli_cell, pts, fcc_path
    if det_p == 2:
        m_mat = _T_BCC @ p_conv
        pts = {
            "G": (0.0, 0.0, 0.0),
            "H": (0.5, -0.5, 0.5),
            "P": (0.25, 0.25, 0.25),
            "N": (0.0, 0.0, 0.5),
        }
        return "BCC", "BCC", m_mat @ niggli_cell, pts, ("G", "H", "N", "G", "P")
    pts = {
        "G": (0.0, 0.0, 0.0),
        "M": (0.5, 0.5, 0.0),
        "R": (0.5, 0.5, 0.5),
        "X": (0.0, 0.5, 0.0),
    }
    return "CUB", "CUB", p_conv @ niggli_cell, pts, ("G", "X", "M", "G", "R")


def _sc_tetragonal(
    niggli_cell: np.ndarray,
    mc: np.ndarray,
) -> _ScBravaisSpec:
    """Builds Setyawan-Curtarolo ``TET`` and ``BCT1``/``BCT2`` k-points."""
    perp = _perp_lattice_vectors(niggli_cell, mc)
    p_conv = np.eye(3, dtype=np.float64)
    path: tuple[str, ...]
    for idx, ma in enumerate(perp[:8]):
        va = ma.astype(np.float64) @ niggli_cell
        na = float(np.linalg.norm(va))
        found = False
        for mb in perp[idx + 1 : 16]:
            vb = mb.astype(np.float64) @ niggli_cell
            if (
                abs(float(np.linalg.norm(vb)) - na) <= 1e-2 * na
                and abs(float(np.dot(va, vb))) <= 1e-2 * na * na
            ):
                cand = _orient_pos_float(np.vstack([ma, mb, mc]))
                if int(round(abs(float(np.linalg.det(cand))))) in (1, 2):
                    p_conv = cand
                    found = True
                    break
        if found:
            break
    det_p = int(round(abs(float(np.linalg.det(p_conv)))))
    conv_cell = p_conv @ niggli_cell
    a_len = float(np.linalg.norm(conv_cell[0]))
    c_len = float(np.linalg.norm(conv_cell[2]))
    if det_p == 1:
        pts = {
            "G": (0.0, 0.0, 0.0),
            "A": (0.5, 0.5, 0.5),
            "M": (0.5, 0.5, 0.0),
            "R": (0.0, 0.5, 0.5),
            "X": (0.0, 0.5, 0.0),
            "Z": (0.0, 0.0, 0.5),
        }
        path = ("G", "X", "M", "G", "Z", "R", "A", "Z")
        return "TET", "TET", conv_cell, pts, path

    sc_prim = (_T_BCC @ p_conv) @ niggli_cell
    if c_len <= a_len:
        eta = 0.25 * (1.0 + (c_len * c_len) / (a_len * a_len))
        pts = {
            "G": (0.0, 0.0, 0.0),
            "M": (-0.5, 0.5, 0.5),
            "N": (0.0, 0.5, 0.0),
            "P": (0.25, 0.25, 0.25),
            "X": (0.0, 0.0, 0.5),
            "Z": (eta, eta, -eta),
            "Z1": (-eta, 1.0 - eta, eta),
        }
        path = ("G", "X", "M", "G", "Z", "P", "N", "Z1", "M")
        return "BCT", "BCT1", sc_prim, pts, path

    ratio = (a_len * a_len) / (c_len * c_len)
    eta = 0.25 * (1.0 + ratio)
    zeta = 0.5 * ratio
    pts = {
        "G": (0.0, 0.0, 0.0),
        "N": (0.0, 0.5, 0.0),
        "P": (0.25, 0.25, 0.25),
        "S": (-eta, eta, eta),
        "S1": (eta, 1.0 - eta, -eta),
        "X": (0.0, 0.0, 0.5),
        "Y": (-zeta, zeta, 0.5),
        "Y1": (0.5, 0.5, -zeta),
        "Z": (0.5, 0.5, -0.5),
    }
    path = ("G", "X", "Y", "S", "G", "Z", "S1", "N", "P", "Y1", "Z")
    return "BCT", "BCT2", sc_prim, pts, path


def _sc_orcf_variants(
    sc_prim: np.ndarray,
    a_l: float,
    b_l: float,
    c_l: float,
) -> _ScBravaisSpec:
    """Constructs ``ORCF1``, ``ORCF2``, and ``ORCF3`` k-point tables."""
    a2, b2, c2 = a_l * a_l, b_l * b_l, c_l * c_l
    inv_diff = (1.0 / a2) - ((1.0 / b2) + (1.0 / c2))
    path: tuple[str, ...]
    if abs(inv_diff) <= 1e-4 / a2 or inv_diff > 0.0:
        variant = "ORCF3" if abs(inv_diff) <= 1e-4 / a2 else "ORCF1"
        zeta = 0.25 * (1.0 + a2 / b2 - a2 / c2)
        eta = 0.5 if variant == "ORCF3" else 0.25 * (1.0 + a2 / b2 + a2 / c2)
        pts = {
            "G": (0.0, 0.0, 0.0),
            "A": (0.5, 0.5 + zeta, zeta),
            "A1": (0.5, 0.5 - zeta, 1.0 - zeta),
            "L": (0.5, 0.5, 0.5),
            "T": (1.0, 0.5, 0.5),
            "X": (0.0, eta, eta),
            "X1": (1.0, 1.0 - eta, 1.0 - eta),
            "Y": (0.5, 0.0, 0.5),
            "Z": (0.5, 0.5, 0.0),
        }
        path = ("G", "Y", "T", "Z", "G", "X", "A1", "Y")
        return "ORCF", variant, sc_prim, pts, path

    phi = 0.25 * (1.0 + c2 / b2 - c2 / a2)
    eta = 0.25 * (1.0 + a2 / b2 - a2 / c2)
    delta = 0.25 * (1.0 + b2 / a2 - b2 / c2)
    pts = {
        "G": (0.0, 0.0, 0.0),
        "C": (0.5, 0.5 - eta, 1.0 - eta),
        "C1": (0.5, 0.5 + eta, eta),
        "D": (0.5 - delta, 0.5, 1.0 - delta),
        "D1": (0.5 + delta, 0.5, delta),
        "L": (0.5, 0.5, 0.5),
        "H": (1.0 - phi, 0.5 - phi, 0.5),
        "H1": (phi, 0.5 + phi, 0.5),
        "X": (0.0, 0.5, 0.5),
        "Y": (0.5, 0.0, 0.5),
        "Z": (0.5, 0.5, 0.0),
    }
    path = ("G", "Y", "C", "D", "X", "G", "Z", "D1", "H", "C")
    return "ORCF", "ORCF2", sc_prim, pts, path


def _sc_orthorhombic(
    niggli_cell: np.ndarray,
    axes_2: Sequence[np.ndarray],
) -> _ScBravaisSpec:
    """Builds Setyawan-Curtarolo ``ORC``, ``ORCF``, ``ORCI``, and ``ORCC``."""
    e_vecs = [np.asarray(v, dtype=np.int64) for v in axes_2[:3]]
    e_lens = [
        float(np.linalg.norm(v.astype(np.float64) @ niggli_cell))
        for v in e_vecs
    ]
    order_abc = sorted(range(3), key=lambda i: e_lens[i])
    p_sorted = _orient_pos_float(np.vstack([e_vecs[i] for i in order_abc]))
    det_p = int(round(abs(float(np.linalg.det(p_sorted)))))
    a_l, b_l, c_l = (e_lens[i] for i in order_abc)
    path: tuple[str, ...]

    if det_p == 1:
        pts = {
            "G": (0.0, 0.0, 0.0),
            "R": (0.5, 0.5, 0.5),
            "S": (0.5, 0.5, 0.0),
            "T": (0.0, 0.5, 0.5),
            "U": (0.5, 0.0, 0.5),
            "X": (0.5, 0.0, 0.0),
            "Y": (0.0, 0.5, 0.0),
            "Z": (0.0, 0.0, 0.5),
        }
        path = ("G", "X", "S", "Y", "G", "Z", "U", "R", "T", "Z")
        return "ORC", "ORC", p_sorted @ niggli_cell, pts, path

    if det_p == 4:
        sc_orcf = (_T_FCC @ p_sorted) @ niggli_cell
        return _sc_orcf_variants(sc_orcf, a_l, b_l, c_l)

    if _is_half_lattice_sum(e_vecs[0] + e_vecs[1] + e_vecs[2]):
        a2, b2, c2 = a_l * a_l, b_l * b_l, c_l * c_l
        zeta = 0.25 * (1.0 + a2 / c2)
        eta = 0.25 * (1.0 + b2 / c2)
        delta = (b2 - a2) / (4.0 * c2)
        mu = (a2 + b2) / (4.0 * c2)
        pts = {
            "G": (0.0, 0.0, 0.0),
            "L": (-mu, mu, 0.5 - delta),
            "L1": (mu, -mu, 0.5 + delta),
            "L2": (0.5 - delta, 0.5 + delta, -mu),
            "R": (0.0, 0.5, 0.0),
            "S": (0.5, 0.0, 0.0),
            "T": (0.0, 0.0, 0.5),
            "W": (0.25, 0.25, 0.25),
            "X": (-zeta, zeta, zeta),
            "X1": (zeta, 1.0 - zeta, -zeta),
            "Y": (eta, -eta, eta),
            "Y1": (1.0 - eta, eta, -eta),
            "Z": (0.5, 0.5, -0.5),
        }
        path = ("G", "X", "L", "T", "W", "R", "X1", "Z", "G", "Y", "S", "W")
        return "ORCI", "ORCI", (_T_BCC @ p_sorted) @ niggli_cell, pts, path

    # Base-centered ORCC: locate the centered face pair (i, j) with a < b.
    pair_ij = (0, 1)
    idx_k = 2
    for i_idx, j_idx in ((0, 1), (0, 2), (1, 2)):
        if _is_half_lattice_sum(e_vecs[i_idx] + e_vecs[j_idx]):
            pair_ij = (
                (i_idx, j_idx)
                if e_lens[i_idx] <= e_lens[j_idx]
                else (j_idx, i_idx)
            )
            idx_k = 3 - i_idx - j_idx
            break
    p_orcc = _orient_pos_float(
        np.vstack([e_vecs[pair_ij[0]], e_vecs[pair_ij[1]], e_vecs[idx_k]])
    )
    a_c, b_c = e_lens[pair_ij[0]], e_lens[pair_ij[1]]
    zeta = 0.25 * (1.0 + (a_c * a_c) / (b_c * b_c))
    pts = {
        "G": (0.0, 0.0, 0.0),
        "A": (zeta, zeta, 0.5),
        "A1": (-zeta, 1.0 - zeta, 0.5),
        "R": (0.0, 0.5, 0.5),
        "S": (0.0, 0.5, 0.0),
        "T": (-0.5, 0.5, 0.5),
        "X": (zeta, zeta, 0.0),
        "X1": (-zeta, 1.0 - zeta, 0.0),
        "Y": (-0.5, 0.5, 0.0),
        "Z": (0.0, 0.0, 0.5),
    }
    path = ("G", "X", "S", "R", "A", "Z", "G", "Y", "X1", "A1", "T", "Y")
    return "ORCC", "ORCC", (_T_ORCC @ p_orcc) @ niggli_cell, pts, path


def _sc_hexagonal(
    niggli_cell: np.ndarray,
    lat_rots: Sequence[np.ndarray],
    mc: np.ndarray,
) -> _ScBravaisSpec:
    """Builds Setyawan-Curtarolo ``HEX`` (gamma = 120 deg) k-points."""
    r3_list = [
        r
        for r in lat_rots
        if _rot_order(r) == 3 and int(round(float(np.linalg.det(r)))) == 1
    ]
    perp = _perp_lattice_vectors(niggli_cell, mc)
    ma = perp[0]
    mb = r3_list[0] @ ma
    va_cart = ma.astype(np.float64) @ niggli_cell
    vb_cart = mb.astype(np.float64) @ niggli_cell
    if float(np.dot(va_cart, vb_cart)) > 0.0:
        mb = -mb
    p_hex = _orient_pos_float(np.vstack([ma, mb, mc]))
    pts = {
        "G": (0.0, 0.0, 0.0),
        "A": (0.0, 0.0, 0.5),
        "H": (1.0 / 3.0, 1.0 / 3.0, 0.5),
        "K": (1.0 / 3.0, 1.0 / 3.0, 0.0),
        "L": (0.5, 0.0, 0.5),
        "M": (0.5, 0.0, 0.0),
    }
    hex_path: tuple[str, ...] = ("G", "M", "K", "G", "A", "L", "H", "A")
    return "HEX", "HEX", p_hex @ niggli_cell, pts, hex_path


def _sc_rhombohedral(
    niggli_cell: np.ndarray,
    lat_rots: Sequence[np.ndarray],
) -> _ScBravaisSpec:
    """Builds Setyawan-Curtarolo ``RHL1`` (alpha < 90) and ``RHL2`` (> 90)."""
    r3 = next(
        r
        for r in lat_rots
        if _rot_order(r) == 3 and int(round(float(np.linalg.det(r)))) == 1
    )
    best_norm = float("inf")
    best_m = np.eye(3, dtype=np.float64)
    path: tuple[str, ...]
    for m_tup in itertools.product(range(-2, 3), repeat=3):
        if m_tup == (0, 0, 0):
            continue
        v1 = np.array(m_tup, dtype=np.int64)
        v2 = r3 @ v1
        v3 = r3 @ v2
        cand = np.vstack([v1, v2, v3]).astype(np.float64)
        det_val = int(round(float(np.linalg.det(cand))))
        if abs(det_val) == 1:
            if det_val < 0:
                cand = -cand
            v_norm = float(np.linalg.norm(cand[0] @ niggli_cell))
            if v_norm < best_norm - 1e-9:
                best_norm = v_norm
                best_m = cand
    sc_prim = best_m @ niggli_cell
    a_len = float(np.linalg.norm(sc_prim[0]))
    cos_alpha = max(
        -0.999999,
        min(0.999999, float(np.dot(sc_prim[0], sc_prim[1])) / (a_len * a_len)),
    )
    alpha_rad = math.acos(cos_alpha)
    if cos_alpha > 0.0:
        eta = (1.0 + 4.0 * cos_alpha) / (2.0 + 4.0 * cos_alpha)
        nu = 0.75 - 0.5 * eta
        pts = {
            "G": (0.0, 0.0, 0.0),
            "B": (eta, 0.5, 1.0 - eta),
            "B1": (0.5, 1.0 - eta, eta - 1.0),
            "F": (0.5, 0.5, 0.0),
            "L": (0.5, 0.0, 0.0),
            "L1": (0.0, 0.0, -0.5),
            "P": (eta, nu, nu),
            "P1": (1.0 - nu, 1.0 - nu, 1.0 - eta),
            "P2": (nu, nu, eta - 1.0),
            "Q": (1.0 - nu, nu, 0.0),
            "X": (nu, 0.0, -nu),
            "Z": (0.5, 0.5, 0.5),
        }
        path = ("G", "L", "B1", "B", "Z", "G", "X", "Q", "F", "P1", "Z")
        return "RHL", "RHL1", sc_prim, pts, path

    tan_half = math.tan(0.5 * alpha_rad)
    eta = 1.0 / (2.0 * tan_half * tan_half)
    nu = 0.75 - 0.5 * eta
    pts = {
        "G": (0.0, 0.0, 0.0),
        "F": (0.5, -0.5, 0.0),
        "L": (0.5, 0.0, 0.0),
        "P": (1.0 - nu, -nu, 1.0 - nu),
        "P1": (nu, nu - 1.0, nu - 1.0),
        "Q": (eta, eta, eta),
        "Q1": (1.0 - eta, -eta, -eta),
        "Z": (0.5, -0.5, 0.5),
    }
    path = ("G", "P", "Z", "Q", "G", "F", "P1", "Q1", "L", "Z")
    return "RHL", "RHL2", sc_prim, pts, path


def _reduce_2d_pair(
    ub_in: np.ndarray,
    uc_in: np.ndarray,
    niggli_cell: np.ndarray,
    *,
    keep_ub_fixed: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-reduces 2D sublattice vectors ``(ub, uc)`` with acute angle."""
    ub = np.array(ub_in, dtype=np.int64, copy=True)
    uc = np.array(uc_in, dtype=np.int64, copy=True)
    for _ in range(32):
        vb = ub.astype(np.float64) @ niggli_cell
        vc = uc.astype(np.float64) @ niggli_cell
        b_sq = float(np.dot(vb, vb))
        q = round(float(np.dot(vb, vc)) / max(b_sq, 1e-18))
        if q != 0:
            uc = uc - q * ub
            vc = uc.astype(np.float64) @ niggli_cell
        if not keep_ub_fixed and float(np.dot(vc, vc)) < b_sq - 1e-9:
            ub, uc = uc, ub
        else:
            break
    vb = ub.astype(np.float64) @ niggli_cell
    vc = uc.astype(np.float64) @ niggli_cell
    if float(np.dot(vb, vc)) < -1e-9:
        uc = -uc
    return ub, uc


def _sc_mclc_variants(
    sc_prim: np.ndarray,
    a_l: float,
    b_l: float,
    c_l: float,
    cos_al: float,
) -> _ScBravaisSpec:
    """Constructs ``MCLC1``..``MCLC5`` k-point tables from conventional cell."""
    sin2_al = max(1.0 - cos_al * cos_al, 1e-12)
    recip_sc = 2.0 * math.pi * np.linalg.inv(sc_prim).T
    b1_n = float(np.linalg.norm(recip_sc[0]))
    b2_n = float(np.linalg.norm(recip_sc[1]))
    cos_kg = float(np.dot(recip_sc[0], recip_sc[1])) / max(b1_n * b2_n, 1e-12)
    a2, b2 = a_l * a_l, b_l * b_l
    path: tuple[str, ...]

    if cos_kg <= 1e-5:
        variant = "MCLC2" if abs(cos_kg) <= 1e-5 else "MCLC1"
        zeta = (2.0 - b_l * cos_al / c_l) / (4.0 * sin2_al)
        eta = 0.5 + 2.0 * zeta * c_l * cos_al / b_l
        psi = 0.75 - a2 / (4.0 * b2 * sin2_al)
        phi = psi + (0.75 - psi) * b_l * cos_al / c_l
        pts = {
            "G": (0.0, 0.0, 0.0),
            "N": (0.5, 0.0, 0.0),
            "N1": (0.0, -0.5, 0.0),
            "F": (1.0 - zeta, 1.0 - zeta, 1.0 - eta),
            "F1": (zeta, zeta, eta),
            "F2": (-zeta, -zeta, 1.0 - eta),
            "I": (phi, 1.0 - phi, 0.5),
            "I1": (1.0 - phi, phi - 1.0, 0.5),
            "L": (0.5, 0.5, 0.5),
            "M": (0.5, 0.0, 0.5),
            "X": (1.0 - psi, psi - 1.0, 0.0),
            "X1": (psi, 1.0 - psi, 0.0),
            "X2": (psi - 1.0, -psi, 0.0),
            "Y": (0.5, 0.5, 0.0),
            "Y1": (-0.5, -0.5, 0.0),
            "Z": (0.0, 0.0, 0.5),
        }
        path = (
            "G",
            "Y",
            "F",
            "L",
            "I",
            "I1",
            "Z",
            "F1",
            "Y",
            "X1",
            "X",
            "G",
            "N",
            "M",
        )
        return "MCLC", variant, sc_prim, pts, path

    crit = (b_l * cos_al / c_l) + (b2 * sin2_al / a2) - 1.0
    if crit <= 1e-5:
        variant = "MCLC4" if abs(crit) <= 1e-5 else "MCLC3"
        mu = 0.25 * (1.0 + b2 / a2)
        delta = b_l * c_l * cos_al / (2.0 * a2)
        zeta = mu - 0.25 + (1.0 - b_l * cos_al / c_l) / (4.0 * sin2_al)
        eta = 0.5 + 2.0 * zeta * c_l * cos_al / b_l
        phi = 1.0 + zeta - 2.0 * mu
        psi = eta - 2.0 * delta
        pts = {
            "G": (0.0, 0.0, 0.0),
            "F": (1.0 - phi, 1.0 - phi, 1.0 - psi),
            "F1": (phi, phi - 1.0, psi),
            "F2": (1.0 - phi, -phi, 1.0 - psi),
            "H": (zeta, zeta, eta),
            "H1": (1.0 - zeta, -zeta, 1.0 - eta),
            "H2": (-zeta, -zeta, 1.0 - eta),
            "I": (0.5, -0.5, 0.5),
            "M": (0.5, 0.0, 0.5),
            "N": (0.5, 0.0, 0.0),
            "N1": (0.0, -0.5, 0.0),
            "X": (0.5, -0.5, 0.0),
            "Y": (mu, mu, delta),
            "Y1": (1.0 - mu, -mu, -delta),
            "Y2": (-mu, -mu, -delta),
            "Y3": (mu, mu - 1.0, delta),
            "Z": (0.0, 0.0, 0.5),
        }
        path = (
            "G",
            "Y",
            "F",
            "H",
            "Z",
            "I",
            "F1",
            "H1",
            "Y1",
            "X",
            "G",
            "N",
            "M",
        )
        return "MCLC", variant, sc_prim, pts, path

    zeta = 0.25 * (b2 / a2 + (1.0 - b_l * cos_al / c_l) / sin2_al)
    eta = 0.5 + 2.0 * zeta * c_l * cos_al / b_l
    mu = 0.5 * eta + b2 / (4.0 * a2) - b_l * c_l * cos_al / (2.0 * a2)
    nu = 2.0 * mu - zeta
    omega = (4.0 * nu - 1.0 - b2 * sin2_al / a2) * c_l / (2.0 * b_l * cos_al)
    delta = zeta * c_l * cos_al / b_l + 0.5 * omega - 0.25
    rho = 1.0 - zeta * a2 / b2
    pts = {
        "G": (0.0, 0.0, 0.0),
        "F": (nu, nu, omega),
        "F1": (1.0 - nu, 1.0 - nu, 1.0 - omega),
        "F2": (nu, nu - 1.0, omega),
        "H": (zeta, zeta, eta),
        "H1": (1.0 - zeta, -zeta, 1.0 - eta),
        "H2": (-zeta, -zeta, 1.0 - eta),
        "I": (rho, 1.0 - rho, 0.5),
        "I1": (1.0 - rho, rho - 1.0, 0.5),
        "L": (0.5, 0.5, 0.5),
        "M": (0.5, 0.0, 0.5),
        "N": (0.5, 0.0, 0.0),
        "N1": (0.0, -0.5, 0.0),
        "X": (0.5, -0.5, 0.0),
        "Y": (mu, mu, delta),
        "Y1": (1.0 - mu, -mu, -delta),
        "Y2": (-mu, -mu, -delta),
        "Y3": (mu, mu - 1.0, delta),
        "Z": (0.0, 0.0, 0.5),
    }
    path = (
        "G",
        "Y",
        "F",
        "L",
        "I",
        "I1",
        "Z",
        "H",
        "F1",
        "H1",
        "Y1",
        "X",
        "G",
        "N",
        "M",
    )
    return "MCLC", "MCLC5", sc_prim, pts, path


def _sc_monoclinic(
    niggli_cell: np.ndarray,
    m_unique: np.ndarray,
) -> _ScBravaisSpec:
    """Builds Setyawan-Curtarolo ``MCL`` and ``MCLC1``..``MCLC5`` k-points."""
    perp = _perp_lattice_vectors(niggli_cell, m_unique, bound=3)
    ub0 = perp[0]
    uc0 = next(
        v
        for v in perp[1:]
        if int(round(abs(float(np.linalg.det(np.vstack([m_unique, ub0, v]))))))
        in (1, 2)
    )
    ub, uc = _reduce_2d_pair(ub0, uc0, niggli_cell)
    p_sub = np.vstack([m_unique, ub, uc]).astype(np.float64)
    if float(np.linalg.det(p_sub)) < 0.0:
        p_sub[0] = -p_sub[0]
    det_p = int(round(abs(float(np.linalg.det(p_sub)))))

    if det_p == 1:
        sc_prim = p_sub @ niggli_cell
        b_l = float(np.linalg.norm(sc_prim[1]))
        c_l = float(np.linalg.norm(sc_prim[2]))
        cos_al = max(
            0.0,
            min(0.999999, float(np.dot(sc_prim[1], sc_prim[2])) / (b_l * c_l)),
        )
        sin2_al = max(1.0 - cos_al * cos_al, 1e-12)
        eta = (1.0 - b_l * cos_al / c_l) / (2.0 * sin2_al)
        nu = 0.5 - eta * c_l * cos_al / b_l
        pts = {
            "G": (0.0, 0.0, 0.0),
            "A": (0.5, 0.5, 0.0),
            "C": (0.0, 0.5, 0.5),
            "D": (0.5, 0.0, 0.5),
            "D1": (0.5, 0.0, -0.5),
            "E": (0.5, 0.5, 0.5),
            "H": (0.0, eta, 1.0 - nu),
            "H1": (0.0, 1.0 - eta, nu),
            "H2": (0.0, eta, -nu),
            "M": (0.5, eta, 1.0 - nu),
            "M1": (0.5, 1.0 - eta, nu),
            "M2": (0.5, eta, -nu),
            "X": (0.0, 0.5, 0.0),
            "Y": (0.0, 0.0, 0.5),
            "Y1": (0.0, 0.0, -0.5),
            "Z": (0.5, 0.0, 0.0),
        }
        mcl_path: tuple[str, ...] = (
            "G",
            "Y",
            "H",
            "C",
            "E",
            "M1",
            "A",
            "X",
            "H1",
        )
        return "MCL", "MCL", sc_prim, pts, mcl_path

    # Base-centered MCLC: shortest orthogonal mb with (ma + mb)/2 in Z^3.
    cands_mb = [
        v
        for v in (ub, uc, ub + uc, ub - uc, *list(perp[:12]))
        if _is_half_lattice_sum(m_unique + v)
    ]
    cands_mb.sort(
        key=lambda v: float(np.linalg.norm(v.astype(np.float64) @ niggli_cell))
    )
    mb_c = cands_mb[0]
    mc_raw = next(
        v
        for v in (ub, uc, *perp[:12])
        if int(round(abs(float(np.linalg.det(np.vstack([m_unique, mb_c, v]))))))
        == 2
    )
    mb_r, mc_r = _reduce_2d_pair(mb_c, mc_raw, niggli_cell, keep_ub_fixed=True)
    ma_r = np.array(m_unique, dtype=np.int64, copy=True)
    p_try = np.vstack([ma_r, mb_r, mc_r]).astype(np.float64)
    if float(np.linalg.det(p_try)) < 0.0:
        ma_r = -ma_r
    p_conv = np.vstack([ma_r, mb_r, mc_r]).astype(np.float64)
    conv_cell = p_conv @ niggli_cell
    a_l = float(np.linalg.norm(conv_cell[0]))
    b_l = float(np.linalg.norm(conv_cell[1]))
    c_l = float(np.linalg.norm(conv_cell[2]))
    cos_al = max(
        1e-7,
        min(0.999999, float(np.dot(conv_cell[1], conv_cell[2])) / (b_l * c_l)),
    )
    sc_prim = (_T_MCLC @ p_conv) @ niggli_cell
    return _sc_mclc_variants(sc_prim, a_l, b_l, c_l, cos_al)


def _sc_triclinic(
    prim_cell: np.ndarray,
) -> _ScBravaisSpec:
    """Builds Setyawan-Curtarolo ``TRI1a``/``TRI1b``/``TRI2a``/``TRI2b``."""
    recip_p = 2.0 * math.pi * np.linalg.inv(prim_cell).T
    b_nig, u_b = _niggli_reduce_matrix(recip_p)
    norms = np.linalg.norm(b_nig, axis=1)
    cos_ka = float(np.dot(b_nig[1], b_nig[2])) / max(norms[1] * norms[2], 1e-12)
    cos_kb = float(np.dot(b_nig[0], b_nig[2])) / max(norms[0] * norms[2], 1e-12)
    cos_kg = float(np.dot(b_nig[0], b_nig[1])) / max(norms[0] * norms[1], 1e-12)
    angles = [
        math.degrees(math.acos(max(-1.0, min(1.0, c_v))))
        for c_v in (cos_ka, cos_kb, cos_kg)
    ]
    all_acute = all(ang < 89.95 for ang in angles)
    has_right = any(abs(ang - 90.0) <= 0.05 for ang in angles)

    # Even permutations place target pair at k_gamma = angle(b1, b2):
    # perm (0,1,2) -> k_gamma is orig k_gamma (idx 2)
    # perm (1,2,0) -> k_gamma is orig k_alpha (idx 0)
    # perm (2,0,1) -> k_gamma is orig k_beta  (idx 1)
    even_perms = {
        2: np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64),
        0: np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float64),
        1: np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float64),
    }
    if all_acute:
        target_idx = int(np.argmax(angles))
        variant = "TRI1b"
        use_type_b = True
    elif has_right:
        target_idx = int(np.argmin([abs(a - 90.0) for a in angles]))
        other_angs = [angles[i] for i in range(3) if i != target_idx]
        use_type_b = all(a < 90.0 for a in other_angs)
        variant = "TRI2b" if use_type_b else "TRI2a"
    else:
        target_idx = int(np.argmin(angles))
        variant = "TRI1a"
        use_type_b = False

    u_tot = even_perms[target_idx] @ u_b.astype(np.float64)
    sc_prim = np.linalg.inv(u_tot).T @ prim_cell
    if use_type_b:
        pts = {
            "G": (0.0, 0.0, 0.0),
            "L": (0.5, -0.5, 0.0),
            "M": (0.0, 0.0, 0.5),
            "N": (-0.5, -0.5, 0.5),
            "R": (0.0, -0.5, 0.5),
            "X": (0.0, -0.5, 0.0),
            "Y": (0.5, 0.0, 0.0),
            "Z": (-0.5, 0.0, 0.5),
        }
    else:
        pts = {
            "G": (0.0, 0.0, 0.0),
            "L": (0.5, 0.5, 0.0),
            "M": (0.0, 0.5, 0.5),
            "N": (0.5, 0.0, 0.5),
            "R": (0.5, 0.5, 0.5),
            "X": (0.5, 0.0, 0.0),
            "Y": (0.0, 0.5, 0.0),
            "Z": (0.0, 0.0, 0.5),
        }
    path = ("G", "X", "Y", "G", "Z", "R", "G", "M", "L", "G", "N")
    return "TRI", variant, sc_prim, pts, path


def _classify_bravais_14(
    prim_cell: np.ndarray,
) -> tuple[str, str, str, dict[str, np.ndarray], tuple[str, ...]]:
    """Classifies ``prim_cell`` into all 14 Bravais lattices & builds k-path."""
    niggli_cell, _ = _niggli_reduce_matrix(prim_cell)
    min_len = max(float(np.min(np.linalg.norm(niggli_cell, axis=1))), 1e-6)
    symprec = 1e-3 * min_len
    holo_ds = symmetry.analyze_symmetry(
        structure.AtomsData(
            symbols=["H"],
            positions=np.zeros((1, 3), dtype=np.float64),
            cell=niggli_cell,
            pbc=(True, True, True),
        ),
        symprec=symprec,
    )
    lat_rots = [np.asarray(r, dtype=np.int64) for r in holo_ds.rotations]
    cs = holo_ds.crystal_system
    axes_map = _axes_by_order(lat_rots)

    if cs == "cubic" and len(axes_map[4]) == 3:
        brav, var, sc_prim, frac_pts, path = _sc_cubic(niggli_cell, axes_map[4])
    elif cs == "tetragonal" and axes_map[4]:
        brav, var, sc_prim, frac_pts, path = _sc_tetragonal(
            niggli_cell, axes_map[4][0]
        )
    elif cs == "orthorhombic" and len(axes_map[2]) >= 3:
        brav, var, sc_prim, frac_pts, path = _sc_orthorhombic(
            niggli_cell, axes_map[2]
        )
    elif cs == "hexagonal" and axes_map[6]:
        brav, var, sc_prim, frac_pts, path = _sc_hexagonal(
            niggli_cell, lat_rots, axes_map[6][0]
        )
    elif cs == "trigonal" and axes_map[3]:
        brav, var, sc_prim, frac_pts, path = _sc_rhombohedral(
            niggli_cell, lat_rots
        )
    elif cs == "monoclinic" and axes_map[2]:
        brav, var, sc_prim, frac_pts, path = _sc_monoclinic(
            niggli_cell, axes_map[2][0]
        )
    else:
        brav, var, sc_prim, frac_pts, path = _sc_triclinic(prim_cell)

    recip_sc = 2.0 * math.pi * np.linalg.inv(sc_prim).T
    cart_pts = {
        lbl: np.asarray(
            np.asarray(f_q, dtype=np.float64) @ recip_sc, dtype=np.float64
        )
        for lbl, f_q in frac_pts.items()
    }
    sys_name = _BRAVAIS_TO_SYSTEM[brav]
    return sys_name, brav, var, cart_pts, path


def _classify_bravais(
    prim_cell: np.ndarray,
    recip_cell: np.ndarray,
) -> tuple[str, dict[str, np.ndarray], tuple[str, ...]]:
    """Backward-compatible wrapper returning ``(sys_name, cart_pts, path)``."""
    del recip_cell
    sys_name, _, _, cart_pts, path = _classify_bravais_14(prim_cell)
    return sys_name, cart_pts, path


_deduplicate_points_3d = geometry.deduplicate_points_3d
_order_ccw_and_area = geometry.order_ccw_and_area_3d


def _enumerate_brillouin_planes(
    prim: np.ndarray,
    recip: np.ndarray,
) -> list[tuple[tuple[int, int, int], np.ndarray, float]]:
    """Enumerates shortest unique Bragg bisectors from LLL-reduced basis."""
    reduced_b = geometry.lll_reduce_cell(recip)
    b_norms = np.linalg.norm(reduced_b, axis=1)
    r_cover = 0.5 * float(np.sum(b_norms))
    g_cut = 2.0 * r_cover * (1.0 + 1e-6)
    gram_inv = np.linalg.inv(reduced_b @ reduced_b.T)
    diag_inv = np.maximum(np.diag(gram_inv), 0.0)
    bounds = [
        min(max(int(math.ceil(g_cut * math.sqrt(float(d)) + 1e-9)), 3), 64)
        for d in diag_inv
    ]
    ranges = [np.arange(-b, b + 1, dtype=np.int64) for b in bounds]
    g1, g2, g3 = np.meshgrid(ranges[0], ranges[1], ranges[2], indexing="ij")
    grid = np.column_stack([g1.ravel(), g2.ravel(), g3.ravel()])
    abs_grid = np.abs(grid)
    gcd_vals = np.gcd(np.gcd(abs_grid[:, 0], abs_grid[:, 1]), abs_grid[:, 2])
    prim_rays = grid[gcd_vals == 1]

    g_vecs = prim_rays.astype(np.float64) @ reduced_b
    g_norms = np.linalg.norm(g_vecs, axis=1)
    valid = (g_norms > 1e-12) & (g_norms <= g_cut)
    g_vecs = g_vecs[valid]
    g_norms = g_norms[valid]
    unit_normals = g_vecs / g_norms[:, None]
    hkl_arr = np.rint((g_vecs @ prim.T) / (2.0 * math.pi)).astype(np.int64)

    plane_entries: list[tuple[tuple[int, int, int], np.ndarray, float]] = []
    for idx, g_norm in enumerate(g_norms):
        hkl: tuple[int, int, int] = (
            int(hkl_arr[idx, 0]),
            int(hkl_arr[idx, 1]),
            int(hkl_arr[idx, 2]),
        )
        plane_entries.append((hkl, unit_normals[idx], 0.5 * float(g_norm)))
    return plane_entries


def _build_bz_polyhedron(
    plane_entries: list[tuple[tuple[int, int, int], np.ndarray, float]],
) -> tuple[np.ndarray, tuple[BrillouinFacet, ...]]:
    """Intersects Bragg half-spaces and extracts area-sorted BZ facets."""
    normals = np.vstack([entry[1] for entry in plane_entries])
    dists = np.array([entry[2] for entry in plane_entries], dtype=np.float64)
    halfspaces = np.column_stack([normals, -dists])
    hs = spatial.HalfspaceIntersection(
        halfspaces, np.zeros(3, dtype=np.float64)
    )
    raw_verts = np.asarray(hs.intersections, dtype=np.float64)
    v_scale = (
        max(float(np.max(np.abs(raw_verts))), 1.0) if raw_verts.size else 1.0
    )
    verts = _deduplicate_points_3d(raw_verts, tol=1e-7 * v_scale)
    facets: list[BrillouinFacet] = []
    for hkl_v, n_v, d_v in plane_entries:
        on_plane = np.abs(verts @ n_v - d_v) <= 1e-6 * max(d_v, 1.0)
        if int(np.sum(on_plane)) < 3:
            continue
        ordered, area = _order_ccw_and_area(verts[on_plane], n_v)
        if area > 1e-8:
            facets.append(
                BrillouinFacet(
                    hkl=hkl_v,
                    normal=n_v,
                    distance=d_v,
                    vertices=ordered,
                    area=area,
                )
            )
    facets.sort(key=lambda f: -f.area)
    return verts, tuple(facets)


def compute_brillouin_zone(
    source: structure.AtomsData | np.ndarray | Sequence[Sequence[float]],
    *,
    use_primitive: bool = True,
    backend: str = "heuristic",
) -> BrillouinZone:
    """Computes the Wigner-Seitz first Brillouin zone and 14-Bravais k-path.

    Constructs the exact Voronoi/Wigner-Seitz polyhedron around ``Gamma = 0``
    bounded by Bragg bisector planes ``k . G = ||G||^2 / 2`` where
    ``B = 2 * pi * (A_p^-1)^T`` (in ``A^-1``), and classifies the primitive
    lattice across all **14 3D Bravais lattices** (`CUB`, `FCC`, `BCC`, `TET`,
    `BCT1`/`BCT2`, `ORC`, `ORCF1`/`ORCF2`/`ORCF3`, `ORCI`, `ORCC`, `HEX`,
    `RHL1`/`RHL2`, `MCL`, `MCLC1`..`MCLC5`, and `TRI1a`..`TRI2b`) via
    unimodular Niggli holohedry reduction so every high-symmetry ``k``-point
    lies strictly inside or on the first Brillouin zone polyhedron in the input
    crystal's exact 3D Cartesian orientation.

    Assumptions & Limitations:
      In ``backend="heuristic"``, high-symmetry paths are determined from the
      14-Bravais metric holohedry of the primitive lattice following Setyawan &
      Curtarolo (2010); internal atomic basis symmetry reductions below lattice
      holohedry (e.g. non-centrosymmetric Laue classes requiring extra path
      branches) can be analyzed via ``backend="seekpath"`` when optional
      ``seekpath`` is installed.

    References:
      W. Setyawan & S. Curtarolo, *Comput. Mater. Sci.* **49**, 299-312 (2010),
      DOI: 10.1016/j.commatsci.2010.05.010.

    Args:
      source: Periodic ``AtomsData`` crystal or ``(3, 3)`` real-space lattice
        matrix in Angstrom.
      use_primitive: Automatically reduce F/I/C/A/B/R-centered conventional
        cells to their primitive cells before constructing the BZ.
      backend: Symmetry/path classifier: ``"heuristic"``, ``"seekpath"``, or
        ``"auto"`` (uses ``seekpath`` if installed, else ``"heuristic"``).

    Returns:
      ``BrillouinZone`` containing vertices, active facets, exact convex-hull
      volume, expected analytical volume, 14-Bravais ``bravais_lattice`` and
      ``bravais_variant`` codes, and high-symmetry k-points in ``A^-1``.

    Raises:
      StructureError: If input lacks a valid 3D cell or ``backend`` is unknown.
      OptionalDependencyError: If ``backend="seekpath"`` and ``seekpath`` is
        not installed.
    """
    sk_mod = _load_seekpath_module(backend.strip().lower())
    if isinstance(source, structure.AtomsData):
        if source.cell is None or not any(source.pbc):
            raise exceptions.StructureError(
                "Brillouin zone requires a periodic 3D crystal structure."
            )
        raw_cell = np.asarray(source.cell, dtype=np.float64)
        heur_prim = (
            _reduce_conventional_cell(source) if use_primitive else raw_cell
        )
    else:
        try:
            raw_cell = np.asarray(source, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise exceptions.StructureError(
                "Lattice cell must be a non-singular (3, 3) matrix."
            ) from exc
        heur_prim = raw_cell
    if (
        raw_cell.shape != (3, 3)
        or abs(float(np.linalg.det(raw_cell))) < 1e-12
    ):
        raise exceptions.StructureError(
            "Lattice cell must be a non-singular (3, 3) matrix."
        )

    if sk_mod is not None:
        (
            prim,
            recip,
            sys_name,
            bravais_code,
            variant_code,
            sym_pts,
            path,
        ) = _classify_with_seekpath(source, raw_cell, use_primitive, sk_mod)
        method_used = "seekpath"
    else:
        prim = heur_prim
        recip = 2.0 * math.pi * np.linalg.inv(prim).T
        sys_name, bravais_code, variant_code, sym_pts, path = (
            _classify_bravais_14(prim)
        )
        method_used = "heuristic"

    verts, facets = _build_bz_polyhedron(
        _enumerate_brillouin_planes(prim, recip)
    )
    volume = float(spatial.ConvexHull(verts).volume)
    expected_volume = ((2.0 * math.pi) ** 3) / abs(float(np.linalg.det(prim)))
    volume_error_rel = abs(volume - expected_volume) / max(
        expected_volume, 1e-30
    )
    return BrillouinZone(
        vertices=verts,
        facets=facets,
        reciprocal_cell=recip,
        lattice_system=sys_name,
        high_symmetry_points=sym_pts,
        default_path=path,
        volume=volume,
        expected_volume=expected_volume,
        volume_error_rel=volume_error_rel,
        classification_method=method_used,
        bravais_lattice=bravais_code,
        bravais_variant=variant_code,
    )
