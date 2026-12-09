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
"""Pure-NumPy quantitative spectroscopy and ligand-field solvers in ``core``.

Provides Matplotlib-free ``core`` implementations of the iterative Shirley XPS
inelastic background solver, first-order Pascal/doublet NMR multiplet stick
synthesis, and barycenter-conserving crystal-field orbital splitting and
Hund/Aufbau electron-occupation solvers so quantitative domain models are
accessible directly from ``xkcd_matchem.core`` without importing ``plots``.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np

from xkcd_matchem.core import exceptions


__all__ = [
    "compute_shirley_background",
    "crystal_field_levels",
    "expand_nmr_multiplet",
    "fill_crystal_field_orbitals",
]

_NMR_WORD_MAP: dict[str, str] = {
    "singlet": "s",
    "doublet": "d",
    "triplet": "t",
    "quartet": "q",
    "quintet": "quint",
    "pentet": "quint",
    "sextet": "sext",
    "septet": "sept",
    "heptet": "sept",
    "multiplet": "m",
}

_NMR_CHAR_NEIGHBORS: dict[str, int] = {
    "d": 1,
    "t": 2,
    "q": 3,
    "p": 4,
    "h": 5,
}

_CF_GEOMETRY_ALIASES: dict[str, str] = {
    "octahedral": "octahedral",
    "oh": "octahedral",
    "tetrahedral": "tetrahedral",
    "td": "tetrahedral",
    "square_planar": "square_planar",
    "square-planar": "square_planar",
    "d4h": "square_planar",
    "trigonal_bipyramidal": "trigonal_bipyramidal",
    "trigonal-bipyramidal": "trigonal_bipyramidal",
    "tbp": "trigonal_bipyramidal",
    "d3h": "trigonal_bipyramidal",
}


def _cumulative_trapezoid(x_arr: np.ndarray, y_arr: np.ndarray) -> np.ndarray:
    """Computes exact 1D cumulative trapezoidal integral starting at zero."""
    if x_arr.size < 2:
        return np.zeros_like(y_arr, dtype=np.float64)
    dx = np.abs(np.diff(x_arr))
    seg = 0.5 * (y_arr[:-1] + y_arr[1:]) * dx
    return np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(seg)])


def compute_shirley_background(
    binding_energy: Sequence[float] | np.ndarray,
    intensity: Sequence[float] | np.ndarray,
    max_iter: int = 60,
    tol: float = 1e-7,
) -> np.ndarray:
    """Computes an iterative Shirley inelastic XPS photoemission background.

    Solves the self-consistent integral equation on an ascending binding-energy
    window ``[E_min, E_max]``:

    ``B(E) = I(E_min) + [I(E_max) - I(E_min)] * A(E) / A(E_max)``,

    where ``A(E) = integral_{E_min}^{E} max(I(E') - B(E'), 0) dE'`` is the
    cumulative net photoemission area at lower binding energy (higher kinetic
    energy) using damped fixed-point relaxation.

    Assumptions & Limitations:
      Assumes an energy-independent inelastic scattering loss cross-section
      across a single isolated core-level window bounded by flat baseline
      endpoints ``I(E_min)`` and ``I(E_max)``. Does not model Tougaard
      energy-loss functions or extrinsic plasmon satellites.

    References:
      D. A. Shirley, *Phys. Rev. B* **5**, 4709-4714 (1972),
      DOI: 10.1103/PhysRevB.5.4709.

    Args:
      binding_energy: 1D binding energy grid in eV (ascending or descending).
      intensity: 1D raw photoemission intensity array matching
        ``binding_energy`` (counts or counts/s).
      max_iter: Maximum damped fixed-point iterations (``>= 1``).
      tol: Relative convergence tolerance scaled by ``ptp(intensity)``.

    Returns:
      1D float64 background array matching the input order of
      ``binding_energy``.

    Raises:
      StructureError: If arrays are not matching 1D sequences with ``>= 2``
        points.
    """
    be = np.asarray(binding_energy, dtype=np.float64)
    inten = np.asarray(intensity, dtype=np.float64)
    valid = (
        be.ndim == 1
        and inten.ndim == 1
        and be.shape == inten.shape
        and be.size >= 2
    )
    if not valid:
        raise exceptions.StructureError(
            "Shirley background requires matching 1D arrays with >= 2 points."
        )
    order = np.argsort(be)
    e_asc = be[order]
    y_asc = inten[order]
    i_low = float(y_asc[0])
    i_high = float(y_asc[-1])
    span_e = max(float(e_asc[-1] - e_asc[0]), 1e-12)
    b_cur: np.ndarray = i_low + (i_high - i_low) * (
        (e_asc - e_asc[0]) / span_e
    )
    conv_thresh = float(tol) * max(float(np.ptp(y_asc)), 1.0)

    for _ in range(max(1, int(max_iter))):
        net = np.maximum(y_asc - b_cur, 0.0)
        cum_area = _cumulative_trapezoid(e_asc, net)
        tot_area = float(cum_area[-1])
        if tot_area <= 1e-12:
            break
        b_target = i_low + (i_high - i_low) * (cum_area / tot_area)
        b_next = 0.65 * b_target + 0.35 * b_cur
        b_next[0] = i_low
        b_next[-1] = i_high
        if float(np.max(np.abs(b_next - b_cur))) <= conv_thresh:
            b_cur = b_next
            break
        b_cur = b_next

    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(be.size)
    return np.asarray(b_cur[inv_order], dtype=np.float64)


def _parse_nmr_stages(
    multiplicity: str,
    j_hz: float | Sequence[float] | None,
) -> list[tuple[int, float]]:
    """Converts an NMR multiplicity token and ``J`` values into stages."""
    raw_code = multiplicity.strip().lower()
    code = _NMR_WORD_MAP.get(raw_code, raw_code)
    if j_hz is None:
        j_list: list[float] = []
    elif isinstance(j_hz, (int, float, np.integer, np.floating)):
        j_list = [float(j_hz)]
    else:
        j_list = [float(val) for val in j_hz]

    if code in ("", "s", "br", "brs"):
        return []
    named_n = {"quint": 4, "pent": 4, "sext": 5, "sept": 6, "hept": 6}
    if code in named_n:
        j0 = j_list[0] if j_list else 7.0
        return [(named_n[code], j0)] if j0 > 0.0 else []
    if code == "m":
        if len(j_list) >= 2:
            return [(1, jk) for jk in j_list if jk > 0.0]
        j0 = j_list[0] if (j_list and j_list[0] > 0.0) else 6.5
        return [(4, j0)]
    if all(ch in _NMR_CHAR_NEIGHBORS for ch in code):
        stages: list[tuple[int, float]] = []
        for idx, ch in enumerate(code):
            if idx < len(j_list):
                j_val = j_list[idx]
            elif j_list:
                j_val = j_list[-1] * (0.5 ** (idx - len(j_list) + 1))
            else:
                j_val = 7.0
            if j_val > 0.0:
                stages.append((_NMR_CHAR_NEIGHBORS[ch], j_val))
        return stages
    raise exceptions.StructureError(
        f"Unsupported NMR multiplicity {multiplicity!r}."
    )


def expand_nmr_multiplet(
    shift_ppm: float,
    integral: float = 1.0,
    multiplicity: str = "s",
    j_hz: float | Sequence[float] | None = None,
    spectrometer_mhz: float = 400.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesizes exact first-order spin-1/2 Pascal/doublet NMR stick lines.

    Applies successive first-order ``I = 1/2`` scalar-coupling tree splittings
    around ``shift_ppm`` with spacing ``Delta_delta = J_k / nu_0`` (ppm) and
    binomial intensity weights ``C(n_k, m) / 2^{n_k}`` preserving total area
    ``sum(stick_areas) == integral``.

    Assumptions & Limitations:
      Valid in the weak-coupling (first-order) regime ``|nu_A - nu_X| >> |J|``
      for spin-1/2 nuclei. Does not model second-order strong-coupling roofing
      (AB/ABX spin-Hamiltonian diagonalization) or quadrupolar ``I > 1/2``
      splittings.

    References:
      M. H. Levitt, *Spin Dynamics: Basics of Nuclear Magnetic Resonance*,
      2nd ed., Wiley (2008).

    Args:
      shift_ppm: Resonance chemical shift center ``delta`` in ppm.
      integral: Non-negative total integrated spin count for the multiplet.
      multiplicity: Splitting code (``"s"``, ``"d"``, ``"t"``, ``"q"``,
        ``"quint"``, ``"sext"``, ``"sept"``, ``"dd"``, ``"dt"``, ``"td"``,
        ``"ddd"``, ``"m"``).
      j_hz: Scalar coupling constant(s) ``J`` in Hz.
      spectrometer_mhz: Spectrometer Larmor frequency ``nu_0`` in MHz (``> 0``).

    Returns:
      Tuple ``(positions_ppm, stick_areas)`` of sorted 1D float64 arrays.

    Raises:
      StructureError: If ``spectrometer_mhz <= 0``, ``integral < 0``, or
        ``multiplicity`` is unrecognized.
    """
    mhz = float(spectrometer_mhz)
    if mhz <= 0.0:
        raise exceptions.StructureError("spectrometer_mhz must be > 0.")
    area = float(integral)
    if area < 0.0:
        raise exceptions.StructureError("NMR integral must be non-negative.")
    stages = _parse_nmr_stages(multiplicity, j_hz)
    sticks: list[tuple[float, float]] = [(float(shift_ppm), area)]
    for n_eq, j_val in stages:
        delta_ppm = float(j_val) / mhz
        denom = float(2**n_eq)
        nxt: list[tuple[float, float]] = []
        for pos0, w0 in sticks:
            for m_idx in range(n_eq + 1):
                offset = (float(m_idx) - 0.5 * float(n_eq)) * delta_ppm
                wt = w0 * float(math.comb(n_eq, m_idx)) / denom
                nxt.append((pos0 + offset, wt))
        sticks = nxt

    sticks.sort(key=lambda item: item[0])
    merged_pos: list[float] = []
    merged_wt: list[float] = []
    for pos, wt in sticks:
        if merged_pos and abs(pos - merged_pos[-1]) <= 1e-10:
            merged_wt[-1] += wt
        else:
            merged_pos.append(pos)
            merged_wt.append(wt)
    return (
        np.asarray(merged_pos, dtype=np.float64),
        np.asarray(merged_wt, dtype=np.float64),
    )


def _canonical_cf_geometry(geometry: str) -> str:
    """Resolves a crystal-field geometry key or Schoenflies alias."""
    key = geometry.strip().lower()
    if key not in _CF_GEOMETRY_ALIASES:
        valid = ", ".join(sorted(set(_CF_GEOMETRY_ALIASES.values())))
        raise exceptions.StructureError(
            f"Unsupported crystal-field geometry {geometry!r}. "
            f"Expected one of: {valid}."
        )
    return _CF_GEOMETRY_ALIASES[key]


def crystal_field_levels(
    geometry: str = "octahedral",
    delta: float = 2.0,
    levels: Sequence[tuple[str, float, int]] | None = None,
) -> list[tuple[str, float, int]]:
    """Returns barycenter-conserving ``(label, energy, degeneracy)`` d-levels.

    Built-in point-charge crystal-field manifolds satisfy exact barycenter
    conservation ``sum_k g_k * E_k == 0``:

    - ``"octahedral"`` (``O_h``): ``t2g`` at ``-0.4 * delta`` (3),
      ``eg`` at ``+0.6 * delta`` (2).
    - ``"tetrahedral"`` (``T_d``): ``e`` at ``-0.6 * delta`` (2),
      ``t2`` at ``+0.4 * delta`` (3).
    - ``"square_planar"`` (``D_4h``): ``dxz, dyz`` at ``-0.514 * delta`` (2),
      ``dz2`` at ``-0.428 * delta`` (1), ``dxy`` at ``+0.228 * delta`` (1),
      ``dx2-y2`` at ``+1.228 * delta`` (1).
    - ``"trigonal_bipyramidal"`` (``D_3h``): ``dxz, dyz`` at ``-0.272 * delta``
      (2), ``dxy, dx2-y2`` at ``+0.082 * delta`` (2), ``dz2`` at
      ``+0.380 * delta`` (1).

    Assumptions & Limitations:
      Single-electron electrostatic point-charge crystal-field ratios; ignores
      metal-ligand pi-covalency, spin-orbit coupling, and dynamic Jahn-Teller
      distortions unless supplied via custom ``levels``.

    References:
      H. Bethe, *Ann. Phys.* **395**, 133-208 (1929),
      DOI: 10.1002/andp.19293950202; C. J. Ballhausen, *Introduction to Ligand
      Field Theory*, McGraw-Hill (1962).

    Args:
      geometry: Coordination geometry name or point-group alias.
      delta: Crystal-field splitting scale ``Delta > 0`` (in eV or user unit).
      levels: Optional custom ``(label, energy, degeneracy)`` sequence.

    Returns:
      Ordered list of ``(label, energy, degeneracy)`` tuples.

    Raises:
      StructureError: If ``delta <= 0``, ``geometry`` is unknown, or custom
        ``levels`` are empty or have non-positive degeneracy.
    """
    if levels is not None:
        if not levels:
            raise exceptions.StructureError(
                "Custom crystal-field levels sequence cannot be empty."
            )
        custom: list[tuple[str, float, int]] = []
        for lbl, eng, deg in levels:
            deg_i = int(deg)
            if deg_i < 1:
                raise exceptions.StructureError(
                    f"Level {lbl!r} degeneracy must be >= 1, got {deg_i}."
                )
            custom.append((str(lbl), float(eng), deg_i))
        return custom

    d_val = float(delta)
    if d_val <= 0.0:
        raise exceptions.StructureError(
            f"Crystal-field splitting delta must be > 0, got {delta}."
        )
    geom = _canonical_cf_geometry(geometry)
    if geom == "octahedral":
        return [
            (r"$t_{2g}$", -0.4 * d_val, 3),
            (r"$e_g$", 0.6 * d_val, 2),
        ]
    if geom == "tetrahedral":
        return [
            (r"$e$", -0.6 * d_val, 2),
            (r"$t_2$", 0.4 * d_val, 3),
        ]
    if geom == "square_planar":
        return [
            (r"$d_{xz}, d_{yz}$", -0.514 * d_val, 2),
            (r"$d_{z^2}$", -0.428 * d_val, 1),
            (r"$d_{xy}$", 0.228 * d_val, 1),
            (r"$d_{x^2-y^2}$", 1.228 * d_val, 1),
        ]
    return [
        (r"$d_{xz}, d_{yz}$", -0.272 * d_val, 2),
        (r"$d_{xy}, d_{x^2-y^2}$", 0.082 * d_val, 2),
        (r"$d_{z^2}$", 0.380 * d_val, 1),
    ]


def fill_crystal_field_orbitals(
    levels: Sequence[tuple[str, float, int]],
    d_electrons: int,
    spin_state: str = "high",
) -> list[list[tuple[int, int]]]:
    """Populates crystal-field orbitals under Hund's rule and spin state.

    Args:
      levels: Sequence of ``(label, energy, degeneracy)`` tuples.
      d_electrons: Electron count in ``0 .. 2 * sum(degeneracy)``.
      spin_state: ``"high"`` (weak-field ``Delta < P``, Hund parallel-spin
        filling across all levels before pairing) or ``"low"`` (strong-field
        ``Delta > P``, Aufbau spin-pairing within each energy level first).

    Returns:
      Nested list ``occupations[level_idx][orb_idx] == (up, down)`` where each
      spin channel is ``0`` or ``1``.

    Raises:
      StructureError: If ``d_electrons`` or ``spin_state`` is invalid.
    """
    spin_key = spin_state.strip().lower()
    if spin_key not in ("high", "low"):
        raise exceptions.StructureError(
            f"Unsupported spin_state {spin_state!r}; expected 'high' or 'low'."
        )
    total_orbs = sum(int(deg) for _, _, deg in levels)
    n_elec = int(d_electrons)
    if n_elec < 0 or n_elec > 2 * total_orbs:
        raise exceptions.StructureError(
            f"d_electrons must be in [0, {2 * total_orbs}], got {d_electrons}."
        )
    occ: list[list[tuple[int, int]]] = [
        [(0, 0) for _ in range(int(deg))] for _, _, deg in levels
    ]
    order = sorted(range(len(levels)), key=lambda i: float(levels[i][1]))
    rem = n_elec
    if spin_key == "high":
        for idx in order:
            for orb in range(len(occ[idx])):
                if rem <= 0:
                    break
                occ[idx][orb] = (1, 0)
                rem -= 1
        for idx in order:
            for orb in range(len(occ[idx])):
                if rem <= 0:
                    break
                occ[idx][orb] = (occ[idx][orb][0], 1)
                rem -= 1
        return occ

    for idx in order:
        n_deg = len(occ[idx])
        for orb in range(n_deg):
            if rem <= 0:
                break
            occ[idx][orb] = (1, 0)
            rem -= 1
        for orb in range(n_deg):
            if rem <= 0:
                break
            occ[idx][orb] = (occ[idx][orb][0], 1)
            rem -= 1
    return occ
