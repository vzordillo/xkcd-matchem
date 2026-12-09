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
"""Quantitative Pourbaix, Randles EIS, and harmonic phonon thermodynamics.

Implements zero-extra-dependency (``numpy`` + ``scipy``) physical solvers
anchored strictly to ``elements.CODATA2022`` constants:

1. Exact half-plane Nernstian Pourbaix predominance diagrams
   ``mu_i(pH, E) = Delta_G_i^0 + k_B T ln(a_i) - n_{H+} k_B T ln(10) pH
   - n_e e E``.
2. Analytical and nonlinear least-squares Randles-CPE-Warburg electrochemical
   impedance spectroscopy (EIS) complex transfer functions ``Z(omega)``.
3. Harmonic Bose-Einstein lattice-dynamical thermodynamics (``C_V(T)``,
   ``S(T)``, ``F(T)``, ``U(T)``, and zero-point energy ``E_ZPE``).
"""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import math
from typing import Any
import warnings

import numpy as np
from scipy import optimize

from xkcd_matchem.core import electronic
from xkcd_matchem.core import exceptions
from xkcd_matchem.core import units
from xkcd_matchem.data import elements


__all__ = [
    "PhononThermoResult",
    "PourbaixDiagramResult",
    "PourbaixSpecies",
    "RandlesFitResult",
    "compute_phonon_thermodynamics",
    "compute_pourbaix_diagram",
    "compute_randles_eis",
    "fit_randles_eis",
]

_WATER_O2_INTERCEPT_V = 1.229
_IMAG_FREQ_WARN_THZ = -1e-3
_MIN_POSITIVE_FREQ_THZ = 1e-4
_H_EV_PER_THZ = elements.CODATA2022.thz_to_mev * 1e-3
_KB_EV_PER_K = elements.CODATA2022.boltzmann_ev_k
_EV_TO_KJ_MOL = elements.CODATA2022.ev_to_kj_mol
_GAS_CONSTANT_J_MOL_K = _KB_EV_PER_K * _EV_TO_KJ_MOL * 1000.0


@dataclasses.dataclass(frozen=True)
class PourbaixSpecies:
    """Thermodynamic species record for Nernstian Pourbaix equilibrium analysis.

    Represents one species normalized per conserved metal/active atom relative
    to the reference elemental state with ``H2O(l)``, ``H+(aq)``, and ``e-``
    treated as grand-canonical reservoirs:

    ``M_ref + m H2O(l) -> Species_i + n_protons H+ + n_electrons e-``.

    Attributes:
      name: Chemical formula or phase label (e.g. ``"Zn"``, ``"Zn2+"``,
        ``"ZnO"``).
      delta_g0_ev: Standard reaction Gibbs free energy ``Delta G_i^0`` in eV
        per conserved active atom at ``pH = 0, E = 0 V vs. SHE``.
      n_electrons: Stoichiometric electrons ``n_e`` released in the formation
        half-reaction (positive for oxidized states, negative for hydrides).
      n_protons: Stoichiometric protons ``n_{H+}`` released in the formation
        half-reaction.
      concentration: Effective thermodynamic activity ``a_i`` (``1.0`` for pure
        condensed solids/liquids; molarity ``M`` in ideal dilute solution).
      phase: Physical state tag (``"solid"``, ``"aqueous"``, ``"liquid"``,
        ``"gas"``).
    """

    name: str
    delta_g0_ev: float
    n_electrons: int = 0
    n_protons: int = 0
    concentration: float = 1.0
    phase: str = "solid"

    def __post_init__(self) -> None:
        """Validates finite free energy and strictly positive activity."""
        if not str(self.name).strip():
            raise exceptions.StructureError(
                "PourbaixSpecies name must be a non-empty string."
            )
        if not math.isfinite(float(self.delta_g0_ev)):
            raise exceptions.StructureError(
                f"PourbaixSpecies {self.name!r} delta_g0_ev must be finite."
            )
        conc = float(self.concentration)
        if not math.isfinite(conc) or conc <= 0.0:
            raise exceptions.StructureError(
                f"PourbaixSpecies {self.name!r} concentration must be > 0."
            )

    @classmethod
    def from_kj_mol(
        cls,
        name: str,
        delta_g0_kj_mol: float,
        *,
        n_electrons: int = 0,
        n_protons: int = 0,
        concentration: float = 1.0,
        phase: str = "solid",
    ) -> PourbaixSpecies:
        """Constructs a ``PourbaixSpecies`` converting ``kJ/mol`` via CODATA."""
        return cls(
            name=name,
            delta_g0_ev=float(delta_g0_kj_mol) / _EV_TO_KJ_MOL,
            n_electrons=int(n_electrons),
            n_protons=int(n_protons),
            concentration=float(concentration),
            phase=str(phase),
        )


@dataclasses.dataclass(frozen=True)
class PourbaixDiagramResult:
    """Exact half-plane predominance polygons and grid for a Pourbaix diagram.

    Attributes:
      species: Validated ``PourbaixSpecies`` tuple.
      regions: Predominance polygons ``((name, ((pH, E), ...)), ...)`` directly
        compatible with ``plots.thermo.plot_pourbaix``.
      boundary_segments: Active interior two-phase equilibrium line segments
        ``(((pH_0, E_0), (pH_1, E_1)), ...)``.
      ph_grid: 1D pH evaluation grid of shape ``(grid_size,)``.
      u_grid: 1D electrode potential grid in V vs. SHE of shape
        ``(grid_size,)``.
      predominance_grid: 2D integer index map ``(grid_size, grid_size)`` of the
        lowest-grand-potential species on ``(u_grid, ph_grid)``.
      free_energy_grid: 2D minimum grand potential ``min_i mu_i(pH, E)`` in eV.
      water_h2_line: Tuple ``(ph_pts, u_h2_pts)`` for ``2 H+ + 2 e- <-> H2``.
      water_o2_line: Tuple ``(ph_pts, u_o2_pts)`` for
        ``O2 + 4 H+ + 4 e- <-> 2 H2O``.
      nernst_slope_v_per_ph: Exact ``-k_B T ln(10)`` Nernst slope in V/pH
        (``-0.05915935 V/pH`` at ``298.15 K``).
      temperature_k: Absolute temperature ``T`` in K.
      provenance: Immutable ``ScientificProvenance`` metadata record.
    """

    species: tuple[PourbaixSpecies, ...]
    regions: tuple[tuple[str, tuple[tuple[float, float], ...]], ...]
    boundary_segments: tuple[
        tuple[tuple[float, float], tuple[float, float]], ...
    ]
    ph_grid: np.ndarray
    u_grid: np.ndarray
    predominance_grid: np.ndarray
    free_energy_grid: np.ndarray
    water_h2_line: tuple[np.ndarray, np.ndarray]
    water_o2_line: tuple[np.ndarray, np.ndarray]
    nernst_slope_v_per_ph: float
    temperature_k: float
    provenance: units.ScientificProvenance


def _pourbaix_item_from_object(
    item: Any,
    default_ion_conc: float,
) -> PourbaixSpecies:
    """Coerces a duck-typed species object into a ``PourbaixSpecies``."""
    if not hasattr(item, "name"):
        raise exceptions.StructureError(
            f"Unsupported Pourbaix species entry {item!r}."
        )
    name = str(item.name).strip()
    if hasattr(item, "delta_g0_ev"):
        dg_ev = float(item.delta_g0_ev)
    elif hasattr(item, "g0_ev"):
        dg_ev = float(item.g0_ev)
    elif hasattr(item, "delta_g0_kj_mol"):
        dg_ev = float(item.delta_g0_kj_mol) / _EV_TO_KJ_MOL
    else:
        raise exceptions.StructureError(
            f"Pourbaix species {name!r} requires 'delta_g0_ev' or "
            "'delta_g0_kj_mol'."
        )
    phase = str(getattr(item, "phase", "solid")).strip().lower()
    is_ion = phase in ("aqueous", "aq", "ion") or name.endswith(("+", "-"))
    raw_conc = getattr(item, "concentration", None)
    if raw_conc is None:
        conc = default_ion_conc if is_ion else 1.0
    else:
        conc = float(raw_conc)
        if (
            is_ion
            and math.isclose(conc, 1.0, rel_tol=0.0, abs_tol=1e-15)
            and not math.isclose(
                default_ion_conc, 1.0, rel_tol=0.0, abs_tol=1e-15
            )
        ):
            conc = default_ion_conc
    return PourbaixSpecies(
        name=name,
        delta_g0_ev=dg_ev,
        n_electrons=int(getattr(item, "n_electrons", getattr(item, "n_e", 0))),
        n_protons=int(getattr(item, "n_protons", getattr(item, "n_h", 0))),
        concentration=conc,
        phase=phase or ("aqueous" if is_ion else "solid"),
    )


def _coerce_pourbaix_species(
    raw_species: Sequence[Any],
    default_ion_conc: float,
) -> tuple[PourbaixSpecies, ...]:
    """Normalizes species records or dicts into ``PourbaixSpecies`` objects."""
    if not raw_species:
        raise exceptions.StructureError(
            "compute_pourbaix_diagram requires at least one species."
        )
    out: list[PourbaixSpecies] = []
    for item in raw_species:
        if isinstance(item, PourbaixSpecies):
            out.append(item)
            continue
        if not isinstance(item, Mapping):
            out.append(_pourbaix_item_from_object(item, default_ion_conc))
            continue
        name = str(item.get("name", item.get("label", ""))).strip()
        if "delta_g0_ev" in item:
            dg_ev = float(item["delta_g0_ev"])
        elif "g0_ev" in item:
            dg_ev = float(item["g0_ev"])
        elif "delta_g0_kj_mol" in item:
            dg_ev = float(item["delta_g0_kj_mol"]) / _EV_TO_KJ_MOL
        else:
            raise exceptions.StructureError(
                f"Pourbaix species {name!r} requires 'delta_g0_ev' or "
                "'delta_g0_kj_mol'."
            )
        phase = str(item.get("phase", "solid")).strip().lower()
        is_ion = phase in ("aqueous", "aq", "ion") or name.endswith(("+", "-"))
        conc = float(
            item.get("concentration", default_ion_conc if is_ion else 1.0)
        )
        out.append(
            PourbaixSpecies(
                name=name,
                delta_g0_ev=dg_ev,
                n_electrons=int(item.get("n_electrons", item.get("n_e", 0))),
                n_protons=int(item.get("n_protons", item.get("n_h", 0))),
                concentration=conc,
                phase=phase or ("aqueous" if is_ion else "solid"),
            )
        )
    return tuple(out)


def _clip_polygon_halfplane(
    poly: list[tuple[float, float]],
    a_coef: float,
    b_coef: float,
    c_coef: float,
) -> list[tuple[float, float]]:
    """Clips 2D convex polygon ``poly`` to ``a*x + b*y + c <= 0``."""
    if not poly:
        return []
    eps = 1e-12
    out: list[tuple[float, float]] = []
    n_pts = len(poly)
    for idx in range(n_pts):
        x0, y0 = poly[idx]
        x1, y1 = poly[(idx + 1) % n_pts]
        v0 = a_coef * x0 + b_coef * y0 + c_coef
        v1 = a_coef * x1 + b_coef * y1 + c_coef
        in0 = v0 <= eps
        in1 = v1 <= eps
        if in0 and in1:
            out.append((x1, y1))
        elif in0 and not in1:
            t_val = v0 / (v0 - v1)
            out.append((x0 + t_val * (x1 - x0), y0 + t_val * (y1 - y0)))
        elif not in0 and in1:
            t_val = v0 / (v0 - v1)
            out.append((x0 + t_val * (x1 - x0), y0 + t_val * (y1 - y0)))
            out.append((x1, y1))

    dedup: list[tuple[float, float]] = []
    for pt in out:
        if (
            not dedup
            or math.hypot(pt[0] - dedup[-1][0], pt[1] - dedup[-1][1]) > 1e-9
        ):
            dedup.append(pt)
    if (
        len(dedup) >= 2
        and math.hypot(dedup[0][0] - dedup[-1][0], dedup[0][1] - dedup[-1][1])
        <= 1e-9
    ):
        dedup.pop()
    return dedup


def _polygon_area_2d(poly: Sequence[tuple[float, float]]) -> float:
    """Computes unsigned shoelace area of a 2D polygon."""
    if len(poly) < 3:
        return 0.0
    acc = 0.0
    n_v = len(poly)
    for idx in range(n_v):
        x0, y0 = poly[idx]
        x1, y1 = poly[(idx + 1) % n_v]
        acc += x0 * y1 - x1 * y0
    return 0.5 * abs(acc)


def _is_box_border_segment(
    p0: tuple[float, float],
    p1: tuple[float, float],
    bounds: tuple[float, float, float, float],
) -> bool:
    """Returns True if segment ``(p0, p1)`` lies along an outer domain wall."""
    ph_lo, ph_hi, u_lo, u_hi = bounds
    tol = 1e-7
    return (
        (abs(p0[0] - ph_lo) <= tol and abs(p1[0] - ph_lo) <= tol)
        or (abs(p0[0] - ph_hi) <= tol and abs(p1[0] - ph_hi) <= tol)
        or (abs(p0[1] - u_lo) <= tol and abs(p1[1] - u_lo) <= tol)
        or (abs(p0[1] - u_hi) <= tol and abs(p1[1] - u_hi) <= tol)
    )


def _solve_pourbaix_polygons(
    sp_tuple: tuple[PourbaixSpecies, ...],
    coeffs: tuple[np.ndarray, np.ndarray, np.ndarray],
    bounds: tuple[float, float, float, float],
) -> tuple[
    tuple[tuple[str, tuple[tuple[float, float], ...]], ...],
    tuple[tuple[tuple[float, float], tuple[float, float]], ...],
]:
    """Extracts half-plane predominance polygons and interior phase segments."""
    c_arr, alpha_arr, beta_arr = coeffs
    ph_lo, ph_hi, u_lo, u_hi = bounds
    base_box = [(ph_lo, u_lo), (ph_hi, u_lo), (ph_hi, u_hi), (ph_lo, u_hi)]
    regions_list: list[tuple[str, tuple[tuple[float, float], ...]]] = []
    seg_keys: set[tuple[float, float, float, float]] = set()
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []

    for i_idx, sp_i in enumerate(sp_tuple):
        poly = list(base_box)
        for j_idx in range(len(sp_tuple)):
            if i_idx == j_idx or not poly:
                continue
            da = float(alpha_arr[i_idx] - alpha_arr[j_idx])
            db = float(beta_arr[i_idx] - beta_arr[j_idx])
            dc = float(c_arr[i_idx] - c_arr[j_idx])
            if abs(da) <= 1e-13 and abs(db) <= 1e-13:
                if dc > 1e-12 or (abs(dc) <= 1e-12 and i_idx > j_idx):
                    poly = []
                continue
            poly = _clip_polygon_halfplane(poly, da, db, dc)
        if _polygon_area_2d(poly) > 1e-10:
            clean_pts = tuple((float(p[0]), float(p[1])) for p in poly)
            regions_list.append((sp_i.name, clean_pts))
            for k_idx, p0 in enumerate(clean_pts):
                p1 = clean_pts[(k_idx + 1) % len(clean_pts)]
                if _is_box_border_segment(p0, p1, bounds):
                    continue
                ordered = (p0, p1) if p0 <= p1 else (p1, p0)
                key = (
                    round(ordered[0][0], 6),
                    round(ordered[0][1], 6),
                    round(ordered[1][0], 6),
                    round(ordered[1][1], 6),
                )
                if key not in seg_keys:
                    seg_keys.add(key)
                    segments.append(ordered)
    return tuple(regions_list), tuple(segments)


def compute_pourbaix_diagram(
    species: Sequence[PourbaixSpecies | Mapping[str, Any]],
    *,
    ph_range: tuple[float, float] = (0.0, 14.0),
    u_range: tuple[float, float] = (-2.0, 2.5),
    temperature_k: float = 298.15,
    default_ion_conc: float = 1e-6,
    grid_size: int = 180,
) -> PourbaixDiagramResult:
    """Computes an exact Nernstian Pourbaix pH-potential predominance diagram.

    Evaluates the grand-canonical electrochemical potential per conserved
    active atom for each species ``i``:

    ``mu_i(pH, E) = Delta_G_i^0 + k_B T ln(a_i)
    - n_{H+,i} k_B T ln(10) pH - n_{e,i} e E``

    in eV using ``CODATA2022`` constants, extracts exact convex predominance
    polygons via Sutherland-Hodgman half-plane intersection (eliminating grid
    staircase artifacts at phase boundaries and triple points), and computes
    the ``H2/H+`` and ``O2/H2O`` water stability lines.

    Assumptions & Limitations:
      Assumes ideal dilute aqueous activities (``a_i = c_i / 1 M``, unit
      activity coefficients ``gamma_i = 1``, and ``a_{H2O} = 1``), single-metal
      mass balance (no multi-metal secondary solid solutions), and constant
      standard Gibbs energies ``Delta_G_i^0`` near ``temperature_k`` (strictly
      calibrated at ``298.15 K`` unless ``T``-dependent ``Delta_G_i^0(T)``
      inputs are supplied).

    References:
      M. Pourbaix, *Atlas of Electrochemical Equilibria in Aqueous Solutions*,
      NACE (1966); K. A. Persson et al., *Phys. Rev. B* **85**, 235438 (2012),
      DOI: 10.1103/PhysRevB.85.235438.

    Args:
      species: Non-empty sequence of ``PourbaixSpecies`` or dicts containing
        ``name``, ``delta_g0_ev`` (or ``delta_g0_kj_mol``), ``n_electrons``,
        ``n_protons``, and optional ``concentration`` / ``phase``.
      ph_range: ``(pH_min, pH_max)`` horizontal domain (``pH_min < pH_max``).
      u_range: ``(E_min, E_max)`` potential domain in V vs. SHE.
      temperature_k: Absolute temperature ``T > 0`` in K.
      default_ion_conc: Default molar activity ``M`` applied to aqueous species
        mappings that omit ``concentration``.
      grid_size: Resolution ``>= 8`` for companion 2D grid diagnostics.

    Returns:
      ``PourbaixDiagramResult`` containing exact predominance ``regions``,
      ``boundary_segments``, 2D predominance/energy grids, and water lines.

    Raises:
      StructureError: If inputs are empty, ranges are inverted, or
        ``temperature_k <= 0``.
    """
    temp = float(temperature_k)
    if not math.isfinite(temp) or temp <= 0.0:
        raise exceptions.StructureError("temperature_k must be finite and > 0.")
    if not math.isfinite(default_ion_conc) or default_ion_conc <= 0.0:
        raise exceptions.StructureError("default_ion_conc must be > 0.")
    ph_lo, ph_hi = float(ph_range[0]), float(ph_range[1])
    u_lo, u_hi = float(u_range[0]), float(u_range[1])
    if ph_hi <= ph_lo or u_hi <= u_lo:
        raise exceptions.StructureError(
            "ph_range and u_range must have strictly increasing (min, max)."
        )
    n_grid = max(8, int(grid_size))
    sp_tuple = _coerce_pourbaix_species(species, float(default_ion_conc))

    kbt_ev = _KB_EV_PER_K * temp
    slope_mag = kbt_ev * math.log(10.0)
    c_arr = np.array(
        [
            sp.delta_g0_ev + kbt_ev * math.log(sp.concentration)
            for sp in sp_tuple
        ],
        dtype=np.float64,
    )
    alpha_arr = np.array(
        [-float(sp.n_protons) * slope_mag for sp in sp_tuple], dtype=np.float64
    )
    beta_arr = np.array(
        [-float(sp.n_electrons) for sp in sp_tuple], dtype=np.float64
    )

    regions_tuple, segs_tuple = _solve_pourbaix_polygons(
        sp_tuple,
        (c_arr, alpha_arr, beta_arr),
        (ph_lo, ph_hi, u_lo, u_hi),
    )

    ph_grid = np.linspace(ph_lo, ph_hi, n_grid, dtype=np.float64)
    u_grid = np.linspace(u_lo, u_hi, n_grid, dtype=np.float64)
    mu_cube = (
        c_arr[:, None, None]
        + alpha_arr[:, None, None] * ph_grid[None, None, :]
        + beta_arr[:, None, None] * u_grid[None, :, None]
    )
    pred_grid = np.asarray(np.argmin(mu_cube, axis=0), dtype=np.int64)
    min_e_grid = np.asarray(np.min(mu_cube, axis=0), dtype=np.float64)

    ph_line = np.array([ph_lo, ph_hi], dtype=np.float64)
    nernst_slope = -slope_mag
    prov = units.ScientificProvenance(
        algorithm="nernst_halfplane_pourbaix",
        units={"energy": "eV", "potential": "V", "temperature": "K"},
        parameters={
            "temperature_k": temp,
            "ph_range": (ph_lo, ph_hi),
            "u_range": (u_lo, u_hi),
            "default_ion_conc": float(default_ion_conc),
            "n_species": len(sp_tuple),
        },
        assumptions=(
            "Ideal dilute aqueous activities (unit activity coefficients).",
            "Water activity a_H2O = 1 and P_H2 = P_O2 = 1 bar water lines.",
        ),
    )
    return PourbaixDiagramResult(
        species=sp_tuple,
        regions=regions_tuple,
        boundary_segments=segs_tuple,
        ph_grid=ph_grid,
        u_grid=u_grid,
        predominance_grid=pred_grid,
        free_energy_grid=min_e_grid,
        water_h2_line=(ph_line, nernst_slope * ph_line),
        water_o2_line=(ph_line, _WATER_O2_INTERCEPT_V + nernst_slope * ph_line),
        nernst_slope_v_per_ph=nernst_slope,
        temperature_k=temp,
        provenance=prov,
    )


@dataclasses.dataclass(frozen=True)
class RandlesFitResult:
    """Nonlinear complex least-squares fit of a Randles EIS circuit.

    Attributes:
      r_s: High-frequency ohmic series resistance ``R_s`` in Ohm.
      r_ct: Faradaic charge-transfer resistance ``R_ct`` in Ohm.
      c_dl: Double-layer capacitance ``C_dl`` in F (or CPE ``Q`` in
        ``F * s^(alpha - 1)`` when ``cpe_alpha < 1``).
      cpe_alpha: Constant-phase-element exponent ``alpha`` in ``(0, 1]``.
      sigma_warburg: Semi-infinite Warburg coefficient ``sigma_W`` in
        ``Ohm * s^(-1/2)``.
      r_s_err: 1-sigma parameter uncertainty on ``r_s`` in Ohm.
      r_ct_err: 1-sigma parameter uncertainty on ``r_ct`` in Ohm.
      c_dl_err: 1-sigma parameter uncertainty on ``c_dl`` in F.
      freq_hz: 1D excitation frequency array in Hz.
      z_measured: 1D measured complex impedance array in Ohm.
      z_fit: 1D fitted complex impedance array in Ohm.
      rmse_ohm: Root-mean-square complex impedance residual in Ohm.
      r_squared: Combined real/imaginary coefficient of determination ``R^2``.
      provenance: Immutable ``ScientificProvenance`` metadata record.
    """

    r_s: float
    r_ct: float
    c_dl: float
    cpe_alpha: float
    sigma_warburg: float
    r_s_err: float
    r_ct_err: float
    c_dl_err: float
    freq_hz: np.ndarray
    z_measured: np.ndarray
    z_fit: np.ndarray
    rmse_ohm: float
    r_squared: float
    provenance: units.ScientificProvenance


def compute_randles_eis(
    freq_hz: Sequence[float] | np.ndarray,
    r_s: float,
    r_ct: float,
    c_dl: float,
    *,
    cpe_alpha: float = 1.0,
    sigma_warburg: float = 0.0,
) -> np.ndarray:
    """Evaluates complex impedance ``Z(omega)`` of a Randles equivalent circuit.

    Computes the complex interfacial impedance (in Ohm) at angular frequencies
    ``omega = 2 * pi * freq_hz``:

    ``Z(omega) = R_s + 1 / [C_dl * (j * omega)^alpha
    + 1 / (R_ct + Z_W(omega))]``,

    where ``Z_W(omega) = sigma_W * (1 - j) / sqrt(omega)`` is the semi-infinite
    planar Warburg diffusion impedance. For ``cpe_alpha = 1`` and
    ``sigma_warburg = 0``, the Nyquist locus ``(-Im Z vs. Re Z)`` is an exact
    semicircle of diameter ``R_ct`` centered at ``(R_s + R_ct / 2, 0)`` with
    apex frequency ``f_max = 1 / (2 * pi * R_ct * C_dl)``.

    Assumptions & Limitations:
      Assumes linear time-invariant small-signal perturbation (Kramers-Kronig
      causal regime, typically ``<= 10 mV`` AC amplitude), single time-constant
      interfacial charge transfer, and semi-infinite 1D Fickian diffusion when
      ``sigma_warburg > 0`` (does not model finite-length Warburg ``tanh``/
      ``coth`` boundary layers or inductive high-frequency leads).

    References:
      J. E. B. Randles, *Discuss. Faraday Soc.* **1**, 11-19 (1947),
      DOI: 10.1039/DF9470100011; E. Barsoukov & J. R. Macdonald, *Impedance
      Spectroscopy*, 3rd ed., Wiley (2018).

    Args:
      freq_hz: 1D array of strictly positive frequencies ``f`` in Hz.
      r_s: Solution/ohmic resistance ``R_s >= 0`` in Ohm.
      r_ct: Charge-transfer resistance ``R_ct >= 0`` in Ohm.
      c_dl: Double-layer capacitance ``C_dl >= 0`` in F (or CPE ``Q``).
      cpe_alpha: Constant-phase exponent ``0 < cpe_alpha <= 1``.
      sigma_warburg: Warburg diffusion coefficient ``sigma_W >= 0`` in
        ``Ohm * s^(-1/2)``.

    Returns:
      1D ``complex128`` impedance array ``Z(omega)`` in Ohm.

    Raises:
      StructureError: If frequencies are empty/non-positive or circuit
        parameters lie outside physical bounds.
    """
    f_arr = np.asarray(freq_hz, dtype=np.float64)
    if f_arr.ndim != 1 or f_arr.size == 0 or not np.all(np.isfinite(f_arr)):
        raise exceptions.StructureError(
            "freq_hz must be a non-empty finite 1D frequency array."
        )
    if np.any(f_arr <= 0.0):
        raise exceptions.StructureError("All EIS frequencies must be > 0 Hz.")
    rs_v, rct_v, cdl_v = float(r_s), float(r_ct), float(c_dl)
    alpha_v, sig_v = float(cpe_alpha), float(sigma_warburg)
    if (
        min(rs_v, rct_v, cdl_v, sig_v) < 0.0
        or not (0.0 < alpha_v <= 1.0)
        or not all(
            math.isfinite(v) for v in (rs_v, rct_v, cdl_v, alpha_v, sig_v)
        )
    ):
        raise exceptions.StructureError(
            "Randles parameters require R_s, R_ct, C_dl, sigma_W >= 0 and "
            "0 < cpe_alpha <= 1."
        )
    omega = 2.0 * math.pi * f_arr
    z_faradaic = np.full(f_arr.shape, rct_v, dtype=np.complex128)
    if sig_v > 0.0:
        w_term = sig_v / np.sqrt(omega)
        z_faradaic = z_faradaic + w_term * (1.0 - 1.0j)
    if rct_v == 0.0 and sig_v == 0.0:
        return np.full(f_arr.shape, complex(rs_v, 0.0), dtype=np.complex128)
    j_omega_alpha = (omega**alpha_v) * complex(
        math.cos(0.5 * math.pi * alpha_v), math.sin(0.5 * math.pi * alpha_v)
    )
    y_dl = cdl_v * j_omega_alpha
    z_parallel = z_faradaic / (1.0 + z_faradaic * y_dl)
    return np.asarray(rs_v + z_parallel, dtype=np.complex128)


def _initial_randles_guess(
    f_arr: np.ndarray,
    z_arr: np.ndarray,
    fit_warburg: bool,
) -> tuple[float, float, float, float]:
    """Estimates ``(r_s0, r_ct0, ln_cdl0, sigma0)`` directly from spectrum."""
    order = np.argsort(f_arr)
    f_s = f_arr[order]
    z_s = z_arr[order]
    re_s = np.real(z_s)
    neg_im = -np.imag(z_s)
    rs0 = max(0.0, float(re_s[-1]))
    sigma0 = 0.0
    if fit_warburg:
        omega_low = 2.0 * math.pi * float(f_s[0])
        im_tail = max(0.0, float(neg_im[0]) - 0.25 * float(np.max(neg_im)))
        sigma0 = max(0.0, im_tail * math.sqrt(omega_low))
    span_re = max(float(np.max(re_s)) - rs0, 1e-3)
    if fit_warburg and sigma0 > 0.0:
        w_re_low = sigma0 / math.sqrt(2.0 * math.pi * float(f_s[0]))
        rct0 = max(1e-3, span_re - w_re_low)
        mid = max(1, f_s.size // 3)
        pk_idx = mid + int(np.argmax(neg_im[mid:]))
    else:
        rct0 = max(1e-3, span_re, 2.0 * float(np.max(neg_im)))
        pk_idx = int(np.argmax(neg_im))
    f_pk = float(f_s[pk_idx])
    cdl0 = min(max(1.0 / (2.0 * math.pi * f_pk * max(rct0, 1e-6)), 1e-12), 10.0)
    return rs0, rct0, math.log(cdl0), sigma0


def _build_randles_p0_and_bounds(
    f_arr: np.ndarray,
    z_arr: np.ndarray,
    fit_cpe: bool,
    fit_warburg: bool,
) -> tuple[list[float], list[float], list[float]]:
    """Builds initial parameter guess and lower/upper bounds for Randles fit."""
    rs0, rct0, ln_c0, sig0 = _initial_randles_guess(f_arr, z_arr, fit_warburg)
    z_scale = max(float(np.max(np.abs(z_arr))), 1.0)
    p0_list = [rs0, rct0, ln_c0]
    lo_list = [0.0, 0.0, -34.0]
    hi_list = [100.0 * z_scale, 100.0 * z_scale, 10.0]
    if fit_cpe:
        p0_list.append(0.92)
        lo_list.append(0.20)
        hi_list.append(1.00)
    if fit_warburg:
        p0_list.append(sig0)
        lo_list.append(0.0)
        hi_list.append(1e4 * z_scale)
    return p0_list, lo_list, hi_list


def fit_randles_eis(
    freq_hz: Sequence[float] | np.ndarray,
    z_complex: Sequence[complex] | np.ndarray,
    *,
    fit_cpe: bool = False,
    fit_warburg: bool = False,
) -> RandlesFitResult:
    """Fits a Randles (optional CPE + Warburg) model to complex EIS data.

    Uses ``scipy.optimize.curve_fit`` simultaneously across stacked
    ``[Re(Z), Im(Z)]`` residuals with log-scaled capacitance ``ln(C_dl)`` for
    scale-invariant conditioning from pF to F regimes.

    Args:
      freq_hz: 1D excitation frequency array ``f > 0`` in Hz (``>= 4`` points).
      z_complex: 1D complex impedance array ``Z`` in Ohm matching ``freq_hz``.
      fit_cpe: Fit non-ideal constant-phase exponent ``cpe_alpha in (0.2, 1]``.
      fit_warburg: Fit low-frequency Warburg coefficient ``sigma_warburg >= 0``.

    Returns:
      ``RandlesFitResult`` containing fitted parameters, 1-sigma uncertainties,
      fitted complex curve, RMSE in Ohm, and ``R^2``.

    Raises:
      StructureError: If input arrays mismatch, have fewer than 4 frequencies,
        or nonlinear regression fails to converge.
    """
    f_arr = np.asarray(freq_hz, dtype=np.float64)
    z_arr = np.asarray(z_complex, dtype=np.complex128)
    min_pts = 3 + int(fit_cpe) + int(fit_warburg)
    if (
        f_arr.ndim != 1
        or z_arr.ndim != 1
        or f_arr.shape != z_arr.shape
        or f_arr.size < max(4, min_pts)
        or not (np.all(np.isfinite(f_arr)) and np.all(np.isfinite(z_arr)))
    ):
        raise exceptions.StructureError(
            "fit_randles_eis requires matching finite 1D arrays with >= 4 "
            "points."
        )
    if np.any(f_arr <= 0.0):
        raise exceptions.StructureError("All EIS frequencies must be > 0 Hz.")

    y_obs = np.concatenate([np.real(z_arr), np.imag(z_arr)])
    p0_list, lo_list, hi_list = _build_randles_p0_and_bounds(
        f_arr, z_arr, fit_cpe, fit_warburg
    )

    def _model(freqs: np.ndarray, *params: float) -> np.ndarray:
        rs_p, rct_p, ln_c_p = params[0], params[1], params[2]
        cursor = 3
        alpha_p = 1.0
        if fit_cpe:
            alpha_p = params[cursor]
            cursor += 1
        sig_p = params[cursor] if fit_warburg else 0.0
        z_pred = compute_randles_eis(
            freqs,
            rs_p,
            rct_p,
            math.exp(ln_c_p),
            cpe_alpha=alpha_p,
            sigma_warburg=sig_p,
        )
        return np.concatenate([np.real(z_pred), np.imag(z_pred)])

    try:
        popt, pcov = optimize.curve_fit(
            _model,
            f_arr,
            y_obs,
            p0=p0_list,
            bounds=(lo_list, hi_list),
            maxfev=12000,
        )
    except (RuntimeError, ValueError) as exc:
        raise exceptions.StructureError(
            f"Randles EIS nonlinear least-squares fit failed: {exc}"
        ) from exc

    perr = (
        np.sqrt(np.maximum(np.diag(pcov), 0.0))
        if np.all(np.isfinite(pcov))
        else np.zeros(len(popt), dtype=np.float64)
    )
    rs_fit = float(popt[0])
    rct_fit = float(popt[1])
    cdl_fit = math.exp(float(popt[2]))
    idx_p = 3
    alpha_fit = 1.0
    if fit_cpe:
        alpha_fit = float(popt[idx_p])
        idx_p += 1
    sig_fit = float(popt[idx_p]) if fit_warburg else 0.0

    z_hat = compute_randles_eis(
        f_arr,
        rs_fit,
        rct_fit,
        cdl_fit,
        cpe_alpha=alpha_fit,
        sigma_warburg=sig_fit,
    )
    y_hat = np.concatenate([np.real(z_hat), np.imag(z_hat)])
    ss_res = float(np.sum((y_obs - y_hat) ** 2))
    ss_tot = float(np.sum((y_obs - float(np.mean(y_obs))) ** 2))
    prov = units.ScientificProvenance(
        algorithm="randles_complex_nls",
        units={"frequency": "Hz", "impedance": "Ohm", "capacitance": "F"},
        parameters={
            "fit_cpe": bool(fit_cpe),
            "fit_warburg": bool(fit_warburg),
            "n_frequencies": int(f_arr.size),
        },
        assumptions=(
            "Linear Kramers-Kronig causal small-signal EIS response.",
            "Single interfacial charge-transfer time constant.",
        ),
    )
    return RandlesFitResult(
        r_s=rs_fit,
        r_ct=rct_fit,
        c_dl=cdl_fit,
        cpe_alpha=alpha_fit,
        sigma_warburg=sig_fit,
        r_s_err=float(perr[0]),
        r_ct_err=float(perr[1]),
        c_dl_err=float(cdl_fit * perr[2]),
        freq_hz=f_arr,
        z_measured=z_arr,
        z_fit=z_hat,
        rmse_ohm=math.sqrt(float(np.mean(np.abs(z_arr - z_hat) ** 2))),
        r_squared=1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 1.0,
        provenance=prov,
    )


@dataclasses.dataclass(frozen=True)
class PhononThermoResult:
    """Harmonic Bose-Einstein vibrational thermodynamic properties per cell.

    Attributes:
      temperatures_k: 1D temperature grid ``T >= 0`` in K.
      cv_j_mol_k: Constant-volume heat capacity ``C_V(T)`` in ``J/(mol*K)`` per
        mole of unit cells.
      entropy_j_mol_k: Vibrational entropy ``S(T)`` in ``J/(mol*K)``.
      free_energy_ev: Helmholtz vibrational free energy ``F(T)`` in ``eV/cell``.
      free_energy_kj_mol: Helmholtz vibrational free energy ``F(T)`` in
        ``kJ/mol``.
      internal_energy_ev: Harmonic internal energy ``U(T)`` in ``eV/cell``.
      internal_energy_kj_mol: Harmonic internal energy ``U(T)`` in ``kJ/mol``.
      zpe_ev: Zero-point vibrational energy ``E_ZPE = (1/2) sum h*nu`` in
        ``eV/cell``.
      zpe_kj_mol: Zero-point vibrational energy in ``kJ/mol``.
      dulong_petit_j_mol_k: Classical high-temperature ``N_eff * R`` heat
        capacity asymptote in ``J/(mol*K)``.
      n_modes_per_cell: Effective positive harmonic mode count ``N_eff`` per
        unit cell.
      n_imaginary_modes: Total count of imaginary/soft modes with
        ``nu < -1e-3 THz`` excluded from Bose-Einstein summation.
      provenance: Immutable ``ScientificProvenance`` metadata record.
    """

    temperatures_k: np.ndarray
    cv_j_mol_k: np.ndarray
    entropy_j_mol_k: np.ndarray
    free_energy_ev: np.ndarray
    free_energy_kj_mol: np.ndarray
    internal_energy_ev: np.ndarray
    internal_energy_kj_mol: np.ndarray
    zpe_ev: float
    zpe_kj_mol: float
    dulong_petit_j_mol_k: float
    n_modes_per_cell: float
    n_imaginary_modes: int
    provenance: units.ScientificProvenance


def _extract_phonon_frequencies_and_weights(
    phonon_source: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Coerces ``phonon_source`` into ``(freqs_2d_thz, q_weights)``."""
    raw_weights: Any = None
    if isinstance(phonon_source, electronic.PhononBandStructure):
        freqs = np.asarray(phonon_source.frequencies, dtype=np.float64)
        raw_weights = phonon_source.metadata.get("weights")
    elif isinstance(phonon_source, Mapping):
        if "frequencies" not in phonon_source:
            raise exceptions.StructureError(
                "Phonon mapping requires a 'frequencies' key in THz."
            )
        freqs = np.asarray(phonon_source["frequencies"], dtype=np.float64)
        raw_weights = phonon_source.get("weights")
    else:
        freqs = np.asarray(phonon_source, dtype=np.float64)

    if freqs.ndim == 1:
        freqs = freqs[None, :]
    if freqs.ndim != 2 or freqs.size == 0 or not np.all(np.isfinite(freqs)):
        raise exceptions.StructureError(
            "Phonon frequencies must be a non-empty finite 1D or 2D array "
            "in THz."
        )
    n_q = freqs.shape[0]
    weights: np.ndarray
    if raw_weights is None:
        weights = np.full(n_q, 1.0 / float(n_q), dtype=np.float64)
    else:
        w_arr = np.asarray(raw_weights, dtype=np.float64)
        if w_arr.shape != (n_q,) or np.any(w_arr < 0.0) or np.sum(w_arr) <= 0.0:
            raise exceptions.StructureError(
                "Phonon q-point weights must be non-negative of length n_q."
            )
        weights = w_arr / float(np.sum(w_arr))
    return freqs, weights


def compute_phonon_thermodynamics(
    phonon_source: Any,
    temperatures_k: Sequence[float] | np.ndarray,
) -> PhononThermoResult:
    """Integrates harmonic phonon frequencies via Bose-Einstein statistics.

    Evaluates vibrational thermodynamic functions per unit cell (and per mole
    of unit cells) over positive harmonic phonon modes ``nu_{q,s} > 10^-4 THz``
    with quantum energy ``eps_{q,s} = h * nu_{q,s}`` (via ``CODATA2022``) and
    reduced argument ``x = eps / (k_B * T)``:

    - ``E_ZPE = sum_{q,s} w_q * (1/2) * eps_{q,s}``
    - ``U(T) = E_ZPE + sum_{q,s} w_q * eps_{q,s} / (exp(x) - 1)``
    - ``F(T) = E_ZPE + k_B T * sum_{q,s} w_q * ln(1 - exp(-x))``
    - ``S(T) = R * sum_{q,s} w_q * [x / (exp(x) - 1) - ln(1 - exp(-x))]``
    - ``C_V(T) = R * sum_{q,s} w_q * x^2 * exp(-x) / (1 - exp(-x))^2``

    At ``T -> 0 K``, ``C_V(0) = S(0) = 0`` and ``F(0) = U(0) = E_ZPE``; as
    ``k_B T >> h * nu``, ``C_V(T) -> N_eff * R`` (Dulong-Petit limit). Modes
    with ``nu < -10^-3 THz`` are counted in ``n_imaginary_modes`` and trigger a
    ``UserWarning`` alerting that dynamically unstable modes are omitted.

    Assumptions & Limitations:
      Strict constant-volume harmonic approximation (non-interacting phonons,
      fixed lattice parameters, ``C_V`` rather than ``C_P``). Does not include
      quasi-harmonic thermal expansion ``V(T)``, intrinsic 3-/4-phonon
      anharmonic frequency shifts, or electronic Sommerfeld entropy. Note that
      accurate crystal averages require a uniform Brillouin-zone ``q``-mesh
      rather than a 1D high-symmetry dispersion path.

    References:
      M. Born & K. Huang, *Dynamical Theory of Crystal Lattices*, Oxford Univ.
      Press (1954); A. Togo & I. Tanaka, *Scr. Mater.* **108**, 1-5 (2015),
      DOI: 10.1016/j.scriptamat.2015.07.021.

    Args:
      phonon_source: ``PhononBandStructure``, 1D ``(n_modes,)`` or 2D
        ``(n_q, n_modes)`` frequency array in THz, or dict with
        ``"frequencies"`` and optional ``"weights"``.
      temperatures_k: 1D sequence or array of temperatures ``T >= 0`` in K.

    Returns:
      ``PhononThermoResult`` containing ``C_V``, ``S``, ``F``, ``U``, and
      ``E_ZPE`` in ``J/(mol*K)``, ``kJ/mol``, and ``eV``.

    Raises:
      StructureError: If ``temperatures_k`` is empty/negative or no positive
        harmonic modes exist.
    """
    t_arr = np.asarray(temperatures_k, dtype=np.float64)
    if (
        t_arr.ndim != 1
        or t_arr.size == 0
        or not np.all(np.isfinite(t_arr))
        or np.any(t_arr < 0.0)
    ):
        raise exceptions.StructureError(
            "temperatures_k must be a non-empty finite 1D array with T >= 0 K."
        )
    freqs, q_weights = _extract_phonon_frequencies_and_weights(phonon_source)
    n_imag = int(np.sum(freqs < _IMAG_FREQ_WARN_THZ))
    if n_imag > 0:
        warnings.warn(
            f"Excluded {n_imag} imaginary phonon mode(s) (< -1e-3 THz) from "
            "harmonic Bose-Einstein thermodynamics; crystal may be dynamically "
            "unstable.",
            UserWarning,
            stacklevel=2,
        )

    w_2d = np.broadcast_to(q_weights[:, None], freqs.shape)
    pos_mask = freqs > _MIN_POSITIVE_FREQ_THZ
    if not np.any(pos_mask):
        raise exceptions.StructureError(
            "No positive harmonic phonon frequencies (> 1e-4 THz) found."
        )
    eps_ev = freqs[pos_mask] * _H_EV_PER_THZ
    mode_w = w_2d[pos_mask]
    n_eff = float(np.sum(mode_w))
    zpe_ev = float(0.5 * np.sum(mode_w * eps_ev))

    cv_out = np.zeros_like(t_arr, dtype=np.float64)
    s_out = np.zeros_like(t_arr, dtype=np.float64)
    u_ev_out = np.full_like(t_arr, zpe_ev, dtype=np.float64)
    f_ev_out = np.full_like(t_arr, zpe_ev, dtype=np.float64)

    pos_t = t_arr > 0.0
    if np.any(pos_t):
        kbt = _KB_EV_PER_K * t_arr[pos_t][:, None]
        x_mat = np.minimum(eps_ev[None, :] / kbt, 700.0)
        exp_neg_x = np.exp(-x_mat)
        one_minus = -np.expm1(-x_mat)
        n_bose = exp_neg_x / np.maximum(one_minus, 1e-300)
        log_term = np.log1p(-exp_neg_x)

        u_thermal = np.sum(mode_w[None, :] * eps_ev[None, :] * n_bose, axis=1)
        f_thermal = kbt[:, 0] * np.sum(mode_w[None, :] * log_term, axis=1)
        s_vals = _GAS_CONSTANT_J_MOL_K * np.sum(
            mode_w[None, :] * (x_mat * n_bose - log_term), axis=1
        )
        cv_vals = _GAS_CONSTANT_J_MOL_K * np.sum(
            mode_w[None, :]
            * (x_mat * x_mat)
            * exp_neg_x
            / np.maximum(one_minus * one_minus, 1e-300),
            axis=1,
        )
        u_ev_out[pos_t] = zpe_ev + u_thermal
        f_ev_out[pos_t] = zpe_ev + f_thermal
        s_out[pos_t] = s_vals
        cv_out[pos_t] = cv_vals

    prov = units.ScientificProvenance(
        algorithm="bose_einstein_harmonic_phonons",
        units={
            "temperature": "K",
            "heat_capacity": "J/(mol*K)",
            "entropy": "J/(mol*K)",
            "energy": "eV",
        },
        parameters={
            "n_qpoints": int(freqs.shape[0]),
            "n_branches": int(freqs.shape[1]),
            "n_modes_per_cell": n_eff,
            "n_imaginary_modes": n_imag,
        },
        assumptions=(
            "Constant-volume harmonic phonon approximation (C_V).",
            "Modes <= 1e-4 THz (Gamma translations / imaginary) excluded.",
        ),
    )
    return PhononThermoResult(
        temperatures_k=t_arr,
        cv_j_mol_k=cv_out,
        entropy_j_mol_k=s_out,
        free_energy_ev=f_ev_out,
        free_energy_kj_mol=f_ev_out * _EV_TO_KJ_MOL,
        internal_energy_ev=u_ev_out,
        internal_energy_kj_mol=u_ev_out * _EV_TO_KJ_MOL,
        zpe_ev=zpe_ev,
        zpe_kj_mol=zpe_ev * _EV_TO_KJ_MOL,
        dulong_petit_j_mol_k=n_eff * _GAS_CONSTANT_J_MOL_K,
        n_modes_per_cell=n_eff,
        n_imaginary_modes=n_imag,
        provenance=prov,
    )
