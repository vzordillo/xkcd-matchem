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
"""Chemical kinetics solvers: Arrhenius, Eyring TST, and mass-action ODEs.

Provides zero-extra-dependency (``numpy`` + ``scipy``) quantitative kinetics
models anchored to ``elements.CODATA2022`` constants:

1. Arrhenius linearized ordinary least-squares (OLS) regression with exact
   Student-``t`` regression confidence bands (``fit_arrhenius``).
2. Eyring-Polanyi transition-state theory (TST) regression extracting
   ``Delta H^ddagger``, ``Delta S^ddagger``, and ``Delta G^ddagger(T_ref)``
   (``fit_eyring``).
3. Coupled elementary mass-action reaction-network ODE integration with exact
   analytical Jacobians for both non-stiff and stiff regimes
   (``solve_kinetics_ode``).
"""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import math
import types
from typing import Any

import numpy as np
from scipy import stats
import scipy.integrate

from xkcd_matchem.core import exceptions
from xkcd_matchem.core import units
from xkcd_matchem.data import elements


__all__ = [
    "ArrheniusFitResult",
    "EyringFitResult",
    "KineticsODEResult",
    "fit_arrhenius",
    "fit_eyring",
    "solve_kinetics_ode",
]

_KB_EV_PER_K = elements.CODATA2022.boltzmann_ev_k
_EV_TO_KJ_MOL = elements.CODATA2022.ev_to_kj_mol
_GAS_CONSTANT_J_MOL_K = _KB_EV_PER_K * _EV_TO_KJ_MOL * 1000.0
_PLANCK_EV_S = elements.CODATA2022.thz_to_mev * 1e-15
_KB_OVER_H_PER_S_K = _KB_EV_PER_K / _PLANCK_EV_S
_VALID_ODE_METHODS = frozenset(
    {"RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"}
)


@dataclasses.dataclass(frozen=True)
class ArrheniusFitResult:
    """Linearized Arrhenius OLS fit with exact Student-t confidence band.

    Attributes:
      ea_ev: Apparent activation energy ``E_a`` in eV.
      ea_kj_mol: Apparent activation energy ``E_a`` in ``kJ/mol``.
      ln_a: Natural logarithm of the pre-exponential factor ``ln(A)``.
      r_squared: Coefficient of determination ``R^2`` on ``(1/T, ln k)``.
      ea_ev_err: 1-sigma OLS standard error on ``ea_ev`` in eV.
      ea_kj_mol_err: 1-sigma OLS standard error on ``ea_kj_mol`` in ``kJ/mol``.
      ln_a_err: 1-sigma OLS standard error on ``ln_a``.
      inv_t_grid: Ascending ``1 / T`` evaluation grid in ``K^-1``.
      ln_k_fit: Fitted ``ln(k)`` regression line on ``inv_t_grid``.
      ci_low: Lower Student-``t`` confidence bound for mean ``ln(k)``.
      ci_high: Upper Student-``t`` confidence bound for mean ``ln(k)``.
      temperatures_k: Validated input temperatures ``T`` in K.
      ln_k_data: Observed ``ln(k)`` values matching ``temperatures_k``.
      confidence: Confidence level in ``(0, 1)`` (e.g. ``0.95``).
      provenance: Immutable ``ScientificProvenance`` metadata record.
    """

    ea_ev: float
    ea_kj_mol: float
    ln_a: float
    r_squared: float
    ea_ev_err: float
    ea_kj_mol_err: float
    ln_a_err: float
    inv_t_grid: np.ndarray
    ln_k_fit: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    temperatures_k: np.ndarray
    ln_k_data: np.ndarray
    confidence: float
    provenance: units.ScientificProvenance


@dataclasses.dataclass(frozen=True)
class EyringFitResult:
    """Eyring-Polanyi transition-state theory OLS fit and confidence band.

    Attributes:
      delta_h_kj_mol: Enthalpy of activation ``Delta H^ddagger`` in ``kJ/mol``.
      delta_h_ev: Enthalpy of activation ``Delta H^ddagger`` in eV.
      delta_s_j_mol_k: Entropy of activation ``Delta S^ddagger`` in
        ``J/(mol*K)`` (assuming unimolecular ``s^-1`` standard state).
      delta_g_ref_kj_mol: Gibbs free energy of activation
        ``Delta G^ddagger(T_ref) = Delta H^ddagger - T_ref * Delta S^ddagger``
        in ``kJ/mol``.
      delta_g_ref_ev: Gibbs free energy of activation at ``T_ref`` in eV.
      r_squared: Coefficient of determination ``R^2`` on ``(1/T, ln(k/T))``.
      delta_h_kj_mol_err: 1-sigma OLS standard error on ``delta_h_kj_mol``.
      delta_s_j_mol_k_err: 1-sigma OLS standard error on ``delta_s_j_mol_k``.
      inv_t_grid: Ascending ``1 / T`` evaluation grid in ``K^-1``.
      ln_k_over_t_fit: Fitted ``ln(k / T)`` regression line on ``inv_t_grid``.
      ci_low: Lower Student-``t`` confidence bound for mean ``ln(k / T)``.
      ci_high: Upper Student-``t`` confidence bound for mean ``ln(k / T)``.
      temperatures_k: Validated input temperatures ``T`` in K.
      ln_k_over_t_data: Observed ``ln(k / T)`` values matching
        ``temperatures_k``.
      provenance: Immutable ``ScientificProvenance`` metadata record.
    """

    delta_h_kj_mol: float
    delta_h_ev: float
    delta_s_j_mol_k: float
    delta_g_ref_kj_mol: float
    delta_g_ref_ev: float
    r_squared: float
    delta_h_kj_mol_err: float
    delta_s_j_mol_k_err: float
    inv_t_grid: np.ndarray
    ln_k_over_t_fit: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    temperatures_k: np.ndarray
    ln_k_over_t_data: np.ndarray
    provenance: units.ScientificProvenance


@dataclasses.dataclass(frozen=True)
class KineticsODEResult:
    """Concentration trajectories of a coupled mass-action reaction network.

    Attributes:
      times: 1D evaluation time array of shape ``(n_points,)``.
      concentrations: 2D concentration matrix ``(n_species, n_points)``.
      species_names: Ordered species identifier tuple.
      species_profiles: Read-only mapping ``species_name -> (n_points,)`` array.
      method: ``scipy.integrate.solve_ivp`` solver name used.
      success: True when the ODE integrator converged cleanly across ``t_span``.
      message: Solver termination status message.
      n_fev: Number of right-hand-side rate evaluations.
      provenance: Immutable ``ScientificProvenance`` metadata record.
    """

    times: np.ndarray
    concentrations: np.ndarray
    species_names: tuple[str, ...]
    species_profiles: Mapping[str, np.ndarray]
    method: str
    success: bool
    message: str
    n_fev: int
    provenance: units.ScientificProvenance


def _validate_temp_rate_arrays(
    temperatures_k: Sequence[float] | np.ndarray,
    rate_constants: Sequence[float] | np.ndarray,
    confidence: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Validates strictly positive temperature/rate pairs and confidence."""
    conf = float(confidence)
    if not (math.isfinite(conf) and 0.0 < conf < 1.0):
        raise exceptions.StructureError(
            "Confidence level must lie strictly within (0.0, 1.0)."
        )
    t_arr = np.asarray(temperatures_k, dtype=np.float64)
    k_arr = np.asarray(rate_constants, dtype=np.float64)
    if (
        t_arr.ndim != 1
        or k_arr.ndim != 1
        or t_arr.shape != k_arr.shape
        or t_arr.size < 2
        or not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(k_arr)))
    ):
        raise exceptions.StructureError(
            "Kinetics regression requires matching finite 1D arrays with >= 2 "
            "points."
        )
    if np.any(t_arr <= 0.0) or np.any(k_arr <= 0.0):
        raise exceptions.StructureError(
            "Temperatures (K) and rate constants k must all be > 0."
        )
    if float(np.ptp(t_arr)) <= 1e-12:
        raise exceptions.StructureError(
            "Kinetics regression requires at least two distinct temperatures."
        )
    return t_arr, k_arr, conf


def _ols_with_student_t_band(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    confidence: float,
    n_grid: int = 120,
) -> tuple[
    float,
    float,
    float,
    float,
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Computes OLS ``y = b0 + b1*x`` and exact Student-t confidence ribbon."""
    n_obs = int(x_arr.size)
    x_mean = float(np.mean(x_arr))
    y_mean = float(np.mean(y_arr))
    dx = x_arr - x_mean
    dy = y_arr - y_mean
    s_xx = float(np.dot(dx, dx))
    s_xy = float(np.dot(dx, dy))
    s_yy = float(np.dot(dy, dy))
    slope = s_xy / s_xx
    intercept = y_mean - slope * x_mean
    resid = y_arr - (intercept + slope * x_arr)
    ss_res = float(np.dot(resid, resid))
    r_sq = (
        1.0 - ss_res / s_yy
        if s_yy > 1e-18
        else (1.0 if ss_res <= 1e-18 else 0.0)
    )

    x_grid = np.linspace(
        float(np.min(x_arr)), float(np.max(x_arr)), n_grid, dtype=np.float64
    )
    y_grid = intercept + slope * x_grid
    if n_obs >= 3:
        dof = n_obs - 2
        s_err = math.sqrt(max(ss_res / float(dof), 0.0))
        t_crit = float(stats.t.ppf(0.5 + 0.5 * confidence, df=dof))
        se_slope = s_err / math.sqrt(s_xx)
        se_intercept = s_err * math.sqrt(
            1.0 / float(n_obs) + (x_mean * x_mean) / s_xx
        )
        se_mean = s_err * np.sqrt(
            1.0 / float(n_obs) + ((x_grid - x_mean) ** 2) / s_xx
        )
        half_w = t_crit * se_mean
        ci_low = y_grid - half_w
        ci_high = y_grid + half_w
    else:
        se_slope = 0.0
        se_intercept = 0.0
        ci_low = y_grid.copy()
        ci_high = y_grid.copy()
    return (
        slope,
        intercept,
        r_sq,
        se_slope,
        se_intercept,
        x_grid,
        y_grid,
        ci_low,
        ci_high,
    )


def fit_arrhenius(
    temperatures_k: Sequence[float] | np.ndarray,
    rate_constants: Sequence[float] | np.ndarray,
    *,
    confidence: float = 0.95,
) -> ArrheniusFitResult:
    """Fits ``ln k = ln A - E_a / (R T)`` via OLS with Student-t CI bands.

    Regresses ``ln(k)`` against inverse absolute temperature ``1 / T`` using
    ``CODATA2022`` Boltzmann and molar gas constants, computing exact
    ``(N - 2)``-d.o.f. Student-``t`` hyperbolic confidence bands around the
    fitted mean regression line:

    ``CI(1/T) = ln_k_fit +/- t_{1 - alpha/2, N-2} * s
    * sqrt(1/N + (1/T - mean)^2 / S_xx)``.

    Assumptions & Limitations:
      Assumes temperature-independent activation energy ``E_a`` and
      pre-exponential factor ``A`` with homoscedastic log-normal rate errors
      (unweighted OLS in ``ln k``). Significant curvature in ``ln k`` vs
      ``1 / T`` occurs when quantum tunneling, change of rate-determining step,
      or large heat-capacity of activation ``Delta C_p^ddagger`` is present.

    References:
      S. Arrhenius, *Z. Phys. Chem.* **4**, 226-248 (1889),
      DOI: 10.1515/zpch-1889-0416.

    Args:
      temperatures_k: 1D sequence of positive temperatures ``T > 0`` in K.
      rate_constants: 1D sequence of positive rate constants ``k > 0``.
      confidence: Two-sided Student-``t`` confidence level in ``(0, 1)``.

    Returns:
      ``ArrheniusFitResult`` containing ``ea_ev``, ``ea_kj_mol``, ``ln_a``,
      ``r_squared``, parameter standard errors, and confidence band arrays.

    Raises:
      StructureError: If arrays have ``< 2`` points, non-positive values, zero
        temperature span, or invalid ``confidence``.
    """
    t_arr, k_arr, conf = _validate_temp_rate_arrays(
        temperatures_k, rate_constants, confidence
    )
    inv_t = 1.0 / t_arr
    ln_k = np.log(k_arr)
    (
        slope,
        intercept,
        r_sq,
        se_slope,
        se_intercept,
        inv_t_grid,
        ln_k_fit,
        ci_low,
        ci_high,
    ) = _ols_with_student_t_band(inv_t, ln_k, conf)
    ea_ev = -slope * _KB_EV_PER_K
    ea_kj = ea_ev * _EV_TO_KJ_MOL
    ea_ev_err = se_slope * _KB_EV_PER_K
    prov = units.ScientificProvenance(
        algorithm="arrhenius_ols_student_t",
        units={"temperature": "K", "ea_ev": "eV", "ea_kj_mol": "kJ/mol"},
        parameters={"confidence": conf, "n_points": int(t_arr.size)},
        assumptions=(
            "Temperature-independent E_a and pre-exponential factor A.",
            "Homoscedastic Gaussian noise on ln(k).",
        ),
    )
    return ArrheniusFitResult(
        ea_ev=ea_ev,
        ea_kj_mol=ea_kj,
        ln_a=intercept,
        r_squared=r_sq,
        ea_ev_err=ea_ev_err,
        ea_kj_mol_err=ea_ev_err * _EV_TO_KJ_MOL,
        ln_a_err=se_intercept,
        inv_t_grid=inv_t_grid,
        ln_k_fit=ln_k_fit,
        ci_low=ci_low,
        ci_high=ci_high,
        temperatures_k=t_arr,
        ln_k_data=ln_k,
        confidence=conf,
        provenance=prov,
    )


def fit_eyring(
    temperatures_k: Sequence[float] | np.ndarray,
    rate_constants: Sequence[float] | np.ndarray,
    *,
    transmission_coeff: float = 1.0,
    ref_temp_k: float = 298.15,
    confidence: float = 0.95,
) -> EyringFitResult:
    """Fits the Eyring-Polanyi transition-state theory equation via OLS.

    Regresses ``ln(k / T)`` against ``1 / T`` according to canonical TST:

    ``ln(k / T) = ln(kappa * k_B / h) + Delta_S^ddagger / R
    - Delta_H^ddagger / (R T)``

    using ``CODATA2022`` values for ``k_B / h = 2.083661912e10 s^-1 K^-1`` and
    ``R = 8.314462618 J/(mol*K)``, and evaluates
    ``Delta_G^ddagger(T_ref) = Delta_H^ddagger - T_ref * Delta_S^ddagger``.

    Assumptions & Limitations:
      Assumes canonical transition-state quasi-equilibrium without recrossing
      or Wigner tunneling corrections beyond constant ``transmission_coeff``
      ``kappa``, and assumes ``rate_constants`` are expressed in ``s^-1``
      (for bimolecular ``M^-1 s^-1`` rates, ``Delta S^ddagger`` depends on the
      chosen ``1 M`` standard-state concentration convention).

    References:
      H. Eyring, *J. Chem. Phys.* **3**, 107-115 (1935),
      DOI: 10.1063/1.1749604; M. G. Evans & M. Polanyi, *Trans. Faraday Soc.*
      **31**, 875-894 (1935).

    Args:
      temperatures_k: 1D sequence of positive temperatures ``T > 0`` in K.
      rate_constants: 1D sequence of positive rate constants ``k > 0`` in
        ``s^-1`` (or ``(c^0)^(1-m) s^-1``).
      transmission_coeff: TST transmission coefficient ``kappa > 0``.
      ref_temp_k: Reference temperature ``T_ref > 0`` in K for
        ``Delta G^ddagger(T_ref)``.
      confidence: Two-sided Student-``t`` confidence level in ``(0, 1)``.

    Returns:
      ``EyringFitResult`` containing ``delta_h_kj_mol``, ``delta_h_ev``,
      ``delta_s_j_mol_k``, ``delta_g_ref_kj_mol``, ``delta_g_ref_ev``,
      ``r_squared``, and Student-``t`` confidence bands.

    Raises:
      StructureError: If temperatures, rates, ``transmission_coeff``, or
        ``ref_temp_k`` are invalid.
    """
    kappa = float(transmission_coeff)
    t_ref = float(ref_temp_k)
    if not (math.isfinite(kappa) and kappa > 0.0):
        raise exceptions.StructureError("transmission_coeff must be > 0.")
    if not (math.isfinite(t_ref) and t_ref > 0.0):
        raise exceptions.StructureError("ref_temp_k must be > 0 K.")
    t_arr, k_arr, conf = _validate_temp_rate_arrays(
        temperatures_k, rate_constants, confidence
    )
    inv_t = 1.0 / t_arr
    ln_k_t = np.log(k_arr / t_arr)
    (
        slope,
        intercept,
        r_sq,
        se_slope,
        se_intercept,
        inv_t_grid,
        y_fit,
        ci_low,
        ci_high,
    ) = _ols_with_student_t_band(inv_t, ln_k_t, conf)

    dh_ev = -slope * _KB_EV_PER_K
    dh_kj = dh_ev * _EV_TO_KJ_MOL
    ds_j = _GAS_CONSTANT_J_MOL_K * (
        intercept - math.log(kappa * _KB_OVER_H_PER_S_K)
    )
    dg_ref_kj = dh_kj - (t_ref * ds_j) / 1000.0
    prov = units.ScientificProvenance(
        algorithm="eyring_polanyi_tst_ols",
        units={
            "temperature": "K",
            "delta_h_kj_mol": "kJ/mol",
            "delta_s_j_mol_k": "J/(mol*K)",
            "delta_g_ev": "eV",
        },
        parameters={
            "transmission_coeff": kappa,
            "ref_temp_k": t_ref,
            "confidence": conf,
            "n_points": int(t_arr.size),
        },
        assumptions=(
            "Classical Eyring-Polanyi TST with constant kappa.",
            "Rate constants referenced to 1 s^-1 standard state.",
        ),
    )
    return EyringFitResult(
        delta_h_kj_mol=dh_kj,
        delta_h_ev=dh_ev,
        delta_s_j_mol_k=ds_j,
        delta_g_ref_kj_mol=dg_ref_kj,
        delta_g_ref_ev=dg_ref_kj / _EV_TO_KJ_MOL,
        r_squared=r_sq,
        delta_h_kj_mol_err=se_slope * _KB_EV_PER_K * _EV_TO_KJ_MOL,
        delta_s_j_mol_k_err=se_intercept * _GAS_CONSTANT_J_MOL_K,
        inv_t_grid=inv_t_grid,
        ln_k_over_t_fit=y_fit,
        ci_low=ci_low,
        ci_high=ci_high,
        temperatures_k=t_arr,
        ln_k_over_t_data=ln_k_t,
        provenance=prov,
    )


def _compile_reaction_network(
    names: tuple[str, ...],
    reactions: Sequence[Mapping[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compiles reaction dicts into stoichiometry and rate-constant arrays."""
    if not reactions:
        raise exceptions.StructureError(
            "solve_kinetics_ode requires at least one elementary reaction."
        )
    idx_map = {name: idx for idx, name in enumerate(names)}
    n_rxn = len(reactions)
    n_sp = len(names)
    nu_react = np.zeros((n_rxn, n_sp), dtype=np.float64)
    nu_prod = np.zeros((n_rxn, n_sp), dtype=np.float64)
    k_fwd = np.zeros(n_rxn, dtype=np.float64)
    k_rev = np.zeros(n_rxn, dtype=np.float64)

    for r_idx, rxn in enumerate(reactions):
        if not isinstance(rxn, Mapping):
            raise exceptions.StructureError(
                f"Reaction #{r_idx} must be a mapping."
            )
        react_map = rxn.get("reactants", {})
        prod_map = rxn.get("products", {})
        if not isinstance(react_map, Mapping) or not isinstance(
            prod_map, Mapping
        ):
            raise exceptions.StructureError(
                f"Reaction #{r_idx} reactants/products must be mappings."
            )
        for sp_name, coeff in react_map.items():
            if sp_name not in idx_map:
                raise exceptions.StructureError(
                    f"Unknown reactant species {sp_name!r} in reaction "
                    f"#{r_idx}."
                )
            c_val = float(coeff)
            if c_val < 0.0 or not math.isfinite(c_val):
                raise exceptions.StructureError(
                    f"Stoichiometric order for {sp_name!r} must be >= 0."
                )
            nu_react[r_idx, idx_map[sp_name]] += c_val
        for sp_name, coeff in prod_map.items():
            if sp_name not in idx_map:
                raise exceptions.StructureError(
                    f"Unknown product species {sp_name!r} in reaction "
                    f"#{r_idx}."
                )
            c_val = float(coeff)
            if c_val < 0.0 or not math.isfinite(c_val):
                raise exceptions.StructureError(
                    f"Stoichiometric order for {sp_name!r} must be >= 0."
                )
            nu_prod[r_idx, idx_map[sp_name]] += c_val

        kf_val = float(rxn.get("k", rxn.get("k_fwd", 0.0)))
        kr_val = float(rxn.get("k_rev", 0.0))
        if (
            kf_val < 0.0
            or kr_val < 0.0
            or not (math.isfinite(kf_val) and math.isfinite(kr_val))
        ):
            raise exceptions.StructureError(
                f"Rate constants k and k_rev must be finite and >= 0 in "
                f"reaction #{r_idx}."
            )
        k_fwd[r_idx] = kf_val
        k_rev[r_idx] = kr_val
    return nu_react, nu_prod, nu_prod - nu_react, k_fwd, k_rev


def _coerce_initial_concentrations(
    names: tuple[str, ...],
    initial_conc: Mapping[str, float] | Sequence[float],
) -> np.ndarray:
    """Coerces dict or sequence initial concentrations into a 1D vector."""
    if isinstance(initial_conc, Mapping):
        for key in initial_conc:
            if key not in names:
                raise exceptions.StructureError(
                    f"Unknown species {key!r} in initial_conc."
                )
        y0 = np.array(
            [float(initial_conc.get(nm, 0.0)) for nm in names],
            dtype=np.float64,
        )
    else:
        y0 = np.asarray(initial_conc, dtype=np.float64)
        if y0.shape != (len(names),):
            raise exceptions.StructureError(
                f"initial_conc sequence length must equal {len(names)}."
            )
    if not np.all(np.isfinite(y0)) or np.any(y0 < 0.0):
        raise exceptions.StructureError(
            "Initial concentrations must all be finite and >= 0."
        )
    return y0


def solve_kinetics_ode(
    species_names: Sequence[str],
    reactions: Sequence[Mapping[str, Any]],
    initial_conc: Mapping[str, float] | Sequence[float],
    t_span: tuple[float, float],
    *,
    n_points: int = 200,
    method: str = "RK45",
) -> KineticsODEResult:
    """Integrates coupled elementary mass-action chemical kinetics ODEs.

    Solves the deterministic isothermal mass-action differential system for
    species concentrations ``c(t) = [c_1(t), ..., c_M(t)]^T``:

    ``dc_i / dt = sum_r (nu''_{r,i} - nu'_{r,i})
    * [k_r prod_j c_j^{nu'_{r,j}} - k_{-r} prod_j c_j^{nu''_{r,j}}]``

    via ``scipy.integrate.solve_ivp`` with ``rtol = 1e-9, atol = 1e-12`` and an
    exact analytical Jacobian ``d(dc/dt)/dc`` for implicit stiff solvers
    (``"Radau"``, ``"BDF"``, ``"LSODA"``).

    Assumptions & Limitations:
      Assumes well-mixed homogeneous isothermal constant-volume elementary
      mass-action kinetics (continuum deterministic limit; ignores discrete
      low-copy-number Gillespie stochasticity and spatial reaction-diffusion
      gradients). Stiff multi-timescale networks should specify
      ``method="Radau"`` or ``method="BDF"``.

    References:
      C. M. Guldberg & P. Waage, *Forh. Vidensk.-Selsk. Christiania*, 35-45
      (1864); H. Bateman, *Proc. Cambridge Philos. Soc.* **15**, 423-427
      (1910); E. Hairer, S. P. Norsett, & G. Wanner, *Solving Ordinary
      Differential Equations I/II*, Springer (1993).

    Args:
      species_names: Ordered sequence of unique species identifiers.
      reactions: Sequence of elementary reaction mappings, each containing
        ``"reactants"`` (``{species: order}``), ``"products"``
        (``{species: order}``), ``"k"`` (forward rate constant ``>= 0``), and
        optional ``"k_rev"`` (reverse rate constant ``>= 0``).
      initial_conc: Mapping ``{species: c_0}`` (omitted species default to
        ``0.0``) or 1D sequence matching ``species_names``.
      t_span: Integration interval ``(t_start, t_end)`` with
        ``t_end > t_start``.
      n_points: Number of uniformly spaced evaluation timestamps (``>= 2``).
      method: ``scipy.integrate.solve_ivp`` method (``"RK45"``, ``"RK23"``,
        ``"DOP853"``, ``"Radau"``, ``"BDF"``, or ``"LSODA"``).

    Returns:
      ``KineticsODEResult`` containing ``times``, ``concentrations``, and
      ``species_profiles``.

    Raises:
      StructureError: If species, reactions, initial concentrations, ``t_span``,
        or ``method`` are invalid or integration fails.
    """
    names = tuple(str(s).strip() for s in species_names if str(s).strip())
    if not names or len(set(names)) != len(species_names):
        raise exceptions.StructureError(
            "species_names must be a non-empty sequence of unique names."
        )
    if method not in _VALID_ODE_METHODS:
        raise exceptions.StructureError(
            f"Unsupported ODE method {method!r}; expected one of "
            f"{sorted(_VALID_ODE_METHODS)}."
        )
    t0, t1 = float(t_span[0]), float(t_span[1])
    if not (math.isfinite(t0) and math.isfinite(t1) and t1 > t0):
        raise exceptions.StructureError(
            "t_span must be finite with t_end > t_start."
        )
    n_pts = int(n_points)
    if n_pts < 2:
        raise exceptions.StructureError("n_points must be >= 2.")

    nu_react, nu_prod, nu_net, k_fwd, k_rev = _compile_reaction_network(
        names, reactions
    )
    y0 = _coerce_initial_concentrations(names, initial_conc)
    has_rev = bool(np.any(k_rev > 0.0))

    def _rhs(_t: float, y_vec: np.ndarray) -> np.ndarray:
        c_pos = np.maximum(y_vec, 0.0)
        rates = k_fwd * np.prod(np.power(c_pos[None, :], nu_react), axis=1)
        if has_rev:
            rates = rates - k_rev * np.prod(
                np.power(c_pos[None, :], nu_prod), axis=1
            )
        return np.asarray(rates @ nu_net, dtype=np.float64)

    def _jac(_t: float, y_vec: np.ndarray) -> np.ndarray:
        c_pos = np.maximum(y_vec, 0.0)
        n_rxn, n_sp = nu_react.shape
        d_rate = np.zeros((n_rxn, n_sp), dtype=np.float64)
        for j_sp in range(n_sp):
            mask_f = (nu_react[:, j_sp] > 0.0) & (k_fwd > 0.0)
            if np.any(mask_f):
                exp_f = nu_react[mask_f].copy()
                mult_f = exp_f[:, j_sp].copy()
                exp_f[:, j_sp] -= 1.0
                d_rate[mask_f, j_sp] += (
                    k_fwd[mask_f]
                    * mult_f
                    * np.prod(np.power(c_pos[None, :], exp_f), axis=1)
                )
            if has_rev:
                mask_r = (nu_prod[:, j_sp] > 0.0) & (k_rev > 0.0)
                if np.any(mask_r):
                    exp_r = nu_prod[mask_r].copy()
                    mult_r = exp_r[:, j_sp].copy()
                    exp_r[:, j_sp] -= 1.0
                    d_rate[mask_r, j_sp] -= (
                        k_rev[mask_r]
                        * mult_r
                        * np.prod(np.power(c_pos[None, :], exp_r), axis=1)
                    )
        return np.asarray(nu_net.T @ d_rate, dtype=np.float64)

    t_eval = np.linspace(t0, t1, n_pts, dtype=np.float64)
    ivp_kwargs: dict[str, Any] = {
        "t_eval": t_eval,
        "method": method,
        "rtol": 1e-9,
        "atol": 1e-12,
    }
    if method in ("Radau", "BDF", "LSODA"):
        ivp_kwargs["jac"] = _jac

    sol = scipy.integrate.solve_ivp(_rhs, (t0, t1), y0, **ivp_kwargs)
    if not sol.success or sol.y.shape != (len(names), n_pts):
        raise exceptions.StructureError(
            f"Mass-action ODE integration failed ({method}): {sol.message}"
        )
    conc = np.asarray(sol.y, dtype=np.float64)
    conc = np.where((conc < 0.0) & (conc > -1e-13), 0.0, conc)
    profiles = types.MappingProxyType(
        {nm: conc[idx] for idx, nm in enumerate(names)}
    )
    prov = units.ScientificProvenance(
        algorithm="mass_action_ode_solve_ivp",
        units={"time": "user_time", "concentration": "user_conc"},
        parameters={
            "method": method,
            "t_span": (t0, t1),
            "n_points": n_pts,
            "n_species": len(names),
            "n_reactions": len(reactions),
        },
        assumptions=(
            "Well-mixed isothermal constant-volume mass-action kinetics.",
        ),
    )
    return KineticsODEResult(
        times=np.asarray(sol.t, dtype=np.float64),
        concentrations=conc,
        species_names=names,
        species_profiles=profiles,
        method=method,
        success=bool(sol.success),
        message=str(sol.message),
        n_fev=int(sol.nfev),
        provenance=prov,
    )
