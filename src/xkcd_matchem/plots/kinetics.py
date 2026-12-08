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
"""Chemical kinetics plots: Arrhenius, Eyring TST, and mass-action ODEs."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
import importlib
import math
from typing import Any

from matplotlib import axes as maxes
from matplotlib import figure as mfigure
from matplotlib import pyplot as plt
import numpy as np
from scipy import stats
import scipy.integrate as sp_integrate

from xkcd_matchem.core import exceptions
from xkcd_matchem.data import elements
from xkcd_matchem.style import layout
from xkcd_matchem.style import palettes
from xkcd_matchem.style import theme


__all__ = [
    "plot_arrhenius",
    "plot_eyring",
    "plot_kinetics_ode",
]


def _unsketch_legend(ax: maxes.Axes) -> None:
    """Disables sketch wobble on an Axes legend frame if present."""
    leg = ax.get_legend()
    if leg is not None:
        frame = leg.get_frame()
        if frame is not None:
            frame.set_sketch_params(0.0, 0.0, 0.0)


def _validate_temp_rate_arrays(
    temperatures_k: Sequence[float] | np.ndarray,
    rate_constants: Sequence[float] | np.ndarray,
    confidence: float,
    context: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Validates positive 1D temperature (K) and rate-constant arrays."""
    temps = np.asarray(temperatures_k, dtype=np.float64)
    rates = np.asarray(rate_constants, dtype=np.float64)
    if (
        temps.ndim != 1
        or rates.ndim != 1
        or temps.shape != rates.shape
        or temps.size < 2
    ):
        raise exceptions.StructureError(
            f"{context} requires matching 1D arrays with at least 2 points."
        )
    if not (np.all(np.isfinite(temps)) and np.all(np.isfinite(rates))):
        raise exceptions.StructureError(
            f"{context} inputs contain NaN or infinite values."
        )
    if np.any(temps <= 0.0) or np.any(rates <= 0.0):
        raise exceptions.StructureError(
            f"{context} requires strictly positive temperatures and rates."
        )
    if float(np.ptp(temps)) <= 1e-12:
        raise exceptions.StructureError(
            f"{context} requires at least 2 distinct temperatures."
        )
    if (
        isinstance(confidence, bool)
        or not math.isfinite(confidence)
        or not (0.0 < confidence < 1.0)
    ):
        raise exceptions.StructureError(
            "confidence must lie strictly within (0.0, 1.0)."
        )
    return temps, rates


def _ols_student_t_band(
    xs: np.ndarray,
    ys: np.ndarray,
    confidence: float,
    n_grid: int = 120,
) -> tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes OLS ``(slope, intercept, R^2, x_grid, y_fit, ci_lo, ci_hi)``."""
    x_mean = float(np.mean(xs))
    y_mean = float(np.mean(ys))
    dx = xs - x_mean
    dy = ys - y_mean
    s_xx = float(np.sum(dx * dx))
    if s_xx <= 1e-18:
        raise exceptions.StructureError("Predictor array has zero variance.")
    slope = float(np.sum(dx * dy)) / s_xx
    intercept = y_mean - slope * x_mean
    y_pred = slope * xs + intercept
    ss_res = float(np.sum((ys - y_pred) ** 2))
    ss_tot = float(np.sum(dy * dy))
    r_sq = 1.0 if ss_tot <= 1e-18 else 1.0 - ss_res / ss_tot

    x_grid = np.linspace(float(np.min(xs)), float(np.max(xs)), n_grid)
    y_fit = slope * x_grid + intercept
    if xs.size >= 3:
        dof = xs.size - 2
        s_err = math.sqrt(max(ss_res / float(dof), 0.0))
        t_crit = float(stats.t.ppf(0.5 + 0.5 * confidence, df=dof))
        se_line = s_err * np.sqrt(
            1.0 / float(xs.size) + ((x_grid - x_mean) ** 2) / s_xx
        )
        ci_low = y_fit - t_crit * se_line
        ci_high = y_fit + t_crit * se_line
    else:
        ci_low = y_fit.copy()
        ci_high = y_fit.copy()
    return slope, intercept, r_sq, x_grid, y_fit, ci_low, ci_high


def _normalize_inv_t_1000_grid(
    raw_grid: np.ndarray,
    temps_k: np.ndarray,
) -> np.ndarray:
    """Normalizes ``1/T`` or ``1000/T`` grids from core into ``1000/T``."""
    grid = np.asarray(raw_grid, dtype=np.float64)
    mean_1 = float(np.mean(1.0 / temps_k))
    mean_1000 = 1000.0 * mean_1
    g_mean = float(np.mean(grid))
    if abs(g_mean - mean_1) < abs(g_mean - mean_1000):
        return np.asarray(1000.0 * grid, dtype=np.float64)
    return grid


def _resolve_arrhenius_fit(
    temps_k: np.ndarray,
    rates: np.ndarray,
    confidence: float,
) -> tuple[
    float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Resolves ``(ea_ev, ln_a, r2, x_1000_t, ln_k_fit, ci_lo, ci_hi)``."""
    try:
        kin_mod = importlib.import_module("xkcd_matchem.core.kinetics")
    except ImportError:
        kin_mod = None
    if kin_mod is not None and hasattr(kin_mod, "fit_arrhenius"):
        res = kin_mod.fit_arrhenius(temps_k, rates, confidence=confidence)
        x_grid = _normalize_inv_t_1000_grid(
            np.asarray(res.inv_t_grid, dtype=np.float64), temps_k
        )
        y_fit = np.asarray(
            getattr(res, "ln_k_fit", getattr(res, "y_fit", None)),
            dtype=np.float64,
        )
        ci_lo = np.asarray(res.ci_low, dtype=np.float64)
        ci_hi = np.asarray(res.ci_high, dtype=np.float64)
        return (
            float(res.ea_ev),
            float(res.ln_a),
            float(res.r_squared),
            x_grid,
            y_fit,
            ci_lo,
            ci_hi,
        )

    inv_t_1000 = 1000.0 / temps_k
    ln_k = np.log(rates)
    slope, intercept, r_sq, x_grid, y_fit, ci_lo, ci_hi = _ols_student_t_band(
        inv_t_1000, ln_k, confidence
    )
    ea_ev = -1000.0 * slope * elements.CODATA2022.boltzmann_ev_k
    return ea_ev, intercept, r_sq, x_grid, y_fit, ci_lo, ci_hi


def _resolve_eyring_fit(
    temps_k: np.ndarray,
    rates: np.ndarray,
    confidence: float,
    transmission_coeff: float,
    ref_temp_k: float,
) -> tuple[
    float, float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Resolves ``(dH_kJ, dS_J_K, dG_ref_kJ, r2, x_1000_t, y_fit, lo, hi)``."""
    try:
        kin_mod = importlib.import_module("xkcd_matchem.core.kinetics")
    except ImportError:
        kin_mod = None
    if kin_mod is not None and hasattr(kin_mod, "fit_eyring"):
        res = kin_mod.fit_eyring(
            temps_k,
            rates,
            transmission_coeff=transmission_coeff,
            ref_temp_k=ref_temp_k,
            confidence=confidence,
        )
        raw_g = getattr(res, "inv_t_grid", None)
        raw_y = getattr(
            res,
            "ln_k_over_t_fit",
            getattr(res, "y_fit", getattr(res, "ln_kt_fit", None)),
        )
        if raw_g is not None and raw_y is not None:
            x_grid = _normalize_inv_t_1000_grid(
                np.asarray(raw_g, dtype=np.float64), temps_k
            )
            return (
                float(res.delta_h_kj_mol),
                float(res.delta_s_j_mol_k),
                float(res.delta_g_ref_kj_mol),
                float(res.r_squared),
                x_grid,
                np.asarray(raw_y, dtype=np.float64),
                np.asarray(res.ci_low, dtype=np.float64),
                np.asarray(res.ci_high, dtype=np.float64),
            )

    inv_t_1000 = 1000.0 / temps_k
    ln_k_over_t = np.log(rates / temps_k)
    slope, intercept, r_sq, x_grid, y_fit, ci_lo, ci_hi = _ols_student_t_band(
        inv_t_1000, ln_k_over_t, confidence
    )
    kb_ev = elements.CODATA2022.boltzmann_ev_k
    h_ev_s = elements.CODATA2022.thz_to_mev * 1e-15
    r_gas = kb_ev * elements.CODATA2022.ev_to_kj_mol * 1000.0
    dh_ev = -1000.0 * slope * kb_ev
    dh_kj = dh_ev * elements.CODATA2022.ev_to_kj_mol
    ln_prefac = math.log(transmission_coeff * kb_ev / h_ev_s)
    ds_j_mol_k = r_gas * (intercept - ln_prefac)
    dg_ref_kj = dh_kj - ref_temp_k * (ds_j_mol_k / 1000.0)
    return dh_kj, ds_j_mol_k, dg_ref_kj, r_sq, x_grid, y_fit, ci_lo, ci_hi


def _format_arrhenius_ea(ea_ev: float, energy_unit: str) -> tuple[float, str]:
    """Converts ``ea_ev`` into ``eV``, ``kJ/mol``, or ``kcal/mol``."""
    key = energy_unit.strip().lower()
    if key == "ev":
        return ea_ev, "eV"
    if key == "kj/mol":
        return ea_ev * elements.CODATA2022.ev_to_kj_mol, "kJ/mol"
    if key == "kcal/mol":
        return ea_ev * elements.CODATA2022.ev_to_kcal_mol, "kcal/mol"
    raise exceptions.StructureError(
        f"Unsupported energy_unit {energy_unit!r}; expected 'eV', 'kJ/mol', "
        "or 'kcal/mol'."
    )


def _render_linear_kinetics_axes(
    ax: maxes.Axes,
    scatter_xy: tuple[np.ndarray, np.ndarray],
    band_xy: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    labels_cfg: tuple[str, str, str, str, str | None],
    colors_pair: tuple[int, int],
    confidence: float,
    eff_preset: str | theme.ThemePreset,
    palette: str | Sequence[str],
) -> tuple[mfigure.Figure, maxes.Axes]:
    """Renders shared Student-t CI ribbon, OLS line, scatter, and badge."""
    xs_pt, ys_pt = scatter_xy
    preset_obj = theme.get_preset(eff_preset)
    sw = theme.stroke_weights(eff_preset)
    series = palettes.get_palette(palette)
    pt_col = theme.theme_series_color(
        series[colors_pair[0] % len(series)],
        preset_obj.axes_facecolor,
        preset_obj.ink_color,
    )
    fit_col = theme.theme_series_color(
        series[colors_pair[1] % len(series)],
        preset_obj.axes_facecolor,
        preset_obj.ink_color,
    )
    fig_raw = ax.get_figure()
    if not isinstance(fig_raw, mfigure.Figure):
        raise exceptions.StructureError("Target Axes must belong to a Figure.")

    if xs_pt.size >= 3:
        ord_g = np.argsort(band_xy[0])
        ax.fill_between(
            band_xy[0][ord_g],
            band_xy[2][ord_g],
            band_xy[3][ord_g],
            color=fit_col,
            alpha=0.18,
            zorder=1.8,
            label=f"{int(round(confidence * 100.0))}% Student-$t$ CI",
        )
    ax.plot(
        band_xy[0],
        band_xy[1],
        color=fit_col,
        linestyle="--",
        lw=sw.overlay,
        zorder=3.0,
        label=labels_cfg[1],
    )
    ax.scatter(
        xs_pt,
        ys_pt,
        s=58.0,
        facecolor=pt_col,
        edgecolor=preset_obj.ink_color,
        linewidth=1.25,
        zorder=4.5,
        label="Rate Data",
    )
    box = ax.text(
        0.96,
        0.95,
        labels_cfg[2],
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.6,
        color=preset_obj.ink_color,
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": preset_obj.axes_facecolor,
            "edgecolor": theme.guide_color(eff_preset),
            "linewidth": 1.05,
        },
        zorder=6.2,
    )
    if box.get_bbox_patch() is not None:
        box.get_bbox_patch().set_sketch_params(0.0, 0.0, 0.0)  # type: ignore[union-attr]

    x_span = max(float(np.ptp(xs_pt)), 0.1)
    all_y = np.concatenate([ys_pt, band_xy[2], band_xy[3]])
    y_span = max(float(np.ptp(all_y)), 0.5)
    top_pad = 0.26 if labels_cfg[3] == "eyring" else 0.22
    ax.set_xlim(
        float(np.min(xs_pt)) - 0.07 * x_span,
        float(np.max(xs_pt)) + 0.09 * x_span,
    )
    ax.set_ylim(
        float(np.min(all_y)) - 0.12 * y_span,
        float(np.max(all_y)) + top_pad * y_span,
    )
    ax.set_xlabel("$1000 / T$ ($\\mathrm{K}^{-1}$)")
    ax.set_ylabel(labels_cfg[0])
    ax.legend(loc="lower left", frameon=True, fontsize=8.4)
    theme.apply_xkcd_spines(ax, preset=eff_preset)
    _unsketch_legend(ax)
    if labels_cfg[4]:
        ax.set_title(labels_cfg[4], color=preset_obj.ink_color)
    layout.avoid_text_overlaps(ax, clamp_to_axes=True)
    return fig_raw, ax


def plot_arrhenius(
    temperatures_k: Sequence[float] | np.ndarray,
    rate_constants: Sequence[float] | np.ndarray,
    *,
    confidence: float = 0.95,
    energy_unit: str = "eV",
    ax: maxes.Axes | None = None,
    preset: str | theme.ThemePreset | None = None,
    palette: str | Sequence[str] = "okabe_ito",
    title: str | None = None,
) -> tuple[mfigure.Figure, maxes.Axes]:
    """Plots ``ln k`` vs ``1000 / T`` with OLS Arrhenius fit & Student-t CI.

    Fits the linearized Arrhenius rate relation::

        ln k(T) = ln A - (E_a / (1000 * R)) * (1000 / T)

    via ordinary least squares using CODATA 2022 Boltzmann/gas constants and
    overlays the exact two-sided Student-``t`` confidence ribbon (with
    ``df = N - 2`` degrees of freedom) strictly behind the experimental rate
    markers.

    Assumptions & Validity:
      - Assumes temperature-independent activation barrier ``E_a`` and
        pre-exponential factor ``A`` over the measured temperature window.
      - Homoscedastic Gaussian residuals in ``ln k`` are assumed for the
        Student-``t`` regression confidence band (requires ``N >= 3`` for CI).

    Reference:
      Arrhenius, S. (1889). *Z. Phys. Chem.* **4**, 226-248.

    Args:
      temperatures_k: 1D sequence/array of temperatures in Kelvin (``> 0``).
      rate_constants: 1D sequence/array of rate constants ``k`` (``> 0``).
      confidence: Confidence level in ``(0, 1)`` for the Student-``t`` ribbon.
      energy_unit: Reported ``E_a`` unit: ``"eV"``, ``"kJ/mol"``, or
        ``"kcal/mol"``.
      ax: Optional target Matplotlib ``Axes``.
      preset: Visual theme preset name or ``ThemePreset`` (``None`` uses
        ``"classic"``).
      palette: Series palette name or hex sequence.
      title: Optional plot heading.

    Returns:
      Tuple ``(fig, ax)`` containing the Arrhenius figure and styled ``Axes``.

    Raises:
      StructureError: If inputs have fewer than 2 points, contain non-positive
        values, or specify an invalid ``confidence`` or ``energy_unit``.
    """
    temps_k, rates = _validate_temp_rate_arrays(
        temperatures_k, rate_constants, confidence, "plot_arrhenius"
    )
    ea_ev, ln_a, r_sq, x_grid, y_fit, ci_lo, ci_hi = _resolve_arrhenius_fit(
        temps_k, rates, confidence
    )
    ea_disp, unit_lbl = _format_arrhenius_ea(ea_ev, energy_unit)
    summary = (
        f"$E_a$ = {ea_disp:.3f} {unit_lbl}\n"
        f"$\\ln A$ = {ln_a:.2f}\n"
        f"$R^2$ = {r_sq:.4f}"
    )
    eff_preset: str | theme.ThemePreset = (
        "classic" if preset is None else preset
    )
    with theme.xkcd_style(preset=eff_preset):
        if ax is None:
            _, ax = plt.subplots(figsize=(6.1, 4.4))
        else:
            theme.style_existing_axes(ax, preset=eff_preset)
        return _render_linear_kinetics_axes(
            ax,
            (1000.0 / temps_k, np.log(rates)),
            (x_grid, y_fit, ci_lo, ci_hi),
            ("$\\ln k$", "Arrhenius Fit", summary, "arrhenius", title),
            (5, 6),
            confidence,
            eff_preset,
            palette,
        )


def plot_eyring(
    temperatures_k: Sequence[float] | np.ndarray,
    rate_constants: Sequence[float] | np.ndarray,
    *,
    confidence: float = 0.95,
    transmission_coeff: float = 1.0,
    ref_temp_k: float = 298.15,
    ax: maxes.Axes | None = None,
    preset: str | theme.ThemePreset | None = None,
    palette: str | Sequence[str] = "okabe_ito",
    title: str | None = None,
) -> tuple[mfigure.Figure, maxes.Axes]:
    """Plots ``ln(k / T)`` vs ``1000 / T`` for Transition-State Theory fits.

    Evaluates the Eyring-Polanyi Transition-State Theory regression::

        ln(k / T) = ln(kappa * k_B / h) + Delta S^‡ / R
                    - (Delta H^‡ / (1000 * R)) * (1000 / T)

    extracting activation enthalpy ``Delta H^‡``, activation entropy
    ``Delta S^‡`` (relative to 1 M / ``s^-1`` standard state), and standard
    free energy of activation ``Delta G^‡(T_ref) = Delta H^‡ - T_ref Delta S^‡``
    via CODATA 2022 ``k_B`` and ``h``, with a two-sided Student-``t``
    confidence ribbon rendered behind the data markers.

    Assumptions & Validity:
      - Assumes quasi-equilibrium between reactants and the activated complex,
        classical barrier crossing (constant transmission coefficient ``kappa``
        without strong low-``T`` quantum tunneling curvature), and constant
        ``Delta H^‡`` / ``Delta S^‡`` across the sampled temperature interval.
      - ``Delta S^‡`` requires unimolecular rate constants in ``s^-1`` (or
        standard-state concentration-normalized ``k`` in ``s^-1``).

    Reference:
      Eyring, H. (1935). *J. Chem. Phys.* **3**, 107-115.

    Args:
      temperatures_k: 1D sequence/array of temperatures in Kelvin (``> 0``).
      rate_constants: 1D sequence/array of rate constants ``k`` in ``s^-1``.
      confidence: Confidence level in ``(0, 1)`` for the Student-``t`` ribbon.
      transmission_coeff: Transmission coefficient ``kappa`` (``> 0``, default
        ``1.0``).
      ref_temp_k: Reference temperature (K) for ``Delta G^‡`` evaluation
        (default ``298.15`` K).
      ax: Optional target Matplotlib ``Axes``.
      preset: Visual theme preset name or ``ThemePreset`` (``None`` uses
        ``"classic"``).
      palette: Series palette name or hex sequence.
      title: Optional plot heading.

    Returns:
      Tuple ``(fig, ax)`` containing the Eyring figure and styled ``Axes``.

    Raises:
      StructureError: If inputs are invalid, non-positive, or mismatched.
    """
    temps_k, rates = _validate_temp_rate_arrays(
        temperatures_k, rate_constants, confidence, "plot_eyring"
    )
    if (
        isinstance(transmission_coeff, bool)
        or not math.isfinite(transmission_coeff)
        or transmission_coeff <= 0.0
    ):
        raise exceptions.StructureError(
            "transmission_coeff must be finite and strictly positive."
        )
    if (
        isinstance(ref_temp_k, bool)
        or not math.isfinite(ref_temp_k)
        or ref_temp_k <= 0.0
    ):
        raise exceptions.StructureError(
            "ref_temp_k must be finite and strictly positive."
        )

    dh_kj, ds_j_k, dg_kj, r_sq, x_grid, y_fit, ci_lo, ci_hi = (
        _resolve_eyring_fit(
            temps_k,
            rates,
            confidence,
            float(transmission_coeff),
            float(ref_temp_k),
        )
    )
    t_tag = int(round(ref_temp_k))
    summary = (
        f"$\\Delta H^\\ddagger$ = {dh_kj:.2f} kJ/mol\n"
        f"$\\Delta S^\\ddagger$ = {ds_j_k:.1f} J/(mol$\\cdot$K)\n"
        f"$\\Delta G^\\ddagger$({t_tag} K) = {dg_kj:.2f} kJ/mol\n"
        f"$R^2$ = {r_sq:.4f}"
    )
    eff_preset: str | theme.ThemePreset = (
        "classic" if preset is None else preset
    )
    with theme.xkcd_style(preset=eff_preset):
        if ax is None:
            _, ax = plt.subplots(figsize=(6.2, 4.5))
        else:
            theme.style_existing_axes(ax, preset=eff_preset)
        return _render_linear_kinetics_axes(
            ax,
            (1000.0 / temps_k, np.log(rates / temps_k)),
            (x_grid, y_fit, ci_lo, ci_hi),
            ("$\\ln(k / T)$", "Eyring TST Fit", summary, "eyring", title),
            (3, 5),
            confidence,
            eff_preset,
            palette,
        )


def _coerce_initial_conc(
    names: list[str],
    initial_conc: Mapping[str, float] | Sequence[float],
) -> np.ndarray:
    """Normalizes mapping or sequence ``initial_conc`` to a 1D vector."""
    if isinstance(initial_conc, Mapping):
        c0 = np.array(
            [float(initial_conc.get(sp, 0.0)) for sp in names],
            dtype=np.float64,
        )
    else:
        c0 = np.asarray(initial_conc, dtype=np.float64)
        if c0.shape != (len(names),):
            raise exceptions.StructureError(
                f"initial_conc length {c0.shape} must match species_names "
                f"({len(names)},)."
            )
    if not np.all(np.isfinite(c0)) or np.any(c0 < 0.0):
        raise exceptions.StructureError(
            "initial_conc values must be finite and non-negative."
        )
    return c0


def _solve_kinetics_ode_fallback(
    names: list[str],
    reactions: Sequence[Mapping[str, Any]],
    c0: np.ndarray,
    t_span: tuple[float, float],
    n_points: int,
    method: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrates coupled mass-action ODEs via ``scipy.integrate.solve_ivp``."""
    idx_map = {sp: i for i, sp in enumerate(names)}
    n_sp = len(names)
    n_rxn = len(reactions)
    nu_react = np.zeros((n_rxn, n_sp), dtype=np.float64)
    nu_prod = np.zeros((n_rxn, n_sp), dtype=np.float64)
    k_fwd = np.zeros(n_rxn, dtype=np.float64)
    k_rev = np.zeros(n_rxn, dtype=np.float64)

    for r_idx, rxn in enumerate(reactions):
        reacts = rxn.get("reactants", {})
        prods = rxn.get("products", {})
        if not isinstance(reacts, Mapping) or not isinstance(prods, Mapping):
            raise exceptions.StructureError(
                "Each reaction entry requires 'reactants' and 'products' maps."
            )
        for sp, coeff in reacts.items():
            if sp not in idx_map:
                raise exceptions.StructureError(
                    f"Unknown reactant species {sp!r} not in species_names."
                )
            nu_react[r_idx, idx_map[sp]] = float(coeff)
        for sp, coeff in prods.items():
            if sp not in idx_map:
                raise exceptions.StructureError(
                    f"Unknown product species {sp!r} not in species_names."
                )
            nu_prod[r_idx, idx_map[sp]] = float(coeff)
        kf = float(rxn.get("k", rxn.get("k_fwd", 0.0)))
        kr = float(rxn.get("k_rev", 0.0))
        if (
            not (math.isfinite(kf) and math.isfinite(kr))
            or kf < 0.0
            or kr < 0.0
        ):
            raise exceptions.StructureError(
                "Reaction rate constants 'k' and 'k_rev' must be >= 0."
            )
        k_fwd[r_idx] = kf
        k_rev[r_idx] = kr

    net_stoich = (nu_prod - nu_react).T

    def _rhs(_t: float, y_vec: np.ndarray) -> np.ndarray:
        c_pos = np.maximum(y_vec, 0.0)
        rates_net = np.zeros(n_rxn, dtype=np.float64)
        for r_i in range(n_rxn):
            v_f = k_fwd[r_i]
            if v_f > 0.0:
                for s_i in range(n_sp):
                    pwr = nu_react[r_i, s_i]
                    if pwr != 0.0:
                        v_f *= float(c_pos[s_i] ** pwr)
            v_r = k_rev[r_i]
            if v_r > 0.0:
                for s_i in range(n_sp):
                    pwr = nu_prod[r_i, s_i]
                    if pwr != 0.0:
                        v_r *= float(c_pos[s_i] ** pwr)
            rates_net[r_i] = v_f - v_r
        return np.asarray(net_stoich @ rates_net, dtype=np.float64)

    t_eval = np.linspace(float(t_span[0]), float(t_span[1]), n_points)
    sol = sp_integrate.solve_ivp(
        _rhs,
        (float(t_span[0]), float(t_span[1])),
        c0,
        method=method,
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10,
    )
    if not sol.success:
        raise exceptions.StructureError(
            f"Kinetics ODE integration failed: {sol.message}"
        )
    return np.asarray(sol.t, dtype=np.float64), np.asarray(
        sol.y, dtype=np.float64
    )


def _resolve_kinetics_trajectories(
    names: list[str],
    reactions: Sequence[Mapping[str, Any]],
    initial_conc: Mapping[str, float] | Sequence[float],
    t_span: tuple[float, float],
    n_points: int,
    method: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolves ``(times, conc_matrix)`` via core solver or fallback."""
    c0 = _coerce_initial_conc(names, initial_conc)
    try:
        kin_mod = importlib.import_module("xkcd_matchem.core.kinetics")
    except ImportError:
        kin_mod = None
    if kin_mod is not None and hasattr(kin_mod, "solve_kinetics_ode"):
        res = kin_mod.solve_kinetics_ode(
            names,
            reactions,
            initial_conc,
            t_span,
            n_points=n_points,
            method=method,
        )
        t_arr = np.asarray(
            getattr(res, "times", getattr(res, "t", None)), dtype=np.float64
        )
        raw_c = getattr(res, "concentrations", getattr(res, "y", None))
        if isinstance(raw_c, Mapping):
            c_mat = np.vstack(
                [np.asarray(raw_c[sp], dtype=np.float64) for sp in names]
            )
            return t_arr, c_mat
        c_arr = np.asarray(raw_c, dtype=np.float64)
        if c_arr.shape == (len(names), t_arr.size):
            return t_arr, c_arr
        if c_arr.shape == (t_arr.size, len(names)):
            return t_arr, c_arr.T
    return _solve_kinetics_ode_fallback(
        names, reactions, c0, t_span, n_points, method
    )


def _find_prominent_intermediate(
    conc_mat: np.ndarray,
) -> tuple[int, int]:
    """Returns ``(species_idx, time_idx)`` of top interior kinetic peak."""
    c_scale = max(float(np.max(conc_mat)), 1e-12)
    best_sp, best_idx, best_prom = -1, -1, 0.0
    for s_idx in range(conc_mat.shape[0]):
        curve = conc_mat[s_idx]
        pk_i = int(np.argmax(curve))
        if 0 < pk_i < curve.size - 1:
            prom = float(curve[pk_i]) - max(float(curve[0]), float(curve[-1]))
            if prom > max(best_prom, 1e-4 * c_scale):
                best_prom, best_sp, best_idx = prom, s_idx, pk_i
    return best_sp, best_idx


def _annotate_peak_intermediate(
    ax: maxes.Axes,
    names: list[str],
    times: np.ndarray,
    conc_mat: np.ndarray,
    units_pair: tuple[str, str],
    colors_cfg: tuple[Sequence[str], str, str, float],
) -> None:
    """Finds and outward-normal labels the most prominent transient peak."""
    best_sp, best_idx = _find_prominent_intermediate(conc_mat)
    if best_sp < 0:
        return
    sp_colors, ink_col, bg_col, leader_lw = colors_cfg
    t_pk = float(times[best_idx])
    c_pk = float(conc_mat[best_sp, best_idx])
    ax.scatter(
        [t_pk],
        [c_pk],
        s=54.0,
        facecolor=sp_colors[best_sp],
        edgecolor=ink_col,
        linewidth=1.25,
        zorder=5.4,
    )
    frac_x = (t_pk - float(times[0])) / max(
        float(times[-1] - times[0]), 1e-9
    )
    dx_pt = -26 if frac_x > 0.72 else (24 if frac_x < 0.25 else 14)
    lbl = (
        f"[{names[best_sp]}]$_{{\\max}}$ = {c_pk:.2f} {units_pair[1]}\n"
        f"($t$ = {t_pk:.2f} {units_pair[0]})"
    )
    ann = ax.annotate(
        lbl,
        xy=(t_pk, c_pk),
        xytext=(dx_pt, 16),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color=ink_col,
        bbox=theme.label_halo_bbox(bg_col, pad=0.09, alpha=0.90),
        arrowprops={"arrowstyle": "->", "color": ink_col, "lw": leader_lw},
        zorder=6.4,
    )
    patch = ann.get_bbox_patch()
    if patch is not None:
        patch.set_sketch_params(0.0, 0.0, 0.0)


def plot_kinetics_ode(
    species_names: Sequence[str],
    reactions: Sequence[Mapping[str, Any]],
    initial_conc: Mapping[str, float] | Sequence[float],
    t_span: tuple[float, float],
    *,
    time_unit: str = "s",
    conc_unit: str = "M",
    annotate_max_intermediate: bool = True,
    n_points: int = 200,
    method: str = "RK45",
    ax: maxes.Axes | None = None,
    preset: str | theme.ThemePreset | None = None,
    palette: str | Sequence[str] = "okabe_ito",
    title: str | None = None,
) -> tuple[mfigure.Figure, maxes.Axes]:
    """Integrates and plots coupled mass-action chemical kinetics ODEs.

    Solves coupled elementary mass-action rate equations across ``t_span``::

        d[X_i]/dt = sum_r (nu_{i,r}^prod - nu_{i,r}^react)
                    * (k_r * prod_j [X_j]^{nu_{j,r}^react}
                       - k_{rev,r} * prod_j [X_j]^{nu_{j,r}^prod})

    via ``scipy.integrate.solve_ivp`` and plots ``[X_i](t)`` trajectories,
    automatically tagging the peak concentration of the most prominent
    transient reaction intermediate with an outward-normal haloed callout.

    Assumptions & Validity:
      - Well-mixed isothermal, constant-volume ideal mass-action kinetics.
      - Stiff multi-timescale networks (rate ratios ``> 10^6``) can pass
        ``method="Radau"`` or ``method="BDF"``.

    References:
      - Bateman, H. (1910). *Proc. Cambridge Philos. Soc.* **15**, 423-427.
      - Steinfeld, J. I., Francisco, J. S., & Hase, W. L. (1999). *Chemical
        Kinetics and Dynamics* (2nd ed.). Prentice Hall.

    Args:
      species_names: Ordered sequence of unique chemical species names.
      reactions: Sequence of elementary step mappings
        ``{"reactants": {"A": 1}, "products": {"B": 1}, "k": 0.5, "k_rev": 0}``.
      initial_conc: Mapping ``{species: c0}`` or 1D sequence matching
        ``species_names``.
      t_span: Integration time interval ``(t_start, t_end)`` with
        ``t_end > t_start``.
      time_unit: Time axis unit string (default ``"s"``).
      conc_unit: Concentration axis unit string (default ``"M"``).
      annotate_max_intermediate: Highlight and label the peak concentration of
        any transient kinetic intermediate.
      n_points: Number of output evaluation points across ``t_span``.
      method: ``scipy.integrate.solve_ivp`` solver name (default ``"RK45"``).
      ax: Optional target Matplotlib ``Axes``.
      preset: Visual theme preset name or ``ThemePreset`` (``None`` uses
        ``"classic"``).
      palette: Series palette name or hex sequence.
      title: Optional plot heading.

    Returns:
      Tuple ``(fig, ax)`` containing the concentration profile figure and
      styled ``Axes``.

    Raises:
      StructureError: If ``species_names`` or ``reactions`` is empty,
        ``t_span`` is non-increasing, or rate/concentration inputs are invalid.
    """
    names = [str(s).strip() for s in species_names if str(s).strip()]
    if len(names) == 0 or len(set(names)) != len(species_names):
        raise exceptions.StructureError(
            "species_names must be a non-empty sequence of unique names."
        )
    if not reactions:
        raise exceptions.StructureError(
            "reactions must contain at least one elementary reaction step."
        )
    t0, t1 = float(t_span[0]), float(t_span[1])
    if not (math.isfinite(t0) and math.isfinite(t1)) or t1 <= t0:
        raise exceptions.StructureError("t_span must satisfy t_end > t_start.")
    if int(n_points) < 3:
        raise exceptions.StructureError("n_points must be at least 3.")

    times, conc_mat = _resolve_kinetics_trajectories(
        names, reactions, initial_conc, (t0, t1), int(n_points), method
    )
    eff_preset: str | theme.ThemePreset = (
        "classic" if preset is None else preset
    )
    p_obj = theme.get_preset(eff_preset)
    sw = theme.stroke_weights(eff_preset)
    series = palettes.get_palette(palette)
    sp_colors = [
        theme.theme_series_color(
            series[(i + 1) % len(series)], p_obj.axes_facecolor, p_obj.ink_color
        )
        for i in range(len(names))
    ]

    with theme.xkcd_style(preset=eff_preset):
        if ax is None:
            fig, ax = plt.subplots(figsize=(6.4, 4.4))
        else:
            theme.style_existing_axes(ax, preset=eff_preset)
            fig_raw = ax.get_figure()
            if not isinstance(fig_raw, mfigure.Figure):
                raise exceptions.StructureError(
                    "Target Axes must belong to a Figure."
                )
            fig = fig_raw

        ax.axhline(
            0.0,
            color=theme.guide_color(eff_preset),
            linestyle=":",
            lw=sw.guide,
            alpha=0.70,
            zorder=1.4,
        ).set_sketch_params(0.0, 0.0, 0.0)

        for idx, sp_name in enumerate(names):
            ax.plot(
                times,
                conc_mat[idx],
                color=sp_colors[idx],
                lw=sw.primary,
                zorder=3.6 + 0.05 * idx,
                label=f"[{sp_name}]",
            )
        if annotate_max_intermediate:
            _annotate_peak_intermediate(
                ax,
                names,
                times,
                conc_mat,
                (time_unit, conc_unit),
                (sp_colors, p_obj.ink_color, p_obj.axes_facecolor, sw.leader),
            )

        c_max = max(float(np.max(conc_mat)), 1e-6)
        ax.set_xlim(t0, t1)
        ax.set_ylim(-0.03 * c_max, 1.24 * c_max)
        ax.set_xlabel(f"Time $t$ ({time_unit})")
        ax.set_ylabel(f"Concentration ({conc_unit})")
        ax.legend(loc="upper right", frameon=True, fontsize=8.5)
        theme.apply_xkcd_spines(ax, preset=eff_preset)
        _unsketch_legend(ax)
        if title:
            ax.set_title(title, color=p_obj.ink_color)
        layout.avoid_text_overlaps(ax, clamp_to_axes=True)
    return fig, ax
