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
"""Powder XRD, Rietveld, Tauc, IR/UV-Vis, 1D NMR, and XPS plots."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
import math
import pathlib

from matplotlib import axes as maxes
from matplotlib import figure as mfigure
from matplotlib import pyplot as plt
import numpy as np

from xkcd_matchem.core import exceptions
from xkcd_matchem.core import spectroscopy
from xkcd_matchem.core import structure
from xkcd_matchem.data import elements
from xkcd_matchem.io import loader
from xkcd_matchem.plots import _materials_ternary as mat_tern
from xkcd_matchem.plots import _spectroscopy_nmr as spec_nmr
from xkcd_matchem.plots import _spectroscopy_nmr_core as nmr_core
from xkcd_matchem.plots import _spectroscopy_peaks as spec_peaks
from xkcd_matchem.plots import _spectroscopy_xps as spec_xps
from xkcd_matchem.style import layout
from xkcd_matchem.style import palettes
from xkcd_matchem.style import patterns
from xkcd_matchem.style import theme


__all__ = [
    "compute_shirley_background", "expand_nmr_multiplet", "plot_nmr",
    "plot_rietveld", "plot_spectrum", "plot_tauc", "plot_xps", "plot_xrd",
]

# Re-exported public NMR & XPS plotting/calculation API.
compute_shirley_background = spec_xps.compute_shirley_background
expand_nmr_multiplet = nmr_core.expand_nmr_multiplet
plot_nmr = spec_nmr.plot_nmr
plot_xps = spec_xps.plot_xps

# Backwards-compatible internal symbol re-exports.
_NMR_WORD_MAP = nmr_core.NMR_WORD_MAP
_NMR_CHAR_NEIGHBORS = nmr_core.NMR_CHAR_NEIGHBORS

_resolve_stick_scale = spec_peaks.resolve_stick_scale
_peak_label_offset = spec_peaks.peak_label_offset
_annotate_spectrum_peaks = spec_peaks.annotate_spectrum_peaks

_format_nucleus_symbol = nmr_core.format_nucleus_symbol
_parse_multiplicity_stages = nmr_core.parse_multiplicity_stages
_parse_resonance_entry = nmr_core.parse_resonance_entry
_coerce_nmr_resonances = nmr_core.coerce_nmr_resonances
_cumulative_trapezoid = nmr_core.cumulative_trapezoid
_spectrum_to_nmr_bundle = nmr_core.spectrum_to_nmr_bundle
_prepare_nmr_data = nmr_core.prepare_nmr_data

_draw_straight_seg = spec_nmr.draw_straight_seg
_draw_nmr_splitting_tree = spec_nmr.draw_nmr_splitting_tree
_draw_nmr_integrals = spec_nmr.draw_nmr_integrals
_render_nmr_axes = spec_nmr.render_nmr_axes

_compute_xps_background = spec_xps.compute_xps_background
_resolve_comp_dict_center_amp = spec_xps.resolve_comp_dict_center_amp
_evaluate_one_xps_component = spec_xps.evaluate_one_xps_component
_annotate_xps_components = spec_xps.annotate_xps_components
_prepare_xps_arrays = spec_xps.prepare_xps_arrays
_draw_xps_traces = spec_xps.draw_xps_traces


def plot_spectrum(
    spectrum: spectroscopy.Spectrum,
    ax: maxes.Axes | None = None,
    invert_x: bool | None = None,
    show_sticks: bool = True,
    annotate_peaks: int = 5,
    color: str | None = None,
    fill_under: bool = True,
    shade: str | None = None,
    background_grid: str | None = None,
    palette: str | Sequence[str] = "okabe_ito",
    preset: str | theme.ThemePreset = "classic",
    title: str | None = None,
) -> maxes.Axes:
    """Plots a broadened 1D spectrum (IR, Raman, UV-Vis, NMR, or XVG curve)."""
    series = palettes.get_palette(palette)
    ink_col = theme.get_preset(preset).ink_color
    bg_col = theme.get_preset(preset).axes_facecolor
    line_col = color or mat_tern.theme_series_color(
        series[5 % len(series)], bg_col, ink_col
    )
    stick_col = mat_tern.theme_series_color(
        series[6 % len(series)], bg_col, ink_col
    )
    sw = theme.stroke_weights(preset)
    should_invert = (
        spectrum.kind.lower() in ("ir", "nmr") if invert_x is None else invert_x
    )
    scale = spec_peaks.resolve_stick_scale(spectrum)
    x_arr, y_arr = np.asarray(spectrum.x, float), np.asarray(spectrum.y, float)
    with theme.xkcd_style(preset=preset):
        if ax is None:
            _, ax = plt.subplots(figsize=(6.4, 4.0))
        else:
            theme.style_existing_axes(ax, preset=preset)
        if background_grid:
            patterns.apply_background_grid(ax, style=background_grid)
        if x_arr.size and y_arr.size:
            ax.plot(x_arr, y_arr, color=line_col, lw=sw.primary, zorder=3.5)
        if fill_under:
            patterns.shade_between(
                ax, x_arr, 0.0, y_arr, color=line_col, shade=shade,
                alpha=0.22 if shade else 0.18,
            )
        top_y = float(np.max(y_arr)) if y_arr.size else 1.0
        if show_sticks and spectrum.peaks:
            for pk in spectrum.peaks:
                pk_y = pk.intensity * scale
                top_y = max(top_y, pk_y)
                ax.vlines(
                    pk.position, 0.0, pk_y, color=stick_col,
                    lw=sw.guide + 0.10, alpha=0.72, zorder=2.2,
                )
        ann_top = spec_peaks.annotate_spectrum_peaks(
            ax, spectrum.peaks, x_arr, y_arr, scale, annotate_peaks,
            (ink_col, bg_col, should_invert), leader_lw=sw.leader,
        )
        top_y = max(top_y, ann_top)
        y_low = min(0.0, float(np.min(y_arr)) if y_arr.size else 0.0)
        ax.set_ylim(y_low, max(top_y * 1.15, y_low + 1.0))
        ax.set_xlabel(spectrum.x_label)
        ax.set_ylabel(spectrum.y_label)
        if should_invert:
            ax.invert_xaxis()
        theme.apply_xkcd_spines(ax, preset=preset)
        if title:
            ax.set_title(title, color=ink_col)
    return ax


def plot_xrd(
    source: spectroscopy.Spectrum | structure.AtomsData | str | pathlib.Path,
    ax: maxes.Axes | None = None,
    wavelength: float = elements.CODATA2022.cu_kalpha1_angstrom,
    two_theta_range: tuple[float, float] = (10.0, 90.0),
    fwhm: float = 0.4,
    label_peaks: int = 5,
    color: str | None = None,
    shade: str | None = None,
    background_grid: str | None = None,
    palette: str | Sequence[str] = "okabe_ito",
    preset: str | theme.ThemePreset = "classic",
    title: str | None = None,
) -> maxes.Axes:
    """Computes (when given a crystal) and plots an xkcd-style powder XRD."""
    if isinstance(source, spectroscopy.Spectrum):
        spec = source
    else:
        atoms = (
            source
            if isinstance(source, structure.AtomsData)
            else loader.load(source)
        )
        if not isinstance(atoms, structure.AtomsData):
            raise TypeError("Expected AtomsData or Spectrum for plot_xrd.")
        spec = spectroscopy.compute_xrd(
            atoms,
            wavelength=wavelength,
            two_theta_range=two_theta_range,
            fwhm=fwhm,
        )
    series = palettes.get_palette(palette)
    preset_obj = theme.get_preset(preset)
    line_col = (
        mat_tern.theme_series_color(
            series[5 % len(series)],
            preset_obj.axes_facecolor,
            preset_obj.ink_color,
        )
        if color is None
        else color
    )
    with theme.xkcd_style(preset=preset):
        if ax is None:
            _, ax = plt.subplots(figsize=(6.8, 4.2))
        else:
            theme.style_existing_axes(ax, preset=preset)
        ax = plot_spectrum(
            spec, ax=ax, invert_x=False, show_sticks=True,
            annotate_peaks=label_peaks, color=line_col, shade=shade,
            background_grid=background_grid, palette=palette, preset=preset,
            title=title,
        )
        ax.set_xlim(two_theta_range)
        _, cur_hi = ax.get_ylim()
        ax.set_ylim(0.0, max(118.0, float(cur_hi)))
    return ax


def _normalize_bragg_ticks(
    bragg_ticks: Sequence[float] | Mapping[str, Sequence[float]] | None,
) -> list[tuple[str, np.ndarray]]:
    """Coerces single- or multi-phase Bragg reflection positions."""
    if bragg_ticks is None:
        return []
    if isinstance(bragg_ticks, Mapping):
        return [
            (str(name), np.asarray(vals, dtype=np.float64).ravel())
            for name, vals in bragg_ticks.items()
        ]
    return [("", np.asarray(bragg_ticks, dtype=np.float64).ravel())]


def _draw_rietveld_bragg_bars(
    ax_top: maxes.Axes,
    phases: Sequence[tuple[str, np.ndarray]],
    tt_bounds: tuple[float, float],
    y_min: float,
    y_span: float,
    series: Sequence[str],
    colors: tuple[str, str, str],
    sw: theme.StrokeHierarchy,
) -> float:
    """Renders multi-phase Bragg tick bars and returns lowest y bound."""
    tt_span = max(tt_bounds[1] - tt_bounds[0], 1e-6)
    low_y = y_min - 0.06 * y_span
    slots = (3, 5, 7, 1, 6, 2)
    for p_idx, (p_name, p_ticks) in enumerate(phases):
        y_row = y_min - (0.09 + 0.095 * float(p_idx)) * y_span
        th = 0.032 * y_span
        low_y = min(low_y, y_row - 2.1 * th)
        p_col = theme.ensure_wcag_color(
            series[slots[p_idx % len(slots)] % len(series)],
            colors[1],
            min_ratio=3.0,
        )
        ax_top.axhline(
            y_row, color=colors[2], linestyle=":", lw=sw.guide, alpha=0.45
        ).set_sketch_params(0.0, 0.0, 0.0)
        vis_t = p_ticks[(p_ticks >= tt_bounds[0]) & (p_ticks <= tt_bounds[1])]
        if vis_t.size:
            ax_top.vlines(
                vis_t, y_row - th, y_row + th, color=p_col, lw=sw.overlay,
                zorder=2.6,
            ).set_sketch_params(0.0, 0.0, 0.0)
        if p_name:
            gap_l = (
                (float(np.min(vis_t)) - tt_bounds[0]) if vis_t.size else tt_span
            )
            gap_r = (tt_bounds[1] - float(np.max(vis_t))) if vis_t.size else 0.0
            on_left = gap_l >= gap_r
            theme.place_halo_text(
                ax_top,
                (
                    tt_bounds[0] + 0.015 * tt_span
                    if on_left
                    else tt_bounds[1] - 0.015 * tt_span
                ),
                y_row, p_name, color=colors[0], bg_color=colors[1],
                fontsize=8.1, ha="left" if on_left else "right", pad=0.06,
                zorder=6.2,
            )
    return low_y


def _prepare_rietveld_arrays(
    two_theta: Sequence[float] | np.ndarray,
    y_obs: Sequence[float] | np.ndarray,
    y_calc: Sequence[float] | np.ndarray,
    r_wp: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Validates, sorts, and evaluates Rietveld profile and R_wp metrics."""
    tt_raw = np.asarray(two_theta, dtype=np.float64)
    obs_raw = np.asarray(y_obs, dtype=np.float64)
    calc_raw = np.asarray(y_calc, dtype=np.float64)
    if (
        tt_raw.ndim != 1
        or obs_raw.shape != tt_raw.shape
        or calc_raw.shape != tt_raw.shape
        or tt_raw.size < 2
        or not (
            np.all(np.isfinite(tt_raw))
            and np.all(np.isfinite(obs_raw))
            and np.all(np.isfinite(calc_raw))
        )
    ):
        raise exceptions.StructureError(
            "plot_rietveld requires matching finite 1D arrays (>= 2 points)."
        )
    order = np.argsort(tt_raw)
    tt, obs, calc = tt_raw[order], obs_raw[order], calc_raw[order]
    diff = obs - calc
    if r_wp is not None:
        return tt, obs, calc, diff, float(r_wp)
    weights = 1.0 / np.maximum(np.abs(obs), 1.0)
    denom = max(float(np.sum(weights * obs * obs)), 1e-12)
    r_val = 100.0 * math.sqrt(float(np.sum(weights * diff * diff)) / denom)
    return tt, obs, calc, diff, r_val


def _style_rietveld_residual(
    ax_diff: maxes.Axes,
    tt: np.ndarray,
    diff: np.ndarray,
    y_span: float,
    wavelength: float | None,
    resolved: str | theme.ThemePreset,
    colors: tuple[str, str],
    sw: theme.StrokeHierarchy,
) -> None:
    """Renders the lower Rietveld difference residual panel."""
    ax_diff.axhline(
        0.0, color=colors[0], linestyle="--", lw=sw.guide, zorder=1.8
    ).set_sketch_params(0.0, 0.0, 0.0)
    ax_diff.plot(tt, diff, color=colors[1], lw=sw.overlay, zorder=3.5)
    d_lim = max(float(np.max(np.abs(diff))), 1e-3 * y_span) * 1.28
    ax_diff.set_ylim(-d_lim, d_lim)
    ax_diff.set_xlim(float(tt[0]), float(tt[-1]))
    wl = "" if wavelength is None else f", $\\lambda$ = {wavelength:.4f} \u00c5"
    ax_diff.set_xlabel(f"$2\\theta$ (deg{wl})")
    ax_diff.set_ylabel(r"$I_{\mathrm{obs}} - I_{\mathrm{calc}}$")
    theme.apply_xkcd_spines(ax_diff, preset=resolved)


def plot_rietveld(
    two_theta: Sequence[float] | np.ndarray,
    y_obs: Sequence[float] | np.ndarray,
    y_calc: Sequence[float] | np.ndarray,
    *,
    bragg_ticks: Sequence[float] | Mapping[str, Sequence[float]] | None = None,
    r_wp: float | None = None,
    chi2: float | None = None,
    wavelength: float | None = 1.5406,
    figsize: tuple[float, float] = (8.4, 5.8),
    axes: tuple[maxes.Axes, maxes.Axes] | None = None,
    preset: str | theme.ThemePreset | None = None,
    title: str | None = None,
) -> tuple[mfigure.Figure, tuple[maxes.Axes, maxes.Axes]]:
    r"""Plots a 2-panel powder diffraction Rietveld refinement and residual.

    Displays observed diffractogram counts :math:`I_{\mathrm{obs}}(2\theta)`,
    refined calculated profile :math:`I_{\mathrm{calc}}(2\theta)` at
    ``sw.overlay``, single- or multi-phase Bragg reflection tick bars, and the
    lower difference curve :math:`\Delta I = I_{\mathrm{obs}} -
    I_{\mathrm{calc}}` around a straight :math:`\Delta I = 0` reference guide
    (Rietveld, *J. Appl. Crystallogr.* **2**, 65-71 (1969); Toby, *Powder
    Diffr.* **21**, 67-70 (2006)). When ``r_wp`` is omitted, evaluates the
    Poisson-weighted profile residual
    (:math:`w_i = 1 / \max(|I_{\mathrm{obs},i}|, 1)`):

    .. math::

        R_{\mathrm{wp}} = 100\% \times \sqrt{
        \frac{\sum_i w_i (I_{\mathrm{obs},i} - I_{\mathrm{calc},i})^2}
        {\sum_i w_i I_{\mathrm{obs},i}^2}}, \qquad
        \chi^2 = \left(\frac{R_{\mathrm{wp}}}{R_{\mathrm{exp}}}\right)^2.

    Assumptions & Validity:
      Assumes ``two_theta`` is in degrees :math:`2\theta` and ``y_obs`` /
      ``y_calc`` share identical intensity scaling (raw counts or normalized).
      Auto-computed :math:`R_{\mathrm{wp}}` assumes Poisson counting variance
      and should be overridden with explicit refinement ``r_wp`` / ``chi2``
      when background-subtracted or renormalized intensities are supplied.

    Args:
      two_theta: 1D diffraction angle array in degrees :math:`2\theta`.
      y_obs: 1D observed intensity array matching ``two_theta``.
      y_calc: 1D calculated Rietveld profile matching ``two_theta``.
      bragg_ticks: Optional sequence of Bragg :math:`2\theta` positions or
        ``{phase_name: [two_theta, ...]}`` mapping for multi-phase bars.
      r_wp: Optional weighted-profile R-factor in percent (``%``).
      chi2: Optional reduced goodness-of-fit :math:`\chi^2`.
      wavelength: Optional X-ray/neutron wavelength in Angstrom (default Cu
        :math:`\mathrm{K\alpha_1} = 1.5406` A).
      figsize: Figure dimensions ``(width, height)`` in inches.
      axes: Optional ``(ax_profile, ax_residual)`` pair for sub-GridSpec panels.
      preset: Optional theme preset name or ``ThemePreset``.
      title: Optional plot heading.

    Returns:
      Tuple ``(fig, (ax_profile, ax_residual))``.
    """
    tt, obs, calc, diff, r_wp_val = _prepare_rietveld_arrays(
        two_theta, y_obs, y_calc, r_wp
    )
    resolved = theme.get_preset(preset)
    ink_col, bg_col = resolved.ink_color, resolved.axes_facecolor
    sw, series = theme.stroke_weights(resolved), palettes.get_palette(
        "okabe_ito"
    )

    with theme.xkcd_style(preset=resolved):
        if axes is None:
            fig, (ax_top, ax_diff) = plt.subplots(
                2, 1, figsize=figsize, sharex=True,
                gridspec_kw={"height_ratios": [3.2, 1.1], "hspace": 0.08},
            )
            fig.subplots_adjust(bottom=0.14, left=0.13)
        else:
            ax_top, ax_diff = axes
            fig = ax_top.get_figure()  # type: ignore[assignment]
        theme.style_existing_axes(ax_top, preset=resolved)
        theme.style_existing_axes(ax_diff, preset=resolved)
        ax_top.scatter(
            tt[:: max(1, int(tt.size) // 180)],
            obs[:: max(1, int(tt.size) // 180)],
            s=20.0, facecolor=bg_col, edgecolor=ink_col, linewidth=1.0,
            alpha=0.84, label=r"$I_{\mathrm{obs}}$", zorder=3.8,
        )
        ax_top.plot(
            tt, calc,
            color=mat_tern.theme_series_color("#D55E00", bg_col, ink_col),
            lw=sw.overlay, label=r"$I_{\mathrm{calc}}$", zorder=4.1,
        )
        y_max = max(1.0, float(np.max(obs)), float(np.max(calc)))
        y_span = max(
            y_max - min(0.0, float(np.min(obs)), float(np.min(calc))), 1.0
        )
        ax_top.set_ylim(
            _draw_rietveld_bragg_bars(
                ax_top, _normalize_bragg_ticks(bragg_ticks),
                (float(tt[0]), float(tt[-1])),
                min(0.0, float(np.min(obs)), float(np.min(calc))), y_span,
                series, (ink_col, bg_col, theme.guide_color(resolved)), sw,
            ),
            y_max + 0.25 * y_span,
        )
        s_txt = ax_top.text(
            0.97, 0.95,
            f"R_wp = {r_wp_val:.2f}%"
            + ("" if chi2 is None else f"\n$\\chi^2$ = {float(chi2):.2f}"),
            transform=ax_top.transAxes, ha="right", va="top", fontsize=8.8,
            color=ink_col, zorder=6.8,
            bbox={
                "boxstyle": "round,pad=0.24", "facecolor": bg_col,
                "edgecolor": theme.guide_color(resolved),
                "linewidth": sw.guide, "alpha": 0.92,
            },
        )
        if s_txt.get_bbox_patch() is not None:
            s_txt.get_bbox_patch().set_sketch_params(0.0, 0.0, 0.0)  # type: ignore[union-attr]
        if min(float(np.min(obs)), float(np.min(calc))) >= 0.0:
            ax_top.set_yticks(
                [v for v in ax_top.get_yticks() if 0.0 <= v <= y_max * 1.25]
            )
        ax_top.set_ylabel("Intensity (counts)")
        theme.style_legend(
            ax_top, ink_col, bg_col, loc="upper left", frameon=True,
            fontsize=8.4,
        )
        ax_top.tick_params(labelbottom=False)
        theme.apply_xkcd_spines(ax_top, preset=resolved)
        if title:
            ax_top.set_title(title, color=ink_col)
        _style_rietveld_residual(
            ax_diff, tt, diff, y_span, wavelength, resolved,
            (
                theme.guide_color(resolved),
                mat_tern.theme_series_color(series[5], bg_col, ink_col),
            ),
            sw,
        )
        layout.avoid_text_overlaps(ax_top, clamp_to_axes=True)
    return fig, (ax_top, ax_diff)


def plot_tauc(
    photon_energy_ev: Sequence[float] | np.ndarray,
    absorption: Sequence[float] | np.ndarray,
    *,
    transition: str = "direct",
    fit_window: tuple[float, float] | None = None,
    ax: maxes.Axes | None = None,
    preset: str | theme.ThemePreset | None = None,
    title: str | None = None,
) -> tuple[mfigure.Figure, maxes.Axes]:
    r"""Plots a Tauc optical-absorption onset and extrapolates :math:`E_g`.

    Transforms optical absorption spectra :math:`\alpha(h\nu)` according to the
    Tauc-Davis-Mott parabolic-band relation (Tauc, Grigorovici & Vancu, *Phys.
    Status Solidi* **15**, 627-637 (1966); Davis & Mott, *Philos. Mag.* **22**,
    903-922 (1970); Makula, Pacia & Macyk, *J. Phys. Chem. Lett.* **9**,
    6814-6817 (2018)):

    .. math::

        (\alpha h\nu)^n = A\,\left(h\nu - E_g^{\mathrm{opt}}\right),

    with exponent :math:`n = 2` (``"direct"`` allowed), :math:`n = 1/2`
    (``"indirect"`` allowed), :math:`n = 2/3` (``"direct_forbidden"``), or
    :math:`n = 1/3` (``"indirect_forbidden"``). Fits the maximum-slope linear
    absorption edge (or explicit ``fit_window``) by ordinary least squares,
    extrapolates a straight ``sw.overlay`` tangent to :math:`(\alpha h\nu)^n =
    0`, and propagates centered OLS variance to the intercept uncertainty
    :math:`\sigma_{E_g} = (s / |m|)\sqrt{1/k + (\bar{x} - E_g)^2 / S_{xx}}`.

    Assumptions & Validity:
      Assumes 3D parabolic band edges without strong excitonic peaks, sub-gap
      defect/Urbach baselines dominating the edge, or uncorrected diffuse
      reflectance (apply Kubelka-Munk :math:`F(R_\infty)` prior to calling).

    Args:
      photon_energy_ev: 1D photon energy array :math:`h\nu` in eV (``> 0``).
      absorption: 1D absorption coefficient :math:`\alpha` (or :math:`F(R)`).
      transition: ``"direct"`` (:math:`n=2`), ``"indirect"`` (:math:`n=1/2`),
        ``"direct_forbidden"`` (:math:`n=2/3`), or ``"indirect_forbidden"``
        (:math:`n=1/3`).
      fit_window: Optional ``(e_min, e_max)`` window in eV for linear OLS fit.
      ax: Optional target Matplotlib ``Axes``.
      preset: Optional theme preset name or ``ThemePreset``.
      title: Optional plot heading.

    Returns:
      Tuple ``(fig, ax)`` containing the Tauc plot and optical gap annotation.
    """
    res = spec_peaks.fit_tauc_onset(
        photon_energy_ev, absorption, transition, fit_window
    )
    resolved = theme.get_preset(preset)
    ink_col, bg_col = resolved.ink_color, resolved.axes_facecolor
    sw = theme.stroke_weights(resolved)
    fit_col = mat_tern.theme_series_color("#D55E00", bg_col, ink_col)

    with theme.xkcd_style(preset=resolved):
        if ax is None:
            fig, ax = plt.subplots(figsize=(6.4, 4.4))
            fig.subplots_adjust(bottom=0.17, left=0.14)
        else:
            if not isinstance(ax.get_figure(), mfigure.Figure):
                raise exceptions.StyleError(
                    "Target Axes must belong to a Matplotlib Figure."
                )
            fig = ax.get_figure()  # type: ignore[assignment]
        theme.style_existing_axes(ax, preset=resolved)

        ax.axhline(
            0.0, color=theme.guide_color(resolved), linestyle=":", lw=sw.guide,
            zorder=1.8,
        ).set_sketch_params(0.0, 0.0, 0.0)
        ax.plot(
            res.hv, res.y_tauc,
            color=mat_tern.theme_series_color("#0072B2", bg_col, ink_col),
            lw=sw.primary, label="Tauc Spectrum", zorder=3.5,
        )
        x_end = res.fit_bounds[1]
        y_end = res.slope * x_end + res.intercept
        ax.plot(
            [res.eg_ev, x_end], [0.0, y_end], color=fit_col, linestyle="--",
            lw=sw.overlay, label="Linear Onset Fit", zorder=4.0,
        )[0].set_sketch_params(0.0, 0.0, 0.0)
        ax.scatter(
            [res.eg_ev], [0.0], s=46.0, facecolor=fit_col, edgecolor=ink_col,
            linewidth=1.15, zorder=5.0,
        )
        y_max = max(float(np.max(res.y_tauc)), y_end, 1e-6)
        x_lo = min(float(res.hv[0]), res.eg_ev - 0.1)
        x_hi = max(float(res.hv[-1]), x_end)
        x_span = max(x_hi - x_lo, 1e-3)
        x_txt = (
            max(x_lo + 0.08 * x_span, res.eg_ev - 0.18 * x_span)
            if (res.eg_ev - x_lo) >= 0.25 * x_span
            else min(x_hi - 0.08 * x_span, res.eg_ev + 0.18 * x_span)
        )
        ann = ax.annotate(
            f"$E_g^{{\\mathrm{{opt}}}}$ = {res.eg_ev:.2f} \u00b1 "
            f"{res.eg_err_ev:.2f} eV",
            xy=(res.eg_ev, 0.0), xytext=(x_txt, 0.42 * y_max), ha="center",
            va="center", fontsize=9.2, color=ink_col, zorder=6.5,
            bbox=theme.label_halo_bbox(bg_col, pad=0.14, alpha=0.92),
            arrowprops={"arrowstyle": "->", "color": ink_col, "lw": sw.leader},
        )
        if ann.get_bbox_patch() is not None:
            ann.get_bbox_patch().set_sketch_params(0.0, 0.0, 0.0)  # type: ignore[union-attr]

        ax.set_xlim(x_lo - 0.03 * x_span, x_hi + 0.04 * x_span)
        ax.set_ylim(-0.07 * y_max, 1.18 * y_max)
        ax.set_xlabel(r"Photon Energy $h\nu$ (eV)")
        ax.set_ylabel(res.y_label)
        theme.style_legend(
            ax, ink_col, bg_col, loc="upper left", frameon=True, fontsize=8.4
        )
        theme.apply_xkcd_spines(ax, preset=resolved)
        if title:
            ax.set_title(title, color=ink_col)
        layout.avoid_text_overlaps(ax, clamp_to_axes=True)
    return fig, ax
