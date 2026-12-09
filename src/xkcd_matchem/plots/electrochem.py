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
"""Electrochemistry and battery plots (CV, Tafel, dQ/dV, Nyquist/Bode EIS)."""

from __future__ import annotations

from collections.abc import Sequence
import importlib
import math
from typing import Any

from matplotlib import axes as maxes
from matplotlib import figure as mfigure
from matplotlib import pyplot as plt
import numpy as np
from scipy import optimize

from xkcd_matchem.core import exceptions
from xkcd_matchem.style import layout
from xkcd_matchem.style import palettes
from xkcd_matchem.style import patterns
from xkcd_matchem.style import theme


def _format_echem_label(text: str) -> str:
    """Replaces Unicode superscripts lacking xkcd glyphs with mathtext."""
    return text.replace("²", "$^2$").replace("³", "$^3$")


def _as_1d_pair(
    xs_raw: Any,
    ys_raw: Any,
    context: str,
    min_len: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Coerces and validates a matching pair of 1D float64 arrays."""
    xs = np.asarray(xs_raw, dtype=np.float64)
    ys = np.asarray(ys_raw, dtype=np.float64)
    if (
        xs.ndim != 1
        or ys.ndim != 1
        or xs.shape != ys.shape
        or xs.size < min_len
    ):
        raise exceptions.StructureError(
            f"{context} requires matching 1D arrays with >= {min_len} points."
        )
    return xs, ys


def _coerce_cv_scans(
    potential: Any,
    current: Any,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Normalizes single-trace or multi-scan CV inputs into ``(E, j)`` pairs."""
    if current is None:
        if not isinstance(potential, Sequence) or len(potential) == 0:
            raise exceptions.StructureError(
                "Cyclic voltammetry requires a non-empty (E, j) scan sequence."
            )
        scans: list[tuple[np.ndarray, np.ndarray]] = []
        for item in potential:
            if not isinstance(item, Sequence) or len(item) != 2:
                raise exceptions.StructureError(
                    "Each CV scan item must be a (potential, current) pair."
                )
            scans.append(_as_1d_pair(item[0], item[1], "CV scan", min_len=3))
        return scans

    pot_arr = np.asarray(potential, dtype=object)
    if pot_arr.ndim == 1 and pot_arr.size > 0 and np.ndim(pot_arr[0]) == 1:
        cur_seq = list(current)
        pot_seq = list(potential)
        if len(pot_seq) != len(cur_seq):
            raise exceptions.StructureError(
                "Multi-scan potential and current lists must match in length."
            )
        return [
            _as_1d_pair(p_i, c_i, "CV scan", min_len=3)
            for p_i, c_i in zip(pot_seq, cur_seq, strict=True)
        ]

    if (
        isinstance(potential, np.ndarray)
        and potential.ndim == 2
        and isinstance(current, np.ndarray)
        and current.ndim == 2
    ):
        if potential.shape != current.shape or potential.shape[0] == 0:
            raise exceptions.StructureError(
                "2D CV potential and current arrays must have matching shapes."
            )
        return [
            _as_1d_pair(potential[k], current[k], "CV scan", min_len=3)
            for k in range(potential.shape[0])
        ]

    return [_as_1d_pair(potential, current, "Cyclic voltammetry", min_len=3)]


def _detect_cv_peaks(
    pot: np.ndarray,
    cur: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Detects anodic/cathodic peak extrema and half-wave potential E_1/2."""
    idx_pa = int(np.argmax(cur))
    idx_pc = int(np.argmin(cur))
    e_pa = float(pot[idx_pa])
    j_pa = float(cur[idx_pa])
    e_pc = float(pot[idx_pc])
    j_pc = float(cur[idx_pc])
    e_half = 0.5 * (e_pa + e_pc)
    return e_pa, j_pa, e_pc, j_pc, e_half


def _draw_cv_scan_arrows(
    ax: maxes.Axes,
    pot: np.ndarray,
    cur: np.ndarray,
    color: str,
    sw: theme.StrokeHierarchy,
) -> None:
    """Places subtle forward and reverse sweep direction arrows along a CV."""
    n_pts = pot.size
    if n_pts < 8:
        return
    for frac in (0.18, 0.68):
        idx = min(max(1, int(round(frac * (n_pts - 1)))), n_pts - 2)
        if abs(float(pot[idx + 1] - pot[idx - 1])) < 1e-9:
            continue
        ax.annotate(
            "",
            xy=(float(pot[idx + 1]), float(cur[idx + 1])),
            xytext=(float(pot[idx - 1]), float(cur[idx - 1])),
            arrowprops={
                "arrowstyle": "->",
                "color": color,
                "lw": sw.leader,
            },
            zorder=4.8,
        )


def _series_color_for_theme(
    series: Sequence[str],
    index: int,
    preset_obj: theme.ThemePreset,
) -> str:
    """Resolves a series color, replacing near-black traces on dark themes."""
    col = str(series[index % len(series)])
    if (
        theme.is_dark_background(preset_obj.axes_facecolor)
        and theme.relative_luminance(col) < 0.04
    ):
        return preset_obj.ink_color
    return col


def _annotate_cv_peaks_and_ehalf(
    ax: maxes.Axes,
    peaks: tuple[float, float, float, float, float],
    flags: tuple[bool, bool],
    colors: tuple[str, str, str, str],
    sw: theme.StrokeHierarchy,
) -> None:
    """Draws straight E_1/2 guide and haloed ink peak/separation callouts."""
    e_pa, j_pa, e_pc, j_pc, e_half = peaks
    annotate_peaks, show_e_half = flags
    trace_col, ink_col, bg_col, guide_col = colors

    if show_e_half:
        eh_line = ax.axvline(
            e_half,
            color=guide_col,
            linestyle="--",
            lw=sw.guide,
            alpha=0.80,
            zorder=2.0,
        )
        eh_line.set_sketch_params(0.0, 0.0, 0.0)
        theme.place_halo_text(
            ax,
            e_half,
            0.5 * (j_pa + j_pc),
            f"$E_{{1/2}}$ = {e_half:.3f} V",
            color=ink_col,
            bg_color=bg_col,
            fontsize=8.6,
            pad=0.10,
            alpha=0.90,
            zorder=6.5,
        )

    if not annotate_peaks:
        return

    ax.scatter(
        [e_pa, e_pc],
        [j_pa, j_pc],
        s=48.0,
        facecolor=trace_col,
        edgecolor=ink_col,
        linewidth=1.25,
        zorder=5.5,
    )
    for px, py, lbl, dy_pt in (
        (e_pa, j_pa, f"$E_{{pa}}$ ({e_pa:.2f} V)", 10),
        (e_pc, j_pc, f"$E_{{pc}}$ ({e_pc:.2f} V)", -12),
    ):
        ann = ax.annotate(
            lbl,
            xy=(px, py),
            xytext=(0, dy_pt),
            textcoords="offset points",
            ha="center",
            va="bottom" if dy_pt > 0 else "top",
            fontsize=8.6,
            color=ink_col,
            bbox=theme.label_halo_bbox(bg_col, pad=0.08, alpha=0.88),
            zorder=6.6,
        )
        patch = ann.get_bbox_patch()
        if patch is not None:
            patch.set_sketch_params(0.0, 0.0, 0.0)

    dep_mv = abs(e_pa - e_pc) * 1000.0
    dep_txt = (
        f"$\\Delta E_p$ = {dep_mv:.0f} mV"
        if dep_mv < 1000.0
        else f"$\\Delta E_p$ = {abs(e_pa - e_pc):.2f} V"
    )
    badge = ax.text(
        0.03,
        0.95,
        dep_txt,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.8,
        color=ink_col,
        bbox=theme.label_halo_bbox(bg_col, pad=0.10, alpha=0.88),
        zorder=6.6,
    )
    b_patch = badge.get_bbox_patch()
    if b_patch is not None:
        b_patch.set_sketch_params(0.0, 0.0, 0.0)


def _set_cv_limits(
    ax: maxes.Axes,
    scans: Sequence[tuple[np.ndarray, np.ndarray]],
    invert_x: bool,
) -> None:
    """Applies padded potential/current bounds and optional US inversion."""
    all_e = np.concatenate([p for p, _ in scans])
    all_j = np.concatenate([c for _, c in scans])
    e_span = max(float(np.ptp(all_e)), 0.1)
    j_span = max(float(np.ptp(all_j)), 1e-3)
    ax.set_xlim(
        float(np.min(all_e)) - 0.06 * e_span,
        float(np.max(all_e)) + 0.06 * e_span,
    )
    ax.set_ylim(
        float(np.min(all_j)) - 0.22 * j_span,
        float(np.max(all_j)) + 0.24 * j_span,
    )
    if invert_x:
        ax.invert_xaxis()


def plot_cyclic_voltammetry(
    potential: Any,
    current: Any = None,
    convention: str = "iupac",
    annotate_peaks: bool = True,
    show_e_half: bool = True,
    show_scan_arrows: bool = True,
    scan_labels: Sequence[str] | None = None,
    potential_label: str = "Potential E (V vs. RHE)",
    current_label: str = "Current Density j (mA/cm²)",
    ax: maxes.Axes | None = None,
    palette: str | Sequence[str] = "okabe_ito",
    preset: str | theme.ThemePreset = "classic",
    title: str | None = None,
) -> maxes.Axes:
    """Plots single- or multi-scan cyclic voltammetry under IUPAC or US style.

    Args:
      potential: 1D potential array or sequence of ``(potential, current)``
        scans.
      current: 1D current array (or sequence matching ``potential``); ``None``
        when ``potential`` is already a sequence of ``(E, j)`` pairs.
      convention: ``"iupac"`` (positive potential right) or ``"us"`` (inverted
        polarographic potential axis).
      annotate_peaks: Label anodic/cathodic extrema ``E_pa``, ``E_pc``, and
        ``Delta E_p``.
      show_e_half: Draw straight vertical ``E_{1/2}`` guide and label.
      show_scan_arrows: Draw directional sweep arrows along the primary trace.
      scan_labels: Optional legend labels for multi-scan voltammograms.
      potential_label: Horizontal axis label.
      current_label: Vertical axis label.
      ax: Optional target Matplotlib ``Axes``.
      palette: Series palette name or hex sequence.
      preset: Visual theme preset name or ``ThemePreset``.
      title: Optional plot heading.

    Returns:
      Styled Matplotlib ``Axes`` containing the cyclic voltammogram.
    """
    conv = convention.strip().lower()
    if conv not in ("iupac", "us"):
        raise exceptions.StructureError(
            f"Unsupported CV convention {convention!r}; use 'iupac' or 'us'."
        )
    scans = _coerce_cv_scans(potential, current)
    if scan_labels is not None and len(scan_labels) != len(scans):
        raise exceptions.StructureError(
            "scan_labels length must match the number of CV scans."
        )
    series = palettes.get_palette(palette)
    preset_obj = theme.get_preset(preset)
    guide_col = theme.guide_color(preset_obj)
    sw = theme.stroke_weights(preset)
    ref_idx = max(range(len(scans)), key=lambda i: float(np.ptp(scans[i][1])))
    peaks = _detect_cv_peaks(scans[ref_idx][0], scans[ref_idx][1])

    with theme.xkcd_style(preset=preset):
        if ax is None:
            _, ax = plt.subplots(figsize=(6.2, 4.4))
        else:
            theme.style_existing_axes(ax, preset=preset)

        z_ln = ax.axhline(
            0.0,
            color=guide_col,
            linestyle=":",
            lw=sw.guide,
            alpha=0.65,
            zorder=1.5,
        )
        z_ln.set_sketch_params(0.0, 0.0, 0.0)

        for idx, (pot_s, cur_s) in enumerate(scans):
            ax.plot(
                pot_s,
                cur_s,
                color=_series_color_for_theme(series, 5 + idx, preset_obj),
                lw=sw.primary if idx == ref_idx else sw.overlay + 0.15,
                label=scan_labels[idx] if scan_labels is not None else None,
                zorder=3.5 + idx * 0.1,
            )

        if show_scan_arrows:
            _draw_cv_scan_arrows(
                ax,
                scans[ref_idx][0],
                scans[ref_idx][1],
                preset_obj.ink_color,
                sw,
            )
        _annotate_cv_peaks_and_ehalf(
            ax,
            peaks,
            (annotate_peaks, show_e_half),
            (
                _series_color_for_theme(series, 5 + ref_idx, preset_obj),
                preset_obj.ink_color,
                preset_obj.axes_facecolor,
                guide_col,
            ),
            sw,
        )
        _set_cv_limits(ax, scans, conv == "us")
        ax.set_xlabel(_format_echem_label(potential_label))
        ax.set_ylabel(_format_echem_label(current_label))
        if scan_labels is not None:
            ax.legend(loc="lower right", frameon=True, fontsize=8.5)
        theme.apply_xkcd_spines(ax, preset=preset)
        if title:
            ax.set_title(title, color=preset_obj.ink_color)
    return ax


def _select_tafel_mask(
    log_j: np.ndarray,
    eta: np.ndarray,
    fit_range: tuple[float, float] | None,
) -> np.ndarray:
    """Resolves linear Tafel fit window along overpotential or log10(|j|)."""
    if fit_range is None:
        return np.ones(log_j.shape, dtype=bool)
    lo = min(float(fit_range[0]), float(fit_range[1]))
    hi = max(float(fit_range[0]), float(fit_range[1]))
    eta_in = (
        lo >= float(np.min(eta)) - 1e-9 and hi <= float(np.max(eta)) + 1e-9
    )
    lj_in = (
        lo >= float(np.min(log_j)) - 1e-9 and hi <= float(np.max(log_j)) + 1e-9
    )
    mask_eta = (eta >= lo) & (eta <= hi)
    mask_lj = (log_j >= lo) & (log_j <= hi)
    if eta_in and not lj_in and int(np.sum(mask_eta)) >= 2:
        return mask_eta
    if lj_in and not eta_in and int(np.sum(mask_lj)) >= 2:
        return mask_lj
    if int(np.sum(mask_eta)) >= 2:
        return mask_eta
    if int(np.sum(mask_lj)) >= 2:
        return mask_lj
    raise exceptions.StructureError(
        f"Tafel fit_range {fit_range!r} selects fewer than 2 data points."
    )


def _fit_tafel_ols(
    log_j: np.ndarray,
    eta: np.ndarray,
    unit: str,
) -> tuple[float, float, float, float]:
    """Computes OLS Tafel slope (mV/dec) and exchange current log10(j0)."""
    coeffs = np.polyfit(log_j, eta, 1)
    slope = float(coeffs[0])
    intercept = float(coeffs[1])
    scale = 1000.0 if unit.strip().lower() == "v" else 1.0
    b_mv_dec = abs(slope) * scale
    log_j0 = -intercept / slope if abs(slope) > 1e-12 else float("nan")
    return slope, intercept, b_mv_dec, log_j0


def _prepare_tafel_fit(
    overpotential: Sequence[float] | np.ndarray,
    current_density: Sequence[float] | np.ndarray,
    unit: str,
    fit_range: tuple[float, float] | None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[float, float, float, float],
]:
    """Validates Tafel inputs and evaluates OLS linear slope parameters."""
    unit_key = unit.strip()
    if unit_key.lower() not in ("mv", "v"):
        raise exceptions.StructureError(
            f"Unsupported Tafel overpotential unit {unit!r}; use 'mV' or 'V'."
        )
    eta_raw, j_raw = _as_1d_pair(
        overpotential, current_density, "Tafel plot", min_len=2
    )
    pos_mask = np.abs(j_raw) > 0.0
    if int(np.sum(pos_mask)) < 2:
        raise exceptions.StructureError(
            "Tafel plot requires at least 2 non-zero current_density points."
        )
    eta = eta_raw[pos_mask]
    log_j = np.log10(np.abs(j_raw[pos_mask]))
    fit_mask = _select_tafel_mask(log_j, eta, fit_range)
    fit_vals = _fit_tafel_ols(log_j[fit_mask], eta[fit_mask], unit_key)
    return log_j, eta, fit_mask, fit_vals


def _draw_tafel_slope_badge(
    ax: maxes.Axes,
    b_mv_dec: float,
    log_j0: float,
    ink_col: str,
    bg_col: str,
) -> None:
    """Places a haloed ink Tafel slope and exchange-current summary box."""
    summary = f"b = {b_mv_dec:.1f} mV/dec"
    if np.isfinite(log_j0):
        summary += f"\nlog10(j0) = {log_j0:.2f}"
    txt = ax.text(
        0.05,
        0.93,
        summary,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
        color=ink_col,
        bbox=theme.label_halo_bbox(bg_col, pad=0.14, alpha=0.90),
        zorder=6.5,
    )
    patch = txt.get_bbox_patch()
    if patch is not None:
        patch.set_sketch_params(0.0, 0.0, 0.0)


def plot_tafel(
    overpotential: Sequence[float] | np.ndarray,
    current_density: Sequence[float] | np.ndarray,
    unit: str = "mV",
    fit_range: tuple[float, float] | None = None,
    annotate_slope: bool = True,
    current_unit: str = "mA/cm²",
    ax: maxes.Axes | None = None,
    color: str | None = None,
    palette: str | Sequence[str] = "okabe_ito",
    preset: str | theme.ThemePreset = "classic",
    title: str | None = None,
) -> maxes.Axes:
    """Plots overpotential ``eta`` vs ``log10(|j|)`` with an OLS Tafel fit.

    Args:
      overpotential: Overpotential ``eta`` values in ``unit`` (``"mV"`` or
        ``"V"``).
      current_density: Measured current density ``j`` (non-zero entries used).
      unit: Overpotential unit (``"mV"`` or ``"V"``).
      fit_range: Optional ``(min, max)`` window in ``eta`` or ``log10(|j|)``
        restricting the linear Tafel regression.
      annotate_slope: Place haloed ink ``b = ... mV/dec`` & ``log10(j0)`` box.
      current_unit: Current density unit displayed in the x-axis label.
      ax: Optional target Matplotlib ``Axes``.
      color: Optional data marker/trace color override.
      palette: Series palette name or hex sequence.
      preset: Visual theme preset name or ``ThemePreset``.
      title: Optional plot heading.

    Returns:
      Styled Matplotlib ``Axes`` containing the Tafel plot.
    """
    log_j, eta, fit_mask, fit_vals = _prepare_tafel_fit(
        overpotential, current_density, unit, fit_range
    )
    series = palettes.get_palette(palette)
    preset_obj = theme.get_preset(preset)
    sw = theme.stroke_weights(preset)

    with theme.xkcd_style(preset=preset):
        if ax is None:
            _, ax = plt.subplots(figsize=(6.0, 4.3))
        else:
            theme.style_existing_axes(ax, preset=preset)

        ax.scatter(
            log_j,
            eta,
            s=58.0,
            facecolor=series[5 % len(series)] if color is None else color,
            edgecolor=preset_obj.ink_color,
            linewidth=1.25,
            zorder=4.5,
            label="Data",
        )
        x_fit = np.linspace(
            float(np.min(log_j[fit_mask])),
            float(np.max(log_j[fit_mask])),
            80,
        )
        ax.plot(
            x_fit,
            fit_vals[0] * x_fit + fit_vals[1],
            color=series[6 % len(series)],
            linestyle="--",
            lw=sw.overlay + 0.20,
            zorder=5.0,
            label="Tafel Fit",
        )
        if annotate_slope:
            _draw_tafel_slope_badge(
                ax,
                fit_vals[2],
                fit_vals[3],
                preset_obj.ink_color,
                preset_obj.axes_facecolor,
            )

        x_span = max(float(np.ptp(log_j)), 0.5)
        y_span = max(float(np.ptp(eta)), 1e-3)
        ax.set_xlim(
            float(np.min(log_j)) - 0.08 * x_span,
            float(np.max(log_j)) + 0.08 * x_span,
        )
        ax.set_ylim(
            float(np.min(eta)) - 0.14 * y_span,
            float(np.max(eta)) + 0.24 * y_span,
        )
        ax.set_xlabel(
            f"$\\log_{{10}}|j|$ ({_format_echem_label(current_unit)})"
        )
        ax.set_ylabel(f"Overpotential $\\eta$ ({unit.strip()})")
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)
        theme.apply_xkcd_spines(ax, preset=preset)
        if title:
            ax.set_title(title, color=preset_obj.ink_color)
    return ax


def _coerce_battery_traces(
    capacity: Any,
    voltage: Any,
    charge_voltage: Any,
    charge_capacity: Any,
    cycle_labels: Sequence[str] | None,
) -> list[tuple[np.ndarray, np.ndarray, str, str]]:
    """Normalizes single, charge/discharge, or multi-cycle battery curves."""
    traces: list[tuple[np.ndarray, np.ndarray, str, str]] = []
    if voltage is None:
        if not isinstance(capacity, Sequence) or len(capacity) == 0:
            raise exceptions.StructureError(
                "Battery profile requires non-empty (capacity, voltage) data."
            )
        for idx, item in enumerate(capacity):
            if not isinstance(item, Sequence) or len(item) < 2:
                raise exceptions.StructureError(
                    "Multi-cycle items must be (capacity, voltage) tuples."
                )
            q_i, v_i = _as_1d_pair(item[0], item[1], "Battery cycle")
            lbl = (
                cycle_labels[idx]
                if cycle_labels is not None and idx < len(cycle_labels)
                else f"Cycle {idx + 1}"
            )
            traces.append((q_i, v_i, lbl, "-"))
        return traces

    cap_obj = np.asarray(capacity, dtype=object)
    if cap_obj.ndim == 1 and cap_obj.size > 0 and np.ndim(cap_obj[0]) == 1:
        cap_seq = list(capacity)
        vol_seq = list(voltage)
        if len(cap_seq) != len(vol_seq):
            raise exceptions.StructureError(
                "Multi-cycle capacity and voltage sequences must match."
            )
        paired = zip(cap_seq, vol_seq, strict=True)
        for idx, (q_raw, v_raw) in enumerate(paired):
            q_i, v_i = _as_1d_pair(q_raw, v_raw, "Battery cycle")
            lbl = (
                cycle_labels[idx]
                if cycle_labels is not None and idx < len(cycle_labels)
                else f"Cycle {idx + 1}"
            )
            traces.append((q_i, v_i, lbl, "-"))
        return traces

    q_main, v_main = _as_1d_pair(capacity, voltage, "Battery profile")
    if charge_voltage is None:
        lbl0 = cycle_labels[0] if cycle_labels else ""
        return [(q_main, v_main, lbl0, "-")]

    q_chg_raw = capacity if charge_capacity is None else charge_capacity
    q_chg, v_chg = _as_1d_pair(q_chg_raw, charge_voltage, "Battery charge")
    lbl_dis = cycle_labels[0] if cycle_labels else "Discharge"
    lbl_chg = (
        cycle_labels[1]
        if cycle_labels is not None and len(cycle_labels) >= 2
        else "Charge"
    )
    return [(q_main, v_main, lbl_dis, "-"), (q_chg, v_chg, lbl_chg, "--")]


def _apply_plateau_shade(
    ax: maxes.Axes,
    traces: Sequence[tuple[np.ndarray, np.ndarray, str, str]],
    plateau_shade: tuple[float, float] | str | bool | None,
    color: str,
) -> None:
    """Applies optional voltage-band or hysteresis shading on battery plots."""
    if plateau_shade is None or plateau_shade is False:
        return
    if (
        isinstance(plateau_shade, Sequence)
        and not isinstance(plateau_shade, str)
        and len(plateau_shade) == 2
    ):
        v0, v1 = float(plateau_shade[0]), float(plateau_shade[1])
        ax.axhspan(
            min(v0, v1), max(v0, v1), color=color, alpha=0.16, zorder=1.0
        )
        return

    shade_key = None if plateau_shade is True else str(plateau_shade)
    if len(traces) >= 2:
        q_a, v_a = traces[0][0], traces[0][1]
        q_b, v_b = traces[1][0], traces[1][1]
        ord_a, ord_b = np.argsort(q_a), np.argsort(q_b)
        q_lo = max(float(q_a[ord_a[0]]), float(q_b[ord_b[0]]))
        q_hi = min(float(q_a[ord_a[-1]]), float(q_b[ord_b[-1]]))
        if q_hi > q_lo:
            q_grid = np.linspace(q_lo, q_hi, 120)
            va_g = np.interp(q_grid, q_a[ord_a], v_a[ord_a])
            vb_g = np.interp(q_grid, q_b[ord_b], v_b[ord_b])
            patterns.shade_between(
                ax,
                q_grid,
                va_g,
                vb_g,
                color=color,
                shade=shade_key,
                alpha=0.18,
                zorder=1.2,
            )
            return

    v_ref = traces[0][1]
    v_med = float(np.median(v_ref))
    band = max(0.04 * float(np.ptp(v_ref)), 0.04)
    ax.axhspan(v_med - band, v_med + band, color=color, alpha=0.16, zorder=1.0)


def plot_battery_profile(
    capacity: Any,
    voltage: Any = None,
    charge_voltage: Sequence[float] | np.ndarray | None = None,
    charge_capacity: Sequence[float] | np.ndarray | None = None,
    cycle_labels: Sequence[str] | None = None,
    plateau_shade: tuple[float, float] | str | bool | None = None,
    capacity_unit: str = "mAh/g",
    ax: maxes.Axes | None = None,
    palette: str | Sequence[str] = "okabe_ito",
    preset: str | theme.ThemePreset = "classic",
    title: str | None = None,
) -> maxes.Axes:
    """Plots galvanostatic battery charge/discharge voltage-capacity profiles.

    Args:
      capacity: 1D specific capacity array, multi-cycle list of capacity arrays,
        or sequence of ``(capacity, voltage)`` tuples when ``voltage`` is None.
      voltage: 1D voltage array (or sequence of voltage arrays).
      charge_voltage: Optional companion charge voltage curve.
      charge_capacity: Optional companion charge capacity curve (defaults to
        ``capacity`` when ``charge_voltage`` is given).
      cycle_labels: Optional legend labels for cycles or discharge/charge legs.
      plateau_shade: Optional ``(v_min, v_max)`` tuple, ``True``, or shade style
        highlighting the redox plateau / voltage hysteresis.
      capacity_unit: Specific capacity unit string (default ``"mAh/g"``).
      ax: Optional target Matplotlib ``Axes``.
      palette: Series palette name or hex sequence.
      preset: Visual theme preset name or ``ThemePreset``.
      title: Optional plot heading.

    Returns:
      Styled Matplotlib ``Axes`` containing the galvanostatic profile.
    """
    traces = _coerce_battery_traces(
        capacity, voltage, charge_voltage, charge_capacity, cycle_labels
    )
    series = palettes.get_palette(palette)
    preset_obj = theme.get_preset(preset)
    sw = theme.stroke_weights(preset)

    with theme.xkcd_style(preset=preset):
        if ax is None:
            _, ax = plt.subplots(figsize=(6.2, 4.3))
        else:
            theme.style_existing_axes(ax, preset=preset)

        _apply_plateau_shade(
            ax, traces, plateau_shade, series[2 % len(series)]
        )
        has_labels = False
        for idx, (q_arr, v_arr, lbl, ls) in enumerate(traces):
            col = _series_color_for_theme(series, 5 + idx, preset_obj)
            ax.plot(
                q_arr,
                v_arr,
                color=col,
                linestyle=ls,
                lw=sw.primary,
                label=lbl if lbl else None,
                zorder=3.5 + idx * 0.1,
            )
            if lbl:
                has_labels = True

        all_q = np.concatenate([t[0] for t in traces])
        all_v = np.concatenate([t[1] for t in traces])
        q_span = max(float(np.ptp(all_q)), 1.0)
        v_span = max(float(np.ptp(all_v)), 0.2)
        ax.set_xlim(
            min(0.0, float(np.min(all_q))) - 0.03 * q_span,
            float(np.max(all_q)) + 0.06 * q_span,
        )
        ax.set_ylim(
            float(np.min(all_v)) - 0.12 * v_span,
            float(np.max(all_v)) + 0.16 * v_span,
        )
        u_fmt = _format_echem_label(capacity_unit)
        ax.set_xlabel(f"Specific Capacity ({u_fmt})")
        ax.set_ylabel("Voltage (V)")
        if has_labels:
            ax.legend(loc="best", frameon=True, fontsize=8.5)
        theme.apply_xkcd_spines(ax, preset=preset)
        if title:
            ax.set_title(title, color=preset_obj.ink_color)
    return ax


def _smooth_gaussian_1d(vals: np.ndarray, window: int) -> np.ndarray:
    """Applies a symmetric zero-phase reflected-edge Gaussian kernel."""
    win = int(window)
    if win <= 1 or vals.size < 3:
        return np.asarray(vals.copy(), dtype=np.float64)
    if win % 2 == 0:
        win += 1
    win = min(win, vals.size if vals.size % 2 == 1 else vals.size - 1)
    if win <= 1:
        return np.asarray(vals.copy(), dtype=np.float64)
    half = win // 2
    sigma = max(0.30 * float(win - 1), 0.65)
    offsets = np.arange(-half, half + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= float(np.sum(kernel))
    padded = np.pad(vals, pad_width=half, mode="reflect")
    conv = np.convolve(padded, kernel, mode="valid")
    return np.asarray(conv, dtype=np.float64)


def _collapse_monotonic_v(
    v_arr: np.ndarray,
    q_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sorts by ascending voltage and merges duplicate voltage samples."""
    order = np.argsort(v_arr, kind="mergesort")
    vs = v_arr[order]
    qs = q_arr[order]
    tol = 1e-9 * max(float(np.ptp(vs)), 1.0)
    v_out: list[float] = [float(vs[0])]
    q_out: list[float] = [float(qs[0])]
    counts: list[int] = [1]
    for k in range(1, vs.size):
        vk = float(vs[k])
        qk = float(qs[k])
        if vk - v_out[-1] <= tol:
            n_prev = counts[-1]
            v_out[-1] = (v_out[-1] * n_prev + vk) / (n_prev + 1)
            q_out[-1] = (q_out[-1] * n_prev + qk) / (n_prev + 1)
            counts[-1] = n_prev + 1
        else:
            v_out.append(vk)
            q_out.append(qk)
            counts.append(1)
    if len(v_out) < 3:
        raise exceptions.StructureError(
            "dQ/dV requires at least 3 distinct voltage points."
        )
    return (
        np.asarray(v_out, dtype=np.float64),
        np.asarray(q_out, dtype=np.float64),
    )


def _compute_dqdv_trace(
    voltage: Sequence[float] | np.ndarray,
    capacity: Sequence[float] | np.ndarray,
    smooth_window: int = 5,
    force_sign: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes central-difference smoothed dQ/dV on an ascending V grid."""
    v_in, q_in = _as_1d_pair(voltage, capacity, "dQ/dV curve", min_len=3)
    v_asc, q_asc = _collapse_monotonic_v(v_in, q_in)
    raw_dqdv = np.asarray(np.gradient(q_asc, v_asc), dtype=np.float64)
    dqdv: np.ndarray = _smooth_gaussian_1d(raw_dqdv, smooth_window)
    if force_sign > 0:
        dqdv = np.abs(dqdv)
    elif force_sign < 0:
        dqdv = -np.abs(dqdv)
    return v_asc, dqdv


def _find_local_peak_indices(
    v_arr: np.ndarray,
    y_abs: np.ndarray,
    max_peaks: int,
) -> list[int]:
    """Returns indices of top prominent local maxima along ``y_abs``."""
    if max_peaks <= 0 or y_abs.size < 3:
        return []
    cands: list[int] = [
        k
        for k in range(1, y_abs.size - 1)
        if y_abs[k] >= y_abs[k - 1] and y_abs[k] >= y_abs[k + 1]
    ]
    if not cands:
        cands = [int(np.argmax(y_abs))]
    cands.sort(key=lambda idx: float(y_abs[idx]), reverse=True)
    min_sep = 0.045 * max(float(np.ptp(v_arr)), 1e-6)
    chosen: list[int] = []
    for idx in cands:
        if all(abs(float(v_arr[idx] - v_arr[c])) >= min_sep for c in chosen):
            chosen.append(idx)
            if len(chosen) >= max_peaks:
                break
    return chosen


def _annotate_dqdv_peaks(
    ax: maxes.Axes,
    v_arr: np.ndarray,
    dqdv: np.ndarray,
    annotate_peaks: int,
    colors: tuple[str, str, str],
) -> None:
    """Marks and labels redox plateau peaks on a differential capacity curve."""
    trace_col, ink_col, bg_col = colors
    indices = _find_local_peak_indices(v_arr, np.abs(dqdv), annotate_peaks)
    for idx in indices:
        vp = float(v_arr[idx])
        yp = float(dqdv[idx])
        ax.scatter(
            [vp],
            [yp],
            s=44.0,
            facecolor=trace_col,
            edgecolor=ink_col,
            linewidth=1.2,
            zorder=5.5,
        )
        dy_pt = 9 if yp >= 0.0 else -11
        ann = ax.annotate(
            f"{vp:.2f} V",
            xy=(vp, yp),
            xytext=(0, dy_pt),
            textcoords="offset points",
            ha="center",
            va="bottom" if dy_pt > 0 else "top",
            fontsize=8.6,
            color=ink_col,
            bbox=theme.label_halo_bbox(bg_col, pad=0.08, alpha=0.88),
            zorder=6.5,
        )
        patch = ann.get_bbox_patch()
        if patch is not None:
            patch.set_sketch_params(0.0, 0.0, 0.0)


def _draw_dqdv_branch(
    ax: maxes.Axes,
    v_arr: np.ndarray,
    dqdv: np.ndarray,
    label: str | None,
    annotate_peaks: int,
    colors: tuple[str, str, str],
    lw: float,
) -> None:
    """Plots, shades, and peak-labels one differential capacity branch."""
    ax.plot(v_arr, dqdv, color=colors[0], lw=lw, label=label, zorder=3.6)
    patterns.shade_between(
        ax, v_arr, 0.0, dqdv, color=colors[0], shade=None, alpha=0.16
    )
    _annotate_dqdv_peaks(ax, v_arr, dqdv, annotate_peaks, colors)


def plot_dqdv(
    voltage: Sequence[float] | np.ndarray,
    capacity: Sequence[float] | np.ndarray,
    charge_voltage: Sequence[float] | np.ndarray | None = None,
    charge_capacity: Sequence[float] | np.ndarray | None = None,
    smooth_window: int = 5,
    annotate_peaks: int = 2,
    capacity_unit: str = "mAh/g",
    ax: maxes.Axes | None = None,
    palette: str | Sequence[str] = "okabe_ito",
    preset: str | theme.ThemePreset = "classic",
    title: str | None = None,
) -> maxes.Axes:
    """Computes and plots smoothed differential capacity ``dQ/dV`` vs ``V``.

    Args:
      voltage: 1D voltage array (single curve, or discharge curve when
        ``charge_voltage`` is also supplied).
      capacity: 1D capacity array matching ``voltage``.
      charge_voltage: Optional companion charge voltage array.
      charge_capacity: Optional companion charge capacity array (defaults to
        ``capacity`` when ``charge_voltage`` is provided).
      smooth_window: Symmetric Gaussian kernel window length (``<= 1`` disables
        smoothing).
      annotate_peaks: Maximum number of redox peaks per branch to label in ink.
      capacity_unit: Capacity unit string for the ``dQ/dV`` axis label.
      ax: Optional target Matplotlib ``Axes``.
      palette: Series palette name or hex sequence.
      preset: Visual theme preset name or ``ThemePreset``.
      title: Optional plot heading.

    Returns:
      Styled Matplotlib ``Axes`` containing the ``dQ/dV`` spectrum.
    """
    has_pair = charge_voltage is not None
    v_main, dqdv_main = _compute_dqdv_trace(
        voltage,
        capacity,
        smooth_window=smooth_window,
        force_sign=-1 if has_pair else 0,
    )
    chg_pair: tuple[np.ndarray, np.ndarray] | None = None
    if charge_voltage is not None:
        q_chg_raw = capacity if charge_capacity is None else charge_capacity
        chg_pair = _compute_dqdv_trace(
            charge_voltage,
            q_chg_raw,
            smooth_window=smooth_window,
            force_sign=1,
        )

    series = palettes.get_palette(palette)
    preset_obj = theme.get_preset(preset)
    sw = theme.stroke_weights(preset)

    with theme.xkcd_style(preset=preset):
        if ax is None:
            _, ax = plt.subplots(figsize=(6.2, 4.3))
        else:
            theme.style_existing_axes(ax, preset=preset)

        z_ln = ax.axhline(
            0.0,
            color=theme.guide_color(preset_obj),
            linestyle=":",
            lw=sw.guide,
            alpha=0.68,
            zorder=1.5,
        )
        z_ln.set_sketch_params(0.0, 0.0, 0.0)

        if chg_pair is not None:
            _draw_dqdv_branch(
                ax,
                chg_pair[0],
                chg_pair[1],
                "Charge",
                annotate_peaks,
                (
                    series[6 % len(series)],
                    preset_obj.ink_color,
                    preset_obj.axes_facecolor,
                ),
                sw.primary,
            )
        _draw_dqdv_branch(
            ax,
            v_main,
            dqdv_main,
            "Discharge" if has_pair else None,
            annotate_peaks,
            (
                series[5 % len(series)],
                preset_obj.ink_color,
                preset_obj.axes_facecolor,
            ),
            sw.primary,
        )

        all_v = (
            np.concatenate([v_main, chg_pair[0]])
            if chg_pair is not None
            else v_main
        )
        all_y = (
            np.concatenate([dqdv_main, chg_pair[1]])
            if chg_pair is not None
            else dqdv_main
        )
        v_span = max(float(np.ptp(all_v)), 0.2)
        y_hi = max(float(np.max(all_y)), 0.0)
        y_lo = min(float(np.min(all_y)), 0.0)
        y_span = max(y_hi - y_lo, 1.0)
        ax.set_xlim(
            float(np.min(all_v)) - 0.06 * v_span,
            float(np.max(all_v)) + 0.06 * v_span,
        )
        ax.set_ylim(
            y_lo - (0.24 * y_span if y_lo < 0.0 else 0.04 * y_span),
            y_hi + (0.24 * y_span if y_hi > 0.0 else 0.04 * y_span),
        )
        ax.set_xlabel("Voltage (V)")
        u_fmt = _format_echem_label(capacity_unit)
        ax.set_ylabel(f"dQ/dV ({u_fmt}/V)")
        if has_pair:
            ax.legend(loc="best", frameon=True, fontsize=8.5)
        theme.apply_xkcd_spines(ax, preset=preset)
        if title:
            ax.set_title(title, color=preset_obj.ink_color)
    return ax


def _unsketch_legend(ax: maxes.Axes) -> None:
    """Disables sketch wobble on an Axes legend frame if present."""
    leg = ax.get_legend()
    if leg is not None:
        frame = leg.get_frame()
        if frame is not None:
            frame.set_sketch_params(0.0, 0.0, 0.0)


def _coerce_eis_arrays(
    z_real: Sequence[float] | np.ndarray | None,
    z_imag_neg: Sequence[float] | np.ndarray | None,
    z_complex: Sequence[complex] | np.ndarray | None,
    freq_hz: Sequence[float] | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Validates and normalizes EIS ``(Z', -Z'', Z_complex, freq_hz)``."""
    if z_complex is not None:
        zc = np.asarray(z_complex, dtype=np.complex128)
        if zc.ndim != 1 or zc.size < 3:
            raise exceptions.StructureError(
                "z_complex must be a 1D array with at least 3 points."
            )
        zr = np.asarray(np.real(zc), dtype=np.float64)
        zi_neg = np.asarray(-np.imag(zc), dtype=np.float64)
    elif (
        z_real is not None
        and z_imag_neg is None
        and np.iscomplexobj(np.asarray(z_real))
    ):
        zc = np.asarray(z_real, dtype=np.complex128)
        if zc.ndim != 1 or zc.size < 3:
            raise exceptions.StructureError(
                "Complex EIS input must be a 1D array with at least 3 points."
            )
        zr = np.asarray(np.real(zc), dtype=np.float64)
        zi_neg = np.asarray(-np.imag(zc), dtype=np.float64)
    elif z_real is not None and z_imag_neg is not None:
        zr, zi_neg = _as_1d_pair(z_real, z_imag_neg, "EIS spectrum", min_len=3)
        zc = zr - 1j * zi_neg
    else:
        raise exceptions.StructureError(
            "plot_eis requires either (z_real, z_imag_neg) or z_complex."
        )

    if not (np.all(np.isfinite(zr)) and np.all(np.isfinite(zi_neg))):
        raise exceptions.StructureError("EIS impedance contains NaN or Inf.")

    freqs: np.ndarray | None = None
    if freq_hz is not None:
        freqs = np.asarray(freq_hz, dtype=np.float64)
        if freqs.shape != zr.shape:
            raise exceptions.StructureError(
                "freq_hz length must match EIS impedance array."
            )
        if not np.all(np.isfinite(freqs)) or np.any(freqs <= 0.0):
            raise exceptions.StructureError(
                "freq_hz values must be finite and strictly positive."
            )
    return zr, zi_neg, zc, freqs


_RandlesFitPack = tuple[
    float, float, float | None, np.ndarray, np.ndarray, np.ndarray | None
]


def _eval_randles_impedance(
    freq_hz: np.ndarray,
    r_s: float,
    r_ct: float,
    c_dl: float,
    cpe_alpha: float = 1.0,
    sigma_warburg: float = 0.0,
) -> np.ndarray:
    """Evaluates complex Randles impedance ``Z(omega)`` in Ohms."""
    omega = 2.0 * math.pi * np.asarray(freq_hz, dtype=np.float64)
    y_dl = ((1j * omega) ** cpe_alpha) * c_dl
    z_farad = r_ct + sigma_warburg * (1.0 - 1j) / np.sqrt(
        np.maximum(omega, 1e-30)
    )
    return np.asarray(r_s + 1.0 / (y_dl + 1.0 / z_farad), dtype=np.complex128)


def _fit_randles_circle_only(
    zr: np.ndarray,
    zi_neg: np.ndarray,
) -> _RandlesFitPack:
    """Fits Nyquist semicircle ``(R_s, R_ct)`` when frequencies are absent."""
    a_mat = np.column_stack([2.0 * zr, np.ones_like(zr)])
    b_vec = zr * zr + zi_neg * zi_neg
    sol, _, _, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    cx = float(sol[0])
    rad = math.sqrt(max(float(sol[1]) + cx * cx, 1e-12))
    rs_c = max(0.0, cx - rad)
    rct_c = 2.0 * rad
    theta = np.linspace(0.0, math.pi, 160)
    zr_arc = rs_c + 0.5 * rct_c * (1.0 - np.cos(theta))
    zi_arc = 0.5 * rct_c * np.sin(theta)
    return rs_c, rct_c, None, zr_arc, zi_arc, None


def _fit_randles_with_freq(
    zr: np.ndarray,
    zi_neg: np.ndarray,
    zc: np.ndarray,
    freqs: np.ndarray,
) -> _RandlesFitPack:
    """Fits Randles ``(R_s, R_ct, C_dl)`` across excitation frequencies."""
    f_fine = np.geomspace(float(np.min(freqs)), float(np.max(freqs)), 180)
    try:
        echem_mod = importlib.import_module(
            "xkcd_matchem.core.electrochem_thermo"
        )
    except ImportError:
        echem_mod = None
    if echem_mod is not None and hasattr(echem_mod, "fit_randles_eis"):
        res = echem_mod.fit_randles_eis(freqs, zc)
        rs_v, rct_v, cdl_v = float(res.r_s), float(res.r_ct), float(res.c_dl)
        alpha_v = float(getattr(res, "cpe_alpha", 1.0))
        sig_w = float(getattr(res, "sigma_warburg", 0.0))
        z_fine = (
            np.asarray(
                echem_mod.compute_randles_eis(
                    f_fine,
                    rs_v,
                    rct_v,
                    cdl_v,
                    cpe_alpha=alpha_v,
                    sigma_warburg=sig_w,
                ),
                dtype=np.complex128,
            )
            if hasattr(echem_mod, "compute_randles_eis")
            else _eval_randles_impedance(
                f_fine, rs_v, rct_v, cdl_v, alpha_v, sig_w
            )
        )
        return (
            rs_v,
            rct_v,
            cdl_v,
            np.asarray(np.real(z_fine), dtype=np.float64),
            np.asarray(-np.imag(z_fine), dtype=np.float64),
            f_fine,
        )

    rs0 = max(0.0, float(np.min(zr)))
    rct0 = max(float(np.max(zr)) - rs0, 2.0 * float(np.max(zi_neg)), 1e-3)
    w_pk = 2.0 * math.pi * float(freqs[int(np.argmax(zi_neg))])
    cdl0 = float(np.clip(1.0 / max(w_pk * rct0, 1e-18), 1e-12, 10.0))

    def _residual_stack(
        f_in: np.ndarray, rs_p: float, rct_p: float, ln_cdl_p: float
    ) -> np.ndarray:
        z_m = _eval_randles_impedance(
            f_in, rs_p, rct_p, math.exp(float(ln_cdl_p))
        )
        return np.concatenate([np.real(z_m), -np.imag(z_m)])

    popt, _ = optimize.curve_fit(
        _residual_stack,
        freqs,
        np.concatenate([zr, zi_neg]),
        p0=[rs0, rct0, math.log(cdl0)],
        bounds=(
            [0.0, 1e-6, math.log(1e-13)],
            [np.inf, np.inf, math.log(1e2)],
        ),
        maxfev=6000,
    )
    rs_fit, rct_fit, cdl_fit = (
        float(popt[0]),
        float(popt[1]),
        math.exp(float(popt[2])),
    )
    z_fine = _eval_randles_impedance(f_fine, rs_fit, rct_fit, cdl_fit)
    return (
        rs_fit,
        rct_fit,
        cdl_fit,
        np.asarray(np.real(z_fine), dtype=np.float64),
        np.asarray(-np.imag(z_fine), dtype=np.float64),
        f_fine,
    )


def _fit_randles_spectrum(
    zr: np.ndarray,
    zi_neg: np.ndarray,
    zc: np.ndarray,
    freqs: np.ndarray | None,
) -> _RandlesFitPack:
    """Fits Randles ``(R_s, R_ct, C_dl)`` and returns smooth fit curves."""
    if freqs is not None:
        return _fit_randles_with_freq(zr, zi_neg, zc, freqs)
    return _fit_randles_circle_only(zr, zi_neg)


def _format_capacitance(c_farad: float) -> str:
    """Formats double-layer capacitance cleanly across pF..F decades."""
    val = abs(c_farad)
    if val >= 1e-1:
        return f"{c_farad:.2f} F"
    if val >= 1e-4:
        return f"{c_farad * 1e3:.2f} mF"
    if val >= 1e-7:
        return f"{c_farad * 1e6:.2f} $\\mu$F"
    if val >= 1e-10:
        return f"{c_farad * 1e9:.2f} nF"
    return f"{c_farad * 1e12:.2f} pF"


def _format_decade_hz(exponent: int) -> str:
    """Formats ``10**exponent`` Hz concisely (e.g. ``1 Hz``, ``10 kHz``)."""
    if exponent >= 6:
        return f"{10 ** (exponent - 6):g} MHz"
    if exponent >= 3:
        return f"{10 ** (exponent - 3):g} kHz"
    if exponent >= 0:
        return f"{10**exponent:g} Hz"
    return f"{10.0**exponent:g} Hz"


def _annotate_nyquist_decades(
    ax: maxes.Axes,
    zr: np.ndarray,
    zi_neg: np.ndarray,
    freqs: np.ndarray,
    ink_col: str,
    bg_col: str,
    accent_col: str,
) -> None:
    """Marks and outward-normal labels decade frequencies on a Nyquist plot."""
    log_f = np.log10(freqs)
    d_min = int(math.ceil(float(np.min(log_f)) - 0.04))
    d_max = int(math.floor(float(np.max(log_f)) + 0.04))
    if d_max < d_min:
        return
    step = 2 if (d_max - d_min) >= 4 else 1
    exponents = list(range(d_min, d_max + 1, step))
    cx = 0.5 * (float(np.min(zr)) + float(np.max(zr)))
    used_indices: set[int] = set()
    for exp_k in exponents:
        idx = int(np.argmin(np.abs(log_f - float(exp_k))))
        if idx in used_indices or abs(float(log_f[idx]) - float(exp_k)) > 0.35:
            continue
        used_indices.add(idx)
        px = float(zr[idx])
        py = float(zi_neg[idx])
        ax.scatter(
            [px],
            [py],
            s=66.0,
            facecolor=accent_col,
            edgecolor=ink_col,
            linewidth=1.3,
            zorder=5.4,
        )
        nx = px - cx
        ny = max(py, 0.15 * max(float(np.ptp(zr)), 1.0))
        norm = max(math.hypot(nx, ny), 1e-6)
        ux = nx / norm
        uy = ny / norm
        if ux < -0.45:
            ha_val, va_val = "right", "center"
            off_xy = (-9, int(round(5.0 * uy)))
        elif ux > 0.45:
            ha_val, va_val = "left", "center"
            off_xy = (9, int(round(5.0 * uy)))
        else:
            ha_val, va_val = "center", "bottom"
            off_xy = (int(round(12.0 * ux)), max(int(round(12.0 * uy)), 10))
        ann = ax.annotate(
            _format_decade_hz(exp_k),
            xy=(px, py),
            xytext=off_xy,
            textcoords="offset points",
            ha=ha_val,
            va=va_val,
            fontsize=8.0,
            color=ink_col,
            bbox=theme.label_halo_bbox(bg_col, pad=0.08, alpha=0.90),
            zorder=6.4,
        )
        patch = ann.get_bbox_patch()
        if patch is not None:
            patch.set_sketch_params(0.0, 0.0, 0.0)


def _draw_randles_summary_box(
    ax: maxes.Axes,
    params: tuple[float, float, float | None],
    ink_col: str,
    bg_col: str,
    guide_col: str,
) -> None:
    """Places an ink-first un-sketched Randles parameter summary box."""
    r_s, r_ct, c_dl = params
    lines = [
        f"$R_s$ = {r_s:.2f} $\\Omega$",
        f"$R_{{\\mathrm{{ct}}}}$ = {r_ct:.2f} $\\Omega$",
    ]
    if c_dl is not None:
        lines.append(f"$C_{{\\mathrm{{dl}}}}$ = {_format_capacitance(c_dl)}")
    box = ax.text(
        0.04,
        0.95,
        "\n".join(lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.6,
        color=ink_col,
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": bg_col,
            "edgecolor": guide_col,
            "linewidth": 1.05,
        },
        zorder=6.5,
    )
    patch = box.get_bbox_patch()
    if patch is not None:
        patch.set_sketch_params(0.0, 0.0, 0.0)


def _draw_nyquist_panel(
    ax: maxes.Axes,
    zr: np.ndarray,
    zi_neg: np.ndarray,
    freqs: np.ndarray | None,
    fit_pack: _RandlesFitPack | None,
    decade_tags: bool,
    preset_in: str | theme.ThemePreset,
    series: Sequence[str],
) -> None:
    """Renders the equal-aspect Nyquist ``-Z''`` vs ``Z'`` impedance panel."""
    preset_obj = theme.get_preset(preset_in)
    sw = theme.stroke_weights(preset_in)
    guide_col = theme.guide_color(preset_in)
    data_col = theme.theme_series_color(
        series[5 % len(series)],
        preset_obj.axes_facecolor,
        preset_obj.ink_color,
    )
    fit_col = theme.theme_series_color(
        series[6 % len(series)],
        preset_obj.axes_facecolor,
        preset_obj.ink_color,
    )
    tag_col = theme.theme_series_color(
        series[3 % len(series)],
        preset_obj.axes_facecolor,
        preset_obj.ink_color,
    )

    z_ln = ax.axhline(
        0.0, color=guide_col, linestyle=":", lw=sw.guide, alpha=0.70, zorder=1.4
    )
    z_ln.set_sketch_params(0.0, 0.0, 0.0)

    if fit_pack is not None:
        ax.plot(
            fit_pack[3],
            fit_pack[4],
            color=fit_col,
            linestyle="--",
            lw=sw.overlay,
            zorder=3.1,
            label="Randles Fit",
        )
    else:
        ax.plot(
            zr,
            zi_neg,
            color=data_col,
            lw=sw.overlay,
            alpha=0.65,
            zorder=3.4,
        )

    ax.scatter(
        zr,
        zi_neg,
        s=44.0,
        facecolor=data_col,
        edgecolor=preset_obj.ink_color,
        linewidth=1.15,
        zorder=4.5,
        label="EIS Data",
    )

    if decade_tags and freqs is not None:
        _annotate_nyquist_decades(
            ax,
            zr,
            zi_neg,
            freqs,
            preset_obj.ink_color,
            preset_obj.axes_facecolor,
            tag_col,
        )
    if fit_pack is not None:
        _draw_randles_summary_box(
            ax,
            (fit_pack[0], fit_pack[1], fit_pack[2]),
            preset_obj.ink_color,
            preset_obj.axes_facecolor,
            guide_col,
        )
        ax.legend(loc="upper right", frameon=True, fontsize=8.4)

    ax.margins(x=0.16, y=0.22)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("$Z'$ ($\\Omega$)")
    ax.set_ylabel("$-Z''$ ($\\Omega$)")
    theme.apply_xkcd_spines(ax, preset=preset_in)
    _unsketch_legend(ax)


def _draw_bode_panel(
    ax: maxes.Axes,
    zc: np.ndarray,
    freqs: np.ndarray,
    fit_pack: _RandlesFitPack | None,
    show_badge: bool,
    preset_in: str | theme.ThemePreset,
    series: Sequence[str],
) -> None:
    """Renders Bode ``log10|Z|`` and phase ``-phi`` vs ``log10(f / Hz)``."""
    preset_obj = theme.get_preset(preset_in)
    sw = theme.stroke_weights(preset_in)
    col_mag = theme.theme_series_color(
        series[5 % len(series)],
        preset_obj.axes_facecolor,
        preset_obj.ink_color,
    )
    col_ph = theme.theme_series_color(
        series[6 % len(series)],
        preset_obj.axes_facecolor,
        preset_obj.ink_color,
    )

    order = np.argsort(freqs)
    log_f = np.log10(freqs[order])
    z_ord = zc[order]
    log_mag = np.log10(np.maximum(np.abs(z_ord), 1e-15))
    neg_phase = -np.degrees(np.angle(z_ord))

    ax_ph = ax.twinx()
    ax_ph.tick_params(
        axis="x",
        which="both",
        bottom=False,
        top=False,
        labelbottom=False,
        labeltop=False,
    )
    if fit_pack is not None and fit_pack[5] is not None:
        f_fine = fit_pack[5]
        z_fine = fit_pack[3] - 1j * fit_pack[4]
        ord_f = np.argsort(f_fine)
        lf_fine = np.log10(f_fine[ord_f])
        zf_ord = z_fine[ord_f]
        ax.plot(
            lf_fine,
            np.log10(np.maximum(np.abs(zf_ord), 1e-15)),
            color=col_mag,
            linestyle="--",
            lw=sw.overlay,
            zorder=3.0,
        )
        ax_ph.plot(
            lf_fine,
            -np.degrees(np.angle(zf_ord)),
            color=col_ph,
            linestyle="--",
            lw=sw.overlay,
            zorder=3.0,
        )
        ax.scatter(
            log_f,
            log_mag,
            s=36.0,
            facecolor=col_mag,
            edgecolor=preset_obj.ink_color,
            linewidth=1.05,
            zorder=4.4,
            label="$\\log_{10}|Z|$",
        )
        ax_ph.scatter(
            log_f,
            neg_phase,
            s=36.0,
            marker="s",
            facecolor=col_ph,
            edgecolor=preset_obj.ink_color,
            linewidth=1.05,
            zorder=4.3,
            label="$-\\phi$",
        )
    else:
        ax.plot(
            log_f,
            log_mag,
            color=col_mag,
            lw=sw.primary,
            zorder=3.8,
            label="$\\log_{10}|Z|$",
        )
        ax_ph.plot(
            log_f,
            neg_phase,
            color=col_ph,
            linestyle="-.",
            lw=sw.primary,
            zorder=3.6,
            label="$-\\phi$",
        )

    if show_badge and fit_pack is not None:
        _draw_randles_summary_box(
            ax,
            (fit_pack[0], fit_pack[1], fit_pack[2]),
            preset_obj.ink_color,
            preset_obj.axes_facecolor,
            theme.guide_color(preset_in),
        )

    ax.set_xlabel("$\\log_{10}(f / \\mathrm{Hz})$")
    ax.set_ylabel("$\\log_{10}|Z|$ ($\\Omega$)", color=preset_obj.ink_color)
    ax_ph.set_ylabel("Phase $-\\phi$ ($^\\circ$)", color=preset_obj.ink_color)
    ax_ph.tick_params(axis="y", colors=preset_obj.ink_color)
    theme.apply_xkcd_spines(ax, preset=preset_in)
    ax_ph.spines["top"].set_visible(False)
    ax_ph.spines["left"].set_visible(False)
    ax_ph.spines["bottom"].set_visible(False)
    ax_ph.spines["right"].set_visible(True)
    ax_ph.spines["right"].set_edgecolor(preset_obj.ink_color)
    ax_ph.spines["right"].set_linewidth(preset_obj.linewidth)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_ph.get_legend_handles_labels()
    if h1 or h2:
        leg = ax.legend(
            h1 + h2,
            l1 + l2,
            loc="upper right",
            frameon=True,
            fontsize=8.3,
        )
        frame = leg.get_frame()
        if frame is not None:
            frame.set_sketch_params(0.0, 0.0, 0.0)


def plot_eis(
    z_real: Sequence[float] | np.ndarray | None = None,
    z_imag_neg: Sequence[float] | np.ndarray | None = None,
    *,
    z_complex: Sequence[complex] | np.ndarray | None = None,
    freq_hz: Sequence[float] | np.ndarray | None = None,
    mode: str = "nyquist",
    fit_randles: bool = False,
    decade_tags: bool = True,
    ax: maxes.Axes | None = None,
    preset: str | theme.ThemePreset | None = None,
    palette: str | Sequence[str] = "okabe_ito",
    title: str | None = None,
) -> tuple[mfigure.Figure, Any]:
    """Plots Electrochemical Impedance Spectroscopy (Nyquist and/or Bode).

    Supports equal-aspect Nyquist diagrams (``-Z''`` vs ``Z'`` in ``Ohms``),
    dual-ordinate Bode magnitude & phase plots (``log10|Z|`` and ``-phi`` vs
    ``log10(f / Hz)``), and coupled two-panel ``mode="both"`` layouts. When
    ``fit_randles=True``, fits the Randles equivalent-circuit transfer
    function::

        Z(omega) = R_s + 1 / (j * omega * C_dl + 1 / R_ct)

    via nonlinear least squares (``scipy.optimize.curve_fit``), overlaying the
    ``sw.overlay`` fit curve behind data markers and rendering an ink-first
    ``(R_s, R_ct, C_dl)`` summary box.

    Assumptions & Validity:
      - Nyquist plots enforce ``ax.set_aspect("equal", adjustable="datalim")``
        so single-time-constant RC loops appear as true geometric semicircles
        of diameter ``R_ct`` and semi-infinite Warburg diffusion tails maintain
        their exact physical ``45 deg`` slope.
      - Basic Randles fitting assumes a single dominant charge-transfer time
        constant in the fitted frequency window.

    References:
      - Randles, J. E. B. (1947). *Discuss. Faraday Soc.* **1**, 11-19.
      - Orazem, M. E., & Tribollet, B. (2017). *Electrochemical Impedance
        Spectroscopy* (2nd ed.). Wiley.

    Args:
      z_real: Real impedance component ``Z'`` in Ohms (or complex ``Z`` array
        when ``z_imag_neg`` and ``z_complex`` are ``None``).
      z_imag_neg: Negative imaginary component ``-Z'' = -Im(Z)`` in Ohms.
      z_complex: Optional complex impedance ``Z = Z' + j Z''`` in Ohms.
      freq_hz: Optional AC excitation frequencies ``f`` in Hz (required for
        ``mode="bode"`` and ``mode="both"``, and used for ``C_dl`` extraction
        and decade tags).
      mode: ``"nyquist"``, ``"bode"``, or ``"both"``.
      fit_randles: Fit and overlay a Randles equivalent-circuit curve and
        ``(R_s, R_ct, C_dl)`` parameter box.
      decade_tags: Mark and label decade frequencies (``1 Hz``, ``100 Hz``,
        ``10 kHz``, ...) in ``preset.ink_color`` along the Nyquist curve.
      ax: Optional target ``Axes`` (for ``mode="nyquist"`` or ``mode="bode"``).
      preset: Visual theme preset name or ``ThemePreset`` (``None`` uses
        ``"classic"``).
      palette: Series palette name or hex sequence.
      title: Optional plot heading.

    Returns:
      ``(fig, ax)`` for ``mode="nyquist"`` or ``mode="bode"``, or
      ``(fig, (ax_nyquist, ax_bode))`` for ``mode="both"``.

    Raises:
      StructureError: If impedance inputs are missing/mismatched, ``mode`` is
        unknown, or ``freq_hz`` is missing in Bode modes.
    """
    mode_key = mode.strip().lower()
    if mode_key not in ("nyquist", "bode", "both"):
        raise exceptions.StructureError(
            f"Unsupported EIS mode {mode!r}; expected 'nyquist', 'bode', or "
            "'both'."
        )
    zr, zi_neg, zc, freqs = _coerce_eis_arrays(
        z_real, z_imag_neg, z_complex, freq_hz
    )
    if mode_key in ("bode", "both") and freqs is None:
        raise exceptions.StructureError(
            f"EIS mode={mode_key!r} requires positive 'freq_hz' values."
        )
    if mode_key == "both" and ax is not None:
        raise exceptions.StructureError(
            "plot_eis(mode='both') creates 2 panels; pass ax=None."
        )

    eff_preset: str | theme.ThemePreset = theme.get_preset(preset)
    preset_obj = theme.get_preset(eff_preset)
    series = palettes.get_palette(palette)
    fit_pack = (
        _fit_randles_spectrum(zr, zi_neg, zc, freqs) if fit_randles else None
    )

    with theme.xkcd_style(preset=eff_preset):
        if mode_key == "nyquist":
            if ax is None:
                fig, ax = plt.subplots(figsize=(5.8, 4.6))
                fig.subplots_adjust(bottom=0.17, left=0.14)
            else:
                theme.style_existing_axes(ax, preset=eff_preset)
                fig_raw = ax.get_figure()
                if not isinstance(fig_raw, mfigure.Figure):
                    raise exceptions.StructureError(
                        "Target Axes must belong to a Figure."
                    )
                fig = fig_raw
            _draw_nyquist_panel(
                ax,
                zr,
                zi_neg,
                freqs,
                fit_pack,
                decade_tags,
                eff_preset,
                series,
            )
            if title:
                ax.set_title(title, color=preset_obj.ink_color)
            layout.avoid_text_overlaps(ax, clamp_to_axes=True)
            return fig, ax

        if freqs is None:
            raise exceptions.StructureError(
                "Bode EIS mode requires positive 'freq_hz' values."
            )

        if mode_key == "bode":
            if ax is None:
                fig, ax = plt.subplots(figsize=(6.2, 4.4))
                fig.subplots_adjust(bottom=0.17, left=0.14, right=0.87)
            else:
                theme.style_existing_axes(ax, preset=eff_preset)
                fig_raw = ax.get_figure()
                if not isinstance(fig_raw, mfigure.Figure):
                    raise exceptions.StructureError(
                        "Target Axes must belong to a Figure."
                    )
                fig = fig_raw
            _draw_bode_panel(
                ax, zc, freqs, fit_pack, fit_randles, eff_preset, series
            )
            if title:
                ax.set_title(title, color=preset_obj.ink_color)
            layout.avoid_text_overlaps(ax, clamp_to_axes=True)
            return fig, ax

        fig, (ax_nyq, ax_bode) = plt.subplots(1, 2, figsize=(11.4, 4.6))
        fig.subplots_adjust(bottom=0.17, left=0.08, right=0.92, wspace=0.28)
        _draw_nyquist_panel(
            ax_nyq,
            zr,
            zi_neg,
            freqs,
            fit_pack,
            decade_tags,
            eff_preset,
            series,
        )
        _draw_bode_panel(
            ax_bode, zc, freqs, fit_pack, False, eff_preset, series
        )
        if title:
            fig.suptitle(title, color=preset_obj.ink_color)
        fig.tight_layout()
        layout.avoid_text_overlaps(ax_nyq, clamp_to_axes=True)
        layout.avoid_text_overlaps(ax_bode, clamp_to_axes=True)
    return fig, (ax_nyq, ax_bode)
