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
"""ML parity plots, bar benchmarks, and xkcd-style pipeline diagrams."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

from matplotlib import axes as maxes
from matplotlib import colors as mcolors
from matplotlib import figure as mfigure
from matplotlib import patches
from matplotlib import pyplot as plt
import numpy as np
from scipy import stats

from xkcd_matchem.core import exceptions
from xkcd_matchem.style import layout
from xkcd_matchem.style import palettes
from xkcd_matchem.style import patterns
from xkcd_matchem.style import theme


def _resolve_parity_density_mode(
    density: bool | str,
    n_points: int,
) -> str:
    """Normalizes ``density`` into ``'none'``, ``'kde'``, or ``'hexbin'``."""
    if isinstance(density, bool):
        return "kde" if density else "none"
    key = str(density).strip().lower()
    if key in ("false", "none", "off", ""):
        return "none"
    if key == "kde":
        return "kde"
    if key == "auto":
        return "kde" if n_points > 500 else "none"
    if key == "hexbin":
        return "hexbin"
    raise exceptions.StructureError(
        f"Unsupported parity density mode {density!r}; expected False, True, "
        "'kde', 'auto', or 'hexbin'."
    )


def _evaluate_parity_kde(yt: np.ndarray, yp: np.ndarray) -> np.ndarray:
    """Computes 2D Gaussian KDE densities with singular-matrix fallback."""
    if yt.size < 3:
        return np.ones_like(yt, dtype=np.float64)
    pts = np.vstack([yt, yp])
    train = pts
    if yt.size > 2500:
        stride = max(1, yt.size // 2000)
        train = pts[:, ::stride]
    try:
        kde = stats.gaussian_kde(train)
        return np.asarray(kde(pts), dtype=np.float64)
    except (np.linalg.LinAlgError, ValueError):
        proj = 0.5 * (yt + yp)
        if float(np.ptp(proj)) <= 1e-12:
            return np.ones_like(yt, dtype=np.float64)
        kde_1d = stats.gaussian_kde(proj)
        return np.asarray(kde_1d(proj), dtype=np.float64)


def _draw_parity_uncertainty(
    ax: maxes.Axes,
    yt: np.ndarray,
    yp: np.ndarray,
    std_arr: np.ndarray,
    pt_col: str,
    guide_lw: float,
) -> None:
    """Draws epistemic +/-1 and +/-2 sigma bands and bars behind data."""
    if yt.size == 0:
        return
    ord_x = np.argsort(yt)
    xs = yt[ord_x]
    ys = yp[ord_x]
    ss = std_arr[ord_x]
    if yt.size >= 3:
        if yt.size > 36:
            n_bins = min(32, max(8, yt.size // 12))
            edges = np.linspace(float(xs[0]), float(xs[-1]), n_bins + 1)
            bx_list: list[float] = []
            by_list: list[float] = []
            bs_list: list[float] = []
            for b_i in range(n_bins):
                if b_i == n_bins - 1:
                    m_b = (xs >= edges[b_i]) & (xs <= edges[b_i + 1])
                else:
                    m_b = (xs >= edges[b_i]) & (xs < edges[b_i + 1])
                if np.any(m_b):
                    bx_list.append(float(np.mean(xs[m_b])))
                    by_list.append(float(np.mean(ys[m_b])))
                    bs_list.append(float(np.mean(ss[m_b])))
            fx = np.asarray(bx_list, dtype=np.float64)
            fy = np.asarray(by_list, dtype=np.float64)
            fs = np.asarray(bs_list, dtype=np.float64)
        else:
            fx, fy, fs = xs, ys, ss
        if fx.size >= 2:
            ax.fill_between(
                fx,
                fy - 2.0 * fs,
                fy + 2.0 * fs,
                color=pt_col,
                alpha=0.11,
                zorder=1.3,
            )
            ax.fill_between(
                fx,
                fy - fs,
                fy + fs,
                color=pt_col,
                alpha=0.19,
                zorder=1.6,
            )

    eb = ax.errorbar(
        yt,
        yp,
        yerr=std_arr,
        fmt="none",
        ecolor=pt_col,
        elinewidth=guide_lw,
        alpha=0.48 if yt.size <= 120 else 0.20,
        capsize=2.0 if yt.size <= 50 else 0.0,
        zorder=2.3,
    )
    for bar_col in eb[2]:
        bar_col.set_sketch_params(0.0, 0.0, 0.0)
    for cap_line in eb[1]:
        cap_line.set_sketch_params(0.0, 0.0, 0.0)


def _draw_parity_residual_inset(
    ax: maxes.Axes,
    err: np.ndarray,
    pt_col: str,
    preset_obj: theme.ThemePreset,
    guide_lw: float,
) -> maxes.Axes:
    """Renders a compact zero-centered residual distribution inset."""
    ax_ins = ax.inset_axes((0.60, 0.12, 0.35, 0.24))
    ax_ins.set_facecolor(preset_obj.axes_facecolor)
    ax_ins.patch.set_sketch_params(0.0, 0.0, 0.0)
    ax_ins.grid(False)
    n_bins = min(max(6, int(round(math.sqrt(float(err.size))))), 20)
    _, _, bars_raw = ax_ins.hist(
        err,
        bins=n_bins,
        color=pt_col,
        edgecolor=preset_obj.ink_color,
        linewidth=0.75,
        alpha=0.72,
        zorder=3.0,
    )
    bars_iter: Any = bars_raw
    for bar_p in bars_iter:
        bar_p.set_sketch_params(0.0, 0.0, 0.0)
    z0 = ax_ins.axvline(
        0.0,
        color=preset_obj.ink_color,
        linestyle="--",
        lw=guide_lw,
        alpha=0.78,
        zorder=4.0,
    )
    z0.set_sketch_params(0.0, 0.0, 0.0)
    max_e = max(float(np.max(np.abs(err))), 1e-3)
    ax_ins.set_xlim(-1.18 * max_e, 1.18 * max_e)
    ax_ins.set_yticks([])
    t_edge = 0.80 * max_e
    ax_ins.set_xticks([-t_edge, 0.0, t_edge])
    ax_ins.set_xticklabels(
        [f"{-t_edge:.2g}", "0", f"{t_edge:.2g}"],
        fontsize=7.0,
        color=preset_obj.ink_color,
    )
    ax_ins.tick_params(
        axis="x", colors=preset_obj.ink_color, labelsize=7.0, pad=1.5
    )
    ax_ins.set_title(
        "Residuals", fontsize=7.6, color=preset_obj.ink_color, pad=2.0
    )
    ax_ins.spines["top"].set_visible(False)
    ax_ins.spines["right"].set_visible(False)
    for sp_side in ("left", "bottom"):
        ax_ins.spines[sp_side].set_edgecolor(preset_obj.ink_color)
        ax_ins.spines[sp_side].set_linewidth(guide_lw)
    return ax_ins


def _draw_parity_scatter_and_cbar(
    ax: maxes.Axes,
    yt: np.ndarray,
    yp: np.ndarray,
    dens_mode: str,
    style_cfg: tuple[str, theme.ThemePreset, str, bool],
) -> None:
    """Renders uniform, KDE-colored, or hexbin parity markers and colorbar."""
    pt_col, preset_obj, cmap, colorbar = style_cfg
    mappable: Any = None
    if dens_mode == "kde" and yt.size > 0:
        dens = _evaluate_parity_kde(yt, yp)
        d_ord = np.argsort(dens)
        mappable = ax.scatter(
            yt[d_ord],
            yp[d_ord],
            c=dens[d_ord],
            cmap=cmap,
            s=26.0 if yt.size > 500 else 48.0,
            edgecolor=preset_obj.ink_color if yt.size <= 500 else "none",
            linewidth=0.35 if yt.size > 500 else 0.90,
            alpha=0.88,
            zorder=4,
        )
    elif dens_mode == "hexbin" and yt.size > 0:
        mappable = ax.hexbin(
            yt,
            yp,
            gridsize=min(28, max(10, int(round(math.sqrt(yt.size))))),
            cmap=cmap,
            mincnt=1,
            edgecolors=preset_obj.axes_facecolor,
            linewidths=0.35,
            zorder=3.6,
        )
    else:
        ax.scatter(
            yt,
            yp,
            s=52,
            facecolor=pt_col,
            edgecolor=preset_obj.ink_color,
            linewidth=1.1,
            alpha=0.82,
            zorder=4,
        )

    if colorbar and mappable is not None:
        fig_raw = ax.get_figure()
        if isinstance(fig_raw, mfigure.Figure):
            cbar = fig_raw.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label(
                "Point Density", color=preset_obj.ink_color, fontsize=8.6
            )
            cbar.ax.yaxis.set_tick_params(
                color=preset_obj.ink_color,
                labelcolor=preset_obj.ink_color,
                labelsize=7.8,
            )
            outline: Any = cbar.outline
            outline.set_edgecolor(preset_obj.ink_color)
            outline.set_sketch_params(0.0, 0.0, 0.0)


def _draw_parity_metrics_badge(
    ax: maxes.Axes,
    yt: np.ndarray,
    yp: np.ndarray,
    unit: str,
    preset_obj: theme.ThemePreset,
    guide_col: str,
) -> None:
    """Places an ink-first un-sketched MAE, RMSE, and R^2 summary box."""
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2_str = (
        "N/A"
        if ss_tot <= 1e-12
        else f"{1.0 - float(np.sum(err * err)) / ss_tot:.3f}"
    )
    metrics_txt = (
        f"MAE = {mae:.3f} {unit}\n"
        f"RMSE = {rmse:.3f} {unit}\n"
        f"R^2 = {r2_str}"
    )
    m_txt = ax.text(
        0.05,
        0.95,
        metrics_txt,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.5,
        color=preset_obj.ink_color,
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": preset_obj.axes_facecolor,
            "edgecolor": guide_col,
            "linewidth": 1.05,
        },
    )
    patch = m_txt.get_bbox_patch()
    if patch is not None:
        patch.set_sketch_params(0.0, 0.0, 0.0)


def plot_parity(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    ax: maxes.Axes | None = None,
    unit: str = "eV",
    show_metrics: bool = True,
    color: str = "#0072B2",
    preset: str | theme.ThemePreset | None = "classic",
    title: str | None = None,
    *,
    density: bool | str = False,
    y_std: Sequence[float] | np.ndarray | None = None,
    residual_inset: bool = False,
    colorbar: bool = False,
    cmap: str = "viridis",
) -> maxes.Axes:
    """Plots predicted vs reference parity with KDE, uncertainty, and metrics.

    Displays predicted values ``y_pred`` against ground-truth references
    ``y_true`` around a straight ``y = x`` parity guide with ``MAE``, ``RMSE``,
    and ``R^2`` diagnostics. Supports Gaussian kernel density coloring
    (``scipy.stats.gaussian_kde``) or hexbinning for dense ``N > 500`` MLIP /
    screening benchmarks, epistemic ``+/-1 sigma`` / ``+/-2 sigma`` uncertainty
    fan bands and bars rendered behind data markers, and an embedded residual
    histogram inset.

    Args:
      y_true: Reference ground-truth values.
      y_pred: Model-predicted values matching ``y_true`` shape.
      ax: Optional target Matplotlib ``Axes``.
      unit: Physical unit string displayed on axes and error metrics.
      show_metrics: Render ``MAE``, ``RMSE``, and ``R^2`` summary badge.
      color: Marker/uncertainty hex color when ``density`` is inactive.
      preset: Visual theme preset name or ``ThemePreset`` (``None`` uses
        ``"classic"``).
      title: Optional plot heading.
      density: Point-density mode: ``False`` (uniform scatter), ``True`` or
        ``"kde"`` (2D Gaussian KDE coloring), ``"auto"`` (activates ``"kde"``
        automatically when ``N > 500``), or ``"hexbin"``.
      y_std: Optional 1D non-negative predictive standard deviations ``sigma``
        for epistemic ``+/-1 sigma / 2 sigma`` uncertainty bands and bars.
      residual_inset: Embed a compact ``y_pred - y_true`` residual histogram
        inset in the lower-right quadrant.
      colorbar: Attach a styled point-density colorbar when ``density`` is
        active.
      cmap: Matplotlib colormap name for ``"kde"`` / ``"hexbin"`` density.

    Returns:
      Styled Matplotlib ``Axes`` containing the parity plot.

    Raises:
      StructureError: If ``y_true``, ``y_pred``, or ``y_std`` shapes mismatch,
        ``y_std`` contains negative/non-finite entries, or ``density`` is
        unknown.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise exceptions.StructureError(
            "y_true and y_pred must have identical shapes."
        )
    std_arr: np.ndarray | None = None
    if y_std is not None:
        std_arr = np.asarray(y_std, dtype=np.float64)
        if std_arr.shape != yt.shape:
            raise exceptions.StructureError(
                "y_std shape must match y_true and y_pred."
            )
        if not np.all(np.isfinite(std_arr)) or np.any(std_arr < 0.0):
            raise exceptions.StructureError(
                "y_std values must be finite and non-negative."
            )

    dens_mode = _resolve_parity_density_mode(density, yt.size)
    if yt.size > 0:
        yp_lo = yp - std_arr if std_arr is not None else yp
        yp_hi = yp + std_arr if std_arr is not None else yp
        lo = min(float(np.min(yt)), float(np.min(yp_lo)))
        hi = max(float(np.max(yt)), float(np.max(yp_hi)))
    else:
        lo, hi = 0.0, 1.0
    pad = 0.08 * max(hi - lo, 1.0)
    eff_preset: str | theme.ThemePreset = theme.get_preset(preset)
    preset_obj = theme.get_preset(eff_preset)
    sw = theme.stroke_weights(eff_preset)
    pt_col = (
        theme.ensure_wcag_color(
            color, preset_obj.axes_facecolor, min_ratio=3.5
        )
        if theme.is_dark_background(preset_obj.axes_facecolor)
        else color
    )
    with theme.xkcd_style(preset=eff_preset):
        if ax is None:
            fig_p, ax = plt.subplots(figsize=(5.0, 4.8))
            fig_p.subplots_adjust(bottom=0.16, left=0.15)
        else:
            theme.style_existing_axes(ax, preset=eff_preset)
        p_line = ax.plot(
            [lo - pad, hi + pad],
            [lo - pad, hi + pad],
            color=preset_obj.ink_color,
            linestyle="--",
            lw=sw.guide + 0.15,
            alpha=0.68,
            label="y = x",
            zorder=2,
        )[0]
        p_line.set_sketch_params(0.0, 0.0, 0.0)

        if std_arr is not None and yt.size > 0:
            _draw_parity_uncertainty(ax, yt, yp, std_arr, pt_col, sw.guide)

        _draw_parity_scatter_and_cbar(
            ax, yt, yp, dens_mode, (pt_col, preset_obj, cmap, colorbar)
        )
        if show_metrics and yt.size > 0:
            _draw_parity_metrics_badge(
                ax,
                yt,
                yp,
                unit,
                preset_obj,
                theme.guide_color(eff_preset),
            )
        if residual_inset and yt.size >= 2:
            _draw_parity_residual_inset(
                ax, yp - yt, pt_col, preset_obj, sw.guide
            )

        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel(f"Reference ({unit})")
        ax.set_ylabel(f"Predicted ({unit})")
        ax.set_aspect("equal")
        theme.apply_xkcd_spines(ax, preset=eff_preset)
        if title:
            ax.set_title(title, color=preset_obj.ink_color)
        layout.avoid_text_overlaps(ax, clamp_to_axes=True)
    return ax


def _bar_error_extents(
    errors: Sequence[float] | np.ndarray | None,
    n_bars: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalizes None, scalar, 1D, or 2xN error inputs to (lower, upper)."""
    if errors is None or n_bars == 0:
        zeros = np.zeros(n_bars, dtype=np.float64)
        return zeros, zeros
    arr = np.asarray(errors, dtype=np.float64)
    if arr.ndim == 0:
        vec_s = np.full(n_bars, abs(float(arr)), dtype=np.float64)
        return vec_s, vec_s
    if arr.ndim == 1:
        vec_1d = np.abs(arr)
        return vec_1d, vec_1d
    return np.abs(arr[0]), np.abs(arr[1])


def _annotate_bar_values(
    ax: maxes.Axes,
    bars: Sequence[patches.Rectangle],
    vals: np.ndarray,
    err_lo: np.ndarray,
    err_hi: np.ndarray,
    ink_col: str,
    bg_color: str,
) -> None:
    """Places signed bar-value annotations cleanly beyond bar and error caps."""
    fsize = 8.2 if len(bars) >= 8 else 9.5
    for rect, v, e_lo, e_hi in zip(bars, vals, err_lo, err_hi, strict=True):
        is_neg = float(v) < 0.0
        tip_y = float(v - e_lo) if is_neg else float(v + e_hi)
        ann = ax.annotate(
            f"{v:.2f}",
            xy=(rect.get_x() + rect.get_width() * 0.5, tip_y),
            xytext=(0, -4 if is_neg else 4),
            textcoords="offset points",
            ha="center",
            va="top" if is_neg else "bottom",
            fontsize=fsize,
            color=ink_col,
            bbox=theme.label_halo_bbox(bg_color, pad=0.05, alpha=0.84),
        )
        patch = ann.get_bbox_patch()
        if patch is not None:
            patch.set_sketch_params(0.0, 0.0, 0.0)


def _configure_bar_ylim(
    ax: maxes.Axes,
    val_bounds: tuple[np.ndarray, np.ndarray],
    ink_col: str,
    guide_lw: float,
) -> None:
    """Sets balanced y-axis limits and zero guide line for bar charts."""
    lows, highs = val_bounds
    if not lows.size:
        return
    y_hi = float(np.max(highs))
    y_lo = float(np.min(lows))
    span = max(y_hi - min(0.0, y_lo), abs(y_hi), abs(y_lo), 1.0)
    top = y_hi + 0.16 * span if y_hi >= 0.0 else 0.06 * span
    bot = y_lo - 0.16 * span if y_lo < 0.0 else 0.0
    ax.set_ylim(bot, top)
    if y_lo < 0.0:
        z_ln = ax.axhline(0.0, color=ink_col, lw=guide_lw, alpha=0.6)
        z_ln.set_sketch_params(0.0, 0.0, 0.0)


def plot_bar_comparison(
    labels: Sequence[str],
    values: Sequence[float] | np.ndarray,
    ax: maxes.Axes | None = None,
    errors: Sequence[float] | np.ndarray | None = None,
    ylabel: str = "Value",
    annotate_values: bool = True,
    shade: str | Sequence[str | None] | None = None,
    background_grid: str | None = None,
    palette: str | Sequence[str] = "okabe_ito",
    preset: str | theme.ThemePreset = "classic",
    title: str | None = None,
) -> maxes.Axes:
    """Plots an xkcd-style categorical bar comparison with customizable fill."""
    vals = np.asarray(values, dtype=np.float64)
    err_lo, err_hi = _bar_error_extents(errors, len(vals))
    series = palettes.get_palette(palette)
    colors = [series[(i + 1) % len(series)] for i in range(len(labels))]
    preset_obj = theme.get_preset(preset)
    ink_col = preset_obj.ink_color
    sw = theme.stroke_weights(preset)
    with theme.xkcd_style(preset=preset):
        if ax is None:
            _, ax = plt.subplots(figsize=(6.2, 4.2))
        else:
            theme.style_existing_axes(ax, preset=preset)
        if background_grid:
            patterns.apply_background_grid(ax, style=background_grid)
        xs = np.arange(len(labels))
        bars = ax.bar(
            xs,
            vals,
            yerr=errors,
            color=colors,
            edgecolor=ink_col,
            linewidth=round(0.85 * sw.primary, 2),
            width=0.62,
            capsize=4.0,
            alpha=0.88,
            zorder=3.0,
        )
        if shade is not None:
            for idx, rect in enumerate(bars):
                hatch = patterns.resolve_hatch(shade, index=idx)
                if hatch:
                    rect.set_hatch(hatch)
                    rect.set_sketch_params(0.0, 0.0, 0.0)
        if annotate_values:
            _annotate_bar_values(
                ax,
                bars,
                vals,
                err_lo,
                err_hi,
                ink_col,
                preset_obj.axes_facecolor,
            )
        _configure_bar_ylim(
            ax, (vals - err_lo, vals + err_hi), ink_col, sw.guide
        )
        ax.set_xticks(xs)
        max_lbl = max((len(str(s)) for s in labels), default=0)
        tot_chars = sum(len(str(s)) for s in labels)
        if len(labels) >= 6 or max_lbl > 10 or tot_chars > 28:
            ax.set_xticklabels(
                labels,
                rotation=25.0,
                ha="right",
                fontsize=max(7.8, preset_obj.font_size - 2.0),
            )
        else:
            ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        theme.apply_xkcd_spines(ax, preset=preset)
        if title:
            ax.set_title(title, color=ink_col)
        if annotate_values:
            layout.avoid_text_overlaps(ax, clamp_to_axes=True)
    return ax


def _draw_pipeline_step(
    ax: maxes.Axes,
    step_text: tuple[str, str],
    geom: tuple[float, float, float, float, bool, float, bool],
    colors_and_fs: tuple[str, str, tuple[float, float, float], float, float],
    sw: theme.StrokeHierarchy,
) -> None:
    """Draws one rounded workflow box, high-contrast labels, and connector."""
    heading, detail = step_text
    cx, cy, w, h, is_horiz, step_dx, draw_arrow = geom
    col, ink_col, bg_rgb, head_fs, det_fs = colors_and_fs
    col_rgb = mcolors.to_rgb(col)
    box_bg = mcolors.to_hex(
        (
            0.25 * col_rgb[0] + 0.75 * bg_rgb[0],
            0.25 * col_rgb[1] + 0.75 * bg_rgb[1],
            0.25 * col_rgb[2] + 0.75 * bg_rgb[2],
        )
    )
    head_col = layout.ensure_wcag_contrast(ink_col, box_bg, min_contrast=4.5)
    base_detail = (
        "#94A3B8" if theme.is_dark_background(box_bg) else palettes.MUTED_GRAY
    )
    detail_col = layout.ensure_wcag_contrast(
        base_detail, box_bg, min_contrast=4.5
    )
    box = patches.FancyBboxPatch(
        (cx - w * 0.5, cy - h * 0.5),
        w,
        h,
        boxstyle="round,pad=0.06,rounding_size=0.12",
        facecolor=col,
        edgecolor=ink_col,
        linewidth=round(0.90 * sw.primary, 2),
        alpha=0.25,
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(
        cx,
        cy + 0.14,
        heading,
        ha="center",
        va="center",
        fontsize=head_fs,
        color=head_col,
        zorder=4,
    )
    ax.text(
        cx,
        cy - 0.14,
        detail,
        ha="center",
        va="center",
        fontsize=det_fs,
        color=detail_col,
        zorder=4,
    )
    if draw_arrow:
        p0 = (
            (cx + w * 0.5 + 0.06, cy)
            if is_horiz
            else (cx, cy - h * 0.5 - 0.06)
        )
        p1 = (
            (cx + step_dx - w * 0.5 - 0.06, cy)
            if is_horiz
            else (cx, cy - 1.25 + h * 0.5 + 0.06)
        )
        ax.annotate(
            "",
            xy=p1,
            xytext=p0,
            arrowprops={
                "arrowstyle": "->",
                "color": ink_col,
                "lw": sw.primary,
            },
            zorder=5,
        )


def _pipeline_box_metrics(
    steps: Sequence[tuple[str, str]],
) -> tuple[float, float, float, float, float]:
    """Resolves ``(box_w_h, step_dx, box_w_v, head_fs, det_fs)``."""
    max_txt = max(
        (max(len(str(h)), len(str(d))) for h, d in steps), default=6
    )
    box_w_h = max(1.05, min(2.4, 0.085 * float(max_txt) + 0.35))
    box_w_v = max(2.4, min(3.8, 0.12 * float(max_txt) + 0.9))
    head_fs = 9.0 if max_txt > 16 else 10.5
    det_fs = 7.6 if max_txt > 16 else 8.5
    return box_w_h, box_w_h + 0.42, box_w_v, head_fs, det_fs


def plot_pipeline_diagram(
    steps: Sequence[tuple[str, str]],
    ax: maxes.Axes | None = None,
    orientation: str = "horizontal",
    palette: str | Sequence[str] = "okabe_ito",
    preset: str | theme.ThemePreset = "classic",
    title: str | None = None,
) -> maxes.Axes:
    """Plots a multi-stage workflow flowchart with xkcd-style rounded boxes.

    Args:
      steps: Sequence of ``(stage_title, stage_detail)`` pairs.
      ax: Optional target ``Axes``.
      orientation: ``"horizontal"`` or ``"vertical"``.
      palette: Series palette name or custom sequence of colors.
      preset: Visual theme preset name or ``ThemePreset``.
      title: Optional title above the flowchart.

    Returns:
      Matplotlib ``Axes`` containing the flowchart.
    """
    series = palettes.get_palette(palette)
    preset_obj = theme.get_preset(preset)
    ink_col = preset_obj.ink_color
    bg_rgb = mcolors.to_rgb(preset_obj.axes_facecolor)
    sw = theme.stroke_weights(preset)
    n_steps = len(steps)
    is_horiz = orientation.lower() == "horizontal"
    box_w_h, step_dx, box_w_v, head_fs, det_fs = _pipeline_box_metrics(steps)
    with theme.xkcd_style(preset=preset):
        if ax is None:
            figsize = (
                (max(6.5, (step_dx + 0.6) * n_steps), 3.0)
                if is_horiz
                else (max(4.6, box_w_v + 2.0), max(4.0, 1.4 * n_steps))
            )
            _, ax = plt.subplots(figsize=figsize)
        theme.style_existing_axes(ax, preset=preset)
        for idx, step_pair in enumerate(steps):
            cx = idx * step_dx if is_horiz else 0.0
            cy = 0.0 if is_horiz else -idx * 1.25
            w, h = (box_w_h, 0.72) if is_horiz else (box_w_v, 0.75)
            _draw_pipeline_step(
                ax,
                step_pair,
                (cx, cy, w, h, is_horiz, step_dx, idx < n_steps - 1),
                (
                    series[(idx + 1) % len(series)],
                    ink_col,
                    bg_rgb,
                    head_fs,
                    det_fs,
                ),
                sw,
            )
        if is_horiz:
            pad_h = 0.5 * box_w_h + 0.22
            ax.set_xlim(-pad_h, max(pad_h, (n_steps - 1) * step_dx + pad_h))
            ax.set_ylim(-0.65, 0.65)
        else:
            pad_v = 0.5 * box_w_v + 0.35
            ax.set_xlim(-pad_v, pad_v)
            ax.set_ylim(min(-0.65, -(n_steps - 1) * 1.25 - 0.65), 0.65)
        ax.set_axis_off()
        if title:
            ax.set_title(title, color=ink_col)
        layout.avoid_text_overlaps(ax, clamp_to_axes=False)
    return ax
