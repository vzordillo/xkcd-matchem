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
"""Molecular dynamics time-series, MSD, RDF, RMSD, and GIF trajectory plots."""

from __future__ import annotations

import collections
from collections.abc import Mapping
from collections.abc import Sequence
from importlib import util
import math
import pathlib
import warnings

from matplotlib import animation
from matplotlib import axes as maxes
from matplotlib import figure as mfigure
from matplotlib import pyplot as plt
import numpy as np

from xkcd_matchem.core import exceptions
from xkcd_matchem.core import geometry
from xkcd_matchem.core import structure
from xkcd_matchem.core import trajectory
from xkcd_matchem.core import units
from xkcd_matchem.data import elements
from xkcd_matchem.io import loader
from xkcd_matchem.render import structure3d
from xkcd_matchem.style import layout
from xkcd_matchem.style import palettes
from xkcd_matchem.style import theme


def _unsketch_legend(ax: maxes.Axes) -> None:
    """Disables sketch wobble on an Axes legend frame if present."""
    leg = ax.get_legend()
    if leg is not None:
        frame = leg.get_frame()
        if frame is not None:
            frame.set_sketch_params(0.0, 0.0, 0.0)


def _resolve_timeseries_xaxis(
    traj: trajectory.Trajectory,
) -> tuple[np.ndarray, str]:
    """Resolves MD x-axis coordinates and unit, step, or frame-index label."""
    if traj.times is not None:
        raw_tu = traj.metadata.get("time_unit")
        tu = str(raw_tu).strip() if isinstance(raw_tu, str) else ""
        if tu and tu.lower() not in ("unspecified", "unknown", "none"):
            return traj.times, f"Time ({tu})"
        return traj.times, "Time"
    if "timesteps" in traj.metadata and traj.metadata["timesteps"] is not None:
        steps = np.asarray(traj.metadata["timesteps"], dtype=np.float64)
        if steps.shape != (len(traj),):
            raise exceptions.StructureError(
                f"metadata['timesteps'] shape {steps.shape} must match "
                f"trajectory length ({len(traj)},)."
            )
        return steps, "Timestep"
    return np.arange(len(traj), dtype=np.float64), "Frame Index"


def _resolve_tetrahedral_species(
    traj: trajectory.Trajectory,
    center_symbol: str | None,
) -> str:
    """Selects explicit or most abundant network species for tetrahedral q."""
    if center_symbol is not None:
        return elements.get_element(center_symbol).symbol
    first_syms = traj[0].symbols
    if "O" in first_syms:
        return "O"
    if not first_syms:
        return "O"
    return collections.Counter(first_syms).most_common(1)[0][0]


def plot_md_timeseries(
    traj: trajectory.Trajectory,
    ax: maxes.Axes | None = None,
    quantity: str = "rmsd",
    running_window: int = 0,
    color: str = "#0072B2",
    preset: str | theme.ThemePreset | None = "classic",
    title: str | None = None,
    *,
    metric: str | None = None,
    center_symbol: str | None = None,
) -> maxes.Axes:
    """Plots RMSD, MSD, tetrahedral order, energy, T, or P vs trajectory time.

    Args:
      traj: Input multi-frame ``Trajectory``.
      ax: Optional target Matplotlib ``Axes``.
      quantity: Scalar series key: ``"rmsd"``, ``"msd"``,
        ``"tetrahedral_order"`` (or ``"q"``), ``"energy"``, ``"temperature"``,
        or ``"pressure"``.
      running_window: Optional boxcar running-average window length.
      color: Primary trace hex color.
      preset: Visual theme preset name or ``ThemePreset`` (``None`` uses
        ``"classic"``).
      title: Optional plot heading.
      metric: Optional alias overriding ``quantity`` when provided.
      center_symbol: Optional species symbol for ``"tetrahedral_order"``
        evaluation (defaults to ``"O"`` when present, else dominant species).

    Returns:
      Styled Matplotlib ``Axes`` containing the MD time series.

    Raises:
      StructureError: If ``traj`` is empty or the requested series is missing.
    """
    if len(traj) == 0:
        raise exceptions.StructureError("Trajectory has zero frames.")
    eff_preset: str | theme.ThemePreset = theme.get_preset(preset)
    raw_qty = quantity if metric is None else metric
    xs, x_label = _resolve_timeseries_xaxis(traj)
    q_key = raw_qty.strip().lower()
    if q_key == "rmsd":
        ys = traj.rmsd(ref_index=0)
        y_label = "RMSD (A)"
        series_lbl = "RMSD"
    elif q_key == "msd":
        ys = traj.msd(ref_index=0)
        y_label = "MSD ($\\mathrm{\\AA}^2$)"
        series_lbl = "MSD"
    elif q_key in ("tetrahedral_order", "tetrahedral", "q"):
        c_sym = _resolve_tetrahedral_species(traj, center_symbol)
        ys = traj.tetrahedral_order(center_symbol=c_sym)
        y_label = "Tetrahedral Order $q$"
        series_lbl = f"q ({c_sym})"
    elif q_key == "energy":
        ys = traj.energy_profile(relative=True, unit="eV")
        y_label = "Delta Energy (eV)"
        series_lbl = "ENERGY"
    elif q_key == "temperature":
        if traj.temperatures is None:
            raise exceptions.StructureError(
                "Trajectory has no stored temperatures."
            )
        ys = traj.temperatures
        y_label = "Temperature (K)"
        series_lbl = "TEMPERATURE"
    elif q_key == "pressure":
        if traj.pressures is None:
            raise exceptions.StructureError(
                "Trajectory has no stored pressures."
            )
        ys = traj.pressures
        y_label = "Pressure"
        series_lbl = "PRESSURE"
    else:
        raise exceptions.StructureError(
            f"Unsupported MD quantity {raw_qty!r}."
        )

    preset_obj = theme.get_preset(eff_preset)
    sw = theme.stroke_weights(eff_preset)
    trace_col = theme.theme_series_color(
        color, preset_obj.axes_facecolor, preset_obj.ink_color
    )
    has_smooth = 1 < running_window <= len(ys)
    with theme.xkcd_style(preset=eff_preset):
        if ax is None:
            fig_ts, ax = plt.subplots(figsize=(6.4, 3.8))
            fig_ts.subplots_adjust(bottom=0.18, left=0.14)
        else:
            theme.style_existing_axes(ax, preset=eff_preset)
        ax.plot(
            xs,
            ys,
            color=trace_col,
            lw=sw.overlay if has_smooth else sw.primary,
            alpha=0.48 if has_smooth else 0.88,
            zorder=2.5 if has_smooth else 3.5,
            label=series_lbl,
        )
        if has_smooth:
            kernel = np.ones(running_window, dtype=np.float64) / running_window
            smooth = np.convolve(ys, kernel, mode="valid")
            xs_smooth = np.convolve(xs, kernel, mode="valid")
            mean_col = theme.theme_series_color(
                "#D55E00", preset_obj.axes_facecolor, preset_obj.ink_color
            )
            ax.plot(
                xs_smooth,
                smooth,
                color=mean_col,
                lw=sw.primary,
                zorder=4.0,
                label=f"{running_window}-pt mean",
            )
            ax.legend(loc="best", frameon=True)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        theme.apply_xkcd_spines(ax, preset=eff_preset)
        _unsketch_legend(ax)
        if title:
            ax.set_title(title, color=preset_obj.ink_color)
    return ax


def _resolve_msd_times_ps(
    traj: trajectory.Trajectory,
    timestep_ps: float | None,
) -> np.ndarray:
    """Resolves monotonic trajectory lag times in picoseconds (ps)."""
    n_frames = len(traj)
    if timestep_ps is not None:
        dt = float(timestep_ps)
        if not math.isfinite(dt) or dt <= 0.0:
            raise exceptions.StructureError(
                "timestep_ps must be finite and strictly positive."
            )
        return np.arange(n_frames, dtype=np.float64) * dt
    if traj.times is not None:
        raw_tu = traj.metadata.get("time_unit")
        tu = str(raw_tu).strip() if isinstance(raw_tu, str) else ""
        src_unit = (
            tu
            if (tu and tu.lower() not in ("unspecified", "unknown", "none"))
            else str(units.INTERNAL_UNITS["time"])
        )
        t_ps = units.convert_time(traj.times, src_unit, "ps")
        return np.asarray(t_ps - float(t_ps[0]), dtype=np.float64)
    meta_dt = traj.metadata.get("timestep_ps")
    if isinstance(meta_dt, (int, float)) and float(meta_dt) > 0.0:
        return np.arange(n_frames, dtype=np.float64) * float(meta_dt)
    return np.arange(n_frames, dtype=np.float64)


def _select_msd_fit_mask(
    times_ps: np.ndarray,
    fit_window: tuple[float, float] | None,
) -> np.ndarray:
    """Selects time indices inside ``fit_window`` or diffusive tail window."""
    if fit_window is not None:
        t_lo = min(float(fit_window[0]), float(fit_window[1]))
        t_hi = max(float(fit_window[0]), float(fit_window[1]))
        mask = (times_ps >= t_lo - 1e-12) & (times_ps <= t_hi + 1e-12)
        if int(np.sum(mask)) < 2:
            raise exceptions.StructureError(
                f"fit_window {fit_window!r} selects fewer than 2 MSD points."
            )
        return np.asarray(mask, dtype=bool)
    n_pts = times_ps.size
    mask = np.zeros(n_pts, dtype=bool)
    start_idx = max(1, int(round(0.15 * n_pts))) if n_pts >= 6 else 0
    mask[start_idx:] = True
    return mask


def _evaluate_msd_diffusion_fit(
    t_fit: np.ndarray,
    msd_fit: np.ndarray,
    dimensionality: int,
) -> tuple[float, float, float, float, float, float | None]:
    """Fits OLS slope, Einstein D (A^2/ps & cm^2/s), R^2, and log-log alpha."""
    if float(np.ptp(t_fit)) <= 1e-15:
        raise exceptions.StructureError(
            "MSD time values in fit window have zero span."
        )
    coeffs = np.polyfit(t_fit, msd_fit, 1)
    slope = float(coeffs[0])
    intercept = float(coeffs[1])
    y_hat = slope * t_fit + intercept
    ss_res = float(np.sum((msd_fit - y_hat) ** 2))
    ss_tot = float(np.sum((msd_fit - np.mean(msd_fit)) ** 2))
    r_sq = 1.0 if ss_tot <= 1e-15 else 1.0 - ss_res / ss_tot
    d_a2_ps = slope / (2.0 * float(dimensionality))
    d_cm2_s = d_a2_ps * 1e-4

    pos = (t_fit > 1e-12) & (msd_fit > 1e-12)
    alpha: float | None = None
    if int(np.sum(pos)) >= 3 and float(np.ptp(np.log(t_fit[pos]))) > 1e-6:
        alpha = float(
            np.polyfit(np.log(t_fit[pos]), np.log(msd_fit[pos]), 1)[0]
        )
    return slope, intercept, d_a2_ps, d_cm2_s, r_sq, alpha


def _render_msd_axes(
    ax: maxes.Axes,
    times_ps: np.ndarray,
    msd_vals: np.ndarray,
    fit_mask: np.ndarray,
    fit_stats: tuple[float, float, float, float, float, float | None],
    meta: tuple[int, str, str, str | None, str | theme.ThemePreset],
) -> tuple[mfigure.Figure, maxes.Axes]:
    """Draws MSD trace, Einstein fit line, and ink-first D & R^2 badge."""
    slope, intercept, d_a2_ps, d_cm2_s, r_sq, alpha = fit_stats
    dim, sp_tag, color, title, eff_preset = meta
    non_diffusive = alpha is not None and abs(alpha - 1.0) > 0.25
    preset_obj = theme.get_preset(eff_preset)
    sw = theme.stroke_weights(eff_preset)
    data_col = theme.theme_series_color(
        color, preset_obj.axes_facecolor, preset_obj.ink_color
    )
    fit_col = theme.theme_series_color(
        palettes.get_palette("okabe_ito")[6],
        preset_obj.axes_facecolor,
        preset_obj.ink_color,
    )
    fig_raw = ax.get_figure()
    if not isinstance(fig_raw, mfigure.Figure):
        raise exceptions.StructureError(
            "Target Axes must be attached to a Matplotlib Figure."
        )

    ax.plot(
        times_ps[fit_mask],
        slope * times_ps[fit_mask] + intercept,
        color=fit_col,
        linestyle="--",
        lw=sw.overlay,
        zorder=3.0,
        label=f"Einstein Fit ({dim}D)",
    )
    ax.plot(
        times_ps,
        msd_vals,
        color=data_col,
        lw=sw.primary,
        zorder=3.8,
        label=f"MSD ({sp_tag})",
    )
    lines = [
        f"$D$ = {d_a2_ps:.3g} $\\mathrm{{\\AA}}^2$/ps",
        f"  = {d_cm2_s:.2e} cm$^2$/s",
        f"$R^2$ = {r_sq:.3f}",
    ]
    if non_diffusive and alpha is not None:
        lines.append(f"Warn: $\\alpha$ = {alpha:.2f} != 1")
    badge = ax.text(
        0.04,
        0.94,
        "\n".join(lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.8,
        color=preset_obj.ink_color,
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": preset_obj.axes_facecolor,
            "edgecolor": theme.guide_color(eff_preset),
            "linewidth": 1.05,
        },
        zorder=6.2,
    )
    b_patch = badge.get_bbox_patch()
    if b_patch is not None:
        b_patch.set_sketch_params(0.0, 0.0, 0.0)

    t_span_val = max(float(np.ptp(times_ps)), 1.0)
    ax.set_xlim(
        float(np.min(times_ps)) - 0.03 * t_span_val,
        float(np.max(times_ps)) + 0.05 * t_span_val,
    )
    ax.set_ylim(
        min(0.0, float(np.min(msd_vals))),
        max(float(np.max(msd_vals)), 1e-6) * 1.22,
    )
    ax.set_xlabel("Lag Time $t$ (ps)")
    ax.set_ylabel("MSD ($\\mathrm{\\AA}^2$)")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    theme.apply_xkcd_spines(ax, preset=eff_preset)
    _unsketch_legend(ax)
    if title:
        ax.set_title(title, color=preset_obj.ink_color)
    layout.avoid_text_overlaps(ax, clamp_to_axes=True)
    return fig_raw, ax


def plot_msd(
    traj: trajectory.Trajectory,
    *,
    species: str | None = None,
    fit_window: tuple[float, float] | None = None,
    timestep_ps: float | None = None,
    dimensionality: int = 3,
    ax: maxes.Axes | None = None,
    preset: str | theme.ThemePreset | None = None,
    remove_com: bool = False,
    color: str = "#0072B2",
    title: str | None = None,
) -> tuple[mfigure.Figure, maxes.Axes]:
    """Plots mean-squared displacement ``MSD(t)`` and Einstein diffusion ``D``.

    Evaluates periodic-unwrapped mean-squared displacement from initial frame
    ``t_0``::

        MSD(t) = < |r_i(t) - r_i(0)|^2 >

    and extracts the self-diffusion coefficient ``D`` via ordinary least-squares
    regression over the linear diffusive regime using the ``d``-dimensional
    Einstein relation::

        D = (1 / (2 * d)) * lim_{t -> inf} d(MSD(t)) / dt

    reported in both ``A^2/ps`` and ``cm^2/s`` (``1 A^2/ps = 10^-4 cm^2/s``).
    Also estimates the apparent anomalous power-law exponent ``alpha`` from
    ``MSD(t) ~ t^alpha`` and emits a ``UserWarning`` plus badge alert whenever
    ``|alpha - 1| > 0.25`` (ballistic, sub-diffusive/caged, or non-diffusive
    sampling).

    Assumptions & Validity:
      - Requires diffusive linear scaling (``alpha ~ 1``) beyond the short-time
        ballistic regime and finite-box equilibration.
      - When trajectories store wrapped periodic coordinates without image
        flags, ``traj.msd()`` assumes frame-to-frame atomic displacements stay
        below the Wigner-Seitz minimum-image inradius.

    References:
      - Einstein, A. (1905). *Ann. Phys.* **322**, 549-560.
      - Allen, M. P., & Tildesley, D. J. (2017). *Computer Simulation of
        Liquids* (2nd ed.). Oxford University Press.

    Args:
      traj: Multi-frame molecular dynamics ``Trajectory`` (``>= 2`` frames).
      species: Optional element symbol restricting the MSD average to one
        diffusing species (e.g., ``"Li"`` or ``"O"``).
      fit_window: Optional ``(t_min_ps, t_max_ps)`` window in picoseconds for
        the Einstein linear fit (defaults to ``[15%, 100%]`` of trajectory).
      timestep_ps: Optional time step between frames in picoseconds overriding
        ``traj.times``.
      dimensionality: Diffusion dimensionality ``d`` in ``{1, 2, 3}`` (``3``
        for bulk 3D diffusion, ``2`` for in-plane 2D slab/sheet diffusion,
        ``1`` for 1D channel diffusion).
      ax: Optional target Matplotlib ``Axes``.
      preset: Visual theme preset name or ``ThemePreset`` (``None`` uses
        ``"classic"``).
      remove_com: Subtract overall center-of-mass drift before MSD calculation.
      color: Primary MSD curve hex color.
      title: Optional plot heading.

    Returns:
      Tuple ``(fig, ax)`` containing the MSD figure and styled ``Axes``.

    Raises:
      StructureError: If ``traj`` has fewer than 2 frames, ``dimensionality``
        is not 1, 2, or 3, ``species`` is absent, or ``fit_window`` is invalid.
    """
    if len(traj) < 2:
        raise exceptions.StructureError(
            "plot_msd requires a Trajectory with at least 2 frames."
        )
    if isinstance(dimensionality, bool) or dimensionality not in (1, 2, 3):
        raise exceptions.StructureError(
            f"dimensionality must be 1, 2, or 3; got {dimensionality!r}."
        )
    sel_indices: list[int] | None = None
    sp_tag = "All atoms"
    if species is not None:
        sym = elements.get_element(species).symbol
        sel_indices = [
            idx for idx, s in enumerate(traj[0].symbols) if s == sym
        ]
        if not sel_indices:
            raise exceptions.StructureError(
                f"Trajectory contains no atoms of species {sym!r}."
            )
        sp_tag = sym

    times_ps = _resolve_msd_times_ps(traj, timestep_ps)
    msd_vals = traj.msd(
        ref_index=0, indices=sel_indices, remove_com=remove_com
    )
    fit_mask = _select_msd_fit_mask(times_ps, fit_window)
    fit_stats = _evaluate_msd_diffusion_fit(
        times_ps[fit_mask], msd_vals[fit_mask], dimensionality
    )
    alpha = fit_stats[5]
    if alpha is not None and abs(alpha - 1.0) > 0.25:
        warnings.warn(
            f"Apparent MSD log-log exponent alpha={alpha:.2f} deviates from "
            "diffusive Brownian scaling (alpha ~ 1.0); verify equilibration "
            "and fit_window.",
            UserWarning,
            stacklevel=2,
        )

    eff_preset: str | theme.ThemePreset = theme.get_preset(preset)
    with theme.xkcd_style(preset=eff_preset):
        if ax is None:
            fig_m, ax = plt.subplots(figsize=(6.2, 4.3))
            fig_m.subplots_adjust(bottom=0.17, left=0.14)
        else:
            theme.style_existing_axes(ax, preset=eff_preset)
        return _render_msd_axes(
            ax,
            times_ps,
            msd_vals,
            fit_mask,
            fit_stats,
            (dimensionality, sp_tag, color, title, eff_preset),
        )


def plot_rdf(
    r_vals: np.ndarray,
    g_vals: np.ndarray,
    ax: maxes.Axes | None = None,
    unit: str = "A",
    color: str = "#009E73",
    preset: str | theme.ThemePreset = "classic",
    title: str | None = None,
) -> maxes.Axes:
    """Plots a radial distribution function ``g(r)`` with ``g(r)=1`` guide."""
    r_arr = np.asarray(r_vals, dtype=np.float64)
    g_arr = np.asarray(g_vals, dtype=np.float64)
    if r_arr.shape != g_arr.shape:
        raise exceptions.StructureError(
            "r_vals and g_vals must have identical shapes."
        )
    disp_unit = (
        "$\\mathrm{\\AA}$" if unit.strip() in ("A", "Angstrom") else unit
    )
    preset_obj = theme.get_preset(preset)
    ink_col = preset_obj.ink_color
    sw = theme.stroke_weights(preset)
    with theme.xkcd_style(preset=preset):
        if ax is None:
            _, ax = plt.subplots(figsize=(6.0, 4.0))
        else:
            theme.style_existing_axes(ax, preset=preset)
        ax.plot(r_arr, g_arr, color=color, lw=sw.primary)
        ax.fill_between(r_arr, 0.0, g_arr, color=color, alpha=0.18)
        g_line = ax.axhline(
            1.0,
            color=theme.guide_color(preset_obj),
            linestyle="--",
            lw=sw.guide,
        )
        g_line.set_sketch_params(0.0, 0.0, 0.0)
        if len(g_arr) > 0 and len(r_arr) >= 2:
            peak_idx = int(np.argmax(g_arr))
            r_span = max(float(r_arr[-1] - r_arr[0]), 1e-6)
            near_right = float(r_arr[peak_idx]) > float(r_arr[0]) + (
                0.68 * r_span
            )
            text_x = float(r_arr[peak_idx]) + (
                -0.14 * r_span if near_right else 0.12 * r_span
            )
            ann = ax.annotate(
                f"$r_1$ = {r_arr[peak_idx]:.2f} {disp_unit}",
                xy=(float(r_arr[peak_idx]), float(g_arr[peak_idx])),
                xytext=(text_x, float(g_arr[peak_idx]) * 0.9),
                ha="right" if near_right else "left",
                color=ink_col,
                bbox=theme.label_halo_bbox(
                    preset_obj.axes_facecolor, pad=0.08, alpha=0.84
                ),
                arrowprops={
                    "arrowstyle": "->",
                    "color": ink_col,
                    "lw": sw.leader,
                    "connectionstyle": "arc3,rad=-0.12",
                },
            )
            patch = ann.get_bbox_patch()
            if patch is not None:
                patch.set_sketch_params(0.0, 0.0, 0.0)
        if len(r_arr) >= 2:
            ax.set_xlim(float(r_arr[0]), float(r_arr[-1]))
        ax.set_ylim(bottom=0.0)
        ax.set_xlabel(f"Pair Distance $r$ ({disp_unit})")
        ax.set_ylabel("$g(r)$")
        theme.apply_xkcd_spines(ax, preset=preset)
        if title:
            ax.set_title(title, color=ink_col)
    return ax


def plot_rmsd(
    times: np.ndarray,
    rmsd_vals: np.ndarray,
    ax: maxes.Axes | None = None,
    time_unit: str = "ps",
    color: str = "#0072B2",
    preset: str | theme.ThemePreset = "classic",
    title: str | None = None,
) -> maxes.Axes:
    """Plots a precomputed RMSD curve vs simulation time."""
    preset_obj = theme.get_preset(preset)
    sw = theme.stroke_weights(preset)
    with theme.xkcd_style(preset=preset):
        if ax is None:
            _, ax = plt.subplots(figsize=(6.0, 3.8))
        else:
            theme.style_existing_axes(ax, preset=preset)
        ax.plot(times, rmsd_vals, color=color, lw=sw.primary)
        ax.set_xlabel(f"Time ({time_unit})")
        ax.set_ylabel("RMSD ($\\mathrm{\\AA}$)")
        theme.apply_xkcd_spines(ax, preset=preset)
        if title:
            ax.set_title(title, color=preset_obj.ink_color)
    return ax


def _trajectory_viewport(
    selected: Sequence[structure.AtomsData],
    cam: geometry.Camera,
) -> tuple[float, float, float, float]:
    """Computes a shared projected 2D viewport across trajectory frames."""
    chunks: list[np.ndarray] = []
    for atoms in selected:
        if len(atoms) == 0:
            continue
        pivot = (
            0.5 * (atoms.cell[0] + atoms.cell[1] + atoms.cell[2])
            if atoms.cell is not None
            else np.mean(atoms.positions, axis=0)
        )
        proj_span = geometry.scene_projection_span(
            atoms.positions, cam, center=pivot, cell=atoms.cell
        )
        xy, _ = geometry.project_points(
            atoms.positions, cam, center=pivot, span=proj_span
        )
        chunks.append(xy)
        if atoms.cell is not None:
            c2d, _, _ = geometry.cell_corners_projected(
                atoms.cell, cam, center=pivot, span=proj_span
            )
            chunks.append(c2d)
    all_pts = np.vstack(chunks)
    margin = 1.45
    return (
        float(np.min(all_pts[:, 0])) - margin,
        float(np.max(all_pts[:, 0])) + margin,
        float(np.min(all_pts[:, 1])) - margin,
        float(np.max(all_pts[:, 1])) + margin,
    )


def _resolve_animation_frames(
    traj: trajectory.Trajectory | str | pathlib.Path,
    stride: int,
    ping_pong: bool,
) -> tuple[list[structure.AtomsData], list[int]]:
    """Coerces a trajectory source and builds playback frame indices."""
    traj_obj = (
        traj
        if isinstance(traj, trajectory.Trajectory)
        else loader.load_trajectory(traj)
    )
    selected = list(traj_obj.frames[:: max(1, stride)])
    if not selected or all(len(frame) == 0 for frame in selected):
        raise exceptions.StructureError("Trajectory has no frames to animate.")
    seq_indices = list(range(len(selected)))
    if ping_pong and len(selected) > 2:
        seq_indices.extend(range(len(selected) - 2, 0, -1))
    return selected, seq_indices


def animate_trajectory(
    traj: trajectory.Trajectory | str | pathlib.Path,
    out_path: str | pathlib.Path,
    fps: int = 8,
    stride: int = 1,
    camera: geometry.Camera | str | None = None,
    palette: str | Mapping[str, str] = "xkcd",
    preset: str | theme.ThemePreset = "classic",
    *,
    ping_pong: bool = False,
    show_cell: bool | str = True,
    show_hbonds: bool | str = False,
    figsize: tuple[float, float] = (4.8, 4.2),
    dpi: int = 110,
    title: str | None = None,
) -> pathlib.Path:
    """Renders an xkcd-styled animated GIF across ``Trajectory`` frames.

    Args:
      traj: ``Trajectory`` object, file path, or bundled sample filename (for
        example, ``"sn2_neb.xyz"`` or ``"cu_md.lammpstrj"``).
      out_path: Destination ``.gif`` file path.
      fps: Playback speed in frames per second.
      stride: Frame subsampling stride (``1`` keeps every frame).
      camera: ``Camera`` instance or preset string.
      palette: Element color palette name or ``{symbol: hex}`` mapping.
      preset: Visual theme preset name or ``ThemePreset``.
      ping_pong: If ``True``, appends reversed interior frames for seamless
        forward-and-back looping (ideal for NEB reaction paths).
      show_cell: Whether to render the periodic unit cell when present.
      show_hbonds: Whether to overlay dashed geometric ``D-H...A`` hydrogen
        bonds on every frame (``True`` or a hex color string).
      figsize: Matplotlib figure size ``(width, height)`` in inches.
      dpi: Frame rasterization resolution in dots per inch.
      title: Optional heading prefix (frame counter is appended automatically).

    Returns:
      ``pathlib.Path`` pointing to the saved looping GIF file.
    """
    if util.find_spec("PIL") is None:
        raise exceptions.OptionalDependencyError(
            "GIF animation requires 'pillow'. Install via: "
            "pip install 'xkcd-matchem[animation]'"
        )

    selected, seq_indices = _resolve_animation_frames(traj, stride, ping_pong)
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cam = geometry.resolve_camera(camera, cell=selected[0].cell)
    viewport = _trajectory_viewport(selected, cam)
    preset_obj = theme.get_preset(preset)
    prefix = f"{title} — " if title else ""
    with theme.xkcd_style(preset=preset):
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        try:
            fig.patch.set_facecolor(preset_obj.figure_facecolor)
            fig.patch.set_edgecolor(preset_obj.figure_facecolor)
            fig.patch.set_sketch_params(0.0, 0.0, 0.0)

            def _update(seq_pos: int) -> tuple[()]:
                frame_idx = seq_indices[seq_pos]
                ax.clear()
                fig.patch.set_facecolor(preset_obj.figure_facecolor)
                fig.patch.set_edgecolor(preset_obj.figure_facecolor)
                fig.patch.set_sketch_params(0.0, 0.0, 0.0)
                ax.set_facecolor(preset_obj.axes_facecolor)
                ax.patch.set_sketch_params(0.0, 0.0, 0.0)
                structure3d.render_structure_3d(
                    selected[frame_idx],
                    ax=ax,
                    camera=cam,
                    palette=palette,
                    show_cell=show_cell,
                    show_hbonds=show_hbonds,
                )
                for ax_item in fig.get_axes():
                    ax_item.patch.set_sketch_params(0.0, 0.0, 0.0)
                ax.set_xlim(viewport[0], viewport[1])
                ax.set_ylim(viewport[2], viewport[3])
                ax.set_aspect("equal", adjustable="box")
                ax.set_title(
                    f"{prefix}Frame {frame_idx + 1}/{len(selected)}",
                    color=preset_obj.ink_color,
                )
                return ()

            anim = animation.FuncAnimation(
                fig,
                _update,
                frames=len(seq_indices),
                interval=int(1000 / max(1, fps)),
            )
            writer = animation.PillowWriter(fps=fps)
            anim.save(
                str(out),
                writer=writer,
                dpi=dpi,
                savefig_kwargs={
                    "facecolor": preset_obj.figure_facecolor,
                    "edgecolor": preset_obj.figure_facecolor,
                },
            )
        finally:
            plt.close(fig)
    return out
