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
"""Reaction coordinate diagrams, catalytic cycles, and NEB barrier plots."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import math
import pathlib
from typing import Any

from matplotlib import axes as maxes
from matplotlib import colors as mcolors
from matplotlib import figure as mfigure
from matplotlib import pyplot as plt
import numpy as np
from scipy import interpolate

from xkcd_matchem.core import exceptions
from xkcd_matchem.core import geometry
from xkcd_matchem.core import structure
from xkcd_matchem.core import trajectory
from xkcd_matchem.io import loader
from xkcd_matchem.render import structure2d
from xkcd_matchem.style import layout
from xkcd_matchem.style import palettes
from xkcd_matchem.style import theme


@dataclasses.dataclass(frozen=True)
class _PathwaySpec:
    """Normalized stationary-state pathway specification for profile plots."""

    xs: np.ndarray
    energies: np.ndarray
    label: str | None
    state_labels: Sequence[str] | None
    color: str
    linestyle: str


@dataclasses.dataclass(frozen=True)
class _CycleStepSpec:
    """Normalized catalytic intermediate and elementary-step metadata."""

    formula: str
    delta_g: float | None
    unit: str
    step_label: str | None
    in_items: tuple[str, ...]
    out_items: tuple[str, ...]


def _is_local_peak(y_vals: np.ndarray, idx: int) -> bool:
    """Returns whether state ``idx`` is a local energy maximum."""
    if len(y_vals) < 2:
        return False
    if idx == 0:
        return bool(y_vals[0] > y_vals[1])
    if idx == len(y_vals) - 1:
        return bool(y_vals[-1] > y_vals[-2])
    return bool(
        y_vals[idx] >= y_vals[idx - 1] and y_vals[idx] >= y_vals[idx + 1]
    )


def _draw_barrier_span(
    ax: maxes.Axes,
    xs: np.ndarray,
    y_vals: np.ndarray,
    ref_idx: int,
    peak_idx: int,
    unit: str,
    barrier_col: str,
    bg_color: str,
    sw: theme.StrokeHierarchy,
    *,
    x_offset: float = 0.0,
) -> None:
    """Draws one activation-energy arrow and badge between minimum and peak."""
    e_ref = float(y_vals[ref_idx])
    e_act = float(y_vals[peak_idx] - e_ref)
    ink_col = str(plt.rcParams.get("axes.edgecolor", palettes.INK))
    x_arrow = float(xs[peak_idx]) + float(x_offset)
    ax.annotate(
        "",
        xy=(x_arrow, y_vals[peak_idx]),
        xytext=(x_arrow, e_ref),
        arrowprops={"arrowstyle": "<->", "color": ink_col, "lw": sw.leader},
    )
    ref_line = ax.plot(
        [xs[ref_idx] + 0.22, x_arrow + 0.10],
        [e_ref, e_ref],
        color=barrier_col,
        linestyle=":",
        lw=sw.guide,
    )[0]
    ref_line.set_sketch_params(0.0, 0.0, 0.0)
    txt = ax.text(
        x_arrow,
        0.5 * (e_ref + y_vals[peak_idx]),
        f"Ea = {e_act:.2f} {unit}",
        color=ink_col,
        ha="center",
        va="center",
        fontsize=9.0,
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": bg_color,
            "edgecolor": "none",
            "alpha": 0.90,
        },
        zorder=6,
    )
    patch = txt.get_bbox_patch()
    if patch is not None:
        patch.set_sketch_params(0.0, 0.0, 0.0)


def _annotate_reaction_barrier(
    ax: maxes.Axes,
    xs: np.ndarray,
    y_vals: np.ndarray,
    unit: str,
    barrier_col: str,
    bg_color: str,
    sw: theme.StrokeHierarchy,
    *,
    x_offset: float = 0.0,
) -> None:
    """Draws global activation-energy arrow from preceding minimum to max."""
    peak_idx = int(np.argmax(y_vals))
    if not 0 < peak_idx < len(y_vals) - 1:
        return
    ref_idx = int(np.argmin(y_vals[:peak_idx]))
    _draw_barrier_span(
        ax,
        xs,
        y_vals,
        ref_idx,
        peak_idx,
        unit,
        barrier_col,
        bg_color,
        sw,
        x_offset=x_offset,
    )


def _annotate_elementary_barriers(
    ax: maxes.Axes,
    xs: np.ndarray,
    y_vals: np.ndarray,
    unit: str,
    barrier_col: str,
    bg_color: str,
    sw: theme.StrokeHierarchy,
) -> None:
    """Draws an Ea arrow for each interior barrier relative to prior min."""
    last_min = 0
    for k in range(1, len(y_vals) - 1):
        if y_vals[k] <= y_vals[k - 1] and y_vals[k] <= y_vals[k + 1]:
            last_min = k
        elif y_vals[k] > y_vals[k - 1] and y_vals[k] >= y_vals[k + 1]:
            _draw_barrier_span(
                ax, xs, y_vals, last_min, k, unit, barrier_col, bg_color, sw
            )
            last_min = k


def _draw_hermite_connectors(
    ax: maxes.Axes,
    xs: np.ndarray,
    y_vals: np.ndarray,
    color: str,
    linestyle: str,
    lw: float,
) -> None:
    """Connects stationary rungs with zero-slope cubic Hermite splines."""
    if len(y_vals) < 2:
        return
    t = np.linspace(0.0, 1.0, 40)
    blend = 3.0 * t * t - 2.0 * t * t * t
    for k in range(len(y_vals) - 1):
        x0 = float(xs[k]) + 0.22
        x1 = float(xs[k + 1]) - 0.22
        if x1 <= x0:
            x0, x1 = float(xs[k]), float(xs[k + 1])
        sx = x0 + (x1 - x0) * t
        sy = float(y_vals[k]) + float(y_vals[k + 1] - y_vals[k]) * blend
        ax.plot(
            sx,
            sy,
            color=color,
            linestyle=linestyle,
            lw=lw,
            alpha=0.80,
            zorder=2.6,
        )


def _draw_reaction_states(
    ax: maxes.Axes,
    xs: np.ndarray,
    y_vals: np.ndarray,
    labels: Sequence[str] | None,
    span: float,
    colors_and_fs: tuple[str, str, str, float],
    *,
    pathway_label: str | None = None,
    draw_labels: bool = True,
    skip_anchors: Sequence[tuple[float, float]] = (),
    rung_lw: float = 2.8,
) -> None:
    """Draws stationary-state energy rungs and haloed ink state labels."""
    line_col, ink_col, bg_col, lbl_fs = colors_and_fs
    for k, x_k in enumerate(xs):
        y_k = float(y_vals[k])
        ax.plot(
            [float(x_k) - 0.22, float(x_k) + 0.22],
            [y_k, y_k],
            color=line_col,
            lw=rung_lw,
            solid_capstyle="round",
            label=pathway_label if k == 0 else None,
            zorder=4.0,
        )
        if not draw_labels:
            continue
        if any(
            abs(float(x_k) - xp) < 0.08 and abs(y_k - yp) < 0.04 * span
            for xp, yp in skip_anchors
        ):
            continue
        lbl_txt = labels[k] if (labels and k < len(labels)) else f"S{k}"
        above = _is_local_peak(y_vals, k)
        y_text = y_k + 0.05 * span if above else y_k - 0.05 * span
        s_txt = ax.text(
            float(x_k),
            y_text,
            f"{lbl_txt}\n({y_k:+.2f})",
            ha="center",
            va="bottom" if above else "top",
            fontsize=lbl_fs,
            color=ink_col,
            bbox=theme.label_halo_bbox(bg_col, pad=0.06, alpha=0.86),
            zorder=5.5,
        )
        s_patch = s_txt.get_bbox_patch()
        if s_patch is not None:
            s_patch.set_sketch_params(0.0, 0.0, 0.0)


def _parse_additional_pathways(
    additional_pathways: Sequence[Mapping[str, Any]] | None,
    n_primary: int,
    series: Sequence[str],
    bg_color: str,
    ink_col: str,
) -> list[_PathwaySpec]:
    """Validates and normalizes comparative reaction pathways."""
    if not additional_pathways:
        return []
    alt_indices = (6, 3, 1, 2, 4, 0)
    specs: list[_PathwaySpec] = []
    max_x = max(float(n_primary - 1), 1.0)
    for idx, entry in enumerate(additional_pathways):
        if not isinstance(entry, Mapping) or "energies" not in entry:
            raise exceptions.StructureError(
                "Each entry in additional_pathways must be a Mapping with an "
                "'energies' key."
            )
        e_arr = np.asarray(entry["energies"], dtype=np.float64)
        if e_arr.ndim != 1 or e_arr.size < 2 or not np.all(np.isfinite(e_arr)):
            raise exceptions.StructureError(
                "Additional pathway 'energies' must be a finite 1D sequence "
                "with >= 2 states."
            )
        raw_xs = entry.get("xs", entry.get("x"))
        if raw_xs is not None:
            x_arr = np.asarray(raw_xs, dtype=np.float64)
            if x_arr.shape != e_arr.shape or not np.all(np.isfinite(x_arr)):
                raise exceptions.StructureError(
                    "Additional pathway 'xs' must match 'energies' length."
                )
        elif e_arr.size == n_primary:
            x_arr = np.arange(n_primary, dtype=np.float64)
        else:
            x_arr = np.linspace(0.0, max_x, e_arr.size, dtype=np.float64)
        p_idx = alt_indices[idx % len(alt_indices)] % len(series)
        raw_col = str(entry.get("color") or series[p_idx])
        col = theme.theme_series_color(raw_col, bg_color, ink_col)
        raw_lbl = entry.get("label")
        st_lbls = entry.get("labels")
        specs.append(
            _PathwaySpec(
                xs=x_arr,
                energies=e_arr,
                label=None if raw_lbl is None else str(raw_lbl),
                state_labels=(
                    [str(s) for s in st_lbls] if st_lbls is not None else None
                ),
                color=col,
                linestyle=str(entry.get("linestyle", "--")),
            )
        )
    return specs


def _pathway_global_barrier(
    xs: np.ndarray,
    y_vals: np.ndarray,
) -> tuple[float, float, float] | None:
    """Returns ``(ts_x, ts_y, ea_span)`` for the dominant interior barrier."""
    if len(y_vals) < 3:
        return None
    peak_idx = int(np.argmax(y_vals))
    if not 0 < peak_idx < len(y_vals) - 1:
        interior = [
            k for k in range(1, len(y_vals) - 1) if _is_local_peak(y_vals, k)
        ]
        if not interior:
            return None
        peak_idx = max(interior, key=lambda k: float(y_vals[k]))
    ref_idx = int(np.argmin(y_vals[:peak_idx]))
    return (
        float(xs[peak_idx]),
        float(y_vals[peak_idx]),
        float(y_vals[peak_idx] - y_vals[ref_idx]),
    )


def _annotate_ddg_barrier_shift(
    ax: maxes.Axes,
    prim_ts: tuple[float, float, float],
    alt_ts: tuple[float, float, float],
    unit: str,
    ink_col: str,
    bg_color: str,
    guide_col: str,
    sw: theme.StrokeHierarchy,
) -> None:
    """Annotates comparative barrier shift ``DeltaDelta G^ddagger`` in ink."""
    x1, y1, ea1 = prim_ts
    x2, y2, ea2 = alt_ts
    ddg = ea2 - ea1
    if abs(ddg) <= 1e-6 or abs(y2 - y1) <= 1e-6:
        return
    if abs(x2 - x1) < 0.08:
        x_arr = x1 + 0.15
        x_txt = x1 + 0.25
        ha = "left"
    else:
        g_ln = ax.plot(
            [x1, x2],
            [y1, y1],
            color=guide_col,
            linestyle=":",
            lw=sw.guide,
            zorder=2.2,
        )[0]
        g_ln.set_sketch_params(0.0, 0.0, 0.0)
        x_arr = x2
        x_txt = x2 + 0.14
        ha = "left"
    ax.annotate(
        "",
        xy=(x_arr, y2),
        xytext=(x_arr, y1),
        arrowprops={"arrowstyle": "<->", "color": ink_col, "lw": sw.leader},
    )
    theme.place_halo_text(
        ax,
        x_txt,
        0.5 * (y1 + y2),
        f"$\\Delta\\Delta G^\\ddagger$ = {ddg:+.2f} {unit}",
        color=ink_col,
        bg_color=bg_color,
        fontsize=8.8,
        ha=ha,
        va="center",
        pad=0.14,
        alpha=0.92,
        zorder=6.4,
    )


def _render_profile_overlays(
    ax: maxes.Axes,
    xs: np.ndarray,
    y_vals: np.ndarray,
    alt_specs: Sequence[_PathwaySpec],
    unit: str,
    mode_key: str,
    cols: tuple[str, str, str, str],
    sw: theme.StrokeHierarchy,
) -> None:
    """Draws global/elementary Ea arrows and comparative DeltaDelta G shifts."""
    prim_ts = _pathway_global_barrier(xs, y_vals)
    alt_ts = (
        _pathway_global_barrier(alt_specs[0].xs, alt_specs[0].energies)
        if alt_specs
        else None
    )
    if len(y_vals) >= 3 and mode_key == "global":
        off = (
            -0.12
            if (
                prim_ts is not None
                and alt_ts is not None
                and abs(prim_ts[0] - alt_ts[0]) < 0.08
            )
            else 0.0
        )
        _annotate_reaction_barrier(
            ax, xs, y_vals, unit, cols[0], cols[2], sw, x_offset=off
        )
    elif len(y_vals) >= 3 and mode_key == "elementary":
        _annotate_elementary_barriers(
            ax, xs, y_vals, unit, cols[0], cols[2], sw
        )
    if mode_key != "none" and prim_ts is not None and alt_ts is not None:
        _annotate_ddg_barrier_shift(
            ax, prim_ts, alt_ts, unit, cols[1], cols[2], cols[3], sw
        )


def plot_reaction_profile(
    energies: Sequence[float] | np.ndarray,
    labels: Sequence[str] | None = None,
    ax: maxes.Axes | None = None,
    unit: str = "eV",
    barriers: bool = True,
    smooth_connect: bool = True,
    color: str | None = None,
    palette: str | Sequence[str] = "okabe_ito",
    preset: str | theme.ThemePreset = "classic",
    title: str | None = None,
    *,
    barrier_mode: str = "global",
    pathway_label: str | None = None,
    additional_pathways: Sequence[Mapping[str, Any]] | None = None,
) -> maxes.Axes:
    r"""Plots stationary-state reaction energy surfaces and barriers.

    Renders discrete Born-Oppenheimer or Gibbs stationary points (reactants,
    intermediates, transition states, and products) connected by zero-slope
    cubic Hermite interpolation splines on a shared reaction coordinate scale.
    In ``"global"`` mode, the effective activation span is evaluated from the
    lowest preceding intermediate to the highest interior transition state,

    .. math::

        \Delta G^\ddagger = G_{\mathrm{TS,max}}
        - \min_{i < i_{\mathrm{TS}}} G_i,

    following the energetic-span convention (Kozuch & Shaik, *Acc. Chem. Res.*
    **44**, 101-110 (2011)). When ``additional_pathways`` are supplied (e.g.,
    catalyzed vs. uncatalyzed surfaces), all pathways share one unified energy
    and coordinate frame and the barrier modification
    :math:`\Delta\Delta G^\ddagger = \Delta G^\ddagger_{\mathrm{alt}} -
    \Delta G^\ddagger_{\mathrm{ref}}` is annotated in theme ink.

    Assumptions & Validity:
      Energies must represent consistent thermodynamic or electronic reference
      states in ``unit`` (e.g., ``"eV"``, ``"kJ/mol"``, or ``"kcal/mol"``).
      Smooth cubic connectors are schematic minimum-energy-path guides between
      stationary points; use :func:`plot_neb` for explicit 3N coordinate paths.

    Args:
      energies: 1D sequence of primary-pathway relative energies in ``unit``.
      labels: Optional stationary-point labels matching ``energies``.
      ax: Optional target Matplotlib ``Axes``.
      unit: Energy unit string displayed on the vertical axis and badges.
      barriers: Whether to annotate activation-energy spans.
      smooth_connect: Connect consecutive stationary rungs with Hermite curves.
      color: Optional primary-pathway stroke color override.
      palette: Series palette name or sequence of hex colors.
      preset: Visual theme preset name or ``ThemePreset``.
      title: Optional plot heading.
      barrier_mode: ``"global"``, ``"elementary"``, or ``"none"``.
      pathway_label: Optional legend label for the primary energy surface.
      additional_pathways: Optional sequence of comparative pathway dicts with
        keys ``"energies"`` (required), ``"label"``, ``"labels"``, ``"color"``,
        ``"linestyle"`` (default ``"--"``), and optional ``"xs"``.

    Returns:
      Styled Matplotlib ``Axes`` containing the reaction energy profile.

    Raises:
      StructureError: If ``barrier_mode`` or ``additional_pathways`` is invalid.
    """
    mode_key = "none" if not barriers else barrier_mode.strip().lower()
    if mode_key not in ("global", "elementary", "none"):
        raise exceptions.StructureError(
            f"Unsupported barrier_mode {barrier_mode!r}. "
            "Use 'global', 'elementary', or 'none'."
        )
    y_vals = np.asarray(energies, dtype=np.float64)
    ink_col = theme.get_preset(preset).ink_color
    bg_col = theme.get_preset(preset).axes_facecolor
    series = palettes.get_palette(palette)
    line_col = theme.theme_series_color(
        series[5 % len(series)] if color is None else color, bg_col, ink_col
    )
    alt_specs = _parse_additional_pathways(
        additional_pathways, len(y_vals), series, bg_col, ink_col
    )
    all_y = np.concatenate([y_vals, *(sp.energies for sp in alt_specs)])
    span = max(float(np.ptp(all_y)), 0.5)
    sw = theme.stroke_weights(preset)

    with theme.xkcd_style(preset=preset):
        if ax is None:
            _, ax = plt.subplots(
                figsize=(7.0 if alt_specs else 6.4, 4.3 if alt_specs else 4.2)
            )
        theme.style_existing_axes(ax, preset=preset)
        xs = np.arange(len(y_vals), dtype=np.float64)
        if smooth_connect:
            _draw_hermite_connectors(ax, xs, y_vals, line_col, "--", sw.overlay)
            for sp in alt_specs:
                _draw_hermite_connectors(
                    ax, sp.xs, sp.energies, sp.color, sp.linestyle, sw.overlay
                )

        lbl_fs = (
            7.8
            if (
                len(y_vals) >= 7
                or bool(labels and max(len(str(s)) for s in labels) > 14)
            )
            else 9.2
        )
        _draw_reaction_states(
            ax,
            xs,
            y_vals,
            labels,
            span,
            (line_col, ink_col, bg_col, lbl_fs),
            pathway_label=pathway_label,
        )
        for sp in alt_specs:
            _draw_reaction_states(
                ax,
                sp.xs,
                sp.energies,
                sp.state_labels,
                span,
                (sp.color, ink_col, bg_col, max(7.8, lbl_fs - 0.4)),
                pathway_label=sp.label,
                draw_labels=sp.state_labels is not None,
                skip_anchors=list(
                    zip(xs.tolist(), y_vals.tolist(), strict=True)
                ),
                rung_lw=2.3,
            )
        _render_profile_overlays(
            ax,
            xs,
            y_vals,
            alt_specs,
            unit,
            mode_key,
            (
                theme.theme_series_color(
                    series[6 % len(series)], bg_col, ink_col
                ),
                ink_col,
                bg_col,
                theme.guide_color(preset),
            ),
            sw,
        )
        has_leg = pathway_label is not None or any(
            sp.label is not None for sp in alt_specs
        )
        ax.set_ylim(
            float(np.min(all_y)) - (0.38 if lbl_fs < 8.5 else 0.30) * span,
            float(np.max(all_y))
            + ((0.38 if lbl_fs < 8.5 else 0.30) + (0.14 if has_leg else 0.02))
            * span,
        )
        ax.set_xlim(
            -0.55,
            max(
                [
                    float(len(y_vals) - 1),
                    *(float(np.max(s.xs)) for s in alt_specs),
                ]
            )
            + (0.85 if alt_specs else 0.65),
        )
        ax.set_xticks([])
        ax.set_xlabel("Reaction Coordinate")
        ax.set_ylabel(f"Relative Energy ({unit})")
        if has_leg:
            theme.style_legend(
                ax,
                ink_col,
                bg_col,
                loc="upper right",
                frameon=True,
                fontsize=8.4,
            )
        theme.apply_xkcd_spines(ax, preset=preset)
        if title:
            ax.set_title(title, color=ink_col)
        layout.avoid_text_overlaps(ax, clamp_to_axes=True)
    return ax


def _neb_coordinates(
    source: trajectory.Trajectory | Sequence[float] | np.ndarray,
    n_img: int,
) -> np.ndarray:
    """Computes normalized 3N path-length coordinates in ``[0, 1]``."""
    if not isinstance(source, trajectory.Trajectory) or n_img < 2:
        return np.linspace(0.0, 1.0, n_img)
    frames = source.frames
    if len(frames) != n_img:
        return np.linspace(0.0, 1.0, n_img)
    n_atoms = len(frames[0])
    if any(len(frame) != n_atoms for frame in frames):
        return np.linspace(0.0, 1.0, n_img)
    cum = np.zeros(n_img, dtype=np.float64)
    for idx in range(1, n_img):
        prev_f, curr_f = frames[idx - 1], frames[idx]
        disp = curr_f.positions - prev_f.positions
        if curr_f.cell is not None and any(curr_f.pbc):
            disp = geometry.minimum_image_vector(disp, curr_f.cell, curr_f.pbc)
        cum[idx] = cum[idx - 1] + float(np.linalg.norm(disp))
    if cum[-1] <= 1e-12:
        return np.linspace(0.0, 1.0, n_img)
    return np.asarray(cum / cum[-1], dtype=np.float64)


def plot_neb(
    source: trajectory.Trajectory | Sequence[float] | np.ndarray,
    ax: maxes.Axes | None = None,
    unit: str = "eV",
    annotate_ts: bool = True,
    color: str | None = None,
    palette: str | Sequence[str] = "okabe_ito",
    preset: str | theme.ThemePreset = "classic",
    title: str | None = None,
) -> maxes.Axes:
    """Plots a shape-preserving spline-interpolated NEB barrier curve."""
    if isinstance(source, trajectory.Trajectory):
        energies = source.energy_profile(relative=True, unit=unit)
    else:
        raw = np.asarray(source, dtype=np.float64)
        energies = raw - raw[0]

    series = palettes.get_palette(palette)
    line_col = series[6 % len(series)] if color is None else color
    preset_obj = theme.get_preset(preset)
    ink_col = preset_obj.ink_color
    sw = theme.stroke_weights(preset)
    n_img = len(energies)
    xi = _neb_coordinates(source, n_img)
    with theme.xkcd_style(preset=preset):
        if ax is None:
            _, ax = plt.subplots(figsize=(6.4, 4.2))
        else:
            theme.style_existing_axes(ax, preset=preset)
        if n_img >= 3 and bool(np.all(np.diff(xi) > 1e-12)):
            spline = interpolate.PchipInterpolator(xi, energies)
            x_fine = np.linspace(0.0, 1.0, 120)
            y_fine = spline(x_fine)
            ax.plot(
                x_fine, y_fine, color=line_col, lw=sw.primary, label="NEB MEP"
            )
        else:
            ax.plot(xi, energies, color=line_col, lw=sw.primary)
        ax.scatter(
            xi,
            energies,
            s=58,
            facecolor=preset_obj.axes_facecolor,
            edgecolor=line_col,
            linewidth=sw.primary,
            zorder=5,
            label="NEB Images",
        )
        if annotate_ts and n_img >= 3:
            ts_idx = int(np.argmax(energies))
            ann = ax.annotate(
                f"TS: {energies[ts_idx]:+.2f} {unit}",
                xy=(xi[ts_idx], energies[ts_idx]),
                xytext=(
                    xi[ts_idx],
                    energies[ts_idx] + 0.14 * max(float(np.ptp(energies)), 0.2),
                ),
                ha="center",
                color=ink_col,
                bbox=theme.label_halo_bbox(
                    preset_obj.axes_facecolor, pad=0.10, alpha=0.86
                ),
                arrowprops={
                    "arrowstyle": "->",
                    "color": ink_col,
                    "lw": sw.leader,
                },
            )
            patch = ann.get_bbox_patch()
            if patch is not None:
                patch.set_sketch_params(0.0, 0.0, 0.0)
        z_line = ax.axhline(
            0.0, color=theme.guide_color(preset), linestyle="--", lw=sw.guide
        )
        z_line.set_sketch_params(0.0, 0.0, 0.0)
        span = max(float(np.ptp(energies)), 0.4)
        ax.set_ylim(
            float(np.min(energies)) - 0.15 * span,
            float(np.max(energies)) + 0.28 * span,
        )
        ax.set_xlabel("Normalized Reaction Coordinate")
        ax.set_ylabel(f"Relative Energy ({unit})")
        theme.apply_xkcd_spines(ax, preset=preset)
        if title:
            ax.set_title(title, color=ink_col)
        layout.avoid_text_overlaps(ax, clamp_to_axes=True)
    return ax


def _coerce_scheme_mols(
    items: (
        structure.AtomsData
        | str
        | pathlib.Path
        | Sequence[structure.AtomsData | str | pathlib.Path]
    ),
) -> list[structure.AtomsData]:
    """Coerces single or sequence reaction participants to ``AtomsData``."""
    seq = (
        [items]
        if isinstance(items, (structure.AtomsData, str, pathlib.Path))
        else list(items)
    )
    if not seq:
        raise exceptions.StructureError(
            "Reaction scheme requires at least one reactant and product."
        )
    out: list[structure.AtomsData] = []
    for item in seq:
        if isinstance(item, structure.AtomsData):
            out.append(item)
        else:
            loaded = loader.load(item)
            if not isinstance(loaded, structure.AtomsData):
                raise exceptions.StructureError(
                    f"Expected AtomsData, got {type(loaded).__name__}."
                )
            out.append(loaded)
    return out


def _estimate_condition_len(
    conditions_above: str | None,
    conditions_below: str | None,
) -> int:
    """Estimates plain character length of condition text for arrow width."""
    lengths = [0]
    for raw in (conditions_above, conditions_below):
        if not raw:
            continue
        cleaned = (
            raw.replace("$", "")
            .replace("\\mathrm{", "")
            .replace("\\circ", "o")
            .replace("{", "")
            .replace("}", "")
            .replace("\\,", " ")
            .replace("\\ ", " ")
            .replace("_", "")
            .replace("^", "")
        )
        lengths.append(len(cleaned))
    return max(lengths)


def _draw_xkcd_reaction_arrow(
    ax: maxes.Axes,
    x0: float,
    x1: float,
    arrow_key: str,
    ink_col: str,
    lw: float,
) -> None:
    """Draws hand-inked forward or equilibrium arrow matching skeletal lw."""
    head_l = min(0.38, 0.14 * max(x1 - x0, 1.0))
    head_h = 0.56 * head_l
    if arrow_key == "<=>":
        y_top, y_bot = 0.14, -0.14
        ax.plot(
            [x0, x1, x1 - head_l],
            [y_top, y_top, y_top + head_h],
            color=ink_col,
            lw=lw,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3,
        )
        ax.plot(
            [x1, x0, x0 + head_l],
            [y_bot, y_bot, y_bot - head_h],
            color=ink_col,
            lw=lw,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3,
        )
        return
    ax.plot(
        [x0, x1],
        [0.0, 0.0],
        color=ink_col,
        lw=lw,
        solid_capstyle="round",
        zorder=3,
    )
    ax.plot(
        [x1 - head_l, x1, x1 - head_l],
        [head_h, 0.0, -head_h],
        color=ink_col,
        lw=lw,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=3,
    )


def _layout_scheme_participants(
    r_proj: list[Any],
    p_proj: list[Any],
    arrow_len: float,
    plus_gap: float = 1.65,
    arrow_pad: float = 0.90,
) -> tuple[list[float], list[float], list[float], float, float, float]:
    """Computes horizontal Angstrom anchors for reactants, ``+``, and arrow."""
    x_cur = 0.0
    r_offs: list[float] = []
    plus_xs: list[float] = []
    for idx, proj in enumerate(r_proj):
        if idx > 0:
            plus_xs.append(x_cur + 0.5 * plus_gap)
            x_cur += plus_gap
        r_offs.append(x_cur)
        x_cur += max(float(proj[5][0]), 0.8)

    a_x0 = x_cur + arrow_pad
    a_x1 = a_x0 + arrow_len
    x_cur = a_x1 + arrow_pad

    p_offs: list[float] = []
    for idx, proj in enumerate(p_proj):
        if idx > 0:
            plus_xs.append(x_cur + 0.5 * plus_gap)
            x_cur += plus_gap
        p_offs.append(x_cur)
        x_cur += max(float(proj[5][0]), 0.8)
    return r_offs, p_offs, plus_xs, a_x0, a_x1, max(x_cur, 4.0)


def _draw_scheme_group(
    ax: maxes.Axes,
    mols: Sequence[structure.AtomsData],
    projs: list[Any],
    offsets: list[float],
    metrics: tuple[float, float, float, float],
    lw_scale: float,
    palette: str,
) -> tuple[list[float], list[float]]:
    """Draws one side of molecules and returns accumulated ``(xs, ys)``."""
    x_vals: list[float] = []
    y_vals: list[float] = []
    for mol, proj, x_off in zip(mols, projs, offsets, strict=True):
        bx0, bx1, by0, by1 = structure2d.draw_projected_molecule_2d(
            ax,
            mol,
            proj,
            offset=(x_off, 0.0),
            metrics=metrics,
            lw_scale=lw_scale,
            palette=palette,
        )
        x_vals.extend((bx0, bx1))
        y_vals.extend((by0, by1))
    return x_vals, y_vals


def _render_scheme_arrows_and_labels(
    ax: maxes.Axes,
    plus_xs: Sequence[float],
    arrow_span: tuple[float, float, str],
    conditions: tuple[str | None, str | None],
    ink_col: str,
    fs: float,
    lw_scale: float,
) -> None:
    """Draws ``+`` separators, xkcd reaction arrow, and above/below text."""
    for x_plus in plus_xs:
        ax.text(
            x_plus,
            0.0,
            "+",
            ha="center",
            va="center",
            fontsize=fs * 1.28,
            color=ink_col,
            zorder=4,
        )
    a_x0, a_x1, arrow_key = arrow_span
    _draw_xkcd_reaction_arrow(
        ax, a_x0, a_x1, arrow_key, ink_col, 1.85 * lw_scale
    )
    mid_a = 0.5 * (a_x0 + a_x1)
    cond_fs = max(8.2, 0.96 * fs)
    cond_above, cond_below = conditions
    if cond_above:
        ax.text(
            mid_a,
            0.34,
            cond_above,
            ha="center",
            va="bottom",
            fontsize=cond_fs,
            color=ink_col,
        )
    if cond_below:
        ax.text(
            mid_a,
            -0.34,
            cond_below,
            ha="center",
            va="top",
            fontsize=cond_fs,
            color=ink_col,
        )


def _draw_scheme_canvas(
    ax: maxes.Axes,
    groups: tuple[
        list[structure.AtomsData],
        list[structure.AtomsData],
        list[Any],
        list[Any],
    ],
    scheme_layout: tuple[
        list[float], list[float], list[float], float, float, float
    ],
    max_h: float,
    style_cfg: tuple[str, str | None, str | None, str, str],
) -> None:
    """Renders molecules, hand-drawn arrow, and bounds onto unified axes."""
    r_mols, p_mols, r_proj, p_proj = groups
    r_offs, p_offs, plus_xs, a_x0, a_x1, total_w = scheme_layout
    arrow_key, cond_above, cond_below, ink_col, palette = style_cfg
    raw_m = structure2d.resolve_span_label_metrics(
        ax, total_w, max_h, pad=0.75
    )
    metrics = raw_m[:4]
    lw_scale = float(np.clip(raw_m[4] / 24.0, 0.74, 1.0))
    r_bounds = _draw_scheme_group(
        ax, r_mols, r_proj, r_offs, metrics, lw_scale, palette
    )
    p_bounds = _draw_scheme_group(
        ax, p_mols, p_proj, p_offs, metrics, lw_scale, palette
    )
    _render_scheme_arrows_and_labels(
        ax,
        plus_xs,
        (a_x0, a_x1, arrow_key),
        (cond_above, cond_below),
        ink_col,
        raw_m[0],
        lw_scale,
    )
    x_all = [0.0, total_w, *r_bounds[0], *p_bounds[0]]
    y_all = [-1.1, 1.1, *r_bounds[1], *p_bounds[1]]
    ax.set_xlim(min(x_all) - 0.75, max(x_all) + 0.75)
    ax.set_ylim(min(y_all) - 0.85, max(y_all) + 0.85)
    ax.set_aspect("equal")
    ax.set_axis_off()


def plot_reaction_scheme(
    reactants: (
        structure.AtomsData
        | str
        | pathlib.Path
        | Sequence[structure.AtomsData | str | pathlib.Path]
    ),
    products: (
        structure.AtomsData
        | str
        | pathlib.Path
        | Sequence[structure.AtomsData | str | pathlib.Path]
    ),
    *,
    conditions_above: str | None = None,
    conditions_below: str | None = None,
    arrow: str = "->",
    ax: maxes.Axes | None = None,
    palette: str = "xkcd",
    preset: str | theme.ThemePreset = "classic",
    title: str | None = None,
) -> maxes.Axes:
    """Draws an xkcd-style 2D skeletal chemical reaction equation scheme.

    All participants render inside a single unified Angstrom coordinate space
    so ring sizes, bond lengths, and stroke weights stay strictly consistent
    across reactants and products.

    Args:
      reactants: Reactant molecule or sequence of reactant structures/paths.
      products: Product molecule or sequence of product structures/paths.
      conditions_above: Optional reagents/catalyst text above reaction arrow.
      conditions_below: Optional temperature/solvent text below arrow.
      arrow: ``"->"`` for forward or ``"<=>"`` for equilibrium double arrow.
      ax: Optional host Matplotlib ``Axes``.
      palette: Element coloring scheme for 2D heteroatom labels.
      preset: Visual theme preset name or ``ThemePreset``.
      title: Optional scheme heading.

    Returns:
      Matplotlib ``Axes`` containing the horizontal reaction equation.
    """
    r_mols = _coerce_scheme_mols(reactants)
    p_mols = _coerce_scheme_mols(products)
    arrow_key = arrow.strip()
    if arrow_key not in ("->", "<=>"):
        raise exceptions.StructureError(
            f"Unsupported reaction arrow {arrow!r}. Use '->' or '<=>'."
        )
    r_proj = [structure2d.project_molecule_2d(m) for m in r_mols]
    p_proj = [structure2d.project_molecule_2d(m) for m in p_mols]
    cond_len = _estimate_condition_len(conditions_above, conditions_below)
    scheme_layout = _layout_scheme_participants(
        r_proj, p_proj, max(3.2, 0.28 * float(cond_len) + 1.1)
    )
    max_h = max([float(p[5][1]) for p in r_proj + p_proj] + [2.4])

    preset_obj = theme.get_preset(preset)
    with theme.xkcd_style(preset=preset):
        if ax is None:
            n_parts = len(r_mols) + len(p_mols)
            fig_w = max(7.4, min(14.0, 0.45 * scheme_layout[5] + 1.5 * n_parts))
            _, ax = plt.subplots(figsize=(fig_w, 3.6))
        theme.style_existing_axes(ax, preset=preset)
        _draw_scheme_canvas(
            ax,
            (r_mols, p_mols, r_proj, p_proj),
            scheme_layout,
            max_h,
            (
                arrow_key,
                conditions_above,
                conditions_below,
                preset_obj.ink_color,
                palette,
            ),
        )
        for txt_art in ax.texts:
            txt_art.set_color(
                layout.ensure_wcag_contrast(
                    mcolors.to_hex(txt_art.get_color()),
                    preset_obj.axes_facecolor,
                    min_contrast=4.0,
                )
            )
        if title:
            ax.set_title(title, color=preset_obj.ink_color)
        layout.avoid_text_overlaps(ax, clamp_to_axes=False)
    return ax


def _coerce_transfer_tokens(raw_val: Any) -> list[str]:
    """Normalizes single or multi-species transfer entries into strings."""
    if raw_val is None:
        return []
    if isinstance(raw_val, str):
        tok = raw_val.strip()
        return [tok] if tok else []
    if isinstance(raw_val, Sequence):
        joined = " + ".join(
            str(x).strip() for x in raw_val if str(x).strip()
        )
        return [joined] if joined else []
    tok = str(raw_val).strip()
    return [tok] if tok else []


def _parse_catalytic_cycle_steps(
    steps: Sequence[str | Mapping[str, Any]],
    transfers: Sequence[Mapping[str, Any]] | None,
) -> list[_CycleStepSpec]:
    """Validates catalytic cycle steps and associates step transfer arrows."""
    if isinstance(steps, (str, bytes)) or len(steps) < 2:
        raise exceptions.StructureError(
            "plot_catalytic_cycle requires at least 2 catalytic intermediates."
        )
    n_steps = len(steps)
    in_map: list[list[str]] = [[] for _ in range(n_steps)]
    out_map: list[list[str]] = [[] for _ in range(n_steps)]
    parsed_base: list[tuple[str, float | None, str, str | None]] = []

    for idx, entry in enumerate(steps):
        if isinstance(entry, str):
            formula = entry.strip()
            dg_val: float | None = None
            unit = "eV"
            step_lbl: str | None = None
        elif isinstance(entry, Mapping):
            raw_f = entry.get(
                "label", entry.get("formula", entry.get("name", ""))
            )
            formula = str(raw_f).strip()
            raw_dg = entry.get("delta_g", entry.get("dg"))
            dg_val = None if raw_dg is None else float(raw_dg)
            unit = str(entry.get("unit", "eV"))
            raw_sl = entry.get("step_label", entry.get("reaction"))
            step_lbl = None if raw_sl is None else str(raw_sl).strip()
            in_map[idx].extend(_coerce_transfer_tokens(entry.get("in")))
            out_map[idx].extend(_coerce_transfer_tokens(entry.get("out")))
        else:
            raise exceptions.StructureError(
                f"Invalid catalytic cycle step at index {idx}: {entry!r}."
            )
        if not formula:
            raise exceptions.StructureError(
                f"Catalytic intermediate label at step {idx} cannot be empty."
            )
        parsed_base.append((formula, dg_val, unit, step_lbl))

    if transfers is not None:
        for t_entry in transfers:
            if not isinstance(t_entry, Mapping) or "step" not in t_entry:
                raise exceptions.StructureError(
                    "Each transfer entry must be a Mapping containing 'step'."
                )
            s_idx = int(t_entry["step"])
            if not 0 <= s_idx < n_steps:
                raise exceptions.StructureError(
                    f"Transfer step index {s_idx} out of range [0, {n_steps})."
                )
            in_map[s_idx].extend(_coerce_transfer_tokens(t_entry.get("in")))
            out_map[s_idx].extend(_coerce_transfer_tokens(t_entry.get("out")))

    return [
        _CycleStepSpec(
            formula=base[0],
            delta_g=base[1],
            unit=base[2],
            step_label=base[3],
            in_items=tuple(in_map[k]),
            out_items=tuple(out_map[k]),
        )
        for k, base in enumerate(parsed_base)
    ]


def _draw_polyline_arrow(
    ax: maxes.Axes,
    xs: np.ndarray,
    ys: np.ndarray,
    color: str,
    lw: float,
    head_len: float,
    zorder: float,
) -> None:
    """Draws a curved shaft and open hand-inked arrowhead at tip."""
    ax.plot(
        xs,
        ys,
        color=color,
        lw=lw,
        solid_capstyle="round",
        zorder=zorder,
    )
    dx = float(xs[-1] - xs[-2])
    dy = float(ys[-1] - ys[-2])
    norm = math.hypot(dx, dy)
    if norm <= 1e-12:
        return
    tx, ty = dx / norm, dy / norm
    nx, ny = -ty, tx
    hw = 0.58 * head_len
    tip_x, tip_y = float(xs[-1]), float(ys[-1])
    ax.plot(
        [
            tip_x - head_len * tx + hw * nx,
            tip_x,
            tip_x - head_len * tx - hw * nx,
        ],
        [
            tip_y - head_len * ty + hw * ny,
            tip_y,
            tip_y - head_len * ty - hw * ny,
        ],
        color=color,
        lw=lw,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=zorder + 0.1,
    )


def _quad_bezier_xy(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    n_pts: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluates a 2D quadratic Bezier curve from ``p0`` to ``p2``."""
    s = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
    om = 1.0 - s
    bx = om * om * p0[0] + 2.0 * om * s * p1[0] + s * s * p2[0]
    by = om * om * p0[1] + 2.0 * om * s * p1[1] + s * s * p2[1]
    return bx, by


def _draw_cycle_step_transfers(
    ax: maxes.Axes,
    step_spec: _CycleStepSpec,
    theta_mid: float,
    d_theta: float,
    rad: float,
    colors: tuple[str, str, str, str],
    sw: theme.StrokeHierarchy,
) -> list[tuple[float, float]]:
    """Draws tangential reactant-in / product-out arcs for one cycle step."""
    in_col, out_col, ink_col, bg_col = colors
    both = bool(step_spec.in_items and step_spec.out_items)
    bounds: list[tuple[float, float]] = []
    head_l = 0.11 * rad

    if step_spec.in_items:
        ang = theta_mid + (0.10 * d_theta if both else 0.02 * d_theta)
        ur_x, ur_y = math.cos(ang), math.sin(ang)
        ut_x, ut_y = math.sin(ang), -math.cos(ang)
        p0 = (
            1.48 * rad * ur_x - 0.34 * rad * ut_x,
            1.48 * rad * ur_y - 0.34 * rad * ut_y,
        )
        p1 = (
            1.08 * rad * ur_x - 0.15 * rad * ut_x,
            1.08 * rad * ur_y - 0.15 * rad * ut_y,
        )
        p2 = (1.03 * rad * ur_x, 1.03 * rad * ur_y)
        bx, by = _quad_bezier_xy(p0, p1, p2)
        _draw_polyline_arrow(ax, bx, by, in_col, sw.overlay, head_l, 2.8)
        lbl_xy = (
            p0[0] + 0.18 * rad * ur_x - 0.08 * rad * ut_x,
            p0[1] + 0.18 * rad * ur_y - 0.08 * rad * ut_y,
        )
        theme.place_halo_text(
            ax,
            lbl_xy[0],
            lbl_xy[1],
            " + ".join(step_spec.in_items),
            color=ink_col,
            bg_color=bg_col,
            fontsize=8.8,
            pad=0.12,
            alpha=0.92,
            zorder=6.2,
        )
        bounds.extend((p0, lbl_xy))

    if step_spec.out_items:
        ang = theta_mid - (0.10 * d_theta if both else 0.02 * d_theta)
        ur_x, ur_y = math.cos(ang), math.sin(ang)
        ut_x, ut_y = math.sin(ang), -math.cos(ang)
        p0 = (1.03 * rad * ur_x, 1.03 * rad * ur_y)
        p1 = (
            1.08 * rad * ur_x + 0.15 * rad * ut_x,
            1.08 * rad * ur_y + 0.15 * rad * ut_y,
        )
        p2 = (
            1.48 * rad * ur_x + 0.34 * rad * ut_x,
            1.48 * rad * ur_y + 0.34 * rad * ut_y,
        )
        bx, by = _quad_bezier_xy(p0, p1, p2)
        _draw_polyline_arrow(ax, bx, by, out_col, sw.overlay, head_l, 2.8)
        lbl_xy = (
            p2[0] + 0.18 * rad * ur_x + 0.08 * rad * ut_x,
            p2[1] + 0.18 * rad * ur_y + 0.08 * rad * ut_y,
        )
        theme.place_halo_text(
            ax,
            lbl_xy[0],
            lbl_xy[1],
            " + ".join(step_spec.out_items),
            color=ink_col,
            bg_color=bg_col,
            fontsize=8.8,
            pad=0.12,
            alpha=0.92,
            zorder=6.2,
        )
        bounds.extend((p2, lbl_xy))
    return bounds


def _render_cycle_elements(
    ax: maxes.Axes,
    step_specs: Sequence[_CycleStepSpec],
    rad: float,
    center_label: str | None,
    colors: tuple[str, str, str, str, str, str],
    sw: theme.StrokeHierarchy,
) -> list[tuple[float, float]]:
    """Renders radial nodes, main arcs, step tags, and central catalyst hub."""
    d_theta = 2.0 * math.pi / float(len(step_specs))
    trim_ang = min(0.30 * d_theta, 0.35)
    arc_head = max(
        0.09 * rad, min(0.15 * rad, 0.22 * rad * (d_theta - 2.0 * trim_ang))
    )
    node_fs = 8.6 if len(step_specs) >= 7 else 9.6
    extent_pts: list[tuple[float, float]] = [(-rad, -rad), (rad, rad)]

    for k, spec in enumerate(step_specs):
        theta_k = 0.5 * math.pi - float(k) * d_theta
        nx, ny = rad * math.cos(theta_k), rad * math.sin(theta_k)
        theme.place_halo_text(
            ax,
            nx,
            ny,
            spec.formula,
            color=colors[3],
            bg_color=colors[4],
            fontsize=node_fs,
            pad=0.18,
            alpha=0.94,
            zorder=6.0,
        )
        extent_pts.append((1.16 * nx, 1.16 * ny))
        phis = np.linspace(
            theta_k - trim_ang, theta_k - d_theta + trim_ang, 36
        )
        _draw_polyline_arrow(
            ax,
            rad * np.cos(phis),
            rad * np.sin(phis),
            colors[0],
            sw.primary,
            arc_head,
            3.0,
        )
        theta_mid = theta_k - 0.5 * d_theta
        extent_pts.extend(
            _draw_cycle_step_transfers(
                ax,
                spec,
                theta_mid,
                d_theta,
                rad,
                (colors[1], colors[2], colors[3], colors[4]),
                sw,
            )
        )
        tag_lines = ([spec.step_label] if spec.step_label else []) + (
            [f"$\\Delta G$ = {spec.delta_g:+.2f} {spec.unit}"]
            if spec.delta_g is not None
            else []
        )
        if tag_lines:
            r_tag = (
                0.68 if (spec.in_items or spec.out_items) else 1.24
            ) * rad
            tx, ty = r_tag * math.cos(theta_mid), r_tag * math.sin(theta_mid)
            theme.place_halo_text(
                ax,
                tx,
                ty,
                "\n".join(tag_lines),
                color=colors[3],
                bg_color=colors[4],
                fontsize=8.2,
                pad=0.09,
                alpha=0.90,
                zorder=6.1,
            )
            extent_pts.append((tx, ty))

    if center_label:
        c_txt = ax.text(
            0.0,
            0.0,
            center_label,
            ha="center",
            va="center",
            fontsize=9.2,
            color=colors[3],
            bbox={
                "boxstyle": "round,pad=0.26",
                "facecolor": colors[4],
                "edgecolor": colors[5],
                "linewidth": sw.guide,
                "alpha": 0.94,
            },
            zorder=6.0,
        )
        if c_txt.get_bbox_patch() is not None:
            c_txt.get_bbox_patch().set_sketch_params(0.0, 0.0, 0.0)  # type: ignore[union-attr]
    return extent_pts


def plot_catalytic_cycle(
    steps: Sequence[str | Mapping[str, Any]],
    *,
    title: str | None = None,
    catalyst_center_label: str | None = None,
    transfers: Sequence[Mapping[str, Any]] | None = None,
    radius: float = 1.0,
    ax: maxes.Axes | None = None,
    preset: str | theme.ThemePreset | None = None,
) -> tuple[mfigure.Figure, maxes.Axes]:
    r"""Draws an isotropic radial Tolman-style catalytic cycle diagram.

    Places :math:`N` catalytic intermediates at equal angular intervals
    :math:`\theta_k = \pi/2 - 2\pi k / N` around a circle of physical radius
    ``radius``, connecting consecutive intermediates clockwise via primary
    circular arcs (:math:`\text{lw} = \text{sw.primary}`) and depicting
    stoichiometric reactant entry and product release as tangential quadratic
    Bezier side-arcs (:math:`\text{lw} = \text{sw.overlay}`) following the
    organometallic loop convention of Tolman (*Chem. Soc. Rev.* **1**, 337-353
    (1972)). Elementary-step reaction free energies :math:`\Delta G_k` satisfy
    thermodynamic cycle closure :math:`\sum_{k=0}^{N-1} \Delta G_k =
    \Delta G_{\mathrm{rxn}}` over one catalytic turnover.

    Assumptions & Validity:
      Requires :math:`N \ge 2` intermediates and ``radius > 0``. Uses
      ``aspect="equal"`` with data-limit adjustment so circular geometry stays
      strictly isotropic across arbitrary rectangular subplot aspect ratios.

    Args:
      steps: Sequence of :math:`N \ge 2` intermediate formula strings or
        mappings with keys ``"label"``/``"formula"`` (required), optional
        ``"delta_g"`` (float), ``"unit"`` (default ``"eV"``),
        ``"step_label"``, and optional ``"in"``/``"out"`` transfers.
      title: Optional diagram heading rendered in theme ink.
      catalyst_center_label: Optional active-catalyst or turnover summary badge
        centered at the origin ``(0, 0)``.
      transfers: Optional sequence of mappings ``{"step": k, "in": "R-X",
        "out": "R-R"}`` attaching tangential reactant-in / product-out arrows
        to elementary step ``k -> (k + 1) mod N``.
      radius: Circle radius in isotropic diagram coordinates (``> 0``).
      ax: Optional target Matplotlib ``Axes``.
      preset: Optional theme preset name or ``ThemePreset`` (defaults to
        ``"classic"``).

    Returns:
      Tuple ``(fig, ax)`` containing the catalytic cycle diagram.

    Raises:
      StructureError: If fewer than 2 steps are supplied, ``radius <= 0``, or
        transfer indices are invalid.
    """
    rad = float(radius)
    if not math.isfinite(rad) or rad <= 0.0:
        raise exceptions.StructureError("Catalytic cycle radius must be > 0.")
    step_specs = _parse_catalytic_cycle_steps(steps, transfers)
    resolved_preset: str | theme.ThemePreset = (
        "classic" if preset is None else preset
    )
    preset_obj = theme.get_preset(resolved_preset)
    ink_col = preset_obj.ink_color
    bg_col = preset_obj.axes_facecolor
    sw = theme.stroke_weights(resolved_preset)
    cycle_col = theme.theme_series_color("#0072B2", bg_col, ink_col)
    in_col = theme.theme_series_color("#009E73", bg_col, ink_col)
    out_col = theme.theme_series_color("#D55E00", bg_col, ink_col)
    guide_col = theme.guide_color(resolved_preset)

    with theme.xkcd_style(preset=resolved_preset):
        if ax is None:
            fig, ax = plt.subplots(figsize=(6.4, 6.2))
        else:
            fig_raw = ax.get_figure()
            if not isinstance(fig_raw, mfigure.Figure):
                raise exceptions.StyleError(
                    "Target Axes must belong to a Matplotlib Figure."
                )
            fig = fig_raw
        theme.style_existing_axes(ax, preset=resolved_preset)

        pts = _render_cycle_elements(
            ax,
            step_specs,
            rad,
            catalyst_center_label,
            (cycle_col, in_col, out_col, ink_col, bg_col, guide_col),
            sw,
        )
        xs_all = [p[0] for p in pts]
        ys_all = [p[1] for p in pts]
        pad = 0.45 * rad
        cx = 0.5 * (min(xs_all) + max(xs_all))
        cy = 0.5 * (min(ys_all) + max(ys_all))
        half = 0.5 * max(max(xs_all) - min(xs_all), max(ys_all) - min(ys_all))
        ax.set_xlim(cx - half - pad, cx + half + pad)
        ax.set_ylim(cy - half - pad, cy + half + pad)
        ax.set_aspect("equal")
        ax.set_axis_off()
        if title:
            ax.set_title(title, color=ink_col)
        layout.avoid_text_overlaps(ax, clamp_to_axes=False)
    return fig, ax
