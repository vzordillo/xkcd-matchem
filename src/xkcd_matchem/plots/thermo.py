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
"""Thermodynamic plots: hulls, EOS, Nernstian Pourbaix, and phonon thermo."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
import importlib
import math
from typing import Any
import warnings

from matplotlib import axes as maxes
from matplotlib import figure as mfigure
from matplotlib import patches
from matplotlib import pyplot as plt
import numpy as np

from xkcd_matchem.core import exceptions
from xkcd_matchem.core import wulff
from xkcd_matchem.data import elements
from xkcd_matchem.style import layout
from xkcd_matchem.style import palettes
from xkcd_matchem.style import patterns
from xkcd_matchem.style import theme


def _unsketch_legend(ax: maxes.Axes) -> None:
    """Disables sketch wobble on an Axes legend frame if present."""
    leg = ax.get_legend()
    if leg is not None:
        frame = leg.get_frame()
        if frame is not None:
            frame.set_sketch_params(0.0, 0.0, 0.0)


def _lower_hull_indices(xs: np.ndarray, ys: np.ndarray) -> set[int]:
    """Returns lower 2D convex-hull vertex indices via Andrew's chain."""
    if len(xs) == 0:
        return set()
    order = sorted(range(len(xs)), key=lambda i: (float(xs[i]), float(ys[i])))
    uniq: list[int] = []
    for idx in order:
        if uniq and abs(float(xs[idx]) - float(xs[uniq[-1]])) <= 1e-9:
            if float(ys[idx]) < float(ys[uniq[-1]]):
                uniq[-1] = idx
        else:
            uniq.append(idx)
    if len(uniq) <= 2:
        return set(uniq)
    lower: list[int] = []
    for idx in uniq:
        x2, y2 = float(xs[idx]), float(ys[idx])
        while len(lower) >= 2:
            i0, i1 = lower[-2], lower[-1]
            x0, y0 = float(xs[i0]), float(ys[i0])
            x1, y1 = float(xs[i1]), float(ys[i1])
            cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            if cross <= 1e-12:
                lower.pop()
            else:
                break
        lower.append(idx)
    return set(lower)


def _annotate_phase_labels(
    ax: maxes.Axes,
    xs: np.ndarray,
    ys: np.ndarray,
    labels: Sequence[str],
    lower_indices: set[int],
    ink_col: str,
    bg_color: str,
) -> None:
    """Places stable phase labels below hull nodes and unstable above."""
    y_span = max(float(np.ptp(ys)), 0.25)
    x_span = max(float(np.ptp(xs)), 0.5)
    max_len = max((len(str(s)) for s in labels), default=0)
    fsize = 8.0 if (len(labels) > 8 or max_len > 14) else 9.5
    stable_idx = [
        k for k, s in enumerate(labels) if k in lower_indices and str(s).strip()
    ]
    unstable_idx = [
        k
        for k, s in enumerate(labels)
        if k not in lower_indices and str(s).strip()
    ]
    dy_map: dict[int, float] = {}
    if stable_idx:
        _, dy_s = layout.resolve_1d_label_positions(
            xs[stable_idx],
            np.full(len(stable_idx), -14.5, dtype=np.float64),
            min_dx=0.14 * x_span,
            y_step=-12.5,
            max_tiers=4,
        )
        for pos, k_idx in enumerate(stable_idx):
            dy_map[k_idx] = float(dy_s[pos])
    if unstable_idx:
        _, dy_u = layout.resolve_1d_label_positions(
            xs[unstable_idx],
            np.full(len(unstable_idx), 9.0, dtype=np.float64),
            min_dx=0.14 * x_span,
            y_step=12.5,
            max_tiers=4,
        )
        for pos, k_idx in enumerate(unstable_idx):
            dy_map[k_idx] = float(dy_u[pos])

    for k, lbl in enumerate(labels):
        if not str(lbl).strip():
            continue
        if k in lower_indices:
            dx, dy, ha = 0.0, dy_map.get(k, -14.5), "center"
        elif -0.18 * y_span <= ys[k] < 0.02 * y_span and len(unstable_idx) <= 4:
            dx, dy, ha = 8.0, -2.0, "left"
        else:
            dx, dy, ha = 0.0, dy_map.get(k, 9.0), "center"
        ann = ax.annotate(
            lbl,
            xy=(xs[k], ys[k]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=fsize,
            color=ink_col,
            bbox=theme.label_halo_bbox(bg_color, pad=0.07, alpha=0.86),
            zorder=7.0,
        )
        patch = ann.get_bbox_patch()
        if patch is not None:
            patch.set_sketch_params(0.0, 0.0, 0.0)


def plot_phase_diagram_2d(
    compositions: Sequence[float] | np.ndarray,
    energies: Sequence[float] | np.ndarray,
    labels: Sequence[str] | None = None,
    ax: maxes.Axes | None = None,
    xlabel: str = "Mole Fraction $x_B$",
    palette: str | Sequence[str] = "okabe_ito",
    preset: str | theme.ThemePreset = "classic",
    title: str | None = None,
) -> maxes.Axes:
    """Plots a binary A-B convex hull formation-energy phase diagram."""
    xs = np.asarray(compositions, dtype=np.float64)
    ys = np.asarray(energies, dtype=np.float64)
    if xs.ndim != 1 or ys.ndim != 1 or xs.shape != ys.shape or xs.size == 0:
        raise exceptions.StructureError(
            "Binary phase diagram requires non-empty matching 1D arrays."
        )
    lower_indices = _lower_hull_indices(xs, ys)
    hull_sorted = sorted(lower_indices, key=lambda idx: float(xs[idx]))
    hull_x = xs[hull_sorted]
    hull_y = ys[hull_sorted]
    series = palettes.get_palette(palette)
    hull_col = series[5 % len(series)]
    preset_obj = theme.get_preset(preset)
    sw = theme.stroke_weights(preset)

    with theme.xkcd_style(preset=preset):
        if ax is None:
            _, ax = plt.subplots(figsize=(6.2, 4.4))
        else:
            theme.style_existing_axes(ax, preset=preset)
        ax.plot(
            hull_x, hull_y, color=hull_col, lw=sw.primary, label="Convex Hull"
        )
        ax.scatter(
            hull_x,
            hull_y,
            s=80,
            facecolor=series[3 % len(series)],
            edgecolor=preset_obj.ink_color,
            linewidth=1.35,
            zorder=6,
            label="Stable",
        )
        unstable = [k for k in range(len(xs)) if k not in lower_indices]
        if unstable:
            above_col = series[6 % len(series)]
            ax.scatter(
                xs[unstable],
                ys[unstable],
                s=70,
                marker="D",
                facecolor=preset_obj.axes_facecolor,
                edgecolor=above_col,
                linewidth=1.35,
                zorder=5,
                label="Above Hull",
            )
            for k in unstable:
                y_hull = float(np.interp(xs[k], hull_x, hull_y))
                if abs(float(ys[k]) - y_hull) > 1e-9:
                    drop = ax.plot(
                        [xs[k], xs[k]],
                        [y_hull, ys[k]],
                        color=above_col,
                        linestyle=":",
                        lw=sw.guide,
                    )[0]
                    drop.set_sketch_params(0.0, 0.0, 0.0)
        if labels:
            _annotate_phase_labels(
                ax,
                xs,
                ys,
                labels,
                lower_indices,
                preset_obj.ink_color,
                preset_obj.axes_facecolor,
            )
        z_line = ax.axhline(
            0.0, color=theme.guide_color(preset), linestyle="--", lw=sw.guide
        )
        z_line.set_sketch_params(0.0, 0.0, 0.0)
        y_span = max(float(np.ptp(ys)), 0.25)
        x_lo, x_hi = float(np.min(xs)), float(np.max(xs))
        if x_lo >= -1e-9 and x_hi <= 1.0 + 1e-9:
            ax.set_xlim(-0.06, 1.06)
        else:
            x_pad = 0.06 * max(x_hi - x_lo, 1.0)
            ax.set_xlim(x_lo - x_pad, x_hi + x_pad)
        ax.set_ylim(
            float(np.min(ys))
            - (0.36 if (labels and len(labels) >= 6) else 0.24) * y_span,
            float(np.max(ys)) + 0.46 * y_span,
        )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Formation Energy (eV/atom)")
        ax.legend(loc="upper center", ncol=2, frameon=True, fontsize=8.5)
        theme.apply_xkcd_spines(ax, preset=preset)
        _unsketch_legend(ax)
        if title:
            ax.set_title(title, color=preset_obj.ink_color)
        if labels:
            layout.avoid_text_overlaps(
                ax,
                clamp_to_axes=True,
                draw_leaders=True,
                leader_color=preset_obj.ink_color,
                leader_lw=sw.leader * 0.85,
            )
    return ax


_EOS_YLABELS: dict[str, str] = {
    "cell": "Energy (eV/cell)",
    "formula_unit": "Energy (eV/f.u.)",
    "atom": "Energy (eV/atom)",
}


def _format_eos_rmse(rmse: float) -> str:
    """Formats Birch-Murnaghan RMSE concisely in eV."""
    if rmse == 0.0 or rmse >= 1e-2:
        return f"{rmse:.3f} eV"
    if rmse >= 1e-3:
        return f"{rmse:.4f} eV"
    return f"{rmse:.2e} eV"


def plot_eos(
    volumes: Sequence[float] | np.ndarray,
    energies: Sequence[float] | np.ndarray,
    ax: maxes.Axes | None = None,
    fit_birch_murnaghan: bool = True,
    palette: str | Sequence[str] = "okabe_ito",
    preset: str | theme.ThemePreset = "classic",
    title: str | None = None,
    energy_basis: str = "cell",
) -> maxes.Axes:
    """Plots energy vs volume with an optional 3rd-order Birch-Murnaghan fit."""
    canon_basis = wulff.normalize_eos_basis(energy_basis)
    vs = np.asarray(volumes, dtype=np.float64)
    es = np.asarray(energies, dtype=np.float64)
    if vs.ndim != 1 or es.ndim != 1 or vs.shape != es.shape or vs.size == 0:
        raise exceptions.StructureError(
            "EOS plot requires non-empty matching 1D volume & energy arrays."
        )
    series = palettes.get_palette(palette)
    pts_col = series[1 % len(series)]
    fit_col = series[5 % len(series)]
    preset_obj = theme.get_preset(preset)
    sw = theme.stroke_weights(preset)
    with theme.xkcd_style(preset=preset):
        if ax is None:
            _, ax = plt.subplots(figsize=(6.0, 4.3))
        else:
            theme.style_existing_axes(ax, preset=preset)
        ax.scatter(
            vs,
            es,
            s=68,
            facecolor=pts_col,
            edgecolor=preset_obj.ink_color,
            linewidth=1.35,
            zorder=5,
            label="DFT Points",
        )
        if fit_birch_murnaghan and len(vs) >= 4:
            fit_res = wulff.fit_birch_murnaghan(
                vs,
                es,
                energy_basis=canon_basis,
                allow_extrapolation=True,
            )
            v_fine = np.linspace(float(np.min(vs)), float(np.max(vs)), 160)
            e_fine = wulff.birch_murnaghan_energy(
                v_fine,
                fit_res.e0,
                fit_res.v0,
                fit_res.b0_ev_a3,
                fit_res.b0_prime,
            )
            ax.plot(
                v_fine,
                e_fine,
                color=fit_col,
                lw=sw.overlay + 0.25,
                zorder=3,
                label="Birch-Murnaghan",
            )
            b0_line = (
                f"B0 = {fit_res.b0_gpa:.1f} GPa \u00b1 {fit_res.b0_gpa_err:.1f}"
                if fit_res.b0_gpa_err is not None
                else f"B0 = {fit_res.b0_gpa:.1f} GPa"
            )
            summary = (
                f"V0 = {fit_res.v0:.2f} A^3\n"
                f"{b0_line}\n"
                f"B0' = {fit_res.b0_prime:.2f}\n"
                f"RMSE = {_format_eos_rmse(fit_res.rmse_ev)}"
            )
            box_fs = (
                7.5 if ax.get_window_extent().width < 220.0 else 8.6
            )
            box_txt = ax.text(
                0.50,
                0.57,
                summary,
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=box_fs,
                color=preset_obj.ink_color,
                bbox={
                    "boxstyle": "round,pad=0.3",
                    "facecolor": preset_obj.axes_facecolor,
                    "edgecolor": theme.guide_color(preset),
                    "linewidth": 1.1,
                },
            )
            patch = box_txt.get_bbox_patch()
            if patch is not None:
                patch.set_sketch_params(0.0, 0.0, 0.0)
        e_span = max(float(np.ptp(es)), 1e-3)
        ax.set_ylim(
            float(np.min(es)) - 0.14 * e_span,
            float(np.max(es)) + 0.38 * e_span,
        )
        ax.set_xlabel("Cell Volume ($\\mathrm{\\AA}^3$)")
        ax.set_ylabel(_EOS_YLABELS[canon_basis])
        ax.legend(loc="upper center", ncol=2, frameon=True, fontsize=8.5)
        theme.apply_xkcd_spines(ax, preset=preset)
        _unsketch_legend(ax)
        if title:
            ax.set_title(title, color=preset_obj.ink_color)
        layout.avoid_text_overlaps(ax, clamp_to_axes=True)
    return ax


def _polygon_centroid(pts: np.ndarray) -> np.ndarray:
    """Computes the exact shoelace area centroid of a 2D polygon."""
    if len(pts) < 3:
        return np.asarray(np.mean(pts, axis=0), dtype=np.float64)
    x, y = pts[:, 0], pts[:, 1]
    x_nxt, y_nxt = np.roll(x, -1), np.roll(y, -1)
    cross = x * y_nxt - x_nxt * y
    area2 = float(np.sum(cross))
    if abs(area2) < 1e-12:
        return np.asarray(np.mean(pts, axis=0), dtype=np.float64)
    cx = float(np.sum((x + x_nxt) * cross)) / (3.0 * area2)
    cy = float(np.sum((y + y_nxt) * cross)) / (3.0 * area2)
    return np.array([cx, cy], dtype=np.float64)


def _pourbaix_style_tokens(
    preset: str | theme.ThemePreset,
    background_grid: str | None,
) -> tuple[str, str, str | theme.ThemePreset]:
    """Resolves ``(eff_bg, eff_ink, eff_preset)`` for Pourbaix grids."""
    p_obj = theme.get_preset(preset)
    if background_grid and background_grid.strip().lower() == "blueprint":
        return patterns.BLUEPRINT_BG, patterns.BLUEPRINT_INK, "blueprint"
    return p_obj.axes_facecolor, p_obj.ink_color, preset


def _looks_ionic_label(name: str) -> bool:
    """Heuristically detects dissolved ionic species labels (e.g. 'Zn2+')."""
    stripped = name.strip().rstrip(")")
    if stripped.endswith(("(aq)", "[aq]")):
        return True
    raw = name.strip()
    return len(raw) >= 2 and raw[-1] in ("+", "-")


def _coerce_pourbaix_species_record(
    item: Any,
    default_ion_conc: float,
) -> tuple[str, float, int, int, float]:
    """Normalizes species object/map to ``(name, dG0_eV, ne, nH, conc)``."""
    if isinstance(item, Mapping):
        name = str(item.get("name", item.get("label", ""))).strip()
        if not name:
            raise exceptions.StructureError(
                "Pourbaix species mapping requires a non-empty 'name'."
            )
        if "delta_g0_ev" in item:
            dg0_ev = float(item["delta_g0_ev"])
        elif "delta_g0" in item:
            dg0_ev = float(item["delta_g0"])
        elif "delta_g0_kj_mol" in item:
            dg0_ev = (
                float(item["delta_g0_kj_mol"])
                / elements.CODATA2022.ev_to_kj_mol
            )
        else:
            raise exceptions.StructureError(
                f"Pourbaix species {name!r} requires 'delta_g0_ev' or "
                "'delta_g0_kj_mol'."
            )
        n_e = int(item.get("n_electrons", item.get("n_e", 0)))
        n_h = int(item.get("n_protons", item.get("n_h", 0)))
        phase = str(item.get("phase", "")).strip().lower()
        raw_c = item.get("concentration", item.get("activity"))
        if raw_c is not None:
            conc = float(raw_c)
        elif phase in ("aq", "aqueous", "ion") or (
            not phase and _looks_ionic_label(name)
        ):
            conc = default_ion_conc
        else:
            conc = 1.0
    else:
        name = str(getattr(item, "name", "")).strip()
        if not name:
            raise exceptions.StructureError(
                "Pourbaix species entry requires a non-empty 'name' attribute."
            )
        if hasattr(item, "delta_g0_ev") and item.delta_g0_ev is not None:
            dg0_ev = float(item.delta_g0_ev)
        elif hasattr(item, "delta_g0_kj_mol"):
            dg0_ev = (
                float(item.delta_g0_kj_mol) / elements.CODATA2022.ev_to_kj_mol
            )
        else:
            raise exceptions.StructureError(
                f"Pourbaix species {name!r} lacks 'delta_g0_ev'."
            )
        n_e = int(getattr(item, "n_electrons", 0))
        n_h = int(getattr(item, "n_protons", 0))
        phase = str(getattr(item, "phase", "solid")).strip().lower()
        raw_obj_c = getattr(item, "concentration", None)
        if raw_obj_c is None:
            conc = (
                default_ion_conc
                if phase in ("aq", "aqueous", "ion")
                else 1.0
            )
        else:
            conc = float(raw_obj_c)
            is_unit = math.isclose(conc, 1.0, rel_tol=0.0, abs_tol=1e-15)
            non_unit_def = not math.isclose(
                default_ion_conc, 1.0, rel_tol=0.0, abs_tol=1e-15
            )
            if phase in ("aq", "aqueous", "ion") and is_unit and non_unit_def:
                conc = default_ion_conc
    if not math.isfinite(dg0_ev) or not math.isfinite(conc) or conc <= 0.0:
        raise exceptions.StructureError(
            f"Pourbaix species {name!r} has non-finite dG0 or concentration<=0."
        )
    return name, dg0_ev, n_e, n_h, conc


def _clip_polygon_halfplane(
    poly: list[tuple[float, float]],
    a_coef: float,
    b_coef: float,
    c_coef: float,
) -> list[tuple[float, float]]:
    """Clips convex 2D polygon against half-plane ``a*x + b*y + c <= 0``."""
    if not poly:
        return []
    out: list[tuple[float, float]] = []
    vals = [a_coef * pt[0] + b_coef * pt[1] + c_coef for pt in poly]
    n_pts = len(poly)
    for idx in range(n_pts):
        cur_pt = poly[idx]
        nxt_pt = poly[(idx + 1) % n_pts]
        cur_v = vals[idx]
        nxt_v = vals[(idx + 1) % n_pts]
        cur_in = cur_v <= 1e-12
        nxt_in = nxt_v <= 1e-12
        if cur_in:
            out.append(cur_pt)
        if cur_in != nxt_in:
            denom = cur_v - nxt_v
            if abs(denom) > 1e-18:
                t_val = max(0.0, min(1.0, cur_v / denom))
                ix = cur_pt[0] + t_val * (nxt_pt[0] - cur_pt[0])
                iy = cur_pt[1] + t_val * (nxt_pt[1] - cur_pt[1])
                out.append((ix, iy))
    dedup: list[tuple[float, float]] = []
    for pt in out:
        if (
            not dedup
            or math.hypot(pt[0] - dedup[-1][0], pt[1] - dedup[-1][1]) > 1e-9
        ):
            dedup.append(pt)
    if len(dedup) >= 2 and math.hypot(
        dedup[0][0] - dedup[-1][0], dedup[0][1] - dedup[-1][1]
    ) <= 1e-9:
        dedup.pop()
    return dedup


def _polygon_area_abs(pts: Sequence[tuple[float, float]]) -> float:
    """Computes absolute 2D polygon area via the shoelace formula."""
    if len(pts) < 3:
        return 0.0
    arr = np.asarray(pts, dtype=np.float64)
    x, y = arr[:, 0], arr[:, 1]
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def _build_pourbaix_linear_terms(
    species: Sequence[Any],
    temperature_k: float,
    ion_concentration: float,
) -> list[tuple[str, float, float, float]]:
    """Builds Nernstian linear coefficients ``(name, c_i, alpha_i, beta_i)``."""
    kbt = elements.CODATA2022.boltzmann_ev_k * temperature_k
    ln10 = math.log(10.0)
    return [
        (
            name,
            dg0_ev + kbt * math.log(conc),
            float(n_h) * kbt * ln10,
            float(n_e),
        )
        for name, dg0_ev, n_e, n_h, conc in (
            _coerce_pourbaix_species_record(sp, ion_concentration)
            for sp in species
        )
    ]


def _solve_pourbaix_halfplanes_fallback(
    species: Sequence[Any],
    ph_range: tuple[float, float],
    potential_range: tuple[float, float],
    temperature_k: float,
    ion_concentration: float,
) -> list[tuple[str, list[tuple[float, float]]]]:
    """Computes exact Nernstian predominance regions by half-plane clipping."""
    terms = _build_pourbaix_linear_terms(
        species, temperature_k, ion_concentration
    )
    box = [
        (float(ph_range[0]), float(potential_range[0])),
        (float(ph_range[1]), float(potential_range[0])),
        (float(ph_range[1]), float(potential_range[1])),
        (float(ph_range[0]), float(potential_range[1])),
    ]
    regions_out: list[tuple[str, list[tuple[float, float]]]] = []
    for i_idx, (name_i, c_i, a_i, b_i) in enumerate(terms):
        poly = list(box)
        for j_idx, (_, c_j, a_j, b_j) in enumerate(terms):
            if i_idx == j_idx or not poly:
                continue
            da, db, dc = a_j - a_i, b_j - b_i, c_i - c_j
            if math.hypot(da, db) <= 1e-13:
                if dc > 1e-12 or (abs(dc) <= 1e-12 and i_idx > j_idx):
                    poly = []
                    break
                continue
            poly = _clip_polygon_halfplane(poly, da, db, dc)
        if _polygon_area_abs(poly) > 1e-8:
            regions_out.append((name_i, poly))
    return regions_out


def _resolve_pourbaix_species_regions(
    species: Sequence[Any],
    ph_range: tuple[float, float],
    potential_range: tuple[float, float],
    temperature_k: float,
    ion_concentration: float,
) -> Sequence[tuple[str, Sequence[tuple[float, float]]]]:
    """Resolves Nernstian predominance polygons via core solver or fallback."""
    if not species:
        raise exceptions.StructureError(
            "species must contain at least one Pourbaix species entry."
        )
    if not math.isfinite(temperature_k) or temperature_k <= 0.0:
        raise exceptions.StructureError(
            "temperature_k must be finite and strictly positive."
        )
    if not math.isfinite(ion_concentration) or ion_concentration <= 0.0:
        raise exceptions.StructureError(
            "ion_concentration must be finite and strictly positive."
        )
    if ph_range[1] <= ph_range[0] or potential_range[1] <= potential_range[0]:
        raise exceptions.StructureError(
            "ph_range and potential_range must satisfy max > min."
        )
    try:
        echem_mod = importlib.import_module(
            "xkcd_matchem.core.electrochem_thermo"
        )
    except ImportError:
        echem_mod = None
    if echem_mod is not None and hasattr(
        echem_mod, "compute_pourbaix_diagram"
    ):
        diag = echem_mod.compute_pourbaix_diagram(
            species,
            ph_range=ph_range,
            u_range=potential_range,
            temperature_k=temperature_k,
            default_ion_conc=ion_concentration,
        )
        out: list[tuple[str, Sequence[tuple[float, float]]]] = []
        for entry in diag.regions:
            if isinstance(entry, tuple) and len(entry) == 2:
                pts_seq = [
                    (float(p[0]), float(p[1])) for p in entry[1]
                ]
                out.append((str(entry[0]), pts_seq))
            elif isinstance(entry, Mapping):
                pts_seq = [
                    (float(p[0]), float(p[1])) for p in entry["vertices"]
                ]
                out.append((str(entry["name"]), pts_seq))
            else:
                pts_seq = [
                    (float(p[0]), float(p[1])) for p in entry.vertices
                ]
                out.append((str(entry.name), pts_seq))
        return out
    return _solve_pourbaix_halfplanes_fallback(
        species,
        ph_range,
        potential_range,
        float(temperature_k),
        float(ion_concentration),
    )


def _draw_pourbaix_water_window(
    ax: maxes.Axes,
    ph_range: tuple[float, float],
    temperature_k: float,
    use_species: bool,
    series: Sequence[str],
    eff_bg: str,
    overlay_lw: float,
) -> None:
    """Draws WCAG-contrasted reversible H2/H+ and O2/H2O stability lines."""
    phs = np.linspace(ph_range[0], ph_range[1], 50)
    slope_w = (
        0.05916
        if (not use_species and abs(temperature_k - 298.15) <= 1e-6)
        else (
            elements.CODATA2022.boltzmann_ev_k
            * float(temperature_k)
            * math.log(10.0)
        )
    )
    ax.plot(
        phs,
        -slope_w * phs,
        color=theme.ensure_wcag_color(
            series[5 % len(series)], eff_bg, min_ratio=4.5
        ),
        linestyle="--",
        lw=overlay_lw,
        label="H2/H+",
    )
    ax.plot(
        phs,
        1.229 - slope_w * phs,
        color=theme.ensure_wcag_color(
            series[6 % len(series)], eff_bg, min_ratio=4.5
        ),
        linestyle="--",
        lw=overlay_lw,
        label="O2/H2O",
    )
    ax.legend(loc="upper center", ncol=2, frameon=True, fontsize=8.5)


def _draw_pourbaix_polygons(
    ax: maxes.Axes,
    regions: Sequence[tuple[str, Sequence[tuple[float, float]]]],
    shade: str | Sequence[str | None] | None,
    series: Sequence[str],
    style_cfg: tuple[str, str, float, float],
) -> None:
    """Renders predominance region polygons and haloed ink centroid labels."""
    eff_ink, eff_bg, primary_lw, halo_alpha_no_hatch = style_cfg
    for idx, (label, vertices) in enumerate(regions):
        pts = np.asarray(vertices, dtype=np.float64)
        col = series[(idx + 1) % len(series)]
        hatch = patterns.resolve_hatch(shade, index=idx)
        poly = patches.Polygon(
            pts,
            closed=True,
            facecolor=col,
            edgecolor=eff_ink,
            linewidth=round(0.80 * primary_lw, 2),
            alpha=0.28,
            hatch=hatch,
            zorder=2,
        )
        if hatch:
            poly.set_sketch_params(0.0, 0.0, 0.0)
        ax.add_patch(poly)
        ctr = _polygon_centroid(pts)
        theme.place_halo_text(
            ax,
            float(ctr[0]),
            float(ctr[1]),
            label,
            color=eff_ink,
            bg_color=eff_bg,
            fontsize=10.5,
            pad=0.10,
            alpha=0.68 if hatch else halo_alpha_no_hatch,
            zorder=4,
        )


def plot_pourbaix(
    regions: (
        Sequence[tuple[str, Sequence[tuple[float, float]]]] | None
    ) = None,
    ax: maxes.Axes | None = None,
    ph_range: tuple[float, float] = (0.0, 14.0),
    potential_range: tuple[float, float] = (-1.2, 2.0),
    show_water_window: bool = True,
    shade: str | Sequence[str | None] | None = None,
    background_grid: str | None = None,
    palette: str | Sequence[str] = "okabe_ito",
    preset: str | theme.ThemePreset | None = "classic",
    title: str | None = None,
    *,
    species: Sequence[Any] | None = None,
    temperature_k: float = 298.15,
    ion_concentration: float = 1e-6,
) -> maxes.Axes:
    """Plots a schematic polygon or quantitative Nernstian Pourbaix diagram.

    Supports both direct ``(label, polygon_vertices)`` schematic regions and
    quantitative Nernstian predominance domain evaluation from ``species`` free
    energies ``(Delta G^0, n_e, n_{H+})``::

        mu_i(pH, E) = Delta G_i^0 + k_B * T * ln(a_i)
                      - n_{H+,i} * k_B * T * ln(10) * pH - n_{e,i} * e * E

    where predominant domains satisfy ``mu_i(pH, E) <= mu_j(pH, E)`` across the
    ``(pH, E_SHE)`` plane (using CODATA 2022 ``k_B``). Overlays WCAG-contrasted
    reversible water stability boundaries (``H2/H+`` and ``O2/H2O``).

    Assumptions & Validity:
      - Treats dissolved species under ideal dilute Nernstian activity
        (``a_i = c_i / 1 M``; activity coefficients ``gamma_i = 1``) and pure
        condensed phases at unit activity (``a_i = 1``).
      - Assumes single-metal stoichiometry normalization per species record.

    References:
      - Pourbaix, M. (1974). *Atlas of Electrochemical Equilibria in Aqueous
        Solutions* (2nd ed.). NACE.
      - Persson, K. A., Waldwick, B., Lazic, P., & Ceder, G. (2012). *Phys.
        Rev. B* **85**, 235438.

    Args:
      regions: Optional sequence of ``(species_label, [(pH, E_V), ...])``
        predominance polygons. When ``None``, ``species`` must be supplied.
      ax: Optional target Matplotlib ``Axes``.
      ph_range: Horizontal ``(pH_min, pH_max)`` limits.
      potential_range: Vertical ``(E_min, E_max)`` potential limits (V vs SHE).
      show_water_window: Overlay dashed ``H2/H+`` and ``O2/H2O`` lines.
      shade: Optional hatch style or sequence of hatch styles per region.
      background_grid: Optional background grid style (e.g., ``"blueprint"``).
      palette: Series palette name or hex color sequence.
      preset: Visual theme preset name or ``ThemePreset`` (``None`` uses
        ``"classic"``).
      title: Optional plot heading.
      species: Optional sequence of ``PourbaixSpecies`` objects or mappings
        with ``name``, ``delta_g0_ev`` (or ``delta_g0_kj_mol``),
        ``n_electrons``, ``n_protons``, and optional ``concentration`` /
        ``phase``.
      temperature_k: Absolute temperature in Kelvin (default ``298.15`` K).
      ion_concentration: Default molar activity for dissolved aqueous ions
        when not explicitly specified per species (default ``1e-6`` M).

    Returns:
      Styled Matplotlib ``Axes`` containing the Pourbaix diagram.

    Raises:
      StructureError: If neither ``regions`` nor ``species`` is supplied, or
        thermodynamic parameters are invalid.
    """
    if regions is None and species is None:
        raise exceptions.StructureError(
            "plot_pourbaix requires either 'regions' or 'species'."
        )
    use_species = regions is None and species is not None
    resolved_regions: Sequence[tuple[str, Sequence[tuple[float, float]]]]
    if regions is not None:
        resolved_regions = regions
    elif species is not None:
        resolved_regions = _resolve_pourbaix_species_regions(
            species,
            ph_range,
            potential_range,
            temperature_k,
            ion_concentration,
        )
    else:
        raise exceptions.StructureError(
            "plot_pourbaix requires either 'regions' or 'species'."
        )

    base_preset: str | theme.ThemePreset = (
        "classic" if preset is None else preset
    )
    series = palettes.get_palette(palette)
    eff_bg, eff_ink, eff_preset = _pourbaix_style_tokens(
        base_preset, background_grid
    )
    sw = theme.stroke_weights(base_preset)
    with theme.xkcd_style(preset=base_preset):
        if ax is None:
            _, ax = plt.subplots(figsize=(6.2, 4.8))
        else:
            theme.style_existing_axes(ax, preset=base_preset)
        if background_grid:
            patterns.apply_background_grid(ax, style=background_grid)
        _draw_pourbaix_polygons(
            ax,
            resolved_regions,
            shade,
            series,
            (eff_ink, eff_bg, sw.primary, 0.80 if use_species else 0.0),
        )
        p_span = max(potential_range[1] - potential_range[0], 0.5)
        y_hi = potential_range[1] + (
            0.24 * p_span if show_water_window else 0.0
        )
        if show_water_window:
            _draw_pourbaix_water_window(
                ax,
                ph_range,
                temperature_k,
                use_species,
                series,
                eff_bg,
                sw.overlay,
            )
        ax.set_xlim(ph_range)
        ax.set_ylim(potential_range[0], y_hi)
        ax.set_xlabel("pH")
        ax.set_ylabel("Potential vs SHE (V)")
        theme.apply_xkcd_spines(ax, preset=eff_preset)
        _unsketch_legend(ax)
        if title:
            ax.set_title(title, color=eff_ink)
        if len(resolved_regions) > 1:
            layout.avoid_text_overlaps(ax, clamp_to_axes=True)
    return ax


def _resolve_volcano_legs(
    xs: np.ndarray,
    ys: np.ndarray,
    left_leg: tuple[float, float] | None,
    right_leg: tuple[float, float] | None,
    fit_legs: bool,
    invert_y: bool,
) -> tuple[tuple[float, float] | None, tuple[float, float] | None, float]:
    """Computes left/right linear scaling legs and volcano apex coordinate."""
    opt_idx = int(np.argmin(ys) if invert_y else np.argmax(ys))
    x_opt = float(xs[opt_idx])
    l_leg = left_leg
    r_leg = right_leg
    if fit_legs and l_leg is None:
        l_mask = xs <= x_opt + 1e-12
        if int(np.sum(l_mask)) >= 2 and float(np.ptp(xs[l_mask])) > 1e-9:
            c_l = np.polyfit(xs[l_mask], ys[l_mask], 1)
            l_leg = (float(c_l[0]), float(c_l[1]))
    if fit_legs and r_leg is None:
        r_mask = xs >= x_opt - 1e-12
        if int(np.sum(r_mask)) >= 2 and float(np.ptp(xs[r_mask])) > 1e-9:
            c_r = np.polyfit(xs[r_mask], ys[r_mask], 1)
            r_leg = (float(c_r[0]), float(c_r[1]))

    x_apex = x_opt
    if l_leg is not None and r_leg is not None:
        denom = l_leg[0] - r_leg[0]
        if abs(denom) > 1e-9:
            cand = (r_leg[1] - l_leg[1]) / denom
            span = max(float(np.ptp(xs)), 0.5)
            lo_bound = float(np.min(xs)) - 0.35 * span
            hi_bound = float(np.max(xs)) + 0.35 * span
            if lo_bound <= cand <= hi_bound:
                x_apex = cand
    return l_leg, r_leg, x_apex


def _volcano_label_shift(
    xi: float,
    yi: float,
    l_leg: tuple[float, float] | None,
    r_leg: tuple[float, float] | None,
    x_apex: float,
    x_span: float,
    y_span: float,
    invert_y: bool,
) -> tuple[int, int]:
    """Computes outward normal label shift (pt) clear of scaling legs."""
    sign_up = -1.0 if invert_y else 1.0
    if abs(xi - x_apex) <= 0.08 * x_span:
        return 0, int(round(12.0 * sign_up))
    leg = l_leg if (xi < x_apex and l_leg is not None) else r_leg
    if leg is None:
        return 0, int(round(11.0 * sign_up))
    y_line = leg[0] * xi + leg[1]
    above = (
        yi <= y_line + 0.02 * y_span
        if invert_y
        else yi >= y_line - 0.02 * y_span
    )
    side = 1.0 if above else -1.0
    nx, ny = -leg[0] * (x_span / max(y_span, 1e-6)), 1.0
    n_len = max(math.hypot(nx, ny), 1e-6)
    return (
        int(round(12.5 * (nx / n_len) * side)),
        int(round(12.5 * (ny / n_len) * side * sign_up)),
    )


def _annotate_volcano_labels(
    ax: maxes.Axes,
    xs: np.ndarray,
    ys: np.ndarray,
    labels: Sequence[str] | None,
    geom: tuple[
        tuple[float, float] | None,
        tuple[float, float] | None,
        float,
        float,
        float,
        bool,
    ],
    ink_col: str,
    bg_color: str,
) -> None:
    """Places ink-first volcano catalyst labels away from scaling legs."""
    if labels is None:
        return
    l_leg, r_leg, x_apex, x_span, y_span, invert_y = geom
    max_len = max((len(str(s)) for s in labels), default=0)
    fsize = 7.8 if (len(labels) > 10 or max_len > 12) else 9.0
    stagger_dy = np.zeros(len(labels), dtype=np.float64)
    if len(labels) >= 6:
        _, stagger_dy = layout.resolve_1d_label_positions(
            xs,
            np.zeros(len(labels), dtype=np.float64),
            min_dx=0.11 * x_span,
            y_step=-11.5 if invert_y else 11.5,
            max_tiers=4,
        )
    for idx, lbl in enumerate(labels):
        if not str(lbl).strip():
            continue
        xi, yi = float(xs[idx]), float(ys[idx])
        dx_pt, dy_pt = _volcano_label_shift(
            xi, yi, l_leg, r_leg, x_apex, x_span, y_span, invert_y
        )
        ann = ax.annotate(
            lbl,
            xy=(xi, yi),
            xytext=(float(dx_pt), float(dy_pt) + float(stagger_dy[idx])),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=fsize,
            color=ink_col,
            bbox=theme.label_halo_bbox(bg_color, pad=0.07, alpha=0.86),
            zorder=6.0,
        )
        patch = ann.get_bbox_patch()
        if patch is not None:
            patch.set_sketch_params(0.0, 0.0, 0.0)


def _draw_volcano_legs(
    ax: maxes.Axes,
    l_leg: tuple[float, float] | None,
    r_leg: tuple[float, float] | None,
    x_bounds: tuple[float, float, float],
    series: Sequence[str],
    sw: theme.StrokeHierarchy,
) -> None:
    """Draws subordinate strong- and weak-binding scaling legs."""
    x_lo, x_apex, x_hi = x_bounds
    if l_leg is not None and x_lo < x_apex:
        x_l = np.linspace(x_lo, x_apex, 40)
        ax.plot(
            x_l,
            l_leg[0] * x_l + l_leg[1],
            color=series[5 % len(series)],
            lw=sw.overlay + 0.12,
            alpha=0.88,
            zorder=2.5,
            label="Strong-binding leg",
        )
    if r_leg is not None and x_apex < x_hi:
        x_r = np.linspace(x_apex, x_hi, 40)
        ax.plot(
            x_r,
            r_leg[0] * x_r + r_leg[1],
            color=series[6 % len(series)],
            lw=sw.overlay + 0.12,
            alpha=0.88,
            zorder=2.5,
            label="Weak-binding leg",
        )


def plot_volcano(
    descriptors: Sequence[float] | np.ndarray,
    activities: Sequence[float] | np.ndarray,
    *,
    labels: Sequence[str] | None = None,
    left_leg: tuple[float, float] | None = None,
    right_leg: tuple[float, float] | None = None,
    fit_legs: bool = True,
    peak_shade: bool = True,
    xlabel: str = "Descriptor $\\Delta G_{\\mathrm{ads}}$ (eV)",
    ylabel: str = "Activity / Limiting Potential (V)",
    invert_y: bool = False,
    palette: str | Sequence[str] = "okabe_ito",
    preset: str | theme.ThemePreset = "classic",
    ax: maxes.Axes | None = None,
    title: str | None = None,
) -> maxes.Axes:
    """Plots a Sabatier catalysis volcano relation in xkcd style.

    Args:
      descriptors: Catalytic descriptor values (e.g. adsorption free energy).
      activities: Corresponding activity or limiting-potential metrics.
      labels: Optional point labels (e.g. catalyst metal symbols).
      left_leg: Optional explicit ``(slope, intercept)`` strong-binding leg.
      right_leg: Optional explicit ``(slope, intercept)`` weak-binding leg.
      fit_legs: Automatically fit linear scaling legs around the optimum.
      peak_shade: Highlight the Sabatier optimum region with a soft band.
      xlabel: Horizontal axis label.
      ylabel: Vertical axis label.
      invert_y: Invert vertical axis (e.g. for overpotential plots).
      palette: Series palette name or hex sequence.
      preset: Visual theme preset name or ``ThemePreset``.
      ax: Optional target Matplotlib ``Axes``.
      title: Optional heading.

    Returns:
      Matplotlib ``Axes`` containing the Sabatier volcano plot.

    Raises:
      StructureError: If input arrays mismatch or have fewer than 2 points.
    """
    xs = np.asarray(descriptors, dtype=np.float64)
    ys = np.asarray(activities, dtype=np.float64)
    if xs.ndim != 1 or ys.ndim != 1 or xs.shape != ys.shape or xs.size < 2:
        raise exceptions.StructureError(
            "Volcano plot requires matching 1D arrays with at least 2 points."
        )
    if labels is not None and len(labels) != xs.size:
        raise exceptions.StructureError(
            "Volcano labels length must match descriptors."
        )

    l_leg, r_leg, x_apex = _resolve_volcano_legs(
        xs, ys, left_leg, right_leg, fit_legs, invert_y
    )
    series = palettes.get_palette(palette)
    preset_obj = theme.get_preset(preset)
    sw = theme.stroke_weights(preset)
    x_span = max(float(np.ptp(xs)), 0.4)
    y_span = max(float(np.ptp(ys)), 0.4)
    x_lo = float(np.min(xs)) - 0.12 * x_span
    x_hi = float(np.max(xs)) + 0.12 * x_span

    with theme.xkcd_style(preset=preset):
        if ax is None:
            _, ax = plt.subplots(figsize=(6.4, 4.4))
        else:
            theme.style_existing_axes(ax, preset=preset)
        if peak_shade:
            ax.axvspan(
                x_apex - 0.08 * x_span,
                x_apex + 0.08 * x_span,
                color=series[2 % len(series)],
                alpha=0.14,
                zorder=1.0,
            )
        _draw_volcano_legs(ax, l_leg, r_leg, (x_lo, x_apex, x_hi), series, sw)
        ax.scatter(
            xs,
            ys,
            s=72.0,
            facecolor=series[1 % len(series)],
            edgecolor=preset_obj.ink_color,
            linewidth=1.35,
            zorder=5.0,
        )
        _annotate_volcano_labels(
            ax,
            xs,
            ys,
            labels,
            (l_leg, r_leg, x_apex, x_span, y_span, invert_y),
            preset_obj.ink_color,
            preset_obj.axes_facecolor,
        )
        y_lo = float(np.min(ys)) - 0.18 * y_span
        y_hi = float(np.max(ys)) + 0.18 * y_span
        ax.set_ylim(y_lo, y_hi)
        if invert_y:
            ax.invert_yaxis()
        ax.set_xlim(x_lo, x_hi)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if l_leg is not None or r_leg is not None:
            ax.legend(loc="best", frameon=True, fontsize=8.5)
        theme.apply_xkcd_spines(ax, preset=preset)
        _unsketch_legend(ax)
        if title:
            ax.set_title(title, color=preset_obj.ink_color)
        if labels is not None:
            layout.avoid_text_overlaps(
                ax,
                clamp_to_axes=True,
                draw_leaders=True,
                leader_color=preset_obj.ink_color,
                leader_lw=sw.leader * 0.85,
            )
    return ax


def _fmt_charge(q: int) -> str:
    """Formats an integer defect charge state concisely."""
    return "0" if q == 0 else f"{q:+d}"


def _defect_breakpoints(
    cand: Sequence[tuple[int, float]],
    e_lo: float,
    e_hi: float,
) -> list[float]:
    """Collects sorted unique pairwise transition points inside [e_lo, e_hi]."""
    bps: list[float] = [e_lo, e_hi]
    for i_idx, (q_a, e_a) in enumerate(cand):
        for q_b, e_b in cand[i_idx + 1 :]:
            if q_a != q_b:
                x_int = -(e_a - e_b) / float(q_a - q_b)
                if e_lo < x_int < e_hi:
                    bps.append(x_int)
    bps.sort()
    unique_bps: list[float] = []
    for bp in bps:
        if not unique_bps or bp - unique_bps[-1] > 1e-8:
            unique_bps.append(bp)
    return unique_bps


def _lowest_charge_state(
    cand: Sequence[tuple[int, float]],
    e_fermi: float,
) -> tuple[int, float]:
    """Returns the lowest-energy ``(q, E0)`` charge state at ``e_fermi``."""
    best_key = (float("inf"), 0)
    win_q, win_e = cand[0]
    for q_c, e_c in cand:
        score = (e_c + q_c * e_fermi, -q_c)
        if score < best_key:
            best_key = score
            win_q, win_e = q_c, e_c
    return win_q, win_e


def _lower_defect_envelope(
    states: Sequence[tuple[int, float]],
    e_lo: float,
    e_hi: float,
) -> tuple[list[tuple[float, float]], list[tuple[float, float, int, int]]]:
    """Computes exact piecewise-linear E^f(E_F) and transitions."""
    if not states:
        raise exceptions.StructureError(
            "Each defect must have at least one (charge, E_f) state."
        )
    cand = [(int(q), float(e0)) for q, e0 in states]
    unique_bps = _defect_breakpoints(cand, e_lo, e_hi)

    segs: list[tuple[float, float, int, float]] = []
    for k in range(len(unique_bps) - 1):
        x0, x1 = unique_bps[k], unique_bps[k + 1]
        win_q, win_e = _lowest_charge_state(cand, 0.5 * (x0 + x1))
        if segs and segs[-1][2] == win_q and abs(segs[-1][3] - win_e) < 1e-8:
            segs[-1] = (segs[-1][0], x1, win_q, win_e)
        else:
            segs.append((x0, x1, win_q, win_e))

    curve: list[tuple[float, float]] = [
        (segs[0][0], segs[0][3] + segs[0][2] * segs[0][0])
    ]
    transitions: list[tuple[float, float, int, int]] = []
    for k, seg in enumerate(segs):
        x_end, q_val, e0_val = seg[1], seg[2], seg[3]
        y_end = e0_val + q_val * x_end
        curve.append((x_end, y_end))
        if k + 1 < len(segs):
            transitions.append((x_end, y_end, q_val, segs[k + 1][2]))
    return curve, transitions


def _format_defect_label(name: str) -> str:
    """Formats simple ``X_Y`` defect names using mathtext subscripts."""
    if "$" in name or "_" not in name:
        return name
    base, sub = name.split("_", 1)
    if base and sub and base.isalnum() and sub.isalnum():
        return f"$\\mathrm{{{base}}}_{{\\mathrm{{{sub}}}}}$"
    return name


def _defect_bisector_offset(
    q1: int,
    q2: int,
    x_span: float,
    y_span: float,
) -> tuple[int, int]:
    """Computes outward upward bisector offset (pt) clear of both rays."""
    sx = max(x_span, 1e-6)
    sy = max(y_span, 1e-6)
    a1 = math.hypot(1.0 / sx, float(q1) / sy)
    a2 = math.hypot(1.0 / sx, float(q2) / sy)
    n1x, n1y = -(float(q1) / sy) / a1, (1.0 / sx) / a1
    n2x, n2y = -(float(q2) / sy) / a2, (1.0 / sx) / a2
    bx, by = n1x + n2x, n1y + n2y
    bn = max(math.hypot(bx, by), 1e-6)
    return int(round(13.0 * bx / bn)), int(round(12.0 * by / bn))


def _plot_single_defect(
    ax: maxes.Axes,
    d_name: str,
    curve: list[tuple[float, float]],
    trans: list[tuple[float, float, int, int]],
    col: str,
    style_cfg: tuple[str, str, theme.StrokeHierarchy],
    spans: tuple[float, float],
    show_transitions: bool,
) -> None:
    """Plots one defect envelope curve and ink-first kink labels."""
    ink_col, bg_color, sw = style_cfg
    ax.plot(
        [pt[0] for pt in curve],
        [pt[1] for pt in curve],
        color=col,
        lw=sw.primary,
        label=_format_defect_label(d_name),
        zorder=4.0,
    )
    if show_transitions and trans:
        ax.scatter(
            [t[0] for t in trans],
            [t[1] for t in trans],
            s=46.0,
            facecolor=col,
            edgecolor=ink_col,
            linewidth=1.15,
            zorder=6.0,
        )
        for xf, yf, q1, q2 in trans:
            dx_pt, dy_pt = _defect_bisector_offset(q1, q2, spans[0], spans[1])
            lbl = f"({_fmt_charge(q1)}/{_fmt_charge(q2)})"
            ann = ax.annotate(
                lbl,
                xy=(xf, yf),
                xytext=(dx_pt, dy_pt),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=8.2,
                color=ink_col,
                bbox=theme.label_halo_bbox(bg_color, pad=0.07, alpha=0.86),
                zorder=7.0,
            )
            patch = ann.get_bbox_patch()
            if patch is not None:
                patch.set_sketch_params(0.0, 0.0, 0.0)


def _draw_defect_band_guides(
    ax: maxes.Axes,
    e_lo: float,
    e_hi: float,
    gap: float,
    ink_col: str,
    guide_col: str,
    guide_lw: float,
) -> None:
    """Draws VBM/CBM straight guides and valence/conduction shading bands."""
    if e_lo < 0.0:
        ax.axvspan(e_lo, 0.0, color=guide_col, alpha=0.14, zorder=1.0)
    if e_hi > gap:
        ax.axvspan(gap, e_hi, color=guide_col, alpha=0.14, zorder=1.0)
    for edge_x in (0.0, gap):
        b_line = ax.axvline(
            edge_x,
            color=ink_col,
            linestyle=":",
            lw=guide_lw,
            alpha=0.55,
        )
        b_line.set_sketch_params(0.0, 0.0, 0.0)


def plot_defect_formation(
    defects: Mapping[str, Sequence[tuple[int, float]]],
    *,
    band_gap: float = 1.12,
    fermi_range: tuple[float, float] | None = None,
    show_transitions: bool = True,
    xlabel: str = "Fermi Level $E_F - E_{\\mathrm{VBM}}$ (eV)",
    ylabel: str = "Formation Energy $E^f$ (eV)",
    palette: str | Sequence[str] = "okabe_ito",
    preset: str | theme.ThemePreset = "classic",
    ax: maxes.Axes | None = None,
    title: str | None = None,
) -> maxes.Axes:
    """Plots defect formation energies vs. Fermi level in xkcd style.

    Evaluates the exact lower convex envelope ``min(E0 + q * E_F)`` across all
    charge states ``(q, E0)`` supplied per defect and labels thermodynamic
    charge-transition kinks ``(q1/q2)``.

    Args:
      defects: Mapping ``{defect_name: [(charge, Ef_at_VBM), ...]}``.
      band_gap: Host semiconductor band gap in eV.
      fermi_range: Optional ``(min_EF, max_EF)`` display window in eV.
      show_transitions: Mark and label active charge-transition levels.
      xlabel: Horizontal axis label.
      ylabel: Vertical axis label.
      palette: Series palette name or hex color list.
      preset: Visual theme preset name or ``ThemePreset``.
      ax: Optional target Matplotlib ``Axes``.
      title: Optional heading.

    Returns:
      Matplotlib ``Axes`` containing the defect formation energy diagram.

    Raises:
      StructureError: If ``defects`` is empty or ``band_gap <= 0``.
    """
    if not defects:
        raise exceptions.StructureError(
            "plot_defect_formation requires at least one defect entry."
        )
    gap = float(band_gap)
    if gap <= 0.0:
        raise exceptions.StructureError("band_gap must be strictly positive.")
    e_lo, e_hi = (
        (-0.04 * gap, 1.04 * gap)
        if fermi_range is None
        else (float(fermi_range[0]), float(fermi_range[1]))
    )
    if e_hi <= e_lo:
        raise exceptions.StructureError("fermi_range must satisfy max > min.")

    envelopes = [
        (d_name, _lower_defect_envelope(states, e_lo, e_hi))
        for d_name, states in defects.items()
    ]
    all_ys = [pt[1] for _, (curve, _) in envelopes for pt in curve]
    y_min, y_max = float(min(all_ys)), float(max(all_ys))
    y_span = max(y_max - y_min, 0.4)
    series = palettes.get_palette(palette)
    preset_obj = theme.get_preset(preset)
    sw = theme.stroke_weights(preset)
    with theme.xkcd_style(preset=preset):
        if ax is None:
            _, ax = plt.subplots(figsize=(6.4, 4.5))
        else:
            theme.style_existing_axes(ax, preset=preset)
        _draw_defect_band_guides(
            ax,
            e_lo,
            e_hi,
            gap,
            preset_obj.ink_color,
            theme.guide_color(preset),
            sw.guide,
        )
        for idx, (d_name, (curve, trans)) in enumerate(envelopes):
            _plot_single_defect(
                ax,
                d_name,
                curve,
                trans,
                series[(idx + 1) % len(series)],
                (preset_obj.ink_color, preset_obj.axes_facecolor, sw),
                (max(e_hi - e_lo, 0.2), y_span),
                show_transitions,
            )
        ax.set_xlim(e_lo, e_hi)
        ax.set_ylim(y_min - 0.08 * y_span, y_max + 0.16 * y_span)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(loc="best", frameon=True, fontsize=8.8)
        theme.apply_xkcd_spines(ax, preset=preset)
        _unsketch_legend(ax)
        if title:
            ax.set_title(title, color=preset_obj.ink_color)
        if show_transitions:
            layout.avoid_text_overlaps(
                ax,
                clamp_to_axes=True,
                draw_leaders=True,
                leader_color=preset_obj.ink_color,
                leader_lw=sw.leader * 0.85,
            )
    return ax


def _coerce_phonon_frequencies_thz(phonon_source: Any) -> np.ndarray:
    """Normalizes ``PhononBandStructure`` or array to ``(n_q, n_modes)`` THz."""
    raw = (
        phonon_source.frequencies
        if hasattr(phonon_source, "frequencies")
        else phonon_source
    )
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise exceptions.StructureError(
            "phonon_source must provide finite 1D or 2D frequencies in THz."
        )
    return arr


def _compute_phonon_thermo_fallback(
    freqs_2d: np.ndarray,
    temps_k: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    """Evaluates harmonic Bose-Einstein C_V, S, F(eV), E_ZPE(eV), & n_imag."""
    n_q = float(freqs_2d.shape[0])
    n_imag = int(np.sum(freqs_2d < -1e-3))
    if n_imag > 0:
        warnings.warn(
            f"Phonon source has {n_imag} imaginary mode entries (< -1e-3 THz); "
            "omitting unstable modes from harmonic Bose-Einstein sums.",
            UserWarning,
            stacklevel=3,
        )
    pos_freqs = freqs_2d[freqs_2d > 1e-3]
    h_ev_thz = elements.CODATA2022.thz_to_mev * 1e-3
    kb_ev = elements.CODATA2022.boltzmann_ev_k
    r_gas = kb_ev * elements.CODATA2022.ev_to_kj_mol * 1000.0
    eps_ev = pos_freqs * h_ev_thz
    zpe_ev = 0.5 * float(np.sum(eps_ev)) / n_q

    cv_arr = np.zeros_like(temps_k, dtype=np.float64)
    s_arr = np.zeros_like(temps_k, dtype=np.float64)
    f_ev_arr = np.full_like(temps_k, zpe_ev, dtype=np.float64)
    if eps_ev.size == 0:
        return cv_arr, s_arr, f_ev_arr, zpe_ev, n_imag

    for idx, t_val in enumerate(temps_k):
        t_f = float(t_val)
        if t_f <= 1e-8:
            continue
        x_all = eps_ev / (kb_ev * t_f)
        active = x_all[x_all <= 700.0]
        if active.size == 0:
            continue
        half_x = 0.5 * active
        cv_modes = np.where(
            active < 1e-4,
            1.0 - (active * active) / 12.0,
            (half_x / np.sinh(np.maximum(half_x, 1e-12))) ** 2,
        )
        exp_neg = np.exp(-active)
        ln_term = np.log1p(-np.minimum(exp_neg, 1.0 - 1e-16))
        s_modes = active / np.expm1(active) - ln_term
        cv_arr[idx] = (r_gas / n_q) * float(np.sum(cv_modes))
        s_arr[idx] = (r_gas / n_q) * float(np.sum(s_modes))
        f_ev_arr[idx] = zpe_ev + (kb_ev * t_f / n_q) * float(np.sum(ln_term))
    return cv_arr, s_arr, f_ev_arr, zpe_ev, n_imag


def _resolve_phonon_thermo_curves(
    phonon_source: Any,
    temps_k: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int, int]:
    """Computes ``(cv, s, f_ev, zpe_ev, n_modes, n_imag)`` via core or local."""
    freqs_2d = _coerce_phonon_frequencies_thz(phonon_source)
    n_modes = int(freqs_2d.shape[1])
    try:
        echem_mod = importlib.import_module(
            "xkcd_matchem.core.electrochem_thermo"
        )
    except ImportError:
        echem_mod = None
    if echem_mod is not None and hasattr(
        echem_mod, "compute_phonon_thermodynamics"
    ):
        res = echem_mod.compute_phonon_thermodynamics(phonon_source, temps_k)
        cv_raw = getattr(res, "cv_j_mol_k", getattr(res, "cv", None))
        s_raw = getattr(
            res,
            "entropy_j_mol_k",
            getattr(res, "s_j_mol_k", getattr(res, "entropy", None)),
        )
        f_ev_raw = getattr(
            res,
            "free_energy_ev",
            getattr(res, "f_ev", getattr(res, "helmholtz_ev", None)),
        )
        zpe_raw = getattr(
            res,
            "zpe_ev",
            getattr(res, "e_zpe_ev", getattr(res, "zero_point_ev", None)),
        )
        n_im = int(
            getattr(
                res,
                "n_imaginary_modes",
                getattr(res, "imaginary_mode_count", np.sum(freqs_2d < -1e-3)),
            )
        )
        if (
            cv_raw is not None
            and s_raw is not None
            and f_ev_raw is not None
            and zpe_raw is not None
        ):
            return (
                np.asarray(cv_raw, dtype=np.float64),
                np.asarray(s_raw, dtype=np.float64),
                np.asarray(f_ev_raw, dtype=np.float64),
                float(zpe_raw),
                n_modes,
                n_im,
            )
    cv_fb, s_fb, f_fb, zpe_fb, n_im_fb = _compute_phonon_thermo_fallback(
        freqs_2d, temps_k
    )
    return cv_fb, s_fb, f_fb, zpe_fb, n_modes, n_im_fb


def _validate_phonon_thermo_args(
    temp_range: tuple[float, float],
    n_points: int,
    quantities: Sequence[str],
    energy_unit: str,
) -> tuple[float, float, list[str], str]:
    """Validates ``plot_phonon_thermo`` range, quantities, and energy unit."""
    t_lo, t_hi = float(temp_range[0]), float(temp_range[1])
    if (
        not math.isfinite(t_lo)
        or not math.isfinite(t_hi)
        or t_lo < 0.0
        or t_hi <= t_lo
    ):
        raise exceptions.StructureError(
            "temp_range must satisfy 0 <= T_min < T_max."
        )
    if int(n_points) < 2:
        raise exceptions.StructureError("n_points must be at least 2.")
    u_key = energy_unit.strip().lower()
    if u_key not in ("kj/mol", "ev"):
        raise exceptions.StructureError(
            f"Unsupported energy_unit {energy_unit!r}; use 'kJ/mol' or 'eV'."
        )
    alias_map = {
        "cv": "cv",
        "s": "s",
        "entropy": "s",
        "f": "f",
        "free_energy": "f",
        "helmholtz": "f",
    }
    q_norm: list[str] = []
    for raw_q in quantities:
        k = raw_q.strip().lower()
        if k not in alias_map:
            raise exceptions.StructureError(
                f"Unsupported phonon thermo quantity {raw_q!r}."
            )
        q_norm.append(alias_map[k])
    if not q_norm:
        raise exceptions.StructureError(
            "quantities must select at least one of 'cv', 's', or 'f'."
        )
    return t_lo, t_hi, q_norm, u_key


def _draw_phonon_zpe_badge_and_axes(
    ax: maxes.Axes,
    q_norm: Sequence[str],
    bounds: tuple[float, float, float, float, float],
    zpe_info: tuple[float, int, str],
    eff_preset: str | theme.ThemePreset,
    title: str | None,
) -> None:
    """Renders E_ZPE badge, axis bounds/labels, and anti-collision layout."""
    t_lo, t_hi, max_cv, max_s, dp_limit = bounds
    zpe_ev, n_imag, f_unit_lbl = zpe_info
    preset_obj = theme.get_preset(eff_preset)
    has_cvs = "cv" in q_norm or "s" in q_norm
    zpe_kj = zpe_ev * elements.CODATA2022.ev_to_kj_mol
    badge_lines = [
        f"$E_{{\\mathrm{{ZPE}}}}$ = {zpe_ev:.3f} eV",
        f"  ({zpe_kj:.2f} kJ/mol)",
    ]
    if n_imag > 0:
        badge_lines.append(f"Imag modes: {n_imag}")
    badge = ax.text(
        0.96,
        0.16 if has_cvs else 0.92,
        "\n".join(badge_lines),
        transform=ax.transAxes,
        ha="right",
        va="bottom" if has_cvs else "top",
        fontsize=8.6,
        color=preset_obj.ink_color,
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": preset_obj.axes_facecolor,
            "edgecolor": theme.guide_color(eff_preset),
            "linewidth": 1.05,
        },
        zorder=6.0,
    )
    b_patch = badge.get_bbox_patch()
    if b_patch is not None:
        b_patch.set_sketch_params(0.0, 0.0, 0.0)

    ax.set_xlim(t_lo, t_hi)
    if has_cvs:
        top_v = max(max_cv if "cv" in q_norm else 0.0, max_s, dp_limit)
        ax.set_ylim(0.0, max(top_v * 1.16, 1.0))
        if "cv" in q_norm and "s" in q_norm:
            ax.set_ylabel("$C_V(T),\\ S(T)$ (J/(mol$\\cdot$K))")
        elif "cv" in q_norm:
            ax.set_ylabel("Heat Capacity $C_V(T)$ (J/(mol$\\cdot$K))")
        else:
            ax.set_ylabel("Vibrational Entropy $S(T)$ (J/(mol$\\cdot$K))")
    else:
        ax.set_ylabel(f"Helmholtz Free Energy $F(T)$ ({f_unit_lbl})")

    ax.set_xlabel("Temperature $T$ (K)")
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    theme.apply_xkcd_spines(ax, preset=eff_preset)
    _unsketch_legend(ax)
    if title:
        ax.set_title(title, color=preset_obj.ink_color)
    layout.avoid_text_overlaps(ax, clamp_to_axes=True)


def _plot_phonon_thermo_series(
    ax: maxes.Axes,
    temps_k: np.ndarray,
    curves: tuple[np.ndarray, np.ndarray, np.ndarray],
    q_norm: Sequence[str],
    meta: tuple[str, bool, float],
    eff_preset: str | theme.ThemePreset,
    palette: str | Sequence[str],
) -> None:
    """Plots C_V(T), S(T), F(T) curves and optional Dulong-Petit guide."""
    cv_vals, s_vals, f_disp = curves
    f_unit_lbl, show_dulong_petit, dp_limit = meta
    p_obj = theme.get_preset(eff_preset)
    sw = theme.stroke_weights(eff_preset)
    series = palettes.get_palette(palette)
    cols = tuple(
        theme.theme_series_color(
            series[k % len(series)], p_obj.axes_facecolor, p_obj.ink_color
        )
        for k in (5, 3, 6)
    )
    has_cvs = "cv" in q_norm or "s" in q_norm
    if show_dulong_petit and "cv" in q_norm:
        ax.axhline(
            dp_limit,
            color=theme.guide_color(eff_preset),
            linestyle="--",
            lw=sw.guide,
            zorder=1.8,
            label=f"Dulong-Petit ($3NR$ = {dp_limit:.1f})",
        ).set_sketch_params(0.0, 0.0, 0.0)

    if "cv" in q_norm:
        ax.plot(
            temps_k,
            cv_vals,
            color=cols[0],
            lw=sw.primary,
            zorder=3.8,
            label="$C_V(T)$",
        )
    if "s" in q_norm:
        ax.plot(
            temps_k,
            s_vals,
            color=cols[1],
            linestyle="-." if "cv" in q_norm else "-",
            lw=sw.primary,
            zorder=3.6,
            label="$S(T)$",
        )
    if "f" in q_norm and not has_cvs:
        ax.plot(
            temps_k,
            f_disp,
            color=cols[2],
            lw=sw.primary,
            zorder=3.8,
            label=f"$F(T)$ ({f_unit_lbl})",
        )
    elif "f" in q_norm and has_cvs:
        ax_f = ax.twinx()
        ax_f.tick_params(
            axis="x",
            which="both",
            bottom=False,
            top=False,
            labelbottom=False,
            labeltop=False,
        )
        ax_f.plot(
            temps_k,
            f_disp,
            color=cols[2],
            linestyle=":",
            lw=sw.overlay + 0.15,
            zorder=3.4,
            label=f"$F(T)$ ({f_unit_lbl})",
        )
        ax_f.set_ylabel(
            f"Free Energy $F(T)$ ({f_unit_lbl})", color=p_obj.ink_color
        )
        ax_f.tick_params(axis="y", colors=p_obj.ink_color)
        ax_f.spines["top"].set_visible(False)
        ax_f.spines["right"].set_visible(True)
        ax_f.spines["right"].set_edgecolor(p_obj.ink_color)
        ax_f.spines["right"].set_linewidth(p_obj.linewidth)


def plot_phonon_thermo(
    phonon_source: Any,
    *,
    temp_range: tuple[float, float] = (10.0, 1000.0),
    n_points: int = 160,
    show_dulong_petit: bool = True,
    ax: maxes.Axes | None = None,
    preset: str | theme.ThemePreset | None = None,
    quantities: Sequence[str] = ("cv", "s"),
    energy_unit: str = "kJ/mol",
    palette: str | Sequence[str] = "okabe_ito",
    title: str | None = None,
) -> tuple[mfigure.Figure, maxes.Axes]:
    """Plots harmonic Bose-Einstein phonon ``C_V(T)``, ``S(T)``, and ``F(T)``.

    Integrates positive harmonic phonon frequencies ``nu_{q,s} > 10^-3 THz``
    across ``temp_range`` using CODATA 2022 quantum statistical mechanics::

        E_ZPE = (1 / N_q) * sum_{q,s} (1 / 2) * h * nu_{q,s}
        C_V(T) = (R / N_q) * sum_{q,s} (x_{q,s}^2 * e^{x_{q,s}})
                                       / (e^{x_{q,s}} - 1)^2
        S(T) = (R / N_q) * sum_{q,s} [x_{q,s} / (e^{x_{q,s}} - 1)
                                      - ln(1 - e^{-x_{q,s}})]
        F(T) = E_ZPE + (k_B * T / N_q) * sum_{q,s} ln(1 - e^{-x_{q,s}})

    where ``x_{q,s} = h * nu_{q,s} / (k_B * T)``. Overlays a straight
    ``sw.guide`` classical Dulong-Petit asymptote ``3 N R = n_modes * R`` and an
    ink-first ``E_ZPE`` summary badge.

    Assumptions & Validity:
      - Harmonic lattice approximation at fixed volume (neglects anharmonic
        phonon-phonon interactions, thermal expansion ``C_P - C_V``, and
        electronic excitations).
      - Dynamically unstable imaginary modes (``nu < -10^-3 THz``) are flagged
        with a ``UserWarning`` and excluded from Bose-Einstein sums.

    References:
      - Born, M., & Huang, K. (1954). *Dynamical Theory of Crystal Lattices*.
        Oxford University Press.
      - Togo, A., & Tanaka, I. (2015). *Scr. Mater.* **108**, 1-5.

    Args:
      phonon_source: ``PhononBandStructure`` or 1D/2D phonon frequency array in
        THz.
      temp_range: ``(T_min, T_max)`` temperature range in Kelvin (``T_min >= 0``
        and ``T_max > T_min``).
      n_points: Number of temperature grid evaluation points (``>= 2``).
      show_dulong_petit: Draw straight horizontal ``3 N R`` classical limit.
      ax: Optional target Matplotlib ``Axes``.
      preset: Visual theme preset name or ``ThemePreset`` (``None`` uses
        ``"classic"``).
      quantities: Sequence selecting ``"cv"``, ``"s"`` (entropy), and/or ``"f"``
        (Helmholtz vibrational free energy).
      energy_unit: Free-energy unit ``"kJ/mol"`` or ``"eV"``.
      palette: Series palette name or hex sequence.
      title: Optional plot heading.

    Returns:
      Tuple ``(fig, ax)`` containing the figure and primary styled ``Axes``.

    Raises:
      StructureError: If ``phonon_source``, ``temp_range``, ``n_points``,
        ``quantities``, or ``energy_unit`` is invalid.
    """
    t_lo, t_hi, q_norm, u_key = _validate_phonon_thermo_args(
        temp_range, n_points, quantities, energy_unit
    )
    temps_k = np.linspace(t_lo, t_hi, int(n_points), dtype=np.float64)
    cv_vals, s_vals, f_ev, zpe_ev, n_modes, n_imag = (
        _resolve_phonon_thermo_curves(phonon_source, temps_k)
    )
    r_gas = (
        elements.CODATA2022.boltzmann_ev_k
        * elements.CODATA2022.ev_to_kj_mol
        * 1000.0
    )
    dp_limit = float(n_modes) * r_gas
    f_disp = (
        f_ev * elements.CODATA2022.ev_to_kj_mol if u_key == "kj/mol" else f_ev
    )
    f_unit_lbl = "kJ/mol" if u_key == "kj/mol" else "eV"
    eff_preset: str | theme.ThemePreset = (
        "classic" if preset is None else preset
    )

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

        _plot_phonon_thermo_series(
            ax,
            temps_k,
            (cv_vals, s_vals, f_disp),
            q_norm,
            (f_unit_lbl, show_dulong_petit, dp_limit),
            eff_preset,
            palette,
        )
        _draw_phonon_zpe_badge_and_axes(
            ax,
            q_norm,
            (
                t_lo,
                t_hi,
                float(np.max(cv_vals)),
                float(np.max(s_vals)) if "s" in q_norm else 0.0,
                dp_limit if (show_dulong_petit and "cv" in q_norm) else 0.0,
            ),
            (zpe_ev, n_imag, f_unit_lbl),
            eff_preset,
            title,
        )
    return fig, ax
