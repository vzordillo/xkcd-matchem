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
"""Playful xkcd-style icons for chemical elements and matchem objects."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import importlib
import math
from typing import Any
from typing import cast

from matplotlib import axes as maxes
from matplotlib import colors as mcolors
from matplotlib import patches
from matplotlib import pyplot as plt
import matplotlib.text as mtext
import numpy as np

from xkcd_matchem.core import exceptions
from xkcd_matchem.core import geometry
from xkcd_matchem.data import elements
from xkcd_matchem.render import primitives
from xkcd_matchem.style import palettes
from xkcd_matchem.style import theme


@dataclasses.dataclass(frozen=True)
class _IconStyle:
    """Resolved theme-adaptive stroke hierarchy and colors for one icon."""

    sw: theme.StrokeHierarchy
    ink: str
    bg: str
    surface: str
    guide: str


_IconFn = Callable[
    [maxes.Axes, float, float, float, str, _IconStyle, float], None
]


def _stroke_hierarchy_from_base(base_lw: float) -> theme.StrokeHierarchy:
    """Builds a 4-tier ``StrokeHierarchy`` from an active rcParams linewidth."""
    base = max(0.8, float(base_lw))
    return theme.StrokeHierarchy(
        primary=round(base, 2),
        frame=round(max(base, base * 1.06), 2),
        overlay=round(max(1.05, base * 0.70), 2),
        guide=round(max(0.75, base * 0.52), 2),
        leader=round(max(0.90, base * 0.60), 2),
    )


def _resolve_icon_style(
    ax: maxes.Axes,
    preset: str | theme.ThemePreset | None = None,
    edgecolor: str | None = None,
) -> _IconStyle:
    """Resolves theme-adaptive strokes, surface fill, and muted guide colors."""
    if preset is not None:
        p_obj = theme.get_preset(preset)
        sw = theme.stroke_weights(p_obj)
        bg = mcolors.to_hex(p_obj.axes_facecolor)
        guide = theme.guide_color(p_obj)
        ink = p_obj.ink_color if edgecolor is None else edgecolor
    else:
        rc_bg = str(plt.rcParams.get("axes.facecolor", palettes.PAPER))
        try:
            bg = mcolors.to_hex(ax.get_facecolor())
        except ValueError:
            bg = mcolors.to_hex(rc_bg)
        base_lw = float(plt.rcParams.get("lines.linewidth", 1.8))
        sw = _stroke_hierarchy_from_base(base_lw)
        guide = theme.theme_muted_guide(bg)
        rc_ink = str(plt.rcParams.get("axes.edgecolor", palettes.INK))
        if edgecolor is not None:
            ink = edgecolor
        elif theme.is_dark_background(bg) and theme.is_dark_background(rc_ink):
            ink = palettes.DARK_CHALK
        else:
            ink = rc_ink

    if theme.is_dark_background(bg):
        surface = theme.blend_colors(bg, ink, 0.10)
    else:
        surface = theme.blend_colors(bg, "#FFFFFF", 0.75)
    return _IconStyle(sw=sw, ink=ink, bg=bg, surface=surface, guide=guide)


def _tint_surface(color: str, bg: str, weight: float) -> str:
    """Blends ``bg`` toward ``color`` so dark themes never wash out to white."""
    return theme.blend_colors(bg, color, weight)


def _adapt_accent(color: str, style: _IconStyle, min_ratio: float = 3.2) -> str:
    """Adapts an icon accent color for dark-background WCAG visibility."""
    return theme.theme_series_color(
        color, style.bg, style.ink, min_ratio=min_ratio
    )


def _data_span_points(
    ax: maxes.Axes,
    cx: float,
    cy: float,
    data_span: float,
) -> float:
    """Measures physical point span of ``data_span`` around ``(cx, cy)``."""
    span = max(abs(float(data_span)), 1e-6)
    fig = ax.get_figure()
    dpi = float(getattr(fig, "dpi", 100.0) or 100.0)
    p0 = ax.transData.transform((cx - 0.5 * span, cy - 0.5 * span))
    p1 = ax.transData.transform((cx + 0.5 * span, cy + 0.5 * span))
    px_span = min(abs(float(p1[0] - p0[0])), abs(float(p1[1] - p0[1])))
    if not math.isfinite(px_span) or px_span <= 0.0:
        return 48.0 * span
    return px_span * 72.0 / max(dpi, 1.0)


class _DataScaledText(mtext.Text):
    """Text artist that scales fontsize proportionally to physical data size."""

    def __init__(
        self,
        x: float,
        y: float,
        text: str,
        *,
        anchor_xy: tuple[float, float],
        data_span: float,
        pt_ratio: float,
        min_pt: float,
        max_pt: float,
        **kwargs: Any,
    ) -> None:
        self._anchor_xy = (float(anchor_xy[0]), float(anchor_xy[1]))
        self._data_span = float(data_span)
        self._pt_ratio = float(pt_ratio)
        self._min_pt = float(min_pt)
        self._max_pt = float(max_pt)
        super().__init__(x=x, y=y, text=text, **kwargs)

    def sync_scaled_fontsize(self) -> None:
        """Recomputes proportional point size from live ``ax.transData``."""
        ax = self.axes
        if not isinstance(ax, maxes.Axes):
            return
        span_pt = _data_span_points(
            ax, self._anchor_xy[0], self._anchor_xy[1], self._data_span
        )
        target_pt = max(
            self._min_pt, min(self._max_pt, span_pt * self._pt_ratio)
        )
        self.set_fontsize(target_pt)

    def draw(self, renderer: Any) -> None:
        """Updates proportional fontsize right before glyph rasterization."""
        self.sync_scaled_fontsize()
        super().draw(renderer)


def _add_scaled_text(
    ax: maxes.Axes,
    x: float,
    y: float,
    text: str,
    *,
    anchor_xy: tuple[float, float],
    data_span: float,
    pt_ratio: float,
    min_pt: float = 1.2,
    max_pt: float = 26.0,
    color: str,
    ha: str = "center",
    va: str = "center",
    zorder: float = 5.3,
) -> _DataScaledText:
    """Attaches a ``_DataScaledText`` artist to ``ax`` and initializes size."""
    init_pt = max(
        min_pt,
        min(
            max_pt,
            _data_span_points(ax, anchor_xy[0], anchor_xy[1], data_span)
            * pt_ratio,
        ),
    )
    artist = _DataScaledText(
        float(x),
        float(y),
        text,
        anchor_xy=anchor_xy,
        data_span=data_span,
        pt_ratio=pt_ratio,
        min_pt=min_pt,
        max_pt=max_pt,
        fontsize=init_pt,
        color=color,
        ha=ha,
        va=va,
        zorder=zorder,
        clip_on=True,
    )
    cast(Any, ax)._add_text(artist)  # noqa: SLF001  # pylint: disable=protected-access
    artist.sync_scaled_fontsize()
    return artist


def _icon_flask(
    ax: maxes.Axes,
    cx: float,
    cy: float,
    s: float,
    col: str,
    style: _IconStyle,
    z: float,
) -> None:
    """Erlenmeyer flask with bubbling solution."""
    acc = _adapt_accent(col, style)
    neck_w = 0.22 * s
    base_w = 0.86 * s
    body = np.array(
        [
            [cx - neck_w, cy + 0.50 * s],
            [cx - neck_w, cy + 0.22 * s],
            [cx - 0.5 * base_w, cy - 0.44 * s],
            [cx + 0.5 * base_w, cy - 0.44 * s],
            [cx + neck_w, cy + 0.22 * s],
            [cx + neck_w, cy + 0.50 * s],
        ]
    )
    liquid = np.array(
        [
            [cx - 0.34 * s, cy - 0.10 * s],
            [cx - 0.43 * s, cy - 0.44 * s],
            [cx + 0.43 * s, cy - 0.44 * s],
            [cx + 0.34 * s, cy - 0.10 * s],
        ]
    )
    ax.add_patch(
        patches.Polygon(
            liquid,
            closed=True,
            facecolor=acc,
            edgecolor="none",
            alpha=0.74,
            zorder=z,
        )
    )
    ax.add_patch(
        patches.Polygon(
            body,
            closed=True,
            facecolor="none",
            edgecolor=style.ink,
            linewidth=style.sw.primary,
            joinstyle="round",
            zorder=z + 0.2,
        )
    )
    ax.plot(
        [cx - neck_w * 1.25, cx + neck_w * 1.25],
        [cy + 0.50 * s, cy + 0.50 * s],
        color=style.ink,
        linewidth=style.sw.frame,
        zorder=z + 0.3,
    )
    for bx, by, br in (
        (-0.08, -0.24, 0.055),
        (0.11, -0.29, 0.045),
        (0.02, 0.04, 0.048),
    ):
        ax.add_patch(
            patches.Circle(
                (cx + bx * s, cy + by * s),
                radius=br * s,
                facecolor=style.surface,
                edgecolor=style.ink,
                linewidth=style.sw.guide,
                zorder=z + 0.4,
            )
        )


def _icon_beaker(
    ax: maxes.Axes,
    cx: float,
    cy: float,
    s: float,
    col: str,
    style: _IconStyle,
    z: float,
) -> None:
    """Graduated chemistry beaker with liquid level and tick marks."""
    acc = _adapt_accent(col, style)
    w = 0.72 * s
    h = 0.86 * s
    x0, y0 = cx - 0.5 * w, cy - 0.5 * h
    ax.add_patch(
        patches.Rectangle(
            (x0 + 0.03 * s, y0 + 0.02 * s),
            w - 0.06 * s,
            0.52 * h,
            facecolor=acc,
            edgecolor="none",
            alpha=0.72,
            zorder=z,
        )
    )
    ax.plot(
        [x0 - 0.06 * s, x0, x0, x0 + w, x0 + w],
        [y0 + h, y0 + h - 0.05 * s, y0, y0, y0 + h],
        color=style.ink,
        linewidth=style.sw.primary,
        zorder=z + 0.2,
    )
    for frac in (0.25, 0.45, 0.65):
        ax.plot(
            [x0 + 0.10 * w, x0 + 0.36 * w],
            [y0 + frac * h, y0 + frac * h],
            color=style.ink,
            linewidth=style.sw.guide,
            zorder=z + 0.3,
        )


def _icon_atom(
    ax: maxes.Axes,
    cx: float,
    cy: float,
    s: float,
    col: str,
    style: _IconStyle,
    z: float,
) -> None:
    """Three-orbit stylized Rutherford-Bohr atom icon."""
    acc = _adapt_accent(col, style)
    for angle in (0.0, 60.0, 120.0):
        ax.add_patch(
            patches.Ellipse(
                (cx, cy),
                width=0.98 * s,
                height=0.38 * s,
                angle=angle,
                facecolor="none",
                edgecolor=style.ink,
                linewidth=style.sw.overlay,
                zorder=z,
            )
        )
    primitives.draw_atom_sphere(
        ax,
        cx,
        cy,
        radius=0.14 * s,
        facecolor=acc,
        edgecolor=style.ink,
        linewidth=style.sw.overlay,
        zorder=z + 0.3,
    )


def _icon_molecule(
    ax: maxes.Axes,
    cx: float,
    cy: float,
    s: float,
    col: str,
    style: _IconStyle,
    z: float,
) -> None:
    """Ball-and-stick triatomic molecule icon."""
    acc = _adapt_accent(col, style)
    h_fill = (
        theme.blend_colors(style.bg, style.ink, 0.72)
        if theme.is_dark_background(style.bg)
        else "#F5F5F5"
    )
    pts = [
        (cx, cy + 0.14 * s),
        (cx - 0.34 * s, cy - 0.20 * s),
        (cx + 0.34 * s, cy - 0.20 * s),
    ]
    for p1 in pts[1:]:
        ax.plot(
            [pts[0][0], p1[0]],
            [pts[0][1], p1[1]],
            color=style.ink,
            linewidth=style.sw.primary,
            zorder=z,
        )
    primitives.draw_atom_sphere(
        ax,
        pts[0][0],
        pts[0][1],
        0.18 * s,
        acc,
        style.ink,
        linewidth=style.sw.overlay,
        zorder=z + 0.3,
    )
    for px, py in pts[1:]:
        primitives.draw_atom_sphere(
            ax,
            px,
            py,
            0.12 * s,
            h_fill,
            style.ink,
            linewidth=style.sw.overlay,
            zorder=z + 0.3,
        )


def _icon_benzene(
    ax: maxes.Axes,
    cx: float,
    cy: float,
    s: float,
    col: str,
    style: _IconStyle,
    z: float,
) -> None:
    """Aromatic benzene hexagon with inner ring."""
    acc = _adapt_accent(col, style)
    angles = np.linspace(0.0, 2.0 * np.pi, 7)[:-1] + np.pi / 6.0
    r = 0.44 * s
    hex_pts = np.column_stack(
        [cx + r * np.cos(angles), cy + r * np.sin(angles)]
    )
    ax.add_patch(
        patches.Polygon(
            hex_pts,
            closed=True,
            facecolor=_tint_surface(acc, style.bg, 0.28),
            edgecolor=style.ink,
            linewidth=style.sw.primary,
            zorder=z,
        )
    )
    ax.add_patch(
        patches.Circle(
            (cx, cy),
            radius=0.25 * s,
            facecolor="none",
            edgecolor=style.ink,
            linewidth=style.sw.overlay,
            linestyle="--",
            zorder=z + 0.2,
        )
    )


def _icon_crystal(
    ax: maxes.Axes,
    cx: float,
    cy: float,
    s: float,
    col: str,
    style: _IconStyle,
    z: float,
) -> None:
    """Simple cubic unit cell icon with all 8 corners and 12 edges."""
    acc = _adapt_accent(col, style)
    cell = np.eye(3, dtype=np.float64)
    cam = geometry.Camera(azimuth=-118.0, elevation=24.0)
    corners_2d, depths, back_idx = geometry.cell_corners_projected(cell, cam)
    span = max(float(np.max(np.abs(corners_2d))), 1e-6)
    pts = np.column_stack(
        [
            cx + corners_2d[:, 0] * (0.44 * s / span),
            cy + corners_2d[:, 1] * (0.44 * s / span),
        ]
    )
    edge_pairs = (
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 4),
        (1, 5),
        (2, 4),
        (2, 6),
        (3, 5),
        (3, 6),
        (4, 7),
        (5, 7),
        (6, 7),
    )
    ax.add_patch(
        patches.Polygon(
            pts[[0, 1, 4, 2]],
            closed=True,
            facecolor=_tint_surface(acc, style.bg, 0.42),
            edgecolor="none",
            alpha=0.55,
            zorder=z,
        )
    )
    for u, v in edge_pairs:
        if back_idx in (u, v):
            ax.plot(
                [pts[u, 0], pts[v, 0]],
                [pts[u, 1], pts[v, 1]],
                color=style.guide,
                linestyle=(0, (3, 2)),
                linewidth=style.sw.guide,
                zorder=z + 0.1,
            )
    primitives.draw_atom_sphere(
        ax,
        float(pts[back_idx, 0]),
        float(pts[back_idx, 1]),
        0.068 * s,
        _tint_surface(acc, style.bg, 0.65),
        style.ink,
        linewidth=style.sw.guide,
        alpha=0.80,
        zorder=z + 0.15,
    )
    for u, v in edge_pairs:
        if back_idx not in (u, v):
            ax.plot(
                [pts[u, 0], pts[v, 0]],
                [pts[u, 1], pts[v, 1]],
                color=style.ink,
                linewidth=style.sw.overlay,
                zorder=z + 0.25,
            )
    for idx in sorted(range(8), key=lambda k: float(depths[k])):
        if idx == back_idx:
            continue
        primitives.draw_atom_sphere(
            ax,
            float(pts[idx, 0]),
            float(pts[idx, 1]),
            0.075 * s,
            acc,
            style.ink,
            linewidth=style.sw.overlay,
            zorder=z + 0.4,
        )


def _icon_graphene(
    ax: maxes.Axes,
    cx: float,
    cy: float,
    s: float,
    col: str,
    style: _IconStyle,
    z: float,
) -> None:
    """2D honeycomb graphene lattice swatch."""
    acc = _adapt_accent(col, style)
    r = 0.21 * s
    dx = 1.5 * r
    dy = math.sqrt(3.0) * r
    centers = [
        (cx - dx * 0.5, cy),
        (cx + dx * 0.5, cy + 0.5 * dy),
        (cx + dx * 0.5, cy - 0.5 * dy),
    ]
    angles = np.linspace(0.0, 2.0 * np.pi, 7)[:-1]
    for hx, hy in centers:
        pts = np.column_stack(
            [hx + r * np.cos(angles), hy + r * np.sin(angles)]
        )
        ax.add_patch(
            patches.Polygon(
                pts,
                closed=True,
                facecolor=_tint_surface(acc, style.bg, 0.35),
                edgecolor=style.ink,
                linewidth=style.sw.overlay,
                zorder=z,
            )
        )


def _icon_battery(
    ax: maxes.Axes,
    cx: float,
    cy: float,
    s: float,
    col: str,
    style: _IconStyle,
    z: float,
) -> None:
    """Rechargeable Li-ion battery cell with charge bars."""
    acc = _adapt_accent(col, style)
    w, h = 0.80 * s, 0.48 * s
    x0, y0 = cx - 0.5 * w, cy - 0.5 * h
    ax.add_patch(
        patches.FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle=f"round,pad={0.02 * s},rounding_size={0.06 * s}",
            facecolor=style.surface,
            edgecolor=style.ink,
            linewidth=style.sw.primary,
            zorder=z,
        )
    )
    ax.add_patch(
        patches.Rectangle(
            (x0 + w + 0.01 * s, cy - 0.12 * s),
            0.09 * s,
            0.24 * s,
            facecolor=style.ink,
            edgecolor=style.ink,
            linewidth=style.sw.guide,
            zorder=z,
        )
    )
    for k in range(3):
        ax.add_patch(
            patches.Rectangle(
                (x0 + (0.08 + k * 0.23) * w, y0 + 0.14 * h),
                0.17 * w,
                0.72 * h,
                facecolor=acc,
                edgecolor=style.ink,
                linewidth=style.sw.guide,
                zorder=z + 0.2,
            )
        )


def _icon_catalyst(
    ax: maxes.Axes,
    cx: float,
    cy: float,
    s: float,
    col: str,
    style: _IconStyle,
    z: float,
) -> None:
    """Catalytic surface slab with adsorbed species and activity spark."""
    acc = _adapt_accent(col, style)
    ax.add_patch(
        patches.Rectangle(
            (cx - 0.44 * s, cy - 0.42 * s),
            0.88 * s,
            0.28 * s,
            facecolor=_tint_surface(acc, style.bg, 0.58),
            edgecolor=style.ink,
            linewidth=style.sw.primary,
            hatch="///",
            zorder=z,
        )
    )
    ax.plot(
        [cx, cx],
        [cy - 0.14 * s, cy + 0.10 * s],
        color=style.ink,
        linestyle="--",
        linewidth=style.sw.guide,
        zorder=z + 0.2,
    )
    primitives.draw_atom_sphere(
        ax,
        cx,
        cy + 0.16 * s,
        0.14 * s,
        "#E76F51",
        style.ink,
        linewidth=style.sw.overlay,
        zorder=z + 0.3,
    )
    primitives.draw_atom_sphere(
        ax,
        cx + 0.22 * s,
        cy + 0.30 * s,
        0.10 * s,
        "#F4A261",
        style.ink,
        linewidth=style.sw.overlay,
        zorder=z + 0.3,
    )


def _icon_magnet(
    ax: maxes.Axes,
    cx: float,
    cy: float,
    s: float,
    col: str,
    style: _IconStyle,
    z: float,
) -> None:
    """Classic U-shaped horseshoe magnet icon."""
    acc = _adapt_accent(col, style)
    tip_fill = (
        theme.blend_colors(style.bg, style.ink, 0.34)
        if theme.is_dark_background(style.bg)
        else "#E5E7EB"
    )
    theta = np.linspace(0.0, np.pi, 24)
    r_out, r_in = 0.36 * s, 0.18 * s
    outer = np.column_stack(
        [cx + r_out * np.cos(theta), cy + 0.08 * s + r_out * np.sin(theta)]
    )
    inner = np.column_stack(
        [cx + r_in * np.cos(theta), cy + 0.08 * s + r_in * np.sin(theta)]
    )
    pts = np.vstack(
        [
            [[cx + r_out, cy - 0.36 * s]],
            outer,
            [[cx - r_out, cy - 0.36 * s]],
            [[cx - r_in, cy - 0.36 * s]],
            inner[::-1],
            [[cx + r_in, cy - 0.36 * s]],
        ]
    )
    ax.add_patch(
        patches.Polygon(
            pts,
            closed=True,
            facecolor=acc,
            edgecolor=style.ink,
            linewidth=style.sw.primary,
            zorder=z,
        )
    )
    for sx in (-r_out, r_in):
        ax.add_patch(
            patches.Rectangle(
                (cx + sx, cy - 0.36 * s),
                r_out - r_in,
                0.15 * s,
                facecolor=tip_fill,
                edgecolor=style.ink,
                linewidth=style.sw.overlay,
                zorder=z + 0.2,
            )
        )


def _icon_photon(
    ax: maxes.Axes,
    cx: float,
    cy: float,
    s: float,
    col: str,
    style: _IconStyle,
    z: float,
) -> None:
    """Wavy photon / spectroscopy light arrow icon."""
    acc = _adapt_accent(col, style, min_ratio=3.5)
    xs = np.linspace(cx - 0.44 * s, cx + 0.30 * s, 40)
    ys = cy + 0.14 * s * np.sin(np.linspace(0.0, 5.0 * np.pi, 40))
    ax.plot(xs, ys, color=acc, linewidth=style.sw.primary, zorder=z)
    ax.annotate(
        "",
        xy=(cx + 0.48 * s, cy),
        xytext=(cx + 0.24 * s, cy),
        arrowprops={"arrowstyle": "->", "color": acc, "lw": style.sw.primary},
        zorder=z + 0.2,
    )
    _add_scaled_text(
        ax,
        cx,
        cy + 0.28 * s,
        "h\u03bd",
        anchor_xy=(cx, cy),
        data_span=s,
        pt_ratio=0.15,
        max_pt=18.0,
        color=style.ink,
        zorder=z + 0.3,
    )


def _icon_xrd(
    ax: maxes.Axes,
    cx: float,
    cy: float,
    s: float,
    col: str,
    style: _IconStyle,
    z: float,
) -> None:
    """Mini Bragg diffraction peaks icon."""
    acc = _adapt_accent(col, style, min_ratio=3.5)
    xs = np.linspace(-0.44, 0.44, 80)
    ys = (
        0.58 * np.exp(-(((xs + 0.18) / 0.045) ** 2))
        + 0.38 * np.exp(-(((xs - 0.06) / 0.045) ** 2))
        + 0.24 * np.exp(-(((xs - 0.27) / 0.045) ** 2))
    )
    px = cx + xs * s
    py = cy - 0.30 * s + ys * s
    ax.fill_between(px, cy - 0.30 * s, py, color=acc, alpha=0.35, zorder=z)
    ax.plot(px, py, color=acc, linewidth=style.sw.overlay, zorder=z + 0.2)
    ax.plot(
        [cx - 0.46 * s, cx + 0.46 * s],
        [cy - 0.30 * s, cy - 0.30 * s],
        color=style.ink,
        linewidth=style.sw.primary,
        zorder=z + 0.3,
    )


def _icon_thermometer(
    ax: maxes.Axes,
    cx: float,
    cy: float,
    s: float,
    col: str,
    style: _IconStyle,
    z: float,
) -> None:
    """Laboratory bulb thermometer icon."""
    acc = _adapt_accent(col, style)
    ax.add_patch(
        patches.FancyBboxPatch(
            (cx - 0.09 * s, cy - 0.20 * s),
            0.18 * s,
            0.66 * s,
            boxstyle=f"round,pad={0.01 * s},rounding_size={0.09 * s}",
            facecolor=style.surface,
            edgecolor=style.ink,
            linewidth=style.sw.primary,
            zorder=z,
        )
    )
    ax.add_patch(
        patches.Rectangle(
            (cx - 0.045 * s, cy - 0.22 * s),
            0.09 * s,
            0.46 * s,
            facecolor=acc,
            edgecolor="none",
            zorder=z + 0.1,
        )
    )
    ax.add_patch(
        patches.Circle(
            (cx, cy - 0.28 * s),
            radius=0.17 * s,
            facecolor=acc,
            edgecolor=style.ink,
            linewidth=style.sw.primary,
            zorder=z + 0.2,
        )
    )


def _icon_flame(
    ax: maxes.Axes,
    cx: float,
    cy: float,
    s: float,
    col: str,
    style: _IconStyle,
    z: float,
) -> None:
    """Furnace / Bunsen heat flame icon."""
    acc = _adapt_accent(col, style)
    outer = np.array(
        [
            [cx, cy + 0.48 * s],
            [cx + 0.28 * s, cy + 0.06 * s],
            [cx + 0.32 * s, cy - 0.22 * s],
            [cx + 0.14 * s, cy - 0.42 * s],
            [cx - 0.14 * s, cy - 0.42 * s],
            [cx - 0.32 * s, cy - 0.22 * s],
            [cx - 0.24 * s, cy + 0.08 * s],
        ]
    )
    inner = np.array(
        [
            [cx, cy + 0.16 * s],
            [cx + 0.14 * s, cy - 0.16 * s],
            [cx, cy - 0.36 * s],
            [cx - 0.14 * s, cy - 0.16 * s],
        ]
    )
    ax.add_patch(
        patches.Polygon(
            outer,
            closed=True,
            facecolor=acc,
            edgecolor=style.ink,
            lw=style.sw.primary,
            zorder=z,
        )
    )
    ax.add_patch(
        patches.Polygon(
            inner,
            closed=True,
            facecolor="#FDE047",
            edgecolor="none",
            zorder=z + 0.2,
        )
    )


def _icon_dft_cpu(
    ax: maxes.Axes,
    cx: float,
    cy: float,
    s: float,
    col: str,
    style: _IconStyle,
    z: float,
) -> None:
    """Compute chip icon for DFT / MD / HPC workflows."""
    chip_col = (
        theme.blend_colors(col, "#7C93C3", 0.32)
        if theme.is_dark_background(style.bg) and col.lower() == "#3d405b"
        else col
    )
    w = 0.56 * s
    chip = patches.FancyBboxPatch(
        (cx - 0.5 * w, cy - 0.5 * w),
        w,
        w,
        boxstyle=f"round,pad={0.02 * s},rounding_size={0.06 * s}",
        facecolor=chip_col,
        edgecolor=style.ink,
        linewidth=style.sw.primary,
        zorder=z,
    )
    ax.add_patch(chip)
    for offset in (-0.16, 0.0, 0.16):
        ax.plot(
            [cx + offset * s, cx + offset * s],
            [cy + 0.28 * s, cy + 0.44 * s],
            color=style.ink,
            lw=style.sw.overlay,
            zorder=z - 0.1,
        )
        ax.plot(
            [cx + offset * s, cx + offset * s],
            [cy - 0.28 * s, cy - 0.44 * s],
            color=style.ink,
            lw=style.sw.overlay,
            zorder=z - 0.1,
        )
        ax.plot(
            [cx + 0.28 * s, cx + 0.44 * s],
            [cy + offset * s, cy + offset * s],
            color=style.ink,
            lw=style.sw.overlay,
            zorder=z - 0.1,
        )
        ax.plot(
            [cx - 0.28 * s, cx - 0.44 * s],
            [cy + offset * s, cy + offset * s],
            color=style.ink,
            lw=style.sw.overlay,
            zorder=z - 0.1,
        )
    txt_col = theme.best_contrast_text(mcolors.to_hex(chip_col))
    _add_scaled_text(
        ax,
        cx,
        cy,
        "DFT",
        anchor_xy=(cx, cy),
        data_span=s,
        pt_ratio=0.14,
        max_pt=16.5,
        color=txt_col,
        zorder=z + 0.2,
    )


def _icon_neural_net(
    ax: maxes.Axes,
    cx: float,
    cy: float,
    s: float,
    col: str,
    style: _IconStyle,
    z: float,
) -> None:
    """Mini 3-layer graph neural network / MLIP icon."""
    acc = _adapt_accent(col, style)
    layers = [
        [(cx - 0.34 * s, cy - 0.22 * s), (cx - 0.34 * s, cy + 0.22 * s)],
        [
            (cx, cy - 0.30 * s),
            (cx, cy),
            (cx, cy + 0.30 * s),
        ],
        [(cx + 0.34 * s, cy - 0.16 * s), (cx + 0.34 * s, cy + 0.16 * s)],
    ]
    for l_idx in range(2):
        for p0 in layers[l_idx]:
            for p1 in layers[l_idx + 1]:
                ax.plot(
                    [p0[0], p1[0]],
                    [p0[1], p1[1]],
                    color=style.guide,
                    linewidth=style.sw.guide,
                    alpha=0.85,
                    zorder=z,
                )
    for layer in layers:
        for px, py in layer:
            primitives.draw_atom_sphere(
                ax,
                px,
                py,
                0.08 * s,
                acc,
                style.ink,
                linewidth=style.sw.overlay,
                zorder=z + 0.3,
            )


_ICON_REGISTRY: dict[str, tuple[_IconFn, str]] = {
    "flask": (_icon_flask, "#2A9D8F"),
    "beaker": (_icon_beaker, "#56B4E9"),
    "atom": (_icon_atom, "#E76F51"),
    "molecule": (_icon_molecule, "#E63946"),
    "benzene": (_icon_benzene, "#457B9D"),
    "crystal": (_icon_crystal, "#56B4E9"),
    "graphene": (_icon_graphene, "#2A9D8F"),
    "battery": (_icon_battery, "#2ECC71"),
    "catalyst": (_icon_catalyst, "#7F8C9A"),
    "magnet": (_icon_magnet, "#E74C3C"),
    "photon": (_icon_photon, "#E69F00"),
    "xrd": (_icon_xrd, "#0072B2"),
    "thermometer": (_icon_thermometer, "#D55E00"),
    "flame": (_icon_flame, "#F4A261"),
    "dft": (_icon_dft_cpu, "#3D405B"),
    "neural_net": (_icon_neural_net, "#9B5DE5"),
}


def _load_extra_catalog_icons() -> dict[str, Any]:
    """Loads optional extra icon definitions from ``character_rig`` catalog."""
    try:
        rig_mod = importlib.import_module("xkcd_matchem.render.character_rig")
    except ImportError:
        return {}
    loader_fn = getattr(rig_mod, "load_storytelling_catalog", None)
    if not callable(loader_fn):
        return {}
    try:
        catalog = loader_fn()
    except (OSError, ValueError, TypeError):
        return {}
    raw_icons = catalog.get("icons", {}) if isinstance(catalog, Mapping) else {}
    if not isinstance(raw_icons, Mapping):
        return {}
    return {
        str(k).strip().lower(): val
        for k, val in raw_icons.items()
        if str(k).strip().lower() not in _ICON_REGISTRY
    }


def _resolve_catalog_role(
    role: str | None,
    accent: str,
    style: _IconStyle,
    fill_bg: str | None = None,
) -> str:
    """Resolves semantic ``color_role`` against active light/dark icon style."""
    if not role or role == "none":
        return "none"
    key = role.strip().lower()
    direct = {
        "ink": style.ink,
        "bg": style.bg,
        "surface": style.surface,
        "guide": style.guide,
    }
    if key in direct:
        return direct[key]
    if key in ("accent", "accent_tint"):
        acc = _adapt_accent(accent, style)
        return (
            _tint_surface(acc, style.bg, 0.35)
            if key == "accent_tint"
            else acc
        )
    if key == "contrast_text":
        ref = fill_bg if fill_bg and fill_bg != "none" else accent
        return theme.best_contrast_text(mcolors.to_hex(ref))
    return key if key.startswith("#") else style.ink


def _resolve_catalog_tier(tier: str | None, sw: theme.StrokeHierarchy) -> float:
    """Maps a catalog ``stroke_tier`` string to a 4-tier ``StrokeHierarchy``."""
    key = (tier or "primary").strip().lower()
    mapping = {
        "primary": sw.primary,
        "frame": sw.frame,
        "overlay": sw.overlay,
        "leader": sw.leader,
        "guide": sw.guide,
    }
    return mapping.get(key, sw.primary)


def _catalog_coord_shift(prims: Sequence[Mapping[str, Any]]) -> float:
    """Detects whether catalog icon coords live in ``[0, 1]`` or centered."""
    vals: list[float] = []
    for prim in prims:
        for field in ("cx", "cy", "x", "y"):
            if field in prim:
                vals.append(float(prim[field]))
        for pt in prim.get("points", ()):
            if isinstance(pt, Sequence) and len(pt) >= 2:
                vals.extend([float(pt[0]), float(pt[1])])
    if vals and min(vals) >= -0.05 and max(vals) > 0.65:
        return -0.5
    return 0.0


def _draw_one_catalog_prim(
    ax: maxes.Axes,
    prim: Mapping[str, Any],
    *,
    cx: float,
    cy: float,
    s: float,
    shift: float,
    accent: str,
    style: _IconStyle,
    zorder: float,
) -> None:
    """Renders a single normalized catalog primitive onto ``ax``."""
    kind = str(prim.get("kind", "")).strip().lower()
    lw = _resolve_catalog_tier(prim.get("stroke_tier"), style.sw)
    fill_role = prim.get("fill_role", prim.get("facecolor"))
    stroke_role = prim.get(
        "stroke_role", prim.get("color_role", prim.get("edgecolor", "ink"))
    )
    if fill_role is None and bool(prim.get("filled", False)):
        fill_role = prim.get("color_role", "accent")
    face = _resolve_catalog_role(
        str(fill_role) if fill_role is not None else "none", accent, style
    )
    edge = _resolve_catalog_role(
        str(stroke_role) if stroke_role is not None else "ink", accent, style
    )
    alpha = float(prim.get("alpha", 1.0))
    ls = str(prim.get("linestyle", "-"))

    if kind == "circle":
        px = cx + (float(prim.get("cx", 0.0)) + shift) * s
        py = cy + (float(prim.get("cy", 0.0)) + shift) * s
        ax.add_patch(
            patches.Circle(
                (px, py),
                radius=float(prim.get("r", 0.1)) * s,
                facecolor=face,
                edgecolor=edge,
                linewidth=lw,
                linestyle=ls,
                alpha=alpha,
                zorder=zorder,
            )
        )
    elif kind == "ellipse":
        px = cx + (float(prim.get("cx", 0.0)) + shift) * s
        py = cy + (float(prim.get("cy", 0.0)) + shift) * s
        ax.add_patch(
            patches.Ellipse(
                (px, py),
                width=2.0 * float(prim.get("rx", 0.15)) * s,
                height=2.0 * float(prim.get("ry", 0.10)) * s,
                angle=float(prim.get("angle_deg", 0.0)),
                facecolor=face,
                edgecolor=edge,
                linewidth=lw,
                linestyle=ls,
                alpha=alpha,
                zorder=zorder,
            )
        )
    elif kind == "arc":
        px = cx + (float(prim.get("cx", 0.0)) + shift) * s
        py = cy + (float(prim.get("cy", 0.0)) + shift) * s
        ax.add_patch(
            patches.Arc(
                (px, py),
                width=2.0 * float(prim.get("rx", 0.15)) * s,
                height=2.0 * float(prim.get("ry", 0.15)) * s,
                angle=float(prim.get("angle_deg", 0.0)),
                theta1=float(prim.get("theta1", 0.0)),
                theta2=float(prim.get("theta2", 180.0)),
                edgecolor=edge if edge != "none" else style.ink,
                linewidth=lw,
                linestyle=ls,
                alpha=alpha,
                zorder=zorder,
            )
        )
    elif kind == "polyline":
        raw_pts = prim.get("points", ())
        if not raw_pts:
            return
        pts = np.asarray(
            [
                [
                    cx + (float(pt[0]) + shift) * s,
                    cy + (float(pt[1]) + shift) * s,
                ]
                for pt in raw_pts
            ],
            dtype=np.float64,
        )
        closed = bool(prim.get("closed", False))
        if closed or face != "none":
            ax.add_patch(
                patches.Polygon(
                    pts,
                    closed=closed,
                    facecolor=face,
                    edgecolor=edge,
                    linewidth=lw,
                    linestyle=ls,
                    alpha=alpha,
                    joinstyle="round",
                    zorder=zorder,
                )
            )
        else:
            ax.plot(
                pts[:, 0],
                pts[:, 1],
                color=edge if edge != "none" else style.ink,
                linewidth=lw,
                linestyle=ls,
                alpha=alpha,
                solid_capstyle="round",
                zorder=zorder,
            )
    elif kind == "text":
        px = cx + (float(prim.get("x", 0.0)) + shift) * s
        py = cy + (float(prim.get("y", 0.0)) + shift) * s
        txt_role = str(prim.get("color_role", "ink"))
        txt_col = _resolve_catalog_role(txt_role, accent, style)
        scale_f = float(prim.get("size_scale", 1.0))
        _add_scaled_text(
            ax,
            px,
            py,
            str(prim.get("text", "")),
            anchor_xy=(cx, cy),
            data_span=s,
            pt_ratio=0.145 * scale_f,
            color=txt_col,
            zorder=zorder,
        )


def _draw_catalog_icon(
    ax: maxes.Axes,
    spec: Any,
    cx: float,
    cy: float,
    s: float,
    color_override: str | None,
    style: _IconStyle,
    zorder: float,
) -> None:
    """Renders an extra catalog icon specification from ``character_rig``."""
    if isinstance(spec, Mapping):
        raw_prims = spec.get("primitives", ())
        default_col = str(
            spec.get(
                "default_accent",
                spec.get("default_color", spec.get("color", "#56B4E9")),
            )
        )
    elif isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        raw_prims = spec
        default_col = "#56B4E9"
    else:
        return
    prims = [p for p in raw_prims if isinstance(p, Mapping)]
    if not prims:
        return
    accent = default_col if color_override is None else color_override
    shift = _catalog_coord_shift(prims)
    for idx, prim in enumerate(prims):
        _draw_one_catalog_prim(
            ax,
            prim,
            cx=cx,
            cy=cy,
            s=s,
            shift=shift,
            accent=accent,
            style=style,
            zorder=zorder + 0.02 * idx,
        )


def list_icons() -> tuple[str, ...]:
    """Returns sorted names of all built-in and catalog matchem icons."""
    extra = _load_extra_catalog_icons()
    return tuple(sorted(set(_ICON_REGISTRY.keys()) | set(extra.keys())))


def draw_element_badge(
    ax: maxes.Axes,
    symbol: str,
    xy: tuple[float, float],
    *,
    size: float = 1.0,
    palette: str = "xkcd",
    color: str | None = None,
    edgecolor: str | None = None,
    show_mass: bool = True,
    preset: str | theme.ThemePreset | None = None,
    zorder: float = 5.0,
) -> None:
    """Draws a standalone xkcd-style chemical element icon tile on an Axes.

    Args:
      ax: Target Matplotlib ``Axes``.
      symbol: Chemical symbol (e.g. ``"Ti"``, ``"Li"``, ``"C"``, ``"Au"``).
      xy: Center ``(x, y)`` position in data coordinates.
      size: Side length of the element tile in data units.
      palette: Element color scheme name used when ``color`` is ``None``.
      color: Optional custom hex tile fill override.
      edgecolor: Optional outline color; defaults to active theme ink.
      show_mass: Whether to print atomic mass along the bottom edge.
      preset: Optional theme preset override for stroke weights and ink.
      zorder: Layer z-order.
    """
    rec = elements.get_element(symbol)
    style = _resolve_icon_style(ax, preset=preset, edgecolor=edgecolor)
    fill = (
        palettes.get_element_color(rec.symbol, scheme=palette)
        if color is None
        else color
    )
    cx, cy = float(xy[0]), float(xy[1])
    s = float(size)
    x0, y0 = cx - 0.46 * s, cy - 0.46 * s
    ax.add_patch(
        patches.FancyBboxPatch(
            (x0, y0),
            0.92 * s,
            0.92 * s,
            boxstyle=f"round,pad={0.02 * s},rounding_size={0.12 * s}",
            facecolor=fill,
            edgecolor=style.ink,
            linewidth=style.sw.primary,
            zorder=zorder,
        )
    )
    txt_col = theme.best_contrast_text(mcolors.to_hex(fill))
    sym_ratio = 0.20 if len(rec.symbol) >= 3 else 0.235
    _add_scaled_text(
        ax,
        x0 + 0.10 * s,
        y0 + 0.80 * s,
        str(rec.atomic_number),
        anchor_xy=(cx, cy),
        data_span=s,
        pt_ratio=0.125,
        min_pt=1.0,
        max_pt=15.0,
        color=txt_col,
        ha="left",
        va="center",
        zorder=zorder + 0.3,
    )
    _add_scaled_text(
        ax,
        cx,
        cy + 0.02 * s,
        rec.symbol,
        anchor_xy=(cx, cy),
        data_span=s,
        pt_ratio=sym_ratio,
        min_pt=1.2,
        max_pt=28.0,
        color=txt_col,
        ha="center",
        va="center",
        zorder=zorder + 0.3,
    )
    if show_mass:
        _add_scaled_text(
            ax,
            cx,
            y0 + 0.14 * s,
            f"{rec.atomic_mass:.1f}",
            anchor_xy=(cx, cy),
            data_span=s,
            pt_ratio=0.112,
            min_pt=1.0,
            max_pt=13.5,
            color=txt_col,
            ha="center",
            va="center",
            zorder=zorder + 0.3,
        )


def draw_icon(
    ax: maxes.Axes,
    name: str,
    xy: tuple[float, float],
    *,
    size: float = 1.0,
    color: str | None = None,
    edgecolor: str | None = None,
    label: str | None = None,
    preset: str | theme.ThemePreset | None = None,
    zorder: float = 5.0,
) -> None:
    """Draws a named xkcd matchem icon or element badge onto an ``Axes``.

    Accepts any built-in or catalog icon key from ``list_icons()`` (such as
    ``"flask"``, ``"crystal"``, ``"battery"``, ``"graphene"``, ``"catalyst"``,
    ``"dft"``, ``"neural_net"``) OR any element symbol prefixed with
    ``"element:"`` (e.g. ``"element:Ti"``).

    Args:
      ax: Target Matplotlib ``Axes``.
      name: Icon name or ``"element:<Symbol>"``.
      xy: Center ``(x, y)`` position in data coordinates.
      size: Icon diameter in data units.
      color: Optional accent fill color override.
      edgecolor: Optional ink stroke override.
      label: Optional caption printed underneath the icon.
      preset: Optional theme preset override for 4-tier strokes and dark mode.
      zorder: Matplotlib z-order.

    Raises:
      StyleError: If ``name`` is not a known icon or element key.
    """
    style = _resolve_icon_style(ax, preset=preset, edgecolor=edgecolor)
    key = name.strip()
    if key.lower().startswith("element:"):
        sym = key.split(":", 1)[1].strip()
        draw_element_badge(
            ax,
            sym,
            xy,
            size=size,
            color=color,
            edgecolor=style.ink,
            preset=preset,
            zorder=zorder,
        )
    else:
        low = key.lower()
        if low in _ICON_REGISTRY:
            fn, default_col = _ICON_REGISTRY[low]
            fn(
                ax,
                float(xy[0]),
                float(xy[1]),
                float(size),
                default_col if color is None else color,
                style,
                zorder,
            )
        else:
            extra = _load_extra_catalog_icons()
            if low not in extra:
                raise exceptions.StyleError(
                    f"Unknown icon {name!r}. Available: {list_icons()} "
                    "or 'element:<Symbol>'."
                )
            _draw_catalog_icon(
                ax,
                extra[low],
                float(xy[0]),
                float(xy[1]),
                float(size),
                color,
                style,
                zorder,
            )
    if label:
        lbl_col = theme.ensure_wcag_color(style.ink, style.bg, min_ratio=4.5)
        ax.text(
            float(xy[0]),
            float(xy[1]) - 0.62 * float(size),
            label,
            ha="center",
            va="top",
            fontsize=9.2,
            color=lbl_col,
            zorder=zorder + 0.4,
        )


def plot_icon_sheet(
    icons: list[str] | tuple[str, ...] | None = None,
    *,
    elements_to_show: tuple[str, ...] = ("Li", "C", "Ti", "Fe", "Au", "Si"),
    ncols: int = 6,
    ax: maxes.Axes | None = None,
    preset: str | theme.ThemePreset = "classic",
    title: str | None = "xkcd-matchem Icon & Element Badge Pack",
) -> maxes.Axes:
    """Displays a visual catalog sheet of xkcd matchem icons & element tiles."""
    names = list(list_icons()) if icons is None else list(icons)
    all_items = names + [f"element:{sym}" for sym in elements_to_show]
    cols = max(int(ncols), 1)
    nrows = max(1, math.ceil(len(all_items) / cols))
    preset_obj = theme.get_preset(preset)
    ink = preset_obj.ink_color
    x_lim = (-0.9, (cols - 1) * 1.65 + 0.9)
    y_lim = (-0.95, (nrows - 1) * 1.75 + 0.85)

    with theme.xkcd_style(preset=preset):
        if ax is None:
            _, ax = plt.subplots(figsize=(cols * 1.9, nrows * 1.9 + 0.6))
            theme.prepare_figure_canvas(ax, preset=preset)
        else:
            theme.style_existing_axes(ax, preset=preset)
        ax.set_xlim(*x_lim)
        ax.set_ylim(*y_lim)
        ax.set_aspect("equal")
        for idx, item in enumerate(all_items):
            r_idx = idx // cols
            c_idx = idx % cols
            cx = c_idx * 1.65
            cy = (nrows - 1 - r_idx) * 1.75
            caption = (
                item.split(":", 1)[1] if item.startswith("element:") else item
            )
            draw_icon(
                ax,
                item,
                (cx, cy),
                size=0.95,
                label=caption,
                preset=preset_obj,
            )
        ax.set_xlim(*x_lim)
        ax.set_ylim(*y_lim)
        ax.set_aspect("equal")
        ax.set_axis_off()
        if title:
            ax.set_title(title, color=ink, pad=8.0)
    return ax
