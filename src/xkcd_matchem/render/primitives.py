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
"""xkcd-style 2D/3D atomic, bond, polyhedron, and unit-cell primitives."""

from __future__ import annotations

import math

import matplotlib
from matplotlib import axes as maxes
from matplotlib import colors as mcolors
from matplotlib import patches
import numpy as np

from xkcd_matchem.core import geometry
from xkcd_matchem.style import palettes
from xkcd_matchem.style import theme


_CELL_EDGE_PAIRS: tuple[tuple[int, int, str], ...] = (
    (0, 1, "a"),
    (2, 4, "a"),
    (3, 5, "a"),
    (6, 7, "a"),
    (0, 2, "b"),
    (1, 4, "b"),
    (3, 6, "b"),
    (5, 7, "b"),
    (0, 3, "c"),
    (1, 5, "c"),
    (2, 6, "c"),
    (4, 7, "c"),
)


def lighten_hex(color: str, amount: float = 0.55) -> str:
    """Blends a hex or named color toward white by ``amount`` in ``[0, 1]``."""
    r, g, b = mcolors.to_rgb(color)
    mix = max(0.0, min(1.0, amount))
    return mcolors.to_hex(
        (r + (1.0 - r) * mix, g + (1.0 - g) * mix, b + (1.0 - b) * mix)
    )


def darken_hex(color: str, amount: float = 0.35) -> str:
    """Blends a hex or named color toward black by ``amount`` in ``[0, 1]``."""
    r, g, b = mcolors.to_rgb(color)
    keep = 1.0 - max(0.0, min(1.0, amount))
    return mcolors.to_hex((r * keep, g * keep, b * keep))


def contrast_text_color(bg_color: str) -> str:
    """Returns dark ink or pure white depending on WCAG contrast."""
    return theme.best_contrast_text(bg_color)


def is_dark_color(color: str) -> bool:
    """Returns True when a color has dark WCAG relative luminance (< 0.18)."""
    return theme.relative_luminance(color) < 0.18


def muted_surface_color(bg_color: str) -> str:
    """Returns a neutral tile/badge background adapted to ``bg_color``."""
    return "#252C3A" if is_dark_color(bg_color) else "#EAECEF"


def ensure_readable_text_color(fg_color: str, bg_color: str) -> str:
    """Adjusts ``fg_color`` to maintain WCAG contrast against ``bg_color``."""
    return theme.ensure_wcag_color(fg_color, bg_color)


def resolve_ink(color: str | None = None) -> str:
    """Resolves explicit ink color or active theme ``axes.edgecolor``."""
    if color is not None:
        return color
    return str(matplotlib.rcParams.get("axes.edgecolor", palettes.INK))


def _resolve_ink(color: str | None = None) -> str:
    """Internal alias for ``resolve_ink``."""
    return resolve_ink(color)


def draw_vector_arrow_2d(
    ax: maxes.Axes,
    tail_2d: np.ndarray,
    tip_2d: np.ndarray,
    color: str = "#D55E00",
    edgecolor: str | None = None,
    linewidth: float = 2.0,
    zorder: float = 4.0,
) -> None:
    """Draws an xkcd ink-outlined 2D-projected vector arrow (spins/forces)."""
    dx = float(tip_2d[0] - tail_2d[0])
    dy = float(tip_2d[1] - tail_2d[1])
    if math.hypot(dx, dy) < 1e-4:
        return
    stroke = resolve_ink(edgecolor)
    ax.annotate(
        "",
        xy=(float(tip_2d[0]), float(tip_2d[1])),
        xytext=(float(tail_2d[0]), float(tail_2d[1])),
        arrowprops={
            "arrowstyle": "-|>,head_length=0.42,head_width=0.25",
            "color": stroke,
            "lw": linewidth + 0.90,
            "shrinkA": 0.0,
            "shrinkB": 0.0,
        },
        zorder=zorder,
    )
    ax.annotate(
        "",
        xy=(float(tip_2d[0]), float(tip_2d[1])),
        xytext=(float(tail_2d[0]), float(tail_2d[1])),
        arrowprops={
            "arrowstyle": "-|>,head_length=0.38,head_width=0.22",
            "color": color,
            "lw": linewidth,
            "shrinkA": 0.0,
            "shrinkB": 0.0,
        },
        zorder=zorder + 0.004,
    )


def draw_atom_sphere(
    ax: maxes.Axes,
    x: float,
    y: float,
    radius: float,
    facecolor: str,
    edgecolor: str | None = None,
    linewidth: float = 1.6,
    label: str | None = None,
    highlight: bool = True,
    alpha: float = 1.0,
    zorder: float = 3.0,
) -> None:
    """Draws an xkcd-style shaded atomic sphere with a clean specular dot.

    Args:
      ax: Target Matplotlib ``Axes``.
      x: Projected horizontal center coordinate.
      y: Projected vertical center coordinate.
      radius: Visual circle radius in data units.
      facecolor: Fill color string.
      edgecolor: Outline stroke color; defaults to active theme ink.
      linewidth: Outline width in points.
      label: Optional symbol label centered inside the sphere.
      highlight: Whether to draw a crisp white upper-left specular highlight.
      alpha: Artist opacity in ``[0, 1]``.
      zorder: Matplotlib layer depth ordering.
    """
    circle = patches.Circle(
        (x, y),
        radius=radius,
        facecolor=facecolor,
        edgecolor=_resolve_ink(edgecolor),
        linewidth=linewidth,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(circle)
    if highlight and radius > 0.02:
        spot = patches.Circle(
            (x - 0.28 * radius, y + 0.28 * radius),
            radius=0.24 * radius,
            facecolor="#FFFFFF",
            edgecolor="none",
            alpha=0.82 * alpha,
            zorder=zorder + 0.004,
        )
        ax.add_patch(spot)
    if label:
        scale_f = 16.5 if len(label) >= 3 else 24.0
        fontsize = max(6.5, min(11.0, radius * scale_f))
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            color=contrast_text_color(facecolor),
            zorder=zorder + 0.008,
        )


def _active_sketch_factor() -> float:
    """Returns active xkcd wiggle multiplier from rcParams path.sketch."""
    sk = matplotlib.rcParams.get("path.sketch")
    if isinstance(sk, (tuple, list)) and len(sk) >= 1:
        scale_val = float(sk[0])
        if scale_val > 0.0:
            return float(np.clip(scale_val, 0.45, 1.8))
    return 0.0


def _bond_phases(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Computes deterministic wiggle phases from unshifted bond endpoints."""
    seed_f = (
        997.0 * float(a[0])
        + 613.0 * float(a[1])
        + 353.0 * float(b[0])
        + 179.0 * float(b[1])
    )
    two_pi = 2.0 * math.pi
    return (
        math.fmod(abs(seed_f), two_pi),
        math.fmod(abs(seed_f * 1.6180339), two_pi),
    )


def _wiggled_bond_curve(
    p_start: np.ndarray,
    p_end: np.ndarray,
    phases: tuple[float, float],
) -> np.ndarray:
    """Builds coaxial endpoint-pinned squiggly centerline points for xkcd."""
    vec = p_end - p_start
    length = float(np.linalg.norm(vec))
    factor = _active_sketch_factor()
    if length < 1e-6 or factor <= 0.0:
        return np.vstack([p_start, p_end])
    perp = np.array([-vec[1], vec[0]], dtype=np.float64) / length
    ts = np.linspace(0.0, 1.0, 17)
    env = np.sin(math.pi * ts)
    amp = min(0.022, 0.018 * length) * factor
    wave = 0.75 * np.sin(2.0 * math.pi * 0.65 * ts + phases[0]) + 0.25 * np.sin(
        2.0 * math.pi * 1.25 * ts + phases[1]
    )
    return np.asarray(
        p_start[None, :]
        + ts[:, None] * vec[None, :]
        + (amp * env * wave)[:, None] * perp[None, :],
        dtype=np.float64,
    )


def _draw_casing_segment(
    ax: maxes.Axes,
    p_start: np.ndarray,
    p_end: np.ndarray,
    color: str,
    edgecolor: str,
    width: float,
    zorder: float,
    phases: tuple[float, float] = (0.4, 1.1),
) -> None:
    """Draws one coaxial ink-cased segment with zero inter-layer drift."""
    pts = _wiggled_bond_curve(p_start, p_end, phases)
    xs = pts[:, 0]
    ys = pts[:, 1]
    outer_w = width + max(1.4, 0.54 * width)
    (outer_line,) = ax.plot(
        xs,
        ys,
        color=edgecolor,
        linewidth=outer_w,
        solid_capstyle="butt",
        solid_joinstyle="round",
        zorder=zorder,
    )
    outer_line.set_sketch_params(0.0, 0.0, 0.0)
    (inner_line,) = ax.plot(
        xs,
        ys,
        color=color,
        linewidth=max(0.8, width),
        solid_capstyle="butt",
        solid_joinstyle="round",
        zorder=zorder + 0.004,
    )
    inner_line.set_sketch_params(0.0, 0.0, 0.0)


def _draw_two_tone_rail(
    ax: maxes.Axes,
    p_start: np.ndarray,
    p_end: np.ndarray,
    c1: str,
    c2: str,
    edgecolor: str,
    width: float,
    zorder: float,
    split_frac: float = 0.5,
    phases: tuple[float, float] = (0.4, 1.1),
) -> None:
    """Draws one continuous ink casing around seamlessly joined color halves."""
    pts = _wiggled_bond_curve(p_start, p_end, phases)
    outer_w = width + max(1.4, 0.54 * width)
    (outer_line,) = ax.plot(
        pts[:, 0],
        pts[:, 1],
        color=edgecolor,
        linewidth=outer_w,
        solid_capstyle="butt",
        solid_joinstyle="round",
        zorder=zorder,
    )
    outer_line.set_sketch_params(0.0, 0.0, 0.0)
    inner_w = max(0.8, width)
    if c1 == c2:
        (core_line,) = ax.plot(
            pts[:, 0],
            pts[:, 1],
            color=c1,
            linewidth=inner_w,
            solid_capstyle="butt",
            solid_joinstyle="round",
            zorder=zorder + 0.004,
        )
        core_line.set_sketch_params(0.0, 0.0, 0.0)
        return

    frac = float(np.clip(split_frac, 0.05, 0.95))
    if len(pts) <= 2:
        vec = p_end - p_start
        mid = p_start + frac * vec
        overlap = p_start + min(0.98, frac + 0.025) * vec
        pts_a = np.vstack([p_start, overlap])
        pts_b = np.vstack([mid, p_end])
    else:
        n_last = len(pts) - 1
        split_idx = int(np.clip(round(frac * n_last), 1, n_last - 1))
        end_a = min(len(pts), split_idx + 2)
        pts_a = pts[:end_a]
        pts_b = pts[split_idx:]
    (half_a,) = ax.plot(
        pts_a[:, 0],
        pts_a[:, 1],
        color=c1,
        linewidth=inner_w,
        solid_capstyle="butt",
        solid_joinstyle="round",
        zorder=zorder + 0.004,
    )
    half_a.set_sketch_params(0.0, 0.0, 0.0)
    (half_b,) = ax.plot(
        pts_b[:, 0],
        pts_b[:, 1],
        color=c2,
        linewidth=inner_w,
        solid_capstyle="butt",
        solid_joinstyle="round",
        zorder=zorder + 0.005,
    )
    half_b.set_sketch_params(0.0, 0.0, 0.0)


def draw_half_bond(
    ax: maxes.Axes,
    p_start: np.ndarray,
    p_end: np.ndarray,
    color: str,
    width: float = 3.6,
    order: float = 1.0,
    edgecolor: str | None = None,
    offset_scale: float = 0.085,
    zorder: float = 2.0,
) -> None:
    """Draws a single-color ink-outlined half-bond segment using butt caps."""
    stroke = _resolve_ink(edgecolor)
    a = np.asarray(p_start, dtype=np.float64)
    b = np.asarray(p_end, dtype=np.float64)
    vec = b - a
    length = float(np.linalg.norm(vec))
    if length < 1e-6:
        return
    perp = np.array([-vec[1], vec[0]], dtype=np.float64) / length
    phases = _bond_phases(a, b)

    if abs(order - 2.0) < 0.25:
        shift = perp * offset_scale
        for sgn in (-1.0, 1.0):
            _draw_casing_segment(
                ax,
                a + sgn * shift,
                b + sgn * shift,
                color,
                stroke,
                width * 0.50,
                zorder,
                phases=phases,
            )
        return

    if abs(order - 3.0) < 0.25:
        shift = perp * (offset_scale * 1.15)
        for sgn in (-1.0, 0.0, 1.0):
            _draw_casing_segment(
                ax,
                a + sgn * shift,
                b + sgn * shift,
                color,
                stroke,
                width * 0.38,
                zorder,
                phases=phases,
            )
        return

    _draw_casing_segment(
        ax, a, b, color, stroke, width, zorder, phases=phases
    )
    if abs(order - 1.5) < 0.2:
        shift = perp * (offset_scale * 1.1)
        dash_pts = _wiggled_bond_curve(a + 0.1 * vec + shift, b + shift, phases)
        (dash_line,) = ax.plot(
            dash_pts[:, 0],
            dash_pts[:, 1],
            color=stroke,
            linewidth=max(1.0, width * 0.45),
            linestyle="--",
            zorder=zorder + 0.005,
        )
        dash_line.set_sketch_params(0.0, 0.0, 0.0)


def draw_two_tone_bond(
    ax: maxes.Axes,
    p1: np.ndarray,
    p2: np.ndarray,
    c1: str,
    c2: str,
    width: float = 3.6,
    order: float = 1.0,
    edgecolor: str | None = None,
    offset_scale: float = 0.085,
    zorder: float = 2.0,
    split_frac: float = 0.5,
) -> None:
    """Draws a unified two-tone bond with continuous aligned ink casing."""
    stroke = _resolve_ink(edgecolor)
    a = np.asarray(p1, dtype=np.float64)
    b = np.asarray(p2, dtype=np.float64)
    vec = b - a
    length = float(np.linalg.norm(vec))
    if length < 1e-6:
        return
    perp = np.array([-vec[1], vec[0]], dtype=np.float64) / length
    phases = _bond_phases(a, b)

    if abs(order - 2.0) < 0.25:
        shift = perp * offset_scale
        for sgn in (-1.0, 1.0):
            _draw_two_tone_rail(
                ax,
                a + sgn * shift,
                b + sgn * shift,
                c1,
                c2,
                stroke,
                width * 0.50,
                zorder,
                split_frac=split_frac,
                phases=phases,
            )
        return

    if abs(order - 3.0) < 0.25:
        shift = perp * (offset_scale * 1.15)
        for sgn in (-1.0, 0.0, 1.0):
            _draw_two_tone_rail(
                ax,
                a + sgn * shift,
                b + sgn * shift,
                c1,
                c2,
                stroke,
                width * 0.38,
                zorder,
                split_frac=split_frac,
                phases=phases,
            )
        return

    _draw_two_tone_rail(
        ax,
        a,
        b,
        c1,
        c2,
        stroke,
        width,
        zorder,
        split_frac=split_frac,
        phases=phases,
    )
    if abs(order - 1.5) < 0.2:
        shift = perp * (offset_scale * 1.1)
        dash_pts = _wiggled_bond_curve(
            a + 0.1 * vec + shift, b - 0.1 * vec + shift, phases
        )
        (dash_line,) = ax.plot(
            dash_pts[:, 0],
            dash_pts[:, 1],
            color=stroke,
            linewidth=max(1.0, width * 0.45),
            linestyle="--",
            zorder=zorder + 0.006,
        )
        dash_line.set_sketch_params(0.0, 0.0, 0.0)


def draw_polyhedron_triangle(
    ax: maxes.Axes,
    pts_2d: np.ndarray,
    facecolor: str,
    edgecolor: str | None = None,
    alpha: float = 0.34,
    linewidth: float = 0.85,
    zorder: float = 2.0,
) -> None:
    """Draws one translucent coordination-polyhedron triangular facet."""
    edge = darken_hex(facecolor, 0.38) if edgecolor is None else edgecolor
    poly = patches.Polygon(
        pts_2d,
        closed=True,
        facecolor=facecolor,
        edgecolor=edge,
        linewidth=linewidth,
        alpha=alpha,
        joinstyle="round",
        zorder=zorder,
    )
    ax.add_patch(poly)


def draw_polyhedron_faces(
    ax: maxes.Axes,
    verts_2d: np.ndarray,
    faces: tuple[tuple[int, int, int], ...],
    depths: np.ndarray,
    facecolor: str,
    edgecolor: str | None = None,
    alpha: float = 0.34,
    base_zorder: float = 1.5,
) -> None:
    """Draws depth-sorted translucent triangular polyhedron facets."""
    if not faces:
        return
    ordered = sorted(
        faces,
        key=lambda tri: float(
            (depths[tri[0]] + depths[tri[1]] + depths[tri[2]]) / 3.0
        ),
    )
    for step, (i0, i1, i2) in enumerate(ordered):
        pts = np.vstack([verts_2d[i0], verts_2d[i1], verts_2d[i2]])
        draw_polyhedron_triangle(
            ax,
            pts,
            facecolor=facecolor,
            edgecolor=edgecolor,
            alpha=alpha,
            zorder=base_zorder + step * 1e-4,
        )


def _draw_edge_axis_labels(
    ax: maxes.Axes,
    corners_2d: np.ndarray,
    farthest_idx: int,
    zorder: float,
) -> None:
    """Places crisp black ``a``, ``b``, ``c`` labels outside cell edges."""
    center_2d = np.mean(corners_2d, axis=0)
    diag = float(
        np.linalg.norm(np.max(corners_2d, axis=0) - np.min(corners_2d, axis=0))
    )
    offset = max(0.38, 0.048 * diag)
    for axis_name in ("a", "b", "c"):
        candidates = []
        for i_idx, j_idx, tag in _CELL_EDGE_PAIRS:
            if tag != axis_name:
                continue
            p_i = corners_2d[i_idx]
            p_j = corners_2d[j_idx]
            edge_len = float(np.linalg.norm(p_j - p_i))
            if edge_len >= 0.25:
                candidates.append((i_idx, j_idx, p_i, p_j))
        if not candidates:
            continue
        front = [c for c in candidates if farthest_idx not in (c[0], c[1])]
        pool = front if front else candidates
        if axis_name == "c":
            chosen = max(
                pool,
                key=lambda c: abs(
                    0.5 * (float(c[2][0]) + float(c[3][0]))
                    - float(center_2d[0])
                ),
            )
        else:
            chosen = min(
                pool,
                key=lambda c: 0.5 * (float(c[2][1]) + float(c[3][1])),
            )
        p_a, p_b = chosen[2], chosen[3]
        mid = 0.5 * (p_a + p_b)
        vec = p_b - p_a
        norm_vec = np.array([-vec[1], vec[0]], dtype=np.float64)
        norm_vec /= max(float(np.linalg.norm(norm_vec)), 1e-9)
        if float(np.dot(norm_vec, mid - center_2d)) < 0.0:
            norm_vec = -norm_vec
        pos = mid + offset * norm_vec
        ax.text(
            float(pos[0]),
            float(pos[1]),
            axis_name,
            fontsize=11.0,
            color=_resolve_ink(),
            ha="center",
            va="center",
            zorder=zorder,
        )


def _foreshortened_label_unit(
    vecs: np.ndarray,
    idx: int,
) -> tuple[float, float]:
    """Finds open angular direction away from the other two triad vectors."""
    vx, vy = float(vecs[idx, 0]), float(vecs[idx, 1])
    other_angles = [
        math.atan2(float(vecs[j, 1]), float(vecs[j, 0]))
        for j in range(len(vecs))
        if j != idx
        and math.hypot(float(vecs[j, 0]), float(vecs[j, 1])) > 1e-4
    ]
    if not other_angles:
        seg = math.hypot(vx, vy)
        return (vx / seg, vy / seg) if seg > 1e-6 else (0.0, 1.0)
    best_ang = (
        math.atan2(vy, vx) if math.hypot(vx, vy) > 1e-6 else 0.5 * math.pi
    )
    best_clear = -1.0
    for step in range(36):
        cand = -math.pi + (2.0 * math.pi * step) / 36.0
        min_sep = min(
            abs(math.atan2(math.sin(cand - ang), math.cos(cand - ang)))
            for ang in other_angles
        )
        if min_sep > best_clear:
            best_clear = min_sep
            best_ang = cand
    return math.cos(best_ang), math.sin(best_ang)


def draw_triad_axis(
    ax: maxes.Axes,
    origin_xy: tuple[float, float],
    vecs: np.ndarray,
    idx: int,
    *,
    depth_z: float,
    full_len: float,
    color: str,
    label: str,
    linewidth: float,
    fontsize: float,
    lbl_pad: float,
    zorder: float,
) -> None:
    """Draws one triad axis arrow, or a foreshortened bullseye marker."""
    vx, vy = float(vecs[idx, 0]), float(vecs[idx, 1])
    seg_len = math.hypot(vx, vy)
    tx, ty = origin_xy[0] + vx, origin_xy[1] + vy
    ref_len = max(full_len, 1e-6)
    if seg_len >= 0.34 * ref_len:
        ax.annotate(
            "",
            xy=(tx, ty),
            xytext=origin_xy,
            arrowprops={
                "arrowstyle": "-|>,head_length=0.32,head_width=0.20",
                "color": color,
                "lw": linewidth,
            },
            zorder=zorder,
        )
        lx = tx + lbl_pad * (vx / seg_len)
        ly = ty + lbl_pad * (vy / seg_len)
    else:
        bg = str(matplotlib.rcParams.get("axes.facecolor", palettes.PAPER))
        if seg_len >= 0.08 * ref_len:
            shaft = patches.FancyArrowPatch(
                origin_xy,
                (tx, ty),
                arrowstyle="-",
                color=color,
                linewidth=linewidth,
                shrinkA=0.0,
                shrinkB=0.0,
                zorder=zorder,
            )
            shaft.set_sketch_params(0.0, 0.0, 0.0)
            ax.add_patch(shaft)
        r_ring = max(0.09 * ref_len, 0.045)
        ring = patches.Circle(
            (tx, ty),
            radius=r_ring,
            facecolor=bg if depth_z >= 0.0 else color,
            edgecolor=color,
            linewidth=max(0.95, 0.85 * linewidth),
            zorder=zorder + 0.25,
        )
        ring.set_sketch_params(0.0, 0.0, 0.0)
        ax.add_patch(ring)
        if depth_z >= 0.0:
            dot = patches.Circle(
                (tx, ty),
                radius=0.38 * r_ring,
                facecolor=color,
                edgecolor="none",
                zorder=zorder + 0.30,
            )
            dot.set_sketch_params(0.0, 0.0, 0.0)
            ax.add_patch(dot)
        unit_xy = _foreshortened_label_unit(vecs, idx)
        lx = tx + (lbl_pad + 0.55 * r_ring) * unit_xy[0]
        ly = ty + (lbl_pad + 0.55 * r_ring) * unit_xy[1]
    ax.text(
        lx,
        ly,
        label,
        fontsize=fontsize,
        color=color,
        ha="center",
        va="center",
        zorder=zorder + 0.6,
    )


def draw_origin_tripod(
    ax: maxes.Axes,
    cell: np.ndarray,
    camera: geometry.Camera,
    center: np.ndarray | None = None,
    origin: np.ndarray | None = None,
    zorder: float = 500.0,
    *,
    span: float | None = None,
) -> None:
    """Draws compact RGB ``a, b, c`` arrows anchored at the cell origin."""
    orig_3d = (
        np.zeros(3, dtype=np.float64)
        if origin is None
        else np.asarray(origin, dtype=np.float64)
    )
    axis_tips = np.vstack(
        [
            orig_3d,
            orig_3d + cell[0] * 0.30,
            orig_3d + cell[1] * 0.30,
            orig_3d + cell[2] * 0.30,
        ]
    )
    proj_ctr = (
        orig_3d + 0.5 * (cell[0] + cell[1] + cell[2])
        if center is None
        else center
    )
    tips_2d, depths = geometry.project_points(
        axis_tips, camera, center=proj_ctr, span=span
    )
    bg = str(matplotlib.rcParams.get("axes.facecolor", palettes.PAPER))
    raw_cols = (
        ("#F59E0B", "#34D399", "#56B4E9")
        if is_dark_color(bg)
        else ("#D55E00", "#009E73", "#0072B2")
    )
    axis_names = ("a", "b", "c")
    ox, oy = float(tips_2d[0][0]), float(tips_2d[0][1])
    ax.scatter(
        [ox],
        [oy],
        s=18.0,
        color=_resolve_ink(),
        zorder=zorder + 0.3,
    )
    vecs = np.asarray(tips_2d[1:] - tips_2d[0], dtype=np.float64)
    d_depths = np.asarray(depths[1:] - depths[0], dtype=np.float64)
    order = sorted(range(3), key=lambda k: float(depths[k + 1]))
    leader_lw = round(
        max(
            1.05,
            0.60 * float(matplotlib.rcParams.get("lines.linewidth", 1.8)),
        ),
        2,
    )
    for rank, k in enumerate(order):
        seg_len = math.hypot(float(vecs[k, 0]), float(vecs[k, 1]))
        full_k = max(
            math.sqrt(seg_len * seg_len + float(d_depths[k]) ** 2),
            0.25,
        )
        col_k = ensure_readable_text_color(raw_cols[k], bg)
        draw_triad_axis(
            ax,
            (ox, oy),
            vecs,
            k,
            depth_z=float(d_depths[k]),
            full_len=full_k,
            color=col_k,
            label=axis_names[k],
            linewidth=leader_lw,
            fontsize=10.0,
            lbl_pad=max(0.28, 0.20 * max(seg_len, 0.5 * full_k)),
            zorder=zorder + 0.05 * rank,
        )


def _crystal_axes_origin(
    ax: maxes.Axes,
    vecs: np.ndarray,
    location: str,
) -> tuple[float, float]:
    """Computes clean non-clipping corner anchor ``(ox, oy)`` for axes triad."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    pad_x = 0.065 * max(x1 - x0, 1.0)
    pad_y = 0.065 * max(y1 - y0, 1.0)
    loc = location.strip().lower()
    ox = (
        x1 - pad_x - max(0.0, float(np.max(vecs[:, 0])))
        if loc in ("bottom_right", "top_right")
        else x0 + pad_x - min(0.0, float(np.min(vecs[:, 0])))
    )
    oy = (
        y1 - pad_y - max(0.0, float(np.max(vecs[:, 1])))
        if loc in ("top_left", "top_right")
        else y0 + pad_y - min(0.0, float(np.min(vecs[:, 1])))
    )
    return ox, oy


def draw_crystal_axes(
    ax: maxes.Axes,
    cell: np.ndarray,
    camera: geometry.Camera,
    *,
    location: str = "bottom_left",
    size_frac: float = 0.13,
    colors: tuple[str, str, str] = ("#D55E00", "#009E73", "#0072B2"),
    labels: tuple[str, str, str] = ("a", "b", "c"),
    zorder: float = 600.0,
) -> None:
    """Draws a standalone crystallographic ``a, b, c`` orientation triad.

    Positioned cleanly in an axes corner separate from the unit-cell box while
    preserving exact 3D camera parallelism with the rendered crystal.

    Args:
      ax: Target Matplotlib ``Axes`` (with data limits already set).
      cell: Lattice matrix ``(3, 3)`` whose rows are ``a, b, c`` vectors.
      camera: Active viewing ``Camera`` instance.
      location: Corner placement: ``"bottom_left"`` (or ``"corner"``),
        ``"bottom_right"``, ``"top_left"``, or ``"top_right"``.
      size_frac: Arrow length as a fraction of the smaller axis span.
      colors: Color triple for ``(a, b, c)``.
      labels: Label triple for ``(a, b, c)``.
      zorder: Base z-order above the structure and unit cell.
    """
    cell_arr = np.asarray(cell, dtype=np.float64)
    row_norms = np.maximum(
        np.linalg.norm(cell_arr, axis=1, keepdims=True), 1e-12
    )
    unit_vecs = cell_arr / row_norms
    basis = geometry.rotation_matrix(
        camera.azimuth, camera.elevation, camera.roll
    )
    proj = unit_vecs @ basis.T
    x_span = max(ax.get_xlim()[1] - ax.get_xlim()[0], 1.0)
    y_span = max(ax.get_ylim()[1] - ax.get_ylim()[0], 1.0)
    arrow_len = size_frac * min(x_span, y_span)
    vecs = proj[:, :2] * arrow_len
    ox, oy = _crystal_axes_origin(ax, vecs, location)
    leader_lw = round(
        max(
            1.05,
            0.70 * float(matplotlib.rcParams.get("lines.linewidth", 1.8)),
        ),
        2,
    )

    bg = str(matplotlib.rcParams.get("axes.facecolor", palettes.PAPER))
    ax.scatter([ox], [oy], s=18.0, color=_resolve_ink(), zorder=zorder + 0.4)
    lbl_pad = max(0.24 * arrow_len, 0.25)
    for rank, k in enumerate(
        sorted(range(3), key=lambda i: float(proj[i, 2]))
    ):
        col_k = ensure_readable_text_color(colors[k], bg)
        draw_triad_axis(
            ax,
            (ox, oy),
            vecs,
            k,
            depth_z=float(proj[k, 2]),
            full_len=arrow_len,
            color=col_k,
            label=labels[k],
            linewidth=leader_lw,
            fontsize=10.5,
            lbl_pad=lbl_pad,
            zorder=zorder + 0.05 * rank,
        )


def _resolve_back_edge_color(
    ax: maxes.Axes,
    preset: str | theme.ThemePreset | None = None,
) -> str:
    """Resolves theme-adapted unit-cell back-edge guide color."""
    if preset is not None:
        return theme.guide_color(preset)
    try:
        bg_hex = mcolors.to_hex(ax.get_facecolor())
    except ValueError:
        bg_hex = str(
            matplotlib.rcParams.get("axes.facecolor", palettes.PAPER)
        )
    if bg_hex.lower() == "#163a5f":
        return theme.guide_color("blueprint")
    if is_dark_color(bg_hex):
        return theme.guide_color("dark_chalk")
    return theme.guide_color("classic")


def draw_unit_cell_box(
    ax: maxes.Axes,
    cell: np.ndarray,
    camera: geometry.Camera,
    center: np.ndarray | None = None,
    origin: np.ndarray | None = None,
    edgecolor: str | None = None,
    linewidth: float = 1.35,
    draw_back: bool = True,
    draw_front: bool = True,
    draw_front_edges: bool = True,
    base_plane_color: str | None = palettes.VACUUM_TINT,
    cell_axes: str = "edges",
    front_zorder: float = 500.0,
    *,
    span: float | None = None,
    preset: str | theme.ThemePreset | None = None,
) -> list[np.ndarray]:
    """Draws a clean crystallographic unit cell with back/front depth splitting.

    Returns:
      List of projected corner 2D coordinates for bounding-box sizing.
    """
    stroke = _resolve_ink(edgecolor)
    back_col = _resolve_back_edge_color(ax, preset=preset)
    corners_2d, _, farthest_idx = geometry.cell_corners_projected(
        cell, camera, center=center, origin=origin, span=span
    )
    if draw_back:
        if base_plane_color is not None:
            base_quad = corners_2d[[0, 1, 4, 2]]
            ax.add_patch(
                patches.Polygon(
                    base_quad,
                    closed=True,
                    facecolor=base_plane_color,
                    edgecolor="none",
                    alpha=0.72,
                    zorder=0.55,
                )
            )
        for i_idx, j_idx, _ in _CELL_EDGE_PAIRS:
            if farthest_idx in (i_idx, j_idx):
                ax.plot(
                    [float(corners_2d[i_idx][0]), float(corners_2d[j_idx][0])],
                    [float(corners_2d[i_idx][1]), float(corners_2d[j_idx][1])],
                    color=back_col,
                    linestyle=(0, (4, 3)),
                    linewidth=max(0.75, round(0.65 * linewidth, 2)),
                    zorder=1.0,
                )
    if draw_front:
        if draw_front_edges:
            for i_idx, j_idx, _ in _CELL_EDGE_PAIRS:
                if farthest_idx not in (i_idx, j_idx):
                    ax.plot(
                        [
                            float(corners_2d[i_idx][0]),
                            float(corners_2d[j_idx][0]),
                        ],
                        [
                            float(corners_2d[i_idx][1]),
                            float(corners_2d[j_idx][1]),
                        ],
                        color=stroke,
                        linestyle="-",
                        linewidth=linewidth,
                        solid_capstyle="round",
                        zorder=front_zorder,
                    )
        axes_mode = cell_axes.lower()
        if axes_mode == "edges":
            _draw_edge_axis_labels(
                ax, corners_2d, farthest_idx, zorder=front_zorder + 1.0
            )
        elif axes_mode in ("tripod", "origin"):
            draw_origin_tripod(
                ax,
                cell,
                camera,
                center=center,
                origin=origin,
                zorder=front_zorder + 1.0,
                span=span,
            )
    return [corners_2d[k] for k in range(8)]


def _format_hkl_label(hkl: tuple[int, int, int]) -> str:
    """Formats Miller indices cleanly, adding spaces when multi-char."""
    parts = [str(int(v)) for v in hkl]
    if all(len(p) == 1 for p in parts):
        return f"({''.join(parts)})"
    return f"({' '.join(parts)})"


def draw_miller_plane(
    ax: maxes.Axes,
    cell: np.ndarray,
    hkl: tuple[int, int, int],
    camera: geometry.Camera,
    center: np.ndarray | None = None,
    facecolor: str = "#56B4E9",
    edgecolor: str = "#0072B2",
    alpha: float = 0.30,
    show_label: bool = True,
    zorder: float = 2.5,
    label_zorder: float | None = None,
    *,
    span: float | None = None,
) -> None:
    """Draws a translucent crystallographic ``(hkl)`` slice inside the cell."""
    poly_3d = geometry.miller_plane_polygon(cell, hkl)
    if poly_3d.shape[0] < 3:
        return
    proj_ctr = 0.5 * (cell[0] + cell[1] + cell[2]) if center is None else center
    poly_2d, _ = geometry.project_points(
        poly_3d, camera, center=proj_ctr, span=span
    )
    patch = patches.Polygon(
        poly_2d,
        closed=True,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.25,
        alpha=alpha,
        joinstyle="round",
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.scatter(
        poly_2d[:, 0],
        poly_2d[:, 1],
        s=14.0,
        color=edgecolor,
        edgecolor=palettes.PAPER,
        linewidth=0.65,
        zorder=zorder + 0.008,
    )
    if show_label:
        centroid = np.mean(poly_2d, axis=0)
        lbl_z = zorder + 0.2 if label_zorder is None else label_zorder
        bg = str(matplotlib.rcParams.get("axes.facecolor", palettes.PAPER))
        ink = resolve_ink()
        edge_clean = ensure_readable_text_color(edgecolor, bg)
        badge = ax.text(
            float(centroid[0]),
            float(centroid[1]),
            _format_hkl_label(hkl),
            fontsize=9.5,
            color=ink,
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": bg,
                "edgecolor": edge_clean,
                "alpha": 0.90,
            },
            zorder=lbl_z,
        )
        bbox_patch = badge.get_bbox_patch()
        if bbox_patch is not None:
            bbox_patch.set_sketch_params(0.0, 0.0, 0.0)
