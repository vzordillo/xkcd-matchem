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
"""Private Matplotlib drawing, contour speech-routing, and atlas helpers."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
import contextlib
import dataclasses
import math
from typing import Any
from typing import Literal
from typing import cast

import matplotlib
from matplotlib import axes as maxes
from matplotlib import colors as mcolors
from matplotlib import figure as mfigure
from matplotlib import lines as mlines
from matplotlib import patches as mpatches
from matplotlib import pyplot as plt
from matplotlib import transforms as mtransforms
import matplotlib.backends.backend_agg as mpl_agg
import matplotlib.text as mtext
import numpy as np

from xkcd_matchem.core import exceptions
from xkcd_matchem.style import palettes
from xkcd_matchem.style import theme


_LAYER_Z: dict[str, float] = {
    "stage": -0.35, "leg": 0.00, "torso": 0.05, "clothing": 0.10,
    "arm_back": 0.14, "arm": 0.16, "prop_back": 0.12, "prop": 0.24,
    "head": 0.30, "hair": 0.36, "accessory": 0.42, "emote": 0.48,
}


@dataclasses.dataclass(frozen=True)
class ResolvedRigStyle:
    """Theme-resolved colors and 4-tier stroke hierarchy for a character."""

    preset_name: str
    ink: str
    bg: str
    surface: str
    accent: str
    contrast_text: str
    guide: str
    strokes: theme.StrokeHierarchy
    precise: bool
    sketch: tuple[float, float, float]

    def resolve_color(
        self, role: str | None, *, fill_bg: str | None = None
    ) -> str:
        """Maps a semantic catalog ``color_role`` to a concrete hex string."""
        if role is None or role == "none":
            return "none"
        if role == "contrast_text":
            return theme.best_contrast_text(
                self.accent if fill_bg is None else fill_bg,
                dark=palettes.INK, light="#FFFFFF",
            )
        return {
            "ink": self.ink, "bg": self.bg, "surface": self.surface,
            "accent": self.accent, "guide": self.guide,
        }.get(role, self.ink)

    def stroke_width(self, tier: str, scale_factor: float = 1.0) -> float:
        """Resolves a catalog ``stroke_tier`` against the 4-tier hierarchy."""
        val = getattr(self.strokes, tier, self.strokes.primary)
        return round(float(val) * float(scale_factor), 2)


class IsotropicCharacterTransform(mtransforms.Affine2DBase):
    """Physical-point isotropic similarity transform anchored on ``ax``."""

    input_dims, output_dims = 2, 2
    _invalid: int

    def __init__(
        self, ax: maxes.Axes, xy: tuple[float, float], *, size: float = 0.34,
        height_pt: float | None = None, coords: str = "axes",
        rotation_deg: float = 0.0,
    ) -> None:
        """Initializes dynamic isotropic scaling anchored at ``xy``."""
        super().__init__()
        ckey = coords.strip().lower()
        if ckey not in ("axes", "data"):
            raise exceptions.StyleError(
                f"Unsupported coords {coords!r}. Use 'axes' or 'data'."
            )
        self._ax, self._xy = ax, (float(xy[0]), float(xy[1]))
        self._size = max(float(size), 1e-3)
        self._height_pt = (
            None if height_pt is None else max(float(height_pt), 1.0)
        )
        self._rot_rad = math.radians(float(rotation_deg))
        self._base = ax.transData if ckey == "data" else ax.transAxes
        kids: list[Any] = [self._base, ax.bbox]
        if ax.figure is not None and hasattr(ax.figure, "dpi_scale_trans"):
            kids.append(ax.figure.dpi_scale_trans)
        self.set_children(*kids)
        self._mtx = np.eye(3, dtype=np.float64)

    def _dpi(self) -> float:
        return float(self._ax.figure.dpi) if self._ax.figure else 100.0

    def current_scale_px(self) -> float:
        """Returns current unit height ``1.0 H`` in display pixels."""
        if self._height_pt is not None:
            return self._height_pt * (self._dpi() / 72.0)
        w_ax, h_ax = float(self._ax.bbox.width), float(self._ax.bbox.height)
        return self._size * max(min(w_ax, h_ax), 1.0)

    def current_height_pt(self) -> float:
        """Returns current unit height ``1.0 H`` in physical points."""
        return self.current_scale_px() * 72.0 / max(self._dpi(), 1.0)

    def base_to_local(self, xy: tuple[float, float]) -> tuple[float, float]:
        """Maps an anchor-space coordinate into character-local ``H`` units."""
        px, py = self._base.transform((float(xy[0]), float(xy[1])))
        lx, ly = self.inverted().transform((float(px), float(py)))
        return (float(lx), float(ly))

    def get_matrix(self) -> np.ndarray:
        """Computes the up-to-date 3x3 isotropic similarity matrix."""
        if self._invalid:
            px0, py0 = self._base.transform(self._xy)
            sc = self.current_scale_px()
            ct, st = math.cos(self._rot_rad), math.sin(self._rot_rad)
            self._mtx = np.array(
                [[sc * ct, -sc * st, float(px0)],
                 [sc * st, sc * ct, float(py0)], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            self._invalid = 0
        return self._mtx


def resolve_rig_style(
    ax: maxes.Axes | None, preset: str | theme.ThemePreset | None,
    color: str | None, default_accent: str, precise: bool | None,
) -> ResolvedRigStyle:
    """Resolves theme-adaptive colors, stroke weights, and sketch state."""
    if preset is not None:
        p_obj = theme.get_preset(preset)
        bg, base_ink, p_name = p_obj.axes_facecolor, p_obj.ink_color, p_obj.name
        sw = theme.stroke_weights(p_obj)
        sk = (p_obj.sketch_scale, p_obj.sketch_length, p_obj.sketch_randomness)
    else:
        p_name = "classic"
        bg = str(plt.rcParams.get("axes.facecolor", palettes.PAPER))
        if ax is not None:
            with contextlib.suppress(ValueError):
                bg = mcolors.to_hex(ax.get_facecolor())
        base_ink = str(plt.rcParams.get("axes.edgecolor", palettes.INK))
        lw = float(plt.rcParams.get("lines.linewidth", 1.8))
        sw = theme.StrokeHierarchy(
            round(lw, 2), round(max(lw, lw * 1.06), 2),
            round(max(1.05, lw * 0.70), 2), round(max(0.75, lw * 0.52), 2),
            round(max(0.90, lw * 0.60), 2),
        )
        rc_sk = matplotlib.rcParams.get("path.sketch")
        has_sk = isinstance(rc_sk, (tuple, list)) and len(rc_sk) == 3
        sk = (
            (float(rc_sk[0]), float(rc_sk[1]), float(rc_sk[2]))  # type: ignore[index]
            if has_sk else (1.0, 100.0, 2.0)
        )
    ink = theme.ensure_wcag_color(color or base_ink, bg, min_ratio=4.5)
    surf = theme.blend_colors(
        bg, ink, 0.14 if theme.is_dark_background(bg) else 0.07
    )
    acc = theme.theme_series_color(default_accent, bg, ink, min_ratio=3.6)
    c_txt = theme.best_contrast_text(acc, dark=palettes.INK, light="#FFFFFF")
    prec = theme.is_precise_mode() if precise is None else bool(precise)
    return ResolvedRigStyle(
        p_name, ink, bg, surf, acc, c_txt, theme.theme_muted_guide(bg), sw,
        prec, (0.0, 0.0, 0.0) if prec else sk,
    )


class IsotropicHeadPatch(mpatches.Ellipse):
    """Axes-space head ellipse dynamically synced to an exact pixel circle."""

    def __init__(
        self,
        ax: maxes.Axes,
        local_center: tuple[float, float],
        local_radius: float,
        rig_transform: IsotropicCharacterTransform,
        **kwargs: Any,
    ) -> None:
        """Initializes head circle synced to ``ax.transAxes`` on draw."""
        self._ax_ref = ax
        self._local_center = local_center
        self._local_radius = float(local_radius)
        self._rig_transform = rig_transform
        super().__init__(
            (0.5, 0.5),
            width=0.1,
            height=0.1,
            angle=0.0,
            transform=ax.transAxes,
            **kwargs,
        )
        self.sync_axes_geometry()

    def sync_axes_geometry(self) -> None:
        """Updates ``center``, ``width``, and ``height`` in ``ax.transAxes``."""
        c_px = self._rig_transform.transform(self._local_center)
        r_px = max(
            1.0, self._local_radius * self._rig_transform.current_scale_px()
        )
        bb = self._ax_ref.bbox
        bw = max(float(bb.width), 1.0)
        bh = max(float(bb.height), 1.0)
        self.set_center(
            ((float(c_px[0]) - float(bb.x0)) / bw,
             (float(c_px[1]) - float(bb.y0)) / bh)
        )
        self.width = (2.0 * r_px) / bw
        self.height = (2.0 * r_px) / bh

    def get_window_extent(self, renderer: Any = None) -> mtransforms.Bbox:
        """Re-syncs exact circular pixel dimensions before bbox queries."""
        self.sync_axes_geometry()
        return super().get_window_extent(renderer=renderer)

    def draw(self, renderer: Any) -> None:
        """Re-syncs exact circularity right before Matplotlib draws."""
        self.sync_axes_geometry()
        super().draw(renderer)


def _draw_one_primitive_mpl(
    ax: maxes.Axes, prim: dict[str, Any],
    transform: IsotropicCharacterTransform, style: ResolvedRigStyle,
    zorder: float, h_pt: float, lw_scale: float,
) -> tuple[Any, mpatches.Ellipse | None]:
    kind, layer = str(prim["kind"]), str(prim.get("layer", "arm"))
    z_val = zorder + _LAYER_Z.get(layer, 0.20)
    edge = style.resolve_color(prim.get("color_role", "ink"))
    fill = style.resolve_color(prim.get("fill_role", "none"))
    lw = style.stroke_width(str(prim.get("stroke_tier", "primary")), lw_scale)
    kw: dict[str, Any] = {
        "transform": transform, "alpha": float(prim.get("alpha", 1.0)),
        "zorder": z_val,
    }
    art: Any
    head_c: mpatches.Ellipse | None = None
    if kind == "circle":
        if layer == "head":
            art = IsotropicHeadPatch(
                ax,
                (float(prim["cx"]), float(prim["cy"])),
                float(prim["r"]),
                transform,
                facecolor=fill,
                edgecolor=edge,
                linewidth=0.0 if edge == "none" else lw,
                alpha=float(prim.get("alpha", 1.0)),
                zorder=z_val,
            )
            head_c = art
            if not style.precise:
                art.set_sketch_params(
                    0.22 * style.sketch[0], max(110.0, style.sketch[1]),
                    style.sketch[2],
                )
        else:
            art = mpatches.Circle(
                (float(prim["cx"]), float(prim["cy"])),
                radius=float(prim["r"]),
                facecolor=fill, edgecolor=edge,
                linewidth=0.0 if edge == "none" else lw, **kw,
            )
        ax.add_patch(art)
    elif kind in ("ellipse", "arc"):
        pos = (float(prim["cx"]), float(prim["cy"]))
        w_e, h_e = 2.0 * float(prim["rx"]), 2.0 * float(prim["ry"])
        ang = float(prim.get("angle_deg", 0.0))
        art = (
            mpatches.Ellipse(
                pos, width=w_e, height=h_e, angle=ang, facecolor=fill,
                edgecolor=edge, linewidth=0.0 if edge == "none" else lw, **kw,
            )
            if kind == "ellipse"
            else mpatches.Arc(
                pos, width=w_e, height=h_e, angle=ang,
                theta1=float(prim["theta1"]), theta2=float(prim["theta2"]),
                edgecolor=style.ink if edge == "none" else edge,
                linewidth=lw, **kw,
            )
        )
        ax.add_patch(art)
    elif kind == "polyline":
        pts = np.asarray(prim["points"], dtype=np.float64)
        closed = bool(prim.get("closed", False))
        ls: Literal["--", "-"] = (
            "--" if prim.get("linestyle") == "dashed" else "-"
        )
        if closed and fill != "none":
            art = mpatches.Polygon(
                pts, closed=True, facecolor=fill, edgecolor=edge,
                linewidth=0.0 if edge == "none" else lw, linestyle=ls,
                joinstyle="round", **kw,
            )
            ax.add_patch(art)
        else:
            xs = list(pts[:, 0]) + ([float(pts[0, 0])] if closed else [])
            ys = list(pts[:, 1]) + ([float(pts[0, 1])] if closed else [])
            art = mlines.Line2D(
                xs, ys, color=style.ink if edge == "none" else edge,
                linewidth=lw, linestyle=ls, solid_capstyle="round",
                solid_joinstyle="round", **kw,
            )
            ax.add_line(art)
    else:
        art = ax.text(
            float(prim["x"]), float(prim["y"]), str(prim["text"]),
            transform=transform, ha=str(prim.get("ha", "center")),
            va=str(prim.get("va", "center")),
            fontsize=max(5.5, float(prim.get("size_scale", 0.14)) * h_pt),
            color=style.resolve_color(prim.get("color_role", "ink")),
            zorder=z_val + 0.05,
        )
    if style.precise and hasattr(art, "set_sketch_params"):
        art.set_sketch_params(0.0, 0.0, 0.0)
    return art, head_c


def draw_rig_primitives_mpl(
    ax: maxes.Axes, primitives_list: Sequence[dict[str, Any]],
    transform: IsotropicCharacterTransform, style: ResolvedRigStyle,
    zorder: float,
) -> tuple[mpatches.Ellipse, tuple[Any, ...]]:
    """Renders transformed catalog primitives onto ``ax`` via ``transform``."""
    h_pt = transform.current_height_pt()
    lw_sc = float(np.clip(h_pt / 85.0, 0.72, 1.25))
    ordered = sorted(
        primitives_list,
        key=lambda pr: 0 if pr.get("layer") == "head" else 1,
    )
    pairs = [
        _draw_one_primitive_mpl(ax, pr, transform, style, zorder, h_pt, lw_sc)
        for pr in ordered
    ]
    heads = [hc for _, hc in pairs if hc is not None]
    if heads:
        return heads[0], tuple(art for art, _ in pairs)
    fb = IsotropicHeadPatch(
        ax, (0.0, 0.88), 0.12, transform, visible=False
    )
    ax.add_patch(fb)
    return fb, tuple(art for art, _ in pairs)


def _min_dist_pt_to_segs(pt: tuple[float, float], segs: np.ndarray) -> float:
    if segs.size == 0:
        return float("inf")
    vx, vy = segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]
    wx, wy = pt[0] - segs[:, 0], pt[1] - segs[:, 1]
    lsq = vx * vx + vy * vy
    t = np.where(
        lsq > 1e-12,
        np.clip((wx * vx + wy * vy) / np.maximum(lsq, 1e-12), 0.0, 1.0), 0.0,
    )
    dx, dy = pt[0] - (segs[:, 0] + t * vx), pt[1] - (segs[:, 1] + t * vy)
    return float(np.min(np.hypot(dx, dy)))


def _any_seg_intersects(
    a0: tuple[float, float], a1: tuple[float, float], segs: np.ndarray
) -> bool:
    if segs.size == 0:
        return False
    ax0, ay0, ax1, ay1 = a0[0], a0[1], a1[0], a1[1]
    bx0, by0, bx1, by1 = segs[:, 0], segs[:, 1], segs[:, 2], segs[:, 3]
    ok = (
        (max(ax0, ax1) >= np.minimum(bx0, bx1) - 1e-9)
        & (np.maximum(bx0, bx1) >= min(ax0, ax1) - 1e-9)
        & (max(ay0, ay1) >= np.minimum(by0, by1) - 1e-9)
        & (np.maximum(by0, by1) >= min(ay0, ay1) - 1e-9)
    )
    if not bool(np.any(ok)):
        return False
    d1 = (ax1 - ax0) * (by0 - ay0) - (ay1 - ay0) * (bx0 - ax0)
    d2 = (ax1 - ax0) * (by1 - ay0) - (ay1 - ay0) * (bx1 - ax0)
    d3 = (bx1 - bx0) * (ay0 - by0) - (by1 - by0) * (ax0 - bx0)
    d4 = (bx1 - bx0) * (ay1 - by0) - (by1 - by0) * (ax1 - bx0)
    return bool(np.any(ok & (d1 * d2 <= 1e-12) & (d3 * d4 <= 1e-12)))


def segments_intersect(
    a0: tuple[float, float], a1: tuple[float, float],
    b0: tuple[float, float], b1: tuple[float, float],
) -> bool:
    """Returns ``True`` when 2D segments ``[a0, a1]`` and ``[b0, b1]`` cross."""
    return _any_seg_intersects(
        a0, a1, np.array([[b0[0], b0[1], b1[0], b1[1]]], dtype=np.float64)
    )


def point_in_polygon(pt: tuple[float, float], poly: np.ndarray) -> bool:
    """Ray-casting point-in-polygon check on an ``(N, 2)`` closed polygon."""
    x1, y1 = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    cond = (y1 > pt[1]) != (y2 > pt[1])
    x_int = (x2 - x1) * (pt[1] - y1) / np.where(cond, y2 - y1, 1.0) + x1
    return bool(int(np.sum(cond & (pt[0] < x_int))) % 2 == 1)


def segment_hits_obstacles(
    p0: tuple[float, float], p1: tuple[float, float],
    obstacle_segments: np.ndarray, obstacle_polygons: Sequence[np.ndarray],
    *, pad: float = 0.012,
) -> bool:
    """Returns ``True`` if ``[p0, p1]`` intersects or grazes obstacles."""
    mid = (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]))
    if any(
        point_in_polygon(p0, pl) or point_in_polygon(p1, pl)
        or point_in_polygon(mid, pl) for pl in obstacle_polygons
    ) or _any_seg_intersects(p0, p1, obstacle_segments):
        return True
    if pad <= 0.0 or obstacle_segments.size == 0:
        return False
    s_one = np.array([[p0[0], p0[1], p1[0], p1[1]]], dtype=np.float64)
    if min(
        _min_dist_pt_to_segs(p0, obstacle_segments),
        _min_dist_pt_to_segs(p1, obstacle_segments),
    ) < pad:
        return True
    return any(
        _min_dist_pt_to_segs((float(r[0]), float(r[1])), s_one) < pad
        or _min_dist_pt_to_segs((float(r[2]), float(r[3])), s_one) < pad
        for r in obstacle_segments
    )


def _box_hits_obstacles(
    box: tuple[float, float, float, float], b_pts: np.ndarray,
    obs_segs: np.ndarray, pad: float = 0.016,
) -> bool:
    x0, y0, x1, y1 = box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad
    if bool(
        np.any(
            (b_pts[:, 0] >= x0) & (b_pts[:, 0] <= x1)
            & (b_pts[:, 1] >= y0) & (b_pts[:, 1] <= y1)
        )
    ):
        return True
    return any(
        _any_seg_intersects(e0, e1, obs_segs)
        for e0, e1 in (
            ((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)),
            ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0)),
        )
    )


def _callout_bbox_spec(
    kind_key: str, style: ResolvedRigStyle, facecolor: str | None
) -> dict[str, Any]:
    bg = style.bg if facecolor is None else facecolor
    lw = style.strokes.overlay
    return {
        "line": theme.label_halo_bbox(bg, pad=0.14, alpha=0.92),
        "speech": {
            "boxstyle": "round,pad=0.28,rounding_size=0.24",
            "facecolor": bg, "edgecolor": style.ink, "linewidth": lw,
        },
        "thought": {
            "boxstyle": "round,pad=0.30,rounding_size=0.38", "facecolor": bg,
            "edgecolor": style.ink, "linewidth": lw, "linestyle": "--",
        },
        "narration": {
            "boxstyle": "round,pad=0.24,rounding_size=0.08",
            "facecolor": style.surface if facecolor is None else facecolor,
            "edgecolor": style.ink, "linewidth": lw,
        },
    }[kind_key]


def _measure_callout_local_dims(
    ax: maxes.Axes, txt_artist: mtext.Text,
    transform: IsotropicCharacterTransform, text: str, fontsize: float,
) -> tuple[
    float, float, tuple[float, float, float, float],
    list[tuple[float, float, float, float]],
]:
    fig_raw = ax.get_figure()
    h_px = max(transform.current_scale_px(), 1.0)
    patch = txt_artist.get_bbox_patch()
    if isinstance(fig_raw, mfigure.Figure):
        canvas: Any = fig_raw.canvas
        if canvas is None or not hasattr(canvas, "get_renderer"):
            canvas = mpl_agg.FigureCanvasAgg(fig_raw)
        canvas.draw()
        rend = canvas.get_renderer()
        bb = mtext.Text.get_window_extent(txt_artist, renderer=rend)
        p_bb = patch.get_window_extent(renderer=rend) if patch else bb
        abb = ax.get_window_extent(renderer=rend)
        vp = (
            float(abb.x0) + 3.0, float(abb.y0) + 3.0,
            float(abb.x1) - 3.0, float(abb.y1) - 3.0,
        )
        peers = [
            (float(tb.x0), float(tb.y0), float(tb.x1), float(tb.y1))
            for t_o in ax.texts
            if t_o is not txt_artist
            and t_o.get_visible()
            and bool(t_o.get_text().strip())
            for tb in (mtext.Text.get_window_extent(t_o, renderer=rend),)
        ] + [
            (float(pb.x0), float(pb.y0), float(pb.x1), float(pb.y1))
            for p_o in ax.patches
            if isinstance(p_o, mpatches.Circle) and p_o.get_visible()
            for pb in (p_o.get_window_extent(renderer=rend),)
        ]
        return (
            max(max(float(bb.width), float(p_bb.width)) / h_px, 0.12),
            max(max(float(bb.height), float(p_bb.height)) / h_px, 0.08),
            vp, peers,
        )
    lines = text.splitlines() or [text]
    w_px = max(len(ln) for ln in lines) * fontsize * 0.72 + 16.0
    return (
        max(w_px / h_px, 0.12),
        max((len(lines) * fontsize * 1.35 + 12.0) / h_px, 0.08),
        (-1e6, -1e6, 1e6, 1e6), [],
    )


def _ray_tail_point(
    rig: Any, ux: float, uy: float, eff_clear: float
) -> tuple[float, float]:
    hc = rig.head_center
    rel = rig.metadata["head_contour_points"] - np.array([[hc[0], hc[1]]])
    corr = (rel[:, 0] * ux + rel[:, 1] * uy)[
        np.abs(rel[:, 0] * (-uy) + rel[:, 1] * ux) <= 0.055
    ]
    t_ex = max(
        float(rig.head_radius),
        float(np.max(corr)) if corr.size else float(rig.head_radius),
    )
    polys, segs = (
        rig.metadata["obstacle_polygons"], rig.metadata["obstacle_segments"]
    )
    for _ in range(5):
        dist = t_ex + eff_clear
        tail = (hc[0] + dist * ux, hc[1] + dist * uy)
        if not any(point_in_polygon(tail, pl) for pl in polys) and (
            _min_dist_pt_to_segs(tail, segs) >= 0.020
        ):
            return tail
        t_ex += 0.025
    return (hc[0] + (t_ex + eff_clear) * ux, hc[1] + (t_ex + eff_clear) * uy)


def _peer_overlap_penalty(
    c_px: np.ndarray, peers: Sequence[tuple[float, float, float, float]]
) -> float:
    bx0, by0 = float(np.min(c_px[:, 0])), float(np.min(c_px[:, 1]))
    bx1, by1 = float(np.max(c_px[:, 0])), float(np.max(c_px[:, 1]))
    pen = 0.0
    for px0, py0, px1, py1 in peers:
        ox = max(0.0, min(bx1, px1) - max(bx0, px0) + 4.0)
        oy = max(0.0, min(by1, py1) - max(by0, py0) + 3.0)
        if ox > 0.0 and oy > 0.0:
            pen += 450.0 + 1.2 * ox * oy
    return pen


def _select_best_callout_route(
    rig: Any, transform: IsotropicCharacterTransform,
    half_extents: tuple[float, float],
    vp_info: tuple[
        tuple[float, float, float, float],
        Sequence[tuple[float, float, float, float]],
    ],
    alpha_pref: float, clearance: float,
) -> tuple[Any, Any, Any, Any]:
    hw, hh = half_extents
    vp_b, peers = vp_info
    eff_cl = max(float(clearance), 0.036)
    best_score = math.inf
    best: tuple[Any, Any, Any, Any] | None = None
    for ang in (
        alpha_pref, 76.0, 104.0, 62.0, 118.0, 90.0,
        136.0, 44.0, 154.0, 26.0, 170.0, 10.0,
    ):
        ux, uy = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        tail = _ray_tail_point(rig, ux, uy, eff_cl)
        d_rc = min(hw / max(abs(ux), 1e-6), hh / max(abs(uy), 1e-6))
        for len_h in (0.23, 0.19, 0.29, 0.37):
            pedge = (tail[0] + len_h * ux, tail[1] + len_h * uy)
            ctr = (tail[0] + (len_h + d_rc) * ux, tail[1] + (len_h + d_rc) * uy)
            box = (ctr[0] - hw, ctr[1] - hh, ctr[0] + hw, ctr[1] + hh)
            hs = segment_hits_obstacles(
                pedge, tail, rig.metadata["obstacle_segments"],
                rig.metadata["obstacle_polygons"], pad=0.014,
            )
            hb = _box_hits_obstacles(
                box, rig.bounding_points, rig.metadata["obstacle_segments"]
            )
            c_px = transform.transform(
                np.array([[box[0], box[1]], [box[2], box[1]],
                          [box[2], box[3]], [box[0], box[3]]])
            )
            ov = (
                max(0.0, vp_b[0] - float(np.min(c_px[:, 0])))
                + max(0.0, float(np.max(c_px[:, 0])) - vp_b[2])
                + max(0.0, vp_b[1] - float(np.min(c_px[:, 1])))
                + max(0.0, float(np.max(c_px[:, 1])) - vp_b[3])
            )
            side_pen = 160.0 if (ang < 35.0 or ang > 145.0) else 0.0
            score = (
                (1000.0 if hs else 0.0) + (800.0 if hb else 0.0) + 2.5 * ov
                + _peer_overlap_penalty(c_px, peers) + side_pen
                + 0.15 * abs(((ang - alpha_pref + 180.0) % 360.0) - 180.0)
                + 8.0 * abs(len_h - 0.23)
            )
            if score < best_score:
                best_score = score
                best = (ctr, box, pedge, tail)
    if best is None:
        raise exceptions.StyleError("Unable to route speech callout geometry.")
    return best


def _preferred_speech_angle(
    rig: Any, transform: IsotropicCharacterTransform,
    speech_xy: tuple[float, float] | None,
    speech_offset: tuple[float, float] | None,
) -> float:
    if speech_xy is not None:
        lx_s, ly_s = transform.base_to_local(speech_xy)
        return math.degrees(
            math.atan2(ly_s - rig.head_center[1], lx_s - rig.head_center[0])
        )
    if speech_offset is not None:
        ox = float(speech_offset[0])
        if abs(ox) <= 0.025:
            ox = 0.045 * float(rig.facing_sign)
        return math.degrees(
            math.atan2(
                max(0.14, abs(float(speech_offset[1]))),
                ox * 1.4,
            )
        )
    if (rig.spec.right_prop or rig.spec.prop) in ("pointer", "laser_pointer"):
        return 104.0 if rig.facing_sign > 0.0 else 76.0
    return 76.0 if rig.facing_sign > 0.0 else 104.0


def _draw_callout_leader_mpl(
    ax: maxes.Axes, kkey: str,
    seg: tuple[tuple[float, float], tuple[float, float]],
    transform: IsotropicCharacterTransform, style: ResolvedRigStyle,
    tbg: str, zorder: float, frames: list[Any],
) -> Any:
    p0, p1 = seg
    if kkey == "thought":
        lart: Any = None
        for frac, rdot in ((0.28, 0.016), (0.62, 0.024)):
            pos = (
                p1[0] + frac * (p0[0] - p1[0]), p1[1] + frac * (p0[1] - p1[1])
            )
            dot = mpatches.Circle(
                pos, radius=rdot, transform=transform, facecolor=tbg,
                edgecolor=style.ink, linewidth=style.strokes.leader,
                zorder=zorder + 0.2,
            )
            dot.set_sketch_params(0.0, 0.0, 0.0)
            ax.add_patch(dot)
            frames.append(dot)
            lart = dot
        return lart
    line = mlines.Line2D(
        [p0[0], p1[0]], [p0[1], p1[1]], transform=transform, color=style.ink,
        linewidth=style.strokes.leader, solid_capstyle="round",
        zorder=zorder + 0.2,
    )
    if style.precise:
        line.set_sketch_params(0.0, 0.0, 0.0)
    ax.add_line(line)
    return line


def route_and_draw_speech_mpl(
    ax: maxes.Axes, rig: Any, transform: IsotropicCharacterTransform,
    text: str, *, kind: str, speech_xy: tuple[float, float] | None,
    speech_offset: tuple[float, float] | None, style: ResolvedRigStyle,
    facecolor: str | None, fontsize: float, clearance: float, zorder: float,
) -> tuple[Any, Any | None, tuple[Any, ...], Any, Any]:
    """Routes and renders a contour-aware speech/thought/narration callout."""
    kkey = kind.strip().lower()
    if kkey not in ("line", "speech", "thought", "narration"):
        raise exceptions.StyleError(
            f"Unsupported callout kind {kind!r}. "
            "Use 'line', 'speech', 'thought', or 'narration'."
        )
    bcfg = _callout_bbox_spec(kkey, style, facecolor)
    tbg = str(bcfg.get("facecolor", style.bg))
    tart = ax.text(
        0.0, 1.30, text, transform=transform, ha="center", va="center",
        fontsize=fontsize,
        color=theme.ensure_wcag_color(style.ink, tbg, min_ratio=4.5),
        bbox=bcfg, zorder=zorder + 0.4,
    )
    p_art = tart.get_bbox_patch()
    if p_art is not None:
        p_art.set_sketch_params(0.0, 0.0, 0.0)
    bw, bh, vp, peers = _measure_callout_local_dims(
        ax, tart, transform, text, fontsize
    )
    if kkey == "narration":
        cx_n = float(rig.head_center[0])
        cy_n = float(np.max(rig.bounding_points[:, 1])) + 0.10 + 0.5 * bh
        tart.set_position((cx_n, cy_n))
        bn = (
            cx_n - 0.5 * bw, cy_n - 0.5 * bh,
            cx_n + 0.5 * bw, cy_n + 0.5 * bh,
        )
        return tart, None, (p_art,) if p_art is not None else (), bn, None
    route = _select_best_callout_route(
        rig, transform, (0.5 * bw, 0.5 * bh), (vp, peers),
        _preferred_speech_angle(rig, transform, speech_xy, speech_offset),
        clearance,
    )
    tart.set_position(route[0])
    frames: list[Any] = [p_art] if p_art is not None else []
    seg = (route[2], route[3])
    lart = _draw_callout_leader_mpl(
        ax, kkey, seg, transform, style, tbg, zorder, frames
    )
    return tart, lart, tuple(frames), route[1], seg


def _populate_atlas_section(
    fig: mfigure.Figure, slot: Any, title_str: str,
    grid_shape: tuple[int, int], height_pt: float,
    cells: Sequence[tuple[str, dict[str, Any], float]],
    p_obj: theme.ThemePreset, render_fn: Callable[..., Any],
) -> None:
    cols, rows = grid_shape
    ax = fig.add_subplot(slot)
    theme.prepare_figure_canvas(ax, preset=p_obj)
    ax.set_xlim(0.0, float(cols))
    ax.set_ylim(0.0, float(rows))
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(theme.guide_color(p_obj))
        sp.set_linewidth(theme.stroke_weights(p_obj).guide)
        sp.set_sketch_params(0.0, 0.0, 0.0)
    ax.set_title(
        title_str, fontsize=12.0, color=p_obj.ink_color, loc="left", pad=6.0
    )
    for idx, (label, kw, dx_s) in enumerate(cells):
        r_i, c_i = divmod(idx, cols)
        ry = float(rows - 1 - r_i)
        render_fn(
            ax, xy=(c_i + dx_s, ry + 0.23), coords="data",
            height_pt=height_pt, preset=p_obj, **kw,
        )
        theme.place_halo_text(
            ax, c_i + 0.50, ry + 0.08, label, color=p_obj.ink_color,
            bg_color=p_obj.axes_facecolor, fontsize=8.6,
        )


def build_character_atlas_figure(
    preset: str | theme.ThemePreset, figsize: tuple[float, float],
    catalog: dict[str, Any], render_fn: Callable[..., Any],
) -> mfigure.Figure:
    """Builds the 4-section Character, Pose, Expression & Prop Atlas."""
    p_obj = theme.get_preset(preset)
    cast_cyc = ("cueball", "ponytail", "megan", "researcher", "goggles")
    r_poses = (
        "stand", "think", "explain", "shrug", "cheer", "read", "teach",
        "write", "operate_lab", "computer", "inspect", "hold_one",
        "discuss", "present", "stand", "operate_lab", "wave",
    )
    p_list = (
        "stand", "sit", "walk", "run", "think", "explain", "read",
        "write", "point", "point_up", "present", "whiteboard",
        "operate_lab", "computer", "hold_both", "discuss", "inspect",
        "cheer", "shrug", "facepalm", "eureka",
    )
    with theme.xkcd_style(preset=preset):
        fig = plt.figure(figsize=figsize)
        fig.patch.set_facecolor(p_obj.figure_facecolor)
        fig.patch.set_edgecolor(p_obj.figure_facecolor)
        gs = fig.add_gridspec(
            4, 1, height_ratios=[3.1, 3.1, 2.2, 3.2], left=0.03, right=0.97,
            top=0.94, bottom=0.02, hspace=0.20,
        )
        fig.suptitle(
            "xkcd-matchem Storytelling Catalog: Characters, FK Poses, "
            "Expressions & Scientific Props",
            fontsize=15.0, color=p_obj.ink_color, y=0.975,
        )
        _populate_atlas_section(
            fig, gs[0],
            "A. Character Archetypes & Inclusive Scientific Roles (17)",
            (6, 3), 55.0,
            [(ck, {"character": ck, "pose": r_poses[i % 17]}, 0.50)
             for i, ck in enumerate(catalog["characters"])],
            p_obj, render_fn,
        )
        _populate_atlas_section(
            fig, gs[1], "B. 7-Joint Forward-Kinematics Pose Gallery",
            (7, 3), 51.0,
            [(pk, {"character": cast_cyc[i % 5], "pose": pk,
                   "prop": "pointer" if pk == "point" else None}, 0.50)
             for i, pk in enumerate(p_list)],
            p_obj, render_fn,
        )
        cells_c = [
            (ek, {"character": cast_cyc[i % 5], "expression": ek,
                  "pose": "eureka" if ek == "eureka" else "stand"}, 0.50)
            for i, ek in enumerate(catalog["expressions"])
        ] + [
            ("beret speech", {"character": "beret", "pose": "shrug",
                              "speech": "Hi!", "fontsize": 8.0}, 0.50),
            ("pointer speech", {"character": "presenter", "pose": "point",
                                "prop": "pointer", "speech": "Peak!",
                                "fontsize": 8.0}, 0.46),
        ]
        _populate_atlas_section(
            fig, gs[2],
            "C. Expressions, Exterior Emotes & Contour-Aware Speech Routing",
            (6, 2), 42.0, cells_c, p_obj, render_fn,
        )
        ptbl = catalog["props"]
        cells_d = [
            (prk, {"character": cast_cyc[i % 5], "prop": prk,
                   "pose": "point" if prk in ("pointer", "laser_pointer")
                   else ("whiteboard" if ptbl[prk].get("anchor") == "stage"
                         else "hold_one")},
             0.35 if ptbl[prk].get("anchor") == "stage" else 0.46)
            for i, prk in enumerate(ptbl)
        ]
        _populate_atlas_section(
            fig, gs[3],
            "D. Grip-Angled Handheld & Stage Scientific Props (21)",
            (7, 3), 49.0, cells_d, p_obj, render_fn,
        )
    return cast(mfigure.Figure, fig)
