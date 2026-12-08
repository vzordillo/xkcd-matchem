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
"""Multi-panel xkcd comic strip composition, speech bubbles, and stick figs."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import importlib
import inspect
import math
import pathlib
from typing import Any
from typing import cast

from matplotlib import axes as maxes
from matplotlib import colors as mcolors
from matplotlib import figure
from matplotlib import lines as mlines
from matplotlib import patches
from matplotlib import pyplot as plt
from matplotlib import transforms as mtransforms
import matplotlib.text as mtext
import numpy as np

from xkcd_matchem.core import exceptions
from xkcd_matchem.layout import export
from xkcd_matchem.render import primitives
from xkcd_matchem.style import palettes
from xkcd_matchem.style import theme


_CHARACTER_ARCHETYPES: dict[str, tuple[str, str, str]] = {
    "cueball": ("none", "none", "none"),
    "ponytail": ("ponytail", "none", "none"),
    "megan": ("short_bob", "none", "none"), "beret": ("none", "beret", "none"),
    "goggles": ("none", "safety_goggles", "none"),
    "researcher": ("side_part", "round_glasses", "lab_coat"),
    "professor": ("wavy_shoulder", "rect_glasses", "collar_tie"),
    "grad_student": ("spiky", "none", "id_badge"),
    "lab_scientist": ("top_bun", "safety_goggles", "lab_coat"),
    "computationalist": ("curly_crown", "round_glasses", "none"),
    "theorist": ("curly_crown", "round_glasses", "none"),
    "engineer": ("none", "hard_hat", "id_badge"),
    "technician": ("ponytail", "face_shield", "lab_apron"),
    "reviewer": ("side_part", "rect_glasses", "collar_tie"),
    "presenter": ("short_bob", "headset", "id_badge"),
    "audience_member": ("curly_crown", "none", "none"),
    "spectroscopist": ("wavy_shoulder", "safety_goggles", "gloves"),
    "experimentalist": ("wavy_shoulder", "safety_goggles", "gloves"),
    "safety_lead": ("top_bun", "hard_hat", "lab_coat"),
}

_VALID_HAIRSTYLES = frozenset({
    "none", "ponytail", "short_bob", "megan", "curly_crown",
    "top_bun", "spiky", "wavy_shoulder", "side_part",
})
_VALID_ACCESSORIES = frozenset({
    "none", "beret", "safety_goggles", "goggles", "round_glasses",
    "rect_glasses", "hard_hat", "face_shield", "headset",
})
_VALID_CLOTHING = frozenset({
    "none", "lab_coat", "gloves", "id_badge", "collar_tie", "lab_apron",
})
_VALID_PROPS = frozenset({
    "pointer", "laser_pointer", "flask", "beaker", "test_tube", "pipette",
    "sample_vial", "microscope", "molecular_model", "crystal_sample",
    "crystal_model", "laptop", "monitor", "paper", "notebook", "clipboard",
    "whiteboard", "presentation_screen", "server_rack", "coffee_mug",
    "coffee", "chalk", "magnifying_glass",
})

_PoseTuple = tuple[
    float, float, float, float, float, float, float, float, float, float
]
_POSE_TABLE: dict[str, _PoseTuple] = {
    "stand": (0, 0, -18, -14, 18, 22, -16, -16, 16, 16),
    "sit": (2, 0, -14, 24, 28, 72, 82, 4, 88, 8),
    "walk": (5, 2, -32, -12, 36, 52, -26, -34, 28, 18),
    "run": (14, 5, -56, 22, 62, 118, -44, -68, 48, 20),
    "think": (0, 6, -20, 42, 52, 196, -15, -15, 15, 15),
    "explain": (2, 0, -34, 58, 52, 84, -16, -16, 16, 16),
    "read": (4, -10, 24, 68, 38, 78, -15, -15, 15, 15),
    "write": (6, -8, 20, 58, 48, 86, -15, -15, 15, 15),
    "point": (2, 2, -22, -16, 96, 108, -16, -16, 16, 16),
    "point_up": (0, 8, -20, -16, 132, 146, -16, -16, 16, 16),
    "point_down": (4, -8, -20, -16, 58, 48, -16, -16, 16, 16),
    "present": (2, 3, -32, 46, 100, 112, -16, -16, 18, 18),
    "whiteboard": (4, 6, -18, -14, 116, 132, -16, -16, 18, 18),
    "operate_lab": (4, -4, 30, 74, 46, 84, -16, -16, 16, 16),
    "computer": (5, -4, 32, 78, 38, 82, -14, -14, 14, 14),
    "hold_one": (0, 0, -18, -14, 42, 86, -16, -16, 16, 16),
    "hold_both": (0, 0, -42, -86, 42, 86, -16, -16, 16, 16),
    "discuss": (3, 2, -26, 48, 56, 92, -15, -15, 17, 17),
    "argue": (8, 4, -46, 72, 88, 118, -20, -20, 22, 22),
    "inspect": (10, -12, -16, 28, 44, 96, -16, -16, 18, 18),
    "cheer": (0, 4, -138, -152, 138, 152, -18, -18, 18, 18),
    "celebrate": (0, 4, -138, -152, 138, 152, -18, -18, 18, 18),
    "frustrated": (6, -8, -68, -148, 68, 148, -18, -18, 18, 18),
    "shrug": (0, 2, -64, -118, 64, 118, -16, -16, 16, 16),
    "wave": (0, 3, -18, -14, 124, 158, -16, -16, 16, 16),
    "facepalm": (5, -10, -18, -14, 54, 154, -15, -15, 15, 15),
    "carry": (-3, 0, 36, 84, 44, 88, -18, -18, 18, 18),
    "microscope": (9, -12, 24, 68, 34, 74, -15, -15, 15, 15),
    "teach": (2, 3, -28, 52, 102, 114, -16, -16, 16, 16),
    "eureka": (-2, 6, -34, -24, 136, 162, -18, -18, 18, 18),
}

_EXPRESSION_TABLE: dict[str, tuple[float, str]] = {
    "neutral": (0.0, "none"), "curious": (5.0, "?"), "confused": (-5.0, "??"),
    "excited": (4.0, "sparkles"), "skeptical": (-4.0, "brow"),
    "surprised": (3.0, "!"), "worried": (-3.0, "sweat"),
    "exhausted": (-11.0, "zzz"), "frustrated": (-4.0, "anger"),
    "eureka": (6.0, "idea"), "?": (5.0, "?"), "??": (-5.0, "??"),
    "!": (3.0, "!"), "idea": (6.0, "idea"), "sweat": (-3.0, "sweat"),
    "sparkles": (4.0, "sparkles"), "zzz": (-10.0, "zzz"),
    "anger": (-4.0, "anger"),
}

_HAIR_STROKES: dict[str, tuple[tuple[tuple[float, float], ...], ...]] = {
    "ponytail": (
        ((0.68, 0.62), (0.08, 1.02), (-0.86, 0.36)),
        ((-0.88, 0.32), (-1.46, 0.24), (-1.68, -0.30), (-1.32, -0.84)),
    ),
    "short_bob": (
        (
            (0.78, 0.50), (0.24, 1.04), (-0.46, 1.00), (-0.98, 0.30),
            (-1.04, -0.78),
        ),
        ((0.76, 0.50), (0.94, -0.55)),
    ),
    "spiky": (
        (
            (-0.82, 0.58), (-0.92, 1.24), (-0.34, 0.98), (-0.14, 1.34),
            (0.22, 0.98), (0.58, 1.24), (0.68, 0.72),
        ),
    ),
    "wavy_shoulder": (
        (
            (0.72, 0.58), (-0.18, 1.06), (-0.98, 0.42), (-1.16, -0.22),
            (-0.96, -0.78), (-1.18, -1.24),
        ),
    ),
    "side_part": (((-0.78, 0.62), (-0.16, 1.08), (0.72, 0.72)),),
}


@dataclasses.dataclass
class ComicPanel:
    """Declarative specification for one panel in a ``ComicStrip``."""

    title: str | None = None
    caption: str | None = None
    speech: str | None = None
    speech_xy: tuple[float, float] = (0.66, 0.80)
    tail_xy: tuple[float, float] | None = (0.50, 0.54)
    bubble_kind: str = "line"
    framed: bool = True
    narration: str | None = None
    panel_number: int | str | None = None


def _active_stroke_weights(
    preset: str | theme.ThemePreset | None = None,
) -> theme.StrokeHierarchy:
    """Resolves 4-tier ``StrokeHierarchy`` from ``preset`` or rcParams."""
    if preset is not None:
        return theme.stroke_weights(preset)
    base = max(0.8, float(plt.rcParams.get("lines.linewidth", 1.8)))
    return theme.StrokeHierarchy(
        primary=round(base, 2), frame=round(max(base, base * 1.06), 2),
        overlay=round(max(1.05, base * 0.70), 2),
        guide=round(max(0.75, base * 0.52), 2),
        leader=round(max(0.90, base * 0.60), 2),
    )


def _resolve_bg_and_ink(
    ax: maxes.Axes, preset: str | theme.ThemePreset | None = None,
    color: str | None = None
) -> tuple[str, str, str]:
    """Resolves ``(bg_hex, ink_hex, surface_hex)`` for light and dark themes."""
    if preset is not None:
        p_obj = theme.get_preset(preset)
        bg = mcolors.to_hex(p_obj.axes_facecolor)
        ink = p_obj.ink_color if color is None else color
    else:
        rc_bg = str(plt.rcParams.get("axes.facecolor", palettes.PAPER))
        try:
            bg = mcolors.to_hex(ax.get_facecolor())
        except ValueError:
            bg = mcolors.to_hex(rc_bg)
        ink = primitives.resolve_ink(color)
        if (
            color is None
            and theme.is_dark_background(bg)
            and theme.is_dark_background(ink)
        ):
            ink = palettes.DARK_CHALK
    surface = (
        theme.blend_colors(bg, ink, 0.10)
        if theme.is_dark_background(bg)
        else theme.blend_colors(bg, "#FFFFFF", 0.78)
    )
    return bg, ink, surface


class _IsotropicRigTransform(mtransforms.Affine2DBase):
    """Physical-point isotropic affine transform mapping figure units to px."""

    _invalid: int

    def __init__(
        self, ax: maxes.Axes, xy: tuple[float, float], size: float, *,
        rotation_deg: float = 0.0, coords: str = "axes"
    ) -> None:
        super().__init__()
        self._ax = ax
        self._xy = (float(xy[0]), float(xy[1]))
        self._size = max(float(size), 1e-4)
        self._rot_rad = math.radians(float(rotation_deg))
        self.coords = coords
        self._mtx = np.identity(3, dtype=np.float64)
        self.set_children(ax.bbox, self.base_transform())
        self.invalidate()

    def base_transform(self) -> mtransforms.Transform:
        """Returns anchor transform (``ax.transAxes`` or ``ax.transData``)."""
        return (
            self._ax.transData if self.coords == "data" else self._ax.transAxes
        )

    def scale_px(self) -> float:
        """Computes isotropic pixel height from live ``ax.bbox``."""
        bw = max(float(self._ax.bbox.width), 1.0)
        bh = max(float(self._ax.bbox.height), 1.0)
        ref_px = min(bh, bw * 1.45) if self.coords == "axes" else min(bh, bw)
        return max(self._size * ref_px, 2.0)

    def anchor_px(self) -> tuple[float, float]:
        """Computes live display-pixel anchor position."""
        pt = self.base_transform().transform(self._xy)
        return float(pt[0]), float(pt[1])

    def get_matrix(self) -> np.ndarray:
        """Recomputes 3x3 isotropic affine matrix whenever layout changes."""
        if self._invalid:
            s_px = self.scale_px()
            ax_x, ax_y = self.anchor_px()
            c = s_px * math.cos(self._rot_rad)
            s = s_px * math.sin(self._rot_rad)
            self._mtx = np.array(
                [[c, -s, ax_x], [s, c, ax_y], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            self._invalid = 0
        return self._mtx


class _IsotropicHeadEllipse(patches.Ellipse):
    """Axes-space head ellipse dynamically synced to an exact pixel circle."""

    def __init__(
        self, ax: maxes.Axes,
        calc_circle_px: Callable[[], tuple[float, float, float]],
        **kwargs: Any
    ) -> None:
        self._ax_ref = ax
        self._calc_circle_px = calc_circle_px
        super().__init__(
            (0.5, 0.5), width=0.1, height=0.1, angle=0.0,
            transform=ax.transAxes, **kwargs,
        )
        self.sync_axes_geometry()

    def sync_axes_geometry(self) -> None:
        """Updates ``center``, ``width``, and ``height`` in ``ax.transAxes``."""
        cx_px, cy_px, r_px = self._calc_circle_px()
        bb = self._ax_ref.bbox
        bw, bh = max(float(bb.width), 1.0), max(float(bb.height), 1.0)
        self.set_center(
            ((cx_px - float(bb.x0)) / bw, (cy_px - float(bb.y0)) / bh)
        )
        self.width = (2.0 * r_px) / bw
        self.height = (2.0 * r_px) / bh

    def get_window_extent(self, renderer: Any = None) -> mtransforms.Bbox:
        """Ensures window extent reflects latest post-layout axes bbox."""
        self.sync_axes_geometry()
        return super().get_window_extent(renderer=renderer)

    def draw(self, renderer: Any) -> None:
        """Re-syncs exact circularity right before Matplotlib draws."""
        self.sync_axes_geometry()
        super().draw(renderer)


def _draw_thought_callout(
    ax: maxes.Axes, text: str, xy: tuple[float, float],
    tail_xy: tuple[float, float] | None, *, bg: str, ink: str, txt_col: str,
    sw: theme.StrokeHierarchy, fontsize: float, trans: mtransforms.Transform
) -> None:
    """Draws an un-sketched dashed thought cloud with circular dot trail."""
    if tail_xy is not None:
        for frac, rad in ((0.22, 0.011), (0.45, 0.018)):
            cx = float(tail_xy[0]) + frac * (float(xy[0]) - float(tail_xy[0]))
            cy = float(tail_xy[1]) + frac * (float(xy[1]) - float(tail_xy[1]))

            def _dot_px(
                px_x: float = cx, px_y: float = cy, r_f: float = rad
            ) -> tuple[float, float, float]:
                pt = trans.transform((px_x, px_y))
                ref = min(float(ax.bbox.width), float(ax.bbox.height))
                return float(pt[0]), float(pt[1]), max(1.5, r_f * ref)

            dot = _IsotropicHeadEllipse(
                ax, _dot_px, facecolor=bg, edgecolor=ink, linewidth=sw.leader,
                zorder=19.0,
            )
            dot.set_sketch_params(0.0, 0.0, 0.0)
            ax.add_patch(dot)

    t_art = ax.text(
        float(xy[0]), float(xy[1]), text, transform=trans, ha="center",
        va="center", fontsize=fontsize, color=txt_col, zorder=20.0,
        bbox={
            "boxstyle": "round,pad=0.32,rounding_size=0.40", "facecolor": bg,
            "edgecolor": ink, "linewidth": sw.overlay, "linestyle": "--",
        },
    )
    t_patch = t_art.get_bbox_patch()
    if t_patch is not None:
        t_patch.set_sketch_params(0.0, 0.0, 0.0)


def draw_speech_bubble(
    ax: maxes.Axes, text: str, xy: tuple[float, float] = (0.66, 0.80),
    tail_xy: tuple[float, float] | None = (0.50, 0.54), *, kind: str = "line",
    facecolor: str | None = None, edgecolor: str | None = None,
    fontsize: float = 9.5, preset: str | theme.ThemePreset | None = None,
    coords: str = "axes"
) -> None:
    """Draws an xkcd borderless line-leader, speech, thought, or caption."""
    kind_key = kind.strip().lower()
    if kind_key not in ("line", "speech", "thought", "narration"):
        raise exceptions.StyleError(
            f"Unsupported bubble kind {kind!r}. "
            "Use 'line', 'speech', 'thought', or 'narration'."
        )
    if coords not in ("axes", "data"):
        raise exceptions.StyleError(
            f"Unsupported coords {coords!r}. Use 'axes' or 'data'."
        )
    bg, ink, surface = _resolve_bg_and_ink(ax, preset=preset, color=edgecolor)
    bg = bg if facecolor is None else facecolor
    ink = ink if edgecolor is None else edgecolor
    sw = _active_stroke_weights(preset)
    trans = ax.transData if coords == "data" else ax.transAxes

    if kind_key == "narration":
        bg = surface if facecolor is None else facecolor
        txt_art = ax.text(
            float(xy[0]), float(xy[1]), text, transform=trans, ha="center",
            va="center", fontsize=fontsize, zorder=20.0,
            color=theme.ensure_wcag_color(ink, bg, min_ratio=4.5),
            bbox={
                "boxstyle": "round,pad=0.26,rounding_size=0.08",
                "facecolor": bg, "edgecolor": ink, "linewidth": sw.overlay,
            },
        )
        patch = txt_art.get_bbox_patch()
        if patch is not None:
            patch.set_sketch_params(0.0, 0.0, 0.0)
        return

    txt_col = theme.ensure_wcag_color(ink, bg, min_ratio=4.5)
    if kind_key == "thought":
        _draw_thought_callout(
            ax, text, xy, tail_xy, bg=bg, ink=ink, txt_col=txt_col, sw=sw,
            fontsize=fontsize, trans=trans,
        )
        return

    coord_spec = "data" if coords == "data" else "axes fraction"
    has_tail = tail_xy is not None and (
        math.hypot(
            float(tail_xy[0]) - float(xy[0]), float(tail_xy[1]) - float(xy[1]),
        )
        > 1e-4
    )
    is_line = kind_key == "line"
    arrow_cfg = (
        {
            "arrowstyle": (
                "-" if is_line else "->,head_width=0.22,head_length=0.30"
            ),
            "color": ink, "lw": sw.leader, "shrinkA": 0.5, "shrinkB": 1.0,
            "connectionstyle": "arc3,rad=0.08" if is_line else "arc3,rad=0.12",
        }
        if has_tail else None
    )
    bbox_cfg: dict[str, Any] = (
        {
            "boxstyle": "round,pad=0.14", "facecolor": bg, "edgecolor": "none",
            "alpha": 0.90,
        }
        if is_line
        else {
            "boxstyle": "round,pad=0.30,rounding_size=0.26", "facecolor": bg,
            "edgecolor": ink, "linewidth": sw.overlay,
        }
    )
    ann = ax.annotate(
        text, xy=xy if tail_xy is None else tail_xy, xytext=xy,
        xycoords=coord_spec, textcoords=coord_spec, ha="center", va="center",
        fontsize=fontsize, color=txt_col, bbox=bbox_cfg, arrowprops=arrow_cfg,
        zorder=20.0,
    )
    for art in (ann.get_bbox_patch(), ann.arrow_patch):
        if art is not None:
            art.set_sketch_params(0.0, 0.0, 0.0)


@dataclasses.dataclass(frozen=True)
class _SolvedStandaloneRig:
    """Solved 7-joint 2D kinematics and contour geometry in local coords."""

    joints: dict[str, tuple[float, float]]
    head_center: tuple[float, float]
    head_radius: float
    forearm_deg: tuple[float, float]
    flip_sign: float
    contour_points: np.ndarray
    obstacle_segments: tuple[
        tuple[tuple[float, float], tuple[float, float]], ...
    ]


@dataclasses.dataclass(frozen=True)
class _RigPen:
    """Compact primitive painter bound to an isotropic character transform."""

    ax: maxes.Axes
    trans: _IsotropicRigTransform
    ink: str
    bg: str
    surface: str
    sw: theme.StrokeHierarchy

    def line(
        self, pts: Sequence[tuple[float, float]], *, lw: float | None = None,
        z: float = 18.4, col: str | None = None, ls: str = "-"
    ) -> None:
        """Draws a round-capped polyline in isotropic local coordinates."""
        arr = np.asarray(pts, dtype=np.float64)
        self.ax.plot(
            arr[:, 0], arr[:, 1], transform=self.trans,
            color=self.ink if col is None else col,
            linewidth=self.sw.primary if lw is None else lw, linestyle=ls,
            solid_capstyle="round", solid_joinstyle="round", zorder=z,
        )

    def poly(
        self, pts: Sequence[tuple[float, float]], *, face: str = "none",
        edge: str | None = None, lw: float | None = None, z: float = 18.9,
        alpha: float = 1.0
    ) -> None:
        """Draws a closed polygon patch in isotropic local coordinates."""
        self.ax.add_patch(
            patches.Polygon(
                pts, closed=True, transform=self.trans, facecolor=face,
                edgecolor=self.ink if edge is None else edge,
                linewidth=self.sw.overlay if lw is None else lw, alpha=alpha,
                joinstyle="round", zorder=z,
            )
        )

    def circle(
        self, center: tuple[float, float], radius: float, *,
        face: str | None = None, lw: float | None = None, z: float = 18.6
    ) -> None:
        """Draws a circle patch in isotropic local coordinates."""
        self.ax.add_patch(
            patches.Circle(
                center, radius=radius, transform=self.trans,
                facecolor=self.bg if face is None else face,
                edgecolor=self.ink,
                linewidth=self.sw.overlay if lw is None else lw, zorder=z,
            )
        )

    def rect(
        self, xy: tuple[float, float], w: float, h: float, *,
        face: str = "none", edge: str | None = None, lw: float | None = None,
        z: float = 18.95, round_r: float = 0.0, alpha: float = 1.0
    ) -> None:
        """Draws a sharp or rounded rectangle in isotropic local coords."""
        kw: dict[str, Any] = {
            "transform": self.trans, "facecolor": face,
            "edgecolor": self.ink if edge is None else edge,
            "linewidth": self.sw.overlay if lw is None else lw, "alpha": alpha,
            "zorder": z,
        }
        patch: patches.Patch = (
            patches.FancyBboxPatch(
                xy, w, h, boxstyle=f"round,pad=0.0,rounding_size={round_r}",
                **kw,
            )
            if round_r > 0.0
            else patches.Rectangle(xy, w, h, **kw)
        )
        self.ax.add_patch(patch)


def _step_joint(
    origin: tuple[float, float], length: float, angle_deg: float,
    flip_sign: float
) -> tuple[float, float]:
    """Advances one limb segment by ``angle_deg`` CCW from downward."""
    rad = math.radians(float(angle_deg))
    return (
        origin[0] + flip_sign * length * math.sin(rad),
        origin[1] - length * math.cos(rad),
    )


def _solve_standalone_rig(
    pose_key: str, expr_key: str, flip_sign: float,
    joints_override: Mapping[str, Any] | None
) -> _SolvedStandaloneRig:
    """Computes 7-joint FK skeleton coordinates in normalized `[0, 1]` units."""
    base = _POSE_TABLE.get(pose_key, _POSE_TABLE["stand"])
    ov = dict(joints_override) if joints_override is not None else {}
    lean = float(ov.get("torso_lean_deg", base[0]))
    tilt = float(
        ov.get(
            "head_tilt_deg",
            base[1] + _EXPRESSION_TABLE.get(expr_key, (0.0, "none"))[0],
        )
    )
    lean_r, tilt_r = math.radians(lean), math.radians(lean + tilt)
    raw: dict[str, tuple[float, float]] = {
        "hip": (0.0, 0.38),
        "neck": (
            flip_sign * 0.38 * math.sin(lean_r),
            0.38 + 0.38 * math.cos(lean_r),
        ),
        "shoulder": (
            flip_sign * 0.34 * math.sin(lean_r),
            0.38 + 0.34 * math.cos(lean_r),
        ),
    }
    for item in (
        ("left_elbow", "left_hand", "shoulder", 0.17, 0.16, "left_arm", 2),
        ("right_elbow", "right_hand", "shoulder", 0.17, 0.16, "right_arm", 4),
        ("left_knee", "left_foot", "hip", 0.20, 0.19, "left_leg", 6),
        ("right_knee", "right_foot", "hip", 0.20, 0.19, "right_leg", 8),
    ):
        pair = ov.get(item[5], (base[item[6]], base[item[6] + 1]))
        raw[item[0]] = _step_joint(raw[item[2]], item[3], pair[0], flip_sign)
        raw[item[1]] = _step_joint(raw[item[0]], item[4], pair[1], flip_sign)

    dy = (
        -min(raw["left_foot"][1], raw["right_foot"][1])
        if pose_key != "sit" else 0.0
    )
    jp = {k: (pt[0], pt[1] + dy) for k, pt in raw.items()}
    hc = (
        raw["neck"][0] + flip_sign * 0.12 * math.sin(tilt_r),
        raw["neck"][1] + 0.12 * math.cos(tilt_r) + dy,
    )
    f_degs = (
        math.degrees(math.atan2(
            jp["left_hand"][1] - jp["left_elbow"][1],
            jp["left_hand"][0] - jp["left_elbow"][0],
        )),
        math.degrees(math.atan2(
            jp["right_hand"][1] - jp["right_elbow"][1],
            jp["right_hand"][0] - jp["right_elbow"][0],
        )),
    )
    ang = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    ring = np.column_stack(
        [hc[0] + 0.12 * np.cos(ang), hc[1] + 0.12 * np.sin(ang)]
    )
    return _SolvedStandaloneRig(
        joints=jp, head_center=hc, head_radius=0.12, forearm_deg=f_degs,
        flip_sign=flip_sign,
        contour_points=np.vstack(
            [ring, np.asarray(list(jp.values()), dtype=np.float64)]
        ),
        obstacle_segments=(
            (jp["shoulder"], jp["left_elbow"]),
            (jp["left_elbow"], jp["left_hand"]),
            (jp["shoulder"], jp["right_elbow"]),
            (jp["right_elbow"], jp["right_hand"]),
        ),
    )


def _draw_hair(
    pen: _RigPen, rig: _SolvedStandaloneRig, hair: str
) -> list[tuple[float, float]]:
    """Renders modular hairstyle onto the circular head."""
    pts: list[tuple[float, float]] = []
    hx, hy = rig.head_center
    r, f = rig.head_radius, rig.flip_sign
    key = "short_bob" if hair == "megan" else hair
    if key in _HAIR_STROKES:
        lw = pen.sw.overlay if key == "spiky" else pen.sw.primary * 0.95
        for stroke in _HAIR_STROKES[key]:
            world = [(hx + f * u * r, hy + v * r) for u, v in stroke]
            pen.line(world, lw=lw)
            pts.extend(world)
    elif key == "curly_crown":
        for ang_d in (35.0, 68.0, 102.0, 136.0, 166.0):
            rad = math.radians(ang_d)
            cx, cy = (
                hx - f * 0.98 * r * math.cos(rad),
                hy + 0.98 * r * math.sin(rad),
            )
            pen.circle((cx, cy), 0.28 * r, z=18.45)
            pts.append((cx, cy + 0.30 * r))
    elif key == "top_bun":
        pen.circle(
            (hx - f * 0.58 * r, hy + 1.06 * r), 0.34 * r,
            lw=pen.sw.primary * 0.92, z=18.45,
        )
        pts.append((hx - f * 0.58 * r, hy + 1.42 * r))
    return pts


def _draw_accessory_and_clothing(
    pen: _RigPen, rig: _SolvedStandaloneRig, accessory: str, clothing: str
) -> list[tuple[float, float]]:
    """Renders modular headwear, safety eyewear, and lab attire."""
    pts: list[tuple[float, float]] = []
    hx, hy = rig.head_center
    r, f = rig.head_radius, rig.flip_sign
    acc = "safety_goggles" if accessory == "goggles" else accessory

    if acc == "beret":
        pen.ax.add_patch(
            patches.Ellipse(
                (hx - f * 0.12 * r, hy + 0.92 * r), width=2.35 * r,
                height=0.82 * r, angle=f * -10.0, transform=pen.trans,
                facecolor=pen.ink, edgecolor=pen.ink, linewidth=pen.sw.overlay,
                zorder=18.6,
            )
        )
        pen.line(
            [
                (hx - f * 0.12 * r, hy + 1.26 * r),
                (hx - f * 0.24 * r, hy + 1.52 * r),
            ],
            lw=pen.sw.overlay, z=18.65,
        )
        pts.extend([
            (hx - f * 1.30 * r, hy + 1.12 * r),
            (hx + f * 1.05 * r, hy + 1.02 * r),
            (hx - f * 0.24 * r, hy + 1.56 * r),
        ])
    elif acc == "safety_goggles":
        pen.line(
            [(hx - 0.95 * r, hy + 0.12 * r), (hx + 0.95 * r, hy + 0.12 * r)],
            lw=pen.sw.overlay, z=18.55,
        )
        pen.rect(
            (hx + f * 0.10 * r - 0.44 * r, hy - 0.14 * r), 0.88 * r, 0.52 * r,
            face=pen.surface, round_r=0.10 * r, z=18.6,
        )
    elif acc == "round_glasses":
        for ox in (-0.18, 0.42):
            pen.circle(
                (hx + f * ox * r, hy + 0.06 * r), 0.25 * r, lw=pen.sw.leader
            )
        pen.line(
            [
                (hx - f * 0.92 * r, hy + 0.10 * r),
                (hx - f * 0.43 * r, hy + 0.06 * r),
            ],
            lw=pen.sw.leader, z=18.58,
        )
    elif acc == "rect_glasses":
        for ox in (-0.42, 0.18):
            pen.rect(
                (hx + f * ox * r - 0.22 * r, hy - 0.10 * r), 0.44 * r, 0.32 * r,
                face=pen.bg, lw=pen.sw.leader, z=18.6,
            )
    elif acc == "hard_hat":
        pen.ax.add_patch(
            patches.Wedge(
                (hx, hy + 0.56 * r), r=1.12 * r, theta1=0.0, theta2=180.0,
                transform=pen.trans, facecolor="#F0E442", edgecolor=pen.ink,
                linewidth=pen.sw.overlay, zorder=18.62,
            )
        )
        pen.line(
            [
                (hx - 1.24 * r, hy + 0.56 * r),
                (hx + 1.32 * r * f, hy + 0.56 * r),
            ],
            z=18.65,
        )
        pts.append((hx, hy + 1.72 * r))
    elif acc == "face_shield":
        pen.line(
            [(hx - 0.96 * r, hy + 0.46 * r), (hx + 0.98 * r, hy + 0.46 * r)],
            lw=pen.sw.overlay, z=18.62,
        )
        pen.poly(
            [
                (hx + f * 0.88 * r, hy + 0.46 * r),
                (hx + f * 1.12 * r, hy + 0.42 * r),
                (hx + f * 1.06 * r, hy - 0.82 * r),
                (hx + f * 0.72 * r, hy - 0.78 * r),
            ],
            face=theme.blend_colors(pen.bg, "#56B4E9", 0.25), lw=pen.sw.leader,
            alpha=0.72, z=18.64,
        )
    elif acc == "headset":
        pen.ax.add_patch(
            patches.Arc(
                (hx, hy + 0.14 * r), width=2.05 * r, height=2.05 * r,
                theta1=15.0, theta2=165.0, transform=pen.trans,
                edgecolor=pen.ink, linewidth=pen.sw.overlay, zorder=18.6,
            )
        )
        pen.line(
            [
                (hx - f * 0.10 * r, hy - 0.05 * r),
                (hx + f * 0.78 * r, hy - 0.48 * r),
            ],
            lw=pen.sw.leader, z=18.65,
        )

    sx, sy = rig.joints["shoulder"]
    hip_x, hip_y = rig.joints["hip"]
    if clothing in ("lab_coat", "lab_apron"):
        wt = 0.055 if clothing == "lab_coat" else 0.035
        wb = 0.085 if clothing == "lab_coat" else 0.072
        c_fill = (
            pen.surface
            if clothing == "lab_coat"
            else theme.blend_colors(pen.bg, "#56B4E9", 0.25)
        )
        pen.poly(
            [
                (sx - wt, sy - 0.02), (sx + wt, sy - 0.02),
                (hip_x + wb, hip_y - 0.09), (hip_x - wb, hip_y - 0.09),
            ],
            face=c_fill,
            z=18.08,
        )
    elif clothing == "collar_tie":
        pen.line(
            [
                (sx, sy - 0.01), (sx + f * 0.024, sy - 0.14), (sx, sy - 0.19),
                (sx - f * 0.016, sy - 0.14), (sx, sy - 0.01),
            ],
            lw=pen.sw.leader,
            z=18.2,
        )
    elif clothing == "id_badge":
        pen.rect(
            (sx + f * 0.025, sy - 0.15), 0.052 * (1.0 if f > 0 else -1.0),
            0.068, face="#56B4E9", lw=pen.sw.guide, z=18.25,
        )
    elif clothing == "gloves":
        for h_xy in (rig.joints["left_hand"], rig.joints["right_hand"]):
            pen.circle(h_xy, 0.024, face="#56B4E9", lw=pen.sw.guide, z=18.5)
    return pts


def _draw_pointer_prop(
    pen: _RigPen,
    prop_key: str,
    hand_xy: tuple[float, float],
    forearm_deg: float,
    flip_sign: float,
) -> tuple[
    list[tuple[float, float]],
    list[tuple[tuple[float, float], tuple[float, float]]],
]:
    """Draws a `+28°` grip-angled pointer or laser pointer with ferrule."""
    hx, hy = hand_xy
    rad = math.radians(forearm_deg + (28.0 if flip_sign >= 0.0 else -28.0))
    ux, uy = math.cos(rad), math.sin(rad)
    butt = (hx - 0.045 * ux, hy - 0.045 * uy)
    ferrule = (hx + 0.042 * ux, hy + 0.042 * uy)
    tip = (
        hx + (0.27 if prop_key == "pointer" else 0.11) * ux,
        hy + (0.27 if prop_key == "pointer" else 0.11) * uy,
    )
    pen.line([butt, ferrule], lw=pen.sw.frame * 1.25, z=18.9)
    pen.line([ferrule, tip], lw=pen.sw.overlay, z=18.85)
    tip_col = "#D55E00" if prop_key == "laser_pointer" else pen.surface
    pen.circle(tip, 0.014, face=tip_col, lw=pen.sw.guide, z=19.0)
    pts, segs = [butt, ferrule, tip], [(butt, tip)]
    if prop_key == "laser_pointer":
        beam = (hx + 0.30 * ux, hy + 0.30 * uy)
        pen.line([tip, beam], lw=pen.sw.guide, col="#D55E00", ls="--", z=18.8)
        pts.append(beam)
        segs.append((tip, beam))
    return pts, segs


def _draw_prop_on_hand(
    pen: _RigPen,
    prop_raw: str | None,
    hand_xy: tuple[float, float],
    forearm_deg: float,
    flip_sign: float,
) -> tuple[
    list[tuple[float, float]],
    list[tuple[tuple[float, float], tuple[float, float]]],
]:
    """Draws a scientific prop onto a hand socket."""
    if prop_raw is None:
        return [], []
    aliases = {"coffee": "coffee_mug", "crystal_model": "crystal_sample"}
    key = aliases.get(prop_raw.strip().lower(), prop_raw.strip().lower())
    if key in ("pointer", "laser_pointer"):
        return _draw_pointer_prop(pen, key, hand_xy, forearm_deg, flip_sign)

    hx, hy = hand_xy
    f = flip_sign
    pts: list[tuple[float, float]] = []
    if key == "flask":
        cx, cy = hx + f * 0.035, hy + 0.045
        liq = theme.theme_series_color("#2A9D8F", pen.bg, pen.ink)
        pen.poly(
            [
                (cx - 0.052, cy - 0.025), (cx - 0.072, cy - 0.085),
                (cx + 0.072, cy - 0.085), (cx + 0.052, cy - 0.025),
            ],
            face=liq,
            edge="none",
            alpha=0.82,
        )
        body = [
            (cx - 0.024, cy + 0.075), (cx - 0.024, cy + 0.025),
            (cx - 0.075, cy - 0.085), (cx + 0.075, cy - 0.085),
            (cx + 0.024, cy + 0.025), (cx + 0.024, cy + 0.075),
        ]
        pen.poly(body, z=19.0)
        pen.line(
            [(cx - 0.034, cy + 0.075), (cx + 0.034, cy + 0.075)],
            lw=pen.sw.primary * 0.9, z=19.05,
        )
        pts.extend(body)
    elif key in ("beaker", "test_tube", "sample_vial", "pipette"):
        cx, cy = hx + f * 0.03, hy + 0.03
        w = 0.095 if key == "beaker" else 0.046
        h = 0.155 if key == "pipette" else 0.125
        acc = theme.theme_series_color("#56B4E9", pen.bg, pen.ink)
        pen.rect(
            (cx - 0.5 * w, cy - 0.5 * h), w, 0.55 * h, face=acc, edge="none",
            alpha=0.78, z=18.9,
        )
        pen.rect((cx - 0.5 * w, cy - 0.5 * h), w, h, z=19.0)
        if key == "sample_vial":
            pen.rect(
                (cx - 0.56 * w, cy + 0.5 * h), 1.12 * w, 0.025, face=pen.ink,
                lw=pen.sw.guide, z=19.05,
            )
        pts.extend(
            [(cx - 0.5 * w, cy - 0.5 * h), (cx + 0.5 * w, cy + 0.55 * h)]
        )
    elif key in ("clipboard", "notebook", "paper"):
        cx, cy, w, h = hx + f * 0.02, hy + 0.015, 0.115, 0.150
        pen.rect(
            (cx - 0.5 * w, cy - 0.5 * h), w, h, face=pen.surface, round_r=0.012
        )
        guide = theme.theme_muted_guide(pen.bg)
        if key == "clipboard":
            pen.rect(
                (cx - 0.026, cy + 0.5 * h - 0.012), 0.052, 0.024, face=guide,
                lw=pen.sw.guide, z=19.05,
            )
        for ry in (0.18, 0.0, -0.18):
            pen.line(
                [(cx - 0.30 * w, cy + ry * h), (cx + 0.30 * w, cy + ry * h)],
                lw=pen.sw.guide, col=guide, z=19.02,
            )
        pts.extend(
            [(cx - 0.5 * w, cy - 0.5 * h), (cx + 0.5 * w, cy + 0.55 * h)]
        )
    elif key == "coffee_mug":
        cx, cy = hx + f * 0.032, hy + 0.01
        pen.rect(
            (cx - 0.041, cy - 0.047), 0.082, 0.095, face=pen.surface,
            round_r=0.012,
        )
        pen.ax.add_patch(
            patches.Arc(
                (cx + f * 0.041, cy), width=0.044, height=0.056,
                theta1=-90.0 if f > 0 else 90.0,
                theta2=90.0 if f > 0 else 270.0, transform=pen.trans,
                edgecolor=pen.ink, linewidth=pen.sw.overlay, zorder=18.92,
            )
        )
        pts.append((cx + f * 0.07, cy + 0.07))
    elif key == "magnifying_glass":
        cx, cy = hx + f * 0.068, hy + 0.068
        pen.line([(hx, hy), (cx - f * 0.034, cy - 0.034)], z=18.95)
        pen.circle(
            (cx, cy), 0.048, face=theme.blend_colors(pen.bg, "#56B4E9", 0.20),
            z=19.0,
        )
        pts.append((cx + f * 0.05, cy + 0.05))
    elif key == "crystal_sample":
        cx, cy = hx + f * 0.048, hy + 0.045
        gem = [
            (cx, cy + 0.065), (cx + 0.052, cy + 0.015),
            (cx + 0.032, cy - 0.055), (cx - 0.032, cy - 0.055),
            (cx - 0.052, cy + 0.015),
        ]
        pen.poly(gem, face=theme.blend_colors(pen.bg, "#56B4E9", 0.48), z=19.0)
        pts.extend(gem)
    elif key == "molecular_model":
        cx, cy = hx + f * 0.048, hy + 0.045
        nodes = [
            (cx, cy + 0.035, "#E63946", 0.026),
            (cx - 0.045, cy - 0.025, pen.surface, 0.019),
            (cx + 0.045, cy - 0.025, pen.surface, 0.019),
        ]
        for nx, ny, _, _ in nodes[1:]:
            pen.line([(cx, cy + 0.035), (nx, ny)], lw=pen.sw.overlay, z=18.92)
        for nx, ny, col_n, rad_n in nodes:
            pen.circle((nx, ny), rad_n, face=col_n, lw=pen.sw.guide, z=19.02)
            pts.append((nx, ny))
    elif key == "chalk":
        tip = (hx + f * 0.055, hy + 0.038)
        pen.line([(hx, hy), tip], z=19.0)
        pts.append(tip)
    elif key == "laptop":
        pen.line(
            [
                (hx - f * 0.01, hy), (hx + f * 0.10, hy),
                (hx + f * 0.135, hy + 0.088),
            ],
            z=19.0,
        )
        pts.append((hx + f * 0.135, hy + 0.088))
    else:
        cx, cy = hx + f * 0.05, hy + 0.02
        pen.rect(
            (cx - 0.065, cy - 0.042), 0.13, 0.14, face=pen.surface, z=18.92
        )
        pts.append((cx + 0.065, cy + 0.098))
    return pts, []


def _draw_emote_cue(
    pen: _RigPen, rig: _SolvedStandaloneRig, emote_kind: str
) -> list[tuple[float, float]]:
    """Draws authentic exterior comic emotes (`?`, `!`, `idea`, `sweat`)."""
    out_pts: list[tuple[float, float]] = []
    if emote_kind == "none":
        return out_pts
    hx, hy = rig.head_center
    r, f = rig.head_radius, rig.flip_sign
    ex, ey = hx + f * 1.45 * r, hy + 1.15 * r

    if emote_kind == "brow":
        pen.line(
            [
                (hx + f * 0.12 * r, hy + 0.34 * r),
                (hx + f * 0.56 * r, hy + 0.48 * r),
            ],
            lw=pen.sw.leader, z=18.7,
        )
    elif emote_kind in ("?", "??", "!", "zzz"):
        pen.ax.text(
            ex, ey, emote_kind, transform=pen.trans, fontsize=9.5,
            color=theme.ensure_wcag_color(pen.ink, pen.bg, min_ratio=4.5),
            ha="center", va="center", zorder=19.2,
        )
        out_pts.append((ex, ey + 0.08))
    elif emote_kind == "sweat":
        drop = [
            (hx - f * 1.18 * r, hy + 0.62 * r),
            (hx - f * 1.32 * r, hy + 0.24 * r),
            (hx - f * 1.04 * r, hy + 0.24 * r),
        ]
        pen.poly(drop, face="#56B4E9", lw=pen.sw.guide, z=19.1)
        out_pts.extend(drop)
    elif emote_kind == "idea":
        pen.circle(
            (ex, ey + 0.03), 0.042, face="#F0E442", lw=pen.sw.guide, z=19.1
        )
        for ray_a in (45.0, 90.0, 135.0):
            rr = math.radians(ray_a)
            ca, sa = math.cos(rr), math.sin(rr)
            pen.line(
                [
                    (ex + 0.052 * ca, ey + 0.03 + 0.052 * sa),
                    (ex + 0.082 * ca, ey + 0.03 + 0.082 * sa),
                ],
                lw=pen.sw.guide, z=19.1,
            )
        out_pts.append((ex, ey + 0.11))
    elif emote_kind == "sparkles":
        for ox, oy in ((0.0, 0.0), (-0.06 * f, 0.055)):
            cx, cy = ex + ox, ey + oy
            pen.line(
                [(cx - 0.025, cy), (cx + 0.025, cy)], lw=pen.sw.guide, z=19.1
            )
            pen.line(
                [(cx, cy - 0.025), (cx, cy + 0.025)], lw=pen.sw.guide, z=19.1
            )
        out_pts.append((ex, ey + 0.08))
    else:
        for dx_s, dy_s in ((-1.0, 1.0), (1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)):
            pen.line(
                [
                    (ex + 0.012 * dx_s, ey + 0.012 * dy_s),
                    (ex + 0.032 * dx_s, ey + 0.032 * dy_s),
                ],
                lw=pen.sw.guide, z=19.1,
            )
        out_pts.append((ex, ey + 0.05))
    return out_pts


def _segments_intersect_px(
    a0: tuple[float, float], a1: tuple[float, float], b0: tuple[float, float],
    b1: tuple[float, float]
) -> bool:
    """Returns True if 2D pixel segments ``a0..a1`` and ``b0..b1`` cross."""

    def _ccw(
        p1: tuple[float, float], p2: tuple[float, float],
        p3: tuple[float, float]
    ) -> float:
        return (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (
            p3[0] - p1[0]
        )

    d1, d2 = _ccw(a0, a1, b0), _ccw(a0, a1, b1)
    d3, d4 = _ccw(b0, b1, a0), _ccw(b0, b1, a1)
    return (d2 < 0.0 < d1 or d1 < 0.0 < d2) and (d4 < 0.0 < d3 or d3 < 0.0 < d4)


def _contour_target_px(
    hc_px: np.ndarray, cont_px: np.ndarray, ux: float, uy: float, h_px: float
) -> tuple[float, float]:
    """Projects character contour along ``(ux, uy)`` for clear tick target."""
    rel = cont_px - hc_px[None, :]
    proj_along = rel[:, 0] * ux + rel[:, 1] * uy
    corridor = np.abs(-rel[:, 0] * uy + rel[:, 1] * ux) <= max(0.18 * h_px, 6.0)
    r_clear = (
        float(np.max(proj_along[corridor]))
        if np.any(corridor)
        else 0.125 * h_px
    )
    r_clear = max(r_clear, 0.125 * h_px) + max(3.0, 0.04 * h_px)
    return float(hc_px[0]) + r_clear * ux, float(hc_px[1]) + r_clear * uy


def _deflect_leader_off_props(
    start_px: tuple[float, float],
    target_px: tuple[float, float],
    hc_px: np.ndarray,
    rig_trans: _IsotropicRigTransform,
    segments_local: Sequence[tuple[tuple[float, float], tuple[float, float]]],
) -> tuple[float, float]:
    """Pulls ``target_px`` back along the head ray if a limb/prop crosses it."""
    dx = target_px[0] - start_px[0]
    dy = target_px[1] - start_px[1]
    seg_len = math.hypot(dx, dy)
    if seg_len < 1e-3:
        return target_px
    min_t = 1.0
    for s0_loc, s1_loc in segments_local:
        seg_px = rig_trans.transform(
            np.asarray([s0_loc, s1_loc], dtype=np.float64)
        )
        p0 = (float(seg_px[0, 0]), float(seg_px[0, 1]))
        p1 = (float(seg_px[1, 0]), float(seg_px[1, 1]))
        if _segments_intersect_px(start_px, target_px, p0, p1):
            qx, qy = p1[0] - p0[0], p1[1] - p0[1]
            denom = dx * qy - dy * qx
            if abs(denom) > 1e-6:
                t_hit = (
                    (p0[0] - start_px[0]) * qy - (p0[1] - start_px[1]) * qx
                ) / denom
                min_t = min(min_t, max(0.35, t_hit - 4.0 / seg_len))
    if min_t < 1.0:
        h_dx = float(hc_px[0]) - start_px[0]
        h_dy = float(hc_px[1]) - start_px[1]
        step = max(5.0, min_t * seg_len) / max(math.hypot(h_dx, h_dy), 1e-3)
        return (start_px[0] + h_dx * step, start_px[1] + h_dy * step)
    return target_px


def _clamp_box_in_axes_px(
    t_box: list[float], bb: mtransforms.Bbox
) -> tuple[float, float]:
    """Computes `(shift_x, shift_y)` keeping `t_box` inside `bb` margins."""
    pad_x = min(8.0, 0.04 * float(bb.width))
    pad_y = min(6.0, 0.04 * float(bb.height))
    sx = (
        (float(bb.x0) + pad_x) - t_box[0]
        if t_box[0] < float(bb.x0) + pad_x
        else (
            (float(bb.x1) - pad_x) - t_box[2]
            if t_box[2] > float(bb.x1) - pad_x
            else 0.0
        )
    )
    sy = (
        (float(bb.y1) - pad_y) - t_box[3]
        if t_box[3] > float(bb.y1) - pad_y
        else (
            (float(bb.y0) + pad_y) - t_box[1]
            if t_box[1] < float(bb.y0) + pad_y
            else 0.0
        )
    )
    return sx, sy


class _ContourLeaderLine(mlines.Line2D):
    """Draw-synced ``sw.leader`` tick clearing head, beret & prop contours."""

    def __init__(
        self,
        ax: maxes.Axes,
        text_artist: mtext.Text,
        trans: _IsotropicRigTransform,
        head_local: tuple[float, float],
        contour_local: np.ndarray,
        segments_local: Sequence[
            tuple[tuple[float, float], tuple[float, float]]
        ],
        *,
        color: str,
        linewidth: float,
    ) -> None:
        self._ax_ref = ax
        self._text_ref = text_artist
        self._rig_trans = trans
        self._head_local = head_local
        self._contour_local = np.asarray(contour_local, dtype=np.float64)
        self._segments_local = tuple(segments_local)
        self._base_pos = (
            float(text_artist.get_position()[0]),
            float(text_artist.get_position()[1]),
        )
        super().__init__(
            [0.0, 0.0], [0.0, 0.0], transform=ax.transAxes, color=color,
            linewidth=linewidth, solid_capstyle="round", zorder=19.8,
        )
        self.set_sketch_params(0.0, 0.0, 0.0)
        self.sync_leader_geometry(renderer=None)

    def _estimate_text_box_px(self, renderer: Any) -> list[float]:
        """Measures or estimates the haloed speech text bbox in pixels."""
        if renderer is not None:
            bb = mtext.Text.get_window_extent(self._text_ref, renderer=renderer)
            return [
                float(bb.x0) - 4.0, float(bb.y0) - 3.0,
                float(bb.x1) + 4.0, float(bb.y1) + 3.0,
            ]
        fig = self._ax_ref.get_figure()
        dpi = float(getattr(fig, "dpi", 100.0) or 100.0)
        fs_px = float(self._text_ref.get_fontsize()) * dpi / 72.0
        lines = self._text_ref.get_text().splitlines() or [""]
        w_px = max(16.0, max(len(ln) for ln in lines) * fs_px * 0.54 + 8.0)
        h_px = max(14.0, len(lines) * fs_px * 1.25 + 6.0)
        cx, cy = self._text_ref.get_transform().transform(self._base_pos)
        return [
            float(cx) - 0.5 * w_px, float(cy) - 0.5 * h_px,
            float(cx) + 0.5 * w_px, float(cy) + 0.5 * h_px,
        ]

    def sync_leader_geometry(self, renderer: Any = None) -> None:
        """Computes idempotent non-intersecting `0.18H–0.38H` leader tick."""
        self._text_ref.set_position(self._base_pos)
        h_px = self._rig_trans.scale_px()
        hc_px = self._rig_trans.transform(
            np.asarray([self._head_local], dtype=np.float64)
        )[0]
        cont_px = self._rig_trans.transform(self._contour_local)
        t_box = self._estimate_text_box_px(renderer)

        bb = self._ax_ref.bbox
        shift_x, shift_y = (
            _clamp_box_in_axes_px(t_box, bb)
            if (
                renderer is not None
                and self._rig_trans.coords == "axes"
                and float(bb.width) > 24.0
                and float(bb.height) > 24.0
            )
            else (0.0, 0.0)
        )
        t_box = [
            t_box[0] + shift_x, t_box[1] + shift_y,
            t_box[2] + shift_x, t_box[3] + shift_y,
        ]

        dx = 0.5 * (t_box[0] + t_box[2]) - float(hc_px[0])
        dy = 0.5 * (t_box[1] + t_box[3]) - float(hc_px[1])
        dist = math.hypot(dx, dy)
        ux, uy = (0.0, 1.0) if dist < 1e-3 else (dx / dist, dy / dist)
        target_px = _contour_target_px(hc_px, cont_px, ux, uy, h_px)

        sx = float(np.clip(target_px[0], t_box[0] - 2.0, t_box[2] + 2.0))
        sy = float(np.clip(target_px[1], t_box[1] - 2.0, t_box[3] + 2.0))
        min_tick, max_tick = max(5.5, 0.18 * h_px), max(14.0, 0.38 * h_px)
        seg_len = math.hypot(sx - target_px[0], sy - target_px[1])
        if seg_len < min_tick:
            push = min_tick - seg_len + 1.5
            shift_x += ux * push
            shift_y += uy * push
            sx, sy = sx + ux * push, sy + uy * push
            seg_len = math.hypot(sx - target_px[0], sy - target_px[1])

        if abs(shift_x) > 0.05 or abs(shift_y) > 0.05:
            t_trans = self._text_ref.get_transform()
            cur_px = t_trans.transform(self._base_pos)
            new_pos = t_trans.inverted().transform(
                (float(cur_px[0]) + shift_x, float(cur_px[1]) + shift_y)
            )
            self._text_ref.set_position((float(new_pos[0]), float(new_pos[1])))

        if seg_len > max_tick:
            scale = max_tick / max(seg_len, 1e-6)
            target_px = (
                sx + (target_px[0] - sx) * scale,
                sy + (target_px[1] - sy) * scale,
            )

        target_px = _deflect_leader_off_props(
            (sx, sy), target_px, hc_px, self._rig_trans, self._segments_local
        )
        inv_ax = self._ax_ref.transAxes.inverted()
        a0, a1 = inv_ax.transform((sx, sy)), inv_ax.transform(target_px)
        self.set_data(
            [float(a0[0]), float(a1[0])], [float(a0[1]), float(a1[1])]
        )

    def draw(self, renderer: Any) -> None:
        """Refines leader tick using exact glyph extent at draw time."""
        self.sync_leader_geometry(renderer=renderer)
        super().draw(renderer)


def _route_standalone_speech(
    pen: _RigPen,
    rig: _SolvedStandaloneRig,
    extra_contour: Sequence[tuple[float, float]],
    extra_segments: Sequence[tuple[tuple[float, float], tuple[float, float]]],
    *,
    speech: str,
    speech_offset: tuple[float, float] | None,
    bubble_kind: str,
    xy: tuple[float, float],
    size: float,
    coords: str,
    preset: str | theme.ThemePreset | None,
    fontsize: float,
) -> None:
    """Places contour-aware speech callout avoiding head, beret & props."""
    raw_all = (
        np.vstack([rig.contour_points, np.asarray(extra_contour)])
        if extra_contour
        else rig.contour_points
    )
    top_v = float(np.max(raw_all[:, 1]))
    hc_arr = np.asarray(rig.head_center, dtype=np.float64)
    head_mask = np.linalg.norm(raw_all - hc_arr[None, :], axis=1) <= 0.28
    head_contour = (
        raw_all[head_mask] if np.any(head_mask) else rig.contour_points
    )

    if speech_offset is None:
        px_t = pen.trans.transform(
            np.asarray(
                [[
                    (-0.04 if extra_segments else 0.02) * rig.flip_sign,
                    max(top_v, rig.head_center[1] + 0.14) + 0.24,
                ]],
                dtype=np.float64,
            )
        )[0]
        tx, ty = (
            pen.trans.base_transform()
            .inverted()
            .transform((float(px_t[0]), float(px_t[1])))
        )
    else:
        dx, dy = float(speech_offset[0]), float(speech_offset[1])
        tx = float(xy[0]) + dx
        ty = (
            float(xy[1])
            + float(size) * (top_v if coords == "axes" else 1.0)
            + (min(dy, 0.13) if abs(dx) <= 0.03 and dy > 0.14 else dy)
        )

    if coords == "axes":
        tx = float(np.clip(tx, 0.12, 0.88))
        ty = float(np.clip(ty, 0.08, 0.93))

    kind_key = bubble_kind.strip().lower()
    if kind_key != "line":
        hc_px = pen.trans.transform(
            np.asarray([rig.head_center], dtype=np.float64)
        )[0]
        tail_pt = (
            pen.trans.base_transform()
            .inverted()
            .transform(
                (float(hc_px[0]), float(hc_px[1]) + 0.14 * pen.trans.scale_px())
            )
        )
        draw_speech_bubble(
            pen.ax, speech, xy=(float(tx), float(ty)),
            tail_xy=(float(tail_pt[0]), float(tail_pt[1])), kind=kind_key,
            edgecolor=pen.ink, facecolor=pen.bg, fontsize=fontsize,
            preset=preset, coords=coords,
        )
        return

    t_art = pen.ax.text(
        float(tx), float(ty), speech, transform=pen.trans.base_transform(),
        ha="center", va="center", fontsize=fontsize, zorder=20.0,
        color=theme.ensure_wcag_color(pen.ink, pen.bg, min_ratio=4.5),
        bbox={
            "boxstyle": "round,pad=0.14", "facecolor": pen.bg,
            "edgecolor": "none", "alpha": 0.90,
        },
    )
    t_patch = t_art.get_bbox_patch()
    if t_patch is not None:
        t_patch.set_sketch_params(0.0, 0.0, 0.0)

    pen.ax.add_line(
        _ContourLeaderLine(
            pen.ax, t_art, pen.trans, rig.head_center, head_contour,
            list(rig.obstacle_segments) + list(extra_segments), color=pen.ink,
            linewidth=pen.sw.leader,
        )
    )


def _get_character_rig_module() -> Any | None:
    """Dynamically imports ``xkcd_matchem.render.character_rig`` if present."""
    try:
        return importlib.import_module("xkcd_matchem.render.character_rig")
    except ImportError:
        return None


def _catalog_id_sets(rig_mod: Any | None) -> dict[str, set[str]]:
    """Extracts any additional valid IDs from ``storytelling_catalog.json``."""
    out: dict[str, set[str]] = {
        "characters": set(_CHARACTER_ARCHETYPES), "poses": set(_POSE_TABLE),
        "expressions": set(_EXPRESSION_TABLE),
        "hairstyles": set(_VALID_HAIRSTYLES),
        "accessories": set(_VALID_ACCESSORIES),
        "clothing": set(_VALID_CLOTHING), "props": set(_VALID_PROPS),
    }
    load_fn = getattr(rig_mod, "load_storytelling_catalog", None)
    if not callable(load_fn):
        return out
    try:
        cat = load_fn()
    except (OSError, ValueError, TypeError):
        return out
    if isinstance(cat, Mapping):
        for key, val_set in out.items():
            sec = cat.get(key)
            if isinstance(sec, Mapping):
                val_set.update(str(k).strip().lower() for k in sec)
    return out


def _wrap_delegated_head_patch(ax: maxes.Axes, patches_before: int) -> None:
    """Syncs delegated ``character_rig`` head patch for ``ax.transAxes``."""
    target_idx = -1
    for idx in range(patches_before, len(ax.patches)):
        cand = ax.patches[idx]
        if isinstance(cand, _IsotropicHeadEllipse):
            return
        if isinstance(cand, patches.Ellipse) and abs(
            float(cand.get_width()) - float(cand.get_height())
        ) <= 1e-4 * max(float(cand.get_height()), 1.0):
            target_idx = idx
            break
    if target_idx < 0:
        return
    first = cast(patches.Ellipse, ax.patches[target_idx])
    orig_trans = first.get_transform()
    if orig_trans is ax.transAxes:
        return
    cx_0, cy_0 = (float(v) for v in cast(Sequence[float], first.get_center()))
    orig_r = 0.5 * float(first.get_height())

    def _delegated_circle_px() -> tuple[float, float, float]:
        c_px = orig_trans.transform((cx_0, cy_0))
        t_px = orig_trans.transform((cx_0, cy_0 + orig_r))
        rad_px = max(
            1.5,
            math.hypot(float(t_px[0] - c_px[0]), float(t_px[1] - c_px[1])),
        )
        return float(c_px[0]), float(c_px[1]), rad_px

    replacement = _IsotropicHeadEllipse(
        ax, _delegated_circle_px, facecolor=first.get_facecolor(),
        edgecolor=first.get_edgecolor(),
        linewidth=float(first.get_linewidth()),
        zorder=float(first.get_zorder()),
    )
    first.remove()
    ax.add_patch(replacement)
    if (
        ax.patches
        and ax.patches[-1] is replacement
        and len(ax.patches) - 1 > patches_before
    ):
        ax.patches.pop()  # type: ignore[attr-defined]
        ax.patches.insert(patches_before, replacement)  # type: ignore[attr-defined]


def _try_delegate_character_rig(
    rig_mod: Any, ax: maxes.Axes, opts: Mapping[str, Any]
) -> tuple[bool, Any]:
    """Delegates rendering & speech routing to ``character_rig`` when merged."""
    spec_cls = getattr(rig_mod, "CharacterSpec", None)
    render_fn = getattr(rig_mod, "render_character_mpl", None)
    if spec_cls is None or not callable(render_fn):
        return False, None

    if dataclasses.is_dataclass(spec_cls):
        spec_fields = {f.name for f in dataclasses.fields(spec_cls)}
        has_spec_kw = False
    else:
        s_params = inspect.signature(spec_cls).parameters
        spec_fields = set(s_params)
        has_spec_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in s_params.values()
        )
    spec_cand: dict[str, Any] = {
        "character": opts["character"], "pose": opts["pose"],
        "facing": opts["facing"], "expression": opts["expression"],
        "emote": opts["emote"], "hair": opts["hair"],
        "hairstyle": opts["hair"], "accessory": opts["accessory"],
        "clothing": opts["clothing"], "prop": opts["prop"],
        "left_prop": opts["left_prop"], "right_prop": opts["right_prop"],
        "joints": opts["joints"], "joint_overrides": opts["joints"],
        "rotation_deg": opts["rotation_deg"], "flip": False,
    }
    spec_obj = spec_cls(**{
        k: v for k, v in spec_cand.items()
        if (k in spec_fields or has_spec_kw) and v is not None
    })
    r_params = inspect.signature(render_fn).parameters
    r_cand: dict[str, Any] = {
        "xy": opts["xy"], "size": opts["size"], "scale": opts["size"],
        "coords": opts["coords"], "preset": opts["preset"],
        "color": opts["color"], "ink_color": opts["color"],
        "rotation_deg": opts["rotation_deg"], "speech": opts["speech"],
        "speech_offset": opts["speech_offset"],
        "bubble_kind": opts["bubble_kind"], "kind": opts["bubble_kind"],
        "fontsize": opts["fontsize"],
    }
    r_kw = {
        k: v for k, v in r_cand.items() if k in r_params and v is not None
    }
    p0, l0, t0 = len(ax.patches), len(ax.lines), len(ax.texts)
    p_names = [
        n for n, p in r_params.items()
        if p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    res = (
        render_fn(ax, spec_obj, **r_kw)
        if len(p_names) >= 2 and p_names[1] in ("spec", "rig", "character_spec")
        else render_fn(ax, **{**r_kw, "spec": spec_obj})
    )
    _wrap_delegated_head_patch(ax, p0)
    if opts["speech"] and "speech" not in r_params:
        route_fn = getattr(rig_mod, "route_character_speech_mpl", None)
        if callable(route_fn):
            rt_p = inspect.signature(route_fn).parameters
            rt_cand = {
                "speech": opts["speech"], "text": opts["speech"],
                "speech_offset": opts["speech_offset"],
                "offset": opts["speech_offset"], "kind": opts["bubble_kind"],
                "bubble_kind": opts["bubble_kind"], "preset": opts["preset"],
                "color": opts["color"], "fontsize": opts["fontsize"],
                "xy": opts["xy"], "size": opts["size"],
                "coords": opts["coords"],
            }
            rt_kw = {
                k: v for k, v in rt_cand.items() if k in rt_p and v is not None
            }
            route_fn(ax, res if res is not None else spec_obj, **rt_kw)
    out = (
        res if isinstance(res, list)
        else [*ax.patches[p0:], *ax.lines[l0:], *ax.texts[t0:]]
    )
    return True, out


def _extract_scientist_extra_kwargs(
    kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Extracts validated extra M4/legacy keyword arguments."""
    unexpected = set(kwargs.keys()) - {
        "scale", "emote", "joints", "rotation_deg", "fontsize"
    }
    if unexpected:
        bad = sorted(unexpected)[0]
        raise TypeError(
            f"draw_stick_scientist() got an unexpected keyword argument {bad!r}"
        )
    joints_raw = kwargs.get("joints")
    sc_v = kwargs.get("scale")
    em_v = kwargs.get("emote")
    return {
        "scale": float(sc_v) if sc_v is not None else None,
        "emote": str(em_v) if em_v is not None else None,
        "joints": (
            cast(Mapping[str, Any], joints_raw)
            if isinstance(joints_raw, Mapping) else None
        ),
        "rotation_deg": float(kwargs.get("rotation_deg", 0.0)),
        "fontsize": float(kwargs.get("fontsize", 9.5)),
    }


def _validate_scientist_inputs(
    raw: Mapping[str, Any], valid_sets: Mapping[str, set[str]]
) -> dict[str, Any]:
    """Validates and normalizes character, pose, expression, and modular IDs."""
    char_k = str(raw["character"]).strip().lower()
    if char_k not in valid_sets["characters"]:
        raise exceptions.StyleError(
            f"Unsupported character {raw['character']!r}. "
            f"Available: {sorted(valid_sets['characters'])}"
        )
    pose_k = str(raw["pose"]).strip().lower()
    if pose_k not in valid_sets["poses"]:
        raise exceptions.StyleError(
            f"Unsupported pose {raw['pose']!r}. "
            f"Available: {sorted(valid_sets['poses'])}"
        )
    face_k = str(raw["facing"]).strip().lower()
    if face_k not in ("right", "left"):
        raise exceptions.StyleError(
            f"Unsupported facing {raw['facing']!r}. Use 'right' or 'left'."
        )
    if bool(raw["flip"]):
        face_k = "left" if face_k == "right" else "right"

    expr_in = str(raw["expression"]).strip()
    expr_raw = (
        str(raw["emote"])
        if (raw["emote"] is not None and expr_in.lower() == "neutral")
        else expr_in
    )
    expr_k = expr_raw.strip().lower()
    if expr_k not in valid_sets["expressions"]:
        raise exceptions.StyleError(
            f"Unsupported expression {expr_raw!r}. "
            f"Available: {sorted(valid_sets['expressions'])}"
        )
    if str(raw["bubble_kind"]).strip().lower() not in (
        "line", "speech", "thought", "narration"
    ):
        raise exceptions.StyleError(
            f"Unsupported bubble_kind {raw['bubble_kind']!r}."
        )
    if raw["coords"] not in ("axes", "data"):
        raise exceptions.StyleError(
            f"Unsupported coords {raw['coords']!r}. Use 'axes' or 'data'."
        )

    def_h, def_a, def_c = _CHARACTER_ARCHETYPES.get(
        char_k, ("none", "none", "none")
    )
    hair_k = def_h if raw["hair"] is None else str(raw["hair"]).strip().lower()
    acc_k = (
        def_a if raw["accessory"] is None
        else str(raw["accessory"]).strip().lower()
    )
    cloth_k = (
        def_c if raw["clothing"] is None
        else str(raw["clothing"]).strip().lower()
    )
    for val_k, set_k, lbl_k in (
        (hair_k, "hairstyles", "hair"),
        (acc_k, "accessories", "accessory"),
        (cloth_k, "clothing", "clothing"),
    ):
        if val_k not in valid_sets[set_k]:
            raise exceptions.StyleError(f"Unsupported {lbl_k} {raw[lbl_k]!r}.")
    eff_r = raw["right_prop"] if raw["right_prop"] is not None else raw["prop"]
    for p_chk in (raw["left_prop"], eff_r):
        if p_chk is not None and str(p_chk).strip().lower() not in valid_sets[
            "props"
        ]:
            raise exceptions.StyleError(f"Unsupported prop {p_chk!r}.")

    return {
        **raw, "character": char_k, "pose": pose_k, "facing": face_k,
        "expression": expr_k, "right_prop": eff_r, "resolved_hair": hair_k,
        "resolved_acc": acc_k, "resolved_cloth": cloth_k,
    }


def _render_standalone_scientist(
    ax: maxes.Axes, opts: Mapping[str, Any]
) -> list[Any]:
    """Renders the standalone isotropic 7-joint FK stick scientist."""
    p0, l0, t0 = len(ax.patches), len(ax.lines), len(ax.texts)
    flip_sign = -1.0 if opts["facing"] == "left" else 1.0
    bg, ink, surface = _resolve_bg_and_ink(
        ax, preset=opts["preset"], color=opts["color"]
    )
    sw = _active_stroke_weights(opts["preset"])
    trans = _IsotropicRigTransform(
        ax, xy=opts["xy"], size=opts["size"],
        rotation_deg=opts["rotation_deg"], coords=opts["coords"],
    )
    pen = _RigPen(ax=ax, trans=trans, ink=ink, bg=bg, surface=surface, sw=sw)
    rig = _solve_standalone_rig(
        opts["pose"], opts["expression"], flip_sign, opts["joints"]
    )

    def _head_px() -> tuple[float, float, float]:
        c_px = trans.transform(
            np.asarray([rig.head_center], dtype=np.float64)
        )[0]
        return (
            float(c_px[0]), float(c_px[1]), rig.head_radius * trans.scale_px(),
        )

    ax.add_patch(
        _IsotropicHeadEllipse(
            ax, _head_px, facecolor=bg, edgecolor=ink, linewidth=sw.primary,
            zorder=18.3,
        )
    )
    jp = rig.joints
    pen.line([jp["neck"], jp["hip"]], z=18.1)
    pen.line(
        [
            jp["left_foot"], jp["left_knee"], jp["hip"], jp["right_knee"],
            jp["right_foot"],
        ],
        z=18.1,
    )
    pen.line([jp["left_hand"], jp["left_elbow"], jp["shoulder"]], z=18.15)
    pen.line([jp["shoulder"], jp["right_elbow"], jp["right_hand"]], z=18.35)

    extra_pts = _draw_hair(pen, rig, opts["resolved_hair"])
    extra_pts.extend(
        _draw_accessory_and_clothing(
            pen, rig, opts["resolved_acc"], opts["resolved_cloth"]
        )
    )
    _, emote_kind = _EXPRESSION_TABLE.get(opts["expression"], (0.0, "none"))
    extra_pts.extend(_draw_emote_cue(pen, rig, emote_kind))

    extra_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for p_name, h_pt, f_deg in (
        (opts["left_prop"], jp["left_hand"], rig.forearm_deg[0]),
        (opts["right_prop"], jp["right_hand"], rig.forearm_deg[1]),
    ):
        if p_name is not None:
            p_pts, p_segs = _draw_prop_on_hand(
                pen, p_name, h_pt, f_deg, flip_sign
            )
            extra_pts.extend(p_pts)
            extra_segs.extend(p_segs)

    if opts["speech"]:
        _route_standalone_speech(
            pen, rig, extra_pts, extra_segs, speech=opts["speech"],
            speech_offset=opts["speech_offset"],
            bubble_kind=opts["bubble_kind"], xy=opts["xy"], size=opts["size"],
            coords=opts["coords"], preset=opts["preset"],
            fontsize=opts["fontsize"],
        )
    return [*ax.patches[p0:], *ax.lines[l0:], *ax.texts[t0:]]


def draw_stick_scientist(
    ax: maxes.Axes, xy: tuple[float, float] = (0.20, 0.12),
    character: str = "cueball", size: float = 0.34, *, pose: str = "stand",
    facing: str = "right", flip: bool = False, prop: str | None = None,
    speech: str | None = None,
    speech_offset: tuple[float, float] | None = None,
    bubble_kind: str = "line", color: str | None = None,
    preset: str | theme.ThemePreset | None = None, expression: str = "neutral",
    hair: str | None = None, accessory: str | None = None,
    clothing: str | None = None, left_prop: str | None = None,
    right_prop: str | None = None, coords: str = "axes", **kwargs: Any
) -> Any:
    """Draws an isotropic 7-joint FK xkcd stick scientist onto ``ax``."""
    ext = _extract_scientist_extra_kwargs(kwargs)
    rig_mod = _get_character_rig_module()
    opts = _validate_scientist_inputs(
        {
            "xy": (float(xy[0]), float(xy[1])), "character": character,
            "size": float(size if ext["scale"] is None else ext["scale"]),
            "pose": pose, "facing": facing, "flip": flip, "prop": prop,
            "left_prop": left_prop, "right_prop": right_prop, "speech": speech,
            "speech_offset": speech_offset, "bubble_kind": bubble_kind,
            "color": color, "preset": preset, "expression": expression,
            "emote": ext["emote"], "hair": hair, "accessory": accessory,
            "clothing": clothing, "joints": ext["joints"],
            "rotation_deg": ext["rotation_deg"], "coords": coords,
            "fontsize": ext["fontsize"],
        },
        _catalog_id_sets(rig_mod),
    )
    if rig_mod is not None:
        res = _try_delegate_character_rig(rig_mod, ax, opts)
        if res[0]:
            return res[1]
    return _render_standalone_scientist(ax, opts)


def _draw_panel_narration_bar(
    ax: maxes.Axes, text: str, *, preset: str | theme.ThemePreset,
    position: str = "top", fontsize: float = 9.0
) -> mtext.Text:
    """Draws an un-sketched narrator caption strip along top or bottom edge."""
    bg, ink, surface = _resolve_bg_and_ink(ax, preset=preset)
    bar_fill = (
        theme.blend_colors(bg, ink, 0.14) if theme.is_dark_background(bg)
        else theme.blend_colors(surface, "#F0E442", 0.14)
    )
    y0 = 0.875 if position.strip().lower() != "bottom" else 0.015
    strip_patch = patches.FancyBboxPatch(
        (0.02, y0), 0.96, 0.105, boxstyle="round,pad=0.0,rounding_size=0.02",
        transform=ax.transAxes, facecolor=bar_fill, edgecolor=ink,
        linewidth=_active_stroke_weights(preset).overlay, zorder=19.4,
    )
    strip_patch.set_sketch_params(0.0, 0.0, 0.0)
    ax.add_patch(strip_patch)
    return ax.text(
        0.05, y0 + 0.0525, text, transform=ax.transAxes, ha="left",
        va="center", fontsize=fontsize, zorder=19.6,
        color=theme.ensure_wcag_color(ink, bar_fill, min_ratio=4.5),
    )


def _draw_panel_number_badge(
    ax: maxes.Axes, label: int | str, *, preset: str | theme.ThemePreset,
    y_top: float = 0.955
) -> None:
    """Draws an un-sketched corner panel-number badge."""
    _, ink, surface = _resolve_bg_and_ink(ax, preset=preset)
    txt = ax.text(
        0.035, y_top, str(label), transform=ax.transAxes, ha="left", va="top",
        fontsize=8.6, zorder=19.7,
        color=theme.ensure_wcag_color(ink, surface, min_ratio=4.5),
        bbox={
            "boxstyle": "round,pad=0.22,rounding_size=0.14",
            "facecolor": surface, "edgecolor": ink,
            "linewidth": _active_stroke_weights(preset).guide,
        },
    )
    patch = txt.get_bbox_patch()
    if patch is not None:
        patch.set_sketch_params(0.0, 0.0, 0.0)


@dataclasses.dataclass
class ComicStrip:
    """Multi-panel comic layout with variable panel widths & stick figures."""

    panels: tuple[ComicPanel, ...]
    figure: figure.Figure
    axes: tuple[maxes.Axes, ...]
    preset: str | theme.ThemePreset = "classic"
    col_ratios: tuple[float, ...] | None = None
    row_ratios: tuple[float, ...] | None = None

    def panel(self, index: int) -> maxes.Axes:
        """Returns Matplotlib ``Axes`` for comic panel ``index``."""
        if not 0 <= index < len(self.axes):
            raise exceptions.StyleError(
                f"Panel index {index} out of range [0, {len(self.axes)})."
            )
        return self.axes[index]

    def set_panel_framed(self, index: int, framed: bool = True) -> None:
        """Toggles outer panel spines for frameless beat/punchline panels."""
        ax = self.panel(index)
        p_obj = theme.get_preset(self.preset)
        sw = theme.stroke_weights(p_obj)
        for spine in ax.spines.values():
            spine.set_visible(bool(framed))
            if framed:
                spine.set_linewidth(sw.frame)
                spine.set_color(p_obj.ink_color)

    def add_narration(
        self, index: int, text: str, *, position: str = "top",
        fontsize: float = 9.0
    ) -> mtext.Text:
        """Draws a narrator caption strip inside panel ``index``."""
        with theme.xkcd_style(preset=self.preset):
            return _draw_panel_narration_bar(
                self.panel(index), text, preset=self.preset, position=position,
                fontsize=fontsize,
            )

    def add_speech_bubble(
        self, index: int, text: str, xy: tuple[float, float] = (0.66, 0.80),
        tail_xy: tuple[float, float] | None = (0.50, 0.54), *,
        kind: str = "line", fontsize: float = 9.5
    ) -> None:
        """Draws a Pillar 6 line-leader, speech, or thought bubble."""
        with theme.xkcd_style(preset=self.preset):
            draw_speech_bubble(
                self.panel(index), text, xy=xy, tail_xy=tail_xy, kind=kind,
                fontsize=fontsize, preset=self.preset,
            )

    def add_stick_scientist(
        self, index: int, xy: tuple[float, float] = (0.20, 0.12),
        character: str = "cueball", size: float = 0.28, **kwargs: Any
    ) -> Any:
        """Draws an isotropic 7-joint stick scientist onto panel ``index``."""
        kw = {"pose": "point", "preset": self.preset, **kwargs}
        with theme.xkcd_style(preset=self.preset):
            return draw_stick_scientist(
                self.panel(index), xy=xy, character=character, size=size, **kw
            )

    def save(self, path: str | pathlib.Path, dpi: int = 200) -> pathlib.Path:
        """Exports the complete comic strip to PNG, SVG, or PDF."""
        return export.save_figure(self.figure, path, dpi=dpi)


def _validate_ratios(
    ratios: Sequence[float] | None, expected_len: int, label: str
) -> tuple[float, ...] | None:
    """Validates positive ``col_ratios`` or ``row_ratios`` sequences."""
    if ratios is None:
        return None
    vals = tuple(float(v) for v in ratios)
    if len(vals) != expected_len:
        raise exceptions.StyleError(
            f"{label} length ({len(vals)}) must match {expected_len}."
        )
    if any(v <= 0.0 or not math.isfinite(v) for v in vals):
        raise exceptions.StyleError(f"{label} entries must all be positive.")
    return vals


def _configure_strip_panel(
    ax: maxes.Axes, spec: ComicPanel, idx: int, *, is_framed: bool,
    number_panels: bool, narration_override: str | None,
    preset_obj: theme.ThemePreset, sw: theme.StrokeHierarchy
) -> None:
    """Applies spines, titles, captions, narration, and numbering to panel."""
    theme.prepare_figure_canvas(ax, preset=preset_obj)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(is_framed)
        if is_framed:
            spine.set_linewidth(sw.frame)
            spine.set_color(preset_obj.ink_color)
    if not is_framed:
        ax.set_facecolor(preset_obj.figure_facecolor)
    if spec.title:
        ax.set_title(
            spec.title, fontsize=11.0, color=preset_obj.ink_color, pad=7.0
        )
    if spec.caption:
        ax.text(
            0.5, -0.06, spec.caption, transform=ax.transAxes, ha="center",
            va="top", fontsize=9.2, color=preset_obj.ink_color,
        )
    nar_txt = (
        spec.narration if spec.narration is not None else narration_override
    )
    if nar_txt:
        _draw_panel_narration_bar(ax, nar_txt, preset=preset_obj)
    num_lbl = (
        spec.panel_number
        if spec.panel_number is not None
        else (idx + 1 if number_panels else None)
    )
    if num_lbl is not None:
        _draw_panel_number_badge(
            ax, num_lbl, preset=preset_obj,
            y_top=0.845 if nar_txt else 0.955,
        )
    if spec.speech:
        draw_speech_bubble(
            ax, spec.speech, xy=spec.speech_xy, tail_xy=spec.tail_xy,
            kind=spec.bubble_kind, preset=preset_obj,
        )


def plot_comic_strip(
    panels: int | Sequence[ComicPanel | str], *, ncols: int | None = None,
    panel_size: tuple[float, float] = (4.1, 3.9),
    col_ratios: Sequence[float] | None = None,
    row_ratios: Sequence[float] | None = None,
    frameless_panels: Sequence[int] | None = None, number_panels: bool = False,
    narration_bars: Sequence[str | None] | None = None,
    preset: str | theme.ThemePreset = "classic", title: str | None = None
) -> ComicStrip:
    """Creates an xkcd-style multi-panel narrative comic strip figure."""
    if isinstance(panels, int):
        if panels < 1:
            raise exceptions.StyleError("ComicStrip requires at least 1 panel.")
        spec_list = [ComicPanel() for _ in range(panels)]
    else:
        spec_list = [
            ComicPanel(title=item) if isinstance(item, str) else item
            for item in panels
        ]
    if not spec_list:
        raise exceptions.StyleError("ComicStrip requires at least 1 panel.")

    n_tot = len(spec_list)
    cols = (
        len(col_ratios) if (ncols is None and col_ratios is not None)
        else (min(3, n_tot) if ncols is None else max(1, int(ncols)))
    )
    rows = int(math.ceil(n_tot / cols))
    c_ratios = _validate_ratios(col_ratios, cols, "col_ratios")
    r_ratios = _validate_ratios(row_ratios, rows, "row_ratios")
    frameless_set = {int(i) for i in (frameless_panels or ())}
    preset_obj = theme.get_preset(preset)
    sw = theme.stroke_weights(preset_obj)
    gs_kw: dict[str, Any] = {}
    if c_ratios is not None:
        gs_kw["width_ratios"] = list(c_ratios)
    if r_ratios is not None:
        gs_kw["height_ratios"] = list(r_ratios)

    with theme.xkcd_style(preset=preset):
        fig, grid_axes = plt.subplots(
            rows, cols, figsize=(cols * panel_size[0], rows * panel_size[1]),
            squeeze=False, gridspec_kw=gs_kw or None,
        )
        fig.patch.set_facecolor(preset_obj.figure_facecolor)
        fig.patch.set_edgecolor(preset_obj.figure_facecolor)
        fig.patch.set_sketch_params(0.0, 0.0, 0.0)
        fig.subplots_adjust(
            left=0.04, right=0.96, bottom=0.08, wspace=0.14, hspace=0.22,
            top=(0.81 if rows == 1 else 0.86) if title else 0.92,
        )
        used_axes: list[maxes.Axes] = []
        for idx, ax in enumerate(list(grid_axes.ravel())):
            if idx >= n_tot:
                ax.set_visible(False)
                continue
            nar_ov = (
                narration_bars[idx]
                if (narration_bars is not None and idx < len(narration_bars))
                else None
            )
            is_fr = bool(spec_list[idx].framed) and idx not in frameless_set
            _configure_strip_panel(
                ax, spec_list[idx], idx, is_framed=is_fr,
                number_panels=number_panels, narration_override=nar_ov,
                preset_obj=preset_obj, sw=sw,
            )
            used_axes.append(ax)
        if title:
            fig.suptitle(title, fontsize=14.0, color=preset_obj.ink_color)

    return ComicStrip(
        panels=tuple(spec_list), figure=fig, axes=tuple(used_axes),
        preset=preset, col_ratios=c_ratios, row_ratios=r_ratios,
    )
