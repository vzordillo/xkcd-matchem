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
import inspect
import math
import pathlib
import sys
from typing import Any
from typing import cast

from matplotlib import axes as maxes
from matplotlib import colors as mcolors
from matplotlib import figure
from matplotlib import patches
from matplotlib import pyplot as plt
from matplotlib import transforms as mtransforms
import matplotlib.text as mtext

from xkcd_matchem.core import exceptions
from xkcd_matchem.layout import export
from xkcd_matchem.render import character_rig as _default_character_rig
from xkcd_matchem.render import primitives
from xkcd_matchem.style import palettes
from xkcd_matchem.style import theme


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
        primary=round(base, 2),
        frame=round(max(base, base * 1.06), 2),
        overlay=round(max(1.05, base * 0.70), 2),
        guide=round(max(0.75, base * 0.52), 2),
        leader=round(max(0.90, base * 0.60), 2),
    )


def _resolve_bg_and_ink(
    ax: maxes.Axes,
    preset: str | theme.ThemePreset | None = None,
    color: str | None = None,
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


class _IsotropicDotEllipse(patches.Ellipse):
    """Axes-space ellipse dynamically synced to an exact pixel circle."""

    def __init__(
        self,
        ax: maxes.Axes,
        calc_circle_px: Callable[[], tuple[float, float, float]],
        **kwargs: Any,
    ) -> None:
        self._ax_ref = ax
        self._calc_circle_px = calc_circle_px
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
    ax: maxes.Axes,
    text: str,
    xy: tuple[float, float],
    tail_xy: tuple[float, float] | None,
    *,
    bg: str,
    ink: str,
    txt_col: str,
    sw: theme.StrokeHierarchy,
    fontsize: float,
    trans: mtransforms.Transform,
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

            dot = _IsotropicDotEllipse(
                ax,
                _dot_px,
                facecolor=bg,
                edgecolor=ink,
                linewidth=sw.leader,
                zorder=19.0,
            )
            dot.set_sketch_params(0.0, 0.0, 0.0)
            ax.add_patch(dot)

    t_art = ax.text(
        float(xy[0]),
        float(xy[1]),
        text,
        transform=trans,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=txt_col,
        zorder=20.0,
        bbox={
            "boxstyle": "round,pad=0.32,rounding_size=0.40",
            "facecolor": bg,
            "edgecolor": ink,
            "linewidth": sw.overlay,
            "linestyle": "--",
        },
    )
    t_patch = t_art.get_bbox_patch()
    if t_patch is not None:
        t_patch.set_sketch_params(0.0, 0.0, 0.0)


def draw_speech_bubble(
    ax: maxes.Axes,
    text: str,
    xy: tuple[float, float] = (0.66, 0.80),
    tail_xy: tuple[float, float] | None = (0.50, 0.54),
    *,
    kind: str = "line",
    facecolor: str | None = None,
    edgecolor: str | None = None,
    fontsize: float = 9.5,
    preset: str | theme.ThemePreset | None = None,
    coords: str = "axes",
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
            float(xy[0]),
            float(xy[1]),
            text,
            transform=trans,
            ha="center",
            va="center",
            fontsize=fontsize,
            zorder=20.0,
            color=theme.ensure_wcag_color(ink, bg, min_ratio=4.5),
            bbox={
                "boxstyle": "round,pad=0.26,rounding_size=0.08",
                "facecolor": bg,
                "edgecolor": ink,
                "linewidth": sw.overlay,
            },
        )
        patch = txt_art.get_bbox_patch()
        if patch is not None:
            patch.set_sketch_params(0.0, 0.0, 0.0)
        return

    txt_col = theme.ensure_wcag_color(ink, bg, min_ratio=4.5)
    if kind_key == "thought":
        _draw_thought_callout(
            ax,
            text,
            xy,
            tail_xy,
            bg=bg,
            ink=ink,
            txt_col=txt_col,
            sw=sw,
            fontsize=fontsize,
            trans=trans,
        )
        return

    coord_spec = "data" if coords == "data" else "axes fraction"
    has_tail = tail_xy is not None and (
        math.hypot(
            float(tail_xy[0]) - float(xy[0]),
            float(tail_xy[1]) - float(xy[1]),
        )
        > 1e-4
    )
    is_line = kind_key == "line"
    arrow_cfg = (
        {
            "arrowstyle": (
                "-" if is_line else "->,head_width=0.22,head_length=0.30"
            ),
            "color": ink,
            "lw": sw.leader,
            "shrinkA": 0.5,
            "shrinkB": 1.0,
            "connectionstyle": "arc3,rad=0.08" if is_line else "arc3,rad=0.12",
        }
        if has_tail
        else None
    )
    bbox_cfg: dict[str, Any] = (
        {
            "boxstyle": "round,pad=0.14",
            "facecolor": bg,
            "edgecolor": "none",
            "alpha": 0.90,
        }
        if is_line
        else {
            "boxstyle": "round,pad=0.30,rounding_size=0.26",
            "facecolor": bg,
            "edgecolor": ink,
            "linewidth": sw.overlay,
        }
    )
    ann = ax.annotate(
        text,
        xy=xy if tail_xy is None else tail_xy,
        xytext=xy,
        xycoords=coord_spec,
        textcoords=coord_spec,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=txt_col,
        bbox=bbox_cfg,
        arrowprops=arrow_cfg,
        zorder=20.0,
    )
    for art in (ann.get_bbox_patch(), ann.arrow_patch):
        if art is not None:
            art.set_sketch_params(0.0, 0.0, 0.0)


def _extract_scientist_extra_kwargs(
    kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Extracts validated extra M4/legacy keyword arguments."""
    allowed = {
        "scale",
        "emote",
        "joints",
        "proportions",
        "accent_color",
        "rotation_deg",
        "fontsize",
        "height_pt",
        "speech_xy",
        "precise",
        "zorder",
    }
    unexpected = set(kwargs.keys()) - allowed
    if unexpected:
        bad = sorted(unexpected)[0]
        raise TypeError(
            f"draw_stick_scientist() got an unexpected keyword argument {bad!r}"
        )
    joints_raw = kwargs.get("joints")
    props_raw = kwargs.get("proportions")
    sc_v = kwargs.get("scale")
    em_v = kwargs.get("emote")
    acc_col = kwargs.get("accent_color")
    h_pt = kwargs.get("height_pt")
    sp_xy = kwargs.get("speech_xy")
    return {
        "scale": float(sc_v) if sc_v is not None else None,
        "emote": str(em_v) if em_v is not None else None,
        "joints": (
            cast(Mapping[str, Any], joints_raw)
            if isinstance(joints_raw, Mapping)
            else None
        ),
        "proportions": (
            cast(Mapping[str, float], props_raw)
            if isinstance(props_raw, Mapping)
            else None
        ),
        "accent_color": str(acc_col) if acc_col is not None else None,
        "rotation_deg": float(kwargs.get("rotation_deg", 0.0)),
        "fontsize": float(kwargs.get("fontsize", 9.5)),
        "height_pt": float(h_pt) if h_pt is not None else None,
        "speech_xy": (
            (float(sp_xy[0]), float(sp_xy[1]))
            if isinstance(sp_xy, Sequence) and len(sp_xy) == 2
            else None
        ),
        "precise": kwargs.get("precise"),
        "zorder": float(kwargs.get("zorder", 18.0)),
    }


def _delegate_to_rig_module(
    rig_mod: Any,
    ax: maxes.Axes,
    spec_kwargs: Mapping[str, Any],
    render_kwargs: Mapping[str, Any],
) -> list[Any]:
    """Delegates rendering to ``character_rig`` (or a monkeypatched stub)."""
    spec_cls = rig_mod.CharacterSpec
    render_fn = rig_mod.render_character_mpl
    if isinstance(spec_cls, type) and dataclasses.is_dataclass(spec_cls):
        spec_fields = {f.name for f in dataclasses.fields(spec_cls)}
        spec_obj = cast(Any, spec_cls)(
            **{k: v for k, v in spec_kwargs.items() if k in spec_fields}
        )
    else:
        spec_obj = spec_cls(
            **{k: v for k, v in spec_kwargs.items() if v is not None}
        )

    r_params = inspect.signature(render_fn).parameters
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in r_params.values()
    )
    filtered_r_kw = {
        k: v
        for k, v in render_kwargs.items()
        if (k in r_params or has_var_kw) and v is not None
    }
    p0, l0, t0 = len(ax.patches), len(ax.lines), len(ax.texts)
    res = render_fn(ax, spec_obj, **filtered_r_kw)
    if isinstance(res, list):
        return res
    return [*ax.patches[p0:], *ax.lines[l0:], *ax.texts[t0:]]


def draw_stick_scientist(
    ax: maxes.Axes,
    xy: tuple[float, float] = (0.20, 0.12),
    character: str = "cueball",
    size: float = 0.34,
    *,
    pose: str = "stand",
    facing: str = "right",
    flip: bool = False,
    prop: str | None = None,
    speech: str | None = None,
    speech_offset: tuple[float, float] | None = None,
    bubble_kind: str = "line",
    color: str | None = None,
    preset: str | theme.ThemePreset | None = None,
    expression: str = "neutral",
    hair: str | None = None,
    accessory: str | None = None,
    clothing: str | None = None,
    left_prop: str | None = None,
    right_prop: str | None = None,
    coords: str = "axes",
    **kwargs: Any,
) -> list[Any]:
    """Draws an isotropic 7-joint FK xkcd stick scientist onto ``ax``."""
    ext = _extract_scientist_extra_kwargs(kwargs)
    if bubble_kind.strip().lower() not in (
        "line",
        "speech",
        "thought",
        "narration",
    ):
        raise exceptions.StyleError(
            f"Unsupported bubble_kind {bubble_kind!r}. "
            "Use 'line', 'speech', 'thought', or 'narration'."
        )
    if coords.strip().lower() not in ("axes", "data"):
        raise exceptions.StyleError(
            f"Unsupported coords {coords!r}. Use 'axes' or 'data'."
        )

    rig_mod = sys.modules.get(
        "xkcd_matchem.render.character_rig", _default_character_rig
    )
    eff_size = float(size if ext["scale"] is None else ext["scale"])
    spec_kwargs: dict[str, Any] = {
        "character": character,
        "pose": pose,
        "expression": expression,
        "emote": ext["emote"],
        "facing": facing,
        "flip": flip,
        "hair": hair,
        "accessory": accessory,
        "clothing": clothing,
        "prop": prop,
        "left_prop": left_prop,
        "right_prop": right_prop,
        "joints": ext["joints"],
        "proportions": ext["proportions"],
        "accent_color": ext["accent_color"],
    }
    render_kwargs: dict[str, Any] = {
        "xy": (float(xy[0]), float(xy[1])),
        "size": eff_size,
        "height_pt": ext["height_pt"],
        "coords": coords,
        "rotation_deg": ext["rotation_deg"],
        "preset": preset,
        "color": color,
        "speech": speech,
        "speech_xy": ext["speech_xy"],
        "speech_offset": speech_offset,
        "bubble_kind": bubble_kind,
        "fontsize": ext["fontsize"],
        "zorder": ext["zorder"],
        "precise": ext["precise"],
    }
    return _delegate_to_rig_module(rig_mod, ax, spec_kwargs, render_kwargs)


def _draw_panel_narration_bar(
    ax: maxes.Axes,
    text: str,
    *,
    preset: str | theme.ThemePreset,
    position: str = "top",
    fontsize: float = 9.0,
) -> mtext.Text:
    """Draws an un-sketched narrator caption strip along top or bottom edge."""
    bg, ink, surface = _resolve_bg_and_ink(ax, preset=preset)
    bar_fill = (
        theme.blend_colors(bg, ink, 0.14)
        if theme.is_dark_background(bg)
        else theme.blend_colors(surface, "#F0E442", 0.14)
    )
    y0 = 0.875 if position.strip().lower() != "bottom" else 0.015
    strip_patch = patches.FancyBboxPatch(
        (0.02, y0),
        0.96,
        0.105,
        boxstyle="round,pad=0.0,rounding_size=0.02",
        transform=ax.transAxes,
        facecolor=bar_fill,
        edgecolor=ink,
        linewidth=_active_stroke_weights(preset).overlay,
        zorder=19.4,
    )
    strip_patch.set_sketch_params(0.0, 0.0, 0.0)
    ax.add_patch(strip_patch)
    return ax.text(
        0.05,
        y0 + 0.0525,
        text,
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=fontsize,
        zorder=19.6,
        color=theme.ensure_wcag_color(ink, bar_fill, min_ratio=4.5),
    )


def _draw_panel_number_badge(
    ax: maxes.Axes,
    label: int | str,
    *,
    preset: str | theme.ThemePreset,
    y_top: float = 0.955,
) -> None:
    """Draws an un-sketched corner panel-number badge."""
    _, ink, surface = _resolve_bg_and_ink(ax, preset=preset)
    txt = ax.text(
        0.035,
        y_top,
        str(label),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.6,
        zorder=19.7,
        color=theme.ensure_wcag_color(ink, surface, min_ratio=4.5),
        bbox={
            "boxstyle": "round,pad=0.22,rounding_size=0.14",
            "facecolor": surface,
            "edgecolor": ink,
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
        self,
        index: int,
        text: str,
        *,
        position: str = "top",
        fontsize: float = 9.0,
    ) -> mtext.Text:
        """Draws a narrator caption strip inside panel ``index``."""
        with theme.xkcd_style(preset=self.preset):
            return _draw_panel_narration_bar(
                self.panel(index),
                text,
                preset=self.preset,
                position=position,
                fontsize=fontsize,
            )

    def add_speech_bubble(
        self,
        index: int,
        text: str,
        xy: tuple[float, float] = (0.66, 0.80),
        tail_xy: tuple[float, float] | None = (0.50, 0.54),
        *,
        kind: str = "line",
        fontsize: float = 9.5,
    ) -> None:
        """Draws a Pillar 6 line-leader, speech, or thought bubble."""
        with theme.xkcd_style(preset=self.preset):
            draw_speech_bubble(
                self.panel(index),
                text,
                xy=xy,
                tail_xy=tail_xy,
                kind=kind,
                fontsize=fontsize,
                preset=self.preset,
            )

    def add_stick_scientist(
        self,
        index: int,
        xy: tuple[float, float] = (0.20, 0.12),
        character: str = "cueball",
        size: float = 0.28,
        **kwargs: Any,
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
    ax: maxes.Axes,
    spec: ComicPanel,
    idx: int,
    *,
    is_framed: bool,
    number_panels: bool,
    narration_override: str | None,
    preset_obj: theme.ThemePreset,
    sw: theme.StrokeHierarchy,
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
            0.5,
            -0.06,
            spec.caption,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9.2,
            color=preset_obj.ink_color,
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
            ax,
            num_lbl,
            preset=preset_obj,
            y_top=0.845 if nar_txt else 0.955,
        )
    if spec.speech:
        draw_speech_bubble(
            ax,
            spec.speech,
            xy=spec.speech_xy,
            tail_xy=spec.tail_xy,
            kind=spec.bubble_kind,
            preset=preset_obj,
        )


def plot_comic_strip(
    panels: int | Sequence[ComicPanel | str],
    *,
    ncols: int | None = None,
    panel_size: tuple[float, float] = (4.1, 3.9),
    col_ratios: Sequence[float] | None = None,
    row_ratios: Sequence[float] | None = None,
    frameless_panels: Sequence[int] | None = None,
    number_panels: bool = False,
    narration_bars: Sequence[str | None] | None = None,
    preset: str | theme.ThemePreset = "classic",
    title: str | None = None,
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
        len(col_ratios)
        if (ncols is None and col_ratios is not None)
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
            rows,
            cols,
            figsize=(cols * panel_size[0], rows * panel_size[1]),
            squeeze=False,
            gridspec_kw=gs_kw or None,
        )
        fig.patch.set_facecolor(preset_obj.figure_facecolor)
        fig.patch.set_edgecolor(preset_obj.figure_facecolor)
        fig.patch.set_sketch_params(0.0, 0.0, 0.0)
        fig.subplots_adjust(
            left=0.04,
            right=0.96,
            bottom=0.08,
            wspace=0.14,
            hspace=0.22,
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
                ax,
                spec_list[idx],
                idx,
                is_framed=is_fr,
                number_panels=number_panels,
                narration_override=nar_ov,
                preset_obj=preset_obj,
                sw=sw,
            )
            used_axes.append(ax)
        if title:
            fig.suptitle(title, fontsize=14.0, color=preset_obj.ink_color)

    return ComicStrip(
        panels=tuple(spec_list),
        figure=fig,
        axes=tuple(used_axes),
        preset=preset,
        col_ratios=c_ratios,
        row_ratios=r_ratios,
    )
