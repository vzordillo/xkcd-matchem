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
"""Vertical scientific explainers, multi-character storyboards & backdrops."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import math
import re
from typing import Any

from matplotlib import axes as maxes
from matplotlib import colors as mcolors
from matplotlib import figure
from matplotlib import patches
from matplotlib import pyplot as plt
import numpy as np

from xkcd_matchem.core import exceptions
from xkcd_matchem.core import geometry
from xkcd_matchem.core import spectroscopy as spec_core
from xkcd_matchem.core import structure
from xkcd_matchem.io import loader
from xkcd_matchem.layout import comic
from xkcd_matchem.layout import scroll
from xkcd_matchem.plots import reactions as rxn_plots
from xkcd_matchem.plots import spectroscopy as spec_plots
from xkcd_matchem.render import _structure3d_draw as s3d
from xkcd_matchem.render import _structure3d_geometry as s3g
from xkcd_matchem.render import structure2d
from xkcd_matchem.render import structure3d
from xkcd_matchem.style import layout as style_layout
from xkcd_matchem.style import palettes
from xkcd_matchem.style import theme


SCENE_BACKDROP_KINDS: tuple[str, ...] = (
    "clean",
    "lab_bench",
    "whiteboard_room",
    "hpc_cluster",
    "lecture_hall",
)

_STEP_BADGE_COLORS: tuple[str, ...] = (
    "#56B4E9",
    "#009E73",
    "#E69F00",
    "#CC79A7",
    "#0072B2",
    "#F0E442",
)


@dataclasses.dataclass(frozen=True)
class ExplainerStep:
    """Declarative step specification for ``create_vertical_explainer``.

    Attributes:
      title: Step heading displayed beside the reading-order badge.
      body: Explanatory narrative paragraph or bulleted sequence of lines.
      equation: Optional ``$...$`` mathematical formula highlighted in a pill.
      characters: Sequence of character dialogue specs rendered via
        ``draw_stick_scientist`` (defaulting to Pillar 6 ``"line"`` leaders).
      atoms: Optional ``AtomsData`` or bundled sample identifier/path.
      plot_callback: Optional ``callable(ax)`` populating a 2D scientific plot.
      badge: Optional custom pill tag (e.g. ``"Theory"``, ``"DFT"``).
      backdrop: Optional vector backdrop kind (``"clean"``, ``"lab_bench"``,
        ``"whiteboard_room"``, ``"hpc_cluster"``, ``"lecture_hall"``).
    """

    title: str
    body: str | Sequence[str] = ""
    equation: str | None = None
    characters: Sequence[Mapping[str, Any]] = ()
    atoms: Any | None = None
    plot_callback: Callable[[maxes.Axes], Any] | None = None
    badge: str | None = None
    backdrop: str | None = None


def _normalize_equation_str(raw: str) -> str:
    r"""Ensures math strings wrap in ``$...$`` and map ``\le``/``\ge``."""
    clean = raw.strip()
    if not clean:
        return ""
    if "$" not in clean:
        clean = f"${clean}$"
    clean = re.sub(r"\\le(?![a-zA-Z])", r"\\leq", clean)
    return re.sub(r"\\ge(?![a-zA-Z])", r"\\geq", clean)


def _coerce_atoms(item: Any) -> structure.AtomsData:
    """Coerces an ``AtomsData``, path, or bundled sample name cleanly."""
    if isinstance(item, structure.AtomsData):
        return item
    loaded = loader.load(item)
    if not isinstance(loaded, structure.AtomsData):
        raise exceptions.StyleError(
            f"Storytelling structure {item!r} did not resolve to AtomsData."
        )
    return loaded


def _coerce_explainer_step(
    entry: ExplainerStep | Mapping[str, Any],
) -> tuple[ExplainerStep, bool]:
    """Normalizes ``entry`` into ``(ExplainerStep, use_scroll_flag)``."""
    if isinstance(entry, ExplainerStep):
        return entry, False
    if not isinstance(entry, Mapping):
        raise exceptions.StyleError(
            f"Explainer step must be ExplainerStep or dict, got {type(entry)}."
        )
    body_val = entry.get("body", entry.get("text", entry.get("items", "")))
    chars_raw = entry.get("characters", ())
    if not chars_raw and "character" in entry:
        chars_raw = [
            {
                "character": entry["character"],
                "pose": entry.get("pose", "point"),
                "speech": entry.get("speech"),
                "prop": entry.get("prop"),
                "bubble_kind": entry.get("bubble_kind", "line"),
            }
        ]
    step = ExplainerStep(
        title=str(entry.get("title", "Step")),
        body=body_val,
        equation=(
            str(entry["equation"])
            if entry.get("equation") is not None
            else None
        ),
        characters=tuple(chars_raw),
        atoms=entry.get("atoms", entry.get("structure")),
        plot_callback=entry.get("plot_callback"),
        badge=(
            str(entry["badge"]) if entry.get("badge") is not None else None
        ),
        backdrop=(
            str(entry["backdrop"])
            if entry.get("backdrop") is not None
            else None
        ),
    )
    return step, bool(entry.get("scroll_card", False))


def _resolve_backdrop_style(
    ax: maxes.Axes,
    preset: str | theme.ThemePreset | None,
) -> tuple[str, str, str, float]:
    """Resolves ``(bg_hex, guide_hex, fill_hex, guide_lw)`` for backdrops."""
    if preset is not None:
        p_obj = theme.get_preset(preset)
        bg = mcolors.to_hex(p_obj.axes_facecolor)
        guide_col = theme.guide_color(p_obj)
        lw = theme.stroke_weights(p_obj).guide
    else:
        try:
            bg = mcolors.to_hex(ax.get_facecolor())
        except ValueError:
            bg = palettes.PAPER
        guide_col = theme.theme_muted_guide(bg)
        base = max(0.8, float(plt.rcParams.get("lines.linewidth", 1.8)))
        lw = round(max(0.75, base * 0.52), 2)
    fill_col = theme.blend_colors(
        bg, guide_col, 0.14 if theme.is_dark_background(bg) else 0.12
    )
    return bg, guide_col, fill_col, lw


def _add_backdrop_line(
    ax: maxes.Axes,
    xs: Sequence[float],
    ys: Sequence[float],
    color: str,
    lw: float,
    *,
    alpha: float = 0.42,
    linestyle: str = "-",
    zorder: float = 0.7,
) -> Any:
    """Adds a muted ``sw.guide`` axes-fraction line to a scene backdrop."""
    (ln,) = ax.plot(
        xs,
        ys,
        transform=ax.transAxes,
        color=color,
        linewidth=lw,
        alpha=alpha,
        linestyle=linestyle,
        clip_on=True,
        zorder=zorder,
    )
    return ln


def _add_backdrop_rect(
    ax: maxes.Axes,
    rect: tuple[float, float, float, float],
    fill: str,
    edge: str,
    lw: float,
    *,
    alpha: float = 0.30,
    zorder: float = 0.6,
) -> patches.Rectangle:
    """Adds a muted axes-fraction rectangle silhouette to a scene backdrop."""
    patch = patches.Rectangle(
        (rect[0], rect[1]),
        rect[2],
        rect[3],
        transform=ax.transAxes,
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
        alpha=alpha,
        clip_on=True,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _draw_lab_bench_backdrop(
    ax: maxes.Axes,
    fill: str,
    guide: str,
    lw: float,
) -> list[Any]:
    """Draws muted laboratory bench, reagent shelf & glassware silhouettes."""
    artists: list[Any] = []
    # Benchtop counter & under-bench cabinet dividers
    artists.append(
        _add_backdrop_rect(ax, (0.03, 0.04, 0.94, 0.17), fill, guide, lw)
    )
    artists.append(
        _add_backdrop_line(
            ax, [0.02, 0.98], [0.21, 0.21], guide, lw, alpha=0.52
        )
    )
    for x_div in (0.34, 0.66):
        artists.append(
            _add_backdrop_line(
                ax, [x_div, x_div], [0.04, 0.21], guide, lw, alpha=0.32
            )
        )
    # Upper reagent shelf
    artists.append(
        _add_backdrop_line(
            ax, [0.08, 0.92], [0.68, 0.68], guide, lw, alpha=0.48
        )
    )
    # Erlenmeyer flask silhouette on shelf
    flask_pts = np.array(
        [
            [0.16, 0.68],
            [0.24, 0.68],
            [0.212, 0.77],
            [0.212, 0.82],
            [0.188, 0.82],
            [0.188, 0.77],
        ]
    )
    flask_poly = patches.Polygon(
        flask_pts,
        closed=True,
        transform=ax.transAxes,
        facecolor=fill,
        edgecolor=guide,
        linewidth=lw,
        alpha=0.34,
        zorder=0.65,
    )
    ax.add_patch(flask_poly)
    artists.append(flask_poly)
    # Beaker & reagent bottle silhouettes on shelf
    artists.append(
        _add_backdrop_rect(ax, (0.29, 0.68, 0.065, 0.11), fill, guide, lw)
    )
    artists.append(
        _add_backdrop_rect(ax, (0.74, 0.68, 0.075, 0.13), fill, guide, lw)
    )
    artists.append(
        _add_backdrop_rect(ax, (0.76, 0.81, 0.035, 0.03), fill, guide, lw)
    )
    # Subtle fume-hood sash frame
    artists.append(
        _add_backdrop_line(
            ax,
            [0.05, 0.05, 0.95, 0.95],
            [0.21, 0.91, 0.91, 0.21],
            guide,
            lw,
            alpha=0.25,
            linestyle="--",
        )
    )
    return artists


def _draw_whiteboard_backdrop(
    ax: maxes.Axes,
    fill: str,
    guide: str,
    lw: float,
) -> list[Any]:
    """Draws muted seminar room dado rail & framed equation whiteboard."""
    artists: list[Any] = [
        _add_backdrop_line(
            ax, [0.02, 0.98], [0.16, 0.16], guide, lw, alpha=0.35
        ),
        _add_backdrop_rect(ax, (0.14, 0.34, 0.72, 0.50), fill, guide, lw),
        _add_backdrop_rect(
            ax, (0.22, 0.315, 0.56, 0.025), fill, guide, lw, alpha=0.40
        ),
    ]
    # Faint reaction-barrier sketch & schematic lines on the whiteboard
    xs = np.linspace(0.22, 0.52, 24)
    ys = 0.48 + 0.16 * np.exp(-(((xs - 0.37) / 0.065) ** 2))
    artists.append(
        _add_backdrop_line(ax, xs.tolist(), ys.tolist(), guide, lw, alpha=0.34)
    )
    for y_eq in (0.71, 0.63, 0.55):
        artists.append(
            _add_backdrop_line(
                ax, [0.58, 0.79], [y_eq, y_eq], guide, lw, alpha=0.30
            )
        )
    return artists


def _draw_hpc_cluster_backdrop(
    ax: maxes.Axes,
    fill: str,
    guide: str,
    lw: float,
) -> list[Any]:
    """Draws muted data-center floor, 3 server racks & blade slot guides."""
    artists: list[Any] = [
        _add_backdrop_line(
            ax, [0.02, 0.98], [0.14, 0.14], guide, lw, alpha=0.40
        ),
        _add_backdrop_line(
            ax,
            [0.06, 0.94],
            [0.88, 0.88],
            guide,
            lw,
            alpha=0.30,
            linestyle="--",
        ),
    ]
    for x0 in (0.11, 0.39, 0.67):
        artists.append(
            _add_backdrop_rect(ax, (x0, 0.14, 0.22, 0.70), fill, guide, lw)
        )
        for slot_y in (0.26, 0.38, 0.50, 0.62, 0.74):
            artists.append(
                _add_backdrop_line(
                    ax,
                    [x0 + 0.025, x0 + 0.195],
                    [slot_y, slot_y],
                    guide,
                    lw,
                    alpha=0.30,
                )
            )
            led = patches.Circle(
                (x0 + 0.175, slot_y + 0.035),
                radius=0.008,
                transform=ax.transAxes,
                facecolor=guide,
                edgecolor="none",
                linewidth=0.0,
                alpha=0.36,
                zorder=0.75,
            )
            ax.add_patch(led)
            artists.append(led)
    return artists


def _draw_lecture_hall_backdrop(
    ax: maxes.Axes,
    fill: str,
    guide: str,
    lw: float,
) -> list[Any]:
    """Draws muted lecture podium, drop-down projection screen & desk rail."""
    artists: list[Any] = [
        _add_backdrop_line(
            ax, [0.02, 0.98], [0.15, 0.15], guide, lw, alpha=0.38
        ),
        _add_backdrop_rect(
            ax, (0.14, 0.84, 0.72, 0.035), fill, guide, lw, alpha=0.42
        ),
        _add_backdrop_rect(ax, (0.16, 0.34, 0.68, 0.50), fill, guide, lw),
        # Lectern silhouette & tiered front audience desk rail
        _add_backdrop_rect(
            ax, (0.84, 0.15, 0.09, 0.24), fill, guide, lw, alpha=0.28
        ),
        _add_backdrop_line(
            ax, [0.08, 0.76], [0.06, 0.06], guide, lw, alpha=0.26
        ),
    ]
    xs = np.linspace(0.23, 0.77, 28)
    ys = 0.45 + 0.22 * np.sin((xs - 0.23) * math.pi / 0.54) ** 2
    artists.append(
        _add_backdrop_line(ax, xs.tolist(), ys.tolist(), guide, lw, alpha=0.30)
    )
    return artists


def draw_scene_backdrop(
    ax: maxes.Axes,
    kind: str = "lab_bench",
    *,
    preset: str | theme.ThemePreset | None = None,
) -> list[Any]:
    """Draws a muted ``sw.guide`` vector scientific backdrop onto ``ax``.

    Obeys the 4-tier ``StrokeHierarchy`` by rendering background architecture
    with ``sw.guide`` strokes and low-opacity surface fills at ``zorder < 1.2``
    so foreground characters, structures, and data curves remain crisp.

    Args:
      ax: Target Matplotlib ``Axes``.
      kind: Scene identifier: ``"clean"``, ``"lab_bench"``,
        ``"whiteboard_room"``, ``"hpc_cluster"``, or ``"lecture_hall"``.
      preset: Optional theme preset overriding active ``rcParams``.

    Returns:
      List of background Matplotlib artists added to ``ax``.

    Raises:
      StyleError: If ``kind`` is not a recognized scene backdrop.
    """
    key = (kind or "clean").strip().lower()
    if key in ("", "none", "clean"):
        return []
    if key not in SCENE_BACKDROP_KINDS:
        avail = ", ".join(SCENE_BACKDROP_KINDS)
        raise exceptions.StyleError(
            f"Unsupported scene backdrop {kind!r}. Available: {avail}."
        )
    _, guide, fill, lw = _resolve_backdrop_style(ax, preset)
    dispatch = {
        "lab_bench": _draw_lab_bench_backdrop,
        "whiteboard_room": _draw_whiteboard_backdrop,
        "hpc_cluster": _draw_hpc_cluster_backdrop,
        "lecture_hall": _draw_lecture_hall_backdrop,
    }
    return dispatch[key](ax, fill, guide, lw)


def _default_dialogue_layout(
    n_chars: int,
    idx: int,
    *,
    y_ceiling: float = 0.88,
) -> tuple[tuple[float, float], str, float, tuple[float, float]]:
    """Computes default ``(xy, facing, size, speech_xy)`` for a speaker."""
    if n_chars <= 1:
        return (0.44, 0.07), "right", 0.36, (0.56, min(y_ceiling - 0.07, 0.78))
    x_pos = 0.22 + (0.56 * idx) / float(n_chars - 1)
    facing = "right" if idx < (n_chars / 2.0) else "left"
    size = max(0.22, min(0.32, 0.64 / float(n_chars)))
    tier_y = (
        y_ceiling - 0.07
        if idx % 2 == 0
        else max(0.46, y_ceiling - 0.21)
    )
    sp_x = min(0.84, max(0.16, x_pos + (0.07 if facing == "right" else -0.07)))
    return (x_pos, 0.06), facing, size, (sp_x, tier_y)


def _render_panel_characters(
    ax: maxes.Axes,
    characters: Sequence[Mapping[str, Any]],
    *,
    preset: str | theme.ThemePreset,
    y_ceiling: float = 0.88,
) -> None:
    """Renders 1..N conversing stick scientists with anti-colliding speech."""
    if not characters:
        return
    n_chars = len(characters)
    wrap_budget = 20 if n_chars == 1 else max(13, 24 // n_chars)
    p_obj = theme.get_preset(preset)

    for idx, raw_spec in enumerate(characters):
        def_xy, def_face, def_sz, def_spxy = _default_dialogue_layout(
            n_chars, idx, y_ceiling=y_ceiling
        )
        xy_raw = raw_spec.get("xy", def_xy)
        xy = (float(xy_raw[0]), float(xy_raw[1]))
        size = float(raw_spec.get("size", raw_spec.get("scale", def_sz)))
        raw_sp = raw_spec.get("speech")
        sp_txt: str | None = None
        if raw_sp:
            s_str = str(raw_sp).strip()
            sp_txt = (
                "\n".join(scroll.wrap_scroll_text(s_str, wrap_budget))
                if "\n" not in s_str
                else scroll.normalize_mathtext_macros(s_str)
            )

        extra_kw: dict[str, Any] = {}
        if "speech_xy" in raw_spec and raw_spec["speech_xy"] is not None:
            sxy = raw_spec["speech_xy"]
            extra_kw["speech_xy"] = (float(sxy[0]), float(sxy[1]))
        elif "speech_offset" not in raw_spec and n_chars >= 2 and sp_txt:
            extra_kw["speech_xy"] = def_spxy
        for opt_k in ("emote", "joints", "rotation_deg", "fontsize"):
            if opt_k in raw_spec and raw_spec[opt_k] is not None:
                extra_kw[opt_k] = raw_spec[opt_k]

        sp_off_raw = raw_spec.get("speech_offset")
        sp_off = (
            (float(sp_off_raw[0]), float(sp_off_raw[1]))
            if isinstance(sp_off_raw, Sequence) and len(sp_off_raw) == 2
            else None
        )
        comic.draw_stick_scientist(
            ax,
            xy=xy,
            character=str(raw_spec.get("character", "cueball")),
            size=size,
            pose=str(raw_spec.get("pose", "point" if idx == 0 else "stand")),
            facing=str(raw_spec.get("facing", def_face)),
            flip=bool(raw_spec.get("flip", False)),
            prop=raw_spec.get("prop"),
            left_prop=raw_spec.get("left_prop"),
            right_prop=raw_spec.get("right_prop"),
            hair=raw_spec.get("hair"),
            accessory=raw_spec.get("accessory"),
            clothing=raw_spec.get("clothing"),
            expression=str(raw_spec.get("expression", "neutral")),
            speech=sp_txt,
            speech_offset=sp_off,
            bubble_kind=str(raw_spec.get("bubble_kind", "line")),
            color=p_obj.ink_color,
            preset=p_obj,
            coords=str(raw_spec.get("coords", "axes")),
            **extra_kw,
        )

    if n_chars >= 2:
        style_layout.avoid_text_overlaps(
            ax, max_iter=35, pad_px=3.0, clamp_to_axes=True
        )


def _draw_step_badge(
    overlay: maxes.Axes,
    x_mm: float,
    y_mm: float,
    text: str,
    fill_color: str,
    ink_color: str,
    sw: theme.StrokeHierarchy,
) -> float:
    """Draws an un-sketched high-contrast step badge, returning width in mm."""
    txt_col = theme.best_contrast_text(fill_color)
    art = overlay.text(
        x_mm,
        y_mm,
        text,
        fontsize=9.2,
        color=txt_col,
        va="center",
        ha="left",
        bbox={
            "boxstyle": "round,pad=0.32,rounding_size=0.35",
            "facecolor": fill_color,
            "edgecolor": ink_color,
            "linewidth": sw.overlay,
        },
        zorder=8.0,
    )
    bp = art.get_bbox_patch()
    if bp is not None:
        bp.set_sketch_params(0.0, 0.0, 0.0)
    return max(16.0, 2.35 * len(text) + 7.5)


def _render_step_narrative_axes(
    ax: maxes.Axes,
    body: str | Sequence[str],
    equation: str | None,
    *,
    width_mm: float,
    card_bg: str,
    preset_obj: theme.ThemePreset,
    sw: theme.StrokeHierarchy,
) -> None:
    """Renders auto-wrapped narrative lines and optional ``$...$`` equation."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_axis_off()
    ax.set_facecolor(card_bg)
    ax.patch.set_sketch_params(0.0, 0.0, 0.0)

    ink = theme.ensure_wcag_color(preset_obj.ink_color, card_bg, min_ratio=4.5)
    body_fs = 10.2
    budget = scroll.compute_scroll_max_chars(
        width_mm, fontsize=body_fs, x_text=0.04, right_margin=0.04
    )
    if isinstance(body, str):
        raw_items = [s for s in body.splitlines() if s.strip()]
        is_list = False
    else:
        raw_items = [str(s).strip() for s in body if str(s).strip()]
        is_list = len(raw_items) > 1

    wrapped_rows: list[str] = []
    for item in raw_items:
        prefix = "\u2022 " if is_list else ""
        lines = scroll.wrap_scroll_text(f"{prefix}{item}", budget)
        wrapped_rows.extend(lines)

    has_eq = bool(equation and equation.strip())
    y_floor = 0.34 if has_eq else 0.08
    if wrapped_rows:
        n_r = len(wrapped_rows)
        step_y = min(0.145, (0.90 - y_floor) / float(max(n_r, 1)))
        for r_i, line_txt in enumerate(wrapped_rows):
            y_pos = 0.90 - r_i * step_y
            if y_pos < y_floor - 0.03:
                break
            ax.text(
                0.03,
                y_pos,
                line_txt,
                fontsize=body_fs,
                color=ink,
                ha="left",
                va="top",
                zorder=5.0,
            )

    if has_eq and equation is not None:
        eq_str = _normalize_equation_str(equation)
        eq_fill = (
            theme.blend_colors(card_bg, preset_obj.ink_color, 0.11)
            if theme.is_dark_background(card_bg)
            else theme.blend_colors(card_bg, "#56B4E9", 0.12)
        )
        eq_ink = theme.ensure_wcag_color(
            preset_obj.ink_color, eq_fill, min_ratio=4.5
        )
        eq_art = ax.text(
            0.50,
            0.15,
            eq_str,
            fontsize=11.0,
            color=eq_ink,
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.34,rounding_size=0.22",
                "facecolor": eq_fill,
                "edgecolor": ink,
                "linewidth": sw.guide,
            },
            zorder=6.0,
        )
        eq_bp = eq_art.get_bbox_patch()
        if eq_bp is not None:
            eq_bp.set_sketch_params(0.0, 0.0, 0.0)


def _mm_rect_to_fig(
    rect_mm: tuple[float, float, float, float],
    board_dims: tuple[float, float],
) -> tuple[float, float, float, float]:
    """Converts top-down ``(x, y, w, h)`` mm into Matplotlib figure fraction."""
    x_mm, y_mm, w_mm, h_mm = rect_mm
    bw, bh = board_dims
    return (
        x_mm / bw,
        (bh - (y_mm + h_mm)) / bh,
        max(0.02, w_mm / bw),
        max(0.02, h_mm / bh),
    )


def _render_step_visual_zone(
    fig: figure.Figure,
    step: ExplainerStep,
    rect_mm: tuple[float, float, float, float],
    board_dims: tuple[float, float],
    card_bg: str,
    preset_obj: theme.ThemePreset,
) -> None:
    """Renders backdrop, 3D/2D structure, 2D plot, & dialogue in one step."""
    vx, vy, vw, vh = rect_mm
    has_data = (step.atoms is not None) or (step.plot_callback is not None)
    has_chars = bool(step.characters)

    if has_data and has_chars:
        data_w = 0.54 * vw
        char_w = vw - data_w - 3.0
        data_rect = (vx, vy, data_w, vh)
        char_rect = (vx + data_w + 3.0, vy, char_w, vh)
    else:
        data_rect = rect_mm
        char_rect = rect_mm

    if has_data:
        if step.atoms is not None and step.plot_callback is not None:
            half_w = 0.48 * data_rect[2]
            at_ax = fig.add_axes(
                _mm_rect_to_fig(
                    (data_rect[0], data_rect[1], half_w, data_rect[3]),
                    board_dims,
                )
            )
            pl_ax = fig.add_axes(
                _mm_rect_to_fig(
                    (
                        data_rect[0] + half_w + 0.04 * data_rect[2],
                        data_rect[1] + 2.0,
                        half_w,
                        max(10.0, data_rect[3] - 8.5),
                    ),
                    board_dims,
                )
            )
            at_obj = _coerce_atoms(step.atoms)
            structure3d.render_structure_3d(
                at_obj,
                ax=at_ax,
                show_cell=bool(at_obj.cell is not None and any(at_obj.pbc)),
            )
            theme.style_existing_axes(pl_ax, preset=preset_obj)
            pl_ax.tick_params(labelsize=8.0)
            step.plot_callback(pl_ax)
        elif step.atoms is not None:
            at_ax = fig.add_axes(_mm_rect_to_fig(data_rect, board_dims))
            at_ax.set_facecolor(card_bg)
            if not has_chars and step.backdrop:
                draw_scene_backdrop(at_ax, step.backdrop, preset=preset_obj)
            at_obj = _coerce_atoms(step.atoms)
            structure3d.render_structure_3d(
                at_obj,
                ax=at_ax,
                show_cell=bool(at_obj.cell is not None and any(at_obj.pbc)),
            )
        elif step.plot_callback is not None:
            pl_rect = (
                data_rect[0] + 9.5,
                data_rect[1] + 3.0,
                max(12.0, data_rect[2] - 12.0),
                max(10.0, data_rect[3] - 11.5),
            )
            pl_ax = fig.add_axes(_mm_rect_to_fig(pl_rect, board_dims))
            theme.style_existing_axes(pl_ax, preset=preset_obj)
            pl_ax.tick_params(labelsize=8.2)
            pl_ax.xaxis.label.set_fontsize(8.6)
            pl_ax.yaxis.label.set_fontsize(8.6)
            pl_ax.title.set_fontsize(9.4)
            step.plot_callback(pl_ax)

    if has_chars or (not has_data and step.backdrop):
        c_ax = fig.add_axes(_mm_rect_to_fig(char_rect, board_dims))
        c_ax.set_xlim(0.0, 1.0)
        c_ax.set_ylim(0.0, 1.0)
        c_ax.set_axis_off()
        c_ax.set_facecolor(card_bg)
        c_ax.patch.set_sketch_params(0.0, 0.0, 0.0)
        if step.backdrop:
            draw_scene_backdrop(c_ax, step.backdrop, preset=preset_obj)
        _render_panel_characters(
            c_ax, step.characters, preset=preset_obj, y_ceiling=0.90
        )


def _draw_explainer_step_shell(
    overlay: maxes.Axes,
    step: ExplainerStep,
    idx: int,
    n_steps: int,
    *,
    card_rect_mm: tuple[float, float, float, float],
    gap_mm: float,
    card_bg: str,
    number_steps: bool,
    preset_obj: theme.ThemePreset,
    sw: theme.StrokeHierarchy,
) -> None:
    """Draws step card frame, flow arrow, reading badge, and title header."""
    margin_mm, cy, card_w_mm, card_h_mm = card_rect_mm
    overlay.add_patch(
        patches.FancyBboxPatch(
            (margin_mm, cy),
            card_w_mm,
            card_h_mm,
            boxstyle="round,pad=0.3,rounding_size=2.0",
            facecolor=card_bg,
            edgecolor=preset_obj.ink_color,
            linewidth=sw.frame,
            zorder=1.5,
        )
    )
    if idx < n_steps - 1:
        ax_x = margin_mm + 9.0
        overlay.annotate(
            "",
            xy=(ax_x, cy + card_h_mm + gap_mm - 0.5),
            xytext=(ax_x, cy + card_h_mm + 0.5),
            arrowprops={
                "arrowstyle": "->,head_width=0.25,head_length=0.32",
                "color": preset_obj.ink_color,
                "lw": sw.leader,
            },
            zorder=5.0,
        )

    badge_lbl = (
        f"{idx + 1}. {step.badge}"
        if (number_steps and step.badge)
        else (f"Step {idx + 1}" if number_steps else (step.badge or ""))
    )
    title_x = margin_mm + 4.0
    if badge_lbl:
        b_col = _STEP_BADGE_COLORS[idx % len(_STEP_BADGE_COLORS)]
        bw_mm = _draw_step_badge(
            overlay,
            margin_mm + 4.0,
            cy + 6.2,
            badge_lbl,
            b_col,
            preset_obj.ink_color,
            sw,
        )
        title_x = margin_mm + 4.0 + bw_mm + 3.5

    overlay.text(
        title_x,
        cy + 6.2,
        scroll.normalize_mathtext_macros(step.title),
        fontsize=11.8,
        color=theme.ensure_wcag_color(
            preset_obj.ink_color, card_bg, min_ratio=4.5
        ),
        ha="left",
        va="center",
        zorder=6.0,
    )


def _render_one_explainer_step(
    fig: figure.Figure,
    overlay: maxes.Axes,
    step_pair: tuple[ExplainerStep, bool],
    idx: int,
    n_steps: int,
    *,
    board_dims: tuple[float, float],
    card_rect_mm: tuple[float, float, float, float],
    gap_mm: float,
    card_bg: str,
    number_steps: bool,
    use_scroll_cards: bool,
    preset_obj: theme.ThemePreset,
    sw: theme.StrokeHierarchy,
) -> None:
    """Renders one step card onto ``overlay`` and its child ``Axes``."""
    step, step_scroll = step_pair
    _draw_explainer_step_shell(
        overlay,
        step,
        idx,
        n_steps,
        card_rect_mm=card_rect_mm,
        gap_mm=gap_mm,
        card_bg=card_bg,
        number_steps=number_steps,
        preset_obj=preset_obj,
        sw=sw,
    )
    margin_mm, cy, card_w_mm, card_h_mm = card_rect_mm

    body_y = cy + 12.2
    body_h = max(14.0, card_h_mm - 15.2)
    has_right = bool(
        step.atoms is not None
        or step.plot_callback is not None
        or step.characters
        or step.backdrop
    )
    left_w = 0.44 * (card_w_mm - 10.0) if has_right else (card_w_mm - 8.0)
    left_rect = (margin_mm + 4.0, body_y, left_w, body_h)

    if use_scroll_cards or step_scroll:
        items_seq = (
            [s for s in step.body.splitlines() if s.strip()]
            if isinstance(step.body, str)
            else [str(s) for s in step.body]
        )
        if step.equation:
            items_seq.append(_normalize_equation_str(step.equation))
        scroll.draw_scroll_card_on_board(
            fig,
            overlay,
            board_dims,
            left_rect,
            orientation="landscape",
            items=items_seq,
            bullet="dot" if len(items_seq) > 1 else None,
            background_grid="ruled",
            preset=preset_obj,
        )
    else:
        nar_ax = fig.add_axes(_mm_rect_to_fig(left_rect, board_dims))
        _render_step_narrative_axes(
            nar_ax,
            step.body,
            step.equation,
            width_mm=left_w,
            card_bg=card_bg,
            preset_obj=preset_obj,
            sw=sw,
        )

    if has_right:
        _render_step_visual_zone(
            fig,
            step,
            (
                margin_mm + 4.0 + left_w + 3.5,
                body_y,
                card_w_mm - (left_w + 11.5),
                body_h,
            ),
            board_dims,
            card_bg,
            preset_obj,
        )


def create_vertical_explainer(
    steps: Sequence[ExplainerStep | Mapping[str, Any]],
    *,
    title: str,
    subtitle: str | None = None,
    preset: str | theme.ThemePreset = "classic",
    width_in: float = 8.5,
    step_height_in: float = 3.2,
    number_steps: bool = True,
    use_scroll_cards: bool = False,
    dpi: int = 160,
) -> figure.Figure:
    """Creates a vertical step-by-step scientific explainer strip figure."""
    if not steps:
        raise exceptions.StyleError(
            "create_vertical_explainer requires at least one step."
        )
    if not str(title).strip():
        raise exceptions.StyleError(
            "create_vertical_explainer requires a non-empty title."
        )
    if float(width_in) <= 0.0 or float(step_height_in) <= 0.0:
        raise exceptions.StyleError(
            "width_in and step_height_in must both be positive."
        )

    coerced = [_coerce_explainer_step(s) for s in steps]
    preset_obj = theme.get_preset(preset)
    sw = theme.stroke_weights(preset_obj)
    header_in = 1.02 if subtitle else 0.78
    total_h_in = header_in + len(coerced) * float(step_height_in) + 0.18
    board_dims = (float(width_in) * 25.4, total_h_in * 25.4)
    card_bg = (
        theme.blend_colors(preset_obj.axes_facecolor, "#FFFFFF", 0.05)
        if theme.is_dark_background(preset_obj.figure_facecolor)
        else preset_obj.axes_facecolor
    )

    with theme.xkcd_style(preset=preset_obj):
        fig = plt.figure(
            figsize=(float(width_in), total_h_in),
            dpi=int(dpi),
            facecolor=preset_obj.figure_facecolor,
        )
        fig.patch.set_facecolor(preset_obj.figure_facecolor)
        fig.patch.set_edgecolor(preset_obj.figure_facecolor)
        fig.patch.set_sketch_params(0.0, 0.0, 0.0)

        overlay = fig.add_axes((0.0, 0.0, 1.0, 1.0))
        overlay.set_xlim(0.0, board_dims[0])
        overlay.set_ylim(board_dims[1], 0.0)
        overlay.patch.set_visible(False)
        overlay.set_axis_off()

        overlay.text(
            7.0,
            5.0,
            scroll.normalize_mathtext_macros(title),
            fontsize=preset_obj.title_size + 1.5,
            color=preset_obj.ink_color,
            ha="left",
            va="top",
            zorder=6.0,
        )
        if subtitle:
            sub_col = theme.ensure_wcag_color(
                theme.guide_color(preset_obj),
                preset_obj.figure_facecolor,
                min_ratio=4.5,
            )
            overlay.text(
                7.0,
                13.2,
                scroll.normalize_mathtext_macros(subtitle),
                fontsize=preset_obj.font_size * 0.88,
                color=sub_col,
                ha="left",
                va="top",
                zorder=6.0,
            )
        hdr_h_mm = header_in * 25.4
        overlay.plot(
            [7.0, board_dims[0] - 7.0],
            [hdr_h_mm - 2.6, hdr_h_mm - 2.6],
            color=theme.accent_color(preset_obj),
            linewidth=sw.primary,
            zorder=4.0,
        )

        slot_h_mm = float(step_height_in) * 25.4
        card_h_mm = max(28.0, slot_h_mm - 4.6)
        for idx, pair in enumerate(coerced):
            _render_one_explainer_step(
                fig,
                overlay,
                pair,
                idx,
                len(coerced),
                board_dims=board_dims,
                card_rect_mm=(
                    7.0,
                    hdr_h_mm + idx * slot_h_mm,
                    board_dims[0] - 14.0,
                    card_h_mm,
                ),
                gap_mm=4.6,
                card_bg=card_bg,
                number_steps=number_steps,
                use_scroll_cards=use_scroll_cards,
                preset_obj=preset_obj,
                sw=sw,
            )
    return fig


def _axes_physical_inches(ax: maxes.Axes) -> tuple[float, float]:
    """Computes ``(width_in, height_in)`` of ``ax`` on its parent ``Figure``."""
    fig = ax.get_figure()
    pos = ax.get_position()
    if fig is not None and hasattr(fig, "get_size_inches"):
        fw, fh = fig.get_size_inches()
        return (
            max(float(fw) * float(pos.width), 1e-3),
            max(float(fh) * float(pos.height), 1e-3),
        )
    return (max(float(pos.width), 1e-3), max(float(pos.height), 1e-3))


def _unify_storyboard_structure_scales(
    struct_axes: Sequence[maxes.Axes],
) -> float | None:
    """Locks structure sub-axes to 1:1 physical ``Angstrom / inch`` scale."""
    active = [
        ax
        for ax in struct_axes
        if (bool(ax.patches) or bool(ax.lines) or bool(ax.collections))
    ]
    if not active:
        return None
    centers: list[tuple[float, float]] = []
    sizes_in: list[tuple[float, float]] = []
    a_per_in = 1e-3
    for ax in active:
        x0, x1 = (float(v) for v in ax.get_xlim())
        y0, y1 = (float(v) for v in ax.get_ylim())
        centers.append((0.5 * (x0 + x1), 0.5 * (y0 + y1)))
        w_in, h_in = _axes_physical_inches(ax)
        sizes_in.append((w_in, h_in))
        a_per_in = max(
            a_per_in,
            abs(x1 - x0) / w_in,
            abs(y1 - y0) / h_in,
        )
    for ax, (cx, cy), (w_in, h_in) in zip(
        active, centers, sizes_in, strict=True
    ):
        hx = 0.5 * a_per_in * w_in
        hy = 0.5 * a_per_in * h_in
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(cx - hx, cx + hx)
        ax.set_ylim(cy - hy, cy + hy)
    return a_per_in


def _prepare_storyboard_3d_item(
    ax: maxes.Axes,
    at: structure.AtomsData,
    shared_cam: geometry.Camera,
    piv: np.ndarray,
    shared_span: float,
    pad: float,
) -> tuple[s3g.SceneGeometry3D, float]:
    """Builds 3D projection geometry and required ``Angstrom / inch`` ratio."""
    bg_col, _ = s3g.resolve_axes_bg_ink(ax)
    show_c = bool(at.cell is not None and any(at.pbc))
    eff_piv = piv
    pts = at.positions
    if show_c and at.cell is not None:
        cube_f = np.array(
            [
                [i, j, k]
                for i in (0.0, 1.0)
                for j in (0.0, 1.0)
                for k in (0.0, 1.0)
            ],
            dtype=np.float64,
        )
        corners = cube_f @ np.asarray(at.cell, dtype=np.float64)
        eff_piv = np.mean(corners, axis=0)
        pts = np.vstack([at.positions, corners])
    xy, depth = geometry.project_points(
        at.positions, shared_cam, center=eff_piv, span=shared_span
    )
    all_xy, _ = geometry.project_points(
        pts, shared_cam, center=eff_piv, span=shared_span
    )
    radii = [
        s3g.atom_visual_radius(sym, "ball_and_stick", 1.0)
        for sym in at.symbols
    ]
    margin = max(radii, default=0.4) + float(pad)
    w_in, h_in = _axes_physical_inches(ax)
    span_x = float(np.max(all_xy[:, 0]) - np.min(all_xy[:, 0])) + 2 * margin
    span_y = float(np.max(all_xy[:, 1]) - np.min(all_xy[:, 1])) + 2 * margin
    req_ratio = max(span_x / w_in, span_y / h_in)
    sc = s3g.SceneGeometry3D(
        pivot=eff_piv,
        proj_span=shared_span,
        xy=xy,
        depth=depth,
        all_pts=all_xy,
        colors=[
            palettes.get_element_color(sym, scheme="xkcd") for sym in at.symbols
        ],
        radii=radii,
        margin=margin,
        cell_cfg=s3g.parse_cell_and_axes(
            show_c, False, False, False, bg_color=bg_col
        ),
        bond_w=2.3,
        bond_off=0.10,
        atom_lw=1.55,
        cell_lw=1.35,
    )
    return sc, req_ratio


def _render_unified_storyboard_3d(
    entries: Sequence[tuple[maxes.Axes, structure.AtomsData, Any]],
    pad: float = 0.75,
    unify: bool = True,
) -> list[maxes.Axes]:
    """Renders 3D structures across storyboard panels at unified physical Å."""
    if not entries:
        return []
    if not unify:
        for ax, at, cam_arg in entries:
            structure3d.render_structure_3d(
                at,
                ax=ax,
                camera="front" if cam_arg is None else cam_arg,
                show_cell=bool(at.cell is not None and any(at.pbc)),
            )
        return [ax for ax, _, _ in entries]

    shared_cam = (
        geometry.Camera(azimuth=-115.0, elevation=20.0, perspective=0.0)
        if entries[0][2] is None
        else geometry.resolve_camera(entries[0][2])
    )
    pivots = [np.mean(at.positions, axis=0) for _, at, _ in entries]
    shared_span = max(
        geometry.scene_projection_span(at.positions, shared_cam, center=piv)
        for (_, at, _), piv in zip(entries, pivots, strict=True)
    )
    prepared: list[
        tuple[maxes.Axes, structure.AtomsData, s3g.SceneGeometry3D]
    ] = []
    a_per_in = 1e-3
    for (ax, at, _), piv in zip(entries, pivots, strict=True):
        sc, req_r = _prepare_storyboard_3d_item(
            ax, at, shared_cam, piv, shared_span, pad
        )
        a_per_in = max(a_per_in, req_r)
        prepared.append((ax, at, sc))

    pt_per_a = 72.0 / max(a_per_in, 1e-3)
    bw = float(np.clip(0.26 * pt_per_a, 1.8, 5.0))
    bo = float(
        np.clip(
            0.72 * (bw * 0.5 + max(1.4, 0.27 * bw)) / max(pt_per_a, 1.0),
            0.08,
            0.135,
        )
    )
    opts = s3g.RenderOptions3D(
        style="ball_and_stick",
        palette="xkcd",
        show_labels=False,
        show_bonds=True,
        bond_scale=1.20,
        vector_scale=1.0,
        vector_color="#D55E00",
    )
    for ax, at, sc in prepared:
        uni_sc = dataclasses.replace(
            sc,
            bond_w=bw,
            bond_off=bo,
            atom_lw=float(np.clip(0.11 * pt_per_a, 1.3, 2.2)),
        )
        s3d.render_prepared_3d(
            ax, at, shared_cam, uni_sc, opts, None, None, None
        )
        cx = 0.5 * float(np.min(sc.all_pts[:, 0]) + np.max(sc.all_pts[:, 0]))
        cy = 0.5 * float(np.min(sc.all_pts[:, 1]) + np.max(sc.all_pts[:, 1]))
        w_in, h_in = _axes_physical_inches(ax)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(cx - 0.5 * a_per_in * w_in, cx + 0.5 * a_per_in * w_in)
        ax.set_ylim(cy - 0.5 * a_per_in * h_in, cy + 0.5 * a_per_in * h_in)
    return [ax for ax, _, _ in prepared]


def _extract_panel_characters(
    panel_spec: Mapping[str, Any],
) -> list[Mapping[str, Any]]:
    """Extracts ``characters`` list or single-character shorthand from dict."""
    chars = list(panel_spec.get("characters", ()))
    if not chars and "character" in panel_spec:
        chars.append(
            {
                "character": panel_spec["character"],
                "pose": panel_spec.get("pose", "point"),
                "speech": panel_spec.get("speech"),
                "prop": panel_spec.get("prop"),
                "facing": panel_spec.get("facing", "right"),
                "bubble_kind": panel_spec.get("bubble_kind", "line"),
            }
        )
    return chars


def _attach_storyboard_unifier(
    fig: figure.Figure,
    struct_axes: Sequence[maxes.Axes],
) -> None:
    """Attaches a non-reentrant ``draw_event`` keeping unified Å scale exact."""
    guard = [False]

    def _on_draw(_event: Any) -> None:
        if guard[0]:
            return
        guard[0] = True
        try:
            _unify_storyboard_structure_scales(struct_axes)
        finally:
            guard[0] = False

    if fig.canvas is not None and struct_axes:
        fig.canvas.mpl_connect("draw_event", _on_draw)


def _validate_grid_ratios(
    ratios: Sequence[float] | None,
    expected_len: int,
    label: str,
) -> tuple[float, ...] | None:
    """Validates positive finite ``col_ratios`` or ``row_ratios`` sequences."""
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


def _style_storyboard_panel(
    ax: maxes.Axes,
    p_spec: Mapping[str, Any],
    idx: int,
    *,
    number_panels: bool,
    preset_obj: theme.ThemePreset,
    sw: theme.StrokeHierarchy,
) -> float:
    """Styles frame, title, caption, narration & badge; returns ``y_top``."""
    is_framed = bool(p_spec.get("framed", True))
    theme.prepare_figure_canvas(ax, preset=preset_obj)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    for spine in ax.spines.values():
        spine.set_visible(is_framed)
        if is_framed:
            spine.set_linewidth(sw.frame)
            spine.set_color(preset_obj.ink_color)
    if not is_framed:
        ax.set_facecolor(preset_obj.figure_facecolor)

    if p_spec.get("title"):
        ax.set_title(
            scroll.normalize_mathtext_macros(str(p_spec["title"])),
            fontsize=11.0,
            color=preset_obj.ink_color,
            pad=7.0,
        )
    if p_spec.get("caption"):
        ax.text(
            0.5,
            -0.06,
            scroll.normalize_mathtext_macros(str(p_spec["caption"])),
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9.2,
            color=preset_obj.ink_color,
        )

    bg_hex = mcolors.to_hex(ax.get_facecolor())
    nar_txt = (
        str(p_spec["narration"]).strip() if p_spec.get("narration") else None
    )
    if nar_txt:
        bar_fill = (
            theme.blend_colors(bg_hex, preset_obj.ink_color, 0.14)
            if theme.is_dark_background(bg_hex)
            else theme.blend_colors(bg_hex, "#F0E442", 0.16)
        )
        hdr_bar = patches.FancyBboxPatch(
            (0.02, 0.875),
            0.96,
            0.105,
            boxstyle="round,pad=0.0,rounding_size=0.02",
            transform=ax.transAxes,
            facecolor=bar_fill,
            edgecolor=preset_obj.ink_color,
            linewidth=sw.overlay,
            zorder=19.4,
        )
        hdr_bar.set_sketch_params(0.0, 0.0, 0.0)
        ax.add_patch(hdr_bar)
        ax.text(
            0.05,
            0.9275,
            scroll.normalize_mathtext_macros(nar_txt),
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=9.0,
            zorder=19.6,
            color=theme.ensure_wcag_color(
                preset_obj.ink_color, bar_fill, min_ratio=4.5
            ),
        )

    raw_lbl = p_spec.get("label", p_spec.get("panel_number"))
    num_lbl = (
        raw_lbl
        if raw_lbl is not None
        else (idx + 1 if number_panels else None)
    )
    if num_lbl is not None:
        surf = (
            theme.blend_colors(bg_hex, preset_obj.ink_color, 0.10)
            if theme.is_dark_background(bg_hex)
            else theme.blend_colors(bg_hex, "#FFFFFF", 0.78)
        )
        b_txt = ax.text(
            0.035,
            0.845 if nar_txt else 0.955,
            str(num_lbl),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.6,
            zorder=19.7,
            color=theme.ensure_wcag_color(
                preset_obj.ink_color, surf, min_ratio=4.5
            ),
            bbox={
                "boxstyle": "round,pad=0.22,rounding_size=0.14",
                "facecolor": surf,
                "edgecolor": preset_obj.ink_color,
                "linewidth": sw.guide,
            },
        )
        bp = b_txt.get_bbox_patch()
        if bp is not None:
            bp.set_sketch_params(0.0, 0.0, 0.0)
    return 0.83 if nar_txt else 0.93


def _populate_one_storyboard_panel(
    ax: maxes.Axes,
    p_spec: Mapping[str, Any],
    idx: int,
    *,
    number_panels: bool,
    preset_obj: theme.ThemePreset,
    sw: theme.StrokeHierarchy,
    struct_3d_jobs: list[tuple[maxes.Axes, structure.AtomsData, Any]],
    struct_all_axes: list[maxes.Axes],
) -> None:
    """Renders backdrop, structure/plot insets, equation & dialogue on panel."""
    y_top = _style_storyboard_panel(
        ax,
        p_spec,
        idx,
        number_panels=number_panels,
        preset_obj=preset_obj,
        sw=sw,
    )
    if p_spec.get("backdrop"):
        draw_scene_backdrop(ax, str(p_spec["backdrop"]), preset=preset_obj)

    chars = _extract_panel_characters(p_spec)
    raw_atoms = p_spec.get("atoms", p_spec.get("structure"))
    plot_cb = p_spec.get("plot_callback")

    if raw_atoms is not None:
        at_obj = _coerce_atoms(raw_atoms)
        in_rect = (
            (0.42, 0.16, 0.54, max(0.32, y_top - 0.19))
            if chars
            else (0.08, 0.08, 0.84, max(0.40, y_top - 0.14))
        )
        s_ax = ax.inset_axes(in_rect)
        s_ax.set_facecolor(ax.get_facecolor())
        s_ax.patch.set_alpha(0.0)
        if str(p_spec.get("structure_mode", "3d")).strip().lower() == "2d":
            structure2d.render_structure_2d(at_obj, ax=s_ax, pad=0.75)
        else:
            struct_3d_jobs.append((s_ax, at_obj, p_spec.get("camera")))
        struct_all_axes.append(s_ax)

    if plot_cb is not None:
        p_rect = (
            (0.46, 0.22, 0.50, max(0.32, y_top - 0.27))
            if chars
            else (0.15, 0.17, 0.78, max(0.38, y_top - 0.24))
        )
        p_ax = ax.inset_axes(p_rect)
        theme.style_existing_axes(p_ax, preset=preset_obj)
        p_ax.tick_params(labelsize=7.8)
        p_ax.xaxis.label.set_fontsize(8.2)
        p_ax.yaxis.label.set_fontsize(8.2)
        p_ax.title.set_fontsize(9.0)
        plot_cb(p_ax)

    if p_spec.get("equation"):
        eq_txt = _normalize_equation_str(str(p_spec["equation"]))
        eq_y = min(y_top - 0.09 if not chars else 0.90, y_top - 0.06)
        theme.place_halo_text(
            ax,
            0.50 if not (raw_atoms or plot_cb) else 0.24,
            eq_y,
            eq_txt,
            color=preset_obj.ink_color,
            bg_color=mcolors.to_hex(ax.get_facecolor()),
            fontsize=10.0,
            zorder=19.2,
        )

    if chars:
        if raw_atoms is not None or plot_cb is not None:
            c_sub = ax.inset_axes((0.02, 0.02, 0.40, max(0.35, y_top - 0.05)))
            c_sub.set_xlim(0.0, 1.0)
            c_sub.set_ylim(0.0, 1.0)
            c_sub.set_axis_off()
            c_sub.patch.set_visible(False)
            _render_panel_characters(
                c_sub, chars, preset=preset_obj, y_ceiling=0.92
            )
        else:
            _render_panel_characters(
                ax, chars, preset=preset_obj, y_ceiling=y_top
            )


def create_storyboard(
    panels: Sequence[Mapping[str, Any]],
    *,
    rows: int = 2,
    cols: int = 2,
    col_ratios: Sequence[float] | None = None,
    row_ratios: Sequence[float] | None = None,
    title: str | None = None,
    preset: str | theme.ThemePreset = "classic",
    number_panels: bool = True,
    unify_physical_scale: bool = True,
    panel_size: tuple[float, float] = (4.6, 3.8),
    dpi: int = 160,
) -> figure.Figure:
    """Creates a multi-panel scientific storyboard figure."""
    if not panels:
        raise exceptions.StyleError(
            "create_storyboard requires at least one panel specification."
        )
    n_cols = max(1, int(cols))
    n_rows = max(1, int(rows))
    if len(panels) > n_rows * n_cols:
        if row_ratios is not None:
            raise exceptions.StyleError(
                f"Panel count ({len(panels)}) exceeds {n_rows}x{n_cols} grid."
            )
        n_rows = int(math.ceil(len(panels) / n_cols))

    c_ratios = _validate_grid_ratios(col_ratios, n_cols, "col_ratios")
    r_ratios = _validate_grid_ratios(row_ratios, n_rows, "row_ratios")
    preset_obj = theme.get_preset(preset)
    sw = theme.stroke_weights(preset_obj)

    gs_kw: dict[str, Any] = {}
    if c_ratios is not None:
        gs_kw["width_ratios"] = list(c_ratios)
    if r_ratios is not None:
        gs_kw["height_ratios"] = list(r_ratios)

    has_caps = any(bool(p.get("caption")) for p in panels)
    has_tits = any(bool(p.get("title")) for p in panels)

    with theme.xkcd_style(preset=preset_obj):
        fig, grid_axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(
                float(panel_size[0]) * n_cols,
                float(panel_size[1]) * n_rows + (0.45 if title else 0.0),
            ),
            dpi=int(dpi),
            gridspec_kw=gs_kw or None,
        )
        fig.patch.set_facecolor(preset_obj.figure_facecolor)
        fig.patch.set_edgecolor(preset_obj.figure_facecolor)
        fig.patch.set_sketch_params(0.0, 0.0, 0.0)
        fig.subplots_adjust(
            left=0.045,
            right=0.975,
            bottom=0.10 if has_caps else 0.05,
            top=0.88 if title else 0.94,
            wspace=0.14,
            hspace=0.30 if (has_caps or has_tits) else 0.18,
        )
        if title:
            fig.suptitle(
                scroll.normalize_mathtext_macros(title),
                fontsize=preset_obj.title_size + 1.5,
                color=preset_obj.ink_color,
                y=0.965,
            )

        flat_axes = list(np.asarray(grid_axes, dtype=object).ravel())
        for unused_ax in flat_axes[len(panels) :]:
            unused_ax.set_visible(False)

        struct_3d_jobs: list[tuple[maxes.Axes, structure.AtomsData, Any]] = []
        struct_all_axes: list[maxes.Axes] = []
        for idx, p_spec in enumerate(panels):
            _populate_one_storyboard_panel(
                flat_axes[idx],
                p_spec,
                idx,
                number_panels=number_panels,
                preset_obj=preset_obj,
                sw=sw,
                struct_3d_jobs=struct_3d_jobs,
                struct_all_axes=struct_all_axes,
            )

        if struct_3d_jobs:
            _render_unified_storyboard_3d(
                struct_3d_jobs, pad=0.75, unify=unify_physical_scale
            )
        if unify_physical_scale and len(struct_all_axes) >= 2:
            _unify_storyboard_structure_scales(struct_all_axes)
            _attach_storyboard_unifier(fig, struct_all_axes)

    fig.__dict__["storyboard_panel_axes"] = tuple(flat_axes[: len(panels)])
    fig.__dict__["storyboard_structure_axes"] = tuple(struct_all_axes)
    return fig


def create_concept_explainer(
    concept: str = "Bragg Diffraction & Powder XRD Signatures",
    *,
    steps: Sequence[ExplainerStep | Mapping[str, Any]] | None = None,
    subtitle: str | None = (
        "From real-space crystal planes to constructive interference peaks"
    ),
    preset: str | theme.ThemePreset = "classic",
    width_in: float = 8.5,
    step_height_in: float = 3.2,
) -> figure.Figure:
    """Turnkey vertical scientific concept explainer template."""
    if steps is None:
        si = loader.load("si_diamond.cif")
        xrd_spec = spec_core.compute_xrd(
            si, two_theta_range=(20.0, 80.0)  # type: ignore[arg-type]
        )

        def _plot_si_xrd(ax: maxes.Axes) -> None:
            spec_plots.plot_xrd(
                xrd_spec,
                two_theta_range=(20.0, 80.0),
                label_peaks=3,
                preset=preset,
                ax=ax,
            )

        steps = (
            ExplainerStep(
                title="Periodic Lattice Planes (hkl)",
                badge="Real Space",
                body=(
                    "Atoms in a crystal arrange into parallel Miller planes "
                    "separated by interplanar spacing $d_{hkl}$ determined by "
                    "the unit-cell metric tensor."
                ),
                equation=r"d_{hkl} = \frac{a}{\sqrt{h^2 + k^2 + l^2}}",
                atoms=si,
            ),
            ExplainerStep(
                title="Path-Length Constructive Interference",
                badge="Wave Optics",
                body=(
                    "Incident X-rays of wavelength $\\lambda$ scatter in phase "
                    "whenever the extra path length $2 d_{hkl} \\sin\\theta$ "
                    "equals an integer multiple of $\\lambda$."
                ),
                equation=r"n\lambda = 2 d_{hkl}\sin\theta",
                backdrop="whiteboard_room",
                characters=(
                    {
                        "character": "theorist",
                        "pose": "whiteboard",
                        "prop": "chalk",
                        "speech": "Phase difference is 2 pi n!",
                    },
                    {
                        "character": "spectroscopist",
                        "pose": "think",
                        "speech": "Larger cells shift peaks lower!",
                    },
                ),
            ),
            ExplainerStep(
                title="Powder Diffraction Pattern I(2theta)",
                badge="Observable",
                body=(
                    "Atomic form factors $f_j(q)$ modulate peak intensities "
                    "via the structure factor $F_{hkl}$, fingerprinting the "
                    "crystal symmetry and lattice constant."
                ),
                plot_callback=_plot_si_xrd,
            ),
        )
    return create_vertical_explainer(
        steps,
        title=concept,
        subtitle=subtitle,
        preset=preset,
        width_in=width_in,
        step_height_in=step_height_in,
        number_steps=True,
    )


def create_computational_workflow_comic(
    *,
    stages: Sequence[Mapping[str, Any]] | None = None,
    title: str = "From Crystal Structure to Converged DFT Observables",
    preset: str | theme.ThemePreset = "classic",
    col_ratios: Sequence[float] = (1.0, 1.15),
    frameless_final: bool = True,
) -> figure.Figure:
    """Turnkey 4-panel computational chemistry/materials workflow comic."""
    if stages is None:
        si = loader.load("si_diamond.cif")

        def _plot_barrier(ax: maxes.Axes) -> None:
            rxn_plots.plot_reaction_profile(
                [0.0, 0.68, -0.34],
                labels=["Init", "TS", "Final"],
                preset=preset,
                ax=ax,
            )

        stages = (
            {
                "title": "1. Build & Validate Cell",
                "narration": "Morning: structure setup",
                "backdrop": "whiteboard_room",
                "atoms": si,
                "characters": [
                    {
                        "character": "computationalist",
                        "pose": "point",
                        "prop": "laptop",
                        "speech": "Zero MIC clashes!",
                    }
                ],
            },
            {
                "title": "2. Launch HPC Relaxation",
                "narration": "On the cluster queue...",
                "backdrop": "hpc_cluster",
                "characters": [
                    {
                        "character": "computationalist",
                        "pose": "stand",
                        "prop": "coffee_mug",
                        "speech": "ENCUT and k-mesh converged.",
                    },
                    {
                        "character": "theorist",
                        "pose": "think",
                        "speech": "Check forces <= 0.01 eV/A!",
                    },
                ],
            },
            {
                "title": "3. Transition-State Barrier",
                "backdrop": "clean",
                "plot_callback": _plot_barrier,
                "characters": [
                    {
                        "character": "theorist",
                        "pose": "point",
                        "prop": "pointer",
                        "speech": "Clean 0.68 eV saddle!",
                    }
                ],
            },
            {
                "title": "4. Reproducible Archive",
                "framed": not frameless_final,
                "backdrop": "lecture_hall",
                "characters": [
                    {
                        "character": "presenter",
                        "pose": "cheer",
                        "speech": "Saved to .xkcdmc.json!",
                    },
                    {
                        "character": "reviewer",
                        "pose": "stand",
                        "prop": "clipboard",
                        "speech": "100% reproducible!",
                    },
                ],
            },
        )
    eff_cols = len(col_ratios) if len(col_ratios) in (2, 4) else 2
    eff_rows = int(math.ceil(len(stages) / eff_cols))
    return create_storyboard(
        stages,
        rows=eff_rows,
        cols=eff_cols,
        col_ratios=col_ratios if len(col_ratios) == eff_cols else None,
        title=title,
        preset=preset,
        number_panels=True,
    )


def create_lab_workflow_storyboard(
    *,
    panels: Sequence[Mapping[str, Any]] | None = None,
    title: str = "Synthesis, Characterization & Operando Analysis Storyboard",
    preset: str | theme.ThemePreset = "classic",
    rows: int = 2,
    cols: int = 2,
) -> figure.Figure:
    """Turnkey multi-character wet-lab + spectroscopy workflow storyboard."""
    if panels is None:
        neb = loader.load_trajectory("sn2_neb.xyz")
        nacl = loader.load("nacl.cif")
        xrd = spec_core.compute_xrd(
            nacl, two_theta_range=(20.0, 75.0)  # type: ignore[arg-type]
        )

        def _plot_nacl_xrd(ax: maxes.Axes) -> None:
            spec_plots.plot_xrd(
                xrd,
                two_theta_range=(20.0, 75.0),
                label_peaks=2,
                preset=preset,
                ax=ax,
            )

        panels = (
            {
                "label": "(a)",
                "title": "Precursor Weighing & PPE Check",
                "backdrop": "lab_bench",
                "caption": "Stoichiometric precursor preparation",
                "characters": [
                    {
                        "character": "experimentalist",
                        "pose": "hold_both",
                        "left_prop": "flask",
                        "right_prop": "clipboard",
                        "speech": "Molar ratio locked 1:1.",
                    },
                    {
                        "character": "safety_lead",
                        "pose": "point",
                        "speech": "Sash down, goggles on!",
                    },
                ],
            },
            {
                "label": "(b)",
                "title": "Reactant Complex (Unified Scale)",
                "atoms": neb[0],
                "caption": "Initial state in Angstroms",
                "characters": [
                    {
                        "character": "spectroscopist",
                        "pose": "think",
                        "speech": "Tracking C-Cl stretch...",
                    }
                ],
            },
            {
                "label": "(c)",
                "title": "Product Complex (Unified Scale)",
                "atoms": neb[-1],
                "caption": "Inverted product at 1:1 scale",
                "characters": [
                    {
                        "character": "experimentalist",
                        "pose": "cheer",
                        "speech": "Clean Walden inversion!",
                    }
                ],
            },
            {
                "label": "(d)",
                "title": "Phase-Pure Powder Diffraction",
                "plot_callback": _plot_nacl_xrd,
                "caption": "Zero impurity reflections",
                "characters": [
                    {
                        "character": "spectroscopist",
                        "pose": "point",
                        "prop": "pointer",
                        "speech": "Exact Fm-3m peaks!",
                    }
                ],
            },
        )
    return create_storyboard(
        panels,
        rows=rows,
        cols=cols,
        title=title,
        preset=preset,
        number_panels=True,
        unify_physical_scale=True,
    )
