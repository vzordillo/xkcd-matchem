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
"""Theme context manager, default presets, and full style customization."""

from __future__ import annotations

from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import contextlib
import dataclasses
from typing import Any

import matplotlib
from matplotlib import axes as maxes
from matplotlib import colors as mcolors
from matplotlib import pyplot as plt

from xkcd_matchem.core import exceptions
from xkcd_matchem.style import fonts
from xkcd_matchem.style import palettes
from xkcd_matchem.style import patterns


@dataclasses.dataclass(frozen=True)
class ThemePreset:
    """Immutable styling parameters defining an xkcd-matchem visual theme.

    Attributes:
      name: Preset identifier.
      font: Primary comic-style or sans-serif font family name.
      sketch_scale: Matplotlib ``path.sketch`` wiggle amplitude.
      sketch_length: Matplotlib ``path.sketch`` wiggle wavelength.
      sketch_randomness: Matplotlib ``path.sketch`` randomness factor.
      figure_facecolor: Background color of the outer Figure canvas.
      axes_facecolor: Background color inside plot Axes.
      ink_color: Primary stroke, spine, and label color.
      grid: Whether gridlines are enabled by default.
      grid_alpha: Gridline opacity when enabled.
      linewidth: Default line width in points.
      font_size: Base font size in points.
      title_size: Axes title font size in points.
      dpi: Default figure resolution.
    """

    name: str
    font: str
    sketch_scale: float
    sketch_length: float
    sketch_randomness: float
    figure_facecolor: str
    axes_facecolor: str
    ink_color: str
    grid: bool
    grid_alpha: float
    linewidth: float
    font_size: float
    title_size: float
    dpi: int


PRESETS: dict[str, ThemePreset] = {
    "classic": ThemePreset(
        name="classic",
        font="Patrick Hand",
        sketch_scale=1.0,
        sketch_length=100.0,
        sketch_randomness=2.0,
        figure_facecolor=palettes.PAPER,
        axes_facecolor=palettes.PAPER,
        ink_color=palettes.INK,
        grid=False,
        grid_alpha=0.25,
        linewidth=1.8,
        font_size=12.0,
        title_size=14.0,
        dpi=160,
    ),
    "notebook": ThemePreset(
        name="notebook",
        font="Patrick Hand",
        sketch_scale=0.85,
        sketch_length=110.0,
        sketch_randomness=1.8,
        figure_facecolor=palettes.PAPER,
        axes_facecolor=palettes.PAPER,
        ink_color=palettes.INK,
        grid=True,
        grid_alpha=0.30,
        linewidth=1.7,
        font_size=11.0,
        title_size=13.0,
        dpi=140,
    ),
    "poster": ThemePreset(
        name="poster",
        font="Patrick Hand",
        sketch_scale=0.8,
        sketch_length=115.0,
        sketch_randomness=1.7,
        figure_facecolor=palettes.PAPER,
        axes_facecolor=palettes.PAPER,
        ink_color=palettes.INK,
        grid=False,
        grid_alpha=0.2,
        linewidth=2.2,
        font_size=13.0,
        title_size=16.0,
        dpi=200,
    ),
    "minimal": ThemePreset(
        name="minimal",
        font="Patrick Hand",
        sketch_scale=0.45,
        sketch_length=135.0,
        sketch_randomness=1.3,
        figure_facecolor=palettes.PAPER,
        axes_facecolor=palettes.PAPER,
        ink_color=palettes.INK,
        grid=False,
        grid_alpha=0.2,
        linewidth=1.5,
        font_size=11.0,
        title_size=13.0,
        dpi=160,
    ),
    "dark_chalk": ThemePreset(
        name="dark_chalk",
        font="Patrick Hand",
        sketch_scale=1.05,
        sketch_length=95.0,
        sketch_randomness=2.1,
        figure_facecolor=palettes.DARK_BOARD,
        axes_facecolor=palettes.DARK_BOARD,
        ink_color=palettes.DARK_CHALK,
        grid=True,
        grid_alpha=0.18,
        linewidth=1.9,
        font_size=12.0,
        title_size=14.0,
        dpi=160,
    ),
    "blueprint": ThemePreset(
        name="blueprint",
        font="Patrick Hand",
        sketch_scale=0.85,
        sketch_length=110.0,
        sketch_randomness=1.7,
        figure_facecolor=patterns.BLUEPRINT_BG,
        axes_facecolor=patterns.BLUEPRINT_BG,
        ink_color=patterns.BLUEPRINT_INK,
        grid=True,
        grid_alpha=0.28,
        linewidth=1.8,
        font_size=12.0,
        title_size=14.0,
        dpi=160,
    ),
    "talk_16x9": ThemePreset(
        name="talk_16x9",
        font="Patrick Hand",
        sketch_scale=0.85,
        sketch_length=115.0,
        sketch_randomness=1.6,
        figure_facecolor=palettes.PAPER,
        axes_facecolor=palettes.PAPER,
        ink_color=palettes.INK,
        grid=False,
        grid_alpha=0.22,
        linewidth=2.2,
        font_size=14.5,
        title_size=18.0,
        dpi=180,
    ),
    "talk_dark": ThemePreset(
        name="talk_dark",
        font="Patrick Hand",
        sketch_scale=0.95,
        sketch_length=105.0,
        sketch_randomness=1.8,
        figure_facecolor=palettes.DARK_BOARD,
        axes_facecolor=palettes.DARK_BOARD,
        ink_color=palettes.DARK_CHALK,
        grid=True,
        grid_alpha=0.20,
        linewidth=2.2,
        font_size=14.5,
        title_size=18.0,
        dpi=180,
    ),
    "graphical_abstract": ThemePreset(
        name="graphical_abstract",
        font="Patrick Hand",
        sketch_scale=0.75,
        sketch_length=120.0,
        sketch_randomness=1.5,
        figure_facecolor=palettes.PAPER,
        axes_facecolor=palettes.PAPER,
        ink_color=palettes.INK,
        grid=False,
        grid_alpha=0.2,
        linewidth=1.6,
        font_size=10.5,
        title_size=12.5,
        dpi=300,
    ),
}

_CUSTOM_PRESETS: dict[str, ThemePreset] = {}
_ACTIVE_PRESET_STACK: list[ThemePreset] = []
_ACTIVE_FONT_STACK: list[str] = []
_ACTIVE_PRECISE_STACK: list[bool] = []


def is_precise_mode() -> bool:
    """Returns ``True`` when quantitative zero-wiggle ``precise`` mode is on."""
    return bool(_ACTIVE_PRECISE_STACK and _ACTIVE_PRECISE_STACK[-1])


def _resolve_active_font(
    preset_obj: ThemePreset,
    explicit_font: str | None = None,
) -> str:
    """Resolves font: explicit > active context > session default > preset."""
    if explicit_font is not None:
        return explicit_font
    if _ACTIVE_FONT_STACK:
        return _ACTIVE_FONT_STACK[-1]
    session_font = fonts.get_default_font()
    if session_font is not None:
        return session_font
    return preset_obj.font


def register_preset(
    name: str,
    preset: ThemePreset | None = None,
    base: str = "classic",
    **overrides: Any,
) -> ThemePreset:
    """Registers a custom theme preset derived from a base preset or object.

    Args:
      name: Preset key to register or update.
      preset: Optional pre-built ``ThemePreset`` instance.
      base: Base preset name when ``preset`` is ``None``.
      **overrides: ``ThemePreset`` fields to override (e.g., ``font``,
        ``sketch_scale``, ``figure_facecolor``, ``ink_color``).

    Returns:
      The registered ``ThemePreset`` instance.

    Raises:
      StyleError: If ``name`` is blank or an unknown field is given.
    """
    key = name.strip().lower()
    if not key:
        raise exceptions.StyleError("Theme preset name cannot be empty.")
    template = get_preset(base) if preset is None else preset
    try:
        built = dataclasses.replace(template, name=key, **overrides)
    except TypeError as exc:
        raise exceptions.StyleError(
            f"Invalid ThemePreset field override for {key!r}: {exc}"
        ) from exc
    _CUSTOM_PRESETS[key] = built
    return built


def list_presets() -> tuple[str, ...]:
    """Returns built-in and custom visual theme preset names."""
    return tuple(sorted(set(PRESETS) | set(_CUSTOM_PRESETS)))


def get_preset(name: str | ThemePreset | None = None) -> ThemePreset:
    """Resolves a ``ThemePreset`` from a name, instance, or active context.

    Args:
      name: Preset key (``"classic"``, ``"notebook"``, ``"poster"``,
        ``"minimal"``, ``"dark_chalk"``, or custom registered name), an
        explicit ``ThemePreset``, or ``None`` (which inherits the innermost
        active ``xkcd_style`` preset, defaulting to ``"classic"``).

    Returns:
      Matching ``ThemePreset`` instance.

    Raises:
      StyleError: If ``name`` is not a registered preset.
    """
    if name is None:
        return (
            _ACTIVE_PRESET_STACK[-1]
            if _ACTIVE_PRESET_STACK
            else PRESETS["classic"]
        )
    if isinstance(name, ThemePreset):
        return name
    key = name.lower()
    if key in _CUSTOM_PRESETS:
        return _CUSTOM_PRESETS[key]
    if key not in PRESETS:
        available = ", ".join(list_presets())
        raise exceptions.StyleError(
            f"Unknown theme preset {name!r}. Available: {available}"
        )
    return PRESETS[key]


def _linearize_channel(val: float) -> float:
    """Linearizes one sRGB channel in ``[0, 1]`` per IEC 61966-2-1."""
    return val / 12.92 if val <= 0.04045 else ((val + 0.055) / 1.055) ** 2.4


def relative_luminance(color: Any) -> float:
    """Computes WCAG 2.1 relative luminance in ``[0, 1]``."""
    r, g, b = mcolors.to_rgb(color)
    return (
        0.2126 * _linearize_channel(float(r))
        + 0.7152 * _linearize_channel(float(g))
        + 0.0722 * _linearize_channel(float(b))
    )


def wcag_contrast_ratio(fg_color: Any, bg_color: Any) -> float:
    """Computes WCAG 2.1 contrast ratio in ``[1, 21]`` between two colors."""
    lum_fg = relative_luminance(fg_color)
    lum_bg = relative_luminance(bg_color)
    hi = max(lum_fg, lum_bg)
    lo = min(lum_fg, lum_bg)
    return (hi + 0.05) / (lo + 0.05)


def is_dark_background(color: Any) -> bool:
    """Returns ``True`` when a canvas or fill color has dark WCAG luminance."""
    return relative_luminance(color) < 0.18


def blend_colors(color_a: Any, color_b: Any, weight_b: float) -> str:
    """Linearly blends ``color_a`` toward ``color_b`` by ``weight_b``."""
    ra, ga, ba = mcolors.to_rgb(color_a)
    rb, gb, bb = mcolors.to_rgb(color_b)
    w = max(0.0, min(1.0, float(weight_b)))
    return mcolors.to_hex(
        (
            ra + (rb - ra) * w,
            ga + (gb - ga) * w,
            ba + (bb - ba) * w,
        )
    )


def best_contrast_text(
    bg_color: Any,
    *,
    dark: str = palettes.INK,
    light: str = "#FFFFFF",
) -> str:
    """Returns ``dark`` or ``light`` whichever yields higher WCAG contrast."""
    dark_cr = wcag_contrast_ratio(dark, bg_color)
    light_cr = wcag_contrast_ratio(light, bg_color)
    best_col, best_cr = (
        (dark, dark_cr) if dark_cr >= light_cr else (light, light_cr)
    )
    if best_cr >= 4.5:
        return best_col
    if wcag_contrast_ratio("#000000", bg_color) >= wcag_contrast_ratio(
        "#FFFFFF", bg_color
    ):
        return "#000000"
    return "#FFFFFF"


def ensure_wcag_color(
    fg_color: Any,
    bg_color: Any,
    *,
    min_ratio: float = 4.5,
) -> str:
    """Nudges ``fg_color`` toward white/ink until WCAG contrast >= min_ratio."""
    fg_hex = mcolors.to_hex(fg_color)
    if wcag_contrast_ratio(fg_hex, bg_color) >= min_ratio:
        return fg_hex
    target = "#FFFFFF" if is_dark_background(bg_color) else palettes.INK
    if wcag_contrast_ratio(target, bg_color) < min_ratio:
        target = (
            "#FFFFFF"
            if wcag_contrast_ratio("#FFFFFF", bg_color)
            >= wcag_contrast_ratio("#000000", bg_color)
            else "#000000"
        )
    if wcag_contrast_ratio(target, bg_color) <= min_ratio:
        return target
    lo, hi = 0.0, 1.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        cand = blend_colors(fg_hex, target, mid)
        if wcag_contrast_ratio(cand, bg_color) >= min_ratio:
            hi = mid
        else:
            lo = mid
    return blend_colors(fg_hex, target, hi)


def ensure_wcag_contrast(
    fg_color: Any,
    bg_color: Any,
    *,
    min_contrast: float = 4.5,
) -> str:
    """Alias adjusting ``fg_color`` to meet ``min_contrast`` against ``bg``."""
    return ensure_wcag_color(fg_color, bg_color, min_ratio=min_contrast)


def theme_muted_guide(bg_color: str) -> str:
    """Returns a muted reference guide color readable on ``bg_color``."""
    if bg_color.strip().lower() == patterns.BLUEPRINT_BG.lower():
        return patterns.BLUEPRINT_GRID
    if is_dark_background(bg_color):
        return "#94A3B8"
    return palettes.MUTED_GRAY


def theme_series_color(
    color: str,
    bg_color: str,
    ink_col: str,
    *,
    min_ratio: float = 3.5,
) -> str:
    """Lifts dark-on-dark series accents while keeping light themes exact."""
    if not is_dark_background(bg_color):
        return color
    low = color.strip().lower()
    if low in ("#000000", "black", "k"):
        return ink_col
    if low == "#0072b2":
        return "#56B4E9"
    return ensure_wcag_color(color, bg_color, min_ratio=min_ratio)


def style_legend(
    ax: maxes.Axes,
    ink_col: str,
    bg_color: str,
    **kwargs: Any,
) -> Any:
    """Creates or styles an Axes legend with un-sketched frame and ink text."""
    leg = (
        ax.get_legend()
        if (not kwargs and ax.get_legend() is not None)
        else ax.legend(**kwargs)
    )
    if leg is not None:
        frame = leg.get_frame()
        if frame is not None:
            frame.set_facecolor(bg_color)
            frame.set_edgecolor(ink_col)
            frame.set_alpha(0.88)
            frame.set_sketch_params(0.0, 0.0, 0.0)
        for text in leg.get_texts():
            text.set_color(ink_col)
        leg_title = leg.get_title()
        if leg_title is not None:
            leg_title.set_color(ink_col)
    return leg


def guide_color(preset: str | ThemePreset | None = None) -> str:
    """Returns a theme-adapted muted reference-line color."""
    return theme_muted_guide(get_preset(preset).axes_facecolor)


def accent_color(
    preset: str | ThemePreset | None = None,
    *,
    light: str = "#0072B2",
    dark: str = "#56B4E9",
) -> str:
    """Returns a theme-adapted accent color readable on light or dark themes."""
    bg_ax = get_preset(preset).axes_facecolor
    return dark if is_dark_background(bg_ax) else light


def prepare_figure_canvas(
    ax: maxes.Axes,
    preset: str | ThemePreset | None = None,
) -> None:
    """Aligns figure/axes background face/edge colors and disables sketch."""
    resolved = get_preset(preset)
    ax.set_facecolor(resolved.axes_facecolor)
    ax.patch.set_sketch_params(0.0, 0.0, 0.0)
    if ax.figure is not None:
        ax.figure.patch.set_facecolor(resolved.figure_facecolor)
        ax.figure.patch.set_edgecolor(resolved.figure_facecolor)
        ax.figure.patch.set_sketch_params(0.0, 0.0, 0.0)


def build_rc_params(
    preset: str | ThemePreset | None = None,
    font: str | None = None,
    scale: float | None = None,
    length: float | None = None,
    randomness: float | None = None,
    palette: str | Sequence[str] | None = None,
    background: str | None = None,
    ink: str | None = None,
    overrides: Mapping[str, Any] | None = None,
    *,
    precise: bool | None = None,
) -> dict[str, Any]:
    """Constructs a Matplotlib ``rcParams`` dictionary without mutating globals.

    Configures ``path.effects=[]`` to avoid Matplotlib's white outline artifact,
    embeds TrueType fonts for PDF, converts SVG text to paths, aligns mathtext
    with the selected comic-style typeface, and keeps ``DejaVu Sans`` plus
    ``stixsans`` as scientific symbol fallbacks.

    Args:
      preset: Base theme preset name or ``ThemePreset`` instance.
      font: Optional font family override.
      scale: Optional ``path.sketch`` wiggle amplitude override.
      length: Optional ``path.sketch`` wiggle length override.
      randomness: Optional ``path.sketch`` randomness override.
      palette: Optional discrete series palette name or sequence of colors.
      background: Optional figure/axes facecolor override.
      ink: Optional ink/spine/label color override.
      overrides: Additional raw Matplotlib rcParams entries.
      precise: When ``True``, sets ``path.sketch`` to ``(0.0, 0.0, 0.0)`` for
        quantitative straight-line inspection while keeping palette, stroke
        hierarchy, halos, and typography intact.

    Returns:
      Dictionary suitable for ``matplotlib.rc_context``.
    """
    theme = get_preset(preset)
    chosen_font = _resolve_active_font(theme, font)
    bg_fig = theme.figure_facecolor if background is None else background
    bg_ax = theme.axes_facecolor if background is None else background
    ink_col = theme.ink_color if ink is None else ink
    use_precise = is_precise_mode() if precise is None else bool(precise)
    if use_precise:
        sketch = (
            0.0 if scale is None else scale,
            0.0 if length is None else length,
            0.0 if randomness is None else randomness,
        )
    else:
        sketch = (
            theme.sketch_scale if scale is None else scale,
            theme.sketch_length if length is None else length,
            theme.sketch_randomness if randomness is None else randomness,
        )
    font_chain = fonts.resolve_font_chain(chosen_font)
    series_colors = list(
        palettes.get_palette("okabe_ito" if palette is None else palette)
    )
    dark_bg = is_dark_background(bg_ax)
    if palette is None and dark_bg:
        series_colors = [
            ink_col if col.lower() in ("#000000", "black") else col
            for col in series_colors
        ]
    if bg_ax.lower() == patterns.BLUEPRINT_BG.lower():
        grid_col = patterns.BLUEPRINT_GRID
    elif dark_bg:
        grid_col = "#94A3B8"
    else:
        grid_col = palettes.MUTED_GRAY
    rc: dict[str, Any] = {
        "font.family": font_chain,
        "font.size": theme.font_size,
        "axes.titlesize": theme.title_size,
        "axes.labelsize": theme.font_size,
        "axes.titleweight": "normal",
        "axes.titlepad": 10.0,
        "axes.titlecolor": ink_col,
        "axes.edgecolor": ink_col,
        "axes.facecolor": bg_ax,
        "axes.labelcolor": ink_col,
        "axes.linewidth": theme.linewidth,
        "axes.grid": theme.grid,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "axes.prop_cycle": matplotlib.cycler(  # type: ignore[attr-defined]
            color=series_colors
        ),
        "grid.color": grid_col,
        "grid.alpha": theme.grid_alpha,
        "grid.linestyle": "--",
        "xtick.color": ink_col,
        "xtick.labelcolor": ink_col,
        "ytick.color": ink_col,
        "ytick.labelcolor": ink_col,
        "xtick.labelsize": theme.font_size,
        "ytick.labelsize": theme.font_size,
        "xtick.major.width": max(1.0, theme.linewidth * 0.8),
        "ytick.major.width": max(1.0, theme.linewidth * 0.8),
        "legend.facecolor": bg_ax,
        "legend.edgecolor": ink_col,
        "legend.labelcolor": ink_col,
        "text.color": ink_col,
        "figure.facecolor": bg_fig,
        "figure.edgecolor": bg_fig,
        "figure.dpi": theme.dpi,
        "savefig.facecolor": bg_fig,
        "savefig.edgecolor": bg_fig,
        "savefig.dpi": theme.dpi,
        "lines.linewidth": theme.linewidth,
        "patch.edgecolor": ink_col,
        "path.sketch": sketch,
        "path.effects": [],
        "mathtext.fontset": "custom",
        "mathtext.rm": chosen_font,
        "mathtext.it": chosen_font,
        "mathtext.bf": chosen_font,
        "mathtext.sf": chosen_font,
        "mathtext.default": "regular",
        "mathtext.fallback": "stixsans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
    }
    if overrides is not None:
        rc.update(overrides)
    return rc


@contextlib.contextmanager
def xkcd_style(
    preset: str | ThemePreset | None = None,
    font: str | None = None,
    scale: float | None = None,
    length: float | None = None,
    randomness: float | None = None,
    palette: str | Sequence[str] | None = None,
    background: str | None = None,
    ink: str | None = None,
    overrides: Mapping[str, Any] | None = None,
    *,
    precise: bool | None = None,
) -> Iterator[None]:
    """Context manager applying non-leaking xkcd-matchem styling.

    Args:
      preset: Base preset name, custom ``ThemePreset``, or ``None`` (inherits
        active outer preset or defaults to ``"classic"``).
      font: Optional font family override.
      scale: Optional sketch wiggle amplitude.
      length: Optional sketch wiggle wavelength.
      randomness: Optional sketch wiggle randomness.
      palette: Optional series palette name or color sequence.
      background: Optional background facecolor override.
      ink: Optional ink stroke/label color override.
      overrides: Extra Matplotlib rcParams entries applied within context.
      precise: Optional quantitative straight-line toggle; when ``True``,
        disables ``path.sketch`` wiggle across nested plotters while preserving
        the 4-tier stroke hierarchy, palettes, halos, and typography.

    Yields:
      None while the styled ``matplotlib.rc_context`` is active.
    """
    resolved_preset = get_preset(preset)
    if background is not None or ink is not None:
        resolved_preset = dataclasses.replace(
            resolved_preset,
            figure_facecolor=(
                resolved_preset.figure_facecolor
                if background is None
                else background
            ),
            axes_facecolor=(
                resolved_preset.axes_facecolor
                if background is None
                else background
            ),
            ink_color=(resolved_preset.ink_color if ink is None else ink),
        )
    rc = build_rc_params(
        preset=resolved_preset,
        font=font,
        scale=scale,
        length=length,
        randomness=randomness,
        palette=palette,
        background=background,
        ink=ink,
        overrides=overrides,
        precise=precise,
    )
    _ACTIVE_PRESET_STACK.append(resolved_preset)
    if font is not None:
        _ACTIVE_FONT_STACK.append(font)
    if precise is not None:
        _ACTIVE_PRECISE_STACK.append(bool(precise))
    try:
        with plt.rc_context(rc):  # type: ignore[arg-type]
            yield
    finally:
        if precise is not None:
            _ACTIVE_PRECISE_STACK.pop()
        if font is not None:
            _ACTIVE_FONT_STACK.pop()
        _ACTIVE_PRESET_STACK.pop()


@dataclasses.dataclass(frozen=True)
class StrokeHierarchy:
    """Four-tier xkcd linewidth scale derived from ``ThemePreset.linewidth``.

    Attributes:
      primary: Tier-1 weight for primary curves and host structural bonds.
      frame: Tier-1 slightly emphasized weight for outer host object frames
        (e.g., Brillouin zones, Wulff hulls, Gibbs triangles, spines).
      overlay: Tier-2 weight for subordinate interior traces, paths inside
        objects, trend fits, tie-lines, sticks, and Miller plane outlines.
      guide: Tier-3 weight for zero references, symmetry dividers, & back edges.
      leader: Tier-4 weight for callout pointers, triads, and speech leaders.
    """

    primary: float
    frame: float
    overlay: float
    guide: float
    leader: float


def stroke_weights(
    preset: str | ThemePreset | None = None,
) -> StrokeHierarchy:
    """Returns proportional 4-tier stroke weights for ``preset``."""
    base = float(get_preset(preset).linewidth)
    return StrokeHierarchy(
        primary=round(base, 2),
        frame=round(max(base, base * 1.06), 2),
        overlay=round(max(1.05, base * 0.70), 2),
        guide=round(max(0.75, base * 0.52), 2),
        leader=round(max(0.90, base * 0.60), 2),
    )


def label_halo_bbox(
    bg_color: str,
    *,
    pad: float = 0.12,
    alpha: float = 0.88,
) -> dict[str, Any]:
    """Returns a subtle borderless paper-halo dict for readable labels."""
    return {
        "boxstyle": f"round,pad={pad}",
        "facecolor": bg_color,
        "edgecolor": "none",
        "alpha": alpha,
    }


def place_halo_text(
    ax: maxes.Axes,
    x: float,
    y: float,
    text: str,
    *,
    color: str,
    bg_color: str,
    fontsize: float = 9.0,
    ha: str = "center",
    va: str = "center",
    pad: float = 0.10,
    alpha: float = 0.88,
    zorder: float = 7.0,
) -> Any:
    """Places ink-first text backed by an un-sketched paper halo."""
    artist = ax.text(
        float(x),
        float(y),
        text,
        ha=ha,
        va=va,
        fontsize=fontsize,
        color=color,
        bbox=label_halo_bbox(bg_color, pad=pad, alpha=alpha),
        zorder=zorder,
    )
    patch = artist.get_bbox_patch()
    if patch is not None:
        patch.set_sketch_params(0.0, 0.0, 0.0)
    return artist


def _straighten_axis_gridlines(ax: maxes.Axes) -> None:
    """Keeps native Matplotlib major/minor gridlines straight without wobble."""
    ax.xaxis.set_tick_params(which="both", grid_sketch_params=0.0)
    ax.yaxis.set_tick_params(which="both", grid_sketch_params=0.0)


def _style_figure_titles(
    fig: Any,
    resolved: ThemePreset,
    font_chain: list[str],
) -> None:
    """Aligns figure suptitle and sup-axis label colors/fonts if present."""
    for attr in ("_suptitle", "_supxlabel", "_supylabel"):
        txt = getattr(fig, attr, None)
        if txt is not None:
            txt.set_color(resolved.ink_color)
            txt.set_fontfamily(font_chain)


def _style_axes_legend(
    ax: maxes.Axes,
    resolved: ThemePreset,
    font_chain: list[str],
) -> None:
    """Aligns an existing Axes legend frame and text colors with theme."""
    leg = ax.get_legend()
    if leg is None:
        return
    frame = leg.get_frame()
    if frame is not None:
        frame.set_facecolor(resolved.axes_facecolor)
        frame.set_edgecolor(resolved.ink_color)
        frame.set_sketch_params(0.0, 0.0, 0.0)
    for txt in leg.get_texts():
        txt.set_color(resolved.ink_color)
        txt.set_fontfamily(font_chain)
    leg_title = leg.get_title()
    if leg_title is not None:
        leg_title.set_color(resolved.ink_color)
        leg_title.set_fontfamily(font_chain)


def _style_attached_colorbars(
    ax: maxes.Axes,
    resolved: ThemePreset,
    font_chain: list[str],
) -> None:
    """Aligns ticks, labels, and outlines for colorbars attached to ``ax``."""
    seen: set[int] = set()
    for artist in (*ax.collections, *ax.images, *ax.patches):
        cbar = getattr(artist, "colorbar", None)
        if cbar is None:
            continue
        cb_ax = getattr(cbar, "ax", None)
        if cb_ax is None or id(cb_ax) in seen:
            continue
        seen.add(id(cb_ax))
        cb_ax.set_facecolor(resolved.axes_facecolor)
        cb_ax.patch.set_sketch_params(0.0, 0.0, 0.0)
        cb_ax.tick_params(
            colors=resolved.ink_color,
            labelcolor=resolved.ink_color,
            width=max(1.0, resolved.linewidth * 0.8),
            labelsize=resolved.font_size,
        )
        for spine in cb_ax.spines.values():
            spine.set_edgecolor(resolved.ink_color)
        outline = getattr(cbar, "outline", None)
        if outline is not None:
            outline.set_edgecolor(resolved.ink_color)
        for lbl in (
            list(cb_ax.get_xticklabels())
            + list(cb_ax.get_yticklabels())
            + [cb_ax.xaxis.label, cb_ax.yaxis.label, cb_ax.title]
        ):
            lbl.set_fontfamily(font_chain)
            lbl.set_color(resolved.ink_color)


def style_existing_axes(
    ax: maxes.Axes,
    preset: str | ThemePreset | None = None,
    *,
    precise: bool | None = None,
) -> maxes.Axes:
    """Applies preset fonts, ink colors, and sketch parameters onto an Axes.

    Useful when callers pass pre-created ``fig, ax = plt.subplots(...)`` from
    outside an ``xkcd_style()`` context so ticks, labels, spines, legends,
    attached colorbars, and figure suptitles match uniformly in the same
    comic-style typeface and palette.

    Args:
      ax: Target Matplotlib ``Axes`` (mutated in place).
      preset: Preset name or ``ThemePreset`` to apply.
      precise: Optional quantitative straight-line override for axis spines.

    Returns:
      The updated ``Axes`` instance.
    """
    resolved = get_preset(preset)
    font_chain = fonts.resolve_font_chain(_resolve_active_font(resolved))
    prepare_figure_canvas(ax, preset=resolved)
    if ax.figure is not None:
        _style_figure_titles(ax.figure, resolved, font_chain)
    use_precise = is_precise_mode() if precise is None else bool(precise)
    spine_sketch = (
        (0.0, 0.0, 0.0)
        if use_precise
        else (
            resolved.sketch_scale,
            resolved.sketch_length,
            resolved.sketch_randomness,
        )
    )
    for spine in ax.spines.values():
        spine.set_linewidth(resolved.linewidth)
        spine.set_edgecolor(resolved.ink_color)
        spine.set_sketch_params(*spine_sketch)
    ax.tick_params(
        colors=resolved.ink_color,
        labelcolor=resolved.ink_color,
        width=max(1.0, resolved.linewidth * 0.8),
        labelsize=resolved.font_size,
    )
    _straighten_axis_gridlines(ax)
    for label_artist in (
        list(ax.get_xticklabels())
        + list(ax.get_yticklabels())
        + [
            ax.xaxis.label,
            ax.yaxis.label,
            ax.xaxis.get_offset_text(),
            ax.yaxis.get_offset_text(),
            ax.title,
        ]
    ):
        label_artist.set_fontfamily(font_chain)
        label_artist.set_color(resolved.ink_color)
    _style_axes_legend(ax, resolved, font_chain)
    _style_attached_colorbars(ax, resolved, font_chain)
    return ax


def apply_xkcd_spines(
    ax: maxes.Axes,
    ink_color: str | None = None,
    show_top: bool = False,
    show_right: bool = False,
    linewidth: float = 1.6,
    preset: str | ThemePreset | None = "classic",
) -> maxes.Axes:
    """Configures crisp xkcd-style axis spines and consistent ticks on an Axes.

    Args:
      ax: Target Matplotlib ``Axes``.
      ink_color: Optional stroke color; keeps existing spine color if ``None``.
      show_top: Whether to keep the top spine visible.
      show_right: Whether to keep the right spine visible.
      linewidth: Spine stroke width in points.
      preset: Optional preset used to align existing ticks and fonts.

    Returns:
      The modified ``Axes`` instance.
    """
    if preset is not None:
        style_existing_axes(ax, preset=preset)
    else:
        _straighten_axis_gridlines(ax)
    ax.spines["top"].set_visible(show_top)
    ax.spines["right"].set_visible(show_right)
    for side in ("bottom", "left", "top", "right"):
        spine = ax.spines[side]
        spine.set_linewidth(linewidth)
        if ink_color is not None:
            spine.set_edgecolor(ink_color)
    return ax
