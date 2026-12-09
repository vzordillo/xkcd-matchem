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
"""Theme-adaptive parchment/vellum scroll cards with ruled word-wrapping."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import re
import textwrap
from typing import Any

from matplotlib import axes as maxes
from matplotlib import colors as mcolors
from matplotlib import figure
from matplotlib import patches
from matplotlib import pyplot as plt
import numpy as np

from xkcd_matchem.core import exceptions
from xkcd_matchem.style import fonts
from xkcd_matchem.style import patterns
from xkcd_matchem.style import theme


PARCHMENT_LIGHT = "#F6ECD4"
PARCHMENT_ROLLER = "#E2C896"
PARCHMENT_SHADOW = "#C9A86C"
PARCHMENT_INK = "#3A2618"

_DEFAULT_SCROLL_TRIPLE = (PARCHMENT_LIGHT, PARCHMENT_ROLLER, PARCHMENT_INK)
_GRID_LINE_STYLES = (
    "lines",
    "ruled",
    "grid",
    "graph",
    "dots",
    "dotgrid",
    "blueprint",
)
_SQUARE_GRID_STYLES = ("grid", "graph", "dots", "dotgrid", "blueprint")
_MATH_OR_WORD_RE = re.compile(r"[^\s$]*\$[^$]+\$[^\s$]*|\S+")
_TEX_CMD_RE = re.compile(r"\\[a-zA-Z]+")


@dataclasses.dataclass(frozen=True)
class _ScrollPalette:
    """Resolved theme-adaptive colors for parchment, rollers, rules, & ink."""

    parchment: str
    roller: str
    shadow: str
    ink: str
    rule: str
    subtitle: str
    accent: str
    font_family: str = "Patrick Hand"


def _resolve_scroll_palette(
    preset: str | theme.ThemePreset = "classic",
    scroll_colors: tuple[str, str, str] | None = None,
) -> _ScrollPalette:
    """Resolves WCAG-compliant scroll colors across light, dark, & blueprint."""
    preset_obj = theme.get_preset(preset)
    is_default = (
        scroll_colors is None or tuple(scroll_colors) == _DEFAULT_SCROLL_TRIPLE
    )
    bg_hex = preset_obj.axes_facecolor.strip().lower()
    is_blueprint = (
        preset_obj.name.strip().lower() == "blueprint"
        or bg_hex == patterns.BLUEPRINT_BG.lower()
    )
    is_dark = theme.is_dark_background(preset_obj.axes_facecolor)

    if not is_default and scroll_colors is not None:
        parch = scroll_colors[0]
        roller = scroll_colors[1]
        dark_p = theme.is_dark_background(parch)
        shad = "#0D131A" if dark_p else PARCHMENT_SHADOW
        ink = theme.ensure_wcag_color(scroll_colors[2], parch, min_ratio=4.5)
        rule = "#8FA8C0" if dark_p else "#A68452"
        sub_seed = "#CBD5E1" if dark_p else "#6D5039"
        acc_seed = "#F2C14E" if dark_p else "#9E3A26"
        return _ScrollPalette(
            parchment=parch,
            roller=roller,
            shadow=shad,
            ink=ink,
            rule=rule,
            subtitle=theme.ensure_wcag_color(sub_seed, parch, min_ratio=4.5),
            accent=theme.ensure_wcag_color(acc_seed, parch, min_ratio=4.5),
        )

    if is_blueprint:
        parch = theme.blend_colors(preset_obj.axes_facecolor, "#FFFFFF", 0.08)
        roller = theme.blend_colors(preset_obj.axes_facecolor, "#56B4E9", 0.24)
        return _ScrollPalette(
            parchment=parch,
            roller=roller,
            shadow="#0A1E34",
            ink=theme.ensure_wcag_color(
                preset_obj.ink_color, parch, min_ratio=4.5
            ),
            rule=patterns.BLUEPRINT_GRID,
            subtitle=theme.ensure_wcag_color("#B8D9F2", parch, min_ratio=4.5),
            accent=theme.ensure_wcag_color("#7FD3FF", parch, min_ratio=4.5),
        )

    if is_dark:
        parch = theme.blend_colors(preset_obj.axes_facecolor, "#EADDC4", 0.09)
        roller = theme.blend_colors(preset_obj.axes_facecolor, "#C9A86C", 0.24)
        return _ScrollPalette(
            parchment=parch,
            roller=roller,
            shadow="#0E0F11",
            ink=theme.ensure_wcag_color(
                preset_obj.ink_color, parch, min_ratio=4.5
            ),
            rule="#94A3B8",
            subtitle=theme.ensure_wcag_color("#CBD5E1", parch, min_ratio=4.5),
            accent=theme.ensure_wcag_color("#F2C14E", parch, min_ratio=4.5),
        )

    return _ScrollPalette(
        parchment=PARCHMENT_LIGHT,
        roller=PARCHMENT_ROLLER,
        shadow=PARCHMENT_SHADOW,
        ink=theme.ensure_wcag_color(
            PARCHMENT_INK, PARCHMENT_LIGHT, min_ratio=4.5
        ),
        rule="#A68452",
        subtitle=theme.ensure_wcag_color(
            "#6D5039", PARCHMENT_LIGHT, min_ratio=4.5
        ),
        accent=theme.ensure_wcag_color(
            "#9E3A26", PARCHMENT_LIGHT, min_ratio=4.5
        ),
    )


def normalize_mathtext_macros(text: str) -> str:
    r"""Normalizes LaTeX shorthands (``\le``, ``\ge``) for Matplotlib."""
    if "$" not in text:
        return text
    text = re.sub(r"\\le(?![a-zA-Z])", r"\\leq", text)
    return re.sub(r"\\ge(?![a-zA-Z])", r"\\geq", text)


_normalize_mathtext_macros = normalize_mathtext_macros


def _visual_token_len(token: str) -> int:
    """Estimates rendered character width of plain or ``$...$`` math tokens."""
    if len(token) >= 2 and token.startswith("$") and token.endswith("$"):
        inner = token[1:-1]
        inner = _TEX_CMD_RE.sub("X", inner)
        inner = inner.replace("{", "").replace("}", "").replace(" ", "")
        return max(1, len(inner))
    return len(token)


def compute_scroll_max_chars(
    inner_width_mm: float,
    fontsize: float = 10.5,
    *,
    x_text: float = 0.04,
    right_margin: float = 0.045,
) -> int:
    """Computes safe character budget per line from physical scroll width."""
    span_frac = max(0.22, 1.0 - float(right_margin) - float(x_text))
    avail_mm = max(8.0, float(inner_width_mm) * span_frac)
    avail_pt = avail_mm * (72.0 / 25.4)
    char_pt = max(2.5, 0.53 * float(fontsize))
    return max(10, int(avail_pt // char_pt))


def wrap_scroll_text(text: str, max_chars: int) -> list[str]:
    """Word-wraps ``text`` to ``max_chars`` without splitting ``$...$`` math."""
    norm = _normalize_mathtext_macros(str(text))
    limit = max(8, int(max_chars))
    if not norm:
        return [""]

    out_lines: list[str] = []
    for raw_para in norm.splitlines() or [""]:
        para = raw_para.strip()
        if not para:
            out_lines.append("")
            continue
        tokens = _MATH_OR_WORD_RE.findall(para)
        cur_tokens: list[str] = []
        cur_len = 0
        for tok in tokens:
            t_len = _visual_token_len(tok)
            is_math = tok.startswith("$") and tok.endswith("$")
            if not is_math and t_len > limit:
                if cur_tokens:
                    out_lines.append(" ".join(cur_tokens))
                    cur_tokens = []
                    cur_len = 0
                chunks = textwrap.wrap(
                    tok,
                    width=limit,
                    break_long_words=True,
                    break_on_hyphens=False,
                )
                out_lines.extend(chunks[:-1])
                cur_tokens = [chunks[-1]]
                cur_len = len(chunks[-1])
                continue
            sep = 1 if cur_tokens else 0
            if cur_tokens and (cur_len + sep + t_len) > limit:
                out_lines.append(" ".join(cur_tokens))
                cur_tokens = [tok]
                cur_len = t_len
            else:
                cur_tokens.append(tok)
                cur_len += sep + t_len
        if cur_tokens:
            out_lines.append(" ".join(cur_tokens))
    return out_lines or [""]


def _estimate_axes_width_mm(ax: maxes.Axes) -> float:
    """Estimates physical width in millimeters of an arbitrary ``Axes``."""
    fig = ax.get_figure()
    pos = ax.get_position()
    if fig is not None and hasattr(fig, "get_size_inches"):
        fw_in = float(fig.get_size_inches()[0])
        return max(15.0, fw_in * float(pos.width) * 25.4)
    return 95.0


def _axes_bg_hex(ax: maxes.Axes, fallback: str = PARCHMENT_LIGHT) -> str:
    """Resolves hex background color of ``ax`` for WCAG contrast clamping."""
    try:
        return mcolors.to_hex(ax.get_facecolor())
    except ValueError:
        return fallback


def _normalize_grid_style(style: str | None) -> str | None:
    """Returns canonical lowercase grid style or ``None`` when disabled."""
    if style is None:
        return None
    key = style.strip().lower()
    if not key or key == "none":
        return None
    return key


def _resolve_scroll_grid_spacing(
    style: str | None,
    inner_size_mm: tuple[float, float],
    grid_spacing: float | None,
    min_rows: int = 0,
    square_grid: bool = True,
) -> tuple[float | None, float | None]:
    """Computes notebook-scale ``(spacing_y, spacing_x)`` for a scroll Axes."""
    key = _normalize_grid_style(style)
    if key is None or key not in _GRID_LINE_STYLES:
        return None, None
    ax_w_mm, ax_h_mm = (
        max(float(inner_size_mm[0]), 10.0),
        max(float(inner_size_mm[1]), 10.0),
    )
    if grid_spacing is not None:
        step_y = max(0.03, min(0.25, float(grid_spacing)))
    else:
        target_mm = 7.4 if key in ("lines", "ruled") else 6.0
        n_slots = max(5, min_rows + 1, round(ax_h_mm / target_mm))
        n_slots = min(n_slots, 24)
        step_y = 1.0 / float(n_slots)

    step_x: float | None = None
    if key in _SQUARE_GRID_STYLES and square_grid:
        pitch_mm = max(step_y * ax_h_mm, 1.5)
        n_cols = max(4, min(36, round(ax_w_mm / pitch_mm)))
        step_x = 1.0 / float(n_cols)
    return step_y, step_x


def _writable_line_ys(
    raw_ys: np.ndarray,
    step_y: float | None,
) -> tuple[float, ...]:
    """Drops cramped top-edge slivers so every notebook line has headroom."""
    if raw_ys.size == 0:
        return ()
    if step_y is None:
        return tuple(float(y) for y in raw_ys)
    min_headroom = 0.65 * float(step_y)
    kept = [float(y) for y in raw_ys if (1.0 - float(y)) >= min_headroom]
    return tuple(kept) if kept else tuple(float(y) for y in raw_ys)


def _baseline_lift(line_ys: Sequence[float], offset: float | None) -> float:
    """Computes subtle upward baseline lift above a notebook rule line."""
    if offset is not None:
        return float(offset)
    if len(line_ys) >= 2:
        step_y = abs(float(line_ys[0]) - float(line_ys[1]))
    elif len(line_ys) == 1:
        step_y = min(float(line_ys[0]), 1.0 - float(line_ys[0]))
    else:
        step_y = 0.08
    return min(0.014, max(0.005, 0.08 * step_y))


def _resolve_horizontal_columns(
    grid_xs: Sequence[float],
    margin_line: bool,
    has_bullet: bool,
    col: int = 0,
) -> tuple[float, float]:
    """Computes ``(x_prefix, x_text)`` snapped to grid columns or margins."""
    if grid_xs:
        xs = [float(x) for x in grid_xs]
        idx = max(0, min(int(col), len(xs) - 1))
        x_start = xs[idx]
        if not has_bullet:
            return x_start, x_start
        x_pref = x_start if x_start <= 0.14 or col > 0 else 0.025
        min_text_x = x_pref + 0.095
        x_txt = next((x for x in xs if x >= min_text_x), min_text_x)
        return x_pref, x_txt
    if margin_line:
        x_base = 0.135 + max(0, int(col)) * 0.08
        if has_bullet:
            return x_base, x_base + 0.115
        return x_base, x_base
    indent = max(0, int(col)) * 0.08
    if has_bullet:
        return 0.03 + indent, 0.13 + indent
    return 0.04 + indent, 0.04 + indent


def _prepare_text_axes(ax: maxes.Axes) -> None:
    """Configures a scroll Axes cleanly for notebook text and list entries."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


@dataclasses.dataclass
class ScrollCard:
    """Theme-adaptive parchment/vellum scroll card owning a child ``Axes``.

    Provides notebook-style line and grid helpers (``line_y``, ``grid_x``,
    ``write_line``, ``write_lines``, ``write_checklist``) with automatic
    physical-width word wrapping and dynamic grid management
    (``set_background_grid``, ``clear_background_grid``).

    Attributes:
      axes: Child Matplotlib ``Axes`` inside the unrolled parchment area.
      x_mm: Left position in millimeters.
      y_mm: Top position in millimeters.
      w_mm: Total scroll width in millimeters.
      h_mm: Total scroll height in millimeters.
      orientation: ``"portrait"`` (top/bottom rollers) or ``"landscape"``
        (left/right rollers).
      title: Optional banner heading inside the scroll.
      background_grid: Active background pattern key or ``None`` for plain
        parchment.
      grid_spacing: Active vertical grid/rule spacing in axes-fraction units.
      line_ys: Top-to-bottom horizontal line coordinates in axes fraction.
      grid_xs: Left-to-right vertical grid coordinates in axes fraction.
      margin_line: Whether a ruled notebook left margin line is active.
      inner_size_mm: Inner ``Axes`` physical ``(width_mm, height_mm)``.
      ink_color: Primary text and rule ink color.
    """

    axes: maxes.Axes
    x_mm: float
    y_mm: float
    w_mm: float
    h_mm: float
    orientation: str = "portrait"
    title: str | None = None
    background_grid: str | None = None
    grid_spacing: float | None = None
    line_ys: tuple[float, ...] = ()
    grid_xs: tuple[float, ...] = ()
    margin_line: bool = False
    inner_size_mm: tuple[float, float] = (100.0, 100.0)
    ink_color: str = PARCHMENT_INK
    _palette: _ScrollPalette = dataclasses.field(
        default_factory=lambda: _resolve_scroll_palette("classic"),
        repr=False,
    )

    @property
    def font_family(self) -> str:
        """Returns resolved preset font family for post-context writes."""
        return self._palette.font_family

    @property
    def parchment_color(self) -> str:
        """Returns resolved sheet background hex color."""
        return self._palette.parchment

    @property
    def roller_color(self) -> str:
        """Returns resolved cylinder roller hex color."""
        return self._palette.roller

    @property
    def accent_color(self) -> str:
        """Returns resolved WCAG-compliant bullet/marker accent color."""
        return self._palette.accent

    @property
    def rule_color(self) -> str:
        """Returns resolved ruled/grid line stroke color."""
        return self._palette.rule

    def line_y(self, row: int) -> float:
        """Returns the axes-fraction ``y`` coordinate of notebook line ``row``.

        Row ``0`` is the topmost writable ruled/grid line, increasing downward.
        """
        idx = int(row)
        if self.line_ys:
            if 0 <= idx < len(self.line_ys):
                return self.line_ys[idx]
            step = (
                abs(self.line_ys[0] - self.line_ys[1])
                if len(self.line_ys) >= 2
                else (self.grid_spacing or 0.10)
            )
            if idx < 0:
                return self.line_ys[0] - idx * step
            return max(
                0.04, self.line_ys[-1] - (idx - len(self.line_ys) + 1) * step
            )
        step = self.grid_spacing or 0.12
        return max(0.05, 0.88 - idx * step)

    def grid_x(self, col: int = 0) -> float:
        """Returns the axes-fraction ``x`` coordinate of grid column ``col``."""
        idx = max(0, int(col))
        if self.grid_xs:
            if idx < len(self.grid_xs):
                return self.grid_xs[idx]
            step = (
                self.grid_xs[1] - self.grid_xs[0]
                if len(self.grid_xs) >= 2
                else 0.08
            )
            return min(
                0.96, self.grid_xs[-1] + (idx - len(self.grid_xs) + 1) * step
            )
        base = 0.135 if self.margin_line else 0.04
        return min(0.96, base + idx * 0.08)

    def max_chars_for(
        self,
        fontsize: float = 10.5,
        *,
        has_bullet: bool = False,
        col: int = 0,
        x: float | None = None,
    ) -> int:
        """Computes dynamic wrapping column width for ``self.inner_size_mm``."""
        if x is not None:
            x_txt = float(x) + (0.10 if has_bullet else 0.0)
        else:
            _, x_txt = _resolve_horizontal_columns(
                self.grid_xs, self.margin_line, has_bullet, col=col
            )
        return compute_scroll_max_chars(
            self.inner_size_mm[0], fontsize=fontsize, x_text=x_txt
        )

    def set_background_grid(
        self,
        style: str | None,
        *,
        spacing: float | None = None,
        color: str | None = None,
        alpha: float = 0.38,
        margin_line: bool = False,
        square_grid: bool = True,
        sketch: tuple[float, float, float] | bool = True,
    ) -> ScrollCard:
        """Applies, switches, or removes (``None`` / ``"none"``) the grid."""
        key = _normalize_grid_style(style)
        if key is None:
            patterns.clear_background_grid(self.axes)
            self.background_grid = None
            self.grid_spacing = None
            self.line_ys = ()
            self.grid_xs = ()
            self.margin_line = False
            return self
        step_y, step_x = _resolve_scroll_grid_spacing(
            key,
            self.inner_size_mm,
            spacing,
            square_grid=square_grid,
        )
        eff_y = 0.08 if step_y is None else step_y
        eff_col = self.rule_color if color is None else color
        patterns.apply_background_grid(
            self.axes,
            style=key,
            color=eff_col,
            alpha=alpha,
            spacing=eff_y,
            spacing_x=step_x,
            margin_line=margin_line,
            sketch=sketch,
        )
        raw_xs, raw_ys = patterns.compute_background_grid_coords(
            key, spacing=eff_y, spacing_x=step_x
        )
        self.background_grid = key
        self.grid_spacing = step_y
        self.line_ys = _writable_line_ys(raw_ys, step_y)
        self.grid_xs = tuple(float(x) for x in raw_xs)
        self.margin_line = bool(margin_line and key in ("lines", "ruled"))
        return self

    def clear_background_grid(self) -> ScrollCard:
        """Removes all background lines, grids, or dots from the scroll."""
        return self.set_background_grid(None)

    def write_line(
        self,
        row: int,
        text: str,
        *,
        col: int = 0,
        x: float | None = None,
        prefix: str | None = None,
        color: str | None = None,
        accent_color: str | None = None,
        fontsize: float = 10.5,
        align_to_grid: bool = True,
        baseline_offset: float | None = None,
        auto_wrap: bool = True,
        max_chars: int | None = None,
    ) -> maxes.Axes:
        """Writes a text entry starting on line ``row`` with auto-wrapping."""
        _prepare_text_axes(self.axes)
        use_base = align_to_grid and bool(self.line_ys)
        va = "baseline" if use_base else "center"
        x_pref, x_txt = _resolve_horizontal_columns(
            self.grid_xs if align_to_grid else (),
            self.margin_line,
            bool(prefix),
            col=col,
        )
        if x is not None:
            x_pref = float(x)
            x_txt = float(x) + (0.10 if prefix else 0.0)

        bg_hex = _axes_bg_hex(self.axes, self.parchment_color)
        ink = theme.ensure_wcag_color(
            self.ink_color if color is None else color, bg_hex, min_ratio=4.5
        )
        acc = theme.ensure_wcag_color(
            self.accent_color if accent_color is None else accent_color,
            bg_hex,
            min_ratio=4.5,
        )
        wrapped = (
            wrap_scroll_text(
                text,
                int(max_chars)
                if max_chars is not None
                else compute_scroll_max_chars(
                    self.inner_size_mm[0], fontsize=fontsize, x_text=x_txt
                ),
            )
            if auto_wrap
            else [normalize_mathtext_macros(str(text))]
        )
        ys = _resolve_row_sequence_ys(
            int(row),
            len(wrapped),
            self.line_ys,
            self.grid_spacing,
            _baseline_lift(self.line_ys, baseline_offset) if use_base else 0.0,
        )
        if prefix:
            self.axes.text(
                x_pref,
                ys[0],
                prefix,
                fontsize=fontsize,
                fontfamily=self.font_family,
                color=acc,
                va=va,
            )
        for line_txt, y_pos in zip(wrapped, ys, strict=True):
            self.axes.text(
                x_txt,
                y_pos,
                line_txt,
                fontsize=fontsize,
                fontfamily=self.font_family,
                color=ink,
                va=va,
            )
        return self.axes

    def write_lines(
        self,
        items: Sequence[str | tuple[str, str]],
        *,
        start_line: int = 0,
        line_stride: int = 1,
        col: int = 0,
        bullet: str | None = "check",
        ink_color: str | None = None,
        accent_color: str | None = None,
        fontsize: float = 10.5,
        align_to_grid: bool = True,
        auto_wrap: bool = True,
        max_chars: int | None = None,
    ) -> maxes.Axes:
        """Writes wrapped notebook lines or bulleted entries on the scroll."""
        return render_scroll_list(
            self.axes,
            items,
            bullet=bullet,
            ink_color=self.ink_color if ink_color is None else ink_color,
            accent_color=(
                self.accent_color if accent_color is None else accent_color
            ),
            fontsize=fontsize,
            align_to_grid=align_to_grid,
            line_ys=self.line_ys if align_to_grid else None,
            grid_xs=self.grid_xs if align_to_grid else None,
            start_line=start_line,
            line_stride=line_stride,
            col=col,
            margin_line=self.margin_line,
            auto_wrap=auto_wrap,
            max_chars=max_chars,
            inner_width_mm=self.inner_size_mm[0],
            bg_color=self.parchment_color,
            font_family=self.font_family,
        )

    def write_checklist(
        self,
        items: Sequence[
            str | tuple[str, str] | tuple[str, bool] | Mapping[str, Any]
        ],
        *,
        checked: Sequence[bool] | bool = False,
        start_line: int = 0,
        line_stride: int = 1,
        col: int = 0,
        ink_color: str | None = None,
        accent_color: str | None = None,
        fontsize: float = 10.5,
        align_to_grid: bool = True,
        auto_wrap: bool = True,
        max_chars: int | None = None,
    ) -> maxes.Axes:
        """Writes a ruled ``[ ]`` / ``[x]`` checklist with word-wrapping."""
        parsed_texts: list[str] = []
        parsed_checks: list[bool] = []
        default_chk_seq = (
            list(checked) if isinstance(checked, Sequence) else None
        )
        for idx, entry in enumerate(items):
            fallback_chk = (
                bool(default_chk_seq[idx])
                if (default_chk_seq is not None and idx < len(default_chk_seq))
                else (bool(checked) if isinstance(checked, bool) else False)
            )
            if isinstance(entry, Mapping):
                lbl = str(entry.get("text", entry.get("label", "")))
                det = str(entry.get("detail", "")).strip()
                txt = f"{lbl}:  {det}" if (lbl and det) else (lbl or det)
                is_chk = bool(entry.get("checked", fallback_chk))
            elif (
                isinstance(entry, tuple)
                and len(entry) == 2
                and isinstance(entry[1], bool)
            ):
                txt = str(entry[0])
                is_chk = bool(entry[1])
            elif isinstance(entry, tuple) and len(entry) == 2:
                txt = f"{entry[0]}:  {entry[1]}"
                is_chk = fallback_chk
            else:
                txt = str(entry)
                is_chk = fallback_chk
            parsed_texts.append(txt)
            parsed_checks.append(is_chk)

        prefixes = ["[x]" if flag else "[ ]" for flag in parsed_checks]
        return _render_wrapped_entries(
            self.axes,
            parsed_texts,
            prefixes=prefixes,
            ink_color=self.ink_color if ink_color is None else ink_color,
            accent_color=(
                self.accent_color if accent_color is None else accent_color
            ),
            fontsize=fontsize,
            align_to_grid=align_to_grid,
            line_ys=self.line_ys if align_to_grid else None,
            grid_xs=self.grid_xs if align_to_grid else None,
            start_line=start_line,
            line_stride=line_stride,
            col=col,
            margin_line=self.margin_line,
            baseline_offset=None,
            auto_wrap=auto_wrap,
            max_chars=max_chars,
            inner_width_mm=self.inner_size_mm[0],
            bg_color=self.parchment_color,
            font_family=self.font_family,
        )


def _resolve_row_sequence_ys(
    start_row: int,
    n_rows: int,
    line_ys: Sequence[float],
    grid_spacing: float | None,
    lift: float,
) -> list[float]:
    """Resolves non-overflowing y coordinates for ``n_rows`` starting at row."""
    if n_rows <= 0:
        return []
    if line_ys:
        lines = [float(y) for y in line_ys]
        step = (
            abs(lines[0] - lines[1])
            if len(lines) >= 2
            else (grid_spacing or 0.10)
        )
        raw: list[float] = []
        for k in range(n_rows):
            r_idx = start_row + k
            if 0 <= r_idx < len(lines):
                y_val = lines[r_idx]
            elif r_idx < 0:
                y_val = lines[0] - r_idx * step
            else:
                y_val = lines[-1] - (r_idx - len(lines) + 1) * step
            raw.append(y_val + lift)
        if raw[-1] < 0.05 and n_rows > 1:
            top_y = min(0.92, max(raw[0], 0.20))
            return [float(v) for v in np.linspace(top_y, 0.06, n_rows)]
        return [max(0.05, y_v) for y_v in raw]

    step_f = grid_spacing or 0.11
    y0 = max(0.14, 0.88 - start_row * step_f)
    raw_f = [y0 - k * step_f for k in range(n_rows)]
    if raw_f[-1] < 0.06 and n_rows > 1:
        return [float(v) for v in np.linspace(y0, 0.06, n_rows)]
    return [max(0.06, y_v) for y_v in raw_f]


def _draw_spiral_cap(
    ax: maxes.Axes,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    ink_color: str,
    roller_color: str,
    sw: theme.StrokeHierarchy,
    zorder: float,
) -> None:
    """Draws a rolled spiral end-cap on one tip of a parchment cylinder."""
    cap = patches.Ellipse(
        (cx, cy),
        width=2.0 * rx,
        height=2.0 * ry,
        facecolor=roller_color,
        edgecolor=ink_color,
        linewidth=sw.overlay,
        zorder=zorder,
    )
    ax.add_patch(cap)
    theta = np.linspace(0.0, 3.6 * np.pi, 36)
    frac = theta / (3.6 * np.pi)
    sx = cx + 0.72 * rx * frac * np.cos(theta)
    sy = cy + 0.72 * ry * frac * np.sin(theta)
    ax.plot(sx, sy, color=ink_color, linewidth=sw.guide, zorder=zorder + 0.2)


def _draw_portrait_scroll_art(
    overlay: maxes.Axes,
    geom: tuple[float, float, float, float, float],
    colors: tuple[str, str, str, str],
    sw: theme.StrokeHierarchy,
) -> tuple[float, float, float, float]:
    """Draws portrait scroll body + top/bottom rollers, returning inner box."""
    x_mm, y_mm, w_mm, h_mm, roll_t = geom
    parch, roll_col, shad_col, ink = colors
    inset = min(4.5, 0.055 * w_mm)
    px = x_mm + inset
    pw = w_mm - 2.0 * inset
    py = y_mm + 0.6 * roll_t
    ph = h_mm - 1.2 * roll_t

    ys_edge = np.linspace(py, py + ph, 24)
    wave_l = px + 0.55 * np.sin(np.linspace(0.0, 2.5 * np.pi, 24))
    wave_r = (px + pw) + 0.55 * np.cos(np.linspace(0.0, 2.2 * np.pi, 24))
    poly_pts = np.vstack(
        [
            np.column_stack([wave_l, ys_edge]),
            np.column_stack([wave_r[::-1], ys_edge[::-1]]),
        ]
    )
    overlay.add_patch(
        patches.Polygon(
            poly_pts,
            closed=True,
            facecolor=parch,
            edgecolor=ink,
            linewidth=sw.frame,
            zorder=2,
        )
    )
    for sy in (py + 0.4 * roll_t, py + ph - 0.85 * roll_t):
        overlay.add_patch(
            patches.Rectangle(
                (px + 0.8, sy),
                pw - 1.6,
                0.48 * roll_t,
                facecolor=shad_col,
                edgecolor="none",
                alpha=0.35,
                zorder=2.4,
            )
        )
    for ry_top in (y_mm, y_mm + h_mm - roll_t):
        overlay.add_patch(
            patches.FancyBboxPatch(
                (x_mm + 1.8, ry_top),
                w_mm - 3.6,
                roll_t,
                boxstyle="round,pad=0.1,rounding_size=1.4",
                facecolor=roll_col,
                edgecolor=ink,
                linewidth=sw.frame,
                zorder=3,
            )
        )
        cy = ry_top + 0.5 * roll_t
        cap_rx = min(2.4, 0.34 * roll_t)
        cap_ry = 0.5 * roll_t
        _draw_spiral_cap(
            overlay, x_mm + 1.8, cy, cap_rx, cap_ry, ink, roll_col, sw, 3.3
        )
        _draw_spiral_cap(
            overlay,
            x_mm + w_mm - 1.8,
            cy,
            cap_rx,
            cap_ry,
            ink,
            roll_col,
            sw,
            3.3,
        )
    return (px + 2.5, y_mm + roll_t + 2.2, pw - 5.0, h_mm - 2.0 * roll_t - 4.4)


def _draw_landscape_scroll_art(
    overlay: maxes.Axes,
    geom: tuple[float, float, float, float, float],
    colors: tuple[str, str, str, str],
    sw: theme.StrokeHierarchy,
) -> tuple[float, float, float, float]:
    """Draws landscape scroll body + left/right rollers, returning inner box."""
    x_mm, y_mm, w_mm, h_mm, roll_t = geom
    parch, roll_col, shad_col, ink = colors
    inset = min(4.2, 0.065 * h_mm)
    px = x_mm + 0.6 * roll_t
    pw = w_mm - 1.2 * roll_t
    py = y_mm + inset
    ph = h_mm - 2.0 * inset

    xs_edge = np.linspace(px, px + pw, 26)
    wave_t = py + 0.50 * np.sin(np.linspace(0.0, 2.8 * np.pi, 26))
    wave_b = (py + ph) + 0.50 * np.cos(np.linspace(0.0, 2.4 * np.pi, 26))
    poly_pts = np.vstack(
        [
            np.column_stack([xs_edge, wave_t]),
            np.column_stack([xs_edge[::-1], wave_b[::-1]]),
        ]
    )
    overlay.add_patch(
        patches.Polygon(
            poly_pts,
            closed=True,
            facecolor=parch,
            edgecolor=ink,
            linewidth=sw.frame,
            zorder=2,
        )
    )
    for sx in (px + 0.4 * roll_t, px + pw - 0.85 * roll_t):
        overlay.add_patch(
            patches.Rectangle(
                (sx, py + 0.8),
                0.48 * roll_t,
                ph - 1.6,
                facecolor=shad_col,
                edgecolor="none",
                alpha=0.35,
                zorder=2.4,
            )
        )
    for rx_left in (x_mm, x_mm + w_mm - roll_t):
        overlay.add_patch(
            patches.FancyBboxPatch(
                (rx_left, y_mm + 1.8),
                roll_t,
                h_mm - 3.6,
                boxstyle="round,pad=0.1,rounding_size=1.4",
                facecolor=roll_col,
                edgecolor=ink,
                linewidth=sw.frame,
                zorder=3,
            )
        )
        cx = rx_left + 0.5 * roll_t
        cap_rx = 0.5 * roll_t
        cap_ry = min(2.4, 0.34 * roll_t)
        _draw_spiral_cap(
            overlay, cx, y_mm + 1.8, cap_rx, cap_ry, ink, roll_col, sw, 3.3
        )
        _draw_spiral_cap(
            overlay,
            cx,
            y_mm + h_mm - 1.8,
            cap_rx,
            cap_ry,
            ink,
            roll_col,
            sw,
            3.3,
        )
    return (x_mm + roll_t + 2.5, py + 2.2, w_mm - 2.0 * roll_t - 5.0, ph - 4.4)


def _compute_row_slots_ys(
    row_indices: Sequence[int],
    line_ys: Sequence[float] | None,
    align_to_grid: bool,
    baseline_offset: float | None,
) -> tuple[list[float], str]:
    """Computes y-coordinates and ``va`` for arbitrary ``row_indices``."""
    n_tot = len(row_indices)
    if n_tot == 0:
        return [], "center"
    if align_to_grid and line_ys:
        lines = [float(y) for y in line_ys]
        step = (
            abs(lines[0] - lines[1])
            if len(lines) >= 2
            else max(0.07, 1.0 / max(n_tot + 1, 2))
        )
        lift = _baseline_lift(lines, baseline_offset)
        ys_out: list[float] = []
        for row in row_indices:
            if 0 <= row < len(lines):
                y_rule = lines[row]
            elif row < 0:
                y_rule = lines[0] - row * step
            else:
                y_rule = lines[-1] - (row - len(lines) + 1) * step
            ys_out.append(y_rule + lift)
        if ys_out[-1] < 0.05 and n_tot > 1:
            top_y = min(0.92, max(ys_out[0], 0.22))
            span = top_y - 0.06
            max_r = max(row_indices[-1] - row_indices[0], 1)
            ys_out = [
                top_y - ((r_i - row_indices[0]) / float(max_r)) * span
                for r_i in row_indices
            ]
        return ys_out, "baseline"
    if n_tot > 1:
        max_r = max(row_indices[-1] - row_indices[0], 1)
        return [
            0.86 - ((r_i - row_indices[0]) / float(max_r)) * 0.74
            for r_i in row_indices
        ], "center"
    return [0.75], "center"


_BULLET_MARKERS: dict[str, str] = {
    "check": "[ ]",
    "checked": "[x]",
    "dot": "*",
    "star": "+",
}


def _format_list_entry(entry: str | tuple[str, str]) -> str:
    """Formats a scroll list item string or ``(heading, detail)`` pair."""
    if isinstance(entry, tuple):
        return f"{entry[0]}:  {entry[1]}"
    return str(entry)


def _expand_wrapped_rows(
    texts: Sequence[str],
    prefixes: Sequence[str | None],
    *,
    start_line: int,
    line_stride: int,
    auto_wrap: bool,
    budget: int,
) -> tuple[list[int], list[str | None], list[str]]:
    """Expands items into ``(row_indices, row_prefixes, row_texts)``."""
    stride = max(1, int(line_stride))
    cur_row = int(start_line)
    row_indices: list[int] = []
    row_prefixes: list[str | None] = []
    row_texts: list[str] = []
    for txt, pref in zip(texts, prefixes, strict=True):
        lines = (
            wrap_scroll_text(txt, budget)
            if auto_wrap
            else [_normalize_mathtext_macros(str(txt))]
        )
        for line_idx, line_str in enumerate(lines):
            row_indices.append(cur_row + line_idx)
            row_prefixes.append(pref if line_idx == 0 else None)
            row_texts.append(line_str)
        cur_row += len(lines) - 1 + stride
    return row_indices, row_prefixes, row_texts


def _paint_wrapped_rows(
    ax: maxes.Axes,
    x_cols: tuple[float, float],
    row_prefs: Sequence[str | None],
    row_txts: Sequence[str],
    ys: Sequence[float],
    *,
    va: str,
    fontsize: float,
    ink_color: str,
    accent_color: str,
    bg_color: str | None,
    font_family: str | None = None,
) -> None:
    """Paints WCAG-contrasted prefixes and wrapped lines onto ``ax``."""
    eff_bg = _axes_bg_hex(ax) if bg_color is None else bg_color
    eff_font = font_family or fonts.get_default_font() or "Patrick Hand"
    safe_ink = theme.ensure_wcag_color(ink_color, eff_bg, min_ratio=4.5)
    safe_acc = theme.ensure_wcag_color(accent_color, eff_bg, min_ratio=4.5)
    for pref, line_txt, y_pos in zip(row_prefs, row_txts, ys, strict=True):
        if pref:
            ax.text(
                x_cols[0],
                y_pos,
                pref,
                fontsize=fontsize,
                fontfamily=eff_font,
                color=safe_acc,
                va=va,
            )
        ax.text(
            x_cols[1],
            y_pos,
            line_txt,
            fontsize=fontsize,
            fontfamily=eff_font,
            color=safe_ink,
            va=va,
        )


def _render_wrapped_entries(
    ax: maxes.Axes,
    texts: Sequence[str],
    *,
    prefixes: Sequence[str | None],
    ink_color: str,
    accent_color: str,
    fontsize: float,
    align_to_grid: bool,
    line_ys: Sequence[float] | None,
    grid_xs: Sequence[float] | None,
    start_line: int,
    line_stride: int,
    col: int,
    margin_line: bool,
    baseline_offset: float | None,
    auto_wrap: bool,
    max_chars: int | None,
    inner_width_mm: float | None,
    bg_color: str | None,
    font_family: str | None = None,
) -> maxes.Axes:
    """Renders wrapped bulleted/checklist rows cleanly onto ``ax``."""
    _prepare_text_axes(ax)
    if not texts:
        return ax

    x_cols = _resolve_horizontal_columns(
        grid_xs if (align_to_grid and grid_xs) else (),
        margin_line,
        any(bool(p) for p in prefixes),
        col=col,
    )
    budget = (
        int(max_chars)
        if max_chars is not None
        else compute_scroll_max_chars(
            _estimate_axes_width_mm(ax)
            if inner_width_mm is None
            else float(inner_width_mm),
            fontsize=fontsize,
            x_text=x_cols[1],
        )
    )
    row_indices, row_prefs, row_txts = _expand_wrapped_rows(
        texts,
        prefixes,
        start_line=start_line,
        line_stride=line_stride,
        auto_wrap=auto_wrap,
        budget=budget,
    )
    ys, va = _compute_row_slots_ys(
        row_indices, line_ys, align_to_grid, baseline_offset
    )
    _paint_wrapped_rows(
        ax,
        x_cols,
        row_prefs,
        row_txts,
        ys,
        va=va,
        fontsize=fontsize,
        ink_color=ink_color,
        accent_color=accent_color,
        bg_color=bg_color,
        font_family=font_family,
    )
    return ax


def render_scroll_list(
    ax: maxes.Axes,
    items: Sequence[str | tuple[str, str]],
    *,
    bullet: str | None = "check",
    ink_color: str = PARCHMENT_INK,
    accent_color: str = "#9E3A26",
    fontsize: float = 10.5,
    align_to_grid: bool = True,
    line_ys: Sequence[float] | None = None,
    grid_xs: Sequence[float] | None = None,
    start_line: int = 0,
    line_stride: int = 1,
    col: int = 0,
    margin_line: bool = False,
    baseline_offset: float | None = None,
    auto_wrap: bool = True,
    max_chars: int | None = None,
    inner_width_mm: float | None = None,
    bg_color: str | None = None,
    font_family: str | None = None,
) -> maxes.Axes:
    """Renders formatted checklist or notebook entries onto a scroll's Axes.

    When ``align_to_grid=True`` and ``line_ys`` are supplied (automatically
    wired by ``plot_scroll_card`` and ``Board.add_scroll_card``), each entry
    rests with ``va="baseline"`` right on top of its ruled/grid line, wrapping
    long explanatory sentences onto consecutive baselines without overflowing
    card margins.

    Args:
      ax: Target scroll ``Axes``.
      items: List of strings or ``(label, detail)`` pairs.
      bullet: Marker style: ``"check"``, ``"checked"``, ``"dot"``, ``"number"``,
        ``"star"``, or ``"none"`` / ``None`` for plain notebook lines.
      ink_color: Primary text color.
      accent_color: Highlight color for item headings / markers.
      fontsize: Entry font size in points.
      align_to_grid: Whether to snap text baselines to ``line_ys`` and columns
        to ``grid_xs`` when present.
      line_ys: Optional top-to-bottom horizontal rule/grid coordinates.
      grid_xs: Optional left-to-right vertical grid column coordinates.
      start_line: Zero-based top line index at which to begin writing.
      line_stride: Integer rule step between consecutive items (``1`` single-
        spaced, ``2`` double-spaced).
      col: Zero-based vertical grid column / indent level.
      margin_line: Whether a ruled notebook left margin rule is visible.
      baseline_offset: Optional axes-fraction lift above each horizontal rule.
      auto_wrap: Whether to word-wrap entries to fit inside card margins.
      max_chars: Optional explicit character wrap limit overriding dynamic
        physical-width computation.
      inner_width_mm: Optional inner scroll width in millimeters for wrapping.
      bg_color: Optional scroll sheet background hex for WCAG clamping.
      font_family: Optional explicit font family for rendered lines.

    Returns:
      The populated ``Axes``.
    """
    _prepare_text_axes(ax)
    if not items:
        return ax

    bullet_key = None if bullet is None else bullet.strip().lower()
    has_bullet = bullet_key not in (None, "", "none")
    texts = [_format_list_entry(it) for it in items]
    prefixes: list[str | None] = []
    for idx in range(len(texts)):
        if not has_bullet:
            prefixes.append(None)
        elif bullet_key == "number":
            prefixes.append(f"{idx + 1}.")
        else:
            prefixes.append(_BULLET_MARKERS.get(bullet_key or "", "*"))

    return _render_wrapped_entries(
        ax,
        texts,
        prefixes=prefixes,
        ink_color=ink_color,
        accent_color=accent_color,
        fontsize=fontsize,
        align_to_grid=align_to_grid,
        line_ys=line_ys,
        grid_xs=grid_xs,
        start_line=start_line,
        line_stride=line_stride,
        col=col,
        margin_line=margin_line,
        baseline_offset=baseline_offset,
        auto_wrap=auto_wrap,
        max_chars=max_chars,
        inner_width_mm=inner_width_mm,
        bg_color=bg_color,
        font_family=font_family,
    )


def _draw_scroll_heading(
    overlay: maxes.Axes,
    inner_box: tuple[float, float, float, float],
    title: str | None,
    subtitle: str | None,
    palette: _ScrollPalette,
    sw: theme.StrokeHierarchy,
) -> float:
    """Draws optional scroll title banner and subtitle, returning top offset."""
    ix, iy, iw, _ = inner_box
    title_h = 0.0
    if title:
        overlay.text(
            ix + 0.5 * iw,
            iy + 3.2,
            _normalize_mathtext_macros(title),
            fontsize=12.5,
            color=palette.ink,
            va="top",
            ha="center",
            zorder=5,
        )
        overlay.plot(
            [ix + 0.14 * iw, ix + 0.86 * iw],
            [iy + 10.0, iy + 10.0],
            color=palette.ink,
            linewidth=sw.overlay,
            alpha=0.65,
            zorder=5,
        )
        title_h = 11.5
    if subtitle:
        overlay.text(
            ix + 0.5 * iw,
            iy + title_h + 0.8,
            _normalize_mathtext_macros(subtitle),
            fontsize=9.2,
            color=palette.subtitle,
            va="top",
            ha="center",
            zorder=5,
        )
        title_h += 5.5
    return title_h


def _apply_initial_scroll_grid(
    child_ax: maxes.Axes,
    inner_size_mm: tuple[float, float],
    grid_spec: tuple[str | None, float | None, int, bool],
    rule_color: str,
) -> tuple[
    str | None,
    float | None,
    tuple[float, ...],
    tuple[float, ...],
    bool,
]:
    """Applies initial parchment grid and returns resolved grid metadata."""
    background_grid, grid_spacing, min_rows, margin_line = grid_spec
    bg_key = _normalize_grid_style(background_grid)
    step_y, step_x = _resolve_scroll_grid_spacing(
        bg_key, inner_size_mm, grid_spacing, min_rows=min_rows
    )
    if bg_key is None:
        return None, None, (), (), False
    eff_y = 0.08 if step_y is None else step_y
    patterns.apply_background_grid(
        child_ax,
        style=bg_key,
        color=rule_color,
        alpha=0.36,
        spacing=eff_y,
        spacing_x=step_x,
        margin_line=margin_line,
        sketch=True,
    )
    raw_xs, raw_ys = patterns.compute_background_grid_coords(
        bg_key, spacing=eff_y, spacing_x=step_x
    )
    return (
        bg_key,
        step_y,
        _writable_line_ys(raw_ys, step_y),
        tuple(float(x) for x in raw_xs),
        bool(margin_line and bg_key in ("lines", "ruled")),
    )


def _setup_scroll_axes(
    fig: figure.Figure,
    board_dims: tuple[float, float],
    inner_box: tuple[float, float, float, float],
    pad_mm: tuple[float, float, float, float],
    parch_color: str,
) -> tuple[maxes.Axes, tuple[float, float]]:
    """Creates the inner scroll ``Axes`` and returns ``(ax, size_mm)``."""
    ax_w_mm = max(5.0, inner_box[2] - pad_mm[0] - pad_mm[1])
    ax_h_mm = max(5.0, inner_box[3] - pad_mm[2] - pad_mm[3])
    child_ax = fig.add_axes(
        (
            (inner_box[0] + pad_mm[0]) / board_dims[0],
            (board_dims[1] - (inner_box[1] + inner_box[3] - pad_mm[3]))
            / board_dims[1],
            max(0.05, ax_w_mm / board_dims[0]),
            max(0.05, ax_h_mm / board_dims[1]),
        )
    )
    child_ax.set_facecolor(parch_color)
    child_ax.patch.set_sketch_params(0.0, 0.0, 0.0)
    return child_ax, (ax_w_mm, ax_h_mm)


def _estimate_required_rows(
    items: Sequence[str | tuple[str, str]] | None,
    *,
    bullet: str | None,
    margin_line: bool,
    line_stride: int,
    inner_w_mm: float,
    auto_wrap: bool,
    max_chars: int | None,
) -> int:
    """Estimates total ruled lines required by ``items`` after word-wrapping."""
    if not items:
        return 0
    bullet_key = None if bullet is None else bullet.strip().lower()
    has_bullet = bullet_key not in (None, "", "none")
    _, x_txt = _resolve_horizontal_columns((), margin_line, has_bullet, col=0)
    budget = (
        int(max_chars)
        if max_chars is not None
        else compute_scroll_max_chars(inner_w_mm, fontsize=10.5, x_text=x_txt)
    )
    texts = [_format_list_entry(it) for it in items]
    prefs: list[str | None] = ["*" if has_bullet else None for _ in texts]
    row_indices, _, _ = _expand_wrapped_rows(
        texts,
        prefs,
        start_line=0,
        line_stride=line_stride,
        auto_wrap=auto_wrap,
        budget=budget,
    )
    return (row_indices[-1] + 1) if row_indices else 0


def draw_scroll_card_on_board(
    fig: figure.Figure,
    overlay: maxes.Axes,
    board_dims: tuple[float, float],
    rect_mm: tuple[float, float, float, float],
    *,
    orientation: str = "portrait",
    title: str | None = None,
    subtitle: str | None = None,
    items: Sequence[str | tuple[str, str]] | None = None,
    bullet: str | None = "check",
    scroll_colors: tuple[str, str, str] | None = None,
    background_grid: str | None = None,
    align_to_grid: bool = True,
    grid_spacing: float | None = None,
    preset: str | theme.ThemePreset = "classic",
    inner_pad_mm: tuple[float, float, float, float] | None = None,
    notebook_opts: tuple[int, bool] = (1, False),
    auto_wrap: bool = True,
    max_chars: int | None = None,
) -> ScrollCard:
    """Draws a theme-adaptive parchment/vellum scroll card on an overlay."""
    orient = orientation.strip().lower()
    if orient not in ("portrait", "landscape"):
        raise exceptions.StyleError(
            f"Unsupported scroll orientation {orientation!r}. "
            "Use 'portrait' or 'landscape'."
        )
    pal = _resolve_scroll_palette(preset, scroll_colors)
    roll_t = (
        max(5.5, min(11.0, 0.085 * rect_mm[3]))
        if orient == "portrait"
        else max(5.5, min(11.5, 0.075 * rect_mm[2]))
    )
    with theme.xkcd_style(preset=preset):
        resolved_font = (
            fonts.get_default_font()
            or theme.get_preset(preset).font
            or "Patrick Hand"
        )
        sw = theme.stroke_weights(preset)
        inner_box = (
            _draw_portrait_scroll_art
            if orient == "portrait"
            else _draw_landscape_scroll_art
        )(
            overlay,
            (*rect_mm, roll_t),
            (pal.parchment, pal.roller, pal.shadow, pal.ink),
            sw,
        )
        title_h = _draw_scroll_heading(
            overlay, inner_box, title, subtitle, pal, sw
        )
        child_ax, inner_size_mm = _setup_scroll_axes(
            fig,
            board_dims,
            inner_box,
            (3.0, 3.0, title_h + 1.0, 2.5)
            if inner_pad_mm is None
            else inner_pad_mm,
            pal.parchment,
        )
        grid_meta = _apply_initial_scroll_grid(
            child_ax,
            inner_size_mm,
            (
                background_grid,
                grid_spacing,
                _estimate_required_rows(
                    items,
                    bullet=bullet,
                    margin_line=notebook_opts[1],
                    line_stride=notebook_opts[0],
                    inner_w_mm=inner_size_mm[0],
                    auto_wrap=auto_wrap,
                    max_chars=max_chars,
                ),
                notebook_opts[1],
            ),
            pal.rule,
        )
        if items is not None:
            render_scroll_list(
                child_ax,
                items,
                bullet=bullet,
                ink_color=pal.ink,
                accent_color=pal.accent,
                align_to_grid=align_to_grid,
                line_ys=grid_meta[2],
                grid_xs=grid_meta[3],
                line_stride=notebook_opts[0],
                margin_line=grid_meta[4],
                auto_wrap=auto_wrap,
                max_chars=max_chars,
                inner_width_mm=inner_size_mm[0],
                bg_color=pal.parchment,
                font_family=resolved_font,
            )
    return ScrollCard(
        axes=child_ax,
        x_mm=rect_mm[0],
        y_mm=rect_mm[1],
        w_mm=rect_mm[2],
        h_mm=rect_mm[3],
        orientation=orient,
        title=title,
        background_grid=grid_meta[0],
        grid_spacing=grid_meta[1],
        line_ys=grid_meta[2],
        grid_xs=grid_meta[3],
        margin_line=grid_meta[4],
        inner_size_mm=inner_size_mm,
        ink_color=pal.ink,
        _palette=dataclasses.replace(pal, font_family=resolved_font),
    )


def plot_scroll_card(
    title: str | None = None,
    *,
    subtitle: str | None = None,
    items: Sequence[str | tuple[str, str]] | None = None,
    orientation: str = "portrait",
    bullet: str | None = "check",
    parchment_color: str = PARCHMENT_LIGHT,
    roller_color: str = PARCHMENT_ROLLER,
    ink_color: str = PARCHMENT_INK,
    background_grid: str | None = None,
    align_to_grid: bool = True,
    grid_spacing: float | None = None,
    line_stride: int = 1,
    margin_line: bool = False,
    figsize_mm: tuple[float, float] | None = None,
    dpi: int = 160,
    preset: str | theme.ThemePreset = "classic",
    auto_wrap: bool = True,
    max_chars: int | None = None,
) -> tuple[figure.Figure, ScrollCard]:
    """Creates a standalone theme-adaptive parchment/vellum scroll card figure.

    Automatically adapts parchment, vellum, blueprint fills, spiral end-caps,
    ruled lines, and text colors across light and dark presets (``classic``,
    ``dark_chalk``, ``talk_dark``, ``blueprint``) to maintain ``>= 4.5:1``
    WCAG 2.1 contrast and zero border leaks, while word-wrapping long sentences
    onto consecutive ruled baselines.

    Args:
      title: Optional heading centered under the top scroll edge.
      subtitle: Optional secondary line below ``title``.
      items: Optional sequence of strings or ``(heading, detail)`` entries.
      orientation: ``"portrait"`` or ``"landscape"``.
      bullet: List bullet marker (``"check"``, ``"checked"``, ``"dot"``,
        ``"number"``, ``"star"``, or ``"none"`` / ``None``).
      parchment_color: Fill color for the parchment body (auto-adapted on dark
        themes when left at default).
      roller_color: Fill color for the rolled cylinders and end-caps.
      ink_color: Stroke and text color.
      background_grid: Optional subtle paper grid on the parchment
        (``"ruled"``, ``"graph"``, ``"dotgrid"``, or ``None`` / ``"none"``
        for plain parchment without lines).
      align_to_grid: Whether to align text baselines/columns to the active
        notebook lines or grid (default ``True``).
      grid_spacing: Optional vertical rule/grid spacing in axes-fraction units
        (defaults to notebook-scale physical line pitch).
      line_stride: Rule step between consecutive list items (``1`` single-
        spaced, ``2`` double-spaced).
      margin_line: Whether ``"ruled"`` / ``"lines"`` draws a classic left
        margin rule.
      figsize_mm: Optional ``(width_mm, height_mm)`` override.
      dpi: Output figure DPI.
      preset: Visual theme preset name or ``ThemePreset``.
      auto_wrap: Whether to word-wrap entries within physical scroll width.
      max_chars: Optional explicit character wrap limit per line.

    Returns:
      Tuple ``(fig, scroll_card)`` where ``scroll_card`` exposes ``.axes``,
      ``.write_line()``, ``.write_lines()``, ``.write_checklist()``, and
      ``.clear_background_grid()``.
    """
    orient = orientation.strip().lower()
    if figsize_mm is None:
        w_mm, h_mm = (125.0, 165.0) if orient == "portrait" else (185.0, 118.0)
    else:
        w_mm, h_mm = float(figsize_mm[0]), float(figsize_mm[1])
    preset_obj = theme.get_preset(preset)
    with theme.xkcd_style(preset=preset):
        fig = plt.figure(
            figsize=(w_mm / 25.4, h_mm / 25.4),
            dpi=dpi,
            facecolor=preset_obj.figure_facecolor,
        )
        fig.patch.set_facecolor(preset_obj.figure_facecolor)
        fig.patch.set_edgecolor(preset_obj.figure_facecolor)
        fig.patch.set_sketch_params(0.0, 0.0, 0.0)
        overlay = fig.add_axes((0.0, 0.0, 1.0, 1.0))
        overlay.set_xlim(0.0, w_mm)
        overlay.set_ylim(h_mm, 0.0)
        overlay.patch.set_visible(False)
        overlay.set_axis_off()
        card = draw_scroll_card_on_board(
            fig,
            overlay,
            (w_mm, h_mm),
            (4.0, 4.0, w_mm - 8.0, h_mm - 8.0),
            orientation=orient,
            title=title,
            subtitle=subtitle,
            items=items,
            bullet=bullet,
            scroll_colors=(parchment_color, roller_color, ink_color),
            background_grid=background_grid,
            align_to_grid=align_to_grid,
            grid_spacing=grid_spacing,
            preset=preset,
            notebook_opts=(line_stride, margin_line),
            auto_wrap=auto_wrap,
            max_chars=max_chars,
        )
    return fig, card
