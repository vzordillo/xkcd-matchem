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
"""Styling, font management, background grids, shading, and color palettes."""

from __future__ import annotations

from xkcd_matchem.style import fonts
from xkcd_matchem.style import layout
from xkcd_matchem.style import palettes
from xkcd_matchem.style import patterns
from xkcd_matchem.style import theme


__all__ = [
    "BACKGROUND_STYLES",
    "BLUEPRINT_BG",
    "BLUEPRINT_INK",
    "DARK_BOARD",
    "DARK_CHALK",
    "INK",
    "LayoutAuditReport",
    "OKABE_ITO",
    "PAPER",
    "PRESETS",
    "SHADE_STYLES",
    "StrokeHierarchy",
    "ThemePreset",
    "VisualFingerprint",
    "WARM_PAPER",
    "apply_background_grid",
    "apply_xkcd_spines",
    "audit_figure_layout",
    "avoid_text_overlaps",
    "best_contrast_text",
    "build_rc_params",
    "clear_background_grid",
    "compute_background_grid_coords",
    "ensure_fonts_registered",
    "ensure_wcag_color",
    "ensure_wcag_contrast",
    "fetch_xkcd_script",
    "figure_visual_fingerprint",
    "get_bundled_font_path",
    "get_default_font",
    "get_element_color",
    "get_palette",
    "get_preset",
    "guide_color",
    "is_dark_background",
    "is_precise_mode",
    "list_background_styles",
    "list_bundled_fonts",
    "list_element_palettes",
    "list_palettes",
    "list_presets",
    "list_shade_styles",
    "register_element_palette",
    "register_font",
    "register_palette",
    "register_preset",
    "relative_luminance",
    "resolve_1d_label_positions",
    "resolve_font_chain",
    "resolve_hatch",
    "set_default_font",
    "shade_between",
    "stroke_weights",
    "style_existing_axes",
    "style_legend",
    "theme_muted_guide",
    "theme_series_color",
    "use_xkcd_script",
    "visual_similarity",
    "wcag_contrast_ratio",
    "xkcd_style",
]

BACKGROUND_STYLES = patterns.BACKGROUND_STYLES
BLUEPRINT_BG = patterns.BLUEPRINT_BG
BLUEPRINT_INK = patterns.BLUEPRINT_INK
DARK_BOARD = palettes.DARK_BOARD
DARK_CHALK = palettes.DARK_CHALK
INK = palettes.INK
LayoutAuditReport = layout.LayoutAuditReport
OKABE_ITO = palettes.OKABE_ITO
PAPER = palettes.PAPER
PRESETS = theme.PRESETS
SHADE_STYLES = patterns.SHADE_STYLES
StrokeHierarchy = theme.StrokeHierarchy
ThemePreset = theme.ThemePreset
VisualFingerprint = layout.VisualFingerprint
WARM_PAPER = palettes.WARM_PAPER
apply_background_grid = patterns.apply_background_grid
apply_xkcd_spines = theme.apply_xkcd_spines
audit_figure_layout = layout.audit_figure_layout
avoid_text_overlaps = layout.avoid_text_overlaps
best_contrast_text = theme.best_contrast_text
build_rc_params = theme.build_rc_params
clear_background_grid = patterns.clear_background_grid
compute_background_grid_coords = patterns.compute_background_grid_coords
ensure_fonts_registered = fonts.ensure_fonts_registered
ensure_wcag_color = theme.ensure_wcag_color
ensure_wcag_contrast = theme.ensure_wcag_contrast
fetch_xkcd_script = fonts.fetch_xkcd_script
figure_visual_fingerprint = layout.figure_visual_fingerprint
get_bundled_font_path = fonts.get_bundled_font_path
get_default_font = fonts.get_default_font
get_element_color = palettes.get_element_color
get_palette = palettes.get_palette
get_preset = theme.get_preset
guide_color = theme.guide_color
is_dark_background = theme.is_dark_background
is_precise_mode = theme.is_precise_mode
list_background_styles = patterns.list_background_styles
list_bundled_fonts = fonts.list_bundled_fonts
list_element_palettes = palettes.list_element_palettes
list_palettes = palettes.list_palettes
list_presets = theme.list_presets
list_shade_styles = patterns.list_shade_styles
register_element_palette = palettes.register_element_palette
register_font = fonts.register_font
register_palette = palettes.register_palette
register_preset = theme.register_preset
relative_luminance = theme.relative_luminance
resolve_1d_label_positions = layout.resolve_1d_label_positions
resolve_font_chain = fonts.resolve_font_chain
resolve_hatch = patterns.resolve_hatch
set_default_font = fonts.set_default_font
shade_between = patterns.shade_between
stroke_weights = theme.stroke_weights
style_existing_axes = theme.style_existing_axes
style_legend = theme.style_legend
theme_muted_guide = theme.theme_muted_guide
theme_series_color = theme.theme_series_color
use_xkcd_script = fonts.use_xkcd_script
visual_similarity = layout.visual_similarity
wcag_contrast_ratio = theme.wcag_contrast_ratio
xkcd_style = theme.xkcd_style
