# Themes, Palettes, Fonts & Layout Auditing (`xkcd_matchem.style`)

Preset themes, 4-tier `StrokeHierarchy` weights, quantitative `precise=True` straight-line context switching, colorblind-safe Okabe–Ito and element palettes, notebook/blueprint grid backgrounds, commercial-safe SIL OFL 1.1 font management, WCAG 2.1 contrast helpers, and automated figure layout auditing.

- **Presets & themes:** Top-level `xm.PRESETS`, `xm.ThemePreset`, `xm.StrokeHierarchy`, `xm.list_presets()`, `xm.register_preset()`, `xm.xkcd_style(..., precise=False)`, `xm.stroke_weights()`, `xm.style_existing_axes()`; submodule helpers `xm.style.get_preset()`, `xm.style.build_rc_params()`, `xm.style.apply_xkcd_spines()`.
- **Palettes & elements:** Top-level `xm.OKABE_ITO`, `xm.get_palette()`, `xm.register_palette()`, `xm.get_element_color()`, `xm.register_element_palette()`, `xm.list_element_palettes()`; submodule helper `xm.style.list_palettes()`.
- **Background grids & shading:** Top-level `xm.BACKGROUND_STYLES`, `xm.SHADE_STYLES`, `xm.list_background_styles()`, `xm.list_shade_styles()`, `xm.apply_background_grid()`, `xm.clear_background_grid()`, `xm.compute_background_grid_coords()`, `xm.resolve_hatch()`, `xm.shade_between()`.
- **Fonts:** Commercial-safe SIL OFL 1.1 `Patrick Hand` is the default font across all presets and the 3D Studio (alongside bundled SIL OFL 1.1 `Comic Neue`), with non-commercial `xkcd Script` (CC BY-NC 3.0) available strictly as an explicit opt-in via `xm.use_xkcd_script()` (blocked when `XM_COMMERCIAL_SAFE=1`).
- **Layout anti-collision & visual auditing:** Top-level `xm.avoid_text_overlaps()`, `xm.audit_figure_layout()`, `xm.LayoutAuditReport`, `xm.figure_visual_fingerprint()`, `xm.VisualFingerprint`, `xm.visual_similarity()`; WCAG helpers `wcag_contrast_ratio()`, `ensure_wcag_contrast()`.

## Layout Anti-Collision & Visual Auditing (`style.layout`)

```{eval-rst}
.. automodule:: xkcd_matchem.style.layout
   :members:
```

## Theme Presets, Stroke Hierarchy & `xkcd_style` (`style.theme`)

```{eval-rst}
.. automodule:: xkcd_matchem.style.theme
   :members:
```

## Series & Element Color Palettes (`style.palettes`)

```{eval-rst}
.. automodule:: xkcd_matchem.style.palettes
   :members:
```

## Paper Grid Backgrounds & Hatched Fills (`style.patterns`)

```{eval-rst}
.. automodule:: xkcd_matchem.style.patterns
   :members:
```

## Bundled Font Registry & Commercial-Safe Guards (`style.fonts`)

```{eval-rst}
.. automodule:: xkcd_matchem.style.fonts
   :members:
```
