# Python API Reference

All high-level plotting functions, core data classes, primary style/layout/render helpers, and ecosystem conversion bridges are re-exported directly at the top level via `import xkcd_matchem as xm`. Lower-level helpers and format-specific readers live inside their dedicated subpackages (`xm.core`, `xm.plots`, `xm.render`, `xm.layout`, `xm.io`, `xm.style`, `xm.data`).

For validation status, canonical internal units, and explicit physical assumptions across every feature family, see the **[Capability & Validation Matrix](capabilities.md)** and **[Supported Formats & Validation Contracts](supported_formats.md)**.

## Browse API by Domain

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Core Models, Units & Geometry
:link: api_core
:link-type: doc
`AtomsData`, `Bond`, `Camera`, `Trajectory`, `BandStructure`, `VolumetricGrid`, `INTERNAL_UNITS`, `ScientificProvenance`, LLL periodic neighbors, Brillouin zones, and Wulff shapes.
:::

:::{grid-item-card} High-Level Scientific Plotters
:link: api_plots
:link-type: doc
43 one-line plotting and GIF animation functions spanning molecules, crystals, bands/DOS, COHP, phonons, spectra, XRD, NMR, XPS, electrochemistry, hulls, EOS, volcanos, defects, and crystal graphs.
:::

:::{grid-item-card} 3D Studio, Icons & Renderers
:link: api_render
:link-type: doc
Offline HTML `InteractiveView`, `view_structure`, `export_interactive_html`, `generate_python_snippet`, depth-sorted 3D/2D structure engines, 8-mode pen-and-ink isosurfaces, callouts, and vector icons.
:::

:::{grid-item-card} Layouts, Comics & SciComm Templates
:link: api_layout
:link-type: doc
Millimeter-accurate `Board`, `Container`, `Card`, `ScrollCard`, `ComicStrip`, `draw_stick_scientist`, `draw_speech_bubble`, turnkey slide/TOC/poster templates, and `save_figure`.
:::

:::{grid-item-card} Unified File I/O & Formats
:link: api_io
:link-type: doc
Zero-dependency `xm.load`, `xm.load_trajectory`, `xm.save`, 29 native format readers, resource ceilings (`XM_MAX_*`), and lazy ASE/pymatgen/RDKit/cclib/MDAnalysis bridges.
:::

:::{grid-item-card} Themes, Palettes, Fonts & Audits
:link: api_style
:link-type: doc
9 presets, `xkcd_style(..., precise=True)`, 4-tier `StrokeHierarchy`, Okabe–Ito & element palettes, grid/hatched patterns, commercial-safe `Patrick Hand` font defaults, WCAG contrast, and `audit_figure_layout`.
:::
::::

## Quick Function Finder

Looking for the right entry point? Start here:

| Task | Recommended Entry Points | Domain Page |
| :--- | :--- | :--- |
| Load or save a structure, trajectory, spectrum, bands, or cube | `xm.load`, `xm.load_trajectory`, `xm.save` | [File I/O](api_io.md) |
| Check canonical units, convert values, or attach provenance | `xm.core.units.INTERNAL_UNITS`, `ScientificProvenance`, `convert_energy`, `convert_time`, `convert_pressure` | [Core](api_core.md) |
| Classify direct/indirect band gaps (`spin_polarized`, `fermi_level`) | `BandStructure.analyze_band_gap`, `xm.core.BandGapResult` | [Core](api_core.md) |
| Plot a molecule in 3D or 2D skeletal view | `xm.plot_molecule`, `xm.render_structure_3d`, `xm.render_structure_2d` | [Plots](api_plots.md) |
| Plot a crystal, Miller plane, Brillouin zone, Wulff shape, slab, or polyhedra | `xm.plot_crystal`, `xm.plot_brillouin_zone`, `xm.plot_wulff_shape`, `xm.plot_slab`, `xm.plot_coordination` | [Plots](api_plots.md) |
| Spin a structure, trajectory, or CUBE orbital in the offline 3D Studio | `xm.view_structure`, `xm.export_interactive_html`, `xm.generate_python_snippet` | [Render](api_render.md) |
| Plot band structures, COHP, phonons, DOS, MOs, or 3D/2D cubes | `xm.plot_bands`, `xm.plot_cohp`, `xm.plot_phonon_bands`, `xm.plot_dos`, `xm.plot_bands_dos`, `xm.plot_mo_diagram`, `xm.plot_volumetric_slice`, `xm.plot_isosurface` | [Plots](api_plots.md) |
| Plot IR/UV-Vis, ¹H NMR multiplets, XPS Shirley fits, or powder XRD | `xm.plot_spectrum`, `xm.plot_nmr`, `xm.plot_xps`, `xm.plot_xrd`, `xm.compute_xrd` | [Plots](api_plots.md) |
| Plot crystal-field *d*-orbital splitting, CV, Tafel, battery cycling, or `dQ/dV` | `xm.plot_crystal_field`, `xm.plot_cyclic_voltammetry`, `xm.plot_tafel`, `xm.plot_battery_profile`, `xm.plot_dqdv` | [Plots](api_plots.md) |
| Sketch reaction profiles, 2D schemes, or NEB barriers | `xm.plot_reaction_profile`, `xm.plot_reaction_scheme`, `xm.plot_neb` | [Plots](api_plots.md) |
| Analyze or animate MD/NEB trajectories, H-bonds, 3D orbits & isosurfaces | `xm.plot_md_timeseries`, `xm.plot_rdf`, `xm.plot_rmsd`, `xm.infer_hbonds`, `xm.compute_tetrahedral_order`, `xm.animate_trajectory`, `xm.animate_orbit`, `xm.animate_isosurface` | [Plots](api_plots.md) |
| Plot hulls, EOS fits, Pourbaix, volcanos, defects, periodic tables, or graphs | `xm.plot_phase_diagram_2d`, `xm.plot_ternary_phase_diagram`, `xm.plot_eos`, `xm.plot_pourbaix`, `xm.plot_volcano`, `xm.plot_defect_formation`, `xm.plot_periodic_table`, `xm.plot_structure_graph` | [Plots](api_plots.md) |
| Switch presets, quantitative `precise=True` mode, backgrounds, or figure audits | `xm.xkcd_style`, `xm.stroke_weights`, `xm.apply_background_grid`, `xm.avoid_text_overlaps`, `xm.audit_figure_layout` | [Style](api_style.md) |
| Build graphical abstracts, 16:9 talk slides, posters, comics, or scroll cards | `xm.create_graphical_abstract`, `xm.create_talk_slide`, `xm.create_conference_poster`, `xm.create_mechanism_comic`, `xm.Board`, `xm.ComicStrip`, `xm.draw_stick_scientist`, `xm.ScrollCard`, `xm.save_figure` | [Layout](api_layout.md) |

## Top-Level Package (`xkcd_matchem`)

```{eval-rst}
.. automodule:: xkcd_matchem
   :no-members:
```
