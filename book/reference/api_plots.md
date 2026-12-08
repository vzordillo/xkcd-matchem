# High-Level Scientific Plotters (`xkcd_matchem.plots`)

One-line Matplotlib plotting and looping GIF animation functions re-exported at the top level (`import xkcd_matchem as xm`). Every plotter obeys the Six `xkcd-matchem` SciViz Design Pillars out of the box and supports quantitative straight-line rendering when called inside `with xm.xkcd_style(precise=True):`.

- **Crystal-field, electrochemistry & analytical spectroscopy shortcuts:** `xm.plot_crystal_field()`, `xm.plot_cyclic_voltammetry()`, `xm.plot_tafel()`, `xm.plot_battery_profile()`, `xm.plot_dqdv()`, `xm.plot_eis()`, `xm.plot_nmr()`, `xm.plot_xps()`, `xm.plot_rietveld()`, `xm.plot_tauc()` (alongside analytical helpers `xm.crystal_field_levels()`, `xm.fill_crystal_field_orbitals()`, `xm.expand_nmr_multiplet()`, and `xm.compute_shirley_background()`).
- **Milestone 7 scientific expansion plotters:** `xm.plot_catalytic_cycle()`, multi-pathway `xm.plot_reaction_profile(additional_pathways=...)`, 3-column fragment & spin-split `xm.plot_mo_diagram()`, `xm.plot_phonon_bands_dos()`, species-driven Nernstian `xm.plot_pourbaix(species=...)`, `xm.plot_phonon_thermo()`, `xm.plot_msd()`, `xm.plot_arrhenius()`, `xm.plot_eyring()`, `xm.plot_kinetics_ode()`, and KDE/uncertainty `xm.plot_parity(density=..., y_std=...)` — see [Scientific Visualization Cookbook](../cookbook.md).

## Molecules, Crystals, Slabs & Polyhedra (`plots.structure`)

```{eval-rst}
.. automodule:: xkcd_matchem.plots.structure
   :members:
```

## Electronic Bands, DOS, COHP, Phonons, MOs & Isosurfaces (`plots.electronic`)

```{eval-rst}
.. automodule:: xkcd_matchem.plots.electronic
   :members:
```

## Crystal-Field Splitting (`plots.crystalfield`)

```{eval-rst}
.. automodule:: xkcd_matchem.plots.crystalfield
   :members:
```

## Electrochemistry & Battery Cycling (`plots.electrochem`)

```{eval-rst}
.. automodule:: xkcd_matchem.plots.electrochem
   :members:
```

## Spectroscopy, Powder XRD, ¹H NMR & XPS (`plots.spectroscopy`)

```{eval-rst}
.. automodule:: xkcd_matchem.plots.spectroscopy
   :members:
```

## Reaction Profiles, 2D Schemes & NEB (`plots.reactions`)

```{eval-rst}
.. automodule:: xkcd_matchem.plots.reactions
   :members:
```

## MD Time Series, RMSD & Radial Distribution (`plots.trajectory`)

```{eval-rst}
.. automodule:: xkcd_matchem.plots.trajectory
   :members:
```

## Looping GIF Animations (`plots.animations`)

```{eval-rst}
.. automodule:: xkcd_matchem.plots.animations
   :members:
```

## Convex Hulls, Equations of State, Pourbaix, Volcanos & Defects (`plots.thermo`)

```{eval-rst}
.. automodule:: xkcd_matchem.plots.thermo
   :members:
```

## Parity Benchmarks, Comparisons & Pipelines (`plots.charts`)

```{eval-rst}
.. automodule:: xkcd_matchem.plots.charts
   :members:
```

## 118-Element Periodic Table & Heatmaps (`plots.ptable`)

```{eval-rst}
.. automodule:: xkcd_matchem.plots.ptable
   :members:
```

## Ternary Hulls, Brillouin Zones, Wulff Shapes & Informatics (`plots.materials`)

```{eval-rst}
.. automodule:: xkcd_matchem.plots.materials
   :members:
```

## GNN Crystal & Molecular Structure Graphs (`plots.graphs`)

```{eval-rst}
.. automodule:: xkcd_matchem.plots.graphs
   :members:
```

## Arrhenius, Eyring & Mass-Action ODE Chemical Kinetics (`plots.kinetics`)

```{eval-rst}
.. automodule:: xkcd_matchem.plots.kinetics
   :members:
```
