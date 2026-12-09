# Core Data Models, Units & Geometry (`xkcd_matchem.core`)

Core scientific containers, canonical internal unit contracts, LLL-reduced periodic geometry, neighbor lists, Marching Tetrahedra isosurfaces, Brillouin zones, Wulff constructions, and trajectory analyzers.

- **Canonical internal units & provenance (`xm.core.units`):** `INTERNAL_UNITS` (`Å`, `eV`, `eV/Å`, `GPa`, `fs`, `Å⁻¹`, `K`, `V`), zero-dependency converters (`convert_energy()`, `convert_time()`, `convert_pressure()`), and `ScientificProvenance` (`.to_dict()`) — see [Capability & Validation Matrix](capabilities.md).
- **Electronic band-gap analysis (`xm.core.electronic`):** `BandGapResult` and `BandStructure.analyze_band_gap()` separate occupation-based (`"spin_polarized"`, `"spin_degenerate"`) vs. `"fermi_level"` band-gap conventions, reporting direct, indirect, metallic, and indeterminate states alongside `BandStructure.band_gap()`.
- **Canonical atomistic editing, symmetry & defect engine (`xm.core.editor`, `xm.core.builders`, `xm.core.defects`, `xm.core.symmetry`, `xm.data.spacegroups`, `xm.core.relax`):** Persistent `AtomsData.site_ids`, `selective_dynamics`, and co-occupied `site_species` disorder tables; all **230 ITA space groups** (Origin Choices 1 & 2) + pure-NumPy symmetry/Niggli/primitive-cell standardization; general $3\times 3$ integer supercells, `(hkl)` slabs, strain, seeded alloy doping, and disordered supercell realization; point and planar defect constructors (`mode="atomistic"` vs. `"schematic"`); nonorthogonal LLL minimum-image `validate_structure()` (strictly geometric/crystallographic sanity, distinct from DFT thermodynamic stability); explicit opt-in `relax_structure()` via ASE/MLIP calculators; and undo/redo `StructureSession` with `< 1e-12 Å` Python script codegen.

## Units & Provenance (`core.units`)

```{eval-rst}
.. automodule:: xkcd_matchem.core.units
   :members:
```

## Atomic Structures & Bonds (`core.structure`)

```{eval-rst}
.. automodule:: xkcd_matchem.core.structure
   :members:
```

## Cameras & Periodic Geometry (`core.geometry`)

```{eval-rst}
.. automodule:: xkcd_matchem.core.geometry
   :members:
```

## Bonding, H-Bonds & Coordination Polyhedra (`core.bonding`)

```{eval-rst}
.. automodule:: xkcd_matchem.core.bonding
   :members:
```

## Electronic Structure & Volumetric Grids (`core.electronic`)

```{eval-rst}
.. automodule:: xkcd_matchem.core.electronic
   :members:
```

## Spectroscopy & Kinematical Powder XRD (`core.spectroscopy`)

```{eval-rst}
.. automodule:: xkcd_matchem.core.spectroscopy
   :members:
```

## 3D Marching Tetrahedra Isosurfaces (`core.isosurface`)

```{eval-rst}
.. automodule:: xkcd_matchem.core.isosurface
   :members:
```

## Periodic Neighbor Lists (`core.neighbors`)

```{eval-rst}
.. automodule:: xkcd_matchem.core.neighbors
   :members:
```

## First Brillouin Zones & High-Symmetry Paths (`core.brillouin`)

```{eval-rst}
.. automodule:: xkcd_matchem.core.brillouin
   :members:
```

## Wulff Shapes & Birch–Murnaghan EOS (`core.wulff`)

```{eval-rst}
.. automodule:: xkcd_matchem.core.wulff
   :members:
```

## Multi-Frame Trajectories, RDF & Order Parameters (`core.trajectory`)

```{eval-rst}
.. automodule:: xkcd_matchem.core.trajectory
   :members:
```

## Exception Hierarchy (`core.exceptions`)

```{eval-rst}
.. automodule:: xkcd_matchem.core.exceptions
   :members:
```


## 230 ITA Space Groups (`data.spacegroups`)

```{eval-rst}
.. automodule:: xkcd_matchem.data.spacegroups
   :members:
```

## Pure-NumPy Symmetry & Cell Standardization (`core.symmetry`)

```{eval-rst}
.. automodule:: xkcd_matchem.core.symmetry
   :members:
```

## Supercell, Slab, Strain, Doping & Disorder Builders (`core.builders`)

```{eval-rst}
.. automodule:: xkcd_matchem.core.builders
   :members:
```

## Defect Constructors & Nonorthogonal MIC Validation (`core.defects`)

```{eval-rst}
.. automodule:: xkcd_matchem.core.defects
   :members:
```

## Undo/Redo Structure Editing Session & Python Codegen (`core.editor`)

```{eval-rst}
.. automodule:: xkcd_matchem.core.editor
   :members:
```

## Explicit Opt-In Structural Relaxation (`core.relax`)

```{eval-rst}
.. automodule:: xkcd_matchem.core.relax
   :members:
```

## Quantitative Pourbaix, Randles EIS & Harmonic Phonon Thermodynamics (`core.electrochem_thermo`)

```{eval-rst}
.. automodule:: xkcd_matchem.core.electrochem_thermo
   :members:
```

## Arrhenius, Eyring & Mass-Action ODE Kinetics (`core.kinetics`)

```{eval-rst}
.. automodule:: xkcd_matchem.core.kinetics
   :members:
```
