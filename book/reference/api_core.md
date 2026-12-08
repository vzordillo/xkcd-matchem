# Core Data Models, Units & Geometry (`xkcd_matchem.core`)

Core scientific containers, canonical internal unit contracts, LLL-reduced periodic geometry, neighbor lists, Marching Tetrahedra isosurfaces, Brillouin zones, Wulff constructions, and trajectory analyzers.

- **Canonical internal units & provenance (`xm.core.units`):** `INTERNAL_UNITS` (`Å`, `eV`, `eV/Å`, `GPa`, `fs`, `Å⁻¹`, `K`, `V`), zero-dependency converters (`convert_energy()`, `convert_time()`, `convert_pressure()`), and `ScientificProvenance` (`.to_dict()`) — see [Capability & Validation Matrix](capabilities.md).
- **Electronic band-gap analysis (`xm.core.electronic`):** `BandGapResult` and `BandStructure.analyze_band_gap()` separate occupation-based (`"spin_polarized"`, `"spin_degenerate"`) vs. `"fermi_level"` band-gap conventions, reporting direct, indirect, metallic, and indeterminate states alongside `BandStructure.band_gap()`.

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
