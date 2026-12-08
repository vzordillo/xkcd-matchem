# Interactive 3D Studio, Icons & Renderers (`xkcd_matchem.render`)

Offline browser/notebook 3D Studio builders, Structure & Defect Editing Workspace bundles, Python snippet generators, depth-sorted 3D/2D atomistic and artistic pen-and-ink renderers, geometric callouts, and vector icons.

## Structure & Defect Editing Workspace (`Build & Edit Structure`)

Every standalone HTML document exported by `build_interactive_html`, `export_interactive_html`, or `view_structure` bundles the offline **Milestone 3 Structure & Defect Editing Workspace** (`window.XMCrystIO`, `window.XMEditorSession`, and `window.XMStudioEditorUI`) alongside the `Explore & Style` viewer:

- **3D Picking, Canonical Periodic Ghost Lineage & Measurement HUD:** Front-most `projZ` sphere picking, touchscreen `Multi-Select` & `Box Select`, symmetry-orbit selection, canonical `[0, 1)³` `site_id` resolution when clicking periodic boundary ghosts, and live 2/3/4-site MIC distance ($d_{ij}$), angle ($\theta_{ijk}$), and dihedral ($\phi_{ijkl}$) overlays.
- **118-Element Periodic Table, Lattice/Slab & Defect Builders:** Interactive 18-column IUPAC Periodic Table modal/bottom-sheet (`>= 44x44px` mobile cells); cell editor with explicit **`Preserve Fractional` vs. `Preserve Cartesian`** toggle; $3\times 3$ supercells (`(√3×√3)R30°`) and `(hkl)` slabs; seeded sublattice alloy doping (`DopingReport`) and disorder realization; point & planar/extended defect constructors (`Vacancy`, `Antisite`, 3D Voronoi `Interstitial`, `Stacking Fault`, `Mirror Twin Boundary`, `Coherent Interface`, `Volterra Dislocation`) with explicit **`Atomistic` vs. `Schematic`** mode tagging; and synchronized **Pristine vs. Modified** split diffing.
- **Offline Client-Side I/O, `< 1e-12 Å` Python Round-Trip & Opt-In Relaxation:** Full client-side `CIF` (all 230 ITA space groups & co-occupied `site_species` disorder), VASP 4/5 `POSCAR` (`Selective dynamics`), `XYZ`, `extXYZ`, `PDB` (`CONECT`), `CUBE`, and `.session.json` import/export with live `ExportFidelityReport` diagnostics, PEP-8 `<= 80`-col `Copy Python` codegen (`< 1e-12 Å` coordinate and cell parity with `xm.StructureSession`), and opt-in `xm.relax_structure(...)` recipe generation (clearly separating geometric clash validation from DFT force relaxation).

## Interactive 3D Studio & HTML Export (`render.interactive`)

```{eval-rst}
.. automodule:: xkcd_matchem.render.interactive
   :members:
```

## Chemistry & Materials Icons (`render.icons`)

```{eval-rst}
.. automodule:: xkcd_matchem.render.icons
   :members:
```

## Depth-Sorted 3D Structure Renderer (`render.structure3d`)

```{eval-rst}
.. automodule:: xkcd_matchem.render.structure3d
   :members:
```

## Pen-and-Ink 3D Isosurface Shading (`render.artistic3d`)

```{eval-rst}
.. automodule:: xkcd_matchem.render.artistic3d
   :members:
```

## 2D Skeletal Molecular Renderer (`render.structure2d`)

```{eval-rst}
.. automodule:: xkcd_matchem.render.structure2d
   :members:
```

## Low-Level Drawing Primitives (`render.primitives`)

```{eval-rst}
.. automodule:: xkcd_matchem.render.primitives
   :members:
```

## Geometric Annotations, Legends & Defect Callouts (`render.callouts`)

```{eval-rst}
.. automodule:: xkcd_matchem.render.callouts
   :members:
```
