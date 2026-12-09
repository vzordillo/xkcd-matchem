# Interactive 3D Studio, Icons & Renderers (`xkcd_matchem.render`)

Offline browser/notebook 3D Studio builders, Structure & Defect Editing Workspace bundles, Python snippet generators, depth-sorted 3D/2D atomistic and artistic pen-and-ink renderers, geometric callouts, and vector icons.

## Structure & Defect Editing Workspace (`Build & Edit Structure`)

Every standalone HTML document exported by `build_interactive_html`, `export_interactive_html`, or `view_structure` bundles the offline **Milestone 3 Structure & Defect Editing Workspace** (`window.XMCrystIO`, `window.XMEditorSession`, and `window.XMStudioEditorUI`) alongside the `Explore & Style` viewer:

- **3D Picking, Canonical Periodic Ghost Lineage & Measurement HUD:** Front-most `projZ` sphere picking, touchscreen `Multi-Select` & `Box Select`, symmetry-orbit selection, canonical `[0, 1)³` `site_id` resolution when clicking periodic boundary ghosts, and live 2/3/4-site MIC distance ($d_{ij}$), angle ($\theta_{ijk}$), and dihedral ($\phi_{ijkl}$) overlays.
- **118-Element Periodic Table, Lattice/Slab & Defect Builders:** Interactive 18-column IUPAC Periodic Table modal/bottom-sheet (`>= 44x44px` mobile cells); cell editor with explicit **`Preserve Fractional` vs. `Preserve Cartesian`** toggle; $3\times 3$ supercells (`(√3×√3)R30°`) and `(hkl)` slabs; seeded sublattice alloy doping (`DopingReport`) and disorder realization; point & planar/extended defect constructors (`Vacancy`, `Antisite`, 3D Voronoi `Interstitial`, `Stacking Fault`, `Mirror Twin Boundary`, `Coherent Interface`, `Volterra Dislocation`) with explicit **`Atomistic` vs. `Schematic`** mode tagging; and synchronized **Pristine vs. Modified** split diffing.
- **Offline Client-Side I/O, `< 1e-12 Å` Python Round-Trip & Opt-In Relaxation:** Full client-side `CIF` (all 230 ITA space groups & co-occupied `site_species` disorder), VASP 4/5 `POSCAR` (`Selective dynamics`), `XYZ`, `extXYZ`, `PDB` (`CONECT`), `CUBE`, and `.session.json` import/export with live `ExportFidelityReport` diagnostics, PEP-8 `<= 80`-col `Copy Python` codegen (`< 1e-12 Å` coordinate and cell parity with `xm.StructureSession`), and opt-in `xm.relax_structure(...)` recipe generation (clearly separating geometric clash validation from DFT force relaxation).

## Parameterized Character Rig & Shared Vector Asset Engine (`render.character_rig` & `window.XMCharacterRig`)

Milestone 4 unifies Matplotlib character/icon rendering and Browser Studio Canvas/SVG rendering around the single-source declarative JSON vector catalog (`src/xkcd_matchem/data/storytelling_catalog.json`). Browse all identifiers and visual sheets in [Character, Pose, Prop & Icon Atlas](../character_atlas.md).

### Python Character Rig & Atlas Symbols (`xkcd_matchem.render.character_rig`)

| Symbol | Signature / Attributes | Summary |
| :--- | :--- | :--- |
| `load_storytelling_catalog` | `() -> dict[str, Any]` | Cached loader returning the single-source `storytelling_catalog.json` dictionary (`characters`, `hairstyles`, `accessories`, `clothing`, `poses`, `expressions`, `props`, `icons`). |
| `CharacterSpec` | `(character="cueball", pose="stand", expression="neutral", facing="right", hair=None, accessory=None, clothing=None, left_prop=None, right_prop=None, joints=None)` | Immutable specification configuring a 7-joint FK stick-scientist character, modular headwear/PPE overrides, and hand-socket props. |
| `SolvedCharacterRig` | `joints`, `primitives`, `bounding_points`, `head_center`, `head_radius` | Deterministic 2D FK solution containing all 10 joint coordinates (`hip`, `neck`, `head_center`, elbows, hands, knees, feet), transformed vector primitives, and tight outer contour points. |
| `solve_character_kinematics` | `(spec: CharacterSpec) -> SolvedCharacterRig` | Solves 7-joint 2D forward kinematics, facing mirror, `+28°` grip-angled prop transforms, and combined bounding contours. |
| `render_character_mpl` | `(ax, spec_or_rig, xy=(0.5, 0.14), *, size=0.34, coords="axes", preset=None, ...)` | Places a character using physical-point isotropic scaling (`Affine2D` + `ScaledTranslation`) so circular heads stay `|w_px / h_px - 1| < 0.01` on any subplot aspect ratio and after `fig.tight_layout()`. |
| `route_character_speech_mpl` | `(ax, rig, text, *, kind="line", preset=None, ...)` | Routes Pillar 6 open borderless `"line"` speech (`0.18H–0.40H` `sw.leader` tick) or un-sketched `"speech"`, `"thought"`, and `"narration"` boxes cleanly outside head, `beret`, and `pointer` contours. |
| `export_character_svg` | `(spec: CharacterSpec, path=None, *, preset="classic", speech=None) -> str` | Exports standalone XML-valid vector `<svg>` artwork for any configured character and theme preset. |
| `plot_character_atlas` | `(*, preset="classic", figsize=(16.0, 18.0)) -> Figure` | Renders the 4-section visual reference atlas covering all 17 characters/roles, poses, expressions/emotes, and scientific props. |

### Shared Browser JS Vector Engine (`studio_character_rig.js` / `window.XMCharacterRig`)

| JS Function | Parameters & Return | Purpose |
| :--- | :--- | :--- |
| `solveCharacterKinematicsJS` | `(spec, catalog?) -> SolvedRig` | Computes the exact same 7-joint 2D FK coordinates, facing mirror, `+28°` prop grip transforms, and tight `boundingBox` / `boundingPoints` as Python. |
| `routeSpeechCalloutJS` | `(rig, speechOpts) -> CalloutLayout` | Computes contour-aware Pillar 6 `"line"` (`0.18H–0.40H` `sw.leader` tick) and `"speech"` / `"thought"` / `"narration"` geometry avoiding `beret` stems and `pointer` rays. |
| `renderCharacterCanvasJS` | `(ctx, rig, placement, themeOpts)` | Renders isotropic characters onto HTML5 Canvas 2D across all 9 presets with subtle long-wavelength hand drift or `precise: true` zero-wiggle. |
| `renderIconCanvasJS` | `(ctx, iconName, placement, themeOpts)` | Renders all 18 catalog scientific icons onto HTML5 Canvas 2D with 4-tier `StrokeHierarchy` weights and dark-theme WCAG contrast. |
| `renderCharacterSVGJS` | `(rig, placement, themeOpts) -> string` | Emits an XML-valid `<g class="xm-character">` vector SVG fragment with `Patrick Hand` typography and semantic color resolution. |
| `exportStandaloneCharacterSVGJS` | `(spec, catalog?, opts?) -> string` | Emits a complete standalone XML-valid `<svg>` document across all 9 light and dark presets. |
| `characterToPythonSnippetJS` | `(spec, opts?) -> string` | Generates PEP-8 (`<= 80` col) `xm.draw_stick_scientist(...)` Python code reproducing the configured character. |

```{eval-rst}
.. automodule:: xkcd_matchem.render.character_rig
   :members:
```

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
