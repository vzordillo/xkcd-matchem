# Architecture, Design Language & Engineering Decisions

`xkcd-matchem` (`v0.1.0`) is architected as **one unified scientific communication, atomistic construction, and data visualization platform**. Instead of maintaining divergent logic across Python scripts, Matplotlib plotters, comic layout helpers, and the browser viewer, every subsystem consumes shared canonical data models, declarative JSON schemas, and deterministic IEEE-754 `float64` algorithms — requiring **only** `numpy>=1.24`, `matplotlib>=3.8`, and `scipy>=1.11` at runtime.

---

## 1. Ten-Capability Unified Platform Architecture

All public Python modules (`core`, `data`, `io`, `style`, `render`, `plots`, `layout`, exposed lazily via PEP 562 in `xkcd_matchem/__init__.py`) and the 100% offline Browser Studio interoperate across 10 capabilities:

| # | Platform Capability | Python Modules & Browser Studio Counterparts |
| :---: | :--- | :--- |
| **1** | **Scientific Visualization Library** | 50+ Six-Pillar Matplotlib plotters & animators (`plots/`), 9 theme presets (`style/theme.py`), 4-tier `StrokeHierarchy`, and `precise=True` straight-line mode. |
| **2** | **Responsive Documentation & Cookbook** | Offline zero-CDN Jupyter Book (`book/`, `< 32 MiB` built HTML), domain-split API reference (`api_*.md`), lazy-loaded `Patrick Hand` gallery, and 15-domain Cookbook. |
| **3** | **Scientific Structure Builder** | `AtomsData` (`core/structure.py`), 230 ITA space groups (`data/spacegroups.py`, `core/symmetry.py`), general $3\times 3$ supercells, `(hkl)` slabs, strain, seeded doping, disorder realization, point/planar defects, and LLL MIC `validate_structure` (`core/builders.py`, `core/defects.py`) mirrored in `studio_crystallography_io.js`. |
| **4** | **Scientific Plotting Studio** | Workspace 2 (`studio_plots_2d.js`): live Cromer–Mann powder XRD from edited 3D crystals plus 9 spectroscopy, electronic, electrochemistry, thermo, NEB, and parity families. |
| **5** | **Figure Composition Editor** | Millimeter `Board`, `Container`, `Card` (`layout/canvas.py`), turnkey templates (`layout/templates.py`), and Workspace 6 WYSIWYG Composer (`studio_composer_engine.js`). |
| **6** | **Character & Scientific Asset Engine** | Single-source `data/storytelling_catalog.json` + 7-joint 2D FK rig (`render/character_rig.py`, `studio_character_rig.js`) + Workspace 5 Character & Props Studio. |
| **7** | **Comic & Storytelling Editor** | Variable-ratio & frameless `ComicStrip` (`layout/comic.py`), isotropic circular heads, obstacle-aware Pillar 6 `"line"` speech leaders, and unified-Å mechanism panels. |
| **8** | **Scientific Explainer Builder** | Auto-wrapping theme-adaptive `ScrollCard` (`layout/scroll.py`), `ExplainerStep`, `create_vertical_explainer`, and `create_storyboard` (`layout/explainer.py`). |
| **9** | **Animation & Presentation Environment** | `animate_trajectory`, `animate_orbit`, `animate_isosurface` (`plots/animations.py`), 16:9 `talk_16x9`/`talk_dark` presets, and Workspace 3 synced 2D sparkline + 3D scrubber. |
| **10** | **Reproducible Export & Computational Interop** | Versioned `.xkcdmc.json` v1.0 (`io/project.py`), 25-op `StructureSession` (`< 1e-12 Å` Python/JS parity), `ExportFidelityReport` (`io/fidelity.py`), and explicit opt-in `relax_structure` (`core/relax.py`). |

---

## 2. Canonical `AtomsData`, Persistent `site_ids` & Co-Occupied Disorder

### 2.1 Immutable Site Lineage (`site_ids`) & `selective_dynamics`
Index-based structure mutation breaks whenever deletions, vacancy creation, or VASP species-grouped `POSCAR` writes permute array rows. `AtomsData` carries monotonic 1D `int64` `site_ids` (`0..N-1` on load, preserved across `remove_sites`, `add_atom`, `substitute_sites`, `make_supercell`, `build_slab`, and `write_poscar`) alongside `(N, 3)` boolean `selective_dynamics` flags (`T`/`F`).

### 2.2 Co-Occupied Crystallographic Disorder (`site_species`)
Naive CIF readers emit separate atoms for substitutionally disordered Wyckoff sites (e.g., $\mathrm{Fe_{0.5}Mn_{0.5}}$ at $(0, 0, 0)$), creating unphysical $d = 0.0\text{ \AA}$ overlaps. In `xkcd-matchem`:

- `io/native/cif.py` merges co-occupied sites within $d_{\mathrm{MIC}} < 0.01\text{ \AA}$ onto a **single crystallographic coordinate** carrying `site_species: list[dict[str, float]]` and total occupancy $\le 1.0$.
- `compute_xrd()` weights Cromer–Mann atomic scattering factors by site species occupancies $f_j(s) = \sum_\alpha c_{j,\alpha} f_\alpha(s)$.
- `write_cif()` round-trips co-occupied `site_species` losslessly, whereas `realize_disordered_supercell(atoms, supercell, seed=0)` collapses fractional occupancies into an integer-atom supercell with an explicit `DisorderRealizationReport`.

### 2.3 Periodic Boundary-Ghost Lineage & Biomolecule `CRYST1` Guard
In both Python 3D rendering and Browser Studio (`viewer.html`), every rendered sphere tracks `(canonical_site_id, supercell_ijk, boundary_shift, is_boundary_ghost)`:

- **Stoichiometry & Export Invariant:** Formula formatting (strict Hill order for carbon-bearing systems; IUPAC electronegativity/alphabetical order otherwise), site counts, and structure writers operate **exclusively** on canonical non-ghost sites (`Na4Cl4 | 8 sites (+19 boundary)` rather than `Cl13Na14 | 27 atoms`).
- **Canonical Picking:** Clicking any periodic face/edge/corner ghost in Workspace 1 highlights both the ghost and its $[0, 1)^3$ parent and targets its canonical `site_id`.
- **Aperiodic Biomolecule Guard:** Non-periodic PDB biomolecules carrying dummy `CRYST1` boxes without periodic covalent percolation (such as `alaninedipeptide.pdb` in a $20\text{ \AA}$ box) normalize automatically to `pbc=(False, False, False)` and `boundary_atoms=False` while preserving explicit `CONECT` bond orders.

### 2.4 Nonorthogonal LLL Minimum-Image Geometry & `validate_structure`
Fractional rounding `mod(df + 0.5, 1.0) - 0.5` fails in acute/obtuse triclinic cells. `core/geometry.py` (`minimum_image_vector`) and `studio_crystallography_io.js` apply **Gauss/Lenstra–Lenstra–Lovász (LLL) lattice basis reduction** followed by a Gram-bounded integer closest-vector search. Built atop this exact metric, `validate_structure()` returns a `StructureValidationReport` checking:

1. Minimum-image covalent clashes ($d_{ij}^{\mathrm{MIC}} < 0.70(r_{\mathrm{cov}, i} + r_{\mathrm{cov}, j})$),
2. Wigner–Seitz periodic self-image diameter ($2\,r_{\mathrm{WS}} < 8.0\text{ \AA}$ warning on defective cells), and
3. Unresolved partial occupancy (`has_partial_occupancy`) and `"atomistic"` vs. `"schematic"` representation mode.

:::{important}
**Geometric Sanity $\neq$ Thermodynamic or Dynamical Stability:** `StructureValidationReport` and Studio validation badges explicitly state that geometric validation checks interatomic distances, periodic self-image separation, and occupancy completeness only — never DFT electronic convergence, phonon dynamical stability ($\omega^2 > 0$), or convex-hull thermodynamic stability ($E_{\mathrm{hull}} = 0$).
:::

---

## 3. 25-Operation `StructureSession` & `< 1e-12 Å` Python/JS Parity

Both `core/editor.py` (`StructureSession`) and `studio_editor_session.js` (`StructureSessionJS`) execute an identical immutable command log (`SCHEMA_VERSION = "1.0"`) with O(1) `undo()`, `redo()`, `reset()`, `SessionDiffSummary`, JSON serialization, and PEP-8 `<= 80`-column `to_python_code()` across **25 operations**:

| Operation Group | Canonical `EditOperation.op` Identifiers (25 Total) |
| :--- | :--- |
| **Site & Mask Mutations (5)** | `add_atom`, `remove_sites`, `set_positions`, `set_selective_dynamics`, `substitute_sites` |
| **Alloys & Disorder (2)** | `dope_sublattice` (stores `seed` *and* resolved `substituted_site_ids`), `realize_disordered_supercell` |
| **Cell, Supercell, Slab & Strain (5)** | `set_cell` (`scale_atoms=True|False`), `make_supercell` (general $3\times 3$ integer $\mathbf{P}$), `build_slab`, `apply_strain` (Voigt), `transform_sites` |
| **Point & Planar Defects (8)** | `create_vacancy`, `create_antisite`, `create_interstitial` (3D Voronoi voids), `create_defect_complex`, `create_stacking_fault`, `build_coherent_interface`, `build_mirror_twin_boundary`, `apply_dislocation_field` |
| **Symmetry & Cell Framing (5)** | `niggli_reduce`, `find_primitive_cell`, `standardize_cell`, `wrap_positions`, `center_in_cell` |

Because `dope_sublattice` persists resolved `substituted_site_ids` alongside `seed`, and both JS `centerInCellJS` and Python `AtomsData.center_in_cell` execute the identical IEEE-754 `float64` widest-gap `best_fractional_shift` algorithm, replaying any browser `.session.json` or `Copy Python` snippet in Python reproduces every atomic coordinate and lattice vector to **`< 1e-12 Å`** (verified down to `0.0–3.55e-15 Å`).

---

## 4. `storytelling_catalog.json` Vector IR, 7-Joint FK Rig & Isotropic Heads

<figure class="xm-gallery-figure">
  <img src="../_static/gallery/xkcd_comics_and_stickmen.png" loading="lazy" decoding="async" alt="Articulated 7-joint FK stick scientists with isotropic circular heads, grip-angled props, and contour-routed line speech leaders" />
</figure>

To guarantee 1:1 visual identity across Matplotlib, HTML5 `<canvas>`, and standalone `<svg>`, all characters, props, and icons live in one declarative JSON catalog (`src/xkcd_matchem/data/storytelling_catalog.json`, schema v1.0):

- **5 Semantic Primitives:** `circle`, `ellipse`, `polyline`, `arc`, and `text`, each tagged with semantic `color_role` (`ink`, `bg`, `surface`, `accent`, `contrast_text`) and 4-tier `stroke_tier` (`primary`, `frame`, `overlay`, `leader`, `guide`).
- **7-Joint 2D Forward-Kinematics Rig (`< 1e-16` Parity):** Solves `torso_lean_deg`, `head_tilt_deg`, `left_arm`, `right_arm`, `left_leg`, `right_leg`, and `facing` across 17 character/role IDs, 29 poses, 10 exterior comic emotes, 21 props (with **`+28°` grip-angle offsets** and handle/ferrule geometry preventing collinear "telescoping pointer arms"), and 18 theme-adaptive icons — verified to **`2.78e-17`** (`< 1e-16`) joint-coordinate parity between Python and Chromium JS across 852 landmarks.
- **`1.00000` Isotropic Circular Heads:** Matplotlib placement uses physical-point `IsotropicCharacterTransform` (`Affine2D().scale(size_pt, size_pt) + ScaledTranslation`) and `IsotropicHeadPatch`, preserving exact circular heads (`|w_px / h_px - 1.0| == 0.00000`) on extreme `1:4` to `5:1` subplots both before and after `fig.tight_layout()`.
- **Obstacle-Aware Pillar 6 Speech Routing:** Speech callouts default to open borderless text paired with a thin `0.18H–0.40H` `sw.leader` ink tick routed from the un-sketched text halo outside the combined `head + headwear + prop` bounding contour.

---

## 5. `.xkcdmc.json` v1.0 Project Schema & `ExportFidelityReport`

### 5.1 `.xkcdmc.json` v1.0 Reproducibility Contract (`io/project.py`)
`StudioProject` (`PROJECT_SCHEMA_VERSION = "1.0"`, enforcing `1.x` compatibility via `validate_schema_version`) unifies multi-workspace browser sessions and Python code generation (`xm.load_project`, `xm.save_project`, `xm.project_to_python`):

- **`metadata` & `theme`:** `ProjectMetadata` (`title`, `created_utc`, `xkcd_matchem_version`, `commercial_safe`) and `ProjectTheme` (`preset`, `font_family`, `precise_mode`, `palette`).
- **`structures`, `datasets` & `scenes`:** Named `StructureSession` payloads (preserving full 25-op edit history), typed numeric 2D datasets, and `ProjectScene` viewports (`structure_3d`, `structure_2d`, `plot_2d`, `trajectory`) retaining physical `Å` / `eV` / `cm^-1` coordinates rather than premature rasterization.
- **`composition`:** Millimeter `Board` dimensions, template ID, panel slots, character instances, `ScrollCard` notes, `$...$` math annotations, and scene backdrops.
- **`raster_imports` & `gui_only_transforms`:** External PNG/SVG overlays are isolated as locked-aspect `RasterImportAsset` records (`[Imported Raster — Locked Aspect]`), while any viewport-only CSS nudge or freehand override lacking a semantic Python parameter is recorded in `gui_only_transforms` (`GuiOnlyTransform`), emitting an explicit `ProjectReproducibilityWarning` and `# NOTE [GUI-ONLY OPERATION]:` comment during `project_to_python()` rather than being silently dropped.

```python
import warnings
import xkcd_matchem as xm

proj = xm.StudioProject(
    metadata=xm.ProjectMetadata(title="Reproducibility Audit Demo"),
    gui_only_transforms=[
        xm.GuiOnlyTransform(
            target_id="panel_1",
            operation="css_pixel_crop",
            reason="Manual 12px viewport crop in Composer preview",
        )
    ],
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    py_code = xm.project_to_python(proj, emit_warnings=True)
assert any(
    issubclass(w.category, xm.ProjectReproducibilityWarning) for w in caught
)
assert "GUI-ONLY OPERATION" in py_code
```

### 5.2 `ExportFidelityReport` Metadata-Loss Diagnostics (`io/fidelity.py`)
Every call to `xm.assess_export_fidelity()` and `xm.save_structure()` (as well as Browser Studio file downloads) audits `preserved_fields`, `dropped_fields`, and species-grouped `reordered_sites` (`site_permutation` on VASP `POSCAR`), emitting `ExportWarning` before lossy writes and blocking accidental export of `mode="schematic"` defect cartoons or unresolved fractional occupancies (`has_unresolved_disorder=True`) to strict ordered DFT/MD formats (`POSCAR`, `XYZ`, `extXYZ`) unless `allow_disorder=True` or `realize_disordered_supercell()` is applied.

---

## 6. The Six SciViz Design Pillars, Unified WCAG 2.1 Engine & `precise=True`

All 9 theme presets (`classic`, `notebook`, `poster`, `minimal`, `dark_chalk`, `blueprint`, `talk_16x9`, `talk_dark`, `graphical_abstract`) enforce six non-negotiable visual pillars:

1. **4-Tier Stroke Hierarchy (`xm.stroke_weights(preset)`):** Host frames, polyhedra, and primary data curves (`primary` / `frame`, `1.00x–1.06x`) always outrank interior overlays, fits, tie-lines, and spectral sticks (`overlay`, `0.70x`), straight reference dividers and dashed occluded back-edges (`guide`, `0.52x`), and callout/triad pointers (`leader`, `0.60x`).
2. **Ink-First Typography (Color Role Separation):** Series color encodes data identity (`xm.OKABE_ITO`); `preset.ink_color` encodes point tags, peak labels, `(q1/q2)` transitions, summary boxes, and speech text (with contrast-clamped 2D heteroatoms, compact axis triads, and `best_contrast_text` interior tile/sphere labels as the sole exceptions).
3. **Outward-Normal Clearance & Un-Sketched Halos:** Labels offset along outward curve/facet normal bisectors and carry un-sketched background halos (`place_halo_text` / `set_sketch_params(0, 0, 0)`).
4. **Honest Coordinate Frames & Unified Physical Scale:** Coordinate dividers (`axvline`, zero lines, grid lines, legend frames) remain strictly straight (`sketch=(0, 0, 0)`), data traces use gentle `~100 px` hand drift (or zero drift under `xkcd_style(..., precise=True)`), and multi-molecule reaction schemes share a single equal-aspect Angstrom coordinate frame.
5. **True 3D Depth & Occlusion:** Analytical segment-circle clipping prevents front unit-cell borders from slicing corner atoms; 3D orbital isosurfaces depth-partition background atoms behind translucent front lobes and foreground atoms above front lobe hatching (`render_iso_atoms_partitioned`); spectral sticks render behind primary curves.
6. **Authentic `xkcd`-Style Stick Scientists:** Isotropic circular heads, faceless neutral defaults with exterior comic emotes, `+28°` grip-angled props, and open borderless `"line"` speech leaders.

All sRGB relative luminance and contrast calculations share a single **IEC 61966-2-1 (`0.04045` threshold) WCAG 2.1 engine** in `style/theme.py` (`>= 4.5:1` text/badge contrast across light and dark themes), verified programmatically via `xm.audit_figure_layout()` (`LayoutAuditReport`).

---

## 7. Offline 6-Workspace Studio vs. Optional Local Python Boundary

| Architectural Layer | 100% Offline Static HTML Studio (`viewer.html` + Bundled JS) | Optional Local Python Library & CLI (`xkcd_matchem`) |
| :--- | :--- | :--- |
| **Execution & Network** | Zero server, zero external CDN requests (`< 1.6 MiB` single-scene standalone HTML; `< 2.1 MiB` 9-scene Playground). | Python 3.10+ (`numpy`, `scipy`, `matplotlib`); all 14 native parser modules enforce `XM_MAX_FILE_BYTES`, `XM_MAX_ATOMS`, `XM_MAX_FRAMES`, and `XM_MAX_GRID_VOXELS`. |
| **Crystallography & 3D Editing** | Workspace 1: 230 ITA space groups (`< 19 KB` generator payload), 118-element Periodic Table, 25-op `StructureSessionJS`, LLL MIC validation, **Split Diff**. | Identical 25-op `StructureSession` (`< 1e-12 Å` parity), batch supercell/defect workflows, and `SymmetryDataset` scripting. |
| **2D Plots, Trajectories & Composer** | Workspace 2 (10-family 2D Canvas/SVG plotter + live doped XRD), Workspace 3 (synced 2D sparkline + 3D trajectory scrubber), Workspace 4 (`.xkcdmc.json`), Workspace 5 (7-joint FK Character Studio), Workspace 6 (WYSIWYG Composer). | All 50+ Matplotlib domain plotters, M7 analytical solvers (`electrochem_thermo`, `kinetics`), archival `PDF`/`EPS`/high-DPI `PNG`/`GIF` export. |
| **Force-Field / MLIP Relaxation & Heavy I/O** | **Never** implicitly relaxes coordinates; emits explicit opt-in `xm.relax_structure` Python recipe. | Explicit opt-in `xm.relax_structure(atoms, calculator=...)` (`RelaxationReport`) via `ase`/MLIPs, plus lazy `pymatgen`, `cclib`, `RDKit`, and `MDAnalysis` bridges & streaming multi-GB `.lammpstrj`. |
| **Canvas vs. Vector SVG Parity** | 1:1 HTML5 `<canvas>` and standalone XML-valid `<svg>` export with embedded `@font-face` (`Patrick Hand`). | `save_figure(..., svg_fonttype="path", pdf_fonttype=42)` archival Matplotlib output. |

---

## 8. Commercial-Safe Font & Procedural Artwork Licensing Governance

`xkcd-matchem` enforces a strict license boundary so enterprise, academic, and open-source users can deploy figures and HTML exports commercially out of the box:

- **Apache-2.0 Code & 100% Procedural Vector Assets:** All Python/JS source code and every coordinate in `storytelling_catalog.json` (17 character/role IDs including neutral role identifiers `researcher`, `professor`, `computationalist`, `spectroscopist`, `safety_lead`, 29 poses, 21 props, 18 icons) are 100% original procedural Apache-2.0 primitives (`LICENSE`, `NOTICE`).
- **Commercial-Safe Default Typography (`SIL OFL 1.1`):** All runtime presets, standalone Studio HTML/SVG exports, and default `scripts/generate_gallery.py` builds use **`Patrick Hand`** (`SIL Open Font License 1.1`, paired with bundled **`Comic Neue`** under `SIL OFL 1.1`).
- **Opt-In Non-Commercial `xkcd Script` (`CC BY-NC 3.0`):** Inactive unless explicitly requested via `xm.use_xkcd_script()` (or `generate_gallery.py --xkcd-script`), which emits a licensing `UserWarning` and raises `StyleError` whenever `XM_COMMERCIAL_SAFE=1` is set in the environment.

---

## 9. WCAG 2.2 AA Accessibility, Mobile (`320–1920px`) UX & Remaining Boundaries

### 9.1 Mobile-First Responsive Shell & WCAG 2.2 AA Compliance
Every Studio workspace and Jupyter Book page is engineered and tested across 9 viewports (`320, 360, 375, 390, 430, 768, 1024, 1440, 1920` CSS px):

- **Non-Blocking Mobile Stage (`>= 60%` Visible Height at `320x568`):** Single-row mobile topbar, horizontally scrollable chip rails, and a draggable `collapsed / 42vh / 78vh` bottom sheet keep the live 3D/2D stage visible while editing controls.
- **Touch Targets & Mobile Composer Stack Editor:** Primary mobile buttons and all 118 Periodic Table cards measure `>= 44×44` CSS px (`0` controls `< 24×24` CSS px anywhere, satisfying WCAG 2.2 SC 2.5.8 AA). On phones/tablets (`<= 768px`), Workspace 6 provides a touch-first **Panel & Card Stack Editor** with DPR-capped backing canvases (`<= 4096×4096` px) alongside infinite-resolution vector SVG export.
- **Keyboard, Screen-Reader & Offline Docs Guarantees:** `canvas#xm-canvas` exposes `tabindex="0"`, `role="application"`, keyboard orbit/zoom/site-cycling (`Arrows`, `+/-`, `[/]`, `Delete`, `R`), labeled form controls, `aria-live="polite"` status announcements, `prefers-reduced-motion: reduce`, cooperative embedded-iframe touch scrolling, offline recursive TeX-to-HTML math rendering (`0` external CDNs), and `<img loading="lazy" decoding="async">` references avoiding Sphinx `_images/` asset duplication.

### 9.2 Documented Architectural Boundaries & Deferred Scope
By design, `xkcd-matchem` remains a zero-server, lightweight (`numpy` + `scipy` + `matplotlib`) visualization and structure-preparation suite rather than a quantum-chemistry SCF engine or cloud collaboration app:

1. **No Implicit Browser Force Field:** Structural edits in Browser Studio are exact geometric constructions; force/energy minimization runs explicitly in Python via `xm.relax_structure()` with an auditable ASE or MLIP calculator.
2. **Kinematical / Harmonic / First-Order Built-In Solvers:** Built-in powder XRD (`compute_xrd`), phonon thermodynamics (`compute_phonon_thermodynamics`), $^1\mathrm{H}$ NMR (`expand_nmr_multiplet`), and Shirley XPS (`compute_shirley_background`) implement fast analytical approximations documented in the [Capability & Validation Matrix](capabilities.md).
3. **Reserved Extension Hooks (`B1–B12`):** Specialized post-core extensions — such as 3D-free 2D macrocycle layout (`B1`), 2D COSY/HSQC NMR & total-scattering PDF $G(r)$ (`B5`), self-consistent Brouwer defect equilibria (`B6`), CALPHAD $T\text{–}x$ phase minimizers (`B7`), NetCDF/HDF5 binary trajectory streaming (`B8`), and WebCodecs MP4 recording (`B12`) — are cleanly deferred to the [Prioritized Backlog](capabilities.md) without bloating the core package.
