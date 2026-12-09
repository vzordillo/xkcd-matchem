# Interactive Multi-Workspace xkcd Studio & Structure Builder

Explore, construct, dope, cleave, and validate molecules, crystals, surface slabs, alloy supercells, point/planar defects, live powder XRD & 10-family 2D scientific spectra, synchronized trajectory sparklines, and reproducible `.xkcdmc.json` projects directly in your browser — **100% offline, with no Python server or Binder wait time**.

<div class="xm-cta-row">
  <a class="xm-cta-btn xm-cta-primary" href="_static/interactive_studio.html" target="_blank" rel="noopener">
    Open Full-Screen Interactive Studio
  </a>
  <a class="xm-cta-btn xm-cta-secondary" href="#embedded-studio">
    Jump to Embedded Studio
  </a>
</div>

<div id="embedded-studio" class="xm-studio-embed-wrap">
  <iframe
    class="xm-studio-iframe"
    src="_static/interactive_studio.html"
    title="xkcd-matchem Interactive Multi-Workspace Studio"
    loading="lazy">
  </iframe>
</div>

## Six Interoperable Studio Workspaces (`320–1920px`, WCAG 2.2 AA)

Use the top **Studio Workspaces** tab rail (`ArrowLeft` / `ArrowRight` keyboard navigation, touch-friendly `>= 44x44px` mobile tabs preserving `>= 60%` viewport stage height even on `320x568` phones, plus the top-right **`?`** Offline Help & Shortcut Drawer) to move seamlessly across all six scientific workspaces without losing active structural edits, camera viewpoints, or theme presets:

| Workspace | Core Scientific & Reproducibility Capabilities |
| :--- | :--- |
| **1. `3D Structure & Defects`** | Default active stage. Interactive 3D orbital/crystal/molecule viewport (`Explore & Style` + `Build & Edit Structure`), 230 ITA space-group symmetry expansion, 118-element Periodic Table doping, slabs, point/planar defects, LLL MIC validation, synchronized **Split Diff**, and one-click **`Live Powder XRD ->`** on periodic crystals. |
| **2. `2D Plots & Spectra`** | Responsive Six-Pillar 2D scientific `<canvas>` and standalone `@font-face` SVG plotter across **10 domain families**: `Live Powder XRD` (9-parameter Cromer–Mann from the active edited 3D crystal), `IR / Raman / UV-Vis`, `¹H NMR Multiplet`, `XPS Core-Level (Shirley)`, `Electronic Bands & DOS`, `COHP & Phonons`, `Electrochemistry` (`CV`, `Tafel`, `Battery V(Q)`, `dQ/dV`), `Thermodynamics` (`Convex Hull`, `Birch–Murnaghan EOS`, `Sabatier Volcano`, `Defect (q1/q2)`), `Reaction / NEB Profile`, and `MLIP Parity & Uncertainty`. Supports local file drag-and-drop (`.csv`, `.tsv`, `.json`, `.dat`, `DOSCAR`, `EIGENVAL`, `COHPCAR`, `band.yaml`, `.xvg`) and `Precise` zero-wiggle mode. |
| **3. `Trajectories & Animations`** | Keeps the 3D structure canvas active above a docked **Synchronized 2D Trajectory Sparkline Timeline** ($\Delta E(t)$, Cartesian `RMSD(t)`, or tracked reaction distance $d(t)$). Clicking or dragging any 2D sparkline point immediately seeks the 3D viewport to that frame! Includes `Ping-Pong Bounce`, `360° Turntable Orbit` keyframing, 1-click `SN2 Reaction Path` preview, and `xm.animate_trajectory` / `xm.animate_orbit` / `xm.plot_neb` Python codegen. |
| **4. `Project (.xkcdmc.json)`** | Interactive Project & Reproducibility Inspector (`schema_version = "1.0"`): editable project metadata, live manifest of `Structures` (preserving full `M3` undo/redo operation history), pinned `2D Datasets & Plot Scenes`, multi-panel `composition` layouts, commercial-safe `Patrick Hand` (SIL Open Font License 1.1) verification, explicit **Reproducibility Audit** (`0 GUI-only non-API transforms` vs. flagged `gui_only_transforms` / `raster_imports`), round-trip **Save / Open `.xkcdmc.json`**, and full-project `.py` export. |
| **5. `Character & Props`** | Dedicated Character & Scientific Asset Studio: all **17** character archetypes & scientific roles, **29** articulated poses, **7-Joint FK Sliders** (`Torso Lean`, `Head Tilt`, `L/R Shoulder`, `L/R Elbow`, `L/R Hip`, `L/R Knee`, `Reset Pose`), **10** expressions/emotes, modular hairstyles/PPE, **21** handheld props, **18** vector icons (`Icon Preview`), reusable character presets, **`Insert into Composer ->`**, and standalone PNG / SVG / `<= 80`-col Python export. |
| **6. `Figure & Comic Composer`** | Millimeter WYSIWYG multi-panel composition board across **7 starter templates** (`Graphical Abstract`, `16:9 Talk Slide`, `Conference Poster`, variable-ratio & frameless `3-Panel Comic Strip`, `Vertical Scientific Explainer`, `Unified-Å Mechanism Storyboard`, `Lab / Computational Workflow`). Embeds live edited M3 3D structures and M5 2D plots, multi-character dialogue, `$...$` math equations, `ScrollCard` notes, lab backdrops, and `[Imported Raster — Locked Aspect]` PNG/SVG overlays, with desktop pointer drag/8-handle resize/snap/marquee/shortcuts and a mobile **`Panel & Card Stack Editor`** (`320–768px`, DPR-capped `<= 4096×4096`). |

## Try This in 30 Seconds

1. **Edit a crystal in 3D and compute its live powder XRD:** Select **Rock-Salt NaCl** (`nacl.cif`) or **Silicon Diamond Cell** (`si_diamond.cif`), optionally substitute or dope sites in **`Build & Edit Structure`**, and click **`Live Powder XRD ->`** to compute its kinematical Bragg diffraction pattern (switching between Cu $K\alpha = 1.5406\text{ \AA}$ and Mo $K\alpha = 0.7107\text{ \AA}$).
2. **Orbit, zoom, pick atoms & measure geometry:** Drag on the 3D canvas to rotate (`Shift + Drag` to roll, scroll wheel or pinch to zoom), click or tap any atom to inspect it (`Shift + Click` or **Multi-Select** to measure 2-site MIC distances $d_{ij}$, 3-site angles $\theta_{ijk}$, and 4-site dihedrals $\phi_{ijkl}$), or focus the canvas with **`Tab`** (`Arrow` keys orbit, `+` / `-` zoom, `[` / `]` cycle canonical sites, `Delete` creates a vacancy, `R` resets camera).
3. **Scrub 2D-to-3D coupled reaction barriers:** Open **`3. Trajectories & Animations`**, click **`SN2 Reaction Path ->`** (if viewing a static crystal), and drag across the 2D $\Delta E(t)$ barrier peak to watch the 3D $\mathrm{Cl^- + CH_3Cl}$ Walden-inversion transition state synchronously in real time.
4. **Mobile bottom-sheet Studio & 118-Element Periodic Table:** On phones (`320–780px`), controls open in a non-blocking `42vh` / `78vh` bottom sheet above the live 3D or 2D viewport, and the **118-Element IUPAC Periodic Table** renders touch-friendly `>= 44x44px` cards with instant symbol, name, and atomic-number search.
5. **Save `.xkcdmc.json` & `< 1e-12 Å` reproducible Python scripts:** Pin multiple 2D plots to your project, open **`4. Project (.xkcdmc.json)`**, save a single self-contained `.xkcdmc.json` archive, and reopen it later in the browser or in Python with `< 1e-12 Å` coordinate parity.

## Structure & Defect Editing Workspace (`Build & Edit Structure`)

Inside Workspace 1, switching to **Build & Edit Structure** opens a four-tab atomistic construction and validation workspace backed by an immutable `StructureSession` command log:

| Tab | Capabilities & Scientific Safeguards |
| :--- | :--- |
| **1. `Atoms & Sites`** | Persistent `site_id` lineage; **Canonical Periodic Ghost Resolution** (clicking any boundary ghost highlights both the ghost and its `[0, 1)³` partner without duplicating sites); editable **Fractional** $(u, v, w)$ & **Cartesian** $(x, y, z)\text{ \AA}$ coordinates; symmetry multiplicity & orbit selection; local coordination $CN$; co-occupied `site_species` disorder badge; `Selective dynamics` (`Tx, Ty, Tz`); and **118-Element Periodic Table** substitution, insertion, duplication, and vacancy creation. |
| **2. `Cell & Slab`** | Editable $(a, b, c, \alpha, \beta, \gamma)$ & $3\times 3$ lattice matrix with explicit **`Preserve Fractional Coordinates` vs. `Preserve Cartesian Coordinates`** toggle; general $3\times 3$ supercells (`2×2×1`, `2×2×2`, `(√3×√3)R30°`); `(hkl)` slab & termination builder; 6-component Voigt strain; rigid subset translation/rotation; and `Wrap to Cell`, `Center in Cell`, `Niggli Reduce`, `Find Primitive Cell`, and `Standardize Cell`. |
| **3. `Doping & Defects`** | Seeded sublattice alloy doping with live **`DopingReport`** (`k / N_sub` concentration & supercell recommendation); disorder supercell realization; point defects (`Vacancy`, `Antisite`, `Antisite Swap`, 3D Voronoi `Octahedral / Tetrahedral Interstitials`, `NV / Frenkel / Divacancy` complexes); and planar/extended defects (`Stacking Fault`, `Mirror Twin Boundary`, `Coherent Interface` mismatch readout, `Volterra Screw/Edge Dislocation`) with explicit **`Atomistic Configuration` vs. `Schematic Illustration`** mode toggle. |
| **4. `Validate & Export`** | Live nonorthogonal LLL MIC **`validateStructureJS`** card ($d_{\min}^{\text{MIC}}$, clickable covalent clash list, `< 8.0 Å` Wigner–Seitz self-image warning, partial-occupancy check); synchronized **Pristine vs. Modified Split View** ($\Delta\text{Formula}$, $\Delta N$, $\Delta V$); explicit **Opt-In Structural Relaxation Recipe** (`xm.relax_structure`); operation history; and `CIF` / `POSCAR` / `XYZ` / `extXYZ` / `Session JSON` / Python export with live **`ExportFidelityReport`** warnings. |

:::{important}
**Scientific Honesty Boundary — Geometric Validation vs. Force Relaxation:**
Live `validateStructureJS` checks geometric interatomic distances, periodic defect self-image separation, and occupancy completeness only; it **never** implies DFT electronic convergence, phonon dynamical stability, or thermodynamic convex-hull stability. Browser edits remain unrelaxed geometric constructions until you explicitly run the opt-in `xm.relax_structure(atoms, calculator=...)` workflow in Python.
:::

## Offline Browser Studio vs. Optional Local Python Boundary

| Capability Area | 100% Offline Browser Studio (Static HTML) | Optional Local Python Library & CLI |
| :--- | :--- | :--- |
| **3D Structure & 230-Group Editing** | Raycast atom picking, 230 ITA space groups, supercells, `(hkl)` slabs, seeded alloy doping, point/planar defects, LLL MIC validation, **Split Diff** | Identical `StructureSession` replay (`< 1e-12 Å` parity) and batch structure generation |
| **Structure & Spectral File I/O** | Client-side `CIF`, `POSCAR`, `XYZ`/`extXYZ`, `PDB` (`CONECT`), `CUBE`, `.csv`/`.tsv`/`.json`/`.dat`/`DOSCAR`/`EIGENVAL`/`COHPCAR`/`band.yaml`/`.xvg` | 29 native format readers + `pymatgen`, `ASE`, `cclib`, `RDKit`, and `MDAnalysis` bridges |
| **2D Diffraction & Domain Plots** | Live Cromer–Mann Powder XRD, pseudo-Voigt IR/UV-Vis, ¹H NMR, Shirley XPS, Bands/DOS, COHP/Phonons, CV/Tafel/Battery/dQ/dV, Hull/EOS/Volcano/Defects, NEB, Parity | All 43+ quantitative Matplotlib plotters + multi-panel `Board`, `ComicStrip`, `TalkSlide`, and `ConferencePoster` |
| **Force-Field / MLIP Relaxation** | Emits explicit opt-in `xm.relax_structure` Python snippet (never implicitly relaxes atoms) | Explicit opt-in `xm.relax_structure(atoms, calculator=...)` via ASE / EMT / MACE / CHGNet + `RelaxationReport` |
| **Trajectories & Archival Output** | Synced 3D + clickable 2D $\Delta E(t)$/`RMSD(t)` sparkline, `360°` turntable preview, standalone PNG, vector SVG, and `.xkcdmc.json` | Multi-GB MD trajectory streaming + archival Matplotlib `PDF`, `EPS`, high-DPI `PNG`, `GIF`, and `MP4` export |

## Curated 9-Scene Quick Switcher Lineup

Built via `xm.render.interactive.build_playground_scenes()` and embedded when `export_interactive_html(..., include_bundled_samples=True)` is called:

| # | Scene | Category | Highlights to Try |
| :---: | :--- | :--- | :--- |
| 1 | **Water HOMO 3D Orbital** (`water_homo.cube`) | 3D Orbitals | Default scene; compare all 8 pen-and-ink **Ink Shading** modes |
| 2 | **TiO2 (110) Octahedra** (`tio2_slab.poscar`) | Crystals & Slabs | Depth-sorted TiO<sub>6</sub> coordination polyhedra + **`Live Powder XRD ->`** |
| 3 | **SN2 Reaction Path** (`sn2_neb.xyz`) | Reactions & MD | Scrub all 9 climbing-image NEB frames on the 2D $\Delta E(t)$ sparkline |
| 4 | **Aspirin Molecule** (`aspirin.xyz`) | Molecules | Measure backbone dihedrals & inspect Aspirin FTIR modes in Workspace 2 |
| 5 | **2H-MoS2 Monolayer** (`mos2_2h.poscar`) | Crystals & Slabs | Build a `(√3×√3)R30°` supercell and introduce a W<sub>Mo</sub> antisite or S vacancy |
| 6 | **Silicon Diamond Cell** (`si_diamond.cif`) | Crystals & Slabs | Click a boundary ghost to resolve canonical `site_id`, then inspect Si Bands & XRD |
| 7 | **Rock-Salt NaCl** (`nacl.cif`) | Crystals & Slabs | Dope the cation sublattice, toggle **Split Diff**, and watch XRD Bragg peaks shift |
| 8 | **Benzene Ring** (`benzene.sdf`) | Molecules | Inspect explicit alternating aromatic bond orders and ring angles |
| 9 | **Alanine Dipeptide** (`alaninedipeptide.pdb`) | Biomolecules | Intact 12-atom peptide backbone rendered with explicit PDB `CONECT` topology |

## Launching & Round-Tripping `.xkcdmc.json` with Python

Open the offline Multi-Workspace Studio in Jupyter or your browser, replay `.xkcdmc.json` projects or `.session.json` structure logs with `< 1e-12 Å` fidelity, and run opt-in relaxation locally:

```python
import xkcd_matchem as xm

# Launch interactive Multi-Workspace Studio in Jupyter or browser
view = xm.view_structure(
    "si_diamond.cif",
    style="ball_and_stick",
    palette="xkcd",
)
view

# Load a saved Browser Studio .xkcdmc.json v1.0 project in Python:
# project = xm.load_project("my_study.xkcdmc.json")
# script_py = xm.project_to_python(project)

# Replay an exported browser StructureSession JSON (< 1e-12 A parity):
# session = xm.StructureSession.from_json(Path("Si8.session.json").read_text())
# atoms = session.current_atoms

# Optional explicit force relaxation (requires pip install 'xkcd-matchem[ase]')
# from ase.calculators.emt import EMT
# relaxed, report = xm.relax_structure(
#     xm.load("cu_md.lammpstrj")[0],
#     calculator=EMT(),
#     optimizer="BFGS",
#     fmax=0.05,
# )
```

From the command line:

```bash
xkcd-matchem view tio2_slab.poscar --supercell 2 2 1 --view perspective --backend browser
```
