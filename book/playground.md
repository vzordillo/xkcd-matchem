# Interactive 3D xkcd Studio & Structure Builder

Explore, construct, dope, cleave, and validate molecules, crystals, surface slabs, alloy supercells, point/planar defects, multi-frame trajectories, and 3D orbital isosurfaces directly in your browser — **100% offline, with no Python server or Binder wait time**.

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
    title="xkcd-matchem Interactive 3D Studio"
    loading="lazy">
  </iframe>
</div>

## Try This in 30 Seconds

1. **Switch curated scenes in one tap:** Use the horizontal **Quick Scenes** chip bar across the top (synced with the scene dropdown) to jump immediately between 3D water HOMO orbitals, TiO<sub>2</sub> coordination polyhedra, an animated 9-frame S<sub>N</sub>2 NEB reaction path, aspirin, layered 2H-MoS<sub>2</sub>, diamond silicon, rocksalt NaCl, benzene, and alanine dipeptide.
2. **Orbit, zoom, pick atoms & measure geometry:** Drag on the canvas to rotate (`Shift + Drag` to roll, scroll wheel or pinch to zoom), click or tap any atom to inspect it (`Shift + Click` or toggle **Multi-Select** on touchscreens to measure 2-site MIC bond distances $d_{ij}$, 3-site angles $\theta_{ijk}$, and 4-site dihedrals $\phi_{ijkl}$), or focus the canvas with **`Tab`** (`Arrow` keys orbit, `+` / `-` zoom, `[` / `]` cycle canonical sites, `Delete` creates a vacancy, `R` resets camera).
3. **Switch between `Explore & Style` and `Build & Edit Structure`:** Keep visual styling (8 pen-and-ink **Ink Shading** modes, element palettes, custom swatch colors, **Precise** zero-wiggle mode) cleanly separated from actual crystallographic and chemical edits, with full `Undo` (`Ctrl/Cmd+Z`), `Redo` (`Ctrl/Cmd+Shift+Z`), `Reset to Pristine`, and synchronized **Split Diff (Pristine vs. Modified)** inspection.
4. **Mobile bottom-sheet Studio & 118-element Periodic Table:** On phones (`320–780px`), controls open in a non-blocking bottom sheet above the live 3D viewport, and the **118-Element IUPAC Periodic Table** renders touch-friendly `>= 44x44px` cards with instant symbol, name, and atomic-number search.
5. **Full-fidelity offline import, export & `< 1e-12 Å` Python codegen:** Import and export `.cif` (all 230 ITA space groups & co-occupied site disorder), VASP 4/5 `POSCAR` (`Selective dynamics`), `.xyz`, `.extxyz`, `.pdb` (`CONECT`), `.cube`, and `.session.json` completely client-side with live **`ExportFidelityReport`** metadata-loss diagnostics and `< 1e-12 Å` reproducible Python scripts.

## Structure & Defect Editing Workspace (`Build & Edit Structure`)

Switching to **Build & Edit Structure** opens a four-tab atomistic construction and validation workspace backed by an immutable `StructureSession` command log:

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

## Curated 9-Scene Quick Switcher Lineup

Built via `xm.render.interactive.build_playground_scenes()` and embedded when `export_interactive_html(..., include_bundled_samples=True)` is called:

| # | Scene | Category | Highlights to Try |
| :---: | :--- | :--- | :--- |
| 1 | **Water HOMO 3D Orbital** (`water_homo.cube`) | 3D Orbitals | Default scene; compare all 8 pen-and-ink **Ink Shading** modes |
| 2 | **TiO2 (110) Octahedra** (`tio2_slab.poscar`) | Crystals & Slabs | Depth-sorted TiO<sub>6</sub> coordination polyhedra across `2x2x1` supercells |
| 3 | **SN2 Reaction Path** (`sn2_neb.xyz`) | Reactions & MD | Press **`Space`** or **Play** to scrub all 9 climbing-image NEB frames |
| 4 | **Aspirin Molecule** (`aspirin.xyz`) | Molecules | Measure dihedral angles across 4 backbone atoms or substitute functional groups |
| 5 | **2H-MoS2 Monolayer** (`mos2_2h.poscar`) | Crystals & Slabs | Build a `(√3×√3)R30°` supercell and introduce a W<sub>Mo</sub> antisite or S vacancy |
| 6 | **Silicon Diamond Cell** (`si_diamond.cif`) | Crystals & Slabs | Click a boundary ghost to see canonical `site_id` resolution, or cleave a `(111)` slab |
| 7 | **Rock-Salt NaCl** (`nacl.cif`) | Crystals & Slabs | Scan Voronoi interstitial voids, dope the cation sublattice, and toggle **Split Diff** |
| 8 | **Benzene Ring** (`benzene.sdf`) | Molecules | Inspect explicit alternating aromatic bond orders and ring angles |
| 9 | **Alanine Dipeptide** (`alaninedipeptide.pdb`) | Biomolecules | Intact 12-atom peptide backbone rendered with explicit PDB `CONECT` topology |

## Launching & Round-Tripping with Python

Open the offline Studio in Jupyter or your browser, or replay exported `.session.json` / Python edits and run opt-in relaxation locally:

```python
import xkcd_matchem as xm

# Launch interactive 3D Studio in Jupyter or browser
view = xm.view_structure(
    "si_diamond.cif",
    style="ball_and_stick",
    palette="xkcd",
)
view

# Replay an exported browser StructureSession JSON (< 1e-12 A parity)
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
