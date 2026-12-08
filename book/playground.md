# Interactive 3D xkcd Studio

Explore molecules, crystals, slabs, coordination polyhedra, multi-frame trajectories, and 3D orbital isosurfaces directly in your browser — **100% offline, with no Python server or Binder wait time**.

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
2. **Orbit, zoom, keyboard-navigate & snap to crystal axes:** Drag on the canvas to rotate (`Shift + Drag` to roll, scroll wheel or pinch to zoom), focus the canvas with **`Tab`** to orbit with **Arrow keys** and zoom with **`+` / `-`**, or click **Iso**, **Persp**, **Front**, **Side**, **Top**, or crystallographic **`a`, `b`, `c`, `a*`, `b*`, `c*`** (`R` resets camera; `Space` plays/pauses trajectories).
3. **Explore pen-and-ink shading, supercells & quantitative `Precise` mode:** Click any of the 8 **Ink Shading** pills (`crosshatch`, `hatch`, `contour`, `cross_contour`, `stipple`, `scumble`, `solid`, `outline`). Tile up to `3x3x3` supercells (including live tiled coordination polyhedra), toggle **Precise** (`wiggle = 0` / `xkcd_style(..., precise=True)`) for zero-jitter geometry inspection, swap **White** / **Paper** / **Chalk** backgrounds, or recolor any element swatch.
4. **Mobile bottom-sheet Studio & large-system LOD:** On phones and narrow viewports (`<= 780px`), headers stay compact on single horizontal chip rails and **Controls** opens as a non-blocking bottom sheet so the 3D scene stays live-visible while adjusting sliders. For large supercells (`400–5,000+` atoms), automatic drag Level-of-Detail (LOD) keeps orbiting smooth and snaps back to full pen-and-ink strokes on pointer release.
5. **Load local files & export 1:1 Python / SVG / PNG:** Click **Open Structure File** to preview local `.xyz`, `POSCAR`/`.vasp`, `.cif`, `.sdf`/`.mol`, or `.pdb` (`CONECT`) files completely offline on your machine, then click **Copy Python** (`xm.generate_python_snippet()`), **Download PNG**, or **Download SVG**.

## Curated 9-Scene Quick Switcher Lineup

Built via `xm.render.interactive.build_playground_scenes()` and embedded when `export_interactive_html(..., include_bundled_samples=True)` is called:

| # | Scene | Category | Highlights to Try |
| :---: | :--- | :--- | :--- |
| 1 | **Water HOMO 3D Orbital** (`water_homo.cube`) | 3D Orbitals | Default scene; compare all 8 pen-and-ink **Ink Shading** modes |
| 2 | **TiO2 (110) Octahedra** (`tio2_slab.poscar`) | Crystals & Slabs | Depth-sorted TiO<sub>6</sub> coordination polyhedra across `2x2x1` supercells |
| 3 | **SN2 Reaction Path** (`sn2_neb.xyz`) | Reactions & MD | Press **`Space`** or **Play** to scrub all 9 climbing-image NEB frames |
| 4 | **Aspirin Molecule** (`aspirin.xyz`) | Molecules | Try `spacefill` van der Waals spheres or custom atom swatch colors |
| 5 | **2H-MoS2 Monolayer** (`mos2_2h.poscar`) | Crystals & Slabs | Tile a `2x2x1` supercell and snap to **`c*`** (top) vs. **`a`** (side) |
| 6 | **Silicon Diamond Cell** (`si_diamond.cif`) | Crystals & Slabs | Toggle **Boundary** (`Si8` canonical stoichiometry preserved) and **`a, b, c`** axes |
| 7 | **Rock-Salt NaCl** (`nacl.cif`) | Crystals & Slabs | Toggle **Bonds** off for a pure bond-free `Na4Cl4` ionic lattice view |
| 8 | **Benzene Ring** (`benzene.sdf`) | Molecules | Inspect explicit alternating aromatic bond orders |
| 9 | **Alanine Dipeptide** (`alaninedipeptide.pdb`) | Biomolecules | Intact 12-atom peptide backbone rendered with explicit PDB `CONECT` topology |

## Launching from Python or the Terminal

Open the exact same offline studio inside a Jupyter notebook, save a shareable single-file `.html`, or launch directly in your system web browser:

```python
import xkcd_matchem as xm

# Render inline in Jupyter via _repr_html_()
view = xm.view_structure(
    "tio2_slab.poscar",
    style="polyhedra",
    polyhedra=("Ti", "O"),
    supercell=(2, 2, 1),
    palette={"Ti": "#4E79A7", "O": "#E15759"},
)
view

# Explore a 3D orbital CUBE or scrub a multi-frame NEB trajectory
xm.view_structure("water_homo.cube", iso_shade="crosshatch")
xm.view_structure(xm.load_trajectory("sn2_neb.xyz"))

# Or open directly in your system web browser
xm.view_structure("aspirin.xyz", backend="browser")
```

From the command line:

```bash
xkcd-matchem view tio2_slab.poscar --supercell 2 2 1 --view perspective --colors Ti=#E07A5F O=#3D405B --backend browser
```

:::{note}
Browser-side `.cif` drag-and-drop reads the explicit unit cell and fractional sites directly for instant previews. For full symmetry-operation expansion (`_symmetry_equiv_pos_as_xyz` or built-in 61-group ITA space-group lookup), load your `.cif` in Python via `xm.view_structure("crystal.cif")` or `xkcd-matchem view crystal.cif`.
:::
